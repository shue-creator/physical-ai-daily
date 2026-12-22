#!/usr/bin/env python3
"""Actuator bus frame diagnostics: CAN/UART frame parser, CRC, bus health report.

Day 7 of the physical-AI / humanoid robotics series.  This module is the
*communication layer* field diagnostics that a humanoid service (FSE/FAE)
engineer reaches for when a 48 V joint-actuator bus starts misbehaving:

1.  Binary frame codec with COBS framing.  Every actuator frame carries
    ``version``, ``node_id``, ``msg_type``, ``seq``, ``timestamp_us``,
    ``payload`` and a ``crc16``.  The fixed 9-byte header is protected by an
    own CRC-8, the whole frame (header + payload) by CRC-16/CCITT-FALSE.  The
    body is COBS-encoded so that the byte ``0x00`` is reserved as the frame
    delimiter on a UART / CAN-FD byte stream and can never appear inside a
    frame.
2.  Checksum verification.  CRC-16/CCITT-FALSE (polynomial ``0x1021``) and
    CRC-8/SMBUS (polynomial ``0x07``) are each implemented twice -- bitwise
    and table driven -- cross-checked against known test vectors and against
    each other, and their error-detection properties are measured: single-bit,
    double-bit, triple-bit, burst errors up to the guaranteed length, longer
    bursts, and the exact frame bytes a corrupted header produces.
3.  CAN error-confinement state machine.  Transmit error ``TEC += 8``,
    receive error ``REC += 1``, successful transfer ``-= 1``; thresholds at
    128 (``ERROR_ACTIVE -> ERROR_PASSIVE``) and 256 (``-> BUS_OFF``), plus the
    standard ``128 x 11`` consecutive recessive-bit bus-off recovery.
4.  Stream parser and telemetry logger.  Reassembles a fragmented byte stream
    across arbitrary chunk boundaries, resynchronises after a corrupted block,
    and turns the decoded frames into bus health numbers: sequence gaps and
    packet loss, per-node latency (mean, p50, p95, p99, max), inter-arrival
    jitter (mean |delta| and the RFC 3550 smoothed estimator), bandwidth /
    bus load and per-node share, and per-node offline timeout detection.
5.  Automated field troubleshooting report.  A rule-based diagnosis engine
    ranks root-cause candidates (EMI / termination, COBS framing corruption,
    intermittent drops, latency spikes, node offline / cable open, bus-off,
    bus load saturation, no traffic) with the evidence behind each one and an
    ordered inspection checklist (120 ohm termination, shield grounding,
    connector pins, ...).
6.  Seven commissioning scenarios, all executed and checked with ``assert``:
    nominal 6-node 1 kHz bus, single-bit and burst EMI bit flips, COBS
    framing corruption / truncation / oversize / missing delimiter,
    intermittent packet drops with latency stalls, node 3 cable disconnect,
    sustained transmit fault driving node 4 to BUS_OFF and back, and a mixed
    field incident.

Standard library only (``math``, ``random``, ``struct``, ``dataclasses``,
``enum``, ``typing``).  Run from the repository root::

    python3 days/2026-12-23_can-uart-frame-diagnostics/actuator_bus_diagnostics.py

Every section ends with assertions on the measured numbers; the script exits
with status 0 only if all checks pass and prints a report of the verified
values.

References
----------
* Cheshire, S. & Baker, M., "Consistent Overhead Byte Stuffing", IEEE/ACM
  Transactions on Networking 7(2), 1999 -- the COBS framing used here.
* ISO 11898-1:2015 -- CAN data link layer: CRC-15, error counters TEC/REC,
  error-active / error-passive / bus-off confinement and the bus-off recovery
  sequence (128 occurrences of 11 consecutive recessive bits).
* Koopman, P. & Chakravarty, T., "Cyclic Redundancy Code (CRC) Polynomial
  Selection for Embedded Networks", DSN 2004 -- CRC polynomial properties and
  burst-error detection bounds used in the verification section.
* CiA 301 / CiA 402 -- CANopen frame layout conventions (node id, object
  index, heartbeat) that inspired the message-type numbering.
* RFC 3550, Appendix A.8 -- interarrival jitter estimator used for the
  latency jitter statistic.
"""

from __future__ import annotations

import itertools
import math
import random
import struct
import textwrap
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum
from typing import Dict, List, Optional, Sequence, Tuple

# ============================================================================
# Protocol constants
# ============================================================================

PROTOCOL_VERSION = 1
MAX_PAYLOAD_BYTES = 48
MAX_NODE_ID = 63                   # node ids 1..63 (63 = broadcast for commands)
HEADER_FIXED_BYTES = 9             # version..payload_len
HEADER_BYTES = 10                  # fixed header + header_crc8
CRC16_BYTES = 2
FRAME_OVERHEAD_BYTES = HEADER_BYTES + CRC16_BYTES   # 12
MIN_BODY_BYTES = FRAME_OVERHEAD_BYTES               # 12
MAX_BODY_BYTES = HEADER_BYTES + MAX_PAYLOAD_BYTES + CRC16_BYTES   # 60
MAX_BLOCK_BYTES = 64               # COBS block limit accepted by the parser
DELIMITER = 0x00

#: header layout (little endian, 9 bytes) -- version, node, type, seq, ts, len
HEADER_STRUCT = struct.Struct("<BBBBIB")

#: canonical payload fields of the fast telemetry frame (16 bytes)
TELEMETRY_FAST_STRUCT = struct.Struct("<ihhhhHH")


class MsgType(IntEnum):
    """Frame message types of the actuator bus protocol v1."""

    TELEMETRY_FAST = 0x01      # periodic joint state: position, velocity, torque, current, temp, bus, status
    TELEMETRY_SLOW = 0x02      # aperiodic diagnostics block (variable length 10..32 bytes)
    COMMAND_TORQUE = 0x10      # commanded torque (mN m) + command counter
    COMMAND_ENABLE = 0x11      # drive enable / disable
    COMMAND_ZERO = 0x12        # zero-torque request, empty payload
    HEARTBEAT = 0x20           # host heartbeat + uptime
    FAULT_REPORT = 0x21        # actuator fault bits (variable length 6..12 bytes)


#: (min, max) payload bytes allowed for each message type
PAYLOAD_SPEC: Dict[int, Tuple[int, int]] = {
    MsgType.TELEMETRY_FAST: (16, 16),
    MsgType.TELEMETRY_SLOW: (10, 32),
    MsgType.COMMAND_TORQUE: (4, 4),
    MsgType.COMMAND_ENABLE: (1, 1),
    MsgType.COMMAND_ZERO: (0, 0),
    MsgType.HEARTBEAT: (4, 4),
    MsgType.FAULT_REPORT: (6, 12),
}

MSG_TYPE_NAMES: Dict[int, str] = {int(k): k.name for k in MsgType}


def msg_type_name(msg_type: int) -> str:
    """Return the symbolic name of a message type (or 'UNKNOWN')."""
    return MSG_TYPE_NAMES.get(msg_type, "UNKNOWN")


# ============================================================================
# Error taxonomy
# ============================================================================

ERR_COBS = "cobs_decode"
ERR_OVERSIZE = "oversize_block"
ERR_TRUNCATED = "truncated"
ERR_UNTERMINATED = "unterminated"
ERR_HEADER_CRC8 = "header_crc8"
ERR_LENGTH_MISMATCH = "length_mismatch"
ERR_CRC16 = "crc16"
ERR_BAD_VERSION = "bad_version"
ERR_BAD_NODE = "bad_node_id"
ERR_BAD_MSG_TYPE = "bad_msg_type"
ERR_BAD_PAYLOAD = "bad_payload_size"

#: every error class counted by the stream parser, in report order
ERROR_CLASSES: Tuple[str, ...] = (
    ERR_CRC16, ERR_HEADER_CRC8, ERR_COBS, ERR_TRUNCATED, ERR_UNTERMINATED,
    ERR_LENGTH_MISMATCH, ERR_OVERSIZE, ERR_BAD_VERSION, ERR_BAD_NODE,
    ERR_BAD_MSG_TYPE, ERR_BAD_PAYLOAD,
)

#: error classes caused by a checksum failure on an otherwise well-framed block
CHECKSUM_ERRORS: Tuple[str, ...] = (ERR_CRC16, ERR_HEADER_CRC8)

#: error classes caused by a broken frame boundary / structure / header field
FRAMING_ERRORS: Tuple[str, ...] = (
    ERR_COBS, ERR_OVERSIZE, ERR_TRUNCATED, ERR_UNTERMINATED,
    ERR_LENGTH_MISMATCH, ERR_BAD_VERSION, ERR_BAD_NODE, ERR_BAD_MSG_TYPE,
    ERR_BAD_PAYLOAD,
)


class CobsDecodeError(ValueError):
    """Raised when a COBS block is malformed (zero code byte or overrun)."""


class FrameError(ValueError):
    """Raised when a decoded frame body fails validation."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class CanStateError(RuntimeError):
    """Raised for an operation that is illegal in the current CAN state."""


# ============================================================================
# 1. Checksums: CRC-8/SMBUS (poly 0x07) and CRC-16/CCITT-FALSE (poly 0x1021)
# ============================================================================

CRC8_POLY = 0x07
CRC8_INIT = 0x00
CRC16_POLY = 0x1021
CRC16_INIT = 0xFFFF


def _build_crc8_table(poly: int = CRC8_POLY) -> Tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
        table.append(crc)
    return tuple(table)


def _build_crc16_table(poly: int = CRC16_POLY) -> Tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ poly) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
        table.append(crc)
    return tuple(table)


CRC8_TABLE = _build_crc8_table()
CRC16_TABLE = _build_crc16_table()


def crc8_bitwise(data: bytes, init: int = CRC8_INIT) -> int:
    """CRC-8 (poly 0x07, init 0x00, no reflection, no final xor) -- bitwise."""
    crc = init
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ CRC8_POLY) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def crc8(data: bytes, init: int = CRC8_INIT) -> int:
    """CRC-8/SMBUS -- table driven, used on the hot path."""
    crc = init
    for byte in data:
        crc = CRC8_TABLE[crc ^ byte]
    return crc


def crc16_bitwise(data: bytes, init: int = CRC16_INIT) -> int:
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) -- bitwise."""
    crc = init
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ CRC16_POLY) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def crc16(data: bytes, init: int = CRC16_INIT) -> int:
    """CRC-16/CCITT-FALSE -- table driven, used on the hot path."""
    crc = init
    for byte in data:
        crc = ((crc << 8) & 0xFFFF) ^ CRC16_TABLE[(crc >> 8) ^ byte]
    return crc


# ============================================================================
# 2. COBS: Consistent Overhead Byte Stuffing
# ============================================================================

def cobs_worst_case_length(n: int) -> int:
    """Worst-case encoded length of ``n`` payload bytes (delimiter excluded)."""
    if n <= 0:
        return 0
    return n + (n // 254) + 1


def cobs_encode(data: bytes) -> bytes:
    """COBS-encode ``data`` so that the result contains no 0x00 byte.

    Reference algorithm: a code byte gives the distance to the next zero
    byte; 0xFF means "254 non-zero bytes follow and no implicit zero".
    """
    out = bytearray()
    code_index = 0
    out.append(0)
    code = 1
    for byte in data:
        if byte == 0:
            out[code_index] = code
            code_index = len(out)
            out.append(0)
            code = 1
        else:
            out.append(byte)
            code += 1
            if code == 0xFF:
                out[code_index] = 0xFF
                code_index = len(out)
                out.append(0)
                code = 1
    out[code_index] = code
    return bytes(out)


def cobs_decode(encoded: bytes) -> bytes:
    """Decode a COBS block; raise :class:`CobsDecodeError` if malformed."""
    if not encoded:
        return b""
    out = bytearray()
    i = 0
    n = len(encoded)
    while i < n:
        code = encoded[i]
        i += 1
        if code == 0:
            raise CobsDecodeError("zero code byte inside block")
        copy = code - 1
        if i + copy > n:
            raise CobsDecodeError(
                f"code byte {code} needs {copy} data bytes, only {n - i} left")
        out += encoded[i:i + copy]
        i += copy
        if code != 0xFF and i < n:
            out.append(0)
    return bytes(out)


# ============================================================================
# 3. Frame layer: encode / decode with header CRC-8 and frame CRC-16
# ============================================================================

@dataclass(frozen=True)
class Frame:
    """One decoded actuator bus frame (protocol v1)."""

    node_id: int
    msg_type: int
    seq: int
    timestamp_us: int
    payload: bytes = b""
    version: int = PROTOCOL_VERSION

    def header9(self) -> bytes:
        return HEADER_STRUCT.pack(
            self.version & 0xFF, self.node_id & 0xFF, int(self.msg_type) & 0xFF,
            self.seq & 0xFF, self.timestamp_us & 0xFFFFFFFF, len(self.payload))

    def body(self) -> bytes:
        """Frame body: 9-byte header + header_crc8 + payload + crc16 (BE)."""
        head = self.header9()
        hcrc = crc8(head)
        body_wo_crc = head + bytes((hcrc,)) + self.payload
        return body_wo_crc + crc16(body_wo_crc).to_bytes(2, "big")

    def encode(self) -> bytes:
        """Wire bytes: COBS(body) followed by the 0x00 delimiter."""
        return cobs_encode(self.body()) + b"\x00"

    @property
    def type_name(self) -> str:
        return msg_type_name(self.msg_type)


def decode_body(body: bytes) -> Frame:
    """Validate and unpack a frame body (header CRC-8, length, CRC-16, fields).

    Order of checks is deliberate: the cheap header CRC-8 filters a corrupted
    header before the length field is trusted, the frame CRC-16 is checked
    before any semantic field, and semantic errors can only be seen once both
    checksums passed.
    """
    n = len(body)
    if n < MIN_BODY_BYTES:
        raise FrameError(ERR_TRUNCATED, f"body {n} bytes < {MIN_BODY_BYTES}")
    head = body[:HEADER_FIXED_BYTES]
    if crc8(head) != body[HEADER_FIXED_BYTES]:
        raise FrameError(ERR_HEADER_CRC8,
                         f"header CRC-8 0x{crc8(head):02X} != 0x{body[HEADER_FIXED_BYTES]:02X}")
    version, node_id, msg_type, seq, ts_us, plen = HEADER_STRUCT.unpack(head)
    if plen > MAX_PAYLOAD_BYTES:
        raise FrameError(ERR_LENGTH_MISMATCH, f"payload_len {plen} > {MAX_PAYLOAD_BYTES}")
    total = FRAME_OVERHEAD_BYTES + plen
    if n != total:
        raise FrameError(ERR_LENGTH_MISMATCH, f"body is {n} bytes, header says {total}")
    rx_crc = int.from_bytes(body[total - 2:total], "big")
    calc_crc = crc16(body[:total - 2])
    if rx_crc != calc_crc:
        raise FrameError(ERR_CRC16, f"frame CRC-16 0x{calc_crc:04X} != 0x{rx_crc:04X}")
    if version != PROTOCOL_VERSION:
        raise FrameError(ERR_BAD_VERSION, f"version {version}")
    if not (1 <= node_id <= MAX_NODE_ID):
        raise FrameError(ERR_BAD_NODE, f"node_id {node_id}")
    if msg_type not in PAYLOAD_SPEC:
        raise FrameError(ERR_BAD_MSG_TYPE, f"msg_type 0x{msg_type:02X}")
    lo, hi = PAYLOAD_SPEC[msg_type]
    if not (lo <= plen <= hi):
        raise FrameError(ERR_BAD_PAYLOAD,
                         f"msg_type {msg_type_name(msg_type)} payload {plen} not in [{lo}, {hi}]")
    return Frame(node_id=node_id, msg_type=msg_type, seq=seq, timestamp_us=ts_us,
                 payload=body[HEADER_BYTES:HEADER_BYTES + plen], version=version)


# ============================================================================
# 4. Stream parser: delimiter framing, COBS decode, error counters
# ============================================================================

class StreamParser:
    """Incremental byte-stream parser (delimiter = 0x00).

    ``feed(chunk, arrival_us)`` accepts bytes split at arbitrary boundaries and
    returns ``(Frame, arrival_us)`` tuples completed by this chunk.  Every
    malformed block is attributed to one of :data:`ERROR_CLASSES`; decoding
    then continues with the next byte after the delimiter, so a single bad
    block never loses the rest of the stream.
    """

    def __init__(self, max_block_bytes: int = MAX_BLOCK_BYTES) -> None:
        self.max_block_bytes = max_block_bytes
        self._buf = bytearray()
        self.errors: Dict[str, int] = {code: 0 for code in ERROR_CLASSES}
        self.idle_delimiters = 0
        self.blocks_seen = 0
        self.frames_ok = 0
        self.bytes_in = 0
        self.bytes_discarded = 0

    @property
    def errors_total(self) -> int:
        return sum(self.errors.values())

    def _process_block(self, block: bytes, arrival_us: int,
                       out: List[Tuple[Frame, int]]) -> None:
        if len(block) == 0:
            self.idle_delimiters += 1
            return
        self.blocks_seen += 1
        if len(block) > self.max_block_bytes:
            self.errors[ERR_OVERSIZE] += 1
            self.bytes_discarded += len(block)
            return
        try:
            body = cobs_decode(block)
        except CobsDecodeError:
            self.errors[ERR_COBS] += 1
            self.bytes_discarded += len(block)
            return
        try:
            frame = decode_body(body)
        except FrameError as exc:
            self.errors[exc.code] += 1
            self.bytes_discarded += len(block)
            return
        self.frames_ok += 1
        out.append((frame, arrival_us))

    def feed(self, chunk: bytes, arrival_us: int = 0) -> List[Tuple[Frame, int]]:
        out: List[Tuple[Frame, int]] = []
        if not chunk:
            return out
        self.bytes_in += len(chunk)
        self._buf.extend(chunk)
        while True:
            idx = self._buf.find(DELIMITER)
            if idx < 0:
                break
            block = bytes(self._buf[:idx])
            del self._buf[:idx + 1]
            self._process_block(block, arrival_us, out)
        # runaway block without a delimiter: drop it and count it once
        if len(self._buf) > self.max_block_bytes:
            self.errors[ERR_OVERSIZE] += 1
            self.blocks_seen += 1
            self.bytes_discarded += len(self._buf)
            self._buf.clear()
        return out

    def flush(self) -> None:
        """End of stream: any unterminated leftover block is an error."""
        if len(self._buf) > 0:
            self.errors[ERR_UNTERMINATED] += 1
            self.blocks_seen += 1
            self.bytes_discarded += len(self._buf)
            self._buf.clear()


# ============================================================================
# 5. CAN error-counter confinement state machine (ISO 11898-1)
# ============================================================================

CAN_ERROR_WARNING_THRESHOLD = 96
CAN_ERROR_PASSIVE_THRESHOLD = 128
CAN_BUS_OFF_THRESHOLD = 256
CAN_TEC_STEP = 8
CAN_REC_STEP = 1
BUS_OFF_RECOVERY_OCCURRENCES = 128
BUS_OFF_RECOVERY_BITS = 11
REC_OFF_TEC = False


class BusState(Enum):
    ERROR_ACTIVE = "ERROR_ACTIVE"
    ERROR_PASSIVE = "ERROR_PASSIVE"
    BUS_OFF = "BUS_OFF"


@dataclass(frozen=True)
class CanTransition:
    """One logged state transition of a CAN controller."""

    t_us: int
    node_id: int
    state_from: BusState
    state_to: BusState
    tec: int
    rec: int
    cause: str


class CanErrorCounter:
    """ISO 11898-1 error-counter and bus-off confinement model.

    Rules implemented (per node controller):

    * transmit error  -> ``TEC += 8``
    * receive error   -> ``REC += 1``
    * successful tx/rx -> the respective counter ``-= 1`` (floor 0)
    * ``TEC >= 128`` or ``REC >= 128`` -> ``ERROR_PASSIVE``
    * ``TEC >= 256`` -> ``BUS_OFF`` (receive errors alone can never do this)
    * ``ERROR_PASSIVE -> ERROR_ACTIVE`` once both counters are back <= 127
    * while ``BUS_OFF`` the controller may not transmit; it returns to
      ``ERROR_ACTIVE`` with both counters reset to 0 only after 128
      occurrences of 11 consecutive recessive bits on the bus
      (``recessive_bits`` / ``dominant_bit`` model the bit stream).

    Every state change is appended to ``history`` with its timestamp.
    """

    def __init__(self, node_id: int) -> None:
        self.node_id = node_id
        self.tec = 0
        self.rec = 0
        self.state = BusState.ERROR_ACTIVE
        self.history: List[CanTransition] = []
        self.recovery_occurrences = 0
        self._partial_bits = 0
        self.max_tec = 0
        self.max_rec = 0
        self.tx_errors = 0
        self.rx_errors = 0
        self.tx_successes = 0
        self.rx_successes = 0

    # -- derived flags ------------------------------------------------------
    @property
    def warning(self) -> bool:
        """CAN error-warning flag: either counter at or above 96."""
        return self.tec >= CAN_ERROR_WARNING_THRESHOLD or self.rec >= CAN_ERROR_WARNING_THRESHOLD

    def expected_state(self) -> BusState:
        """State implied by the current counters (invariant used in tests)."""
        if self.tec >= CAN_BUS_OFF_THRESHOLD:
            return BusState.BUS_OFF
        if self.tec >= CAN_ERROR_PASSIVE_THRESHOLD or self.rec >= CAN_ERROR_PASSIVE_THRESHOLD:
            return BusState.ERROR_PASSIVE
        return BusState.ERROR_ACTIVE

    # -- internals ----------------------------------------------------------
    def _log(self, t_us: int, from_state: BusState, to_state: BusState, cause: str) -> None:
        if from_state is not to_state:
            self.state = to_state
            self.history.append(CanTransition(t_us, self.node_id, from_state, to_state,
                                              self.tec, self.rec, cause))

    def _evaluate(self, t_us: int, cause: str) -> None:
        target = self.expected_state()
        if target is not self.state:
            self._log(t_us, self.state, target, cause)

    def _require_not_bus_off(self, what: str) -> None:
        if self.state is BusState.BUS_OFF:
            raise CanStateError(
                f"node {self.node_id}: {what} is impossible in BUS_OFF")

    # -- bus events ---------------------------------------------------------
    def transmit_error(self, t_us: int) -> None:
        self._require_not_bus_off("transmit_error")
        self.tx_errors += 1
        prev = self.tec
        self.tec = min(CAN_BUS_OFF_THRESHOLD, self.tec + CAN_TEC_STEP)
        self.max_tec = max(self.max_tec, self.tec)
        cause = f"transmit_error (TEC {prev} -> {self.tec})"
        if self.expected_state() is BusState.BUS_OFF and self.state is not BusState.BUS_OFF:
            self.recovery_occurrences = 0
            self._partial_bits = 0
            cause += f": TEC reached {CAN_BUS_OFF_THRESHOLD} -> BUS_OFF"
        self._evaluate(t_us, cause)

    def receive_error(self, t_us: int) -> None:
        self._require_not_bus_off("receive_error")
        self.rx_errors += 1
        prev = self.rec
        self.rec = min(255, self.rec + CAN_REC_STEP)
        self.max_rec = max(self.max_rec, self.rec)
        self._evaluate(t_us, f"receive_error (REC {prev} -> {self.rec})")

    def transmit_success(self, t_us: int) -> None:
        self._require_not_bus_off("transmit_success")
        self.tx_successes += 1
        prev = self.tec
        self.tec = max(0, self.tec - 1)
        self._evaluate(t_us, f"transmit_success (TEC {prev} -> {self.tec})")

    def receive_success(self, t_us: int) -> None:
        self._require_not_bus_off("receive_success")
        self.rx_successes += 1
        prev = self.rec
        self.rec = max(0, self.rec - 1)
        self._evaluate(t_us, f"receive_success (REC {prev} -> {self.rec})")

    def recessive_bits(self, n_bits: int, t_us: int) -> bool:
        """Offer ``n_bits`` recessive bits while BUS_OFF.

        Every completed run of 11 consecutive recessive bits counts as one
        recovery occurrence; the 128th occurrence resets both counters and
        returns the controller to ERROR_ACTIVE.  Returns True on recovery.
        """
        if self.state is not BusState.BUS_OFF:
            raise CanStateError(
                f"node {self.node_id}: recessive_bits only valid in BUS_OFF")
        self._partial_bits += n_bits
        while self._partial_bits >= BUS_OFF_RECOVERY_BITS and self.state is BusState.BUS_OFF:
            self._partial_bits -= BUS_OFF_RECOVERY_BITS
            self.recovery_occurrences += 1
            if self.recovery_occurrences >= BUS_OFF_RECOVERY_OCCURRENCES:
                from_state = self.state
                self.tec = 0
                self.rec = 0
                self._partial_bits = 0
                self.recovery_occurrences = 0
                self._log(t_us, from_state, BusState.ERROR_ACTIVE,
                          "bus-off recovery complete (128 x 11 consecutive recessive bits)")
                return True
        return False

    def dominant_bit(self, t_us: int) -> None:
        """A dominant bit interrupts the current 11-bit recessive run."""
        if self.state is not BusState.BUS_OFF:
            raise CanStateError(
                f"node {self.node_id}: dominant_bit only valid in BUS_OFF")
        self._partial_bits = 0

    def final_view(self) -> Dict[str, object]:
        return {
            "state": self.state.value,
            "tec": self.tec,
            "rec": self.rec,
            "warning": self.warning,
            "max_tec": self.max_tec,
            "max_rec": self.max_rec,
            "tx_errors": self.tx_errors,
            "rx_errors": self.rx_errors,
            "recovery_occurrences": self.recovery_occurrences,
        }


# ============================================================================
# 6. Telemetry logger: latency, jitter, loss, bus load, offline detection
# ============================================================================

DEFAULT_PERIOD_US = 1000        # 1 kHz telemetry
DEFAULT_TIMEOUT_US = 50_000     # node declared offline after 50 missed frames
DEFAULT_BITRATE_BPS = 1_000_000
WIRE_BITS_PER_FRAME = 111       # classic CAN 2.0A data frame, 8 data bytes, incl. IFS
ERROR_FRAME_BITS = 14           # 6-bit active error flag + 8-bit error delimiter
LATENCY_SPIKE_US = 1500         # frames above this one-way latency count as spikes
BUS_LOAD_LIMIT = 0.80           # design limit for bus utilisation


def _percentile(sorted_vals: Sequence[int], p: float) -> float:
    """Linear-interpolation percentile of an already sorted sequence."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    rank = (n - 1) * (p / 100.0)
    lo = int(math.floor(rank))
    hi = min(n - 1, lo + 1)
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


@dataclass(frozen=True)
class LatencyStats:
    """One-way latency and jitter statistics (microseconds)."""

    count: int = 0
    mean_us: float = 0.0
    min_us: int = 0
    max_us: int = 0
    p50_us: float = 0.0
    p95_us: float = 0.0
    p99_us: float = 0.0
    mean_abs_delta_us: float = 0.0
    p95_abs_delta_us: float = 0.0
    rfc3550_jitter_us: float = 0.0


def latency_stats(latencies: Sequence[int]) -> LatencyStats:
    """Compute mean, p50/p95/p99, max and jitter from a latency sequence."""
    n = len(latencies)
    if n == 0:
        return LatencyStats()
    ordered = sorted(latencies)
    deltas = [abs(latencies[i] - latencies[i - 1]) for i in range(1, n)]
    delta_sorted = sorted(deltas)
    jitter = 0.0                      # RFC 3550 A.8 interarrival jitter estimator
    for d in deltas:
        jitter += (d - jitter) / 16.0
    return LatencyStats(
        count=n,
        mean_us=sum(ordered) / n,
        min_us=ordered[0],
        max_us=ordered[-1],
        p50_us=_percentile(ordered, 50.0),
        p95_us=_percentile(ordered, 95.0),
        p99_us=_percentile(ordered, 99.0),
        mean_abs_delta_us=(sum(deltas) / len(deltas)) if deltas else 0.0,
        p95_abs_delta_us=_percentile(delta_sorted, 95.0) if deltas else 0.0,
        rfc3550_jitter_us=jitter,
    )


@dataclass(frozen=True)
class OfflineEvent:
    """A silent interval of one node, detected by the offline timeout."""

    node_id: int
    last_frame_us: int        # arrival time of the last frame before the silence
    detected_us: int          # when the timeout fired (last_frame_us + timeout)
    end_us: int               # end of the silence (first frame after it, or end of capture)
    ongoing: bool             # True if the node was still silent at the end
    missed_frames: int        # period-based estimate of frames not received

    @property
    def duration_us(self) -> int:
        return self.end_us - self.last_frame_us


@dataclass(frozen=True)
class BusOffEvent:
    """One BUS_OFF episode found in a controller's transition history."""

    node_id: int
    enter_us: int
    recover_us: Optional[int]

    @property
    def downtime_us(self) -> Optional[int]:
        return None if self.recover_us is None else self.recover_us - self.enter_us


@dataclass
class NodeStats:
    """Per-node counters and latency statistics produced by the logger."""

    node_id: int
    frames: int
    lost_gap: int
    lost_trailing: int
    duplicates: int
    reordered: int
    gap_events: int
    max_gap: int
    spike_frames: int
    first_arrival_us: Optional[int]
    last_arrival_us: Optional[int]
    last_timestamp_us: Optional[int]
    latency: LatencyStats
    wire_share: float
    never_seen: bool

    @property
    def lost(self) -> int:
        return self.lost_gap + self.lost_trailing

    @property
    def expected(self) -> int:
        return self.frames + self.lost

    @property
    def loss_rate(self) -> float:
        return self.lost / self.expected if self.expected else 0.0

    @property
    def gap_loss_rate(self) -> float:
        denom = self.frames + self.lost_gap
        return self.lost_gap / denom if denom else 0.0


@dataclass
class BusSnapshot:
    """Everything the diagnosis engine needs from one capture."""

    duration_us: int
    period_us: int
    timeout_us: int
    bitrate_bps: int
    frames_ok: int
    errors: Dict[str, int]
    errors_total: int
    idle_delimiters: int
    blocks_seen: int
    bytes_in: int
    bytes_discarded: int
    nodes: Dict[int, NodeStats]
    offline_events: List[OfflineEvent]
    latency: LatencyStats
    total_expected: int
    total_lost_gap: int
    total_lost_trailing: int
    total_lost: int
    loss_rate: float
    error_rate: float
    wire_bits: int
    bus_load: float
    can_final: Dict[int, Dict[str, object]]
    can_history: Dict[int, List[CanTransition]]
    bus_off_events: List[BusOffEvent]
    unknown_node_frames: int
    duplicates_total: int

    @property
    def checksum_errors(self) -> int:
        return sum(self.errors.get(k, 0) for k in CHECKSUM_ERRORS)

    @property
    def framing_errors(self) -> int:
        return sum(self.errors.get(k, 0) for k in FRAMING_ERRORS)


@dataclass
class _Accum:
    node_id: int
    frames: int = 0
    lost_gap: int = 0
    lost_trailing: int = 0
    duplicates: int = 0
    reordered: int = 0
    gap_events: int = 0
    max_gap: int = 0
    spike_frames: int = 0
    first_arrival_us: Optional[int] = None
    last_arrival_us: Optional[int] = None
    last_timestamp_us: Optional[int] = None
    last_seq: Optional[int] = None
    latencies: List[int] = field(default_factory=list)


class TelemetryLogger:
    """Stream parser + bus health diagnostics for a periodic telemetry bus.

    Feed the raw wire bytes with ``feed(chunk, arrival_us)`` in the order
    they reach the logger; call ``snapshot(end_us)`` at the end of the
    capture.  Latency is ``arrival_us - frame.timestamp_us`` (the sender and
    logger timebases are assumed aligned to well within one sample period).
    """

    def __init__(self, node_ids: Sequence[int], period_us: int = DEFAULT_PERIOD_US,
                 timeout_us: int = DEFAULT_TIMEOUT_US,
                 bitrate_bps: int = DEFAULT_BITRATE_BPS,
                 wire_bits_per_frame: int = WIRE_BITS_PER_FRAME,
                 error_frame_bits: int = ERROR_FRAME_BITS,
                 max_block_bytes: int = MAX_BLOCK_BYTES,
                 latency_spike_us: int = LATENCY_SPIKE_US) -> None:
        self.node_ids = tuple(node_ids)
        self.period_us = period_us
        self.timeout_us = timeout_us
        self.bitrate_bps = bitrate_bps
        self.wire_bits_per_frame = wire_bits_per_frame
        self.error_frame_bits = error_frame_bits
        self.latency_spike_us = latency_spike_us
        self.parser = StreamParser(max_block_bytes=max_block_bytes)
        self._acc: Dict[int, _Accum] = {n: _Accum(n) for n in self.node_ids}
        self._offline: List[OfflineEvent] = []
        self._can: Dict[int, CanErrorCounter] = {}
        self.frames_ok = 0
        self.duplicates_total = 0
        self.unknown_node_frames = 0
        self.max_arrival_us = 0

    def attach_controller(self, controller: CanErrorCounter) -> None:
        """Register the CAN error-counter model of one node."""
        self._can[controller.node_id] = controller

    def feed(self, chunk: bytes, arrival_us: int) -> List[Frame]:
        delivered: List[Frame] = []
        for frame, arr in self.parser.feed(chunk, arrival_us):
            self._account(frame, arr)
            delivered.append(frame)
        return delivered

    def _account(self, frame: Frame, arrival_us: int) -> None:
        self.frames_ok += 1
        if arrival_us > self.max_arrival_us:
            self.max_arrival_us = arrival_us
        acc = self._acc.get(frame.node_id)
        if acc is None:
            self.unknown_node_frames += 1
            return
        # a silence longer than the timeout ended with this frame
        if (acc.last_arrival_us is not None
                and arrival_us - acc.last_arrival_us > self.timeout_us):
            missed = max(0, (frame.timestamp_us - acc.last_timestamp_us) // self.period_us - 1)
            self._offline.append(OfflineEvent(
                acc.node_id, acc.last_arrival_us, acc.last_arrival_us + self.timeout_us,
                arrival_us, False, missed))
        latency = arrival_us - frame.timestamp_us
        if acc.first_arrival_us is None:
            acc.first_arrival_us = arrival_us
        acc.last_arrival_us = arrival_us
        acc.last_timestamp_us = frame.timestamp_us
        if acc.last_seq is None:
            acc.last_seq = frame.seq
        else:
            gap = (frame.seq - acc.last_seq) & 0xFF
            if gap == 0:                                   # duplicate sequence number
                acc.duplicates += 1
                self.duplicates_total += 1
                return
            if gap > 128:                                  # very late / out-of-order frame
                acc.reordered += 1
                acc.frames += 1
                acc.latencies.append(latency)
                if latency > self.latency_spike_us:
                    acc.spike_frames += 1
                return
            if gap > 1:                                    # missing sequence numbers
                lost = gap - 1
                acc.lost_gap += lost
                acc.gap_events += 1
                acc.max_gap = max(acc.max_gap, lost)
            acc.last_seq = frame.seq
        acc.frames += 1
        acc.latencies.append(latency)
        if latency > self.latency_spike_us:
            acc.spike_frames += 1

    def snapshot(self, end_us: int) -> BusSnapshot:
        """Close the capture at ``end_us`` and build the bus snapshot."""
        self.parser.flush()
        for node, acc in self._acc.items():
            if acc.last_arrival_us is None:
                continue
            if end_us - acc.last_arrival_us > self.timeout_us:
                missed = max(0, (end_us - acc.last_timestamp_us) // self.period_us - 1)
                acc.lost_trailing = missed
                self._offline.append(OfflineEvent(
                    node, acc.last_arrival_us, acc.last_arrival_us + self.timeout_us,
                    end_us, True, missed))

        errors = dict(self.parser.errors)
        errors_total = self.parser.errors_total
        wire_bits = ((self.frames_ok + errors_total) * self.wire_bits_per_frame
                     + errors_total * self.error_frame_bits)
        duration_s = end_us / 1_000_000.0
        bus_load = wire_bits / (self.bitrate_bps * duration_s) if duration_s > 0 else 0.0

        all_latencies: List[int] = []
        nodes: Dict[int, NodeStats] = {}
        for node in self.node_ids:
            acc = self._acc[node]
            all_latencies.extend(acc.latencies)
            nodes[node] = NodeStats(
                node_id=node, frames=acc.frames, lost_gap=acc.lost_gap,
                lost_trailing=acc.lost_trailing, duplicates=acc.duplicates,
                reordered=acc.reordered, gap_events=acc.gap_events,
                max_gap=acc.max_gap, spike_frames=acc.spike_frames,
                first_arrival_us=acc.first_arrival_us,
                last_arrival_us=acc.last_arrival_us,
                last_timestamp_us=acc.last_timestamp_us,
                latency=latency_stats(acc.latencies),
                wire_share=(acc.frames * self.wire_bits_per_frame / wire_bits) if wire_bits else 0.0,
                never_seen=(acc.frames == 0 and acc.last_arrival_us is None),
            )

        total_expected = sum(ns.expected for ns in nodes.values())
        total_lost_gap = sum(ns.lost_gap for ns in nodes.values())
        total_lost_trailing = sum(ns.lost_trailing for ns in nodes.values())
        total_lost = total_lost_gap + total_lost_trailing

        can_final = {n: c.final_view() for n, c in self._can.items()}
        can_history = {n: list(c.history) for n, c in self._can.items()}
        bus_off_events: List[BusOffEvent] = []
        for node, hist in can_history.items():
            entered: Optional[int] = None
            for tr in hist:
                if tr.state_to is BusState.BUS_OFF:
                    entered = tr.t_us
                elif entered is not None and tr.state_to is BusState.ERROR_ACTIVE and "recovery" in tr.cause:
                    bus_off_events.append(BusOffEvent(node, entered, tr.t_us))
                    entered = None
            if entered is not None:
                bus_off_events.append(BusOffEvent(node, entered, None))
        bus_off_events.sort(key=lambda e: (e.enter_us, e.node_id))

        return BusSnapshot(
            duration_us=end_us,
            period_us=self.period_us,
            timeout_us=self.timeout_us,
            bitrate_bps=self.bitrate_bps,
            frames_ok=self.frames_ok,
            errors=errors,
            errors_total=errors_total,
            idle_delimiters=self.parser.idle_delimiters,
            blocks_seen=self.parser.blocks_seen,
            bytes_in=self.parser.bytes_in,
            bytes_discarded=self.parser.bytes_discarded,
            nodes=nodes,
            offline_events=sorted(self._offline, key=lambda e: (e.detected_us, e.node_id)),
            latency=latency_stats(all_latencies),
            total_expected=total_expected,
            total_lost_gap=total_lost_gap,
            total_lost_trailing=total_lost_trailing,
            total_lost=total_lost,
            loss_rate=(total_lost / total_expected) if total_expected else 0.0,
            error_rate=(errors_total / (self.frames_ok + errors_total)) if (self.frames_ok + errors_total) else 0.0,
            wire_bits=wire_bits,
            bus_load=bus_load,
            can_final=can_final,
            can_history=can_history,
            bus_off_events=bus_off_events,
            unknown_node_frames=self.unknown_node_frames,
            duplicates_total=self.duplicates_total,
        )


# ============================================================================
# 7. Automated field troubleshooting report (FSE / FAE diagnosis engine)
# ============================================================================

@dataclass(frozen=True)
class Finding:
    """One ranked root-cause candidate produced by :func:`diagnose`."""

    rule: str
    title: str
    score: float
    evidence: str
    actions: Tuple[str, ...]
    nodes: Tuple[int, ...] = ()


@dataclass
class TroubleshootingReport:
    """Output of :func:`diagnose`: severity, ranked findings and notes."""

    severity: str
    headline: str
    findings: List[Finding]
    notes: List[str]

    @property
    def primary(self) -> Optional[Finding]:
        return self.findings[0] if self.findings else None

    @property
    def rule_ids(self) -> Tuple[str, ...]:
        return tuple(f.rule for f in self.findings)


ACTION_LIBRARY: Dict[str, Tuple[str, ...]] = {
    "healthy": (
        "No corrective action required: keep the periodic health check running and the bus load below the 80 % design limit.",
        "Archive this capture as the baseline (latency p50/p99, jitter) to compare against after any harness or firmware change.",
    ),
    "no_traffic": (
        "Check the 48 V bus supply and the node power LEDs: no node answered on the bus.",
        "With power off measure CAN_H-CAN_L: about 60 ohm means both 120 ohm terminators are present; 120 ohm means one is missing; open means a break.",
        "Verify the logger is on the right interface and bitrate (1 Mbit/s) and that a known-good node produces the same result.",
        "Check the trunk connector between the drive and the first node and measure continuity of CAN_H and CAN_L.",
    ),
    "bus_off": (
        "Inspect the affected node's branch cable and connector first: a CAN_H/CAN_L short to GND or 48 V, a swapped pin or a bent crimp is the usual cause of repeated transmit errors.",
        "Power the node off and measure CAN_H and CAN_L to GND and to each other at the node connector (about 2.5 V idle on both; neither shorted to 0 V or the 48 V rail).",
        "Keep stubs at the node shorter than 0.3 m and make sure the node is not wired past the 120 ohm terminator.",
        "After the fault is cleared, power-cycle the node (or wait for the 128 x 11 recessive-bit bus-off recovery) and confirm TEC/REC return to 0.",
        "Check the node's transceiver supply (3.3 V/5 V) and its error LED / fault bit before re-enabling the joint.",
    ),
    "passive": (
        "The node is still on the bus but error-passive: check its connector pins and terminator position before the counter reaches 256 (BUS_OFF).",
        "Measure the differential signal and the common-mode level at the node with the oscilloscope while telemetry is running.",
        "Check that the node's power supply does not sag under load and that its transceiver is not running hot.",
    ),
    "offline": (
        "Check the silent node's connector first: unseated plug, bent pin, pulled crimp or broken conductor in the branch cable.",
        "Reseat the connector and wiggle the cable while watching the live telemetry counter: an intermittent contact shows up as sequence gaps before the node disappears again.",
        "Measure the node's supply voltage and power LED; a node that lost power looks identical on the bus (it stops transmitting).",
        "Swap the node's branch cable or the node itself with a known-good one to separate harness from controller, and check CAN_H-CAN_L continuity of that branch.",
    ),
    "emi": (
        "Verify the 120 ohm termination resistor at both physical ends of the trunk (60 ohm across CAN_H-CAN_L with power off); a missing terminator doubles edges and raises CRC errors.",
        "Check the shield: 360-degree gland termination at the drive-side entry and single-point ground; do not leave a floating shield stub at the node end.",
        "Separate the motor-phase and brake harness from the CAN/telemetry harness (>= 50 mm, cross at 90 degrees) and keep them in separate conduits.",
        "Measure CAN_H/CAN_L ringing and common-mode noise at the affected node with an oscilloscope, triggered on the 1 kHz telemetry frame.",
        "Check the ground potential difference between the drive and the joint controller (< 1 V); fit a common-mode choke or isolated transceiver if it is larger.",
    ),
    "framing": (
        "Confirm that bitrate and sample point are identical on every node and the logger (1 Mbit/s, sample point 80 %).",
        "Check the node firmware: no 0x00 may appear inside a COBS block (every block must end with its delimiter) and the length field must match the payload.",
        "Check the receiver FIFO/DMA watermark for overrun: a dropped byte turns into a truncated or merged block under burst load.",
        "Inspect the connector and pin crimp of the branch where corrupt blocks cluster; an intermittent contact cuts a frame mid-transmission.",
        "Dump the raw block in hex around the first failure (parser.bytes_discarded) to see which error class precedes it.",
    ),
    "loss": (
        "Find the node(s) that lose sequence numbers and inspect their connectors and crimps (contact resistance, pin retention, strain relief).",
        "Check the node reset / supply-dip log: a brown-out reset loses frames without any bus error.",
        "Check the host/logger scheduling: a logger thread that misses its deadline drops frames in its ring buffer (real-time priority, larger ring).",
        "Confirm the bus load stays below the 80 % design limit; arbitration starvation at high load delays and eventually drops frames.",
        "If one node loses bursts at a fixed period, look at that node's firmware loop (telemetry task blocked by a slower task).",
    ),
    "latency": (
        "Identify the node(s) with latency spikes and check whether they coincide with frame loss, retransmission (TEC/REC) or high bus load.",
        "Give the telemetry frame a higher CAN priority (lower identifier) or stagger the node phases so frames do not queue behind each other.",
        "Check the logger thread priority and receive timestamping: a host scheduling stall shows up as spikes on every node at once.",
        "Reduce the telemetry rate or move to CAN-FD / a higher bitrate if the spikes scale with bus load.",
        "If the spikes are periodic, correlate them with motor-current changes (EMI-induced retransmission) and re-check shield and termination.",
    ),
    "load": (
        "Bus utilisation is above the 80 % design limit: reduce the telemetry rate, aggregate frames, or move to a higher bitrate / CAN-FD.",
        "Recompute the utilisation with the measured frame size (111 bits per classic CAN data frame) and leave at least 20 % slack for retransmission.",
    ),
}


def _node_list(nodes: Sequence[int]) -> str:
    return ", ".join(str(n) for n in nodes)


def diagnose(snap: BusSnapshot) -> TroubleshootingReport:
    """Rank root-cause candidates for one capture and attach evidence/actions."""
    findings: List[Finding] = []
    notes: List[str] = []
    err = snap.errors
    crc_err = sum(err.get(k, 0) for k in CHECKSUM_ERRORS)
    framing_err = sum(err.get(k, 0) for k in FRAMING_ERRORS)
    total_blocks = snap.frames_ok + snap.errors_total
    crc_rate = crc_err / total_blocks if total_blocks else 0.0
    framing_rate = framing_err / total_blocks if total_blocks else 0.0

    alive_nodes = sorted(n for n, ns in snap.nodes.items() if ns.frames > 0)
    never_nodes = sorted(n for n, ns in snap.nodes.items() if ns.never_seen)
    ongoing_offline = [e for e in snap.offline_events if e.ongoing]
    resumed_offline = [e for e in snap.offline_events if not e.ongoing]

    # -- R1: no traffic at all --------------------------------------------
    if snap.frames_ok == 0:
        findings.append(Finding(
            rule="NO_TRAFFIC",
            title="No valid frames decoded on the bus",
            score=100.0,
            evidence=(f"0 frames decoded from {snap.blocks_seen} block(s); "
                      f"error blocks: {snap.errors_total}; never heard: node(s) "
                      f"{_node_list(never_nodes) or 'n/a'}"),
            actions=ACTION_LIBRARY["no_traffic"],
            nodes=tuple(never_nodes),
        ))

    # -- R2: BUS_OFF episodes (current or recovered) ------------------------
    for ev in snap.bus_off_events:
        hist = snap.can_history.get(ev.node_id, [])
        hist_txt = "; ".join(
            f"{t.state_from.value}->{t.state_to.value} at {t.t_us / 1e6:.3f} s "
            f"(TEC {t.tec}, REC {t.rec})" for t in hist)
        if ev.recover_us is None:
            score = 98.0
            outcome = f"still BUS_OFF at the end of the capture ({(snap.duration_us - ev.enter_us) / 1000:.1f} ms and counting)"
        else:
            score = 90.0
            outcome = f"recovered after {ev.downtime_us / 1000:.2f} ms at {ev.recover_us / 1e6:.3f} s"
        findings.append(Finding(
            rule="BUS_OFF",
            title=f"CAN controller BUS_OFF on node {ev.node_id} at {ev.enter_us / 1e6:.3f} s, {outcome}",
            score=score,
            evidence=("controller history: " + hist_txt
                      + f"; node {ev.node_id} transmitted nothing meanwhile and lost "
                      + f"{snap.nodes[ev.node_id].lost_gap if ev.node_id in snap.nodes else 0} frames"
                      + " (sequence gap); the other nodes kept delivering"),
            actions=ACTION_LIBRARY["bus_off"],
            nodes=(ev.node_id,),
        ))

    # -- R3: currently error-passive ---------------------------------------
    passive_nodes = sorted(n for n, v in snap.can_final.items()
                           if v.get("state") == BusState.ERROR_PASSIVE.value)
    bus_off_nodes = {e.node_id for e in snap.bus_off_events}
    passive_only = [n for n in passive_nodes if n not in bus_off_nodes]
    if passive_only:
        detail = "; ".join(
            f"node {n}: TEC {snap.can_final[n]['tec']}, REC {snap.can_final[n]['rec']}, "
            f"tx errors {snap.can_final[n]['tx_errors']}, rx errors {snap.can_final[n]['rx_errors']}"
            for n in passive_only)
        findings.append(Finding(
            rule="ERROR_PASSIVE",
            title=f"CAN controller ERROR_PASSIVE on node(s) {_node_list(passive_only)}",
            score=72.0,
            evidence=detail + " (one counter is >= 128; another 256/8 tx errors would reach BUS_OFF)",
            actions=ACTION_LIBRARY["passive"],
            nodes=tuple(passive_only),
        ))

    # -- R4: nodes offline (timeout) ----------------------------------------
    if (ongoing_offline or resumed_offline) and snap.frames_ok > 0:
        parts = []
        for e in ongoing_offline:
            parts.append(
                f"node {e.node_id}: last frame {e.last_frame_us / 1e6:.3f} s, timeout fired "
                f"{e.detected_us / 1e6:.3f} s, silent to the end of capture "
                f"({e.duration_us / 1000:.1f} ms, about {e.missed_frames} frames missed)")
        for e in resumed_offline:
            parts.append(
                f"node {e.node_id}: silent {e.last_frame_us / 1e6:.3f} - {e.end_us / 1e6:.3f} s "
                f"({e.duration_us / 1000:.1f} ms, about {e.missed_frames} frames missed) then resumed")
        off_nodes = tuple(sorted({e.node_id for e in ongoing_offline + resumed_offline}))
        others = [n for n in alive_nodes if n not in off_nodes]
        score = 88.0 if ongoing_offline else 76.0
        findings.append(Finding(
            rule="NODE_OFFLINE",
            title=("Node " + _node_list(off_nodes) + " offline: silent for "
                   + f"{max(e.duration_us for e in ongoing_offline + resumed_offline) / 1000:.1f} ms "
                   + f"while {len(others)} other node(s) keep delivering"),
            score=score,
            evidence=("; ".join(parts)
                      + f"; remaining node(s) {_node_list(others)}: 0 errors, "
                      + f"{sum(snap.nodes[n].lost_gap for n in others)} lost frames"),
            actions=ACTION_LIBRARY["offline"],
            nodes=off_nodes,
        ))

    # -- R5: checksum failures -> EMI / signal integrity --------------------
    if crc_err > 0 and crc_err >= framing_err and snap.frames_ok > 0:
        score = min(95.0, 40.0 + 12.0 * math.log10(1.0 + 10.0 * crc_err))
        gap_nodes = [(n, ns.lost_gap) for n, ns in sorted(snap.nodes.items()) if ns.lost_gap > 0]
        gap_txt = (", ".join(f"node {n}: {k}" for n, k in gap_nodes) if gap_nodes else "none")
        findings.append(Finding(
            rule="EMI_CRC",
            title=(f"EMI / signal-integrity bit flips: {crc_err} CRC-rejected blocks "
                   f"({100.0 * crc_rate:.3f} % of frames, 1 in {1 / crc_rate:,.0f})"),
            score=score,
            evidence=(f"frame CRC-16 failures {err.get(ERR_CRC16, 0)}, header CRC-8 failures "
                      f"{err.get(ERR_HEADER_CRC8, 0)}, COBS/framing errors {framing_err}; every "
                      f"corrupted block was rejected before delivery (0 corrupted frames "
                      f"accepted); sequence gaps per node: {gap_txt}"),
            actions=ACTION_LIBRARY["emi"],
        ))

    # -- R6: COBS / framing corruption --------------------------------------
    if framing_err > 0:
        score = min(95.0, 40.0 + 12.0 * math.log10(1.0 + 10.0 * framing_err))
        parts = ", ".join(f"{k}={err[k]}" for k in ERROR_CLASSES if err.get(k, 0) and k in FRAMING_ERRORS)
        findings.append(Finding(
            rule="FRAMING",
            title=(f"COBS / framing corruption: {framing_err} malformed blocks "
                   f"({100.0 * framing_rate:.3f} %, 1 in {1 / framing_rate:,.0f} frames)"),
            score=score,
            evidence=(f"{parts}; delimiter (0x00) contamination, truncated or merged frames, "
                      f"a wrong length field and oversize blocks all land here; the parser "
                      f"resynchronised on the next delimiter after every bad block; "
                      f"checksum failures seen on well-framed blocks: {crc_err}"),
            actions=ACTION_LIBRARY["framing"],
        ))

    # -- R7: sequence-gap packet loss ---------------------------------------
    gap_loss = snap.total_lost_gap
    gap_rate = gap_loss / (snap.frames_ok + gap_loss) if (snap.frames_ok + gap_loss) else 0.0
    unexplained = max(0, gap_loss - crc_err - framing_err)
    if unexplained > 0 and snap.frames_ok > 0 and (gap_loss >= 3 or gap_rate >= 0.0005):
        score = min(93.0, 40.0 + 15.0 * math.log10(1.0 + gap_loss))
        lossy = [(n, ns) for n, ns in sorted(snap.nodes.items()) if ns.lost_gap > 0]
        per_node = ", ".join(
            f"node {n}: {ns.lost_gap} ({100.0 * ns.gap_loss_rate:.2f} %, max burst {ns.max_gap})"
            for n, ns in sorted(lossy, key=lambda kv: -kv[1].lost_gap))
        if crc_err + framing_err > 0:
            tail = (f"{crc_err} checksum-rejected + {framing_err} framing-corrupted blocks explain "
                    f"part of the gaps; {unexplained} frames vanished without any block reaching the "
                    f"logger (connector chatter, node reset, or a dropped transmit slot)")
        else:
            tail = ("no checksum or framing errors accompany the gaps, i.e. the frames never "
                    "reached the logger (connector chatter, node reset, a bus-off node, or a "
                    "dropped transmit slot)")
        findings.append(Finding(
            rule="PACKET_LOSS",
            title=(f"Packet loss / sequence gaps: {gap_loss} frames missing "
                   f"({100.0 * gap_rate:.2f} % of received + missing)"),
            score=score,
            evidence=f"per node: {per_node}; gaps occur on {len(lossy)} node(s); {tail}",
            actions=ACTION_LIBRARY["loss"],
            nodes=tuple(n for n, _ in lossy),
        ))

    # -- R8: latency spikes ---------------------------------------------------
    worst_p99 = 0.0
    worst_max = 0
    spike_nodes: List[Tuple[int, NodeStats]] = []
    for n, ns in sorted(snap.nodes.items()):
        if ns.latency.count == 0:
            continue
        worst_p99 = max(worst_p99, ns.latency.p99_us)
        worst_max = max(worst_max, ns.latency.max_us)
        if ns.latency.p99_us > LATENCY_SPIKE_US or ns.latency.max_us > 3000:
            spike_nodes.append((n, ns))
    if spike_nodes:
        score = min(90.0, 35.0 + 12.0 * math.log10(1.0 + worst_max / 100.0))
        spike_max = max(ns.latency.max_us for _, ns in spike_nodes)
        spike_p99 = max(ns.latency.p99_us for _, ns in spike_nodes)
        detail = "; ".join(
            f"node {n}: p50 {ns.latency.p50_us:.0f} us, p99 {ns.latency.p99_us:.0f} us, "
            f"max {ns.latency.max_us:.0f} us, {ns.spike_frames} frames > {LATENCY_SPIKE_US} us"
            for n, ns in spike_nodes)
        findings.append(Finding(
            rule="LATENCY_SPIKES",
            title=(f"Latency spikes on node(s) {_node_list(n for n, _ in spike_nodes)}: max "
                   f"{spike_max / 1000:.2f} ms, p99 {spike_p99 / 1000:.2f} ms "
                   f"(pooled p99 {snap.latency.p99_us:.0f} us)"),
            score=score,
            evidence=(f"{detail}; pooled latency p50 {snap.latency.p50_us:.0f} us, "
                      f"p95 {snap.latency.p95_us:.0f} us; spikes appear on "
                      f"{len(spike_nodes)} node(s) while bus load is {100.0 * snap.bus_load:.1f} %"),
            actions=ACTION_LIBRARY["latency"],
            nodes=tuple(n for n, _ in spike_nodes),
        ))

    # -- R9: bus load saturation ----------------------------------------------
    if snap.bus_load > BUS_LOAD_LIMIT:
        over = snap.bus_load - BUS_LOAD_LIMIT
        findings.append(Finding(
            rule="BUS_LOAD",
            title=(f"Bus load {100.0 * snap.bus_load:.1f} % above the "
                   f"{100.0 * BUS_LOAD_LIMIT:.0f} % design limit (headroom {-over * 100:.1f} points)"),
            score=min(80.0, 45.0 + 150.0 * over),
            evidence=(f"{snap.wire_bits:,} wire bits in {snap.duration_us / 1e6:.3f} s at "
                      f"{snap.bitrate_bps:,} bit/s = {100.0 * snap.bus_load:.1f} %; per-node share "
                      + ", ".join(f"node {n}: {100.0 * ns.wire_share:.1f} %" for n, ns in sorted(snap.nodes.items()))),
            actions=ACTION_LIBRARY["load"],
        ))

    findings.sort(key=lambda f: (-f.score, f.rule))
    if not findings:
        severity = "OK"
        headline = "no anomalies detected"
        notes.append(
            f"bus load {100.0 * snap.bus_load:.1f} % (design limit {100.0 * BUS_LOAD_LIMIT:.0f} %), "
            f"pooled latency p50 {snap.latency.p50_us:.1f} us / p99 {snap.latency.p99_us:.1f} us, "
            f"jitter mean|d| {snap.latency.mean_abs_delta_us:.1f} us, 0 losses")
        notes.append("baseline saved: reuse this capture as the reference for the next inspection.")
    else:
        top = max(f.score for f in findings)
        severity = "CRITICAL" if top >= 75.0 else ("WARN" if top >= 45.0 else "INFO")
        headline = f"{findings[0].rule}: {findings[0].title}"
        if len(findings) > 1:
            notes.append("candidates are ranked by score; after clearing the top one, re-capture "
                         "and confirm the remaining candidates are gone.")
        notes.append(
            f"bus load {100.0 * snap.bus_load:.1f} %, pooled latency p50 "
            f"{snap.latency.p50_us:.1f} us / p99 {snap.latency.p99_us:.1f} us, "
            f"jitter mean|d| {snap.latency.mean_abs_delta_us:.1f} us")
    return TroubleshootingReport(severity=severity, headline=headline,
                                 findings=findings, notes=notes)


# ============================================================================
# 8. Bus simulation harness: 6 joint nodes, 1 kHz telemetry, 1 Mbit/s CAN
# ============================================================================

SIM_DURATION_US = 5_000_000
SIM_PERIOD_US = 1000
SIM_NODE_COUNT = 5000                   # samples per node in 5.0 s
SIM_BITRATE_BPS = 1_000_000
SIM_WIRE_TIME_US = 111                  # 111 bits at 1 Mbit/s
SIM_NODES: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
SIM_NODE_LABEL: Dict[int, str] = {
    1: "L-hip", 2: "L-knee", 3: "L-ankle", 4: "R-hip", 5: "R-knee", 6: "R-ankle",
}
SIM_NODE_PHASE_US: Dict[int, int] = {n: (n - 1) * 50 for n in SIM_NODES}   # TDM phase 0..250 us
READY_JITTER_SIGMA_US = 8.0
RECOVERY_SLOT_US = 25                   # 11 recessive bits + intermission slack


@dataclass
class TelemetryEvent:
    """One periodic telemetry frame scheduled by a node."""

    node_id: int
    sample_index: int
    timestamp_us: int                   # sample time carried in the frame
    ready_us: int                       # time the node offers the frame to the bus
    frame: Frame
    dropped: bool = False


def telemetry_payload(node_id: int, t_us: int) -> bytes:
    """Synthetic 16-byte joint telemetry: a smooth 0.9 Hz gait-like motion."""
    t = t_us / 1_000_000.0
    ph = 0.62 * node_id
    w = 2.0 * math.pi * 0.9
    q = 0.5 * math.sin(w * t + ph)                       # rad
    qd = 0.5 * w * math.cos(w * t + ph)                  # rad/s
    torque = 8.0 * math.sin(w * t + ph + 0.4) + 2.0      # N m
    current = torque / 0.45 + 0.4 * math.sin(2.0 * math.pi * 7.0 * t + ph)
    temp = 42.0 + 3.0 * math.sin(2.0 * math.pi * 0.05 * t + node_id)
    bus_mv = 48_000.0 - 120.0 * (1.0 + math.sin(w * t + ph))
    status = 1 | ((node_id & 0x0F) << 4)
    return TELEMETRY_FAST_STRUCT.pack(
        int(round(q * 1_000_000)), int(round(qd * 1000)), int(round(torque * 1000)),
        int(round(current * 1000)), int(round(temp * 100)), int(round(bus_mv)), status)


def generate_events(duration_us: int = SIM_DURATION_US, period_us: int = SIM_PERIOD_US,
                    nodes: Sequence[int] = SIM_NODES, seed: int = 1) -> List[TelemetryEvent]:
    """Schedule one TELEMETRY_FAST frame per node per 1 ms sample."""
    rng = random.Random(seed)
    events: List[TelemetryEvent] = []
    n_samples = duration_us // period_us
    for k in range(n_samples):
        ts = k * period_us
        for node in nodes:
            jitter = int(round(rng.gauss(0.0, READY_JITTER_SIGMA_US)))
            ready = max(0, ts + SIM_NODE_PHASE_US[node] + jitter)
            frame = Frame(node_id=node, msg_type=int(MsgType.TELEMETRY_FAST),
                          seq=k & 0xFF, timestamp_us=ts,
                          payload=telemetry_payload(node, ts))
            events.append(TelemetryEvent(node, k, ts, ready, frame))
    return events


def simulate_wire(events: Sequence[TelemetryEvent],
                  replacements: Optional[Dict[Tuple[int, int], bytes]] = None
                  ) -> List[Tuple[int, bytes]]:
    """Single-server FIFO bus model: 111 us per frame, one frame at a time.

    Returns ``(arrival_us, wire_bytes)`` in delivery order.  A replacement
    value of ``b""`` removes the event (bytes already carried by another
    block, e.g. a merged frame); any other value replaces the wire bytes.
    """
    replacements = replacements or {}
    live = [e for e in events if not e.dropped]
    live.sort(key=lambda e: (e.ready_us, e.timestamp_us, e.node_id))
    t_free = 0
    deliveries: List[Tuple[int, bytes]] = []
    for ev in live:
        start = max(ev.ready_us, t_free)
        end = start + SIM_WIRE_TIME_US
        t_free = end
        key = (ev.node_id, ev.sample_index)
        wire = replacements[key] if key in replacements else ev.frame.encode()
        if wire:
            deliveries.append((end, wire))
    return deliveries


def run_logger(deliveries: Sequence[Tuple[int, bytes]],
               controllers: Optional[Dict[int, CanErrorCounter]] = None,
               end_us: int = SIM_DURATION_US) -> BusSnapshot:
    """Feed the captured wire bytes into a fresh logger and return the snapshot."""
    logger = TelemetryLogger(SIM_NODES, period_us=SIM_PERIOD_US, timeout_us=DEFAULT_TIMEOUT_US,
                             bitrate_bps=SIM_BITRATE_BPS)
    if controllers:
        for ctl in controllers.values():
            logger.attach_controller(ctl)
    for arrival_us, wire in deliveries:
        logger.feed(wire, arrival_us)
    return logger.snapshot(end_us)


def _rebuild_body(version: int = 1, node_id: int = 2, msg_type: int = 1, seq: int = 7,
                  ts_us: int = 5000, payload: bytes = b"", plen: Optional[int] = None,
                  header_crc: bool = True, frame_crc: bool = True) -> bytes:
    """Build a frame body with optional checksum / length overrides (for tests)."""
    plen_val = len(payload) if plen is None else plen
    head = HEADER_STRUCT.pack(version & 0xFF, node_id & 0xFF, msg_type & 0xFF,
                              seq & 0xFF, ts_us & 0xFFFFFFFF, plen_val & 0xFF)
    hc = crc8(head) if header_crc else (crc8(head) ^ 0xFF) & 0xFF
    body_wo = head + bytes((hc,)) + payload
    fc = crc16(body_wo) if frame_crc else (crc16(body_wo) ^ 0xFFFF)
    return body_wo + fc.to_bytes(2, "big")


def _xor_bits(body: bytes, positions: Sequence[int]) -> bytes:
    """Flip MSB-first bit positions of a body (bit 0 = byte 0 bit 7)."""
    buf = bytearray(body)
    for pos in positions:
        buf[pos >> 3] ^= 0x80 >> (pos & 7)
    return bytes(buf)


def classify_wire(wire: bytes) -> Tuple[str, Optional[Frame]]:
    """Feed one wire chunk to a fresh parser and name the outcome."""
    parser = StreamParser()
    out = parser.feed(wire, arrival_us=0)
    parser.flush()
    for code in ERROR_CLASSES:
        if parser.errors[code] > 0:
            return code, None
    if out:
        return "ok", out[0][0]
    return "empty", None


@dataclass
class ScenarioResult:
    """One scenario: capture snapshot + auto-generated troubleshooting report."""

    sid: str
    title: str
    injected: str
    snap: BusSnapshot
    report: TroubleshootingReport


# ============================================================================
# 9. Scenarios S1-S7
# ============================================================================

def scenario_1_nominal() -> ScenarioResult:
    """S1: nominal 6-node 1 kHz telemetry bus, no fault injected."""
    events = generate_events(seed=101)
    snap = run_logger(simulate_wire(events))
    rep = diagnose(snap)

    assert snap.frames_ok == 30_000
    assert snap.errors_total == 0
    assert snap.total_lost == 0 and snap.total_lost_gap == 0 and snap.total_lost_trailing == 0
    assert snap.duplicates_total == 0 and snap.unknown_node_frames == 0
    assert snap.offline_events == []
    assert len(snap.can_final) == 0
    assert snap.total_expected == 30_000
    assert abs(snap.bus_load - 0.666) < 0.0005
    assert snap.idle_delimiters == 0
    # deterministic TDM schedule: node n is sampled then queued at phase 50*(n-1) us
    for n in SIM_NODES:
        ns = snap.nodes[n]
        assert ns.frames == 5000 and ns.lost == 0
        nominal = SIM_WIRE_TIME_US * n               # TDM phase + FIFO queue: 111*n us
        assert abs(ns.latency.p50_us - nominal) < 2.0, (n, ns.latency.p50_us, nominal)
        assert abs(ns.wire_share - 1.0 / 6.0) < 0.001
    assert 380.0 < snap.latency.p50_us < 400.0
    assert snap.latency.max_us < 760
    assert 650.0 < snap.latency.p99_us < 740
    assert 5.0 < snap.latency.mean_abs_delta_us < 15.0
    assert rep.severity == "OK" and rep.findings == []
    assert rep.rule_ids == ()
    return ScenarioResult(
        "S1", "Nominal 6-node 1 kHz telemetry bus (5.0 s, 1 Mbit/s classic CAN)",
        "none - 30,000 telemetry frames, TDM phase 0..250 us, 8 us ready-time jitter",
        snap, rep)


def scenario_2_emi() -> ScenarioResult:
    """S2: single-bit, double-bit and burst EMI bit flips (22 corrupted frames)."""
    events = generate_events(seed=102)
    idx = {(e.node_id, e.sample_index): e for e in events}
    rng = random.Random(20261223)

    repl: Dict[Tuple[int, int], bytes] = {}
    expected: List[Tuple[int, int, str]] = []      # (node, sample, class)

    header_singles = [(1, 500, 2), (4, 1300, 8), (5, 2200, 0), (6, 3800, 9)]
    payload_singles = [(1, 250), (2, 640), (3, 1020), (4, 1500),
                       (5, 2100), (6, 2600), (1, 3300), (3, 4100)]
    double_bits = [(2, 800), (3, 1700), (4, 2900), (5, 4300)]
    bursts = [(1, 1100, 4), (2, 2000, 8), (3, 3000, 12), (6, 3600, 16),
              (2, 4400, 16), (4, 4700, 7)]

    for node, k, byte_idx in header_singles:
        body = bytearray(idx[(node, k)].frame.body())
        body[byte_idx] ^= 1 << rng.randrange(8)
        repl[(node, k)] = cobs_encode(bytes(body)) + b"\x00"
        expected.append((node, k, ERR_HEADER_CRC8))

    for node, k in payload_singles:
        body = idx[(node, k)].frame.body()
        pos = rng.randrange(80, 208)                       # inside the 16-byte payload
        repl[(node, k)] = cobs_encode(_xor_bits(body, (pos,))) + b"\x00"
        expected.append((node, k, ERR_CRC16))

    for node, k in double_bits:
        body = idx[(node, k)].frame.body()
        p1, p2 = rng.sample(range(80, 208), 2)
        repl[(node, k)] = cobs_encode(_xor_bits(body, (p1, p2))) + b"\x00"
        expected.append((node, k, ERR_CRC16))

    for node, k, blen in bursts:
        body = idx[(node, k)].frame.body()
        start = rng.randrange(80, 208 - blen)
        repl[(node, k)] = cobs_encode(_xor_bits(body, range(start, start + blen))) + b"\x00"
        expected.append((node, k, ERR_CRC16))

    assert len(repl) == 22
    snap = run_logger(simulate_wire(events, repl))
    rep = diagnose(snap)

    assert snap.frames_ok == 30_000 - 22
    assert snap.errors_total == 22
    assert snap.errors[ERR_CRC16] == 18
    assert snap.errors[ERR_HEADER_CRC8] == 4
    assert snap.framing_errors == 0
    assert snap.total_lost_gap == 22 and snap.total_lost_trailing == 0
    for node in SIM_NODES:
        n_inject = sum(1 for n, _, _ in expected if n == node)
        assert snap.nodes[node].lost_gap == n_inject, (node, snap.nodes[node].lost_gap, n_inject)
        assert snap.nodes[node].frames == 5000 - n_inject
    assert len([e for e in snap.offline_events]) == 0
    assert abs(snap.bus_load - 0.6661) < 0.001
    assert snap.latency.max_us < 800
    assert rep.severity == "WARN"
    assert rep.rule_ids == ("EMI_CRC",)
    return ScenarioResult(
        "S2", "EMI bit flips: 22 corrupted frames (single-bit, double-bit, bursts 4..16 bits)",
        "8 payload single-bit, 4 header single-bit, 4 payload double-bit, 6 payload bursts (4..16 bits)",
        snap, rep)


def scenario_3_framing() -> ScenarioResult:
    """S3: COBS framing corruption, truncation, merge, oversize and bad fields."""
    events = generate_events(seed=103)
    idx = {(e.node_id, e.sample_index): e for e in events}
    rng = random.Random(30303)
    repl: Dict[Tuple[int, int], bytes] = {}
    lost_frames: List[Tuple[int, int]] = []

    def enc_block(e: TelemetryEvent) -> bytes:
        return e.frame.encode()[:-1]

    # (a) delimiter contamination: a 0x00 inside the COBS block -> two bad blocks
    for node, k in [(1, 400), (2, 900), (3, 1500), (4, 2100), (5, 2700), (6, 3300)]:
        e = idx[(node, k)]
        blk = enc_block(e)
        mid = len(blk) // 2
        repl[(node, k)] = blk[:mid] + b"\x00" + blk[mid:] + b"\x00"
        lost_frames.append((node, k))

    # (b) truncated tail: last 4..8 bytes cut, delimiter kept
    for i, (node, k) in enumerate([(1, 600), (2, 1200), (3, 1900), (4, 2500), (5, 3200)]):
        blk = enc_block(idx[(node, k)])
        repl[(node, k)] = blk[:-(4 + i)] + b"\x00"
        lost_frames.append((node, k))

    # (c) missing delimiter: two consecutive frames of a node merge into one block
    for node, k in [(1, 800), (2, 1400), (3, 2300), (5, 3100)]:
        merged = enc_block(idx[(node, k)]) + enc_block(idx[(node, k + 1)]) + b"\x00"
        repl[(node, k)] = merged
        repl[(node, k + 1)] = b""
        lost_frames.extend([(node, k), (node, k + 1)])

    # (d) oversize blocks: 150 bytes of noise before the delimiter
    for node, k in [(4, 1700), (6, 3900)]:
        repl[(node, k)] = b"\xA5" * 150 + b"\x00"
        lost_frames.append((node, k))

    # (e) length field wrong but the header CRC-8 is re-signed (firmware bug shape)
    for node, k in [(2, 1100), (4, 2900), (6, 4300)]:
        e = idx[(node, k)]
        body = bytearray(e.frame.body())
        body[8] = 48
        body[9] = crc8(bytes(body[:9]))
        repl[(node, k)] = cobs_encode(bytes(body)) + b"\x00"
        lost_frames.append((node, k))

    # (f) semantically invalid fields with both checksums valid
    repl[(1, 3500)] = cobs_encode(_rebuild_body(msg_type=0x7F, payload=telemetry_payload(1, 3_500_000))) + b"\x00"
    repl[(2, 3700)] = cobs_encode(_rebuild_body(version=2, payload=telemetry_payload(2, 3_700_000))) + b"\x00"
    repl[(3, 4100)] = cobs_encode(_rebuild_body(node_id=0, payload=telemetry_payload(3, 4_100_000))) + b"\x00"
    repl[(5, 4500)] = cobs_encode(_rebuild_body(msg_type=int(MsgType.TELEMETRY_FAST),
                                                payload=b"\x00" * 12)) + b"\x00"
    lost_frames.extend([(1, 3500), (2, 3700), (3, 4100), (5, 4500)])

    # (g) garbage noise blocks prepended to five otherwise valid deliveries
    for node, k in [(6, 1000), (1, 1600), (2, 2400), (4, 3600), (6, 4600)]:
        noise = bytes(rng.randrange(1, 256) for _ in range(rng.randint(3, 12))) + b"\x00"
        repl[(node, k)] = noise + enc_block(idx[(node, k)]) + b"\x00"

    # (h) idle delimiters: ten extra 0x00 bytes between frames (not an error)
    for i, k in enumerate(range(50, 550, 50)):
        node = 1 + (i % 6)
        repl[(node, k)] = enc_block(idx[(node, k)]) + b"\x00\x00"

    assert len(lost_frames) == 28 and len(set(lost_frames)) == 28
    snap = run_logger(simulate_wire(events, repl))
    rep = diagnose(snap)

    assert snap.frames_ok == 30_000 - 28
    assert snap.idle_delimiters == 10
    assert snap.errors_total == 35
    assert snap.errors[ERR_OVERSIZE] == 2
    assert snap.errors[ERR_COBS] == 16
    assert snap.errors[ERR_LENGTH_MISMATCH] == 10
    assert snap.errors[ERR_CRC16] == 0 and snap.errors[ERR_HEADER_CRC8] == 3
    assert snap.errors[ERR_BAD_MSG_TYPE] == 1
    assert snap.errors[ERR_BAD_VERSION] == 1
    assert snap.errors[ERR_BAD_NODE] == 1
    assert snap.errors[ERR_BAD_PAYLOAD] == 1
    assert snap.framing_errors == 32 and snap.checksum_errors == 3
    assert snap.total_lost_gap == 28
    assert max(ns.max_gap for ns in snap.nodes.values()) == 2       # the four merged pairs
    assert rep.rule_ids == ("FRAMING",)
    assert rep.severity == "WARN"
    return ScenarioResult(
        "S3", "COBS framing corruption: delimiter contamination, truncation, merge, oversize, bad fields",
        "6 delimiter insertions, 5 tail truncations, 4 merged frame pairs, 2 oversize blocks, "
        "3 wrong length fields, 4 invalid fields, 5 noise blocks, 10 idle delimiters",
        snap, rep)


def _apply_stall(events: Sequence[TelemetryEvent], node: int, start_sample: int, dur_us: int) -> int:
    """Hold every frame of ``node`` whose ready time falls in the window."""
    t0 = start_sample * SIM_PERIOD_US
    t1 = t0 + dur_us
    moved = 0
    for ev in events:
        if ev.node_id == node and not ev.dropped and t0 <= ev.ready_us < t1:
            ev.ready_us = t1
            moved += 1
    return moved


def scenario_4_drop_jitter() -> ScenarioResult:
    """S4: intermittent packet drops (bursts) and node tx stalls (latency spikes)."""
    events = generate_events(seed=104)
    idx = {(e.node_id, e.sample_index): e for e in events}

    # dropped bursts: node 5 12 x 5, node 6 8 x 5, node 2 10 single frames
    for i in range(12):
        for k in range(420 + i * 120, 420 + i * 120 + 5):
            idx[(5, k)].dropped = True
    for i in range(8):
        for k in range(640 + i * 170, 640 + i * 170 + 5):
            idx[(6, k)].dropped = True
    for i in range(10):
        idx[(2, 900 + i * 250)].dropped = True

    # transmit stalls (all queued frames leave together, order preserved)
    stalls = [(5, 1000, 4000), (5, 2200, 7000), (5, 3900, 10000),
              (6, 1500, 5000), (6, 3000, 8000), (6, 4400, 3000)]
    for node, start, dur in stalls:
        _apply_stall(events, node, start, dur)

    snap = run_logger(simulate_wire(events))
    rep = diagnose(snap)

    assert snap.frames_ok == 30_000 - 110
    assert snap.errors_total == 0
    assert snap.total_lost_gap == 110 and snap.total_lost_trailing == 0
    assert snap.nodes[5].lost_gap == 60 and snap.nodes[6].lost_gap == 40
    assert snap.nodes[2].lost_gap == 10
    assert snap.nodes[1].lost_gap == 0 and snap.nodes[3].lost_gap == 0 and snap.nodes[4].lost_gap == 0
    assert snap.nodes[5].frames == 4940 and snap.nodes[6].frames == 4960
    assert snap.nodes[5].max_gap == 5 and snap.nodes[6].max_gap == 5
    assert abs(snap.loss_rate - 110.0 / 30_000.0) < 1e-9
    assert abs(snap.bus_load - (29_890 * 111) / 5_000_000.0) < 1e-6
    assert snap.offline_events == []
    # latency spikes: node 5 max 10.11 ms (10 ms stall), node 6 max 8.11 ms
    assert 10_000 < snap.nodes[5].latency.max_us < 10_400
    assert 8_000 < snap.nodes[6].latency.max_us < 8_400
    assert snap.nodes[5].spike_frames == 22
    assert snap.nodes[6].spike_frames == 17
    assert all(snap.nodes[n].spike_frames == 0 for n in (1, 2, 3))
    assert snap.nodes[4].spike_frames == 1               # one frame of the next cycle queued behind a stalled burst
    assert all(snap.nodes[n].latency.max_us < 1600 for n in (1, 2, 3, 4))
    assert 500.0 < snap.nodes[5].latency.p50_us < 600.0
    assert rep.severity == "WARN"
    assert "PACKET_LOSS" in rep.rule_ids and "LATENCY_SPIKES" in rep.rule_ids
    assert rep.rule_ids[0] == "PACKET_LOSS"
    assert "EMI_CRC" not in rep.rule_ids and "NODE_OFFLINE" not in rep.rule_ids
    return ScenarioResult(
        "S4", "Intermittent drops and transmit stalls: loss bursts plus latency spikes",
        "node 5: 12 x 5-frame drop bursts + 3 stalls (4/7/10 ms); node 6: 8 x 5-frame bursts + "
        "3 stalls (5/8/3 ms); node 2: 10 single drops",
        snap, rep)


def scenario_5_node_offline() -> ScenarioResult:
    """S5: node 3 cable disconnect at 2.000 s; timeout detects it 50 ms later."""
    events = generate_events(seed=105)
    CUT_SAMPLE = 2000
    for e in events:
        if e.node_id == 3 and e.sample_index >= CUT_SAMPLE:
            e.dropped = True

    snap = run_logger(simulate_wire(events))
    rep = diagnose(snap)

    assert snap.frames_ok == 27_000
    assert snap.errors_total == 0
    n3 = snap.nodes[3]
    assert n3.frames == 2000 and n3.lost_gap == 0 and n3.lost_trailing == 3000
    assert n3.loss_rate == 0.6
    assert snap.total_lost_trailing == 3000 and snap.total_lost_gap == 0
    assert abs(snap.bus_load - 0.5994) < 0.001
    for n in (1, 2, 4, 5, 6):
        assert snap.nodes[n].frames == 5000 and snap.nodes[n].lost == 0
    assert len(snap.offline_events) == 1
    ev = snap.offline_events[0]
    assert ev.node_id == 3 and ev.ongoing is True
    assert ev.last_frame_us == 1_999_349
    assert ev.detected_us == ev.last_frame_us + DEFAULT_TIMEOUT_US == 2_049_349
    assert ev.end_us == SIM_DURATION_US and ev.missed_frames == 3000
    assert ev.duration_us == 3_000_651
    assert rep.severity == "CRITICAL"
    assert rep.rule_ids == ("NODE_OFFLINE",)
    return ScenarioResult(
        "S5", "Node 3 cable disconnect (L-ankle): offline timeout after 2.000 s",
        "node 3 stops transmitting from sample 2000 (t = 2.000 s); 50 ms offline timeout, capture ends at 5.000 s",
        snap, rep)


def scenario_6_bus_off() -> ScenarioResult:
    """S6: node 4 transmit path fails -> ERROR_PASSIVE -> BUS_OFF -> recovery."""
    events = generate_events(seed=106)
    controllers = {n: CanErrorCounter(n) for n in SIM_NODES}
    ctl4 = controllers[4]

    fault_start = 1000                                   # sample index, t = 1.000 s
    error_times = [fault_start * 1000 + i * 1000 for i in range(32)]
    for t_us in error_times:
        ctl4.transmit_error(t_us)
        for n in (1, 2, 3, 5, 6):
            controllers[n].receive_error(t_us)           # error flag seen: REC +1
            controllers[n].receive_success(t_us + 20)    # next valid frame: REC -1

    assert ctl4.state is BusState.BUS_OFF
    assert ctl4.tec == 256 and ctl4.max_tec == 256
    assert ctl4.history[0].t_us == 1_015_000 and ctl4.history[0].state_to is BusState.ERROR_PASSIVE
    assert ctl4.history[1].t_us == 1_031_000 and ctl4.history[1].state_to is BusState.BUS_OFF
    assert len(ctl4.history) == 2

    # bus-off recovery: 128 x 11 consecutive recessive bits, one slot every 25 us
    t_us = error_times[-1]
    slots = 0
    while ctl4.state is BusState.BUS_OFF:
        assert slots < 128
        t_us += RECOVERY_SLOT_US
        slots += 1
        ctl4.recessive_bits(11, t_us)
    recover_us = t_us
    assert slots == 128 and recover_us == 1_034_200
    assert ctl4.state is BusState.ERROR_ACTIVE and ctl4.tec == 0 and ctl4.rec == 0
    assert len(ctl4.history) == 3 and "recovery" in ctl4.history[2].cause

    resume_sample = recover_us // 1000 + 1              # next telemetry slot at 1.035 s
    lost = 0
    for e in events:
        if e.node_id == 4 and fault_start <= e.sample_index < resume_sample:
            e.dropped = True
            lost += 1
    assert lost == 35 and resume_sample == 1035

    snap = run_logger(simulate_wire(events), controllers=controllers)
    rep = diagnose(snap)

    assert snap.frames_ok == 30_000 - 35
    assert snap.errors_total == 0
    assert snap.total_lost_gap == 35 and snap.total_lost_trailing == 0
    n4 = snap.nodes[4]
    assert n4.frames == 4965 and n4.lost_gap == 35 and n4.max_gap == 35
    assert snap.can_final[4]["state"] == "ERROR_ACTIVE"
    assert snap.can_final[4]["tec"] == 0 and snap.can_final[4]["rec"] == 0
    for n in (1, 2, 3, 5, 6):
        assert snap.can_final[n]["state"] == "ERROR_ACTIVE"
        assert snap.can_final[n]["tec"] == 0 and snap.can_final[n]["rec"] == 0
        assert snap.can_final[n]["max_rec"] == 1
        assert snap.nodes[n].lost == 0
    assert len(snap.bus_off_events) == 1
    ev = snap.bus_off_events[0]
    assert ev.node_id == 4 and ev.enter_us == 1_031_000 and ev.recover_us == 1_034_200
    assert ev.downtime_us == 3200
    assert snap.offline_events == []                     # 36 ms silence < 50 ms timeout
    assert rep.severity == "CRITICAL"
    assert rep.rule_ids[0] == "BUS_OFF"
    assert "PACKET_LOSS" in rep.rule_ids
    return ScenarioResult(
        "S6", "Sustained transmit fault: node 4 ERROR_PASSIVE -> BUS_OFF -> recovery",
        "node 4 CAN_H stub short from 1.000 s: 16 tx errors -> ERROR_PASSIVE (1.015 s), 32 -> BUS_OFF "
        "(1.031 s), 128 recessive-bit slots -> ERROR_ACTIVE (1.0342 s), 35 frames lost",
        snap, rep)


def scenario_7_combined() -> ScenarioResult:
    """S7: mixed field incident - EMI on nodes 1-2, loss on node 6, stalls on node 5."""
    events = generate_events(seed=107)
    idx = {(e.node_id, e.sample_index): e for e in events}
    rng = random.Random(70707)
    repl: Dict[Tuple[int, int], bytes] = {}

    # EMI: 8 single-bit payload flips + 4 bursts on nodes 1 and 2
    emi_frames = [(1, 300), (2, 480), (1, 760), (2, 1240), (1, 1900), (2, 2500), (1, 3300), (2, 4100)]
    emi_bursts = [(1, 900, 12), (2, 1600, 16), (1, 2800, 9), (2, 4400, 14)]
    for node, k in emi_frames:
        body = idx[(node, k)].frame.body()
        repl[(node, k)] = cobs_encode(_xor_bits(body, (rng.randrange(80, 208),))) + b"\x00"
    for node, k, blen in emi_bursts:
        body = idx[(node, k)].frame.body()
        start = rng.randrange(80, 208 - blen)
        repl[(node, k)] = cobs_encode(_xor_bits(body, range(start, start + blen))) + b"\x00"

    # loss: node 6, 4 bursts of 5 frames
    for i in range(4):
        for k in range(700 + i * 900, 700 + i * 900 + 5):
            idx[(6, k)].dropped = True

    # periodic 1.5 ms transmit stalls on node 5: one late frame every 60 ms
    for start in range(100, 4900, 60):
        _apply_stall(events, 5, start, 1500)

    snap = run_logger(simulate_wire(events, repl))
    rep = diagnose(snap)

    assert snap.frames_ok == 30_000 - 12 - 20
    assert snap.errors[ERR_CRC16] == 12 and snap.errors_total == 12
    assert snap.total_lost_gap == 32                       # 12 EMI rejections + 20 dropped
    assert snap.nodes[6].lost_gap == 20 and snap.nodes[1].lost_gap == 6 and snap.nodes[2].lost_gap == 6
    assert snap.nodes[5].spike_frames == 80
    assert 1550 < snap.nodes[5].latency.max_us < 1700
    assert snap.nodes[5].latency.p99_us > 1500
    assert rep.severity == "WARN"
    assert rep.rule_ids[0] == "EMI_CRC"
    assert "PACKET_LOSS" in rep.rule_ids and "LATENCY_SPIKES" in rep.rule_ids
    assert "NODE_OFFLINE" not in rep.rule_ids and "BUS_OFF" not in rep.rule_ids
    return ScenarioResult(
        "S7", "Mixed field incident: EMI on nodes 1-2, loss bursts on node 6, periodic stalls on node 5",
        "12 EMI bit flips (nodes 1-2), 4 x 5-frame loss bursts (node 6), 80 x 1.5 ms transmit stalls (node 5)",
        snap, rep)


def scenario_8_diagnosis_rules(nominal: BusSnapshot) -> None:
    """Rule self-test: synthetic variants of the S1 snapshot exercise the other branches."""
    section(5, "Diagnostic rule self-test on synthetic snapshots (dataclasses.replace of S1)")
    checks = 0

    # no traffic
    empty_errors = {code: 0 for code in ERROR_CLASSES}
    snap_none = replace(nominal, frames_ok=0, errors_total=0, errors=dict(empty_errors),
                        total_expected=0, total_lost=0, total_lost_gap=0, total_lost_trailing=0,
                        loss_rate=0.0, error_rate=0.0, bus_load=0.0, wire_bits=0,
                        offline_events=[], latency=latency_stats([]),
                        nodes={n: replace(ns, frames=0, lost_gap=0, lost_trailing=0,
                                          never_seen=True, latency=latency_stats([]))
                               for n, ns in nominal.nodes.items()})
    rep_none = diagnose(snap_none)
    print(f"    variant 'all nodes silent'      : severity {rep_none.severity}, rules {rep_none.rule_ids}")
    assert rep_none.rule_ids[0] == "NO_TRAFFIC" and rep_none.severity == "CRITICAL"
    checks += 1

    # bus load above the design limit
    snap_load = replace(nominal, bus_load=0.86, wire_bits=int(0.86 * 5 * 1_000_000))
    rep_load = diagnose(snap_load)
    print(f"    variant 'load 86 %'             : severity {rep_load.severity}, rules {rep_load.rule_ids}")
    assert rep_load.rule_ids == ("BUS_LOAD",) and rep_load.severity == "WARN"
    checks += 1

    # error-passive node only (no bus-off)
    final_passive = dict(nominal.can_final)
    final_passive[2] = {"state": "ERROR_PASSIVE", "tec": 0, "rec": 140, "warning": True,
                        "max_tec": 0, "max_rec": 140, "tx_errors": 0, "rx_errors": 140,
                        "recovery_occurrences": 0}
    snap_passive = replace(nominal, can_final=final_passive)
    rep_passive = diagnose(snap_passive)
    print(f"    variant 'node 2 error-passive'  : severity {rep_passive.severity}, rules {rep_passive.rule_ids}")
    assert rep_passive.rule_ids[0] == "ERROR_PASSIVE"
    checks += 1

    # checksum corruption on a healthy stream -> EMI without framing errors
    errors_crc = dict(empty_errors)
    errors_crc[ERR_CRC16] = 30
    snap_crc = replace(nominal, frames_ok=29_970, errors=errors_crc, errors_total=30)
    rep_crc = diagnose(snap_crc)
    print(f"    variant '30 CRC-16 failures'    : severity {rep_crc.severity}, rules {rep_crc.rule_ids}")
    assert rep_crc.rule_ids[0] == "EMI_CRC"
    checks += 1

    print(f"    rule self-test                 : {checks}/{checks} synthetic variants classified as expected")
    assert checks == 4


# ============================================================================
# 10. Verification sections [1]-[3]
# ============================================================================

def _crc16_detects(body: bytes, positions: Sequence[int]) -> bool:
    mutated = _xor_bits(body, positions)
    return crc16(mutated[:-2]) != int.from_bytes(mutated[-2:], "big")


def _crc8_detects(header10: bytes, positions: Sequence[int]) -> bool:
    mutated = _xor_bits(header10, positions)
    return crc8(mutated[:9]) != mutated[9]


def section_checksums() -> None:
    section(1, "Checksum layer: CRC-16/CCITT-FALSE (0x1021) and CRC-8/SMBUS (0x07) verification")
    v16_t, v16_b = crc16(b"123456789"), crc16_bitwise(b"123456789")
    v8_t, v8_b = crc8(b"123456789"), crc8_bitwise(b"123456789")
    print(f"    CRC-16/CCITT-FALSE vector     : '123456789' -> 0x{v16_t:04X} (table) / 0x{v16_b:04X} (bitwise)   expected 0x29B1")
    print(f"    CRC-8/SMBUS vector            : '123456789' -> 0x{v8_t:02X} (table) / 0x{v8_b:02X} (bitwise)       expected 0xF4")
    print(f"    empty input                   : CRC-16 0x{crc16(b''):04X}, CRC-8 0x{crc8(b''):02X}")
    assert v16_t == v16_b == 0x29B1 and v8_t == v8_b == 0xF4
    assert crc16(b"") == 0xFFFF and crc8(b"") == 0x00

    rng = random.Random(20261223)
    mismatches = 0
    for _ in range(2000):
        n = rng.randint(0, 64)
        buf = bytes(rng.getrandbits(8) for _ in range(n))
        mismatches += int(crc8(buf) != crc8_bitwise(buf))
        mismatches += int(crc16(buf) != crc16_bitwise(buf))
    assert mismatches == 0
    print(f"    table vs bitwise              : 4,000 CRCs over 2,000 random buffers (0..64 bytes) -> {mismatches} mismatches")

    body0 = Frame(node_id=1, msg_type=int(MsgType.TELEMETRY_FAST), seq=7,
                  timestamp_us=123_456, payload=telemetry_payload(1, 123_456)).body()
    nbits = len(body0) * 8
    assert nbits == 224

    single = sum(_crc16_detects(body0, (i,)) for i in range(nbits))
    pair_total = 0
    pair_ok = 0
    for pair in itertools.combinations(range(nbits), 2):
        pair_total += 1
        pair_ok += int(_crc16_detects(body0, pair))
    triple_ok = sum(_crc16_detects(body0, tuple(rng.sample(range(nbits), 3))) for _ in range(5000))
    short_total = short_ok = 0
    for blen in range(2, 17):
        for _ in range(100):
            start = rng.randrange(0, nbits - blen + 1)
            short_total += 1
            short_ok += int(_crc16_detects(body0, range(start, start + blen)))
    long_total = 10_000
    long_ok = 0
    for _ in range(long_total):
        blen = rng.randint(17, 48)
        start = rng.randrange(0, nbits - blen + 1)
        long_ok += int(_crc16_detects(body0, range(start, start + blen)))

    print(f"    CRC-16 detection, 28-byte frame body ({nbits} bits incl. CRC-16):")
    print(f"      single-bit                  : {single:,} / {nbits:,}  ({100.0 * single / nbits:.2f} %)")
    print(f"      double-bit (exhaustive)     : {pair_ok:,} / {pair_total:,}  ({100.0 * pair_ok / pair_total:.2f} %)")
    print(f"      triple-bit (5,000 random)   : {triple_ok:,} / 5,000  ({100.0 * triple_ok / 5000:.2f} %)")
    print(f"      bursts 2..16 bits (1,500)   : {short_ok:,} / {short_total:,}  ({100.0 * short_ok / short_total:.2f} %)  [guaranteed: degree 16]")
    print(f"      bursts 17..48 bits (10,000) : {long_ok:,} / {long_total:,}  ({100.0 * long_ok / long_total:.2f} %)  [random long burst: 1 - 2^-16]")
    assert single == nbits and pair_ok == pair_total and triple_ok == 5000
    assert short_ok == short_total and long_ok >= long_total - 5

    header10 = body0[:10]                                  # 9 header bytes + header_crc8
    hbits = len(header10) * 8
    assert hbits == 80
    h_single = sum(_crc8_detects(header10, (i,)) for i in range(hbits))
    h_burst_total = h_burst_ok = 0
    for blen in range(2, 9):
        for _ in range(50):
            start = rng.randrange(0, hbits - blen + 1)
            h_burst_total += 1
            h_burst_ok += int(_crc8_detects(header10, range(start, start + blen)))
    h_triple_ok = sum(_crc8_detects(header10, tuple(rng.sample(range(hbits), 3))) for _ in range(1000))
    h_pair_total = h_pair_ok = h_pair_slip_crc16 = 0
    for pair in itertools.combinations(range(hbits), 2):
        h_pair_total += 1
        if _crc8_detects(header10, pair):
            h_pair_ok += 1
        else:
            h_pair_slip_crc16 += int(_crc16_detects(body0, pair))
    h_pair_slip = h_pair_total - h_pair_ok

    print(f"    CRC-8 detection, header + CRC byte (10 bytes, 80 bits):")
    print(f"      single-bit                  : {h_single:,} / {hbits:,}  ({100.0 * h_single / hbits:.2f} %)")
    print(f"      bursts 2..8 bits (350)      : {h_burst_ok:,} / {h_burst_total:,}  ({100.0 * h_burst_ok / h_burst_total:.2f} %)  [guaranteed: degree 8]")
    print(f"      triple-bit (1,000 random)   : {h_triple_ok:,} / 1,000  ({100.0 * h_triple_ok / 1000:.2f} %)  [odd weight: (x+1) factor]")
    print(f"      double-bit (exhaustive)     : {h_pair_ok:,} / {h_pair_total:,}  ({100.0 * h_pair_ok / h_pair_total:.2f} %)  [{h_pair_slip} slips to the frame CRC-16 -> combined {h_pair_ok + h_pair_slip_crc16:,} / {h_pair_total:,}]")
    assert h_single == hbits and h_burst_ok == h_burst_total and h_triple_ok == 1000
    assert h_pair_slip_crc16 == h_pair_slip                 # header CRC slip always caught by frame CRC
    print("    checksum layer verified: table == bitwise, vectors match, detection bounds measured")


def section_codec() -> None:
    section(2, "COBS framing, frame codec round-trip and stream parser")
    rng = random.Random(31415)

    # -- COBS round trip over all lengths 1..300 ---------------------------
    round_ok = 0
    zero_inside = 0
    over_bound = 0
    for n in range(1, 301):
        data = bytes(rng.randrange(256) for _ in range(n))
        enc = cobs_encode(data)
        round_ok += int(cobs_decode(enc) == data)
        zero_inside += int(0 in enc)
        over_bound += int(len(enc) > cobs_worst_case_length(n))
    corners = [b"\x00", b"\x00" * 5, b"\xAA" * 253, b"\xAA" * 254, b"\xAA" * 255,
               b"\x01\x00", b"\x00\x01", bytes(range(1, 255)), bytes([0, 255, 0])]
    corner_ok = sum(int(cobs_decode(cobs_encode(c)) == c) for c in corners)
    worst254 = len(cobs_encode(b"\xAA" * 254))
    print(f"    COBS round trip               : {round_ok}/300 lengths (1..300, random bytes incl. 0x00) exact; blocks containing 0x00: {zero_inside}")
    print(f"    worst-case bound n + n//254 + 1: holds for {300 - over_bound}/300; 254 non-zero bytes -> {worst254} encoded bytes (bound {cobs_worst_case_length(254)})")
    print(f"    corner inputs                 : {corner_ok}/{len(corners)} exact (single zero, 5 zeros, 253/254/255 non-zero, leading/trailing zero, 1..254 ramp)")
    print(f"    max frame on the wire         : body {MAX_BODY_BYTES} bytes -> COBS block {cobs_worst_case_length(MAX_BODY_BYTES)} bytes + 0x00 = {cobs_worst_case_length(MAX_BODY_BYTES) + 1} bytes (header 10 + payload 48 + crc16 2)")
    assert round_ok == 300 and zero_inside == 0 and over_bound == 0 and corner_ok == len(corners)
    assert worst254 == 256 and cobs_worst_case_length(254) == 256

    # -- frame round trip for every message type + random frames -----------
    type_cases = [
        Frame(1, int(MsgType.TELEMETRY_FAST), 0, 0, telemetry_payload(1, 0)),
        Frame(2, int(MsgType.TELEMETRY_SLOW), 1, 1000, bytes(range(10))),
        Frame(3, int(MsgType.TELEMETRY_SLOW), 2, 2000, bytes(range(32))),
        Frame(4, int(MsgType.COMMAND_TORQUE), 3, 3000, b"\x10\x27\x01\x00"),
        Frame(5, int(MsgType.COMMAND_ENABLE), 4, 4000, b"\x01"),
        Frame(6, int(MsgType.COMMAND_ZERO), 5, 5000, b""),
        Frame(1, int(MsgType.HEARTBEAT), 6, 6000, b"\x00\x00\x00\x00"),
        Frame(2, int(MsgType.FAULT_REPORT), 7, 7000, b"\x01\x00\x14\x00\x05\x00"),
        Frame(3, int(MsgType.FAULT_REPORT), 8, 8000, bytes(range(12))),
    ]
    type_ok = 0
    for fr in type_cases:
        wire = fr.encode()
        code, got = classify_wire(wire)
        type_ok += int(code == "ok" and got == fr)
    rand_ok = 0
    for i in range(1000):
        mt = rng.choice(list(MsgType))
        lo, hi = PAYLOAD_SPEC[int(mt)]
        plen = rng.randint(lo, hi)
        fr = Frame(node_id=rng.randint(1, MAX_NODE_ID), msg_type=int(mt), seq=i & 0xFF,
                   timestamp_us=rng.randrange(0, 1 << 32),
                   payload=bytes(rng.getrandbits(8) for _ in range(plen)))
        code, got = classify_wire(fr.encode())
        rand_ok += int(code == "ok" and got == fr)
    print(f"    frame round trip              : {type_ok}/{len(type_cases)} typed frames (7 message types, fixed + variable payloads)")

    # -- rejection table: one wire corruption per error class --------------
    payload = telemetry_payload(2, 5000)
    good = Frame(2, int(MsgType.TELEMETRY_FAST), 7, 5000, payload).body()
    good_wire = cobs_encode(good) + b"\x00"
    cases: List[Tuple[str, bytes, str]] = []

    cases.append(("truncated body (10 bytes)", cobs_encode(good[:10]) + b"\x00", ERR_TRUNCATED))
    b = bytearray(good); b[8] ^= 0x01
    cases.append(("header bit flip (payload_len)", cobs_encode(bytes(b)) + b"\x00", ERR_HEADER_CRC8))
    b = bytearray(good); b[15] ^= 0x80
    cases.append(("payload bit flip", cobs_encode(bytes(b)) + b"\x00", ERR_CRC16))
    wrong_len = _rebuild_body(node_id=2, msg_type=1, seq=7, ts_us=5000, payload=payload, plen=48)
    cases.append(("payload_len 48, body 28, header CRC valid", cobs_encode(wrong_len) + b"\x00", ERR_LENGTH_MISMATCH))
    cases.append(("version 2, both CRCs valid",
                  cobs_encode(_rebuild_body(version=2, payload=payload)) + b"\x00", ERR_BAD_VERSION))
    cases.append(("node_id 0, both CRCs valid",
                  cobs_encode(_rebuild_body(node_id=0, payload=payload)) + b"\x00", ERR_BAD_NODE))
    cases.append(("msg_type 0x7F, both CRCs valid",
                  cobs_encode(_rebuild_body(msg_type=0x7F, payload=payload)) + b"\x00", ERR_BAD_MSG_TYPE))
    cases.append(("16-byte type with 12-byte payload, CRCs valid",
                  cobs_encode(_rebuild_body(msg_type=1, payload=b"\x00" * 12)) + b"\x00", ERR_BAD_PAYLOAD))
    cases.append(("COBS code overruns block", b"\x05\xAA\xBB\x00", ERR_COBS))
    cases.append(("oversize block (65 bytes)", b"\xA5" * 65 + b"\x00", ERR_OVERSIZE))
    cases.append(("block without trailing delimiter", cobs_encode(good), ERR_UNTERMINATED))

    print("    wire corruption -> parser class:")
    passed = 0
    for name, wire, want in cases:
        got_code, got_frame = classify_wire(wire)
        ok = (got_code == want and got_frame is None)
        passed += int(ok)
        print(f"      {name:<46} -> {got_code}{'' if ok else '  (EXPECTED ' + want + ')'}")
        assert ok, (name, got_code, want)
    print(f"    rejection table               : {passed}/{len(cases)} corruptions classified exactly; 0 accepted")

    # -- stream parser: fragmentation and resynchronisation ----------------
    frames = [Frame(1 + i % 6, int(MsgType.TELEMETRY_FAST), i & 0xFF, i * 1000,
                    telemetry_payload(1 + i % 6, i * 1000)) for i in range(500)]
    stream = b"".join(f.encode() for f in frames)

    p1 = StreamParser()
    got1: List[Frame] = []
    for i in range(len(stream)):
        got1.extend(fr for fr, _ in p1.feed(stream[i:i + 1], arrival_us=i))
    assert got1 == frames and p1.errors_total == 0

    p2 = StreamParser()
    got2: List[Frame] = []
    pos = 0
    chunks = 0
    last_arrival = 0
    while pos < len(stream):
        step = rng.randint(1, 23)
        chunk = stream[pos:pos + step]
        for fr, arr in p2.feed(chunk, arrival_us=pos + len(chunk)):
            got2.append(fr)
            last_arrival = arr
        pos += step
        chunks += 1
    assert got2 == frames and p2.errors_total == 0
    assert last_arrival == len(stream)               # arrival = end of the chunk holding the delimiter

    # one corrupted block between two valid frames must not lose the next frame
    p3 = StreamParser()
    part = frames[0].encode() + b"\x05\xAA\xBB\x00" + frames[1].encode()
    got3 = [fr for fr, _ in p3.feed(part, 0)]
    assert got3 == [frames[0], frames[1]] and p3.errors[ERR_COBS] == 1

    print(f"    fragmented stream             : 500 frames / 1-byte chunks -> {len(got1)}/500; random 1..23-byte chunks ({chunks} chunks) -> {len(got2)}/500, 0 errors")
    print(f"    delimiter position            : arrival_us = end of the chunk containing 0x00 (last arrival {last_arrival} = stream length {len(stream)})")
    print(f"    resync after a bad block      : good + corrupt + good -> {len(got3)}/2 good frames decoded, 1 error, stream continues")
    print(f"    random frame round trip       : {rand_ok:,}/1,000 frames decoded identical")
    assert rand_ok == 1000
    print("    COBS + frame codec + stream parser verified")


def section_can_state_machine() -> None:
    section(3, "CAN error-confinement state machine: TEC/REC, ERROR_PASSIVE, BUS_OFF, recovery")

    # steps 1-4: transmit-error climb
    c = CanErrorCounter(4)
    warn_at = None
    for i in range(15):
        c.transmit_error(i)
        if warn_at is None and c.warning:
            warn_at = i + 1
    assert c.tec == 120 and c.state is BusState.ERROR_ACTIVE and warn_at == 12
    assert len(c.history) == 0
    c.transmit_error(15)
    assert c.tec == 128 and c.state is BusState.ERROR_PASSIVE and len(c.history) == 1
    for i in range(16, 31):
        c.transmit_error(i)
    assert c.tec == 248 and c.state is BusState.ERROR_PASSIVE
    c.transmit_error(31)
    assert c.tec == 256 and c.state is BusState.BUS_OFF and len(c.history) == 2
    print(f"    tx errors  1..15              : TEC 0 -> 120, ERROR_ACTIVE (warning flag at TEC 96 = error #12)")
    print(f"    tx error   #16                : TEC 120 -> 128  ERROR_ACTIVE -> ERROR_PASSIVE")
    print(f"    tx errors  #17..31            : TEC 128 -> 248  ERROR_PASSIVE")
    print(f"    tx error   #32                : TEC 248 -> 256  ERROR_PASSIVE -> BUS_OFF  (bus-off rule: TEC only)")

    # steps 5-7: receive-only path never reaches bus-off
    c2 = CanErrorCounter(2)
    for i in range(127):
        c2.receive_error(i)
    assert c2.rec == 127 and c2.state is BusState.ERROR_ACTIVE
    c2.receive_error(127)
    assert c2.rec == 128 and c2.state is BusState.ERROR_PASSIVE
    for i in range(300):
        c2.receive_error(200 + i)
    assert c2.rec == 255 and c2.state is BusState.ERROR_PASSIVE
    assert all(tr.state_to is not BusState.BUS_OFF for tr in c2.history)
    for i in range(128):
        c2.receive_success(600 + i)
    assert c2.rec == 127 and c2.state is BusState.ERROR_ACTIVE
    print(f"    rx errors 1..127              : REC 0 -> 127, ERROR_ACTIVE; #128 -> REC 128, ERROR_PASSIVE (TEC stays 0)")
    print(f"    rx errors 129..428            : REC clamped at 255, stays ERROR_PASSIVE, never BUS_OFF (0 bus-off transitions)")
    print(f"    128 receive successes         : REC 255 -> 127  ERROR_PASSIVE -> ERROR_ACTIVE")

    # step 8: one success below the threshold returns to error-active
    c3 = CanErrorCounter(5)
    for i in range(16):
        c3.transmit_error(i)
    assert c3.state is BusState.ERROR_PASSIVE and c3.tec == 128
    c3.transmit_success(100)
    assert c3.tec == 127 and c3.state is BusState.ERROR_ACTIVE
    print(f"    tx success at TEC 128         : TEC 128 -> 127  ERROR_PASSIVE -> ERROR_ACTIVE (both counters <= 127)")

    # step 9: bus-off recovery boundary, interruption and partial runs
    c4 = CanErrorCounter(4)
    for i in range(32):
        c4.transmit_error(i)
    assert c4.state is BusState.BUS_OFF
    t = 32_000
    for _ in range(20):
        c4.recessive_bits(10, t)
        c4.dominant_bit(t + 1)
        t += 2
    assert c4.recovery_occurrences == 0 and c4.state is BusState.BUS_OFF
    c4.recessive_bits(5, t)
    c4.recessive_bits(5, t + 1)
    assert c4.recovery_occurrences == 0
    c4.recessive_bits(1, t + 2)
    assert c4.recovery_occurrences == 1
    for i in range(126):
        t += 25
        assert c4.recessive_bits(11, t) is False
    assert c4.recovery_occurrences == 127 and c4.state is BusState.BUS_OFF
    t += 25
    assert c4.recessive_bits(11, t) is True
    assert c4.state is BusState.ERROR_ACTIVE and c4.tec == 0 and c4.rec == 0
    assert "recovery" in c4.history[-1].cause
    print(f"    bus-off recovery              : 20 x (10 recessive + dominant) -> 0 occurrences; 5+5 bits -> 0; +1 bit -> 1 occurrence")
    print(f"                                   127 x 11 recessive bits -> still BUS_OFF; 128th -> ERROR_ACTIVE, TEC 0, REC 0")

    # step 10: illegal operations while bus-off
    c5 = CanErrorCounter(4)
    for i in range(32):
        c5.transmit_error(i)
    raised = 0
    for fn in (lambda: c5.transmit_error(100), lambda: c5.transmit_success(101),
               lambda: c5.receive_error(102), lambda: c5.receive_success(103)):
        try:
            fn()
        except CanStateError:
            raised += 1
    assert raised == 4
    raised2 = 0
    try:
        c3.recessive_bits(11, 0)         # not in BUS_OFF
    except CanStateError:
        raised2 += 1
    assert raised2 == 1
    print(f"    illegal ops while BUS_OFF     : transmit_error / transmit_success / receive_error / receive_success -> {raised}/4 raise CanStateError")
    print(f"    recovery slot outside BUS_OFF : 1/1 raises CanStateError")

    # step 11: randomised invariant check
    rng = random.Random(9090)
    c6 = CanErrorCounter(9)
    prev = c6.state
    changes = 0
    t = 0
    for _ in range(4000):
        t += 100
        if c6.state is BusState.BUS_OFF:
            if rng.random() < 0.75:
                c6.recessive_bits(rng.choice((1, 3, 11, 22)), t)
            else:
                c6.dominant_bit(t)
        else:
            r = rng.random()
            if r < 0.30:
                c6.transmit_error(t)
            elif r < 0.55:
                c6.receive_error(t)
            elif r < 0.78:
                c6.transmit_success(t)
            else:
                c6.receive_success(t)
        assert c6.state is c6.expected_state(), (c6.state, c6.tec, c6.rec)
        assert 0 <= c6.tec <= 256 and 0 <= c6.rec <= 255
        if c6.state is not prev:
            changes += 1
            prev = c6.state
    assert changes == len(c6.history) and changes > 0
    print(f"    randomised invariant          : 4,000 events (seeded) -> state == expected_state() at every step, "
          f"{changes} state changes == {len(c6.history)} logged transitions")
    print(f"    final                        : {c6.state.value} (TEC {c6.tec}, REC {c6.rec}), "
          f"tx_errors {c6.tx_errors}, rx_errors {c6.rx_errors}")
    print("    CAN error-confinement state machine verified")


# ============================================================================
# 11. Console rendering and main()
# ============================================================================

EQ = "=" * 78
DASH = "-" * 78


def section(idx: int, title: str) -> None:
    print()
    print(EQ)
    print(f"[{idx}] {title}")
    print(EQ)


def _wrap(text: str, width: int = 88) -> List[str]:
    return textwrap.wrap(text, width=width) or [""]


def render_troubleshooting_report(report: TroubleshootingReport) -> List[str]:
    """Render the auto-generated field troubleshooting report as text lines."""
    lines: List[str] = []
    lines.append("    " + "-" * 24 + " FIELD TROUBLESHOOTING REPORT " + "-" * 24)
    lines.append(f"    verdict        : {report.severity}")
    if not report.findings:
        lines.append("    candidates     : none - no anomaly class triggered")
    else:
        lines.append("    candidates (ranked by score):")
        for rank, f in enumerate(report.findings, 1):
            lines.append(f"      #{rank} [{f.rule}] score {f.score:5.1f}  {f.title}")
            segs = _wrap(f.evidence, 86)
            lines.append("          evidence  : " + segs[0])
            for seg in segs[1:]:
                lines.append("                      " + seg)
            if rank == 1:
                lines.append(f"      recommended actions for #1 [{f.rule}]:")
                for i, action in enumerate(f.actions, 1):
                    asegs = _wrap(action, 84)
                    lines.append(f"        {i}. {asegs[0]}")
                    for seg in asegs[1:]:
                        lines.append("           " + seg)
            else:
                asegs = _wrap(f.actions[0], 84)
                lines.append(f"        first check for #{rank}: {asegs[0]}")
                for seg in asegs[1:]:
                    lines.append("                         " + seg)
    for note in report.notes:
        nsegs = _wrap(note, 86)
        lines.append("    note           : " + nsegs[0])
        for seg in nsegs[1:]:
            lines.append("                     " + seg)
    return lines


def print_scenario(res: ScenarioResult, section_no: int) -> None:
    """Print the metric block and the auto-generated report of one scenario."""
    snap, rep = res.snap, res.report
    print()
    print(EQ)
    print(f"[{section_no}] {res.sid} - {res.title}")
    print(EQ)
    print(f"    injected                   : {res.injected}")
    total = snap.total_expected
    print(f"    frames decoded             : {snap.frames_ok:,} / {total:,} expected ({100.0 * snap.frames_ok / max(1, total):.3f} %)")
    err_txt = "  ".join(f"{k}={snap.errors[k]}" for k in ERROR_CLASSES if snap.errors.get(k, 0)) or "none"
    print(f"    error blocks               : {snap.errors_total} ({100.0 * snap.error_rate:.3f} % of blocks)   [{err_txt}]")
    print(f"    sequence                   : lost_gap={snap.total_lost_gap}  lost_trailing={snap.total_lost_trailing}  "
          f"total_loss={100.0 * snap.loss_rate:.3f} %  duplicates={snap.duplicates_total}  idle_delimiters={snap.idle_delimiters}")
    lat = snap.latency
    print(f"    latency pooled [us]        : mean={lat.mean_us:.1f}  p50={lat.p50_us:.1f}  p95={lat.p95_us:.1f}  "
          f"p99={lat.p99_us:.1f}  max={lat.max_us}")
    print(f"    jitter pooled [us]         : mean|d|={lat.mean_abs_delta_us:.1f}  p95|d|={lat.p95_abs_delta_us:.1f}  "
          f"rfc3550={lat.rfc3550_jitter_us:.1f}")
    print(f"    bus load                   : {100.0 * snap.bus_load:.1f} %  ({snap.wire_bits:,} wire bits in "
          f"{snap.duration_us / 1e6:.1f} s at {snap.bitrate_bps / 1e6:.1f} Mbit/s)")
    has_can = bool(snap.can_final)
    print("    per-node:")
    header = "      node  role      frames   lost   loss%    p50us    p99us    maxus  spikes   share"
    if has_can:
        header += "   can_state (TEC, REC)"
    print(header)
    for n in SIM_NODES:
        ns = snap.nodes[n]
        line = (f"      {n:>4}  {SIM_NODE_LABEL[n]:<7} {ns.frames:>7,} {ns.lost:>6}  {100.0 * ns.loss_rate:6.2f} "
                f"{ns.latency.p50_us:>8.1f} {ns.latency.p99_us:>8.1f} {ns.latency.max_us:>8,} {ns.spike_frames:>7} "
                f"{100.0 * ns.wire_share:6.1f}%")
        if has_can:
            cf = snap.can_final.get(n)
            line += f"   {cf['state']} (TEC {cf['tec']}, REC {cf['rec']})" if cf else "   -"
        print(line)
    for ev in snap.offline_events:
        print(f"    offline event              : node {ev.node_id} last frame {ev.last_frame_us / 1e6:.3f} s -> timeout at "
              f"{ev.detected_us / 1e6:.3f} s, {'ONGOING to' if ev.ongoing else 'resumed at'} {ev.end_us / 1e6:.3f} s, "
              f"{ev.duration_us / 1000:.1f} ms, ~{ev.missed_frames} frames missed")
    for bo in snap.bus_off_events:
        if bo.recover_us is None:
            print(f"    bus-off event              : node {bo.node_id} entered {bo.enter_us / 1e6:.4f} s (still off at end of capture)")
        else:
            print(f"    bus-off event              : node {bo.node_id} entered {bo.enter_us / 1e6:.4f} s, recovered "
                  f"{bo.recover_us / 1e6:.4f} s, downtime {bo.downtime_us / 1000:.2f} ms")
    for node in sorted(snap.can_history):
        for tr in snap.can_history[node]:
            print(f"    can transition             : node {tr.node_id} {tr.state_from.value} -> {tr.state_to.value} @ "
                  f"{tr.t_us / 1e6:.4f} s, TEC {tr.tec}, REC {tr.rec}  [{tr.cause}]")
    for line in render_troubleshooting_report(rep):
        print(line)


def print_summary(results: Sequence[ScenarioResult]) -> None:
    section(12, "Field service summary - all scenarios")
    print("    ID   frames   err  lost_gap  lost_off    p99us    maxus  load%  severity  top rule        headline")
    for r in results:
        s = r.snap
        top = r.report.findings[0].rule if r.report.findings else "none"
        headline = r.report.headline
        if len(headline) > 64:
            headline = headline[:61] + "..."
        print(f"    {r.sid:<2}  {s.frames_ok:>7,} {s.errors_total:>5} {s.total_lost_gap:>9} {s.total_lost_trailing:>9} "
              f"{s.latency.p99_us:>8.0f} {s.latency.max_us:>8,} {100.0 * s.bus_load:>6.1f}  "
              f"{r.report.severity:<8}  {top:<14}  {headline}")
    print()
    print("    checked: 1 nominal bus (0 false alarms), 6 fault scenarios, 4 diagnosis-rule variants,")
    print("             11 wire-corruption classes, 3 CRC/COBS/parser unit sections,")
    print("             CAN error-counter climb, receive-only path, bus-off recovery boundary.")
    print()
    print("    ALL ASSERTIONS PASSED")


def main() -> None:
    print(EQ)
    print("Actuator Bus Frame Diagnostics -- CAN/UART Frame Parser, CRC, Bus Health Report  --  2026-12-23 (Day 7)")
    print(EQ)
    section_checksums()
    section_codec()
    section_can_state_machine()

    results: List[ScenarioResult] = []
    r1 = scenario_1_nominal()
    print_scenario(r1, 4)
    results.append(r1)

    scenario_8_diagnosis_rules(r1.snap)

    for no, fn in ((6, scenario_2_emi), (7, scenario_3_framing), (8, scenario_4_drop_jitter),
                   (9, scenario_5_node_offline), (10, scenario_6_bus_off), (11, scenario_7_combined)):
        res = fn()
        print_scenario(res, no)
        results.append(res)

    print_summary(results)
    print()
    print(EQ)
    print("End of report")
    print(EQ)


if __name__ == "__main__":
    main()
