# Actuator Bus Frame Parser, CRC Verification and Automated Field Diagnostics Report

**Date:** 2026-12-23
**Topic:** CAN / UART communication diagnostics for a 48 V humanoid joint-actuator bus — a binary frame codec with COBS framing, CRC-8 header guard and CRC-16 frame checksum, a CAN error-counter confinement state machine (`TEC`/`REC`, `ERROR_PASSIVE`, `BUS_OFF`, recessive-bit recovery), a stream parser with a classified error taxonomy, a telemetry logger that measures sequence-gap loss, latency percentiles, inter-arrival jitter, bus load and per-node offline timeouts, and a rule-based field troubleshooting report generator (FSE/FAE) exercised on seven commissioning scenarios.
**Language:** Python 3 (standard library only — `math`, `random`, `struct`, `dataclasses`, `enum`, `typing`, `itertools`, `textwrap`)
**Files:** [`actuator_bus_diagnostics.py`](./actuator_bus_diagnostics.py)

---

## Overview

Days 1–6 built the motion layer (balance, arm kinematics, attitude estimation,
leg dynamics and torque control, gait phase, actuator protection). Every one
of those loops depends on one thing that is easy to take for granted until it
breaks: **the communication bus between the drive and the six (or forty)
joint controllers**. This day builds the diagnostics layer a field service or
field application engineer (FSE/FAE) uses during commissioning and after a
robot misbehaves:

* **Frame codec with COBS.** A protocol-v1 frame is a 9-byte header
  (`version`, `node_id`, `msg_type`, `seq`, `timestamp_us`, `payload_len`)
  followed by a header CRC-8, a variable payload (0–48 bytes), and a frame
  CRC-16. The body is COBS-encoded and terminated by `0x00`, so the delimiter
  can never appear inside a frame and a receiver can resynchronise on the next
  `0x00` after any corruption. Seven message types cover fixed and variable
  telemetry, torque/enable/zero commands, heartbeat and fault reports.
* **Two checksums, each written twice.** CRC-16/CCITT-FALSE (`0x1021`) guards
  the whole frame; CRC-8/SMBUS (`0x07`) guards the 9-byte header so a node or
  a logger can reject a corrupted header before it trusts the length field.
  Both are implemented bitwise and table-driven, cross-checked against the
  standard test vectors and against each other, and their error-detection
  bounds are measured (single-bit, exhaustive double-bit, triple-bit sample,
  burst errors up to the guaranteed length, longer bursts).
* **CAN error-confinement state machine.** Transmit error `TEC += 8`, receive
  error `REC += 1`, a successful transfer `-= 1`; thresholds at 128
  (`ERROR_ACTIVE → ERROR_PASSIVE`) and 256 (`→ BUS_OFF`, transmit path only),
  error-warning at 96, and the ISO 11898-1 bus-off recovery of
  `128 × 11` consecutive recessive bits.
* **Stream parser and telemetry logger.** Reassembles frames from an
  arbitrarily fragmented byte stream, attributes each bad block to one of 11
  error classes, and turns the decoded frames into bus health numbers:
  sequence gaps and packet loss rate, per-node latency (mean, p50, p95, p99,
  max), inter-arrival jitter (mean `|Δ|` and the RFC 3550 smoothed estimator),
  bus load and per-node wire share, and per-node offline timeout detection.
* **Automated field troubleshooting report.** A scoring rule engine ranks
  root-cause candidates — EMI / signal integrity (termination, shield),
  COBS framing corruption, packet loss, latency spikes, node offline (cable /
  connector / power), `BUS_OFF`, bus load saturation, no traffic — with the
  evidence behind each candidate and an ordered inspection checklist, plus a
  severity verdict (`OK` / `INFO` / `WARN` / `CRITICAL`).
* **Seven scenarios, all simulated end to end with assertions:** nominal
  6-node 1 kHz bus; single-bit / double-bit / burst EMI flips; COBS delimiter
  contamination, truncation, merged frames, oversize blocks, wrong length
  fields and invalid fields; intermittent drop bursts plus transmit stalls;
  node 3 cable disconnect; node 4 transmit fault driving it through
  `ERROR_PASSIVE → BUS_OFF → recovery`; and a mixed field incident.

| # | component | what it does | verified by |
|---|---|---|---|
| 1 | `crc8`, `crc16` (bitwise + table) | CRC-8/SMBUS header guard, CRC-16/CCITT-FALSE frame CRC | test vectors `0x29B1` / `0xF4`, 4,000 table-vs-bitwise CRCs, detection bounds on a 224-bit body and an 80-bit header |
| 2 | `cobs_encode`, `cobs_decode` | Consistent Overhead Byte Stuffing framing | 300/300 lengths 1..300, worst-case bound, corner inputs |
| 3 | `Frame`, `decode_body` | binary frame encode / validate / decode, 11 error classes | 9/9 typed frames + 1,000 random frames, 11/11 rejection table |
| 4 | `StreamParser` | delimiter framing, COBS decode, resync, error counters | 1-byte and random 1..23-byte chunking, resync after a bad block |
| 5 | `CanErrorCounter` | `TEC`/`REC` confinement FSM, bus-off recovery | climb to `BUS_OFF`, receive-only path, recovery boundary, 4,000-event invariant check |
| 6 | `TelemetryLogger`, `BusSnapshot` | latency, jitter, loss, load, offline events | scenarios S1–S7 |
| 7 | `diagnose`, `TroubleshootingReport` | ranked root-cause candidates + inspection actions | 7 scenarios + 4 synthetic rule variants |
| 8 | `generate_events`, `simulate_wire` | 6-node 1 kHz TDM bus with a single-server FIFO wire model | deterministic, byte-identical output on re-runs |

### Headline results (all measured by the program)

| what | result |
|---|---|
| frame format | header 9 B + header CRC-8 1 B + payload 0..48 B + CRC-16 2 B = body 12..60 B; COBS block <= 61 B + delimiter = **<= 62 B** on the wire |
| checksum vectors | CRC-16/CCITT-FALSE(`"123456789"`) = **0x29B1**; CRC-8/SMBUS(`"123456789"`) = **0xF4**; table == bitwise on 4,000 CRCs |
| CRC-16 detection (224-bit body) | single-bit 224/224, double-bit **24,976/24,976**, triple-bit 5,000/5,000, bursts 2..16 bits **1,500/1,500**, bursts 17..48 bits 10,000/10,000 |
| CRC-8 detection (80-bit header) | single-bit 80/80, bursts 2..8 bits 350/350, triple-bit 1,000/1,000, double-bit 3,160/3,160 (0 slips to the frame CRC) |
| COBS | round trip 300/300 lengths; worst-case `n + n//254 + 1` (254 non-zero bytes -> 256); 0 blocks contain `0x00` |
| parser | 11/11 wire corruptions classified exactly; 500/500 frames recovered from 1-byte chunks and from random 1..23-byte chunks; resync after a bad block |
| CAN state machine | 16 tx errors -> `TEC 128` `ERROR_PASSIVE`; 32 -> `TEC 256` `BUS_OFF`; 128 rx errors -> `ERROR_PASSIVE` (never `BUS_OFF`); 128th recessive-bit run -> `ERROR_ACTIVE`, `TEC 0`, `REC 0`; 4,000-event invariant check 0 violations |
| **S1 nominal (5.0 s)** | 30,000/30,000 frames, **0 errors, 0 loss**; per-node p50 = **111·n µs** (111 / 222 / 333 / 444 / 555 / 666 µs); pooled p50 388.5, p99 678.0, max 694 µs; jitter mean `|Δ|` 9.3 µs; bus load **66.6 %** (3,330,000 wire bits); **OK, 0 findings** |
| **S2 EMI bit flips** | 22 corrupted frames -> **18 CRC-16 + 4 header CRC-8**, 0 framing errors, **0 corrupted frames accepted**; loss 22 (0.073 %); top finding `EMI_CRC` score 68.1 (`WARN`) |
| **S3 framing corruption** | 35 error blocks: `cobs_decode` 16, `length_mismatch` 10, `header_crc8` 3, `oversize_block` 2, `bad_version`/`bad_node_id`/`bad_msg_type`/`bad_payload_size` 1 each; 28 frames lost (max gap 2, the merged pairs); 10 idle delimiters (not errors); top finding `FRAMING` score 70.1 |
| **S4 drops + stalls** | 110 frames lost: node 5 60 (1.20 %, max burst 5), node 6 40 (0.80 %), node 2 10 (0.20 %); no error blocks; latency max **10,211 µs** (node 5, 10 ms stall) and 8,217 µs (node 6); 22 + 17 spike frames; findings `PACKET_LOSS` 70.7, `LATENCY_SPIKES` 59.2 |
| **S5 node 3 offline** | node 3 stops after 2.000 s: last frame **1.999349 s**, timeout at **2.049349 s** (+50 ms), ongoing to 5.000 s (3,000.651 ms, **~3,000 frames missed = 60 %**); 27,000 frames decoded; bus load 59.9 %; finding `NODE_OFFLINE` score 88.0 (`CRITICAL`) |
| **S6 BUS_OFF + recovery** | node 4: 16 tx errors -> `ERROR_PASSIVE` at **1.015 s** (TEC 128); 32 -> `BUS_OFF` at **1.031 s** (TEC 256); 128 recessive-bit slots -> `ERROR_ACTIVE` at **1.0342 s** (downtime **3.20 ms**); **35 frames lost**; other nodes 0 loss, `REC` touched 1 and returned to 0; findings `BUS_OFF` 90.0, `PACKET_LOSS` 63.3 |
| **S7 mixed incident** | 12 CRC-16 failures on nodes 1–2, 20 lost on node 6, 80 periodic 1.5 ms stalls on node 5 (max 1,689 µs, p99 1,662 µs); 3 ranked findings `EMI_CRC` 65.0, `PACKET_LOSS` 62.8, `LATENCY_SPIKES` 50.0 |
| rule self-test | 4/4 synthetic variants: all-silent -> `NO_TRAFFIC` (`CRITICAL`), load 86 % -> `BUS_LOAD`, `ERROR_PASSIVE`, 30 CRC-16 -> `EMI_CRC` |

---

## Physical AI & Humanoid Relevance

* **A humanoid joint bus is a diagnostic instrument before it is a data
  pipe.** Forty-plus actuators at 1 kHz on a shared CAN / CAN-FD trunk means
  a mis-terminated harness, a chafed shield or a half-seated connector does
  not fail loudly — it shows up as an occasional bit flip, then a sequence
  gap, then a node that goes quiet. The layer that turns raw bytes into
  "which node, which fault class, which connector to inspect first" is the
  difference between a 10-minute fix and a swapped controller that was never
  the problem.
* **Checksums and framing are the front line.** CRC-16 catches every error
  pattern up to its guaranteed burst length and (measured here) all single,
  double and triple bit errors on this frame size; the header CRC-8 lets
  firmware reject a corrupted length field before it allocates or reads the
  wrong number of payload bytes; COBS gives a single unambiguous delimiter so
  a parser recovers on the next frame instead of losing the stream.
* **The CAN error counters tell the physical story.** TEC climbing by 8 per
  transmit error means *this node's transmitter* cannot put a valid bit on the
  wire (short, open, transceiver), whereas REC climbing by 1 means the node
  is *hearing* the bus badly (termination, EMI, ground offset). Going
  `BUS_OFF` removes only the sick node — the other five keep walking — and
  the 128 × 11 recessive-bit recovery is the built-in reset path.
* **FSE work is triage under uncertainty.** A ranked candidate list with the
  numbers that produced it (`CRC errors with framing intact -> EMI: check
  the 120 Ω terminators`, `one node silent while five deliver -> its cable or
  power`, `gaps with no error blocks -> connector chatter or logger stall`)
  is exactly what the field checklist needs, with the same evidence a senior
  engineer would ask for on the phone.

---

## Mathematical Formulation

### 1. Frame layout (protocol v1)

```
offset  size  field
 0       1    version            (1)
 1       1    node_id            (1..63; 63 = broadcast for commands)
 2       1    msg_type           see table
 3       1    seq                (0..255, wraps)
 4       4    timestamp_us       (uint32 little-endian, sender clock)
 8       1    payload_len        (0..48)
 9       1    header_crc8        CRC-8/SMBUS over bytes 0..8
10      L    payload            (L = payload_len)
10+L    2    crc16              CRC-16/CCITT-FALSE over bytes 0..9+L, big-endian
```

| `msg_type` | name | payload bytes | content |
|---|---|---|---|
| `0x01` | `TELEMETRY_FAST` | 16 (fixed) | `<i` position µrad, `<h` velocity mrad/s, torque mN·m, current mA, temp centi-°C, `<H` bus mV, `<H` status (`1 kHz` joint state) |
| `0x02` | `TELEMETRY_SLOW` | 10..32 (variable) | aperiodic diagnostics block |
| `0x10` | `COMMAND_TORQUE` | 4 | torque set-point + command counter |
| `0x11` | `COMMAND_ENABLE` | 1 | enable / disable |
| `0x12` | `COMMAND_ZERO` | 0 | zero-torque request |
| `0x20` | `HEARTBEAT` | 4 | host heartbeat + uptime |
| `0x21` | `FAULT_REPORT` | 6..12 (variable) | fault bits, temperature, bus voltage |

The validation order in `decode_body()` is deliberate: body length ->
header CRC-8 -> length field sanity -> frame CRC-16 -> semantic fields
(`version`, `node_id`, `msg_type`, payload size for the type). A corrupted
header can never steer the length check, and a corrupted payload is rejected
before any field is interpreted.

### 2. CRC-8 header guard and CRC-16 frame checksum

```
CRC-16/CCITT-FALSE:  g(x) = x^16 + x^12 + x^5 + 1   (0x1021), init 0xFFFF, no reflection, no final XOR
                     check("123456789") = 0x29B1
CRC-8/SMBUS:         g(x) = x^8 + x^2 + x + 1        (0x07),   init 0x00,   no reflection, no final XOR
                     check("123456789") = 0xF4; factor (x + 1) -> every odd-weight error detected
```

Table build: `T[b] = (b << 8) mod g` advanced 8 times (CRC-16) or
`(b << 1) mod g` advanced 8 times (CRC-8); the hot path is
`crc = (crc << 8) ^ T[(crc >> 8) ^ byte]` for CRC-16 and `crc = T[crc ^ byte]`
for CRC-8. Detection bounds (Koopman & Chakravarty): any CRC of degree `d`
with non-zero constant term detects every burst error of length `<= d`, so
CRC-16 detects bursts `<= 16` bits and CRC-8 detects bursts `<= 8` bits; a
random burst longer than `d` slips through with probability `2^-d`. The
program measures all of this on a real 28-byte telemetry frame body (224
bits) and on the 10-byte header + CRC block (80 bits):

```
single-bit 224/224 · double-bit exhaustive 24,976/24,976 · triple-bit 5,000/5,000
bursts 2..16 bits 1,500/1,500 · bursts 17..48 bits 10,000/10,000 (expected 1 - 2^-16)
header CRC-8: single 80/80 · bursts 2..8 350/350 · triple 1,000/1,000 · double 3,160/3,160
```

### 3. COBS framing

COBS replaces every `0x00` byte with the distance to the next zero, so the
encoded block contains no `0x00` at all and the delimiter becomes
unambiguous:

```
encode:  code byte = (number of data bytes until the next zero) + 1 ; 0xFF means 254 bytes and no implicit zero
decode:  read code c, copy c-1 bytes, if c != 0xFF and more bytes follow insert one 0x00
worst case: len(encoded) <= n + floor(n / 254) + 1        (n = 254 -> 256)
```

`max frame body 60 B -> COBS block <= 61 B + 0x00 = 62 B on the wire`;
`StreamParser.max_block_bytes = 64` rejects anything longer as
`oversize_block`.

### 4. Stream parser error taxonomy

| class | meaning |
|---|---|
| `crc16` | well-framed block, frame CRC-16 mismatch (payload / CRC field corrupted) |
| `header_crc8` | header CRC-8 mismatch (header field corrupted, including `payload_len`) |
| `cobs_decode` | malformed COBS block (zero code byte, code overruns the block) — delimiter contamination, truncation, merged frames |
| `truncated` | decoded body shorter than the 12-byte minimum |
| `unterminated` | non-empty block left in the buffer at end of stream |
| `length_mismatch` | `payload_len` > 48 or body length != `10 + payload_len + 2` |
| `oversize_block` | block longer than `max_block_bytes` (64) |
| `bad_version`, `bad_node_id`, `bad_msg_type`, `bad_payload_size` | both CRCs valid, field out of spec |

`idle_delimiter` (an empty block between two `0x00` bytes) is counted
separately and is **not** an error. After any bad block the parser resumes at
the byte following the delimiter, so a single corruption costs one frame at
most.

### 5. CAN error-confinement state machine (ISO 11898-1)

```
transmit error   : TEC += 8                receive error   : REC += 1
transmit success : TEC -= 1 (floor 0)      receive success : REC -= 1 (floor 0)
TEC, REC >= 96   -> error warning flag (sticky until both < 96)
TEC >= 128 or REC >= 128 -> ERROR_PASSIVE
TEC >= 256               -> BUS_OFF   (receive errors alone can never do this; REC capped at 255)
ERROR_PASSIVE -> ERROR_ACTIVE once BOTH counters are <= 127
BUS_OFF: no transmit or receive processing is allowed; recovery after
         128 occurrences of 11 consecutive recessive bits -> TEC = REC = 0, ERROR_ACTIVE
         (a dominant bit clears only the current partial 11-bit run)
```

Worked transitions asserted in section `[3]`: 15 tx errors -> `TEC 120`
(still active, warning raised at error #12 = 96); #16 -> `TEC 128` ->
`ERROR_PASSIVE`; #32 -> `TEC 256` -> `BUS_OFF`; 128 rx errors -> `REC 128`
-> `ERROR_PASSIVE` (never `BUS_OFF`, also after 300 more — `REC` clamps at
255); 128 receive successes -> `REC 127` -> `ERROR_ACTIVE`; one tx success
at `TEC 128` -> 127 -> `ERROR_ACTIVE`; 20 × (10 recessive + dominant) -> 0
recovery occurrences; 127 recovery runs -> still `BUS_OFF`, 128th -> recovered.

### 6. Bus health metrics

For every delivered frame of node `i` with sender timestamp `t` and logger
arrival time `a`:

```
latency        L = a - t                       [µs]   (sender/logger clocks aligned well inside one period)
jitter         mean |L_k - L_{k-1}|            and RFC 3550: J += (|L_k - L_{k-1}| - J) / 16
percentiles    linear interpolation on the sorted sample: rank = (n - 1) * p / 100
sequence gap   gap = (seq_k - seq_{k-1}) mod 256
                 gap == 0 -> duplicate, gap == 1 -> in order,
                 2 <= gap <= 128 -> lost gap - 1 frames,  gap > 128 -> late / out-of-order frame
packet loss    (sum of gap losses + frames missed while a node is offline) / (received + lost)
bus load       (frames + error blocks) * 111 bits + error blocks * 14 bits
               -------------------------------------------------------------  (1 Mbit/s, 5.0 s capture)
                          bitrate * duration
offline        node silent when  a - last_arrival > 50 ms (50 missed 1 kHz frames)
                 -> OfflineEvent(last_frame, last_frame + timeout, end, ongoing, missed frames)
```

`111 bits` is a classic CAN 2.0A data frame with 8 data bytes including the
3-bit intermission (`47 + 64`), `14 bits` an active error flag plus error
delimiter; a node's wire share is its delivered frames' bits over the total.
A node that goes silent is detected by the timeout, its missing frames are
estimated from the sender timestamps
(`(end - last_timestamp) // 1000 - 1`).

### 7. Automated diagnosis: rules and scores

| rule | trigger | score (0–100) | evidence | checklist (first action) |
|---|---|---|---|---|
| `NO_TRAFFIC` | `frames_ok == 0` | 100 | blocks seen, nodes never heard | 48 V supply / node LEDs |
| `BUS_OFF` | a `BUS_OFF` transition in a controller history | 98 still off, 90 recovered | full transition history with timestamps, TEC/REC, frames lost | inspect branch cable / CAN_H short |
| `ERROR_PASSIVE` | controller currently `ERROR_PASSIVE` (no bus-off) | 72 | TEC, REC, tx/rx error counts | connector pins, terminator |
| `NODE_OFFLINE` | timeout event (ongoing or resumed) | 88 ongoing, 76 resumed | last frame, timeout, silence, frames missed, other nodes healthy | silent node's connector |
| `EMI_CRC` | checksum errors > 0 and >= framing errors | `min(95, 40 + 12 log10(1 + 10·e))` | CRC-16 / header CRC-8 split, rate, gaps per node | 120 Ω terminations, shield |
| `FRAMING` | framing errors > 0 | `min(95, 40 + 12 log10(1 + 10·e))` | per-class breakdown, resync note | bit-rate / COBS firmware |
| `PACKET_LOSS` | unexplained gap loss > 0 (after subtracting checksum/framing blocks) | `min(93, 40 + 15 log10(1 + lost))` | per-node loss %, max burst, residual | connectors, reset log |
| `LATENCY_SPIKES` | node p99 > 1.5 ms or max > 3 ms | `min(90, 35 + 12 log10(1 + max/100))` | p50 / p99 / max, spike count | priority, staggering, load |
| `BUS_LOAD` | load > 80 % design limit | `min(80, 45 + 150·(load - 0.8))` | wire bits, bitrate, node shares | reduce rate / CAN-FD |

Findings are sorted by score (rule id as tie-break); severity is `OK` with no
finding, `INFO` (< 45), `WARN` (< 75) or `CRITICAL` (>= 75). The primary
finding's five inspection actions are printed in full, each secondary
candidate carries its first check, and two notes (bus load / pooled latency /
jitter, and "re-capture after clearing the top candidate") close the report.

### 8. Simulation harness and scenarios

Six joint nodes (`1..6`: L-hip, L-knee, L-ankle, R-hip, R-knee, R-ankle)
send `TELEMETRY_FAST` every 1 ms in time-division phase
`50 µs · (node - 1)` with `8 µs` Gaussian ready-time jitter (seeded). A
single-server FIFO wire model serialises frames at **111 µs** each
(111 bits at 1 Mbit/s), which gives the nominal per-node latency
`111 · n µs` (111 / 222 / 333 / 444 / 555 / 666 µs) and a deterministic
66.6 % bus load; `simulate_wire()` returns the wire bytes in delivery order
and lets a scenario drop events, replace wire bytes, prepend noise or hold a
node's transmit queue (stall) while preserving sequence order.

| scenario | injected fault |
|---|---|
| S1 nominal | none — 30,000 frames |
| S2 EMI | 8 payload single-bit, 4 header single-bit, 4 payload double-bit, 6 payload bursts (4, 7, 8, 12, 16, 16 bits) = 22 corrupted frames |
| S3 framing | 6 delimiter insertions, 5 tail truncations (4..8 bytes), 4 merged frame pairs (missing delimiter), 2 oversize 150-byte blocks, 3 wrong length fields (header CRC re-signed), 4 invalid fields with valid CRCs, 5 garbage noise blocks, 10 idle delimiters |
| S4 drops + stalls | node 5: 12 × 5-frame drop bursts + stalls 4/7/10 ms; node 6: 8 × 5-frame bursts + stalls 5/8/3 ms; node 2: 10 single drops |
| S5 offline | node 3 silent from sample 2000 (t = 2.000 s); 50 ms timeout; capture ends at 5.000 s |
| S6 bus-off | node 4 CAN_H stub short from 1.000 s: 32 tx errors at 1 kHz -> passive (1.015 s) -> bus-off (1.031 s); 128 recessive slots of 25 µs -> recovered (1.0342 s); frames from samples 1000..1034 lost (35) |
| S7 mixed | 12 EMI bit flips (nodes 1–2), 4 × 5-frame loss bursts (node 6), 80 × 1.5 ms stalls every 60 ms (node 5) |

---

## How It Works

`actuator_bus_diagnostics.py` is a single dependency-free module (~2,500
lines) organised in layers; `main()` runs them in this order:

1. **Checksum layer** — `crc8_bitwise` / `crc16_bitwise`, `CRC8_TABLE` /
   `CRC16_TABLE`, hot-path `crc8` / `crc16`, and section `[1]` with the test
   vectors, the table-vs-bitwise cross-check and the detection-bound sweep.
2. **COBS** — `cobs_worst_case_length`, `cobs_encode`, `cobs_decode`
   (`CobsDecodeError` on a zero code byte or an overrunning code).
3. **Frame codec** — `Frame` (frozen dataclass: `node_id`, `msg_type`, `seq`,
   `timestamp_us`, `payload`, `version`) with `header9()`, `body()`,
   `encode()`; `decode_body()` raises `FrameError(code, detail)`.
4. **`StreamParser`** — `feed(chunk, arrival_us) -> [(Frame, arrival_us)]`,
   `flush()`, per-class `errors` dict, `idle_delimiters`, `blocks_seen`,
   `bytes_in`, `bytes_discarded`.
5. **`CanErrorCounter`** — `transmit_error`, `receive_error`,
   `transmit_success`, `receive_success`, `recessive_bits(n, t_us)`,
   `dominant_bit(t_us)`, `expected_state()`, `warning`, `history` of
   `CanTransition`, `final_view()`; illegal operations in `BUS_OFF` raise
   `CanStateError`.
6. **`TelemetryLogger`** — owns a `StreamParser`, per-node accumulators,
   optional `CanErrorCounter`s (`attach_controller`), and
   `snapshot(end_us) -> BusSnapshot` with `NodeStats` (frames, gap loss,
   trailing loss, duplicates, reordered, max gap, spike frames,
   `LatencyStats`), `OfflineEvent`s, pooled `LatencyStats`, bus load / wire
   bits, `can_final`, `can_history`, `BusOffEvent`s.
7. **Diagnosis engine** — `diagnose(snapshot) -> TroubleshootingReport`
   (severity, headline, ranked `Finding`s with evidence and actions from
   `ACTION_LIBRARY`, notes) and `render_troubleshooting_report()`.
8. **Simulation layer** — `telemetry_payload()` (16-byte joint state from a
   0.9 Hz gait-like motion), `generate_events()`, `simulate_wire()`,
   `run_logger()`, plus `_rebuild_body` / `_xor_bits` / `classify_wire` test
   helpers.
9. **Sections `[1]`–`[12]`** — checksums, codec + parser, CAN state machine,
   S1 nominal, rule self-test, S2–S7, and the field-service summary; every
   section ends with assertions on the measured numbers and the script prints
   `ALL ASSERTIONS PASSED` only if all of them hold.

Every check raises `AssertionError` on failure; the `[12]` summary prints one
row per scenario (frames, error blocks, lost frames, p99/max latency, load,
severity, top rule, headline) and ends with `ALL ASSERTIONS PASSED`.

---

## Usage

Run from the repository root (no arguments, no network, no third-party
packages):

```bash
python3 days/2026-12-23_can-uart-frame-diagnostics/actuator_bus_diagnostics.py
```

It exits with status `0` and prints the full report only when every assertion
passes (~3.1 s, 393 lines, byte-identical on re-runs). The module can also be
imported and driven directly:

```python
from actuator_bus_diagnostics import (
    Frame, MsgType, StreamParser, TelemetryLogger, CanErrorCounter,
    BusState, decode_body, diagnose, cobs_encode, cobs_decode, crc16, crc8,
)

# One telemetry frame: encode to COBS + 0x00, decode back and check the CRC
frame = Frame(node_id=2, msg_type=int(MsgType.TELEMETRY_FAST), seq=7,
              timestamp_us=5000, payload=bytes(16))
wire = frame.encode()
parser = StreamParser()
(delivered, arrival_us), = parser.feed(wire, arrival_us=5233)
print(delivered == frame, arrival_us - frame.timestamp_us)    # True 233

# Corrupt one payload bit: the frame is rejected as crc16 and the next frame still parses
bad = bytearray(frame.body()); bad[15] ^= 0x80
parser.feed(cobs_encode(bytes(bad)) + b"\x00", 0)
print(parser.errors["crc16"])                                  # 1

# CAN error counters: 16 transmit errors -> ERROR_PASSIVE, 16 more -> BUS_OFF
c = CanErrorCounter(4)
for i in range(16):
    c.transmit_error(i)
print(c.state, c.tec)                                          # BusState.ERROR_PASSIVE 128
for i in range(16, 32):
    c.transmit_error(i)
print(c.state, c.tec)                                          # BusState.BUS_OFF 256
for i in range(128):
    c.recessive_bits(11, 100 + i)
print(c.state, c.tec, c.rec)                                   # BusState.ERROR_ACTIVE 0 0
```

To change the bus design, edit the constants at the top (`MAX_PAYLOAD_BYTES`,
`PAYLOAD_SPEC`, `MAX_BLOCK_BYTES`), the CAN thresholds
(`CAN_ERROR_PASSIVE_THRESHOLD`, `CAN_BUS_OFF_THRESHOLD`,
`BUS_OFF_RECOVERY_OCCURRENCES`) or the simulation constants (`SIM_NODES`,
`SIM_PERIOD_US`, `SIM_BITRATE_BPS`, `SIM_WIRE_TIME_US`); the report
re-measures every number automatically.

---

## Verified Output

Output of `python3 days/2026-12-23_can-uart-frame-diagnostics/actuator_bus_diagnostics.py`
(exit status 0, 393 lines, byte-identical on re-runs from a clean clone;
captured from the repository checkout):

```text
==============================================================================
Actuator Bus Frame Diagnostics -- CAN/UART Frame Parser, CRC, Bus Health Report  --  2026-12-23 (Day 7)
==============================================================================

==============================================================================
[1] Checksum layer: CRC-16/CCITT-FALSE (0x1021) and CRC-8/SMBUS (0x07) verification
==============================================================================
    CRC-16/CCITT-FALSE vector     : '123456789' -> 0x29B1 (table) / 0x29B1 (bitwise)   expected 0x29B1
    CRC-8/SMBUS vector            : '123456789' -> 0xF4 (table) / 0xF4 (bitwise)       expected 0xF4
    empty input                   : CRC-16 0xFFFF, CRC-8 0x00
    table vs bitwise              : 4,000 CRCs over 2,000 random buffers (0..64 bytes) -> 0 mismatches
    CRC-16 detection, 28-byte frame body (224 bits incl. CRC-16):
      single-bit                  : 224 / 224  (100.00 %)
      double-bit (exhaustive)     : 24,976 / 24,976  (100.00 %)
      triple-bit (5,000 random)   : 5,000 / 5,000  (100.00 %)
      bursts 2..16 bits (1,500)   : 1,500 / 1,500  (100.00 %)  [guaranteed: degree 16]
      bursts 17..48 bits (10,000) : 10,000 / 10,000  (100.00 %)  [random long burst: 1 - 2^-16]
    CRC-8 detection, header + CRC byte (10 bytes, 80 bits):
      single-bit                  : 80 / 80  (100.00 %)
      bursts 2..8 bits (350)      : 350 / 350  (100.00 %)  [guaranteed: degree 8]
      triple-bit (1,000 random)   : 1,000 / 1,000  (100.00 %)  [odd weight: (x+1) factor]
      double-bit (exhaustive)     : 3,160 / 3,160  (100.00 %)  [0 slips to the frame CRC-16 -> combined 3,160 / 3,160]
    checksum layer verified: table == bitwise, vectors match, detection bounds measured

==============================================================================
[2] COBS framing, frame codec round-trip and stream parser
==============================================================================
    COBS round trip               : 300/300 lengths (1..300, random bytes incl. 0x00) exact; blocks containing 0x00: 0
    worst-case bound n + n//254 + 1: holds for 300/300; 254 non-zero bytes -> 256 encoded bytes (bound 256)
    corner inputs                 : 9/9 exact (single zero, 5 zeros, 253/254/255 non-zero, leading/trailing zero, 1..254 ramp)
    max frame on the wire         : body 60 bytes -> COBS block 61 bytes + 0x00 = 62 bytes (header 10 + payload 48 + crc16 2)
    frame round trip              : 9/9 typed frames (7 message types, fixed + variable payloads)
    wire corruption -> parser class:
      truncated body (10 bytes)                      -> truncated
      header bit flip (payload_len)                  -> header_crc8
      payload bit flip                               -> crc16
      payload_len 48, body 28, header CRC valid      -> length_mismatch
      version 2, both CRCs valid                     -> bad_version
      node_id 0, both CRCs valid                     -> bad_node_id
      msg_type 0x7F, both CRCs valid                 -> bad_msg_type
      16-byte type with 12-byte payload, CRCs valid  -> bad_payload_size
      COBS code overruns block                       -> cobs_decode
      oversize block (65 bytes)                      -> oversize_block
      block without trailing delimiter               -> unterminated
    rejection table               : 11/11 corruptions classified exactly; 0 accepted
    fragmented stream             : 500 frames / 1-byte chunks -> 500/500; random 1..23-byte chunks (1282 chunks) -> 500/500, 0 errors
    delimiter position            : arrival_us = end of the chunk containing 0x00 (last arrival 15000 = stream length 15000)
    resync after a bad block      : good + corrupt + good -> 2/2 good frames decoded, 1 error, stream continues
    random frame round trip       : 1,000/1,000 frames decoded identical
    COBS + frame codec + stream parser verified

==============================================================================
[3] CAN error-confinement state machine: TEC/REC, ERROR_PASSIVE, BUS_OFF, recovery
==============================================================================
    tx errors  1..15              : TEC 0 -> 120, ERROR_ACTIVE (warning flag at TEC 96 = error #12)
    tx error   #16                : TEC 120 -> 128  ERROR_ACTIVE -> ERROR_PASSIVE
    tx errors  #17..31            : TEC 128 -> 248  ERROR_PASSIVE
    tx error   #32                : TEC 248 -> 256  ERROR_PASSIVE -> BUS_OFF  (bus-off rule: TEC only)
    rx errors 1..127              : REC 0 -> 127, ERROR_ACTIVE; #128 -> REC 128, ERROR_PASSIVE (TEC stays 0)
    rx errors 129..428            : REC clamped at 255, stays ERROR_PASSIVE, never BUS_OFF (0 bus-off transitions)
    128 receive successes         : REC 255 -> 127  ERROR_PASSIVE -> ERROR_ACTIVE
    tx success at TEC 128         : TEC 128 -> 127  ERROR_PASSIVE -> ERROR_ACTIVE (both counters <= 127)
    bus-off recovery              : 20 x (10 recessive + dominant) -> 0 occurrences; 5+5 bits -> 0; +1 bit -> 1 occurrence
                                   127 x 11 recessive bits -> still BUS_OFF; 128th -> ERROR_ACTIVE, TEC 0, REC 0
    illegal ops while BUS_OFF     : transmit_error / transmit_success / receive_error / receive_success -> 4/4 raise CanStateError
    recovery slot outside BUS_OFF : 1/1 raises CanStateError
    randomised invariant          : 4,000 events (seeded) -> state == expected_state() at every step, 36 state changes == 36 logged transitions
    final                        : ERROR_PASSIVE (TEC 194, REC 6), tx_errors 420, rx_errors 331
    CAN error-confinement state machine verified

==============================================================================
[4] S1 - Nominal 6-node 1 kHz telemetry bus (5.0 s, 1 Mbit/s classic CAN)
==============================================================================
    injected                   : none - 30,000 telemetry frames, TDM phase 0..250 us, 8 us ready-time jitter
    frames decoded             : 30,000 / 30,000 expected (100.000 %)
    error blocks               : 0 (0.000 % of blocks)   [none]
    sequence                   : lost_gap=0  lost_trailing=0  total_loss=0.000 %  duplicates=0  idle_delimiters=0
    latency pooled [us]        : mean=388.4  p50=388.5  p95=670.0  p99=678.0  max=694
    jitter pooled [us]         : mean|d|=9.3  p95|d|=22.0  rfc3550=8.0
    bus load                   : 66.6 %  (3,330,000 wire bits in 5.0 s at 1.0 Mbit/s)
    per-node:
      node  role      frames   lost   loss%    p50us    p99us    maxus  spikes   share
         1  L-hip     5,000      0    0.00    111.0    130.0      139       0   16.7%
         2  L-knee    5,000      0    0.00    222.0    241.0      250       0   16.7%
         3  L-ankle   5,000      0    0.00    333.0    352.0      361       0   16.7%
         4  R-hip     5,000      0    0.00    444.0    463.0      472       0   16.7%
         5  R-knee    5,000      0    0.00    555.0    574.0      583       0   16.7%
         6  R-ankle   5,000      0    0.00    666.0    685.0      694       0   16.7%
    ------------------------ FIELD TROUBLESHOOTING REPORT ------------------------
    verdict        : OK
    candidates     : none - no anomaly class triggered
    note           : bus load 66.6 % (design limit 80 %), pooled latency p50 388.5 us / p99 678.0 us,
                     jitter mean|d| 9.3 us, 0 losses
    note           : baseline saved: reuse this capture as the reference for the next inspection.

==============================================================================
[5] Diagnostic rule self-test on synthetic snapshots (dataclasses.replace of S1)
==============================================================================
    variant 'all nodes silent'      : severity CRITICAL, rules ('NO_TRAFFIC',)
    variant 'load 86 %'             : severity WARN, rules ('BUS_LOAD',)
    variant 'node 2 error-passive'  : severity WARN, rules ('ERROR_PASSIVE',)
    variant '30 CRC-16 failures'    : severity WARN, rules ('EMI_CRC',)
    rule self-test                 : 4/4 synthetic variants classified as expected

==============================================================================
[6] S2 - EMI bit flips: 22 corrupted frames (single-bit, double-bit, bursts 4..16 bits)
==============================================================================
    injected                   : 8 payload single-bit, 4 header single-bit, 4 payload double-bit, 6 payload bursts (4..16 bits)
    frames decoded             : 29,978 / 30,000 expected (99.927 %)
    error blocks               : 22 (0.073 % of blocks)   [crc16=18  header_crc8=4]
    sequence                   : lost_gap=22  lost_trailing=0  total_loss=0.073 %  duplicates=0  idle_delimiters=0
    latency pooled [us]        : mean=388.6  p50=417.0  p95=670.0  p99=679.0  max=696
    jitter pooled [us]         : mean|d|=9.1  p95|d|=22.0  rfc3550=9.6
    bus load                   : 66.6 %  (3,330,308 wire bits in 5.0 s at 1.0 Mbit/s)
    per-node:
      node  role      frames   lost   loss%    p50us    p99us    maxus  spikes   share
         1  L-hip     4,996      4    0.08    111.0    129.0      141       0   16.7%
         2  L-knee    4,996      4    0.08    222.0    240.0      252       0   16.7%
         3  L-ankle   4,996      4    0.08    333.0    351.0      363       0   16.7%
         4  R-hip     4,996      4    0.08    444.0    462.0      474       0   16.7%
         5  R-knee    4,997      3    0.06    555.0    573.0      585       0   16.7%
         6  R-ankle   4,997      3    0.06    666.0    684.0      696       0   16.7%
    ------------------------ FIELD TROUBLESHOOTING REPORT ------------------------
    verdict        : WARN
    candidates (ranked by score):
      #1 [EMI_CRC] score  68.1  EMI / signal-integrity bit flips: 22 CRC-rejected blocks (0.073 % of frames, 1 in 1,364)
          evidence  : frame CRC-16 failures 18, header CRC-8 failures 4, COBS/framing errors 0; every
                      corrupted block was rejected before delivery (0 corrupted frames accepted); sequence
                      gaps per node: node 1: 4, node 2: 4, node 3: 4, node 4: 4, node 5: 3, node 6: 3
      recommended actions for #1 [EMI_CRC]:
        1. Verify the 120 ohm termination resistor at both physical ends of the trunk (60 ohm
           across CAN_H-CAN_L with power off); a missing terminator doubles edges and raises
           CRC errors.
        2. Check the shield: 360-degree gland termination at the drive-side entry and single-
           point ground; do not leave a floating shield stub at the node end.
        3. Separate the motor-phase and brake harness from the CAN/telemetry harness (>= 50 mm,
           cross at 90 degrees) and keep them in separate conduits.
        4. Measure CAN_H/CAN_L ringing and common-mode noise at the affected node with an
           oscilloscope, triggered on the 1 kHz telemetry frame.
        5. Check the ground potential difference between the drive and the joint controller (<
           1 V); fit a common-mode choke or isolated transceiver if it is larger.
    note           : bus load 66.6 %, pooled latency p50 417.0 us / p99 679.0 us, jitter mean|d| 9.1 us

==============================================================================
[7] S3 - COBS framing corruption: delimiter contamination, truncation, merge, oversize, bad fields
==============================================================================
    injected                   : 6 delimiter insertions, 5 tail truncations, 4 merged frame pairs, 2 oversize blocks, 3 wrong length fields, 4 invalid fields, 5 noise blocks, 10 idle delimiters
    frames decoded             : 29,972 / 30,000 expected (99.907 %)
    error blocks               : 35 (0.117 % of blocks)   [header_crc8=3  cobs_decode=16  length_mismatch=10  oversize_block=2  bad_version=1  bad_node_id=1  bad_msg_type=1  bad_payload_size=1]
    sequence                   : lost_gap=28  lost_trailing=0  total_loss=0.093 %  duplicates=0  idle_delimiters=10
    latency pooled [us]        : mean=388.5  p50=419.0  p95=670.0  p99=678.0  max=694
    jitter pooled [us]         : mean|d|=9.1  p95|d|=22.0  rfc3550=10.2
    bus load                   : 66.6 %  (3,331,267 wire bits in 5.0 s at 1.0 Mbit/s)
    per-node:
      node  role      frames   lost   loss%    p50us    p99us    maxus  spikes   share
         1  L-hip     4,995      5    0.10    111.0    129.0      139       0   16.6%
         2  L-knee    4,994      6    0.12    222.0    240.0      250       0   16.6%
         3  L-ankle   4,995      5    0.10    333.0    351.0      361       0   16.6%
         4  R-hip     4,996      4    0.08    444.0    462.0      472       0   16.6%
         5  R-knee    4,995      5    0.10    555.0    573.0      583       0   16.6%
         6  R-ankle   4,997      3    0.06    666.0    684.0      694       0   16.7%
    ------------------------ FIELD TROUBLESHOOTING REPORT ------------------------
    verdict        : WARN
    candidates (ranked by score):
      #1 [FRAMING] score  70.1  COBS / framing corruption: 32 malformed blocks (0.107 %, 1 in 938 frames)
          evidence  : cobs_decode=16, length_mismatch=10, oversize_block=2, bad_version=1, bad_node_id=1,
                      bad_msg_type=1, bad_payload_size=1; delimiter (0x00) contamination, truncated or
                      merged frames, a wrong length field and oversize blocks all land here; the parser
                      resynchronised on the next delimiter after every bad block; checksum failures seen on
                      well-framed blocks: 3
      recommended actions for #1 [FRAMING]:
        1. Confirm that bitrate and sample point are identical on every node and the logger (1
           Mbit/s, sample point 80 %).
        2. Check the node firmware: no 0x00 may appear inside a COBS block (every block must
           end with its delimiter) and the length field must match the payload.
        3. Check the receiver FIFO/DMA watermark for overrun: a dropped byte turns into a
           truncated or merged block under burst load.
        4. Inspect the connector and pin crimp of the branch where corrupt blocks cluster; an
           intermittent contact cuts a frame mid-transmission.
        5. Dump the raw block in hex around the first failure (parser.bytes_discarded) to see
           which error class precedes it.
    note           : bus load 66.6 %, pooled latency p50 419.0 us / p99 678.0 us, jitter mean|d| 9.1 us

==============================================================================
[8] S4 - Intermittent drops and transmit stalls: loss bursts plus latency spikes
==============================================================================
    injected                   : node 5: 12 x 5-frame drop bursts + 3 stalls (4/7/10 ms); node 6: 8 x 5-frame bursts + 3 stalls (5/8/3 ms); node 2: 10 single drops
    frames decoded             : 29,890 / 30,000 expected (99.633 %)
    error blocks               : 0 (0.000 % of blocks)   [none]
    sequence                   : lost_gap=110  lost_trailing=0  total_loss=0.367 %  duplicates=0  idle_delimiters=0
    latency pooled [us]        : mean=393.5  p50=354.0  p95=670.0  p99=679.1  max=10211
    jitter pooled [us]         : mean|d|=13.0  p95|d|=23.0  rfc3550=9.6
    bus load                   : 66.4 %  (3,317,790 wire bits in 5.0 s at 1.0 Mbit/s)
    per-node:
      node  role      frames   lost   loss%    p50us    p99us    maxus  spikes   share
         1  L-hip     5,000      0    0.00    111.0    130.0      888       0   16.7%
         2  L-knee    4,990     10    0.20    222.0    242.0    1,321       0   16.7%
         3  L-ankle   5,000      0    0.00    333.0    353.0    1,432       0   16.7%
         4  R-hip     5,000      0    0.00    444.0    464.0    1,543       1   16.7%
         5  R-knee    4,940     60    1.20    555.0    577.0   10,211      22   16.5%
         6  R-ankle   4,960     40    0.80    666.0    687.0    8,217      17   16.6%
    ------------------------ FIELD TROUBLESHOOTING REPORT ------------------------
    verdict        : WARN
    candidates (ranked by score):
      #1 [PACKET_LOSS] score  70.7  Packet loss / sequence gaps: 110 frames missing (0.37 % of received + missing)
          evidence  : per node: node 5: 60 (1.20 %, max burst 5), node 6: 40 (0.80 %, max burst 5), node 2:
                      10 (0.20 %, max burst 1); gaps occur on 3 node(s); no checksum or framing errors
                      accompany the gaps, i.e. the frames never reached the logger (connector chatter, node
                      reset, a bus-off node, or a dropped transmit slot)
      recommended actions for #1 [PACKET_LOSS]:
        1. Find the node(s) that lose sequence numbers and inspect their connectors and crimps
           (contact resistance, pin retention, strain relief).
        2. Check the node reset / supply-dip log: a brown-out reset loses frames without any
           bus error.
        3. Check the host/logger scheduling: a logger thread that misses its deadline drops
           frames in its ring buffer (real-time priority, larger ring).
        4. Confirm the bus load stays below the 80 % design limit; arbitration starvation at
           high load delays and eventually drops frames.
        5. If one node loses bursts at a fixed period, look at that node's firmware loop
           (telemetry task blocked by a slower task).
      #2 [LATENCY_SPIKES] score  59.2  Latency spikes on node(s) 5, 6: max 10.21 ms, p99 0.69 ms (pooled p99 679 us)
          evidence  : node 5: p50 555 us, p99 577 us, max 10211 us, 22 frames > 1500 us; node 6: p50 666 us,
                      p99 687 us, max 8217 us, 17 frames > 1500 us; pooled latency p50 354 us, p95 670 us;
                      spikes appear on 2 node(s) while bus load is 66.4 %
        first check for #2: Identify the node(s) with latency spikes and check whether they coincide with frame
                         loss, retransmission (TEC/REC) or high bus load.
    note           : candidates are ranked by score; after clearing the top one, re-capture and confirm the
                     remaining candidates are gone.
    note           : bus load 66.4 %, pooled latency p50 354.0 us / p99 679.1 us, jitter mean|d| 13.0 us

==============================================================================
[9] S5 - Node 3 cable disconnect (L-ankle): offline timeout after 2.000 s
==============================================================================
    injected                   : node 3 stops transmitting from sample 2000 (t = 2.000 s); 50 ms offline timeout, capture ends at 5.000 s
    frames decoded             : 27,000 / 30,000 expected (90.000 %)
    error blocks               : 0 (0.000 % of blocks)   [none]
    sequence                   : lost_gap=0  lost_trailing=3000  total_loss=10.000 %  duplicates=0  idle_delimiters=0
    latency pooled [us]        : mean=357.7  p50=337.0  p95=662.0  p99=675.0  max=697
    jitter pooled [us]         : mean|d|=9.1  p95|d|=22.0  rfc3550=6.8
    bus load                   : 59.9 %  (2,997,000 wire bits in 5.0 s at 1.0 Mbit/s)
    per-node:
      node  role      frames   lost   loss%    p50us    p99us    maxus  spikes   share
         1  L-hip     5,000      0    0.00    111.0    129.0      142       0   18.5%
         2  L-knee    5,000      0    0.00    222.0    240.0      253       0   18.5%
         3  L-ankle   2,000   3000   60.00    333.0    351.0      364       0    7.4%
         4  R-hip     5,000      0    0.00    341.0    460.0      475       0   18.5%
         5  R-knee    5,000      0    0.00    452.0    571.0      586       0   18.5%
         6  R-ankle   5,000      0    0.00    563.0    682.0      697       0   18.5%
    offline event              : node 3 last frame 1.999 s -> timeout at 2.049 s, ONGOING to 5.000 s, 3000.7 ms, ~3000 frames missed
    ------------------------ FIELD TROUBLESHOOTING REPORT ------------------------
    verdict        : CRITICAL
    candidates (ranked by score):
      #1 [NODE_OFFLINE] score  88.0  Node 3 offline: silent for 3000.7 ms while 5 other node(s) keep delivering
          evidence  : node 3: last frame 1.999 s, timeout fired 2.049 s, silent to the end of capture
                      (3000.7 ms, about 3000 frames missed); remaining node(s) 1, 2, 4, 5, 6: 0 errors, 0
                      lost frames
      recommended actions for #1 [NODE_OFFLINE]:
        1. Check the silent node's connector first: unseated plug, bent pin, pulled crimp or
           broken conductor in the branch cable.
        2. Reseat the connector and wiggle the cable while watching the live telemetry counter:
           an intermittent contact shows up as sequence gaps before the node disappears again.
        3. Measure the node's supply voltage and power LED; a node that lost power looks
           identical on the bus (it stops transmitting).
        4. Swap the node's branch cable or the node itself with a known-good one to separate
           harness from controller, and check CAN_H-CAN_L continuity of that branch.
    note           : bus load 59.9 %, pooled latency p50 337.0 us / p99 675.0 us, jitter mean|d| 9.1 us

==============================================================================
[10] S6 - Sustained transmit fault: node 4 ERROR_PASSIVE -> BUS_OFF -> recovery
==============================================================================
    injected                   : node 4 CAN_H stub short from 1.000 s: 16 tx errors -> ERROR_PASSIVE (1.015 s), 32 -> BUS_OFF (1.031 s), 128 recessive-bit slots -> ERROR_ACTIVE (1.0342 s), 35 frames lost
    frames decoded             : 29,965 / 30,000 expected (99.883 %)
    error blocks               : 0 (0.000 % of blocks)   [none]
    sequence                   : lost_gap=35  lost_trailing=0  total_loss=0.117 %  duplicates=0  idle_delimiters=0
    latency pooled [us]        : mean=388.1  p50=356.0  p95=670.0  p99=679.0  max=694
    jitter pooled [us]         : mean|d|=9.3  p95|d|=23.0  rfc3550=7.0
    bus load                   : 66.5 %  (3,326,115 wire bits in 5.0 s at 1.0 Mbit/s)
    per-node:
      node  role      frames   lost   loss%    p50us    p99us    maxus  spikes   share   can_state (TEC, REC)
         1  L-hip     5,000      0    0.00    111.0    131.0      139       0   16.7%   ERROR_ACTIVE (TEC 0, REC 0)
         2  L-knee    5,000      0    0.00    222.0    242.0      250       0   16.7%   ERROR_ACTIVE (TEC 0, REC 0)
         3  L-ankle   5,000      0    0.00    333.0    353.0      361       0   16.7%   ERROR_ACTIVE (TEC 0, REC 0)
         4  R-hip     4,965     35    0.70    444.0    464.0      472       0   16.6%   ERROR_ACTIVE (TEC 0, REC 0)
         5  R-knee    5,000      0    0.00    555.0    575.0      583       0   16.7%   ERROR_ACTIVE (TEC 0, REC 0)
         6  R-ankle   5,000      0    0.00    666.0    686.0      694       0   16.7%   ERROR_ACTIVE (TEC 0, REC 0)
    bus-off event              : node 4 entered 1.0310 s, recovered 1.0342 s, downtime 3.20 ms
    can transition             : node 4 ERROR_ACTIVE -> ERROR_PASSIVE @ 1.0150 s, TEC 128, REC 0  [transmit_error (TEC 120 -> 128)]
    can transition             : node 4 ERROR_PASSIVE -> BUS_OFF @ 1.0310 s, TEC 256, REC 0  [transmit_error (TEC 248 -> 256): TEC reached 256 -> BUS_OFF]
    can transition             : node 4 BUS_OFF -> ERROR_ACTIVE @ 1.0342 s, TEC 0, REC 0  [bus-off recovery complete (128 x 11 consecutive recessive bits)]
    ------------------------ FIELD TROUBLESHOOTING REPORT ------------------------
    verdict        : CRITICAL
    candidates (ranked by score):
      #1 [BUS_OFF] score  90.0  CAN controller BUS_OFF on node 4 at 1.031 s, recovered after 3.20 ms at 1.034 s
          evidence  : controller history: ERROR_ACTIVE->ERROR_PASSIVE at 1.015 s (TEC 128, REC 0);
                      ERROR_PASSIVE->BUS_OFF at 1.031 s (TEC 256, REC 0); BUS_OFF->ERROR_ACTIVE at 1.034 s
                      (TEC 0, REC 0); node 4 transmitted nothing meanwhile and lost 35 frames (sequence
                      gap); the other nodes kept delivering
      recommended actions for #1 [BUS_OFF]:
        1. Inspect the affected node's branch cable and connector first: a CAN_H/CAN_L short to
           GND or 48 V, a swapped pin or a bent crimp is the usual cause of repeated transmit
           errors.
        2. Power the node off and measure CAN_H and CAN_L to GND and to each other at the node
           connector (about 2.5 V idle on both; neither shorted to 0 V or the 48 V rail).
        3. Keep stubs at the node shorter than 0.3 m and make sure the node is not wired past
           the 120 ohm terminator.
        4. After the fault is cleared, power-cycle the node (or wait for the 128 x 11
           recessive-bit bus-off recovery) and confirm TEC/REC return to 0.
        5. Check the node's transceiver supply (3.3 V/5 V) and its error LED / fault bit before
           re-enabling the joint.
      #2 [PACKET_LOSS] score  63.3  Packet loss / sequence gaps: 35 frames missing (0.12 % of received + missing)
          evidence  : per node: node 4: 35 (0.70 %, max burst 35); gaps occur on 1 node(s); no checksum or
                      framing errors accompany the gaps, i.e. the frames never reached the logger (connector
                      chatter, node reset, a bus-off node, or a dropped transmit slot)
        first check for #2: Find the node(s) that lose sequence numbers and inspect their connectors and crimps
                         (contact resistance, pin retention, strain relief).
    note           : candidates are ranked by score; after clearing the top one, re-capture and confirm the
                     remaining candidates are gone.
    note           : bus load 66.5 %, pooled latency p50 356.0 us / p99 679.0 us, jitter mean|d| 9.3 us

==============================================================================
[11] S7 - Mixed field incident: EMI on nodes 1-2, loss bursts on node 6, periodic stalls on node 5
==============================================================================
    injected                   : 12 EMI bit flips (nodes 1-2), 4 x 5-frame loss bursts (node 6), 80 x 1.5 ms transmit stalls (node 5)
    frames decoded             : 29,968 / 30,000 expected (99.893 %)
    error blocks               : 12 (0.040 % of blocks)   [crc16=12]
    sequence                   : lost_gap=32  lost_trailing=0  total_loss=0.107 %  duplicates=0  idle_delimiters=0
    latency pooled [us]        : mean=391.4  p50=359.5  p95=671.0  p99=681.0  max=1689
    jitter pooled [us]         : mean|d|=15.4  p95|d|=23.0  rfc3550=9.3
    bus load                   : 66.6 %  (3,327,948 wire bits in 5.0 s at 1.0 Mbit/s)
    per-node:
      node  role      frames   lost   loss%    p50us    p99us    maxus  spikes   share
         1  L-hip     4,994      6    0.12    111.0    130.0      141       0   16.7%
         2  L-knee    4,994      6    0.12    222.0    241.0      252       0   16.7%
         3  L-ankle   5,000      0    0.00    333.0    352.0      363       0   16.7%
         4  R-hip     5,000      0    0.00    444.0    463.0      474       0   16.7%
         5  R-knee    5,000      0    0.00    555.0   1662.0    1,689      80   16.7%
         6  R-ankle   4,980     20    0.40    666.0    685.0      696       0   16.6%
    ------------------------ FIELD TROUBLESHOOTING REPORT ------------------------
    verdict        : WARN
    candidates (ranked by score):
      #1 [EMI_CRC] score  65.0  EMI / signal-integrity bit flips: 12 CRC-rejected blocks (0.040 % of frames, 1 in 2,498)
          evidence  : frame CRC-16 failures 12, header CRC-8 failures 0, COBS/framing errors 0; every
                      corrupted block was rejected before delivery (0 corrupted frames accepted); sequence
                      gaps per node: node 1: 6, node 2: 6, node 6: 20
      recommended actions for #1 [EMI_CRC]:
        1. Verify the 120 ohm termination resistor at both physical ends of the trunk (60 ohm
           across CAN_H-CAN_L with power off); a missing terminator doubles edges and raises
           CRC errors.
        2. Check the shield: 360-degree gland termination at the drive-side entry and single-
           point ground; do not leave a floating shield stub at the node end.
        3. Separate the motor-phase and brake harness from the CAN/telemetry harness (>= 50 mm,
           cross at 90 degrees) and keep them in separate conduits.
        4. Measure CAN_H/CAN_L ringing and common-mode noise at the affected node with an
           oscilloscope, triggered on the 1 kHz telemetry frame.
        5. Check the ground potential difference between the drive and the joint controller (<
           1 V); fit a common-mode choke or isolated transceiver if it is larger.
      #2 [PACKET_LOSS] score  62.8  Packet loss / sequence gaps: 32 frames missing (0.11 % of received + missing)
          evidence  : per node: node 6: 20 (0.40 %, max burst 5), node 1: 6 (0.12 %, max burst 1), node 2: 6
                      (0.12 %, max burst 1); gaps occur on 3 node(s); 12 checksum-rejected + 0 framing-
                      corrupted blocks explain part of the gaps; 20 frames vanished without any block
                      reaching the logger (connector chatter, node reset, or a dropped transmit slot)
        first check for #2: Find the node(s) that lose sequence numbers and inspect their connectors and crimps
                         (contact resistance, pin retention, strain relief).
      #3 [LATENCY_SPIKES] score  50.0  Latency spikes on node(s) 5: max 1.69 ms, p99 1.66 ms (pooled p99 681 us)
          evidence  : node 5: p50 555 us, p99 1662 us, max 1689 us, 80 frames > 1500 us; pooled latency p50
                      360 us, p95 671 us; spikes appear on 1 node(s) while bus load is 66.6 %
        first check for #3: Identify the node(s) with latency spikes and check whether they coincide with frame
                         loss, retransmission (TEC/REC) or high bus load.
    note           : candidates are ranked by score; after clearing the top one, re-capture and confirm the
                     remaining candidates are gone.
    note           : bus load 66.6 %, pooled latency p50 359.5 us / p99 681.0 us, jitter mean|d| 15.4 us

==============================================================================
[12] Field service summary - all scenarios
==============================================================================
    ID   frames   err  lost_gap  lost_off    p99us    maxus  load%  severity  top rule        headline
    S1   30,000     0         0         0      678      694   66.6  OK        none            no anomalies detected
    S2   29,978    22        22         0      679      696   66.6  WARN      EMI_CRC         EMI_CRC: EMI / signal-integrity bit flips: 22 CRC-rejected bl...
    S3   29,972    35        28         0      678      694   66.6  WARN      FRAMING         FRAMING: COBS / framing corruption: 32 malformed blocks (0.10...
    S4   29,890     0       110         0      679   10,211   66.4  WARN      PACKET_LOSS     PACKET_LOSS: Packet loss / sequence gaps: 110 frames missing ...
    S5   27,000     0         0      3000      675      697   59.9  CRITICAL  NODE_OFFLINE    NODE_OFFLINE: Node 3 offline: silent for 3000.7 ms while 5 ot...
    S6   29,965     0        35         0      679      694   66.5  CRITICAL  BUS_OFF         BUS_OFF: CAN controller BUS_OFF on node 4 at 1.031 s, recover...
    S7   29,968    12        32         0      681    1,689   66.6  WARN      EMI_CRC         EMI_CRC: EMI / signal-integrity bit flips: 12 CRC-rejected bl...

    checked: 1 nominal bus (0 false alarms), 6 fault scenarios, 4 diagnosis-rule variants,
             11 wire-corruption classes, 3 CRC/COBS/parser unit sections,
             CAN error-counter climb, receive-only path, bus-off recovery boundary.

    ALL ASSERTIONS PASSED

==============================================================================
End of report
==============================================================================
```

---

## What Is Checked

* **Checksum layer `[1]`** — CRC-16/CCITT-FALSE and CRC-8/SMBUS test vectors
  (`0x29B1`, `0xF4`) for both table and bitwise implementations, empty-input
  values (`0xFFFF`, `0x00`), 4,000 CRCs over 2,000 random buffers with 0
  table-vs-bitwise mismatches; CRC-16 on the 224-bit real frame body: 224/224
  single-bit, 24,976/24,976 exhaustive double-bit, 5,000/5,000 triple-bit,
  1,500/1,500 bursts of 2..16 bits, 10,000/10,000 bursts of 17..48 bits;
  CRC-8 on the 80-bit header + CRC block: 80/80 single-bit, 350/350 bursts of
  2..8 bits, 1,000/1,000 triple-bit, 3,160/3,160 exhaustive double-bit, with
  every slip (none here) checked to be caught by the frame CRC-16.
* **COBS and codec `[2]`** — round trip for all lengths 1..300 with random
  bytes including `0x00`, 0 encoded blocks contain `0x00`, the
  `n + n//254 + 1` bound holds for all 300, 254 non-zero bytes encode to
  256, 9/9 corner inputs, maximum wire size 62 bytes; 9/9 typed frames
  (7 message types, fixed and variable payloads) and 1,000/1,000 random frames
  decode identically; 11/11 wire corruptions classified exactly with 0
  accepted (`truncated`, `header_crc8`, `crc16`, `length_mismatch`,
  `bad_version`, `bad_node_id`, `bad_msg_type`, `bad_payload_size`,
  `cobs_decode`, `oversize_block`, `unterminated`); 500/500 frames recovered
  from 1-byte chunks and from random 1..23-byte chunks (1,282 chunks), arrival
  time = end of the chunk holding the delimiter, and resynchronisation after a
  corrupted block between two good frames.
* **CAN state machine `[3]`** — exact `TEC` arithmetic (15 -> 120, 16 -> 128
  passive, 31 -> 248, 32 -> 256 bus-off), warning flag at 96, receive-only
  path to `REC 128` passive and clamp at 255 with 0 bus-off transitions, 128
  receive successes back to `ERROR_ACTIVE` at `REC 127`, one transmit success
  at `TEC 128` back to `ERROR_ACTIVE`, bus-off recovery boundary (127 runs
  still off, 128th recovers and resets both counters), dominant-bit
  interruption of the 11-bit run and partial runs (5 + 5 + 1), 4/4 illegal
  operations in `BUS_OFF` raise `CanStateError`, recovery slot outside
  `BUS_OFF` raises, and a 4,000-event randomised run where
  `state == expected_state()` at every step and every state change is logged.
* **S1 nominal** — 30,000 frames, 0 error blocks, 0 loss, 0 duplicates,
  0 offline events, total expected 30,000, bus load 66.6 % within `0.0005` of
  2/3, per-node p50 within 2 µs of `111·n`, wire share 16.7 % per node,
  pooled p50 388.5 µs, p99 < 740 µs, max < 760 µs, jitter mean `|Δ|` 9.3 µs,
  and `diagnose()` returns `OK` with an empty finding list.
* **Rule self-test `[5]`** — synthetic snapshots that `dataclasses.replace`
  the S1 snapshot: all nodes silent -> `NO_TRAFFIC` (`CRITICAL`), load 86 % ->
  `BUS_LOAD`, node 2 error-passive -> `ERROR_PASSIVE`, 30 CRC-16 failures ->
  `EMI_CRC`.
* **S2 EMI** — 22 corrupted frames all rejected before delivery (18 CRC-16,
  4 header CRC-8, 0 framing), per-node gap counts equal the number of
  corrupted frames on that node (4/4/4/4/3/3), no latency change, top finding
  `EMI_CRC` score 68.1, severity `WARN`, and no `PACKET_LOSS` (all gaps are
  explained by the rejected blocks).
* **S3 framing** — 35 error blocks in the measured split (16 `cobs_decode`,
  10 `length_mismatch`, 3 `header_crc8`, 2 `oversize_block`, one each of the
  four invalid-field classes), 28 frames lost, max sequence gap 2 (the four
  merged pairs), 10 idle delimiters counted separately, top finding `FRAMING`
  score 70.1, severity `WARN`.
* **S4 drops + stalls** — 110 frames lost in the exact per-node split
  (node 5 60, node 6 40, node 2 10), max burst 5, no error blocks, loss rate
  0.367 %, bus load 66.4 %, node 5 max latency 10,211 µs (10 ms stall) with
  22 spike frames, node 6 max 8,217 µs with 17 spikes, one spill-over spike
  on node 4 (1,543 µs), nodes 1–3 spike-free, top finding `PACKET_LOSS` 70.7
  and secondary `LATENCY_SPIKES` 59.2, no `EMI_CRC`, no `NODE_OFFLINE`.
* **S5 offline** — node 3 has 2,000 frames, `lost_gap = 0`,
  `lost_trailing = 3,000` (60.0 %), one ongoing `OfflineEvent` with last frame
  1,999,349 µs, timeout at 2,049,349 µs (+50,000), duration 3,000,651 µs and
  3,000 missed frames; the other five nodes have 0 loss; bus load 59.9 %;
  the single finding is `NODE_OFFLINE` score 88.0 (`CRITICAL`).
* **S6 bus-off** — transitions logged at 1.0150 s (`TEC 128`, passive),
  1.0310 s (`TEC 256`, `BUS_OFF`) and 1.0342 s (recovery, `TEC 0`, `REC 0`),
  downtime 3.20 ms, 35 frames lost as one sequence gap of 35 (0.70 %), the
  other nodes at 0 loss with `max_rec = 1`, no offline event (36 ms silence
  is below the 50 ms timeout), top finding `BUS_OFF` score 90.0
  (`CRITICAL`) and secondary `PACKET_LOSS` 63.3.
* **S7 mixed** — 12 CRC-16 failures (nodes 1–2), 20 unexplained losses on
  node 6 (max burst 5), 80 stalls on node 5 with p99 1,662 µs and max
  1,689 µs, 32 gap losses in total, three ranked findings `EMI_CRC` 65.0,
  `PACKET_LOSS` 62.8, `LATENCY_SPIKES` 50.0, no `NODE_OFFLINE`, no `BUS_OFF`.
* **Determinism** — every scenario uses a fixed seed; two consecutive runs
  produce byte-identical output (393 lines, sha256
  `eda6a9dcb71a85f0062ad057e2f1fa079572d90d5ecac4aeaabdbd7170fdbf26` on this
  machine) and a fresh clone of the repository reproduces it.

---

## Limitations and Next Steps

* **Simplified wire model.** The bus is a single-server FIFO queue with one
  fixed 111 µs service time (111 bits at 1 Mbit/s) and a TDM phase per node;
  CAN's non-destructive bit-wise arbitration by identifier, bit-stuffing,
  remote frames and CAN-FD (up to 64 data bytes) are not modelled. With
  CAN-FD the frame would carry the 16-byte telemetry plus the whole header in
  one frame, and the 111-bit / 14-bit constants would be replaced by a
  frame-length-dependent calculation.
* **Error frames are not transmitted on the wire model.** Corrupted frames
  still occupy their 111 µs slot and the 14-bit error-flag cost is only
  counted in the load metric; retransmission after an error (which in a real
  CAN controller adds latency and shifts sequence order) is not simulated. That
  is why latency statistics in S2 stay nominal.
* **Timebase.** Latency is `arrival_us - timestamp_us` with sender and logger
  clocks assumed aligned inside one sample period; a real capture needs
  PTP/802.1AS or a per-node offset estimate (the median latency per node can
  serve as that offset).
* **Sequence tracking has no restart detector.** A node that reboots resets
  its `seq` to 0, which the logger sees as an in-order gap or an
  out-of-order frame; pairing the timestamp wrap with a reset flag in the
  protocol would make the distinction explicit.
* **Bus-off recovery duration is scripted.** S6 offers one `11`-recessive-bit
  slot every 25 µs (3.2 ms for 128 runs); on a busy bus the actual recovery
  stretches as other traffic interrupts the runs — the state machine itself
  models that interruption (`dominant_bit`), only the scenario timing is
  fixed.
* **Diagnosis rules are threshold heuristics.** Scores express relative
  priority (rule id breaks ties), not a calibrated probability; the
  `EMI_CRC` vs `FRAMING` split uses `checksum errors >= framing errors` as the
  discriminator. A learned classifier trained on real captures would be the
  next step, together with recording raw blocks (hex dump) for the first
  failure of each class.
* **Next steps** — decode with the CAN-FD layout, add per-node clock-offset
  estimation, export the snapshot/report as JSON for a HIL telemetry logger,
  and feed the `FAULT_REPORT` payload into the Day 6 actuator safety
  interlock.

---

## References

* Cheshire, S. & Baker, M., "Consistent Overhead Byte Stuffing", *IEEE/ACM
  Transactions on Networking* 7(2), 1999 — COBS framing, reference encoder and
  decoder, worst-case length `n + n/254 + 1`.
* ISO 11898-1:2015 — CAN data link layer: frame format, CRC-15, error
  counters `TEC`/`REC`, error-active / error-passive / bus-off confinement,
  `128 × 11` consecutive recessive-bit bus-off recovery.
* Koopman, P. & Chakravarty, T., "Cyclic Redundancy Code (CRC) Polynomial
  Selection for Embedded Networks", DSN 2004 — CRC polynomial properties,
  Hamming distance and burst-error detection bounds.
* Williams, R., *CRC-8 / CRC-16 catalogue* (reveng) — CRC-8/SMBUS `0x07`
  and CRC-16/CCITT-FALSE `0x1021` check values `0xF4` and `0x29B1`.
* RFC 3550, Appendix A.8 — interarrival jitter estimator
  `J += (|D| - J) / 16`.
* CiA 301 / CiA 402 — CANopen node ids, heartbeat and drive-profile message
  conventions that inspired the message-type numbering.
* Texas Instruments, *CAN Transceiver Design Guide* (SLLA270) and
  *Controller Area Network Physical Layer Requirements* — 120 Ω termination,
  stub length, shield grounding and common-mode considerations used in the
  inspection checklist.
