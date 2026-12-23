#!/usr/bin/env python3
"""ROS2-compatible control node, topic/QoS broker and executor simulator.

Day 8 of the physical-AI / humanoid robotics series.  Days 1-7 built the
motion stack (balance, arm kinematics, attitude estimation, leg dynamics and
torque control, gait phase, actuator protection, actuator bus diagnostics).
This day builds the *system integration layer* a robot runs on: the publish /
subscribe middleware (ROS 2 / DDS style) and the executor that runs its
callbacks, modelled tick by tick so that QoS mismatches, late joiners,
lossy links, deadline/liveliness violations and executor head-of-line
blocking can all be measured against assertions:

1.  QoS policy model.  ``Reliability`` (RELIABLE / BEST_EFFORT),
    ``Durability`` (VOLATILE / TRANSIENT_LOCAL), ``History``
    (KEEP_LAST(depth) / KEEP_ALL), ``Deadline`` and ``Liveliness`` lease
    durations, plus the DDS Request-vs-Offered (RxO) compatibility rules
    and a matcher that explains exactly which policy made a link
    incompatible and how to fix it.
2.  Typed topics and a broker.  Six topics carry frozen dataclass messages
    (``/joint_states``, ``/cmd_torque``, ``/imu/data``, ``/diagnostics``,
    ``/e_stop``, ``/robot_config``); the broker checks message types at
    advertise / subscribe / publish time, performs RxO matching on every
    (publisher, subscription) pair regardless of creation order, keeps a
    TRANSIENT_LOCAL publisher's last ``depth`` samples for late joiners and
    holds a per-subscription history queue of ``KEEP_LAST(depth)`` samples.
3.  Deterministic 1 kHz simulation engine.  Integer-millisecond ticks drive
    a link model (base latency, uniform jitter, per-sample drop, RELIABLE
    retransmission after ``retransmit_ms`` up to ``max_retransmits``,
    per-writer ordered delivery), deadline monitors, liveliness lease
    monitors, and a Single-Threaded / Multi-Threaded executor with
    mutually exclusive callback groups and per-callback durations.
4.  Six verification scenarios, all asserted:
      S1  nominal 1 kHz control loop through the broker (0 loss, 0 deadline
          misses, 0 jitter, closed plant/controller dataflow),
      S2  QoS incompatibility detection (BEST_EFFORT publisher vs RELIABLE
          subscriber, VOLATILE vs TRANSIENT_LOCAL, deadline and liveliness
          mismatch) and the resulting connection rejections,
      S3  late-joining subscribers: TRANSIENT_LOCAL delivers the retained
          ``/e_stop`` and ``/robot_config`` state (and the last ``depth``
          samples), VOLATILE receives nothing until the next publish,
      S4  lossy / jittery link: RELIABLE + KEEP_LAST(1), RELIABLE +
          KEEP_LAST(10) and BEST_EFFORT + KEEP_LAST(1) compared on delivery
          ratio, loss, latency, freshness and deadline misses,
      S5  Deadline violation and Liveliness expiry while the IMU publisher
          stalls -> automatic safety fail-safe (latched E-Stop) and the
          measured reaction latency,
      S6  a 25 ms slow callback head-of-line blocks a 1 kHz control loop in
          a single-threaded executor; the same work in a separate callback
          group on a MultiThreadedExecutor leaves the loop intact.
5.  A rule-based FSE / FAE field summary (section [9]) that turns the
    measured counters into ranked findings, a severity verdict, scores and
    first-check actions: QOS_INCOMPATIBLE, LATE_JOIN_STALE, PACKET_LOSS,
    DEADLINE_MISS, LIVELINESS_EXPIRED, HOL_BLOCKING, HEALTHY.
6.  Every section ends with checks (``check()`` raises ``AssertionError``):
    the script exits 0 and prints the full report only when all of them
    pass, and the numbers are reproducible byte for byte.

Standard library only (``math``, ``random``, ``textwrap``, ``collections``,
``dataclasses``, ``enum``, ``typing``).  Run from the repository root::

    python3 days/2026-12-24_ros2-qos-control-node/ros2_qos_simulator.py

References
----------
* ROS 2 Documentation, "About QoS settings" and "Quality of Service
  policies" -- Reliability, Durability, History, Deadline, Liveliness and
  the Request-vs-Offered compatibility rules implemented in
  ``check_compatibility``.
* DDS Specification 1.4 (OMG formal/2015-04-10), sections 2.2.2.4.2.6
  (QoS) and 2.2.3 (Status: REQUESTED_DEADLINE_MISSED, LIVELINESS_LOST).
* rclcpp / rclpy Executor and callback_group design -- SingleThreadedExecutor,
  MultiThreadedExecutor, MutuallyExclusive vs Reentrant callback groups.
* ROS 2 Design: "Executors" (ros2/design, executors.md) -- starvation and
  head-of-line blocking by long callbacks in a single mutually exclusive
  group.
"""

from __future__ import annotations

import math
import random
import textwrap
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

# ============================================================================
# Verification helper
# ============================================================================

_CHECKS = 0


def check(condition: bool, message: str) -> None:
    """Count one verification step and raise AssertionError if it fails."""
    global _CHECKS
    _CHECKS += 1
    if not condition:
        raise AssertionError(message)


# ============================================================================
# Section 1 -- QoS policy model (ROS 2 / DDS Request-vs-Offered rules)
# ============================================================================


class Reliability(Enum):
    RELIABLE = "RELIABLE"
    BEST_EFFORT = "BEST_EFFORT"


class Durability(Enum):
    VOLATILE = "VOLATILE"
    TRANSIENT_LOCAL = "TRANSIENT_LOCAL"


class History(Enum):
    KEEP_LAST = "KEEP_LAST"
    KEEP_ALL = "KEEP_ALL"


class LivelinessKind(Enum):
    AUTOMATIC = "AUTOMATIC"
    MANUAL_BY_TOPIC = "MANUAL_BY_TOPIC"


@dataclass(frozen=True)
class QoSProfile:
    """A DDS / ROS 2 QoS profile as seen by one endpoint."""

    name: str
    reliability: Reliability = Reliability.RELIABLE
    durability: Durability = Durability.VOLATILE
    history: History = History.KEEP_LAST
    depth: int = 1
    deadline_ms: Optional[int] = None
    liveliness_ms: Optional[int] = None
    liveliness: LivelinessKind = LivelinessKind.AUTOMATIC

    def __post_init__(self) -> None:
        if self.history is History.KEEP_LAST and self.depth < 1:
            raise ValueError("KEEP_LAST depth must be >= 1")
        if self.deadline_ms is not None and self.deadline_ms < 1:
            raise ValueError("deadline_ms must be >= 1 ms or None (infinite)")
        if self.liveliness_ms is not None and self.liveliness_ms < 1:
            raise ValueError("liveliness_ms must be >= 1 ms or None (infinite)")

    def short(self) -> str:
        """Compact single-line rendering used in tables, e.g. REL/VOL/KL1/D2/L20."""
        rel = "REL" if self.reliability is Reliability.RELIABLE else "BE"
        dur = "TL" if self.durability is Durability.TRANSIENT_LOCAL else "VOL"
        hist = f"KL{self.depth}" if self.history is History.KEEP_LAST else "KA"
        dl = f"D{self.deadline_ms}" if self.deadline_ms is not None else "Dinf"
        lv = f"L{self.liveliness_ms}" if self.liveliness_ms is not None else "Linf"
        return f"{rel}/{dur}/{hist}/{dl}/{lv}"


#: Named QoS profiles used across the scenarios.
QOS_CONTROL_CMD = QoSProfile(
    "control_cmd", Reliability.RELIABLE, Durability.VOLATILE, History.KEEP_LAST, 1,
    deadline_ms=2, liveliness_ms=20)
QOS_CONTROL_STATE = QoSProfile(
    "control_state", Reliability.RELIABLE, Durability.VOLATILE, History.KEEP_LAST, 1,
    deadline_ms=3, liveliness_ms=20)
QOS_SENSOR_STREAM = QoSProfile(
    "sensor_stream", Reliability.BEST_EFFORT, Durability.VOLATILE, History.KEEP_LAST, 1,
    deadline_ms=3, liveliness_ms=20)
QOS_LATCHED_SAFETY = QoSProfile(
    "latched_safety", Reliability.RELIABLE, Durability.TRANSIENT_LOCAL, History.KEEP_LAST, 1,
    deadline_ms=None, liveliness_ms=None)
QOS_DIAGNOSTICS = QoSProfile(
    "diagnostics", Reliability.BEST_EFFORT, Durability.VOLATILE, History.KEEP_LAST, 10,
    deadline_ms=None, liveliness_ms=500)
QOS_ROBOT_CONFIG = QoSProfile(
    "robot_config", Reliability.RELIABLE, Durability.TRANSIENT_LOCAL, History.KEEP_LAST, 1,
    deadline_ms=None, liveliness_ms=None)

NAMED_PROFILES: List[QoSProfile] = [
    QOS_CONTROL_CMD,
    QOS_CONTROL_STATE,
    QOS_SENSOR_STREAM,
    QOS_LATCHED_SAFETY,
    QOS_DIAGNOSTICS,
    QOS_ROBOT_CONFIG,
]


@dataclass(frozen=True)
class Incompatibility:
    """One Request-vs-Offered policy violation between a writer and a reader."""

    policy: str
    requested: str
    offered: str
    detail: str
    fix: str


def check_compatibility(offered: QoSProfile, requested: QoSProfile) -> List[Incompatibility]:
    """Return the RxO policy violations for (publisher offered, subscriber requested).

    Rules (ROS 2 "Request vs. Offer" table):
      * Reliability  -- a RELIABLE request is only satisfied by a RELIABLE offer.
      * Durability   -- a TRANSIENT_LOCAL request is only satisfied by a
                        TRANSIENT_LOCAL offer (a VOLATILE writer keeps no history).
      * Deadline     -- offered period must be <= requested period; an infinite
                        offer (``None``) never satisfies a finite request.
      * Liveliness   -- offered lease must be <= requested lease, same direction.
      * History/depth are local reader/writer settings and carry no RxO rule.
    """
    issues: List[Incompatibility] = []

    if (requested.reliability is Reliability.RELIABLE
            and offered.reliability is Reliability.BEST_EFFORT):
        issues.append(Incompatibility(
            policy="reliability", requested="RELIABLE", offered="BEST_EFFORT",
            detail="subscriber requests RELIABLE delivery but the publisher only offers BEST_EFFORT",
            fix="set the subscription Reliability to BEST_EFFORT (matching the sensor publisher) "
                "or change the publisher to RELIABLE"))

    if (requested.durability is Durability.TRANSIENT_LOCAL
            and offered.durability is Durability.VOLATILE):
        issues.append(Incompatibility(
            policy="durability", requested="TRANSIENT_LOCAL", offered="VOLATILE",
            detail="subscriber requests TRANSIENT_LOCAL history but the publisher is VOLATILE "
                   "(it keeps no samples for late joiners)",
            fix="make the publisher TRANSIENT_LOCAL (latched) or use VOLATILE on the subscription"))

    if requested.deadline_ms is not None:
        if offered.deadline_ms is None or offered.deadline_ms > requested.deadline_ms:
            offered_txt = "infinite" if offered.deadline_ms is None else f"{offered.deadline_ms} ms"
            issues.append(Incompatibility(
                policy="deadline", requested=f"{requested.deadline_ms} ms", offered=offered_txt,
                detail=(f"requested deadline {requested.deadline_ms} ms is tighter than the "
                        f"offered deadline ({offered_txt})"),
                fix=(f"relax the requested deadline to >= {offered_txt} or tighten the "
                     f"publisher deadline to <= {requested.deadline_ms} ms")))

    if requested.liveliness_ms is not None:
        if offered.liveliness_ms is None or offered.liveliness_ms > requested.liveliness_ms:
            offered_txt = "infinite" if offered.liveliness_ms is None else f"{offered.liveliness_ms} ms"
            issues.append(Incompatibility(
                policy="liveliness", requested=f"{requested.liveliness_ms} ms", offered=offered_txt,
                detail=(f"requested liveliness lease {requested.liveliness_ms} ms is tighter than "
                        f"the offered lease ({offered_txt})"),
                fix=(f"relax the requested liveliness to >= {offered_txt} or shorten the "
                     f"publisher lease to <= {requested.liveliness_ms} ms")))

    return issues


def profiles_compatible(offered: QoSProfile, requested: QoSProfile) -> bool:
    """True when every RxO rule is satisfied."""
    return not check_compatibility(offered, requested)


def offered_profile_for_endpoint(profile: QoSProfile) -> str:
    """Human readable description of an offered/requested profile for diagnostics."""
    return f"{profile.name} ({profile.short()})"


# ============================================================================
# Section 2 -- Typed topics and message definitions
# ============================================================================


@dataclass(frozen=True)
class JointState:
    """``/joint_states`` -- six-joint position / velocity / effort sample."""

    stamp_ms: int
    seq: int
    position: Tuple[float, ...]
    velocity: Tuple[float, ...]
    effort: Tuple[float, ...]


@dataclass(frozen=True)
class CmdTorque:
    """``/cmd_torque`` -- six-joint torque command."""

    stamp_ms: int
    seq: int
    torque: Tuple[float, ...]


@dataclass(frozen=True)
class ImuData:
    """``/imu/data`` -- trunk attitude and gyro sample."""

    stamp_ms: int
    seq: int
    roll: float
    pitch: float
    yaw_rate: float
    accel_z: float


@dataclass(frozen=True)
class Diagnostics:
    """``/diagnostics`` -- text diagnostic event."""

    stamp_ms: int
    seq: int
    level: str
    code: str
    detail: str


@dataclass(frozen=True)
class EStop:
    """``/e_stop`` -- latched safety state."""

    stamp_ms: int
    seq: int
    engaged: bool
    latched: bool
    reason: str


@dataclass(frozen=True)
class RobotConfig:
    """``/robot_config`` -- latched start-up parameters."""

    stamp_ms: int
    seq: int
    control_period_ms: int
    torque_limit_nm: float
    control_mode: str


#: The typed topic registry: a topic accepts exactly one message class.
TOPIC_TYPES: Dict[str, type] = {
    "/joint_states": JointState,
    "/cmd_torque": CmdTorque,
    "/imu/data": ImuData,
    "/diagnostics": Diagnostics,
    "/e_stop": EStop,
    "/robot_config": RobotConfig,
}


class TopicTypeError(TypeError):
    """Raised when a message type does not match the topic's declared type."""


def validate_topic_type(topic: str, msg_type: type) -> None:
    """Check that ``topic`` is registered and carries ``msg_type``."""
    if topic not in TOPIC_TYPES:
        raise TopicTypeError(f"unknown topic {topic!r}; registered: {sorted(TOPIC_TYPES)}")
    expected = TOPIC_TYPES[topic]
    if msg_type is not expected:
        raise TopicTypeError(
            f"topic {topic!r} carries {expected.__name__}, not {msg_type.__name__}")
# ============================================================================
# Section 3 -- Deterministic 1 kHz simulation engine
# ============================================================================

_MASK64 = 0xFFFFFFFFFFFFFFFF


def _mix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def _sample_noise(seed: int, *parts: int) -> Tuple[float, float]:
    """Deterministic (u_drop, u_jitter) for one transmission attempt.

    Common random numbers: the draw depends only on (seed, publisher, seq,
    attempt, subscription), so two configurations that differ only in QoS
    see the same channel noise for the same sample.
    """
    key = _mix64(seed & _MASK64)
    for p in parts:
        key = _mix64(key ^ ((p + 0x9E3779B9) & _MASK64))
    rng = random.Random(key)
    return rng.random(), rng.random()


def percentile(sorted_vals: Sequence[float], p: float) -> float:
    """Nearest-rank percentile (p in 0..100) of an already sorted sequence."""
    if not sorted_vals:
        return 0.0
    k = int(math.ceil(p / 100.0 * len(sorted_vals))) - 1
    k = max(0, min(len(sorted_vals) - 1, k))
    return float(sorted_vals[k])


@dataclass
class SeriesStats:
    n: int
    mean: float
    p50: float
    p95: float
    p99: float
    maximum: float


def series_stats(values: Sequence[float]) -> SeriesStats:
    """Summary statistics over a list of integer samples (ms)."""
    if not values:
        return SeriesStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    s = sorted(values)
    return SeriesStats(len(s), sum(s) / len(s), percentile(s, 50), percentile(s, 95),
                       percentile(s, 99), float(s[-1]))


def gaps(times: Sequence[int]) -> List[int]:
    """Successive differences of a sorted time series (ms)."""
    return [b - a for a, b in zip(times, times[1:])]


@dataclass
class LinkConfig:
    """Network / transport model between a publisher and a subscription."""

    base_latency_ms: int = 1
    jitter_ms: int = 0              # uniform integer jitter in 0..jitter_ms
    drop_prob: float = 0.0          # per-transmission drop probability
    retransmit_ms: int = 2          # RELIABLE retry spacing
    max_retransmits: int = 3        # retries before a RELIABLE sample is given up
    seed: int = 20261224

    def __post_init__(self) -> None:
        if self.base_latency_ms < 1:
            raise ValueError("base_latency_ms must be >= 1 (one tick is the minimum hop)")
        if not (0.0 <= self.drop_prob <= 1.0):
            raise ValueError("drop_prob must be in [0, 1]")
        if self.jitter_ms < 0 or self.retransmit_ms < 1 or self.max_retransmits < 0:
            raise ValueError("invalid link parameters")


@dataclass(frozen=True)
class Sample:
    """One published message together with its publish metadata."""

    seq: int
    topic: str
    pub_id: int
    t_pub_ms: int
    msg: Any


@dataclass
class _Arrival:
    sub: "Subscription"
    sample: Sample
    attempt: int


@dataclass
class _Retry:
    sub: "Subscription"
    sample: Sample
    attempt: int


@dataclass
class _Hook:
    id: int
    ready_ms: int
    group: str
    callback: Callable[[], None]
    duration_ms: int = 0


@dataclass
class DeadlineMiss:
    """One REQUESTED_DEADLINE_MISSED event for a subscription."""

    t_ms: int
    topic: str
    sub_name: str
    last_rx_ms: int
    deadline_ms: int
    gap_ms: Optional[int] = None


@dataclass
class LivelinessEvent:
    """One LIVELINESS_LOST / regained event for a publisher lease."""

    kind: str          # "lost" | "regained"
    t_ms: int
    node: str
    topic: str
    last_activity_ms: int
    lease_ms: int


@dataclass
class IncompatibleConnection:
    """A (publisher, subscription) pair rejected by the RxO matcher."""

    pub_name: str
    pub_node: str
    pub_qos: QoSProfile
    sub_name: str
    sub_node: str
    sub_qos: QoSProfile
    topic: str
    issues: List[Incompatibility]


@dataclass
class Subscription:
    """A typed subscription with its history queue and measured statistics."""

    id: int
    name: str
    node: str
    topic: str
    msg_type: type
    qos: QoSProfile
    handler: Callable[[Any], None]
    group: str
    callback_ms: int = 0
    on_deadline_missed: Optional[Callable[[DeadlineMiss], None]] = None
    on_liveliness_lost: Optional[Callable[[LivelinessEvent], None]] = None
    on_liveliness_regained: Optional[Callable[[LivelinessEvent], None]] = None
    # runtime state
    publishers: List["Publisher"] = field(default_factory=list)
    connected: bool = False
    rejected_by: List["Publisher"] = field(default_factory=list)
    queue: Deque[Tuple[Sample, int]] = field(default_factory=deque)
    reorder: Dict[int, Tuple[Sample, int]] = field(default_factory=dict)
    skipped: Set[int] = field(default_factory=set)
    next_seq: Optional[int] = None
    retained_pending: Set[int] = field(default_factory=set)
    last_rx_ms: Optional[int] = None
    deadline_flagged: bool = False
    open_miss: Optional[DeadlineMiss] = None
    # measured counters
    received: int = 0
    callbacks: int = 0
    history_dropped: int = 0
    duplicates: int = 0
    network_drops: int = 0
    retransmissions: int = 0
    lost_after_retries: int = 0
    network_lost: int = 0
    deadline_misses: int = 0
    arrival_times: List[int] = field(default_factory=list)
    arrival_latencies: List[int] = field(default_factory=list)
    callback_times: List[int] = field(default_factory=list)
    consume_ages: List[int] = field(default_factory=list)
    delivered_seqs: List[int] = field(default_factory=list)
    delivered: List[Tuple[int, Any]] = field(default_factory=list)

    @property
    def first_arrival_ms(self) -> Optional[int]:
        return self.arrival_times[0] if self.arrival_times else None


@dataclass
class Publisher:
    """A typed publisher that retains TRANSIENT_LOCAL history."""

    sim: "Sim"
    id: int
    name: str
    node: str
    topic: str
    msg_type: type
    qos: QoSProfile
    next_seq: int = 0
    published: int = 0
    subscribers: List[Subscription] = field(default_factory=list)
    retained: Deque[Sample] = field(default_factory=deque)
    last_pub_ms: Optional[int] = None
    liveliness_expired: bool = False
    publish_times: List[int] = field(default_factory=list)

    def publish(self, msg: Any) -> Sample:
        """Publish one typed message at the current simulation tick."""
        if not isinstance(msg, self.msg_type):
            raise TopicTypeError(
                f"publisher {self.name!r} on {self.topic!r} expects "
                f"{self.msg_type.__name__}, got {type(msg).__name__}")
        sim = self.sim
        t = sim.t
        sample = Sample(seq=self.next_seq, topic=self.topic, pub_id=self.id,
                        t_pub_ms=t, msg=msg)
        self.next_seq += 1
        self.published += 1
        self.publish_times.append(t)
        if self.qos.durability is Durability.TRANSIENT_LOCAL:
            self.retained.append(sample)
            if self.qos.history is History.KEEP_LAST:
                while len(self.retained) > self.qos.depth:
                    self.retained.popleft()
        if self.liveliness_expired:
            self.liveliness_expired = False
            lease = self.qos.liveliness_ms or 0
            ev = LivelinessEvent("regained", t, self.node, self.topic, self.last_pub_ms or 0, lease)
            sim.liveliness_events.append(ev)
            for sub in list(self.subscribers):
                if sub.connected and sub.on_liveliness_regained is not None:
                    sim._add_hook(sub.on_liveliness_regained, ev, sub.group, ready=t)
        self.last_pub_ms = t
        for sub in list(self.subscribers):
            if sub.connected:
                sim._transmit(sample, sub, attempt=0, start_ms=t)
        return sample


@dataclass
class Timer:
    """Periodic callback driven by the executor at ``period_ms``."""

    id: int
    name: str
    period_ms: int
    next_due_ms: int
    group: str
    callback: Callable[[], None]
    duration_ms: int = 0
    pending_since: Optional[int] = None
    fires: List[Tuple[int, int]] = field(default_factory=list)   # (scheduled, started)
    missed_ticks: int = 0

    def start_delays(self) -> List[int]:
        return [started - scheduled for scheduled, started in self.fires]


class Executor:
    """Single-threaded or multi-threaded executor over mutually exclusive groups.

    Jobs become candidates each tick:
      * a timer whose ``next_due_ms`` has arrived (one pending firing at most),
      * a subscription whose history queue is non-empty (ready time = arrival
        time of the queue front),
      * an event hook (deadline / liveliness callback) posted by the monitors.
    Candidates are ordered by (ready_ms, kind rank, id): timers first, then
    hooks, then subscription callbacks.  A callback of ``duration_ms`` keeps
    its worker (single mode) or its callback group (multi mode) busy until
    ``t + duration_ms``.  A periodic timer that starts late skips the periods
    it missed (``missed_ticks += delay // period``) and resumes on the
    original grid.
    """

    KIND_RANK = {"timer": 0, "hook": 1, "sub": 2}

    def __init__(self, sim: "Sim", mode: str = "single") -> None:
        if mode not in ("single", "multi"):
            raise ValueError("executor mode must be 'single' or 'multi'")
        self.sim = sim
        self.mode = mode
        self.worker_free_ms = 0
        self.group_free_ms: Dict[str, int] = defaultdict(int)
        self.started_jobs = 0

    def _candidates(self, t: int) -> List[Tuple[Tuple[int, int, int], str, int, str, Any]]:
        sim = self.sim
        cands: List[Tuple[Tuple[int, int, int], str, int, str, Any]] = []
        for tm in sim.timers:
            if tm.pending_since is None and t >= tm.next_due_ms:
                tm.pending_since = tm.next_due_ms
            if tm.pending_since is not None:
                cands.append(((tm.pending_since, 0, tm.id), tm.group, tm.duration_ms, "timer", tm))
        for h in sim.hooks:
            if h.ready_ms <= t:
                cands.append(((h.ready_ms, 1, h.id), h.group, h.duration_ms, "hook", h))
        for sub in sim.subscriptions:
            if sub.queue:
                ready = sub.queue[0][1]
                cands.append(((ready, 2, sub.id), sub.group, sub.callback_ms, "sub", sub))
        return cands

    def step(self, t: int) -> None:
        sim = self.sim
        while True:
            cands = self._candidates(t)
            if not cands:
                return
            if self.mode == "single":
                if self.worker_free_ms > t:
                    return
                cand = min(cands, key=lambda c: c[0])
                self._run(cand, t)
                self.worker_free_ms = t + cand[2]
            else:
                avail = [c for c in cands if self.group_free_ms.get(c[1], 0) <= t]
                if not avail:
                    return
                cand = min(avail, key=lambda c: c[0])
                self._run(cand, t)
                self.group_free_ms[cand[1]] = t + cand[2]
            self.started_jobs += 1

    def _run(self, cand: Tuple[Tuple[int, int, int], str, int, str, Any], t: int) -> None:
        sim = self.sim
        _key, _group, _duration, kind, ref = cand
        if kind == "timer":
            tm: Timer = ref
            scheduled = tm.pending_since if tm.pending_since is not None else t
            delay = t - scheduled
            tm.pending_since = None
            missed = delay // tm.period_ms if tm.period_ms > 0 else 0
            tm.next_due_ms = scheduled + (missed + 1) * tm.period_ms
            tm.missed_ticks += missed
            tm.fires.append((scheduled, t))
            tm.callback()
        elif kind == "hook":
            h: _Hook = ref
            sim.hooks.remove(h)
            h.callback()
        else:
            sub: Subscription = ref
            sample, _arrival_t = sub.queue.popleft()
            sub.callbacks += 1
            sub.callback_times.append(t)
            sub.consume_ages.append(t - sample.t_pub_ms)
            sub.delivered_seqs.append(sample.seq)
            sub.delivered.append((t, sample.msg))
            sub.handler(sample.msg)


class Sim:
    """Deterministic tick (1 ms) simulation of the broker and its executor."""

    def __init__(self, link: Optional[LinkConfig] = None, executor: str = "single",
                 name: str = "") -> None:
        self.name = name
        self.link = link or LinkConfig()
        self.executor = Executor(self, executor)
        self.t = 0
        self.publishers: List[Publisher] = []
        self.subscriptions: List[Subscription] = []
        self.topic_pubs: Dict[str, List[Publisher]] = defaultdict(list)
        self.topic_subs: Dict[str, List[Subscription]] = defaultdict(list)
        self.timers: List[Timer] = []
        self.hooks: List[_Hook] = []
        self.script: Dict[int, List[Callable[[], None]]] = defaultdict(list)
        self.pending_arrivals: Dict[int, List[_Arrival]] = defaultdict(list)
        self.pending_retries: Dict[int, List[_Retry]] = defaultdict(list)
        self.incompatible: List[IncompatibleConnection] = []
        self.deadline_events: List[DeadlineMiss] = []
        self.liveliness_events: List[LivelinessEvent] = []
        self._next_pub_id = 0
        self._next_sub_id = 0
        self._next_timer_id = 0
        self._next_hook_id = 0
        self.ticks_run = 0

    # -- construction ------------------------------------------------------

    def advertise(self, node: str, topic: str, msg_type: type, qos: QoSProfile,
                  name: Optional[str] = None) -> Publisher:
        validate_topic_type(topic, msg_type)
        pub = Publisher(sim=self, id=self._next_pub_id, name=name or f"{node}{topic}",
                        node=node, topic=topic, msg_type=msg_type, qos=qos)
        self._next_pub_id += 1
        self.publishers.append(pub)
        self.topic_pubs[topic].append(pub)
        for sub in list(self.topic_subs[topic]):
            self._connect(pub, sub)
        return pub

    def subscribe(self, node: str, topic: str, msg_type: type, qos: QoSProfile,
                  handler: Callable[[Any], None], name: Optional[str] = None,
                  group: str = "default", callback_ms: int = 0,
                  on_deadline_missed: Optional[Callable[[DeadlineMiss], None]] = None,
                  on_liveliness_lost: Optional[Callable[[LivelinessEvent], None]] = None,
                  on_liveliness_regained: Optional[Callable[[LivelinessEvent], None]] = None,
                  ) -> Subscription:
        validate_topic_type(topic, msg_type)
        sub = Subscription(
            id=self._next_sub_id, name=name or f"{node}{topic}", node=node, topic=topic,
            msg_type=msg_type, qos=qos, handler=handler, group=group,
            callback_ms=callback_ms, on_deadline_missed=on_deadline_missed,
            on_liveliness_lost=on_liveliness_lost,
            on_liveliness_regained=on_liveliness_regained)
        self._next_sub_id += 1
        self.subscriptions.append(sub)
        self.topic_subs[topic].append(sub)
        for pub in list(self.topic_pubs[topic]):
            self._connect(pub, sub)
        return sub

    def add_timer(self, name: str, period_ms: int, callback: Callable[[], None],
                  group: str = "default", duration_ms: int = 0,
                  first_due_ms: int = 0) -> Timer:
        if period_ms < 1:
            raise ValueError("timer period_ms must be >= 1")
        tm = Timer(id=self._next_timer_id, name=name, period_ms=period_ms,
                   next_due_ms=first_due_ms, group=group, callback=callback,
                   duration_ms=duration_ms)
        self._next_timer_id += 1
        self.timers.append(tm)
        return tm

    def schedule(self, t_ms: int, fn: Callable[[], None]) -> None:
        """Run ``fn`` deterministically at tick ``t_ms`` (scenario scripting)."""
        self.script[t_ms].append(fn)

    def _add_hook(self, callback: Callable[[Any], None], arg: Any, group: str,
                  ready: int) -> None:
        def run() -> None:
            callback(arg)
        self.hooks.append(_Hook(id=self._next_hook_id, ready_ms=ready, group=group,
                                callback=run))

    # -- matching ----------------------------------------------------------

    def _connect(self, pub: Publisher, sub: Subscription) -> bool:
        if sub in pub.subscribers:
            return True
        issues = check_compatibility(pub.qos, sub.qos)
        if issues:
            self.incompatible.append(IncompatibleConnection(
                pub_name=pub.name, pub_node=pub.node, pub_qos=pub.qos,
                sub_name=sub.name, sub_node=sub.node, sub_qos=sub.qos,
                topic=pub.topic, issues=issues))
            sub.rejected_by.append(pub)
            return False
        pub.subscribers.append(sub)
        sub.publishers.append(pub)
        sub.connected = True
        now = self.t
        sub.last_rx_ms = now
        if pub.qos.reliability is Reliability.RELIABLE:
            sub.next_seq = pub.next_seq
        if (pub.qos.durability is Durability.TRANSIENT_LOCAL
                and sub.qos.durability is Durability.TRANSIENT_LOCAL):
            for sample in list(pub.retained):
                sub.retained_pending.add(sample.seq)
                self._transmit(sample, sub, attempt=0, start_ms=now)
        return True

    # -- transport ---------------------------------------------------------

    def _transmit(self, sample: Sample, sub: Subscription, attempt: int, start_ms: int) -> None:
        link = self.link
        u_drop, u_jit = _sample_noise(link.seed, sample.pub_id, sample.seq, attempt, sub.id)
        jit = 0 if link.jitter_ms <= 0 else min(link.jitter_ms, int(u_jit * (link.jitter_ms + 1)))
        if u_drop < link.drop_prob:
            sub.network_drops += 1
            if sub.qos.reliability is Reliability.RELIABLE and attempt < link.max_retransmits:
                sub.retransmissions += 1
                self.pending_retries[start_ms + link.retransmit_ms].append(
                    _Retry(sub=sub, sample=sample, attempt=attempt + 1))
            else:
                if sub.qos.reliability is Reliability.RELIABLE:
                    sub.lost_after_retries += 1
                    self._on_gap_permanent(sub, sample)
                else:
                    sub.network_lost += 1
            return
        arrive = start_ms + link.base_latency_ms + jit
        self.pending_arrivals[arrive].append(_Arrival(sub=sub, sample=sample, attempt=attempt))

    def _advance_ordered(self, sub: Subscription, t: int) -> None:
        progressed = True
        while progressed:
            progressed = False
            while sub.next_seq is not None and sub.next_seq in sub.reorder:
                s, _at = sub.reorder.pop(sub.next_seq)
                self._enqueue(sub, s, t)
                sub.next_seq += 1
                progressed = True
            while sub.next_seq is not None and sub.next_seq in sub.skipped:
                sub.skipped.discard(sub.next_seq)
                sub.next_seq += 1
                progressed = True

    def _on_gap_permanent(self, sub: Subscription, sample: Sample) -> None:
        """A RELIABLE sample was given up after max_retransmits: skip its slot."""
        if sub.next_seq is None:
            return
        sub.reorder.pop(sample.seq, None)
        if sample.seq < sub.next_seq:
            return
        if sample.seq == sub.next_seq:
            sub.next_seq += 1
            self._advance_ordered(sub, self.t)
        else:
            sub.skipped.add(sample.seq)

    def _arrive(self, sub: Subscription, sample: Sample, t: int) -> None:
        if sample.seq in sub.retained_pending:
            sub.retained_pending.discard(sample.seq)
            self._enqueue(sub, sample, t)
            return
        if sub.qos.reliability is Reliability.RELIABLE:
            if sub.next_seq is None:
                sub.next_seq = sample.seq
            if sample.seq < sub.next_seq:
                sub.duplicates += 1
                return
            if sample.seq > sub.next_seq:
                if sample.seq in sub.reorder:
                    sub.duplicates += 1
                else:
                    sub.reorder[sample.seq] = (sample, t)
                return
            self._enqueue(sub, sample, t)
            sub.next_seq += 1
            self._advance_ordered(sub, t)
        else:
            self._enqueue(sub, sample, t)

    def _enqueue(self, sub: Subscription, sample: Sample, t: int) -> None:
        sub.received += 1
        sub.arrival_times.append(t)
        sub.arrival_latencies.append(t - sample.t_pub_ms)
        sub.last_rx_ms = t
        if sub.deadline_flagged:
            sub.deadline_flagged = False
            if sub.open_miss is not None:
                sub.open_miss.gap_ms = t - sub.open_miss.last_rx_ms
                sub.open_miss = None
        if (sub.qos.history is History.KEEP_LAST
                and len(sub.queue) >= sub.qos.depth):
            sub.queue.popleft()
            sub.history_dropped += 1
        sub.queue.append((sample, t))

    # -- monitors ----------------------------------------------------------

    def _monitor_deadlines(self, t: int) -> None:
        for sub in self.subscriptions:
            if sub.qos.deadline_ms is None or not sub.connected or sub.last_rx_ms is None:
                continue
            if sub.deadline_flagged:
                continue
            if t - sub.last_rx_ms >= sub.qos.deadline_ms:
                sub.deadline_flagged = True
                ev = DeadlineMiss(t_ms=t, topic=sub.topic, sub_name=sub.name,
                                  last_rx_ms=sub.last_rx_ms,
                                  deadline_ms=sub.qos.deadline_ms)
                sub.deadline_misses += 1
                sub.open_miss = ev
                self.deadline_events.append(ev)
                if sub.on_deadline_missed is not None:
                    self._add_hook(sub.on_deadline_missed, ev, sub.group, ready=t)

    def _monitor_liveliness(self, t: int) -> None:
        for pub in self.publishers:
            lease = pub.qos.liveliness_ms
            if lease is None or pub.last_pub_ms is None or pub.liveliness_expired:
                continue
            if t - pub.last_pub_ms >= lease:
                pub.liveliness_expired = True
                ev = LivelinessEvent("lost", t, pub.node, pub.topic,
                                     pub.last_pub_ms, lease)
                self.liveliness_events.append(ev)
                for sub in list(pub.subscribers):
                    if sub.connected and sub.on_liveliness_lost is not None:
                        self._add_hook(sub.on_liveliness_lost, ev, sub.group, ready=t)

    # -- main loop ---------------------------------------------------------

    def run(self, end_t_ms: int) -> None:
        """Run ticks 0..end_t_ms inclusive (1 tick = 1 ms)."""
        for t in range(0, end_t_ms + 1):
            self.t = t
            self.ticks_run += 1
            for fn in self.script.pop(t, []):
                fn()
            for r in self.pending_retries.pop(t, []):
                self._transmit(r.sample, r.sub, r.attempt, t)
            for a in self.pending_arrivals.pop(t, []):
                self._arrive(a.sub, a.sample, t)
            self._monitor_deadlines(t)
            self._monitor_liveliness(t)
            self.executor.step(t)
# ============================================================================
# Section 4 -- Control stack, scenarios and verification
# ============================================================================

EQ = "=" * 78
DASH = "-" * 78

JOINTS = 6
KP = 4.0
KD = 0.3
TORQUE_LIMIT_NM = 30.0
PLANT_M = 0.1
PLANT_D = 0.5
PLANT_K = 2.0


def section(idx: int, title: str) -> None:
    print()
    print(EQ)
    print(f"[{idx}] {title}")
    print(EQ)


def _wrap(text: str, width: int = 86) -> List[str]:
    return textwrap.wrap(text, width=width, break_long_words=False,
                         break_on_hyphens=False) or [""]


def imu_message(t_ms: int, seq: int) -> ImuData:
    """Deterministic 0.5 Hz trunk sway used by the simulated IMU driver."""
    w = 2.0 * math.pi * 0.5
    t = t_ms / 1000.0
    return ImuData(stamp_ms=t_ms, seq=seq,
                   roll=0.03 * math.sin(w * t),
                   pitch=0.02 * math.cos(w * t),
                   yaw_rate=0.01 * math.cos(w * t),
                   accel_z=9.81)


def joint_target(t_ms: int) -> Tuple[float, ...]:
    """0.25 Hz posture reference, 0.1 rad peak, per-joint offset."""
    t = t_ms / 1000.0
    base = 0.10 * math.sin(2.0 * math.pi * 0.25 * t)
    return tuple(base + 0.01 * j for j in range(JOINTS))


def clamp_torque(tau: float) -> float:
    return max(-TORQUE_LIMIT_NM, min(TORQUE_LIMIT_NM, tau))


class ControlStack:
    """Five-node ROS 2 style control stack wired through the broker.

    Nodes
      imu_drv      : 1 kHz timer publishes ``/imu/data`` (BEST_EFFORT sensor QoS)
      drive_fw     : subscribes ``/cmd_torque`` and ``/e_stop``; publishes
                     ``/joint_states`` from the plant model after each command
      motion_ctrl  : subscribes ``/joint_states`` and ``/imu/data``; 1 kHz
                     timer publishes ``/cmd_torque`` (PD posture controller)
      safety_sup   : subscribes ``/joint_states``, ``/imu/data``,
                     ``/cmd_torque``, ``/e_stop``, ``/diagnostics``; publishes
                     the latched ``/e_stop`` state
      diag         : ``diag_period_ms`` timer publishing ``/diagnostics``
                     (optional ``slow_diag_ms`` callback cost)
    """

    def __init__(self, sim: Sim, group: str = "default",
                 diag_group: Optional[str] = None, slow_diag_ms: int = 0,
                 diag_period_ms: int = 100, with_diag: bool = True) -> None:
        self.sim = sim
        self.group = group
        self.diag_group = diag_group or group
        self.slow_diag_ms = slow_diag_ms
        self.q = [0.0] * JOINTS
        self.dq = [0.0] * JOINTS
        self.latest_joint = JointState(0, 0, (0.0,) * JOINTS, (0.0,) * JOINTS, (0.0,) * JOINTS)
        self.latest_imu = ImuData(0, 0, 0.0, 0.0, 0.0, 9.81)
        self.torque_enabled = True
        self.estop_engaged = False
        self.estop_latched = False
        self.last_cmd: Optional[CmdTorque] = None
        self.torque_zeroed_ms: Optional[int] = None
        self.estop_rx_ms: Optional[int] = None

        # publishers
        self.imu_pub = sim.advertise("imu_drv", "/imu/data", ImuData, QOS_SENSOR_STREAM,
                                     name="imu_drv/imu_data")
        self.joint_pub = sim.advertise("drive_fw", "/joint_states", JointState,
                                       QOS_CONTROL_STATE, name="drive_fw/joint_states")
        self.cmd_pub = sim.advertise("motion_ctrl", "/cmd_torque", CmdTorque,
                                     QOS_CONTROL_CMD, name="motion_ctrl/cmd_torque")
        self.estop_pub = sim.advertise("safety_sup", "/e_stop", EStop,
                                       QOS_LATCHED_SAFETY, name="safety_sup/e_stop")
        self.diag_pub = sim.advertise("diag", "/diagnostics", Diagnostics,
                                      QOS_DIAGNOSTICS, name="diag/diagnostics")

        # subscriptions
        self.cmd_sub = sim.subscribe("drive_fw", "/cmd_torque", CmdTorque, QOS_CONTROL_CMD,
                                     self._on_cmd_torque, name="drive_fw/cmd_torque",
                                     group=group)
        self.estop_sub_drive = sim.subscribe("drive_fw", "/e_stop", EStop,
                                             QOS_LATCHED_SAFETY, self._on_estop_drive,
                                             name="drive_fw/e_stop", group=group)
        self.joint_sub_ctrl = sim.subscribe("motion_ctrl", "/joint_states", JointState,
                                            QOS_CONTROL_STATE, self._on_joint_ctrl,
                                            name="motion_ctrl/joint_states", group=group)
        self.imu_sub_ctrl = sim.subscribe("motion_ctrl", "/imu/data", ImuData,
                                          QOS_SENSOR_STREAM, self._on_imu_ctrl,
                                          name="motion_ctrl/imu_data", group=group)
        self.joint_sub_safety = sim.subscribe("safety_sup", "/joint_states", JointState,
                                              QOS_CONTROL_STATE, self._noop,
                                              name="safety_sup/joint_states", group=group)
        self.imu_sub_safety = sim.subscribe("safety_sup", "/imu/data", ImuData,
                                            QOS_SENSOR_STREAM, self._noop,
                                            name="safety_sup/imu_data", group=group)
        self.cmd_sub_safety = sim.subscribe("safety_sup", "/cmd_torque", CmdTorque,
                                            QOS_CONTROL_CMD, self._noop,
                                            name="safety_sup/cmd_torque", group=group)
        self.estop_sub_safety = sim.subscribe("safety_sup", "/e_stop", EStop,
                                              QOS_LATCHED_SAFETY, self._noop,
                                              name="safety_sup/e_stop", group=group)
        self.diag_sub = sim.subscribe("safety_sup", "/diagnostics", Diagnostics,
                                      QOS_DIAGNOSTICS, self._noop,
                                      name="safety_sup/diagnostics", group=group)

        # timers (creation order fixes the id order: imu, ctrl, diag)
        self.imu_timer = sim.add_timer("imu_drv@1kHz", 1, self._publish_imu, group=group,
                                       first_due_ms=0)
        self.ctrl_timer = sim.add_timer("motion_ctrl@1kHz", 1, self._control_step,
                                        group=group, first_due_ms=0)
        self.diag_timer: Optional[Timer] = None
        if with_diag:
            self.diag_timer = sim.add_timer(
                "diag@%dms" % diag_period_ms, diag_period_ms,
                self._diag_tick, group=self.diag_group, duration_ms=slow_diag_ms,
                first_due_ms=diag_period_ms)

        # initial latched safety state
        self.estop_pub.publish(EStop(stamp_ms=sim.t, seq=self.estop_pub.published,
                                     engaged=False, latched=False, reason="boot_ok"))

    # -- node callbacks ----------------------------------------------------

    @staticmethod
    def _noop(_msg: Any) -> None:
        pass

    def _publish_imu(self) -> None:
        self.imu_pub.publish(imu_message(self.sim.t, self.imu_pub.published))

    def _control_step(self) -> None:
        sim = self.sim
        target = joint_target(sim.t)
        if self.torque_enabled:
            pos = self.latest_joint.position
            vel = self.latest_joint.velocity
            tau = tuple(clamp_torque(KP * (target[j] - pos[j]) - KD * vel[j])
                        for j in range(JOINTS))
        else:
            tau = (0.0,) * JOINTS
        cmd = CmdTorque(stamp_ms=sim.t, seq=self.cmd_pub.published, torque=tau)
        self.last_cmd = cmd
        self.cmd_pub.publish(cmd)

    def _on_cmd_torque(self, msg: CmdTorque) -> None:
        q, dq = self.q, self.dq
        for j in range(JOINTS):
            acc = (msg.torque[j] - PLANT_D * dq[j] - PLANT_K * q[j]) / PLANT_M
            dq[j] += 0.001 * acc
            q[j] += 0.001 * dq[j]
        self.joint_pub.publish(JointState(
            stamp_ms=self.sim.t, seq=self.joint_pub.published,
            position=tuple(q), velocity=tuple(dq), effort=tuple(msg.torque)))

    def _on_estop_drive(self, msg: EStop) -> None:
        self.estop_engaged = msg.engaged or msg.latched
        if self.estop_engaged:
            self.torque_enabled = False
            if self.estop_rx_ms is None:
                self.estop_rx_ms = self.sim.t
            if self.torque_zeroed_ms is None:
                self.torque_zeroed_ms = self.sim.t
        else:
            self.torque_enabled = True
        self.estop_latched = msg.latched

    def _on_joint_ctrl(self, msg: JointState) -> None:
        self.latest_joint = msg

    def _on_imu_ctrl(self, msg: ImuData) -> None:
        self.latest_imu = msg

    def _diag_tick(self) -> None:
        self.diag_pub.publish(Diagnostics(
            stamp_ms=self.sim.t, seq=self.diag_pub.published, level="INFO",
            code="LOOP_TICK", detail="control loop nominal"))


@dataclass
class LoopMetrics:
    """Measured counters fed into the rule-based field diagnosis."""

    scenario: str
    title: str
    matched_links: int = 0
    incompatible_links: int = 0
    policy_violations: int = 0
    deadline_misses: int = 0
    worst_gap_ms: int = 0
    deadline_ms: Optional[int] = None
    deadline_topic: str = "subscription"
    liveliness_lost: int = 0
    failsafe_ms: Optional[int] = None
    estop_latched: bool = False
    packet_loss_pct: float = 0.0
    delivery_pct: float = 100.0
    age_p99_ms: float = 0.0
    control_jitter_max_ms: int = 0
    missed_ticks: int = 0
    executor: str = "single-threaded"
    slow_cb_ms: int = 0
    late_state_missed: int = 0
    late_state_delivered: int = 0
    headline_ok: str = ""


@dataclass
class Finding:
    rule: str
    severity: str
    score: float
    topic: str
    evidence: str
    action: str


@dataclass
class LoopHealthReport:
    scenario: str
    title: str
    verdict: str
    findings: List[Finding]

    @property
    def headline(self) -> str:
        return self.findings[0].evidence if self.findings else ""


@dataclass
class ScenarioOutcome:
    sid: str
    title: str
    metrics: LoopMetrics
    report: LoopHealthReport


_SEV_ORDER = {"CRITICAL": 0, "WARN": 1, "INFO": 2, "OK": 3}


def diagnose_loop(m: LoopMetrics) -> LoopHealthReport:
    """Rule-based FSE / FAE diagnosis over loop and QoS health counters."""
    findings: List[Finding] = []

    if m.incompatible_links > 0:
        score = min(90.0, 55.0 + 5.0 * m.incompatible_links + 2.0 * m.policy_violations)
        findings.append(Finding(
            rule="QOS_INCOMPATIBLE", severity="WARN", score=score, topic="rxo_match",
            evidence=(f"{m.incompatible_links} endpoint link(s) rejected with "
                      f"{m.policy_violations} RxO policy violation(s)"),
            action=("align subscriber Reliability/Durability/Deadline/Liveliness with the "
                    "offered QoS (ros2 topic info -v) or change the publisher")))

    if m.deadline_misses > 0:
        ratio = (m.worst_gap_ms / m.deadline_ms) if m.deadline_ms else 0.0
        sev = "CRITICAL" if (m.deadline_ms is not None and m.worst_gap_ms > 3 * m.deadline_ms) else "WARN"
        score = min(90.0, 55.0 + 4.0 * min(m.deadline_misses, 8) + 3.0 * min(ratio, 5.0))
        findings.append(Finding(
            rule="DEADLINE_MISS", severity=sev, score=score, topic=m.deadline_topic,
            evidence=(f"{m.deadline_misses} deadline miss(es), worst gap {m.worst_gap_ms} ms "
                      f"vs deadline {m.deadline_ms} ms ({ratio:.1f}x)"),
            action=("check the publisher rate and the executor: split callback groups / "
                    "move blocking work off the control executor")))

    if m.liveliness_lost > 0:
        safe = bool(m.failsafe_ms is not None and m.failsafe_ms <= 2 and m.estop_latched)
        sev = "WARN" if safe else "CRITICAL"
        score = min(96.0, (70.0 if safe else 88.0) + 4.0 * min(m.liveliness_lost, 3))
        frames = "latched E-Stop in %d ms" % m.failsafe_ms if m.failsafe_ms is not None else "no fail-safe"
        findings.append(Finding(
            rule="LIVELINESS_EXPIRED", severity=sev, score=score, topic="publisher lease",
            evidence=f"publisher lease expired {m.liveliness_lost}x -> {frames}",
            action=("keep the latched E-Stop, find the stalled publisher (heartbeat / "
                    "watchdog) and require a manual reset after recovery")))

    if m.control_jitter_max_ms > 1:
        sev = "CRITICAL" if m.control_jitter_max_ms > 5 else "WARN"
        score = min(95.0, 50.0 + 2.0 * min(m.control_jitter_max_ms, 25))
        findings.append(Finding(
            rule="HOL_BLOCKING", severity=sev, score=score, topic="executor",
            evidence=(f"slow callback {m.slow_cb_ms} ms delayed the 1 kHz loop by "
                      f"{m.control_jitter_max_ms} ms ({m.missed_ticks} missed ticks, "
                      f"executor={m.executor})"),
            action=("put the slow work in its own callback group and run a "
                    "MultiThreadedExecutor, or move it into a separate node / process")))

    if m.packet_loss_pct > 1.0:
        score = min(80.0, 40.0 + 1.5 * min(m.packet_loss_pct, 20.0))
        findings.append(Finding(
            rule="PACKET_LOSS", severity="WARN", score=score, topic="link",
            evidence=(f"{m.packet_loss_pct:.1f}% of samples lost, delivery {m.delivery_pct:.1f}%, "
                      f"age p99 {m.age_p99_ms:.1f} ms"),
            action=("use RELIABLE + KEEP_LAST(depth) on the stream or fix the link "
                    "(EMI, load, termination)")))

    if m.late_state_missed > 0:
        score = min(70.0, 45.0 + 5.0 * m.late_state_missed)
        findings.append(Finding(
            rule="LATE_JOIN_STALE", severity="WARN", score=score, topic="durability",
            evidence=(f"late joiner missed {m.late_state_missed} latched state transition(s); "
                      f"{m.late_state_delivered} retained sample(s) delivered with TRANSIENT_LOCAL"),
            action=("make the state topic TRANSIENT_LOCAL (latched) and subscribe with "
                    "TRANSIENT_LOCAL so late joiners receive the last state immediately")))

    if not findings:
        findings.append(Finding(
            rule="HEALTHY", severity="OK", score=0.0, topic="loop",
            evidence=m.headline_ok or "no QoS or loop-health finding",
            action="none"))

    findings.sort(key=lambda f: (-f.score, _SEV_ORDER.get(f.severity, 9), f.rule))
    verdict = min((f.severity for f in findings), key=lambda s: _SEV_ORDER.get(s, 9))
    return LoopHealthReport(scenario=m.scenario, title=m.title, verdict=verdict,
                            findings=findings)


def print_diagnosis(report: LoopHealthReport) -> None:
    print(f"    diagnosis                  : {report.verdict} (top rule "
          f"{report.findings[0].rule} {report.findings[0].score:.1f})")
    for rank, f in enumerate(report.findings, start=1):
        print(f"      #{rank} {f.rule:<20s} {f.severity:<8s} {f.score:5.1f}  {f.topic}")
        for line in _wrap("evidence: " + f.evidence, 84):
            print("         " + line)
        for line in _wrap("action  : " + f.action, 84):
            print("         " + line)


# ============================================================================
# Section 1 -- QoS policy matrix verification
# ============================================================================


def _prof(rel: Reliability = Reliability.RELIABLE,
          dur: Durability = Durability.VOLATILE,
          depth: int = 1,
          deadline: Optional[int] = None,
          liveliness: Optional[int] = None) -> QoSProfile:
    return QoSProfile("probe", rel, dur, History.KEEP_LAST, depth,
                      deadline_ms=deadline, liveliness_ms=liveliness)


def section_qos_matrix() -> None:
    section(1, "QoS policy model and RxO (Request-vs-Offered) compatibility matrix")
    print("    profile        short QoS               reliability  durability       history        deadline  liveliness")
    for p in NAMED_PROFILES:
        dl = f"{p.deadline_ms} ms" if p.deadline_ms is not None else "infinite"
        lv = f"{p.liveliness_ms} ms" if p.liveliness_ms is not None else "infinite"
        hist = f"KEEP_LAST({p.depth})" if p.history is History.KEEP_LAST else "KEEP_ALL"
        print(f"    {p.name:<14s} {p.short():<23s} {p.reliability.value:<12s} {p.durability.value:<14s} "
              f"{hist:<14s} {dl:<8s}  {lv}")
    check(QOS_CONTROL_CMD.short() == "REL/VOL/KL1/D2/L20", "control_cmd short string")
    check(QOS_SENSOR_STREAM.short() == "BE/VOL/KL1/D3/L20", "sensor_stream short string")
    check(QOS_LATCHED_SAFETY.short() == "REL/TL/KL1/Dinf/Linf", "latched_safety short string")

    # -- Reliability: 2 x 2 RxO matrix ------------------------------------
    rel_match = rel_reject = 0
    for off in (Reliability.RELIABLE, Reliability.BEST_EFFORT):
        for req in (Reliability.RELIABLE, Reliability.BEST_EFFORT):
            issues = check_compatibility(_prof(rel=off), _prof(rel=req))
            expect_ok = not (req is Reliability.RELIABLE and off is Reliability.BEST_EFFORT)
            check((not issues) == expect_ok,
                  f"reliability RxO offered={off.value} requested={req.value}")
            if issues:
                rel_reject += 1
                check([i.policy for i in issues] == ["reliability"], "reliability policy tag")
            else:
                rel_match += 1
    print(f"    RxO reliability (2x2)     : 3 matched / 1 rejected  (BEST_EFFORT offer cannot satisfy a RELIABLE request)")

    # -- Durability: 2 x 2 RxO matrix --------------------------------------
    dur_match = dur_reject = 0
    for off in (Durability.TRANSIENT_LOCAL, Durability.VOLATILE):
        for req in (Durability.TRANSIENT_LOCAL, Durability.VOLATILE):
            issues = check_compatibility(_prof(dur=off), _prof(dur=req))
            expect_ok = not (req is Durability.TRANSIENT_LOCAL and off is Durability.VOLATILE)
            check((not issues) == expect_ok,
                  f"durability RxO offered={off.value} requested={req.value}")
            if issues:
                dur_reject += 1
                check([i.policy for i in issues] == ["durability"], "durability policy tag")
            else:
                dur_match += 1
    print(f"    RxO durability (2x2)      : 3 matched / 1 rejected  (VOLATILE offer cannot satisfy TRANSIENT_LOCAL)")

    # -- Deadline: offered <= requested -------------------------------------
    dl_cases = [
        (None, 5, False), (2, 5, True), (5, 5, True), (10, 5, False), (10, None, True),
    ]
    dl_match = dl_reject = 0
    for off, req, expect_ok in dl_cases:
        issues = check_compatibility(_prof(deadline=off), _prof(deadline=req))
        check((not issues) == expect_ok, f"deadline RxO offered={off} requested={req}")
        if issues:
            dl_reject += 1
            check(issues[0].policy == "deadline", "deadline policy tag")
        else:
            dl_match += 1
    print(f"    RxO deadline (5 cases)     : 3 matched / 2 rejected  (infinite offer fails a finite request; 10 ms offer fails a 5 ms request)")

    # -- Liveliness: offered lease <= requested lease --------------------------
    lv_cases = [
        (None, 20, False), (10, 20, True), (20, 20, True), (50, 20, False), (50, None, True),
    ]
    lv_match = lv_reject = 0
    for off, req, expect_ok in lv_cases:
        issues = check_compatibility(_prof(liveliness=off), _prof(liveliness=req))
        check((not issues) == expect_ok, f"liveliness RxO offered={off} requested={req}")
        if issues:
            lv_reject += 1
            check(issues[0].policy == "liveliness", "liveliness policy tag")
        else:
            lv_match += 1
    print(f"    RxO liveliness (5 cases)   : 3 matched / 2 rejected  (infinite lease fails a finite request; 50 ms lease fails a 20 ms request)")

    # -- History / depth: no RxO constraint ---------------------------------
    hist_match = 0
    for d_off in (1, 10):
        for d_req in (1, 10):
            issues = check_compatibility(_prof(depth=d_off), _prof(depth=d_req))
            check(not issues, "history/depth has no RxO rule")
            hist_match += 1
    print(f"    history/depth (2x2)        : 4 matched / 0 rejected  (local reader/writer setting, no RxO rule)")

    # -- Named profile cross matrix -----------------------------------------
    named_match = named_reject = 0
    for off in NAMED_PROFILES:
        for req in NAMED_PROFILES:
            if profiles_compatible(off, req):
                named_match += 1
            else:
                named_reject += 1
    print(f"    named profiles (6x6 = 36)  : {named_match} matched / {named_reject} rejected")
    check(rel_match == 3 and rel_reject == 1, "reliability matrix counts")
    check(dur_match == 3 and dur_reject == 1, "durability matrix counts")
    check(dl_match == 3 and dl_reject == 2, "deadline case counts")
    check(lv_match == 3 and lv_reject == 2, "liveliness case counts")
    check(hist_match == 4, "history matrix counts")
    check(named_match + named_reject == 36, "named matrix total")
    check([p.name for p in NAMED_PROFILES] ==
          ["control_cmd", "control_state", "sensor_stream", "latched_safety",
           "diagnostics", "robot_config"], "named profile order")

    # -- validation of illegal profiles ------------------------------------
    for bad_kwargs in ({"depth": 0}, {"deadline_ms": 0}, {"liveliness_ms": 0}):
        raised = False
        try:
            QoSProfile("bad", **bad_kwargs)
        except ValueError:
            raised = True
        check(raised, f"invalid QoS profile rejected: {bad_kwargs}")
    print("    invalid profiles           : depth=0, deadline=0, liveliness=0 -> ValueError (3/3)")
    print("    QoS model and RxO matcher verified")


# ============================================================================
# Section 2 -- Typed topics and broker matching
# ============================================================================


def section_broker_basics() -> None:
    section(2, "Typed topics and broker matching: type checks and creation-order independence")
    names = ", ".join(f"{t}={c.__name__}" for t, c in TOPIC_TYPES.items())
    print(f"    topic registry             : {len(TOPIC_TYPES)} topics -> {names}")

    def expect_type_error(fn: Callable[[], Any]) -> str:
        try:
            fn()
        except TopicTypeError as exc:
            return str(exc)
        raise AssertionError("TopicTypeError not raised")

    msg1 = expect_type_error(lambda: validate_topic_type("/bogus", ImuData))
    check("unknown topic" in msg1, "unknown topic raises TopicTypeError")
    print(f"    unknown topic              : TopicTypeError -> {msg1!r}")

    sim = Sim(LinkConfig(base_latency_ms=1, seed=7), executor="single")
    pub_cmd = sim.advertise("motion_ctrl", "/cmd_torque", CmdTorque, QOS_CONTROL_CMD)
    msg2 = expect_type_error(lambda: pub_cmd.publish(imu_message(0, 0)))
    check("expects CmdTorque" in msg2, "publishing a wrong message class raises TopicTypeError")
    print(f"    wrong publish message      : TopicTypeError -> {msg2!r}")

    msg3 = expect_type_error(
        lambda: sim.subscribe("x", "/imu/data", CmdTorque, QOS_SENSOR_STREAM, lambda m: None))
    check("carries ImuData" in msg3, "subscribing a wrong message class raises TopicTypeError")
    print(f"    wrong subscription message : TopicTypeError -> {msg3!r}")

    msg4 = expect_type_error(
        lambda: sim.advertise("x", "/imu/data", CmdTorque, QOS_SENSOR_STREAM))
    check("carries ImuData" in msg4, "advertising a wrong message class raises TopicTypeError")

    # creation order: publisher first, incompatible subscriber second
    ok = sim.subscribe("logger", "/cmd_torque", CmdTorque, QOS_CONTROL_CMD, lambda m: None,
                       name="logger_cmd")
    check(ok.connected and len(sim.incompatible) == 0, "compatible sub connects")

    # creation order: subscriber first, then VOLATILE publisher -> rejected at advertise
    sim2 = Sim(LinkConfig(base_latency_ms=1, seed=8), executor="single")
    sub_tl = sim2.subscribe("safety", "/e_stop", EStop, QOS_LATCHED_SAFETY, lambda m: None,
                            name="safety_latched")
    check(not sub_tl.connected, "no publisher yet -> not connected")
    vol_profile = QoSProfile("e_stop_volatile", Reliability.RELIABLE, Durability.VOLATILE,
                             History.KEEP_LAST, 1)
    pub_vol = sim2.advertise("safety_sup", "/e_stop", EStop, vol_profile, name="e_stop_volatile")
    check(len(sim2.incompatible) == 1 and not sub_tl.connected,
          "VOLATILE publisher advertised after TRANSIENT_LOCAL sub -> rejected")
    check(sim2.incompatible[0].issues[0].policy == "durability", "durability issue recorded")
    print("    creation order (sub first) : TRANSIENT_LOCAL sub + late VOLATILE pub -> rejected (durability)")

    sim3 = Sim(LinkConfig(base_latency_ms=1, seed=9), executor="single")
    sub_tl3 = sim3.subscribe("safety", "/e_stop", EStop, QOS_LATCHED_SAFETY, lambda m: None,
                             name="safety_latched")
    pub_tl3 = sim3.advertise("safety_sup", "/e_stop", EStop, QOS_LATCHED_SAFETY, name="e_stop_latched")
    check(sub_tl3.connected and len(sim3.incompatible) == 0,
          "TRANSIENT_LOCAL sub + TRANSIENT_LOCAL pub created later -> matched")
    print("    creation order (sub first) : TRANSIENT_LOCAL sub + late TRANSIENT_LOCAL pub -> matched")
    check(pub_vol.name == "e_stop_volatile" and pub_tl3.name == "e_stop_latched", "names kept")

    # echo round trip
    sim4 = Sim(LinkConfig(base_latency_ms=1, seed=10), executor="single")
    pub4 = sim4.advertise("imu_drv", "/imu/data", ImuData, QOS_SENSOR_STREAM)
    got: List[Tuple[int, ImuData]] = []
    sub4 = sim4.subscribe("ctrl", "/imu/data", ImuData, QOS_SENSOR_STREAM,
                          lambda m: got.append((sim4.t, m)))
    msg = imu_message(0, 0)
    pub4.publish(msg)
    sim4.run(2)
    check(len(got) == 1 and got[0][1] == msg and got[0][0] == 1, "echo round trip at tick 1")
    check(sub4.callbacks == 1 and sub4.received == 1 and sub4.deadline_misses == 0, "echo counters")
    print("    echo round trip            : 1 publish -> 1 callback at tick 1, message identical, 0 loss")
    print("    typed topics and broker matching verified")
# ============================================================================
# Section 3 -- S1: nominal 1 kHz control loop
# ============================================================================


def _sub_table(sub: Subscription, deadline_ms: Optional[int]) -> str:
    gaps_ms = gaps(sub.arrival_times)
    max_gap = max(gaps_ms) if gaps_ms else 0
    age = series_stats(sub.consume_ages)
    lost = sub.network_lost + sub.lost_after_retries
    return (f"    {sub.name:<26s} {sub.received:>5} {sub.callbacks:>5} {lost:>5} "
            f"{sub.duplicates:>4} {sub.history_dropped:>5} {sub.deadline_misses:>7} "
            f"{max_gap:>8} {age.p99:>8.1f} {age.maximum:>8.0f}")


def scenario_1_nominal() -> ScenarioOutcome:
    link = LinkConfig(base_latency_ms=1, jitter_ms=0, drop_prob=0.0, seed=1)
    sim = Sim(link, executor="single")
    stack = ControlStack(sim, group="default", diag_period_ms=100)
    end = 2000
    sim.run(end)

    section(3, "S1 - Nominal 1 kHz control loop: matched QoS, zero loss, zero deadline misses, zero jitter")
    print(f"    simulation                 : {sim.ticks_run} ticks (0..{end} ms), single-threaded executor, "
          f"link base {link.base_latency_ms} ms / jitter {link.jitter_ms} ms / drop {link.drop_prob * 100:.0f} %")
    print(f"    publishers                 : /imu/data {stack.imu_pub.published}  /cmd_torque {stack.cmd_pub.published}  "
          f"/joint_states {stack.joint_pub.published}  /e_stop {stack.estop_pub.published}  "
          f"/diagnostics {stack.diag_pub.published}")
    matched = sum(len(p.subscribers) for p in sim.publishers)
    print(f"    QoS links                  : {matched} matched / {len(sim.incompatible)} rejected")
    print("    subscription                rx    cb  lost  dup hdrop dl_miss max_gap  age_p99  age_max")
    for sub in sim.subscriptions:
        print(_sub_table(sub, sub.qos.deadline_ms))

    ctrl_delays = stack.ctrl_timer.start_delays()
    imu_delays = stack.imu_timer.start_delays()
    ctrl_periods = gaps([t for _s, t in stack.ctrl_timer.fires])
    ctrl_period = series_stats(ctrl_periods)
    print(f"    timer motion_ctrl@1kHz     : {len(stack.ctrl_timer.fires)} fires, max start delay "
          f"{max(ctrl_delays) if ctrl_delays else 0} ms, missed ticks {stack.ctrl_timer.missed_ticks}, "
          f"mean period {ctrl_period.mean:.3f} ms")
    print(f"    timer imu_drv@1kHz         : {len(stack.imu_timer.fires)} fires, max start delay "
          f"{max(imu_delays) if imu_delays else 0} ms, missed ticks {stack.imu_timer.missed_ticks}")
    if stack.diag_timer is not None:
        print(f"    timer diag@100ms           : {len(stack.diag_timer.fires)} fires, callback 0 ms")
    q_abs = max(abs(x) for x in stack.q)
    print(f"    closed-loop plant          : 6 joints, max |q| = {q_abs:.4f} rad, torque limit "
          f"{TORQUE_LIMIT_NM:.0f} N*m, torque enabled = {stack.torque_enabled}")

    # -- checks -------------------------------------------------------------
    check(len(sim.incompatible) == 0, "S1: every link matched")
    check(matched == 9, f"S1: 9 matched links, got {matched}")
    check(stack.imu_pub.published == end + 1, "S1: imu 1 kHz published every tick")
    check(stack.cmd_pub.published == end + 1, "S1: cmd 1 kHz published every tick")
    check(stack.joint_pub.published == end, "S1: joint_states published once per cmd")
    check(stack.cmd_sub.callbacks == end and stack.cmd_sub.received == end, "S1: drive got every cmd")
    check(stack.joint_sub_ctrl.received == end - 1 and stack.joint_sub_ctrl.callbacks == end - 1,
          "S1: motion_ctrl got every joint_states")
    check(stack.imu_sub_ctrl.received == end and stack.imu_sub_ctrl.callbacks == end,
          "S1: motion_ctrl got every imu sample")
    check(stack.estop_sub_drive.received == 1, "S1: latched boot E-Stop delivered once")
    check(stack.diag_sub.received == stack.diag_pub.published - 1, "S1: diagnostics count")
    for sub in sim.subscriptions:
        check(sub.deadline_misses == 0, f"S1: no deadline miss on {sub.name}")
        check(sub.network_lost == 0 and sub.lost_after_retries == 0, f"S1: no loss on {sub.name}")
        check(sub.history_dropped == 0, f"S1: no history overwrite on {sub.name}")
        if sub.topic != "/diagnostics" and sub.topic != "/e_stop":
            g = gaps(sub.arrival_times)
            check(g and max(g) == 1, f"S1: 1 ms cadence on {sub.name}")
    check(all(d == 0 for d in ctrl_delays) and stack.ctrl_timer.missed_ticks == 0,
          "S1: control timer never delayed")
    check(all(d == 0 for d in imu_delays), "S1: imu timer never delayed")
    check(series_stats(ctrl_periods).maximum == 1.0, "S1: control period exactly 1 ms")
    check(stack.torque_enabled and not stack.estop_engaged, "S1: safety state nominal")
    check(q_abs < 0.09, "S1: closed-loop posture stays inside the 0.1 rad target envelope")

    metrics = LoopMetrics(
        scenario="S1", title="Nominal 1 kHz control loop",
        matched_links=matched, incompatible_links=0, policy_violations=0,
        deadline_misses=0, worst_gap_ms=0, deadline_ms=2,
        packet_loss_pct=0.0, delivery_pct=100.0, age_p99_ms=1.0,
        control_jitter_max_ms=max(ctrl_delays) if ctrl_delays else 0,
        missed_ticks=stack.ctrl_timer.missed_ticks, executor="single-threaded",
        headline_ok=("nominal 1 kHz loop: 9/9 QoS links matched, 0 deadline misses, "
                     "0 loss, 0 ms jitter, plant bounded |q| < 0.09 rad"))
    report = diagnose_loop(metrics)
    print_diagnosis(report)
    check(report.verdict == "OK", "S1: diagnosis is OK")
    return ScenarioOutcome("S1", "Nominal 1 kHz control loop", metrics, report)


# ============================================================================
# Section 4 -- S2: QoS incompatibility detection
# ============================================================================


def scenario_2_qos_incompatibility() -> ScenarioOutcome:
    link = LinkConfig(base_latency_ms=1, jitter_ms=0, drop_prob=0.0, seed=2)
    sim = Sim(link, executor="single")
    pub = sim.advertise("imu_drv", "/imu/data", ImuData, QOS_SENSOR_STREAM,
                        name="imu_drv/imu_data")

    req_ok = QOS_SENSOR_STREAM
    req_rel = QoSProfile("reliable_stream", Reliability.RELIABLE, Durability.VOLATILE,
                         History.KEEP_LAST, 1, deadline_ms=3, liveliness_ms=20)
    req_latched = QoSProfile("reliable_latched", Reliability.RELIABLE, Durability.TRANSIENT_LOCAL,
                             History.KEEP_LAST, 1, deadline_ms=3, liveliness_ms=20)
    req_tight_dl = QoSProfile("tight_deadline", Reliability.BEST_EFFORT, Durability.VOLATILE,
                              History.KEEP_LAST, 1, deadline_ms=1, liveliness_ms=20)
    req_tight_lv = QoSProfile("tight_liveliness", Reliability.BEST_EFFORT, Durability.VOLATILE,
                              History.KEEP_LAST, 1, deadline_ms=3, liveliness_ms=10)
    req_loose = QoSProfile("loose_monitor", Reliability.BEST_EFFORT, Durability.VOLATILE,
                           History.KEEP_LAST, 1, deadline_ms=10, liveliness_ms=100)

    subs: List[Tuple[str, QoSProfile]] = [
        ("ctrl/imu_data", req_ok),
        ("logger/imu_reliable", req_rel),
        ("logger/imu_latched", req_latched),
        ("deadline_guard/imu_tight_dl", req_tight_dl),
        ("liveliness_guard/imu_tight_lv", req_tight_lv),
        ("diagnostics/imu_loose", req_loose),
    ]
    created: List[Subscription] = []
    for name, qos in subs:
        created.append(sim.subscribe(name.split("/")[0], "/imu/data", ImuData, qos,
                                     lambda m: None, name=name))

    sim.add_timer("imu_drv@1kHz", 1,
                  lambda: pub.publish(imu_message(sim.t, pub.published)), group="imu_drv")
    end = 1000
    sim.run(end)

    section(4, "S2 - QoS incompatibility: RxO mismatch detected, link rejected with a diagnosis")
    print(f"    publisher                  : imu_drv/imu_data on /imu/data, offered {pub.qos.name} "
          f"({pub.qos.short()})")
    rejected = [s for s in created if not s.connected]
    matched = [s for s in created if s.connected]
    violations = sum(len(i.issues) for i in sim.incompatible)
    print(f"    subscriptions on /imu/data : {len(created)} -> {len(matched)} matched / "
          f"{len(rejected)} rejected / {violations} policy violations")
    print("    subscription                    requested QoS          offered QoS            result    policies")
    issue_by_sub: Dict[str, List[Incompatibility]] = {}
    for ic in sim.incompatible:
        issue_by_sub.setdefault(ic.sub_name, []).extend(ic.issues)
    for sub in created:
        issues = issue_by_sub.get(sub.name, [])
        pol = ",".join(i.policy for i in issues) if issues else "-"
        result = "MATCHED" if sub.connected else "REJECTED"
        print(f"    {sub.name:<31s} {sub.qos.short():<22s} {pub.qos.short():<22s} {result:<9s} {pol}")
    print()
    for ic in sim.incompatible:
        print(f"    [REJECTED] '{ic.sub_name}' <- '{ic.pub_name}' on {ic.topic}")
        for iss in ic.issues:
            segs = _wrap(f"{iss.policy}: requested {iss.requested}, offered {iss.offered} - {iss.detail}", 82)
            print("      " + segs[0])
            for seg in segs[1:]:
                print("      " + seg)
            fsegs = _wrap(f"fix: {iss.fix}", 82)
            print("      " + fsegs[0])
            for seg in fsegs[1:]:
                print("      " + seg)
    print()
    print(f"    measured over {sim.ticks_run} ticks    : "
          + "  ".join(f"{s.name.split('/')[1]} rx={s.received}" for s in created))

    # -- checks -------------------------------------------------------------
    check(len(matched) == 2 and len(rejected) == 4, "S2: 2 matched, 4 rejected")
    check(violations == 5, f"S2: 5 policy violations, got {violations}")
    check([i.policy for i in issue_by_sub["logger/imu_reliable"]] == ["reliability"], "S2: reliability only")
    check([i.policy for i in issue_by_sub["logger/imu_latched"]] == ["reliability", "durability"],
          "S2: reliability + durability")
    check([i.policy for i in issue_by_sub["deadline_guard/imu_tight_dl"]] == ["deadline"], "S2: deadline only")
    check([i.policy for i in issue_by_sub["liveliness_guard/imu_tight_lv"]] == ["liveliness"],
          "S2: liveliness only")
    check(len(pub.subscribers) == 2, "S2: only the 2 compatible subscriptions attached")
    check(created[0].received == end and created[5].received == end, "S2: matched subs got 1000 samples each")
    check(created[0].callbacks == end and created[5].callbacks == end, "S2: matched subs ran 1000 callbacks")
    for s in rejected:
        check(s.received == 0 and s.callbacks == 0, f"S2: rejected sub {s.name} received nothing")
    check(pub.published == end + 1, "S2: publisher sent 1001 samples")
    check(all(len(i.detail) > 10 and len(i.fix) > 10 for ic in sim.incompatible for i in ic.issues),
          "S2: every violation carries a detail and a fix")

    metrics = LoopMetrics(
        scenario="S2", title="QoS incompatibility detection",
        matched_links=len(matched), incompatible_links=len(rejected),
        policy_violations=violations,
        headline_ok="4/6 subscriptions rejected by RxO matching; 5 policy violations diagnosed")
    report = diagnose_loop(metrics)
    print_diagnosis(report)
    check(report.verdict == "WARN" and report.findings[0].rule == "QOS_INCOMPATIBLE",
          "S2: diagnosis is QOS_INCOMPATIBLE WARN")
    return ScenarioOutcome("S2", "QoS incompatibility detection", metrics, report)


# ============================================================================
# Section 5 -- S3: late-joining subscriber (TRANSIENT_LOCAL vs VOLATILE)
# ============================================================================


@dataclass
class LateJoinRecord:
    name: str
    topic: str
    qos: QoSProfile
    sub: Subscription
    samples: List[Tuple[int, Any]] = field(default_factory=list)
    at_snapshot: int = 0


def scenario_3_late_join() -> ScenarioOutcome:
    link = LinkConfig(base_latency_ms=1, jitter_ms=0, drop_prob=0.0, seed=3)
    sim = Sim(link, executor="single")
    estop_pub = sim.advertise("safety_sup", "/e_stop", EStop, QOS_LATCHED_SAFETY,
                              name="safety_sup/e_stop")
    cfg_pub = sim.advertise("robot_config", "/robot_config", RobotConfig, QOS_ROBOT_CONFIG,
                            name="robot_config/robot_config")
    diag_pub_qos = QoSProfile("latched_event_log", Reliability.RELIABLE,
                              Durability.TRANSIENT_LOCAL, History.KEEP_LAST, 3)
    diag_pub = sim.advertise("event_log", "/diagnostics", Diagnostics, diag_pub_qos,
                             name="event_log/diagnostics")

    vol_estop_qos = QoSProfile("estop_volatile_sub", Reliability.RELIABLE, Durability.VOLATILE,
                               History.KEEP_LAST, 1)
    vol_cfg_qos = QoSProfile("config_volatile_sub", Reliability.RELIABLE, Durability.VOLATILE,
                             History.KEEP_LAST, 1)
    diag_d3_qos = QoSProfile("diag_tl_d3", Reliability.RELIABLE, Durability.TRANSIENT_LOCAL,
                             History.KEEP_LAST, 3)
    diag_d1_qos = QoSProfile("diag_tl_d1", Reliability.RELIABLE, Durability.TRANSIENT_LOCAL,
                             History.KEEP_LAST, 1)

    early_log: List[Tuple[int, EStop]] = []
    early_estop = sim.subscribe("safety_sup", "/e_stop", EStop, QOS_LATCHED_SAFETY,
                                lambda m: early_log.append((sim.t, m)),
                                name="safety_sup/e_stop_early")
    early_estop.name = "safety_sup/e_stop (early)"

    # t = 0: boot state, start-up parameters, five event-log samples
    estop_pub.publish(EStop(stamp_ms=0, seq=0, engaged=False, latched=False, reason="boot_ok"))
    cfg_pub.publish(RobotConfig(stamp_ms=0, seq=0, control_period_ms=1, torque_limit_nm=30.0,
                                control_mode="torque_pd"))

    def emit_event(k: int) -> None:
        diag_pub.publish(Diagnostics(stamp_ms=sim.t, seq=diag_pub.published, level="INFO",
                                     code=f"EVT{k}", detail=f"event {k}"))
    for k in range(5):
        sim.schedule(10 * (k + 1), lambda k=k: emit_event(k))

    # t = 200: operator presses the E-Stop (retained as the latched state)
    sim.schedule(200, lambda: estop_pub.publish(
        EStop(stamp_ms=200, seq=estop_pub.published, engaged=True, latched=True,
              reason="operator_estop")))

    # t = 500: six late joiners created while the system is already running
    late: List[LateJoinRecord] = []
    lj_estop_latched = LateJoinRecord("estop_late_latched", "/e_stop", QOS_LATCHED_SAFETY, None)  # type: ignore[arg-type]
    lj_estop_volatile = LateJoinRecord("estop_late_volatile", "/e_stop", vol_estop_qos, None)  # type: ignore[arg-type]
    lj_cfg_latched = LateJoinRecord("config_late_latched", "/robot_config", QOS_ROBOT_CONFIG, None)  # type: ignore[arg-type]
    lj_cfg_volatile = LateJoinRecord("config_late_volatile", "/robot_config", vol_cfg_qos, None)  # type: ignore[arg-type]
    lj_diag_d3 = LateJoinRecord("diag_late_tl_depth3", "/diagnostics", diag_d3_qos, None)  # type: ignore[arg-type]
    lj_diag_d1 = LateJoinRecord("diag_late_tl_depth1", "/diagnostics", diag_d1_qos, None)  # type: ignore[arg-type]

    def join_late() -> None:
        for rec, node, topic, mtype, qos in (
                (lj_estop_latched, "safety_sup", "/e_stop", EStop, QOS_LATCHED_SAFETY),
                (lj_estop_volatile, "safety_sup", "/e_stop", EStop, vol_estop_qos),
                (lj_cfg_latched, "motion_ctrl", "/robot_config", RobotConfig, QOS_ROBOT_CONFIG),
                (lj_cfg_volatile, "motion_ctrl", "/robot_config", RobotConfig, vol_cfg_qos),
                (lj_diag_d3, "monitor", "/diagnostics", Diagnostics, diag_d3_qos),
                (lj_diag_d1, "monitor", "/diagnostics", Diagnostics, diag_d1_qos)):
            rec.sub = sim.subscribe(node, topic, mtype, qos,
                                    lambda m, rec=rec: rec.samples.append((sim.t, m)),
                                    name=rec.name)
            late.append(rec)
    sim.schedule(500, join_late)

    # t = 1000: snapshot of what each late joiner has received so far
    def snapshot() -> None:
        for rec in late:
            rec.at_snapshot = rec.sub.received
    sim.schedule(1000, snapshot)

    # t = 1500: operator releases the latch after inspection
    sim.schedule(1500, lambda: estop_pub.publish(
        EStop(stamp_ms=1500, seq=estop_pub.published, engaged=False, latched=True,
              reason="reset_after_inspection")))

    end = 1600
    sim.run(end)

    section(5, "S3 - Late-joining subscribers: TRANSIENT_LOCAL delivers the retained state, VOLATILE misses it")
    timeline = ("t=0 boot /e_stop + /robot_config, 5 /diagnostics events (t=10..50); t=200 /e_stop "
                "ENGAGED (latched); t=500 six late joiners; t=1500 /e_stop released (latched)")
    for i, seg in enumerate(_wrap(timeline, 92)):
        print(("    timeline                   : " if i == 0 else "                                 ") + seg)
    early_t = [t for t, _m in early_log]
    early_seq = [m.seq for _t, m in early_log]
    early_engaged = [m.engaged for _t, m in early_log]
    print(f"    early subscriber (TL)      : rx {len(early_log)}  seq {early_seq}  at t={early_t}  "
          f"engaged={early_engaged}")
    print("    late joiner                    topic          requested QoS         at 1000 ms  final rx  seqs        first sample")
    for rec in late:
        first = rec.samples[0] if rec.samples else None
        first_txt = f"t={first[0]} seq={first[1].seq}" if first else "never"
        if rec.topic == "/e_stop" and first:
            first_txt += f" engaged={first[1].engaged}"
        if rec.topic == "/robot_config" and first:
            first_txt += f" period={first[1].control_period_ms} ms"
        print(f"    {rec.name:<30s} {rec.topic:<14s} {rec.qos.short():<22s} "
              f"{rec.at_snapshot:>10} {rec.sub.received:>9}  {str(rec.sub.delivered_seqs):<12s} {first_txt}")
    print(f"    retained history           : /e_stop depth {estop_pub.qos.depth} -> {len(estop_pub.retained)} held; "
          f"/diagnostics depth {diag_pub.qos.depth} -> {len(diag_pub.retained)} held "
          f"(seqs {[s.seq for s in diag_pub.retained]})")

    # -- checks -------------------------------------------------------------
    check(early_seq == [0, 1, 2] and early_t == [1, 201, 1501], "S3: early subscriber timeline")
    check(early_engaged == [False, True, False], "S3: early subscriber saw both transitions")

    check(lj_estop_latched.sub.connected and lj_estop_volatile.sub.connected,
          "S3: both late E-Stop subscriptions matched")
    check(lj_estop_latched.at_snapshot == 1, "S3: TRANSIENT_LOCAL late joiner got the retained state by 1000 ms")
    check(lj_estop_volatile.at_snapshot == 0, "S3: VOLATILE late joiner got nothing by 1000 ms")
    first_t, first_msg = lj_estop_latched.samples[0]
    check(first_t == 501 and first_msg.seq == 1 and first_msg.engaged and first_msg.latched,
          "S3: latched late joiner gets seq 1 engaged=True at t=501")
    check(lj_estop_latched.sub.delivered_seqs == [1, 2], "S3: latched late joiner gets retained + live release")
    check(lj_estop_volatile.sub.delivered_seqs == [2], "S3: volatile late joiner only gets the live release")
    check(all(not m.engaged for _t, m in lj_estop_volatile.samples),
          "S3: volatile late joiner never sees the engaged transition")

    check(lj_cfg_latched.at_snapshot == 1 and lj_cfg_latched.sub.delivered_seqs == [0],
          "S3: latched config delivered to late joiner")
    check(lj_cfg_latched.samples[0][1].control_period_ms == 1 and
          lj_cfg_latched.samples[0][1].control_mode == "torque_pd", "S3: config payload intact")
    check(lj_cfg_volatile.at_snapshot == 0 and lj_cfg_volatile.sub.received == 0,
          "S3: volatile late joiner never gets /robot_config")

    check(lj_diag_d3.sub.delivered_seqs == [2, 3, 4], "S3: depth-3 reader gets last 3 retained samples")
    check(lj_diag_d1.sub.delivered_seqs == [4] and lj_diag_d1.sub.history_dropped == 2,
          "S3: depth-1 reader keeps only the newest retained sample")
    check(lj_diag_d3.sub.first_arrival_ms == 501, "S3: retained delivery latency 1 ms")

    metrics = LoopMetrics(
        scenario="S3", title="Late-join durability: TRANSIENT_LOCAL vs VOLATILE",
        late_state_missed=1, late_state_delivered=2,
        headline_ok="TRANSIENT_LOCAL delivered /e_stop + /robot_config at +1 ms; VOLATILE missed the engaged state")
    report = diagnose_loop(metrics)
    print_diagnosis(report)
    check(report.verdict == "WARN" and report.findings[0].rule == "LATE_JOIN_STALE",
          "S3: diagnosis calls out the stale VOLATILE late joiner")
    return ScenarioOutcome("S3", "Late-join durability", metrics, report)


# ============================================================================
# Section 6 -- S4: lossy / jittery link trade-off
# ============================================================================


@dataclass
class LossyResult:
    name: str
    reliability: str
    depth: int
    published: int
    callbacks: int
    received: int
    lost: int
    loss_pct: float
    delivery_pct: float
    overwrite_pct: float
    retransmissions: int
    deadline_misses: int
    transit: SeriesStats
    age: SeriesStats
    fresh_pct: float
    max_cb_gap: int
    cb_gap_p99: float
    history_dropped: int


def run_lossy_stream(name: str, reliability: Reliability, depth: int, link: LinkConfig,
                     end: int = 3000) -> LossyResult:
    sim = Sim(link, executor="single")
    pub_qos = QoSProfile(f"{name}_pub", reliability, Durability.VOLATILE, History.KEEP_LAST, 1,
                         deadline_ms=5, liveliness_ms=100)
    sub_qos = QoSProfile(f"{name}_sub", reliability, Durability.VOLATILE, History.KEEP_LAST, depth,
                         deadline_ms=5, liveliness_ms=100)
    pub = sim.advertise("imu_drv", "/imu/data", ImuData, pub_qos, name=f"{name}/imu_drv")
    sub = sim.subscribe("ctrl", "/imu/data", ImuData, sub_qos, lambda m: None,
                        name=f"{name}/ctrl")
    sim.add_timer("imu_tx@1kHz", 1,
                  lambda: pub.publish(imu_message(sim.t, pub.published)), group="imu")
    sim.run(end)

    lost = sub.network_lost + sub.lost_after_retries
    ages = sub.consume_ages
    fresh = sum(1 for a in ages if a <= 2)
    cb_gaps = gaps(sub.callback_times)
    return LossyResult(
        name=name, reliability=reliability.value, depth=depth,
        published=pub.published, callbacks=sub.callbacks, received=sub.received,
        lost=lost,
        loss_pct=100.0 * lost / max(1, pub.published),
        delivery_pct=100.0 * sub.callbacks / max(1, pub.published),
        overwrite_pct=100.0 * sub.history_dropped / max(1, pub.published),
        retransmissions=sub.retransmissions, deadline_misses=sub.deadline_misses,
        transit=series_stats(sub.arrival_latencies), age=series_stats(ages),
        fresh_pct=100.0 * fresh / max(1, len(ages)),
        max_cb_gap=max(cb_gaps) if cb_gaps else 0,
        cb_gap_p99=series_stats(cb_gaps).p99,
        history_dropped=sub.history_dropped)


def scenario_4_lossy_link() -> ScenarioOutcome:
    link = LinkConfig(base_latency_ms=1, jitter_ms=3, drop_prob=0.15, retransmit_ms=2,
                      max_retransmits=3, seed=20261224)
    end = 3000
    res_rel1 = run_lossy_stream("reliable_k1", Reliability.RELIABLE, 1, link, end)
    res_rel10 = run_lossy_stream("reliable_k10", Reliability.RELIABLE, 10, link, end)
    res_be1 = run_lossy_stream("best_effort_k1", Reliability.BEST_EFFORT, 1, link, end)
    results = [res_rel1, res_rel10, res_be1]

    section(6, "S4 - Lossy, jittery link: RELIABLE + KEEP_LAST vs BEST_EFFORT + KEEP_LAST(1) trade-off")
    print(f"    link                       : base {link.base_latency_ms} ms + uniform jitter 0..{link.jitter_ms} ms, "
          f"drop {link.drop_prob * 100:.0f} %/attempt, RELIABLE retry after {link.retransmit_ms} ms "
          f"x{link.max_retransmits}, seed {link.seed}")
    print(f"    stream                     : /imu/data 1 kHz x {end + 1} ticks, deadline 5 ms, liveliness 100 ms, "
          f"consumer callback 0 ms")
    print("    config                        delivery%  loss%  lost_n  overwrite%  retry  dl_miss  transit_p99  age_mean  age_p99  age_max  fresh<=2ms  cb_gap_max")
    for r in results:
        label = f"{r.reliability} + KEEP_LAST({r.depth})"
        print(f"    {label:<28s} {r.delivery_pct:9.2f} {r.loss_pct:6.2f} {r.lost:7d} {r.overwrite_pct:11.2f} {r.retransmissions:6} "
              f"{r.deadline_misses:8} {r.transit.p99:12.1f} {r.age.mean:9.2f} {r.age.p99:8.1f} "
              f"{r.age.maximum:8.0f} {r.fresh_pct:11.1f} {r.max_cb_gap:11d}")
    reading = (
        f"RELIABLE+KEEP_LAST(10) delivers {res_rel10.delivery_pct:.2f} % "
        f"(lost {res_rel10.lost}, overwrites {res_rel10.overwrite_pct:.2f} %) with age p99 "
        f"{res_rel10.age.p99:.1f} ms; RELIABLE+KEEP_LAST(1) overwrites {res_rel1.overwrite_pct:.2f} % at the "
        f"reader when a retransmission releases a burst of held samples; BEST_EFFORT+KEEP_LAST(1) loses "
        f"{res_be1.loss_pct:.2f} % on the wire but has the lowest age p99 ({res_be1.age.p99:.1f} ms).")
    for i, seg in enumerate(_wrap(reading, 92)):
        print(("    reading                    : " if i == 0 else "                                 ") + seg)
    ordering = (
        f"ordered RELIABLE delivery holds later samples while a gap is retransmitted -> "
        f"{res_rel10.deadline_misses} deadline misses (max callback gap {res_rel10.max_cb_gap} ms) vs "
        f"{res_be1.deadline_misses} on BEST_EFFORT (max gap {res_be1.max_cb_gap} ms).")
    for i, seg in enumerate(_wrap(ordering, 92)):
        print(("    ordering cost              : " if i == 0 else "                                 ") + seg)

    # -- checks -------------------------------------------------------------
    for r in results:
        check(r.published == end + 1, f"S4: {r.name} published every tick")
    check(res_be1.loss_pct > 10.0 and res_be1.delivery_pct < 90.0, "S4: BEST_EFFORT loses ~15 % of the stream")
    check(res_rel1.lost <= 5 and res_rel10.lost <= 5, "S4: RELIABLE recovers all but a handful of samples")
    check(res_rel10.delivery_pct > 99.5, "S4: RELIABLE + KEEP_LAST(10) delivers > 99.5 %")
    check(res_rel10.callbacks > res_rel1.callbacks, "S4: deeper history delivers more samples than depth 1")
    check(res_rel10.callbacks > res_be1.callbacks, "S4: RELIABLE delivers more than BEST_EFFORT")
    check(res_be1.age.p99 <= res_rel10.age.p99, "S4: BEST_EFFORT has the fresher tail (lower age p99)")
    check(res_rel1.overwrite_pct > res_rel10.overwrite_pct, "S4: depth 1 overwrites more history than depth 10")
    check(res_rel10.history_dropped == 0, "S4: depth 10 never overwrites a queued sample")
    check(res_rel1.retransmissions > 0 and res_rel10.retransmissions == res_rel1.retransmissions,
          "S4: retransmissions counted on both RELIABLE configs")
    check(res_be1.retransmissions == 0, "S4: BEST_EFFORT never retransmits")
    check(res_be1.deadline_misses <= res_rel10.deadline_misses,
          "S4: ordered RELIABLE recovery misses at least as many 5 ms deadlines as BEST_EFFORT")
    check(res_rel10.max_cb_gap <= 10 and res_be1.max_cb_gap <= 10,
          "S4: worst callback gap bounded by the retry schedule / drop streak")

    metrics = LoopMetrics(
        scenario="S4", title=f"Lossy link trade-off (BEST_EFFORT + KEEP_LAST(1), {link.drop_prob * 100:.0f} % drop)",
        packet_loss_pct=res_be1.loss_pct, delivery_pct=res_be1.delivery_pct,
        age_p99_ms=res_be1.age.p99, deadline_misses=res_be1.deadline_misses,
        worst_gap_ms=res_be1.max_cb_gap, deadline_ms=5, deadline_topic="/imu/data",
        headline_ok="lossy link: RELIABLE 0 permanent loss vs BEST_EFFORT 15 % loss, freshness trade-off measured")
    report = diagnose_loop(metrics)
    print_diagnosis(report)
    return ScenarioOutcome("S4", "Lossy link trade-off", metrics, report)
# ============================================================================
# Section 7 -- S5: deadline violation and liveliness expiry -> safety fail-safe
# ============================================================================


def scenario_5_deadline_liveliness() -> ScenarioOutcome:
    link = LinkConfig(base_latency_ms=1, jitter_ms=0, drop_prob=0.0, seed=5)
    sim = Sim(link, executor="single")
    imu_pub = sim.advertise("imu_drv", "/imu/data", ImuData, QOS_SENSOR_STREAM,
                            name="imu_drv/imu_data")
    estop_pub = sim.advertise("safety_sup", "/e_stop", EStop, QOS_LATCHED_SAFETY,
                              name="safety_sup/e_stop")
    cmd_pub = sim.advertise("motion_ctrl", "/cmd_torque", CmdTorque, QOS_CONTROL_CMD,
                            name="motion_ctrl/cmd_torque")

    st: Dict[str, Any] = {
        "enabled": True, "misses": [], "lost": [], "regained": None,
        "estop_pub_ms": None, "estop_rx_ms": None, "zero_cmd_ms": None,
        "reset_rx_ms": None, "cmd_log": [], "estop_log": [],
    }

    def on_deadline(ev: DeadlineMiss) -> None:
        st["misses"].append(ev)

    def on_lost(ev: LivelinessEvent) -> None:
        st["lost"].append(ev)
        st["estop_pub_ms"] = sim.t
        estop_pub.publish(EStop(stamp_ms=sim.t, seq=estop_pub.published, engaged=True,
                                latched=True, reason="liveliness_lost:/imu/data"))

    def on_regained(ev: LivelinessEvent) -> None:
        st["regained"] = ev.t_ms

    safety_imu = sim.subscribe("safety_sup", "/imu/data", ImuData, QOS_SENSOR_STREAM,
                               lambda m: None, name="safety_sup/imu_data",
                               on_deadline_missed=on_deadline,
                               on_liveliness_lost=on_lost,
                               on_liveliness_regained=on_regained)

    def on_estop(msg: EStop) -> None:
        st["estop_log"].append((sim.t, msg))
        engaged = msg.engaged or msg.latched
        if engaged:
            if st["estop_rx_ms"] is None:
                st["estop_rx_ms"] = sim.t
            st["enabled"] = False
        else:
            st["enabled"] = True
            st["reset_rx_ms"] = sim.t

    drive_estop = sim.subscribe("drive_fw", "/e_stop", EStop, QOS_LATCHED_SAFETY, on_estop,
                                name="drive_fw/e_stop")

    def control_tick() -> None:
        if st["enabled"]:
            tau = tuple(clamp_torque(KP * v) for v in joint_target(sim.t))
        else:
            tau = (0.0,) * JOINTS
            if st["zero_cmd_ms"] is None:
                st["zero_cmd_ms"] = sim.t
        st["cmd_log"].append((sim.t, tau))
        cmd_pub.publish(CmdTorque(stamp_ms=sim.t, seq=cmd_pub.published, torque=tau))

    ctrl_timer = sim.add_timer("motion_ctrl@1kHz", 1, control_tick, group="ctrl")

    def imu_publish_tick() -> None:
        t = sim.t
        if 600 <= t <= 602:            # 4 ms gap
            return
        if 800 <= t <= 809:            # 10 ms outage (deadline miss, lease still valid)
            return
        if 1200 <= t <= 1499:          # publisher stall -> liveliness lease expires
            return
        imu_pub.publish(imu_message(t, imu_pub.published))

    imu_timer = sim.add_timer("imu_drv@1kHz", 1, imu_publish_tick, group="imu")

    # t = 1700: operator resets the latched E-Stop after inspection
    def operator_reset() -> None:
        estop_pub.publish(EStop(stamp_ms=sim.t, seq=estop_pub.published, engaged=False,
                                latched=False, reason="manual_reset"))
    sim.schedule(1700, operator_reset)

    end = 1800
    sim.run(end)

    misses: List[DeadlineMiss] = st["misses"]
    lost_events: List[LivelinessEvent] = st["lost"]
    section(7, "S5 - Deadline violation and Liveliness expiry: publisher stall -> automatic latched E-Stop")
    print(f"    setup                      : /imu/data 1 kHz BEST_EFFORT, deadline {QOS_SENSOR_STREAM.deadline_ms} ms, "
          f"liveliness lease {QOS_SENSOR_STREAM.liveliness_ms} ms -> safety_sup hooks")
    injected = ("4 ms gap at t=600..603, 10 ms outage at 800..809, publisher stop at 1200..1499, "
                "resume 1500, operator reset 1700")
    for i, seg in enumerate(_wrap(injected, 92)):
        print(("    injected script            : " if i == 0 else "                                 ") + seg)
    print(f"    deadline misses            : {len(misses)} -> "
          + ", ".join(f"t={m.t_ms} (last_rx {m.last_rx_ms}, gap {m.gap_ms} ms)" for m in misses))
    nominal_misses = sum(1 for m in misses if m.t_ms < 600)
    print(f"    nominal window 0..599      : {nominal_misses} deadline misses")
    print(f"    liveliness                 : last publish 1199 ms -> LIVELINESS_LOST at "
          f"{lost_events[0].t_ms if lost_events else -1} ms (lease {QOS_SENSOR_STREAM.liveliness_ms} ms), "
          f"regained at {st['regained']} ms")
    failsafe = (st["zero_cmd_ms"] - lost_events[0].t_ms) if lost_events and st["zero_cmd_ms"] else None
    reaction = (f"E-Stop published {st['estop_pub_ms']} ms (same tick as expiry), received by drive_fw "
                f"{st['estop_rx_ms']} ms (+1 ms), zero-torque cmd {st['zero_cmd_ms']} ms (+{failsafe} ms "
                f"from expiry)")
    for i, seg in enumerate(_wrap(reaction, 92)):
        print(("    fail-safe reaction         : " if i == 0 else "                                 ") + seg)
    last_estop_msg: EStop = st["estop_log"][0][1]
    print(f"    E-Stop latch               : engaged={last_estop_msg.engaged} latched={last_estop_msg.latched} "
          f"reason={last_estop_msg.reason}; latch holds while /imu/data resumes at 1500 ms")
    print(f"    recovery                   : liveliness regained {st['regained']} ms; manual reset received "
          f"{st['reset_rx_ms']} ms -> drive_fw torque enabled again")
    zero_window = [tau for t, tau in st["cmd_log"] if failsafe is not None and
                   lost_events[0].t_ms + failsafe <= t <= 1700]
    zero_ok = all(all(v == 0.0 for v in tau) for tau in zero_window)
    nonzero_after = [t for t, tau in st["cmd_log"] if t >= 1701 and any(v != 0.0 for v in tau)]
    resume_t = nonzero_after[0] if nonzero_after else None
    print(f"    torque while latched       : {len(zero_window)} zero-torque commands in "
          f"[{st['zero_cmd_ms']}, 1700] ms, all zero = {zero_ok}; torque resumes at {resume_t} ms "
          f"(next 1 kHz tick after the 1701 reset callback)")

    # -- checks -------------------------------------------------------------
    check([m.t_ms for m in misses] == [603, 803, 1203], "S5: deadline misses at 603, 803, 1203")
    check([m.gap_ms for m in misses] == [4, 11, 301], "S5: measured gaps 4, 11, 301 ms")
    check(all(m.deadline_ms == 3 for m in misses), "S5: every miss reported the 3 ms deadline")
    check(nominal_misses == 0, "S5: no deadline miss in the nominal window")
    check(len(lost_events) == 1 and lost_events[0].t_ms == 1219, "S5: lease expires at 1199 + 20 ms")
    check(lost_events[0].kind == "lost" and lost_events[0].last_activity_ms == 1199,
          "S5: liveliness event carries last publish time")
    check(st["regained"] == 1500, "S5: liveliness regained on resume publish")
    check(st["estop_pub_ms"] == 1219 and st["estop_rx_ms"] == 1220, "S5: E-Stop pub 1219, rx 1220")
    check(failsafe == 2, f"S5: zero-torque command 2 ms after lease expiry, got {failsafe}")
    check(last_estop_msg.engaged and last_estop_msg.latched, "S5: E-Stop engaged and latched")
    check("liveliness_lost" in last_estop_msg.reason, "S5: E-Stop reason names the liveliness loss")
    check(st["reset_rx_ms"] == 1701 and st["enabled"] is True, "S5: manual reset re-enables at 1701")
    check(len(st["estop_log"]) == 2 and st["estop_log"][1][1].engaged is False,
          "S5: second E-Stop message is the operator reset")
    check(zero_ok and len(zero_window) == 1700 - st["zero_cmd_ms"] + 1,
          "S5: every control tick while latched commands zero torque")
    check(resume_t == 1702, f"S5: torque resumes at 1702 (next tick after reset), got {resume_t}")
    check(safety_imu.received == 1487, f"S5: safety_sup received 1487 samples, got {safety_imu.received}")
    check(imu_pub.published == 1488, "S5: imu published 1488 samples (last arrival at 1801 ms is past the end)")
    check(ctrl_timer.missed_ticks == 0, "S5: control timer unaffected")

    metrics = LoopMetrics(
        scenario="S5", title="Deadline & liveliness monitor",
        deadline_misses=len(misses), worst_gap_ms=max(m.gap_ms or 0 for m in misses),
        deadline_ms=3, deadline_topic="/imu/data",
        liveliness_lost=len(lost_events), failsafe_ms=failsafe, estop_latched=True,
        headline_ok="deadline + liveliness fail-safe exercised")
    report = diagnose_loop(metrics)
    print_diagnosis(report)
    check(report.verdict == "CRITICAL" and report.findings[0].rule == "DEADLINE_MISS",
          "S5: diagnosis CRITICAL with DEADLINE_MISS first")
    liv = [f for f in report.findings if f.rule == "LIVELINESS_EXPIRED"]
    check(liv and liv[0].severity == "WARN", "S5: liveliness finding is WARN because the fail-safe latched in <= 2 ms")
    return ScenarioOutcome("S5", "Deadline & liveliness monitor", metrics, report)


# ============================================================================
# Section 8 -- S6: slow callback head-of-line blocking vs isolated executor
# ============================================================================


@dataclass
class HolResult:
    config: str
    executor: str
    groups: str
    ctrl_fires: int
    ctrl_max_delay: int
    ctrl_delayed: int
    ctrl_missed: int
    ctrl_max_period: int
    imu_fires: int
    imu_max_delay: int
    cmd_callbacks: int
    cmd_max_gap: int
    cmd_deadline_misses: int
    diag_fires: int
    diag_duration_ms: int


def run_hol_config(config: str, executor_mode: str, group: str, diag_group: str,
                   groups_label: str, end: int = 1999) -> HolResult:
    sim = Sim(LinkConfig(base_latency_ms=1, jitter_ms=0, drop_prob=0.0, seed=6),
              executor=executor_mode)
    stack = ControlStack(sim, group=group, diag_group=diag_group, slow_diag_ms=25,
                         diag_period_ms=100)
    sim.run(end)
    ctrl_delays = stack.ctrl_timer.start_delays()
    ctrl_starts = [t for _s, t in stack.ctrl_timer.fires]
    ctrl_periods = gaps(ctrl_starts)
    imu_delays = stack.imu_timer.start_delays()
    cmd_gaps = gaps(stack.cmd_sub.arrival_times)
    diag_fires = len(stack.diag_timer.fires) if stack.diag_timer is not None else 0
    return HolResult(
        config=config, executor=executor_mode, groups=groups_label,
        ctrl_fires=len(stack.ctrl_timer.fires),
        ctrl_max_delay=max(ctrl_delays) if ctrl_delays else 0,
        ctrl_delayed=sum(1 for d in ctrl_delays if d > 0),
        ctrl_missed=stack.ctrl_timer.missed_ticks,
        ctrl_max_period=max(ctrl_periods) if ctrl_periods else 0,
        imu_fires=len(stack.imu_timer.fires),
        imu_max_delay=max(imu_delays) if imu_delays else 0,
        cmd_callbacks=stack.cmd_sub.callbacks,
        cmd_max_gap=max(cmd_gaps) if cmd_gaps else 0,
        cmd_deadline_misses=stack.cmd_sub.deadline_misses,
        diag_fires=diag_fires, diag_duration_ms=25)


def scenario_6_hol_blocking() -> ScenarioOutcome:
    a = run_hol_config("A single-threaded", "single", "default", "default", "1 exclusive group")
    b = run_hol_config("B multi, one group", "multi", "default", "default", "1 exclusive group")
    c = run_hol_config("C multi, split groups", "multi", "control", "diag", "control + diag groups")
    results = [a, b, c]

    section(8, "S6 - Slow callback (25 ms) head-of-line blocking: single-threaded vs isolated callback groups")
    print("    setup                      : diag timer every 100 ms with a 25 ms callback in the same node graph as "
          "the 1 kHz control loop")
    print(f"    simulation                 : 2000 ticks (0..1999 ms), 19 slow diag callbacks, 1 ms link, no loss")
    print("    config                    executor  callback groups        ctrl_fires  max_delay  delayed  missed_ticks  max_period  imu_fires  cmd_max_gap  cmd_dl_miss  diag_fires")
    for r in results:
        print(f"    {r.config:<25s} {r.executor:<8s}  {r.groups:<23s} {r.ctrl_fires:>10} {r.ctrl_max_delay:>10} "
              f"{r.ctrl_delayed:>8} {r.ctrl_missed:>13} {r.ctrl_max_period:>11} {r.imu_fires:>10} "
              f"{r.cmd_max_gap:>12} {r.cmd_deadline_misses:>11} {r.diag_fires:>11}")

    # -- checks -------------------------------------------------------------
    check(a.diag_fires == 19 and b.diag_fires == 19 and c.diag_fires == 19, "S6: 19 slow callbacks in every config")
    check(a.ctrl_max_delay == 24 and a.ctrl_delayed == 19 and a.ctrl_missed == 456,
          "S6: single-threaded executor delays the loop 24 ms on each of 19 slow callbacks")
    check(a.ctrl_missed == 24 * 19, "S6: missed ticks = 24 per slow callback")
    check(a.ctrl_max_period == 25 and a.imu_max_delay == 24 and a.imu_fires == a.ctrl_fires,
          "S6: the whole single-threaded node graph stalls together")
    check(a.cmd_max_gap == 25 and a.cmd_deadline_misses == 19,
          "S6: /cmd_torque gap 25 ms -> 19 deadline misses")
    check(b.ctrl_fires == a.ctrl_fires and b.ctrl_missed == a.ctrl_missed and
          b.cmd_deadline_misses == a.cmd_deadline_misses,
          "S6: one callback group on a MultiThreadedExecutor behaves like single-threaded")
    check(c.ctrl_fires == 2000 and c.ctrl_max_delay == 0 and c.ctrl_missed == 0 and c.ctrl_delayed == 0,
          "S6: separate callback groups leave the control loop untouched")
    check(c.ctrl_max_period == 1 and c.imu_fires == 2000 and c.imu_max_delay == 0,
          "S6: 1 ms control and IMU cadence preserved")
    check(c.cmd_max_gap == 1 and c.cmd_deadline_misses == 0, "S6: /cmd_torque stays 1 ms apart with no deadline miss")

    metrics_a = LoopMetrics(
        scenario="S6", title="Slow callback head-of-line blocking",
        deadline_misses=a.cmd_deadline_misses, worst_gap_ms=a.cmd_max_gap, deadline_ms=2,
        deadline_topic="/cmd_torque",
        control_jitter_max_ms=a.ctrl_max_delay, missed_ticks=a.ctrl_missed,
        executor="single-threaded", slow_cb_ms=25,
        headline_ok="slow 25 ms callback stalls the 1 kHz loop by 24 ms")
    report_a = diagnose_loop(metrics_a)
    print()
    print_diagnosis(report_a)
    metrics_c = LoopMetrics(
        scenario="S6", title="Slow callback isolated in its own callback group",
        control_jitter_max_ms=c.ctrl_max_delay, missed_ticks=c.ctrl_missed,
        executor="multi-threaded", slow_cb_ms=25,
        headline_ok="separate callback group + MultiThreadedExecutor: 0 ms jitter, 0 missed ticks")
    report_c = diagnose_loop(metrics_c)
    check(report_a.verdict == "CRITICAL" and report_a.findings[0].rule == "HOL_BLOCKING",
          "S6: single-threaded diagnosis is HOL_BLOCKING CRITICAL")
    check(report_c.verdict == "OK", "S6: isolated callback group diagnosis is OK")
    print(f"    isolated fix (config C)    : {report_c.verdict} - {report_c.headline}")
    check(_CHECKS > 0, "checks ran")
    return ScenarioOutcome("S6", "Slow callback HOL blocking", metrics_a, report_a)


# ============================================================================
# Section 9 -- FSE / FAE field summary
# ============================================================================


def print_field_summary(outcomes: Sequence[ScenarioOutcome]) -> None:
    section(9, "FSE / FAE field summary - QoS and loop-health diagnosis across all scenarios")
    print("    ID   verdict   top finding            score  headline")
    for o in outcomes:
        top = o.report.findings[0]
        headline = top.evidence
        if len(headline) > 62:
            headline = headline[:59] + "..."
        print(f"    {o.sid:<4s} {o.report.verdict:<9s} {top.rule:<23s} {top.score:5.1f}  {headline}")
    print()
    print("    playbook (top finding -> first field check):")
    print("      QOS_INCOMPATIBLE -> `ros2 topic info -v`: align Reliability/Durability/Deadline/Liveliness (RxO)")
    print("      LATE_JOIN_STALE  -> make the state topic TRANSIENT_LOCAL so late joiners get /e_stop, /robot_config")
    print("      PACKET_LOSS      -> RELIABLE + KEEP_LAST(depth) on the stream, or check EMI / load")
    print("      DEADLINE_MISS    -> publisher rate + executor starvation (`ros2 topic hz`, callback timing)")
    print("      LIVELINESS_LOST  -> publisher heartbeat/watchdog; keep the latched E-Stop until manual reset")
    print("      HOL_BLOCKING     -> own callback group + MultiThreadedExecutor, or a separate node / process")
    print()
    print(f"    total verification checks  : {_CHECKS}")
    print()
    print("    ALL ASSERTIONS PASSED")


def main() -> None:
    print(EQ)
    print("ROS2-Compatible Control Node & Topic/QoS Simulator  --  2026-12-24 (Day 8)")
    print(EQ)
    section_qos_matrix()
    section_broker_basics()
    outcomes = [
        scenario_1_nominal(),
        scenario_2_qos_incompatibility(),
        scenario_3_late_join(),
        scenario_4_lossy_link(),
        scenario_5_deadline_liveliness(),
        scenario_6_hol_blocking(),
    ]
    print_field_summary(outcomes)
    print()
    print(EQ)
    print("End of report")
    print(EQ)


if __name__ == "__main__":
    main()
