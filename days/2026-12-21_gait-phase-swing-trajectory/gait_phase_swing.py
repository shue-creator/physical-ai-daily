#!/usr/bin/env python3
"""Bipedal gait phase state machine and swing-foot trajectory generator.

This module builds the layer that sits between a footstep plan and the leg
joints of a humanoid: a contact-driven **gait phase state machine** that
decides which foot is in stance and which is swinging, a **swing-foot
trajectory generator** that turns every swing into a smooth, zero-impact foot
path between consecutive footholds, and the closed-form **swing-leg inverse
kinematics** that turns that path into hip / knee / ankle joint references.

Contents
--------
1. Swing-foot trajectory primitives.  Normalised horizontal profiles
   (cycloid, cubic Hermite / smoothstep, quintic minimum-jerk) and vertical
   clearance bumps (cycloid bump, quartic bump, minimum-jerk up-down bump,
   smootherstep bump) with analytic first, second and third derivatives.  The
   default step uses the quintic minimum-jerk horizontal profile with the
   smootherstep vertical bump: both lift off and land with zero velocity and
   zero acceleration, so there is no acceleration step at ground contact.
2. Gait parameters and the steady walking schedule.  From ``step_length``
   ``L = 0.30 m``, ``step_period`` ``T_step = 0.50 s`` and ``double_support``
   ``T_ds = 0.10 s`` the module derives swing time ``T_sw = 0.40 s``, stance
   time ``T_st = 0.60 s``, duty factor ``0.60``, double-support fraction
   ``0.20``, cadence ``120 steps/min``, walking speed ``v = 0.60 m/s`` and the
   fore-aft foothold lead ``v T_st / 2 = 0.18 m`` that centres each stance
   foot under the pelvis (heel strike 0.18 m ahead, toe-off 0.18 m behind).
3. Contact debouncing.  A 5 ms on / 3 ms off debouncer that reports both the
   debounced state and the *onset time* of the physical transition, so a
   touchdown is timestamped when the foot actually arrived, not when the
   filter finished confirming it.
4. The gait phase state machine.  States ``DOUBLE_SUPPORT`` -> ``SINGLE_SUPPORT``
   (#left or #right swing) -> ``DOUBLE_SUPPORT`` with guards:

   * lift-off only if the stance foot is confirmed in contact;
   * touchdown only on a *debounced* swing-foot contact that follows a
     confirmed swing-foot lift-off (an in-air contact spike is rejected);
   * the swing foot must be seen off the ground before it can land;
   * a swing that has not landed after ``1.5 T_sw`` raises ``swing_timeout``;
   * loss of the stance-foot contact raises ``stance_contact_lost``.

   Every touchdown re-anchors the schedule (the next double-support window is
   timed from the touchdown onset), and the next foothold is planned from the
   actual lift-off time so the ``0.18 m`` lead is preserved after a timing
   disturbance.  The FSM outputs, at every 1 kHz tick, the commanded sole
   position of each foot.
5. Closed-form 2-link swing-leg IK.  Thigh 0.40 m, shin 0.40 m, ankle 0.08 m
   above the sole, hip at 0.82 m travelling at ``v``; the knee-forward branch
   with a foot-flat ankle.  On the nominal walk the whole swing is reproduced
   by forward kinematics to machine precision and the joint references are
   checked against hip / knee / ankle range, speed and acceleration envelopes.

Everything is standard-library Python (``math``, ``dataclasses``, ``enum``,
``typing``).  Run with::

    python3 gait_phase_swing.py

The ``__main__`` block prints a full verification report and raises
``AssertionError`` if any identity, bound, disturbance response or stability
check fails.  Exit status is 0 only when every check passes.

References
----------
* Westervelt, E. R., Grizzle, J. W., Chevallereau, C., Choi, J. H. & Morris,
  B., *Feedback Control of Dynamic Bipedal Robot Locomotion*, CRC Press, 2007
  -- hybrid phase-based walking control and the double-support / single-support
  phase decomposition.
* Kajita, S. et al., *Introduction to Humanoid Robotics*, Springer, 2014 --
  walking pattern generation, duty factor, ZMP and footstep timing.
* Raibert, M. H., *Legged Robots That Balance*, MIT Press, 1986 -- the
  hopper / biped running state machine (stance, thrust, flight, touchdown).
* Vukobratovic, M. & Borovac, B., "Zero-moment point -- thirty five years of
  its life", *International Journal of Humanoid Robotics*, 1(1), 2004.
* Flash, T. & Hogan, N., "The coordination of arm movements: an experimentally
  confirmed mathematical model", *Journal of Neuroscience*, 5(7), 1985 --
  minimum-jerk trajectories.
* Biagiotti, L. & Melchiorri, C., *Trajectory Planning for Automatic Machines
  and Robots*, Springer, 2008 -- cycloid, polynomial and spline profiles.
* Bluetooth Core Specification / any mechanical switch data sheet: contact
  bounce -- the reason a contact sensor needs debouncing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

TWO_PI = 2.0 * math.pi
EPS = 1e-9

LEFT = "L"
RIGHT = "R"


def _other(leg: str) -> str:
    """Return the opposite leg."""
    return RIGHT if leg == LEFT else LEFT


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


# =========================================================================== #
# 1. Normalised trajectory primitives
# =========================================================================== #
@dataclass(frozen=True)
class ProfileValue:
    """Value and derivatives of a normalised profile at normalised time tau."""

    pos: float   # s(tau)
    vel: float   # ds / dtau
    acc: float   # d2s / dtau2
    jerk: float  # d3s / dtau3


# --------------------------------------------------------------------------- #
# Horizontal profiles: s(0) = 0, s(1) = 1, s'(0) = s'(1) = 0
# --------------------------------------------------------------------------- #
def cycloid_h(tau: float) -> ProfileValue:
    """Cycloid (trochoid) step: s = tau - sin(2 pi tau) / (2 pi).

    Zero velocity *and* zero acceleration at both ends; peak speed 2.0 and
    peak acceleration 2*pi (in normalised units).
    """
    s = tau - math.sin(TWO_PI * tau) / TWO_PI
    v = 1.0 - math.cos(TWO_PI * tau)
    a = TWO_PI * math.sin(TWO_PI * tau)
    j = TWO_PI * TWO_PI * math.cos(TWO_PI * tau)
    return ProfileValue(s, v, a, j)


def cubic_h(tau: float) -> ProfileValue:
    """Cubic Hermite step (smoothstep): s = 3 tau^2 - 2 tau^3.

    Zero velocity at both ends, but the acceleration steps from +6 to -6 in
    normalised units, so the jerk is impulsive at lift-off and touchdown.
    """
    s = 3.0 * tau * tau - 2.0 * tau * tau * tau
    v = 6.0 * tau - 6.0 * tau * tau
    a = 6.0 - 12.0 * tau
    j = -12.0
    return ProfileValue(s, v, a, j)


def minjerk_h(tau: float) -> ProfileValue:
    """Quintic minimum-jerk step: s = 10 tau^3 - 15 tau^4 + 6 tau^5.

    Minimises the integral of squared jerk over [0, 1] subject to the boundary
    conditions s = 0, 1 and s' = s'' = 0; peak speed 1.875, peak acceleration
    10 / sqrt(3) = 5.7735.
    """
    t2 = tau * tau
    t3 = t2 * tau
    t4 = t3 * tau
    t5 = t4 * tau
    s = 10.0 * t3 - 15.0 * t4 + 6.0 * t5
    v = 30.0 * t2 - 60.0 * t3 + 30.0 * t4
    a = 60.0 * tau - 180.0 * t2 + 120.0 * t3
    j = 60.0 - 360.0 * tau + 360.0 * t2
    return ProfileValue(s, v, a, j)


# --------------------------------------------------------------------------- #
# Vertical clearance bumps: b(0) = b(1) = 0, b(0.5) = 1
# --------------------------------------------------------------------------- #
def cycloid_v(tau: float) -> ProfileValue:
    """Cycloid bump: b = (1 - cos(2 pi tau)) / 2.

    b'(0) = 0 but b''(0) = 2 pi^2 = 19.74: a vertical acceleration step at the
    instant of lift-off and touchdown.
    """
    s = 0.5 * (1.0 - math.cos(TWO_PI * tau))
    v = math.pi * math.sin(TWO_PI * tau)
    a = TWO_PI * math.pi * math.cos(TWO_PI * tau)
    j = -TWO_PI * TWO_PI * math.pi * math.sin(TWO_PI * tau)
    return ProfileValue(s, v, a, j)


def quartic_v(tau: float) -> ProfileValue:
    """Quartic bump: b = 16 tau^2 (1 - tau)^2."""
    omt = 1.0 - tau
    s = 16.0 * tau * tau * omt * omt
    v = 32.0 * tau * omt * (1.0 - 2.0 * tau)
    a = 32.0 * (1.0 - 6.0 * tau + 6.0 * tau * tau)
    j = -192.0 + 384.0 * tau
    return ProfileValue(s, v, a, j)


def minjerk_v(tau: float) -> ProfileValue:
    """Minimum-jerk up-down bump: a quintic rise over [0, 0.5] mirrored down.

    Zero velocity and zero acceleration at both contacts *and* at the apex, so
    the vertical acceleration is continuous through lift-off and touchdown.
    """
    if tau <= 0.5:
        u = 2.0 * tau
        sign = 1.0
    else:
        u = 2.0 * (1.0 - tau)
        sign = -1.0
    f = minjerk_h(u)
    s = f.pos
    v = sign * 2.0 * f.vel
    a = 4.0 * f.acc
    j = sign * 8.0 * f.jerk
    return ProfileValue(s, v, a, j)


def smootherstep_v(tau: float) -> ProfileValue:
    """C2/cubic bump: b = 64 tau^3 (1 - tau)^3.

    Zero velocity, acceleration and acceleration-slope at both contacts and at
    the apex; peak acceleration 24 h / T^2 at the apex.
    """
    t2 = tau * tau
    t3 = t2 * tau
    t4 = t3 * tau
    t5 = t4 * tau
    t6 = t5 * tau
    s = 64.0 * (t3 - 3.0 * t4 + 3.0 * t5 - t6)
    v = 64.0 * (3.0 * t2 - 12.0 * t3 + 15.0 * t4 - 6.0 * t5)
    a = 64.0 * (6.0 * tau - 36.0 * t2 + 60.0 * t3 - 30.0 * t4)
    j = 64.0 * (6.0 - 72.0 * tau + 180.0 * t2 - 120.0 * t3)
    return ProfileValue(s, v, a, j)


HORIZONTAL_PROFILES = {
    "cycloid": cycloid_h,
    "cubic": cubic_h,
    "minjerk": minjerk_h,
}
VERTICAL_PROFILES = {
    "cycloid": cycloid_v,
    "quartic": quartic_v,
    "minjerk": minjerk_v,
    "smootherstep": smootherstep_v,
}


def simpson_integral(fn, a: float, b: float, n: int = 2000) -> float:
    """Composite Simpson rule with an even number of panels."""
    if n % 2:
        n += 1
    h = (b - a) / n
    total = fn(a) + fn(b)
    for i in range(1, n):
        total += (4.0 if i % 2 else 2.0) * fn(a + i * h)
    return total * h / 3.0


# =========================================================================== #
# 2. Gait parameters and swing-foot trajectory
# =========================================================================== #
@dataclass(frozen=True)
class GaitParams:
    """All timing, geometry and actuator parameters of the planar biped walk."""

    step_length: float = 0.30        # L     distance between successive footholds  [m]
    step_period: float = 0.50        # T_step time between successive lift-offs       [s]
    double_support: float = 0.10     # T_ds   double-support window before a swing    [s]
    swing_clearance: float = 0.06    # h      apex height of the swing foot           [m]
    stance_width: float = 0.18       # W      lateral distance between the two feet   [m]
    hip_height: float = 0.82         # pelvis (hip joint) height above the ground     [m]
    ankle_height: float = 0.08       # ankle joint height above the sole              [m]
    thigh_length: float = 0.40       # l1     hip -> knee                             [m]
    shin_length: float = 0.40        # l2     knee -> ankle                           [m]
    dt: float = 1e-3                 # control / FSM tick                             [s]
    max_extension: float = 0.5       # swing timeout = T_sw + max_extension * T_sw    [s]

    def __post_init__(self) -> None:
        if not (0.0 < self.double_support < 0.5 * self.step_period):
            raise ValueError("double support must be shorter than half a step period")
        if self.step_length <= 0.0 or self.swing_clearance <= 0.0:
            raise ValueError("step length and clearance must be positive")
        if self.hip_height <= self.ankle_height:
            raise ValueError("hip must be above the ankle")
        if self.thigh_length != self.shin_length:
            # the IK below is written for l1 = l2; keep the model explicit
            raise ValueError("this model uses equal thigh and shin lengths")

    # -- derived timing ---------------------------------------------------- #
    @property
    def swing_duration(self) -> float:
        """T_sw: time one foot spends in the air during its swing."""
        return self.step_period - self.double_support

    @property
    def stance_duration(self) -> float:
        """T_st: time one foot spends on the ground (swing of the other + 2 DS)."""
        return self.swing_duration + 2.0 * self.double_support

    @property
    def swing_timeout(self) -> float:
        """Time after lift-off at which a missing touchdown becomes a fault."""
        return self.swing_duration * (1.0 + self.max_extension)

    @property
    def hip_speed(self) -> float:
        """v = L / T_step: steady pelvis and walking speed [m/s]."""
        return self.step_length / self.step_period

    @property
    def lead(self) -> float:
        """v T_st / 2: fore-aft foothold lead at touchdown and trail at lift-off."""
        return self.hip_speed * self.stance_duration / 2.0

    @property
    def cadence_spm(self) -> float:
        """Steps per minute (one step per step period)."""
        return 60.0 / self.step_period

    @property
    def duty_factor(self) -> float:
        """Fraction of the full gait cycle one foot spends in stance."""
        return self.stance_duration / (2.0 * self.step_period)

    @property
    def double_support_fraction(self) -> float:
        """Fraction of the gait cycle with both feet on the ground."""
        return 2.0 * self.double_support / (2.0 * self.step_period)

    @property
    def initial_left_x(self) -> float:
        """Left foothold at t = 0 (the left foot has just landed)."""
        return self.lead

    @property
    def initial_right_x(self) -> float:
        """Right foothold at t = 0 (it landed one step period earlier)."""
        return self.lead - self.step_length

    @property
    def leg_y(self) -> Dict[str, float]:
        """Lateral position of each foot (+y is left)."""
        return {LEFT: 0.5 * self.stance_width, RIGHT: -0.5 * self.stance_width}


@dataclass(frozen=True)
class FootState:
    """Position, velocity and acceleration of the swing sole at a tau value."""

    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    ax: float
    ay: float
    az: float

    def pos(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def vel(self) -> Tuple[float, float, float]:
        return (self.vx, self.vy, self.vz)

    def acc(self) -> Tuple[float, float, float]:
        return (self.ax, self.ay, self.az)


class SwingTrajectory:
    """Swing-foot path from ``start_x`` to ``end_x`` in ``duration`` seconds.

    The horizontal motion follows a normalised profile ``s(tau)`` with
    ``tau = t / duration`` (0 at lift-off, 1 at touchdown); the vertical
    motion follows a clearance bump ``b(tau)`` scaled to ``clearance``.  The
    lateral coordinate is constant.  Derivatives are analytic.
    """

    def __init__(
        self,
        start_x: float,
        end_x: float,
        y: float,
        clearance: float,
        duration: float,
        horizontal: str = "minjerk",
        vertical: str = "smootherstep",
    ) -> None:
        if horizontal not in HORIZONTAL_PROFILES:
            raise ValueError(f"unknown horizontal profile {horizontal!r}")
        if vertical not in VERTICAL_PROFILES:
            raise ValueError(f"unknown vertical profile {vertical!r}")
        self.start_x = start_x
        self.end_x = end_x
        self.dx = end_x - start_x
        self.y = y
        self.clearance = clearance
        self.duration = duration
        self.horizontal = horizontal
        self.vertical = vertical
        self._hfn = HORIZONTAL_PROFILES[horizontal]
        self._vfn = VERTICAL_PROFILES[vertical]

    def evaluate(self, tau: float) -> FootState:
        """Evaluate the trajectory at normalised time ``tau`` (clamped to [0, 1])."""
        tau = _clamp(tau, 0.0, 1.0)
        hs = self._hfn(tau)
        vs = self._vfn(tau)
        T = self.duration
        x = self.start_x + self.dx * hs.pos
        z = self.clearance * vs.pos
        vx = self.dx * hs.vel / T
        vz = self.clearance * vs.vel / T
        ax = self.dx * hs.acc / (T * T)
        az = self.clearance * vs.acc / (T * T)
        return FootState(x, self.y, z, vx, 0.0, vz, ax, 0.0, az)

    def x_at(self, tau: float) -> float:
        """Horizontal position at ``tau``."""
        return self.start_x + self.dx * self._hfn(_clamp(tau, 0.0, 1.0)).pos

    def position(self, tau: float) -> Tuple[float, float, float]:
        """Sole position at ``tau``."""
        tau = _clamp(tau, 0.0, 1.0)
        return (
            self.start_x + self.dx * self._hfn(tau).pos,
            self.y,
            self.clearance * self._vfn(tau).pos,
        )

    def peak_metrics(self) -> Dict[str, float]:
        """Peak speed / acceleration components and touchdown velocity."""
        # dense sampling at 1/4000 of the swing is plenty for reporting peaks
        n = 4000
        peak_speed = 0.0
        peak_acc = 0.0
        peak_vz = 0.0
        peak_az = 0.0
        peak_ax = 0.0
        for i in range(n + 1):
            st = self.evaluate(i / n)
            speed = math.hypot(st.vx, st.vz)
            acc = math.hypot(st.ax, st.az)
            peak_speed = max(peak_speed, speed)
            peak_acc = max(peak_acc, acc)
            peak_vz = max(peak_vz, abs(st.vz))
            peak_az = max(peak_az, abs(st.az))
            peak_ax = max(peak_ax, abs(st.ax))
        end = self.evaluate(1.0)
        return {
            "peak_speed": peak_speed,
            "peak_acc": peak_acc,
            "peak_vx": max(abs(self.evaluate(i / n).vx) for i in range(n + 1)),
            "peak_vz": peak_vz,
            "peak_ax": peak_ax,
            "peak_az": peak_az,
            "etd_speed": math.hypot(end.vx, end.vz),
            "etd_acc": math.hypot(end.ax, end.az),
        }


# =========================================================================== #
# 3. Footstep schedule (steady walking, optionally with timing offsets)
# =========================================================================== #
@dataclass
class StepPlan:
    """One planned swing: which leg lifts when, and where it should land."""

    index: int
    swing_leg: str
    liftoff: float       # planned lift-off time [s]
    landing: float       # planned (or perturbed) touchdown time [s]
    target_x: float      # planned foothold (re-anchored to the lift-off time) [m]
    start_x: float       # planned foothold the swinging foot leaves [m]
    y: float             # lateral foot position [m]


def build_schedule(
    params: GaitParams,
    n_steps: int,
    landing_offsets: Optional[Dict[int, float]] = None,
) -> List[StepPlan]:
    """Build the steady-state step schedule.

    ``landing_offsets[k] = delta`` shifts the touchdown of step ``k`` by
    ``delta`` seconds (+ late, - early); the FSM re-anchors every later event
    to the actual touchdown, so the same cumulative shift is applied to all
    subsequent steps.  Every foothold is placed at ``v (t_lift + T_sw) + lead``
    so the 0.18 m fore-aft lead is preserved after a disturbance.
    """
    offsets = landing_offsets or {}
    plans: List[StepPlan] = []
    shift = 0.0
    foot_x = {LEFT: params.initial_left_x, RIGHT: params.initial_right_x}
    for k in range(n_steps):
        swing = RIGHT if k % 2 == 0 else LEFT
        liftoff = params.double_support + k * params.step_period + shift
        delta = offsets.get(k, 0.0)
        landing = liftoff + params.swing_duration + delta
        target_x = params.hip_speed * (liftoff + params.swing_duration) + params.lead
        plans.append(
            StepPlan(
                index=k,
                swing_leg=swing,
                liftoff=liftoff,
                landing=landing,
                target_x=target_x,
                start_x=foot_x[swing],
                y=params.leg_y[swing],
            )
        )
        foot_x[swing] = target_x
        shift += delta
    return plans


# =========================================================================== #
# 4. Contact sensor model and debouncing
# =========================================================================== #
class DebouncedContact:
    """Debounce a raw foot-contact signal and timestamp the physical event.

    ``raw`` is sampled once per tick (1 kHz).  The output state changes only
    after ``on_ms`` consecutive on-samples (or ``off_ms`` consecutive
    off-samples), which rejects short spikes and contact bounce.  When the
    output flips, the reported onset time is the time of the *first* sample of
    the qualifying run, so the FSM timestamps the touchdown at the moment the
    foot arrived and not when the filter finished confirming it.
    """

    def __init__(self, name: str, on_ms: int = 5, off_ms: int = 3) -> None:
        if on_ms < 1 or off_ms < 1:
            raise ValueError("debounce lengths must be at least one sample")
        self.name = name
        self.on_ms = on_ms
        self.off_ms = off_ms
        self.state = False
        self._count = 0
        self._run_start: Optional[float] = None
        self.last_on_time: Optional[float] = None
        self.last_off_time: Optional[float] = None
        self.on_events = 0
        self.off_events = 0
        self.raw_flips = 0
        self._raw_state = False

    def update(self, t: float, raw: bool) -> Tuple[bool, Optional[float]]:
        """Feed one sample; return ``(changed, onset_time)``."""
        if raw != self._raw_state:
            self.raw_flips += 1
            self._raw_state = raw
        if raw == self.state:
            self._count = 0
            self._run_start = None
            return False, None
        if self._count == 0:
            self._run_start = t
        self._count += 1
        need = self.on_ms if raw else self.off_ms
        if self._count >= need:
            self.state = raw
            onset = self._run_start
            self._count = 0
            self._run_start = None
            if raw:
                self.last_on_time = onset
                self.on_events += 1
            else:
                self.last_off_time = onset
                self.off_events += 1
            return True, onset
        return False, None


class ContactSim:
    """Simulated foot-contact truth used as the FSM's only exteroceptive input.

    Contacts follow the step schedule (a foot is off the ground during its own
    swing intervals).  ``extra_on`` pulses add spurious contact (a toe clip or
    an electrical spike); ``suppress`` intervals remove contact (a missed
    touchdown or a stance-foot slip).
    """

    def __init__(
        self,
        schedule: Sequence[StepPlan],
        extra_on: Optional[Sequence[Tuple[str, float, float]]] = None,
        suppress: Optional[Sequence[Tuple[str, float, float]]] = None,
    ) -> None:
        self.swing_intervals: Dict[str, List[Tuple[float, float]]] = {LEFT: [], RIGHT: []}
        for plan in schedule:
            self.swing_intervals[plan.swing_leg].append((plan.liftoff, plan.landing))
        self.extra_on = list(extra_on or [])
        self.suppress = list(suppress or [])

    def in_contact(self, leg: str, t: float) -> bool:
        """Raw contact of ``leg`` at time ``t``."""
        on = True
        for lo, ld in self.swing_intervals[leg]:
            if lo - EPS <= t < ld - EPS:
                on = False
                break
        for l, t0, t1 in self.suppress:
            if l == leg and t0 - EPS <= t < t1 - EPS:
                on = False
        for l, t0, t1 in self.extra_on:
            if l == leg and t0 - EPS <= t < t1 - EPS:
                on = True
        return on


# =========================================================================== #
# 5. Gait phase state machine
# =========================================================================== #
class Phase(Enum):
    """FSM states of the gait scheduler."""

    DOUBLE_SUPPORT = "DS"
    SINGLE_SUPPORT = "SS"
    FAULT = "FAULT"


@dataclass
class Transition:
    """One FSM transition, timestamped at the tick it was decided."""

    tick: int
    time: float
    kind: str                      # 'liftoff', 'touchdown', 'fault'
    state: str                     # state after the transition
    swing_leg: Optional[str]
    step_index: Optional[int]
    onset: Optional[float]         # physical event time (debounce onset)
    tau: Optional[float] = None    # normalised swing phase at the event
    reason: str = ""


@dataclass
class StepRecord:
    """What happened during one swing: planned vs. actual."""

    index: int
    swing_leg: str
    liftoff: float
    start_x: float
    target_x: float
    touchdown_onset: Optional[float] = None
    touchdown_tick_time: Optional[float] = None
    tau_touchdown: Optional[float] = None
    landing_x: Optional[float] = None
    landing_error: Optional[float] = None
    late: bool = False
    early: bool = False

    @property
    def swing_duration(self) -> Optional[float]:
        if self.touchdown_onset is None:
            return None
        return self.touchdown_onset - self.liftoff


class GaitPhaseFSM:
    """Contact-driven finite-state gait scheduler.

    States: ``DOUBLE_SUPPORT`` (both feet planted, next lift-off scheduled at
    ``ds_onset + T_ds``), ``SINGLE_SUPPORT`` (one swing leg, one stance leg)
    and ``FAULT`` (safe stop after an unrecoverable contact anomaly).  The FSM
    is ticked at ``params.dt``; the only inputs are the two raw contact bits.

    Guards
    ------
    * ``DS -> SS`` : the stance foot (not the one about to lift) must be
      confirmed in contact; the lift-off time is ``ds_onset + T_ds``.
    * ``SS -> DS`` : the swing foot must have been seen *off* the ground and
      then report a debounced contact.  The touchdown is timestamped at the
      debounce onset time, its swing phase ``tau = (onset - liftoff) / T_sw``
      (clamped) and the next foothold is planned from the actual lift-off.
    * ``SS -> FAULT`` : stance-foot contact lost (debounced off), or no
      touchdown by ``T_sw + max_extension * T_sw`` (``swing_timeout``).
    """

    def __init__(self, params: GaitParams, on_ms: int = 5, off_ms: int = 3) -> None:
        self.p = params
        self.sensors: Dict[str, DebouncedContact] = {
            LEFT: DebouncedContact(LEFT, on_ms, off_ms),
            RIGHT: DebouncedContact(RIGHT, on_ms, off_ms),
        }
        self.phase = Phase.DOUBLE_SUPPORT
        self.next_swing = RIGHT
        self.step_index = 0
        self.ds_onset = 0.0
        self.ss_onset: Optional[float] = None
        self.swing_leg: Optional[str] = None
        self.swing_traj: Optional[SwingTrajectory] = None
        self.swing_start_x: Optional[float] = None
        self.swing_target_x: Optional[float] = None
        self.swing_off_seen = False
        self.leg_x: Dict[str, float] = {
            LEFT: params.initial_left_x,
            RIGHT: params.initial_right_x,
        }
        self.leg_y: Dict[str, float] = params.leg_y
        self.fault_reason: Optional[str] = None
        self.fault_time: Optional[float] = None
        self.fault_tick: Optional[int] = None
        self.fault_tau: Optional[float] = None
        self.transitions: List[Transition] = []
        self.steps: List[StepRecord] = []
        self._current: Optional[StepRecord] = None

    # -- helpers ------------------------------------------------------------ #
    def swing_tau(self, t: float) -> Optional[float]:
        """Normalised swing phase in single support, else ``None``."""
        if self.phase is Phase.SINGLE_SUPPORT and self.ss_onset is not None:
            return _clamp((t - self.ss_onset) / self.p.swing_duration, 0.0, 1.0)
        return None

    def _record(self, tick: int, t: float, kind: str, state: str,
                onset: Optional[float], tau: Optional[float] = None,
                reason: str = "") -> None:
        self.transitions.append(
            Transition(tick, t, kind, state, self.swing_leg, self.step_index,
                       onset, tau, reason)
        )

    def _fault(self, tick: int, t: float, reason: str) -> None:
        was_single = self.phase is Phase.SINGLE_SUPPORT
        self.phase = Phase.FAULT
        self.fault_reason = reason
        self.fault_time = t
        self.fault_tick = tick
        self.fault_tau = None
        if was_single and self.ss_onset is not None:
            self.fault_tau = _clamp((t - self.ss_onset) / self.p.swing_duration, 0.0, 1.0)
        # the swing leg freezes where it was when the fault was raised
        if (self.swing_leg is not None and self.swing_traj is not None
                and self.fault_tau is not None):
            self.leg_x[self.swing_leg] = self.swing_traj.x_at(self.fault_tau)
        self._record(tick, t, "fault", Phase.FAULT.value, None, self.fault_tau, reason)


    # -- main tick ---------------------------------------------------------- #
    def step(self, tick: int, t: float, raw_left: bool, raw_right: bool) -> None:
        """Advance the FSM by one tick with the raw contact bits."""
        p = self.p
        changed: Dict[str, bool] = {}
        for leg, raw in ((LEFT, raw_left), (RIGHT, raw_right)):
            ch, _ = self.sensors[leg].update(t, raw)
            changed[leg] = ch
        if self.phase is Phase.FAULT:
            return

        if self.phase is Phase.DOUBLE_SUPPORT:
            if t >= self.ds_onset + p.double_support - EPS:
                swing = self.next_swing
                stance = _other(swing)
                if not self.sensors[stance].state:
                    self._fault(tick, t, "no_stance_support_at_liftoff")
                    return
                self.phase = Phase.SINGLE_SUPPORT
                self.swing_leg = swing
                self.ss_onset = self.ds_onset + p.double_support
                self.swing_start_x = self.leg_x[swing]
                self.swing_target_x = (
                    p.hip_speed * (self.ss_onset + p.swing_duration) + p.lead
                )
                self.swing_traj = SwingTrajectory(
                    self.swing_start_x,
                    self.swing_target_x,
                    self.leg_y[swing],
                    p.swing_clearance,
                    p.swing_duration,
                )
                self.swing_off_seen = False
                self._current = StepRecord(
                    index=self.step_index,
                    swing_leg=swing,
                    liftoff=self.ss_onset,
                    start_x=self.swing_start_x,
                    target_x=self.swing_target_x,
                )
                self._record(tick, t, "liftoff", Phase.SINGLE_SUPPORT.value,
                             self.ss_onset, 0.0,
                             f"{swing} leg lifts, {stance} leg stance")
            return

        # ---- SINGLE SUPPORT ---------------------------------------------- #
        swing = self.swing_leg
        assert swing is not None and self.ss_onset is not None and self.swing_traj is not None
        stance = _other(swing)
        elapsed = t - self.ss_onset

        if not self.sensors[swing].state:
            self.swing_off_seen = True

        # 1) stance-foot contact must never be lost while the other foot is in the air
        if not self.sensors[stance].state:
            self._fault(tick, t, "stance_contact_lost")
            return

        # 2) touchdown: debounced swing contact after the swing foot was seen off
        if self.swing_off_seen and self.sensors[swing].state and changed[swing]:
            onset = self.sensors[swing].last_on_time
            assert onset is not None
            tau_c = _clamp((onset - self.ss_onset) / p.swing_duration, 0.0, 1.0)
            landing_x = self.swing_traj.x_at(tau_c)
            rec = self._current
            assert rec is not None
            rec.touchdown_onset = onset
            rec.touchdown_tick_time = t
            rec.tau_touchdown = tau_c
            rec.landing_x = landing_x
            rec.landing_error = landing_x - rec.target_x
            rec.late = (onset - self.ss_onset) > p.swing_duration + EPS
            rec.early = (onset - self.ss_onset) < p.swing_duration - EPS
            self.steps.append(rec)
            self.leg_x[swing] = landing_x
            self.phase = Phase.DOUBLE_SUPPORT
            self.ds_onset = onset
            self.next_swing = stance
            self._record(tick, t, "touchdown", Phase.DOUBLE_SUPPORT.value,
                         onset, tau_c, f"{swing} leg lands")
            self.step_index += 1
            return

        # 3) swing timeout: the foot never reported contact
        if elapsed >= p.swing_timeout - EPS:
            self._fault(tick, t, "swing_timeout")
            return

    # -- outputs ------------------------------------------------------------ #
    def foot_command(self, leg: str, t: float) -> Tuple[float, float, float]:
        """Commanded sole position of ``leg`` at time ``t`` (world frame)."""
        if self.phase is Phase.SINGLE_SUPPORT and leg == self.swing_leg:
            tau = self.swing_tau(t)
            assert tau is not None and self.swing_traj is not None
            return self.swing_traj.position(tau)
        if (self.phase is Phase.FAULT and leg == self.swing_leg
                and self.swing_traj is not None and self.fault_tau is not None):
            return self.swing_traj.position(self.fault_tau)
        return (self.leg_x[leg], self.leg_y[leg], 0.0)



# =========================================================================== #
# 6. Closed-form 2-link swing-leg kinematics
# =========================================================================== #
@dataclass(frozen=True)
class LegJoints:
    """Planar leg joint angles [rad]."""

    hip: float    # thigh angle from straight down, positive = forward (+x)
    knee: float   # knee flexion >= 0 (knee bends backwards)
    ankle: float  # foot pitch relative to the shin; foot flat = -(hip - knee)

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.hip, self.knee, self.ankle)


def leg_fk(params: GaitParams, q: LegJoints) -> Tuple[float, float]:
    """Ankle position relative to the hip for joint angles ``q``."""
    shin_abs = q.hip - q.knee
    x = params.thigh_length * math.sin(q.hip) + params.shin_length * math.sin(shin_abs)
    z = -params.thigh_length * math.cos(q.hip) - params.shin_length * math.cos(shin_abs)
    return x, z


def leg_ik(params: GaitParams, dx: float, dz: float, foot_pitch: float = 0.0) -> LegJoints:
    """Closed-form knee-forward inverse kinematics for the ankle at ``(dx, dz)``.

    ``(dx, dz)`` is the ankle position relative to the hip (``dz < 0`` below the
    hip).  ``foot_pitch`` is the absolute foot pitch (0 = sole flat on the
    ground).  Raises ``ValueError`` when the target is outside reach.
    """
    l1, l2 = params.thigh_length, params.shin_length
    d = math.hypot(dx, dz)
    if d > l1 + l2 - 1e-6 or d < abs(l1 - l2) + 1e-6:
        raise ValueError(f"ankle target out of reach: d = {d:.4f} m")
    cos_knee = (d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    knee = math.acos(_clamp(cos_knee, -1.0, 1.0))
    phi = math.atan2(dx, -dz)
    delta = math.atan2(l2 * math.sin(knee), l1 + l2 * math.cos(knee))
    hip = phi + delta
    ankle = foot_pitch - (hip - knee)
    return LegJoints(hip, knee, ankle)


# =========================================================================== #
# 7. Simulation loop
# =========================================================================== #
@dataclass
class TickSample:
    """One 1 kHz sample of the simulation for post-analysis."""

    tick: int
    time: float
    phase: str
    swing_leg: Optional[str]
    tau: Optional[float]
    cmd_left: Tuple[float, float, float]
    cmd_right: Tuple[float, float, float]
    raw_left: bool
    raw_right: bool
    contact_left: bool
    contact_right: bool
    state_swing: Optional[str]      # the leg commanded to swing (SS only)


@dataclass
class SimResult:
    """Everything recorded during one simulation run."""

    params: GaitParams
    fsm: GaitPhaseFSM
    samples: List[TickSample]
    schedule: List[StepPlan]
    duration: float

    # -- derived views ------------------------------------------------------ #
    def transitions_of(self, kind: str) -> List[Transition]:
        return [tr for tr in self.fsm.transitions if tr.kind == kind]

    @property
    def touchdowns(self) -> List[StepRecord]:
        return self.fsm.steps

    def state_ticks(self) -> Dict[str, int]:
        counts = {Phase.DOUBLE_SUPPORT.value: 0, Phase.SINGLE_SUPPORT.value: 0,
                  Phase.FAULT.value: 0}
        for s in self.samples:
            counts[s.phase] += 1
        return counts


def run_simulation(
    params: GaitParams,
    schedule: Sequence[StepPlan],
    duration: float,
    extra_on: Optional[Sequence[Tuple[str, float, float]]] = None,
    suppress: Optional[Sequence[Tuple[str, float, float]]] = None,
    on_ms: int = 5,
    off_ms: int = 3,
    keep_samples: bool = True,
) -> SimResult:
    """Run the FSM against the simulated contact truth at 1 kHz."""
    world = ContactSim(schedule, extra_on, suppress)
    fsm = GaitPhaseFSM(params, on_ms=on_ms, off_ms=off_ms)
    n_ticks = int(round(duration / params.dt))
    samples: List[TickSample] = []
    for n in range(n_ticks + 1):
        t = round(n * params.dt, 9)
        raw_l = world.in_contact(LEFT, t)
        raw_r = world.in_contact(RIGHT, t)
        fsm.step(n, t, raw_l, raw_r)
        if keep_samples:
            samples.append(
                TickSample(
                    tick=n,
                    time=t,
                    phase=fsm.phase.value,
                    swing_leg=fsm.swing_leg if fsm.phase is not Phase.DOUBLE_SUPPORT else None,
                    tau=fsm.swing_tau(t),
                    cmd_left=fsm.foot_command(LEFT, t),
                    cmd_right=fsm.foot_command(RIGHT, t),
                    raw_left=raw_l,
                    raw_right=raw_r,
                    contact_left=fsm.sensors[LEFT].state,
                    contact_right=fsm.sensors[RIGHT].state,
                    state_swing=fsm.swing_leg if fsm.phase is Phase.SINGLE_SUPPORT else None,
                )
            )
    return SimResult(params, fsm, samples, list(schedule), duration)


# =========================================================================== #
# 8. Reporting
# =========================================================================== #
def _banner() -> None:
    print("=" * 78)
    print("Bipedal gait phase state machine and swing-foot trajectory generator")
    print("FSM (DS / SS, debounced contact), minimum-jerk swing path, swing-leg IK")
    print("=" * 78)


def _header(text: str) -> None:
    print()
    print("=" * 78)
    print(text)
    print("=" * 78)


def _deg(x: float) -> float:
    return math.degrees(x)


def _commanded_leg(sample: TickSample, leg: str) -> Tuple[float, float, float]:
    return sample.cmd_left if leg == LEFT else sample.cmd_right


def _step_table(records: Sequence[StepRecord], indices: Sequence[int]) -> None:
    print("    idx leg  lift-off  touchdown   tau     start_x   target_x   landing_x   err[mm]")
    for i in indices:
        r = records[i]
        print(
            f"    {r.index:3d}  {r.swing_leg}   {r.liftoff:8.3f}  "
            f"{(r.touchdown_onset if r.touchdown_onset is not None else float('nan')):8.3f}  "
            f"{(r.tau_touchdown if r.tau_touchdown is not None else float('nan')):6.4f}  "
            f"{r.start_x:8.4f}  {r.target_x:9.4f}  "
            f"{(r.landing_x if r.landing_x is not None else float('nan')):9.4f}  "
            f"{1000.0 * (r.landing_error or 0.0):8.4f}"
        )


def main() -> int:
    _banner()

    # ====================================================================== #
    _header("[1] Gait parameters and derived schedule")
    p = GaitParams()
    print(f"    step length L          : {p.step_length:.3f} m   (distance between successive footholds)")
    print(f"    step period T_step     : {p.step_period:.3f} s   (time between successive lift-offs)")
    print(f"    double support T_ds    : {p.double_support:.3f} s   (both feet down before each swing)")
    print(f"    swing clearance h      : {p.swing_clearance:.3f} m   (apex of the swing sole)")
    print(f"    stance width W         : {p.stance_width:.3f} m   (lateral separation, feet at +/- {p.stance_width / 2:.3f} m)")
    print(f"    hip height / ankle     : {p.hip_height:.3f} m / {p.ankle_height:.3f} m")
    print(f"    thigh / shin           : {p.thigh_length:.3f} m / {p.shin_length:.3f} m")
    print(f"    FSM tick               : {p.dt * 1000:.1f} ms")
    print(f"    swing duration T_sw    : {p.swing_duration:.3f} s  (= T_step - T_ds)")
    print(f"    stance duration T_st   : {p.stance_duration:.3f} s  (= T_sw + 2 T_ds = T_step + T_ds)")
    print(f"    swing timeout          : {p.swing_timeout:.3f} s  (= 1.5 T_sw)")
    print(f"    duty factor            : {p.duty_factor:.3f}       (one foot in stance / full 2-step cycle)")
    print(f"    double-support share   : {p.double_support_fraction:.3f}       (2 T_ds / cycle)")
    print(f"    single-support share   : {1.0 - p.double_support_fraction:.3f}       (2 T_sw / cycle)")
    print(f"    cadence                : {p.cadence_spm:.1f} steps/min")
    print(f"    walking speed v        : {p.hip_speed:.3f} m/s")
    print(f"    fore-aft foot lead     : {p.lead:.3f} m   (= v T_st / 2, ahead at touchdown, behind at lift-off)")
    print(f"    initial footholds      : left x = {p.initial_left_x:+.3f} m (just landed), right x = {p.initial_right_x:+.3f} m")
    reach_x = p.lead
    reach_z = p.hip_height - p.ankle_height
    reach_d = math.hypot(reach_x, reach_z)
    leg_len = p.thigh_length + p.shin_length
    knee_td = leg_ik(p, reach_x, -reach_z, 0.0).knee
    knee_mid = leg_ik(p, 0.0, -(p.hip_height - p.ankle_height - p.swing_clearance), 0.0).knee
    print(f"    reach at touchdown     : hip-ankle {reach_d:.4f} m vs leg length {leg_len:.3f} m "
          f"(margin {leg_len - reach_d:.4f} m, knee flexion {_deg(knee_td):.1f} deg)")
    print(f"    reach at mid-swing     : hip-ankle {p.hip_height - p.ankle_height - p.swing_clearance:.4f} m "
          f"(knee flexion {_deg(knee_mid):.1f} deg)")
    assert abs(p.swing_duration - (p.step_period - p.double_support)) < 1e-15
    assert abs(p.stance_duration - (p.swing_duration + 2.0 * p.double_support)) < 1e-15
    assert abs(p.stance_duration - (p.step_period + p.double_support)) < 1e-15
    assert abs(p.double_support_fraction + 2.0 * p.swing_duration / (2.0 * p.step_period) - 1.0) < 1e-15
    assert abs(p.duty_factor - p.stance_duration / (2.0 * p.step_period)) < 1e-15
    assert abs(p.duty_factor - 0.6) < 1e-12 and abs(p.double_support_fraction - 0.2) < 1e-12
    assert abs(p.cadence_spm - 120.0) < 1e-12 and abs(p.hip_speed - 0.6) < 1e-12
    assert abs(p.lead - p.hip_speed * p.stance_duration / 2.0) < 1e-15
    assert abs(p.lead - 0.18) < 1e-12
    assert abs((p.initial_left_x - p.initial_right_x) - p.step_length) < 1e-12
    assert reach_d < leg_len - 0.02, "the leg must have reach margin at touchdown"

    # ====================================================================== #
    _header("[2] Normalised trajectory primitives")
    print("    Horizontal step profiles s(tau), s(0)=0, s(1)=1, s'(0)=s'(1)=0 (normalised units):")
    print("    profile     s(1)    s''(0)    s''(1)    peak s'   peak |s''|   int (s''')^2 dt")
    h_expect = {
        "cycloid": (2.0, TWO_PI, 0.0, 8.0 * math.pi ** 4),
        "cubic": (1.5, 6.0, -6.0, float("nan")),
        "minjerk": (1.875, 10.0 / math.sqrt(3.0), 0.0, 720.0),
    }
    n_grid = 4000
    for name, fn in HORIZONTAL_PROFILES.items():
        vals = [fn(i / n_grid) for i in range(n_grid + 1)]
        peak_v = max(abs(v.vel) for v in vals)
        peak_a = max(abs(v.acc) for v in vals)
        j2 = simpson_integral(lambda t, f=fn: f(t).jerk ** 2, 0.0, 1.0, 4000)
        jtxt = f"{j2:12.2f}" if name != "cubic" else "      ~inf*"
        print(f"    {name:<9s}  {fn(1.0).pos:6.3f}  {fn(0.0).acc:+7.3f}   {fn(1.0).acc:+7.3f}   "
              f"{peak_v:7.4f}   {peak_a:9.4f}   {jtxt}")
        ev, ea, a0, j2e = h_expect[name]
        assert abs(fn(0.0).pos) < 1e-15 and abs(fn(1.0).pos - 1.0) < 1e-12
        assert abs(fn(0.0).vel) < 1e-14 and abs(fn(1.0).vel) < 1e-12
        assert abs(peak_v - ev) < 1e-4, f"{name} peak speed"
        assert abs(peak_a - ea) < 1e-4, f"{name} peak acceleration"
        if name == "cubic":
            assert abs(fn(0.0).acc - 6.0) < 1e-12 and abs(fn(1.0).acc + 6.0) < 1e-12
            assert abs(j2 - 144.0) < 1e-9  # smooth interior only; jerk is impulsive at both ends
        else:
            assert abs(fn(0.0).acc) < 1e-12 and abs(fn(1.0).acc) < 1e-12
            assert abs(j2 - j2e) / j2e < 1e-8
        # symmetry s(1 - tau) = 1 - s(tau)
        sym = max(abs(fn(1.0 - i / 97) .pos - (1.0 - fn(i / 97).pos)) for i in range(98))
        assert sym < 1e-12
        # analytic derivatives vs central differences at two interior points
        for tau in (0.31, 0.77):
            h = 1e-5
            f0 = fn(tau)
            fd_v = (fn(tau + h).pos - fn(tau - h).pos) / (2.0 * h)
            fd_a = (fn(tau + h).vel - fn(tau - h).vel) / (2.0 * h)
            fd_j = (fn(tau + h).acc - fn(tau - h).acc) / (2.0 * h)
            assert abs(fd_v - f0.vel) < 1e-8
            assert abs(fd_a - f0.acc) < 1e-6
            assert abs(fd_j - f0.jerk) < 1e-4
    print("    * cubic Hermite: acceleration steps from +6 to -6 (jerk impulse +/-12) at the ends;")
    print("      144 is the interior integral excluding those impulses. Quintic minimum-jerk minimises it (720).")

    print()
    print("    Vertical clearance bumps b(tau), b(0)=b(1)=0, b(0.5)=1 (normalised units):")
    print("    profile       b(0.5)   b'(0)    b''(0)   b''(0.5)   peak b'   peak |b''|   int (b''')^2 dt")
    v_expect = {
        "cycloid": (math.pi, 2.0 * math.pi ** 2, -2.0 * math.pi ** 2, 8.0 * math.pi ** 6),
        "quartic": (3.07920144, 32.0, -16.0, 12288.0),
        "minjerk": (3.75, 0.0, 0.0, 46080.0),
        "smootherstep": (3.43459943, 0.0, -24.0, (64.0 * 6.0) ** 2 / 7.0),
    }
    for name, fn in VERTICAL_PROFILES.items():
        vals = [fn(i / n_grid) for i in range(n_grid + 1)]
        peak_v = max(abs(v.vel) for v in vals)
        peak_a = max(abs(v.acc) for v in vals)
        j2 = simpson_integral(lambda t, f=fn: f(t).jerk ** 2, 0.0, 1.0, 4000)
        print(f"    {name:<12s}  {fn(0.5).pos:6.3f}  {fn(0.0).vel:+7.4f}  {fn(0.0).acc:+7.3f}  "
              f"{fn(0.5).acc:+8.3f}   {peak_v:7.4f}   {peak_a:9.4f}   {j2:12.2f}")
        ev, a0, a50, j2e = v_expect[name]
        assert abs(fn(0.0).pos) < 1e-15 and abs(fn(1.0).pos) < 1e-15
        assert abs(fn(0.5).pos - 1.0) < 1e-12
        assert abs(fn(0.0).vel) < 1e-14 and abs(fn(1.0).vel) < 1e-14
        assert abs(peak_v - ev) < 1e-4
        assert abs(fn(0.0).acc - a0) < 1e-10 and abs(fn(1.0).acc - a0) < 1e-10
        assert abs(fn(0.5).acc - a50) < 1e-6
        assert abs(j2 - j2e) / j2e < 1e-8
        sym = max(abs(fn(1.0 - i / 97).pos - fn(i / 97).pos) for i in range(98))
        assert sym < 1e-12
        for tau in (0.23, 0.71):
            h = 1e-5
            f0 = fn(tau)
            fd_v = (fn(tau + h).pos - fn(tau - h).pos) / (2.0 * h)
            fd_a = (fn(tau + h).vel - fn(tau - h).vel) / (2.0 * h)
            fd_j = (fn(tau + h).acc - fn(tau - h).acc) / (2.0 * h)
            assert abs(fd_v - f0.vel) < 1e-8
            assert abs(fd_a - f0.acc) < 1e-6
            assert abs(fd_j - f0.jerk) < 1e-4
    print("    -> the cycloid and quartic bumps meet the ground with a nonzero vertical acceleration")
    print("       step (b''(0) = 19.74 and 32.0); only the minjerk and smootherstep bumps are C2 at")
    print("       contact (b''(0) = 0). smootherstep cuts the squared-jerk integral 2.2x vs minjerk.")

    # ====================================================================== #
    _header("[3] Swing-foot trajectory for one nominal step")
    step0 = build_schedule(p, 24)[0]
    traj = SwingTrajectory(step0.start_x, step0.target_x, step0.y, p.swing_clearance, p.swing_duration)
    print(f"    default profiles       : horizontal = {traj.horizontal}, vertical = {traj.vertical}")
    print(f"    start -> end           : x {traj.start_x:+.4f} -> {traj.end_x:+.4f} m (delta {traj.dx:.4f} m), "
          f"y = {traj.y:+.3f} m, clearance {traj.clearance:.3f} m, T = {traj.duration:.3f} s")
    st0 = traj.evaluate(0.0)
    st_half = traj.evaluate(0.5)
    st1 = traj.evaluate(1.0)
    print(f"    tau = 0.0              : x {st0.x:+.6f}  z {st0.z:+.6f}  vx {st0.vx:+.3e}  vz {st0.vz:+.3e}  "
          f"ax {st0.ax:+.3e}  az {st0.az:+.3e}")
    print(f"    tau = 0.5              : x {st_half.x:+.6f}  z {st_half.z:+.6f}  vx {st_half.vx:+.4f}  vz {st_half.vz:+.3e}  "
          f"ax {st_half.ax:+.3e}  az {st_half.az:+.4f}")
    print(f"    tau = 1.0              : x {st1.x:+.6f}  z {st1.z:+.6f}  vx {st1.vx:+.3e}  vz {st1.vz:+.3e}  "
          f"ax {st1.ax:+.3e}  az {st1.az:+.3e}")
    pm = traj.peak_metrics()
    print(f"    peaks                  : speed {pm['peak_speed']:.4f} m/s (vx {pm['peak_vx']:.4f}), "
          f"accel {pm['peak_acc']:.4f} m/s^2 (ax {pm['peak_ax']:.4f}, az {pm['peak_az']:.4f})")
    print(f"    touchdown velocity     : {pm['etd_speed']:.3e} m/s, acceleration {pm['etd_acc']:.3e} m/s^2")
    print(f"    mean foot speed        : {traj.dx / traj.duration:.3f} m/s = {traj.dx / traj.duration / p.hip_speed:.2f} x hip speed "
          f"(hip moves {p.hip_speed * traj.duration:.3f} m during the swing)")
    print()
    print("    Horizontal profile comparison in physical units (same 0.60 m, 0.40 s, smootherstep bump):")
    print("    profile     peak speed   peak |a| [m/s^2]   a_x(0) [m/s^2]   a_x(1) [m/s^2]")
    h_phys = {"cycloid": (3.0, 2.0 * math.pi * traj.dx / traj.duration ** 2),
              "cubic": (2.25, 6.0 * traj.dx / traj.duration ** 2),
              "minjerk": (1.875 * traj.dx / traj.duration, (10.0 / math.sqrt(3.0)) * traj.dx / traj.duration ** 2)}
    for name in ("cycloid", "cubic", "minjerk"):
        alt = SwingTrajectory(step0.start_x, step0.target_x, step0.y, p.swing_clearance,
                              p.swing_duration, horizontal=name)
        met = alt.peak_metrics()
        a0 = alt.evaluate(0.0).ax
        a1 = alt.evaluate(1.0).ax
        print(f"    {name:<9s}   {met['peak_speed']:8.4f}      {met['peak_ax']:9.4f}        {a0:+9.4f}        {a1:+9.4f}")
        ev, ea = h_phys[name]
        assert abs(met["peak_speed"] - ev) < 1e-3
        assert abs(met["peak_ax"] - ea) < 1e-3
    assert abs(st0.x - traj.start_x) < 1e-15 and abs(st0.z) < 1e-15
    assert abs(st1.x - traj.end_x) < 1e-15 and abs(st1.z) < 1e-15
    assert abs(st0.vx) < 1e-15 and abs(st0.vz) < 1e-15 and abs(st1.vx) < 1e-15 and abs(st1.vz) < 1e-15
    assert abs(st0.ax) < 1e-12 and abs(st0.az) < 1e-12 and abs(st1.ax) < 1e-12 and abs(st1.az) < 1e-12
    assert abs(st_half.z - p.swing_clearance) < 1e-15 and abs(st_half.x - 0.5 * (traj.start_x + traj.end_x)) < 1e-12
    assert abs(pm["peak_speed"] - 1.875 * traj.dx / traj.duration) < 1e-3
    assert abs(pm["peak_ax"] - (10.0 / math.sqrt(3.0)) * traj.dx / traj.duration ** 2) < 1e-2
    assert abs(pm["peak_az"] - 24.0 * traj.clearance / traj.duration ** 2) < 1e-6
    assert pm["etd_speed"] < 1e-12 and pm["etd_acc"] < 1e-12
    # symmetry and ground clearance
    for i in range(1, 400):
        tau = i / 400.0
        a = traj.evaluate(tau)
        b = traj.evaluate(1.0 - tau)
        assert abs((a.x + b.x) - (traj.start_x + traj.end_x)) < 1e-12
        assert abs(a.z - b.z) < 1e-14
        assert a.z >= -1e-15 and (tau < 1e-12 or tau > 1.0 - 1e-12 or a.z > 0.0)
    # derivative check for the full trajectory
    for tau in (0.17, 0.63):
        h = 1e-5
        t0 = traj.evaluate(tau)
        tm = traj.evaluate(tau - h)
        tp = traj.evaluate(tau + h)
        T = traj.duration
        assert abs((tp.x - tm.x) / (2 * h) - T * t0.vx) < 1e-5
        assert abs((tp.z - tm.z) / (2 * h) - T * t0.vz) < 1e-5
        assert abs((tp.vx - tm.vx) / (2 * h) - T * t0.ax) < 1e-2
        assert abs((tp.vz - tm.vz) / (2 * h) - T * t0.az) < 1e-2

    # ====================================================================== #
    _header("[4] Steady-state footstep schedule and gait metrics")
    n_steps = 24
    schedule = build_schedule(p, n_steps)
    print(f"    steps planned          : {n_steps} (one per step period), feet alternate right / left")
    print(f"    schedule horizon       : {schedule[0].liftoff:.3f} s (first lift-off) .. "
          f"{schedule[-1].landing:.3f} s (last touchdown) = {schedule[-1].landing - schedule[0].liftoff + p.double_support:.1f} s")
    _step_table([StepRecord(s.index, s.swing_leg, s.liftoff, s.start_x, s.target_x) for s in schedule],
                [0, 1, 2, 3, 4, 21, 22, 23])
    for k, plan in enumerate(schedule):
        assert plan.swing_leg == (RIGHT if k % 2 == 0 else LEFT)
        assert abs(plan.liftoff - (p.double_support + k * p.step_period)) < 1e-12
        assert abs(plan.landing - (plan.liftoff + p.swing_duration)) < 1e-12
        assert abs(plan.target_x - (p.hip_speed * plan.landing + p.lead)) < 1e-12
        assert abs(plan.start_x - (plan.target_x - 2.0 * p.step_length)) < 1e-12
        assert abs(plan.y - (p.stance_width / 2 if plan.swing_leg == LEFT else -p.stance_width / 2)) < 1e-15
    for k in range(n_steps - 1):
        assert abs((schedule[k + 1].target_x - schedule[k].target_x) - p.step_length) < 1e-12
    print(f"    step length (checked)  : every consecutive foothold differs by {p.step_length:.3f} m")
    print(f"    same-foot swing        : {2.0 * p.step_length:.3f} m over {p.swing_duration:.3f} s "
          f"(foot mean {2.0 * p.step_length / p.swing_duration:.3f} m/s)")
    print(f"    gait cycle             : {2.0 * p.step_period:.3f} s = stance {p.stance_duration:.3f} s + swing {p.swing_duration:.3f} s")
    print(f"    stride length          : {2.0 * p.step_length:.3f} m (two steps)")
    print(f"    speed / cadence        : {p.hip_speed:.3f} m/s | {p.cadence_spm:.1f} steps/min | duty {p.duty_factor:.2f} | "
          f"double support {100 * p.double_support_fraction:.0f} %")
    print(f"    distance over 12 s     : {12.0 * p.hip_speed:.2f} m = 24 x {p.step_length:.2f} m")

    # ====================================================================== #
    _header("[5] Contact debouncing")
    print("    Debouncer             : 5 ms ON / 3 ms OFF at 1 kHz; onset time = first sample of the qualifying run")
    # (a) clean step on / off: confirmation latency
    db = DebouncedContact("test", on_ms=5, off_ms=3)
    flips = []
    for n in range(0, 3001):
        t = round(n * 1e-3, 6)
        raw = (1.000 - EPS <= t < 2.000 - EPS)
        ch, onset = db.update(t, raw)
        if ch:
            flips.append((n, onset, db.state))
    print(f"    clean contact [1.000, 2.000) : on confirmed at tick {flips[0][0]} (onset {flips[0][1]:.3f}, "
          f"latency {(flips[0][0] * 1e-3 - flips[0][1]) * 1000:.0f} ms); "
          f"off confirmed at tick {flips[1][0]} (onset {flips[1][1]:.3f}, latency {(flips[1][0] * 1e-3 - flips[1][1]) * 1000:.0f} ms)")
    assert len(flips) == 2 and flips[0][0] == 1004 and flips[1][0] == 2002
    assert abs(flips[0][1] - 1.0) < 1e-9 and abs(flips[1][1] - 2.0) < 1e-9
    # (b) pulse width sweep: rejected below the threshold, accepted at it
    print("    pulse width sweep     : ON pulses on a quiet line (state flips?)")
    accepted_on = []
    for width_ms in (1, 2, 3, 4, 5, 6, 8):
        db = DebouncedContact("pulse", on_ms=5, off_ms=3)
        got = None
        for n in range(0, 101):
            t = round(n * 1e-3, 6)
            raw = (0.020 - EPS <= t < 0.020 + width_ms * 1e-3 - EPS)
            ch, onset = db.update(t, raw)
            if ch and db.state:
                got = (n, onset)
        accepted_on.append(got is not None)
        print(f"      {width_ms:2d} ms pulse -> {'ACCEPTED at tick ' + str(got[0]) + ', onset ' + f'{got[1]:.3f}' if got else 'rejected'}")
    assert accepted_on == [False, False, False, False, True, True, True]
    print("    dropout sweep         : OFF gaps in a held contact (state flips off?)")
    accepted_off = []
    for width_ms in (1, 2, 3, 4, 5):
        db = DebouncedContact("dropout", on_ms=5, off_ms=3)
        for n in range(0, 20):  # settle the contact on
            db.update(round(n * 1e-3, 6), True)
        flipped = False
        for n in range(20, 60):
            t = round(n * 1e-3, 6)
            raw = not (0.030 - EPS <= t < 0.030 + width_ms * 1e-3 - EPS)
            ch, onset = db.update(t, raw)
            if ch and not db.state:
                flipped = True
        accepted_off.append(flipped)
        print(f"      {width_ms:2d} ms dropout -> {'flipped off (accepted)' if flipped else 'rejected'}")
    assert accepted_off == [False, False, True, True, True]

    # ====================================================================== #
    _header("[6] Gait phase state machine: nominal 24-step walk")
    duration_nom = (n_steps - 1) * p.step_period + p.double_support + p.swing_duration + 0.010
    nom = run_simulation(p, schedule, duration_nom)
    fsm = nom.fsm
    lifts = nom.transitions_of("liftoff")
    tds = nom.transitions_of("touchdown")
    faults = nom.transitions_of("fault")
    counts = nom.state_ticks()
    print(f"    parameters             : on/off debounce 5 / 3 ms, tick {p.dt * 1000:.0f} ms, run {duration_nom:.3f} s "
          f"({len(nom.samples)} ticks)")
    print(f"    result                 : {len(lifts)} lift-offs, {len(tds)} touchdowns, {len(faults)} faults; "
          f"final phase {fsm.phase.value}; completed steps {len(fsm.steps)}")
    print(f"    state ticks            : DS {counts['DS']} ({100 * counts['DS'] / len(nom.samples):.2f} %), "
          f"SS {counts['SS']} ({100 * counts['SS'] / len(nom.samples):.2f} %), FAULT {counts['FAULT']}")
    print(f"    design split           : DS 20.00 % / SS 80.00 % by event time; the measured DS share is lower by")
    print(f"                             the 4 ms touchdown-confirmation latency at each of the 24 landings")
    print("    first transitions      :")
    print("    tick   time    event       onset    tau     step  detail")
    for tr in fsm.transitions[:6]:
        print(f"    {tr.tick:5d}  {tr.time:7.3f}  {tr.kind:<10s}  {tr.onset:7.3f}  {tr.tau:6.4f}  {tr.step_index:4d}  {tr.reason}")
    print("    ...")
    for tr in fsm.transitions[-2:]:
        print(f"    {tr.tick:5d}  {tr.time:7.3f}  {tr.kind:<10s}  {tr.onset:7.3f}  {tr.tau:6.4f}  {tr.step_index:4d}  {tr.reason}")
    assert fsm.phase is Phase.DOUBLE_SUPPORT and fsm.fault_reason is None
    assert len(lifts) == n_steps and len(tds) == n_steps and len(faults) == 0
    assert len(fsm.steps) == n_steps
    assert counts["FAULT"] == 0
    # event timing
    max_lift_err = max(abs(tr.onset - plan.liftoff) for tr, plan in zip(lifts, schedule))
    max_td_err = max(abs(tr.onset - plan.landing) for tr, plan in zip(tds, schedule))
    assert max_lift_err < 1e-9 and max_td_err < 1e-9
    assert all(tr.tick == round(tr.onset / p.dt) for tr in lifts)
    confirm_latency = sorted({tr.tick - round(tr.onset / p.dt) for tr in tds})
    assert confirm_latency == [4], f"touchdown confirmation latency {confirm_latency}"
    # state sequence and dwell times
    kinds = [tr.kind for tr in fsm.transitions]
    assert kinds == ["liftoff", "touchdown"] * n_steps
    for k in range(n_steps):
        rec = fsm.steps[k]
        assert rec.swing_leg == (RIGHT if k % 2 == 0 else LEFT)
        assert abs(rec.touchdown_onset - rec.liftoff - p.swing_duration) < 1e-9
        assert abs(rec.landing_error) < 1e-12 and rec.tau_touchdown >= 1.0 - 1e-9
        assert not rec.late and not rec.early
        if k > 0:
            ds_dwell = lifts[k].onset - tds[k - 1].onset
            assert abs(ds_dwell - p.double_support) < 1e-9
            ss_dwell = tds[k - 1].onset - lifts[k - 1].onset
            assert abs(ss_dwell - p.swing_duration) < 1e-9
    step_lengths = [fsm.steps[k + 1].landing_x - fsm.steps[k].landing_x for k in range(n_steps - 1)]
    assert max(abs(x - p.step_length) for x in step_lengths) < 1e-12
    print(f"    event timing vs plan   : max lift-off error {max_lift_err:.1e} s, max touchdown error {max_td_err:.1e} s")
    print(f"    confirmation latency   : touchdown = {confirm_latency[0]} ticks (debounce onset kept at the true event time);")
    print(f"                             lift-off tick = scheduled tick (0 latency)")
    print(f"    dwell (event time)     : DS {p.double_support:.3f} s, SS {p.swing_duration:.3f} s for every step "
          f"({n_steps} each, alternating R/L)")
    print(f"    landing accuracy       : max |landing_x - target_x| = {max(abs(r.landing_error) for r in fsm.steps):.1e} m; "
          f"tau at touchdown = {min(r.tau_touchdown for r in fsm.steps):.9f}..{max(r.tau_touchdown for r in fsm.steps):.9f}")
    print(f"    footholds landed       : step lengths all {min(step_lengths):.4f}..{max(step_lengths):.4f} m "
          f"(24 landings, final foothold x = {fsm.steps[-1].landing_x:.3f} m)")
    print(f"    distance walked        : hip x = v t = {p.hip_speed * 12.0:.2f} m at t = 12.0 s "
          f"({p.hip_speed:.3f} m/s); touchdown lead = {p.lead:.3f} m on every step")
    for rec in fsm.steps:
        assert abs((rec.target_x - p.hip_speed * rec.touchdown_onset) - p.lead) < 1e-9

    # ====================================================================== #
    _header("[7] Commanded foot trajectories: continuity and clearances")
    samples = nom.samples
    max_step_l = 0.0
    max_step_r = 0.0
    max_step_any = 0.0
    min_dx = 0.0
    min_z = 0.0
    max_z = {"L": 0.0, "R": 0.0}
    for i, s in enumerate(samples):
        cl = s.cmd_left
        cr = s.cmd_right
        min_z = min(min_z, cl[2], cr[2])
        max_z["L"] = max(max_z["L"], cl[2])
        max_z["R"] = max(max_z["R"], cr[2])
        if i > 0:
            prev = samples[i - 1]
            dl = math.dist(cl, prev.cmd_left)
            dr = math.dist(cr, prev.cmd_right)
            max_step_l = max(max_step_l, dl)
            max_step_r = max(max_step_r, dr)
            max_step_any = max(max_step_any, dl, dr)
            min_dx = min(min_dx, cl[0] - prev.cmd_left[0], cr[0] - prev.cmd_right[0])
    by_tick = {s.tick: s for s in samples}
    jump_at_transition = 0.0
    for tr in fsm.transitions:
        before = by_tick.get(tr.tick - 1)
        after = by_tick.get(tr.tick)
        if before is None or after is None:
            continue
        jump_at_transition = max(
            jump_at_transition,
            math.dist(before.cmd_left, after.cmd_left),
            math.dist(before.cmd_right, after.cmd_right),
        )
    bound = traj.peak_metrics()["peak_speed"] * p.dt
    print(f"    ticks examined         : {len(samples)} per leg (both feet commanded every tick)")
    print(f"    max change per tick    : left {max_step_l * 1000:.4f} mm, right {max_step_r * 1000:.4f} mm "
          f"(bound peak speed x dt = {bound * 1000:.4f} mm)")
    print(f"    jump at any transition : {jump_at_transition:.3e} m over all {len(fsm.transitions)} FSM transitions")
    print(f"    backward motion        : min delta-x per tick = {min_dx:.3e} m (feet never slide backwards)")
    print(f"    sole height            : min {min_z:.3e} m, max L {max_z['L']:.6f} m, max R {max_z['R']:.6f} m "
          f"(clearance {p.swing_clearance:.3f} m)")
    print(f"    lateral positions      : left y = {p.stance_width / 2:+.3f} m, right y = {-p.stance_width / 2:+.3f} m (constant)")
    assert max_step_any <= bound + 1e-12
    assert jump_at_transition < 1e-12
    assert min_dx > -1e-12
    assert min_z > -1e-12 and abs(max_z["L"] - p.swing_clearance) < 1e-12 and abs(max_z["R"] - p.swing_clearance) < 1e-12
    print()
    print("    Step 0 (right leg) command samples from the FSM foot_command output:")
    print("    tau    time     x [m]     z [m]     vx [m/s]   vz [m/s]   v [m/s]")
    taus = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for tau in taus:
        tick = 100 + round(tau * p.swing_duration / p.dt)
        s = samples[tick]
        st = traj.evaluate(tau)
        assert s.phase == "SS" and s.state_swing == RIGHT
        assert abs(s.cmd_right[0] - st.x) < 1e-12 and abs(s.cmd_right[2] - st.z) < 1e-12
        print(f"    {tau:4.2f}  {s.time:6.3f}  {s.cmd_right[0]:+8.4f}  {s.cmd_right[2]:8.5f}  "
              f"{st.vx:+8.4f}  {st.vz:+8.4f}  {math.hypot(st.vx, st.vz):8.4f}")
    # commanded swing time per leg, measured from the FSM state
    swing_ticks = {"L": 0, "R": 0}
    for s in samples:
        if s.state_swing is not None:
            swing_ticks[s.state_swing] += 1
    print(f"    measured swing time    : L {swing_ticks['L'] * p.dt:.3f} s, R {swing_ticks['R'] * p.dt:.3f} s per "
          f"{duration_nom:.3f} s run (design 12 x {p.swing_duration:.3f} = {12 * p.swing_duration:.3f} s +")
    print(f"                             {int(round(swing_ticks['L'] / 12 - p.swing_duration / p.dt))} ticks of touchdown-confirmation latency per swing -> "
          f"measured duty {1.0 - swing_ticks['L'] * p.dt / duration_nom:.4f})")
    assert swing_ticks["L"] == swing_ticks["R"] == 12 * 404

    # ====================================================================== #
    _header("[8] Swing-leg joint references (closed-form IK)")
    # round-trip audit of the kinematics on random reachable targets
    rng_state = 12345
    max_round_trip = 0.0
    worst_foot_pitch = 0.0
    for i in range(400):
        rng_state = (1103515245 * rng_state + 12345) % (2 ** 31)
        u = rng_state / float(2 ** 31)
        rng_state = (1103515245 * rng_state + 12345) % (2 ** 31)
        w = rng_state / float(2 ** 31)
        ang = (u - 0.5) * 1.2
        d = 0.45 + w * 0.34
        dx = d * math.sin(ang)
        dz = -d * math.cos(ang)
        q = leg_ik(p, dx, dz, 0.0)
        fx, fz = leg_fk(p, q)
        max_round_trip = max(max_round_trip, math.hypot(fx - dx, fz - dz))
        worst_foot_pitch = max(worst_foot_pitch, abs((q.hip - q.knee) + q.ankle))
    unreachable = 0
    for target in ((0.0, -0.86), (0.60, -0.60), (0.50, 0.70)):
        try:
            leg_ik(p, target[0], target[1], 0.0)
        except ValueError:
            unreachable += 1
    print(f"    leg model              : thigh {p.thigh_length:.2f} m, shin {p.shin_length:.2f} m, ankle {p.ankle_height:.2f} m above sole")
    print(f"                             hip at z = {p.hip_height:.2f} m, hip x = v t; knee-forward branch, foot flat (pitch 0)")
    print(f"    FK(IK) round trip      : {max_round_trip:.2e} m over 400 reachable ankle targets; |foot pitch| <= {worst_foot_pitch:.1e} rad")
    print(f"    unreachable targets    : {unreachable}/3 correctly rejected (d = 0.86, 0.849, 0.860 m vs reach [0.00, 0.80] m)")
    assert max_round_trip < 1e-12 and worst_foot_pitch < 1e-12 and unreachable == 3

    joint_hist: List[Tuple[int, str, LegJoints]] = []
    max_fk_walk = 0.0
    dx_min, dx_max = 0.0, 0.0
    for s in samples:
        if s.state_swing is None:
            continue
        leg = s.state_swing
        x, _, z = _commanded_leg(s, leg)
        dx = x - p.hip_speed * s.time
        dz = (z + p.ankle_height) - p.hip_height
        q = leg_ik(p, dx, dz, 0.0)
        fx, fz = leg_fk(p, q)
        max_fk_walk = max(max_fk_walk, math.hypot(fx - dx, fz - dz))
        dx_min = min(dx_min, dx)
        dx_max = max(dx_max, dx)
        joint_hist.append((s.tick, leg, q))
    assert max_fk_walk < 1e-12
    # contiguous single-support blocks -> finite-difference joint velocities and accelerations
    blocks: List[List[Tuple[int, str, LegJoints]]] = []
    cur: List[Tuple[int, str, LegJoints]] = []
    last_tick = None
    for item in joint_hist:
        if last_tick is not None and item[0] == last_tick + 1:
            cur.append(item)
        else:
            if cur:
                blocks.append(cur)
            cur = [item]
        last_tick = item[0]
    if cur:
        blocks.append(cur)
    names = ("hip", "knee", "ankle")
    q_min = [min(x[2].as_tuple()[j] for x in joint_hist) for j in range(3)]
    q_max = [max(x[2].as_tuple()[j] for x in joint_hist) for j in range(3)]
    peak_v = [0.0, 0.0, 0.0]
    peak_a = [0.0, 0.0, 0.0]
    for bl in blocks:
        for i in range(1, len(bl)):
            a = bl[i][2].as_tuple()
            b = bl[i - 1][2].as_tuple()
            for j in range(3):
                peak_v[j] = max(peak_v[j], abs((a[j] - b[j]) / p.dt))
        for i in range(1, len(bl) - 1):
            a = bl[i - 1][2].as_tuple()
            b = bl[i][2].as_tuple()
            c = bl[i + 1][2].as_tuple()
            for j in range(3):
                peak_a[j] = max(peak_a[j], abs((c[j] - 2.0 * b[j] + a[j]) / (p.dt * p.dt)))
    limits_pos = {
        "hip": (-math.radians(20.0), math.radians(100.0)),
        "knee": (0.0, math.radians(140.0)),
        "ankle": (-math.radians(45.0), math.radians(45.0)),
    }
    limits_vel = {"hip": 6.0, "knee": 8.0, "ankle": 6.0}
    print(f"    walk audit             : {len(joint_hist)} single-support ticks in {len(blocks)} swings; "
          f"FK(IK) reproduction {max_fk_walk:.2e} m")
    print(f"    hip x in swing frame   : foot relative to hip dx in [{dx_min:+.4f}, {dx_max:+.4f}] m "
          f"(the lead is {p.lead:.3f} m; the foot trails/surges 20 mm more while starting from rest)")
    print("    joint     range [deg]        peak |qd| [rad/s]   peak |qdd| [rad/s^2]   position limit   speed limit")
    for j, name in enumerate(names):
        lo, hi = limits_pos[name]
        print(f"    {name:<6s}   {_deg(q_min[j]):+7.2f} .. {_deg(q_max[j]):+7.2f}     {peak_v[j]:8.3f}          "
              f"{peak_a[j]:8.2f}            [{_deg(lo):+.0f}, {_deg(hi):+.0f}] deg      {limits_vel[name]:.0f} rad/s")
        assert lo <= q_min[j] and q_max[j] <= hi, f"{name} position limit"
        assert peak_v[j] <= limits_vel[name], f"{name} speed limit"
        assert peak_a[j] <= 250.0, f"{name} acceleration limit"
    print(f"    ankle sign convention  : positive = dorsiflexion; foot stays flat (shin angle + ankle = 0) all swing")
    # stance leg during its stance window: foot fixed on the ground while the hip passes over it
    st_q = [leg_ik(p, sx, -(p.hip_height - p.ankle_height), 0.0) for sx in
            (p.lead - 2.0 * p.lead * i / 60.0 for i in range(61))]
    print(f"    stance leg (same IK)   : knee {_deg(min(q.knee for q in st_q)):.1f}..{_deg(max(q.knee for q in st_q)):.1f} deg, "
          f"hip {_deg(min(q.hip for q in st_q)):.1f}..{_deg(max(q.hip for q in st_q)):.1f} deg, "
          f"ankle {_deg(min(q.ankle for q in st_q)):.1f}..{_deg(max(q.ankle for q in st_q)):.1f} deg over px in [+/- {p.lead:.2f}] m")
    for q in st_q:
        lo, hi = limits_pos["hip"]
        assert lo <= q.hip <= hi and 0.0 <= q.knee <= limits_pos["knee"][1]
    print()
    print("    Step 0 IK samples (hip frame, foot pitch 0):")
    print("    tau     x [m]     z [m]    dx [m]   dz [m]    hip [deg]  knee [deg]  ankle [deg]")
    for tau in (0.0, 0.25, 0.5, 0.75, 1.0):
        tick = 100 + round(tau * p.swing_duration / p.dt)
        item = next(x for x in joint_hist if x[0] == tick)
        s = by_tick[tick]
        x, _, z = s.cmd_right
        dx = x - p.hip_speed * s.time
        dz = (z + p.ankle_height) - p.hip_height
        q = item[2]
        print(f"    {tau:4.2f}   {x:+8.4f}  {z:8.5f}  {dx:+7.4f}  {dz:+7.4f}   {_deg(q.hip):+8.2f}   {_deg(q.knee):8.2f}    {_deg(q.ankle):+8.2f}")

    # ====================================================================== #
    _header("[9] Disturbance 1: late touchdown (+80 ms at step 9)")
    offset = 0.08
    sch_late = build_schedule(p, n_steps, {9: offset})
    dur_late = sch_late[-1].landing + 0.010
    late = run_simulation(p, sch_late, dur_late)
    fl = late.fsm
    rec9 = fl.steps[9]
    print(f"    injected               : right/left foot contact of step 9 arrives {offset * 1000:.0f} ms late "
          f"(liftoff {rec9.liftoff:.3f} s, planned landing {sch_late[9].landing - offset:.3f} s -> actual {rec9.touchdown_onset:.3f} s)")
    print(f"    FSM response           : stays in SS for {rec9.swing_duration:.3f} s (nominal {p.swing_duration:.3f} s, +{100 * offset / p.swing_duration:.0f} %), "
          f"tau clamped at {rec9.tau_touchdown:.4f}, landing_x = {rec9.landing_x:.4f} m (error {1000 * rec9.landing_error:+.3f} mm)")
    hold = [s for s in late.samples if rec9.liftoff + p.swing_duration + 1e-9 <= s.time < rec9.touchdown_onset - 1e-9]
    hold_positions = {(round(s.cmd_left[0], 12), round(s.cmd_left[2], 12)) for s in hold}
    print(f"    during the extension   : {len(hold)} ticks ({len(hold) * p.dt * 1000:.0f} ms) with tau = 1.0, swing sole constant at "
          f"({hold[0].cmd_left[0]:.4f}, {hold[0].cmd_left[1]:+.2f}, {hold[0].cmd_left[2]:.1e}) -> {len(hold_positions)} distinct position(s)")
    print(f"    result                 : {len(fl.steps)}/24 steps, phase {fl.phase.value}, faults {len(late.transitions_of('fault'))}")
    _step_table(fl.steps, [8, 9, 10, 11])
    leads = [r.target_x - p.hip_speed * r.touchdown_onset for r in fl.steps]
    lengths = [fl.steps[k + 1].landing_x - fl.steps[k].landing_x for k in range(n_steps - 1)]
    print(f"    re-anchored schedule   : step 10 lift-off {fl.steps[10].liftoff:.3f} s (nominal {0.1 + 10 * p.step_period:.3f} + {offset:.3f}); "
          f"step 10 target {fl.steps[10].target_x:.4f} m (nominal {0.1 + 10 * p.step_period + p.swing_duration:.3f} s foot {p.hip_speed * (0.1 + 10 * p.step_period + p.swing_duration) + p.lead:.4f} + {p.hip_speed * offset:.3f})")
    print(f"    step lengths 7..12     : " + ", ".join(f"{x:.4f}" for x in lengths[7:13]) +
          f"  (one {1000 * (max(lengths) - p.step_length):+.0f} mm catch-up step, then back to {p.step_length:.3f} m)")
    print(f"    touchdown lead         : step 9 {leads[9]:.4f} m (landed late on the old foothold), steps 10..23 "
          f"{min(leads[10:]):.4f}..{max(leads[10:]):.4f} m (restored to {p.lead:.3f} m)")
    assert fl.phase is Phase.DOUBLE_SUPPORT and len(fl.steps) == n_steps and not late.transitions_of("fault")
    assert rec9.late and not rec9.early and abs(rec9.tau_touchdown - 1.0) < 1e-12
    assert abs(rec9.touchdown_onset - (5.0 + offset)) < 1e-9
    assert abs(rec9.swing_duration - (p.swing_duration + offset)) < 1e-9
    assert abs(rec9.landing_error) < 1e-12
    assert hold_positions == {(round(rec9.target_x, 12), 0.0)}
    assert len(hold) == round(offset / p.dt) - 1  # 79 samples strictly inside the extension
    assert all(abs(l - p.step_length) < 1e-9 for i, l in enumerate(lengths) if i != 9)
    assert abs(lengths[9] - (p.step_length + p.hip_speed * offset)) < 1e-9
    assert abs(fl.steps[10].liftoff - (0.1 + 10 * p.step_period + offset)) < 1e-9
    for k in range(10, n_steps):
        assert abs(leads[k] - p.lead) < 1e-9
        assert abs(fl.steps[k].landing_error) < 1e-12
    for k in range(n_steps):
        if k != 9:
            assert abs(fl.steps[k].touchdown_onset - (0.5 + k * p.step_period + (offset if k > 9 else 0.0))) < 1e-9
    assert abs(fl.steps[-1].touchdown_onset - (12.0 + offset)) < 1e-9

    # ====================================================================== #
    _header("[10] Disturbance 2: early touchdown (-60 ms at step 3)")
    offset = -0.06
    sch_early = build_schedule(p, n_steps, {3: offset})
    dur_early = sch_early[-1].landing + 0.010
    early = run_simulation(p, sch_early, dur_early)
    fe = early.fsm
    rec3 = fe.steps[3]
    tau3 = (rec3.touchdown_onset - rec3.liftoff) / p.swing_duration
    traj3 = SwingTrajectory(rec3.start_x, rec3.target_x, p.stance_width / 2, p.swing_clearance, p.swing_duration)
    z3 = traj3.evaluate(tau3).z
    shortfall = rec3.landing_x - rec3.target_x
    # commanded height right before and at the confirmation tick
    confirm_tick = round(rec3.touchdown_onset / p.dt) + 4
    s_confirm_before = early.samples[confirm_tick - 1]
    s_confirm = early.samples[confirm_tick]
    z_jump = abs(s_confirm_before.cmd_left[2] - s_confirm.cmd_left[2])
    print(f"    injected               : step 3 (left leg) contact arrives {-offset * 1000:.0f} ms early at t = {rec3.touchdown_onset:.3f} s "
          f"(nominal {sch_early[3].landing - offset:.3f} s) -> swing phase tau = {tau3:.4f} (nominal 1.0)")
    print(f"    commanded sole at tau  : x {rec3.landing_x:.5f} m, z {z3 * 1000:.2f} mm -> {1000 * -shortfall:.2f} mm short of the foothold "
          f"and {1000 * z3:.2f} mm above the ground plane")
    print(f"    FSM response           : touchdown accepted at tick {confirm_tick} (onset kept at {rec3.touchdown_onset:.3f}); "
          f"swing frozen at tau = {rec3.tau_touchdown:.4f}, landing error {1000 * rec3.landing_error:+.2f} mm")
    print(f"    command at confirmation: sole z {1000 * s_confirm_before.cmd_left[2]:.2f} mm -> {1000 * s_confirm.cmd_left[2]:.2f} mm "
          f"({1000 * z_jump:.2f} mm step as the foot is placed on the ground plane at the new foothold)")
    print(f"    result                 : {len(fe.steps)}/24 steps, phase {fe.phase.value}, faults {len(early.transitions_of('fault'))}")
    _step_table(fe.steps, [1, 2, 3, 4, 5])
    lengths = [fe.steps[k + 1].landing_x - fe.steps[k].landing_x for k in range(n_steps - 1)]
    leads = [r.target_x - p.hip_speed * r.touchdown_onset for r in fe.steps]
    same_foot = [fe.steps[k].landing_x - fe.steps[k - 2].landing_x for k in range(4, 8)]
    print(f"    re-anchored schedule   : step 4 lift-off {fe.steps[4].liftoff:.3f} s (nominal {0.1 + 4 * p.step_period:.3f} {offset:+.3f}); "
          f"all later events shifted {offset * 1000:+.0f} ms")
    print(f"    step lengths 1..6      : " + ", ".join(f"{x:.4f}" for x in lengths[:6]) +
          f"  (two shortened steps, back to {p.step_length:.3f} m from step 5)")
    print(f"    same-foot swing 4..7   : " + ", ".join(f"{x:.4f}" for x in same_foot) + " m (design 0.6000 m)")
    print(f"    touchdown lead         : step 3 {leads[3]:.4f} m (landed early on the nominal foothold), steps 4..23 "
          f"{min(leads[4:]):.4f}..{max(leads[4:]):.4f} m (restored to {p.lead:.3f} m)")
    assert fe.phase is Phase.DOUBLE_SUPPORT and len(fe.steps) == n_steps and not early.transitions_of("fault")
    assert rec3.early and not rec3.late
    assert abs(rec3.tau_touchdown - tau3) < 1e-9 and abs(tau3 - (1.0 + offset / p.swing_duration)) < 1e-9
    assert abs(rec3.touchdown_onset - (2.0 + offset)) < 1e-9
    assert abs(shortfall + traj3.dx * (1.0 - minjerk_h(tau3).pos)) < 1e-12
    assert abs(shortfall + 0.0159671) < 1e-4
    assert abs(1000 * z3 - 7.96) < 0.02
    tau_before = (s_confirm_before.time - rec3.liftoff) / p.swing_duration
    assert abs(z_jump - traj3.evaluate(tau_before).z) < 1e-12
    assert z_jump < 0.010
    assert all(abs(l - p.step_length) < 1e-9 for i, l in enumerate(lengths) if i >= 4)
    assert abs(lengths[2] - 0.283967) < 1e-4 and abs(lengths[3] - 0.280000) < 1e-4
    assert abs(fe.steps[4].liftoff - (0.1 + 4 * p.step_period + offset)) < 1e-9
    assert abs(same_foot[0] - 0.564032) < 1e-4 and abs(same_foot[1] - 0.579967) < 1e-4
    assert abs(same_foot[2] - 0.600000) < 1e-9 and abs(same_foot[3] - 0.600000) < 1e-9
    for k in range(4, n_steps):
        assert abs(leads[k] - p.lead) < 1e-9
        assert abs(fe.steps[k].landing_error) < 1e-12
    assert abs(fe.steps[-1].touchdown_onset - (12.0 + offset)) < 1e-9

    # ====================================================================== #
    _header("[11] Disturbance 3: contact spike and touchdown bounce")
    spike = [(RIGHT, 3.300, 3.302)]  # 2 ms pulse at mid-swing of step 6 (tau = 0.5)
    deb = run_simulation(p, schedule, duration_nom, extra_on=spike)
    nai = run_simulation(p, schedule, duration_nom, extra_on=spike, on_ms=1, off_ms=1)
    fd = deb.fsm
    fn = nai.fsm
    print(f"    injected               : 2 ms contact pulse on the right foot at t = 3.300 s, mid-swing of step 6 "
          f"(liftoff 3.100, tau = 0.500, sole 0.300 m short of the target)")
    print(f"    debounced FSM (5/3 ms) : {len(fd.steps)}/24 steps, early touchdowns {sum(1 for r in fd.steps if r.early)}, "
          f"faults {len(deb.transitions_of('fault'))}, max landing error {max(abs(r.landing_error) for r in fd.steps):.1e} m")
    raw_pulse = [s for s in deb.samples if 3.299 <= s.time <= 3.306]
    print(f"                             raw right contact True at ticks " + ",".join(str(s.tick) for s in raw_pulse if s.raw_right) +
          f"; debounced state never changes (contact_right stays {raw_pulse[0].contact_right})")
    early_naive = [r for r in fn.steps if r.early]
    print(f"    naive FSM (1/1 ms)     : accepts a touchdown at tick {round(early_naive[0].touchdown_onset / p.dt)} "
          f"(tau = {early_naive[0].tau_touchdown:.4f}), landing error {early_naive[0].landing_error:+.4f} m;")
    print(f"                             then faults at tick {fn.fault_tick} ({fn.fault_time:.3f} s): {fn.fault_reason}; "
          f"{len(fn.steps)} landings recorded, phase {fn.phase.value}")
    assert len(fd.steps) == n_steps and not any(r.early for r in fd.steps) and not deb.transitions_of("fault")
    assert max(abs(r.landing_error) for r in fd.steps) < 1e-12
    assert all(not s.contact_right for s in raw_pulse)
    assert len(early_naive) == 1 and abs(early_naive[0].landing_error + p.step_length) < 1e-9
    assert abs(early_naive[0].tau_touchdown - 0.5) < 1e-9
    assert fn.fault_reason == "no_stance_support_at_liftoff" and fn.fault_tick == 3400 and len(fn.steps) == 7
    print(f"    raw flips counted      : debounced R sensor {fd.sensors[RIGHT].raw_flips} raw flips, {fd.sensors[RIGHT].on_events} accepted ON events "
          f"(naive: {fn.sensors[RIGHT].raw_flips} raw flips, {fn.sensors[RIGHT].on_events} ON events)")

    bounce = [(RIGHT, 0.501, 0.502), (RIGHT, 0.503, 0.504)]
    b_deb = run_simulation(p, schedule, duration_nom, suppress=bounce)
    b_nai = run_simulation(p, schedule, duration_nom, suppress=bounce, on_ms=1, off_ms=1)
    fb = b_deb.fsm
    fbn = b_nai.fsm
    worst_b = max(abs(r.landing_error) for r in fb.steps)
    r0, r1 = fb.steps[0], fb.steps[1]
    print(f"    touchdown bounce       : raw right contact drops for 1 ms at 0.501 and 0.503 s right after contact at 0.500 s")
    print(f"    debounced FSM (5/3 ms) : recorded onset {r0.touchdown_onset:.3f} s (+{(r0.touchdown_onset - 0.5) * 1000:.0f} ms), "
          f"confirmation tick {round(r0.touchdown_tick_time / p.dt)} (+{(r0.touchdown_tick_time - 0.5) * 1000:.0f} ms);")
    print(f"                             next lift-off {r1.liftoff:.3f} s, next touchdown {r1.touchdown_onset:.3f} s at tau = {r1.tau_touchdown:.4f} "
          f"({1e6 * r1.landing_error:+.1f} um) -> schedule re-anchors to nominal;")
    print(f"                             {len(fb.steps)}/24 steps, worst landing error {worst_b * 1e6:.1f} um, faults {len(b_deb.transitions_of('fault'))}")
    print(f"    naive FSM (1/1 ms)     : recorded onset {fbn.steps[0].touchdown_onset:.3f} s (0 ms latency), {len(fbn.steps)}/24 steps, "
          f"faults {len(b_nai.transitions_of('fault'))}")
    assert len(fb.steps) == n_steps and not b_deb.transitions_of("fault")
    assert abs(r0.touchdown_onset - 0.504) < 1e-9 and abs(r0.touchdown_tick_time - 0.508) < 1e-9
    assert abs(r1.liftoff - 0.604) < 1e-9 and abs(r1.touchdown_onset - 1.000) < 1e-9
    assert abs(r1.tau_touchdown - 0.99) < 1e-9 and worst_b < 1e-5
    assert abs(fb.steps[2].liftoff - 1.100) < 1e-9 and abs(fb.steps[-1].touchdown_onset - 12.000) < 1e-9
    assert len(fbn.steps) == n_steps and abs(fbn.steps[0].touchdown_onset - 0.5) < 1e-9

    # ====================================================================== #
    _header("[12] Disturbance 4: missed contact and stance-foot loss")
    miss = run_simulation(p, schedule, duration_nom,
                          suppress=[(RIGHT, 3.500, 4.500)], extra_on=[(LEFT, 3.600, 4.300)])
    fm = miss.fsm
    print(f"    (a) missed touchdown   : right-foot contact suppressed from 3.500 s (step 6 landed at 3.500 s on the schedule);")
    print(f"                             left foot kept on the ground so the FSM cannot start the next step")
    print(f"        response           : SS extended past tau = 1 (sole held at ({fm.leg_x[RIGHT]:.4f}, -0.09, 0.0)); "
          f"fault '{fm.fault_reason}' at tick {fm.fault_tick} (t = {fm.fault_time:.3f} s, elapsed {fm.fault_time - fm.ss_onset:.3f} s = 1.5 T_sw)")
    hold_m = [s for s in miss.samples if 3.5 - 1e-9 <= s.time <= 3.7 + 1e-9]
    hold_pos = {(round(s.cmd_right[0], 12), round(s.cmd_right[2], 12)) for s in hold_m}
    print(f"        command during hold: {len(hold_m)} ticks, {len(hold_pos)} distinct sole position (frozen at the target foothold), "
          f"steps completed {len(fm.steps)}, tau = {fm.fault_tau:.4f}")
    print(f"        phase              : {fm.phase.value}")
    assert fm.fault_reason == "swing_timeout" and fm.fault_tick == 3700
    assert abs(fm.fault_time - (3.1 + p.swing_timeout)) < 1e-9
    assert abs(fm.fault_time - 3.700) < 1e-9 and len(fm.steps) == 6 and fm.phase is Phase.FAULT
    assert hold_pos == {(round(2.28, 12), 0.0)} and abs(fm.fault_tau - 1.0) < 1e-12
    # after the fault the command must not change any more
    after = [s for s in miss.samples if s.time > 3.7 + 1e-9]
    assert max(math.dist(s.cmd_right, after[0].cmd_right) for s in after) < 1e-15

    loss = run_simulation(p, schedule, duration_nom, suppress=[(RIGHT, 5.750, 5.780)])
    fl2 = loss.fsm
    print(f"    (b) stance-foot loss   : right-foot (stance) contact drops for 30 ms at 5.750 s, during step 11 "
          f"(left leg swinging from 5.600 s)")
    print(f"        response           : debounced OFF after 3 samples -> fault '{fl2.fault_reason}' at tick {fl2.fault_tick} "
          f"(t = {fl2.fault_time:.3f} s, tau = {fl2.fault_tau:.3f}); swing leg frozen; steps completed {len(fl2.steps)}")
    assert fl2.fault_reason == "stance_contact_lost" and fl2.fault_tick == 5752
    assert abs(fl2.fault_time - 5.752) < 1e-9 and abs(fl2.fault_tau - 0.38) < 1e-9
    assert len(fl2.steps) == 11 and fl2.phase is Phase.FAULT
    frozen = loss.samples[5752:]
    assert max(math.dist(s.cmd_left, frozen[0].cmd_left) for s in frozen) < 1e-15

    glitch = run_simulation(p, schedule, duration_nom, suppress=[(RIGHT, 5.750, 5.752)])
    print(f"    (c) 2 ms stance glitch : right-foot contact drops for 2 ms at 5.750 s (below the 3 ms OFF threshold)")
    print(f"        response           : rejected; {len(glitch.fsm.steps)}/24 steps completed, phase {glitch.fsm.phase.value}, "
          f"faults {len(glitch.transitions_of('fault'))}")
    assert len(glitch.fsm.steps) == n_steps and glitch.fsm.phase is Phase.DOUBLE_SUPPORT and not glitch.transitions_of("fault")

    # ====================================================================== #
    _header("[13] Summary")
    print("    ALL CHECKS PASSED")
    print(f"    - Gait schedule: L = {p.step_length:.2f} m, T_step = {p.step_period:.2f} s, T_sw = {p.swing_duration:.2f} s,")
    print(f"      T_st = {p.stance_duration:.2f} s -> v = {p.hip_speed:.2f} m/s, {p.cadence_spm:.0f} steps/min, duty {p.duty_factor:.2f},")
    print(f"      double support {100 * p.double_support_fraction:.0f} %, fore-aft lead {p.lead:.2f} m, reach margin {leg_len - reach_d:.4f} m")
    print(f"    - Swing profiles: quintic minimum-jerk horizontal (int jerk^2 = 720, peak speed 1.875) +")
    print(f"      smootherstep vertical bump (C2 at contact, int jerk^2 = 21065); 0.60 m swing in 0.40 s:")
    print(f"      peak {pm['peak_speed']:.3f} m/s, peak acceleration {pm['peak_acc']:.2f} m/s^2, touchdown velocity 0 and acceleration 0")
    print(f"    - FSM (5/3 ms debounce, 1 kHz): {len(lifts)} lift-offs + {len(tds)} touchdowns in {duration_nom:.2f} s, 0 faults,")
    print(f"      every event on the scheduled tick (error 0), touchdown confirmation latency 4 ticks with onset at the true time,")
    print(f"      {len(fsm.steps)}/24 landings on target to {max(abs(r.landing_error) for r in fsm.steps):.1e} m; command jump at transitions 0")
    print(f"    - Commanded soles: max {max_step_any * 1000:.3f} mm/tick (bound {bound * 1000:.3f}), apex {max_z['L']:.3f} m on both feet,")
    print(f"      min height {min_z:.1e} m, no backward slip")
    print(f"    - Swing-leg IK: FK(IK) {max_round_trip:.1e} m on 400 targets and {max_fk_walk:.1e} m over {len(joint_hist)} swing ticks;")
    print(f"      hip {_deg(q_min[0]):.1f}..{_deg(q_max[0]):.1f} deg, knee {_deg(q_min[1]):.1f}..{_deg(q_max[1]):.1f} deg, ankle {_deg(q_min[2]):.1f}..{_deg(q_max[2]):.1f} deg;")
    print(f"      peak |qd| {peak_v[0]:.2f}/{peak_v[1]:.2f}/{peak_v[2]:.2f} rad/s, peak |qdd| {peak_a[0]:.1f}/{peak_a[1]:.1f}/{peak_a[2]:.1f} rad/s^2 (inside envelope)")
    print(f"    - Disturbances: +80 ms late -> tau clamps at 1, {len(hold)} ticks frozen at the foothold, one +48 mm catch-up step,")
    print(f"      lead restored to 0.180 m; -60 ms early -> tau 0.85, landing 15.97 mm short and 7.96 mm high;")
    print(f"      2 ms in-air spike -> naive FSM lands 0.300 m short and faults, debounced FSM 24/24 clean;")
    print(f"      missed contact -> swing_timeout at 1.5 T_sw (3.700 s); 30 ms stance loss -> fault 2 ms after onset;")
    print(f"      2 ms stance glitch rejected; double 1 ms bounce costs 4 ms onset and self-heals on the next step")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
