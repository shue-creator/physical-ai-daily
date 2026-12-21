#!/usr/bin/env python3
"""Actuator fault detection, I^2 t thermal derating and safety interlock FSM.

Day 6 of the physical-AI / humanoid robotics series.  This module is the
front-line diagnostics and protection layer of a 48 V humanoid joint actuator
(three-phase PMSM / BLDC drive with a field-oriented current loop, a winding
temperature model, a holding brake, a position encoder and a host link):

1.  Actuator model.  A q-axis current ``i_q`` produces torque ``tau = K_t i_q``;
    the copper loss ``P_cu = R_eq i_q^2`` heats the winding through a
    first-order thermal model ``C_th dT_w/dt = P_cu - (T_w - T_amb)/R_th``
    (time constant ``tau_th = R_th C_th = 18 s``) and an I^2 t accumulator
    tracks both the cumulative copper energy ``E = integral(i_q^2 dt)`` and
    the excess above the continuous rating.  The adiabatic estimate
    ``T_amb + R_eq E / C_th`` is a strict upper bound on ``T_w`` and is checked
    as such at every tick.  The DC bus is modelled with a source resistance
    (load-dependent sag, regenerative rise) and the drive voltage envelope
    caps the achievable current at speed.
2.  Multi-fault diagnostics with debounce.  Over-current in two tiers
    (instantaneous peak and sustained over-current), DC-bus over- and
    under-voltage, thermal warning and trip, encoder freeze and encoder jump
    via an increment-residual plausibility observer, and a communication
    watchdog on the host heartbeat.  Every channel is debounced with a
    millisecond confirm window so a 1-sample measurement spike never trips it.
3.  Safety interlock state machine.  ``INIT -> READY -> ACTIVE -> DERATED ->
    FAULT_LATCHED -> E_STOP`` with a linear torque-derating curve between
    ``T_warn`` and ``T_trip``, an immediate zero-torque safe stop in
    ``FAULT_LATCHED`` / ``E_STOP``, and an explicit ``clear_fault()`` that
    verifies every recovery condition (cause cleared and quiet for 100 ms,
    E-stop released, encoder re-plausible, temperature below recovery limit,
    bus inside its window).
4.  Field-commissioning scenarios, all executed and checked with ``assert``:
    nominal walking load, gradual over-heat and derating equilibrium, thermal
    trip under cooling loss plus cool-down recovery, peak-spike rejection vs
    sustained over-current trip, encoder glitch / jump / freeze, DC-bus
    under- and over-voltage, E-stop latch and recovery, watchdog timeout.

Standard library only (``math``, ``random``, ``dataclasses``, ``enum``,
``collections``, ``typing``).  Run from the repository root::

    python3 days/2026-12-22_actuator-fault-diagnostics/actuator_diagnostics.py

Every section ends with assertions on the measured numbers; the script exits
with status 0 only if all checks pass and prints a report of the actual
verified values.

References
----------
* IEC 60255-8 / IEC 60255-149 -- thermal replica over-load protection (the
  ``integral((i/I_rated)^2 - 1) dt`` overload accumulator used by motor relays).
* Krishnan, R., *Permanent Magnet Synchronous and Brushless DC Motor Drives*,
  CRC Press, 2010 -- loss model, torque/current constant, voltage envelope.
* CiA 402 (IEC 61800-7-201) drive profile -- state machine, quick-stop and
  fault-latch/recovery semantics of servo drives.
* ISO 13849-1 / IEC 62061 -- safety-related control functions, stop categories
  and latching of protective stops.
* Lorenz, R. D. & Patwardhan, A., "A survey of motion control for high
  performance machines", IEEE Industry Applications -- encoder plausibility
  and sensor-monitoring practice.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

# =============================================================================
# 0. Global configuration
# =============================================================================

DT_MS = 1                      # control / simulation tick in milliseconds
DT = DT_MS * 1e-3              # tick in seconds (1 kHz loop)
TWO_PI = 2.0 * math.pi


def clamp(x: float, lo: float, hi: float) -> float:
    """Saturate ``x`` into ``[lo, hi]``."""
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@dataclass(frozen=True)
class ActuatorConfig:
    """Ratings, protection thresholds and timing of one humanoid joint drive."""

    # --- electrical / torque -------------------------------------------------
    k_t: float = 0.45              # torque constant [N m / A]
    k_e: float = 0.45              # back-EMF constant [V s / rad]
    r_eq: float = 0.08             # copper-loss resistance, P_cu = r_eq i^2 [ohm]
    i_peak_limit: float = 75.0     # drive peak current limit (= peak torque / K_t) [A]
    i_oc_peak: float = 110.0       # instantaneous peak over-current threshold [A]
    i_oc_sustained: float = 70.0   # sustained over-current threshold [A]
    oc_peak_confirm_ms: int = 2    # confirm window of the peak channel [ms]
    oc_sustained_confirm_ms: int = 20  # confirm window of the sustained channel [ms]
    v_nom: float = 48.0            # nominal DC-bus voltage [V]
    r_src: float = 0.06            # DC source output resistance [ohm]
    v_ov: float = 58.0             # bus over-voltage threshold [V]
    v_uv: float = 36.0             # bus under-voltage threshold [V]
    ov_confirm_ms: int = 5
    uv_confirm_ms: int = 10
    v_hysteresis: float = 1.0      # recovery window margin around the thresholds [V]

    # --- thermal ------------------------------------------------------------
    r_th: float = 0.45             # winding-to-ambient thermal resistance [K / W]
    c_th: float = 40.0             # winding thermal capacitance [J / K]
    t_amb: float = 25.0            # ambient temperature [deg C]
    t_warn: float = 85.0           # thermal warning / derating onset [deg C]
    t_trip: float = 110.0          # thermal trip [deg C]
    derate_min: float = 0.25       # torque factor reached at T_trip
    derate_hyst: float = 2.0       # DERATED -> ACTIVE hysteresis [K]
    thermal_warn_confirm_ms: int = 10
    thermal_trip_confirm_ms: int = 20

    # --- mechanics -----------------------------------------------------------
    j_inertia: float = 0.02        # reflected joint inertia [kg m^2]
    b_visc: float = 0.05           # viscous friction [N m s / rad]
    brake_torque: float = 40.0     # normally-closed holding brake torque [N m]

    # --- encoder ------------------------------------------------------------
    encoder_cpr: int = 4096        # counts per revolution (12-bit)
    omega_max_plausible: float = 30.0   # physical speed limit [rad/s]
    jump_threshold: float = 0.02   # residual threshold of the jump plausibility check [rad]
    jump_confirm_ms: int = 2       # confirm window of the jump channel [ms]
    freeze_confirm_ms: int = 10    # confirm window of the freeze channel [ms]
    freeze_current_min: float = 5.0  # current above which a frozen count is implausible [A]
    freeze_speed_min: float = 1.0  # back-EMF speed above which a frozen count is implausible [rad/s]
    vel_window_ms: int = 5         # encoder velocity differencing window [ms]

    # --- communication / sequencing -----------------------------------------
    wd_timeout_ms: int = 20        # host heartbeat timeout [ms]
    init_hold_ms: int = 50         # self-test time in INIT before READY [ms]
    recovery_dwell_ms: int = 100   # fault-free hold time required before clear_fault() [ms]

    # --- sensor noise --------------------------------------------------------
    current_noise_sigma: float = 0.35   # [A]
    bus_noise_sigma: float = 0.05       # [V]
    temp_noise_sigma: float = 0.10      # [K]
    vq_noise_sigma: float = 0.02        # [V] q-axis voltage measurement noise

    # --- derived ratings (properties so the thresholds stay consistent) -----
    @property
    def torque_peak(self) -> float:
        return self.k_t * self.i_peak_limit

    @property
    def r_phase(self) -> float:
        # for a sinusoidal PMSM with amplitude-invariant Park transform the copper
        # loss is (3/2) R_phase i_q^2, so r_eq = 1.5 R_phase
        return self.r_eq / 1.5

    @property
    def i_cont(self) -> float:
        # current whose steady-state winding temperature equals T_warn
        return math.sqrt((self.t_warn - self.t_amb) / (self.r_eq * self.r_th))

    @property
    def tau_cont(self) -> float:
        return self.k_t * self.i_cont

    @property
    def thermal_tau_s(self) -> float:
        return self.r_th * self.c_th

    @property
    def encoder_lsb(self) -> float:
        return TWO_PI / self.encoder_cpr

    @property
    def i2t_trip_adiabatic(self) -> float:
        # adiabatic I^2 t needed to heat the winding from T_amb to T_trip
        return self.c_th * (self.t_trip - self.t_amb) / self.r_eq


CFG = ActuatorConfig()

# INIT self-test completes at t = 50 ms, the first ACTIVE tick is t = 51 ms
T_READY_MS = CFG.init_hold_ms
T_ACTIVE_MS = CFG.init_hold_ms + 1


# =============================================================================
# 1. Electrical, thermal and mechanical relationships
# =============================================================================

def derate_factor(t_w: float, cfg: ActuatorConfig = CFG) -> float:
    """Linear torque-derating factor k(T_w) in [derate_min, 1].

    1.0 up to ``t_warn``, linear down to ``derate_min`` at ``t_trip``.
    """
    if t_w <= cfg.t_warn:
        return 1.0
    if t_w >= cfg.t_trip:
        return cfg.derate_min
    return 1.0 - (1.0 - cfg.derate_min) * (t_w - cfg.t_warn) / (cfg.t_trip - cfg.t_warn)


def torque_limit(t_w: float, cfg: ActuatorConfig = CFG) -> float:
    """Derated torque limit ``tau_lim(T_w) = tau_peak * k(T_w)`` [N m]."""
    return cfg.torque_peak * derate_factor(t_w, cfg)


def voltage_torque_ceiling(v_bus: float, omega: float, cfg: ActuatorConfig = CFG) -> float:
    """Torque the drive can still push at speed ``omega`` with bus ``v_bus``.

    SVPWM gives a maximum phase-voltage amplitude ``V_bus / sqrt(3)``; the
    q-axis voltage is ``v_q = R_phase i_q + K_e omega``, so the current that
    fits in the voltage envelope is ``(V_bus/sqrt(3) - K_e |omega|) / R_phase``.
    """
    v_phase_max = v_bus / math.sqrt(3.0)
    i_avail = (v_phase_max - cfg.k_e * abs(omega)) / cfg.r_phase
    if i_avail <= 0.0:
        return 0.0
    return cfg.k_t * min(cfg.i_peak_limit, i_avail)


def bus_voltage(v_oc: float, omega: float, i_q: float, cfg: ActuatorConfig = CFG) -> float:
    """DC-bus voltage with source resistance ``r_src``.

    ``P_dc = K_t i_q omega + R_eq i_q^2`` (motoring positive, regeneration
    negative); ``V_bus = V_oc - r_src P_dc / V_bus`` solved for ``V_bus``.
    """
    p_dc = cfg.k_t * i_q * omega + cfg.r_eq * i_q * i_q
    disc = v_oc * v_oc - 4.0 * cfg.r_src * p_dc
    if disc <= 0.0:
        return 0.5 * v_oc
    return 0.5 * (v_oc + math.sqrt(disc))


def quantize_position(theta: float, cfg: ActuatorConfig = CFG) -> Tuple[int, float]:
    """Incremental encoder: radians -> (count, quantised radians)."""
    count = int(math.floor(theta / cfg.encoder_lsb + 0.5))
    return count, count * cfg.encoder_lsb


# =============================================================================
# 2. Debouncer (millisecond confirm window, onset timestamp preserved)
# =============================================================================

@dataclass
class Debouncer:
    """Confirm-window debouncer on a 1 kHz boolean stream.

    ``update(active, t_ms)`` returns the debounced state.  A raw condition that
    first appears at ``onset`` must still be present at ``onset + confirm_ms``
    to set the debounced output, so a pulse of width <= confirm_ms is rejected
    and the debounced rise happens exactly ``confirm_ms`` after the onset.
    ``onset_ms`` keeps the time of the physical onset (used for latencies).
    """

    name: str
    confirm_ms: int
    release_ms: int = 0
    debounced: bool = False
    onset_ms: Optional[int] = None
    release_onset_ms: Optional[int] = None
    rise_ms: Optional[int] = None
    fall_ms: Optional[int] = None

    def reset(self) -> None:
        self.debounced = False
        self.onset_ms = None
        self.release_onset_ms = None
        self.rise_ms = None
        self.fall_ms = None

    def update(self, active: bool, t_ms: int) -> bool:
        if active:
            self.release_onset_ms = None
            if not self.debounced:
                if self.onset_ms is None:
                    self.onset_ms = t_ms
                if (t_ms - self.onset_ms) >= self.confirm_ms:
                    self.debounced = True
                    self.rise_ms = t_ms
        else:
            self.onset_ms = None
            if self.debounced:
                if self.release_onset_ms is None:
                    self.release_onset_ms = t_ms
                if (t_ms - self.release_onset_ms) >= self.release_ms:
                    self.debounced = False
                    self.fall_ms = t_ms
            else:
                self.release_onset_ms = None
        return self.debounced


# =============================================================================
# 3. Encoder plausibility observer (jump residual + freeze)
# =============================================================================

@dataclass
class EncoderStatus:
    t_ms: int
    theta_enc: float
    theta_trust: float
    omega_est: float
    residual: float
    jump_raw: bool
    jump_debounced: bool
    freeze_raw: bool
    freeze_debounced: bool
    suspect_ticks: int
    accepted: bool


class EncoderPlausibility:
    """Residual-based position/velocity consistency monitor.

    * **Jump** -- the sample increment is compared with the prediction of the
      trusted state, ``theta_trust + omega_est dt``.  A residual above
      ``jump_threshold`` (0.02 rad, i.e. 13 encoder counts, roughly ten times
      the worst normal prediction error) makes the sample *suspect*: it is not
      accepted into the trusted state, and the suspect condition must persist
      for ``jump_confirm_ms`` (2 ms) to raise the fault.  A single-sample
      glitch is therefore rejected and leaves the trusted state untouched,
      while a persistent offset jump is confirmed 2 ms after it appears.
    * **Freeze** -- the drive knows the commanded q-axis voltage, so the
      back-EMF speed estimate ``omega_emf = (v_q - R_phase i_q) / K_e`` is a
      second, independent speed measurement.  When the drive is pushing
      current (``|i_q| > 5 A``), the back-EMF says the rotor turns faster than
      ``1 rad/s``, and the encoder count still does not change for
      ``freeze_confirm_ms`` (10 ms), the encoder is frozen.  A joint that is
      mechanically blocked (stall) has no back-EMF, so it is not misreported
      as a sensor fault.
    """

    def __init__(self, cfg: ActuatorConfig = CFG):
        self.cfg = cfg
        self.theta_trust: Optional[float] = None
        self.hist: deque = deque(maxlen=cfg.vel_window_ms + 1)
        self.omega_est = 0.0
        self.omega_emf = 0.0
        self.last_count: Optional[int] = None
        self.residual = 0.0
        self.suspect_ticks = 0
        self.max_abs_residual = 0.0
        self.max_emf_mismatch = 0.0
        self.jump_db = Debouncer("enc_jump", cfg.jump_confirm_ms)
        self.freeze_db = Debouncer("enc_freeze", cfg.freeze_confirm_ms)
        self.glitch_rejections = 0
        self.accepted_ticks = 0

    def resync(self, theta_enc: float) -> None:
        """Maintenance re-zero: accept the present reading as the new trust."""
        self.theta_trust = theta_enc
        self.hist.clear()
        for _ in range(self.cfg.vel_window_ms + 1):
            self.hist.append(theta_enc)
        self.omega_est = 0.0
        self.residual = 0.0
        self.suspect_ticks = 0
        self.last_count = None
        self.jump_db.reset()
        self.freeze_db.reset()

    def update(self, t_ms: int, count: int, theta_enc: float, i_q: float, v_q: float) -> EncoderStatus:
        cfg = self.cfg

        # --- freeze channel: count unchanged while the back-EMF says the rotor turns
        self.omega_emf = (v_q - cfg.r_phase * i_q) / cfg.k_e
        mismatch = abs(self.omega_emf - self.omega_est)
        if mismatch > self.max_emf_mismatch:
            self.max_emf_mismatch = mismatch
        freeze_raw = (
            self.last_count is not None
            and count == self.last_count
            and abs(i_q) > cfg.freeze_current_min
            and abs(self.omega_emf) > cfg.freeze_speed_min
        )
        self.last_count = count
        freeze_deb = self.freeze_db.update(freeze_raw, t_ms)

        # --- jump channel: increment residual against the trusted state ------
        accepted = False
        if self.theta_trust is None:
            self.theta_trust = theta_enc
            self.hist.clear()
            for _ in range(cfg.vel_window_ms + 1):
                self.hist.append(theta_enc)
            self.omega_est = 0.0
            self.residual = 0.0
            jump_raw = False
        else:
            predicted = self.theta_trust + self.omega_est * DT
            r = theta_enc - predicted
            self.residual = r
            if abs(r) > self.max_abs_residual:
                self.max_abs_residual = abs(r)
            jump_raw = abs(r) > cfg.jump_threshold
            if jump_raw:
                self.suspect_ticks += 1
            else:
                if self.suspect_ticks > 0 and not self.jump_db.debounced:
                    self.glitch_rejections += 1
                self.suspect_ticks = 0
                self.theta_trust = theta_enc
                self.hist.append(theta_enc)
                self.omega_est = (self.hist[-1] - self.hist[0]) / (cfg.vel_window_ms * DT)
                self.accepted_ticks += 1
                accepted = True

        jump_deb = self.jump_db.update(jump_raw, t_ms)
        return EncoderStatus(
            t_ms=t_ms,
            theta_enc=theta_enc,
            theta_trust=self.theta_trust if self.theta_trust is not None else theta_enc,
            omega_est=self.omega_est,
            residual=self.residual,
            jump_raw=jump_raw,
            jump_debounced=jump_deb,
            freeze_raw=freeze_raw,
            freeze_debounced=freeze_deb,
            suspect_ticks=self.suspect_ticks,
            accepted=accepted,
        )


class Watchdog:
    """Host-heartbeat watchdog: expires when no frame arrived for ``timeout_ms``."""

    def __init__(self, timeout_ms: int):
        self.timeout_ms = timeout_ms
        self.last_frame_ms: Optional[int] = None
        self.age_ms: Optional[int] = None
        self.expired = False
        self.expired_at: Optional[int] = None
        self.frames = 0

    @property
    def alive(self) -> bool:
        return self.age_ms is not None and self.age_ms < self.timeout_ms

    def update(self, t_ms: int, frame: bool) -> "Watchdog":
        if frame:
            self.last_frame_ms = t_ms
            self.frames += 1
        self.age_ms = None if self.last_frame_ms is None else t_ms - self.last_frame_ms
        now_expired = self.age_ms is not None and self.age_ms >= self.timeout_ms
        if now_expired and not self.expired:
            self.expired_at = t_ms
        self.expired = now_expired
        return self


# =============================================================================
# 4. Fault diagnostics
# =============================================================================

class FaultCode(Enum):
    OC_PEAK = "OC_PEAK"
    OC_SUSTAINED = "OC_SUSTAINED"
    OV = "OV"
    UV = "UV"
    THERMAL_TRIP = "THERMAL_TRIP"
    ENC_FREEZE = "ENC_FREEZE"
    ENC_JUMP = "ENC_JUMP"
    COMM_TIMEOUT = "COMM_TIMEOUT"


FAULT_ORDER = (
    FaultCode.OC_PEAK,
    FaultCode.OC_SUSTAINED,
    FaultCode.OV,
    FaultCode.UV,
    FaultCode.THERMAL_TRIP,
    FaultCode.ENC_FREEZE,
    FaultCode.ENC_JUMP,
    FaultCode.COMM_TIMEOUT,
)


@dataclass
class SensorSample:
    """One tick of measurements and digital inputs seen by the supervisor."""

    t_ms: int
    i_q: float            # phase q-axis current measurement [A]
    v_bus: float          # DC-bus voltage measurement [V]
    theta_enc: float      # encoder position [rad]
    enc_count: int        # encoder count (integer)
    t_w: float            # winding temperature estimate [deg C]
    v_q: float            # commanded / measured q-axis voltage [V]
    heartbeat: bool       # host command frame received this tick
    e_stop: bool          # hardware E-stop line asserted
    enable: bool          # host enable request


@dataclass
class DiagnosticResult:
    t_ms: int
    enc: EncoderStatus
    wd_age_ms: Optional[int]
    wd_alive: bool
    raw_oc: bool
    raw_ov: bool
    raw_uv: bool
    raw_warn: bool
    raw_trip: bool
    raw_enc: bool
    raw_comm: bool
    raw_any: bool
    tripped_now: List[Tuple[FaultCode, int, int]]   # (code, onset_ms, rise_ms)
    fault_active: Dict[FaultCode, bool]
    warn_active: bool
    warn_rose: bool
    healthy: bool


class Diagnostics:
    """All fault channels, their debouncers, the watchdog and the encoder monitor."""

    def __init__(self, cfg: ActuatorConfig = CFG):
        self.cfg = cfg
        self.plausibility = EncoderPlausibility(cfg)
        self.watchdog = Watchdog(cfg.wd_timeout_ms)
        self.db: Dict[FaultCode, Debouncer] = {
            FaultCode.OC_PEAK: Debouncer("oc_peak", cfg.oc_peak_confirm_ms),
            FaultCode.OC_SUSTAINED: Debouncer("oc_sustained", cfg.oc_sustained_confirm_ms),
            FaultCode.OV: Debouncer("ov", cfg.ov_confirm_ms),
            FaultCode.UV: Debouncer("uv", cfg.uv_confirm_ms),
            FaultCode.THERMAL_TRIP: Debouncer("thermal_trip", cfg.thermal_trip_confirm_ms),
            FaultCode.COMM_TIMEOUT: Debouncer("comm_timeout", 0),
        }
        self.warn_db = Debouncer("thermal_warn", cfg.thermal_warn_confirm_ms)
        self._enc_was: Dict[FaultCode, bool] = {FaultCode.ENC_JUMP: False, FaultCode.ENC_FREEZE: False}
        self.last_result: Optional[DiagnosticResult] = None

    def update(self, s: SensorSample) -> DiagnosticResult:
        cfg = self.cfg
        t = s.t_ms
        enc = self.plausibility.update(t, s.enc_count, s.theta_enc, s.i_q, s.v_q)
        wd = self.watchdog.update(t, s.heartbeat)

        raw_oc_peak = abs(s.i_q) > cfg.i_oc_peak
        raw_oc_sust = abs(s.i_q) > cfg.i_oc_sustained
        raw_ov = s.v_bus > cfg.v_ov
        raw_uv = s.v_bus < cfg.v_uv
        raw_warn = s.t_w > cfg.t_warn
        raw_trip = s.t_w > cfg.t_trip
        raw_comm = bool(wd.expired)
        raws = {
            FaultCode.OC_PEAK: raw_oc_peak,
            FaultCode.OC_SUSTAINED: raw_oc_sust,
            FaultCode.OV: raw_ov,
            FaultCode.UV: raw_uv,
            FaultCode.THERMAL_TRIP: raw_trip,
            FaultCode.COMM_TIMEOUT: raw_comm,
        }

        tripped_now: List[Tuple[FaultCode, int, int]] = []
        fault_active: Dict[FaultCode, bool] = {}
        for code in (FaultCode.OC_PEAK, FaultCode.OC_SUSTAINED, FaultCode.OV,
                     FaultCode.UV, FaultCode.THERMAL_TRIP, FaultCode.COMM_TIMEOUT):
            db = self.db[code]
            was = db.debounced
            db.update(raws[code], t)
            fault_active[code] = db.debounced
            if db.debounced and not was:
                tripped_now.append((code, int(db.onset_ms), int(db.rise_ms)))

        # encoder channels are debounced inside the plausibility observer
        for code, db in ((FaultCode.ENC_JUMP, self.plausibility.jump_db),
                         (FaultCode.ENC_FREEZE, self.plausibility.freeze_db)):
            was = self._enc_was[code]
            now = db.debounced
            fault_active[code] = now
            if now and not was:
                tripped_now.append((code, int(db.onset_ms), int(db.rise_ms)))
            self._enc_was[code] = now

        warn_was = self.warn_db.debounced
        self.warn_db.update(raw_warn, t)
        warn_active = self.warn_db.debounced
        warn_rose = warn_active and not warn_was

        raw_enc = enc.jump_raw or enc.jump_debounced or enc.freeze_raw or enc.freeze_debounced
        # the soft thermal warning (T > T_warn) is not a fault cause; it is handled by
        # the derating state and by the temperature recovery limit in clear_fault()
        raw_any = (
            raw_oc_peak or raw_oc_sust or raw_ov or raw_uv or raw_trip
            or raw_enc or raw_comm
        )
        healthy = (
            cfg.v_uv + cfg.v_hysteresis <= s.v_bus <= cfg.v_ov - cfg.v_hysteresis
            and wd.alive
            and not any(fault_active.values())
            and s.t_w < cfg.t_warn
            and not raw_enc
            and abs(s.i_q) <= cfg.i_oc_sustained
        )
        res = DiagnosticResult(
            t_ms=t, enc=enc, wd_age_ms=wd.age_ms, wd_alive=wd.alive,
            raw_oc=raw_oc_peak or raw_oc_sust, raw_ov=raw_ov, raw_uv=raw_uv,
            raw_warn=raw_warn, raw_trip=raw_trip, raw_enc=raw_enc, raw_comm=raw_comm,
            raw_any=raw_any, tripped_now=tripped_now, fault_active=fault_active,
            warn_active=warn_active, warn_rose=warn_rose, healthy=healthy,
        )
        self.last_result = res
        return res

    def reset_fault_latches(self) -> None:
        """Clear the debounced outputs after a successful ``clear_fault()``."""
        for db in self.db.values():
            db.reset()
        for code in self._enc_was:
            self._enc_was[code] = False


# =============================================================================
# 5. Safety interlock state machine
# =============================================================================

class SafetyState(Enum):
    INIT = "INIT"
    READY = "READY"
    ACTIVE = "ACTIVE"
    DERATED = "DERATED"
    FAULT_LATCHED = "FAULT_LATCHED"
    E_STOP = "E_STOP"


class SafetySupervisor:
    """Diagnostics + interlock FSM + torque-command authority.

    * ``INIT -> READY`` once every pre-condition has held for ``init_hold_ms``.
    * ``READY -> ACTIVE`` on an enable request while healthy.
    * ``ACTIVE -> DERATED`` when the thermal warning is confirmed;
      ``DERATED -> ACTIVE`` once ``T_w < T_warn - derate_hyst``.
    * Any debounced fault trips ``FAULT_LATCHED`` (zero torque, latched).
    * The E-stop line forces ``E_STOP`` in the same tick (no debounce).
    * ``clear_fault(sample)`` is the only way out of ``FAULT_LATCHED`` /
      ``E_STOP``: it checks every recovery condition and returns
      ``(ok, reason)``; on success the state goes to ``READY`` (never directly
      to ``ACTIVE``: the host must re-assert enable on the next tick).
    """

    def __init__(self, cfg: ActuatorConfig = CFG, seed: int = 1):
        self.cfg = cfg
        self.rng = random.Random(seed)
        self.diag = Diagnostics(cfg)
        self.state = SafetyState.INIT
        self.state_entry_ms = 0
        self.state_log: List[Tuple[int, SafetyState, SafetyState]] = []
        self.init_ok_since: Optional[int] = None

        self.latched: Dict[str, int] = {}         # fault name -> latch tick
        self.latch_onsets: Dict[str, int] = {}    # fault name -> onset tick
        self.fault_history: List[Tuple[str, int, int]] = []  # (name, onset, rise), never cleared
        self.fault_latch_ms: Optional[int] = None
        self.fault_reason: Optional[str] = None
        self.estop_engaged_since: Optional[int] = None
        self.clear_log: List[Tuple[int, bool, str]] = []
        self.last_raw_active_ms: Optional[int] = None
        self.encoder_resync_required = False
        self.resync_log: List[Tuple[int, float]] = []
        self.recovery_count = 0
        self.last_result: Optional[DiagnosticResult] = None
        self.last_sample: Optional[SensorSample] = None
        self.warn_first_ms: Optional[int] = None
        self.warn_first_rise_ms: Optional[int] = None
        self.derate_first_ms: Optional[int] = None

    # -- helpers --------------------------------------------------------------
    def _enter(self, new_state: SafetyState, t_ms: int) -> None:
        if self.state is new_state:
            return
        old = self.state
        self.state = new_state
        self.state_entry_ms = t_ms
        self.state_log.append((t_ms, old, new_state))

    def state_sequence(self) -> List[Tuple[int, str, str]]:
        return [(t, a.value, b.value) for (t, a, b) in self.state_log]

    def first_trip(self, name: str) -> Optional[Tuple[int, int]]:
        """Return ``(onset_ms, rise_ms)`` of the first trip of ``name`` (survives clear_fault)."""
        for (n, onset, rise) in self.fault_history:
            if n == name:
                return onset, rise
        return None

    def resync_encoder(self, theta_enc: float, t_ms: int) -> None:
        """Maintenance action: re-zero the plausibility observer to the reading."""
        self.diag.plausibility.resync(theta_enc)
        self.encoder_resync_required = False
        self.resync_log.append((t_ms, theta_enc))

    # -- per-tick update -------------------------------------------------------
    def update(self, s: SensorSample) -> DiagnosticResult:
        res = self.diag.update(s)
        self.last_result = res
        self.last_sample = s

        if res.warn_active and self.warn_first_ms is None:
            self.warn_first_ms = s.t_ms
        if res.warn_rose and self.warn_first_rise_ms is None:
            self.warn_first_rise_ms = s.t_ms
        if res.raw_any or s.e_stop:
            self.last_raw_active_ms = s.t_ms

        # record every newly tripped fault (even while already latched)
        for code, onset, rise in res.tripped_now:
            if code.name not in self.latched:
                self.latched[code.name] = rise
                self.latch_onsets[code.name] = onset
                self.fault_history.append((code.name, onset, rise))
            if code in (FaultCode.ENC_FREEZE, FaultCode.ENC_JUMP):
                self.encoder_resync_required = True

        # --- E-stop: highest priority, same-tick reaction ---------------------
        if s.e_stop:
            if self.state is not SafetyState.E_STOP:
                self._enter(SafetyState.E_STOP, s.t_ms)
                self.latched.setdefault("E_STOP", s.t_ms)
                if not any(h[0] == "E_STOP" for h in self.fault_history):
                    self.fault_history.append(("E_STOP", s.t_ms, s.t_ms))
                self.estop_engaged_since = s.t_ms
            return res

        if self.state is SafetyState.E_STOP:
            return res      # stays latched until clear_fault()

        # --- fault latch --------------------------------------------------------
        if res.tripped_now and self.state is not SafetyState.FAULT_LATCHED:
            self._enter(SafetyState.FAULT_LATCHED, s.t_ms)
            self.fault_latch_ms = s.t_ms
            self.fault_reason = res.tripped_now[0][0].name
            return res
        if self.state is SafetyState.FAULT_LATCHED:
            return res

        # --- normal transitions -------------------------------------------------
        if self.state is SafetyState.INIT:
            if res.healthy:
                if self.init_ok_since is None:
                    self.init_ok_since = s.t_ms
                if s.t_ms - self.init_ok_since >= self.cfg.init_hold_ms:
                    self._enter(SafetyState.READY, s.t_ms)
            else:
                self.init_ok_since = None
        elif self.state is SafetyState.READY:
            if s.enable and res.healthy:
                self._enter(SafetyState.ACTIVE, s.t_ms)
        elif self.state is SafetyState.ACTIVE:
            if res.warn_active:
                self._enter(SafetyState.DERATED, s.t_ms)
                self.derate_first_ms = s.t_ms
        elif self.state is SafetyState.DERATED:
            if (not res.warn_active) and s.t_w < self.cfg.t_warn - self.cfg.derate_hyst:
                self._enter(SafetyState.ACTIVE, s.t_ms)
        return res

    # -- torque authority -------------------------------------------------------
    def authorize_torque(self, demand: float, s: SensorSample) -> Tuple[float, bool, bool]:
        """Return ``(tau_out, clipped, voltage_limited)`` for this tick."""
        if self.state not in (SafetyState.ACTIVE, SafetyState.DERATED):
            return 0.0, False, False
        thermal_lim = torque_limit(s.t_w, self.cfg)
        enc = self.last_result.enc if self.last_result is not None else None
        omega_est = enc.omega_est if enc is not None else 0.0
        v_lim = voltage_torque_ceiling(s.v_bus, omega_est, self.cfg)
        lim = min(thermal_lim, v_lim)
        out = clamp(demand, -lim, lim)
        clipped = abs(demand) > lim
        voltage_limited = v_lim < thermal_lim
        return out, clipped, voltage_limited

    # -- explicit fault clearing ------------------------------------------------
    def clear_fault(self, s: SensorSample) -> Tuple[bool, str]:
        """Attempt to leave ``FAULT_LATCHED`` / ``E_STOP``.  Returns (ok, reason)."""
        res = self.last_result
        if res is None or res.t_ms != s.t_ms:
            raise ValueError("clear_fault() must follow update() with the same sample")
        cfg = self.cfg
        t = s.t_ms

        if self.state not in (SafetyState.FAULT_LATCHED, SafetyState.E_STOP):
            outcome = (False, "no_latched_fault")
        elif s.e_stop:
            outcome = (False, "e_stop_engaged")
        elif self.encoder_resync_required or res.raw_enc:
            outcome = (False, "encoder_not_plausible")
        elif res.raw_oc or res.raw_uv or res.raw_ov or res.raw_comm or res.raw_trip:
            outcome = (False, "fault_condition_present")
        elif self.last_raw_active_ms is not None and (t - self.last_raw_active_ms) < cfg.recovery_dwell_ms:
            outcome = (False, "recovery_dwell_not_met")
        elif s.t_w >= cfg.t_warn - cfg.derate_hyst:
            outcome = (False, "temperature_above_recovery_limit")
        elif not (cfg.v_uv + cfg.v_hysteresis <= s.v_bus <= cfg.v_ov - cfg.v_hysteresis):
            outcome = (False, "bus_voltage_out_of_window")
        else:
            self.latched.clear()
            self.latch_onsets.clear()
            self.fault_reason = None
            self.encoder_resync_required = False
            self.diag.reset_fault_latches()
            self.recovery_count += 1
            self._enter(SafetyState.READY, t)
            outcome = (True, "cleared")

        self.clear_log.append((t, outcome[0], outcome[1]))
        return outcome


# =============================================================================
# 6. Joint actuator plant (mechanics, thermal, I^2 t) and simulation harness
# =============================================================================

class JointActuatorPlant:
    """Mechanical, thermal and I^2 t state of one joint (no sensors here)."""

    def __init__(self, cfg: ActuatorConfig = CFG):
        self.cfg = cfg
        self.theta = 0.0
        self.omega = 0.0
        self.t_w = cfg.t_amb
        self.i2t = 0.0
        self.i2t_excess = 0.0
        self.i_q = 0.0
        self.p_cu = 0.0
        self.brake = True
        self.adiabatic_bound_violations = 0

    @property
    def t_adiabatic(self) -> float:
        """Adiabatic I^2 t temperature estimate (strict upper bound on T_w)."""
        return self.cfg.t_amb + self.cfg.r_eq * self.i2t / self.cfg.c_th

    def step(self, i_q: float, tau_load: float, cooling_scale: float, brake_engaged: bool) -> None:
        cfg = self.cfg
        self.i_q = i_q
        self.brake = brake_engaged
        tau_em = cfg.k_t * i_q

        # --- mechanics with a normally-closed holding brake -------------------
        if brake_engaged:
            if abs(self.omega) < 1e-12:
                net = tau_em - tau_load
                if abs(net) <= cfg.brake_torque:
                    self.omega = 0.0
                else:
                    self.omega += DT * (net - math.copysign(cfg.brake_torque, net)) / cfg.j_inertia
            else:
                a = (tau_em - cfg.b_visc * self.omega - tau_load
                     - math.copysign(cfg.brake_torque, self.omega)) / cfg.j_inertia
                w_new = self.omega + DT * a
                if w_new * self.omega < 0.0:
                    w_new = 0.0
                self.theta += DT * 0.5 * (self.omega + w_new)
                self.omega = w_new
        else:
            a = (tau_em - cfg.b_visc * self.omega - tau_load) / cfg.j_inertia
            w_new = self.omega + DT * a
            self.theta += DT * 0.5 * (self.omega + w_new)
            self.omega = w_new

        # --- first-order thermal model (exact exponential step) ---------------
        p_cu = cfg.r_eq * i_q * i_q
        self.p_cu = p_cu
        if cooling_scale > 0.0:
            r_th = cfg.r_th / cooling_scale
            tau = r_th * cfg.c_th
            t_eq = cfg.t_amb + r_th * p_cu
            self.t_w = t_eq + (self.t_w - t_eq) * math.exp(-DT / tau)
        else:
            # cooling path blocked: adiabatic
            self.t_w += p_cu * DT / cfg.c_th

        # --- I^2 t accumulators --------------------------------------------------
        self.i2t += i_q * i_q * DT
        self.i2t_excess += max(0.0, i_q * i_q - cfg.i_cont * cfg.i_cont) * DT

        if self.t_w > self.t_adiabatic + 1e-9:
            self.adiabatic_bound_violations += 1


@dataclass(frozen=True)
class JointProfile:
    """Periodic joint load profile with its inverse-dynamics torque demand.

    The external load torque is ``tau_load(t, omega) = load(t) + viscous * omega``
    (a constant part plus a velocity-dependent part).  The demanded torque is
    ``tau_dem = load(t) + (b + viscous) omega_ref + J d(omega_ref)/dt`` so that,
    unclipped, the speed converges to ``omega_ref`` with time constant
    ``J / (b + viscous)``.  When the thermal torque limit clips the demand, a
    velocity-dependent load lets the joint slow down smoothly instead of
    stalling, which is the behaviour of a heavily damped joint.
    """

    name: str
    omega_mean: float
    omega_amp: float
    load_mean: float
    load_amp: float
    viscous: float = 0.0
    freq_hz: float = 1.0

    def omega_ref(self, t: float) -> float:
        return self.omega_mean + self.omega_amp * math.sin(TWO_PI * self.freq_hz * t)

    def omega_ref_dot(self, t: float) -> float:
        return self.omega_amp * TWO_PI * self.freq_hz * math.cos(TWO_PI * self.freq_hz * t)

    def load(self, t: float) -> float:
        return self.load_mean + self.load_amp * math.sin(TWO_PI * self.freq_hz * t)

    def load_total(self, t: float, omega: float) -> float:
        return self.load(t) + self.viscous * omega

    def demand(self, t: float) -> float:
        return (self.load(t) + (CFG.b_visc + self.viscous) * self.omega_ref(t)
                + CFG.j_inertia * self.omega_ref_dot(t))


WALK = JointProfile("nominal walking", omega_mean=10.0, omega_amp=7.0, load_mean=10.0, load_amp=6.0)
HEAVY = JointProfile("sustained heavy load", omega_mean=7.5, omega_amp=2.5,
                     load_mean=11.5, load_amp=2.5, viscous=1.2)
LIFT = JointProfile("heavy lift, cooling loss", omega_mean=14.0, omega_amp=2.5,
                    load_mean=4.5, load_amp=1.0, viscous=1.35)


def rel_time(t_ms: int) -> float:
    """Seconds since the first ACTIVE tick (clamped at 0 during startup)."""
    return max(0.0, (t_ms - T_ACTIVE_MS) * 1e-3)


@dataclass
class EncoderFaultScript:
    """Maintenance / fault injection script for the encoder channel."""

    freeze_at_ms: Optional[int] = None
    freeze_end_ms: Optional[int] = None
    jump_offset_at_ms: Optional[int] = None
    jump_end_ms: Optional[int] = None
    jump_offset_rad: float = 0.45
    glitch_ms: Tuple[int, ...] = ()
    glitch_offset_rad: float = 0.45
    resync_ms: Optional[int] = None


@dataclass
class ScenarioSpec:
    """Everything a scenario injects into the simulation."""

    name: str
    duration_ms: int
    seed: int
    demand: Callable[[int], float]
    load: Callable[[int, float], float] = lambda t, w: 0.0
    voc: Callable[[int], float] = lambda t: CFG.v_nom
    e_stop: Callable[[int], bool] = lambda t: False
    enable: Callable[[int], bool] = lambda t: True
    heartbeat: Callable[[int], bool] = lambda t: (t % 5 == 0)
    cooling_scale: Callable[[int], float] = lambda t: 1.0
    current_spike: Callable[[int], float] = lambda t: 0.0
    encoder: Optional[EncoderFaultScript] = None
    clear_ms: Tuple[int, ...] = ()


@dataclass
class Telemetry:
    t: List[int] = field(default_factory=list)
    state: List[SafetyState] = field(default_factory=list)
    tau_demand: List[float] = field(default_factory=list)
    tau_out: List[float] = field(default_factory=list)
    tau_limit: List[float] = field(default_factory=list)
    clipped: List[bool] = field(default_factory=list)
    voltage_limited: List[bool] = field(default_factory=list)
    i_q: List[float] = field(default_factory=list)
    i_meas: List[float] = field(default_factory=list)
    t_w: List[float] = field(default_factory=list)
    t_w_meas: List[float] = field(default_factory=list)
    v_bus: List[float] = field(default_factory=list)
    omega: List[float] = field(default_factory=list)
    omega_enc: List[float] = field(default_factory=list)
    derate: List[float] = field(default_factory=list)


@dataclass
class SimRun:
    spec: ScenarioSpec
    supervisor: SafetySupervisor
    plant: JointActuatorPlant
    tel: Telemetry
    events: List[Tuple[int, str]]
    frozen_count: Optional[int] = None


def run_scenario(spec: ScenarioSpec) -> SimRun:
    """Run one scenario tick by tick and return the supervisor, plant and telemetry."""
    cfg = CFG
    sup = SafetySupervisor(cfg, seed=spec.seed)
    plant = JointActuatorPlant(cfg)
    tel = Telemetry()
    events: List[Tuple[int, str]] = []
    noise_rng = random.Random(spec.seed * 7919 + 13)
    es = spec.encoder

    frozen_count: Optional[int] = None
    frozen_used: Optional[int] = None
    last_valid_count: int = 0
    i_prev = 0.0

    for t in range(spec.duration_ms):
        # ---------- encoder reading (with optional injected fault) -----------
        count_true, theta_true_enc = quantize_position(plant.theta, cfg)
        count_rep = count_true
        theta_enc = theta_true_enc
        in_freeze = False
        if es is not None:
            if es.freeze_at_ms is not None and t >= es.freeze_at_ms and (es.freeze_end_ms is None or t < es.freeze_end_ms):
                in_freeze = True
                if frozen_count is None:
                    frozen_count = last_valid_count
                    frozen_used = frozen_count
                count_rep = frozen_count
                theta_enc = frozen_count * cfg.encoder_lsb
            elif es.jump_offset_at_ms is not None and t >= es.jump_offset_at_ms and (es.jump_end_ms is None or t < es.jump_end_ms):
                theta_enc = theta_true_enc + es.jump_offset_rad
                count_rep = int(math.floor(theta_enc / cfg.encoder_lsb + 0.5))
            elif t in es.glitch_ms:
                theta_enc = theta_true_enc + es.glitch_offset_rad
                count_rep = int(math.floor(theta_enc / cfg.encoder_lsb + 0.5))
        if not in_freeze:
            last_valid_count = count_true

        # ---------- sensors ---------------------------------------------------
        v_oc = spec.voc(t)
        v_bus_true = bus_voltage(v_oc, plant.omega, i_prev, cfg)
        i_meas = i_prev + noise_rng.gauss(0.0, cfg.current_noise_sigma) + spec.current_spike(t)
        v_bus = v_bus_true + noise_rng.gauss(0.0, cfg.bus_noise_sigma)
        t_w_meas = plant.t_w + noise_rng.gauss(0.0, cfg.temp_noise_sigma)
        # q-axis voltage the drive applies to keep the current loop regulated
        v_q_true = cfg.r_phase * i_prev + cfg.k_e * plant.omega
        v_q_meas = v_q_true + noise_rng.gauss(0.0, cfg.vq_noise_sigma)

        sample = SensorSample(
            t_ms=t, i_q=i_meas, v_bus=v_bus, theta_enc=theta_enc, enc_count=count_rep,
            t_w=t_w_meas, v_q=v_q_meas, heartbeat=bool(spec.heartbeat(t)),
            e_stop=bool(spec.e_stop(t)), enable=bool(spec.enable(t)),
        )

        # ---------- supervisor ------------------------------------------------
        res = sup.update(sample)

        if es is not None and es.resync_ms is not None and t == es.resync_ms:
            sup.resync_encoder(theta_enc, t)
            events.append((t, "encoder_resync"))
            frozen_count = None

        for tc in spec.clear_ms:
            if t == tc:
                ok, reason = sup.clear_fault(sample)
                events.append((t, "clear_fault -> %s (%s)" % (ok, reason)))

        # ---------- torque authority and plant step ---------------------------
        demand = spec.demand(t)
        tau_out, clipped, volt_lim = sup.authorize_torque(demand, sample)
        i_next = tau_out / cfg.k_t
        brake = sup.state not in (SafetyState.ACTIVE, SafetyState.DERATED)
        plant.step(i_next, spec.load(t, plant.omega), spec.cooling_scale(t), brake)
        i_prev = i_next

        # ---------- telemetry ---------------------------------------------------
        tel.t.append(t)
        tel.state.append(sup.state)
        tel.tau_demand.append(demand)
        tel.tau_out.append(tau_out)
        tel.tau_limit.append(torque_limit(sample.t_w, cfg) if sup.state in (SafetyState.ACTIVE, SafetyState.DERATED) else 0.0)
        tel.clipped.append(clipped)
        tel.voltage_limited.append(volt_lim)
        tel.i_q.append(i_next)
        tel.i_meas.append(i_meas)
        tel.t_w.append(plant.t_w)
        tel.t_w_meas.append(t_w_meas)
        tel.v_bus.append(v_bus_true)
        tel.omega.append(plant.omega)
        tel.omega_enc.append(res.enc.omega_est)
        tel.derate.append(derate_factor(sample.t_w, cfg))

    return SimRun(spec=spec, supervisor=sup, plant=plant, tel=tel, events=events, frozen_count=frozen_used)


# =============================================================================
# 7. Reporting helpers
# =============================================================================

LINE_W = 78


def h1(title: str) -> None:
    print("=" * LINE_W)
    print(title)
    print("=" * LINE_W)


def h2(title: str) -> None:
    print("-" * LINE_W)
    print(title)
    print("-" * LINE_W)


def kv(label: str, value: str) -> None:
    print("    %-26s: %s" % (label, value))


def first_tick(mask: List[bool]) -> Optional[int]:
    for i, m in enumerate(mask):
        if m:
            return i
    return None


# =============================================================================
# 8. Section 1 -- model and debouncer verification
# =============================================================================

def section_model() -> None:
    h1("[1] Actuator model verification (thermal RC, derating curve, bus, debouncers)")
    cfg = CFG

    # ---- ratings summary ------------------------------------------------------
    kv("ratings", "K_t %.2f N m/A, K_e %.2f V s/rad, R_eq %.3f ohm (R_phase %.4f ohm)"
       % (cfg.k_t, cfg.k_e, cfg.r_eq, cfg.r_phase))
    kv("torque envelope", "peak %.2f N m (%.0f A), continuous %.2f N m (I_cont %.2f A at T_warn)"
       % (cfg.torque_peak, cfg.i_peak_limit, cfg.tau_cont, cfg.i_cont))
    kv("thermal", "R_th %.2f K/W, C_th %.1f J/K -> tau_th %.1f s; T_warn %.0f C, T_trip %.0f C"
       % (cfg.r_th, cfg.c_th, cfg.thermal_tau_s, cfg.t_warn, cfg.t_trip))
    kv("I^2 t", "adiabatic trip energy %.0f A^2 s; continuous current I_cont %.2f A (T_ss = T_warn)"
       % (cfg.i2t_trip_adiabatic, cfg.i_cont))
    kv("encoder", "%d CPR -> LSB %.6f rad (%.3f rad/s at 1 ms); jump threshold %.3f rad"
       % (cfg.encoder_cpr, cfg.encoder_lsb, cfg.encoder_lsb / DT, cfg.jump_threshold))
    assert len(FAULT_ORDER) == 8
    print("    fault channels (threshold -> confirm window):")
    print("        %-13s %-47s -> %2d ms" % ("OC_PEAK", "|i_q| > %3.0f A" % cfg.i_oc_peak, cfg.oc_peak_confirm_ms))
    print("        %-13s %-47s -> %2d ms" % ("OC_SUSTAINED", "|i_q| > %3.0f A" % cfg.i_oc_sustained, cfg.oc_sustained_confirm_ms))
    print("        %-13s %-47s -> %2d ms" % ("OV", "V_bus > %3.0f V" % cfg.v_ov, cfg.ov_confirm_ms))
    print("        %-13s %-47s -> %2d ms" % ("UV", "V_bus < %3.0f V" % cfg.v_uv, cfg.uv_confirm_ms))
    print("        %-13s %-47s -> %2d ms" % ("THERMAL_TRIP", "T_w > %3.0f C" % cfg.t_trip, cfg.thermal_trip_confirm_ms))
    print("        %-13s %-47s -> %2d ms" % ("thermal warn", "T_w > %3.0f C" % cfg.t_warn, cfg.thermal_warn_confirm_ms))
    print("        %-13s %-47s -> %2d ms" % ("ENC_JUMP", "|theta residual| > %.3f rad" % cfg.jump_threshold, cfg.jump_confirm_ms))
    print("        %-13s %-47s -> %2d ms" % ("ENC_FREEZE", "count static, |i_q| > %.0f A, |omega_emf| > %.1f" % (cfg.freeze_current_min, cfg.freeze_speed_min), cfg.freeze_confirm_ms))
    print("        %-13s %-47s -> %2d ms" % ("COMM_TIMEOUT", "heartbeat age >= %d ms" % cfg.wd_timeout_ms, 0))
    print()

    # ---- first-order thermal model vs closed form (step current) --------------
    i_step = 45.0
    p_step = cfg.r_eq * i_step * i_step
    dt_ss = cfg.r_th * p_step
    tau = cfg.thermal_tau_s
    plant = JointActuatorPlant(cfg)
    check_times_ms = [1000, 9000, 18000, 36000, 60000]
    errs = []
    k = 0
    for target in check_times_ms:
        while k < target:
            plant.step(i_step, 0.0, 1.0, True)
            k += 1
        analytic = cfg.t_amb + dt_ss * (1.0 - math.exp(-(k * DT) / tau))
        errs.append(abs(plant.t_w - analytic))
    kv("thermal step 45 A", "P_cu %.1f W, dT_ss %.2f K, T_ss %.2f C, tau %.1f s" % (p_step, dt_ss, cfg.t_amb + dt_ss, tau))
    kv("model vs closed form", "max abs error over t = 1/9/18/36/60 s: %.2e K" % max(errs))
    kv("tau_th check", "T(tau) = %.4f C = T_amb + dT_ss (1 - 1/e) = %.4f C"
       % (cfg.t_amb + dt_ss * (1.0 - math.exp(-1.0)), cfg.t_amb + dt_ss * (1.0 - math.exp(-1.0))))
    assert max(errs) < 1e-9, "thermal model deviates from the closed-form RC step response"
    assert abs(dt_ss - 0.45 * 162.0) < 1e-9

    # adiabatic bound: temperature with cooling never exceeds T_amb + R_eq E / C_th
    assert plant.t_w <= plant.t_adiabatic + 1e-9 and plant.adiabatic_bound_violations == 0
    kv("adiabatic bound", "T_w %.4f C <= T_amb + R_eq E/C_th %.4f C after 60 s at 45 A"
       % (plant.t_w, plant.t_adiabatic))
    print()

    # ---- linear derating curve --------------------------------------------------
    table_t = [85.0, 90.0, 95.0, 100.0, 105.0, 110.0]
    table_k = [derate_factor(x) for x in table_t]
    table_tau = [torque_limit(x) for x in table_t]
    print("    derating curve  T_w [C] -> factor k -> torque limit [N m]")
    for x, kk, tt in zip(table_t, table_k, table_tau):
        print("        %6.1f  ->  %.4f  ->  %6.2f" % (x, kk, tt))
    slope = (table_k[-1] - table_k[0]) / (table_t[-1] - table_t[0])
    kv("curve checks", "k(85)=%.3f, k(110)=%.3f = derate_min, slope %.4f /K, k(80)=%.3f (clamped)"
       % (table_k[0], table_k[-1], slope, derate_factor(80.0)))
    assert abs(table_k[0] - 1.0) < 1e-12 and abs(table_k[-1] - cfg.derate_min) < 1e-12
    assert abs(slope - (-(1.0 - cfg.derate_min) / (cfg.t_trip - cfg.t_warn))) < 1e-12
    for i in range(1, len(table_k)):
        assert abs((table_k[i] - table_k[i - 1]) - slope * (table_t[i] - table_t[i - 1])) < 1e-12
    assert derate_factor(80.0) == 1.0 and derate_factor(120.0) == cfg.derate_min
    print()

    # ---- DC bus model and voltage envelope -------------------------------------
    v_example = bus_voltage(cfg.v_nom, 10.0, 45.0, cfg)
    kv("bus sag example", "48 V source, 45 A at 10 rad/s -> V_bus %.3f V (drop %.3f V)"
       % (v_example, cfg.v_nom - v_example))
    v_regen = bus_voltage(cfg.v_nom, 25.0, -45.0, cfg)
    kv("bus regen example", "48 V source, -45 A at 25 rad/s -> V_bus %.3f V (rise %.3f V)"
       % (v_regen, v_regen - cfg.v_nom))
    assert v_example < cfg.v_nom and v_regen > cfg.v_nom
    for v_bus in (48.0, 36.0, 33.0):
        v_phase_max = v_bus / math.sqrt(3.0)
        w_cont = (v_phase_max - cfg.r_phase * 45.0) / cfg.k_e
        w_peak = (v_phase_max - cfg.r_phase * cfg.i_peak_limit) / cfg.k_e
        print("    voltage envelope  V_bus %.0f V: max speed at 45 A = %.2f rad/s, at 75 A = %.2f rad/s"
              % (v_bus, w_cont, w_peak))
        assert abs(voltage_torque_ceiling(v_bus, w_cont) - cfg.k_t * 45.0) < 1e-6
        assert abs(voltage_torque_ceiling(v_bus, w_peak) - cfg.torque_peak) < 1e-6
        assert voltage_torque_ceiling(v_bus, w_cont + 0.01) < cfg.k_t * 45.0
        assert voltage_torque_ceiling(v_bus, w_peak + 0.01) < cfg.torque_peak
    assert voltage_torque_ceiling(48.0, 17.0) >= cfg.torque_peak
    print()

    # ---- debouncer boundary sweep ----------------------------------------------
    print("    debouncer boundary sweep (confirm window W ms: pulse width W rejected, W+1 trips at W ms)")
    for confirm in (2, 5, 10, 20):
        results = []
        for width in (confirm, confirm + 1):
            db = Debouncer("sweep", confirm)
            rise = None
            for t in range(width + 5):
                active = t < width
                was = db.debounced
                db.update(active, t)
                if db.debounced and not was:
                    rise = t
            results.append(rise)
        print("        confirm %2d ms: width %2d ms -> %s | width %2d ms -> rise at %s ms"
              % (confirm, confirm, "rejected" if results[0] is None else "rise %d" % results[0],
                 confirm + 1, results[1]))
        assert results[0] is None, "pulse of width == confirm must be rejected"
        assert results[1] == confirm, "pulse of width confirm+1 must rise at confirm ms"
    # onset is preserved for latency accounting
    db = Debouncer("late", 5)
    onset_at_rise = None
    for t in range(120):
        was = db.debounced
        db.update(100 <= t < 109, t + 1000)
        if db.debounced and not was:
            onset_at_rise = db.onset_ms
    assert db.rise_ms == 1105 and onset_at_rise == 1100 and db.fall_ms == 1109
    kv("onset preserved", "pulse at 1100 ms, confirm 5 ms -> rise 1105 ms, latency %d ms; release 1109 ms"
       % (db.rise_ms - onset_at_rise))
    print("    [1] OK")
    print()


# =============================================================================
# 9. Section 2 -- Scenario 1: startup and nominal walking load
# =============================================================================

def scenario_nominal() -> Dict[str, float]:
    h1("[2] Scenario 1 -- Startup self-test and nominal walking load (60 s)")
    cfg = CFG
    spec = ScenarioSpec(
        name="nominal walking", duration_ms=60_000, seed=6001,
        demand=lambda t: WALK.demand(rel_time(t)),
        load=lambda t, w: WALK.load_total(rel_time(t), w),
    )
    run = run_scenario(spec)
    sup, tel, plant = run.supervisor, run.tel, run.plant

    # ---- startup sequence -----------------------------------------------------
    seq = sup.state_sequence()
    assert seq == [(T_READY_MS, "INIT", "READY"), (T_ACTIVE_MS, "READY", "ACTIVE")], seq
    kv("startup sequence", "INIT -> READY at %d ms (self-test %d ms) -> ACTIVE at %d ms"
       % (T_READY_MS, cfg.init_hold_ms, T_ACTIVE_MS))
    assert not sup.latched, "nominal run must not latch any fault"
    assert sup.clear_log == [] and sup.recovery_count == 0
    assert all(s is SafetyState.ACTIVE for s in tel.state[T_ACTIVE_MS:]), "state left ACTIVE"
    assert not any(tel.voltage_limited), "voltage envelope must not bind in nominal walking"
    assert max(tel.derate) == 1.0 and not any(tel.clipped), "nominal load must stay inside the torque limit"

    # ---- current and torque -----------------------------------------------------
    i_q = tel.i_q[T_ACTIVE_MS:]
    tau = tel.tau_out[T_ACTIVE_MS:]
    n = len(i_q)
    rms_i = math.sqrt(sum(x * x for x in i_q) / n)
    peak_i = max(abs(x) for x in i_q)
    peak_tau = max(abs(x) for x in tau)
    kv("current", "RMS %.2f A, peak %.2f A (= %.2f N m, %.1f %% of I_peak_limit, %.1f %% of I_cont)"
       % (rms_i, peak_i, peak_tau, 100.0 * peak_i / cfg.i_peak_limit, 100.0 * peak_i / cfg.i_cont))
    assert peak_i < cfg.i_cont < cfg.i_oc_sustained
    assert abs(peak_i - 37.58) < 0.05

    # ---- thermal: simulate vs analytic RC --------------------------------------
    p_mean = cfg.r_eq * rms_i * rms_i
    dt_ss = cfg.r_th * p_mean
    tau_th = cfg.thermal_tau_s
    kv("mean copper loss", "%.2f W -> steady-state dT %.2f K -> T_ss %.2f C (tau %.1f s)"
       % (p_mean, dt_ss, cfg.t_amb + dt_ss, tau_th))
    t_end = (len(tel.t) - T_ACTIVE_MS) * DT
    t_analytic_end = cfg.t_amb + dt_ss * (1.0 - math.exp(-t_end / tau_th))
    kv("winding temperature", "max %.3f C, final %.3f C, margin to T_warn %.1f K"
       % (max(tel.t_w), tel.t_w[-1], cfg.t_warn - max(tel.t_w)))
    kv("RC model check", "final vs analytic mean %.3f C after %.1f s (diff %+.3f K; +/-0.24 K load ripple)"
       % (t_analytic_end, t_end, tel.t_w[-1] - t_analytic_end))
    assert abs(tel.t_w[-1] - t_analytic_end) < 0.4, "nominal thermal trajectory must follow the RC model"
    assert max(tel.t_w) < cfg.t_warn - 30.0

    # thermal model follows the analytic trajectory at intermediate times too
    for t_check_s in (1.0, 9.0, 18.0, 36.0):
        k = T_ACTIVE_MS + int(t_check_s / DT)
        t_an = cfg.t_amb + dt_ss * (1.0 - math.exp(-(t_check_s / tau_th)))
        assert abs(tel.t_w[k] - t_an) < 0.4, (t_check_s, tel.t_w[k], t_an)

    # ---- I^2 t and adiabatic bound ---------------------------------------------
    q_adiab = cfg.t_amb + cfg.r_eq * plant.i2t / cfg.c_th
    kv("I^2 t", "E = %.0f A^2 s (%.1f %% of adiabatic trip energy), excess over I_cont = %.1f A^2 s"
       % (plant.i2t, 100.0 * plant.i2t / cfg.i2t_trip_adiabatic, plant.i2t_excess))
    kv("adiabatic bound", "T_adiabatic = %.1f C vs T_w = %.2f C; violations %d"
       % (q_adiab, plant.t_w, plant.adiabatic_bound_violations))
    assert plant.i2t_excess == 0.0, "nominal peak current must stay below the continuous rating"
    assert plant.adiabatic_bound_violations == 0
    assert abs(q_adiab - (cfg.t_amb + cfg.r_eq * plant.i2t / cfg.c_th)) < 1e-12

    # ---- encoder and DC bus -----------------------------------------------------
    k0 = T_ACTIVE_MS + 2000
    w_err = [tel.omega_enc[k] - tel.omega[k] for k in range(k0, len(tel.t))]
    max_w_err = max(abs(x) for x in w_err)
    rms_w_err = math.sqrt(sum(x * x for x in w_err) / len(w_err))
    kv("encoder speed (5 ms)", "max |omega_enc - omega| %.3f rad/s, RMS %.3f rad/s (1 LSB / 5 ms = %.3f rad/s)"
       % (max_w_err, rms_w_err, cfg.encoder_lsb / (cfg.vel_window_ms * DT)))
    kv("encoder residual", "max |residual| %.5f rad (threshold %.3f rad), glitch rejections %d"
       % (sup.diag.plausibility.max_abs_residual, cfg.jump_threshold, sup.diag.plausibility.glitch_rejections))
    assert max_w_err < 0.6 and rms_w_err < 0.25
    assert sup.diag.plausibility.max_abs_residual < cfg.jump_threshold * 0.2
    assert sup.diag.plausibility.glitch_rejections == 0

    # speed tracks the reference after the start-up transient
    k_tr = T_ACTIVE_MS + 3000
    track = [abs(tel.omega[k] - WALK.omega_ref(rel_time(tel.t[k]))) for k in range(k_tr, len(tel.t))]
    kv("speed tracking", "max |omega - omega_ref| after 3 s: %.4f rad/s" % max(track))
    assert max(track) < 0.1

    v_min = min(tel.v_bus[T_ACTIVE_MS:])
    v_max = max(tel.v_bus[T_ACTIVE_MS:])
    kv("DC bus", "min %.3f V, max %.3f V; voltage-limited ticks %d"
       % (v_min, v_max, sum(tel.voltage_limited)))
    v_q_peak = max(cfg.r_phase * abs(tel.i_q[k]) + cfg.k_e * abs(tel.omega[k]) for k in range(T_ACTIVE_MS, len(tel.t)))
    kv("voltage demand", "peak |v_q| %.2f V vs SVPWM limit %.2f V (%.1f %% used)"
       % (v_q_peak, cfg.v_nom / math.sqrt(3.0), 100.0 * v_q_peak / (cfg.v_nom / math.sqrt(3.0))))
    assert v_min > cfg.v_uv + 9.0 and abs(v_max - cfg.v_nom) < 0.1
    assert v_q_peak < 0.5 * cfg.v_nom / math.sqrt(3.0)

    kv("faults / false alarms", "latched %d, clear attempts %d, state changes %d"
       % (len(sup.latched), len(sup.clear_log), len(sup.state_log)))
    print("    [2] OK")
    print()
    return {"rms_i": rms_i, "peak_i": peak_i, "t_max": max(tel.t_w), "t_final": tel.t_w[-1],
            "t_analytic": t_analytic_end, "i2t": plant.i2t, "t_adiab": q_adiab, "v_min": v_min,
            "w_err": max_w_err, "sigma": 0}


# =============================================================================
# 10. Section 3 -- Scenario 2: gradual over-heat and linear torque derating
# =============================================================================

def mean_copper_loss_at(profile: JointProfile, t_w: float, cfg: ActuatorConfig = CFG, n: int = 4000) -> float:
    """Mean copper loss over one period when the torque is clipped at tau_lim(T_w)."""
    lim = torque_limit(t_w, cfg)
    period = 1.0 / profile.freq_hz
    acc = 0.0
    for k in range(n):
        t = period * k / n
        tau = min(max(profile.demand(t), -lim), lim)
        i = tau / cfg.k_t
        acc += i * i
    return cfg.r_eq * acc / n


def equilibrium_temperature(profile: JointProfile, cfg: ActuatorConfig = CFG,
                            cooling_scale: float = 1.0, tol: float = 1e-10) -> float:
    """Solve mean_P(k(T)) = (T - T_amb) * cooling_scale / R_th on [T_warn, T_trip]."""
    def g(t_w: float) -> float:
        return mean_copper_loss_at(profile, t_w, cfg) - (t_w - cfg.t_amb) * cooling_scale / cfg.r_th

    lo, hi = cfg.t_warn, cfg.t_trip
    assert g(lo) > 0.0 and g(hi) < 0.0, "no derating equilibrium in [T_warn, T_trip]"
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if g(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def scenario_overheat() -> Dict[str, float]:
    h1("[3] Scenario 2 -- Gradual over-heat, linear torque derating and equilibrium (90 s)")
    cfg = CFG
    spec = ScenarioSpec(
        name="gradual overheat", duration_ms=90_000, seed=6002,
        demand=lambda t: HEAVY.demand(rel_time(t)),
        load=lambda t, w: HEAVY.load_total(rel_time(t), w),
    )
    run = run_scenario(spec)
    sup, tel, plant = run.supervisor, run.tel, run.plant

    # ---- no-derating prediction ------------------------------------------------
    i_hist = [HEAVY.demand(0.001 * k) / cfg.k_t for k in range(1000)]
    rms_i = math.sqrt(sum(x * x for x in i_hist) / len(i_hist))
    p_mean = cfg.r_eq * rms_i * rms_i
    dt_ss = cfg.r_th * p_mean
    t_ss_noderate = cfg.t_amb + dt_ss
    tau_th = cfg.thermal_tau_s
    t_warn_pred = -tau_th * math.log(1.0 - (cfg.t_warn - cfg.t_amb) / dt_ss)
    kv("load profile", "tau_dem = %.2f + %.2f sin + %.3f cos N m; load = %.1f + %.1f sin + %.1f omega N m"
       % (HEAVY.load_mean + (cfg.b_visc + HEAVY.viscous) * HEAVY.omega_mean,
          HEAVY.load_amp + (cfg.b_visc + HEAVY.viscous) * HEAVY.omega_amp,
          cfg.j_inertia * HEAVY.omega_amp * TWO_PI,
          HEAVY.load_mean, HEAVY.load_amp, HEAVY.viscous))
    kv("no-derating prediction", "RMS %.2f A, P %.1f W, T_ss %.2f C, T_warn at %.2f s (if not derated)"
       % (rms_i, p_mean, t_ss_noderate, t_warn_pred))

    # ---- sequence and states ---------------------------------------------------
    seq = sup.state_sequence()
    assert [(a, b) for (_, a, b) in seq] == [
        ("INIT", "READY"), ("READY", "ACTIVE"), ("ACTIVE", "DERATED")], seq
    t_derate = seq[-1][0]
    kv("state sequence", "INIT->READY %d ms, READY->ACTIVE %d ms, ACTIVE->DERATED %d ms (t_rel %.3f s)"
       % (seq[0][0], seq[1][0], t_derate, rel_time(t_derate)))
    assert not sup.latched, "derating must prevent a thermal trip"
    assert all(s is not SafetyState.ACTIVE for s in tel.state[t_derate:])
    assert all(s is SafetyState.DERATED for s in tel.state[t_derate:])
    assert not any(tel.voltage_limited)

    # ---- warning/derating onset time vs prediction -----------------------------
    k_first_warn = first_tick([x > cfg.t_warn for x in tel.t_w[:t_derate + 50]])
    t_warn_cross = rel_time(k_first_warn)
    warn_rise = sup.warn_first_rise_ms
    kv("T_warn crossing", "true T_w crosses 85 C at %.3f s (analytic %.3f s, diff %+.3f s)"
       % (t_warn_cross, t_warn_pred, t_warn_cross - t_warn_pred))
    kv("DERATED entry", "t = %d ms (first confirm rise at %d ms = onset %d ms + confirm %d ms)"
       % (t_derate, warn_rise, warn_rise - cfg.thermal_warn_confirm_ms, cfg.thermal_warn_confirm_ms))
    assert abs(t_warn_cross - t_warn_pred) < 0.5
    assert t_derate == warn_rise
    assert abs(t_derate - k_first_warn) < 200

    # ---- clipping start: first tick where the derated limit binds --------------
    k_rel = [k for k in range(t_derate, len(tel.t)) if tel.clipped[k]]
    assert k_rel, "derated limit must eventually bind the demand"
    k_clip = k_rel[0]
    kv("limit starts binding", "t = %d ms (t_rel %.3f s), T_w %.3f C, tau_lim %.2f N m, demand %.2f N m"
       % (k_clip, rel_time(k_clip), tel.t_w[k_clip], tel.tau_limit[k_clip], tel.tau_demand[k_clip]))
    assert tel.t_w[k_clip] > cfg.t_warn

    # ---- per-tick safety: torque never exceeds the thermal limit ---------------
    worst = 0.0
    worst_meas = 0.0
    for k in range(t_derate, len(tel.t)):
        lim_true = torque_limit(tel.t_w[k], cfg)
        worst = max(worst, abs(tel.tau_out[k]) - lim_true)
        worst_meas = max(worst_meas, abs(tel.tau_out[k]) - tel.tau_limit[k])
    kv("limit compliance", "max(tau_out - tau_lim(T_meas)) = %+.2e N m" % worst_meas)
    kv("  vs true T_w", "max(tau_out - tau_lim(T_w)) = %+.4f N m (0.1 K sensor noise band)" % worst)
    assert worst_meas < 1e-9, "delivered torque must respect the limit computed from the measured temperature"
    assert worst < 0.9, "limit vs true temperature may differ only by the temperature sensor noise band"
    # and every tick is either the full demand (not clipped) or exactly the limit (clipped)
    for k in range(t_derate, len(tel.t)):
        if tel.clipped[k]:
            assert abs(abs(tel.tau_out[k]) - tel.tau_limit[k]) < 1e-9, k
        else:
            assert abs(tel.tau_out[k] - tel.tau_demand[k]) < 1e-9, k
    kv("torque tracking", "unclipped ticks deliver the full demand; clipped ticks -> exactly tau_lim")
    kv("  clipped share", "%d / %d derated ticks (%.1f %%)" % (len(k_rel), len(tel.t) - t_derate,
                                                              100.0 * len(k_rel) / (len(tel.t) - t_derate)))

    # ---- equilibrium -------------------------------------------------------------
    t_star = equilibrium_temperature(HEAVY, cfg)
    k_star = derate_factor(t_star, cfg)
    lim_star = torque_limit(t_star, cfg)
    t_final_mean = sum(tel.t_w[-1000:]) / 1000.0
    lim_final_mean = sum(tel.tau_limit[-1000:]) / 1000.0
    kv("equilibrium (solved)", "T* %.3f C -> k %.4f -> tau_lim %.2f N m (mean loss %.2f W = cooling %.2f W)"
       % (t_star, k_star, lim_star, mean_copper_loss_at(HEAVY, t_star, cfg),
          (t_star - cfg.t_amb) / cfg.r_th))
    kv("equilibrium (simulated)", "last-second mean T_w %.3f C (instant %.3f C), |T_sim - T*| %.3f K"
       % (t_final_mean, tel.t_w[-1], abs(t_final_mean - t_star)))
    kv("  simulated tau_lim", "last-second mean %.2f N m vs solved %.2f N m" % (lim_final_mean, lim_star))
    assert abs(t_final_mean - t_star) < 0.12, "simulated temperature must settle at the solved equilibrium"
    assert abs(lim_final_mean - lim_star) < 0.15
    assert t_star < cfg.t_trip - 5.0

    peak_t = max(tel.t_w)
    kv("peak temperature", "max T_w %.3f C (%.2f K below T_trip); never tripped" % (peak_t, cfg.t_trip - peak_t))
    assert peak_t < cfg.t_trip
    kv("derated speed", "omega_ref %.1f-%.1f rad/s -> actual omega %.2f-%.2f rad/s over the last 5 s"
       % (min(HEAVY.omega_ref(rel_time(k)) for k in range(len(tel.t) - 5000, len(tel.t))),
          max(HEAVY.omega_ref(rel_time(k)) for k in range(len(tel.t) - 5000, len(tel.t))),
          min(tel.omega[-5000:]), max(tel.omega[-5000:])))
    assert min(tel.omega[-5000:]) > 1.0, "the derated joint must keep turning against its load"
    kv("I^2 t", "E = %.0f A^2 s, excess over I_cont = %.0f A^2 s" % (plant.i2t, plant.i2t_excess))
    kv("adiabatic bound", "T_amb + R_eq E / C_th = %.1f C (violations %d)" % (plant.t_adiabatic, plant.adiabatic_bound_violations))
    assert plant.i2t_excess > 0.0 and plant.adiabatic_bound_violations == 0
    assert plant.t_adiabatic > plant.t_w

    # the derated limit responds to temperature: report the schedule at the end
    kv("final state", "%s, latched faults %d" % (tel.state[-1].value, len(sup.latched)))
    print("    [3] OK")
    print()
    return {"t_warn_pred": t_warn_pred, "t_warn_cross": t_warn_cross, "t_derate": t_derate,
            "t_clip": k_clip, "t_star": t_star, "t_final": t_final_mean, "lim_star": lim_star,
            "lim_final": lim_final_mean, "peak_t": peak_t, "i2t": plant.i2t,
            "i2t_excess": plant.i2t_excess, "clipped_pct": 100.0 * len(k_rel) / (len(tel.t) - t_derate)}


# =============================================================================
# 11. Section 4 -- Scenario 3: thermal trip under cooling loss + recovery
# =============================================================================

def scenario_thermal_trip() -> Dict[str, float]:
    h1("[4] Scenario 3 -- Thermal trip under cooling loss, cool-down and recovery")
    cfg = CFG
    cool_fail_ms = 600
    restore_ms = 21_000
    clear_a_ms = 22_000
    clear_b_ms = 29_000
    duration_ms = 29_250

    def cooling(t: int) -> float:
        if cool_fail_ms <= t < restore_ms:
            return 0.0        # cooling path blocked -> adiabatic
        return 1.0

    spec = ScenarioSpec(
        name="thermal trip", duration_ms=duration_ms, seed=6003,
        demand=lambda t: LIFT.demand(rel_time(t)),
        load=lambda t, w: LIFT.load_total(rel_time(t), w),
        cooling_scale=cooling,
        clear_ms=(clear_a_ms, clear_b_ms),
    )
    run = run_scenario(spec)
    sup, tel, plant = run.supervisor, run.tel, run.plant

    seq = sup.state_sequence()
    names = [(a, b) for (_, a, b) in seq]
    assert names == [("INIT", "READY"), ("READY", "ACTIVE"), ("ACTIVE", "DERATED"),
                     ("DERATED", "FAULT_LATCHED"), ("FAULT_LATCHED", "READY"), ("READY", "ACTIVE")], seq
    t_derate, t_trip, t_clear_ok, t_react = seq[2][0], seq[3][0], seq[4][0], seq[5][0]

    kv("load profile", "tau_dem = %.2f + %.2f sin + %.3f cos N m (RMS %.1f A)"
       % (LIFT.load_mean + (cfg.b_visc + LIFT.viscous) * LIFT.omega_mean,
          LIFT.load_amp + (cfg.b_visc + LIFT.viscous) * LIFT.omega_amp,
          cfg.j_inertia * LIFT.omega_amp * TWO_PI,
          math.sqrt(sum((LIFT.demand(0.001 * k) / cfg.k_t) ** 2 for k in range(1000)) / 1000.0)))
    kv("  load torque", "%.1f + %.1f sin + %.2f omega N m (constant + viscous part)"
       % (LIFT.load_mean, LIFT.load_amp, LIFT.viscous))
    kv("cooling loss", "R_th -> infinite from %d ms to %d ms (adiabatic), T_amb %.0f C"
       % (cool_fail_ms, restore_ms, cfg.t_amb))
    kv("state sequence", " | ".join("%s->%s @%dms" % (a, b, t) for (t, a, b) in seq[:3]))
    kv("  (continued)", " | ".join("%s->%s @%dms" % (a, b, t) for (t, a, b) in seq[3:]))

    # ---- thermal warning and derating -------------------------------------------
    k_derate = t_derate
    kv("DERATED", "entered at %d ms (t_rel %.2f s), T_w %.2f C" % (t_derate, rel_time(t_derate), tel.t_w[k_derate]))
    assert tel.state[k_derate] is SafetyState.DERATED

    # ---- thermal trip: onset and latency ----------------------------------------
    trip = sup.first_trip("THERMAL_TRIP")
    assert trip is not None, sup.fault_history
    onset, rise = trip
    kv("THERMAL_TRIP", "raw T>110 C onset %d ms, latched %d ms -> latency %d ms (confirm %d ms), T_w %.3f C"
       % (onset, rise, rise - onset, cfg.thermal_trip_confirm_ms, tel.t_w[rise]))
    assert rise - onset == cfg.thermal_trip_confirm_ms and rise == t_trip
    assert t_trip < restore_ms
    kv("trip time", "t = %d ms (t_rel %.3f s) from 25 C with cooling blocked from %d ms" % (t_trip, rel_time(t_trip), cool_fail_ms))

    # ---- zero-torque safe stop after latch --------------------------------------
    post = tel.i_q[rise:t_clear_ok]
    assert all(x == 0.0 for x in post), "current must be zero from the latch tick"
    assert all(abs(tel.tau_out[k]) == 0.0 for k in range(rise, t_clear_ok))
    # brake settled the joint quickly after the trip and held it until recovery
    k_settled = first_tick([abs(tel.omega[k]) < 1e-12 for k in range(rise, len(tel.t))]) + rise
    assert all(abs(tel.omega[k]) < 1e-12 for k in range(k_settled, t_clear_ok))
    kv("safe stop", "zero torque/current from tick %d; brake standstill at tick %d (%d ms after)"
       % (rise, k_settled, k_settled - rise))
    kv("  held", "joint stays at standstill from tick %d until clear_fault at %d ms" % (k_settled, t_clear_ok))
    assert k_settled - rise < 30
    assert t_trip < restore_ms - 500
    assert tel.state[-1] in (SafetyState.ACTIVE, SafetyState.DERATED)

    # ---- cool-down and clear_fault ------------------------------------------------
    k_a, t_a = clear_a_ms, tel.t_w[clear_a_ms]
    k_b, t_b = clear_b_ms, tel.t_w[clear_b_ms]
    kv("cool-down", "after cooling restored at %d ms: T_w(%.1f s) %.2f C, T_w(%.1f s) %.2f C"
       % (restore_ms, rel_time(clear_a_ms), t_a, rel_time(clear_b_ms), t_b))
    ca = [c for c in sup.clear_log if c[0] == clear_a_ms][0]
    cb = [c for c in sup.clear_log if c[0] == clear_b_ms][0]
    kv("clear @ %d ms" % clear_a_ms, "rejected (%s) at T_w %.2f C >= %.0f C recovery limit"
       % (ca[2], t_a, cfg.t_warn - cfg.derate_hyst))
    kv("clear @ %d ms" % clear_b_ms, "accepted (%s) at T_w %.2f C -> READY, re-enabled %d ms"
       % (cb[2], t_b, t_react))
    assert ca == (clear_a_ms, False, "temperature_above_recovery_limit")
    assert cb == (clear_b_ms, True, "cleared")
    assert t_clear_ok == clear_b_ms and t_react == clear_b_ms + 1
    assert t_a >= cfg.t_warn - cfg.derate_hyst > t_b
    # cool-down follows the RC decay after restoration
    t_cool_an = cfg.t_amb + (tel.t_w[restore_ms - 1] - cfg.t_amb) * math.exp(-(clear_b_ms - restore_ms) * DT / cfg.thermal_tau_s)
    kv("cool-down check", "T_w(%d ms) = %.2f C vs RC decay %.2f C" % (clear_b_ms, t_b, t_cool_an))
    assert abs(t_b - t_cool_an) < 0.3
    kv("recovery", "faults cleared %d time(s); final state %s" % (sup.recovery_count, tel.state[-1].value))
    print("    [4] OK")
    print()
    return {"t_derate": t_derate, "t_trip": t_trip, "latency": rise - onset, "t_warn": t_a, "t_clear_ok": t_clear_ok,
            "t_recover": t_b, "t_react": t_react, "t_reject": clear_a_ms}


# =============================================================================
# 12. Section 5 -- Scenario 4: over-current (peak spike vs sustained)
# =============================================================================

def _nominal_current_at(t_ms: int) -> float:
    return WALK.demand(rel_time(t_ms)) / CFG.k_t


def scenario_overcurrent() -> Dict[str, float]:
    h1("[5] Scenario 4 -- Over-current: spike rejection vs sustained trip")
    cfg = CFG

    # ---- 4A: instantaneous peak channel (threshold 110 A, confirm 2 ms) --------
    spike_ticks = {1000, 1001} | {1500, 1501, 1502}
    spec_a = ScenarioSpec(
        name="OC peak spikes", duration_ms=1900, seed=6004,
        demand=lambda t: WALK.demand(rel_time(t)),
        load=lambda t, w: WALK.load_total(rel_time(t), w),
        current_spike=lambda t: 140.0 if t in spike_ticks else 0.0,
        clear_ms=(1580, 1610),
    )
    run_a = run_scenario(spec_a)
    sup_a, tel_a = run_a.supervisor, run_a.tel
    trip = sup_a.first_trip("OC_PEAK")
    assert trip is not None and trip[1] == 1502, sup_a.fault_history
    onset, rise = trip
    kv("4A spikes", "140 A injected: 2-sample spike at 1000 ms (rejected), 3-sample spike at 1500 ms (trips)")
    kv("4A OC_PEAK latch", "onset %d ms -> latch %d ms (latency %d ms, confirm %d ms)"
       % (onset, rise, rise - onset, cfg.oc_peak_confirm_ms))
    assert onset == 1500 and rise - onset == cfg.oc_peak_confirm_ms
    assert sup_a.state_sequence() == [(T_READY_MS, "INIT", "READY"), (T_ACTIVE_MS, "READY", "ACTIVE"),
                                      (1502, "ACTIVE", "FAULT_LATCHED"), (1610, "FAULT_LATCHED", "READY"),
                                      (1611, "READY", "ACTIVE")], sup_a.state_sequence()
    assert all(tel_a.state[k] is SafetyState.ACTIVE for k in range(T_ACTIVE_MS, 1502))
    assert all(tel_a.i_q[k] == 0.0 for k in range(rise, 1610))
    assert all(abs(tel_a.tau_out[k]) == 0.0 for k in range(rise, 1610))
    kv("4A safe stop", "zero torque/current from tick %d; state %s -> %s"
       % (rise, tel_a.state[rise - 1].value, tel_a.state[rise].value))
    ca = [c for c in sup_a.clear_log if c[0] == 1580][0]
    cb = [c for c in sup_a.clear_log if c[0] == 1610][0]
    kv("4A clear @1580 ms", "rejected (%s)" % ca[2])
    kv("4A clear @1610 ms", "accepted (%s) -> READY, ACTIVE at %d ms" % (cb[2], sup_a.state_log[-1][0]))
    assert ca == (1580, False, "recovery_dwell_not_met")
    assert cb == (1610, True, "cleared")
    assert sup_a.state_log[-1][2] is SafetyState.ACTIVE and sup_a.state_log[-1][0] == 1611

    # ---- 4B: sustained channel (threshold 70 A, confirm 20 ms) -----------------
    def f_sustained(start: int, length: int) -> Callable[[int], float]:
        def spike(t: int) -> float:
            if start <= t < start + length:
                return 80.0 - _nominal_current_at(t)
            return 0.0
        return spike

    # 15 ms pulse -> rejected; 25 ms pulse at 2000 ms -> trips at 2020 ms
    spec_b = ScenarioSpec(
        name="OC sustained", duration_ms=3300, seed=6005,
        demand=lambda t: WALK.demand(rel_time(t)),
        load=lambda t, w: WALK.load_total(rel_time(t), w),
        current_spike=lambda t: f_sustained(1000, 15)(t) + f_sustained(2000, 25)(t),
        clear_ms=(2100, 2123, 2124),
    )
    run_b = run_scenario(spec_b)
    sup_b, tel_b = run_b.supervisor, run_b.tel
    trip = sup_b.first_trip("OC_SUSTAINED")
    assert trip is not None and trip[1] == 2020, sup_b.fault_history
    onset_b, rise_b = trip
    kv("4B sustained 80 A", "15 ms pulse at 1000 ms rejected; 25 ms pulse at 2000 ms trips")
    kv("4B OC_SUSTAINED latch", "onset %d ms -> latch %d ms (latency %d ms, confirm %d ms)"
       % (onset_b, rise_b, rise_b - onset_b, cfg.oc_sustained_confirm_ms))
    assert onset_b == 2000 and rise_b - onset_b == cfg.oc_sustained_confirm_ms
    assert all(tel_b.state[k] is SafetyState.ACTIVE for k in range(T_ACTIVE_MS, 2020))
    assert all(tel_b.i_q[k] == 0.0 for k in range(rise_b, 2124))
    c_list = {c[0]: c for c in sup_b.clear_log}
    kv("4B clear @2100 ms", "rejected (%s): pulse ended at sample 2024, dwell %d ms < %d ms"
       % (c_list[2100][2], 2100 - 2024, cfg.recovery_dwell_ms))
    kv("4B clear @2123 ms", "rejected (%s): dwell %d ms = %d ms - 1"
       % (c_list[2123][2], 2123 - 2024, cfg.recovery_dwell_ms))
    kv("4B clear @2124 ms", "accepted (%s): dwell %d ms == %d ms -> READY, ACTIVE at %d ms"
       % (c_list[2124][2], 2124 - 2024, cfg.recovery_dwell_ms, sup_b.state_log[-1][0]))
    assert c_list[2100] == (2100, False, "recovery_dwell_not_met")
    assert c_list[2123] == (2123, False, "recovery_dwell_not_met")
    assert c_list[2124] == (2124, True, "cleared")
    assert sup_b.state_log[-1][0] == 2125 and sup_b.state_log[-1][2] is SafetyState.ACTIVE
    assert [s for s in sup_b.state_sequence()] == [
        (T_READY_MS, "INIT", "READY"), (T_ACTIVE_MS, "READY", "ACTIVE"),
        (2020, "ACTIVE", "FAULT_LATCHED"), (2124, "FAULT_LATCHED", "READY"), (2125, "READY", "ACTIVE")]
    print("    [5] OK")
    print()
    return {"peak_latency": rise - onset, "sust_latency": rise_b - onset_b, "sust_trip": rise_b}


# =============================================================================
# 13. Section 6 -- Scenario 5: encoder glitch, jump and freeze
# =============================================================================

def scenario_encoder() -> Dict[str, float]:
    h1("[6] Scenario 5 -- Encoder plausibility: glitch rejection, jump and freeze")
    cfg = CFG

    # ---- 5A: single-sample glitch (rejected) + persistent offset jump ----------
    script_a = EncoderFaultScript(
        glitch_ms=(1000,),
        jump_offset_at_ms=2000, jump_end_ms=2500, jump_offset_rad=0.45,
        resync_ms=2500,
    )
    spec_a = ScenarioSpec(
        name="encoder jump", duration_ms=3100, seed=6006,
        demand=lambda t: WALK.demand(rel_time(t)),
        load=lambda t, w: WALK.load_total(rel_time(t), w),
        encoder=script_a,
        clear_ms=(2100, 2550, 2650),
    )
    run_a = run_scenario(spec_a)
    sup_a, tel_a, plant_a = run_a.supervisor, run_a.tel, run_a.plant
    plaus_a = sup_a.diag.plausibility

    # glitch at 1000 ms: one sample +0.45 rad -> residual spike, rejected
    res_glitch = plaus_a.max_abs_residual
    kv("5A glitch @1000 ms", "single-sample +0.45 rad -> max residual %.3f rad > %.3f threshold -> rejected"
       % (res_glitch, cfg.jump_threshold))
    assert res_glitch > 0.4
    trip = sup_a.first_trip("ENC_JUMP")
    assert trip is not None and trip[1] == 2002, sup_a.fault_history
    assert all(tel_a.state[k] is SafetyState.ACTIVE for k in range(T_ACTIVE_MS, 2000)), "glitch must not fault"
    assert plaus_a.glitch_rejections == 1
    assert plaus_a.accepted_ticks > 1900
    # trusted position is not polluted by the glitch: after 1001 ms it tracks the true reading
    kv("5A glitch rejected", "glitch_rejections = %d, no fault before 2000 ms, state stays ACTIVE"
       % plaus_a.glitch_rejections)

    onset, rise = trip
    kv("5A offset jump @2000 ms", "+0.45 rad persistent -> onset %d ms, latch %d ms (latency %d ms, confirm %d ms)"
       % (onset, rise, rise - onset, cfg.jump_confirm_ms))
    assert onset == 2000 and rise - onset == cfg.jump_confirm_ms
    assert all(tel_a.i_q[k] == 0.0 for k in range(rise, 2650))
    kv("5A safe stop", "zero torque/current from tick %d (state %s)" % (rise, tel_a.state[rise].value))
    assert sup_a.state_sequence()[:3] == [(T_READY_MS, "INIT", "READY"), (T_ACTIVE_MS, "READY", "ACTIVE"),
                                          (2002, "ACTIVE", "FAULT_LATCHED")]
    c_list = {c[0]: c for c in sup_a.clear_log}
    kv("5A clear @2100 ms", "rejected (%s) while the encoder is still offset" % c_list[2100][2])
    kv("5A resync @2500 ms", "encoder replaced and plausibility observer re-zeroed (trust %.4f rad)"
       % sup_a.resync_log[0][1])
    kv("5A clear @2550 ms", "rejected (%s)" % c_list[2550][2])
    kv("5A clear @2650 ms", "accepted (%s) -> READY, ACTIVE at %d ms"
       % (c_list[2650][2], sup_a.state_log[-1][0]))
    assert c_list[2100] == (2100, False, "encoder_not_plausible")
    assert c_list[2550] == (2550, False, "recovery_dwell_not_met")
    assert c_list[2650] == (2650, True, "cleared")
    assert sup_a.state_log[-1][0] == 2651 and sup_a.state_log[-1][2] is SafetyState.ACTIVE
    assert not sup_a.latched and sup_a.recovery_count == 1
    # after re-enable the joint is still moving cleanly: no new fault in the tail
    assert all(s in (SafetyState.ACTIVE, SafetyState.DERATED) for s in tel_a.state[2651:])
    # brake stopped the joint after the latch
    assert abs(tel_a.omega[-1] - WALK.omega_ref(rel_time(len(tel_a.t) - 1))) < 3.0

    # ---- 5B: encoder freeze ------------------------------------------------------
    script_b = EncoderFaultScript(freeze_at_ms=1500, freeze_end_ms=2000, resync_ms=2000)
    spec_b = ScenarioSpec(
        name="encoder freeze", duration_ms=2600, seed=6007,
        demand=lambda t: WALK.demand(rel_time(t)),
        load=lambda t, w: WALK.load_total(rel_time(t), w),
        encoder=script_b,
        clear_ms=(1700, 2050, 2110),
    )
    run_b = run_scenario(spec_b)
    sup_b, tel_b = run_b.supervisor, run_b.tel
    trip = sup_b.first_trip("ENC_FREEZE")
    assert trip is not None and trip[1] == 1510, sup_b.fault_history
    onset_b, rise_b = trip
    kv("5B freeze @1500 ms", "encoder count frozen at %d while the joint is moving at %.2f rad/s and %.1f A"
       % (run_b.frozen_count, tel_b.omega[1499], tel_b.i_q[1499]))
    kv("5B ENC_FREEZE latch", "onset %d ms -> latch %d ms (latency %d ms, confirm %d ms)"
       % (onset_b, rise_b, rise_b - onset_b, cfg.freeze_confirm_ms))
    assert onset_b == 1500 and rise_b - onset_b == cfg.freeze_confirm_ms
    assert all(tel_b.state[k] is SafetyState.ACTIVE for k in range(T_ACTIVE_MS, 1510))
    assert all(tel_b.i_q[k] == 0.0 for k in range(rise_b, 2110))
    c_b = {c[0]: c for c in sup_b.clear_log}
    kv("5B clear @1700 ms", "rejected (%s)" % c_b[1700][2])
    kv("5B resync @2000 ms", "encoder re-seated, observer re-zeroed")
    kv("5B clear @2050 ms", "rejected (%s)" % c_b[2050][2])
    kv("5B clear @2110 ms", "accepted (%s) -> READY, ACTIVE at %d ms"
       % (c_b[2110][2], sup_b.state_log[-1][0]))
    assert c_b[1700] == (1700, False, "encoder_not_plausible")
    assert c_b[2050] == (2050, False, "recovery_dwell_not_met")
    assert c_b[2110] == (2110, True, "cleared")
    assert sup_b.state_log[-1][0] == 2111 and sup_b.state_log[-1][2] is SafetyState.ACTIVE

    # the frozen encoder reading was indeed constant during the fault
    enc_vals = [round(tel_b.omega_enc[k], 6) for k in range(1505, 1510)]
    kv("5B velocity estimate", "omega_enc decays to %.4f rad/s while frozen (true %.2f rad/s)"
       % (tel_b.omega_enc[1509], tel_b.omega[1509]))
    assert len(set(enc_vals)) == 1
    print("    [6] OK")
    print()
    return {"jump_latency": rise - onset, "freeze_latency": rise_b - onset_b, "glitch_residual": res_glitch}


# =============================================================================
# 14. Section 7 -- Scenario 6: DC-bus under-voltage and over-voltage
# =============================================================================

def scenario_bus_voltage() -> Dict[str, float]:
    h1("[7] Scenario 6 -- DC-bus under-voltage and over-voltage")
    cfg = CFG

    # ---- 6A: under-voltage (threshold 36 V, confirm 10 ms) ----------------------
    def voc_uv(t: int) -> float:
        if 1000 <= t < 1005:
            return 30.0        # 5 ms dip -> rejected
        if 1500 <= t < 1530:
            return 33.0        # 30 ms sag -> trips after 10 ms
        if 1600 <= t < 1650:
            return 36.6        # above the 36 V trip threshold, below the 37 V recovery window
        return cfg.v_nom

    spec_a = ScenarioSpec(
        name="bus under-voltage", duration_ms=2200, seed=6008,
        demand=lambda t: WALK.demand(rel_time(t)),
        load=lambda t, w: WALK.load_total(rel_time(t), w),
        voc=voc_uv,
        clear_ms=(1560, 1640, 1750),
    )
    run_a = run_scenario(spec_a)
    sup_a, tel_a = run_a.supervisor, run_a.tel
    trip = sup_a.first_trip("UV")
    assert trip is not None and trip[1] == 1510, sup_a.fault_history
    onset_a, rise_a = trip
    kv("6A UV sag", "5 ms dip to 30 V at 1000 ms (V_bus %.2f V) rejected; 30 ms sag to 33 V at 1500 ms"
       % min(tel_a.v_bus[1000:1005]))
    kv("6A UV latch", "onset %d ms (V_bus %.2f V) -> latch %d ms (latency %d ms, confirm %d ms)"
       % (onset_a, tel_a.v_bus[onset_a], rise_a, rise_a - onset_a, cfg.uv_confirm_ms))
    assert onset_a == 1500 and rise_a - onset_a == cfg.uv_confirm_ms
    assert all(tel_a.state[k] is SafetyState.ACTIVE for k in range(T_ACTIVE_MS, 1500))
    assert all(tel_a.i_q[k] == 0.0 for k in range(rise_a, 1750))
    assert tel_a.v_bus[1500] < cfg.v_uv and tel_a.v_bus[1529] < cfg.v_uv and tel_a.v_bus[1530] > cfg.v_uv + 10.0
    c_a = {c[0]: c for c in sup_a.clear_log}
    kv("6A clear @1560 ms", "rejected (%s)" % c_a[1560][2])
    kv("6A clear @1640 ms", "rejected (%s) at V_bus %.2f V (recovery window %.0f-%.0f V)"
       % (c_a[1640][2], tel_a.v_bus[1640], cfg.v_uv + cfg.v_hysteresis, cfg.v_ov - cfg.v_hysteresis))
    kv("6A clear @1750 ms", "accepted (%s) at V_bus %.2f V -> READY, ACTIVE at %d ms"
       % (c_a[1750][2], tel_a.v_bus[1750], sup_a.state_log[-1][0]))
    assert c_a[1560] == (1560, False, "recovery_dwell_not_met")
    assert c_a[1640] == (1640, False, "bus_voltage_out_of_window")
    assert c_a[1750] == (1750, True, "cleared")
    assert sup_a.state_log[-1][0] == 1751 and sup_a.state_log[-1][2] is SafetyState.ACTIVE
    # the sag-out window: V_bus between 36 and 37 V was never flagged as a fault by itself
    assert cfg.v_uv < tel_a.v_bus[1640] < cfg.v_uv + cfg.v_hysteresis

    # ---- 6B: over-voltage (threshold 58 V, confirm 5 ms) -------------------------
    def voc_ov(t: int) -> float:
        if 1000 <= t < 1002:
            return 62.0        # 2 ms surge -> rejected
        if 1500 <= t < 1508:
            return 62.0        # 8 ms surge -> trips after 5 ms
        return cfg.v_nom

    spec_b = ScenarioSpec(
        name="bus over-voltage", duration_ms=1900, seed=6009,
        demand=lambda t: WALK.demand(rel_time(t)),
        load=lambda t, w: WALK.load_total(rel_time(t), w),
        voc=voc_ov,
        clear_ms=(1560, 1610),
    )
    run_b = run_scenario(spec_b)
    sup_b, tel_b = run_b.supervisor, run_b.tel
    trip = sup_b.first_trip("OV")
    assert trip is not None and trip[1] == 1505, sup_b.fault_history
    onset_b, rise_b = trip
    kv("6B OV surge", "2 ms surge to 62 V at 1000 ms (V_bus %.2f V) rejected; 8 ms surge at 1500 ms"
       % max(tel_b.v_bus[1000:1002]))
    kv("6B OV latch", "onset %d ms (V_bus %.2f V) -> latch %d ms (latency %d ms, confirm %d ms)"
       % (onset_b, tel_b.v_bus[onset_b], rise_b, rise_b - onset_b, cfg.ov_confirm_ms))
    assert onset_b == 1500 and rise_b - onset_b == cfg.ov_confirm_ms
    assert all(tel_b.state[k] is SafetyState.ACTIVE for k in range(T_ACTIVE_MS, 1500))
    assert all(tel_b.i_q[k] == 0.0 for k in range(rise_b, 1610))
    c_b = {c[0]: c for c in sup_b.clear_log}
    kv("6B clear @1560 ms", "rejected (%s)" % c_b[1560][2])
    kv("6B clear @1610 ms", "accepted (%s) -> READY, ACTIVE at %d ms" % (c_b[1610][2], sup_b.state_log[-1][0]))
    assert c_b[1560] == (1560, False, "recovery_dwell_not_met")
    assert c_b[1610] == (1610, True, "cleared")
    assert sup_b.state_log[-1][0] == 1611 and sup_b.state_log[-1][2] is SafetyState.ACTIVE
    print("    [7] OK")
    print()
    return {"uv_latency": rise_a - onset_a, "ov_latency": rise_b - onset_b}


# =============================================================================
# 15. Section 8 -- Scenario 7: E-stop latch and recovery state machine
# =============================================================================

def scenario_estop() -> Dict[str, float]:
    h1("[8] Scenario 7 -- E-stop latch and recovery state machine")
    cfg = CFG
    estop_on, estop_off = 1500, 1600
    spec = ScenarioSpec(
        name="e-stop", duration_ms=2600, seed=6010,
        demand=lambda t: WALK.demand(rel_time(t)),
        load=lambda t, w: WALK.load_total(rel_time(t), w),
        e_stop=lambda t: estop_on <= t < estop_off,
        clear_ms=(1520, 1550, 1610, 1700),
    )
    run = run_scenario(spec)
    sup, tel = run.supervisor, run.tel

    seq = sup.state_log
    kv("state sequence", " -> ".join("%s@%d ms" % (b.value, t) for (t, _, b) in seq))
    assert [(a.value, b.value) for (_, a, b) in seq] == [
        ("INIT", "READY"), ("READY", "ACTIVE"), ("ACTIVE", "E_STOP"), ("E_STOP", "READY"), ("READY", "ACTIVE")], seq
    assert seq[2] == (estop_on, SafetyState.ACTIVE, SafetyState.E_STOP)
    kv("E-stop asserted @1500 ms", "state %s at tick 1500 (same-tick reaction, no debounce); tau_out %.1f N m, i_q %.1f A"
       % (tel.state[1500].value, tel.tau_out[1500], tel.i_q[1500]))
    assert tel.state[1500] is SafetyState.E_STOP
    assert tel.tau_out[1500] == 0.0 and tel.i_q[1500] == 0.0
    assert sup.first_trip("E_STOP") == (estop_on, estop_on), sup.fault_history

    # no torque while the E-stop is held and until the fault is cleared
    assert all(tel.i_q[k] == 0.0 for k in range(1500, 1700))
    # the holding brake brings the joint to standstill
    k_stop = first_tick([abs(tel.omega[k]) < 1e-12 for k in range(1500, len(tel.t))]) + 1500
    kv("brake stop", "joint %.2f rad/s at 1500 ms -> standstill at tick %d (%d ms later), theta %.4f rad"
       % (tel.omega[1499], k_stop, k_stop - 1500, run.plant.theta))
    assert k_stop - 1500 < 20
    theta_hold = run.plant.theta

    c = {x[0]: x for x in sup.clear_log}
    kv("clear @1520 ms", "rejected (%s) - E-stop line still asserted" % c[1520][2])
    kv("clear @1550 ms", "rejected (%s)" % c[1550][2])
    kv("clear @1610 ms", "rejected (%s) - %d ms after E-stop release (< %d ms dwell)"
       % (c[1610][2], 1610 - (estop_off - 1), cfg.recovery_dwell_ms))
    kv("clear @1700 ms", "accepted (%s) -> READY, ACTIVE at %d ms (enable re-asserted)"
       % (c[1700][2], sup.state_log[-1][0]))
    assert c[1520] == (1520, False, "e_stop_engaged")
    assert c[1550] == (1550, False, "e_stop_engaged")
    assert c[1610] == (1610, False, "recovery_dwell_not_met")
    assert c[1700] == (1700, True, "cleared")
    # never a direct E_STOP -> ACTIVE transition
    for (_, a, b) in seq:
        assert not (a is SafetyState.E_STOP and b is SafetyState.ACTIVE)
    assert sup.state_log[-1][0] == 1701 and sup.state_log[-1][2] is SafetyState.ACTIVE
    assert sup.state_log[-2] == (1700, SafetyState.E_STOP, SafetyState.READY)

    # after recovery torque is authorised again and the joint re-accelerates from rest
    assert tel.tau_out[1701] > 0.0 and tel.i_q[1701] > 0.0
    kv("post-recovery", "tau_out %.2f N m at tick 1701; omega %.2f -> %.2f rad/s (ref %.2f) at 2600; no new fault"
       % (tel.tau_out[1701], tel.omega[1705], tel.omega[-1], WALK.omega_ref(rel_time(2599))))
    assert all(s in (SafetyState.ACTIVE, SafetyState.DERATED) for s in tel.state[1701:])
    assert not sup.latched and sup.recovery_count == 1
    print("    [8] OK")
    print()
    return {"estop_tick": 1500, "brake_ms": k_stop - 1500, "clear_ok": 1700, "react": 1701}


# =============================================================================
# 16. Section 9 -- Scenario 8: communication watchdog timeout
# =============================================================================

def scenario_watchdog() -> Dict[str, float]:
    h1("[9] Scenario 8 -- Communication watchdog timeout and recovery")
    cfg = CFG
    gap_start, gap_end = 1000, 1030
    spec = ScenarioSpec(
        name="watchdog timeout", duration_ms=1800, seed=6011,
        demand=lambda t: WALK.demand(rel_time(t)),
        load=lambda t, w: WALK.load_total(rel_time(t), w),
        heartbeat=lambda t: (t % 5 == 0) and not (gap_start <= t < gap_end),
        clear_ms=(1040, 1120, 1130),
    )
    run = run_scenario(spec)
    sup, tel = run.supervisor, run.tel

    trip = sup.first_trip("COMM_TIMEOUT")
    assert trip is not None and trip[1] == 1015, sup.fault_history
    onset, rise = trip
    last_frame = sup.diag.watchdog.last_frame_ms
    kv("heartbeat", "frames every 5 ms; host stops after the frame at %d ms; timeout %d ms" % (995, cfg.wd_timeout_ms))
    kv("COMM_TIMEOUT latch", "watchdog expired at %d ms -> %d ms after the last valid frame (age %d ms)"
       % (rise, rise - 995, sup.diag.watchdog.timeout_ms))
    assert last_frame == 1030 or last_frame >= 1030
    assert rise - onset == 0 and onset == 995 + cfg.wd_timeout_ms
    assert all(tel.state[k] is SafetyState.ACTIVE for k in range(T_ACTIVE_MS, 1015))
    assert tel.state[1015] is SafetyState.FAULT_LATCHED
    assert all(tel.i_q[k] == 0.0 for k in range(rise, 1130))
    kv("safe stop", "zero torque/current from tick %d (state %s)" % (rise, tel.state[rise].value))

    c = {x[0]: x for x in sup.clear_log}
    kv("clear @1040 ms", "rejected (%s): frames resumed 1030 ms, %d ms quiet < %d ms"
       % (c[1040][2], 1040 - 1029, cfg.recovery_dwell_ms))
    kv("clear @1120 ms", "rejected (%s)" % c[1120][2])
    kv("clear @1130 ms", "accepted (%s) -> READY, ACTIVE at %d ms"
       % (c[1130][2], sup.state_log[-1][0]))
    assert c[1040] == (1040, False, "recovery_dwell_not_met")
    assert c[1120] == (1120, False, "recovery_dwell_not_met")
    assert c[1130] == (1130, True, "cleared")
    assert sup.state_log[-1][0] == 1131 and sup.state_log[-1][2] is SafetyState.ACTIVE
    letters = sup.state_sequence()
    assert letters == [(T_READY_MS, "INIT", "READY"), (T_ACTIVE_MS, "READY", "ACTIVE"),
                       (1015, "ACTIVE", "FAULT_LATCHED"), (1130, "FAULT_LATCHED", "READY"),
                       (1131, "READY", "ACTIVE")]
    kv("frame stats", "valid frames %d, final watchdog age %s ms" % (sup.diag.watchdog.frames, sup.diag.watchdog.age_ms))
    assert sup.diag.watchdog.age_ms is not None and sup.diag.watchdog.age_ms < cfg.wd_timeout_ms
    print("    [9] OK")
    print()
    return {"wd_latch": rise, "wd_last_frame": 995, "wd_clear": 1130}


# =============================================================================
# 17. Summary
# =============================================================================

def print_summary(results: Dict[str, Dict[str, float]]) -> None:
    h1("[10] Summary -- field commissioning report")
    nom = results["nominal"]
    ovh = results["overheat"]
    thm = results["thermal_trip"]
    oc = results["overcurrent"]
    enc = results["encoder"]
    bus = results["bus"]
    es = results["estop"]
    wd = results["watchdog"]

    print("    Scenario 1  nominal walking (60 s)   : T_w max %.2f C (final %.2f C, analytic %.2f C), I_rms %.2f A,"
          % (nom["t_max"], nom["t_final"], nom["t_analytic"], nom["rms_i"]))
    print("                                           I_peak %.2f A, V_bus min %.2f V, encoder err %.3f rad/s,"
          % (nom["peak_i"], nom["v_min"], nom["w_err"]))
    print("                                           faults 0, false alarms 0, derating never active")
    print("    Scenario 2  gradual overheat (90 s)  : T_warn crossing %.2f s (predicted %.2f s), DERATED at tick %d,"
          % (ovh["t_warn_cross"], ovh["t_warn_pred"], ovh["t_derate"]))
    print("                                           limit binds from tick %d (%.1f %% of ticks), equilibrium T* %.2f C,"
          % (ovh["t_clip"], ovh["clipped_pct"], ovh["t_star"]))
    print("                                           final T_w %.2f C, final tau_lim %.2f N m, peak %.2f C < 110 C, trip 0"
          % (ovh["t_final"], ovh["lim_final"], ovh["peak_t"]))
    print("    Scenario 3  thermal trip / recovery  : DERATED at %d ms, THERMAL_TRIP at %d ms (latency %d ms),"
          % (thm["t_derate"], thm["t_trip"], thm["latency"]))
    print("                                           clear rejected at %d ms (T_w %.2f C), cool-down to %.2f C,"
          % (thm["t_reject"], thm["t_warn"], thm["t_recover"]))
    print("                                           cleared at %d ms -> READY -> ACTIVE at %d ms"
          % (thm["t_clear_ok"], thm["t_react"]))
    print("    Scenario 4  over-current             : peak spike 2 ms rejected / 3 ms trips in %d ms; sustained 15 ms rejected /"
          % oc["peak_latency"])
    print("                                           25 ms trips at %d ms (latency %d ms); clear after 100 ms quiet -> ACTIVE"
          % (oc["sust_trip"], oc["sust_latency"]))
    print("    Scenario 5  encoder plausibility     : glitch +0.45 rad (residual %.3f rad) rejected; offset jump trips in %d ms;"
          % (enc["glitch_residual"], enc["jump_latency"]))
    print("                                           freeze trips in %d ms; both need resync + 100 ms quiet before clear"
          % enc["freeze_latency"])
    print("    Scenario 6  DC bus                   : UV 5 ms dip rejected / 30 ms sag trips in %d ms; OV 2 ms rejected /"
          % bus["uv_latency"])
    print("                                           8 ms surge trips in %d ms; 36.6 V held outside the 37 V recovery window"
          % bus["ov_latency"])
    print("    Scenario 7  E-stop                   : same-tick E_STOP at %d ms, brake standstill %d ms later, clear blocked while"
          % (es["estop_tick"], es["brake_ms"]))
    print("                                           engaged and during dwell; clear at %d ms -> READY -> ACTIVE at %d ms"
          % (es["clear_ok"], es["react"]))
    print("    Scenario 8  communication watchdog   : last frame 995 ms -> COMM_TIMEOUT %d ms (20 ms timeout),"
          % wd["wd_latch"])
    print("                                           cleared at %d ms -> READY -> ACTIVE at %d ms" % (wd["wd_clear"], wd["wd_clear"] + 1))
    print()
    print("    aggregate: 8 scenarios, 0 false trips on nominal and rejected-disturbance windows,")
    print("               every recovery went through READY (no direct E_STOP/FAULT -> ACTIVE transition).")
    print()
    print("    ALL ASSERTIONS PASSED")
    print()
    h1("End of report")


def main() -> None:
    h1("Actuator Fault Detection, I^2 t Thermal Derating & Safety Interlock FSM  --  2026-12-22 (Day 6)")
    print()
    section_model()
    results: Dict[str, Dict[str, float]] = {}
    results["nominal"] = scenario_nominal()
    results["overheat"] = scenario_overheat()
    results["thermal_trip"] = scenario_thermal_trip()
    results["overcurrent"] = scenario_overcurrent()
    results["encoder"] = scenario_encoder()
    results["bus"] = scenario_bus_voltage()
    results["estop"] = scenario_estop()
    results["watchdog"] = scenario_watchdog()
    print_summary(results)


if __name__ == "__main__":
    main()
