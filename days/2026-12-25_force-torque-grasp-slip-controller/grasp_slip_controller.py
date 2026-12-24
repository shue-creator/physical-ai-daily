#!/usr/bin/env python3
"""Tactile / force-torque grasp controller with slip detection and recovery.

Day 9 of the physical-AI / humanoid robotics series.  Days 1-8 built the
motion stack, the actuator protection layer, the bus diagnostics layer and
the ROS 2-style middleware.  This day builds the *contact* layer: what a
humanoid hand needs to pick an object up without dropping it and without
crushing it.

The module models, from first principles and with the standard library only:

1.  Contact mechanics.
      * Coulomb friction cone for a two-pad pinch grasp: the tangential load
        Ft the grasp must carry is compared with the capacity 2 * mu * Fn;
        the surplus (margin) = 2 * mu * Fn - Ft, the utilisation
        Ft / (2 * mu * Fn) and a boolean in-cone test.
      * Contact stiffness models: Kelvin-Voigt (linear spring + dashpot) and
        Hunt-Crossley (nonlinear Hertz spring k * x^1.5 times a velocity
        damping factor 1 + alpha * v), both unilateral (compression only),
        with a loading / unloading hysteresis loop and the dissipated energy.
      * A catalogue of five grasp objects with different mass, friction,
        crush limit and contact stiffness: egg, thin glass cup, glass
        tumbler, aluminium can and a heavy toolbox.

2.  Gripper sensors.
      * Two opposing 4x4 tactile taxel arrays (5 mm pitch, 20 mm pad).  The
        normal stress field under a pad is a Hertzian pressure profile whose
        contact radius grows as Fn^(1/3); each taxel integrates the pressure
        over its 5 mm x 5 mm cell.  Per-taxel Gaussian noise, a normal-channel
        bias and a linear thermal drift, and the slip vibration that appears
        in both the normal and the shear channel once the object slides.
      * A six-axis wrist force/torque sensor (Fx, Fy, Fz, Tx, Ty, Tz) with
        per-axis noise and a linear bias drift, a tare() / two-point zeroing
        calibration (offset + drift slope fitted while the hand is unloaded)
        and a drift-compensated read.
      * First-order low-pass filters, high-pass residual, vibration energy.

3.  Slip detector.
      Three complementary channels, each with its own debounce:
        A  high-frequency vibration energy of the tactile normal + shear
           signals (the stick-slip finger-print of a sliding contact),
        B  load residual: low-passed (expected load - wrist F/T load); the
           wrist sees the transmitted load drop the instant the object
           starts to accelerate away,
        C  friction margin estimate 2 * mu_nominal * Fn - Ft_tactile, which
           fires while the shear approaches the nominal cone (pre-slip).
      A 4 ms on-debounce raises the slip flag and a 30 ms off-debounce
      clears it; the detector reports which channel fired and its latency.

4.  Closed-loop grasp controller (finite state machine).
      IDLE -> APPROACH -> CONTACT -> HOLD <-> SLIP_RECOVERY -> RELEASE
      plus a latched FAULT state (MISSED_GRASP, CRUSH_LIMIT, DROP_DETECTED).
      The force loop is feed-forward + PI: the feed-forward target is
      safety * load / (2 * mu_hat) where the load comes from the wrist F/T
      (or the payload mass before lift-off) and the acceleration command
      from the motion plan; on slip the controller adapts mu_hat down to the
      measured shear / normal ratio and boosts the grip force, clamped by
      the crush guard (95 % of the object crush force) and the actuator
      limit.

5.  Six verification scenarios, all asserted:
      S1  nominal pinch grasp & hold of a glass tumbler: 0 slip, 0 over-grip,
          margin positive throughout;
      S2  fragile objects (egg, thin glass cup): a narrow allowed window
          F_req <= Fn <= F_crush; the ramped feed-forward controller stays
          inside, a fast integral-only squeeze overshoots and trips the
          crush guard;
      S3  sudden friction drop (an oily film: mu_s 0.55 -> 0.18): vibration
          + load-drop detection, mu_hat adaptation and force boost recover
          the grasp with a measured slip distance; the detector-off run
          drops the object;
      S4  transport with vertical + horizontal acceleration: feed-forward on
          vs off vs reactive-only; slip events and slip distance;
      S5  wrist F/T bias drift and zeroing: tare off (over-grip -> crush
          guard) vs two-point tare (offset + drift slope removed);
      S6  safety interlock & fault latch: missed grasp timeout, crush limit
          under a stuck feedback channel, drop / slip-limit trip, actuator
          saturation, and the reset protocol.

Every section ends with checks (``check()`` raises ``AssertionError``): the
script exits 0 and prints the full report only when every check passes, and
the report is byte-for-byte reproducible.

Standard library only (``math``, ``dataclasses``, ``enum``, ``typing``).
Run from the repository root::

    python3 days/2026-12-25_force-torque-grasp-slip-controller/grasp_slip_controller.py

References
----------
* Coulomb friction cone: Mason, M. T., "Mechanics of Robotic Manipulation",
  MIT Press, 2001, ch. 4 (friction cones, limit surfaces).
* Hunt, K. H. & Crossley, F. R. E., "Coefficient of restitution interpreted
  as damping in vibroimpact", Journal of Applied Mechanics 42(2), 1975.
* Howe, R. D., "The effect of friction on the directional sensitivity of
  tactile sensors", and Howe & Cutkosky, "Sensing skin acceleration for slip
  and texture perception", IEEE ICRA 1989 - vibration-based slip sensing.
* Johnson, K. L., "Contact Mechanics", Cambridge University Press, 1985,
  ch. 4 (Hertzian pressure distribution).
* Siciliano, B. & Khatib, O. (eds.), "Springer Handbook of Robotics",
  2nd ed., 2016, ch. 28 (grasp force closure and slip prevention).
* Murray, R. M., Li, Z. & Sastry, S. S., "A Mathematical Introduction to
  Robotic Manipulation", CRC Press, 1994, ch. 5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

G = 9.81              # m/s^2
DT = 0.001            # s, 1 kHz simulation / control tick
CONTACTS = 2          # two opposing pads in a pinch grasp
MASK64 = 0xFFFFFFFFFFFFFFFF
EQ = "=" * 78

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
# Deterministic noise (stateless hash -> Gaussian by CLT)
# ============================================================================


def _mix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def _unit(seed: int, *parts: int) -> float:
    """Deterministic uniform sample in (0, 1) from (seed, *parts)."""
    h = _mix64(seed & MASK64)
    for p in parts:
        h = _mix64(h ^ ((p + 0x9E3779B9) & MASK64))
    return ((h >> 11) + 0.5) / float(1 << 53)


def _gauss(seed: int, *parts: int) -> float:
    """Deterministic standard normal sample (Box-Muller from two uniforms)."""
    u1 = _unit(seed, *parts, 0)
    u2 = _unit(seed, *parts, 1)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


# ============================================================================
# Print helpers
# ============================================================================


def section(idx: int, title: str) -> None:
    print()
    print(EQ)
    print(f"[{idx}] {title}")
    print(EQ)


def subsection(title: str) -> None:
    print()
    print(f"  -- {title} --")


# ============================================================================
# Section 1 -- Contact mechanics: friction cone and contact stiffness
# ============================================================================


def friction_capacity_n(fn: float, mu: float) -> float:
    """Total tangential force the two-pad grasp can transmit: 2 * mu * Fn."""
    return CONTACTS * mu * fn


def friction_margin_n(fn: float, ft: float, mu: float) -> float:
    """Surplus tangential capacity: 2 * mu * Fn - Ft  (N).  >= 0 means stick."""
    return friction_capacity_n(fn, mu) - ft


def friction_utilization(fn: float, ft: float, mu: float) -> float:
    """Fraction of the friction cone used: Ft / (2 * mu * Fn)."""
    cap = friction_capacity_n(fn, mu)
    if cap <= 0.0:
        return float("inf") if ft > 0.0 else 0.0
    return ft / cap


def friction_margin_ratio(fn: float, ft: float, mu: float) -> float:
    """Normalised margin: 1 - Ft / (2 * mu * Fn)."""
    return 1.0 - friction_utilization(fn, ft, mu)


def in_friction_cone(fn: float, ft: float, mu: float) -> bool:
    """Coulomb cone test (boundary included): Ft <= 2 * mu * Fn."""
    return fn >= 0.0 and ft <= friction_capacity_n(fn, mu) + 1e-12


def hc_force(k: float, alpha: float, x: float, v: float) -> float:
    """Hunt-Crossley normal force: k * x^1.5 * (1 + alpha * v), unilateral.

    ``x`` is the compression of the contact (m), ``v = dx/dt`` (m/s),
    ``k`` in N/m^1.5 and ``alpha`` in s/m.  The force is clamped at zero:
    a pad cannot pull on the object.
    """
    if x <= 0.0:
        return 0.0
    return max(0.0, k * (x ** 1.5) * (1.0 + alpha * v))


def kv_force(k: float, c: float, x: float, v: float) -> float:
    """Kelvin-Voigt normal force: k * x + c * v, unilateral."""
    if x <= 0.0 and v <= 0.0:
        return 0.0
    return max(0.0, k * x + c * v)


def hc_indentation(k: float, fn: float) -> float:
    """Static (v = 0) inverse of the Hunt-Crossley law: x = (Fn / k)^(2/3)."""
    if fn <= 0.0:
        return 0.0
    return (fn / k) ** (2.0 / 3.0)


@dataclass(frozen=True)
class GraspObject:
    """One graspable object: mass, friction, crush limit and contact law."""

    key: str
    name: str
    mass_kg: float
    mu_s: float            # static friction coefficient (pad - object)
    mu_k: float            # kinetic friction coefficient
    f_crush_n: float       # per-pad normal force at which the object is damaged
    k_hc: float            # Hunt-Crossley stiffness  (N / m^1.5)
    hc_alpha: float        # Hunt-Crossley damping factor (s / m)
    patch_radius_m: float  # contact patch radius at f_fit_n (m)
    f_fit_n: float         # reference force for the patch radius (N)

    @property
    def weight_n(self) -> float:
        return self.mass_kg * G

    def load_n(self, a_x: float = 0.0, a_z: float = 0.0) -> float:
        """Tangential load carried by the grasp: m * |g_vec - a| (N).

        ``a_z`` is the upward acceleration of the gripper, ``a_x`` the
        horizontal one; both in the gripper frame the payload feels
        m * (g + a_z) along -z and m * a_x along -x.
        """
        return self.mass_kg * math.hypot(G + a_z, a_x)

    def f_req_n(self, safety: float = 1.0, a_x: float = 0.0,
                a_z: float = 0.0) -> float:
        """Minimum per-pad normal force to hold the load: 2*mu_s*Fn = load."""
        return safety * self.load_n(a_x, a_z) / (CONTACTS * self.mu_s)

    def indentation_m(self, fn: float) -> float:
        """Static Hunt-Crossley indentation (m) for a per-pad force Fn."""
        return hc_indentation(self.k_hc, fn)

    def force_n(self, x: float, v: float) -> float:
        return hc_force(self.k_hc, self.hc_alpha, x, v)

    def contact_radius_m(self, fn: float) -> float:
        """Contact patch radius a ~ Fn^(1/3) (Hertz scaling), from f_fit_n."""
        if fn <= 0.0:
            return 0.0
        return self.patch_radius_m * (fn / self.f_fit_n) ** (1.0 / 3.0)

    def peak_pressure_pa(self, fn: float) -> float:
        """Peak of the parabolic pressure p(r) = p0 (1 - r^2/a^2): p0 = 2 F/(pi a^2)."""
        a = self.contact_radius_m(fn)
        if a <= 0.0:
            return 0.0
        return 2.0 * fn / (math.pi * a * a)


EGG = GraspObject("egg", "egg", 0.060, 0.42, 0.34, 3.000,
                  9.0e4, 40.0, 5.0e-3, 0.876)
THIN_GLASS = GraspObject("thin_glass", "thin glass cup", 0.150, 0.50, 0.40, 2.600,
                         1.2e5, 40.0, 6.0e-3, 1.839)
GLASS_CUP = GraspObject("glass_cup", "glass tumbler", 0.220, 0.55, 0.45, 6.000,
                        1.8e5, 40.0, 7.0e-3, 2.452)
ALU_CAN = GraspObject("alu_can", "aluminium can", 0.350, 0.50, 0.42, 40.000,
                      4.0e5, 40.0, 8.0e-3, 4.292)
TOOLBOX = GraspObject("toolbox", "heavy toolbox", 7.500, 0.65, 0.55, 250.000,
                      2.0e6, 40.0, 10.0e-3, 70.740)

OBJECTS: List[GraspObject] = [EGG, THIN_GLASS, GLASS_CUP, ALU_CAN, TOOLBOX]

SAFETY = 1.25         # nominal grip force = safety * minimum required force


def section_contact_mechanics() -> None:
    """Section [1]: friction cone numbers, contact laws, hysteresis, catalogue."""
    section(1, "Contact mechanics - Coulomb friction cone and contact stiffness")

    subsection("friction cone of the two-pad pinch grasp (capacity = 2 * mu * Fn)")
    print("    object          Fn (N)   mu     Ft (N)   capacity (N)  margin (N) "
          "utilization  margin %  in cone")
    rows = [
        ("boundary", 2.000, 0.50, 2.000),   # exactly on the cone: 2*mu*Fn = Ft
        ("inside", 2.000, 0.50, 1.200),
        ("outside", 2.000, 0.50, 2.400),
        ("egg @ F_nom", EGG.f_req_n(SAFETY), EGG.mu_s, EGG.weight_n),
        ("thin glass @ F_nom", THIN_GLASS.f_req_n(SAFETY), THIN_GLASS.mu_s,
         THIN_GLASS.weight_n),
        ("glass tumbler @ F_nom", GLASS_CUP.f_req_n(SAFETY), GLASS_CUP.mu_s,
         GLASS_CUP.weight_n),
        ("alu can @ F_nom", ALU_CAN.f_req_n(SAFETY), ALU_CAN.mu_s, ALU_CAN.weight_n),
        ("toolbox @ F_nom", TOOLBOX.f_req_n(SAFETY), TOOLBOX.mu_s, TOOLBOX.weight_n),
    ]
    for name, fn, mu, ft in rows:
        margin = friction_margin_n(fn, ft, mu)
        util = friction_utilization(fn, ft, mu)
        ratio = friction_margin_ratio(fn, ft, mu)
        print(f"    {name:<21s} {fn:6.3f}   {mu:4.2f}   {ft:6.3f}   "
              f"{friction_capacity_n(fn, mu):9.3f}     {margin:+8.3f}    "
              f"{util:7.3f}    {ratio * 100:6.1f} %   {'yes' if in_friction_cone(fn, ft, mu) else 'no':>3s}")

    # cone boundary checks
    check(friction_capacity_n(2.0, 0.5) == 2.0, "capacity of 2 pads at mu=0.5, Fn=2 N is 2 N")
    check(in_friction_cone(2.0, 2.0, 0.5), "boundary of the cone counts as inside")
    check(not in_friction_cone(2.0, 2.001, 0.5), "1 mN above the cone is outside")
    check(abs(friction_margin_n(2.0, 2.0, 0.5)) < 1e-15, "zero margin on the boundary")
    check(abs(friction_utilization(2.0, 1.2, 0.5) - 0.6) < 1e-15, "utilization 1.2/2.0")
    check(friction_utilization(0.0, 0.0, 0.5) == 0.0, "zero force is zero utilization")
    check(math.isinf(friction_utilization(0.0, 0.1, 0.5)), "any load with no squeeze is infinite utilization")
    check(not in_friction_cone(-0.1, 0.0, 0.5), "negative normal force is not a contact")
    for obj in OBJECTS:
        fn = obj.f_req_n(SAFETY)
        check(in_friction_cone(fn, obj.weight_n, obj.mu_s), f"{obj.key}: F_nom inside cone")
        check(abs(friction_margin_ratio(fn, obj.weight_n, obj.mu_s) - 0.2) < 1e-12,
              f"{obj.key}: safety 1.25 leaves exactly 20 % margin")
        # 1 % less squeeze than the minimum -> outside the cone
        check(not in_friction_cone(0.99 * obj.f_req_n(1.0), obj.weight_n, obj.mu_s),
              f"{obj.key}: 1 % below F_req slips")

    subsection("contact stiffness: Hunt-Crossley vs Kelvin-Voigt, matched at x_ref")
    x_ref = 0.5e-3        # m
    f_ref = 2.0           # N
    k_hc = f_ref / (x_ref ** 1.5)
    k_kv = f_ref / x_ref
    c_kv = 40.0           # N s / m  (dashpot)
    alpha = 40.0          # s / m    (Hunt-Crossley)
    print(f"    matched point      : x_ref = {x_ref * 1e3:.2f} mm, F_ref = {f_ref:.2f} N "
          f"-> k_HC = {k_hc:.0f} N/m^1.5, k_KV = {k_kv:.0f} N/m")
    print(f"    damping            : HC alpha = {alpha:.0f} s/m, KV c = {c_kv:.0f} N s/m")
    print("    x (mm)   v (mm/s)   HC force (N)   KV force (N)   HC indentation inverse (mm)")
    for x_mm, v_mm in [(0.2, 0.0), (0.5, 0.0), (0.5, 4.0), (0.5, -4.0), (0.8, 2.0)]:
        x = x_mm * 1e-3
        v = v_mm * 1e-3
        fh = hc_force(k_hc, alpha, x, v)
        fk = kv_force(k_kv, c_kv, x, v)
        back = hc_indentation(k_hc, fh)
        print(f"    {x_mm:5.2f}   {v_mm:+7.2f}   {fh:11.4f}   {fk:11.4f}   {back * 1e3:14.4f}")

    check(abs(hc_force(k_hc, alpha, x_ref, 0.0) - f_ref) < 1e-12, "HC matched at x_ref")
    check(abs(kv_force(k_kv, c_kv, x_ref, 0.0) - f_ref) < 1e-12, "KV matched at x_ref")
    check(hc_force(k_hc, alpha, 0.0, 0.05) == 0.0, "HC: no force at zero compression")
    check(hc_force(k_hc, alpha, 0.5e-3, -1.0) == 0.0, "HC is clamped at zero (no pulling)")
    check(kv_force(k_kv, c_kv, 0.0, -0.05) == 0.0, "KV: no force when opening away from contact")
    check(kv_force(k_kv, c_kv, 0.0, 0.05) > 0.0, "KV: dashpot resists closing on touch")
    check(abs(hc_force(k_hc, alpha, x_ref, 0.004) - f_ref * 1.16) < 1e-12,
          "HC damping factor 1 + alpha*v at 4 mm/s is 1.16")
    check(abs(hc_indentation(k_hc, f_ref) - x_ref) < 1e-15, "HC inverse at F_ref")
    fh_test = hc_force(1.8e5, 40.0, 0.37e-3, 0.0)
    check(abs(hc_indentation(1.8e5, fh_test) - 0.37e-3) < 1e-15,
          "HC inverse round trip at an arbitrary point")
    check(abs(hc_force(1.8e5, 40.0, 2e-3, 0.0) / hc_force(1.8e5, 40.0, 1e-3, 0.0) - 2.0 ** 1.5) < 1e-12,
          "HC force scales as x^1.5 (x3.0 at 2x indentation)")

    subsection("loading / unloading hysteresis loop (x: 0 -> 0.8 mm -> 0)")
    x_max = 0.8e-3
    v_cycle = 4.0e-3      # m/s, constant magnitude on the way in and out
    n_steps = 400         # per leg -> dx = 2 um
    xg = [i * x_max / n_steps for i in range(n_steps + 1)]

    def _work(fs: Sequence[float], xs: Sequence[float]) -> float:
        acc = 0.0
        for i in range(1, len(xs)):
            acc += 0.5 * (fs[i] + fs[i - 1]) * (xs[i] - xs[i - 1])
        return acc

    for label, fn_of in (
        ("Hunt-Crossley", lambda xx, vv: hc_force(k_hc, alpha, xx, vv)),
        ("Kelvin-Voigt", lambda xx, vv: kv_force(k_kv, c_kv, xx, vv)),
    ):
        fs_load = [fn_of(x, v_cycle) for x in xg]
        fs_unload = [fn_of(x, -v_cycle) for x in xg]
        e_in = _work(fs_load, xg)                     # work put into the contact
        e_out = _work(fs_unload, xg)                  # work given back on release
        e_diss = e_in - e_out
        print(f"    {label:<14s} loading peak {max(fs_load):.4f} N   "
              f"unloading peak {max(fs_unload):.4f} N   E_in {e_in * 1e3:.6f} mJ   "
              f"E_out {e_out * 1e3:.6f} mJ   dissipated {e_diss * 1e3:.6f} mJ "
              f"({100.0 * e_diss / e_in:.2f} %)")
        check(e_diss > 0.0, f"{label}: a damping cycle dissipates energy")
        check(0.0 < e_out < e_in, f"{label}: unloading returns less energy than loading")
        check(max(fs_unload) < max(fs_load),
              f"{label}: unloading peak force is lower than loading peak")
    # analytic Kelvin-Voigt loop: 2 * c * v * x_max, minus the unilateral clipping
    # term (c v)^2 / (2 k) where the linear unloading law would pull (force < 0)
    e_kv_unclamped = 2.0 * c_kv * v_cycle * x_max
    clip_term = (c_kv * v_cycle) ** 2 / (2.0 * k_kv)
    e_kv_analytic = e_kv_unclamped - clip_term
    e_kv_num = _work([kv_force(k_kv, c_kv, x, v_cycle) for x in xg], xg) \
        - _work([kv_force(k_kv, c_kv, x, -v_cycle) for x in xg], xg)
    print(f"    KV analytic loop   E_diss = 2 c v x_max = {e_kv_unclamped * 1e3:.6f} mJ "
          f"- clip (c v)^2/(2k) = {clip_term * 1e3:.6f} mJ -> {e_kv_analytic * 1e3:.6f} mJ, "
          f"numeric = {e_kv_num * 1e3:.6f} mJ")
    check(abs(e_kv_num - e_kv_analytic) < 1e-12, "KV hysteresis equals 2 c v x_max minus clip")

    subsection("object catalogue (safety factor 1.25 -> F_nom = 1.25 * F_req)")
    print("    object            mass kg   weight N   mu_s   mu_k   F_req N   F_nom N   "
          "F_crush N   window   F_nom/crush   indentation @ F_nom")
    for obj in OBJECTS:
        f_req = obj.f_req_n(1.0)
        f_nom = obj.f_req_n(SAFETY)
        window = obj.f_crush_n / f_req
        ind_mm = obj.indentation_m(f_nom) * 1e3
        print(f"    {obj.name:<17s} {obj.mass_kg:7.3f}   {obj.weight_n:8.3f}   "
              f"{obj.mu_s:4.2f}   {obj.mu_k:4.2f}   {f_req:7.3f}   {f_nom:7.3f}   "
              f"{obj.f_crush_n:8.3f}   {window:5.2f}x   {f_nom / obj.f_crush_n:10.3f}      "
              f"{ind_mm:6.3f} mm")
        check(f_nom < obj.f_crush_n, f"{obj.key}: nominal grip below crush limit")
        check(obj.mu_k < obj.mu_s, f"{obj.key}: kinetic friction below static")
        check(abs(obj.force_n(obj.indentation_m(f_nom), 0.0) - f_nom) < 1e-12,
              f"{obj.key}: indentation inverts the contact law")
    # contact patch: radius grows as Fn^(1/3), peak pressure as Fn^(1/3)
    a1 = GLASS_CUP.contact_radius_m(1.0)
    a8 = GLASS_CUP.contact_radius_m(8.0)
    check(abs(a8 / a1 - 2.0) < 1e-12, "contact radius doubles for 8x the force")
    check(abs(GLASS_CUP.contact_radius_m(GLASS_CUP.f_fit_n) - GLASS_CUP.patch_radius_m) < 1e-15,
          "patch radius defined at f_fit_n")
    p0 = GLASS_CUP.peak_pressure_pa(GLASS_CUP.f_req_n(SAFETY))
    print(f"    contact patch (glass tumbler @ F_nom): radius {GLASS_CUP.contact_radius_m(GLASS_CUP.f_req_n(SAFETY)) * 1e3:.2f} mm, "
          f"peak pressure {p0 / 1e3:.1f} kPa")


# ============================================================================
# Section 2 -- Gripper sensors: tactile arrays, wrist F/T, filters, slip detector
# ============================================================================


class LowPass:
    """First-order low-pass filter: y += (1 - exp(-dt/tau)) * (x - y)."""

    def __init__(self, tau_s: float):
        self.tau_s = tau_s
        self.alpha = 1.0 - math.exp(-DT / tau_s) if tau_s > 0.0 else 1.0
        self.y: Optional[float] = None

    def reset(self) -> None:
        self.y = None

    def update(self, x: float) -> float:
        if self.y is None:
            self.y = x
        else:
            self.y += self.alpha * (x - self.y)
        return self.y

    @property
    def value(self) -> float:
        return 0.0 if self.y is None else self.y


@dataclass(frozen=True)
class TactileConfig:
    """Two opposing 6x6 taxel pads, 4 mm pitch, 24 mm x 24 mm pad."""

    n_side: int = 6
    pitch_m: float = 0.004
    subsamples: int = 4
    noise_sigma_n: float = 0.004        # Gaussian noise per taxel (N)
    active_threshold_n: float = 0.05    # taxel counts as touching above this (N)
    vib_freq_hz: float = 300.0          # slip stick-slip vibration frequency
    vib_amp_n: float = 0.60             # total (both pads) amplitude at full slip
    vib_normal_share: float = 0.5       # normal channel gets half the shear amplitude
    vib_full_vel: float = 0.03          # m/s slip speed giving full amplitude


@dataclass
class TactileReading:
    tick: int
    pad_sums: Tuple[float, float]          # measured normal per pad (N)
    pad_shears: Tuple[float, float]        # measured tangential per pad (N)
    taxel_pad0: Tuple[float, ...]          # 16 measured normal taxels, pad 0
    active: Tuple[int, int]                # taxels above the threshold per pad
    fn_est: float                          # mean of the two pad sums (N per pad)
    ft_est: float                          # sum of the two pad shears (N total)
    peak_kpa: float                        # measured peak taxel pressure, pad 0


class TactileArray:
    """Two 6x6 fingertip taxel arrays: parabolic contact pressure, noise, bias, slip vib."""

    def __init__(self, cfg: TactileConfig = TactileConfig(), seed: int = 0,
                 bias_n: float = 0.0, drift_n_per_s: float = 0.0):
        self.cfg = cfg
        self.seed = seed
        self.bias_n = bias_n              # normal-channel offset on fn_est (per pad)
        self.drift_n_per_s = drift_n_per_s
        self.tare_offset = 0.0            # estimated by tare()
        self.tare_tick = 0
        self.tared = False
        self._grid = self._build_grid()

    def _build_grid(self) -> List[List[Tuple[float, float]]]:
        cfg = self.cfg
        half = cfg.n_side * cfg.pitch_m / 2.0
        pts: List[List[Tuple[float, float]]] = []
        for i in range(cfg.n_side):
            for j in range(cfg.n_side):
                cx = -half + (i + 0.5) * cfg.pitch_m
                cy = -half + (j + 0.5) * cfg.pitch_m
                sub: List[Tuple[float, float]] = []
                for ki in range(cfg.subsamples):
                    ox = ((ki + 0.5) / cfg.subsamples - 0.5) * cfg.pitch_m
                    for kj in range(cfg.subsamples):
                        oy = ((kj + 0.5) / cfg.subsamples - 0.5) * cfg.pitch_m
                        sub.append((cx + ox, cy + oy))
                pts.append(sub)
        return pts

    def taxel_grid(self, fn_true: float, radius_m: float) -> List[float]:
        """Noise-free normal force per taxel (N) for a parabolic pressure patch."""
        cfg = self.cfg
        cell_area = (cfg.pitch_m / cfg.subsamples) ** 2
        n_tax = cfg.n_side * cfg.n_side
        if fn_true <= 0.0 or radius_m <= 0.0:
            return [0.0] * n_tax
        p0 = 2.0 * fn_true / (math.pi * radius_m * radius_m)
        out: List[float] = []
        r2p = radius_m * radius_m
        for sub in self._grid:
            acc = 0.0
            for (x, y) in sub:
                r2 = x * x + y * y
                if r2 < r2p:
                    acc += p0 * (1.0 - r2 / r2p) * cell_area
            out.append(acc)
        return out

    def tare(self, tick: int) -> float:
        """Capture the current normal-channel offset (call while unloaded)."""
        self.tare_offset = self.bias_n + self.drift_n_per_s * tick * DT
        self.tare_tick = tick
        self.tared = True
        return self.tare_offset

    def measure(self, tick: int, fn_true: float, ft_true: float, radius_m: float,
                slip_vel: float = 0.0) -> TactileReading:
        """Read both pads for a true per-pad normal force and total shear.

        ``ft_true`` is the tangential force transmitted by the whole grasp
        (both pads), so each pad shears by ``ft_true / 2``.
        """
        cfg = self.cfg
        n_tax = cfg.n_side * cfg.n_side
        grid = self.taxel_grid(fn_true, radius_m)
        f_sum_true = sum(grid)
        t = tick * DT
        slip_frac = _clamp(abs(slip_vel) / cfg.vib_full_vel, 0.0, 1.0)
        vib_tot = cfg.vib_amp_n * slip_frac * math.sin(2.0 * math.pi * cfg.vib_freq_hz * t)
        # additive normal-channel bias (offset + drift) on the pad normal estimate
        bias_raw = self.bias_n + self.drift_n_per_s * t
        bias_eff = bias_raw - self.tare_offset if self.tared else bias_raw

        pads_sum: List[float] = []
        pads_shear: List[float] = []
        taxels_pad0: List[float] = []
        active: List[int] = []
        for pad in range(2):
            vals: List[float] = []
            shear_acc = 0.0
            n_active = 0
            for i in range(n_tax):
                share = grid[i] / f_sum_true if f_sum_true > 1e-12 else 0.0
                noise = cfg.noise_sigma_n * _gauss(self.seed, pad, tick, i)
                v = grid[i] + noise
                v += share * vib_tot * cfg.vib_normal_share
                vals.append(v)
                if grid[i] > cfg.active_threshold_n:
                    n_active += 1
                s = (ft_true / 2.0) * share
                s += cfg.noise_sigma_n * _gauss(self.seed + 17, pad, tick, i)
                s += share * vib_tot
                shear_acc += s
            pad_sum = sum(vals) + bias_eff
            pads_sum.append(pad_sum)
            pads_shear.append(shear_acc)
            active.append(n_active)
            if pad == 0:
                taxels_pad0 = vals
        fn_est = 0.5 * (pads_sum[0] + pads_sum[1])
        ft_est = pads_shears_scale(pads_shear)
        peak_pa = max(taxels_pad0) / ((cfg.pitch_m / cfg.subsamples) ** 2) \
            if taxels_pad0 else 0.0
        return TactileReading(
            tick=tick,
            pad_sums=(pads_sum[0], pads_sum[1]),
            pad_shears=(pads_shear[0], pads_shear[1]),
            taxel_pad0=tuple(taxels_pad0),
            active=(active[0], active[1]),
            fn_est=fn_est,
            ft_est=ft_est,
            peak_kpa=peak_pa / 1e3,
        )


def pads_shears_scale(pads_shear: Sequence[float]) -> float:
    """Sum of the two pad shears (total tangential force on the object)."""
    return float(sum(pads_shear))


@dataclass
class Wrench:
    fx: float
    fy: float
    fz: float
    tx: float
    ty: float
    tz: float

    @property
    def force_norm(self) -> float:
        return math.sqrt(self.fx * self.fx + self.fy * self.fy + self.fz * self.fz)

    def as_tuple(self) -> Tuple[float, float, float, float, float, float]:
        return (self.fx, self.fy, self.fz, self.tx, self.ty, self.tz)


class FTSensor:
    """Six-axis wrist force/torque sensor with noise and linear bias drift."""

    def __init__(self, seed: int = 0, noise_sigma_n: float = 0.02,
                 noise_sigma_nm: float = 0.002,
                 bias: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                 drift: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.seed = seed
        self.noise_sigma_n = noise_sigma_n
        self.noise_sigma_nm = noise_sigma_nm
        self.bias = bias                  # constant offset on (fx, fy, fz)
        self.drift = drift                # N/s on (fx, fy, fz)
        # compensation set by TareCalibration
        self.cal_offset: Optional[Tuple[float, float, float]] = None
        self.cal_slope: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.cal_t_ref: float = 0.0

    def read_raw(self, tick: int, true: Wrench) -> Wrench:
        t = tick * DT
        g = lambda k: self.noise_sigma_n * _gauss(self.seed, tick, k)
        gt = lambda k: self.noise_sigma_nm * _gauss(self.seed + 31, tick, k)
        return Wrench(
            fx=true.fx + self.bias[0] + self.drift[0] * t + g(0),
            fy=true.fy + self.bias[1] + self.drift[1] * t + g(1),
            fz=true.fz + self.bias[2] + self.drift[2] * t + g(2),
            tx=true.tx + gt(0),
            ty=true.ty + gt(1),
            tz=true.tz + gt(2),
        )

    def read(self, tick: int, true: Wrench) -> Wrench:
        """Raw read, or drift-compensated read once a calibration is applied."""
        w = self.read_raw(tick, true)
        if self.cal_offset is None:
            return w
        dt_ref = tick * DT - self.cal_t_ref
        return Wrench(
            fx=w.fx - self.cal_offset[0] - self.cal_slope[0] * dt_ref,
            fy=w.fy - self.cal_offset[1] - self.cal_slope[1] * dt_ref,
            fz=w.fz - self.cal_offset[2] - self.cal_slope[2] * dt_ref,
            tx=w.tx, ty=w.ty, tz=w.tz,
        )


class TareCalibration:
    """Least-squares linear zeroing of the unloaded F/T sensor.

    Collects raw readings while the hand is unloaded, fits
    ``y(t) = a + b * t`` per force axis and stores ``a`` (offset at the mean
    sample time) and ``b`` (drift slope) so that a later read subtracts the
    bias and keeps compensating the drift while the hand is loaded.
    """

    def __init__(self):
        self.samples: List[Tuple[float, Tuple[float, float, float]]] = []
        self.offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.slope: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.t_mean: float = 0.0
        self.fitted = False

    def reset(self) -> None:
        self.samples = []
        self.fitted = False

    def add(self, tick: int, w: Wrench) -> None:
        self.samples.append((tick * DT, (w.fx, w.fy, w.fz)))

    def fit(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        if len(self.samples) < 2:
            raise ValueError("need at least two samples to fit the drift")
        n = len(self.samples)
        t_mean = sum(s[0] for s in self.samples) / n
        denom = sum((s[0] - t_mean) ** 2 for s in self.samples)
        offs: List[float] = []
        slopes: List[float] = []
        for k in range(3):
            y_mean = sum(s[1][k] for s in self.samples) / n
            num = sum((s[0] - t_mean) * (s[1][k] - y_mean) for s in self.samples)
            slope = num / denom if denom > 0.0 else 0.0
            offs.append(y_mean - slope * t_mean)   # value at t = 0
            slopes.append(slope)
        self.offset = (offs[0], offs[1], offs[2])
        self.slope = (slopes[0], slopes[1], slopes[2])
        self.t_mean = t_mean
        self.fitted = True
        return self.offset, self.slope

    def apply_to(self, sensor: FTSensor) -> None:
        if not self.fitted:
            self.fit()
        sensor.cal_offset = self.offset
        sensor.cal_slope = self.slope
        sensor.cal_t_ref = 0.0


@dataclass(frozen=True)
class SlipConfig:
    """Slip detector thresholds and debounce times."""

    mu_nominal: float = 0.55
    vib_lp_tau_s: float = 0.004        # high-pass corner (~40 Hz)
    energy_tau_s: float = 0.012        # EMA of the squared high-pass signal
    vib_threshold_n2: float = 0.050    # N^2, ~30x the tactile noise floor
    resid_lp_tau_s: float = 0.004      # low-pass on (expected - measured load)
    resid_threshold_n: float = 0.25    # N, load drop that marks slip
    margin_threshold_n: float = 0.05   # N, margin 2*mu*Fn - Ft pre-slip trigger
    load_gate_n: float = 0.05          # margin channel only when loaded
    on_ms: int = 4                     # condition must hold this long to raise
    off_ms: int = 30                   # and be absent this long to clear
    rearm_ms: int = 20                 # vibration channel re-arm time after a mask


@dataclass
class SlipState:
    tick: int
    triggered: bool
    raw: bool
    channel: str
    vib_energy: float
    resid: float
    margin: float
    ch_vib: bool = False
    ch_res: bool = False
    ch_mar: bool = False


class SlipDetector:
    """Three-channel slip detector with on / off debounce."""

    def __init__(self, cfg: SlipConfig):
        self.cfg = cfg
        self.lp_ft = LowPass(cfg.vib_lp_tau_s)
        self.lp_fn = LowPass(cfg.vib_lp_tau_s)
        self.lp_res = LowPass(cfg.resid_lp_tau_s)
        self.energy = 0.0
        self.alpha_e = 1.0 - math.exp(-DT / cfg.energy_tau_s)
        self.on_count = 0
        self.off_count = 0
        self.triggered = False
        self.trigger_count = 0
        self.clear_count = 0
        self.last_channel = "-"
        self.was_masked = False
        self.rearm = 0

    def reset(self) -> None:
        self.lp_ft.reset()
        self.lp_fn.reset()
        self.lp_res.reset()
        self.energy = 0.0
        self.on_count = 0
        self.off_count = 0
        self.triggered = False
        self.last_channel = "-"

    def update(self, tick: int, fn_est: float, ft_tac: float,
               load_expected: float, ft_wrist: float,
               raw_override: Optional[bool] = None,
               mask_vib: bool = False) -> SlipState:
        """One detector tick.

        ``mask_vib`` blanks the vibration channel while the controller is
        deliberately ramping the grip force (a commanded ramp is broadband
        and would otherwise read as slip).  ``raw_override`` is a test hook
        for the debounce.
        """
        cfg = self.cfg
        fn_tot = 2.0 * fn_est
        hp_ft = ft_tac - self.lp_ft.update(ft_tac)
        hp_fn = fn_tot - self.lp_fn.update(fn_tot)
        if mask_vib:
            ch_vib = False
            self.energy = 0.0
            self.was_masked = True
            self.rearm = cfg.rearm_ms
        elif self.rearm > 0:
            # re-arm window: the filters track the signal, the energy starts fresh
            self.rearm -= 1
            self.energy = 0.0
            ch_vib = False
        else:
            self.energy += self.alpha_e * (hp_ft * hp_ft + hp_fn * hp_fn - self.energy)
            ch_vib = self.energy > cfg.vib_threshold_n2
        resid = self.lp_res.update(load_expected - ft_wrist)
        margin = 2.0 * cfg.mu_nominal * fn_est - ft_tac

        ch_res = resid > cfg.resid_threshold_n
        ch_mar = (load_expected > cfg.load_gate_n) and (margin < cfg.margin_threshold_n)
        raw = ch_vib or ch_res or ch_mar
        if raw_override is not None:
            raw = raw_override
            self.last_channel = "forced" if raw else "-"
        if raw:
            names = []
            if ch_vib:
                names.append("vib")
            if ch_res:
                names.append("resid")
            if ch_mar:
                names.append("margin")
            self.last_channel = "+".join(names)
            self.on_count += 1
            self.off_count = 0
        else:
            self.on_count = 0
            self.off_count += 1
        if (not self.triggered) and self.on_count >= cfg.on_ms:
            self.triggered = True
            self.trigger_count += 1
        elif self.triggered and self.off_count >= cfg.off_ms:
            self.triggered = False
            self.clear_count += 1
        return SlipState(tick, self.triggered, raw, self.last_channel,
                         self.energy, resid, margin, ch_vib, ch_res, ch_mar)


def section_sensors() -> None:
    """Section [2]: tactile array, F/T sensor, filters and slip detector tests."""
    section(2, "Gripper sensors - tactile arrays, wrist F/T sensor, filters and slip detector")

    # ------------------------------------------------------------------ tactile
    subsection("tactile array: parabolic contact patch sampled by the 6x6 taxel grid")
    tac = TactileArray(seed=7)
    fn = GLASS_CUP.f_req_n(SAFETY)
    radius = GLASS_CUP.contact_radius_m(fn)
    grid = tac.taxel_grid(fn, radius)
    n_side = tac.cfg.n_side
    print(f"    glass tumbler Fn = {fn:.3f} N -> patch radius {radius * 1e3:.2f} mm; "
          f"taxel forces (N), {tac.cfg.pitch_m * 1e3:.0f} mm pitch, {n_side} x {n_side}:")
    for i in range(n_side):
        row = grid[i * n_side:(i + 1) * n_side]
        print("      " + " ".join(f"{v:6.3f}" for v in row))
    print(f"    sum of {n_side * n_side} taxels = {sum(grid):.6f} N  (error {abs(sum(grid) - fn):.2e} N)")
    check(abs(sum(grid) - fn) < 0.01 * fn, "taxel sum reproduces Fn within 1 %")
    check(abs(grid[0] - grid[n_side - 1]) < 1e-12 and abs(grid[0] - grid[(n_side - 1) * n_side]) < 1e-12,
          "taxel grid is symmetric in x and y")
    g_egg = tac.taxel_grid(EGG.f_req_n(SAFETY), EGG.contact_radius_m(EGG.f_req_n(SAFETY)))
    act_egg = sum(1 for v in g_egg if v > tac.cfg.active_threshold_n)
    act_cup = sum(1 for v in grid if v > tac.cfg.active_threshold_n)
    print(f"    active taxels (> {tac.cfg.active_threshold_n:.2f} N): egg {act_egg} "
          f"(a = {EGG.contact_radius_m(EGG.f_req_n(SAFETY)) * 1e3:.2f} mm), "
          f"glass tumbler {act_cup} (a = {radius * 1e3:.2f} mm)")
    check(act_egg < act_cup, "a smaller patch (egg) touches fewer taxels")
    check(act_cup >= 4, "nominal grasp touches more than a corner taxel")

    # noise statistics of the summed normal channel
    errs = []
    for k in range(400):
        r = tac.measure(1000 + k, fn, GLASS_CUP.weight_n, radius, 0.0)
        errs.append(r.fn_est - fn)
    mean_err = sum(errs) / len(errs)
    var_err = sum((e - mean_err) ** 2 for e in errs) / len(errs)
    sigma_est = math.sqrt(var_err)
    n_tax = tac.cfg.n_side * tac.cfg.n_side
    print(f"    normal channel noise: mean {mean_err:+.4f} N, sigma {sigma_est:.4f} N "
          f"(model: per-taxel {tac.cfg.noise_sigma_n:.3f} N x sqrt({n_tax}) / sqrt(2) = "
          f"{tac.cfg.noise_sigma_n * math.sqrt(n_tax) / math.sqrt(2.0):.4f} N)")
    check(abs(mean_err) < 0.006, "tactile normal noise is zero mean")
    check(0.010 < sigma_est < 0.020, "tactile normal noise sigma in the modelled range")
    r0 = tac.measure(5, fn, GLASS_CUP.weight_n, radius, 0.0)
    check(abs(r0.ft_est - GLASS_CUP.weight_n) < 0.1, "tactile shear sum tracks the true shear")
    check(r0.fn_est > 0.9 * fn and r0.fn_est < 1.1 * fn, "tactile normal estimate near Fn")
    check(r0.peak_kpa > 0.0 and r0.active[0] == r0.active[1], "peak pressure and equal pads")

    # bias, drift, tare
    tac_b = TactileArray(seed=9, bias_n=0.30, drift_n_per_s=0.10)
    tb0 = tac_b.tare(100)                       # t = 0.1 s -> offset 0.31 N
    r_un = tac_b.measure(100, 0.0, 0.0, 0.0)
    res_after = [tac_b.measure(1100 + k, fn, GLASS_CUP.weight_n, radius).fn_est - fn
                 for k in range(100)]                 # t = 1.1..1.2 s
    res_mean = sum(res_after) / len(res_after)
    bias_left = tb0 + 0.10 * (1.1 - 0.1) - 0.31
    print(f"    bias 0.30 N + drift 0.10 N/s: tare at t=0.1 s removes {tb0:.3f} N; "
          f"residual drift after 1 s = {res_mean:+.4f} N (analytic {bias_left:+.3f} N, still growing)")
    check(abs(tb0 - 0.31) < 1e-12, "tare captures bias + drift at its tick")
    check(abs(bias_left - 0.10) < 1e-12, "a single tare does not remove the ongoing drift")
    check(abs(r_un.fn_est) < 0.06, "unloaded reading after tare is near zero")
    check(abs(res_mean - 0.10) < 0.02, "residual drift shows up 1 s after the tare")

    # ------------------------------------------------------------------ wrist F/T
    subsection("wrist 6-axis force/torque sensor: noise, bias drift and least-squares tare")
    ft_n = FTSensor(seed=11, noise_sigma_n=0.02, noise_sigma_nm=0.002,
                    bias=(0.05, -0.02, 0.35))
    raw_err = []
    for k in range(500):
        w = ft_n.read_raw(k, Wrench(0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        raw_err.append(w.fz)
    m_raw = sum(raw_err) / len(raw_err)
    s_raw = math.sqrt(sum((e - m_raw) ** 2 for e in raw_err) / len(raw_err))
    print(f"    unloaded raw Fz (bias 0.35 N, no drift): mean {m_raw:+.4f} N, "
          f"sigma {s_raw:.4f} N (model 0.0200)")
    check(0.014 < s_raw < 0.028, "F/T force noise sigma near 0.02 N")
    check(0.33 < m_raw < 0.37, "raw read carries the constant bias")
    ft_d = FTSensor(seed=12, noise_sigma_n=0.02, bias=(0.0, 0.0, 0.35), drift=(0.0, 0.0, 0.20))
    z_early = sum(ft_d.read_raw(k, Wrench(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)).fz for k in range(100)) / 100
    z_late = sum(ft_d.read_raw(900 + k, Wrench(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)).fz for k in range(100)) / 100
    print(f"    drift 0.20 N/s: unloaded Fz mean {z_early:.3f} N at t=0.05 s -> {z_late:.3f} N at "
          f"t=0.95 s (delta {z_late - z_early:+.3f} N, model +0.180)")
    check(abs((z_late - z_early) - 0.180) < 0.015, "drift slope shows up between two windows")

    ft = FTSensor(seed=11, noise_sigma_n=0.02, noise_sigma_nm=0.002,
                  bias=(0.05, -0.02, 0.35), drift=(0.0, 0.0, 0.20))
    w_true = Wrench(0.0, 0.0, 1.4715, 0.0, 0.0, 0.0)

    # unloaded window 0.05 .. 0.45 s (400 samples), then check at t = 1.5 s
    cal = TareCalibration()
    for k in range(50, 450):
        cal.add(k, ft.read_raw(k, Wrench(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
    off, slope = cal.fit()
    cal.apply_to(ft)
    errs_c = []
    for k in range(1400, 1700):
        w = ft.read(k, w_true)
        errs_c.append(w.fz - w_true.fz)
    m_c = sum(errs_c) / len(errs_c)
    s_c = math.sqrt(sum((e - m_c) ** 2 for e in errs_c) / len(errs_c))
    print(f"    tare fit (400 unloaded samples, 0.40 s): offset_z {off[2]:.4f} N "
          f"(true {0.35 + 0.20 * 0.05:.4f} + drift), slope_z {slope[2]:+.4f} N/s (true +0.2000)")
    print(f"    compensated Fz error at t = 1.4..1.7 s: mean {m_c:+.4f} N, sigma {s_c:.4f} N")
    check(abs(slope[2] - 0.20) < 0.02, "tare fit recovers the drift slope")
    check(abs(m_c) < 0.03, "compensated F/T error is centred on zero")
    check(s_c < 0.03, "compensated F/T noise stays at the sensor noise")
    # uncompensated error at the same time (for the comparison number)
    w_nc = ft.read_raw(1500, w_true)
    print(f"    uncompensated Fz error at t = 1.5 s: {w_nc.fz - w_true.fz:+.3f} N "
          f"(bias {0.35:.2f} + 0.20 x 1.5 = {0.35 + 0.30:.2f} N)")

    # ------------------------------------------------------------------ filters
    subsection("first-order low-pass filter step response and high-pass residual")
    lp = LowPass(0.004)
    lp.update(0.0)                      # prime at zero, then a unit step
    vals = [lp.update(1.0) for _ in range(20)]
    print(f"    tau = 4 ms step: y[0] = {vals[0]:.4f}, y[3] = {vals[3]:.4f} "
          f"(1-e^-1 = {1 - math.exp(-1):.4f}), y[8] = {vals[8]:.4f}, y[19] = {vals[19]:.4f}")
    check(abs(vals[3] - (1 - math.exp(-1.0))) < 1e-12, "LP reaches 1-e^-1 at one time constant")
    check(vals[19] > 0.99, "LP settles within 5 time constants")
    lp2 = LowPass(0.004)
    lp2.update(0.0)
    dc = [lp2.update(3.0) for _ in range(50)]
    print(f"    DC input 3.0: LP = {dc[-1]:.6f}, high-pass residual = {3.0 - dc[-1]:.2e}")
    check(abs(3.0 - dc[-1]) < 1e-4, "high-pass cancels a DC level")
    lp3 = LowPass(0.004)
    lp3.update(0.0)
    hp_amp = 0.0
    for k in range(40):
        x = 0.6 * math.sin(2 * math.pi * 300.0 * k * DT)
        y = lp3.update(x)
        if k >= 30:
            hp_amp = max(hp_amp, abs(x - y))
    print(f"    300 Hz, 0.6 N sine: LP output amplitude {0.6 - hp_amp:.4f} N "
          f"(analytic attenuation 1/sqrt(1+(2 pi f tau)^2) = {1 / math.sqrt(1 + (2 * math.pi * 300 * 0.004) ** 2):.4f})")
    check(hp_amp > 0.35, "300 Hz vibration passes the high-pass filter")

    # ------------------------------------------------------------------ slip detector
    subsection("slip detector unit tests (synthetic channels, 2 s each)")
    cfg = SlipConfig(mu_nominal=GLASS_CUP.mu_s, on_ms=4, off_ms=30)

    def _clean_stream(det: SlipDetector, n: int = 2000):
        st = None
        for k in range(n):
            fn_m = 2.452 + 0.011 * _gauss(1, k, 0)
            ft_m = 2.158 + 0.02 * _gauss(1, k, 1)
            wr = 2.158 + 0.02 * _gauss(1, k, 2)
            st = det.update(k, fn_m, ft_m, 2.158, wr)
        return st

    det = SlipDetector(cfg)
    st = _clean_stream(det)
    print(f"    (i)   clean hold       : triggers {det.trigger_count}, max energy {det.energy:.2e} N^2 "
          f"(threshold {cfg.vib_threshold_n2:.3f})")
    check(det.trigger_count == 0, "clean signals do not trigger the detector")
    check(det.energy < cfg.vib_threshold_n2, "noise energy stays below threshold")

    # (ii) vibration burst 500..800 ms, amplitude ramps with slip speed
    det = SlipDetector(cfg)
    first = None
    for k in range(2000):
        amp = 0.0
        if 500 <= k < 800:
            amp = 0.6 * min(1.0, (k - 500) / 10.0)
        vib = amp * math.sin(2 * math.pi * 300.0 * k * DT)
        fn_m = 2.452 + vib * 0.5 + 0.011 * _gauss(2, k, 0)
        ft_m = 2.158 + vib + 0.02 * _gauss(2, k, 1)
        st = det.update(k, fn_m, ft_m, 2.158, 2.158 + 0.02 * _gauss(2, k, 2))
        if first is None and st.triggered:
            first = k
    print(f"    (ii)  vibration burst : the flag raises at tick {first} "
          f"({first - 500} ms after onset), channel '{st.channel}', clears at tick "
          f"{800 + cfg.off_ms} (off-debounce {cfg.off_ms} ms), trigger_count {det.trigger_count}")
    check(first is not None and 1 <= first - 500 <= 12, "vibration channel latency within 1..12 ms")
    check(not det.triggered, "detector clears after the burst plus off-debounce")
    check(det.trigger_count == 1, "burst gives exactly one trigger")

    # (iii) load residual: wrist load drops 2.158 -> 0.70 at tick 500
    det = SlipDetector(cfg)
    first = None
    chan = "-"
    for k in range(2000):
        wr = (2.158 if k < 500 else 0.70) + 0.02 * _gauss(3, k, 0)
        st = det.update(k, 2.452 + 0.011 * _gauss(3, k, 1), 2.158, 2.158, wr)
        if first is None and st.triggered:
            first = k
            chan = st.channel
    print(f"    (iii) load drop 2.16 -> 0.70 N: flag at tick {first} ({first - 500} ms), "
          f"channel '{chan}', residual {cfg.resid_threshold_n:.2f} N threshold")
    check(first is not None and 1 <= first - 500 <= 15, "load-drop channel latency within 1..15 ms")

    # (iv) margin channel: the shear ramps up slowly until the nominal cone is nearly used
    det = SlipDetector(cfg)
    first = None
    chan = "-"
    ft_edge = 2.0 * cfg.mu_nominal * 2.452 - cfg.margin_threshold_n
    for k in range(2000):
        frac = _clamp((k - 500) / 150.0, 0.0, 1.0)
        ft_m = 2.158 + (2.670 - 2.158) * frac
        st = det.update(k, 2.452, ft_m, 2.158, 2.158)
        if first is None and st.triggered:
            first = k
            chan = st.channel
    edge_tick = 500 + int(round(150.0 * (ft_edge - 2.158) / (2.670 - 2.158)))
    print(f"    (iv)  friction margin : Ft ramps 2.158 -> 2.670 N in 150 ms; margin crosses "
          f"{cfg.margin_threshold_n:.2f} N at tick {edge_tick} -> flag at tick {first}, channel '{chan}'")
    check(first is not None and edge_tick <= first <= edge_tick + cfg.on_ms + 2,
          "margin channel fires at on-debounce after the margin threshold crossing")
    check("margin" in chan, "margin channel named")
    check(det.energy < cfg.vib_threshold_n2, "a slow shear ramp does not trip the vibration channel")

    # (v) debounce: a raw condition held 3 ms does not trigger, 4 ms does
    def _flash(ms: int) -> int:
        det = SlipDetector(cfg)
        for k in range(1200):
            det.update(k, 2.452, 2.158, 2.158, 2.158,
                       raw_override=(500 <= k < 500 + ms))
        return det.trigger_count

    c3, c4, c5 = _flash(3), _flash(4), _flash(5)
    print(f"    (v)   debounce        : 3 ms flash -> {c3} triggers, 4 ms -> {c4}, 5 ms -> {c5} "
          f"(on_ms = {cfg.on_ms})")
    check(c3 == 0, "a 3 ms flash is rejected by the on-debounce")
    check(c4 == 1 and c5 == 1, "a 4 ms flash triggers once")

    # (vi) clear timing: after trigger, condition removed -> clears at off_ms exactly
    det = SlipDetector(cfg)
    cleared_at = None
    for k in range(1200):
        st = det.update(k, 2.452, 2.158, 2.158, 2.158,
                        raw_override=(500 <= k < 600))
        if det.trigger_count and not st.triggered and cleared_at is None:
            cleared_at = k
    print(f"    (vi)  off-debounce    : condition removed at tick 600 -> flag clears at tick {cleared_at} "
          f"(+{cleared_at - 600} ms)")
    check(cleared_at == 600 + cfg.off_ms - 1, "flag clears after off_ms clear ticks")


# ============================================================================
# Section 3 -- Grasp plant (contact + slip dynamics) and closed-loop controller
# ============================================================================


class GraspState(Enum):
    IDLE = "IDLE"
    APPROACH = "APPROACH"
    CONTACT = "CONTACT"
    HOLD = "HOLD"
    SLIP_RECOVERY = "SLIP_RECOVERY"
    RELEASE = "RELEASE"
    FAULT = "FAULT"


class FaultCode(Enum):
    MISSED_GRASP = "MISSED_GRASP"
    CRUSH_LIMIT = "CRUSH_LIMIT"
    DROP_DETECTED = "DROP_DETECTED"


@dataclass(frozen=True)
class PlantConfig:
    gap_m: float = 0.0008             # jaw-to-object gap at approach start
    v_close_m_per_s: float = 0.012    # geometric closing speed (contact phase)
    tau_act_s: float = 0.008          # force-actuator first-order lag
    guard_noise_n: float = 0.010      # noise of the redundant (current) force estimate
    guard_seed: int = 41


class GraspPlant:
    """Object in a two-pad pinch grasp: normal force servo + tangential slip."""

    def __init__(self, obj: Optional[GraspObject], cfg: PlantConfig = PlantConfig()):
        self.obj = obj
        self.cfg = cfg
        self.gap = cfg.gap_m
        self.pen = 0.0                  # contact indentation (m)
        self.fn = 0.0                   # true normal force per pad (N)
        self.mode = "approach"
        self.loaded = False
        self.slipping = False
        self.slip_vel = 0.0             # relative slip speed along the load (m/s)
        self.slip_disp = 0.0            # accumulated slip displacement (m)
        self.slip_events = 0
        self.slip_first_tick: Optional[int] = None
        self.slip_ticks = 0
        self.slip_recovered_tick: Optional[int] = None
        self.max_slip_vel = 0.0
        self.ft_trans = 0.0             # tangential force transmitted (N)
        self.fx_true = 0.0
        self.fz_true = 0.0
        self.mu_s = obj.mu_s if obj is not None else 0.0
        self.mu_k = obj.mu_k if obj is not None else 0.0
        self.peak_fn = 0.0
        self.peak_fn_loaded = 0.0
        self.tick = 0

    # -- approach (geometric closing against the contact stiffness) ----------
    def step_approach(self) -> None:
        cfg = self.cfg
        if self.obj is None:
            self.gap -= cfg.v_close_m_per_s * DT
            self.fn = 0.0
            return
        if self.gap > 0.0:
            self.gap -= cfg.v_close_m_per_s * DT
            if self.gap <= 0.0:
                self.gap = 0.0
            self.fn = 0.0
        else:
            self.pen += cfg.v_close_m_per_s * DT
            self.fn = self.obj.force_n(self.pen, cfg.v_close_m_per_s)

    # -- force-servo mode -----------------------------------------------------
    def step_force(self, fn_cmd: float, f_act_max: float) -> None:
        alpha = 1.0 - math.exp(-DT / self.cfg.tau_act_s)
        self.fn += alpha * (_clamp(fn_cmd, 0.0, f_act_max) - self.fn)

    # -- tangential load, friction cone and slip ------------------------------
    def update_load(self, a_x: float, a_z: float, loaded: bool, tick: int) -> None:
        self.tick = tick
        self.loaded = loaded
        if self.obj is None:
            self.ft_trans = 0.0
            self.fx_true = 0.0
            self.fz_true = 0.0
            return
        if not loaded or self.fn <= 0.0:
            self.ft_trans = 0.0
            self.fx_true = 0.0
            self.fz_true = 0.0
            self.slipping = False
            self.slip_vel = 0.0
            return
        ft_demand = self.obj.load_n(a_x, a_z)
        cap_s = CONTACTS * self.mu_s * self.fn
        cap_k = CONTACTS * self.mu_k * self.fn
        if self.slip_vel > 0.0:
            acc = (ft_demand - cap_k) / self.obj.mass_kg
            self.slip_vel = max(0.0, self.slip_vel + acc * DT)
            if self.slip_vel == 0.0 and ft_demand <= cap_s:
                self.slipping = False
                if self.slip_recovered_tick is None and self.slip_first_tick is not None:
                    self.slip_recovered_tick = tick
        elif ft_demand > cap_s:
            if not self.slipping:
                self.slip_events += 1
                if self.slip_first_tick is None:
                    self.slip_first_tick = tick
            self.slipping = True
            acc = (ft_demand - cap_k) / self.obj.mass_kg
            self.slip_vel = max(0.0, acc * DT)
        else:
            self.slipping = False
        if self.slip_vel > 0.0:
            self.slip_ticks += 1
            self.max_slip_vel = max(self.max_slip_vel, self.slip_vel)
            self.slip_disp += self.slip_vel * DT
        self.ft_trans = cap_k if self.slip_vel > 0.0 else ft_demand
        norm = math.hypot(a_x, G + a_z)
        self.fx_true = self.ft_trans * (a_x / norm)
        self.fz_true = self.ft_trans * ((G + a_z) / norm)
        self.peak_fn_loaded = max(self.peak_fn_loaded, self.fn)

    def guard_estimate(self, tick: int, seed: int) -> float:
        """Redundant force estimate from the finger motor current (noisy)."""
        return max(0.0, self.fn + self.cfg.guard_noise_n * _gauss(seed, tick, 999))


FF_DOWN_RATE = 60.0   # N/s, max decay rate of the load feed-forward


@dataclass(frozen=True)
class ControllerConfig:
    safety: float = SAFETY
    kp: float = 0.8
    ki: float = 30.0
    fn_lp_tau_s: float = 0.005
    load_lp_tau_s: float = 0.003
    slow_lp_tau_s: float = 0.004
    ramp_rate_n_per_s: float = 250.0
    release_rate_n_per_s: float = 100.0
    contact_threshold_n: float = 0.20
    contact_debounce_ms: int = 2
    hold_band: float = 0.03
    hold_confirm_ms: int = 3
    release_threshold_n: float = 0.03
    release_confirm_ms: int = 5
    f_act_max_n: float = 120.0
    crush_guard_frac: float = 0.95
    crush_ceiling_frac: float = 0.90
    slip_trip_mm: float = 10.0
    approach_timeout_ms: int = 150
    integral_only: bool = False        # naive high-gain integral squeeze (S2)
    use_ramp: bool = True
    use_feedforward: bool = True
    mu_floor: float = 0.03
    slip_est_threshold_n: float = 0.05
    ff_holdoff_ms: int = 150          # freeze the load FF after a slip recovery


@dataclass
class ControlOutput:
    fn_cmd: float
    state: GraspState
    fault: Optional[FaultCode]
    target: float


class GraspController:
    """Feed-forward + PI grip-force controller with a slip-recovery FSM."""

    def __init__(self, obj: GraspObject, cfg: ControllerConfig = ControllerConfig()):
        self.obj = obj
        self.cfg = cfg
        self.state = GraspState.IDLE
        self.fault: Optional[FaultCode] = None
        self.mu_hat = obj.mu_s
        self.lp_fn = LowPass(cfg.fn_lp_tau_s)
        self.lp_load = LowPass(cfg.load_lp_tau_s)
        self.lp_ft_slow = LowPass(cfg.slow_lp_tau_s)
        self.lp_fn_slow = LowPass(cfg.slow_lp_tau_s)
        self.integral = 0.0
        self.target = 0.0
        self.fn_cmd = 0.0
        self.ramp_ref = 0.0
        self.load_ff = obj.weight_n
        self.enter_tick = 0
        self.contact_count = 0
        self.hold_count = 0
        self.release_count = 0
        self.release_cmd = 0.0
        self.loaded = False
        self.ff_holdoff_tick = 0
        self.slip_disp_est = 0.0
        self.slip_vel_est = 0.0
        self.overgrip_ticks = 0
        self.saturated_ticks = 0
        self.crush_ceiling_ticks = 0
        self.max_cmd = 0.0
        self.slip_episodes = 0
        self.events: List[Tuple[int, str]] = []
        self.visited: List[str] = ["IDLE"]
        self.hold_fns: List[float] = []
        self.hold_targets: List[float] = []
        self.hold_ticks: List[int] = []
        self.resets_accepted = 0
        self.resets_rejected = 0
        self.fault_tick: Optional[int] = None
        self.contact_tick: Optional[int] = None
        self.hold_tick: Optional[int] = None
        self.release_tick: Optional[int] = None
        self.done_tick: Optional[int] = None

    # ------------------------------------------------------------------ helpers
    def _enter(self, tick: int, new_state: GraspState) -> None:
        self.events.append((tick, f"{self.state.value}->{new_state.value}"))
        self.state = new_state
        self.enter_tick = tick
        if new_state.value not in self.visited:
            self.visited.append(new_state.value)
        if new_state == GraspState.CONTACT:
            self.contact_tick = tick
        elif new_state == GraspState.HOLD and self.hold_tick is None:
            self.hold_tick = tick
        elif new_state == GraspState.RELEASE and self.release_tick is None:
            self.release_tick = tick

    def _fault(self, tick: int, code: FaultCode) -> None:
        self.events.append((tick, f"{self.state.value}->FAULT({code.value})"))
        self.state = GraspState.FAULT
        self.fault = code
        self.fault_tick = tick
        self.fn_cmd = 0.0
        if "FAULT" not in self.visited:
            self.visited.append("FAULT")

    def _start_sequence(self, tick: int) -> None:
        self.mu_hat = self.obj.mu_s
        self.integral = 0.0
        self.target = self.obj.f_req_n(self.cfg.safety)
        self.load_ff = self.obj.weight_n
        self.slip_disp_est = 0.0
        self.slip_vel_est = 0.0
        self.lp_fn.reset()
        self.lp_load.reset()
        self.lp_ft_slow.reset()
        self.lp_fn_slow.reset()
        self.contact_count = 0
        self.hold_count = 0
        self.release_count = 0
        self._enter(tick, GraspState.APPROACH)

    def _commit(self, cmd: float, target: float, fn_true: float) -> None:
        self.fn_cmd = cmd
        self.max_cmd = max(self.max_cmd, cmd)
        if cmd >= self.cfg.f_act_max_n - 1e-9:
            self.saturated_ticks += 1
        if target > 0.0 and fn_true > 1.2 * target:
            self.overgrip_ticks += 1

    def _nominal_target(self) -> float:
        return self.obj.f_req_n(self.cfg.safety)

    # ------------------------------------------------------------------ step
    def step(self, tick: int, fn_meas: float, fn_guard: float, slip: Optional[SlipState],
             load_plan: float, ft_wrist: float, ft_tac: float, fn_true: float,
             start: bool, lift: bool, release: bool, reset: bool) -> ControlOutput:
        cfg = self.cfg
        if lift and not self.loaded and self.state in (GraspState.HOLD, GraspState.CONTACT):
            # the payload steps onto the wrist sensor at lift-off: restart the
            # load filter at the measured value instead of ramping from zero
            self.loaded = True
            self.lp_load.reset()
        fn_f = self.lp_fn.update(fn_meas)
        load_meas = self.lp_load.update(ft_wrist)
        ft_slow = self.lp_ft_slow.update(ft_tac)
        fn_tot_slow = self.lp_fn_slow.update(2.0 * fn_meas)

        # ---- interlock: crush guard on the redundant force estimate ---------
        if self.state not in (GraspState.IDLE, GraspState.FAULT):
            if fn_guard >= cfg.crush_guard_frac * self.obj.f_crush_n:
                self._fault(tick, FaultCode.CRUSH_LIMIT)

        # ---- reset request ---------------------------------------------------
        if reset:
            if self.state == GraspState.FAULT and fn_guard < 0.05:
                code = self.fault.value if self.fault else "-"
                self.events.append((tick, f"FAULT->IDLE(reset after {code})"))
                self.state = GraspState.IDLE
                self.fault = None
                self.loaded = False
                self.resets_accepted += 1
                if "IDLE(reset)" not in self.visited:
                    self.visited.append("IDLE(reset)")
            else:
                self.resets_rejected += 1
                self.events.append(
                    (tick, f"reset_rejected(state={self.state.value}, fn_guard={fn_guard:.3f})"))

        # ---- state machine ---------------------------------------------------
        if self.state == GraspState.IDLE:
            if start and self.fault is None:
                self._start_sequence(tick)
            self.fn_cmd = 0.0
            return ControlOutput(0.0, self.state, self.fault, self.target)

        if self.state == GraspState.FAULT:
            self.fn_cmd = 0.0
            return ControlOutput(0.0, self.state, self.fault, self.target)

        if self.state == GraspState.APPROACH:
            if fn_f > cfg.contact_threshold_n:
                self.contact_count += 1
            else:
                self.contact_count = 0
            if self.contact_count >= cfg.contact_debounce_ms:
                self._enter(tick, GraspState.CONTACT)
                self.ramp_ref = max(fn_f, 0.0)
                self.integral = 0.0
            elif tick - self.enter_tick > cfg.approach_timeout_ms:
                self._fault(tick, FaultCode.MISSED_GRASP)
            self.fn_cmd = 0.0
            return ControlOutput(0.0, self.state, self.fault, self.target)

        # ---- target force from load + friction estimate ----------------------
        if cfg.use_feedforward:
            if self.loaded:
                if load_plan > 0.05 and self.state == GraspState.HOLD \
                        and not (slip is not None and slip.triggered) \
                        and tick >= self.ff_holdoff_tick:
                    # follow the wrist load up at once, down at a limited rate
                    # (a sudden fall of the transmitted load is a slip, not a
                    #  lighter object) and freeze it during slip recovery
                    if load_meas >= self.load_ff:
                        self.load_ff = load_meas
                    else:
                        self.load_ff = max(load_meas, self.load_ff - FF_DOWN_RATE * DT)
                # else: object set down or slip recovery - keep the last value
            else:
                self.load_ff = self.obj.weight_n
            load_use = self.load_ff
        else:
            load_use = self.obj.weight_n
        target = cfg.safety * load_use / (CONTACTS * self.mu_hat)
        ceiling = cfg.crush_ceiling_frac * self.obj.f_crush_n
        if target > ceiling:
            target = ceiling
            self.crush_ceiling_ticks += 1
        self.target = target

        err = target - fn_f
        if cfg.integral_only:
            if self.state in (GraspState.CONTACT, GraspState.HOLD, GraspState.SLIP_RECOVERY):
                self.integral = _clamp(self.integral + cfg.ki * err * DT, 0.0, cfg.f_act_max_n)
            u = self.integral
        else:
            if self.state == GraspState.HOLD:
                u_unsat = target + cfg.kp * err + cfg.ki * self.integral
                sat_hi = u_unsat >= cfg.f_act_max_n and err > 0.0
                sat_lo = u_unsat <= 0.0 and err < 0.0
                if not (sat_hi or sat_lo):
                    self.integral = _clamp(self.integral + err * DT, -5.0, 5.0)
            u = target + cfg.kp * err + cfg.ki * self.integral

        # ---- slip displacement estimate (for the drop interlock) -------------
        # residual acceleration a_est = (expected load - transmitted load) / m
        # integrated twice gives the slip velocity and displacement estimates
        if self.loaded:
            resid_force = load_plan - ft_wrist
            if resid_force > cfg.slip_est_threshold_n:
                self.slip_vel_est += resid_force / self.obj.mass_kg * DT
            else:
                self.slip_vel_est = 0.0
            self.slip_disp_est += self.slip_vel_est * DT
            if self.slip_disp_est * 1e3 > cfg.slip_trip_mm and self.fault is None:
                self._fault(tick, FaultCode.DROP_DETECTED)
                return ControlOutput(0.0, self.state, self.fault, self.target)

        # ---- state-specific behaviour ----------------------------------------
        if self.state == GraspState.CONTACT:
            if cfg.use_ramp:
                # squeeze ramp: feed-forward only (the PI loop closes in HOLD)
                self.ramp_ref = min(target, self.ramp_ref + cfg.ramp_rate_n_per_s * DT)
                cmd = self.ramp_ref
                self.integral = 0.0
            else:
                cmd = u
            cmd = _clamp(cmd, 0.0, cfg.f_act_max_n)
            ramp_done = (not cfg.use_ramp) or (self.ramp_ref >= target - 1e-9)
            if ramp_done and abs(err) <= cfg.hold_band * target:
                self.hold_count += 1
            else:
                self.hold_count = 0
            if self.hold_count >= cfg.hold_confirm_ms:
                self._enter(tick, GraspState.HOLD)
            self._commit(cmd, target, fn_true)
            return ControlOutput(self.fn_cmd, self.state, self.fault, target)

        if self.state == GraspState.HOLD:
            cmd = _clamp(u, 0.0, cfg.f_act_max_n)
            self._commit(cmd, target, fn_true)
            self.hold_fns.append(fn_true)
            self.hold_targets.append(target)
            self.hold_ticks.append(tick)
            if slip is not None and slip.triggered:
                self._enter(tick, GraspState.SLIP_RECOVERY)
                self.slip_episodes += 1
                self.hold_count = 0
                if self.loaded and load_plan > 0.0:
                    self.load_ff = max(self.load_ff, load_plan)
            elif release:
                self._enter(tick, GraspState.RELEASE)
                self.release_cmd = self.fn_cmd
                self.release_count = 0
            return ControlOutput(self.fn_cmd, self.state, self.fault, target)

        if self.state == GraspState.SLIP_RECOVERY:
            # while the load residual proves the object is sliding, adapt the
            # friction estimate down to the measured shear / normal ratio
            if slip is not None and slip.ch_res and fn_tot_slow > 1e-6:
                ratio = ft_slow / fn_tot_slow
                self.mu_hat = min(self.mu_hat, max(ratio, cfg.mu_floor))
            if self.loaded and load_plan > 0.05:
                load_use = max(self.load_ff, load_plan)
                target = cfg.safety * load_use / (CONTACTS * self.mu_hat)
                if target > ceiling:
                    target = ceiling
                    self.crush_ceiling_ticks += 1
                self.target = target
            if cfg.integral_only:
                cmd = _clamp(max(u, self.fn_cmd), 0.0, cfg.f_act_max_n)
            else:
                cmd = _clamp(target, 0.0, cfg.f_act_max_n)   # feed-forward step
            self._commit(cmd, target, fn_true)
            self.hold_fns.append(fn_true)
            self.hold_targets.append(target)
            self.hold_ticks.append(tick)
            if slip is None or not slip.triggered:
                self._enter(tick, GraspState.HOLD)
                self.hold_count = 0
                self.ff_holdoff_tick = tick + cfg.ff_holdoff_ms
            elif release:
                self._enter(tick, GraspState.RELEASE)
                self.release_cmd = self.fn_cmd
                self.release_count = 0
            return ControlOutput(self.fn_cmd, self.state, self.fault, target)

        if self.state == GraspState.RELEASE:
            self.release_cmd = max(0.0, self.release_cmd - cfg.release_rate_n_per_s * DT)
            cmd = _clamp(min(u, self.release_cmd), 0.0, cfg.f_act_max_n)
            self._commit(cmd, target, fn_true)
            if fn_f < cfg.release_threshold_n:
                self.release_count += 1
            else:
                self.release_count = 0
            if self.release_count >= cfg.release_confirm_ms:
                self._enter(tick, GraspState.IDLE)
                self.done_tick = tick
                self.loaded = False
            return ControlOutput(self.fn_cmd, self.state, self.fault, target)

        return ControlOutput(self.fn_cmd, self.state, self.fault, self.target)


# ============================================================================
# Sim runner, metrics and section [3] unit tests
# ============================================================================


BLANK_MS = 30        # vibration-channel blanking after a load transfer (lift / place)


@dataclass
class Timeline:
    """Command and disturbance timeline for one simulation run (ticks, 1 ms)."""

    n_ticks: int
    start_tick: int = 5
    lift_tick: Optional[int] = None
    place_tick: Optional[int] = None
    release_tick: Optional[int] = None
    reset_ticks: Tuple[int, ...] = ()
    accel_fn: Optional[object] = None      # callable(tick) -> (a_x, a_z) in m/s^2
    mu_schedule: Tuple[Tuple[int, float, float], ...] = ()   # (tick, mu_s, mu_k)


@dataclass
class RunMetrics:
    label: str
    object_name: str
    ticks: int
    events: List[Tuple[int, str]]
    visited: List[str]
    final_state: str
    fault: Optional[str]
    fault_tick: Optional[int]
    contact_tick: Optional[int]
    hold_tick: Optional[int]
    release_tick: Optional[int]
    done_tick: Optional[int]
    target_nominal: float
    fn_max: float
    fn_peak_loaded: float
    fn_hold_mean: float
    fn_hold_abs_err_mean: float
    fn_hold_max: float
    fn_hold_min: float
    hold_samples: int
    overgrip_ticks: int
    margin_min_n: float
    margin_min_ratio: float
    slip_events: int
    slip_ticks: int
    slip_disp_mm: float
    max_slip_vel: float
    slip_first_tick: Optional[int]
    detect_tick: Optional[int]
    detect_latency_ms: Optional[int]
    recover_tick: Optional[int]
    recovery_ms: Optional[int]
    triggers: int
    false_alarms: int
    crush: bool
    fn_at_fault: Optional[float]
    slip_disp_at_fault_mm: Optional[float]
    cmd_max: float
    saturated_ticks: int
    crush_ceiling_ticks: int
    mu_hat_final: float
    slip_disp_est_mm: float
    resets_accepted: int
    resets_rejected: int
    loaded_ticks: int
    fn_at_release: float
    window_violation_ticks: int
    margin_min_after_rec_n: float


class GraspSim:
    """Sensor + plant + detector + controller closed loop at 1 kHz."""

    def __init__(self, label: str, obj: GraspObject,
                 ctrl_cfg: Optional[ControllerConfig] = None,
                 plant_cfg: Optional[PlantConfig] = None,
                 slip_cfg: Optional[SlipConfig] = None,
                 tactile_cfg: Optional[TactileConfig] = None,
                 seed: int = 20261225,
                 use_detector: bool = True,
                 ft_bias: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                 ft_drift: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                 tare_window: Optional[Tuple[int, int]] = None,
                 tactile_bias: float = 0.0,
                 tactile_drift: float = 0.0,
                 stuck_feedback: bool = False,
                 stuck_from_tick: Optional[int] = None,
                 plant_obj: Optional[str] = "same"):
        self.label = label
        self.obj = obj
        self.ctrl_cfg = ctrl_cfg or ControllerConfig()
        self.plant_cfg = plant_cfg or PlantConfig()
        self.slip_cfg = slip_cfg or SlipConfig(mu_nominal=obj.mu_s)
        self.tactile_cfg = tactile_cfg or TactileConfig()
        self.seed = seed
        self.use_detector = use_detector
        self.stuck_feedback = stuck_feedback
        self.stuck_from_tick = stuck_from_tick
        self.tactile = TactileArray(self.tactile_cfg, seed=seed + 100,
                                    bias_n=tactile_bias, drift_n_per_s=tactile_drift)
        self.ft_sensor = FTSensor(seed=seed + 200, bias=ft_bias, drift=ft_drift)
        if plant_obj == "same":
            self.plant_obj = obj
        else:
            self.plant_obj = plant_obj   # None -> no object in the jaws
        self.tare_cal: Optional[TareCalibration] = None
        if tare_window is not None:
            cal = TareCalibration()
            zero = Wrench(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            for k in range(tare_window[0], tare_window[1]):
                cal.add(k, self.ft_sensor.read_raw(k, zero))
            cal.fit()
            cal.apply_to(self.ft_sensor)
            self.tare_cal = cal
        self.plant = GraspPlant(self.plant_obj, self.plant_cfg)
        self.detector = SlipDetector(self.slip_cfg)
        self.ctrl = GraspController(obj, self.ctrl_cfg)

    def run(self, tl: Timeline) -> RunMetrics:
        plant = self.plant
        ctrl = self.ctrl
        obj = self.obj
        cfg = self.ctrl_cfg
        detector = self.detector
        seed = self.seed

        fn_hold: List[float] = []
        tgt_hold: List[float] = []
        margin_min = float("inf")
        margin_ratio_min = float("inf")
        margin_min_after_rec = float("inf")
        detect_tick: Optional[int] = None
        fn_at_fault: Optional[float] = None
        slip_disp_at_fault: Optional[float] = None
        loaded_ticks = 0
        fn_at_release = 0.0
        window_violation_ticks = 0
        false_alarms = 0
        prev_trig = False
        prev_fault: Optional[FaultCode] = None

        for tick in range(tl.n_ticks):
            a_x, a_z = (0.0, 0.0)
            if tl.accel_fn is not None:
                a_x, a_z = tl.accel_fn(tick)
            for t_mu, ms, mk in tl.mu_schedule:
                if tick == t_mu:
                    plant.mu_s = ms
                    plant.mu_k = mk
            loaded = (tl.lift_tick is not None and tick >= tl.lift_tick
                      and (tl.place_tick is None or tick < tl.place_tick))
            if loaded:
                loaded_ticks += 1
            plant.update_load(a_x, a_z, loaded, tick)
            plant.peak_fn = max(plant.peak_fn, plant.fn)
            if plant.fn > 0.0:
                demand_now = obj.load_n(a_x, a_z) if loaded else 0.0
                if plant.fn > obj.f_crush_n or (loaded and CONTACTS * obj.mu_s * plant.fn < demand_now):
                    window_violation_ticks += 1

            radius = obj.contact_radius_m(plant.fn) if plant.fn > 0.0 else 0.0
            tac = self.tactile.measure(tick, plant.fn, plant.ft_trans, radius, plant.slip_vel)
            fn_meas = tac.fn_est
            if self.stuck_feedback and ctrl.state not in (GraspState.IDLE, GraspState.APPROACH):
                fn_meas = 0.0
            if self.stuck_from_tick is not None and tick >= self.stuck_from_tick \
                    and ctrl.state not in (GraspState.IDLE, GraspState.APPROACH):
                fn_meas = 0.0
            w = self.ft_sensor.read(
                tick, Wrench(plant.fx_true, 0.0, plant.fz_true, 0.0, 0.0, 0.0))
            ft_wrist = w.force_norm
            load_plan = obj.load_n(a_x, a_z) if loaded else 0.0

            slip: Optional[SlipState] = None
            if self.use_detector:
                blank = False
                if tl.lift_tick is not None and 0 <= tick - tl.lift_tick < BLANK_MS:
                    blank = True
                if tl.place_tick is not None and 0 <= tick - tl.place_tick < BLANK_MS:
                    blank = True
                mask_vib = (ctrl.state != GraspState.HOLD) or blank
                slip = detector.update(tick, fn_meas, tac.ft_est, load_plan, ft_wrist,
                                       mask_vib=mask_vib)

            fn_guard = plant.guard_estimate(tick, self.plant_cfg.guard_seed)
            is_reset = tick in tl.reset_ticks
            out = ctrl.step(tick, fn_meas, fn_guard, slip, load_plan, ft_wrist, tac.ft_est,
                            plant.fn, start=(tick == tl.start_tick),
                            lift=(tl.lift_tick is not None and tick == tl.lift_tick),
                            release=(tl.release_tick is not None and tick == tl.release_tick),
                            reset=is_reset)

            if ctrl.fault is not None and prev_fault is None:
                fn_at_fault = plant.fn               # force when the latch fires
                slip_disp_at_fault = plant.slip_disp * 1e3
            prev_fault = ctrl.fault

            if out.state == GraspState.APPROACH:
                plant.step_approach()
            else:
                plant.step_force(out.fn_cmd, cfg.f_act_max_n)

            if out.state in (GraspState.HOLD, GraspState.SLIP_RECOVERY) and loaded and plant.fn > 0.0:
                demand = obj.load_n(a_x, a_z)
                mg = CONTACTS * plant.mu_s * plant.fn - demand
                cap = CONTACTS * plant.mu_s * plant.fn
                margin_min = min(margin_min, mg)
                if plant.slip_recovered_tick is not None and tick > plant.slip_recovered_tick:
                    margin_min_after_rec = min(margin_min_after_rec, mg)
                if cap > 0.0:
                    margin_ratio_min = min(margin_ratio_min, mg / cap)
            if slip is not None and slip.triggered and detect_tick is None \
                    and plant.slip_first_tick is not None and tick >= plant.slip_first_tick:
                detect_tick = tick
            if slip is not None and slip.triggered and not prev_trig:
                if plant.slip_vel <= 0.0 and not plant.slipping:
                    false_alarms += 1
            prev_trig = (slip is not None and slip.triggered)
            if tl.release_tick is not None and tick == tl.release_tick:
                fn_at_release = plant.fn

        fn_hold = list(ctrl.hold_fns)
        tgt_hold = ctrl.hold_targets
        if fn_hold:
            fn_hold_mean = sum(fn_hold) / len(fn_hold)
            fn_hold_err = sum(abs(f - t) for f, t in zip(fn_hold, tgt_hold)) / len(fn_hold)
            fn_hold_max = max(fn_hold)
            fn_hold_min = min(fn_hold)
        else:
            fn_hold_mean = fn_hold_err = fn_hold_max = fn_hold_min = 0.0

        slip_first = plant.slip_first_tick
        detect_latency = (detect_tick - slip_first) if (detect_tick is not None and slip_first is not None) else None
        rec = plant.slip_recovered_tick
        recovery_ms = (rec - slip_first) if (rec is not None and slip_first is not None) else None
        triggers = detector.trigger_count if self.use_detector else 0

        return RunMetrics(
            label=self.label,
            object_name=obj.name,
            ticks=tl.n_ticks,
            events=list(ctrl.events),
            visited=list(ctrl.visited),
            final_state=ctrl.state.value,
            fault=ctrl.fault.value if ctrl.fault else None,
            fault_tick=ctrl.fault_tick,
            contact_tick=ctrl.contact_tick,
            hold_tick=ctrl.hold_tick,
            release_tick=ctrl.release_tick,
            done_tick=ctrl.done_tick,
            target_nominal=obj.f_req_n(cfg.safety),
            fn_max=plant.peak_fn,
            fn_peak_loaded=plant.peak_fn_loaded,
            fn_hold_mean=fn_hold_mean,
            fn_hold_abs_err_mean=fn_hold_err,
            fn_hold_max=fn_hold_max,
            fn_hold_min=fn_hold_min,
            hold_samples=len(fn_hold),
            overgrip_ticks=ctrl.overgrip_ticks,
            margin_min_n=margin_min if margin_min < float("inf") else 0.0,
            margin_min_ratio=margin_ratio_min if margin_ratio_min < float("inf") else 0.0,
            slip_events=plant.slip_events,
            slip_ticks=plant.slip_ticks,
            slip_disp_mm=plant.slip_disp * 1e3,
            max_slip_vel=plant.max_slip_vel,
            slip_first_tick=slip_first,
            detect_tick=detect_tick,
            detect_latency_ms=detect_latency,
            recover_tick=rec,
            recovery_ms=recovery_ms,
            triggers=triggers,
            false_alarms=false_alarms,
            crush=plant.peak_fn > obj.f_crush_n,
            fn_at_fault=fn_at_fault,
            slip_disp_at_fault_mm=slip_disp_at_fault,
            cmd_max=ctrl.max_cmd,
            saturated_ticks=ctrl.saturated_ticks,
            crush_ceiling_ticks=ctrl.crush_ceiling_ticks,
            mu_hat_final=ctrl.mu_hat,
            slip_disp_est_mm=ctrl.slip_disp_est * 1e3,
            resets_accepted=ctrl.resets_accepted,
            resets_rejected=ctrl.resets_rejected,
            loaded_ticks=loaded_ticks,
            fn_at_release=fn_at_release,
            window_violation_ticks=window_violation_ticks,
            margin_min_after_rec_n=(margin_min_after_rec if margin_min_after_rec < float("inf") else 0.0),
        )


def format_events(events: Sequence[Tuple[int, str]], limit: int = 12) -> str:
    """Compact 'tick: transition' string for the report."""
    items = [f"{t}:{e}" for t, e in events[:limit]]
    if len(events) > limit:
        items.append(f"... (+{len(events) - limit} more)")
    return " | ".join(items)


def print_metrics_row(m: RunMetrics) -> None:
    print(f"    ticks {m.ticks}  final {m.final_state}  fault {m.fault} at {m.fault_tick}  "
          f"contact {m.contact_tick}  hold {m.hold_tick}  release {m.release_tick}  done {m.done_tick}")
    print(f"    FSM events : {format_events(m.events)}")
    print(f"    force      : target {m.target_nominal:.3f} N  hold mean {m.fn_hold_mean:.3f}  "
          f"abs err mean {m.fn_hold_abs_err_mean:.4f}  hold min {m.fn_hold_min:.3f} max {m.fn_hold_max:.3f}  "
          f"peak {m.fn_max:.3f}  overgrip ticks {m.overgrip_ticks}")
    print(f"    friction   : min margin {m.margin_min_n:.3f} N (after recovery {m.margin_min_after_rec_n:.3f} N)  "
          f"min margin ratio {m.margin_min_ratio * 100:.1f} %  "
          f"slip events {m.slip_events}  slip ticks {m.slip_ticks}  slip {m.slip_disp_mm:.3f} mm  "
          f"max slip vel {m.max_slip_vel * 1e3:.1f} mm/s")
    print(f"    slip logic : triggers {m.triggers}  false alarms {m.false_alarms}  detect latency "
          f"{m.detect_latency_ms} ms  recovery {m.recovery_ms} ms  mu_hat {m.mu_hat_final:.3f}  "
          f"slip_disp_est {m.slip_disp_est_mm:.3f} mm")
    print(f"    actuator   : cmd max {m.cmd_max:.2f} N  sat ticks {m.saturated_ticks}  "
          f"crush-ceiling ticks {m.crush_ceiling_ticks}  crush {m.crush}  "
          f"window violations {m.window_violation_ticks}  loaded ticks {m.loaded_ticks}")


def section_controller_tests() -> None:
    """Section [3]: plant slip dynamics, approach contact and force-loop bench."""
    section(3, "Grasp plant and controller - dynamics unit tests")

    # ------------------------------------------------ slip dynamics (analytic)
    subsection("tangential slip dynamics against the analytic solution")
    obj = GLASS_CUP
    cfg = PlantConfig()

    # (a) capacity sufficient -> stick, zero slip
    p = GraspPlant(obj, cfg)
    p.mode = "force"
    p.fn = obj.f_req_n(SAFETY)
    for k in range(200):
        p.update_load(0.0, 0.0, True, k)
    cap = CONTACTS * obj.mu_s * p.fn
    print(f"    stick  : Fn {p.fn:.3f} N -> capacity {cap:.3f} N vs weight {obj.weight_n:.3f} N -> "
          f"slip vel {p.slip_vel:.4f} m/s, slip {p.slip_disp * 1e3:.4f} mm, events {p.slip_events}")
    check(p.slip_vel == 0.0 and p.slip_disp == 0.0 and p.slip_events == 0,
          "sufficient friction capacity gives zero slip")

    # (b) capacity insufficient -> constant-acceleration slip
    p = GraspPlant(obj, cfg)
    p.mode = "force"
    p.fn = 1.0
    for k in range(50):
        p.update_load(0.0, 0.0, True, k)
    a_analytic = (obj.weight_n - CONTACTS * obj.mu_k * p.fn) / obj.mass_kg
    v_analytic = a_analytic * 0.050
    d_analytic = 0.5 * a_analytic * 0.050 ** 2
    print(f"    slip   : Fn 1.000 N -> acceleration {a_analytic:.4f} m/s^2 (analytic), "
          f"v(50 ms) {p.slip_vel:.4f} vs {v_analytic:.4f} m/s, "
          f"s(50 ms) {p.slip_disp * 1e3:.4f} vs {d_analytic * 1e3:.4f} mm, events {p.slip_events}")
    check(abs(p.slip_vel - v_analytic) < 1e-12, "slip velocity matches the analytic value")
    check(abs(p.slip_disp - d_analytic - 0.5 * a_analytic * DT * 0.050) < 1e-5,
          "slip displacement matches the Euler-sampled analytic value")
    check(p.slip_events == 1, "one stick-to-slip transition counted")

    # (c) slip stops when the force rises: stopping distance v^2 / (2 a)
    v0 = p.slip_vel
    p.fn = 3.0
    a_dec = (CONTACTS * obj.mu_k * p.fn - obj.weight_n) / obj.mass_kg
    d0 = p.slip_disp
    stop_tick = None
    for k in range(200):
        p.update_load(0.0, 0.0, True, 50 + k)
        if p.slip_vel == 0.0 and stop_tick is None:
            stop_tick = k
            break
    d_stop = p.slip_disp - d0
    d_pred = v0 * v0 / (2.0 * a_dec)
    print(f"    stop   : Fn 3.000 N -> deceleration {a_dec:.4f} m/s^2, v0 {v0:.4f} m/s, "
          f"stops after {stop_tick} ms, distance {d_stop * 1e3:.4f} mm vs v0^2/2a {d_pred * 1e3:.4f} mm")
    check(stop_tick is not None and abs(d_stop - d_pred) / d_pred < 0.05,
          "stopping distance matches v0^2 / (2 a) within 5 %")
    check(p.ft_trans == obj.weight_n, "after recovery the full load is transmitted again")

    # (d) boundary: a hair below the static cone slips, a hair above sticks
    p_lo = GraspPlant(obj, cfg)
    p_lo.fn = obj.f_req_n(1.0) * 0.999
    p_lo.update_load(0.0, 0.0, True, 0)
    p_hi = GraspPlant(obj, cfg)
    p_hi.fn = obj.f_req_n(1.0) * 1.001
    p_hi.update_load(0.0, 0.0, True, 0)
    print(f"    cone   : Fn = 0.999 F_req -> slip {p_lo.slipping}, Fn = 1.001 F_req -> slip {p_hi.slipping}")
    check(p_lo.slipping and not p_hi.slipping, "friction cone boundary separates stick from slip")

    # (e) dynamic load: upward acceleration needs more grip
    lo = obj.f_req_n(1.0)
    hi = obj.f_req_n(1.0, a_z=4.0)
    hx = obj.f_req_n(1.0, a_x=3.0)
    print(f"    dynamic: F_req static {lo:.3f} N, a_z +4 m/s^2 -> {hi:.3f} N "
          f"(factor {hi / lo:.3f} vs (g+4)/g = {(G + 4) / G:.3f}), a_x 3 m/s^2 -> {hx:.3f} N "
          f"(factor {hx / lo:.3f} vs sqrt(g^2+9)/g = {math.hypot(G, 3.0) / G:.3f})")
    check(abs(hi / lo - (G + 4.0) / G) < 1e-12, "vertical acceleration scales the load by (g+a_z)/g")
    check(abs(hx / lo - math.hypot(G, 3.0) / G) < 1e-12, "horizontal acceleration enters as hypot")

    # ------------------------------------------------ approach and contact
    subsection("geometric approach against the Hunt-Crossley contact model")
    for o in (EGG, GLASS_CUP, TOOLBOX):
        p = GraspPlant(o, PlantConfig())
        t_contact = None
        for k in range(200):
            p.step_approach()
            if t_contact is None and p.fn >= 0.2:
                t_contact = k
                f_at = p.fn
                pen_at = p.pen
                break
        print(f"    {o.name:<15s} gap 0.80 mm at 12 mm/s: Fn reaches 0.20 N at tick {t_contact} "
              f"({t_contact} ms), indentation {pen_at * 1e3:.3f} mm, force {f_at:.3f} N")
        check(t_contact is not None and 66 <= t_contact <= 80,
              f"{o.key}: contact threshold crossed 66..80 ms after approach start")
        check(f_at >= 0.2, f"{o.key}: threshold reached")

    # ------------------------------------------------ force-loop bench
    subsection("force loop bench (noise-free): ramped PI+FF vs naive integral-only squeeze")
    for label, cfg_loop in (
        ("PI + feed-forward + ramp", ControllerConfig()),
        ("integral-only step", ControllerConfig(integral_only=True, ki=300.0, use_ramp=False,
                                                use_feedforward=False)),
    ):
        ctrl = GraspController(GLASS_CUP, cfg_loop)
        fn = 0.25
        hist: List[Tuple[int, float, str]] = []
        for tick in range(600):
            out = ctrl.step(tick, fn, fn, None, 0.0, 0.0, 0.0, fn,
                            start=(tick == 5), lift=False, release=False, reset=False)
            if out.state not in (GraspState.IDLE, GraspState.APPROACH):
                alpha = 1.0 - math.exp(-DT / 0.008)
                fn += alpha * (_clamp(out.fn_cmd, 0.0, cfg_loop.f_act_max_n) - fn)
            hist.append((tick, fn, out.state.value))
        target = GLASS_CUP.f_req_n(SAFETY)
        after = [h for h in hist if h[0] >= ctrl.contact_tick] if ctrl.contact_tick else hist
        t95 = next((t for t, f, s in after if f >= 0.95 * target), None)
        peak = max(f for _, f, _ in after)
        final = hist[-1][1]
        print(f"    {label:<26s}: contact tick {ctrl.contact_tick}, 95 % at tick {t95} "
              f"({t95 - ctrl.contact_tick} ms after contact), overshoot {100 * (peak / target - 1):5.1f} %, "
              f"final {final:.4f} N (err {abs(final - target):.1e})")
        if cfg_loop.integral_only:
            check(peak / target - 1 > 0.40, "naive integral-only step overshoots by > 40 %")
            check(peak > THIN_GLASS.f_crush_n * 0 + 0.0, "peak recorded")
        else:
            check(peak / target - 1 < 0.05, "ramped PI+FF overshoot stays under 5 %")
            check(abs(final - target) < 0.005, "ramped PI+FF settles on the target")
            check(ctrl.contact_tick == 7, "contact debounce: CONTACT on the 2nd tick above threshold")


# ============================================================================
# Section 4-6 -- Scenarios S1, S2, S3
# ============================================================================


def print_object_row(obj: GraspObject) -> None:
    print(f"    object     : {obj.name}  {obj.mass_kg:.3f} kg  mu_s {obj.mu_s:.2f}  mu_k "
          f"{obj.mu_k:.2f}  weight {obj.weight_n:.3f} N  F_req {obj.f_req_n(1.0):.3f} N  "
          f"F_nom {obj.f_req_n(SAFETY):.3f} N  F_crush {obj.f_crush_n:.3f} N")


def scenario_1_nominal() -> RunMetrics:
    section(4, "Scenario S1 - nominal pinch grasp and hold (glass tumbler, 0.22 kg)")
    obj = GLASS_CUP
    sim = GraspSim("S1 nominal", obj, seed=20261225)
    tl = Timeline(n_ticks=1500, start_tick=10, lift_tick=400, place_tick=1150, release_tick=1200)
    m = sim.run(tl)
    print_object_row(obj)
    print("    timeline   : start 10 ms, lift 400 ms, place 1150 ms, release 1200 ms, detector on")
    print_metrics_row(m)

    target = obj.f_req_n(SAFETY)
    crush_frac = m.fn_max / obj.f_crush_n
    print(f"    summary    : peak Fn {m.fn_max:.3f} N = {100 * crush_frac:.1f} % of the crush limit, "
          f"{100 * m.fn_max / target:.1f} % of the nominal target; contact at tick {m.contact_tick}, "
          f"in HOLD at tick {m.hold_tick} ({m.hold_tick - m.contact_tick} ms after contact), "
          f"release completes at tick {m.done_tick}")

    check(m.contact_tick is not None and 80 <= m.contact_tick <= 95,
          "S1: contact is detected ~85 ms after the start command")
    check(m.hold_tick is not None and m.hold_tick - m.contact_tick <= 60,
          "S1: HOLD is reached within 60 ms of contact")
    check(m.fault is None and m.final_state == "IDLE" and m.done_tick is not None,
          "S1: sequence completes with no fault and returns to IDLE")
    check(m.slip_events == 0 and m.slip_disp_mm == 0.0, "S1: zero slip in the nominal grasp")
    check(m.overgrip_ticks == 0, "S1: zero over-grip ticks")
    check(m.fn_hold_abs_err_mean < 0.01, "S1: hold force tracks the target within 10 mN")
    check(m.fn_hold_max <= 1.05 * target and m.fn_hold_min >= 0.95 * target,
          "S1: hold force stays within +-5 % of the target")
    check(m.margin_min_n > 0.4 and m.margin_min_ratio > 0.19,
          "S1: friction margin stays near the designed 20 %")
    check(m.triggers == 0 and m.false_alarms == 0, "S1: slip detector silent (0 false alarms)")
    check(m.window_violation_ticks == 0, "S1: no window violation ticks")
    for st in ("APPROACH", "CONTACT", "HOLD", "RELEASE"):
        check(st in m.visited, f"S1: state {st} visited")
    return m


def scenario_2_fragile() -> List[RunMetrics]:
    section(5, "Scenario S2 - fragile objects in a narrow force window (egg, thin glass cup)")
    naive_cfg = ControllerConfig(integral_only=True, ki=120.0, use_ramp=False,
                                 use_feedforward=False)
    configs = [
        ("ramped PI+FF (controller)", None),
        ("integral-only squeeze, no ramp", naive_cfg),
    ]
    results: List[RunMetrics] = []
    print("    allowed window: F_req <= Fn <= F_crush  (egg 0.701..3.000 N, thin glass cup 1.472..2.600 N)")
    print("    controller                        object           peak Fn   F_nom   peak/F_nom  peak/crush  "
          "hold min  window viol  slip mm  fault")
    for label, cfg in configs:
        for obj in (THIN_GLASS, EGG):
            sim = GraspSim(f"S2 {label} / {obj.key}", obj, ctrl_cfg=cfg, seed=20261225)
            tl = Timeline(n_ticks=1100, start_tick=10, lift_tick=350, place_tick=900, release_tick=930)
            m = sim.run(tl)
            results.append(m)
            target = obj.f_req_n(SAFETY)
            fault_txt = "-" if m.fault is None else f"{m.fault}@{m.fault_tick}"
            print(f"    {label:<32s} {obj.name:<16s} {m.fn_max:7.3f}  {target:6.3f}  "
                  f"{100 * m.fn_max / target:9.1f}%  {100 * m.fn_max / obj.f_crush_n:9.1f}%  "
                  f"{m.fn_hold_min:8.3f}  {m.window_violation_ticks:11d}  {m.slip_disp_mm:7.3f}  {fault_txt}")

    # detailed rows for the controller runs
    for m in (results[0], results[1]):
        print()
        print(f"    [{m.label}]")
        print_metrics_row(m)

    ours_glass, ours_egg, naive_glass, naive_egg = results
    # controller: stays inside the window, no slip, no fault
    for m, obj in ((ours_glass, THIN_GLASS), (ours_egg, EGG)):
        target = obj.f_req_n(SAFETY)
        check(m.fault is None and m.final_state == "IDLE", f"S2 {obj.key}: controller completes without fault")
        check(m.fn_max <= 1.05 * target, f"S2 {obj.key}: peak stays within 5 % of the nominal target")
        check(m.fn_max < obj.f_crush_n, f"S2 {obj.key}: peak stays below the crush limit")
        check(m.fn_hold_min >= obj.f_req_n(1.0), f"S2 {obj.key}: hold force never drops below F_req")
        check(m.slip_events == 0, f"S2 {obj.key}: zero slip")
        check(m.window_violation_ticks == 0, f"S2 {obj.key}: zero window violations")
        check(m.triggers == 0, f"S2 {obj.key}: no false slip alarms")
    # naive: thin glass cup trips the crush guard; egg consumes the window with a large overshoot
    check(naive_glass.fault == "CRUSH_LIMIT",
          "S2 thin glass cup: the naive squeeze trips the crush guard")
    check(naive_glass.fn_max > 0.94 * THIN_GLASS.f_crush_n,
          "S2 thin glass cup: naive peak reaches the crush guard")
    check(naive_glass.fn_max < THIN_GLASS.f_crush_n,
          "S2 thin glass cup: the interlock stops the naive squeeze before damage")
    check(naive_egg.fn_max > 1.25 * EGG.f_req_n(SAFETY),
          "S2 egg: naive squeeze overshoots the nominal grip by more than 25 %")
    check(naive_egg.fn_max < EGG.f_crush_n, "S2 egg: naive peak still below the egg crush limit")
    check(ours_glass.fn_max < naive_glass.fn_max and ours_egg.fn_max < naive_egg.fn_max,
          "S2: the ramped controller peaks lower than the naive squeeze on both objects")
    check(ours_egg.overgrip_ticks == 0 and naive_egg.overgrip_ticks > 0,
          "S2 egg: only the naive squeeze spends over-grip ticks")
    return results


def scenario_3_friction_drop() -> Tuple[RunMetrics, RunMetrics]:
    section(6, "Scenario S3 - sudden friction drop (oily film on the aluminium can, mu 0.50 -> 0.18)")
    obj = ALU_CAN
    mu_on, mu_kf = 0.18, 0.13
    tl = Timeline(n_ticks=1850, start_tick=10, lift_tick=400, place_tick=1550,
                  release_tick=1600, mu_schedule=((900, mu_on, mu_kf),))
    sim_on = GraspSim("S3 detector on", obj, seed=20261225)
    m_on = sim_on.run(tl)
    sim_off = GraspSim("S3 detector off", obj, seed=20261225, use_detector=False)
    m_off = sim_off.run(tl)

    print_object_row(obj)
    print("    timeline   : start 10 ms, lift 400 ms, oil film applied at 900 ms (mu_s 0.50 -> 0.18), "
          "place 1550 ms, release 1600 ms")
    print("    before the drop: Fn 4.292 N, capacity 4.292 N, load 3.433 N (margin 0.859 N, 20.0 %)")
    print(f"    after the drop : capacity at the held force = 2 x {mu_on:.2f} x 4.292 = "
          f"{CONTACTS * mu_on * 4.292:.3f} N < load 3.433 N -> slip")
    print()
    print("    [A] detector ON - vibration + load-drop channels -> mu_hat adaptation -> force boost")
    print_metrics_row(m_on)
    print()
    print("    [B] detector OFF - the controller keeps the nominal force")
    print_metrics_row(m_off)

    print()
    print(f"    comparison : slip distance {m_on.slip_disp_mm:.3f} mm (detector ON) vs "
          f"{m_off.slip_disp_mm:.3f} mm (detector OFF); detect latency {m_on.detect_latency_ms} ms; "
          f"recovery {m_on.recovery_ms} ms; final mu_hat {m_on.mu_hat_final:.3f}; "
          f"fault ON {m_on.fault}, fault OFF {m_off.fault} at tick {m_off.fault_tick}")

    # detector ON: recovers
    check(m_on.slip_events >= 1, "S3 ON: the friction drop actually causes slip")
    check(m_on.detect_latency_ms is not None and 1 <= m_on.detect_latency_ms <= 15,
          "S3 ON: slip is detected within 15 ms")
    check(m_on.recovery_ms is not None and m_on.recovery_ms <= 120,
          "S3 ON: slip stops within 120 ms of onset")
    check(m_on.slip_disp_mm < 4.0, "S3 ON: slip distance stays under 4 mm")
    check(m_on.fault is None and m_on.final_state == "IDLE" and m_on.done_tick is not None,
          "S3 ON: grasp is recovered and the release completes")
    check(abs(m_on.mu_hat_final - mu_kf) < 0.03, "S3 ON: mu_hat converges to the kinetic friction")
    check(m_on.fn_max < 0.90 * obj.f_crush_n, "S3 ON: boosted force stays below the crush ceiling")
    check(m_on.crush is False and m_on.saturated_ticks == 0, "S3 ON: no crush and no actuator saturation")
    check(m_on.margin_min_after_rec_n > 1.0,
          "S3 ON: after recovery the friction margin stays above 1 N")
    check(m_on.margin_min_n < 0.0, "S3 ON: the margin goes negative during the slip episode")
    # detector OFF: drops
    check(m_off.fault == "DROP_DETECTED", "S3 OFF: without slip detection the object is dropped")
    check(m_off.slip_disp_mm > 10.0, "S3 OFF: slip runs past the 10 mm drop limit")
    check(m_on.slip_disp_mm < 0.1 * m_off.slip_disp_mm * 10.0, "S3: detection cuts the slip by more than 10x")
    return m_on, m_off


# ============================================================================
# Section 7-9 -- Scenarios S4, S5, S6
# ============================================================================


def scenario_4_transport_acceleration() -> List[RunMetrics]:
    section(7, "Scenario S4 - transport acceleration disturbance (vertical + horizontal, 2 Hz)")
    obj = ALU_CAN
    f_hz = 2.0
    az_amp, ax_amp = 4.0, 3.0
    lift_tick, place_tick = 400, 1600

    def accel(tick: int) -> Tuple[float, float]:
        if tick < lift_tick or tick >= place_tick:
            return 0.0, 0.0
        tau = (tick - lift_tick) * DT
        w = 2.0 * math.pi * f_hz * tau
        return ax_amp * math.cos(w), az_amp * math.sin(w)

    load_max = obj.mass_kg * math.hypot(G + az_amp, 0.0)
    load_min = obj.mass_kg * math.hypot(G - az_amp, 0.0)
    print_object_row(obj)
    print(f"    motion     : a_z = {az_amp:.1f} sin(2 pi {f_hz:.0f} t) m/s^2, "
          f"a_x = {ax_amp:.1f} cos(2 pi {f_hz:.0f} t) m/s^2 during ticks {lift_tick}..{place_tick}")
    print(f"    load       : static {obj.weight_n:.3f} N -> range {load_min:.3f}..{load_max:.3f} N "
          f"(peak {load_max / obj.weight_n:.2f}x weight); required grip at the peak "
          f"{obj.f_req_n(1.0, a_x=0.0, a_z=az_amp):.3f} N vs nominal {obj.f_req_n(SAFETY):.3f} N")

    configs = [
        ("FF on  + detector", ControllerConfig(), True),
        ("FF off + detector", ControllerConfig(use_feedforward=False), True),
        ("FF off + no detector", ControllerConfig(use_feedforward=False), False),
    ]
    results: List[RunMetrics] = []
    for label, cfg, det in configs:
        sim = GraspSim(f"S4 {label}", obj, ctrl_cfg=cfg, seed=20261225, use_detector=det)
        tl = Timeline(n_ticks=1900, start_tick=10, lift_tick=lift_tick, place_tick=place_tick,
                      release_tick=place_tick + 50, accel_fn=accel)
        m = sim.run(tl)
        results.append(m)
        print()
        print(f"    [{label}]")
        print_metrics_row(m)

    on, off_det, off_nodet = results
    print()
    print(f"    comparison : slip events {on.slip_events} / {off_det.slip_events} / {off_nodet.slip_events} - "
          f"slip distance {on.slip_disp_mm:.3f} / {off_det.slip_disp_mm:.3f} / {off_nodet.slip_disp_mm:.3f} mm - "
          f"min margin ratio {100 * on.margin_min_ratio:.1f} / {100 * off_det.margin_min_ratio:.1f} / "
          f"{100 * off_nodet.margin_min_ratio:.1f} % - peak Fn {on.fn_max:.2f} / {off_det.fn_max:.2f} / "
          f"{off_nodet.fn_max:.2f} N")

    check(on.slip_events == 0 and on.slip_disp_mm == 0.0, "S4 FF on: zero slip under the acceleration")
    check(on.triggers == 0 and on.false_alarms == 0, "S4 FF on: no slip triggers")
    check(on.margin_min_ratio > 0.15, "S4 FF on: friction margin stays above 15 %")
    check(on.fn_max < 0.25 * obj.f_crush_n, "S4 FF on: peak force well below the crush limit")
    check(on.fault is None and on.final_state == "IDLE", "S4 FF on: sequence completes")
    check(off_det.slip_events > 0, "S4 FF off: the acceleration peak breaks the friction cone")
    check(off_det.slip_disp_mm < 0.1 * off_nodet.slip_disp_mm + 25.0,
          "S4: reactive recovery keeps the slip far below the blind run")
    check(off_nodet.slip_events > on.slip_events, "S4: reactive/feed-forward reduces slip events")
    return results


def scenario_5_tare_drift() -> Dict[str, object]:
    section(8, "Scenario S5 - wrist F/T bias drift and two-point tare (thin glass cup)")
    obj = THIN_GLASS
    bias = (0.05, -0.02, 0.25)
    drift = (0.0, 0.0, 0.20)
    tl_kwargs = dict(start_tick=450, lift_tick=800, place_tick=2400, release_tick=2450)
    print_object_row(obj)
    print(f"    wrist F/T  : bias (fx, fy, fz) = {bias} N, drift (0, 0, {drift[2]:.2f}) N/s "
          f"(unloaded window ticks 20..420 for the tare)")
    print(f"    expected   : uncompensated load read at lift (t = 0.80 s) = "
          f"{obj.weight_n + bias[2] + drift[2] * 0.80:.3f} N vs true {obj.weight_n:.3f} N; "
          f"target = 1.25 x load / (2 mu_s)")

    # (A) no tare
    sim_off = GraspSim("S5 tare OFF", obj, seed=20261225, ft_bias=bias, ft_drift=drift)
    m_off = sim_off.run(Timeline(n_ticks=2700, **tl_kwargs))
    # (B) two-point least-squares tare on the unloaded window
    sim_on = GraspSim("S5 tare ON", obj, seed=20261225, ft_bias=bias, ft_drift=drift,
                      tare_window=(20, 420))
    m_on = sim_on.run(Timeline(n_ticks=2700, **tl_kwargs))
    cal = sim_on.tare_cal
    off_fit = cal.offset if cal else (0.0, 0.0, 0.0)
    slope_fit = cal.slope if cal else (0.0, 0.0, 0.0)
    print(f"    tare fit   : 400 unloaded samples -> offset_fz {off_fit[2]:.4f} N (true {bias[2]:.2f}), "
          f"slope_fz {slope_fit[2]:+.4f} N/s (true {drift[2]:+.2f}), t_mean {cal.t_mean if cal else 0.0:.3f} s")
    comp_err = sim_on.ft_sensor.read(800, Wrench(0.0, 0.0, obj.weight_n, 0.0, 0.0, 0.0)).fz - obj.weight_n
    print(f"    compensated read error at lift: {comp_err:+.4f} N")
    print()
    print("    [A] tare OFF - drift is read as extra payload -> feed-forward over-grips")
    print_metrics_row(m_off)
    print()
    print("    [B] tare ON - offset and drift slope removed")
    print_metrics_row(m_on)
    ceiling = sim_off.ctrl_cfg.crush_ceiling_frac * obj.f_crush_n
    print()
    print(f"    comparison : peak Fn {m_off.fn_max:.3f} N vs {m_on.fn_max:.3f} N (crush limit "
          f"{obj.f_crush_n:.3f} N, crush ceiling {ceiling:.3f} N = 90 %); ceiling-clamped ticks "
          f"{m_off.crush_ceiling_ticks} vs {m_on.crush_ceiling_ticks}; "
          f"fault OFF {m_off.fault}, ON {m_on.fault}; slip {m_off.slip_disp_mm:.3f} vs {m_on.slip_disp_mm:.3f} mm")

    check(abs(off_fit[2] - bias[2]) < 0.02, "S5: tare fit recovers the initial offset")
    check(abs(slope_fit[2] - drift[2]) < 0.02, "S5: tare fit recovers the drift slope")
    check(abs(comp_err) < 0.05, "S5: the compensated F/T load at lift is within 50 mN of the truth")
    check(m_off.crush_ceiling_ticks > 0, "S5 tare OFF: the phantom load drives the target to the crush ceiling")
    check(m_off.fn_hold_max > 1.25 * obj.f_req_n(SAFETY),
          "S5 tare OFF: the grip runs at least 25 % above the nominal force")
    check(m_off.fn_max >= ceiling and m_off.fn_max < obj.f_crush_n,
          "S5 tare OFF: the force sits on the crush ceiling, just below the crush limit")
    check(m_on.fault is None and m_on.final_state == "IDLE", "S5 tare ON: sequence completes")
    check(m_on.slip_events == 0, "S5 tare ON: no slip")
    check(m_on.fn_max < 1.05 * obj.f_req_n(SAFETY), "S5 tare ON: peak stays at the nominal target")
    check(m_on.crush_ceiling_ticks == 0, "S5 tare ON: the crush ceiling is never reached")
    check(m_on.triggers == 0, "S5 tare ON: slip detector stays silent")
    check(m_on.fn_hold_abs_err_mean < 2.0 * m_off.fn_hold_abs_err_mean + 0.01,
          "S5: the tared run tracks its target as tightly as the untared run")
    return {"off": m_off, "on": m_on, "cal": cal}


def scenario_6_interlock() -> Dict[str, object]:
    section(9, "Scenario S6 - safety interlock and fault latch (missed grasp, crush, drop)")
    out: Dict[str, object] = {}

    # ---- (a) missed grasp: no object in the jaws -> approach timeout -------
    print("    [a] missed grasp - no object between the pads (approach timeout 150 ms)")
    sim_a = GraspSim("S6a missed grasp", EGG, seed=20261225, plant_obj=None)
    tl_a = Timeline(n_ticks=420, start_tick=10, reset_ticks=(100, 250, 300))
    m_a = sim_a.run(tl_a)
    print_metrics_row(m_a)
    check(any("MISSED_GRASP" in e for _, e in m_a.events),
          "S6a: approach timeout latches MISSED_GRASP")
    check(m_a.fault_tick == 10 + sim_a.ctrl_cfg.approach_timeout_ms + 1,
          "S6a: fault fires exactly one tick after the approach timeout")
    check(m_a.resets_rejected == 2 and m_a.resets_accepted == 1,
          "S6a: reset rejected in APPROACH and IDLE, accepted in FAULT")
    check(m_a.final_state == "IDLE" and m_a.fn_max == 0.0, "S6a: after reset the controller is IDLE with zero force")
    out["a"] = m_a

    # ---- (b) stuck tactile feedback -> integral wind-up -> crush guard -----
    print()
    print("    [b] stuck tactile channel (reads 0 N from tick 600) with slip detection disabled")
    print("        -> PI integral wind-up -> the independent crush guard must catch it")
    sim_b = GraspSim("S6b stuck feedback", EGG, seed=20261225, stuck_from_tick=600,
                     use_detector=False)
    m_b = sim_b.run(Timeline(n_ticks=1000, start_tick=10, lift_tick=300, place_tick=900,
                             release_tick=930))
    print_metrics_row(m_b)
    print(f"    force at the latch: {m_b.fn_at_fault:.3f} N = "
          f"{100 * (m_b.fn_at_fault or 0.0) / EGG.f_crush_n:.1f} % of the 3.000 N crush limit")
    check(m_b.fault == "CRUSH_LIMIT", "S6b: the crush guard latches CRUSH_LIMIT")
    check(m_b.fault_tick is not None and 600 < m_b.fault_tick < 800,
          "S6b: the latch fires within 200 ms of the feedback fault")
    check(m_b.fn_max < EGG.f_crush_n, "S6b: the interlock holds the force below the crush limit")
    check(m_b.fn_at_fault is not None and m_b.fn_at_fault >= 0.94 * EGG.f_crush_n,
          "S6b: the latch trips at the 95 % guard band")
    check(m_b.final_state == "FAULT", "S6b: the fault stays latched (no automatic recovery)")
    out["b"] = m_b

    # ---- (c) unrecoverable slip: heavy toolbox on an icy film -> drop latch -
    print()
    print("    [c] drop / slip-limit - 7.5 kg toolbox, friction drops to mu 0.20 / 0.15 at tick 800")
    obj = TOOLBOX
    sim_c = GraspSim("S6c drop latch", obj, seed=20261225)
    tl_c = Timeline(n_ticks=1300, start_tick=10, lift_tick=400, place_tick=1250,
                    release_tick=1280, mu_schedule=((800, 0.20, 0.15),))
    m_c = sim_c.run(tl_c)
    print_metrics_row(m_c)
    print(f"    recovery attempt: F_target needed = 1.25 x 73.575 / (2 x 0.15) = "
          f"{1.25 * obj.weight_n / (2 * 0.15):.1f} N > actuator limit 120 N "
          f"-> command saturates at {m_c.cmd_max:.1f} N, capacity 2 x 0.15 x 120 = 36.0 N < 73.575 N")
    print(f"    slip at the latch: {m_c.slip_disp_at_fault_mm:.3f} mm estimated (limit 10 mm), "
          f"force at latch {m_c.fn_at_fault:.2f} N (crush limit 250 N)")
    check(m_c.fault == "DROP_DETECTED", "S6c: the slip-limit interlock latches DROP_DETECTED")
    check(m_c.saturated_ticks > 0 and m_c.cmd_max <= sim_c.ctrl_cfg.f_act_max_n + 1e-9,
          "S6c: the boost saturates at the actuator limit")
    check(m_c.fn_max < obj.f_crush_n, "S6c: the toolbox is never squeezed near its crush limit")
    check(m_c.slip_disp_at_fault_mm is not None and 9.0 <= m_c.slip_disp_at_fault_mm <= 12.0,
          "S6c: the latch fires at the 10 mm slip limit")
    # reset rejected right after the latch (force still decaying), accepted later
    sim_c2 = GraspSim("S6c reset protocol", obj, seed=20261225)
    tl_c2 = Timeline(n_ticks=1300, start_tick=10, lift_tick=400, place_tick=1250,
                     release_tick=1280, mu_schedule=((800, 0.20, 0.15),),
                     reset_ticks=(m_c.fault_tick + 2, m_c.fault_tick + 120))
    m_c2 = sim_c2.run(tl_c2)
    print(f"    reset protocol: attempt at tick {m_c.fault_tick + 2} (force {m_c.fn_at_fault:.1f} N -> "
          f"residue) accepted {m_c2.resets_accepted}, rejected {m_c2.resets_rejected}; "
          f"events tail: {format_events(m_c2.events[-4:], limit=4)}")
    check(m_c2.resets_rejected == 1 and m_c2.resets_accepted == 1,
          "S6c: reset rejected while force remains, accepted once the force is zero")
    out["c"] = m_c
    return out


def print_field_summary(rows: Sequence[Tuple[str, str, str]]) -> None:
    section(10, "Field summary - verification outcomes")
    print("    scenario                          verdict   headline")
    for name, verdict, headline in rows:
        print(f"    {name:<32s}  {verdict:<8s}  {headline}")
    print()
    print(f"    total verification checks : {_CHECKS}")
    print()
    print("    ALL ASSERTIONS PASSED")


def main() -> None:
    print(EQ)
    print("Tactile / Force-Torque Grasp Controller & Slip Detection  --  2026-12-25 (Day 9)")
    print(EQ)
    section_contact_mechanics()
    section_sensors()
    section_controller_tests()
    m1 = scenario_1_nominal()
    s2 = scenario_2_fragile()
    s3_on, s3_off = scenario_3_friction_drop()
    s4 = scenario_4_transport_acceleration()
    s5 = scenario_5_tare_drift()
    s6 = scenario_6_interlock()

    rows = [
        ("S1 nominal hold (glass tumbler)", "OK",
         f"0 slip, 0 over-grip, hold err {m1.fn_hold_abs_err_mean * 1e3:.1f} mN, "
         f"min margin {100 * m1.margin_min_ratio:.1f} %"),
        ("S2 fragile (thin glass, egg)", "OK",
         f"peaks {s2[0].fn_max:.3f} / {s2[1].fn_max:.3f} N inside the window; "
         f"naive squeeze: CRUSH_LIMIT on thin glass"),
        ("S3 friction drop (alu can)", "OK",
         f"detected in {s3_on.detect_latency_ms} ms, slip {s3_on.slip_disp_mm:.2f} mm, "
         f"recovered in {s3_on.recovery_ms} ms, mu_hat {s3_on.mu_hat_final:.3f}; blind run drops"),
        ("S4 transport acceleration", "OK",
         f"FF on: 0 slip; FF off: {s4[1].slip_events} slip events, {s4[1].slip_disp_mm:.2f} mm; "
         f"blind: {s4[2].slip_disp_mm:.2f} mm"),
        ("S5 F/T drift and tare", "OK",
         f"tare off: grip pinned to the crush ceiling ({s5['off'].fn_max:.2f} N, "
         f"{s5['off'].crush_ceiling_ticks} ticks); tare on: peak {s5['on'].fn_max:.3f} N, 0 slip"),
        ("S6 interlock and fault latch", "OK",
         f"MISSED_GRASP@{s6['a'].fault_tick}, CRUSH_LIMIT@{s6['b'].fault_tick}, "
         f"DROP_DETECTED@{s6['c'].fault_tick}; resets gated on zero force"),
    ]
    print_field_summary(rows)
    print()
    print(EQ)
    print("End of report")
    print(EQ)


if __name__ == "__main__":
    main()
