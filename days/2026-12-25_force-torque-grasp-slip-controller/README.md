# Tactile / Force-Torque Grasp Controller with Slip Detection and Recovery

**Date:** 2026-12-25
**Topic:** Pinch-grasp contact mechanics (Coulomb friction cone, Hunt-Crossley / Kelvin-Voigt contact stiffness), a 6x6 tactile taxel array and a six-axis wrist force/torque sensor with noise, bias and drift, a three-channel slip detector (vibration energy, load residual, friction margin) with debounce, and a feed-forward + PI grasp-force controller with an IDLE / APPROACH / CONTACT / HOLD / SLIP_RECOVERY / RELEASE / FAULT state machine, verified over six scenarios and a fault-latch protocol.
**Language:** Python 3 (standard library only - `math`, `dataclasses`, `enum`, `typing`)
**Files:** [`grasp_slip_controller.py`](./grasp_slip_controller.py)

---

## Overview

Days 1-8 built the motion stack, the actuator protection layer, the bus
diagnostics layer and the ROS 2-style middleware. This day builds the
**contact** layer: what a humanoid hand needs in order to pick an object up
without dropping it and without crushing it, using the two measurements a
real gripper has - fingertip tactile arrays and a wrist force/torque sensor:

* **Contact mechanics.** A two-pad pinch grasp is checked against the
  Coulomb friction cone: the tangential load `Ft` the grasp must carry is
  compared with the capacity `2 * mu * Fn`, giving the surplus
  `margin = 2 * mu * Fn - Ft`, the utilisation `Ft / (2 * mu * Fn)` and a
  cone test. Contact stiffness is modelled with a spring-dashpot
  (Kelvin-Voigt) and with the nonlinear Hunt-Crossley law
  `k * x^1.5 * (1 + alpha * v)`, both unilateral, plus the loading /
  unloading hysteresis loop they dissipate.
* **Object catalogue.** Five objects with different mass, friction, crush
  limit and contact stiffness: egg, thin glass cup, glass tumbler, aluminium
  can and a heavy toolbox. The nominal grip force is `safety * F_req` with a
  safety factor of 1.25, i.e. 20 % friction margin.
* **Gripper sensors.** Two opposing 6x6 tactile pads (4 mm pitch, 24 mm
  pad) sample a parabolic contact-pressure patch whose radius grows as
  `Fn^(1/3)`; each taxel integrates the pressure over its 4 mm cell. The
  array carries per-taxel Gaussian noise, a normal-channel bias with a
  linear thermal drift, and the 300 Hz stick-slip vibration that appears in
  both the normal and the shear channel once the object slides. A six-axis
  wrist F/T sensor adds per-axis noise and a linear bias drift, and a
  least-squares `TareCalibration` fits the offset and the drift slope while
  the hand is unloaded.
* **Slip detector.** Three complementary channels with an on / off debounce:
  `vib` (high-frequency energy of the tactile normal + shear signals),
  `resid` (low-passed difference between the load the plan expects and the
  load the wrist F/T transmits) and `margin` (the estimated friction margin
  `2 * mu_nominal * Fn - Ft_tactile`, which fires while the shear approaches
  the nominal cone). The vibration channel is masked while the controller is
  deliberately ramping the force or a load transfer is in progress, and
  re-arms after a short blanking time.
* **Closed-loop controller.** A finite state machine
  `IDLE -> APPROACH -> CONTACT -> HOLD <-> SLIP_RECOVERY -> RELEASE` plus a
  latched `FAULT` state (`MISSED_GRASP`, `CRUSH_LIMIT`, `DROP_DETECTED`).
  The force loop is feed-forward + PI: the target is
  `safety * load_ff / (2 * mu_hat)` where `load_ff` follows the wrist F/T
  load (rate-limited downwards, frozen during slip), the squeeze itself is a
  ramp, and on slip `mu_hat` adapts down to the measured shear / normal
  ratio and the grip force is boosted, clamped by a 90 % crush ceiling and
  the actuator limit. An independent guard on the motor-current force
  estimate latches `CRUSH_LIMIT` at 95 % of the crush force, and a slip
  displacement estimate integrated from the load residual latches
  `DROP_DETECTED` at 10 mm.
* **Six scenarios, all asserted.** S1 nominal hold; S2 fragile objects in a
  narrow window (ramped PI+FF vs an integral-only squeeze); S3 a sudden
  friction drop (oily film) with the detector on vs off; S4 transport
  acceleration disturbance with feed-forward on / off / blind; S5 wrist F/T
  bias drift and two-point tare; S6 interlock and fault-latch protocol.

| # | component | what it does | verified by |
|---|---|---|---|
| 1 | `GraspObject`, `friction_*`, `hc_force`, `kv_force` | Coulomb cone, Kelvin-Voigt and Hunt-Crossley contact, hysteresis | section [1] |
| 2 | `TactileArray`, `FTSensor`, `TareCalibration`, `LowPass` | 6x6 taxel pads, 6-axis wrench, noise / bias / drift, filters | section [2] |
| 3 | `SlipDetector` | three channels, mask / re-arm, on-off debounce | section [2] unit tests (i)-(vi), S3 |
| 4 | `GraspPlant` | normal-force servo, Hunt-Crossley approach, stick-slip tangential dynamics | section [3], S1-S6 |
| 5 | `GraspController` | FSM, ramp + PI + feed-forward, `mu_hat` adaptation, fault latches | S1-S6 |
| 6 | `GraspSim`, `RunMetrics` | 1 kHz closed loop, metrics, reset protocol | 194 checks, `ALL ASSERTIONS PASSED` |

### Headline results (all measured by the program)

| what | result |
|---|---|
| friction cone | capacity `2 * mu * Fn`; safety 1.25 leaves exactly 20.0 % margin on all five objects; a hair below `F_req` slips, a hair above sticks |
| contact models | Hunt-Crossley and Kelvin-Voigt matched at 0.50 mm / 2.00 N; one 0.8 mm loading cycle dissipates **27.59 %** (HC) and **17.95 %** (KV) of the input work; the KV loop equals `2 c v x_max - (c v)^2/(2k)` to 1e-12 |
| tactile array | 36 taxels reproduce `Fn` to **1.65e-3 N** (0.07 %); egg lights 4 taxels, glass tumbler 12; normal-channel noise sigma **0.0165 N** (model 0.0170 N) |
| wrist F/T | unloaded bias **+0.349 N**, noise sigma **0.0192 N**; a 0.40 s least-squares tare recovers offset 0.3490 N and slope **+0.1999 N/s** (true 0.20) and holds the residual error at **+0.0027 N** vs **+0.653 N** uncompensated |
| slip detector unit tests | clean hold: 0 triggers, energy 6.09e-4 vs threshold 0.05 N^2; **vibration burst detected in 12 ms**, load drop in **3 ms**, friction-margin crossing in 4 ms; 3 ms flash rejected, 4 ms accepted; clears 29 ms after the condition ends |
| slip dynamics | slip acceleration matches the analytic 5.7191 m/s^2; stopping distance 16.459 mm vs `v0^2/2a` 16.602 mm (0.9 %) |
| force-loop bench | ramped PI+FF: 95 % in 28 ms, overshoot **0.4 %**; integral-only squeeze: overshoot **89.4 %** |
| **S1 nominal (glass tumbler)** | contact at tick 89, HOLD at 130 (41 ms), hold error **6.0 mN**, force 2.428-2.480 N, peak 2.480 N (41.3 % of crush), **0 slip, 0 over-grip, 0 triggers**, min margin 0.513 N (19.2 %) |
| **S2 fragile (thin glass cup, egg)** | controller peaks **1.867 / 0.912 N** (101.5 % / 104.1 % of target, 71.8 % / 30.4 % of crush), 0 window violations, 0 slip; integral-only squeeze: thin glass **CRUSH_LIMIT at tick 119** (peak 2.467 N = 94.9 % of crush), egg peaks 1.144 N (130.6 % of target) |
| **S3 friction drop (alu can)** | oil film at t = 900 ms: slip detected in **3 ms**, slip **2.06 mm**, recovered in **48 ms**, `mu_hat` 0.550 -> **0.125**, grip boosted 4.29 -> **17.31 N** (43 % of crush), margin after recovery 2.73 N; detector off: **DROP_DETECTED at tick 951** |
| **S4 transport acceleration** | FF on: **0 slip**, min margin 16.7 %, peak 6.14 N; FF off + detector: 1 slip event, **0.22 mm**, reactive boost to `mu_hat` 0.415; blind: **DROP_DETECTED at tick 530** |
| **S5 F/T drift and tare** | tare off: grip driven onto the 90 % crush ceiling (**2.436 N**, 1710 clamped ticks, 24.2 % margin surplus only because the ceiling stops it); tare on: peak **1.887 N**, hold error 7.4 mN, 0 slip |
| **S6 interlock and latch** | MISSED_GRASP at tick **161** (reset rejected in APPROACH/IDLE, accepted in FAULT); stuck tactile + detection off: **CRUSH_LIMIT at tick 662** at **2.873 N = 95.8 %** of the 3.0 N crush limit (no crush); icy toolbox: boost saturates at 120 N, **DROP_DETECTED at tick 858** at 10.12 mm, reset rejected at 93.4 N and accepted once the force is zero |
| totals | **194 checks**, `ALL ASSERTIONS PASSED` |

---

## Contact Mechanics, Friction and Sensing Concepts

### Coulomb friction cone of a two-pad pinch grasp

With two opposing pads, each pressing with a normal force `Fn`, the total
tangential force the grasp can transmit is `2 * mu * Fn`. The tangential
load the grasp must carry is

```
load = m * |g_vec - a|      (gripper frame; a_z upward, a_x horizontal)
F_req = load / (2 * mu_s)   (minimum per-pad normal force)
F_nom = 1.25 * F_req        (nominal target, 20 % friction margin)
margin = 2 * mu * Fn - Ft
utilization = Ft / (2 * mu * Fn)
```

When the load moves, the cone is compared against the instantaneous demand
`m * hypot(g + a_z, a_x)`. Once `Ft > 2 * mu_s * Fn` the contact breaks and the
object starts to slide with the kinetic friction `mu_k < mu_s`.

### Contact stiffness models

```
Kelvin-Voigt    F = max(0, k * x + c * v)
Hunt-Crossley   F = max(0, k * x^1.5 * (1 + alpha * v))     x = indentation, v = dx/dt
```

Both are unilateral: a pad cannot pull on the object. During the approach
the jaw closes geometrically at 12 mm/s and the Hunt-Crossley law produces
the contact force; from the debounced contact event on, the force-servo
actuator (first-order lag, 8 ms) regulates the normal force. The contact
indentation `x = (Fn / k)^(2/3)` sets the patch radius `a ~ Fn^(1/3)` (Hertz
scaling) and the parabolic pressure profile `p(r) = p0 (1 - r^2/a^2)` that
the tactile array samples.

### Tactile array and wrist F/T sensor

* **Tactile pads.** 6 x 6 taxels at 4 mm pitch (24 mm pad), 4 x 4
  sub-samples per taxel. Each pad reads the normal stress integrated over its
  cell, so the sum of 36 taxels reproduces `Fn` to better than 0.1 %.
  Per-taxel noise 4 mN; the normal-channel estimate carries a bias
  `b(t) = b0 + drift * t`; during slip a 300 Hz vibration of amplitude
  `0.6 * min(1, v_slip / 0.03)` is added to both the normal (half amplitude)
  and the shear channel of the pad sums.
* **Wrist F/T sensor.** Six axes (Fx, Fy, Fz, Tx, Ty, Tz), 20 mN noise per
  force axis, constant bias plus linear drift on the three forces. In the
  pinch grasp the wrist sees the tangential load the grasp transmits:
  `m * (g + a_z)` and `m * a_x` while the object sticks, and only
  `min(load, 2 * mu_k * Fn)` while it slides - that drop is the load-drop
  slip signature.
* **Filters.** First-order low-pass `y += (1 - exp(-dt/tau)) (x - y)`; the
  high-pass residual `x - LP(x)` feeds the vibration energy.

### Slip detection channels

| channel | signal | fires when | role |
|---|---|---|---|
| `vib` | EMA of `hp(Ft_tactile)^2 + hp(2 Fn_tactile)^2`, 4 ms high-pass, 12 ms EMA | energy > 0.05 N^2 | fast, catches the stick-slip signature once the object slides; masked during commanded ramps and for 30 ms after a load transfer, 20 ms re-arm |
| `resid` | `LP(load_plan - F_wrist, 4 ms)` | residual > 0.25 N | fast, the load drop at slip onset; also the evidence used for `mu_hat` adaptation |
| `margin` | `2 * mu_nominal * Fn - Ft_tactile` | margin < 0.05 N (when loaded) | predictive, fires while the shear approaches the nominal cone |

The raw condition is debounced: 4 ms on to raise the flag, 30 ms off to
clear it.

---

## How It Works

1. **Approach (geometric).** The jaw closes at 12 mm/s against the
   Hunt-Crossley contact of the object; the approach times out after 150 ms
   with `MISSED_GRASP` if no contact appears (S6a).
2. **Contact.** The debounced (2 ms) tactile force above 0.20 N moves the FSM
   to CONTACT; the normal-force command ramps from the current force to the
   target at 250 N/s, feed-forward only, so the force approaches the target
   monotonically through the 8 ms actuator lag (bench: 0.4 % overshoot,
   against 89 % for an integral-only squeeze).
3. **Hold.** The PI loop closes when the measured force is within 3 % of the
   target. The target is `safety * load_ff / (2 * mu_hat)`; `load_ff` is the
   planned static weight before lift-off and the low-passed wrist F/T load
   after it, allowed to rise at once and to fall at most 60 N/s, frozen when
   the object is set down and after a slip recovery. A 90 % crush ceiling
   clamps the target; a 95 % guard on the independent motor-current estimate
   latches `CRUSH_LIMIT`.
4. **Slip recovery.** When the detector raises the flag, the FSM enters
   SLIP_RECOVERY: while the load residual proves the object is still sliding,
   `mu_hat = min(mu_hat, Ft_slow / (2 Fn_slow))`; the command steps to the
   new feed-forward target `safety * load / (2 * mu_hat)` (clamped by the
   ceiling and the actuator limit, so a slip that would need more than the
   actuator can give saturates and the drop interlock fires). When the flag
   clears the FSM returns to HOLD with the adapted `mu_hat`; the load
   feed-forward stays frozen for 150 ms while the force settles.
5. **Release.** The command ramps down at 100 N/s and the FSM returns to
   IDLE after the measured force stays below 0.03 N for 5 ms.
6. **Fault latch.** `MISSED_GRASP`, `CRUSH_LIMIT` and `DROP_DETECTED`
   (`slip_disp_est > 10 mm`, with
   `v_est += (load_plan - F_wrist) / m * dt`, `s_est += v_est * dt`) latch
   the FAULT state with zero command. `reset` is accepted only in FAULT and
   only when the guard estimate is below 0.05 N; otherwise it is rejected and
   logged.

---

## Usage

Run from the repository root (no arguments, no network, no third-party
packages):

```bash
python3 days/2026-12-25_force-torque-grasp-slip-controller/grasp_slip_controller.py
```

It exits with status `0` and prints the full report only when every assertion
passes (~24 s, 275 lines, byte-identical on re-runs). The module can also be
imported and driven directly:

```python
import sys
sys.path.insert(0, "days/2026-12-25_force-torque-grasp-slip-controller")
from grasp_slip_controller import (
    GLASS_CUP, ALU_CAN, SAFETY, friction_capacity_n, friction_margin_n,
    GraspSim, Timeline, SlipDetector, SlipConfig,
)

# friction cone at the nominal grip: 2 mu Fn and 2 mu Fn - Ft
fn = GLASS_CUP.f_req_n(SAFETY)
print(round(friction_capacity_n(fn, GLASS_CUP.mu_s), 3),
      round(friction_margin_n(fn, GLASS_CUP.weight_n, GLASS_CUP.mu_s), 3))
# 2.698 0.54

# the nominal grasp (S1) in one call
sim = GraspSim("probe", GLASS_CUP, seed=20261225)
m = sim.run(Timeline(n_ticks=1500, start_tick=10, lift_tick=400, place_tick=1150,
                     release_tick=1200))
print(m.final_state, round(m.fn_hold_mean, 3), m.slip_disp_mm, m.triggers)
# IDLE 2.451 0.0 0

# an oily film at t = 0.9 s: slip is detected and the grip is boosted
sim = GraspSim("probe", ALU_CAN, seed=20261225)
m = sim.run(Timeline(n_ticks=1850, start_tick=10, lift_tick=400, place_tick=1550,
                     release_tick=1600, mu_schedule=((900, 0.18, 0.13),)))
print(m.detect_latency_ms, round(m.slip_disp_mm, 2), m.recovery_ms,
      round(m.mu_hat_final, 3), round(m.fn_max, 2))
# 3 2.06 48 0.125 17.31

# one detector tick: a shear of 2.67 N at Fn 2.452 N leaves a 0.024 N margin
det = SlipDetector(SlipConfig(mu_nominal=GLASS_CUP.mu_s))
st = det.update(0, 2.452, 2.670, 2.158, 2.158)
print(st.raw, st.margin < 0.05)
# True True
```

To change the design, edit the object catalogue (`EGG`, `THIN_GLASS`,
`GLASS_CUP`, `ALU_CAN`, `TOOLBOX`), the sensor constants (`TactileConfig`,
`SlipConfig`), the controller (`ControllerConfig`, `PlantConfig`) or the
scenario timelines; every number in the report is re-measured.

---

## Verified Output

Output of `python3 days/2026-12-25_force-torque-grasp-slip-controller/grasp_slip_controller.py`
(exit status 0, 275 lines, byte-identical on re-runs from a clean clone;
captured from the repository checkout):

```text
==============================================================================
Tactile / Force-Torque Grasp Controller & Slip Detection  --  2026-12-25 (Day 9)
==============================================================================

==============================================================================
[1] Contact mechanics - Coulomb friction cone and contact stiffness
==============================================================================

  -- friction cone of the two-pad pinch grasp (capacity = 2 * mu * Fn) --
    object          Fn (N)   mu     Ft (N)   capacity (N)  margin (N) utilization  margin %  in cone
    boundary               2.000   0.50    2.000       2.000       +0.000      1.000       0.0 %   yes
    inside                 2.000   0.50    1.200       2.000       +0.800      0.600      40.0 %   yes
    outside                2.000   0.50    2.400       2.000       -0.400      1.200     -20.0 %    no
    egg @ F_nom            0.876   0.42    0.589       0.736       +0.147      0.800      20.0 %   yes
    thin glass @ F_nom     1.839   0.50    1.472       1.839       +0.368      0.800      20.0 %   yes
    glass tumbler @ F_nom  2.453   0.55    2.158       2.698       +0.540      0.800      20.0 %   yes
    alu can @ F_nom        4.292   0.50    3.433       4.292       +0.858      0.800      20.0 %   yes
    toolbox @ F_nom       70.745   0.65   73.575      91.969      +18.394      0.800      20.0 %   yes

  -- contact stiffness: Hunt-Crossley vs Kelvin-Voigt, matched at x_ref --
    matched point      : x_ref = 0.50 mm, F_ref = 2.00 N -> k_HC = 178885 N/m^1.5, k_KV = 4000 N/m
    damping            : HC alpha = 40 s/m, KV c = 40 N s/m
    x (mm)   v (mm/s)   HC force (N)   KV force (N)   HC indentation inverse (mm)
     0.20     +0.00        0.5060        0.8000           0.2000
     0.50     +0.00        2.0000        2.0000           0.5000
     0.50     +4.00        2.3200        2.1600           0.5520
     0.50     -4.00        1.6800        1.8400           0.4451
     0.80     +2.00        4.3715        3.2800           0.8421

  -- loading / unloading hysteresis loop (x: 0 -> 0.8 mm -> 0) --
    Hunt-Crossley  loading peak 4.6953 N   unloading peak 3.4001 N   E_in 1.502515 mJ   E_out 1.088028 mJ   dissipated 0.414487 mJ (27.59 %)
    Kelvin-Voigt   loading peak 3.3600 N   unloading peak 3.0400 N   E_in 1.408000 mJ   E_out 1.155200 mJ   dissipated 0.252800 mJ (17.95 %)
    KV analytic loop   E_diss = 2 c v x_max = 0.256000 mJ - clip (c v)^2/(2k) = 0.003200 mJ -> 0.252800 mJ, numeric = 0.252800 mJ

  -- object catalogue (safety factor 1.25 -> F_nom = 1.25 * F_req) --
    object            mass kg   weight N   mu_s   mu_k   F_req N   F_nom N   F_crush N   window   F_nom/crush   indentation @ F_nom
    egg                 0.060      0.589   0.42   0.34     0.701     0.876      3.000    4.28x        0.292       0.456 mm
    thin glass cup      0.150      1.472   0.50   0.40     1.472     1.839      2.600    1.77x        0.707       0.617 mm
    glass tumbler       0.220      2.158   0.55   0.45     1.962     2.453      6.000    3.06x        0.409       0.570 mm
    aluminium can       0.350      3.433   0.50   0.42     3.433     4.292     40.000   11.65x        0.107       0.486 mm
    heavy toolbox       7.500     73.575   0.65   0.55    56.596    70.745    250.000    4.42x        0.283       1.078 mm
    contact patch (glass tumbler @ F_nom): radius 7.00 mm, peak pressure 31.9 kPa

==============================================================================
[2] Gripper sensors - tactile arrays, wrist F/T sensor, filters and slip detector
==============================================================================

  -- tactile array: parabolic contact patch sampled by the 6x6 taxel grid --
    glass tumbler Fn = 2.453 N -> patch radius 7.00 mm; taxel forces (N), 4 mm pitch, 6 x 6:
       0.000  0.000  0.000  0.000  0.000  0.000
       0.000  0.006  0.104  0.104  0.006  0.000
       0.000  0.104  0.401  0.401  0.104  0.000
       0.000  0.104  0.401  0.401  0.104  0.000
       0.000  0.006  0.104  0.104  0.006  0.000
       0.000  0.000  0.000  0.000  0.000  0.000
    sum of 36 taxels = 2.454146 N  (error 1.65e-03 N)
    active taxels (> 0.05 N): egg 4 (a = 5.00 mm), glass tumbler 12 (a = 7.00 mm)
    normal channel noise: mean +0.0022 N, sigma 0.0177 N (model: per-taxel 0.004 N x sqrt(36) / sqrt(2) = 0.0170 N)
    bias 0.30 N + drift 0.10 N/s: tare at t=0.1 s removes 0.310 N; residual drift after 1 s = +0.1035 N (analytic +0.100 N, still growing)

  -- wrist 6-axis force/torque sensor: noise, bias drift and least-squares tare --
    unloaded raw Fz (bias 0.35 N, no drift): mean +0.3492 N, sigma 0.0192 N (model 0.0200)
    drift 0.20 N/s: unloaded Fz mean 0.359 N at t=0.05 s -> 0.540 N at t=0.95 s (delta +0.181 N, model +0.180)
    tare fit (400 unloaded samples, 0.40 s): offset_z 0.3490 N (true 0.3600 + drift), slope_z +0.1999 N/s (true +0.2000)
    compensated Fz error at t = 1.4..1.7 s: mean +0.0027 N, sigma 0.0193 N
    uncompensated Fz error at t = 1.5 s: +0.653 N (bias 0.35 + 0.20 x 1.5 = 0.65 N)

  -- first-order low-pass filter step response and high-pass residual --
    tau = 4 ms step: y[0] = 0.2212, y[3] = 0.6321 (1-e^-1 = 0.6321), y[8] = 0.8946, y[19] = 0.9933
    DC input 3.0: LP = 2.999989, high-pass residual = 1.12e-05
    300 Hz, 0.6 N sine: LP output amplitude 0.0898 N (analytic attenuation 1/sqrt(1+(2 pi f tau)^2) = 0.1315)

  -- slip detector unit tests (synthetic channels, 2 s each) --
    (i)   clean hold       : triggers 0, max energy 6.09e-04 N^2 (threshold 0.050)
    (ii)  vibration burst : the flag raises at tick 512 (12 ms after onset), channel 'vib', clears at tick 830 (off-debounce 30 ms), trigger_count 1
    (iii) load drop 2.16 -> 0.70 N: flag at tick 503 (3 ms), channel 'resid', residual 0.25 N threshold
    (iv)  friction margin : Ft ramps 2.158 -> 2.670 N in 150 ms; margin crosses 0.05 N at tick 643 -> flag at tick 647, channel 'margin'
    (v)   debounce        : 3 ms flash -> 0 triggers, 4 ms -> 1, 5 ms -> 1 (on_ms = 4)
    (vi)  off-debounce    : condition removed at tick 600 -> flag clears at tick 629 (+29 ms)

==============================================================================
[3] Grasp plant and controller - dynamics unit tests
==============================================================================

  -- tangential slip dynamics against the analytic solution --
    stick  : Fn 2.453 N -> capacity 2.698 N vs weight 2.158 N -> slip vel 0.0000 m/s, slip 0.0000 mm, events 0
    slip   : Fn 1.000 N -> acceleration 5.7191 m/s^2 (analytic), v(50 ms) 0.2860 vs 0.2860 m/s, s(50 ms) 7.2918 vs 7.1489 mm, events 1
    stop   : Fn 3.000 N -> deceleration 2.4627 m/s^2, v0 0.2860 m/s, stops after 116 ms, distance 16.4587 mm vs v0^2/2a 16.6015 mm
    cone   : Fn = 0.999 F_req -> slip True, Fn = 1.001 F_req -> slip False
    dynamic: F_req static 1.962 N, a_z +4 m/s^2 -> 2.762 N (factor 1.408 vs (g+4)/g = 1.408), a_x 3 m/s^2 -> 2.052 N (factor 1.046 vs sqrt(g^2+9)/g = 1.046)

  -- geometric approach against the Hunt-Crossley contact model --
    egg             gap 0.80 mm at 12 mm/s: Fn reaches 0.20 N at tick 77 (77 ms), indentation 0.132 mm, force 0.202 N
    glass tumbler   gap 0.80 mm at 12 mm/s: Fn reaches 0.20 N at tick 73 (73 ms), indentation 0.084 mm, force 0.205 N
    heavy toolbox   gap 0.80 mm at 12 mm/s: Fn reaches 0.20 N at tick 68 (68 ms), indentation 0.024 mm, force 0.348 N

  -- force loop bench (noise-free): ramped PI+FF vs naive integral-only squeeze --
    PI + feed-forward + ramp  : contact tick 7, 95 % at tick 35 (28 ms after contact), overshoot   0.4 %, final 2.4525 N (err 1.4e-07)
    integral-only step        : contact tick 7, 95 % at tick 16 (9 ms after contact), overshoot  89.4 %, final 2.4702 N (err 1.8e-02)

==============================================================================
[4] Scenario S1 - nominal pinch grasp and hold (glass tumbler, 0.22 kg)
==============================================================================
    object     : glass tumbler  0.220 kg  mu_s 0.55  mu_k 0.45  weight 2.158 N  F_req 1.962 N  F_nom 2.453 N  F_crush 6.000 N
    timeline   : start 10 ms, lift 400 ms, place 1150 ms, release 1200 ms, detector on
    ticks 1500  final IDLE  fault None at None  contact 89  hold 130  release 1200  done 1264
    FSM events : 10:IDLE->APPROACH | 89:APPROACH->CONTACT | 130:CONTACT->HOLD | 1200:HOLD->RELEASE | 1264:RELEASE->IDLE
    force      : target 2.453 N  hold mean 2.451  abs err mean 0.0060  hold min 2.428 max 2.480  peak 2.480  overgrip ticks 0
    friction   : min margin 0.513 N (after recovery 0.000 N)  min margin ratio 19.2 %  slip events 0  slip ticks 0  slip 0.000 mm  max slip vel 0.0 mm/s
    slip logic : triggers 0  false alarms 0  detect latency None ms  recovery None ms  mu_hat 0.550  slip_disp_est 0.001 mm
    actuator   : cmd max 2.51 N  sat ticks 0  crush-ceiling ticks 0  crush False  window violations 0  loaded ticks 750
    summary    : peak Fn 2.480 N = 41.3 % of the crush limit, 101.1 % of the nominal target; contact at tick 89, in HOLD at tick 130 (41 ms after contact), release completes at tick 1264

==============================================================================
[5] Scenario S2 - fragile objects in a narrow force window (egg, thin glass cup)
==============================================================================
    allowed window: F_req <= Fn <= F_crush  (egg 0.701..3.000 N, thin glass cup 1.472..2.600 N)
    controller                        object           peak Fn   F_nom   peak/F_nom  peak/crush  hold min  window viol  slip mm  fault
    ramped PI+FF (controller)        thin glass cup     1.867   1.839      101.5%       71.8%     1.811            0    0.000  -
    ramped PI+FF (controller)        egg                0.912   0.876      104.1%       30.4%     0.846            0    0.000  -
    integral-only squeeze, no ramp   thin glass cup     2.467   1.839      134.1%       94.9%     0.000          550  1486.460  CRUSH_LIMIT@119
    integral-only squeeze, no ramp   egg                1.144   0.876      130.6%       38.1%     0.757            0    0.000  -

    [S2 ramped PI+FF (controller) / thin_glass]
    ticks 1100  final IDLE  fault None at None  contact 91  hold 130  release 930  done 987
    FSM events : 10:IDLE->APPROACH | 91:APPROACH->CONTACT | 130:CONTACT->HOLD | 930:HOLD->RELEASE | 987:RELEASE->IDLE
    force      : target 1.839 N  hold mean 1.835  abs err mean 0.0075  hold min 1.811 max 1.867  peak 1.867  overgrip ticks 0
    friction   : min margin 0.339 N (after recovery 0.000 N)  min margin ratio 18.7 %  slip events 0  slip ticks 0  slip 0.000 mm  max slip vel 0.0 mm/s
    slip logic : triggers 0  false alarms 0  detect latency None ms  recovery None ms  mu_hat 0.500  slip_disp_est 0.001 mm
    actuator   : cmd max 1.91 N  sat ticks 0  crush-ceiling ticks 0  crush False  window violations 0  loaded ticks 550

    [S2 ramped PI+FF (controller) / egg]
    ticks 1100  final IDLE  fault None at None  contact 93  hold 127  release 930  done 971
    FSM events : 10:IDLE->APPROACH | 93:APPROACH->CONTACT | 127:CONTACT->HOLD | 930:HOLD->RELEASE | 971:RELEASE->IDLE
    force      : target 0.876 N  hold mean 0.873  abs err mean 0.0078  hold min 0.846 max 0.912  peak 0.912  overgrip ticks 0
    friction   : min margin 0.122 N (after recovery 0.000 N)  min margin ratio 17.1 %  slip events 0  slip ticks 0  slip 0.000 mm  max slip vel 0.0 mm/s
    slip logic : triggers 0  false alarms 0  detect latency None ms  recovery None ms  mu_hat 0.420  slip_disp_est 0.002 mm
    actuator   : cmd max 0.96 N  sat ticks 0  crush-ceiling ticks 0  crush False  window violations 0  loaded ticks 550

==============================================================================
[6] Scenario S3 - sudden friction drop (oily film on the aluminium can, mu 0.50 -> 0.18)
==============================================================================
    object     : aluminium can  0.350 kg  mu_s 0.50  mu_k 0.42  weight 3.433 N  F_req 3.433 N  F_nom 4.292 N  F_crush 40.000 N
    timeline   : start 10 ms, lift 400 ms, oil film applied at 900 ms (mu_s 0.50 -> 0.18), place 1550 ms, release 1600 ms
    before the drop: Fn 4.292 N, capacity 4.292 N, load 3.433 N (margin 0.859 N, 20.0 %)
    after the drop : capacity at the held force = 2 x 0.18 x 4.292 = 1.545 N < load 3.433 N -> slip

    [A] detector ON - vibration + load-drop channels -> mu_hat adaptation -> force boost
    ticks 1850  final IDLE  fault None at None  contact 85  hold 131  release 1600  done 1809
    FSM events : 10:IDLE->APPROACH | 85:APPROACH->CONTACT | 131:CONTACT->HOLD | 903:HOLD->SLIP_RECOVERY | 948:SLIP_RECOVERY->HOLD | 1600:HOLD->RELEASE | 1809:RELEASE->IDLE
    force      : target 4.292 N  hold mean 10.314  abs err mean 0.0957  hold min 4.160 max 17.314  peak 17.314  overgrip ticks 0
    friction   : min margin -1.936 N (after recovery 2.725 N)  min margin ratio -129.3 %  slip events 1  slip ticks 48  slip 2.056 mm  max slip vel 69.3 mm/s
    slip logic : triggers 1  false alarms 0  detect latency 3 ms  recovery 48 ms  mu_hat 0.125  slip_disp_est 0.746 mm
    actuator   : cmd max 17.45 N  sat ticks 0  crush-ceiling ticks 0  crush False  window violations 0  loaded ticks 1150

    [B] detector OFF - the controller keeps the nominal force
    ticks 1850  final FAULT  fault DROP_DETECTED at 951  contact 85  hold 131  release None  done None
    FSM events : 10:IDLE->APPROACH | 85:APPROACH->CONTACT | 131:CONTACT->HOLD | 951:HOLD->FAULT(DROP_DETECTED)
    force      : target 4.292 N  hold mean 4.170  abs err mean 0.0130  hold min 0.412 max 4.320  peak 4.320  overgrip ticks 0
    friction   : min margin -3.303 N (after recovery 0.000 N)  min margin ratio -2524.7 %  slip events 1  slip ticks 650  slip 2016.715 mm  max slip vel 6283.3 mm/s
    slip logic : triggers 0  false alarms 0  detect latency None ms  recovery None ms  mu_hat 0.500  slip_disp_est 10.394 mm
    actuator   : cmd max 4.36 N  sat ticks 0  crush-ceiling ticks 0  crush False  window violations 637  loaded ticks 1150

    comparison : slip distance 2.056 mm (detector ON) vs 2016.715 mm (detector OFF); detect latency 3 ms; recovery 48 ms; final mu_hat 0.125; fault ON None, fault OFF DROP_DETECTED at tick 951

==============================================================================
[7] Scenario S4 - transport acceleration disturbance (vertical + horizontal, 2 Hz)
==============================================================================
    object     : aluminium can  0.350 kg  mu_s 0.50  mu_k 0.42  weight 3.433 N  F_req 3.433 N  F_nom 4.292 N  F_crush 40.000 N
    motion     : a_z = 4.0 sin(2 pi 2 t) m/s^2, a_x = 3.0 cos(2 pi 2 t) m/s^2 during ticks 400..1600
    load       : static 3.433 N -> range 2.034..4.833 N (peak 1.41x weight); required grip at the peak 4.833 N vs nominal 4.292 N

    [FF on  + detector]
    ticks 1900  final IDLE  fault None at None  contact 85  hold 131  release 1650  done 1743
    FSM events : 10:IDLE->APPROACH | 85:APPROACH->CONTACT | 131:CONTACT->HOLD | 1650:HOLD->RELEASE | 1743:RELEASE->IDLE
    force      : target 4.292 N  hold mean 4.576  abs err mean 0.0464  hold min 2.450 max 6.135  peak 6.135  overgrip ticks 0
    friction   : min margin 0.414 N (after recovery 0.000 N)  min margin ratio 16.7 %  slip events 0  slip ticks 0  slip 0.000 mm  max slip vel 0.0 mm/s
    slip logic : triggers 0  false alarms 0  detect latency None ms  recovery None ms  mu_hat 0.500  slip_disp_est 0.000 mm
    actuator   : cmd max 6.17 N  sat ticks 0  crush-ceiling ticks 0  crush False  window violations 0  loaded ticks 1200

    [FF off + detector]
    ticks 1900  final IDLE  fault None at None  contact 85  hold 131  release 1650  done 1741
    FSM events : 10:IDLE->APPROACH | 85:APPROACH->CONTACT | 131:CONTACT->HOLD | 450:HOLD->SLIP_RECOVERY | 486:SLIP_RECOVERY->HOLD | 1650:HOLD->RELEASE | 1741:RELEASE->IDLE
    force      : target 4.292 N  hold mean 5.008  abs err mean 0.0344  hold min 4.254 max 6.946  peak 6.946  overgrip ticks 3
    friction   : min margin -0.054 N (after recovery 0.046 N)  min margin ratio -1.3 %  slip events 1  slip ticks 21  slip 0.218 mm  max slip vel 16.2 mm/s
    slip logic : triggers 1  false alarms 0  detect latency 4 ms  recovery 21 ms  mu_hat 0.415  slip_disp_est 0.104 mm
    actuator   : cmd max 7.06 N  sat ticks 0  crush-ceiling ticks 0  crush False  window violations 6  loaded ticks 1200

    [FF off + no detector]
    ticks 1900  final FAULT  fault DROP_DETECTED at 530  contact 85  hold 131  release None  done None
    FSM events : 10:IDLE->APPROACH | 85:APPROACH->CONTACT | 131:CONTACT->HOLD | 530:HOLD->FAULT(DROP_DETECTED)
    force      : target 4.292 N  hold mean 4.289  abs err mean 0.0045  hold min 4.254 max 4.304  peak 4.304  overgrip ticks 0
    friction   : min margin -0.552 N (after recovery 0.000 N)  min margin ratio -12.9 %  slip events 1  slip ticks 1154  slip 5935.490 mm  max slip vel 11142.5 mm/s
    slip logic : triggers 0  false alarms 0  detect latency None ms  recovery None ms  mu_hat 0.500  slip_disp_est 10.131 mm
    actuator   : cmd max 4.35 N  sat ticks 0  crush-ceiling ticks 0  crush False  window violations 1154  loaded ticks 1200

    comparison : slip events 0 / 1 / 1 - slip distance 0.000 / 0.218 / 5935.490 mm - min margin ratio 16.7 / -1.3 / -12.9 % - peak Fn 6.14 / 6.95 / 4.30 N

==============================================================================
[8] Scenario S5 - wrist F/T bias drift and two-point tare (thin glass cup)
==============================================================================
    object     : thin glass cup  0.150 kg  mu_s 0.50  mu_k 0.40  weight 1.472 N  F_req 1.472 N  F_nom 1.839 N  F_crush 2.600 N
    wrist F/T  : bias (fx, fy, fz) = (0.05, -0.02, 0.25) N, drift (0, 0, 0.20) N/s (unloaded window ticks 20..420 for the tare)
    expected   : uncompensated load read at lift (t = 0.80 s) = 1.881 N vs true 1.472 N; target = 1.25 x load / (2 mu_s)
    tare fit   : 400 unloaded samples -> offset_fz 0.2509 N (true 0.25), slope_fz +0.1912 N/s (true +0.20), t_mean 0.220 s
    compensated read error at lift: +0.0242 N

    [A] tare OFF - drift is read as extra payload -> feed-forward over-grips
    ticks 2700  final IDLE  fault None at None  contact 531  hold 570  release 2450  done 2513
    FSM events : 450:IDLE->APPROACH | 531:APPROACH->CONTACT | 570:CONTACT->HOLD | 2450:HOLD->RELEASE | 2513:RELEASE->IDLE
    force      : target 1.839 N  hold mean 2.288  abs err mean 0.0118  hold min 1.823 max 2.436  peak 2.436  overgrip ticks 0
    friction   : min margin 0.469 N (after recovery 0.000 N)  min margin ratio 24.2 %  slip events 0  slip ticks 0  slip 0.000 mm  max slip vel 0.0 mm/s
    slip logic : triggers 0  false alarms 0  detect latency None ms  recovery None ms  mu_hat 0.500  slip_disp_est 0.000 mm
    actuator   : cmd max 2.75 N  sat ticks 0  crush-ceiling ticks 1710  crush False  window violations 0  loaded ticks 1600

    [B] tare ON - offset and drift slope removed
    ticks 2700  final IDLE  fault None at None  contact 531  hold 570  release 2450  done 2507
    FSM events : 450:IDLE->APPROACH | 531:APPROACH->CONTACT | 570:CONTACT->HOLD | 2450:HOLD->RELEASE | 2507:RELEASE->IDLE
    force      : target 1.839 N  hold mean 1.852  abs err mean 0.0074  hold min 1.823 max 1.887  peak 1.887  overgrip ticks 0
    friction   : min margin 0.352 N (after recovery 0.000 N)  min margin ratio 19.3 %  slip events 0  slip ticks 0  slip 0.000 mm  max slip vel 0.0 mm/s
    slip logic : triggers 0  false alarms 0  detect latency None ms  recovery None ms  mu_hat 0.500  slip_disp_est 0.000 mm
    actuator   : cmd max 1.92 N  sat ticks 0  crush-ceiling ticks 0  crush False  window violations 0  loaded ticks 1600

    comparison : peak Fn 2.436 N vs 1.887 N (crush limit 2.600 N, crush ceiling 2.340 N = 90 %); ceiling-clamped ticks 1710 vs 0; fault OFF None, ON None; slip 0.000 vs 0.000 mm

==============================================================================
[9] Scenario S6 - safety interlock and fault latch (missed grasp, crush, drop)
==============================================================================
    [a] missed grasp - no object between the pads (approach timeout 150 ms)
    ticks 420  final IDLE  fault None at 161  contact None  hold None  release None  done None
    FSM events : 10:IDLE->APPROACH | 100:reset_rejected(state=APPROACH, fn_guard=0.000) | 161:APPROACH->FAULT(MISSED_GRASP) | 250:FAULT->IDLE(reset after MISSED_GRASP) | 300:reset_rejected(state=IDLE, fn_guard=0.000)
    force      : target 0.876 N  hold mean 0.000  abs err mean 0.0000  hold min 0.000 max 0.000  peak 0.000  overgrip ticks 0
    friction   : min margin 0.000 N (after recovery 0.000 N)  min margin ratio 0.0 %  slip events 0  slip ticks 0  slip 0.000 mm  max slip vel 0.0 mm/s
    slip logic : triggers 0  false alarms 0  detect latency None ms  recovery None ms  mu_hat 0.420  slip_disp_est 0.000 mm
    actuator   : cmd max 0.00 N  sat ticks 0  crush-ceiling ticks 0  crush False  window violations 0  loaded ticks 0

    [b] stuck tactile channel (reads 0 N from tick 600) with slip detection disabled
        -> PI integral wind-up -> the independent crush guard must catch it
    ticks 1000  final FAULT  fault CRUSH_LIMIT at 662  contact 93  hold 127  release None  done None
    FSM events : 10:IDLE->APPROACH | 93:APPROACH->CONTACT | 127:CONTACT->HOLD | 662:HOLD->FAULT(CRUSH_LIMIT)
    force      : target 0.876 N  hold mean 0.999  abs err mean 0.1333  hold min 0.846 max 2.847  peak 2.873  overgrip ticks 56
    friction   : min margin 0.122 N (after recovery 0.000 N)  min margin ratio 17.1 %  slip events 1  slip ticks 226  slip 238.125 mm  max slip vel 2155.2 mm/s
    slip logic : triggers 0  false alarms 0  detect latency None ms  recovery None ms  mu_hat 0.420  slip_disp_est 0.001 mm
    actuator   : cmd max 3.07 N  sat ticks 0  crush-ceiling ticks 0  crush False  window violations 226  loaded ticks 600
    force at the latch: 2.873 N = 95.8 % of the 3.000 N crush limit

    [c] drop / slip-limit - 7.5 kg toolbox, friction drops to mu 0.20 / 0.15 at tick 800
    ticks 1300  final FAULT  fault DROP_DETECTED at 858  contact 82  hold 370  release None  done None
    FSM events : 10:IDLE->APPROACH | 82:APPROACH->CONTACT | 370:CONTACT->HOLD | 803:HOLD->SLIP_RECOVERY | 858:SLIP_RECOVERY->FAULT(DROP_DETECTED)
    force      : target 70.745 N  hold mean 75.337  abs err mean 12.3763  hold min 69.971 max 119.934  peak 119.942  overgrip ticks 0
    friction   : min margin -45.324 N (after recovery 0.000 N)  min margin ratio -160.4 %  slip events 1  slip ticks 450  slip 873.326 mm  max slip vel 4119.9 mm/s
    slip logic : triggers 1  false alarms 0  detect latency 3 ms  recovery None ms  mu_hat 0.149  slip_disp_est 10.119 mm
    actuator   : cmd max 120.00 N  sat ticks 54  crush-ceiling ticks 102  crush False  window violations 385  loaded ticks 850
    recovery attempt: F_target needed = 1.25 x 73.575 / (2 x 0.15) = 306.6 N > actuator limit 120 N -> command saturates at 120.0 N, capacity 2 x 0.15 x 120 = 36.0 N < 73.575 N
    slip at the latch: 10.120 mm estimated (limit 10 mm), force at latch 119.94 N (crush limit 250 N)
    reset protocol: attempt at tick 860 (force 119.9 N -> residue) accepted 1, rejected 1; events tail: 803:HOLD->SLIP_RECOVERY | 858:SLIP_RECOVERY->FAULT(DROP_DETECTED) | 860:reset_rejected(state=FAULT, fn_guard=93.421) | 978:FAULT->IDLE(reset after DROP_DETECTED)

==============================================================================
[10] Field summary - verification outcomes
==============================================================================
    scenario                          verdict   headline
    S1 nominal hold (glass tumbler)   OK        0 slip, 0 over-grip, hold err 6.0 mN, min margin 19.2 %
    S2 fragile (thin glass, egg)      OK        peaks 1.867 / 0.912 N inside the window; naive squeeze: CRUSH_LIMIT on thin glass
    S3 friction drop (alu can)        OK        detected in 3 ms, slip 2.06 mm, recovered in 48 ms, mu_hat 0.125; blind run drops
    S4 transport acceleration         OK        FF on: 0 slip; FF off: 1 slip events, 0.22 mm; blind: 5935.49 mm
    S5 F/T drift and tare             OK        tare off: grip pinned to the crush ceiling (2.44 N, 1710 ticks); tare on: peak 1.887 N, 0 slip
    S6 interlock and fault latch      OK        MISSED_GRASP@161, CRUSH_LIMIT@662, DROP_DETECTED@858; resets gated on zero force

    total verification checks : 194

    ALL ASSERTIONS PASSED

==============================================================================
End of report
==============================================================================
```

---

## What Is Checked

Every check calls `check(condition, message)`, which counts the verification
step and raises `AssertionError` on failure (194 checks in total):

* **Section [1] contact mechanics.** Cone boundary (inside/outside/on the
  boundary), margin sign, utilisation, infinity at zero squeeze, negative
  normal force is not a contact, safety 1.25 leaves exactly 20 % margin on
  every object, 1 % below `F_req` is outside the cone; Hunt-Crossley and
  Kelvin-Voigt matched at `x_ref`, HC is unilateral and scales as `x^1.5`,
  the HC inverse round-trips to 1e-15, KV analytic hysteresis
  `2 c v x_max - (c v)^2/(2k)` matches the numeric loop to 1e-12; contact
  radius doubles for 8x the force; every object has `F_nom < F_crush` and
  `mu_k < mu_s`.
* **Section [2] sensors.** Taxel sum reproduces `Fn` within 1 %, grid
  symmetry, a smaller patch lights fewer taxels; noise mean and sigma; shear
  sum tracks the true shear; a single tare removes the bias at its tick but
  not the ongoing drift (residual +0.10 N after 1 s); F/T noise sigma
  0.019 N, bias, drift delta 0.18 N in 0.9 s, least-squares tare recovers
  offset and slope, compensated error centred at zero; LP reaches 1-1/e at
  one time constant and settles in 5; DC is cancelled; 300 Hz passes the
  high-pass; slip detector: clean stream gives 0 triggers, vibration burst
  triggers in 1..12 ms and clears after the burst plus off-debounce, load
  drop triggers in 1..15 ms, margin crossing fires at the on-debounce,
  3 ms flash rejected / 4 ms accepted, off-debounce clears at 29 ms.
* **Section [3] dynamics.** Stick at `F_nom`, constant-acceleration slip
  against the analytic value, stopping distance against `v0^2/(2a)` within
  5 %, cone boundary separates stick from slip, `(g+a_z)/g` and
  `hypot(g,a_x)/g` load factors, contact threshold timing 66..80 ms for
  three objects, ramped PI+FF overshoot < 5 % and settle, integral-only
  overshoot > 40 %, contact debounce tick.
* **S1.** Contact 80..95 ms after start, HOLD within 60 ms, sequence
  completes, 0 slip, 0 over-grip, hold error < 10 mN, hold force within +-5 %
  of target, margin > 0.4 N and > 19 %, no detector trigger, no window
  violation, all four FSM states visited.
* **S2.** For both fragile objects the controller stays within 5 % of the
  nominal target, below the crush limit, above `F_req`, 0 slip, 0 window
  violations, no false trigger; the naive squeeze trips `CRUSH_LIMIT` on the
  thin glass cup (peak in the 94..100 % band of the crush limit, no damage),
  overshoots the egg by > 25 %, peaks higher than the controller on both
  objects and spends over-grip ticks on the egg only.
* **S3.** Detector on: slip occurs, detected within 15 ms, recovered within
  120 ms, slip distance < 4 mm, sequence completes, `mu_hat` converges to
  `mu_k` within 0.03, boosted force below 90 % of crush, no saturation, the
  margin goes negative during the episode and stays > 1 N after recovery.
  Detector off: `DROP_DETECTED`, slip past 10 mm, more than 100x the slip of
  the recovered run.
* **S4.** FF on: 0 slip, 0 triggers, margin ratio > 15 %, peak < 25 % of
  crush, sequence completes. FF off: slip occurs under the acceleration peak
  and stays far below the blind run, which ends in `DROP_DETECTED`.
* **S5.** Tare fit recovers offset and slope within 0.02, compensated load
  at lift within 50 mN; tare off: ceiling clamped, hold force > 1.25x
  nominal, peak between the ceiling and the crush limit; tare on: completes,
  0 slip, peak within 5 % of target, ceiling never reached, no trigger, hold
  error comparable with the untared run.
* **S6.** (a) `MISSED_GRASP` at exactly timeout + 1 tick, reset rejected in
  APPROACH and IDLE and accepted in FAULT, final IDLE with zero force;
  (b) `CRUSH_LIMIT` within 200 ms of the feedback fault, force at the latch
  in the 94..100 % band of the crush limit, never above it, fault stays
  latched; (c) `DROP_DETECTED` at the 10 mm slip limit (9..12 mm), boost
  saturates at the actuator limit, force never near crush, reset rejected
  while the force decays and accepted once it is zero.

---

## Limitations and Next Steps

* **One-dimensional slip.** Slip is integrated along the load direction; a
  torsional slip (object twisting about the pinch axis) or a two-dimensional
  tangential slip trajectory is not modelled. The wrist torque axes carry
  sensor noise only.
* **Force-source actuator.** From the contact event on, the jaw is modelled
  as a first-order force source (8 ms), not as a position-controlled jaw
  pressing against the object compliance. The stiffness only shapes the
  approach force and the contact patch.
* **Heuristic detector gating.** The vibration channel is masked during
  commanded ramps and for 30 ms after a lift / place, and re-arms after
  20 ms; those blanking windows and the thresholds are explicit design
  parameters, not learned. The `mu_hat` adaptation is a running minimum of
  the measured ratio while the load residual is positive, so a surface that
  recovers its friction stays at the adapted (lower) estimate until the next
  grasp.
* **Known payload.** The controller is given the object's mass and crush
  limit from the grasp plan (catalogue lookup); the load feed-forward then
  uses the wrist measurement. A wrong plan would move the crush guard
  accordingly.
* **Thresholded fault logic.** `CRUSH_LIMIT` and `DROP_DETECTED` are simple
  thresholds (95 % of crush on the independent estimate, 10 mm integrated
  slip displacement); there is no probability of failure and no
  debouncing of the crush guard beyond the 10 mN estimate noise.
* **Next steps** - add two-dimensional tangential slip and torsional
  friction, a position-controlled compliance model of the jaw, a learned
  slip classifier from the three channels, and fusing the Day 8 diagnostics
  / E-Stop and Day 6 safety interlock with this grasp FSM.

---

## References

* Mason, M. T., "Mechanics of Robotic Manipulation", MIT Press, 2001, ch. 4 -
  friction cones and limit surfaces.
* Hunt, K. H. & Crossley, F. R. E., "Coefficient of restitution interpreted
  as damping in vibroimpact", Journal of Applied Mechanics 42(2), 1975 - the
  nonlinear contact law implemented in `hc_force()`.
* Johnson, K. L., "Contact Mechanics", Cambridge University Press, 1985,
  ch. 4 - Hertzian contact radius and pressure distribution.
* Howe, R. D. & Cutkosky, M. R., "Sensing skin acceleration for slip and
  texture perception", IEEE ICRA 1989 - vibration-based slip detection.
* Siciliano, B. & Khatib, O. (eds.), "Springer Handbook of Robotics", 2nd
  ed., 2016, ch. 28 - grasp force closure and slip prevention.
* Murray, R. M., Li, Z. & Sastry, S. S., "A Mathematical Introduction to
  Robotic Manipulation", CRC Press, 1994, ch. 5 - contact forces and the
  friction cone.
