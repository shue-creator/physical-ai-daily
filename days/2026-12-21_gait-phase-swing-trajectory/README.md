# Bipedal Gait Phase State Machine and Swing-Foot Trajectory Generator

**Date:** 2026-12-21
**Topic:** Contact-driven gait phase finite-state machine (double support / single support, debounced foot contact, fault guards, phase re-anchoring), minimum-jerk and smootherstep swing-foot trajectories, and closed-form swing-leg inverse kinematics into hip / knee / ankle joint references
**Language:** Python 3 (standard library only — `math`, `dataclasses`, `enum`, `typing`)
**Files:** [`gait_phase_swing.py`](./gait_phase_swing.py)

---

## Overview

Days 1–4 built the balance layer (ZMP/LIPM, day 1), the arm kinematics (day 2), the
attitude estimator (day 3) and the leg dynamics with joint-torque control (day 4).
This day builds the piece that turns a footstep plan into motion: the **gait phase
state machine** that decides *which foot is on the ground and which one is in the
air*, the **swing-foot trajectory** that carries the swinging foot from one foothold
to the next without a velocity or acceleration jump at contact, and the **closed-form
swing-leg inverse kinematics** that turn that path into hip, knee and ankle
references.

The robot walks with the simplest complete bipedal schedule: a **double-support**
window (`T_ds = 0.10 s`) followed by a **single-support** swing (`T_sw = 0.40 s`),
alternating right and left foot every step period (`T_step = 0.50 s`). From those
three numbers and the step length (`L = 0.30 m`) the module derives the whole gait:
stance time `T_st = 0.60 s`, duty factor `0.60`, double-support share `20 %`,
cadence `120 steps/min`, walking speed `v = 0.60 m/s`, and the fore-aft foot lead
`v T_st / 2 = 0.18 m` that centres each stance foot under the travelling pelvis.

| # | component | what it does | verified by |
|---|---|---|---|
| 1 | `SwingTrajectory` | horizontal profiles (cycloid, cubic Hermite, quintic minimum-jerk) × vertical clearance bumps (cycloid, quartic, minimum-jerk up-down, smootherstep), analytic derivatives to third order | endpoint identities, symmetry, finite-difference derivative checks, exact peak values, squared-jerk integrals |
| 2 | `build_schedule` | 24-step steady foothold plan with re-anchoring to the actual lift-off time after a timing disturbance | foothold spacing `0.300 m`, fade lead `0.180 m`, plan vs FSM agreement to `0.0 s` |
| 3 | `DebouncedContact` | 5 ms ON / 3 ms OFF contact debouncer that reports the debounced state *and* the onset time of the physical event | latency, pulse-width sweep (1–4 ms rejected, 5 ms accepted), dropout sweep (1–2 ms rejected, 3 ms accepted) |
| 4 | `GaitPhaseFSM` | `DOUBLE_SUPPORT` ↔ `SINGLE_SUPPORT` with guards, fault detection (`swing_timeout`, `stance_contact_lost`, `no_stance_support_at_liftoff`), and per-tick foot command output | 24-step nominal walk (48 transitions, 0 faults), four disturbance scenarios, 1 kHz tick audit |
| 5 | `leg_ik` / `leg_fk` | closed-form knee-forward 2-link IK with a foot-flat ankle | `FK(IK)` round trip `2.2e-16 m` on 400 targets and `2.5e-16 m` over 9,696 swing ticks |

### Headline results (all measured by the program)

| what | result |
|---|---|
| gait metrics | `v = 0.600 m/s`, `120 steps/min`, duty `0.600`, double support `20 %`, single support `80 %`, fore-aft lead `0.180 m`, touchdown reach margin `0.0384 m` |
| swing profiles | min-jerk horizontal `∫(s''')² = 720` (minimum, vs cycloid `779.27`, cubic divergent) · smootherstep vertical bump C² at contact `b''(0) = 0`, `∫(b''')² = 21,065` (2.2× less than the min-jerk up-down bump) |
| nominal swing (0.60 m in 0.40 s, 0.06 m clearance) | peak speed **2.8125 m/s**, peak acceleration **22.09 m/s²**, touchdown velocity **0** and acceleration **0** |
| FSM nominal walk (24 steps, 12.01 s) | 24 lift-offs + 24 touchdowns, **0 faults**, every event on the scheduled tick (error `0.0 s`), touchdown confirmation latency 4 ticks with the onset time kept at the physical event, 24/24 landings on target to **0.0e+00 m** |
| commanded sole trajectories | max `2.8125 mm/tick` (= peak speed × dt), **jump at any of the 48 transitions = 0**, apex `0.0600 m` on both feet, no backward slip |
| swing-leg IK | `FK(IK) = 2.5e-16 m` over 9,696 swing ticks; hip `+2.26°..+38.22°`, knee `+34.40°..+63.58°`, ankle `+2.26°..+38.22°` (dorsiflexion); peak `|qd| = 4.29 / 4.70 / 4.29 rad/s`, peak `|qdd| = 65.9 / 91.7 / 65.9 rad/s²` |
| late touchdown (+80 ms at step 9) | swing extended to 0.480 s with `tau` clamped at 1.0, 79 ticks frozen at the foothold, landing error 0, **one +48 mm catch-up step**, lead restored to `0.180 m` from the next step |
| early touchdown (−60 ms at step 3) | `tau = 0.85`, foot **15.97 mm short** and **7.96 mm high**, two shortened steps (0.284 / 0.280 m), schedule re-anchored −60 ms, 24/24 steps |
| 2 ms in-air contact spike | naive FSM: false touchdown 0.300 m short + fault 0.1 s later · debounced FSM: **24/24 clean, 0 early touchdowns** |
| missed touchdown / stance loss | `swing_timeout` at `1.5 T_sw` (3.700 s, command frozen at the foothold) · 30 ms stance loss → `stance_contact_lost` 2 ms after onset · 2 ms stance glitch rejected |

---

## Physical AI & Humanoid Relevance

A legged robot is a **hybrid system**: its equations of motion change when a foot
touches or leaves the ground. A real-time locomotion controller is therefore always
organised around a *phase scheduler* that says which contact mode the robot is in
and which leg should swing next, and around *swing trajectories* that respect the
contact transitions.

* **Hybrid phase scheduling** is the standard formulation of bipedal control from
  Raibert's hopping-state machine onward and the backbone of hybrid zero dynamics
  (Westervelt et al.). Even a modern whole-body or learned controller still needs a
  discrete contact-phase layer with guards on measured foot contact — because the
  phase decides which constraints and which reference are active.
* **Contact sensors are noisy.** A foot switch bounces for a few milliseconds at
  heel strike, and a foot can brush an obstacle mid-swing. Accepting a single raw
  sample as "touchdown" therefore produces exactly the failure this module
  demonstrates: a false touchdown 0.300 m short, followed by a fault when the next
  leg is asked to lift while the "stance" foot is still in the air.
* **Zero-impact foot placement matters.** A swing foot that arrives with nonzero
  velocity or acceleration delivers an impulse to the robot, which the balance
  controller then has to absorb. The module quantifies the trade-off between
  trajectory families (cycloid, cubic, quintic minimum-jerk, smootherstep) with
  their exact peak speeds, peak accelerations and squared-jerk integrals.
* **Timing disturbances are the norm, not the exception.** A foot that lands 80 ms
  late or 60 ms early re-defines every following event. Re-anchoring the schedule
  from the actual touchdown time and planning the next foothold from the actual
  lift-off time is what keeps the walking rhythm and the fore-aft lead intact,
  instead of drifting.
* **Gait output is a joint reference.** The final section closes the loop to the
  leg: a closed-form IK turns the sole path plus the travelling hip into hip, knee
  and ankle angles, and checks them against actuator position, speed and
  acceleration envelopes — the bridge from a footstep plan to the joint-torque
  layer of day 4.

---

## Mathematical Formulation

### 1. Gait timing, duty factor and foothold lead

With step period `T_step`, double-support time `T_ds` per step, and step length `L`:

```
T_sw = T_step - T_ds                      swing time of one foot
T_st = T_sw + 2 T_ds = T_step + T_ds      stance time of one foot
duty = T_st / (2 T_step)                  stance fraction of the gait cycle
DS   = 2 T_ds / (2 T_step)                double-support fraction
v    = L / T_step                         pelvis / walking speed
lead = v T_st / 2                         fore-aft foot lead (= trail)
```

For `L = 0.30 m`, `T_step = 0.50 s`, `T_ds = 0.10 s`: `T_sw = 0.40 s`, `T_st = 0.60 s`,
`duty = 0.60`, `DS = 0.20`, `v = 0.60 m/s`, `cadence = 60 / T_step = 120 steps/min`,
`lead = 0.18 m`, `stride = 2 L = 0.60 m`. The hip travels at `x_hip(t) = v t`, so a
foot that lands at time `t_land` is placed at

```
x_foothold(t_land) = v t_land + lead = v (t_land + T_st / 2)
```

which puts the foot `lead` ahead of the hip at touchdown and `lead` behind it at
lift-off (symmetrical stance, mid-stance directly under the hip). Footholds are
therefore spaced exactly `L` apart, and the same foot swings `2 L = 0.60 m` in
`T_sw = 0.40 s` (mean foot speed `1.5 m/s = 2.5 v`).

At `t = 0` the left foot has just landed at `x = +0.180 m` and the right foot landed
one step earlier at `x = -0.120 m`; the first swing is the right foot, lift-off
`0.100 s`, touchdown `0.500 s`.

### 2. Swing-foot trajectory profiles

Normalised time `tau = (t - t_lift) / T_sw` runs from 0 to 1. The horizontal path
is `x(tau) = x_0 + Δx s(tau)`, the vertical clearance is `z(tau) = h b(tau)` and the
lateral coordinate is constant at `y = ± W / 2`.

**Horizontal step profiles** (`s(0) = 0, s(1) = 1, s'(0) = s'(1) = 0`):

| profile | `s(τ)` | `s''(0)` | `s''(1)` | peak `s'` | peak `|s''|` | `∫ (s''')² dτ` |
|---|---|---|---|---|---|---|
| cycloid | `τ - sin(2πτ) / (2π)` | 0 | 0 | 2.000 | 6.283 | 779.27 (= `8π⁴`) |
| cubic Hermite | `3τ² - 2τ³` | +6 | −6 | 1.500 | 6.000 | divergent (jerk impulses ±12 at both ends) |
| **quintic minimum-jerk** | `10τ³ - 15τ⁴ + 6τ⁵` | 0 | 0 | 1.875 | 5.7735 (= `10/√3`) | **720** |

The quintic minimum-jerk profile is the unique minimiser of `∫ (s''')² dτ` under the
boundary conditions `s = 0, 1` and `s' = s'' = 0` (Flash & Hogan). The cubic Hermite
is the minimum-*acceleration*-squared profile but steps its acceleration from +6 to
−6 at both ends, and the cycloid is C² but has a higher peak acceleration and 8 %
more squared jerk.

**Vertical clearance bumps** (`b(0) = b(1) = 0, b(0.5) = 1`):

| profile | `b(τ)` | `b''(0)` | `b''(0.5)` | peak `b'` | peak `|b''|` | `∫ (b''')² dτ` |
|---|---|---|---|---|---|---|
| cycloid | `(1 - cos 2πτ)/2` | 19.739 | −19.739 | 3.142 | 19.739 | 7,691.11 |
| quartic | `16 τ²(1-τ)²` | 32.000 | −16.000 | 3.079 | 32.000 | 12,288 |
| minimum-jerk up-down | quintic rise on `[0, ½]`, mirrored | 0 | 0 | 3.750 | 23.094 | 46,080 |
| **smootherstep** | `64 τ³(1-τ)³` | **0** | −24.000 | 3.435 | 24.000 | **21,065.14** (= `384²/7`) |

Only the last two are C² at the moment of ground contact (`b''(0) = 0`); the cycloid
and quartic bumps meet the ground with a vertical acceleration step of `19.74 h/T²`
and `32 h/T²`. The smootherstep bump keeps the contact smooth and cuts the
squared-jerk integral 2.2× relative to the mirrored minimum-jerk bump, at the cost
of a 4 % larger peak acceleration (24 vs 23.09).

The default step is **minimum-jerk horizontal × smootherstep vertical**, so the sole
leaves and meets the ground with zero velocity *and* zero acceleration. For the
nominal step (`Δx = 0.60 m`, `T_sw = 0.40 s`, `h = 0.06 m`):

```
peak speed      = 1.875 Δx / T_sw            = 2.8125 m/s      (at tau = 0.5)
peak accel-x    = (10/√3) Δx / T_sw²         = 21.651 m/s²
peak accel-z    = 24 h / T_sw²               = 9.000 m/s²
touchdown v, a  = 0, 0
```

and for comparison with the other horizontal profiles: cycloid peak speed `3.000 m/s`
(peak `|a_x| 23.56`), cubic `2.250 m/s` with an acceleration step of `±22.5 m/s²` at
both ends, minimum-jerk `2.8125 m/s` (peak `|a_x| 21.65`).

### 3. Contact debouncing with event-onset timestamps

`DebouncedContact` samples the raw foot-switch bit once per 1 ms tick. The output
state flips to ON after `on_ms = 5` consecutive ON samples (OFF after
`off_ms = 3` consecutive OFF samples). When the flip happens, the reported *onset*
is the time of the first sample of the qualifying run — the physical edge, not the
confirmation tick. Consequences:

* a clean step-on at `t` is confirmed at tick `t + 4 ms` with onset `t`
  (OFF confirmed at `t + 2 ms`, onset `t`);
* ON pulses shorter than 5 ms and OFF dropouts shorter than 3 ms are rejected;
* a bounce that restarts the ON run moves the recorded onset to the start of the
  final qualifying run.

### 4. Gait phase state machine

States: `DOUBLE_SUPPORT` (DS), `SINGLE_SUPPORT` (SS, with `swing_leg ∈ {L, R}`) and
`FAULT`. The FSM is ticked at 1 kHz and sees only the two debounced contact bits.

| transition | guard / action |
|---|---|
| `DS → SS` (lift-off) | at `t = ds_onset + T_ds`: the *stance* leg (the one that is not about to lift) must be confirmed in contact, else fault `no_stance_support_at_liftoff`. On lift-off: `swing_start_x = leg_x[swing]`, `swing_target_x = v (t_lift + T_sw) + lead`, `swing_off_seen = False`. |
| `SS → DS` (touchdown) | the swing sensor must have reported OFF since lift-off (`swing_off_seen`) and now flip ON (debounced). `tau = clamp((onset - t_lift) / T_sw, 0, 1)`, `landing_x = x(tau)`, recorded on the onset time, not the confirmation tick. `ds_onset = onset`, `next_swing = stance leg`. |
| `SS → FAULT` | stance-foot debounced contact OFF → `stance_contact_lost`; or `t - t_lift ≥ T_sw (1 + max_extension) = 0.6 s` → `swing_timeout`. On fault, the swing command freezes at the current `tau` and the FSM stops scheduling. |

Every touchdown therefore **re-anchors** the schedule: the next double-support window
is timed from the touchdown onset (`t_lift,next = onset + T_ds`), and every following
event inherits the cumulative shift. Every lift-off **re-plans** the foothold from
the actual lift-off time, so the `0.18 m` lead is preserved after the disturbance.

`foot_command(leg, t)` returns the 3-D sole position: the trajectory value while
that leg is in `SS`, the stored planted foothold `(leg_x, leg_y, 0)` otherwise
(including during `FAULT`, where the swing leg is frozen).

### 5. Closed-form swing-leg inverse kinematics

Planar 2-link leg: thigh `l1 = 0.40 m`, shin `l2 = 0.40 m`, ankle joint `0.08 m`
above the sole, hip at `z_hip = 0.82 m`, hip `x_hip(t) = v t`. For an ankle target
relative to the hip `(dx, dz)` at distance `d = hypot(dx, dz)`:

```
knee  = arccos((d² - l1² - l2²) / (2 l1 l2))            knee flexion (>= 0, knee forward)
phi   = atan2(dx, -dz)                                  direction of the hip→ankle line
delta = atan2(l2 sin(knee), l1 + l2 cos(knee))          thigh offset from that line
hip   = phi + delta
ankle = foot_pitch - (hip - knee)                       foot flat => foot_pitch = 0
```

Forward kinematics `ankle = (l1 sin(hip) + l2 sin(hip - knee), -l1 cos(hip) - l2 cos(hip - knee))`
reproduces `(dx, dz)` to machine precision and the foot pitch `(hip - knee) + ankle`
stays zero, so the foot remains flat throughout the swing.

---

## How It Works

`gait_phase_swing.py` is a single dependency-free module (~1,760 lines) organised in
seven layers, each of which the `main()` report exercises in order:

1. **Trajectory primitives** — `cycloid_h`, `cubic_h`, `minjerk_h`, `cycloid_v`,
   `quartic_v`, `minjerk_v`, `smootherstep_v`, each returning a `ProfileValue(pos,
   vel, acc, jerk)`; `HORIZONTAL_PROFILES` / `VERTICAL_PROFILES` name them;
   `simpson_integral` supplies an independent check on the analytic integrals.
2. **`GaitParams`** — frozen dataclass holding the timing, geometry and actuator
   numbers, with derived properties (`swing_duration`, `stance_duration`,
   `swing_timeout`, `hip_speed`, `lead`, `cadence_spm`, `duty_factor`,
   `double_support_fraction`, `initial_left_x`, `initial_right_x`, `leg_y`).
3. **`SwingTrajectory`** — evaluates position, velocity and acceleration at any
   `tau` (clamped to `[0, 1]`), plus `x_at`, `position` and `peak_metrics`.
4. **`StepPlan` / `build_schedule`** — steady-state 24-step schedule; accepts
   `landing_offsets` to inject late/early touchdown and shifts all later steps.
5. **`DebouncedContact` / `ContactSim`** — the sensor filter and the simulated
   contact truth (nominal schedule plus extra-contact pulses and suppression
   intervals for spikes, bounce, missed contact and stance-foot loss).
6. **`GaitPhaseFSM` / `run_simulation`** — the state machine (states, guards,
   transitions, `StepRecord`s, `foot_command`) and the 1 kHz loop that records a
   `TickSample` per tick.
7. **`leg_fk` / `leg_ik`** — closed-form kinematics; `main()` audits them on random
   targets and on the actual swing commands of the nominal walk.

The report (`main()`) prints 13 sections and raises `AssertionError` on any failed
check. Nothing is hard-coded to pass: every number printed in the Verified Output
below is computed from the same code paths the assertions test.

---

## Usage

Run the verification program (no arguments, no network, no third-party packages):

```bash
cd days/2026-12-21_gait-phase-swing-trajectory
python3 gait_phase_swing.py
```

It exits with status `0` and prints the full report only when every assertion
passes (~1.2 s). The module can also be imported:

```python
from gait_phase_swing import (
    GaitParams, build_schedule, run_simulation, SwingTrajectory, leg_ik,
)

p = GaitParams()                                   # L=0.30 m, T_step=0.50 s, T_ds=0.10 s
schedule = build_schedule(p, 24)                   # 24 alternating steps, lead 0.18 m
result = run_simulation(p, schedule, 12.01)        # 1 kHz FSM + debounced contact
print(len(result.fsm.steps), result.fsm.phase)     # 24 steps, Phase.DOUBLE_SUPPORT
print(result.fsm.steps[0])                         # landing_x = 0.48 m, landing_error = 0.0

# One swing path and its joint reference at mid-swing (tau = 0.5)
traj = SwingTrajectory(-0.12, 0.48, -0.09, 0.06, 0.40)
x, y, z = traj.position(0.5)                       # (0.18, -0.09, 0.06)
q = leg_ik(p, x - p.hip_speed * 0.3, z + p.ankle_height - p.hip_height)
print(q.hip, q.knee, q.ankle)                      # 0.555, 1.110, 0.555 rad

# Inject a 60 ms early touchdown on step 3 and watch the schedule re-anchor
sch_e = build_schedule(p, 24, {3: -0.06})
res_e = run_simulation(p, sch_e, 12.01)
print(res_e.fsm.steps[3].tau_touchdown)            # 0.85 (nominal 1.0)
```

To change the motion, edit `GaitParams` (all timing and geometry follow) or pass
`horizontal="cycloid"` / `vertical="minjerk"` to `SwingTrajectory`. To change which
profiles the FSM uses, edit the defaults in `GaitPhaseFSM.step`.

---

## Verified Output

Output of `python3 gait_phase_swing.py` (exit status 0, 273 lines, byte-identical on
re-runs; captured from the repository checkout):

```text
==============================================================================
Bipedal gait phase state machine and swing-foot trajectory generator
FSM (DS / SS, debounced contact), minimum-jerk swing path, swing-leg IK
==============================================================================

==============================================================================
[1] Gait parameters and derived schedule
==============================================================================
    step length L          : 0.300 m   (distance between successive footholds)
    step period T_step     : 0.500 s   (time between successive lift-offs)
    double support T_ds    : 0.100 s   (both feet down before each swing)
    swing clearance h      : 0.060 m   (apex of the swing sole)
    stance width W         : 0.180 m   (lateral separation, feet at +/- 0.090 m)
    hip height / ankle     : 0.820 m / 0.080 m
    thigh / shin           : 0.400 m / 0.400 m
    FSM tick               : 1.0 ms
    swing duration T_sw    : 0.400 s  (= T_step - T_ds)
    stance duration T_st   : 0.600 s  (= T_sw + 2 T_ds = T_step + T_ds)
    swing timeout          : 0.600 s  (= 1.5 T_sw)
    duty factor            : 0.600       (one foot in stance / full 2-step cycle)
    double-support share   : 0.200       (2 T_ds / cycle)
    single-support share   : 0.800       (2 T_sw / cycle)
    cadence                : 120.0 steps/min
    walking speed v        : 0.600 m/s
    fore-aft foot lead     : 0.180 m   (= v T_st / 2, ahead at touchdown, behind at lift-off)
    initial footholds      : left x = +0.180 m (just landed), right x = -0.120 m
    reach at touchdown     : hip-ankle 0.7616 m vs leg length 0.800 m (margin 0.0384 m, knee flexion 35.7 deg)
    reach at mid-swing     : hip-ankle 0.6800 m (knee flexion 63.6 deg)

==============================================================================
[2] Normalised trajectory primitives
==============================================================================
    Horizontal step profiles s(tau), s(0)=0, s(1)=1, s'(0)=s'(1)=0 (normalised units):
    profile     s(1)    s''(0)    s''(1)    peak s'   peak |s''|   int (s''')^2 dt
    cycloid     1.000   +0.000    -0.000    2.0000      6.2832         779.27
    cubic       1.000   +6.000    -6.000    1.5000      6.0000         ~inf*
    minjerk     1.000   +0.000    +0.000    1.8750      5.7735         720.00
    * cubic Hermite: acceleration steps from +6 to -6 (jerk impulse +/-12) at the ends;
      144 is the interior integral excluding those impulses. Quintic minimum-jerk minimises it (720).

    Vertical clearance bumps b(tau), b(0)=b(1)=0, b(0.5)=1 (normalised units):
    profile       b(0.5)   b'(0)    b''(0)   b''(0.5)   peak b'   peak |b''|   int (b''')^2 dt
    cycloid        1.000  +0.0000  +19.739   -19.739    3.1416     19.7392        7691.11
    quartic        1.000  +0.0000  +32.000   -16.000    3.0792     32.0000       12288.00
    minjerk        1.000  +0.0000   +0.000    +0.000    3.7500     23.0940       46080.00
    smootherstep   1.000  +0.0000   +0.000   -24.000    3.4346     24.0000       21065.14
    -> the cycloid and quartic bumps meet the ground with a nonzero vertical acceleration
       step (b''(0) = 19.74 and 32.0); only the minjerk and smootherstep bumps are C2 at
       contact (b''(0) = 0). smootherstep cuts the squared-jerk integral 2.2x vs minjerk.

==============================================================================
[3] Swing-foot trajectory for one nominal step
==============================================================================
    default profiles       : horizontal = minjerk, vertical = smootherstep
    start -> end           : x -0.1200 -> +0.4800 m (delta 0.6000 m), y = -0.090 m, clearance 0.060 m, T = 0.400 s
    tau = 0.0              : x -0.120000  z +0.000000  vx +0.000e+00  vz +0.000e+00  ax +0.000e+00  az +0.000e+00
    tau = 0.5              : x +0.180000  z +0.060000  vx +2.8125  vz +0.000e+00  ax +0.000e+00  az -9.0000
    tau = 1.0              : x +0.480000  z +0.000000  vx +0.000e+00  vz +0.000e+00  ax +0.000e+00  az +0.000e+00
    peaks                  : speed 2.8125 m/s (vx 2.8125), accel 22.0888 m/s^2 (ax 21.6506, az 9.0000)
    touchdown velocity     : 0.000e+00 m/s, acceleration 0.000e+00 m/s^2
    mean foot speed        : 1.500 m/s = 2.50 x hip speed (hip moves 0.240 m during the swing)

    Horizontal profile comparison in physical units (same 0.60 m, 0.40 s, smootherstep bump):
    profile     peak speed   peak |a| [m/s^2]   a_x(0) [m/s^2]   a_x(1) [m/s^2]
    cycloid       3.0000        23.5619          +0.0000          -0.0000
    cubic         2.2500        22.5000         +22.5000         -22.5000
    minjerk       2.8125        21.6506          +0.0000          +0.0000

==============================================================================
[4] Steady-state footstep schedule and gait metrics
==============================================================================
    steps planned          : 24 (one per step period), feet alternate right / left
    schedule horizon       : 0.100 s (first lift-off) .. 12.000 s (last touchdown) = 12.0 s
    idx leg  lift-off  touchdown   tau     start_x   target_x   landing_x   err[mm]
      0  R      0.100       nan     nan   -0.1200     0.4800        nan    0.0000
      1  L      0.600       nan     nan    0.1800     0.7800        nan    0.0000
      2  R      1.100       nan     nan    0.4800     1.0800        nan    0.0000
      3  L      1.600       nan     nan    0.7800     1.3800        nan    0.0000
      4  R      2.100       nan     nan    1.0800     1.6800        nan    0.0000
     21  L     10.600       nan     nan    6.1800     6.7800        nan    0.0000
     22  R     11.100       nan     nan    6.4800     7.0800        nan    0.0000
     23  L     11.600       nan     nan    6.7800     7.3800        nan    0.0000
    step length (checked)  : every consecutive foothold differs by 0.300 m
    same-foot swing        : 0.600 m over 0.400 s (foot mean 1.500 m/s)
    gait cycle             : 1.000 s = stance 0.600 s + swing 0.400 s
    stride length          : 0.600 m (two steps)
    speed / cadence        : 0.600 m/s | 120.0 steps/min | duty 0.60 | double support 20 %
    distance over 12 s     : 7.20 m = 24 x 0.30 m

==============================================================================
[5] Contact debouncing
==============================================================================
    Debouncer             : 5 ms ON / 3 ms OFF at 1 kHz; onset time = first sample of the qualifying run
    clean contact [1.000, 2.000) : on confirmed at tick 1004 (onset 1.000, latency 4 ms); off confirmed at tick 2002 (onset 2.000, latency 2 ms)
    pulse width sweep     : ON pulses on a quiet line (state flips?)
       1 ms pulse -> rejected
       2 ms pulse -> rejected
       3 ms pulse -> rejected
       4 ms pulse -> rejected
       5 ms pulse -> ACCEPTED at tick 24, onset 0.020
       6 ms pulse -> ACCEPTED at tick 24, onset 0.020
       8 ms pulse -> ACCEPTED at tick 24, onset 0.020
    dropout sweep         : OFF gaps in a held contact (state flips off?)
       1 ms dropout -> rejected
       2 ms dropout -> rejected
       3 ms dropout -> flipped off (accepted)
       4 ms dropout -> flipped off (accepted)
       5 ms dropout -> flipped off (accepted)

==============================================================================
[6] Gait phase state machine: nominal 24-step walk
==============================================================================
    parameters             : on/off debounce 5 / 3 ms, tick 1 ms, run 12.010 s (12011 ticks)
    result                 : 24 lift-offs, 24 touchdowns, 0 faults; final phase DS; completed steps 24
    state ticks            : DS 2315 (19.27 %), SS 9696 (80.73 %), FAULT 0
    design split           : DS 20.00 % / SS 80.00 % by event time; the measured DS share is lower by
                             the 4 ms touchdown-confirmation latency at each of the 24 landings
    first transitions      :
    tick   time    event       onset    tau     step  detail
      100    0.100  liftoff       0.100  0.0000     0  R leg lifts, L leg stance
      504    0.504  touchdown     0.500  1.0000     0  R leg lands
      600    0.600  liftoff       0.600  0.0000     1  L leg lifts, R leg stance
     1004    1.004  touchdown     1.000  1.0000     1  L leg lands
     1100    1.100  liftoff       1.100  0.0000     2  R leg lifts, L leg stance
     1504    1.504  touchdown     1.500  1.0000     2  R leg lands
    ...
    11600   11.600  liftoff      11.600  0.0000    23  L leg lifts, R leg stance
    12004   12.004  touchdown    12.000  1.0000    23  L leg lands
    event timing vs plan   : max lift-off error 0.0e+00 s, max touchdown error 0.0e+00 s
    confirmation latency   : touchdown = 4 ticks (debounce onset kept at the true event time);
                             lift-off tick = scheduled tick (0 latency)
    dwell (event time)     : DS 0.100 s, SS 0.400 s for every step (24 each, alternating R/L)
    landing accuracy       : max |landing_x - target_x| = 0.0e+00 m; tau at touchdown = 1.000000000..1.000000000
    footholds landed       : step lengths all 0.3000..0.3000 m (24 landings, final foothold x = 7.380 m)
    distance walked        : hip x = v t = 7.20 m at t = 12.0 s (0.600 m/s); touchdown lead = 0.180 m on every step

==============================================================================
[7] Commanded foot trajectories: continuity and clearances
==============================================================================
    ticks examined         : 12011 per leg (both feet commanded every tick)
    max change per tick    : left 2.8125 mm, right 2.8125 mm (bound peak speed x dt = 2.8125 mm)
    jump at any transition : 0.000e+00 m over all 48 FSM transitions
    backward motion        : min delta-x per tick = 0.000e+00 m (feet never slide backwards)
    sole height            : min -8.527e-16 m, max L 0.060000 m, max R 0.060000 m (clearance 0.060 m)
    lateral positions      : left y = +0.090 m, right y = -0.090 m (constant)

    Step 0 (right leg) command samples from the FSM foot_command output:
    tau    time     x [m]     z [m]     vx [m/s]   vz [m/s]   v [m/s]
    0.00   0.100   -0.1200   0.00000   +0.0000   +0.0000    0.0000
    0.10   0.140   -0.1149   0.00280   +0.3645   +0.1866    0.4095
    0.20   0.180   -0.0852   0.01573   +1.1520   +0.4424    1.2340
    0.30   0.220   -0.0222   0.03556   +1.9845   +0.5080    2.0485
    0.40   0.260   +0.0705   0.05308   +2.5920   +0.3318    2.6131
    0.50   0.300   +0.1800   0.06000   +2.8125   +0.0000    2.8125
    0.60   0.340   +0.2895   0.05308   +2.5920   -0.3318    2.6131
    0.70   0.380   +0.3822   0.03556   +1.9845   -0.5080    2.0485
    0.80   0.420   +0.4452   0.01573   +1.1520   -0.4424    1.2340
    0.90   0.460   +0.4749   0.00280   +0.3645   -0.1866    0.4095
    1.00   0.500   +0.4800   0.00000   +0.0000   +0.0000    0.0000
    measured swing time    : L 4.848 s, R 4.848 s per 12.010 s run (design 12 x 0.400 = 4.800 s +
                             4 ticks of touchdown-confirmation latency per swing -> measured duty 0.5963)

==============================================================================
[8] Swing-leg joint references (closed-form IK)
==============================================================================
    leg model              : thigh 0.40 m, shin 0.40 m, ankle 0.08 m above sole
                             hip at z = 0.82 m, hip x = v t; knee-forward branch, foot flat (pitch 0)
    FK(IK) round trip      : 2.22e-16 m over 400 reachable ankle targets; |foot pitch| <= 0.0e+00 rad
    unreachable targets    : 3/3 correctly rejected (d = 0.86, 0.849, 0.860 m vs reach [0.00, 0.80] m)
    walk audit             : 9696 single-support ticks in 24 swings; FK(IK) reproduction 2.48e-16 m
    hip x in swing frame   : foot relative to hip dx in [-0.2005, +0.2005] m (the lead is 0.180 m; the foot trails/surges 20 mm more while starting from rest)
    joint     range [deg]        peak |qd| [rad/s]   peak |qdd| [rad/s^2]   position limit   speed limit
    hip        +2.26 ..  +38.22        4.290             65.94            [-20, +100] deg      6 rad/s
    knee      +34.40 ..  +63.58        4.703             91.69            [+0, +140] deg      8 rad/s
    ankle      +2.26 ..  +38.22        4.290             65.94            [-45, +45] deg      6 rad/s
    ankle sign convention  : positive = dorsiflexion; foot stays flat (shin angle + ankle = 0) all swing
    stance leg (same IK)   : knee 35.7..44.7 deg, hip 4.2..31.5 deg, ankle 4.2..31.5 deg over px in [+/- 0.18] m

    Step 0 IK samples (hip frame, foot pitch 0):
    tau     x [m]     z [m]    dx [m]   dz [m]    hip [deg]  knee [deg]  ankle [deg]
    0.00    -0.1200   0.00000  -0.1800  -0.7400      +4.16      35.66      +31.50
    0.25    -0.0579   0.02531  -0.1779  -0.7147      +9.01      45.97      +36.96
    0.50    +0.1800   0.06000  -0.0000  -0.6800     +31.79      63.58      +31.79
    0.75    +0.4179   0.02531  +0.1779  -0.7147     +36.96      45.97       +9.01
    1.00    +0.4800   0.00000  +0.1800  -0.7400     +31.50      35.66       +4.16

==============================================================================
[9] Disturbance 1: late touchdown (+80 ms at step 9)
==============================================================================
    injected               : right/left foot contact of step 9 arrives 80 ms late (liftoff 4.600 s, planned landing 5.000 s -> actual 5.080 s)
    FSM response           : stays in SS for 0.480 s (nominal 0.400 s, +20 %), tau clamped at 1.0000, landing_x = 3.1800 m (error +0.000 mm)
    during the extension   : 79 ticks (79 ms) with tau = 1.0, swing sole constant at (3.1800, +0.09, 0.0e+00) -> 1 distinct position(s)
    result                 : 24/24 steps, phase DS, faults 0
    idx leg  lift-off  touchdown   tau     start_x   target_x   landing_x   err[mm]
      8  R      4.100     4.500  1.0000    2.2800     2.8800     2.8800    0.0000
      9  L      4.600     5.080  1.0000    2.5800     3.1800     3.1800    0.0000
     10  R      5.180     5.580  1.0000    2.8800     3.5280     3.5280    0.0000
     11  L      5.680     6.080  1.0000    3.1800     3.8280     3.8280    0.0000
    re-anchored schedule   : step 10 lift-off 5.180 s (nominal 5.100 + 0.080); step 10 target 3.5280 m (nominal 5.500 s foot 3.4800 + 0.048)
    step lengths 7..12     : 0.3000, 0.3000, 0.3480, 0.3000, 0.3000, 0.3000  (one +48 mm catch-up step, then back to 0.300 m)
    touchdown lead         : step 9 0.1320 m (landed late on the old foothold), steps 10..23 0.1800..0.1800 m (restored to 0.180 m)

==============================================================================
[10] Disturbance 2: early touchdown (-60 ms at step 3)
==============================================================================
    injected               : step 3 (left leg) contact arrives 60 ms early at t = 1.940 s (nominal 2.000 s) -> swing phase tau = 0.8500 (nominal 1.0)
    commanded sole at tau  : x 1.36403 m, z 7.96 mm -> 15.97 mm short of the foothold and 7.96 mm above the ground plane
    FSM response           : touchdown accepted at tick 1944 (onset kept at 1.940); swing frozen at tau = 0.8500, landing error -15.97 mm
    command at confirmation: sole z 7.01 mm -> 0.00 mm (7.01 mm step as the foot is placed on the ground plane at the new foothold)
    result                 : 24/24 steps, phase DS, faults 0
    idx leg  lift-off  touchdown   tau     start_x   target_x   landing_x   err[mm]
      1  L      0.600     1.000  1.0000    0.1800     0.7800     0.7800    0.0000
      2  R      1.100     1.500  1.0000    0.4800     1.0800     1.0800    0.0000
      3  L      1.600     1.940  0.8500    0.7800     1.3800     1.3640  -15.9671
      4  R      2.040     2.440  1.0000    1.0800     1.6440     1.6440    0.0000
      5  L      2.540     2.940  1.0000    1.3640     1.9440     1.9440    0.0000
    re-anchored schedule   : step 4 lift-off 2.040 s (nominal 2.100 -0.060); all later events shifted -60 ms
    step lengths 1..6      : 0.3000, 0.3000, 0.2840, 0.2800, 0.3000, 0.3000  (two shortened steps, back to 0.300 m from step 5)
    same-foot swing 4..7   : 0.5640, 0.5800, 0.6000, 0.6000 m (design 0.6000 m)
    touchdown lead         : step 3 0.2160 m (landed early on the nominal foothold), steps 4..23 0.1800..0.1800 m (restored to 0.180 m)

==============================================================================
[11] Disturbance 3: contact spike and touchdown bounce
==============================================================================
    injected               : 2 ms contact pulse on the right foot at t = 3.300 s, mid-swing of step 6 (liftoff 3.100, tau = 0.500, sole 0.300 m short of the target)
    debounced FSM (5/3 ms) : 24/24 steps, early touchdowns 0, faults 0, max landing error 0.0e+00 m
                             raw right contact True at ticks 3300,3301; debounced state never changes (contact_right stays False)
    naive FSM (1/1 ms)     : accepts a touchdown at tick 3300 (tau = 0.5000), landing error -0.3000 m;
                             then faults at tick 3400 (3.400 s): no_stance_support_at_liftoff; 7 landings recorded, phase FAULT
    raw flips counted      : debounced R sensor 27 raw flips, 13 accepted ON events (naive: 27 raw flips, 14 ON events)
    touchdown bounce       : raw right contact drops for 1 ms at 0.501 and 0.503 s right after contact at 0.500 s
    debounced FSM (5/3 ms) : recorded onset 0.504 s (+4 ms), confirmation tick 508 (+8 ms);
                             next lift-off 0.604 s, next touchdown 1.000 s at tau = 0.9900 (-5.9 um) -> schedule re-anchors to nominal;
                             24/24 steps, worst landing error 5.9 um, faults 0
    naive FSM (1/1 ms)     : recorded onset 0.500 s (0 ms latency), 24/24 steps, faults 0

==============================================================================
[12] Disturbance 4: missed contact and stance-foot loss
==============================================================================
    (a) missed touchdown   : right-foot contact suppressed from 3.500 s (step 6 landed at 3.500 s on the schedule);
                             left foot kept on the ground so the FSM cannot start the next step
        response           : SS extended past tau = 1 (sole held at (2.2800, -0.09, 0.0)); fault 'swing_timeout' at tick 3700 (t = 3.700 s, elapsed 0.600 s = 1.5 T_sw)
        command during hold: 201 ticks, 1 distinct sole position (frozen at the target foothold), steps completed 6, tau = 1.0000
        phase              : FAULT
    (b) stance-foot loss   : right-foot (stance) contact drops for 30 ms at 5.750 s, during step 11 (left leg swinging from 5.600 s)
        response           : debounced OFF after 3 samples -> fault 'stance_contact_lost' at tick 5752 (t = 5.752 s, tau = 0.380); swing leg frozen; steps completed 11
    (c) 2 ms stance glitch : right-foot contact drops for 2 ms at 5.750 s (below the 3 ms OFF threshold)
        response           : rejected; 24/24 steps completed, phase DS, faults 0

==============================================================================
[13] Summary
==============================================================================
    ALL CHECKS PASSED
    - Gait schedule: L = 0.30 m, T_step = 0.50 s, T_sw = 0.40 s,
      T_st = 0.60 s -> v = 0.60 m/s, 120 steps/min, duty 0.60,
      double support 20 %, fore-aft lead 0.18 m, reach margin 0.0384 m
    - Swing profiles: quintic minimum-jerk horizontal (int jerk^2 = 720, peak speed 1.875) +
      smootherstep vertical bump (C2 at contact, int jerk^2 = 21065); 0.60 m swing in 0.40 s:
      peak 2.812 m/s, peak acceleration 22.09 m/s^2, touchdown velocity 0 and acceleration 0
    - FSM (5/3 ms debounce, 1 kHz): 24 lift-offs + 24 touchdowns in 12.01 s, 0 faults,
      every event on the scheduled tick (error 0), touchdown confirmation latency 4 ticks with onset at the true time,
      24/24 landings on target to 0.0e+00 m; command jump at transitions 0
    - Commanded soles: max 2.812 mm/tick (bound 2.812), apex 0.060 m on both feet,
      min height -8.5e-16 m, no backward slip
    - Swing-leg IK: FK(IK) 2.2e-16 m on 400 targets and 2.5e-16 m over 9696 swing ticks;
      hip 2.3..38.2 deg, knee 34.4..63.6 deg, ankle 2.3..38.2 deg;
      peak |qd| 4.29/4.70/4.29 rad/s, peak |qdd| 65.9/91.7/65.9 rad/s^2 (inside envelope)
    - Disturbances: +80 ms late -> tau clamps at 1, 79 ticks frozen at the foothold, one +48 mm catch-up step,
      lead restored to 0.180 m; -60 ms early -> tau 0.85, landing 15.97 mm short and 7.96 mm high;
      2 ms in-air spike -> naive FSM lands 0.300 m short and faults, debounced FSM 24/24 clean;
      missed contact -> swing_timeout at 1.5 T_sw (3.700 s); 30 ms stance loss -> fault 2 ms after onset;
      2 ms stance glitch rejected; double 1 ms bounce costs 4 ms onset and self-heals on the next step
==============================================================================
```

---

## What Is Checked

* **Gait identities** — `T_sw = T_step - T_ds`, `T_st = T_sw + 2 T_ds = T_step + T_ds`,
  DS + SS shares sum to 1, `duty = T_st / (2 T_step)`, `v = L / T_step`,
  `cadence = 60 / T_step`, `lead = v T_st / 2`, initial footholds `L / R = +0.18 / -0.12 m`,
  touchdown reach margin `0.0384 m`.
* **Profile primitives** — endpoint values and derivatives (`s(0)=0, s(1)=1, s'(0)=s'(1)=0`),
  symmetry `s(1-τ) = 1 - s(τ)` and `b(1-τ) = b(τ)`, analytic vs central-difference
  derivatives, peak velocity and acceleration against closed forms (`2.0`, `1.5`, `1.875`;
  `2π²`, `32`, `23.094`, `24.0`), squared-jerk integrals against `8π⁴`, `720`, `46080`,
  `384²/7`, and the contact-acceleration conditions `b''(0)`.
* **Trajectory** — exact endpoints, zero lift-off/touchdown velocity and acceleration,
  apex `z(0.5) = h`, peak speed `2.8125 m/s`, peak accelerations, symmetry, `z ≥ 0`
  inside the swing and `z > 0` strictly in the interior, finite-difference derivative
  checks, and the horizontal-profile comparison in physical units.
* **Schedule** — alternating legs, lift-off/landing times, foothold spacing `L`,
  same-foot swing `2L`, lead `0.18 m`, lateral offsets `±0.09 m`, and cumulative
  shift propagation in `build_schedule`.
* **Debouncer** — confirmation latency 4 ms (ON) / 2 ms (OFF) with onset at the
  physical edge, ON pulse-width sweep (1–4 ms rejected, 5–8 ms accepted), OFF dropout
  sweep (1–2 ms rejected, 3–5 ms accepted).
* **Nominal FSM walk** — 24 lift-offs + 24 touchdowns, 0 faults, alternating legs,
  event times equal to the plan to `1e-9 s`, lift-off on the scheduled tick,
  touchdown confirmation latency exactly 4 ticks, event-time dwell 0.100 s / 0.400 s,
  `tau = 1.0`, landing error `0`, step lengths `0.300 m`, lead `0.18 m` on every step.
* **Command output** — per-tick motion bounded by `peak speed × dt`, zero jump at
  all 48 transitions, monotone forward (no backward slip), apex height equal to the
  clearance on both feet, constant lateral positions, measured swing time 12 × 404
  ticks per leg.
* **Kinematics** — `FK(IK)` round trip on 400 random reachable targets and on 9,696
  swing ticks, foot pitch zero, three unreachable targets rejected, joint position
  ranges inside `[-20°, 100°]` (hip), `[0°, 140°]` (knee), `[-45°, 45°]` (ankle),
  peak speeds inside 6 / 8 / 6 rad/s and peak accelerations inside 250 rad/s²,
  stance-leg IK across the full stance window.
* **Late touchdown (+80 ms)** — SS duration 0.480 s, `tau` clamped at 1.0, 79 ticks
  frozen at the foothold (one distinct position), landing error `0`, one +48 mm
  catch-up step, lead restored to `0.180 m`, all other steps on their re-anchored
  targets, last touchdown at 12.08 s.
* **Early touchdown (−60 ms)** — `tau = 0.85`, landing 15.967 mm short, sole 7.96 mm
  above ground at contact, confirmation-tick z-step 7.01 mm, step lengths 0.284 /
  0.280 m then 0.300 m, same-foot swings 0.564 / 0.580 / 0.600 m, lead restored.
* **Contact spike** — 2 ms in-air pulse rejected by the 5 ms debouncer (24/24 steps,
  0 early touchdowns, 0 faults); the 1/1 ms naive FSM accepts a touchdown at
  `tau = 0.5` exactly `0.300 m` short and faults 0.1 s later with
  `no_stance_support_at_liftoff`.
* **Touchdown bounce** — double 1 ms dropout moves the recorded onset by +4 ms and
  the confirmation to +8 ms, the next touchdown arrives at `tau = 0.99`
  (5.9 µm short) and the schedule re-anchors to nominal; 24/24 steps.
* **Missed contact / stance loss** — `swing_timeout` at exactly `1.5 T_sw`
  (3.700 s), swing command frozen at the foothold and constant after the fault;
  30 ms stance loss → fault at tick 5752 (2 ms after onset) with the swing frozen;
  2 ms stance glitch rejected, 24/24 steps.

---

## Limitations and Next Steps

* **Planar, sagittal model.** The gait is a straight-line walk in the `x–z` plane;
  lateral balance (mediolateral foot placement, step width control) is not modelled.
  The next step is to add a linear inverted pendulum lateral channel and a
  capture-point foot placement law.
* **No dynamics / no torque.** The swing leg is tracked kinematically; the joint
  references are not closed through the day-4 dynamics and there is no swing-leg
  inverted-dynamics feed-forward (`tau = M qdd + C q + g`). Combining the two is the
  natural next module (whole-leg torque reference for the swing phase).
* **Fixed hip height and constant hip speed.** `z_hip = 0.82 m` and `x_hip = v t` are
  prescribed; a real pelvis bobs and slows at double support. The IK layer only
  needs the measured hip pose, so adding a pelvis trajectory changes nothing else.
* **The contact truth is a timeline.** Disturbances are injected into the contact
  sensor timeline rather than emerging from a full rigid-body simulation; the
  nominal run is exact by construction, and the four disturbance runs test the FSM
  logic against mismatched timing.
* **Envelope numbers are reference values.** The joint limits and speed/acceleration
  envelopes (6 / 8 / 6 rad/s, 250 rad/s²) are stated design references, not a
  particular robot's data sheet.
* **Next steps.** Add (1) a lateral DCM channel and capture-point footstep
  adjustment, (2) an event-based phase variable for a whole-body controller, and
  (3) a sim-to-real style contact latency / noise sweep over the four disturbance
  scenarios.

---

## References

* Westervelt, E. R., Grizzle, J. W., Chevallereau, C., Choi, J. H. & Morris, B.,
  *Feedback Control of Dynamic Bipedal Robot Locomotion*, CRC Press, 2007 —
  hybrid phase-based walking control and the double-support / single-support phase
  decomposition.
* Kajita, S. et al., *Introduction to Humanoid Robotics*, Springer, 2014 — walking
  pattern generation, duty factor, ZMP and footstep timing.
* Raibert, M. H., *Legged Robots That Balance*, MIT Press, 1986 — the hopper / biped
  running state machine (stance, thrust, flight, touchdown).
* Vukobratovic, M. & Borovac, B., "Zero-moment point — thirty five years of its
  life", *International Journal of Humanoid Robotics*, 1(1), 2004.
* Flash, T. & Hogan, N., "The coordination of arm movements: an experimentally
  confirmed mathematical model", *Journal of Neuroscience*, 5(7), 1985 — minimum-jerk
  trajectories.
* Biagiotti, L. & Melchiorri, C., *Trajectory Planning for Automatic Machines and
  Robots*, Springer, 2008 — cycloid, polynomial and spline profiles.
* Perlin, K., "Improving Noise", ACM SIGGRAPH 2002 — the quintic ease curve
  `6τ⁵ - 15τ⁴ + 10τ³` ("smootherstep"); the symmetric C² bump `64 τ³ (1-τ)³` used
  here is the standard smooth bump of the same quintic family.
