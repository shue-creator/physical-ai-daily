# ZMP / LIPM Bipedal Balance Controller

**Date:** 2026-12-17
**Topic:** Zero Moment Point (ZMP) balance and Linear Inverted Pendulum Model (LIPM) trajectory control for a biped / humanoid robot
**Language:** Python 3 (standard library only — `math`, `dataclasses`, `typing`)
**Files:** [`zmp_balance.py`](./zmp_balance.py)

---

## Overview

This module implements the balance stack that almost every walking humanoid robot
starts from: an inverted-pendulum model of the centre of mass (CoM), the Zero Moment
Point (ZMP) as the stability criterion, and a controller that keeps the ZMP inside the
convex polygon spanned by the feet.

Three things are provided:

1. **A model** (`LIPM`) that maps CoM motion to the ZMP and back, with an exact
   closed-form propagator (`cosh` / `sinh`) so no numerical drift enters the analysis.
2. **A stability criterion** (`SupportPolygon`) — the signed distance from a point to
   the boundary of the foot support region, i.e. the stability margin, plus a
   projection operator that saturates a ZMP command inside that region.
3. **Two controllers** — an ankle strategy for standing (`ZMPBalanceController`) and a
   capture-point (DCM) footstep strategy for walking (`dcm_footstep`,
   `simulate_walking`).

Everything is deterministic and self-verifying: `main()` recomputes every number quoted
below and raises `AssertionError` if a physical or numerical claim fails.

## Physical AI & Humanoid Relevance

A humanoid is an inverted pendulum with feet that are too small. The CoM sits roughly
0.8–1.0 m above the ground, and the foot support polygon is only about 0.25 m long and
0.10 m wide, so the robot is unstable whenever the ground reaction force cannot be
routed through that small area.

* **The ZMP is the control handle.** On a real robot the only thing the legs can
  physically command while both feet are on the ground is the centre of pressure (CoP)
  — the point where the resultant ground reaction force acts. When the CoP stays inside
  the foot, it coincides with the ZMP; when it cannot, the robot rotates about a foot
  edge and falls. Every joint-torque controller in a humanoid ultimately answers one
  question: *where must the CoP be, and can the legs put it there?*
* **LIPM is what makes the problem tractable in real time.** Fixing the CoM height
  linearises the dynamics into a single unstable pole, which is why walking pattern
  generators on real hardware (ASIMO, HRP-series, Atlas, Digit) are built around
  preview control or DCM planning of this linear system rather than full nonlinear
  whole-body dynamics.
* **The same abstraction is the interface to learning-based control.** Reinforcement
  learning policies for locomotion and vision-language-action policies for humanoids are
  almost always layered on top of a ZMP/DCM-like balance abstraction: the high-level
  policy picks footholds or velocities, the balance layer turns them into stable CoM
  trajectories and joint targets. Debugging a learned policy that "walks but falls" is
  usually a question of margins in exactly this module's terms.
* **Push recovery is the canonical test.** A biped that survives a shove must decide
  between ankle, hip, and stepping strategies. The capture point computed here is the
  decision variable: as long as the DCM stays inside the support polygon the ankle
  suffices; once it leaves, a footstep is mandatory. The code below quantifies both
  regimes.

## Mathematical Formulation

### Linear Inverted Pendulum Model (LIPM)

The CoM is constrained to a plane of constant height `z_com`. All of the robot's mass is
lumped at the CoM, and the ground reaction force acts through the ZMP. Linearising the
pendulum about the vertical gives the decoupled horizontal dynamics

```
x_ddot = omega^2 * (x - x_zmp),      omega = sqrt(g / z_com)
```

with `omega` the natural frequency of the pendulum (3.5018 rad/s at `z_com = 0.80 m`).
The same relation inverted gives the ZMP produced by a CoM trajectory:

```
x_zmp = x - x_ddot / omega^2
```

The system has a real pole at `+omega`, so the CoM diverges from the ZMP with time
constant `1/omega = 0.2856 s` unless the ZMP is moved. This is the entire difficulty of
biped balance: *the robot falls in a third of a second.*

### Closed-form propagation

For a ZMP held constant over an interval `T` the solution is exact:

```
x(T) = x_zmp + (x0 - x_zmp) * cosh(omega*T) + (v0 / omega) * sinh(omega*T)
v(T) = (x0 - x_zmp) * omega * sinh(omega*T) + v0 * cosh(omega*T)
```

The simulation uses this instead of a fixed-step integrator, so reported margins are
properties of the controller and not of the integration step.

### ZMP as a stability criterion

The ZMP must remain strictly inside the convex support polygon `P` (the hull of the
feet in contact). For a counter-clockwise polygon with directed edges `e_i`, the signed
margin of a point `p` is

```
margin(p) = min_i  ( e_i x (p - a_i) ) / |e_i|
```

which is positive inside, negative outside, and equals the exact distance to the nearest
edge because the polygon is convex. Stability is `margin(ZMP) > 0`; a practical robot
enforces an extra safety margin (`saturation_margin` here).

### Ankle strategy (standing balance)

The only physical input is the ZMP, so the controller acts there:

```
x_zmp = x_ref + kp * (x - x_ref) + kd * x_dot
```

Substituting into the LIPM leaves the error dynamics

```
e_ddot = omega^2 * (1 - kp) * e - omega^2 * kd * e_dot
```

which is stable for `kp > 1` and `kd > 0`, with

```
omega_n = omega * sqrt(kp - 1),      zeta = kd * omega / (2 * sqrt(kp - 1))
```

The command is projected into the support polygon, which is what makes the ankle
strategy fail gracefully rather than silently: the ZMP saturates at the foot edge and
the CoM diverges once the disturbance exceeds what the foot can deliver.

### Capture point (DCM) and footstep placement

The divergent component of motion is

```
xi = x + v / omega
```

which is the point where the CoM would come to rest if the ZMP were placed there. With
the ZMP at the foot centre `p`, `xi_dot = omega * (xi - p)`, so over one phase

```
xi(T) = p + (xi(0) - p) * exp(omega*T)
```

Requiring the terminal DCM to sit a fixed offset ahead of the *next* foot,
`xi(T) = p_next + xi_offset`, gives the exact footstep position

```
p_next = xi(T) - xi_offset * exp(-omega*T)
```

Blending that with the nominal stride position with a gain `k` gives error dynamics
`d_{k+1} = exp(omega*T) * (1 - k) * d_k`. The gait is therefore stable only for

```
k > 1 - exp(-omega*T)      (0.7536 for the parameters used here)
```

and `k = 1` cancels a perturbation's DCM error in a single step at the price of a long
step. This threshold, not a tuning knob, is where "the robot recovered" versus "the
robot fell" is decided.

### Periodic gait boundary conditions

For a symmetric gait with stride `S` and phase duration `T`, the CoM must return to the
same relative state after a step: `x(T) = x(0) + S` and `v(T) = v(0)`. Solving the LIPM
closed form for those conditions gives the steady-state state at the start of a phase
(stance foot centre at the ZMP):

```
A   = S / (2 * tanh(omega*T/2))
x0  = -A * tanh(omega*T/2)
v0  =  omega * A
```

which for `S = 0.20 m`, `T = 0.40 s` yields `x0 = -0.1000 m`, `v0 = +0.5792 m/s`.

## Code Architecture

```
zmp_balance.py
├── SupportPolygon            convex foot / double-support polygon
│   ├── rectangle()           axis-aligned foot sole
│   ├── convex_hull()         Andrew monotone chain, for double support
│   ├── area(), centroid()
│   ├── signed_margin()       signed distance to the nearest edge (stability margin)
│   ├── contains()            inside test with tolerance
│   └── clamp()               project a ZMP command inside a given safety margin
├── CoMState                  frozen (position, velocity) for one axis
├── LIPM                      the model
│   ├── omega                 natural frequency sqrt(g / z_com)
│   ├── acceleration()        x_ddot needed to place the ZMP at a point
│   ├── zmp()                 ZMP implied by a CoM state and acceleration
│   ├── capture_point()       DCM = x + v / omega
│   ├── propagate()           exact cosh/sinh propagation, constant ZMP
│   └── step_required()       capture point outside the polygon?
├── ZMPBalanceController      ankle strategy for standing
│   ├── natural_frequency()    closed-loop omega_n
│   ├── damping_ratio()        closed-loop zeta
│   ├── raw_zmp_command()      unconstrained PD law on the ZMP
│   ├── zmp_command()          same, saturated inside the polygon
│   ├── is_saturated()         command limited by foot geometry?
│   └── settle_time()          time to bring the CoM back inside tolerance
├── simulate_standing_balance()   closed-loop run, margin checked every millisecond
├── GaitParameters / StepRecord   walking parameters and per-phase results
├── dcm_footstep()            exact deadbeat footstep from the DCM
├── periodic_gait_start()     steady-state CoM state for a symmetric gait
├── simulate_walking()        multi-step run with per-phase margin checks
├── dcm_errors()              per-phase DCM error against the stance foot
├── rk4_reference()           independent RK4 integrator, used as ground truth
└── main()                    the verification report reproduced below
```

Design notes:

* No third-party dependencies, no state hidden in globals, no I/O inside the classes:
  every function is a pure transformation that a test or a robot node can call directly.
* Distances are metres, angles radians, time seconds; `x` is forward, `y` lateral.
* The lateral axis is handled by the polygon geometry (feet at `y = ±0.10 m`), while the
  sagittal dynamics are simulated explicitly. Treating the two axes as decoupled at this
  height is the standard planar-LIPM approximation used before a full 3-D preview
  controller is available.

## Usage

```bash
python3 zmp_balance.py
```

No installation, no arguments, exit code `0` when every check passes.

### Using it as a library

```python
from zmp_balance import LIPM, CoMState, SupportPolygon, ZMPBalanceController

model = LIPM(com_height=0.80)                      # omega = 3.5018 rad/s
left_foot = SupportPolygon.rectangle((0.0, -0.10), 0.12, 0.05, name="left")
controller = ZMPBalanceController(model, kp=1.5, kd=0.36, polygon=left_foot)

state = CoMState(0.0, 0.25)                        # 0.25 m/s push
print(controller.zmp_command(state))               # -> 0.09 (inside the foot)
print(left_foot.signed_margin((0.09, -0.10)))      # -> 0.03 m of stability margin

# One 10 ms control tick.
zmp = controller.zmp_command(state)
state = model.propagate(state, zmp, 0.01)
```

```python
from zmp_balance import GaitParameters, simulate_walking

gait = GaitParameters(step_time=0.40, stride=0.20)
for rec in simulate_walking(model, gait, num_steps=6, perturbation=0.03):
    print(rec.index, rec.stance_side, f"{rec.zmp_margin:.4f}", f"{rec.capture_margin:.4f}")
```

## Verified Output

Produced by `python3 zmp_balance.py` on Python 3.12.16 (the script exits with status 0
and no assertion fires):

```text
==========================================================================
ZMP / LIPM bipedal balance controller - verification report
==========================================================================

[1] Model parameters
    CoM height          : 0.80 m
    gravity             : 9.81 m/s^2
    natural frequency   : 3.5018 rad/s (time constant 0.2856 s)

[2] Closed-form LIPM propagation vs. RK4 integration (T = 0.40 s)
    analytic x(0.40)    : +0.136061881 m
    RK4      x(0.40)    : +0.136061881 m
    |error| position    : 4.718e-16 m   velocity: 7.772e-16 m/s
    ZMP round-trip      : 0.000e+00 m error
    free CoM drift @2 s : x = +39.2855 m, v = +137.5696 m/s (unstable pole, needs a step)

[3] Support polygon geometry
    single support      : SupportPolygon(left_foot, 4 vertices, area=0.0240 m^2), area = 0.0240 m^2
    double support      : SupportPolygon(double_support, 4 vertices, area=0.0720 m^2), area = 0.0720 m^2
    margin at centre    : 0.0500 m
    centroid            : (0.0500, 0.0000)
    10 mm outside toe   : -0.0100 m
    clamp (0.40, -0.10) -> (0.1600, -0.1000), margin 0.0100 m

[4] Standing balance: CoM feedback -> saturated ZMP command
    gains               : kp = 1.50, kd = 0.36
    closed-loop         : omega_n = 2.4761 rad/s, zeta = 0.8914
    case                push   peak |x|   settle   peak ZMP  min margin     sat   verdict
    mild push        0.25 m/s  0.0400 m   2.63 s  0.0900 m   0.0300 m     0 ms   recovered (ankle)
    strong push      0.60 m/s  1.0022 m    never  0.1100 m   0.0100 m   964 ms   diverged (step required)
    raw ZMP @0.60 m/s   : +0.2160 m -> clipped +0.1100 m (foot limit 0.1100 m)
    capture point @0.25 m/s: +0.0714 m -> inside foot
    capture point @0.60 m/s: +0.1713 m -> step required

[5] Walking: periodic gait + capture-point footstep placement
    step time           : 0.40 s, stride 0.20 m
    periodic CoM start  : x = -0.1000 m, v = +0.5792 m/s
    after one step      : x = +0.1000 m (expected +0.1000), v = +0.5792 m/s (expected +0.5792)
    DCM offset per phase: xi(T) - foot = 0.2654 m

     step  stance   foot x    x_end    v_end   xi_end  ZMP margin  next-foot capture
        0    left   0.0000   0.1000   0.5792   0.2654     0.0500 m         0.0500 m
        1   right   0.2000   0.3000   0.5792   0.4654     0.0500 m         0.0500 m
        2    left   0.4000   0.5000   0.5792   0.6654     0.0500 m         0.0500 m
        3   right   0.6000   0.7000   0.5792   0.8654     0.0500 m         0.0500 m
        4    left   0.8000   0.9000   0.5792   1.0654     0.0500 m         0.0500 m
        5   right   1.0000   1.1000   0.5792   1.2654     0.0500 m         0.0500 m
    minimum ZMP margin  : 0.0500 m over 6 phases
    min capture margin  : 0.0500 m inside the foot that catches it
    measured stride     : 0.2000 .. 0.2000 m (planned 0.2000 m)

[6] Push recovery by footstep adjustment (DCM feedback)
    CoM perturbation    : +30 mm at the start of step 0
    DCM gain per step   : exp(omega*T) = 4.0581 (error x4.06 without feedback)
    stability threshold : gain k > 1 - exp(-omega*T) = 0.7536

      gain       step 0    step 1    step 2    step 3    step 4  missed steps     verdict
      0.00       0.1217    0.4940    2.0049    8.1360   33.0167             5    diverges
      0.50       0.1217    0.2470    0.5012    1.0170    2.0635             5    diverges
      0.80       0.1217    0.0988    0.0802    0.0651    0.0528             0   converges
      1.00       0.1217   -0.0000   -0.0000    0.0000   -0.0000             0   converges
    (DCM error in metres at the end of each step, foot-relative;
     a missed step means the capture point landed outside the next foot)
    k = 1.00 deadbeat    : DCM error +0.1217 m -> -0.0000 m after one step, footstep adjusted +0.1217 m (step length 0.3217 m)
    k = 0.00 open loop   : DCM error +33.0167 m after 5 steps
    k = 0.50 under-damped: DCM error +2.0635 m after 5 steps
    nominal gait         : footstep correction < 1e-9 m in every steady-state step

[7] Summary
    ALL CHECKS PASSED
    - closed-form LIPM matches RK4 to < 1e-9 m
    - 0.25 m/s push is absorbed by the ankle; 0.60 m/s push is reported
      as beyond ankle capability (capture point outside the foot)
    - ZMP stayed inside the foot polygon in every standing and walking phase
    - periodic gait reproduces stride and velocity to < 1e-9
    - DCM footstep feedback: deadbeat at k = 1, unstable below k = 0.7536
==========================================================================
```

## What Is Checked

| Check | Criterion | Result |
| --- | --- | --- |
| Closed-form vs RK4 | `|Δx| , |Δv| < 1e-9` over 0.4 s | `4.7e-16 m`, `7.8e-16 m/s` |
| ZMP round-trip | `zmp(x, x_ddot(x, zmp)) == zmp` | `0.0e+00 m` |
| Polygon margin | centre of a 0.24 × 0.10 m foot | `0.0500 m` |
| Polygon margin, outside | 10 mm beyond the toe | `-0.0100 m` |
| Clamp | command saturated at a 10 mm safety margin | `0.1600 m`, margin `0.0100 m` |
| Ankle strategy | 0.25 m/s push recovered, ZMP inside the foot | settles in `2.63 s`, min margin `0.0300 m` |
| Ankle limit | 0.60 m/s push exceeds the foot (capture point `0.1713 m`) | ZMP saturated 964 ms, diverges |
| Periodic gait | stride and velocity reproduced after one phase | `< 1e-9` |
| Walking ZMP | margin in all 6 single-support phases | `0.0500 m` |
| Footstep catching | capture point inside the foot that lands next | margin `0.0500 m` |
| DCM feedback, `k = 0` | error grows by `exp(omega*T)` per step | `0.1217 → 33.0167 m` |
| DCM feedback, `k = 0.5` | below the 0.7536 threshold, still grows | `0.1217 → 2.0635 m` |
| DCM feedback, `k = 0.8` | above the threshold, converges | `0.1217 → 0.0528 m` |
| DCM feedback, `k = 1` | deadbeat | `0.1217 → 0 m` in one step |
| Nominal gait | no footstep correction required | `< 1e-9 m` |

## Limitations and Next Steps

* **Planar, decoupled axis.** The lateral axis is only represented through the foot
  geometry. A real implementation needs the 2-D LIPM (`y` axis included) or a 3-D
  preview controller, which matters most during single support when the CoM must shift
  over the stance foot.
* **Rigid feet, flat ground, no slipping.** The polygon is a rectangle at `z = 0`; the
  ZMP margin is therefore optimistic on uneven terrain where the effective support
  region shrinks and the contact can rotate.
* **No double-support ZMP transfer.** Real gaits ramp the ZMP between feet over a
  double-support interval; here the ZMP jumps at the phase boundary. `SupportPolygon`
  already builds the double-support hull, so adding a linear ZMP ramp between foot
  centres is the natural next step.
* **No joint-level mapping.** Everything is in CoM/ZMP space. Going to torque commands
  requires whole-body inverse kinematics or a whole-body QP with friction-cone
  constraints — a good topic for another day in this repository.
* **Preview control.** A finite-horizon preview controller over the next `N` ZMP
  references (Kajita 2003) produces smoother CoM trajectories than the per-phase
  analytic plan used here and is the standard next refactor.

## References

* Vukobratović, M. & Borovac, B., *Zero-moment point — thirty five years of its life*,
  International Journal of Humanoid Robotics, 2004.
* Kajita, S. et al., *Biped walking pattern generation by using preview control of
  zero-moment point*, ICRA 2003.
* Kajita, S. et al., *Introduction to Humanoid Robotics*, Springer, 2014.
* Pratt, J. et al., *Capture point: a step toward humanoid push recovery*, Humanoids 2006.
* Englsberger, J. et al., *Three-dimensional bipedal walking control based on divergent
  component of motion*, IEEE Transactions on Robotics, 2015.
