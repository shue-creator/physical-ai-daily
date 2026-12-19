# Planar 3-DOF Humanoid Leg Dynamics and Joint-Torque Control

**Date:** 2026-12-20
**Topic:** Euler–Lagrange dynamics of a planar 3-DOF humanoid leg (hip, knee, ankle) — analytic mass matrix and Christoffel Coriolis matrix, gravity, free-fall energy conservation with RK4, PD / PD+gravity / computed-torque control, ±20 % mass-and-inertia model mismatch, and torque saturation
**Language:** Python 3 (standard library only — `math`, `random`, `dataclasses`, `typing`)
**Files:** [`leg_torque_control.py`](./leg_torque_control.py)

---

## Overview

The previous three days built the outer layers of a humanoid: a ZMP/LIPM balance
controller (day 1), the kinematics of a 5-DOF arm (day 2) and an IMU attitude
estimator (day 3). This day goes one layer down, to the place where every
control decision eventually lands: **the joint torques of the leg**.

The robot is a planar 3-link leg — thigh, shank, foot — hinged at the hip to a
fixed pelvis, with three revolute joints: hip, knee and ankle. Its rigid-body
dynamics are written by hand as

```
M(q) qdd + C(q, qd) qd + g(q) = tau
```

with nothing imported but `math`. The whole Euler–Lagrange model is analytic:
the mass matrix `M(q)`, the Christoffel-symbol Coriolis matrix `C(q, qd)` and
the gravity vector `g(q)` are closed-form expressions, and their configuration
derivatives `dM/dq` are analytic too, so every identity is checked to machine
precision instead of to finite-difference accuracy. The module then uses the
model to answer a practical question: *how well do three joint-torque
controllers hold and follow a reference?*

| # | controller | torque law | closed loop on the nominal model |
|---|---|---|---|
| 1 | `PDController` | `tau = Kp e + Kd e_dot` | `M e'' + Kd e' + (Kp - dg/dq) e = ...` — a gravity sag at a held target |
| 2 | `PDGravityController` | `+ g(q)` | zero offset when holding; lags a moving reference (no inertial/Coriolis term) |
| 3 | `ComputedTorqueController` | `M(q)(qdd_d + Kd e' + Kp e) + C(q, qd) qd + g(q)` | `e'' + Kd e' + Kp e = 0` — exact, gain-set poles |
| 4 | `ComputedTorqueIntegralController` (CTC-I) | as CTC plus `Ki * integral(e) dt` | `(s + w)^3 = 0`; removes the residual offset of CTC under model mismatch |

All three shared-gain controllers use the same diagonal gains,
`Kp = 100`, `Kd = 20` (critically damped for a unit inertia: poles at
`s = -10` twice), a 1 kHz zero-order-held control loop, a 100 / 100 / 25 N·m
torque limit (hip / knee / ankle), and the same four tasks:

| task | reference | initial state | what it exposes |
|---|---|---|---|
| `hold` | constant step target `Q_LIFT`, 3.0 s | 0.186 rad offset from target | steady-state accuracy (gravity sag vs. zero offset) |
| `step` | minimum-jerk quintic move (1.2 s) + hold (1.3 s) | on the reference | smooth large motion, then holding |
| `squat` | two 2.0 s sinusoids, foot kept level | 0.058 rad offset | slow 3-joint tracking |
| `swing` | two 1.5 s sinusoids, hip sweep / knee flexion / ankle pitch | 0.087 rad offset | fast 3-joint tracking, inertial lag |

### Headline results (all measured by the program)

| what | result |
|---|---|
| `M(q)` symmetry / positive definiteness | `max \|M - M^T\| = 2.2e-16`; min eigenvalue `5.82e-3 kg m^2` over 500 poses (SPD everywhere) |
| `Mdot - 2C` skew-symmetry | `1.8e-15` over 200 random states (tolerance `1e-12`) |
| Christoffel `C qd` vs absolute-angle closed form | `3.6e-15` agreement |
| free-fall energy `K + U` (RK4, 30,000 steps, 3 s) | `\|dE\| <= 5.16e-12 J` (relative `1.35e-13`); drift falls 14.5–15.7× per halving of `dt` (4th order) |
| PD steady-state sag | **0.15052 rad (8.62 deg)** at the held target; matches the equilibrium `Kp e = g(q_d - e)` to `1.2e-7 rad` |
| PD+G at a held target | zero offset: steady `\|e\| = 1.9e-7 rad` (settles to 1 % of the initial error in 0.900 s) |
| PD+G dynamic lag | `0.1112 rad` on the fast swing (RMSE, t >= 1 s) vs `0.00050 rad` for CTC |
| CTC nominal tracking | reproduces the analytic critically damped response to `5.3e-4 rad`; late RMSE `0.00028 rad` (squat), `0.00050 rad` (swing), and `0.00029 rad` RMSE over the whole min-jerk step |
| ±20 % mass/inertia mismatch | plain CTC stays stable but carries a `0.107–0.141 rad` steady offset; **CTC-I** drives it to `1.7e-8…8.6e-8 rad` and holds swing RMSE at `0.020–0.025 rad` (vs `0.144–0.170 rad`) |
| torque limit | all 12 nominal runs: **0 saturated ticks**, peak demand 20.88 / 14.00 / 7.00 N·m = 21 % / 14 % / 28 % of `tau_max` |
| stressed limit `(5, 5, 1) N·m` | every controller clamps (79–85 % of ticks), stays finite and bounded (`max \|q\| < 2.0 rad`), and degrades from its nominal RMSE |

The program runs in about 16 s and exits `0` only if every assertion passes.

---

## Physical AI & Humanoid Relevance

* **Joint torque is where the stack bottoms out.** A ZMP controller (day 1) decides
  *where* the centre of pressure should be; a whole-body QP turns that into joint
  accelerations; inverse dynamics turns those into torques. This module is that last
  step for a single leg, written out in full so the terms are visible: inertia `M`,
  Coriolis/centrifugal `C`, gravity `g`.
* **Gravity compensation is the difference between a pose and a droop.** With a
  100 N·m/rad position gain the uncompensated hip droops `0.142 rad` (8.1 deg) at
  the step-target pose — the leg is a 32 N·m/rad gravity spring at the hip, and PD
  cannot tell the difference between "the target is 0.14 rad lower" and "gravity is
  pulling". Adding `g(q)` takes the held error from `0.1505 rad` to `1.9e-7 rad`.
* **Gravity compensation alone is not tracking.** PD+G knows nothing about `M(q)`
  or `C(q, qd)`. On the 1.5 s swing cycle (4.19 rad/s) the hip must supply tens of
  N·m of inertial torque; PD+G answers with position error instead of feed-forward
  and lags **0.111 rad** over the whole cycle, against `0.0005 rad` for computed
  torque. In a humanoid gait this is the error that makes a foot land early or
  scuff the ground.
* **The same gains give wildly different closed-loop dynamics without a model.**
  The hip carries the whole leg (`M_11 = 2.44 kg m^2` standing) while the ankle
  carries a 1.2 kg foot (`M_33 = 0.0117 kg m^2`, a factor of 209). With identical
  `Kp = 100`, `Kd = 20` the PD/PD+G ankle mode sits at `sqrt(100/0.0117) = 92 rad/s`
  and is heavily overdamped while the hip mode sits at `6.4 rad/s` with damping
  ratio 0.64 and rings. Computed torque cancels `M(q)` and puts **every** joint at
  the same chosen poles `(s + 10)^2`, which is exactly why it is used when a leg
  must track the same bandwidth at hip, knee and ankle.
* **Model mismatch is the normal condition, not the exception.** Link masses change
  with payloads, tools, cables and CAD-vs-reality error; the inertia a gearbox
  reflects to the joint is never exactly the datasheet value. Under a ±20 % mass and
  inertia mismatch, plain computed torque stays stable (the feedback still dominates)
  but its `Kp^-1 M^-1 dg` gravity residual leaves a **0.107–0.141 rad** offset —
  the prediction `|Kp^-1 M^-1 dg| = 0.1125 rad` matches the measured 0.1195 rad.
  Adding integral action (CTC-I) removes the offset (`3.3e-8 rad`) and brings the
  swing tracking error back to `0.025 rad` (8× closer than plain CTC). This is the
  standard sim-to-real lesson: exact-model cancellation is only as good as the
  model, so the controller needs a way to absorb the difference.
* **Torque limits set the achievable bandwidth.** With 100 / 100 / 25 N·m the
  designed tasks use at most 28 % of the limit and never saturate. Squeezing the
  actuators to `(5, 5, 1) N·m` makes all three controllers clamp during 79–85 % of
  the swing; they remain finite and bounded near the reference but tracking degrades
  from `0.018–0.105 rad` RMSE to `0.118–0.288 rad`. A real leg controller must put
  the torque box inside the whole-body optimisation rather than discover it by
  clipping.
* **One honest nuance.** On the fast swing task, *plain PD* scores a lower RMSE
  (`0.0345 rad`) than PD+G (`0.1112 rad`). It is not a bug: with `w^2 M = 43 N·m/rad`
  at the hip and a gravity stiffness `dg/dq = 32 N·m/rad`, the uncompensated
  gravity torque happens to *oppose* the inertial torque in phase, cancelling about
  three quarters of the dynamic lag. PD+G removes the gravity bias and exposes the
  full inertial error, which CTC then cancels. The moral is that "more model" is
  not a monotone ranking on every trajectory — each term has a clear physical role,
  and only the full inverse-dynamics feed-forward removes the error independently of
  the reference frequency.

---

## Mathematical Formulation

### Kinematics and conventions

* World frame: `x` forward (sagittal), `z` up; the hip pin is the origin. Each link
  is a uniform rod of length `Li`, mass `mi`, centre of mass at distance `ci` from its
  proximal joint and inertia `Ii = mi Li^2 / 12` about that centre:
  `L = (0.40, 0.40, 0.20) m`, `m = (7.0, 3.5, 1.2) kg`, `c = (0.20, 0.20, 0.08) m`,
  `I = (9.333e-2, 4.667e-2, 4.000e-3) kg m^2`; total 11.70 kg, hip-to-toe 1.000 m.
* `theta_i` is the **absolute** angle of link `i`, measured from the downward
  vertical (`-z`) toward `+x`. A point at distance `r` along link `i` from its
  proximal joint sits at `(x_prev + r sin theta_i, z_prev - r cos theta_i)`.
* Generalized coordinates are the **relative** joint angles
  `q = (q1, q2, q3) = (theta_1, theta_2 - theta_1, theta_3 - theta_2)` (hip, knee,
  ankle), so `theta = A q` with

  ```
      [1 0 0]
  A = [1 1 0]
      [1 1 1]
  ```

  For a human knee, negative `q2` is flexion (the shank folds backwards).
* Two named poses:

  | pose | `q` [rad] | `theta` [rad] | FK: knee / ankle / toe [m] |
  |---|---|---|---|
  | standing (slightly bent knee, foot flat) | `(0.1000, -0.2000, 1.6708)` | `(0.1000, -0.1000, 1.5708)` | `(+0.0399, -0.3980)` / `(+0.0000, -0.7960)` / `(+0.2000, -0.7960)` |
  | step target (knee raised, toe down) | `(0.7800, -1.2200, 1.7400)` | `(0.7800, -0.4400, 1.3000)` | `(+0.2813, -0.2844)` / `(+0.1109, -0.6463)` / `(+0.3036, -0.6998)` |

  The forward-kinematics checks confirm `|hip-knee| = 0.4000 m`,
  `|knee-ankle| = 0.4000 m`, `|ankle-toe| = 0.2000 m`, the standing ankle drop
  `0.7960 m`, and that the standing foot is level (`toe.z = ankle.z`).

### Euler–Lagrange dynamics in absolute angles

With absolute angles the kinetic energy of the planar chain has a closed form.
Let `r_kj` be the distance from joint `j` to the centre of mass of link `k` along
the chain: `r_kj = L_j` for `j < k`, `r_kj = c_k` for `j = k`, and 0 otherwise. Then

```
T = 1/2 sum_i sum_j Mtilde_ij(theta) theta_dot_i theta_dot_j
Mtilde_ij(theta) = a_ij cos(theta_i - theta_j) + delta_ij I_i
a_ij = sum_k m_k r_ki r_kj          (configuration independent, symmetric)
```

For a single link this reduces to `m c^2 + I`; for two links the off-diagonal is
the familiar `m2 L1 c2 cos(theta_1 - theta_2)`. The potential energy is

```
U(theta) = -g sum_j h_j cos(theta_j)
h_j = m_j c_j + L_j sum_{k > j} m_k
```

with `h = (3.28, 1.18, 0.096) kg m` the gravity first moment seen at each joint.
Gravity torques in absolute coordinates are `gtilde_j = g h_j sin(theta_j)`.

### Transforming to the relative joint coordinates

Because `T = 1/2 qd^T (A^T Mtilde(Aq) A) qd` and `U(q) = U(Aq)`,

```
M(q) = A^T Mtilde(Aq) A,     g(q) = dU/dq = A^T gtilde(Aq)
```

The module also checks the generic matrix product `A^T Mtilde(theta) A` against
`M(q)` directly (`2.2e-16`). The standing-pose mass matrix is

```
M(q_stand) = [ +2.4409  +0.8491  +0.0117 ]
             [ +0.8491  +0.3827  +0.0078 ]  kg m^2
             [ +0.0117  +0.0078  +0.0117 ]
eigenvalues 1.1434e-02, 7.7780e-02, 2.7460e+00   (condition 240.2)
```

### Configuration derivatives and the Christoffel matrix

Differentiating `Mtilde` analytically is sparse:

```
dMtilde_ij/dtheta_m = -a_ij sin(theta_i - theta_j) (delta_im - delta_jm)
dM/dtheta_m = A^T (dMtilde/dtheta_m) A
dM/dq_n     = sum_{m >= n} dM/dtheta_m      (since theta_m = sum_{n <= m} q_n)
```

The Christoffel symbols of the first kind give

```
C_ij(q, qd) = sum_k 1/2 (dM_ij/dq_k + dM_ik/dq_j - dM_jk/dq_i) qd_k
```

which satisfies the identity that makes passivity-based proofs work:

```
Mdot - 2C is skew-symmetric  <=>  (Mdot - 2C) + (Mdot - 2C)^T = 0,  qd^T (Mdot - 2C) qd = 0
```

An independent closed form exists in absolute angles. Writing the Euler–Lagrange
equations for `theta` gives `c_abs_i = sum_j a_ij sin(theta_i - theta_j) theta_dot_j^2`
and `C(q, qd) qd = A^T c_abs`; the module checks the two agree and also uses the
contracted form `(C qd)_i = sum_jk (d_k M_ij - 1/2 d_i M_jk) qd_j qd_k` inside the
RK4 stages (algebraically identical because the first two Christoffel terms are
equal after swapping `j` and `k`).

### Gravity and potential energy

`g(q)` is verified against a central difference of `U(q)` (agreement `2.8e-9 N m`
at `h = 1e-6`). At the two named poses:

```
g(standing) = ( 3.00, -0.21,  0.94) N m      U = -43.5192 J
g(target)   = (18.60, -4.02,  0.91) N m      U = -33.5886 J
```

Applying `tau = g(q)` is a static equilibrium (`max |qdd| = 0.0e+00` over 20 poses);
applying `tau = 0` is not — the standing leg accelerates at
`(-7.12, 18.10, -85.65) rad/s^2` (the ankle's 0.0117 kg m^2 inertia makes it the
fastest to fold). Inverse and forward dynamics are exact inverses (`6.3e-14 rad/s^2`
round trip over 30 random states).

### Free-fall energy

With `tau = 0` and no friction the only work is conservative, so `E = K + U` is
constant. The module releases the leg from `q = (0.55, -1.00, 1.50)` (a bent pose
with `E0 = -38.310412 J`) and integrates RK4 for 3 s at `dt = 1e-4 s` (30,000
steps). The leg gains up to 6.05 J of kinetic energy and a peak joint speed of
37 rad/s (the passive foot spins around the ankle without joint limits), and the
energy stays put to `5.16e-12 J` (relative `1.35e-13`). Halving `dt` at a fixed
2 s horizon shrinks the drift by 14.5–15.7× per halving, confirming RK4's `O(dt^4)`
scaling, while explicit Euler at `dt = 1e-3` drifts `0.75 J` — `1.6e7` times more.

### Controllers

Let `e = q_d - q`, `e_dot = qd_d - qd`, and let `M, C, g` denote the **nominal**
model unless marked otherwise. All three shared-gain controllers use the same
diagonal `Kp = diag(100,100,100)` and `Kd = diag(20,20,20)`.

```
PD        tau = Kp e + Kd e_dot
PD+G      tau = Kp e + Kd e_dot + g(q)
CTC       tau = M(q) (qdd_d + Kd e_dot + Kp e) + C(q, qd) qd + g(q)
CTC-I     tau = M(q) (qdd_d + Kd e_dot + Kp e + Ki xi) + C(q, qd) qd + g(q),
          xi_dot = e,  Ki = 1000, Kp = 300, Kd = 30   (triple pole at -10)
```

Substituting CTC into `M qdd + C qd + g = tau` with the *true* model equal to the
nominal one gives `M (qdd - qdd_d) = M (Kd e_dot + Kp e)` and therefore

```
e'' + Kd e' + Kp e = 0   =>   e(t) = [e0 + (e_dot0 + w e0) t] exp(-w t),  w = 10 rad/s.
```

The module integrates the nonlinear plant (the cancellation is exact at every
instant, not linearised) and compares against this closed form. For PD the held
target satisfies `Kp e = g(q_d - e)`; for PD+G and CTC at rest (`qd = qdd = 0`)
the same substitution gives `Kp e = 0`, i.e. zero steady-state error. CTC-I's
integrator has a `+/-1 rad s` clamp as an anti-windup safety net and is reset at
the start of every simulation.

The **sim-to-real** test scales each link's mass and inertia together —
`LegParams.scaled((1.2,1.2,1.2))`, `(0.8,0.8,0.8)` and `(1.2,0.8,1.2)` — while
lengths and COMs stay nominal, and gives the plant to the controller as a
black-box simulation of a mis-identified robot. Under a constant gravity mismatch
`dg` the plain CTC law settles where `M(q) Kp e = dg`, i.e.
`e = Kp^-1 M^-1 dg` — the formula the report compares against.

### Reference trajectories

All references are written analytically as `(q_d, qd_d, qdd_d)`:

* **Squat** — `q_d(t) = Q_STAND + (0.30, -0.62, 0.32) s(t)` with
  `s(t) = (1 - cos(2 pi t / 2.0)) / 2`, two cycles (4.0 s). The hip folds forward,
  the knee flexes, and the ankle compensates so that `theta_3 = pi/2` throughout:
  the foot stays level.
* **Swing** — `q_d(t) = (0.10, -0.50, 1.6708) + (0.45, -0.30, 0.25) sin(2 pi t / 1.5)`,
  two cycles (3.0 s): hip sweep, knee flexion in phase, ankle pitch.
* **Minimum-jerk step** — quintic `s(u) = 10u^3 - 15u^4 + 6u^5` from
  `Q_STAND` to `Q_LIFT` over 1.2 s (`u = t / 1.2`), then `s = 1` (hold) for 1.3 s;
  peak velocity `1.875 dq/T`, peak acceleration `5.77 dq/T^2`.
* **Hold** — `q_d = Q_LIFT` constant for 3.0 s.

Each task starts from a prescribed offset (`q(0) = q_d(0) + offset`,
`qd(0) = qd_d(0) + vel_offset`) so the transient is exercised; the step task
starts exactly on the reference. The control period is 1 ms with zero-order hold
and one RK4 step of the plant per tick, so the 1 ms sampling error is included in
every number.

---

## How It Works

`leg_torque_control.py` is a single 1,627-line module with no external dependencies:

| block | what it contains |
|---|---|
| vector/matrix helpers | `v_add`, `v_dot`, `m_mul`, `m_transpose`, `symmetric_eigenvalues` (cyclic Jacobi), `solve_spd` (3×3 Cholesky) |
| `LegParams` / `nominal_leg_params()` | lengths, masses, COMs, inertias, gravity; `scaled(factors)` builds the mismatch plants |
| `LegModel` | `forward_kinematics`, `mass_matrix`, `dm_dq`, `christoffel_matrix`, `coriolis_vector`, `coriolis_vector_abs`, `gravity`, `potential_energy`, `kinetic_energy`, `total_energy`, `inverse_dynamics`, `forward_dynamics`, `rk4_step`, `euler_step` |
| poses and references | `Q_STAND`, `Q_LIFT`, `squat_reference`, `swing_reference`, `minjerk_reference`, `hold_reference`, `Task`, `make_tasks()` |
| controllers | `Gains`, `PDController`, `PDGravityController`, `ComputedTorqueController`, `ComputedTorqueIntegralController` |
| simulation | `SimTrace`, `SimMetrics`, `simulate` (control loop + clamping), `compute_metrics` (RMSE, late RMSE, peak error, steady error, torque peaks, saturation count) |
| report | `main()` — 13 sections, every quoted number printed from the run |

`main()` is deterministic (fixed RNG seed `20261220` for the sampled poses and
states) and raises `AssertionError` on any failed check; the process exits `0`
only when all of them pass. The hot path inside `forward_dynamics` uses the
contracted Christoffel form and a closed-form mass matrix so that the whole
report (four tasks × three controllers, 8 mismatch rows, convergence and
saturation tests, and the free-fall study) runs in about 16 s in pure Python.

---

## Usage

```python
from leg_torque_control import (
    LegModel, nominal_leg_params, make_tasks, default_gains,
    PDController, PDGravityController, ComputedTorqueController,
    ComputedTorqueIntegralController, Gains, simulate, compute_metrics,
    free_fall_run, Q_STAND, Q_LIFT,
)

params = nominal_leg_params()
plant = LegModel(params)                      # the "real" robot
nominal = LegModel(params)                    # the controller's model
tau_max = (100.0, 100.0, 25.0)                # N m (hip, knee, ankle)
tasks = make_tasks()

gains = default_gains()                       # Kp = 100, Kd = 20
ctc = ComputedTorqueController(gains, nominal)
trace = simulate(tasks["step"], ctc, plant, tau_max, dt=1e-3)
m = compute_metrics(trace, tau_max)
print(m.rmse, m.steady_err, m.tau_peak)       # 0.00029 rad, 1.2e-07 rad, (18.61, 4.03, 1.00) N m

# A mis-identified leg: +20 % mass and inertia, same controller.
heavy = LegModel(params.scaled((1.2, 1.2, 1.2)))
trace = simulate(tasks["swing"], ctc, heavy, tau_max)
print(compute_metrics(trace, tau_max).rmse)   # 0.16970 rad (plain CTC leaves an offset)

# Integral action removes the offset of the mismatched plant.
w = 10.0
ctc_i = ComputedTorqueIntegralController(
    Gains(kp=(3 * w * w,) * 3, kd=(3 * w,) * 3), nominal,
    ki=(w ** 3,) * 3, xi_limit=1.0, dt=1e-3)
trace = simulate(tasks["swing"], ctc_i, heavy, tau_max)
print(compute_metrics(trace, tau_max).rmse)   # 0.02513 rad

# Free-fall energy conservation (tau = 0).
r = free_fall_run(plant, (0.55, -1.0, 1.5), (0.0, 0.0, 0.0), dt=1e-4, duration=3.0)
print(r["drift"])                             # 5.16e-12 J
```

To change the robot, edit `nominal_leg_params()` (or pass any `LegParams` to
`LegModel`); to add a task, write a function returning `(q_d, qd_d, qdd_d)` and
wrap it in a `Task`. Every controller has the same `torque(q, qd, ref)` signature,
so `simulate` is agnostic to the control law.

---

## Verified Output

```text
==============================================================================
Planar 3-DOF humanoid leg dynamics and joint-torque control
Euler-Lagrange model, PD / PD+G / computed-torque control, model mismatch
==============================================================================

[1] Planar 3-DOF leg model and verification poses
-------------------------------------------------
    links              : thigh L1 = 0.400 m, m1 = 7.00 kg, c1 = 0.200 m, I1 = 9.333e-02 kg m^2
                         shank L2 = 0.400 m, m2 = 3.50 kg, c2 = 0.200 m, I2 = 4.667e-02 kg m^2
                         foot  L3 = 0.200 m, m3 = 1.20 kg, c3 = 0.080 m, I3 = 4.000e-03 kg m^2
    total mass         : 11.70 kg; hip-to-toe length 1.000 m; gravity 9.80665 m/s^2
    coordinates        : q = (hip, knee, ankle) relative angles [rad]; theta = A q absolute
    standing pose      : q = (  0.1000, -0.2000,  1.6708) rad   theta = (  0.1000, -0.1000,  1.5708) rad
    step-target pose   : q = (  0.7800, -1.2200,  1.7400) rad   theta = (  0.7800, -0.4400,  1.3000) rad
    FK standing        : knee (+0.0399, -0.3980) m  ankle (+0.0000, -0.7960) m  toe (+0.2000, -0.7960) m
    FK step target     : knee (+0.2813, -0.2844) m  ankle (+0.1109, -0.6463) m  toe (+0.3036, -0.6998) m
    FK checks          : |hip-knee| = 0.4000 m, |knee-ankle| = 0.4000 m, |ankle-toe| = 0.2000 m, standing ankle drop 0.7960 m, foot level
    gravity torque     : g(standing) = (   3.00,  -0.21,   0.94) N m   g(step target) = (  18.60,  -4.02,   0.91) N m
    potential energy   : U(standing) = -43.5192 J,  U(step target) = -33.5886 J
    static equilibrium : max |qdd| with tau = g(q) over 20 poses = 0.0e+00 rad/s^2
    torque off at rest : qdd(standing, tau = 0) = (  -7.12,  18.10, -85.65) rad/s^2 (the leg collapses under its own weight)
    inverse / forward  : max |qdd_back - qdd| over 30 random states = 6.3e-14 rad/s^2

[2] Mass matrix M(q): symmetry, positive definiteness, dM/dq
------------------------------------------------------------
    M(standing)        :
                        [  +2.4409,  +0.8491,  +0.0117]
                        [  +0.8491,  +0.3827,  +0.0078]
                        [  +0.0117,  +0.0078,  +0.0117]
                         eigenvalues 1.1434e-02, 7.7780e-02, 2.7460e+00 kg m^2 (condition 240.2)
    poses audited      : 500 (2 named + 498 random joint configurations)
    symmetry           : max |M - M^T| = 2.2e-16
    eigenvalues        : min 5.8190e-03 kg m^2, max 2.9888e+00 kg m^2 over all poses
    conditioning       : median 224.1, worst 509.6
    positive definite  : True (every pose)
    dM/dq              : analytic vs central difference (h = 1e-6), max error 2.8e-10
    M = A^T Mtilde A   : max |A^T Mtilde(theta) A - M(q)| = 2.2e-16

[3] Christoffel Coriolis matrix: skew-symmetry and gravity
----------------------------------------------------------
    states audited     : 200 random (q, qd) pairs, C built from Christoffel symbols
    skew-symmetry      : max |(Mdot - 2C) + (Mdot - 2C)^T| = 1.8e-15  (tolerance 1e-12)
    quadratic form     : max |qd^T (Mdot - 2C) qd| = 1.5e-14
    Coriolis product   : max |C(q,qd) qd - closed form A^T c_abs| = 3.6e-15
    contracted C qd    : max |C(q,qd) qd - direct contraction| = 3.6e-15
    gravity vs dU/dq   : max error (central difference, h = 1e-6) = 2.8e-09 N m
    sample state       : q = (  0.40, -0.80,  1.90), qd = (  1.10, -2.00,  0.70) rad/s
                         C(q,qd) qd = ( -0.067, -0.340,  0.071) N m, g(q) = (   8.96,  -3.57,   0.94) N m

[4] Torque-free free fall: energy conservation (RK4)
----------------------------------------------------
    initial state      : q = (  0.55, -1.00,  1.50) rad, qd = 0, tau = 0, no friction/damping
    integration        : RK4, dt = 1.0e-04 s, duration 3.0 s (30,000 steps)
    initial energy     : E0 = K + U = -38.310412 J (K = 0, U = -38.310412 J)
    energy drift       : max |E(t) - E0| = 5.16e-12 J (relative 1.35e-13)
    motion             : kinetic energy 0 -> 6.05 J, peak |qd| = 37.0 rad/s (the leg is really moving)
    RK4 convergence    : energy drift over 2.0 s at four step sizes
                         dt = 0.002 s -> max |dE| = 6.928e-07 J  (   -  )
                         dt = 0.001 s -> max |dE| = 4.766e-08 J  (x14.54)
                         dt = 0.0005 s -> max |dE| = 3.101e-09 J  (x15.37)
                         dt = 0.00025 s -> max |dE| = 1.976e-10 J  (x15.69)
    explicit Euler     : dt = 1e-3 s, 2.0 s -> max |dE| = 7.499e-01 J (RK4: 4.766e-08 J, 1.6e+07x worse)

[5] Controllers, gains, torque limit and tasks
----------------------------------------------
    shared gains       : Kp = (  100,  100,  100) N m/rad, Kd = (   20,   20,   20) N m s/rad
                         -> nominal CTC poles: s^2 + 20 s + 100 = (s + 10)^2 (critically damped, w = 10 rad/s)
    torque limit       : tau_max = (100, 100, 25) N m (hip, knee, ankle)
    control period     : dt = 1.0e-03 s, zero-order hold, one RK4 plant step per tick
    PD                 : tau = Kp e + Kd e_dot
    PD+G               : tau = Kp e + Kd e_dot + g(q)
    CTC                : tau = M(q) (qdd_d + Kd e_dot + Kp e) + C(q,qd) qd + g(q)
    CTC-I (robust)     : CTC + Ki * integral(e dt), Ki = 1000; triple pole (s + 10)^3
                         Kp = 300, Kd = 30  (integral clamped to +/-1 rad s)
    task squat         : Sinusoidal squat (2 x 2.0 s, foot level); duration 4.0 s, initial error ( 0.030,-0.040, 0.030) rad
    task swing         : Sinusoidal swing (2 x 1.5 s, hip/knee/ankle); duration 3.0 s, initial error ( 0.050,-0.060, 0.040) rad
    task step          : Minimum-jerk step to target (1.2 s) + hold (1.3 s); duration 2.5 s, initial error ( 0.000, 0.000, 0.000) rad
    task hold          : Constant setpoint (step target, 3.0 s); duration 3.0 s, initial error ( 0.100,-0.140, 0.070) rad

[6] Task: constant setpoint (step target) - steady-state error
--------------------------------------------------------------
    target             : Q_LIFT = ( 0.7800,-1.2200, 1.7400) rad; start from a 0.186 rad offset, hold 3.0 s
    controller  RMSE(all)  RMSE(t>=1s)    max|e|   steady|e|      peak |tau| (N m)      sat ticks
    PD          0.14567     0.150397   0.18574   1.505e-01  ( 20.85, 14.00,  7.00)       0
    PD+G        0.03528     0.000226   0.18574   1.935e-07  ( 20.24,  9.57,  6.09)       0
    CTC         0.03792     0.000016   0.18574   2.161e-11  ( 20.88,  4.42,  0.97)       0
    PD sag (measured)  : e = ( 0.1417,-0.0499, 0.0088) rad, |e| = 0.15052 rad (8.62 deg)
    PD equilibrium     : fixed point Kp e = g(q_d - e): e = ( 0.1417,-0.0499, 0.0088) rad, |e| = 0.15052 rad
    first-order estimate: Kp^-1 g(q_d) = ( 0.1860,-0.0402, 0.0091) rad, |e| = 0.19051 rad (ignores that the sag moves the leg)
    -> measured PD sag matches the fixed point to 1.2e-07 rad; PD+G and CTC hold with zero steady-state error
    settle to 1 % of the initial error (0.00186 rad): PD+G 0.900 s, CTC 0.665 s (PD never settles: it holds the sag)

[7] Task: sinusoidal squat (2 x 2.0 s, 3 joints, foot level)
------------------------------------------------------------
    controller  RMSE(all)  RMSE(t>=1s)    max|e|   steady|e|      peak |tau| (N m)      sat ticks
    PD          0.05144     0.053428   0.06853   4.508e-02  (  5.96,  4.00,  4.22)       0
    PD+G        0.01143     0.007594   0.05831   3.967e-03  (  7.82,  3.70,  3.45)       0
    CTC         0.01030     0.000275   0.05831   3.464e-04  (  7.67,  3.70,  0.97)       0
    -> CTC tracks the moving reference: late RMSE 0.000275 rad vs PD+G 0.007594 rad, PD 0.053428 rad

[8] Task: sinusoidal swing (2 x 1.5 s, hip / knee / ankle)
----------------------------------------------------------
    controller  RMSE(all)  RMSE(t>=1s)    max|e|   steady|e|      peak |tau| (N m)      sat ticks
    PD          0.03739     0.034513   0.08775   1.964e-02  (  5.00,  6.00,  4.51)       0
    PD+G        0.10504     0.111165   0.15751   1.124e-01  (  5.54,  6.56,  3.92)       0
    CTC         0.01791     0.000500   0.08775   4.388e-04  (  6.75,  6.29,  1.05)       0
    -> CTC late RMSE 0.000500 rad; PD+G lags dynamically (0.1112 rad) because it has no inertial feed-forward
    note: on this fast swing the uncompensated gravity torque of plain PD happens to
          oppose the inertial torque (w^2 M = 43 vs dg/dq = 32 N m/rad at the hip), so
          PD's 0.0345 rad RMSE is an accidental cancellation; PD+G removes the gravity
          bias and exposes the full inertial lag (0.1112 rad), which CTC cancels

[9] Task: minimum-jerk step to target (1.2 s) + hold (1.3 s)
------------------------------------------------------------
    controller  RMSE(all)  RMSE(t>=1s)    max|e|   steady|e|      peak |tau| (N m)      sat ticks
    PD          0.12086     0.145606   0.15182   1.504e-01  ( 15.14,  5.03,  1.72)       0
    PD+G        0.01416     0.012119   0.02795   1.450e-04  ( 19.42,  4.17,  1.01)       0
    CTC         0.00029     0.000126   0.00059   1.226e-07  ( 18.61,  4.03,  1.00)       0
    -> hold window (last 0.5 s): PD sag 0.15041 rad, PD+G 1.45e-04 rad, CTC 1.23e-07 rad

[10] CTC closed-loop error: exponential (critically damped) convergence
-----------------------------------------------------------------------
    initial error      : e(0) = (  0.12, -0.18,  0.12) rad, e_dot(0) = (  0.50, -0.70,  0.40) rad/s
    closed loop        : e(t) = [e0 + (e_dot0 + w e0) t] exp(-w t), w = 10 rad/s (exact for a matched model)
      t [s]    |e| measured    |e| analytic    deviation [rad]
       0.0       0.247386       0.247386       1.11e-16
       0.1       0.216213       0.216831       4.50e-04
       0.2       0.125347       0.126058       4.90e-04
       0.3       0.062957       0.063404       2.97e-04
       0.4       0.029388       0.029590       1.81e-04
       0.5       0.013127       0.013190       9.60e-05
       0.6       0.005695       0.005700       4.62e-05
       0.7       0.002420       0.002409       2.11e-05
       0.8       0.001013       0.001001       1.61e-05
       0.9       0.000419       0.000410       1.03e-05
       1.0       0.000172       0.000167       5.94e-06
       1.1       0.000070       0.000067       3.21e-06
       1.2       0.000028       0.000027       1.66e-06
    analytic agreement : max |e_measured - e_analytic| = 5.30e-04 rad
    decay              : |e| falls below 1 % of |e0| at 0.698 s, below 0.1 % at 0.960 s; final |e| = 2.84e-05 rad

[11] Sim-to-real model mismatch: +/-20 % mass and inertia
---------------------------------------------------------
    law    plant               hold steady   step RMSE   swing RMSE   squat RMSE   max util  sat
    CTC    nominal               2.161e-11     0.00029      0.01791      0.01030      0.21    0
    CTC    +20% mass/inertia     1.195e-01     0.13329      0.16970      0.16325      0.25    0
    CTC    -20% mass/inertia     1.071e-01     0.11955      0.15841      0.14832      0.17    0
    CTC    mixed +20/-20/+20     1.413e-01     0.13809      0.14377      0.15441      0.22    0
    CTC-I  nominal               1.851e-10     0.00008      0.01389      0.00801      0.24    0
    CTC-I  +20% mass/inertia     3.256e-08     0.01869      0.02513      0.01877      0.30    0
    CTC-I  -20% mass/inertia     1.708e-08     0.01783      0.02279      0.01645      0.21    0
    CTC-I  mixed +20/-20/+20     8.642e-08     0.01453      0.01987      0.01468      0.26    0
    CTC +20% mass/inertia   predicted |Kp^-1 M^-1 dg| = 0.1125 rad, measured steady |e| = 0.1195 rad
    CTC -20% mass/inertia   predicted |Kp^-1 M^-1 dg| = 0.1125 rad, measured steady |e| = 0.1071 rad
    CTC mixed +20/-20/+20   predicted |Kp^-1 M^-1 dg| = 0.1519 rad, measured steady |e| = 0.1413 rad

[12] Torque saturation: nominal limit and stressed limit
--------------------------------------------------------
    nominal limit      : tau_max = (100, 100, 25) N m
    all 12 runs (4 tasks x 3 controllers): 0 saturated ticks
    peak |tau|         : hip 20.88 N m (21 %), knee 14.00 N m (14 %), ankle 7.00 N m (28 %)
    stressed limit     : tau_max = (5, 5, 1) N m on the swing task (nominal peak demand is 6.8 / 6.6 / 4.5 N m)
    controller  saturated   RMSE(all)    max|e|   peak |tau| (N m)   max|q| [rad]  finite
    PD            84.7 %    0.11761   0.22220  ( 5.00, 5.00, 1.00)       1.915    True
    PD+G          82.2 %    0.28835   0.67887  ( 5.00, 5.00, 1.00)       1.911    True
    CTC           78.9 %    0.14718   0.29065  ( 5.00, 5.00, 1.00)       1.988    True

[13] Summary
------------
    ALL CHECKS PASSED
    - Euler-Lagrange leg model: max |M - M^T| = 2.2e-16, M(q) positive
      definite over 500 poses (min eigenvalue 5.82e-03 kg m^2); analytic
      dM/dq matches central differences to 2.8e-10
    - Christoffel C(q,qd): Mdot - 2C skew-symmetric to 1.8e-15 (< 1e-12);
      C qd agrees with the absolute-angle closed form to 3.6e-15
    - free fall (tau = 0, RK4, dt = 1e-4, 3 s): |K + U - E0| <= 5.2e-12 J;
      drift falls 16x per halving of dt (measured 15.7x)
    - PD: steady-state sag 0.1505 rad (8.6 deg),
      matching the fixed point Kp e = g(q_d - e) to 1.2e-07 rad
    - PD+G: zero steady offset (|e| 1.9e-07 rad), but
      dynamic lag 0.1112 rad on the swing vs 0.00050 rad for CTC
    - CTC: reproduces the analytic (1 + w t) e^-wt closed loop to 5.3e-04 rad;
      late RMSE 0.00028 rad (squat), 0.00050 rad (swing);
      RMSE 2.87e-04 rad over the whole min-jerk step
    - model mismatch +/-20%: plain CTC stays stable but leaves 0.120 rad
      offset; CTC-I drives it to 3.3e-08 rad and holds
      swing RMSE at 0.0251 rad (vs 0.1697 rad)
    - torque: all 12 nominal runs within tau_max (peak 28 % of limit, 0 saturated ticks);
      with the limit squeezed to (5, 5, 1) N m every controller clamps, stays finite
      and bounded, and degrades gracefully
==============================================================================
```

## What Is Checked

* **Kinematics and equilibrium** — link lengths recovered from FK to `1e-15 m`,
  standing foot level, ankle drop `0.7960 m`; `tau = g(q)` is a static equilibrium
  (`0.0e+00 rad/s^2` over 20 poses) while `tau = 0` collapses the leg
  (`-85.65 rad/s^2` at the ankle); inverse and forward dynamics round-trip to
  `6.3e-14 rad/s^2`.
* **Mass matrix** — `max |M - M^T| = 2.2e-16`; symmetric positive definite at all
  500 audited poses, with eigenvalues between `5.82e-3` and `2.99 kg m^2` and
  condition numbers with median 224.1 and worst 509.6 (the 209× inertia ratio of
  hip and ankle makes `M` naturally ill-conditioned — which is exactly why
  `M(q)`-cancelling CTC matters). Analytic `dM/dq` matches central differences to
  `2.8e-10`; the generic product `A^T Mtilde A` reproduces `M(q)` to `2.2e-16`.
* **Christoffel Coriolis matrix** — over 200 random `(q, qd)` states,
  `(Mdot - 2C) + (Mdot - 2C)^T` has maximum entry `1.8e-15` (the tolerance is
  `1e-12`) and `qd^T (Mdot - 2C) qd = 1.5e-14`; the Christoffel product `C qd`
  agrees with the absolute-angle closed form to `3.6e-15` and with its own direct
  contraction to `3.6e-15`. Gravity matches `dU/dq` to `2.8e-9 N m`.
* **Free-fall energy conservation** — RK4 with `tau = 0`, `dt = 1e-4 s`, 3 s
  (30,000 steps): `max |E(t) - E0| = 5.16e-12 J` on `E0 = -38.31 J` (relative
  `1.35e-13`) while the kinetic energy swings from 0 to 6.05 J. The `dt` study at
  2 s gives drift ratios 14.54, 15.37 and 15.69 per halving (4th order); Euler at
  `dt = 1e-3` drifts `0.75 J`, `1.6e7` times the RK4 drift at the same step.
* **PD gravity sag** — the held-target error is `0.15052 rad` (8.62 deg,
  `e = (0.1417, -0.0499, 0.0088)`), matching the equilibrium `Kp e = g(q_d - e)`
  solved by fixed-point iteration to `1.2e-7 rad`. The naive first-order estimate
  `Kp^-1 g(q_d) = 0.19051 rad` over-predicts by 27 % because the sag itself moves
  the leg to a pose with less gravity torque.
* **PD+G zero offset and dynamic lag** — held target: steady `|e| = 1.9e-7 rad`
  (to 1 % of the initial error in 0.900 s, against 0.665 s for CTC). Moving
  references: on the squat it trails CTC by 27.6× in late RMSE (`0.007594` vs
  `0.000275 rad`), and on the fast swing by 222× (`0.1112` vs `0.00050 rad`) —
  the inertial torque it has no term for is the error it carries.
* **CTC exact linearisation** — starting from `|e0| = 0.247 rad` and
  `|e_dot0| = 0.94 rad/s`, the nonlinear closed loop reproduces
  `[e0 + (e_dot0 + w e0) t] exp(-w t)` to `5.30e-4 rad` (the residual is the 1 kHz
  zero-order hold), crosses 1 % of `|e0|` at 0.698 s and 0.1 % at 0.960 s, and
  ends at `2.84e-5 rad`. Nominal tracking: late RMSE `0.000275 rad` (squat),
  `0.000500 rad` (swing), and `0.00029 rad` over the whole min-jerk step
  (late `0.000126 rad`).
* **Model mismatch (±20 % masses and inertias)** — plain CTC remains finite,
  unsaturated and stable for the heavy, light and mixed plants, but leaves steady
  offsets `0.1195 / 0.1071 / 0.1413 rad`, matching the prediction
  `|Kp^-1 M^-1 dg| = 0.1125 / 0.1125 / 0.1519 rad` within `0.02 rad`. CTC-I
  removes the offset (`3.3e-8 / 1.7e-8 / 8.6e-8 rad`) and holds the tracking RMSE
  at `0.0251 / 0.0228 / 0.0199 rad` on the swing and `0.0187 / 0.0178 / 0.0145 rad`
  on the min-jerk step — 6.8×, 7.0× and 7.2× closer than plain CTC — with zero
  saturated ticks and peak utilisation at most 30 % of `tau_max`.
* **Torque saturation** — the 12 nominal runs (4 tasks × 3 shared-gain
  controllers) have 0 saturated ticks and a peak demand of 20.88 / 14.00 /
  7.00 N·m (21 % / 14 % / 28 % of the 100 / 100 / 25 N·m limit). With the limit
  squeezed to `(5, 5, 1) N·m` on the swing, all three clamp for 79–85 % of ticks,
  the delivered torque never exceeds the limit, the state stays finite and within
  `|q| < 2.0 rad` of the reference, and RMSE degrades from
  `0.037 / 0.105 / 0.018 rad` to `0.118 / 0.288 / 0.147 rad` (PD / PD+G / CTC).
* **Honest head-to-head** — on the fast swing, plain PD (`0.0345 rad` late RMSE)
  out-scores PD+G (`0.1112 rad`) because its uncompensated gravity torque opposes
  the inertial torque in phase (`w^2 M = 43` vs `dg/dq = 32 N m/rad` at the hip).
  PD+G is the "more model" controller and still loses here — a reminder that on a
  single trajectory an accidental cancellation can look like accuracy. CTC cancels
  both terms and tracks to `0.0005 rad` on the same reference.

---

## Limitations and Next Steps

* **Fixed pelvis, no ground.** The hip is pinned; there is no floating base, no
  contact force, no friction cone, no foot–ground impact. This is the stance-leg
  joint-space abstraction — enough to study torque control, not a walking
  controller. The next step is floating-base whole-body dynamics with contact
  constraints, or an operational-space formulation, driven by a gait pattern and
  the day 1 ZMP/capture-point layer.
* **Rigid, idealised hardware.** Links are uniform rods, the foot is one link
  without a toe joint, there are no joint limits, joint friction, motor/gear
  inertia, torque-rate limits or communication delays, and the torque is applied
  exactly as commanded (zero-order hold at 1 kHz). In free fall the unconstrained
  passive foot spins at up to 37 rad/s around the ankle — physically it would hit
  a joint stop or be damped by gear friction.
* **The mismatch model is only mass/inertia scaling (±20 %).** It does not cover
  COM and link-length errors, payload geometry, joint friction, actuator dynamics
  or time delays. The integral term in CTC-I is the simplest remedy and it costs
  a higher nominal gain (`Kp = 300` vs 100); alternatives worth implementing are a
  disturbance observer, adaptive computed-torque control, a sliding-mode term, or
  online inertial identification from the same simulation harness.
* **The tasks are synthetic joint-space trajectories.** Sinusoids, a quintic
  minimum-jerk step and a step setpoint are chosen to expose each controller's
  weakness; a real leg controller also has to respect contact-consistent foot
  placement, centre-of-mass / ZMP constraints and the other leg.
* **Saturation was stressed on the three shared-gain controllers.** The clamped
  integrator in CTC-I is an anti-windup safety net that was not exercised at the
  `(5, 5, 1) N·m` limit; a full treatment would put the torque limits inside the
  trajectory/whole-body optimisation instead of relying on clipping.
* **Numerical scope.** Fixed-step RK4 at 1 ms handles the stiff ankle mode
  (`w ~ 92 rad/s` under PD/PD+G gains, `w = 10 rad/s` under CTC) comfortably here,
  but a higher-gain ankle controller on real hardware would need a faster loop or
  implicit integration.

---

## References

* Luh, J. Y. S., Walker, M. W. & Paul, R. P. C., "On-line computational scheme for
  mechanical manipulators", *ASME J. Dynamic Systems, Measurement, and Control*,
  102(2), 1980 — the computed-torque method.
* Takegaki, M. & Arimoto, S., "A new feedback method for dynamic control of
  manipulators", *ASME J. Dynamic Systems, Measurement, and Control*, 103(2), 1981
  — PD plus gravity compensation.
* Spong, M. W., Hutchinson, S. & Vidyasagar, M., *Robot Modeling and Control*,
  2nd ed., Wiley, 2006 — Euler–Lagrange dynamics, Christoffel symbols,
  computed-torque control (Ch. 6, 8).
* Siciliano, B., Sciavicco, L., Villani, L. & Oriolo, G., *Robotics: Modelling,
  Planning and Control*, Springer, 2009 — Ch. 7–8 (dynamics and joint control).
* Murray, R. M., Li, Z. & Sastry, S. S., *A Mathematical Introduction to Robotic
  Manipulation*, CRC Press, 1994 — skew-symmetry of `Mdot - 2C` and passivity.
* Kelly, R., Santibáñez, V. & Loría, A., *Control of Robot Manipulators in Joint
  Space*, Springer, 2005 — joint-space PD+G and computed-torque control.
* Slotine, J.-J. E. & Li, W., *Applied Nonlinear Control*, Prentice Hall, 1991 —
  robustness of computed-torque control to model uncertainty.
* Kajita, S. et al., *Introduction to Humanoid Robotics*, Springer, 2014 —
  joint-torque control of legged robots.
* Hairer, E., Lubich, C. & Wanner, G., *Geometric Numerical Integration*, 2nd ed.,
  Springer, 2006 — energy behaviour of RK4 and symplectic integrators.
