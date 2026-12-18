# IMU Attitude Estimation: Complementary Filter and 1D/2D Error-State Kalman Filters

**Date:** 2026-12-19
**Topic:** Trunk roll/pitch estimation from a 6-axis IMU — complementary filter with adaptive gain, per-axis two-state error-state Kalman filter, and a coupled 4-state ESKF on SO(3) with Mahalanobis gating
**Language:** Python 3 (standard library only — `math`, `random`, `dataclasses`, `typing`)
**Files:** [`imu_fusion.py`](./imu_fusion.py)

---

## Overview

Every humanoid that walks carries an IMU in its trunk and has to answer one question on
every control tick: *which way is up?* The answer is what lets the whole-body controller
keep the centre of mass over the support polygon, what stops the arms from fighting the
balance controller, and what tells a fall detector that the robot is past the point of no
return.

The two sensors needed for it are complementary by nature and useless alone:

* the **gyroscope** measures angular rate with excellent short-term resolution, but an
  uncalibrated MEMS part carries a constant bias of order 1 deg/s. Integrate that and the
  estimate drifts linearly — this module measures 93 deg of drift in 60 s;
* the **accelerometer** measures the gravity direction, which is an absolute reference —
  but only when the specific force it feels is gravity. A walking humanoid accelerates at
  1–8 m/s² and lands every foot with an impact, so the instantaneous tilt reading is wrong
  by up to 14 deg exactly when the robot is moving.

This module builds the estimator that fuses the two, and does it four ways so the design
trade-offs are measured rather than asserted:

| # | estimator | idea |
|---|---|---|
| 1 | `GyroOnly` | strapdown integration of the raw gyroscope — the drifting baseline |
| 2 | `AccelOnly` | the raw accelerometer tilt — the noisy, biased-while-moving baseline |
| 3 | `ComplementaryFilter` | high-pass gyro + low-pass accelerometer, with an adaptive gain that closes the accelerometer path during impacts |
| 4 | `ESKF1D` | two independent two-state error-state Kalman filters, state `[angle, gyro_bias]` per axis |
| 5 | `ESKF2D` | one coupled four-state error-state Kalman filter on SO(3), world-frame tilt error plus both gyroscope biases, full 3-vector specific-force innovation, Mahalanobis gating |

Everything is synthetic but nothing is hand-waved: the truth trajectory is an analytic
humanoid standing → walking → push recovery → walking → slow-lean sequence, its exact
derivative is taken with dual numbers, and the gyroscope and accelerometer are generated
from a datasheet-style error model (noise density, bias random walk, switch-on bias,
heel-strike impacts). The whole program is deterministic and self-verifying — it raises
`AssertionError` if any identity, accuracy bound, gate or stability check fails.

## Physical AI & Humanoid Relevance

* **Attitude is the state every balance controller is built on.** Day 1 of this series
  regulated the ZMP of an inverted pendulum in the *world* frame; that frame only exists
  once something estimates where the ground is. On a real humanoid the estimator is this
  filter, and its bias is what makes the robot lean a fraction of a degree more than it
  thinks it does.
* **Walking is the hard case, and it is an accelerometer problem.** In quiet standing the
  accelerometer is a 0.2 deg sensor. At 1.8 steps/s it is a 4.4 deg sensor and 82 % of its
  samples fail a ±0.35 m/s² gravity-norm test, because the trunk really is accelerating.
  Any estimator that trusts it during gait is worse than the gyroscope it was meant to
  correct. This is why the fused filters spend most of the walking phase running on the
  gyroscope and the learned bias, not on the accelerometer.
* **Bias is the state people forget.** A complementary filter cannot learn it; the module
  demonstrates the structural limit — a first-order blend with time constant `tau` settles
  at exactly `b·tau` (measured 0.614 deg against a predicted 0.602 deg). Adding one state
  per axis takes the residual error from 1.09 deg to 0.19 deg without touching the sensors.
* **Outlier rejection is not optional on a legged robot.** A bumper hit or a bad bus read
  produces single-sample accelerometer spikes of 35–58 m/s² on top of gravity (3.5–5.9×).
  Ungated, these move the estimate 2.4 deg in one sample; with a norm gate and a
  chi-square innovation gate they move it 0.26 deg. The same gates are what let the filter
  survive a *sustained* 2.5 m/s² linear acceleration that looks like a 14.3 deg tilt —
  a condition that quietly pulls 14.5 deg of error out of any bias-free blend.
* **Consistency matters as much as accuracy.** The 2-DOF filter reports a mean normalized
  innovation squared of 2.20 for a 2-DOF measurement: its covariance tells the same story
  as the data. That is what lets the estimate be used as a state with a trustworthy
  uncertainty in a whole-body MPC or a Kalman-based state estimator rather than just a
  number that happens to look right.
* **This is the layer below VLA policies.** A vision-language-action model commands a torso
  orientation; the IMU filter is what turns that into a real one, and what the policy sees
  as feedback. Getting roll/pitch right to 0.2 deg is the difference between a policy that
  transfers from simulation and one that fights a drift it cannot see.

## Mathematical Formulation

### Frames and attitude parametrisation

The world frame is `x` forward (sagittal), `y` left (lateral), `z` up. The body attitude is
the rotation `R` (body → world), parametrised by the ZYX Euler triple
`(roll, pitch, yaw)` as `R = R_z(yaw) R_y(pitch) R_x(roll)`, and carried internally as a
unit quaternion `q` (scalar first) with `R = R(q)`.

Because `y` points left, a positive pitch is a forward lean and a positive roll lifts the
left side. The three parametrisations are checked against each other in the report
(`|R(q) - R_z R_y R_x| = 1.1e-16`, Euler round trip `0.0e+00`).

### Sensor model

* **Gyroscope** (body rate, rad/s):

  ```
  w_m = w_true + b + n_g,        n_g ~ N(0, sigma_g^2 / dt)
  b_dot = n_b,                    n_b ~ N(0, sigma_b^2)
  ```

  with noise density `sigma_g = 2.5e-4 rad/s/√Hz`, bias random walk `sigma_b = 1e-4
  rad/s/√s`, and a switch-on bias `b0 = (0.021, -0.017, 0.004) rad/s` (1.20, -0.97, 0.23
  deg/s) — the order of magnitude an uncalibrated BMI088-class part shows.

* **Accelerometer** (specific force, body frame, m/s²):

  ```
  a_m = R^T (a_world + g e_z) + n_a,   n_a ~ N(0, sigma_a^2 / dt)
  ```

  with `sigma_a = 1.7e-3 m/s²/√Hz`. At rest this is `g` times the body-frame up vector
  `u = R^T e_z = (-sin p, sin r cos p, cos r cos p)`, which inverts exactly to

  ```
  roll_acc  = atan2(a_y, a_z)
  pitch_acc = atan2(-a_x, hypot(a_y, a_z))
  ```

  (verified to `3.6e-15 deg` over 25 attitude pairs). During gait the same equation is
  wrong by the linear-acceleration term, which is the whole problem.

### Truth trajectory and its exact derivative

The trunk motion is written **once**, over dual numbers, as ordinary arithmetic:

```
walking (4.5-18 s, 26-44 s):   0.075 sin(2 pi f_step t) + 0.018 sin(4 pi f_step t)  pitch sway
                               0.058 sin(pi f_step t) + 0.020 sin(2 pi f_step t)    roll sway
                               + 7.5 Hz damped transient at every heel strike
push recovery (18.4 s):        0.46 rad damped oscillation, f = 0.9 Hz, decay 1.15 s
slow lean (49-55 s):           0.10 rad forward lean, raised-cosine window
always:                        sub-degree breathing sway
```

Evaluating `trunk_euler(Dual(t, 1))` returns the angle *and* its exact time derivative
(`eps^2 = 0`), so the body rate that drives the gyroscope follows from the ZYX Euler-rate
mapping

```
p = roll_dot - sin(pitch) yaw_dot
q = cos(roll) pitch_dot + sin(roll) cos(pitch) yaw_dot
r = -sin(roll) pitch_dot + cos(roll) cos(pitch) yaw_dot
```

with no hand-derived derivative and no finite differences. It is audited independently
against a central difference of the quaternion (`1.7e-9 rad/s` agreement) and against the
strapdown identity `R(t)^T R(t+h) = Exp(omega h)` (`6.6e-12` at `h = 1e-6 s`).

The accelerometer additionally sees the trunk's linear acceleration (0.9 m/s² fore-aft at
step frequency, 1.4 m/s² vertical, and an 8.5 m/s² heel-strike pulse with a 4 ms time
constant on every footfall), rotated into the body frame.

### Complementary filter

The classic first-order blend,

```
angle <- angle + w dt + kappa (angle_acc - angle),     kappa = 1 - exp(-dt / tau)
```

is a high-pass on the gyroscope and a low-pass on the accelerometer. Its steady-state
response to a gyro bias `b` is an angle error of exactly `b·tau` — the structural price of
having no bias state — and for `tau = 0.5 s` the report measures 0.614 deg against the
predicted 0.602 deg on roll.

The adaptive version multiplies the gain by a weight,

```
weight  = clip( w_norm * w_innov , min_weight, 1 )
w_norm  = exp(-0.5 ((||a|| - g) / 1.5)^2)              gravity-norm gate (impacts)
w_innov = 1                       if |d_angle| <= 3 deg
          (3 deg / |d_angle|)     otherwise            soft Huber gate (outliers)
```

with `tau = 0.2 s` while the accelerometer is clean. All 125 down-weighted samples in the
60 s scenario fall within ±60 ms of a heel strike, and the residual bias offset falls to
0.24 deg — but the same filter still takes 14.5 deg of error from a sustained 2.5 m/s²
linear acceleration, because a floor weight cannot distinguish "bias I have not learned"
from "the robot is accelerating".

### Per-axis error-state Kalman filter (`ESKF1D`)

One two-state filter per axis, error state `dx = [d_angle, d_bias]` with
`true = nominal + error`:

```
d_angle_dot = -d_bias - n_g
d_bias_dot  =  n_b
F = [[1, -dt], [0, 1]],   Q = diag(sigma_g^2 dt, sigma_b^2 dt)
H = [1, 0],               z = angle_acc = angle_true + v
```

The body rates are converted with the exact ZYX coupling using the *estimated* roll and
pitch (so the two axes are kinematically consistent), while their covariances stay
independent 2×2 blocks. The update is in Joseph form, uses `R = sigma_a^2 / (dt g²)`
(the accelerometer's gravity-direction noise converted to an angle), and is gated by the
acceleration norm and a 99.9 % chi-square test on the scalar innovation.

### Coupled error-state Kalman filter on SO(3) (`ESKF2D`)

Nominal state: `R ∈ SO(3)` and the two gyroscope biases `b = (b_x, b_y)`. Error state:

```
dx = [e_x, e_y, db_x, db_y],      R_true = Exp(e_w) R,     e_w = (e_x, e_y, 0)
```

A rotation about world `z` (heading) is unobservable from gravity and does not feed back
into the tilt error, so the two horizontal components close exactly to first order:

```
e_dot  = -R_xy db - R n_g        (R_xy = R[0:2, 0:2])
db_dot = n_b
A = [[0, -R_xy], [0, 0]],  A^2 = 0  =>  Phi = I + A dt is exact for this linearisation
```

**Heading gauge.** Heading is not observable from gravity, so it is not part of the state:
the nominal yaw is set to zero by construction, and after every propagation and correction
the ZYX yaw is rotated out (`R ← R_z(-yaw) R`, which preserves roll and pitch exactly,
because that is the ZYX decomposition). Measured, this turns out not to matter for
*accuracy* — the tilt error is invariant to heading, and the report's `gauge_yaw=False`
check scores 0.210 deg against 0.213 deg. It matters for what the filter *returns*: without
it the 0.004 rad/s gyro `z` bias, which this filter never estimates, accumulates into
heading, 14.9 deg already after 60 s (measured in the report) and past 130 deg after
fifteen minutes — so `euler_from_mat3(R)` would report an arbitrary yaw and the nominal
rotation would wander towards gimbal lock. The gauge costs two `atan2` calls per sample and
keeps `R` a usable attitude.

**Measurement.** The full 3-vector specific-force residual against the predicted gravity
in the body frame,

```
g_b = R^T (g e_z) = g · row_3(R)
y   = a_m - g_b
H   = [ R^T [g e_z]_x [:, :2] , 0 ]        (4 x 3, rank 2)
```

`H`'s non-zero columns are body axes `R^T e_y` and `-R^T e_x`, both perpendicular to the
predicted up direction. A residual *along* `R^T e_z` — a change of specific-force
magnitude, such as vertical gait acceleration — therefore produces exactly zero state
correction, which is the physically right behaviour and the reason the gate is applied to
the 2-D tilt-plane component of the innovation rather than blindly to all three axes:

```
NIS = y_b^T (E^T S E)^-1 y_b,   E = [R[0], R[1]] (body-frame world axes),  chi^2(2 dof), 99.9 % = 13.82
```

The predict step propagates the 4×4 covariance in 2×2 blocks with a closed-form
`Phi P Phi^T` (no matrix library), the update is Joseph form, and `R` is re-orthonormalised
by Gram-Schmidt every 200 accepted updates (28 passes in 60 s; final `|R^T R - I| =
1.8e-15`).

## How It Works

One sample of either Kalman filter is the standard predict/correct pair with two extra
guards:

1. **Predict** — nominal attitude `R ← R Exp((w - b) dt)` with the trapezoidal body rate,
   nominal bias held, and the covariance propagated (`Phi P Phi^T + Q`, or the 2×2 blocks).
2. **Gate** — reject the measurement if `| ||a|| - g | > 0.35 m/s²`; for the coupled
   filter also form the innovation covariance `S = H P H^T + R_m` and reject if the
   tilt-plane NIS exceeds the chi-square threshold. A rejected sample costs one comparison
   and leaves the covariance to grow, which is the honest behaviour: no information, no
   correction.
3. **Correct** — compute the gain, inject the error-state estimate into the nominal state
   (`R ← Exp(dx) R`, bias `+= db`), re-project the heading gauge, and update the covariance
   in Joseph form so it stays symmetric positive definite.
4. **Check** — the report asserts positive definiteness, boundedness and orthonormality at
   the end of a 15-minute run.

The runner (`run_estimator`) is estimator-agnostic: anything with `reset(accel)` and
`step(gyro_prev, gyro, accel, dt)` is scored the same way, which is what makes the
head-to-head table fair — every number in it comes from the same stream and the same
scoring code.

### Code Architecture

| Component | Responsibility |
|---|---|
| `v_*`, `mat_*`, `rot_x/y/z`, `skew`, `mat3_from_rotvec` | 3-vector and 3×3 algebra on plain tuples |
| `quat_*`, `euler_from_*` | unit-quaternion algebra and the ZYX Euler conversions |
| `inv3`, `symmetric_eigenvalues` | 3×3 inverse and Jacobi eigenvalues (covariance audit) |
| `Dual`, `dsin`, `dcos`, `dexp` | forward-mode AD so the truth trajectory yields exact body rates |
| `Timeline`, `trunk_euler`, `trunk_linear_accel`, `truth_state` | the analytic humanoid scenario |
| `IMUNoiseParams`, `generate_stream`, `IMUStream` | datasheet-style sensor synthesis, with optional injected glitches |
| `accel_tilt`, `up_vector`, `tilt_error` | the gravity observation and the attitude-invariant error metric |
| `GyroOnly`, `AccelOnly` | the two baselines |
| `ComplementaryFilter` | fixed or adaptive high-/low-pass blend with impact gating |
| `_Axis1D`, `ESKF1DSettings`, `ESKF1D` | per-axis two-state error-state filter |
| `ESKF2DSettings`, `ESKF2D` | coupled four-state ESKF on SO(3) with Mahalanobis gating |
| `EstimateTrace`, `run_estimator`, `ErrorStats`, `compute_stats` | estimator-agnostic scoring |
| `_long_run`, `main` | the fourteen-section verification report |

## Usage

```bash
python3 imu_fusion.py     # prints the report below; exit 0 only if every check passes
```

As a library:

```python
from imu_fusion import (ESKF2D, ComplementaryFilter, generate_stream, run_estimator,
                        compute_stats)

stream = generate_stream(seed=1)                    # 60 s at 200 Hz, truth included
trace = run_estimator(stream, ESKF2D())             # roll/pitch and bias per sample
print(compute_stats(stream, trace).rmse_tilt_deg)   # 0.174 deg

# A cheaper filter for an MCU: fixed blend, no bias state.
cheap = run_estimator(stream, ComplementaryFilter(0.5, adaptive=False))
print(compute_stats(stream, cheap).rmse_tilt_deg)   # 1.086 deg

# Drive an estimator sample by sample, as a control loop would.
est = ESKF2D()
roll, pitch = est.reset(first_accel)
for gyro_prev, gyro, accel in imu_samples:
    roll, pitch = est.step(gyro_prev, gyro, accel, dt)   # bias is est.bias
```

To replay a recording, keep the same `step` signature and feed the stream's own `dt`;
the settings dataclasses accept every noise and gate parameter, so a different IMU is a
change of numbers, not of code.

## Verified Output

```text
==============================================================================
IMU attitude estimation - complementary filter and 1D/2D error-state Kalman filters
==============================================================================

[1] Scenario and sensor model
-----------------------------
    scenario           : 60 s humanoid trunk, sampled at 200 Hz (12000 samples)
    phases             : standing 0-4.5 s, walking 4.5-18.0 s, push recovery 18.0-26.0 s,
                         walking 26.0-44.0 s, slow lean 49-55 s, standing to 60 s
    step frequency     : 1.80 steps/s, 56 heel strikes with 7.5 Hz transients
    push               : 18.4 s, damped excursion of amplitude 0.46 rad (26.4 deg) with a 1.15 s decay
    gyro noise density : 2.50e-04 rad/s/rtHz -> 0.203 deg/s per sample
    accel noise density: 1.70e-03 m/s^2/rtHz -> 0.0240 m/s^2 per sample
    gyro switch-on bias: ( 0.0210,-0.0170, 0.0040) rad/s = (  1.203, -0.974,  0.229) deg/s
    bias random walk   : 1.0e-04 rad/s/rt(s) (5.7e-03 deg/s/rt(s))
    gravity            : 9.80665 m/s^2

[2] Model identities (quaternions, dual numbers, strapdown)
-----------------------------------------------------------
    body rate check     : quaternion central difference vs analytic omega, max error 1.7e-09 rad/s
    at t = 13.7 s       : omega = (-0.0118, -0.6218, -0.1814) rad/s
    dual-number d/dt    : roll_dot = -0.0017, pitch_dot = -0.6180, yaw_dot = -0.1944 rad/s
    -> body rate        : omega = (-0.0118, -0.6218, -0.1814) rad/s via the ZYX Euler-rate mapping
    quaternion vs matrix: max |R(q) - R_z R_y R_x| = 1.1e-16
    Euler round trip    : max angle error = 0.0e+00 rad
    accel tilt inverse  : max error over 25 (roll, pitch) pairs = 3.6e-15 deg
    strapdown identity  : max |R(t)^T R(t+h) - Exp(omega h)| = 6.6e-12 (h = 1e-06 s)

[3] Synthetic stream: ranges and impact content
-----------------------------------------------
    true roll          : -5.67 .. +8.76 deg
    true pitch         : -12.75 .. +20.48 deg
    true yaw           : -1.21 .. +2.00 deg
    peak body rate     : 2.243 rad/s about y (129 deg/s) during the push
    accel norm         : 8.37 .. 18.68 m/s^2 (gravity 9.81)
    |norm - g| walking : median 0.99 m/s^2, 99th pct 6.18 m/s^2
    |norm - g| standing: median 0.016 m/s^2, max 0.080 m/s^2
    accel tilt error   : up to 14.0 deg in pitch while walking (linear acceleration, not noise)

[4] Baseline: raw gyroscope integration (no bias correction)
------------------------------------------------------------
    bias magnitude     : 0.0273 rad/s = 1.56 deg/s
    drift after 10 s   :    15.19 deg
    drift after 30 s   :    46.51 deg
    drift after 60 s   :    93.18 deg
    tilt RMSE          :    53.61 deg
    predicted b*t      :    15.65 deg at 10 s,    93.90 deg at 60 s

[5] Baseline: accelerometer-only tilt
-------------------------------------
    tilt RMSE (all)    :    3.324 deg
    tilt RMSE standing :    0.199 deg
    tilt RMSE walking  :    4.404 deg
    tilt RMSE push     :    2.529 deg
    max error          :   14.162 deg

[6] Complementary filter: fixed gain vs adaptive gain
-----------------------------------------------------
    fixed (tau = 0.5 s)      tilt RMSE  1.086 deg   max  3.97 deg   standing  0.77 deg
    adaptive (tau = 0.2 s)   tilt RMSE  1.087 deg   max  3.34 deg   standing  0.31 deg
    gating parameters        norm_scale 1.5 m/s^2, innovation soft gate 3.0 deg, floor weight 0.10
    samples down-weighted    125 of 11999 (1.0 %)
    ... of which at a heel strike (-60 ms to +60 ms): 125 of 125 (100 %)
    fixed-blend bias offset  roll +0.614 deg (b*tau = +0.602), pitch -0.490 deg (b*tau = -0.487)
    adaptive offset          roll +0.244 deg, pitch -0.192 deg
    -> a fixed blend cannot do better than b*tau; only a bias state can.

[7] Error-state Kalman filter, one two-state filter per axis
------------------------------------------------------------
    state per axis     : [angle, gyro bias], 2x2 covariance, H = [1, 0]
    process noise      : Q = diag((2.5e-04)^2 dt, (1.0e-04)^2 dt)
    measurement noise  : R = (accel density)^2 / (dt g^2) = 6.0e-06 rad^2
    gates              : |norm - g| < 0.35 m/s^2, NIS < 10.83 (chi^2, 1 dof, 99.9 %)
    tilt RMSE          :  0.186 deg   max  0.45 deg   final 0.028 deg
    bias estimate x    : +0.02164 rad/s (true +0.02173, error 9.3e-05)
    bias estimate y    : -0.01738 rad/s (true -0.01750, error 1.2e-04)
    updates            : 11565 accepted, 10328 norm-gated, 2105 NIS-gated, mean NIS 1.18
    bias error at 10 s : x 8.5e-04, y 2.7e-04 rad/s
    bias error at 30 s : x 4.7e-04, y 4.0e-04 rad/s
    bias error at 60 s : x 9.3e-05, y 1.2e-04 rad/s

[8] Coupled two-axis ESKF on SO(3) (4 states, full specific force)
------------------------------------------------------------------
    nominal state      : R in SO(3) kept in the yaw-zero gauge, bias (bx, by)
    error state        : [e_x, e_y, db_x, db_y], world-frame tilt error
    innovation         : 3-vector specific-force residual, H = [R^T [g]_x[:, :2], 0]
    gates              : |norm - g| < 0.35 m/s^2, tilt-plane NIS < 13.82 (chi^2, 2 dof, 99.9 %)
    tilt RMSE          :  0.174 deg   max  0.49 deg   final 0.028 deg
    bias estimate      : (+0.02164, -0.01738) rad/s, true (+0.02173, -0.01750)
    updates            : 5613 accepted, 5164 norm-gated, 1222 NIS-gated, mean NIS 2.20 (expect 2)
    covariance trace   : 1.70e-07
    covariance eigen   : 2.2e-08, 2.2e-08, 6.3e-08, 6.3e-08 (all > 0)
    R orthonormality   : max |R^T R - I| = 1.8e-15 (28 Gram-Schmidt passes)
    roll / pitch RMSE  : 0.067 deg / 0.161 deg
    heading gauge      : RMSE 0.213 deg with, 0.210 deg without (tilt is heading-invariant)
                         but without it the nominal yaw reaches 14.9 deg in 60 s from the unestimated gyro z bias

[9] Head to head: tilt RMSE by phase (degrees)
----------------------------------------------
    estimator                      all  standing  walking    push    lean     max   final
    gyroscope only              53.615     67.36    43.03   34.16   80.63   93.18   93.18
    accelerometer only           3.324      0.20     4.40    2.53    0.20   14.16    0.34
    complementary fixed          1.086      0.77     1.24    1.12    0.80    3.97    0.77
    complementary adaptive       1.087      0.31     1.41    0.90    0.32    3.34    0.28
    ESKF 1D (per axis)           0.186      0.03     0.25    0.06    0.03    0.45    0.03
    ESKF 2D (coupled)            0.174      0.02     0.24    0.05    0.03    0.49    0.03

[10] Impact / glitch rejection (single-sample accelerometer outliers)
---------------------------------------------------------------------
    scenario           : 20 s standing, 12 one-sample spikes adding 35-58 m/s^2 (3.5x-5.9x gravity)
    estimator                      RMSE     max   final  norm-gated  NIS-gated
    complementary fixed           0.852   1.927   0.677           0          0
    complementary adaptive        0.311   0.575   0.293           0          0
    ESKF 1D                       0.025   0.261   0.042          24          4
    ESKF 2D                       0.025   0.262   0.042          12          3
    ESKF 2D, gates off            0.857   2.415   0.429           0          0

[11] Sustained linear acceleration: 2.5 m/s^2 forward for 3 s
-------------------------------------------------------------
    the accelerometer now reads a tilt of 14.3 deg that does not exist
    estimator                   max error  error at 8 s error at 12 s
    complementary fixed             14.75         14.61          0.77
    complementary adaptive          14.54         14.42          0.31
    ESKF 1D                          0.25          0.03          0.01
    ESKF 2D                          0.25          0.03          0.01
    ESKF 2D, gates off              15.86         15.62          0.75

[12] Monte Carlo: 8 independent noise realisations (60 s each)
--------------------------------------------------------------
    estimator                   mean RMSE     std     min     max
    complementary fixed             1.087   0.010   1.074   1.102
    complementary adaptive          1.089   0.006   1.080   1.098
    ESKF 1D                         0.183   0.045   0.110   0.250
    ESKF 2D                         0.227   0.051   0.174   0.304

[13] Numerical stability over a 15-minute run (108,000 samples)
---------------------------------------------------------------
    scenario           : the 60 s loop repeated 15 times, gyro bias random walk continues
    ESKF 2D covariance : trace 1.7e-07 after 1 min -> 1.7e-07 after 15 min
    covariance eigen   : 2.2e-08 .. 6.3e-08 (positive definite: True)
    R orthonormality   : 8.9e-16 (worst mid-run 2.2e-14)
    last-2-minute error: ESKF 1D max 0.661 deg, ESKF 2D max 0.854 deg (the loop repeats every 60 s,
                         so this samples 15 cycles rather than 15 new minutes)
    bias after 15 min  : ESKF 2D (+0.02272, -0.01845) vs true (+0.02268, -0.01834)
    finite everywhere  : True

[14] Summary
------------
    ALL CHECKS PASSED
    - the analytic trajectory, its exact dual-number derivative and the
      synthesised gyroscope agree to 7e-12 (strapdown identity)
    - raw gyroscope integration drifts 93 deg in 60 s, i.e.
      exactly the 1.6 deg/s switch-on bias times time
    - the accelerometer alone is good to 0.20 deg standing and 4.4 deg walking
    - a fixed complementary blend (tau = 0.5 s) reaches 1.09 deg but keeps a b*tau offset of +0.61/-0.49 deg
    - adaptive gating cuts that offset to +0.24/-0.19 deg and
      reduces spike pickup 3.3x
    - ESKF 1D: 0.19 deg RMSE, bias learned to 9.3e-05 rad/s
    - ESKF 2D: 0.17 deg RMSE, NIS 2.20 (2 DOF consistent), R orthonormal to 2e-15
    - gating rejects 12 spikes (max error 0.26 deg vs 2.42 ungated) and a sustained 2.5 m/s^2
      acceleration (0.25 deg vs 14.5 deg for the adaptive blend)
    - 15 simulated minutes (108,000 samples): the covariance stays positive
      definite and constant, R orthonormal to 9e-16, the error stays
      below 0.85 deg and the bias within 1e-04 rad/s
      of a bias that is itself random-walking
==============================================================================
```

## What Is Checked

* **Model identities** — the dual-number derivative against a quaternion central
  difference (`1.7e-9 rad/s`); `R(q)` against `R_z R_y R_x` (`1.1e-16`); the Euler round
  trip; the exact inverse of the accelerometer tilt observation (`3.6e-15 deg`); and the
  strapdown identity over 20 seconds of the trajectory (`6.6e-12`).
* **The baselines behave as advertised** — raw integration drifts 93.2 deg in 60 s against
  a predicted `|b|·t` of 93.9 deg; the accelerometer is 22× worse while walking (4.4 deg)
  than while standing (0.20 deg).
* **The complementary filter's structural limit** — the measured steady-state offset
  0.614 deg equals `b·tau = 0.602 deg` on roll (−0.490 vs −0.487 on pitch), and every one
  of the 125 down-weighted samples coincides with a heel strike.
* **Kalman bias convergence** — both filters learn a bias that is itself random-walking to
  `9.3e-5` and `1.2e-4 rad/s` (0.005–0.007 deg/s), from an initial guess of zero, with no
  cheat: the process and measurement noise densities used by the filter are exactly the
  ones used to generate the data.
* **Filter consistency** — mean NIS 1.18 for a 1-DOF measurement and 2.20 for a 2-DOF one;
  covariance eigenvalues stay in `2.2e-8 … 6.3e-8` and positive definite for 15 minutes.
* **Outlier rejection** — 12 single-sample spikes adding 35–58 m/s² are cut from 2.42 deg
  of peak error to 0.26 deg; a sustained 2.5 m/s² linear acceleration (a fake 14.3 deg tilt
  for 3 s) is cut from 15.9 deg to 0.25 deg, and the estimate is back to 0.03 deg by the
  time the acceleration ends.
* **Monte Carlo** — 8 independent noise realisations per estimator; the Kalman filters
  stay below 0.31 deg in every run, the complementary filters between 1.07 and 1.10 deg
  with a standard deviation of 0.01 deg.
* **Long-run stability** — 108,000 samples (15 simulated minutes): no NaN, covariance
  constant, `R` orthonormal to `8.9e-16`, bias tracking a random-walking truth.
* **The heading gauge, measured rather than assumed** — the same filter with
  `gauge_yaw=False` scores 0.210 deg against 0.213 deg, i.e. the gauge is not what makes
  the tilt estimate accurate (tilt is heading-invariant). Without it the nominal yaw reaches
  14.9 deg in 60 s from the unestimated gyro `z` bias, which is why it is kept.
* **Honest head-to-head** — on the reported seed the coupled 2-D ESKF is the best estimator
  (0.174 deg against 0.186 deg for the per-axis pair), but over 8 seeds the ordering
  reverses (0.227 against 0.183 deg): the coupled filter is 0.06 deg *worse* while walking
  (0.311 vs 0.248 deg) and 0.014 deg *better* on the push transient (0.058 vs 0.072 deg).
  The per-axis pair is the more accurate of the two here; the coupled filter is the one to
  reach for when a consistent 2-DOF innovation covariance and a guaranteed orthonormal
  attitude matter more than two hundredths of a degree.

## Limitations and Next Steps

* **Roll/pitch only.** Heading is not estimated — it is not observable from gravity, and
  the coupled filter projects it out (the yaw-zero gauge). A real state estimator adds a
  magnetometer with hard/soft-iron calibration, or fuses leg kinematics. The gauge is also
  why the coupled filter is a tilt filter with a 4-state covariance rather than a full
  attitude filter — which is exactly what a humanoid trunk controller needs and no more.
* **Accelerometer bias is ignored.** The filters estimate gyroscope bias only. A constant
  accelerometer bias appears as a tilt offset of `b_a / g` (0.1 m/s² is 0.6 deg) and is
  not separable from attitude without a second reference; real systems calibrate it once.
* **The motion model is kinematic.** No leg-odometry velocity, no contact schedule, no
  zero-velocity updates. A production humanoid estimator switches its process noise on
  contact phase (quiet when a foot is planted), which is the single biggest available
  accuracy gain and is exactly what day 1's support-polygon logic could provide.
* **The gates are hand-set constants.** The norm gate (`0.35 m/s²`) and the NIS
  thresholds are chi-square values, but the norm gate is a modelled quantity that a real
  gait would tune from data (or replace with an adaptive/robust update such as a Huber or
  variational filter). The adaptive complementary filter also hard-codes its floor weight,
  which is why it cannot reject a sustained linear acceleration.
* **Real IMUs are worse than this model.** Scale-factor error, axis misalignment,
  temperature drift, g-sensitivity and vibration rectification are all absent here; on a
  legged robot, vibration is what actually breaks attitude filters. The next entry in this
  series could add a gyroscope scale-factor state and a vibration model, or move to a
  full 6-DOF (attitude + velocity) inertial navigation filter with contact-aided updates.

## References

* Mahony, R., Hamel, T. & Pflimlin, J.-M., "Nonlinear Complementary Filters on the Special
  Orthogonal Group", *IEEE Trans. Automatic Control*, 53(5), 2008.
* Sola, J., "Quaternion kinematics for the error-state Kalman filter", arXiv:1711.02508,
  2017 — the error-state formulation and injection used here.
* Groves, P. D., *Principles of GNSS, Inertial, and Multisensor Integrated Navigation
  Systems*, 2nd ed., Artech House, 2013 — Ch. 5 (inertial sensor error models) and Ch. 14
  (attitude estimation).
* Roumeliotis, S. I., Sukkarieh, S. & Nebot, E. M., "Circumferential uncertainty
  representation for error-state Kalman filtering", *Proc. IEEE ICRA*, 1998.
* Bar-Shalom, Y., Li, X.-R. & Kirubarajan, T., *Estimation with Applications to Tracking
  and Navigation*, Wiley, 2001 — innovation gating and NIS consistency tests.
* Sabatini, A. M., "Quaternion-based extended Kalman filter for determining orientation by
  inertial and magnetic sensing", *IEEE Trans. Biomedical Engineering*, 53(7), 2006.
* Kajita, S. et al., *Introduction to Humanoid Robotics*, Springer, 2014 — trunk attitude
  estimation and its use in whole-body balance control.
