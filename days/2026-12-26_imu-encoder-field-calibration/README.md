# IMU and Joint Encoder Field Calibration, Bias / Scale / Non-Orthogonality Fitting and Commissioning Health Check

**Date:** 2026-12-26
**Topic:** Six-position accelerometer static calibration (bias, scale and cross-axis non-orthogonality by least squares), gyroscope static bias and temperature-drift modelling (linear / quadratic fit, thermal hysteresis, out-of-sample check, overlapping Allan deviation), joint encoder field calibration (home index offset, first- and second-harmonic eccentricity, backlash hysteresis loop) with glitch / stuck / noise-burst / missed-count anomaly detection, and an automated commissioning PASS / WARN / FAIL gate over six scenarios.
**Language:** Python 3 (standard library only - `math`, `dataclasses`, `typing`)
**Files:** [`sensor_calibration.py`](./sensor_calibration.py)

---

## Overview

Days 1-9 built the motion stack, the actuator protection layer, the bus
diagnostics layer, the ROS 2-style middleware and the contact layer. This
day builds the **sensor commissioning** layer: what a field service engineer
(FSE) or field application engineer (FAE) has to do before any of those
layers can be trusted - turn the raw numbers coming out of a humanoid's IMU
and joint encoders into calibrated, acceptance-tested channels, and prove
numerically that the calibration actually removed the error it was meant to
remove.

* **Accelerometer six-position static calibration.** The sensor is modelled
  as `m = M a + b`, where `a` is the true specific force in the body frame,
  `b` the three-axis bias and `M` a 3x3 matrix whose row `i` is the scale
  factor of channel `i` times the unit direction of that sensing axis (the
  off-diagonal part of `M` is the cross-axis non-orthogonality). Six static
  poses - each sensor axis pointing up (+g) and down (-g) - give eighteen
  numbers for twelve unknowns. The linear least-squares solution is shown to
  equal the textbook closed-form six-position arithmetic
  `b_j = mean(m_j)` and `M_j,i = (m_j(+e_i) - m_j(-e_i)) / (2 g)` to 2e-16,
  the design matrix rank and condition number are checked (5.662 for the
  ideal design), the scale factors, inter-axis angles and bias are recovered
  against the truth, and the calibration residual `| ||a_cal|| - g |` is
  measured before and after (`0.2232 -> 0.0202 m/s^2`, 11.08 x).
* **Gyroscope static bias and temperature drift.** A rest record over a
  thermal sweep (15 -> 60 -> 15 degC at 0.9 degC/s, 50 Hz, 5750 samples,
  `T_ref = 25 degC`) is modelled per axis as
  `w_i(T) = b0_i + k1_i (T - T_ref) + k2_i (T - T_ref)^2 + h_i s_T(t) + noise`,
  where `s_T` is the sign of the temperature ramp (thermal hysteresis). The
  quadratic least-squares fit is compared with a linear fit and with the
  single-point room-temperature bias a technician would measure by hand;
  drift RMSE, the max-min drift span of 1 s block means, an out-of-sample
  check (fit on the heating ramp, score on the cooling ramp) and an
  overlapping Allan deviation (angle random walk) are measured before and
  after compensation.
* **Joint encoder field calibration.** One forward and one backward sweep
  (-175 -> +175 -> -175 deg at 20 deg/s, 500 Hz, 17 500 samples, 14-bit
  encoder, LSB 0.02197 deg) is modelled as
  `phi = theta + a0 + a1 cos(theta) + b1 sin(theta) + a2 cos(2 theta) + b2 sin(2 theta) + h sgn(d theta/dt)`:
  a home index offset `a0`, a first-harmonic term (magnet / code-disk
  eccentricity, amplitude `A1`, equivalent eccentricity `A1 r` on the 25 mm
  read radius), a second-harmonic term (read-head interpolation
  nonlinearity) and a backlash half-width `h` (hysteresis loop width `2 h`
  between the forward and backward branches). All six coefficients are fitted
  by linear least squares, the inverse mapping is solved by fixed-point
  iteration, and the loop width is cross-checked three ways (joint fit,
  separate branch fits, paired samples).
* **Encoder anomaly detection.** On the calibrated residual the detector
  looks for single-sample glitches, a stuck (frozen) reading, a noise burst
  (`rolling mean |delta r|` above 2 x its median) and missed quadrature counts
  (a one-sample outlier in the increment residual, confirmed by the
  persistent level shift between the windows before and after it). A fault
  record with 3 glitches, a stuck run (8 samples held at tick 7000, reported
  as a 9-sample run of the frozen value) and two missed-count steps
  (-3 and -2 counts) is detected exactly at the injected ticks and the
  de-stepped record refits to the truth (a0 error 0.00021 deg).
* **Automated commissioning gate.** Every measured feature is scored against
  a WARN / FAIL acceptance limit (lower-is-better or higher-is-better); the
  overall verdict is the worst status. Six units are commissioned: a healthy
  unit (PASS), an accelerometer with a scale / non-orthogonality excursion
  (WARN), an accelerometer out of tolerance (FAIL), a gyroscope with
  excessive temperature drift and hysteresis (FAIL), a worn encoder with
  eccentricity, backlash, glitches, a stuck reading and missed counts (FAIL),
  and an incomplete six-position capture that the gate rejects (rank 3 of 4).

| # | component | what it does | verified by |
|---|---|---|---|
| 1 | `AccelTruth`, `build_accel_matrix`, `estimate_accel_six_position`, `accel_closed_form`, `AccelCalibration` | six-position least squares of `m = M a + b`, scale / non-orthogonality / bias decomposition, closed-form cross-check, design rank and condition number | section [1] |
| 2 | `GyroTruth`, `gyro_temperature_profile`, `simulate_gyro_sweep`, `analyse_gyro`, `allan_deviation` | thermal sweep, linear and quadratic temperature fits, drift span, out-of-sample validation, overlapping Allan deviation | section [2] |
| 3 | `EncoderErrorModel`, `simulate_encoder_sweep`, `fit_encoder_iterated`, `analyse_encoder` | harmonic + backlash error model, LS fit with corrected-angle iteration, fixed-point inverse, eccentricity and loop width | section [3] |
| 4 | `detect_encoder_anomalies`, `EncoderFaults`, `AnomalyConfig`, `robust_sigma_local` | glitch, stuck, noise-burst and missed-count detection, de-stepping and refit | section [3] fault records A and B |
| 5 | `CheckSpec`, `evaluate`, `commission_accel`, `commission_gyro`, `commission_encoder`, `run_commissioning`, `format_report`, `build_scenarios` | WARN / FAIL acceptance gate, per-unit field report, six scenario units | section [5] scenarios C1..C5 |
| 6 | `sym_eig`, `lstsq`, `solve_linear`, `design_quality` | Jacobi eigenvalues, normal-equation least squares, rank and condition number | 84 checks, `ALL ASSERTIONS PASSED` |

### Headline results (all measured by the program)

| what | result |
|---|---|
| six-position design | singular values 2.4495 and 13.8687 (x3), rank 4 of 4, condition number **5.662**; LS equals the closed-form arithmetic to **2.2e-16**; noiseless data recovers `M` and `b` to 2.2e-16 |
| noisy six-position fit (500 samples per pose, sigma 0.020 m/s^2) | max element error **7.39e-5**; bias error 2.7e-4 m/s^2; scale error 2e-5; inter-axis angles to 0.004 deg |
| accelerometer norm residual (norm of a_cal minus g) | before **0.2232 m/s^2** -> after **0.0202 m/s^2** (**11.08 x**); after / sigma = 1.008; inverse identity error 1.1e-16 |
| gyro temperature fit | coefficient errors b0 3.5e-6 rad/s, k1 4.7e-7 rad/s/degC, k2 9.4e-9 rad/s/degC^2; residual RMSE 6.54e-3 (constant) -> 1.20e-3 (linear) -> **3.00e-4 rad/s** (quadratic) = noise floor (ratio 0.999) |
| gyro drift span (1 s block means) | **0.01719 -> 0.000249 rad/s** (0.985 -> 0.0142 deg/s, **69.1 x**) |
| gyro out-of-sample (cooling ramp) | constant 4.52e-3, linear 1.01e-3, quadratic **3.00e-4 rad/s** (1.000 x the noise) |
| Allan deviation (mean of 3 axes) | tau = 10 s: 2.23e-3 -> **1.54e-5 rad/s** (145 x); corrected log-log slope **-0.4936**; ARW 4.24e-5 rad/sqrt(s) = 0.146 deg/sqrt(h) |
| encoder fit (nominal) | a0 = 1.70021 deg (truth 1.70), A1 **0.05000 deg** (eccentricity 21.82 um), A2 0.01821 deg, backlash 2h **0.06027 deg**; quantization-only coefficient error 1.9e-7 rad |
| encoder loop width, three ways | joint fit 0.06027 deg; separate forward / backward branch fits 0.06028 deg; paired forward-backward samples 0.06027 deg |
| encoder residual | raw 1.70138 deg -> calibrated **0.01261 deg** (**134.9 x**); prediction sqrt(noise^2 + LSB^2/12) = 0.01269 deg; robust sigma 0.01265 deg |
| harmonic / hysteresis contributions | offset only 0.05011; + 1st harmonic 0.03530; + 1st + backlash 0.01783; + 1st + 2nd (no backlash) 0.03299; full model **0.01261 deg** |
| fault record A (3 glitches, 1 stuck run, 2 missed-count steps) | glitches at ticks 4000 / 11000 / 14500, stuck at 7000 (9-sample frozen run), steps at 9000 (**-3 counts**) and 12500 (**-2 counts**), 5 missed counts in total, change-point error 0 samples; refit after de-stepping recovers a0 to 0.00021 deg |
| fault record B (EMI noise burst x5 sigma, 600 samples) | one noise span, tick 11948, 712 samples; 0 false missed-count steps; 0 false glitches |
| commissioning outcomes | **C1 PASS** 25/0/0; **C2a WARN** 23/2/0 (scale 3.099 %, non-orthogonality 0.701 deg); **C2b FAIL** 23/0/2 (6.499 %, 1.501 deg); **C3 FAIL** 21/0/4 (k1 1.92e-3, span 0.1095 rad/s, RMSE 1.20e-3, OOS 2.52e-3); **C4 FAIL** 19/1/5 (A1 0.1799 deg, A2 0.0451 deg WARN, backlash 0.2400 deg, 3 glitches, 1 stuck, 5 missed counts); **C5 FAIL** 18/0/2 (4 poses collected, condition number inf, calibration rejected) |
| totals | **84 checks**, `ALL ASSERTIONS PASSED` |

---

## Mathematical and Robotics Concept

### Accelerometer six-position static calibration

A three-axis MEMS accelerometer is not three ideal orthogonal axes: each
channel has a gain error, the axes are not exactly 90 deg apart, and each
channel carries an offset. The linear sensor model used here is

```
m = M a + b,        M = diag(s_x, s_y, s_z) * U
```

where `a` (m/s^2) is the true specific force in the body frame, `m` the
reading, `b` the bias vector and `U` has unit rows (row `i` is the direction
of sensing axis `i`). The scale factor of channel `i` is therefore the
Euclidean norm of row `i` of `M`, the axis direction is the normalised row,
and the deviation of the angle between two rows from 90 deg is the
non-orthogonality of that pair.

The six-position test places the sensor with each axis pointing up (+g) and
down (-g). In pose `+e_i` the true specific force is `+g e_i`, in `-e_i` it
is `-g e_i`. With those six poses the design matrix of the regression
`m_j = [a_x, a_y, a_z, 1] p_j` has the normal matrix
`D^T D = diag(2 g^2, 2 g^2, 2 g^2, 6)`, so the least-squares solution
collapses to the closed-form six-position arithmetic

```
b_j     = (1/6) * sum over the six poses of m_j
M_j,i   = ( m_j(+e_i) - m_j(-e_i) ) / (2 g)
```

and the program checks that both routes agree to machine precision. The
condition number of the ideal design is `sqrt(2 g^2 / 6) = g / sqrt(3) =
5.662`; the singular values are `sqrt(2) g` (x3) and `sqrt(6)`. A pose set
that does not span the three axes loses rank (the `C5` scenario collects
only `+/-X` and `+/-Y`, giving rank 3 of 4) and the gate rejects the
calibration instead of returning a meaningless fit.

After the fit the calibrated specific force is `a_cal = M^-1 (m - b)` and
the calibration quality is the norm residual

```
r_k = || a_cal,k || - g
```

which is zero for a perfect sensor and, after a good calibration, is limited
only by sensor noise (its RMS converges to the per-sample noise sigma). The
before / after comparison is the number a commissioning engineer wants to
see.

### Gyroscope static bias and temperature drift

At rest the gyroscope output on axis `i` is a bias that depends on
temperature. Over a thermal sweep `T(t)` the model per axis is

```
w_i(T, t) = b0_i + k1_i (T - T_ref) + k2_i (T - T_ref)^2 + h_i * s_T(t) + noise
```

with `T_ref = 25 degC` and `s_T(t) in {+1, -1, 0}` the sign of the ramp
(heating, cooling, hold). The `h_i` term models thermal hysteresis: the bias
measured while heating differs from the bias measured while cooling at the
same temperature, which a polynomial in `T` alone cannot describe.

Three compensations are compared on the same record:

* **constant** - the single-point room-temperature bias a technician obtains
  by averaging the samples inside `|T - T_ref| <= 0.15 degC` (32 samples);
* **linear** - least squares on `[1, dT]`;
* **quadratic** - least squares on `[1, dT, dT^2]`.

The scored features are the residual RMSE of each model, the drift span
(max - min of 1 s block means over the sweep), and an out-of-sample test
whose quadratic fit uses only the heating branch and is scored on the
cooling branch - this is the check that catches thermal hysteresis (`C3`).

The short-term noise is summarised by the overlapping Allan deviation

```
sigma^2(tau) = 1 / (2 (N - 2m + 1)) * sum_{j=0}^{N-2m} ( xbar_{j+m} - xbar_j )^2,   tau = m * dt
```

where `xbar_j` is the mean of `m` consecutive samples. For white noise
`sigma(tau) = sigma / sqrt(m)` falls with slope -0.5 on a log-log plot and
the angle random walk is `ARW = sigma * sqrt(dt)`. Before compensation the
long-`tau` Allan deviation is dominated by the temperature drift (it rises
instead of falling); after compensation it follows the white-noise line
(measured slope -0.4936).

### Joint encoder error model: harmonics, eccentricity and backlash

A rotary encoder on a humanoid joint is never perfect. Over one forward and
one backward sweep the reading `phi` is modelled against the reference angle
`theta` as

```
phi = theta + a0
            + a1 cos(theta) + b1 sin(theta)
            + a2 cos(2 theta) + b2 sin(2 theta)
            + h * sgn(d theta / dt)
```

* `a0` - the **home index offset**: where the encoder zero sits relative to
  the mechanical zero.
* First harmonic `A1 = hypot(a1, b1)` - the once-per-revolution error of an
  eccentric code disk or magnet. For a read radius `r` the angular amplitude
  corresponds to a radial eccentricity `e = A1 * r` (A1 = 0.050 deg on
  r = 25 mm gives 21.8 um).
* Second harmonic `A2 = hypot(a2, b2)` - twice-per-revolution error from the
  read-head interpolation.
* Backlash `h` - the reading is higher on the forward branch by `h` and
  lower on the backward branch by `h` when the joint reverses (gear / coupling
  lost motion, motion hysteresis), so the loop width between the two branches
  is `2 h`.

The six coefficients are linear in the data, so one least-squares pass on the
design `[1, cos theta, sin theta, cos 2 theta, sin 2 theta, s]` with
`y = phi - theta` gives them all. Because `theta` is the reference angle,
the fit is then repeated with the corrected angle `theta_hat` in the design
(two iterations) - the standard `theta_hat -> theta_hat` refinement. The
inverse mapping that a drive actually uses is the fixed point

```
theta_hat <- phi - a0 - harmonic(theta_hat) - h * sign
```

which converges in a handful of iterations because the harmonic slope is
below 1e-3. With a 14-bit encoder (LSB = 360/16384 = 0.02197 deg) and
0.5 LSB of noise the calibrated residual is limited to
`sqrt(noise^2 + LSB^2/12) = 0.01269 deg` (measured 0.01261 deg).

The loop width is cross-checked three ways: from the joint fit (`2 h`), from
two separate branch fits (constant of the forward branch minus constant of
the backward branch), and from the mean paired difference
`phi_forward(theta) - phi_backward(theta)` over the sweep.

### Anomaly detection on the encoder record

With the calibrated residual `r_k = theta_hat_k - theta_ref,k` and a robust
sigma (the median absolute deviation about the median of each 0.5 s block,
which ignores level shifts and short bursts) the detector runs four tests:

1. **Stuck (frozen) reading** - a run of at least 3 identical raw readings
   while the reference keeps moving more than 1 LSB per sample.
2. **Noise burst** - the rolling mean of `|r_k - r_(k-1)|` over a 100-sample
   window exceeds 2 x its own median. A level shift adds only two large
   differences; a burst raises the whole window.
3. **Glitch** - a single sample whose deviation from the average of its two
   neighbours exceeds `8 sigma`; adjacent candidates are one event and the
   peak of the deviation marks the glitch tick.
4. **Missed quadrature count** - a lost count is a one-sample outlier in the
   increment residual `u_k = r_k - r_(k-1)` (`|u_k| > 2.2 sigma_u`,
   `sigma_u = sqrt(2) sigma`). Every candidate is confirmed by the window
   means before and after it: a real count loss shifts the level
   persistently (>= 1.2 LSB), random noise does not. The reversal sample is
   excluded because the backlash branch switches there. Confirmed steps are
   reported in counts, located to the sample and added back before the
   coefficients are refitted.

### Commissioning gate and acceptance limits

Each measured feature is compared with a WARN and a FAIL limit. For
lower-is-better features `value <= WARN -> PASS`, `value <= FAIL -> WARN`,
otherwise `FAIL`; higher-is-better features use the mirrored comparison. The
unit verdict is the worst status of its rows. A data-quality failure
(`rank < 4`) rejects the accelerometer calibration: the gate prints a NOTE
and omits the accelerometer metrics instead of scoring a meaningless fit.

| group | key | metric | unit | WARN | FAIL | direction |
|---|---|---|---|---|---|---|
| DATA | `accel_poses` | accel poses collected | of 6 | 6 | 5 | higher is better |
| DATA | `accel_cond` | accel design condition number | - | 30.00 | 100.00 | lower is better |
| DATA | `gyro_span` | gyro temperature sweep span | degC | 40.0 | 25.0 | higher is better |
| DATA | `enc_span` | encoder sweep span | deg | 340.0 | 300.0 | higher is better |
| ACCEL | `accel_bias` | accel bias norm | m/s^2 | 0.5000 | 1.0000 | lower is better |
| ACCEL | `accel_scale` | accel max scale error | % | 2.000 | 5.000 | lower is better |
| ACCEL | `accel_nonorth` | accel max non-orthogonality | deg | 0.500 | 1.000 | lower is better |
| ACCEL | `accel_rms` | accel calibrated residual RMS | m/s^2 | 0.0500 | 0.1000 | lower is better |
| ACCEL | `accel_gain` | accel residual reduction | x | 6.00 | 3.00 | higher is better |
| GYRO | `gyro_bias` | gyro bias norm at 25 degC | rad/s | 0.02000 | 0.05000 | lower is better |
| GYRO | `gyro_k1` | gyro max abs(k1) sensitivity | rad/s/degC | 5.00e-04 | 1.50e-03 | lower is better |
| GYRO | `gyro_span_drift` | gyro uncompensated drift span | rad/s | 0.0400 | 0.0800 | lower is better |
| GYRO | `gyro_rms` | gyro compensated residual RMSE | rad/s | 5.00e-04 | 1.00e-03 | lower is better |
| GYRO | `gyro_gain` | gyro drift reduction | x | 6.0 | 3.0 | higher is better |
| GYRO | `gyro_oos` | gyro cooling out-of-sample RMSE | rad/s | 6.00e-04 | 1.20e-03 | lower is better |
| ENCODER | `enc_home` | encoder home offset abs(a0) | deg | 3.000 | 8.000 | lower is better |
| ENCODER | `enc_h1` | encoder 1st harmonic A1 | deg | 0.0800 | 0.1500 | lower is better |
| ENCODER | `enc_h2` | encoder 2nd harmonic A2 | deg | 0.0300 | 0.0600 | lower is better |
| ENCODER | `enc_backlash` | encoder backlash 2h | deg | 0.1000 | 0.2000 | lower is better |
| ENCODER | `enc_rms` | encoder calibrated residual RMS | deg | 0.02000 | 0.05000 | lower is better |
| ENCODER | `enc_gain` | encoder residual reduction | x | 20.0 | 10.0 | higher is better |
| ENCODER | `enc_glitches` | encoder glitches | events | 0 | 2 | lower is better |
| ENCODER | `enc_stuck` | encoder stuck events | events | 0 | 0 | lower is better |
| ENCODER | `enc_missed` | encoder missed counts | counts | 0 | 0 | lower is better |
| ENCODER | `enc_noise` | encoder noise bursts | spans | 0 | 0 | lower is better |

---

## How It Works

The module is a single file with six sections and no third-party imports.

1. **Helpers.** `check(condition, message)` counts every verification step and
   raises `AssertionError` on failure; `_mix64 / _unit / _gauss` give a
   deterministic stateless Gaussian from `(seed, *parts)`; a small dense
   linear algebra block provides `solve_linear` (Gaussian elimination with
   partial pivoting), `mat_inv`, `sym_eig` (cyclic Jacobi eigenvalues of a
   symmetric matrix), `lstsq` (normal equations) and `design_quality`
   (rank and 2-norm condition number from the eigenvalues of `D^T D`).
2. **Section [1] accelerometer.** Builds the nominal sensor `M =
   diag(scale) U` from three scale factors and three inter-axis deviations,
   generates 500 noisy samples per pose (`m = M a + b + sigma * N(0,1)`),
   solves the six-pose least squares, compares it with the closed form and
   with the full 3 000-sample regression, prints the parameter recovery,
   then prints the norm residual per pose and overall before / after
   calibration and checks the inverse identity and an arbitrary gravity
   direction.
3. **Section [2] gyroscope.** Builds the 115 s temperature profile
   (5 s hold at 15 degC, 50 s ramp to 60 degC, 5 s hold, 50 s ramp back,
   5 s hold), simulates the three axes, fits the constant / linear /
   quadratic models, reports the coefficients against the truth, the RMSE
   of each model, the drift span, the heating-to-cooling out-of-sample test
   and the overlapping Allan deviation table at
   `tau = 0.02 ... 10 s` together with the log-log slope and the ARW.
4. **Section [3] encoder.** Builds the forward / backward sweep, simulates
   the quantized reading (noise then rounding to 14 bits), fits the six
   coefficients with the corrected-angle iteration, prints the coefficient
   table, the three loop-width measurements, the before / after residual,
   the contribution of each model term (drop the second harmonic or the
   backlash term and watch the residual rise), the fixed-point round trip,
   and then runs the anomaly detector on the clean record, fault record A
   (3 glitches, 1 stuck run, 2 missed-count steps) and fault record B (x5
   noise burst).
5. **Section [4] gate.** Defines `CheckSpec` (key, group, label, unit, WARN
   limit, FAIL limit, direction, format), the 25 acceptance checks, `evaluate`
   and the per-unit commissioning functions `commission_accel`,
   `commission_gyro`, `commission_encoder`, `run_commissioning` and
   `format_report`.
6. **Section [5] scenarios and [6] summary.** `build_scenarios()` defines the
   six units under test (their sensor truths, pose sets and injected faults);
   every unit is run through the gate and printed as a field report (verdict,
   PASS / WARN / FAIL tally, one line per check with VALUE / UNIT / WARN /
   FAIL / STATUS, a NOTE for a rejection and a `flagged:` line for the rows
   that are not PASS). Section [6] closes with one summary line per scenario.

Every random draw is a pure function of `(seed, pose/axis/sample)` - no
`random` module state - so the report is byte-for-byte identical on every run
and on every machine.

---

## Usage

Run from the repository root (no arguments, no network, no third-party
packages):

```bash
python3 days/2026-12-26_imu-encoder-field-calibration/sensor_calibration.py
```

It exits with status `0` and prints the full report only when every assertion
passes (about 6 s, 363 lines, byte-identical on re-runs). The module can also
be imported and driven directly:

```python
import sys
sys.path.insert(0, "days/2026-12-26_imu-encoder-field-calibration")
from sensor_calibration import (
    ACCEL_POSES, ACCEL_TRUTH_NOMINAL, GYRO_TRUTH_NOMINAL, ENC_TRUTH_NOMINAL,
    G0, simulate_accel_six_position, estimate_accel_six_position, accel_scales,
    accel_nonorth_deviation_deg, simulate_gyro_sweep, analyse_gyro,
    analyse_encoder, evaluate, SPEC_BY_KEY, build_scenarios, run_commissioning,
)

# six-position fit of the nominal accelerometer: scales, bias, non-orthogonality
rec = simulate_accel_six_position(ACCEL_TRUTH_NOMINAL, [n for n, _ in ACCEL_POSES],
                                  500, 0.020, 20261226)
cal, _ = estimate_accel_six_position(rec)
print([round(v, 4) for v in accel_scales(cal.M)], [round(v, 4) for v in cal.b])
# [0.988, 1.012, 0.991] [0.1847, -0.262, 0.1079]
print([round(v, 4) for v in accel_nonorth_deviation_deg(cal.M)])
# [-0.2223, 0.3414, 0.194]
print([round(v, 4) for v in cal.calibrate([0.0, 0.0, G0])])   # a_cal = M^-1 (m - b)
# [-0.1872, 0.2601, 9.7868]

# gyroscope thermal sweep: k1 of the three axes (units of 1e-4 rad/s/degC)
temps, signs, w = simulate_gyro_sweep(GYRO_TRUTH_NOMINAL, 20261226)
ga = analyse_gyro(temps, signs, w)
print([round(c[1] * 1e4, 3) for c in ga.coeffs_quad], round(ga.adev_after[500], 8))
# [1.801, -2.395, 1.102] 1.536e-05

# encoder sweep: A1, backlash, anomalies
an = analyse_encoder(ENC_TRUTH_NOMINAL, 0.5, 20261226)
print(round(an.amp1_deg, 4), round(an.backlash_deg, 4), an.n_glitches, an.missed_counts)
# 0.05 0.0603 0 0

# acceptance gate: score single values against a spec
print(evaluate(SPEC_BY_KEY["accel_scale"], 3.1), evaluate(SPEC_BY_KEY["accel_scale"], 6.5),
      evaluate(SPEC_BY_KEY["enc_missed"], 0))
# WARN FAIL PASS

# run the whole commissioning gate over the six scenario units
for unit in build_scenarios():
    rep = run_commissioning(unit)
    print(unit.key, rep.verdict, rep.tally())
# C1 PASS (25, 0, 0)
# C2a WARN (23, 2, 0)
# C2b FAIL (23, 0, 2)
# C3 FAIL (21, 0, 4)
# C4 FAIL (19, 1, 5)
# C5 FAIL (18, 0, 2)
```

To change the design, edit the sensor truths (`ACCEL_TRUTH_NOMINAL`,
`GYRO_TRUTH_NOMINAL`, `ENC_TRUTH_NOMINAL`), the acceptance limits in
`CHECK_SPECS`, the anomaly thresholds in `AnomalyConfig`, or the units in
`build_scenarios()`; every number in the report is re-measured.

---

## Verified Output

Output of `python3 days/2026-12-26_imu-encoder-field-calibration/sensor_calibration.py`
(exit status 0, 363 lines, byte-identical on re-runs from a clean clone;
captured from the repository checkout):

```text
==============================================================================
IMU & Joint Encoder Field Calibration  --  2026-12-26 (Day 10)
==============================================================================

==============================================================================
[1] Accelerometer six-position static calibration (m = M a + b)
==============================================================================

  -- synthetic accelerometer: scale i x axis direction i (row i of M) --
    M_true:
      [+0.988000  +0.000000  +0.000000]
      [+0.003886  +1.011993  +0.000000]
      [-0.005881  -0.003264  +0.990977]
    scale factors            : 0.9880  1.0120  0.9910   (error -1.20 %  +1.20 %  -0.90 %)
    non-orthogonality (deg)  : xy -0.220   xz +0.340   yz +0.190   (deviation from 90 deg)
    bias (m/s^2)             : +0.1850  -0.2620  +0.1080   |b| = 0.3384 m/s^2

  -- six-position design matrix D (6 x 4: [a_x, a_y, a_z, 1]) --
    singular values : 2.4495  13.8687  13.8687  13.8687
    rank : 4 of 4      condition number : 5.662
    noiseless: ||M_LS - M_closed_form||_max = 2.220e-16   ||b_LS - b_closed_form||_max = 1.110e-16
    noiseless: ||M_LS - M_true||_max = 2.220e-16          ||b_LS - b_true||_max = 2.776e-16

  -- noisy six-position record: 500 samples per pose, sigma = 0.020 m/s^2 (seed 20261226) --
    parameter                   true        estimate      error
    bias b_x (m/s^2)           +0.1850      +0.1847      -0.0003
    bias b_y (m/s^2)           -0.2620      -0.2620      +0.0000
    bias b_z (m/s^2)           +0.1080      +0.1079      -0.0001
    bias norm |b| (m/s^2)         0.3384       0.3382      -0.0002
    scale s_x                   0.98800      0.98798     -0.00002
    scale s_y                   1.01200      1.01199     -0.00001
    scale s_z                   0.99100      0.99100     -0.00000
    non-orthogonality xy (deg)   -0.2200      -0.2223      -0.0023
    non-orthogonality xz (deg)   +0.3400      +0.3414      +0.0014
    non-orthogonality yz (deg)   +0.1900      +0.1940      +0.0040
    max |M_hat - M_true| = 7.390e-05      max |b_hat - b_true| = 2.705e-04 m/s^2

  -- residual | ||a_cal|| - g | before vs after calibration (all 3000 samples) --
    pose   before mean   before RMS   after mean    after RMS   (m/s^2)
    +X        +0.0692       0.0722      -0.0003       0.0208
    -X        -0.2960       0.2966      +0.0004       0.0188
    +Y        -0.1430       0.1445      -0.0006       0.0209
    -Y        +0.3829       0.3834      +0.0007       0.0191
    +Z        +0.0246       0.0322      -0.0001       0.0210
    -Z        -0.1909       0.1920      +0.0002       0.0203
    overall: before RMS 0.2232 m/s^2 -> after RMS 0.0202 m/s^2   reduction 11.08 x
    noise-only prediction sqrt(sigma^2) = 0.0200 m/s^2  (after RMS / sigma = 1.008)

    max |M_hat M_hat^-1 - I| = 1.110e-16
    arbitrary gravity direction: ||a_cal - a_true|| = 7.754e-04 m/s^2 (noise-free)

==============================================================================
[2] Gyroscope static bias and temperature drift (quadratic T model, Allan deviation)
==============================================================================

  -- thermal sweep record: 5750 samples at 50 Hz (115 s), T 15 -> 60 -> 15 degC --
    T_ref = 25.0 degC   room-temperature window (|T - T_ref| <= 0.15 degC): 32 samples
    white noise sigma = 3.0e-04 rad/s per sample   ->  ARW = sigma * sqrt(dt) = 4.243e-05 rad/sqrt(s) = 0.146 deg/sqrt(h)

  -- least-squares temperature coefficients per axis (truth vs quadratic fit) --
    axis  coefficient            true          estimate       error
    x     b0 (rad/s)             +6.1000e-03   +6.0999e-03   -7.82e-08
    x     k1 (rad/s/degC)        +1.8000e-04   +1.8008e-04   +7.69e-08
    x     k2 (rad/s/degC^2)      +8.0000e-06   +7.9938e-06   -6.16e-09
    y     b0 (rad/s)             -4.4000e-03   -4.4035e-03   -3.47e-06
    y     k1 (rad/s/degC)        -2.4000e-04   -2.3953e-04   +4.70e-07
    y     k2 (rad/s/degC^2)      -5.0000e-06   -5.0027e-06   -2.65e-09
    z     b0 (rad/s)             +3.7000e-03   +3.7033e-03   +3.31e-06
    z     k1 (rad/s/degC)        +1.1000e-04   +1.1024e-04   +2.40e-07
    z     k2 (rad/s/degC^2)      +6.0000e-06   +5.9906e-06   -9.36e-09
    max |error|: b0 3.47e-06 rad/s   k1 4.70e-07 rad/s/degC   k2 9.36e-09 rad/s/degC^2

  -- drift residual RMSE per axis: single-point bias vs linear vs quadratic model --
    axis  constant (25 degC)   linear fit    quadratic fit     (rad/s)
    x         7.3775e-03   1.4683e-03      2.9900e-04
    y         6.9307e-03   9.4792e-04      2.9866e-04
    z         5.0758e-03   1.1186e-03      3.0119e-04
    all       6.5377e-03   1.1980e-03      2.9962e-04      quadratic / noise = 0.999
    compensation gain: 21.82 x (constant -> quadratic), 4.00 x (linear -> quadratic)

  -- drift span: max - min of 1 s block means over the sweep (rad/s and deg/s) --
    axis  before (constant removed)   after (quadratic model)   reduction
    x         1.7187e-02 ( 0.985 deg/s)       2.3889e-04 (0.0137 deg/s)       71.9 x
    y         1.6522e-02 ( 0.947 deg/s)       2.4869e-04 (0.0142 deg/s)       66.4 x
    z         1.1859e-02 ( 0.679 deg/s)       2.0401e-04 (0.0117 deg/s)       58.1 x
    max over axes: before 1.7187e-02 rad/s (0.985 deg/s) -> after 2.4869e-04 rad/s (0.0142 deg/s), 69.1 x

  -- out-of-sample validation: fit on the heating ramp, score on the cooling ramp --
    cooling-branch RMSE (rad/s):   constant 4.5235e-03   linear 1.0147e-03   quadratic 2.9992e-04
    quadratic out-of-sample / noise = 1.000

  -- overlapping Allan deviation of the corrected rate (mean over 3 axes) --
    tau (s)    m     ADEV before (rad/s)   ADEV after (rad/s)   reduction   sigma/sqrt(m) (rad/s)
       0.02      1           2.9813e-04           2.9810e-04        1.0 x             3.0000e-04
       0.10      5           1.3560e-04           1.3372e-04        1.0 x             1.3416e-04
       0.50     25           1.2813e-04           6.3292e-05        2.0 x             6.0000e-05
       2.50    125           5.5923e-04           2.7078e-05       20.7 x             2.6833e-05
      10.00    500           2.2318e-03           1.5363e-05      145.3 x             1.3416e-05
    log-log slope of corrected ADEV (tau 0.02 -> 2.5 s): -0.4936   (white noise: -0.5)
    ADEV after at tau = 0.02 s: 2.9810e-04 rad/s (sigma = 3.0000e-04)  -> ARW 4.216e-05 rad/sqrt(s)

==============================================================================
[3] Joint encoder field calibration and mechanical health check
==============================================================================

  -- encoder error model and sweep (phi = theta + a0 + harmonics + h * direction) --
    resolution 14-bit (16384 counts/rev)  LSB 0.02197 deg (3.835e-04 rad)  read radius 25 mm
    sweep -175 -> +175 -> -175 deg at 20 deg/s, 500 Hz, 17500 samples (35.0 s)
    truth: home offset a0 = +1.7000 deg
           A1 = 0.0500 deg (phase 50.0 deg) -> eccentricity A1 * r = 21.82 um
           A2 = 0.0180 deg (phase 20.0 deg)
           backlash half-width h = 0.0300 deg -> loop width 2h = 0.0600 deg
           noise 0.5 LSB + 14-bit quantization -> expected residual RMS 0.01269 deg (2.214e-04 rad)

  -- least-squares coefficients (deg): truth vs estimate --
    coefficient      true          estimate       error
    a0              +1.70000      +1.70021      +0.00021
    a1              +0.03214      +0.03208      -0.00006
    b1              +0.03830      +0.03835      +0.00005
    a2              +0.01691      +0.01713      +0.00022
    b2              +0.00616      +0.00617      +0.00001
    h               +0.03000      +0.03013      +0.00013
    noiseless (quantization only): max |coefficient error| = 1.92e-07 rad
    A1 0.05000 deg (eccentricity 21.82 um)   A2 0.01821 deg   backlash 2h 0.06027 deg
    phase1 50.08 deg   phase2 19.79 deg

  -- hysteresis loop: joint fit vs separate branches vs paired samples --
    loop width from joint fit 2h                : 0.06027 deg
    loop width from forward / backward branch fits: 0.06028 deg
    loop width from paired forward-backward samples (mean): 0.06027 deg

  -- residual theta_hat - theta_ref before vs after calibration --
    raw reading residual RMS          : 1.70138 deg  (dominated by the 1.700 deg home offset)
    calibrated residual RMS           : 0.01261 deg  (2.202e-04 rad)
    prediction sqrt(noise^2 + LSB^2/12): 0.01269 deg
    reduction                         : 134.9 x
    robust residual sigma             : 0.01265 deg   (residual RMS / sigma = 0.997)

    model terms included                    residual RMS (deg)
    offset only                                0.05011
    offset + 1st harmonic                     0.03530
    offset + 1st harmonic + backlash          0.01783
    offset + 1st + 2nd harmonic (no hyst.)    0.03299
    offset + 1st + 2nd harmonic + backlash    0.01261

    fixed-point inverse round trip max error : 4.44e-16 rad

  -- anomaly detection (glitch / stuck / noise burst / missed counts) --
    clean record (17500 samples): glitches 0, stuck 0, missed-count steps 0, noise spans 0

    fault record A: 3 glitches (+0.35/-0.28/+0.50 deg), 1 stuck run (8 samples at tick 7000),
                    2 missed-count steps (-3 counts at tick 9000, -2 counts at tick 12500)
    detected glitches : tick 4000 (d = +0.3276 deg), tick 11000 (d = -0.2912 deg), tick 14500 (d = +0.4993 deg)
    detected stuck    : tick 7000, 9 samples
    detected steps    : tick 9000, -3 counts, tick 12500, -2 counts
    missed counts total: 5   noise spans 0
    after de-stepping and refit: |a0 err| 0.00021 deg, |A1 err| 0.00000 deg, |2h err| 0.00027 deg
    change-point error vs injection: +0, +0 samples

    fault record B: EMI noise burst x5 sigma over ticks 12000..12600 (600 samples)
    detected noise spans: tick 11948 (712 samples)   missed-count steps: 0

==============================================================================
[5] Commissioning scenarios - automated PASS / WARN / FAIL field report
==============================================================================

    acceptance gate: value <= WARN limit -> PASS, <= FAIL limit -> WARN, else FAIL
    (higher-is-better checks: value >= WARN -> PASS, >= FAIL -> WARN, else FAIL)

  -- C1  nominal unit (healthy sensors) --
    verdict: PASS   checks 25 (PASS 25 / WARN 0 / FAIL 0)
    GROUP    METRIC                                 VALUE  UNIT                WARN          FAIL  STATUS
    DATA     accel poses collected                      6  of 6                   6             5  PASS
    DATA     accel design condition number           5.66                     30.00        100.00  PASS
    ACCEL    accel bias norm                       0.3382  m/s^2             0.5000        1.0000  PASS
    ACCEL    accel max scale error                  1.202  %                  2.000         5.000  PASS
    ACCEL    accel max non-orthogonality            0.341  deg                0.500         1.000  PASS
    ACCEL    accel calibrated residual RMS         0.0202  m/s^2             0.0500        0.1000  PASS
    ACCEL    accel residual reduction               11.08  x                   6.00          3.00  PASS
    DATA     gyro temperature sweep span             45.0  degC                40.0          25.0  PASS
    GYRO     gyro bias norm at 25 degC            0.00839  rad/s            0.02000       0.05000  PASS
    GYRO     gyro max |k1| sensitivity           2.40e-04  rad/s/degC      5.00e-04      1.50e-03  PASS
    GYRO     gyro uncompensated drift span         0.0172  rad/s             0.0400        0.0800  PASS
    GYRO     gyro compensated residual RMSE      3.00e-04  rad/s           5.00e-04      1.00e-03  PASS
    GYRO     gyro drift reduction                    21.8  x                    6.0           3.0  PASS
    GYRO     gyro cooling out-of-sample RMSE     3.00e-04  rad/s           6.00e-04      1.20e-03  PASS
    DATA     encoder sweep span                     350.0  deg                340.0         300.0  PASS
    ENCODER  encoder home offset |a0|               1.700  deg                3.000         8.000  PASS
    ENCODER  encoder 1st harmonic A1               0.0500  deg               0.0800        0.1500  PASS
    ENCODER  encoder 2nd harmonic A2               0.0182  deg               0.0300        0.0600  PASS
    ENCODER  encoder backlash 2h                   0.0603  deg               0.1000        0.2000  PASS
    ENCODER  encoder calibrated residual RMS      0.01261  deg              0.02000       0.05000  PASS
    ENCODER  encoder residual reduction             134.9  x                   20.0          10.0  PASS
    ENCODER  encoder glitches                           0  events                 0             2  PASS
    ENCODER  encoder stuck events                       0  events                 0             0  PASS
    ENCODER  encoder missed counts                      0  counts                 0             0  PASS
    ENCODER  encoder noise bursts                       0  spans                  0             0  PASS
    action: accept - every acceptance check within its WARN limit

  -- C2a  accel scale / non-orthogonality (WARN) --
    verdict: WARN   checks 25 (PASS 23 / WARN 2 / FAIL 0)
    GROUP    METRIC                                 VALUE  UNIT                WARN          FAIL  STATUS
    DATA     accel poses collected                      6  of 6                   6             5  PASS
    DATA     accel design condition number           5.66                     30.00        100.00  PASS
    ACCEL    accel bias norm                       0.3382  m/s^2             0.5000        1.0000  PASS
    ACCEL    accel max scale error                  3.099  %                  2.000         5.000  WARN
    ACCEL    accel max non-orthogonality            0.701  deg                0.500         1.000  WARN
    ACCEL    accel calibrated residual RMS         0.0201  m/s^2             0.0500        0.1000  PASS
    ACCEL    accel residual reduction               14.97  x                   6.00          3.00  PASS
    DATA     gyro temperature sweep span             45.0  degC                40.0          25.0  PASS
    GYRO     gyro bias norm at 25 degC            0.00839  rad/s            0.02000       0.05000  PASS
    GYRO     gyro max |k1| sensitivity           2.40e-04  rad/s/degC      5.00e-04      1.50e-03  PASS
    GYRO     gyro uncompensated drift span         0.0172  rad/s             0.0400        0.0800  PASS
    GYRO     gyro compensated residual RMSE      3.00e-04  rad/s           5.00e-04      1.00e-03  PASS
    GYRO     gyro drift reduction                    21.8  x                    6.0           3.0  PASS
    GYRO     gyro cooling out-of-sample RMSE     3.00e-04  rad/s           6.00e-04      1.20e-03  PASS
    DATA     encoder sweep span                     350.0  deg                340.0         300.0  PASS
    ENCODER  encoder home offset |a0|               1.700  deg                3.000         8.000  PASS
    ENCODER  encoder 1st harmonic A1               0.0500  deg               0.0800        0.1500  PASS
    ENCODER  encoder 2nd harmonic A2               0.0182  deg               0.0300        0.0600  PASS
    ENCODER  encoder backlash 2h                   0.0603  deg               0.1000        0.2000  PASS
    ENCODER  encoder calibrated residual RMS      0.01261  deg              0.02000       0.05000  PASS
    ENCODER  encoder residual reduction             134.9  x                   20.0          10.0  PASS
    ENCODER  encoder glitches                           0  events                 0             2  PASS
    ENCODER  encoder stuck events                       0  events                 0             0  PASS
    ENCODER  encoder missed counts                      0  counts                 0             0  PASS
    ENCODER  encoder noise bursts                       0  spans                  0             0  PASS
    flagged: accel max scale error 3.099 (WARN); accel max non-orthogonality 0.701 (WARN)

  -- C2b  accel out of tolerance (FAIL) --
    verdict: FAIL   checks 25 (PASS 23 / WARN 0 / FAIL 2)
    GROUP    METRIC                                 VALUE  UNIT                WARN          FAIL  STATUS
    DATA     accel poses collected                      6  of 6                   6             5  PASS
    DATA     accel design condition number           5.66                     30.00        100.00  PASS
    ACCEL    accel bias norm                       0.3382  m/s^2             0.5000        1.0000  PASS
    ACCEL    accel max scale error                  6.499  %                  2.000         5.000  FAIL
    ACCEL    accel max non-orthogonality            1.501  deg                0.500         1.000  FAIL
    ACCEL    accel calibrated residual RMS         0.0202  m/s^2             0.0500        0.1000  PASS
    ACCEL    accel residual reduction               26.70  x                   6.00          3.00  PASS
    DATA     gyro temperature sweep span             45.0  degC                40.0          25.0  PASS
    GYRO     gyro bias norm at 25 degC            0.00839  rad/s            0.02000       0.05000  PASS
    GYRO     gyro max |k1| sensitivity           2.40e-04  rad/s/degC      5.00e-04      1.50e-03  PASS
    GYRO     gyro uncompensated drift span         0.0172  rad/s             0.0400        0.0800  PASS
    GYRO     gyro compensated residual RMSE      3.00e-04  rad/s           5.00e-04      1.00e-03  PASS
    GYRO     gyro drift reduction                    21.8  x                    6.0           3.0  PASS
    GYRO     gyro cooling out-of-sample RMSE     3.00e-04  rad/s           6.00e-04      1.20e-03  PASS
    DATA     encoder sweep span                     350.0  deg                340.0         300.0  PASS
    ENCODER  encoder home offset |a0|               1.700  deg                3.000         8.000  PASS
    ENCODER  encoder 1st harmonic A1               0.0500  deg               0.0800        0.1500  PASS
    ENCODER  encoder 2nd harmonic A2               0.0182  deg               0.0300        0.0600  PASS
    ENCODER  encoder backlash 2h                   0.0603  deg               0.1000        0.2000  PASS
    ENCODER  encoder calibrated residual RMS      0.01261  deg              0.02000       0.05000  PASS
    ENCODER  encoder residual reduction             134.9  x                   20.0          10.0  PASS
    ENCODER  encoder glitches                           0  events                 0             2  PASS
    ENCODER  encoder stuck events                       0  events                 0             0  PASS
    ENCODER  encoder missed counts                      0  counts                 0             0  PASS
    ENCODER  encoder noise bursts                       0  spans                  0             0  PASS
    flagged: accel max scale error 6.499 (FAIL); accel max non-orthogonality 1.501 (FAIL)

  -- C3  gyro excessive temperature drift (FAIL) --
    verdict: FAIL   checks 25 (PASS 21 / WARN 0 / FAIL 4)
    GROUP    METRIC                                 VALUE  UNIT                WARN          FAIL  STATUS
    DATA     accel poses collected                      6  of 6                   6             5  PASS
    DATA     accel design condition number           5.66                     30.00        100.00  PASS
    ACCEL    accel bias norm                       0.3382  m/s^2             0.5000        1.0000  PASS
    ACCEL    accel max scale error                  1.202  %                  2.000         5.000  PASS
    ACCEL    accel max non-orthogonality            0.341  deg                0.500         1.000  PASS
    ACCEL    accel calibrated residual RMS         0.0202  m/s^2             0.0500        0.1000  PASS
    ACCEL    accel residual reduction               11.08  x                   6.00          3.00  PASS
    DATA     gyro temperature sweep span             45.0  degC                40.0          25.0  PASS
    GYRO     gyro bias norm at 25 degC            0.00839  rad/s            0.02000       0.05000  PASS
    GYRO     gyro max |k1| sensitivity           1.92e-03  rad/s/degC      5.00e-04      1.50e-03  FAIL
    GYRO     gyro uncompensated drift span         0.1095  rad/s             0.0400        0.0800  FAIL
    GYRO     gyro compensated residual RMSE      1.20e-03  rad/s           5.00e-04      1.00e-03  FAIL
    GYRO     gyro drift reduction                    32.8  x                    6.0           3.0  PASS
    GYRO     gyro cooling out-of-sample RMSE     2.52e-03  rad/s           6.00e-04      1.20e-03  FAIL
    DATA     encoder sweep span                     350.0  deg                340.0         300.0  PASS
    ENCODER  encoder home offset |a0|               1.700  deg                3.000         8.000  PASS
    ENCODER  encoder 1st harmonic A1               0.0500  deg               0.0800        0.1500  PASS
    ENCODER  encoder 2nd harmonic A2               0.0182  deg               0.0300        0.0600  PASS
    ENCODER  encoder backlash 2h                   0.0603  deg               0.1000        0.2000  PASS
    ENCODER  encoder calibrated residual RMS      0.01261  deg              0.02000       0.05000  PASS
    ENCODER  encoder residual reduction             134.9  x                   20.0          10.0  PASS
    ENCODER  encoder glitches                           0  events                 0             2  PASS
    ENCODER  encoder stuck events                       0  events                 0             0  PASS
    ENCODER  encoder missed counts                      0  counts                 0             0  PASS
    ENCODER  encoder noise bursts                       0  spans                  0             0  PASS
    flagged: gyro max |k1| sensitivity 1.92e-03 (FAIL); gyro uncompensated drift span 0.1095 (FAIL); gyro compensated residual RMSE 1.20e-03 (FAIL); gyro cooling out-of-sample RMSE 2.52e-03 (FAIL)

  -- C4  worn encoder: eccentricity / backlash (FAIL) --
    verdict: FAIL   checks 25 (PASS 19 / WARN 1 / FAIL 5)
    GROUP    METRIC                                 VALUE  UNIT                WARN          FAIL  STATUS
    DATA     accel poses collected                      6  of 6                   6             5  PASS
    DATA     accel design condition number           5.66                     30.00        100.00  PASS
    ACCEL    accel bias norm                       0.3382  m/s^2             0.5000        1.0000  PASS
    ACCEL    accel max scale error                  1.202  %                  2.000         5.000  PASS
    ACCEL    accel max non-orthogonality            0.341  deg                0.500         1.000  PASS
    ACCEL    accel calibrated residual RMS         0.0202  m/s^2             0.0500        0.1000  PASS
    ACCEL    accel residual reduction               11.08  x                   6.00          3.00  PASS
    DATA     gyro temperature sweep span             45.0  degC                40.0          25.0  PASS
    GYRO     gyro bias norm at 25 degC            0.00839  rad/s            0.02000       0.05000  PASS
    GYRO     gyro max |k1| sensitivity           2.40e-04  rad/s/degC      5.00e-04      1.50e-03  PASS
    GYRO     gyro uncompensated drift span         0.0172  rad/s             0.0400        0.0800  PASS
    GYRO     gyro compensated residual RMSE      3.00e-04  rad/s           5.00e-04      1.00e-03  PASS
    GYRO     gyro drift reduction                    21.8  x                    6.0           3.0  PASS
    GYRO     gyro cooling out-of-sample RMSE     3.00e-04  rad/s           6.00e-04      1.20e-03  PASS
    DATA     encoder sweep span                     350.0  deg                340.0         300.0  PASS
    ENCODER  encoder home offset |a0|               2.400  deg                3.000         8.000  PASS
    ENCODER  encoder 1st harmonic A1               0.1799  deg               0.0800        0.1500  FAIL
    ENCODER  encoder 2nd harmonic A2               0.0451  deg               0.0300        0.0600  WARN
    ENCODER  encoder backlash 2h                   0.2400  deg               0.1000        0.2000  FAIL
    ENCODER  encoder calibrated residual RMS      0.01259  deg              0.02000       0.05000  PASS
    ENCODER  encoder residual reduction             191.3  x                   20.0          10.0  PASS
    ENCODER  encoder glitches                           3  events                 0             2  FAIL
    ENCODER  encoder stuck events                       1  events                 0             0  FAIL
    ENCODER  encoder missed counts                      5  counts                 0             0  FAIL
    ENCODER  encoder noise bursts                       0  spans                  0             0  PASS
    flagged: encoder 1st harmonic A1 0.1799 (FAIL); encoder 2nd harmonic A2 0.0451 (WARN); encoder backlash 2h 0.2400 (FAIL); encoder glitches 3 (FAIL); encoder stuck events 1 (FAIL); encoder missed counts 5 (FAIL)

  -- C5  incomplete six-position capture (REJECTED) --
    verdict: FAIL   checks 20 (PASS 18 / WARN 0 / FAIL 2)
    GROUP    METRIC                                 VALUE  UNIT                WARN          FAIL  STATUS
    DATA     accel poses collected                      4  of 6                   6             5  FAIL
    DATA     accel design condition number            inf                     30.00        100.00  FAIL
    DATA     gyro temperature sweep span             45.0  degC                40.0          25.0  PASS
    GYRO     gyro bias norm at 25 degC            0.00839  rad/s            0.02000       0.05000  PASS
    GYRO     gyro max |k1| sensitivity           2.40e-04  rad/s/degC      5.00e-04      1.50e-03  PASS
    GYRO     gyro uncompensated drift span         0.0172  rad/s             0.0400        0.0800  PASS
    GYRO     gyro compensated residual RMSE      3.00e-04  rad/s           5.00e-04      1.00e-03  PASS
    GYRO     gyro drift reduction                    21.8  x                    6.0           3.0  PASS
    GYRO     gyro cooling out-of-sample RMSE     3.00e-04  rad/s           6.00e-04      1.20e-03  PASS
    DATA     encoder sweep span                     350.0  deg                340.0         300.0  PASS
    ENCODER  encoder home offset |a0|               1.700  deg                3.000         8.000  PASS
    ENCODER  encoder 1st harmonic A1               0.0500  deg               0.0800        0.1500  PASS
    ENCODER  encoder 2nd harmonic A2               0.0182  deg               0.0300        0.0600  PASS
    ENCODER  encoder backlash 2h                   0.0603  deg               0.1000        0.2000  PASS
    ENCODER  encoder calibrated residual RMS      0.01261  deg              0.02000       0.05000  PASS
    ENCODER  encoder residual reduction             134.9  x                   20.0          10.0  PASS
    ENCODER  encoder glitches                           0  events                 0             2  PASS
    ENCODER  encoder stuck events                       0  events                 0             0  PASS
    ENCODER  encoder missed counts                      0  counts                 0             0  PASS
    ENCODER  encoder noise bursts                       0  spans                  0             0  PASS
    NOTE: ACCEL: calibration REJECTED - six-position design has rank 3 of 4 (missing poses: +Z, -Z); repeat the six-position capture
    flagged: accel poses collected 4 (FAIL); accel design condition number inf (FAIL)

==============================================================================
[6] Field summary - commissioning outcomes across the scenarios
==============================================================================
    scenario                                       verdict   P/W/F      headline
    C1 nominal unit (healthy sensors)               PASS     25/0/0    all 25 checks within their WARN limits
    C2a accel scale / non-orthogonality (WARN)      WARN     23/2/0    accel max scale error WARN, accel max non-orthogonality WARN
    C2b accel out of tolerance (FAIL)               FAIL     23/0/2    accel max scale error FAIL, accel max non-orthogonality FAIL
    C3 gyro excessive temperature drift (FAIL)      FAIL     21/0/4    gyro max |k1| sensitivity FAIL, gyro uncompensated drift span FAIL, gyro compensated residual RMSE FAIL (+1 more)
    C4 worn encoder: eccentricity / backlash (FAIL)  FAIL     19/1/5    encoder 1st harmonic A1 FAIL, encoder 2nd harmonic A2 WARN, encoder backlash 2h FAIL (+3 more)
    C5 incomplete six-position capture (REJECTED)   FAIL     18/0/2    accel poses collected FAIL, accel design condition number FAIL

    total verification checks : 84

    ALL ASSERTIONS PASSED

==============================================================================
End of report
==============================================================================
```

---

## What Is Checked

Every check calls `check(condition, message)`, which counts the verification
step and raises `AssertionError` on failure (84 checks in total):

* **Section [1] accelerometer (15 checks).** Six-position design has full
  rank 4 and condition number `g / sqrt(3)`; least squares equals the
  closed-form six-position arithmetic to 1e-12; noiseless data recovers `M`
  and `b` exactly; least squares on the 3 000 raw samples equals least
  squares on the six pose means; noisy fit recovers `M` to 5e-4, bias to
  5e-3 m/s^2, scales to 5e-4 and inter-axis angles to 0.01 deg; the
  uncalibrated residual is above 0.1 m/s^2 and the calibrated one below
  0.03 m/s^2 with a gain above 5x and within 10 % of the noise sigma;
  `M M^-1 = I` to 1e-12; calibrated specific force on an arbitrary gravity
  direction matches the truth to 1e-3 m/s^2.
* **Section [2] gyroscope (12 checks).** b0, k1 and k2 recovered to 5e-5
  rad/s, 2e-6 rad/s/degC and 1.5e-7 rad/s/degC^2; the quadratic residual
  sits on the noise floor (within 8 %); the linear model leaves more than
  2x and the constant model more than 5x that residual; the quadratic model
  shrinks the drift span by more than 10x; the heating-fit quadratic model
  predicts the cooling branch to the noise floor (within 15 %) while the
  linear model is more than 2x worse; corrected ADEV at tau = dt equals the
  noise sigma (within 6 %), its log-log slope is -0.5 +- 0.08, and at
  tau = 10 s the uncompensated Allan deviation is more than 10x the
  corrected one.
* **Section [3] encoder (29 checks).** Quantization-only record recovers
  every coefficient to 1e-5 rad; noisy record to 2e-5 rad (0.001 deg);
  A1 and backlash to 0.001 deg; loop width agrees between joint fit,
  separate branch fits (1e-4 deg) and paired samples (5e-4 deg); calibrated
  residual matches `sqrt(noise^2 + LSB^2/12)` within 5 % and the reduction
  is over 100x; the robust sigma matches the residual RMS within 10 %;
  dropping the second harmonic leaves > 1.4x and dropping the backlash
  term > 2x the residual; the fixed-point inverse round trip is below
  1e-12 rad; clean record: zero glitches / stuck runs / steps / noise
  spans; fault record A: exactly 3 glitches, the stuck run at tick 7000,
  both missed-count steps as -3 and -2 counts, 5 missed counts in total,
  change points exactly at the injected ticks, a0 recovered to 0.002 deg
  after the de-stepped refit and no false noise alarm; fault record B: one
  noise span covering the burst and no false glitch or step.
* **Section [5] commissioning scenarios (28 checks).** C1 verdict PASS with
  every check PASS; C2a verdict WARN with exactly the scale and
  non-orthogonality rows WARN and no FAIL, calibration residual still PASS;
  C2b verdict FAIL with scale and non-orthogonality FAIL; C3 verdict FAIL
  with uncompensated drift span, k1, compensated residual RMSE and cooling
  out-of-sample RMSE FAIL while the room-temperature bias and the other
  subsystems still PASS; C4 verdict FAIL with eccentricity, backlash,
  glitches, stuck and missed counts FAIL, second harmonic WARN, residual
  and reduction still PASS, 5 missed counts and the de-stepped refit
  recovering a0; C5 verdict FAIL, calibration rejected (no accelerometer
  parameters), rejection note present, data-quality rows FAIL, accelerometer
  metrics omitted while the gyro and encoder checks still PASS.

---

## Limitations and Next Steps

* **Static six-position accelerometer only.** The accelerometer model is
  linear (`M a + b`) and the six poses are exact gravity references; a pose
  fixture that is itself tilted by a fraction of a degree would be absorbed
  into `M` as a non-orthogonality. No scale-factor non-linearity (quadratic
  `a_x |a_x|`), no vibration rectification and no accelerometer temperature
  coefficient are modelled.
* **Gyro model is polynomial in temperature.** The quadratic plus hysteresis
  model fits the sweep used here; a sensor whose drift is dominated by a
  random walk or by rate-dependent terms (g-sensitivity, rate random walk)
  would need a longer record and a stochastic model. The out-of-sample test
  is only heating -> cooling, not a separate run days later.
* **Encoder error model is a truncated Fourier series.** Only the first and
  second harmonics are fitted; higher harmonics, a non-sinusoidal backlash
  dead zone (the reading is assumed to switch branch within one sample) and
  the dependence of backlash on load are not modelled.
* **Anomaly thresholds are fixed design values.** Glitch 8 sigma, stuck 3
  samples, noise window 100 samples at 2x the median, step candidate
  2.2 sigma_u with a 1.2 LSB confirmation window and 40-sample window means.
  The confirmation step is tuned for a sweep of about 2 LSB per sample; a
  slower sweep would need more confirmation samples for the same count
  resolution.
* **Traceable to the bench, not to a national standard.** The "reference
  angle" is the commanded / bench sweep; no autocollimator, no temperature
  chamber calibration certificate and no uncertainty budget are modelled.
* **Next steps** - add a Gauss-Newton norm-constrained refinement of the
  accelerometer fit, a stochastic model for the gyro (Allan-variance
  identification of ARW, bias instability and rate random walk), a load-
  dependent backlash map for the joint, and feeding these calibration
  parameters straight into the Day 3 IMU filter and the Day 6..9 joint
  controller.

---

## References

* IEEE Std 1293-2018, "IEEE Standard for a Linear, Single-Axis Accelerometer" -
  terminology for bias, scale factor and cross-axis sensitivity.
* Titterton, D. & Weston, J., "Strapdown Inertial Navigation Technology",
  2nd ed., IET, 2004, ch. 4 and 12 - accelerometer and gyroscope calibration,
  the six-position test and temperature modelling.
* IEEE Std 952-1997, "IEEE Standard Specification Format Guide and Test
  Procedure for Single-Axis Interferometric Fiber Optic Gyros" - Allan
  variance and angle random walk definitions.
* Allan, D. W., "Statistics of atomic frequency standards", Proc. IEEE 54(2),
  1966; IEEE Std 1139-2008 - overlapping Allan deviation.
* ASME B89.3.4, "Axes of Rotation: Methods for Specifying and Testing" -
  rotary axis calibration, encoder eccentricity and backlash.
* Armstrong-Helouvry, B., Dupont, P. & Canudas de Wit, C., "A survey of
  models, analysis tools and compensation methods for the control of
  machines with friction", Automatica 30(7), 1994 - hysteresis / backlash
  at motion reversal.
