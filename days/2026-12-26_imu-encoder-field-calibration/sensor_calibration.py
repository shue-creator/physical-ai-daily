#!/usr/bin/env python3
"""IMU and joint encoder field calibration, bias/scale/non-orthogonality fitting
and commissioning health check.

Day 10 of the physical-AI / humanoid robotics series.  Days 1-9 built the motion
stack, the actuator protection layer, the bus diagnostics layer, the ROS 2-style
middleware and the contact layer.  This day builds the *sensor commissioning*
layer: how a field service engineer (FSE) or field application engineer (FAE)
turns the raw numbers coming out of a humanoid's inertial measurement unit and
joint encoders into calibrated, acceptance-tested channels.

The module models, from first principles and with the standard library only:

1.  Accelerometer six-position static calibration.
      The sensor model is  m = M a + b,  where ``a`` is the true specific
      force in the body frame (m/s^2), ``b`` the three-axis bias, and
      ``M = diag(scale) * U`` a 3x3 matrix whose row i is the scale factor
      of channel i times the unit direction of that sensing axis (so the
      off-diagonal part of ``U`` is the cross-axis non-orthogonality).
      Six static poses with each sensor axis pointing up (+g) and down
      (-g) give eighteen numbers for twelve unknowns; the linear
      least-squares solution is shown to equal the textbook closed-form
      six-position arithmetic
          b_j     = mean over the six poses of m_j(+/-),
          M_j,i   = (m_j(+e_i) - m_j(-e_i)) / (2 g),
      and the calibration residual  | ||a_cal|| - g |  is compared before
      and after (raw norm error vs norm error of M^-1 (m - b)).
      Scale factors, inter-axis angles and bias are recovered against the
      known truth, a design-matrix rank / condition number gate rejects an
      incomplete pose set, and a noiseless round trip is exact.

2.  Gyroscope static bias and temperature drift.
      A rest measurement over a thermal sweep (15 -> 60 -> 15 degC) is
      modelled per axis as
          w_i(T) = b0_i + k1_i (T - T_ref) + k2_i (T - T_ref)^2
                   + h_i * s_T(t) + noise,
      where s_T is the sign of the temperature ramp (a thermal hysteresis
      term).  The least-squares quadratic fit is compared with a linear fit
      and with the single-point room-temperature bias (what a technician
      does by hand), before / after drift RMSE and drift span are measured,
      the fit is validated out of sample on the cooling branch, and an
      overlapping Allan deviation gives the short-term noise index (angle
      random walk) before and after compensation.

3.  Joint encoder field calibration and mechanical health check.
      The encoder error model over one forward and one backward sweep is
          phi = theta + a0 + a1 cos(theta) + b1 sin(theta)
                      + a2 cos(2 theta) + b2 sin(2 theta) + h * sgn(d theta/dt),
      i.e. a home index offset a0, a first-harmonic term (code disk / magnet
      eccentricity, amplitude A1 and equivalent eccentricity A1 * r), a
      second-harmonic term (read-head / interpolation nonlinearity) and a
      backlash half-width h (hysteresis loop width 2 h between the forward
      and backward branches).  All six coefficients are estimated by linear
      least squares, the inverse mapping is evaluated by fixed-point
      iteration, and the residuals before / after calibration are compared.
      An anomaly detector then looks for single-sample glitches, a stuck
      (frozen) reading, noise bursts, and missed quadrature counts.  A stuck
      run is a stretch of identical readings while the reference keeps moving, a
      glitch is a single-sample outlier, a noise burst raises the rolling
      mean absolute increment, and a missed count is a one-sample outlier in
      the increment residual that is confirmed by the persistent level shift
      between the windows before and after it.  The change is located to
      the sample, reported in encoder counts, added back, and the
      coefficients are refitted on the cleaned record.

4.  Automated commissioning gate and field report.
      Every measured feature is scored against a WARN / FAIL acceptance
      limit (lower-is-better or higher-is-better), an overall verdict is
      the worst status, and a per-scenario field report is printed for a
      healthy unit (PASS), an accelerometer with a scale / non-orthogonality
      excursion (WARN and FAIL units), a gyroscope with excessive temperature
      drift and hysteresis (FAIL), a worn encoder with eccentricity,
      backlash, glitches, a stuck reading and missed counts (FAIL), and an
      incomplete six-position data set that the gate rejects.

Every section ends with checks (``check()`` raises ``AssertionError``): the
script exits 0 and prints the full report only when every check passes, and
the report is byte-for-byte reproducible.

Standard library only (``math``, ``dataclasses``, ``typing``).
Run from the repository root::

    python3 days/2026-12-26_imu-encoder-field-calibration/sensor_calibration.py

References
----------
* IEEE Std 1293-2018, "IEEE Standard for a Linear, Single-Axis Accelerometer".
* Titterton, D. & Weston, J., "Strapdown Inertial Navigation Technology",
  2nd ed., IET, 2004, ch. 4 and 12 (accelerometer and gyroscope calibration,
  six-position test, temperature modelling).
* IEEE Std 952-1997, "IEEE Standard Specification Format Guide and Test
  Procedure for Single-Axis Interferometric Fiber Optic Gyros" (Allan
  variance / angle random walk definitions).
* Allan, D. W., "Statistics of atomic frequency standards", Proc. IEEE 54(2),
  1966; IEEE Std 1139-2008 (overlapping Allan deviation).
* Groover, M. P., "Fundamentals of Modern Manufacturing", ch. on metrology;
  ASME B89.3.4 (rotary axis calibration, encoder eccentricity and backlash).
* Armstrong-Helouvry, B., Dupont, P. & Canudas de Wit, C., "A survey of models,
  analysis tools and compensation methods for the control of machines with
  friction", Automatica 30(7), 1994 (hysteresis / backlash at motion reversal).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

G0 = 9.80665              # m/s^2, standard gravity
EQ = "=" * 78
MASK64 = 0xFFFFFFFFFFFFFFFF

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
# Deterministic noise (stateless hash -> Gaussian by Box-Muller)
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
# Small statistics helpers
# ============================================================================


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def rms(xs: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in xs) / len(xs))


def std(xs: Sequence[float]) -> float:
    m = mean(xs)
    return math.sqrt(sum((v - m) ** 2 for v in xs) / len(xs))


def median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


# ============================================================================
# Dense linear algebra (small matrices; standard library only)
# ============================================================================


def mat_mul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> List[List[float]]:
    n, k, m = len(A), len(B), len(B[0])
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(m)] for i in range(n)]


def mat_vec(A: Sequence[Sequence[float]], v: Sequence[float]) -> List[float]:
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]


def mat_T(A: Sequence[Sequence[float]]) -> List[List[float]]:
    return [list(col) for col in zip(*A)]


def solve_linear(A: Sequence[Sequence[float]], b: Sequence[float]) -> List[float]:
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-300:
            raise ValueError("singular matrix")
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for r in range(col + 1, n):
            f = M[r][col] / pv
            if f != 0.0:
                for c in range(col, n + 1):
                    M[r][c] -= f * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def mat_inv(A: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(A)
    cols = []
    for j in range(n):
        e = [1.0 if i == j else 0.0 for i in range(n)]
        cols.append(solve_linear(A, e))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def sym_eig(A: Sequence[Sequence[float]]) -> List[float]:
    """Eigenvalues (ascending) of a symmetric matrix by cyclic Jacobi rotations."""
    n = len(A)
    a = [list(row) for row in A]
    for _ in range(80):
        off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                off += a[p][q] * a[p][q]
        if off < 1e-30:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) < 1e-300:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * apq)
                t = (1.0 if theta >= 0.0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                app = a[p][p]
                aqq = a[q][q]
                for k in range(n):
                    if k != p and k != q:
                        akp = a[k][p]
                        akq = a[k][q]
                        a[k][p] = a[p][k] = c * akp - s * akq
                        a[k][q] = a[q][k] = s * akp + c * akq
                a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
                a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
                a[p][q] = 0.0
                a[q][p] = 0.0
    return sorted(a[i][i] for i in range(n))


def lstsq(design: Sequence[Sequence[float]], y: Sequence[float]) -> List[float]:
    """Ordinary least squares by the normal equations  (D^T D) p = D^T y."""
    p = len(design[0])
    G = [[0.0] * p for _ in range(p)]
    rhs = [0.0] * p
    for row, yv in zip(design, y):
        for i in range(p):
            ri = row[i]
            if ri == 0.0:
                continue
            rhs[i] += ri * yv
            gi = G[i]
            for j in range(i, p):
                gi[j] += ri * row[j]
    for i in range(p):
        for j in range(i + 1, p):
            G[j][i] = G[i][j]
    return solve_linear(G, rhs)


def design_quality(design: Sequence[Sequence[float]]) -> Tuple[int, float, List[float]]:
    """Rank and 2-norm condition number of a design matrix (via eigenvalues of D^T D)."""
    p = len(design[0])
    G = [[0.0] * p for _ in range(p)]
    for row in design:
        for i in range(p):
            for j in range(p):
                G[i][j] += row[i] * row[j]
    eig = sym_eig(G)
    top = max(eig)
    rank = sum(1 for e in eig if e > 1e-9 * top)
    if rank < p or min(eig) <= 0.0:
        return rank, float("inf"), [math.sqrt(max(e, 0.0)) for e in eig]
    cond = math.sqrt(max(eig) / min(eig))
    return rank, cond, [math.sqrt(e) for e in eig]


# ============================================================================
# Section 1 -- Accelerometer six-position static calibration
# ============================================================================

ACCEL_POSES: Tuple[Tuple[str, Tuple[float, float, float]], ...] = (
    ("+X", (G0, 0.0, 0.0)),
    ("-X", (-G0, 0.0, 0.0)),
    ("+Y", (0.0, G0, 0.0)),
    ("-Y", (0.0, -G0, 0.0)),
    ("+Z", (0.0, 0.0, G0)),
    ("-Z", (0.0, 0.0, -G0)),
)
ACCEL_POSE_TRUE: Dict[str, Tuple[float, float, float]] = dict(ACCEL_POSES)


@dataclass(frozen=True)
class AccelTruth:
    """Physical accelerometer: m = M a + b (an ideal sensor has M = I, b = 0)."""

    M: Tuple[Tuple[float, float, float], ...]
    b: Tuple[float, float, float]

    def measure(self, a: Sequence[float]) -> Tuple[float, float, float]:
        return tuple(  # type: ignore[return-value]
            sum(self.M[i][j] * a[j] for j in range(3)) + self.b[i] for i in range(3)
        )


def build_accel_matrix(scale: Sequence[float], off_xy_deg: float, off_xz_deg: float,
                       off_yz_deg: float) -> Tuple[Tuple[float, float, float], ...]:
    """Build M whose row i is scale_i times the unit direction of sensor axis i.

    The off_* values are the deviations (deg) of the inter-axis angles from
    90 deg:  angle(x, y) = 90 - off_xy,  angle(x, z) = 90 + off_xz,
    angle(y, z) = 90 + off_yz.
    """
    b = math.radians(off_xy_deg)
    ux = (1.0, 0.0, 0.0)
    uy = (math.sin(b), math.cos(b), 0.0)
    ax = -math.sin(math.radians(off_xz_deg))
    az = (-math.sin(math.radians(off_yz_deg)) - math.sin(b) * ax) / math.cos(b)
    nz = math.sqrt(max(1e-12, 1.0 - ax * ax - az * az))
    uz = (ax, az, nz)
    rows = []
    for u, s in zip((ux, uy, uz), scale):
        rows.append(tuple(s * c for c in u))
    return tuple(rows)  # type: ignore[return-value]


def accel_scales(M: Sequence[Sequence[float]]) -> List[float]:
    """Scale factor of each channel = Euclidean norm of the corresponding row."""
    return [math.sqrt(sum(c * c for c in M[i])) for i in range(3)]


def accel_axis_angles_deg(M: Sequence[Sequence[float]]) -> Tuple[float, float, float]:
    """Angles (deg) between the three sensing axes: (xy, xz, yz)."""
    u = []
    for i in range(3):
        n = math.sqrt(sum(c * c for c in M[i]))
        u.append([c / n for c in M[i]])

    def ang(i: int, j: int) -> float:
        d = sum(u[i][k] * u[j][k] for k in range(3))
        return math.degrees(math.acos(_clamp(d, -1.0, 1.0)))

    return ang(0, 1), ang(0, 2), ang(1, 2)


def accel_nonorth_deviation_deg(M: Sequence[Sequence[float]]) -> Tuple[float, float, float]:
    """Signed deviation (deg) of each inter-axis angle from 90 deg: (xy, xz, yz)."""
    a = accel_axis_angles_deg(M)
    return a[0] - 90.0, a[1] - 90.0, a[2] - 90.0


@dataclass
class AccelCalibration:
    """Fitted accelerometer model: a_cal = M^-1 (m - b)."""

    M: List[List[float]]
    b: List[float]
    M_inv: List[List[float]] = field(init=False)

    def __post_init__(self) -> None:
        self.M_inv = mat_inv(self.M)

    def calibrate(self, m: Sequence[float]) -> List[float]:
        d = [m[i] - self.b[i] for i in range(3)]
        return mat_vec(self.M_inv, d)


def simulate_accel_six_position(truth: AccelTruth, pose_names: Sequence[str],
                                n_samples: int, sigma: float, seed: int) -> List[dict]:
    """Record ``n_samples`` readings per static pose: m = M a_true + b + noise."""
    out = []
    for p_idx, name in enumerate(pose_names):
        a_true = ACCEL_POSE_TRUE[name]
        base = truth.measure(a_true)
        samples = []
        for i in range(n_samples):
            samples.append([base[j] + sigma * _gauss(seed, 100 + p_idx, i, j) for j in range(3)])
        out.append({"name": name, "a_true": a_true, "samples": samples})
    return out


def estimate_accel_six_position(pose_records: Sequence[dict]) -> Tuple[AccelCalibration, List[List[float]]]:
    """Linear least-squares fit of m = M a + b from the six-position records."""
    design = []
    y = [[], [], []]
    for rec in pose_records:
        n = len(rec["samples"])
        for j in range(3):
            y[j].append(sum(s[j] for s in rec["samples"]) / n)
        a = rec["a_true"]
        design.append([a[0], a[1], a[2], 1.0])
    M = [[0.0] * 3 for _ in range(3)]
    b = [0.0] * 3
    for j in range(3):
        x = lstsq(design, y[j])
        M[j] = x[:3]
        b[j] = x[3]
    return AccelCalibration(M, b), design


def accel_closed_form(pose_records: Sequence[dict]) -> Tuple[List[List[float]], List[float]]:
    """Textbook six-position arithmetic: b = mean of six means, M_j,i from +/- pairs."""
    means: Dict[str, List[float]] = {}
    for rec in pose_records:
        n = len(rec["samples"])
        means[rec["name"]] = [sum(s[j] for s in rec["samples"]) / n for j in range(3)]
    axes = ("X", "Y", "Z")
    M = [[0.0] * 3 for _ in range(3)]
    b = [0.0] * 3
    for j in range(3):
        b[j] = sum(means[p][j] for p, _ in ACCEL_POSES) / 6.0
        for i, ax in enumerate(axes):
            M[j][i] = (means["+" + ax][j] - means["-" + ax][j]) / (2.0 * G0)
    return M, b


# Nominal unit used in section [1] and as scenario C1 truth.
ACCEL_TRUTH_NOMINAL = AccelTruth(
    M=build_accel_matrix((0.988, 1.012, 0.991), 0.22, 0.34, 0.19),
    b=(0.185, -0.262, 0.108),
)


def _accel_residual(record: dict, calibrate) -> Tuple[float, float]:
    """Mean and RMS of ||a_cal|| - g for one pose record."""
    res = []
    for s in record["samples"]:
        a = calibrate(s)
        res.append(math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) - G0)
    return mean(res), rms(res)


def section_accel_calibration() -> None:
    section(1, "Accelerometer six-position static calibration (m = M a + b)")

    truth = ACCEL_TRUTH_NOMINAL
    n_samples = 500
    sigma = 0.020
    seed = 20261226
    pose_names = [name for name, _ in ACCEL_POSES]

    sc = accel_scales(truth.M)
    dev = accel_nonorth_deviation_deg(truth.M)
    bnorm = math.sqrt(sum(c * c for c in truth.b))

    subsection("synthetic accelerometer: scale i x axis direction i (row i of M)")
    print("    M_true:")
    for i in range(3):
        print("      [%s]" % "  ".join("%+9.6f" % c for c in truth.M[i]))
    print("    scale factors            : %.4f  %.4f  %.4f   (error %+.2f %%  %+.2f %%  %+.2f %%)"
          % (sc[0], sc[1], sc[2], 100 * (sc[0] - 1), 100 * (sc[1] - 1), 100 * (sc[2] - 1)))
    print("    non-orthogonality (deg)  : xy %+.3f   xz %+.3f   yz %+.3f   (deviation from 90 deg)"
          % (dev[0], dev[1], dev[2]))
    print("    bias (m/s^2)             : %+.4f  %+.4f  %+.4f   |b| = %.4f m/s^2"
          % (truth.b[0], truth.b[1], truth.b[2], bnorm))

    # noiseless six-position record: the LS solution must equal the closed form
    rec_exact = simulate_accel_six_position(truth, pose_names, 1, 0.0, seed)
    cal_exact, design = estimate_accel_six_position(rec_exact)
    M_cf, b_cf = accel_closed_form(rec_exact)
    rank, cond, svals = design_quality(design)

    dM_cf = max(abs(cal_exact.M[i][j] - M_cf[i][j]) for i in range(3) for j in range(3))
    db_cf = max(abs(cal_exact.b[i] - b_cf[i]) for i in range(3))
    dM_ex = max(abs(cal_exact.M[i][j] - truth.M[i][j]) for i in range(3) for j in range(3))
    db_ex = max(abs(cal_exact.b[i] - truth.b[i]) for i in range(3))

    subsection("six-position design matrix D (6 x 4: [a_x, a_y, a_z, 1])")
    print("    singular values : %s"
          % "  ".join("%.4f" % s for s in svals))
    print("    rank : %d of 4      condition number : %.3f" % (rank, cond))
    print("    noiseless: ||M_LS - M_closed_form||_max = %.3e   ||b_LS - b_closed_form||_max = %.3e"
          % (dM_cf, db_cf))
    print("    noiseless: ||M_LS - M_true||_max = %.3e          ||b_LS - b_true||_max = %.3e"
          % (dM_ex, db_ex))

    check(rank == 4, "six-position design matrix has full column rank 4")
    check(abs(cond - G0 / math.sqrt(3.0)) < 1e-9,
          "design condition number equals g / sqrt(3) for the ideal +/- axis design")
    check(dM_cf < 1e-12 and db_cf < 1e-12,
          "least squares equals the closed-form six-position arithmetic")
    check(dM_ex < 1e-12 and db_ex < 1e-12,
          "noiseless six-position data recovers M and b exactly")

    # noisy record
    rec = simulate_accel_six_position(truth, pose_names, n_samples, sigma, seed)
    cal, _ = estimate_accel_six_position(rec)

    # cross-check: LS on all 6 x 500 samples equals LS on the six pose means
    design_all = []
    y_all = [[], [], []]
    for rc in rec:
        for s in rc["samples"]:
            design_all.append([rc["a_true"][0], rc["a_true"][1], rc["a_true"][2], 1.0])
            for j in range(3):
                y_all[j].append(s[j])
    M_all = [[0.0] * 3 for _ in range(3)]
    b_all = [0.0] * 3
    for j in range(3):
        x = lstsq(design_all, y_all[j])
        M_all[j] = x[:3]
        b_all[j] = x[3]
    d_all = max(abs(M_all[i][j] - cal.M[i][j]) for i in range(3) for j in range(3))
    d_all = max(d_all, max(abs(b_all[i] - cal.b[i]) for i in range(3)))
    check(d_all < 1e-12, "LS on 3,000 raw samples equals LS on the six pose means")

    sc_hat = accel_scales(cal.M)
    dev_hat = accel_nonorth_deviation_deg(cal.M)
    bnorm_hat = math.sqrt(sum(c * c for c in cal.b))
    dM = max(abs(cal.M[i][j] - truth.M[i][j]) for i in range(3) for j in range(3))
    db = max(abs(cal.b[i] - truth.b[i]) for i in range(3))

    subsection("noisy six-position record: %d samples per pose, sigma = %.3f m/s^2 (seed %d)"
               % (n_samples, sigma, seed))
    print("    parameter                   true        estimate      error")
    for i, ax in enumerate("xyz"):
        print("    bias b_%s (m/s^2)         %+9.4f    %+9.4f    %+9.4f"
              % (ax, truth.b[i], cal.b[i], cal.b[i] - truth.b[i]))
    print("    bias norm |b| (m/s^2)      %9.4f    %9.4f    %+9.4f"
          % (bnorm, bnorm_hat, bnorm_hat - bnorm))
    for i, ax in enumerate("xyz"):
        print("    scale s_%s                 %9.5f    %9.5f    %+9.5f"
              % (ax, sc[i], sc_hat[i], sc_hat[i] - sc[i]))
    for k, label in enumerate(("xy", "xz", "yz")):
        print("    non-orthogonality %s (deg) %+9.4f    %+9.4f    %+9.4f"
              % (label, dev[k], dev_hat[k], dev_hat[k] - dev[k]))
    print("    max |M_hat - M_true| = %.3e      max |b_hat - b_true| = %.3e m/s^2" % (dM, db))

    check(dM < 5e-4, "noisy LS recovers every element of M to better than 5e-4")
    check(db < 5e-3, "noisy LS recovers the bias to better than 5e-3 m/s^2")
    check(max(abs(sc_hat[i] - sc[i]) for i in range(3)) < 5e-4, "scale factors recovered to 5e-4")
    check(max(abs(dev_hat[k] - dev[k]) for k in range(3)) < 0.01,
          "inter-axis angles recovered to 0.01 deg")

    # residuals before / after calibration
    subsection("residual | ||a_cal|| - g | before vs after calibration (all %d samples)"
               % (len(rec) * n_samples))
    before_all: List[float] = []
    after_all: List[float] = []
    print("    pose   before mean   before RMS   after mean    after RMS   (m/s^2)")
    for rc in rec:
        mb, rb = _accel_residual(rc, lambda s: s)
        ma, ra = _accel_residual(rc, cal.calibrate)
        before_all.extend(
            [math.sqrt(s[0] ** 2 + s[1] ** 2 + s[2] ** 2) - G0 for s in rc["samples"]]
        )
        after_all.extend(
            [math.sqrt(sum(c * c for c in cal.calibrate(s))) - G0 for s in rc["samples"]]
        )
        print("    %-4s   %+10.4f   %10.4f   %+10.4f   %10.4f"
              % (rc["name"], mb, rb, ma, ra))
    rms_before = rms(before_all)
    rms_after = rms(after_all)
    gain = rms_before / rms_after
    print("    overall: before RMS %.4f m/s^2 -> after RMS %.4f m/s^2   reduction %.2f x"
          % (rms_before, rms_after, gain))
    print("    noise-only prediction sqrt(sigma^2) = %.4f m/s^2  (after RMS / sigma = %.3f)"
          % (sigma, rms_after / sigma))

    check(rms_before > 0.1, "uncalibrated norm residual is well above the noise floor")
    check(rms_after < 0.03, "calibrated norm residual is below 0.03 m/s^2")
    check(gain > 5.0, "calibration reduces the norm residual by more than 5x")
    check(abs(rms_after / sigma - 1.0) < 0.1,
          "calibrated residual reaches the sensor noise floor (within 10 % of sigma)")

    # inverse consistency and an arbitrary gravity direction
    I3 = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    prod = mat_mul(cal.M, cal.M_inv)
    dI = max(abs(prod[i][j] - I3[i][j]) for i in range(3) for j in range(3))
    a_true = (3.2, -6.4, 6.8)
    nrm = math.sqrt(sum(c * c for c in a_true))
    a_true = tuple(c * G0 / nrm for c in a_true)
    m_ideal = truth.measure(a_true)
    a_cal = cal.calibrate(m_ideal)
    da = math.sqrt(sum((a_cal[i] - a_true[i]) ** 2 for i in range(3)))
    print()
    print("    max |M_hat M_hat^-1 - I| = %.3e" % dI)
    print("    arbitrary gravity direction: ||a_cal - a_true|| = %.3e m/s^2 (noise-free)" % da)

    check(dI < 1e-12, "M_hat times its inverse is the identity")
    check(da < 1e-3, "calibrated specific force matches truth on an arbitrary direction")


# ============================================================================
# Section 2 -- Gyroscope static bias and temperature drift
# ============================================================================

GYRO_FS = 50.0                          # Hz
GYRO_DT = 1.0 / GYRO_FS                 # s
T_REF_C = 25.0                          # degC, reference temperature
GYRO_BLOCK = 50                         # samples in a 1 s block (drift span)
T_SWEEP_SEGMENTS = (
    (5.0, 15.0, 15.0),
    (50.0, 15.0, 60.0),                 # heating ramp 0.9 degC/s
    (5.0, 60.0, 60.0),
    (50.0, 60.0, 15.0),                 # cooling ramp -0.9 degC/s
    (5.0, 15.0, 15.0),
)
T_SWEEP_LOW = 15.0
T_SWEEP_HIGH = 60.0


@dataclass(frozen=True)
class GyroTruth:
    """Static gyroscope drift model per axis (rad/s, degC)."""

    b0: Tuple[float, float, float]        # bias at T_ref (rad/s)
    k1: Tuple[float, float, float]        # linear temperature coefficient (rad/s/degC)
    k2: Tuple[float, float, float]        # quadratic temperature coefficient (rad/s/degC^2)
    hyst: Tuple[float, float, float]      # thermal hysteresis (rad/s), + on heating, - on cooling
    noise: float                          # white noise sigma per sample (rad/s)


def gyro_temperature_profile() -> Tuple[List[float], List[int]]:
    """Return (temperature degC, ramp sign) samples for the 115 s thermal sweep."""
    total = sum(seg[0] for seg in T_SWEEP_SEGMENTS)
    n = int(round(total * GYRO_FS))
    temps: List[float] = []
    signs: List[int] = []
    for k in range(n):
        t = k * GYRO_DT
        acc = 0.0
        for dur, t0, t1 in T_SWEEP_SEGMENTS:
            if t < acc + dur:
                frac = (t - acc) / dur
                temps.append(t0 + (t1 - t0) * frac)
                signs.append(1 if t1 > t0 else (-1 if t1 < t0 else 0))
                break
            acc += dur
    return temps, signs


def gyro_bias_at(truth: GyroTruth, axis: int, temp_c: float, sign: int) -> float:
    """True static bias on one axis at temperature temp_c and ramp sign."""
    dT = temp_c - T_REF_C
    return (truth.b0[axis] + truth.k1[axis] * dT + truth.k2[axis] * dT * dT
            + truth.hyst[axis] * sign)


def simulate_gyro_sweep(truth: GyroTruth, seed: int) -> Tuple[List[float], List[int], List[List[float]]]:
    """Simulate the three-axis rest record over the thermal sweep."""
    temps, signs = gyro_temperature_profile()
    n = len(temps)
    w = [[0.0] * n for _ in range(3)]
    for i in range(3):
        for k in range(n):
            w[i][k] = gyro_bias_at(truth, i, temps[k], signs[k]) + truth.noise * _gauss(seed, 300 + i, k)
    return temps, signs, w


def gyro_poly_design(temps: Sequence[float], order: int) -> List[List[float]]:
    rows = []
    for T in temps:
        dT = T - T_REF_C
        if order == 1:
            rows.append([1.0, dT])
        else:
            rows.append([1.0, dT, dT * dT])
    return rows


def gyro_poly_eval(coeffs: Sequence[float], temp_c: float) -> float:
    dT = temp_c - T_REF_C
    if len(coeffs) == 2:
        return coeffs[0] + coeffs[1] * dT
    return coeffs[0] + coeffs[1] * dT + coeffs[2] * dT * dT


def allan_deviation(x: Sequence[float], m: int) -> float:
    """Overlapping Allan deviation of a rate record for a cluster size of m samples."""
    n = len(x)
    if n < 2 * m + 1:
        return float("nan")
    cs = [0.0] * (n - m + 1)
    s = sum(x[:m])
    cs[0] = s / m
    for j in range(1, n - m + 1):
        s += x[j + m - 1] - x[j - 1]
        cs[j] = s / m
    cnt = n - 2 * m + 1
    acc = 0.0
    for j in range(cnt):
        d = cs[j + m] - cs[j]
        acc += d * d
    return math.sqrt(acc / (2.0 * cnt))


@dataclass
class GyroAnalysis:
    """Everything the gyro analyser measures on one thermal-sweep record."""

    temps: List[float]
    signs: List[int]
    w: List[List[float]]
    b_rt: List[float]
    coeffs_quad: List[List[float]]
    coeffs_lin: List[List[float]]
    rmse_constant: List[float]
    rmse_linear: List[float]
    rmse_quad: List[float]
    span_before: List[float]
    span_after: List[float]
    oos_constant: float
    oos_linear: float
    oos_quadratic: float
    adev_before: Dict[int, float]
    adev_after: Dict[int, float]


def analyse_gyro(temps: Sequence[float], signs: Sequence[int],
                 w: Sequence[Sequence[float]]) -> GyroAnalysis:
    """Fit constant / linear / quadratic temperature models and score the drift."""
    n = len(temps)
    dT = [T - T_REF_C for T in temps]
    idx_rt = [k for k in range(n) if abs(dT[k]) <= 0.15]
    b_rt = [mean([w[i][k] for k in idx_rt]) for i in range(3)]
    c1 = [lstsq(gyro_poly_design(temps, 1), w[i]) for i in range(3)]
    c2 = [lstsq(gyro_poly_design(temps, 2), w[i]) for i in range(3)]

    rmse_const: List[float] = []
    rmse_lin: List[float] = []
    rmse_quad: List[float] = []
    span_before: List[float] = []
    span_after: List[float] = []
    res_before: List[List[float]] = []
    res_after: List[List[float]] = []
    for i in range(3):
        rb = [w[i][k] - b_rt[i] for k in range(n)]
        rl = [w[i][k] - gyro_poly_eval(c1[i], temps[k]) for k in range(n)]
        rq = [w[i][k] - gyro_poly_eval(c2[i], temps[k]) for k in range(n)]
        res_before.append(rb)
        res_after.append(rq)
        rmse_const.append(rms(rb))
        rmse_lin.append(rms(rl))
        rmse_quad.append(rms(rq))

        def block_span(series: Sequence[float]) -> float:
            blocks = [mean(series[j:j + GYRO_BLOCK]) for j in range(0, n - GYRO_BLOCK + 1, GYRO_BLOCK)]
            return max(blocks) - min(blocks)

        span_before.append(block_span(rb))
        span_after.append(block_span(rq))

    # out-of-sample validation: fit on the heating branch, test on the cooling branch
    heat = [k for k in range(n) if signs[k] > 0]
    cool = [k for k in range(n) if signs[k] < 0]
    t_heat = [temps[k] for k in heat]
    t_cool = [temps[k] for k in cool]
    d_heat = gyro_poly_design(t_heat, 2)
    d_heat1 = gyro_poly_design(t_heat, 1)
    sq_c = sq_l = sq_q = 0.0
    for i in range(3):
        wh = [w[i][k] for k in heat]
        wc = [w[i][k] for k in cool]
        ch2 = lstsq(d_heat, wh)
        ch1 = lstsq(d_heat1, wh)
        bh = mean(wh)
        for kk, T in enumerate(t_cool):
            sq_c += (wc[kk] - bh) ** 2
            sq_l += (wc[kk] - gyro_poly_eval(ch1, T)) ** 2
            sq_q += (wc[kk] - gyro_poly_eval(ch2, T)) ** 2
    cnt = 3 * len(cool)
    oos_c, oos_l, oos_q = math.sqrt(sq_c / cnt), math.sqrt(sq_l / cnt), math.sqrt(sq_q / cnt)

    ms = (1, 5, 25, 125, 500)
    adev_before: Dict[int, float] = {}
    adev_after: Dict[int, float] = {}
    for m in ms:
        adev_before[m] = mean([allan_deviation(res_before[i], m) for i in range(3)])
        adev_after[m] = mean([allan_deviation(res_after[i], m) for i in range(3)])

    return GyroAnalysis(
        temps=list(temps), signs=list(signs), w=[list(r) for r in w], b_rt=b_rt,
        coeffs_quad=c2, coeffs_lin=c1, rmse_constant=rmse_const, rmse_linear=rmse_lin,
        rmse_quad=rmse_quad, span_before=span_before, span_after=span_after,
        oos_constant=oos_c, oos_linear=oos_l, oos_quadratic=oos_q,
        adev_before=adev_before, adev_after=adev_after,
    )


GYRO_TRUTH_NOMINAL = GyroTruth(
    b0=(0.0061, -0.0044, 0.0037),
    k1=(1.8e-4, -2.4e-4, 1.1e-4),
    k2=(8.0e-6, -5.0e-6, 6.0e-6),
    hyst=(0.0, 0.0, 0.0),
    noise=3.0e-4,
)


def section_gyro_temperature() -> None:
    section(2, "Gyroscope static bias and temperature drift (quadratic T model, Allan deviation)")

    truth = GYRO_TRUTH_NOMINAL
    seed = 20261226
    temps, signs, w = simulate_gyro_sweep(truth, seed)
    ga = analyse_gyro(temps, signs, w)
    n = len(temps)
    n_rt = sum(1 for T in temps if abs(T - T_REF_C) <= 0.15)

    subsection("thermal sweep record: %d samples at %.0f Hz (%.0f s), T %g -> %g -> %g degC"
               % (n, GYRO_FS, n * GYRO_DT, T_SWEEP_LOW, T_SWEEP_HIGH, T_SWEEP_LOW))
    print("    T_ref = %.1f degC   room-temperature window (|T - T_ref| <= 0.15 degC): %d samples"
          % (T_REF_C, n_rt))
    print("    white noise sigma = %.1e rad/s per sample   ->  ARW = sigma * sqrt(dt) = %.3e rad/sqrt(s) = %.3f deg/sqrt(h)"
          % (truth.noise, truth.noise * math.sqrt(GYRO_DT),
             truth.noise * math.sqrt(GYRO_DT) * 180.0 / math.pi * 60.0))

    subsection("least-squares temperature coefficients per axis (truth vs quadratic fit)")
    print("    axis  coefficient            true          estimate       error")
    names = ("b0 (rad/s)", "k1 (rad/s/degC)", "k2 (rad/s/degC^2)")
    for i, ax in enumerate("xyz"):
        tv = (truth.b0[i], truth.k1[i], truth.k2[i])
        ev = tuple(ga.coeffs_quad[i])
        for j in range(3):
            print("    %-4s  %-22s %+.4e   %+.4e   %+.2e" % (ax, names[j], tv[j], ev[j], ev[j] - tv[j]))
    max_err = [max(abs(ga.coeffs_quad[i][j] - (truth.b0[i], truth.k1[i], truth.k2[i])[j]) for i in range(3))
               for j in range(3)]
    print("    max |error|: b0 %.2e rad/s   k1 %.2e rad/s/degC   k2 %.2e rad/s/degC^2"
          % (max_err[0], max_err[1], max_err[2]))

    check(max_err[0] < 5e-5, "b0 recovered to 5e-5 rad/s")
    check(max_err[1] < 2e-6, "k1 recovered to 2e-6 rad/s/degC")
    check(max_err[2] < 1.5e-7, "k2 recovered to 1.5e-7 rad/s/degC^2")

    subsection("drift residual RMSE per axis: single-point bias vs linear vs quadratic model")
    print("    axis  constant (25 degC)   linear fit    quadratic fit     (rad/s)")
    for i, ax in enumerate("xyz"):
        print("    %-4s  %14.4e   %10.4e   %13.4e"
              % (ax, ga.rmse_constant[i], ga.rmse_linear[i], ga.rmse_quad[i]))
    rmse_c = math.sqrt(mean([v * v for v in ga.rmse_constant]))
    rmse_l = math.sqrt(mean([v * v for v in ga.rmse_linear]))
    rmse_q = math.sqrt(mean([v * v for v in ga.rmse_quad]))
    print("    all   %14.4e   %10.4e   %13.4e      quadratic / noise = %.3f"
          % (rmse_c, rmse_l, rmse_q, rmse_q / truth.noise))
    print("    compensation gain: %.2f x (constant -> quadratic), %.2f x (linear -> quadratic)"
          % (rmse_c / rmse_q, rmse_l / rmse_q))

    check(abs(rmse_q / truth.noise - 1.0) < 0.08, "quadratic residual reaches the noise floor")
    check(rmse_l > 2.0 * rmse_q, "a linear model leaves more than twice the quadratic residual")
    check(rmse_c > 5.0 * rmse_q, "single-point bias compensation leaves more than 5x the quadratic residual")

    subsection("drift span: max - min of 1 s block means over the sweep (rad/s and deg/s)")
    print("    axis  before (constant removed)   after (quadratic model)   reduction")
    for i, ax in enumerate("xyz"):
        print("    %-4s  %14.4e (%6.3f deg/s)   %14.4e (%6.4f deg/s)   %8.1f x"
              % (ax, ga.span_before[i], math.degrees(ga.span_before[i]),
                 ga.span_after[i], math.degrees(ga.span_after[i]),
                 ga.span_before[i] / ga.span_after[i]))
    span_before_max = max(ga.span_before)
    span_after_max = max(ga.span_after)
    print("    max over axes: before %.4e rad/s (%.3f deg/s) -> after %.4e rad/s (%.4f deg/s), %.1f x"
          % (span_before_max, math.degrees(span_before_max),
             span_after_max, math.degrees(span_after_max), span_before_max / span_after_max))

    check(span_before_max > 10.0 * span_after_max, "quadratic model shrinks the drift span by more than 10x")

    subsection("out-of-sample validation: fit on the heating ramp, score on the cooling ramp")
    print("    cooling-branch RMSE (rad/s):   constant %.4e   linear %.4e   quadratic %.4e"
          % (ga.oos_constant, ga.oos_linear, ga.oos_quadratic))
    print("    quadratic out-of-sample / noise = %.3f" % (ga.oos_quadratic / truth.noise))

    check(abs(ga.oos_quadratic / truth.noise - 1.0) < 0.15,
          "heating-fit quadratic model predicts the cooling branch to the noise floor")
    check(ga.oos_linear > 2.0 * ga.oos_quadratic,
          "heating-fit linear model is more than 2x worse on the cooling branch")

    subsection("overlapping Allan deviation of the corrected rate (mean over 3 axes)")
    print("    tau (s)    m     ADEV before (rad/s)   ADEV after (rad/s)   reduction   sigma/sqrt(m) (rad/s)")
    for m in (1, 5, 25, 125, 500):
        tau = m * GYRO_DT
        pred = truth.noise / math.sqrt(m)
        print("    %7.2f   %4d   %18.4e   %18.4e   %8.1f x   %20.4e"
              % (tau, m, ga.adev_before[m], ga.adev_after[m],
                 ga.adev_before[m] / ga.adev_after[m], pred))
    # log-log slope of the corrected ADEV over m = 1 .. 125 (white noise -> -0.5)
    ms = (1, 5, 25, 125)
    xs = [math.log(m * GYRO_DT) for m in ms]
    ys = [math.log(ga.adev_after[m]) for m in ms]
    xm, ym = mean(xs), mean(ys)
    slope = sum((xs[j] - xm) * (ys[j] - ym) for j in range(len(xs))) / sum((xs[j] - xm) ** 2 for j in range(len(xs)))
    print("    log-log slope of corrected ADEV (tau 0.02 -> 2.5 s): %.4f   (white noise: -0.5)"
          % slope)
    print("    ADEV after at tau = 0.02 s: %.4e rad/s (sigma = %.4e)  -> ARW %.3e rad/sqrt(s)"
          % (ga.adev_after[1], truth.noise, ga.adev_after[1] * math.sqrt(GYRO_DT)))

    check(abs(ga.adev_after[1] / truth.noise - 1.0) < 0.06,
          "ADEV at tau = dt equals the per-sample noise sigma")
    check(abs(slope + 0.5) < 0.08, "corrected ADEV follows the white-noise tau^-0.5 slope")
    check(ga.adev_before[500] > 10.0 * ga.adev_after[500],
          "at tau = 10 s the uncompensated drift exceeds the corrected ADEV by 10x")


# ============================================================================
# Section 3 -- Joint encoder field calibration and mechanical health check
# ============================================================================

ENC_BITS = 14
ENC_COUNTS = 1 << ENC_BITS                         # 16384 counts per revolution
ENC_LSB_RAD = 2.0 * math.pi / ENC_COUNTS           # 3.835e-4 rad
ENC_LSB_DEG = 360.0 / ENC_COUNTS                   # 0.021973 deg
ENC_RADIUS_M = 0.025                               # code disk / magnet read radius (m)
ENC_FS = 500.0                                     # Hz
ENC_DT = 1.0 / ENC_FS
ENC_SWEEP_DEG = 175.0                              # sweep range -175 .. +175 deg
ENC_RATE_DEG = 20.0                                # deg/s
ENC_T_HALF = 2.0 * ENC_SWEEP_DEG / ENC_RATE_DEG    # 17.5 s per leg
ENC_N = int(round(2.0 * ENC_T_HALF * ENC_FS))      # 17500 samples


@dataclass(frozen=True)
class EncoderErrorModel:
    """Encoder error model over a sweep:

        phi = theta + a0 + a1 cos(theta) + b1 sin(theta)
                    + a2 cos(2 theta) + b2 sin(2 theta) + h * sign(d theta/dt)
    """

    a0: float      # home index offset (rad)
    a1: float      # first-harmonic cosine coefficient (rad)
    b1: float      # first-harmonic sine coefficient (rad)
    a2: float      # second-harmonic cosine coefficient (rad)
    b2: float      # second-harmonic sine coefficient (rad)
    h: float       # backlash half-width (rad): +h on the forward branch, -h backward

    def harmonic(self, theta: float) -> float:
        return (self.a1 * math.cos(theta) + self.b1 * math.sin(theta)
                + self.a2 * math.cos(2.0 * theta) + self.b2 * math.sin(2.0 * theta))

    def error(self, theta: float, sign: int) -> float:
        return self.a0 + self.harmonic(theta) + self.h * sign

    def amplitude1(self) -> float:
        return math.hypot(self.a1, self.b1)

    def amplitude2(self) -> float:
        return math.hypot(self.a2, self.b2)

    def phase1_deg(self) -> float:
        return math.degrees(math.atan2(self.b1, self.a1)) % 360.0

    def phase2_deg(self) -> float:
        return math.degrees(math.atan2(self.b2, self.a2)) % 360.0

    def eccentricity_um(self, radius_m: float = ENC_RADIUS_M) -> float:
        """Equivalent read-head eccentricity for the first harmonic: A1 * r."""
        return self.amplitude1() * radius_m * 1e6

    def backlash_rad(self) -> float:
        """Hysteresis loop width between the forward and backward branches: 2 h."""
        return 2.0 * abs(self.h)

    def correct(self, phi: float, sign: int, iterations: int = 6) -> float:
        """Invert the model: measured phi -> calibrated angle theta_hat."""
        th = phi - self.a0 - self.h * sign
        for _ in range(iterations):
            th = phi - self.a0 - self.harmonic(th) - self.h * sign
        return th


def encoder_model_from_deg(a0_deg: float, amp1_deg: float, phase1_deg: float,
                           amp2_deg: float, phase2_deg: float, h_deg: float) -> EncoderErrorModel:
    """Build an EncoderErrorModel from amplitudes / phases expressed in degrees."""
    A1 = math.radians(amp1_deg)
    A2 = math.radians(amp2_deg)
    p1 = math.radians(phase1_deg)
    p2 = math.radians(phase2_deg)
    return EncoderErrorModel(
        a0=math.radians(a0_deg),
        a1=A1 * math.cos(p1), b1=A1 * math.sin(p1),
        a2=A2 * math.cos(p2), b2=A2 * math.sin(p2),
        h=math.radians(h_deg),
    )


def encoder_reference_trajectory() -> Tuple[List[float], List[int]]:
    """Reference angle theta_ref (rad) and motion sign over the forward/backward sweep."""
    theta: List[float] = []
    sign: List[int] = []
    for k in range(ENC_N):
        t = k * ENC_DT
        if t < ENC_T_HALF:
            deg = -ENC_SWEEP_DEG + ENC_RATE_DEG * t
            theta.append(math.radians(deg))
            sign.append(1)
        else:
            deg = ENC_SWEEP_DEG - ENC_RATE_DEG * (t - ENC_T_HALF)
            theta.append(math.radians(deg))
            sign.append(-1)
    return theta, sign


@dataclass(frozen=True)
class EncoderFaults:
    """Faults injected into a health-check record (all optional)."""

    glitches: Tuple[Tuple[int, float], ...] = ()      # (tick, delta in deg), single sample
    stuck: Tuple[Tuple[int, int], ...] = ()            # (first tick, number of samples held)
    steps: Tuple[Tuple[int, int], ...] = ()            # (tick, signed counts added from the tick on)
    noise_burst: Optional[Tuple[int, int, float]] = None   # (start tick, end tick, sigma factor)


def simulate_encoder_sweep(truth: EncoderErrorModel, theta_ref: Sequence[float],
                           sign: Sequence[int], noise_lsb: float, seed: int,
                           faults: Optional[EncoderFaults] = None) -> List[float]:
    """Quantized encoder reading over the sweep, with optional injected faults."""
    n = len(theta_ref)
    faults = faults or EncoderFaults()
    sigma_rad = noise_lsb * ENC_LSB_RAD
    nb = faults.noise_burst
    phi = [0.0] * n
    for k in range(n):
        fac = nb[2] if (nb is not None and nb[0] <= k < nb[1]) else 1.0
        raw = (theta_ref[k] + truth.error(theta_ref[k], sign[k])
               + fac * sigma_rad * _gauss(seed, 900, k))
        phi[k] = round(raw / ENC_LSB_RAD) * ENC_LSB_RAD
    for tick, counts in faults.steps:
        delta = counts * ENC_LSB_RAD
        for k in range(tick, n):
            phi[k] += delta
    for start, length in faults.stuck:
        hold = phi[start - 1]
        for k in range(start, start + length):
            phi[k] = hold
    for tick, deg in faults.glitches:
        phi[tick] += math.radians(deg)
    return phi


def fit_encoder_model(theta_design: Sequence[float], sign: Sequence[int],
                      phi: Sequence[float], mask: Optional[Sequence[bool]] = None) -> EncoderErrorModel:
    """Linear least squares for [a0, a1, b1, a2, b2, h] with y = phi - theta."""
    design = []
    y = []
    for k in range(len(phi)):
        if mask is not None and not mask[k]:
            continue
        th = theta_design[k]
        design.append([1.0, math.cos(th), math.sin(th),
                       math.cos(2.0 * th), math.sin(2.0 * th), float(sign[k])])
        y.append(phi[k] - th)
    p = lstsq(design, y)
    return EncoderErrorModel(a0=p[0], a1=p[1], b1=p[2], a2=p[3], b2=p[4], h=p[5])


def fit_encoder_iterated(phi: Sequence[float], sign: Sequence[int], theta_init: Sequence[float],
                         mask: Optional[Sequence[bool]] = None, iterations: int = 2) -> EncoderErrorModel:
    """LS fit, then re-fit using the corrected angle in the design matrix."""
    model = fit_encoder_model(theta_init, sign, phi, mask)
    for _ in range(iterations):
        n = len(phi)
        theta_hat = []
        for k in range(n):
            if mask is not None and not mask[k]:
                theta_hat.append(theta_init[k])
            else:
                theta_hat.append(model.correct(phi[k], sign[k]))
        model = fit_encoder_model(theta_hat, sign, phi, mask)
    return model


@dataclass(frozen=True)
class AnomalyConfig:
    """Thresholds of the encoder anomaly detector."""

    glitch_sigma: float = 8.0          # single-sample deviation, in residual sigma
    stuck_min_run: int = 3             # consecutive identical readings that count as stuck
    stuck_motion_lsb: float = 1.0      # reference motion per sample required, in LSB
    noise_window: int = 100            # rolling window (samples) of the noise-burst test
    noise_factor: float = 2.0          # rolling mean |delta r| alarm level, x its median
    step_sigma: float = 2.2            # increment-outlier candidate threshold (x sigma of delta r)
    confirm_samples: int = 40          # samples before / after a candidate used to confirm it
    confirm_lsb: float = 1.2           # minimum confirmed level shift (LSB)


def robust_sigma_local(r: Sequence[float], block: int = 250) -> float:
    """Robust sigma of a residual: MAD about the median of each 0.5 s block.

    A level shift (missed counts), a glitch or a short noise burst contaminates
    only a few blocks, so the global median absolute deviation stays at the
    white-noise level.
    """
    devs: List[float] = []
    for s in range(0, len(r), block):
        seg = r[s:s + block]
        med = median(seg)
        devs.extend(abs(x - med) for x in seg)
    return median(devs) / 0.6744897501960817


def detect_encoder_anomalies(theta_ref: Sequence[float], phi: Sequence[float],
                             sign: Sequence[int], model: EncoderErrorModel,
                             cfg: Optional[AnomalyConfig] = None) -> dict:
    """Glitch / stuck / noise-burst / missed-count detection on one encoder record."""
    cfg = cfg or AnomalyConfig()
    n = len(phi)
    theta_hat = [model.correct(phi[k], sign[k]) for k in range(n)]
    r = [theta_hat[k] - theta_ref[k] for k in range(n)]
    sigma = robust_sigma_local(r)
    invalid = [False] * n

    # (1) stuck runs: identical raw reading while the reference keeps moving
    stuck = []
    k = 1
    while k < n:
        if phi[k] == phi[k - 1]:
            j = k
            while j < n and phi[j] == phi[k - 1]:
                j += 1
            run = j - (k - 1)
            moved = abs(theta_ref[j - 1] - theta_ref[k - 1])
            if run >= cfg.stuck_min_run and moved >= cfg.stuck_motion_lsb * ENC_LSB_RAD * (run - 1):
                stuck.append((k, run))
                for t in range(k - 1, j):
                    invalid[t] = True
            k = j
        else:
            k += 1

    # (2) noise bursts: rolling mean of |delta r|.  A level shift (missed counts)
    #     contributes only two large differences, while a noise burst raises the
    #     mean absolute difference over its whole window.
    d_abs = [0.0] * n
    for k in range(1, n):
        if not invalid[k] and not invalid[k - 1]:
            d_abs[k] = abs(r[k] - r[k - 1])
    win = cfg.noise_window
    pref = [0.0] * (n + 1)
    cnt = [0] * (n + 1)
    for k in range(n):
        ok = not invalid[k]
        pref[k + 1] = pref[k] + (d_abs[k] if ok else 0.0)
        cnt[k + 1] = cnt[k] + (1 if ok else 0)
    series = []
    for s in range(0, n - win + 1):
        c = cnt[s + win] - cnt[s]
        if c < win // 2:
            continue
        series.append((s, (pref[s + win] - pref[s]) / c))
    base = median([v for _s, v in series])
    hit_starts = [s for s, v in series if v > cfg.noise_factor * base]
    noise_spans = []
    for s in hit_starts:
        if noise_spans and s <= noise_spans[-1][1]:
            noise_spans[-1][1] = max(noise_spans[-1][1], s + win)
        else:
            noise_spans.append([s, s + win])
    noisy = [False] * n
    for s, e in noise_spans:
        for t in range(s, e):
            noisy[t] = True

    # (3) glitches: single-sample deviation from the local average, outside any
    #     noise burst; adjacent candidates belong to one event and the peak of
    #     |d| is the glitch tick
    cand = []
    for k in range(1, n - 1):
        if invalid[k] or invalid[k - 1] or invalid[k + 1]:
            continue
        if noisy[k] or noisy[k - 1] or noisy[k + 1]:
            continue
        d = r[k] - 0.5 * (r[k - 1] + r[k + 1])
        if abs(d) > cfg.glitch_sigma * sigma:
            cand.append((k, d))
    glitches = []
    i = 0
    while i < len(cand):
        j = i
        while j + 1 < len(cand) and cand[j + 1][0] == cand[j][0] + 1:
            j += 1
        peak_k, peak_d = max(cand[i:j + 1], key=lambda t: abs(t[1]))
        glitches.append((peak_k, peak_d))
        for t in range(cand[i][0] - 1, cand[j][0] + 2):
            invalid[t] = True
        i = j + 1

    # (4) missed counts: a missed quadrature count is a one-sample outlier in the
    #     increment residual  u_k = r_k - r_(k-1).  Every candidate above
    #     step_sigma * sqrt(2) * sigma is confirmed by the persistent level shift
    #     between the samples before and after it (window means); random noise
    #     does not shift the window mean, a real count loss does.
    valid = [not invalid[k] and not noisy[k] for k in range(n)]
    sigma_u = math.sqrt(2.0) * sigma
    cand = []
    for k in range(1, n):
        if not (valid[k] and valid[k - 1]):
            continue
        if sign[k] != sign[k - 1]:
            # a direction reversal switches the backlash branch; not a count loss
            continue
        u = r[k] - r[k - 1]
        if abs(u) > cfg.step_sigma * sigma_u:
            cand.append((k, u))
    steps = []
    used_until = -1
    half_w = cfg.confirm_samples
    for k, u in cand:
        if k <= used_until:
            continue
        before = [r[j] for j in range(max(0, k - half_w), k) if valid[j] and sign[j] == sign[k]]
        after = [r[j] for j in range(k, min(n, k + half_w)) if valid[j] and sign[j] == sign[k]]
        if len(before) < half_w // 2 or len(after) < half_w // 2:
            continue
        mag = mean(after) - mean(before)
        counts = int(round(mag / ENC_LSB_RAD))
        if u * mag > 0.0 and abs(mag) >= cfg.confirm_lsb * ENC_LSB_RAD and counts != 0:
            steps.append((k, counts, mag))
            used_until = k + half_w

    return {
        "sigma": sigma,
        "residual": r,
        "invalid": invalid,
        "glitches": glitches,
        "stuck": stuck,
        "noise_spans": [(s, e - s) for s, e in noise_spans],
        "steps": steps,
        "noisy": noisy,
    }


def apply_step_corrections(phi: Sequence[float], steps: Sequence[Tuple[int, int, float]]) -> List[float]:
    """Add back the missed counts reported by the detector (from each change point on)."""
    out = list(phi)
    for cp, counts, _mag in steps:
        delta = counts * ENC_LSB_RAD
        for j in range(cp, len(out)):
            out[j] -= delta
    return out


@dataclass
class EncoderAnalysis:
    theta_ref: List[float]
    sign: List[int]
    phi: List[float]
    phi_clean: List[float]
    model_pass1: EncoderErrorModel
    model: EncoderErrorModel
    anomalies: dict
    valid: List[bool]
    residual_rms_rad: float
    raw_rms_rad: float
    reduction: float
    loop_width_deg: float
    loop_width_fits_deg: float
    sweep_span_deg: float
    missed_counts: int

    @property
    def amp1_deg(self) -> float:
        return math.degrees(self.model.amplitude1())

    @property
    def amp2_deg(self) -> float:
        return math.degrees(self.model.amplitude2())

    @property
    def backlash_deg(self) -> float:
        return math.degrees(self.model.backlash_rad())

    @property
    def home_offset_deg(self) -> float:
        return math.degrees(self.model.a0)

    @property
    def residual_rms_deg(self) -> float:
        return math.degrees(self.residual_rms_rad)

    @property
    def raw_rms_deg(self) -> float:
        return math.degrees(self.raw_rms_rad)

    @property
    def sigma_res_deg(self) -> float:
        return math.degrees(self.anomalies["sigma"])

    @property
    def n_glitches(self) -> int:
        return len(self.anomalies["glitches"])

    @property
    def n_stuck(self) -> int:
        return len(self.anomalies["stuck"])

    @property
    def n_noise_spans(self) -> int:
        return len(self.anomalies["noise_spans"])


def analyse_encoder(truth: EncoderErrorModel, noise_lsb: float = 0.5, seed: int = 20261226,
                    faults: Optional[EncoderFaults] = None,
                    cfg: Optional[AnomalyConfig] = None) -> EncoderAnalysis:
    """Full encoder pipeline: simulate -> pass-1 fit -> anomalies -> de-step -> refit."""
    theta_ref, sign = encoder_reference_trajectory()
    n = len(theta_ref)
    phi = simulate_encoder_sweep(truth, theta_ref, sign, noise_lsb, seed, faults)
    model1 = fit_encoder_iterated(phi, sign, theta_ref)
    an = detect_encoder_anomalies(theta_ref, phi, sign, model1, cfg)
    phi_clean = apply_step_corrections(phi, an["steps"])
    valid = [not an["invalid"][k] for k in range(n)]
    model = fit_encoder_iterated(phi_clean, sign, theta_ref, mask=valid)

    res = []
    raw = []
    for k in range(n):
        if not valid[k]:
            continue
        th = model.correct(phi_clean[k], sign[k])
        res.append(th - theta_ref[k])
        raw.append(phi_clean[k] - theta_ref[k])
    res_rms = rms(res)
    raw_rms = rms(raw)

    # hysteresis loop width measured directly from paired forward / backward branches
    diffs = []
    step_rad = math.radians(ENC_RATE_DEG) * ENC_DT
    half_n = n // 2
    for k in range(half_n, n):
        # nearest forward sample with the same reference angle
        j = int(round((theta_ref[k] + math.radians(ENC_SWEEP_DEG)) / step_rad))
        if 0 <= j < half_n and abs(theta_ref[j] - theta_ref[k]) < 1.5 * step_rad and valid[j] and valid[k]:
            diffs.append(phi_clean[j] - phi_clean[k])
    loop_width = math.degrees(mean(diffs)) if diffs else float("nan")

    # loop width from separate forward-only and backward-only fits (5-column design)
    branch_const = []
    for branch in (1, -1):
        design = []
        y = []
        for k in range(n):
            if sign[k] != branch or not valid[k]:
                continue
            th = theta_ref[k]
            design.append([1.0, math.cos(th), math.sin(th), math.cos(2.0 * th), math.sin(2.0 * th)])
            y.append(phi_clean[k] - th)
        c = lstsq(design, y)[0]
        branch_const.append(c)
    loop_width_fits = math.degrees(branch_const[0] - branch_const[1])

    missed = -sum(c for _cp, c, _m in an["steps"] if c < 0)
    return EncoderAnalysis(
        theta_ref=theta_ref, sign=sign, phi=phi, phi_clean=phi_clean,
        model_pass1=model1, model=model, anomalies=an, valid=valid,
        residual_rms_rad=res_rms, raw_rms_rad=raw_rms, reduction=raw_rms / res_rms,
        loop_width_deg=loop_width, loop_width_fits_deg=loop_width_fits,
        sweep_span_deg=math.degrees(max(theta_ref) - min(theta_ref)),
        missed_counts=missed,
    )


ENC_TRUTH_NOMINAL = encoder_model_from_deg(
    a0_deg=1.70, amp1_deg=0.050, phase1_deg=50.0, amp2_deg=0.018, phase2_deg=20.0, h_deg=0.030,
)


def section_encoder_calibration() -> None:
    section(3, "Joint encoder field calibration and mechanical health check")

    truth = ENC_TRUTH_NOMINAL
    noise_lsb = 0.5
    seed = 20261226
    theta_ref, sign = encoder_reference_trajectory()
    n = len(theta_ref)

    subsection("encoder error model and sweep (phi = theta + a0 + harmonics + h * direction)")
    print("    resolution %d-bit (%d counts/rev)  LSB %.5f deg (%.3e rad)  read radius %.0f mm"
          % (ENC_BITS, ENC_COUNTS, ENC_LSB_DEG, ENC_LSB_RAD, ENC_RADIUS_M * 1e3))
    print("    sweep -%g -> +%g -> -%g deg at %g deg/s, %g Hz, %d samples (%.1f s)"
          % (ENC_SWEEP_DEG, ENC_SWEEP_DEG, ENC_SWEEP_DEG, ENC_RATE_DEG, ENC_FS, n, n * ENC_DT))
    print("    truth: home offset a0 = %+.4f deg" % math.degrees(truth.a0))
    print("           A1 = %.4f deg (phase %.1f deg) -> eccentricity A1 * r = %.2f um"
          % (math.degrees(truth.amplitude1()), truth.phase1_deg(), truth.eccentricity_um()))
    print("           A2 = %.4f deg (phase %.1f deg)"
          % (math.degrees(truth.amplitude2()), truth.phase2_deg()))
    print("           backlash half-width h = %.4f deg -> loop width 2h = %.4f deg"
          % (math.degrees(truth.h), math.degrees(truth.backlash_rad())))
    expected = math.sqrt((noise_lsb * ENC_LSB_RAD) ** 2 + ENC_LSB_RAD ** 2 / 12.0)
    print("           noise %.1f LSB + %d-bit quantization -> expected residual RMS %.5f deg (%.3e rad)"
          % (noise_lsb, ENC_BITS, math.degrees(expected), expected))

    # noiseless (quantization only) round trip
    phi_q = simulate_encoder_sweep(truth, theta_ref, sign, 0.0, seed)
    m_q = fit_encoder_iterated(phi_q, sign, theta_ref)
    err_q = max(abs(m_q.a0 - truth.a0), abs(m_q.a1 - truth.a1), abs(m_q.b1 - truth.b1),
                abs(m_q.a2 - truth.a2), abs(m_q.b2 - truth.b2), abs(m_q.h - truth.h))

    an = analyse_encoder(truth, noise_lsb, seed)
    m = an.model
    coef_err = [m.a0 - truth.a0, m.a1 - truth.a1, m.b1 - truth.b1,
                m.a2 - truth.a2, m.b2 - truth.b2, m.h - truth.h]

    subsection("least-squares coefficients (deg): truth vs estimate")
    print("    coefficient      true          estimate       error")
    print("    a0            %+10.5f    %+10.5f    %+10.5f"
          % (math.degrees(truth.a0), math.degrees(m.a0), math.degrees(coef_err[0])))
    print("    a1            %+10.5f    %+10.5f    %+10.5f"
          % (math.degrees(truth.a1), math.degrees(m.a1), math.degrees(coef_err[1])))
    print("    b1            %+10.5f    %+10.5f    %+10.5f"
          % (math.degrees(truth.b1), math.degrees(m.b1), math.degrees(coef_err[2])))
    print("    a2            %+10.5f    %+10.5f    %+10.5f"
          % (math.degrees(truth.a2), math.degrees(m.a2), math.degrees(coef_err[3])))
    print("    b2            %+10.5f    %+10.5f    %+10.5f"
          % (math.degrees(truth.b2), math.degrees(m.b2), math.degrees(coef_err[4])))
    print("    h             %+10.5f    %+10.5f    %+10.5f"
          % (math.degrees(truth.h), math.degrees(m.h), math.degrees(coef_err[5])))
    print("    noiseless (quantization only): max |coefficient error| = %.2e rad" % err_q)
    print("    A1 %.5f deg (eccentricity %.2f um)   A2 %.5f deg   backlash 2h %.5f deg"
          % (an.amp1_deg, m.eccentricity_um(), an.amp2_deg, an.backlash_deg))
    print("    phase1 %.2f deg   phase2 %.2f deg" % (m.phase1_deg(), m.phase2_deg()))

    check(err_q < 1e-5, "quantization-only record recovers every coefficient to 1e-5 rad")
    check(max(abs(c) for c in coef_err) < 2e-5,
          "noisy record recovers every coefficient to 0.001 deg (2e-5 rad)")
    check(abs(an.amp1_deg - math.degrees(truth.amplitude1())) < 0.001,
          "first-harmonic amplitude recovered to 0.001 deg")
    check(abs(an.backlash_deg - math.degrees(truth.backlash_rad())) < 0.001,
          "backlash loop width recovered to 0.001 deg")

    subsection("hysteresis loop: joint fit vs separate branches vs paired samples")
    print("    loop width from joint fit 2h                : %.5f deg" % an.backlash_deg)
    print("    loop width from forward / backward branch fits: %.5f deg" % an.loop_width_fits_deg)
    print("    loop width from paired forward-backward samples (mean): %.5f deg" % an.loop_width_deg)
    check(abs(an.loop_width_fits_deg - an.backlash_deg) < 1e-4,
          "separate forward/backward fits agree with the joint backlash coefficient")
    check(abs(an.loop_width_deg - an.backlash_deg) < 5e-4,
          "paired branch samples give the same hysteresis loop width")

    subsection("residual theta_hat - theta_ref before vs after calibration")
    print("    raw reading residual RMS          : %.5f deg  (dominated by the %.3f deg home offset)"
          % (an.raw_rms_deg, abs(an.home_offset_deg)))
    print("    calibrated residual RMS           : %.5f deg  (%.3e rad)" % (an.residual_rms_deg, an.residual_rms_rad))
    print("    prediction sqrt(noise^2 + LSB^2/12): %.5f deg" % math.degrees(expected))
    print("    reduction                         : %.1f x" % an.reduction)
    print("    robust residual sigma             : %.5f deg   (residual RMS / sigma = %.3f)"
          % (an.sigma_res_deg, an.residual_rms_deg / an.sigma_res_deg))

    check(abs(an.residual_rms_deg / math.degrees(expected) - 1.0) < 0.05,
          "calibrated residual RMS matches the noise + quantization prediction")
    check(an.reduction > 100.0, "calibration reduces the encoder residual by more than 100x")
    check(abs(an.sigma_res_deg / an.residual_rms_deg - 1.0) < 0.1,
          "robust sigma of the residual matches its RMS (white, no outliers)")

    # harmonic-order contribution: what each term explains
    def residual_of_model(cols: Sequence[int]) -> float:
        design = []
        y = []
        for k in range(0, n, 5):                        # every 5th sample is plenty here
            th = theta_ref[k]
            full = [1.0, math.cos(th), math.sin(th), math.cos(2 * th), math.sin(2 * th), float(sign[k])]
            design.append([full[c] for c in cols])
            y.append(an.phi[k] - th)
        p = lstsq(design, y)
        res = [y[i] - sum(design[i][j] * p[j] for j in range(len(p))) for i in range(len(y))]
        return math.degrees(rms(res))

    r_c0 = residual_of_model([0])
    r_c1 = residual_of_model([0, 1, 2])
    r_c1b = residual_of_model([0, 1, 2, 5])
    r_c2 = residual_of_model([0, 1, 2, 3, 4])
    r_full = an.residual_rms_deg
    print()
    print("    model terms included                    residual RMS (deg)")
    print("    offset only                             %10.5f" % r_c0)
    print("    offset + 1st harmonic                  %10.5f" % r_c1)
    print("    offset + 1st harmonic + backlash       %10.5f" % r_c1b)
    print("    offset + 1st + 2nd harmonic (no hyst.) %10.5f" % r_c2)
    print("    offset + 1st + 2nd harmonic + backlash %10.5f" % r_full)

    check(r_c1 > 1.4 * r_full, "dropping the second harmonic leaves more than 1.4x the residual")
    check(r_c2 > 2.0 * r_full, "dropping the backlash term leaves more than 2x the residual")
    check(r_c1b > 1.25 * r_full, "dropping the second harmonic (with backlash kept) leaves more residual")

    # fixed-point inverse round trip
    worst = 0.0
    for k in range(0, n, 97):
        th = theta_ref[k]
        phi_ideal = th + truth.error(th, sign[k])
        back = truth.correct(phi_ideal, sign[k], iterations=12)
        worst = max(worst, abs(back - th))
    print()
    print("    fixed-point inverse round trip max error : %.2e rad" % worst)
    check(worst < 1e-12, "the fixed-point inverse reproduces the true angle to 1e-12 rad")

    # ---------------- anomaly detection ----------------
    subsection("anomaly detection (glitch / stuck / noise burst / missed counts)")
    a_clean = an.anomalies
    print("    clean record (%d samples): glitches %d, stuck %d, missed-count steps %d, noise spans %d"
          % (n, len(a_clean["glitches"]), len(a_clean["stuck"]), len(a_clean["steps"]),
             len(a_clean["noise_spans"])))
    check(len(a_clean["glitches"]) == 0, "clean record: no glitch flagged")
    check(len(a_clean["stuck"]) == 0, "clean record: no stuck run flagged")
    check(len(a_clean["steps"]) == 0, "clean record: no missed-count step flagged")
    check(len(a_clean["noise_spans"]) == 0, "clean record: no noise burst flagged")

    faults_a = EncoderFaults(
        glitches=((4000, 0.35), (11000, -0.28), (14500, 0.50)),
        stuck=((7000, 8),),
        steps=((9000, -3), (12500, -2)),
    )
    an_a = analyse_encoder(truth, noise_lsb, seed, faults_a)
    print()
    print("    fault record A: 3 glitches (+0.35/-0.28/+0.50 deg), 1 stuck run (8 samples at tick 7000),")
    print("                    2 missed-count steps (-3 counts at tick 9000, -2 counts at tick 12500)")
    print("    detected glitches : %s" % ", ".join(
        "tick %d (d = %+.4f deg)" % (t, math.degrees(d)) for t, d in an_a.anomalies["glitches"]))
    print("    detected stuck    : %s" % ", ".join(
        "tick %d, %d samples" % (t, r) for t, r in an_a.anomalies["stuck"]))
    print("    detected steps    : %s" % ", ".join(
        "tick %d, %+d counts" % (cp, c) for cp, c, _m in an_a.anomalies["steps"]))
    print("    missed counts total: %d   noise spans %d" % (an_a.missed_counts, an_a.n_noise_spans))
    print("    after de-stepping and refit: |a0 err| %.5f deg, |A1 err| %.5f deg, |2h err| %.5f deg"
          % (abs(math.degrees(an_a.model.a0 - truth.a0)),
             abs(an_a.amp1_deg - math.degrees(truth.amplitude1())),
             abs(an_a.backlash_deg - math.degrees(truth.backlash_rad()))))

    check(len(an_a.anomalies["glitches"]) == 3, "fault record A: all 3 glitches detected")
    check(len(an_a.anomalies["stuck"]) == 1 and an_a.anomalies["stuck"][0][0] == 7000,
          "fault record A: the stuck run is detected at its start tick")
    check(len(an_a.anomalies["steps"]) == 2, "fault record A: both missed-count steps detected")
    check([c for _cp, c, _m in an_a.anomalies["steps"]] == [-3, -2],
          "fault record A: step magnitudes reported as -3 and -2 counts")
    check(an_a.missed_counts == 5, "fault record A: 5 missed counts in total")
    lat = [an_a.anomalies["steps"][0][0] - 9000, an_a.anomalies["steps"][1][0] - 12500]
    print("    change-point error vs injection: %+d, %+d samples" % (lat[0], lat[1]))
    check(lat == [0, 0], "change points located exactly at the injected ticks")
    check(abs(math.degrees(an_a.model.a0 - truth.a0)) < 0.002, "de-stepped refit recovers a0 to 0.002 deg")
    check(an_a.n_noise_spans == 0, "fault record A: no false noise alarm")

    faults_b = EncoderFaults(noise_burst=(12000, 12600, 5.0))
    an_b = analyse_encoder(truth, noise_lsb, seed, faults_b)
    spans = an_b.anomalies["noise_spans"]
    print()
    print("    fault record B: EMI noise burst x5 sigma over ticks 12000..12600 (600 samples)")
    print("    detected noise spans: %s   missed-count steps: %d" % (
        ", ".join("tick %d (%d samples)" % (s, ln) for s, ln in spans),
        len(an_b.anomalies["steps"])))
    check(len(spans) == 1, "fault record B: the noise burst is reported as one span")
    check(spans[0][0] <= 12000 and spans[0][0] + spans[0][1] >= 12600,
          "fault record B: the noise span covers the injected burst")
    check(len(an_b.anomalies["steps"]) == 0, "fault record B: no false missed-count step during the burst")
    check(len(an_b.anomalies["glitches"]) == 0, "fault record B: no glitch flagged during the burst")


# ============================================================================
# Section 4 -- Commissioning gate: acceptance limits and status evaluation
# ============================================================================

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
_SEVERITY = {PASS: 0, WARN: 1, FAIL: 2}


@dataclass(frozen=True)
class CheckSpec:
    """One acceptance check: WARN and FAIL limits and the comparison direction."""

    key: str
    group: str
    label: str
    unit: str
    warn: float
    fail: float
    higher_is_better: bool = False
    fmt: str = "{:.4g}"


CHECK_SPECS: Tuple[CheckSpec, ...] = (
    # data quality
    CheckSpec("accel_poses", "DATA", "accel poses collected", "of 6", 6.0, 5.0, True, "{:.0f}"),
    CheckSpec("accel_cond", "DATA", "accel design condition number", "", 30.0, 100.0, False, "{:.2f}"),
    CheckSpec("gyro_span", "DATA", "gyro temperature sweep span", "degC", 40.0, 25.0, True, "{:.1f}"),
    CheckSpec("enc_span", "DATA", "encoder sweep span", "deg", 340.0, 300.0, True, "{:.1f}"),
    # accelerometer
    CheckSpec("accel_bias", "ACCEL", "accel bias norm", "m/s^2", 0.50, 1.00, False, "{:.4f}"),
    CheckSpec("accel_scale", "ACCEL", "accel max scale error", "%", 2.0, 5.0, False, "{:.3f}"),
    CheckSpec("accel_nonorth", "ACCEL", "accel max non-orthogonality", "deg", 0.50, 1.00, False, "{:.3f}"),
    CheckSpec("accel_rms", "ACCEL", "accel calibrated residual RMS", "m/s^2", 0.05, 0.10, False, "{:.4f}"),
    CheckSpec("accel_gain", "ACCEL", "accel residual reduction", "x", 6.0, 3.0, True, "{:.2f}"),
    # gyroscope
    CheckSpec("gyro_bias", "GYRO", "gyro bias norm at 25 degC", "rad/s", 0.02, 0.05, False, "{:.5f}"),
    CheckSpec("gyro_k1", "GYRO", "gyro max |k1| sensitivity", "rad/s/degC", 5.0e-4, 1.5e-3, False, "{:.2e}"),
    CheckSpec("gyro_span_drift", "GYRO", "gyro uncompensated drift span", "rad/s", 0.04, 0.08, False, "{:.4f}"),
    CheckSpec("gyro_rms", "GYRO", "gyro compensated residual RMSE", "rad/s", 5.0e-4, 1.0e-3, False, "{:.2e}"),
    CheckSpec("gyro_gain", "GYRO", "gyro drift reduction", "x", 6.0, 3.0, True, "{:.1f}"),
    CheckSpec("gyro_oos", "GYRO", "gyro cooling out-of-sample RMSE", "rad/s", 6.0e-4, 1.2e-3, False, "{:.2e}"),
    # encoder
    CheckSpec("enc_home", "ENCODER", "encoder home offset |a0|", "deg", 3.0, 8.0, False, "{:.3f}"),
    CheckSpec("enc_h1", "ENCODER", "encoder 1st harmonic A1", "deg", 0.08, 0.15, False, "{:.4f}"),
    CheckSpec("enc_h2", "ENCODER", "encoder 2nd harmonic A2", "deg", 0.03, 0.06, False, "{:.4f}"),
    CheckSpec("enc_backlash", "ENCODER", "encoder backlash 2h", "deg", 0.10, 0.20, False, "{:.4f}"),
    CheckSpec("enc_rms", "ENCODER", "encoder calibrated residual RMS", "deg", 0.02, 0.05, False, "{:.5f}"),
    CheckSpec("enc_gain", "ENCODER", "encoder residual reduction", "x", 20.0, 10.0, True, "{:.1f}"),
    CheckSpec("enc_glitches", "ENCODER", "encoder glitches", "events", 0.0, 2.0, False, "{:.0f}"),
    CheckSpec("enc_stuck", "ENCODER", "encoder stuck events", "events", 0.0, 0.0, False, "{:.0f}"),
    CheckSpec("enc_missed", "ENCODER", "encoder missed counts", "counts", 0.0, 0.0, False, "{:.0f}"),
    CheckSpec("enc_noise", "ENCODER", "encoder noise bursts", "spans", 0.0, 0.0, False, "{:.0f}"),
)
SPEC_BY_KEY: Dict[str, CheckSpec] = {s.key: s for s in CHECK_SPECS}


def evaluate(spec: CheckSpec, value: float) -> str:
    """Score one measured value against the WARN / FAIL limits of a spec."""
    if value != value:                      # NaN: no measurement
        return FAIL
    if spec.higher_is_better:
        if value >= spec.warn:
            return PASS
        if value >= spec.fail:
            return WARN
        return FAIL
    if value <= spec.warn:
        return PASS
    if value <= spec.fail:
        return WARN
    return FAIL


def worst_status(statuses: Sequence[str]) -> str:
    out = PASS
    for s in statuses:
        if _SEVERITY[s] > _SEVERITY[out]:
            out = s
    return out


@dataclass
class ResultRow:
    spec: CheckSpec
    value: float
    status: str


def _row(key: str, value: float) -> ResultRow:
    spec = SPEC_BY_KEY[key]
    return ResultRow(spec=spec, value=value, status=evaluate(spec, value))


@dataclass
class UnitSpec:
    """One unit under test: sensor truths, data records and injected faults."""

    key: str
    title: str
    accel_truth: AccelTruth
    accel_pose_names: Tuple[str, ...]
    gyro_truth: GyroTruth
    enc_truth: EncoderErrorModel
    enc_faults: EncoderFaults = EncoderFaults()
    accel_samples: int = 500
    accel_noise: float = 0.020
    enc_noise_lsb: float = 0.5
    seed: int = 20261226


@dataclass
class CommissioningReport:
    unit: UnitSpec
    rows: List[ResultRow]
    notes: List[str]
    accel: Optional[AccelCalibration]
    gyro: Optional[GyroAnalysis]
    enc: Optional[EncoderAnalysis]

    @property
    def verdict(self) -> str:
        return worst_status([r.status for r in self.rows]) if self.rows else FAIL

    def tally(self) -> Tuple[int, int, int]:
        c = {PASS: 0, WARN: 0, FAIL: 0}
        for r in self.rows:
            c[r.status] += 1
        return c[PASS], c[WARN], c[FAIL]

    def failed_or_warned(self) -> List[ResultRow]:
        return [r for r in self.rows if r.status != PASS]


def commission_accel(unit: UnitSpec) -> Tuple[List[ResultRow], Optional[AccelCalibration], List[str]]:
    """Accelerometer part of the gate: design quality, fit, residual metrics."""
    notes: List[str] = []
    rec = simulate_accel_six_position(unit.accel_truth, unit.accel_pose_names,
                                      unit.accel_samples, unit.accel_noise, unit.seed)
    design = [[rc["a_true"][0], rc["a_true"][1], rc["a_true"][2], 1.0] for rc in rec]
    rank, cond, _sv = design_quality(design)
    rows = [_row("accel_poses", float(len(unit.accel_pose_names))), _row("accel_cond", cond)]
    if rank < 4:
        missing = [name for name, _ in ACCEL_POSES if name not in unit.accel_pose_names]
        notes.append("ACCEL: calibration REJECTED - six-position design has rank %d of 4 "
                     "(missing poses: %s); repeat the six-position capture"
                     % (rank, ", ".join(missing) if missing else "none"))
        return rows, None, notes

    cal, _ = estimate_accel_six_position(rec)
    sc = accel_scales(cal.M)
    dev = accel_nonorth_deviation_deg(cal.M)
    bnorm = math.sqrt(sum(c * c for c in cal.b))
    before: List[float] = []
    after: List[float] = []
    for rc in rec:
        for s in rc["samples"]:
            before.append(math.sqrt(s[0] ** 2 + s[1] ** 2 + s[2] ** 2) - G0)
            a = cal.calibrate(s)
            after.append(math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) - G0)
    rms_b, rms_a = rms(before), rms(after)
    rows.append(_row("accel_bias", bnorm))
    rows.append(_row("accel_scale", max(abs(s - 1.0) for s in sc) * 100.0))
    rows.append(_row("accel_nonorth", max(abs(d) for d in dev)))
    rows.append(_row("accel_rms", rms_a))
    rows.append(_row("accel_gain", rms_b / rms_a))
    return rows, cal, notes


def commission_gyro(unit: UnitSpec) -> Tuple[List[ResultRow], GyroAnalysis]:
    """Gyroscope part of the gate: temperature sweep, fit, drift metrics."""
    temps, signs, w = simulate_gyro_sweep(unit.gyro_truth, unit.seed)
    ga = analyse_gyro(temps, signs, w)
    k1_max = max(abs(ga.coeffs_quad[i][1]) for i in range(3))
    bnorm = math.sqrt(sum(ga.coeffs_quad[i][0] ** 2 for i in range(3)))
    rmse_const = math.sqrt(mean([v * v for v in ga.rmse_constant]))
    rmse_quad = math.sqrt(mean([v * v for v in ga.rmse_quad]))
    rows = [
        _row("gyro_span", max(temps) - min(temps)),
        _row("gyro_bias", bnorm),
        _row("gyro_k1", k1_max),
        _row("gyro_span_drift", max(ga.span_before)),
        _row("gyro_rms", rmse_quad),
        _row("gyro_gain", rmse_const / rmse_quad),
        _row("gyro_oos", ga.oos_quadratic),
    ]
    return rows, ga


def commission_encoder(unit: UnitSpec) -> Tuple[List[ResultRow], EncoderAnalysis]:
    """Encoder part of the gate: harmonic/backlash fit and health anomalies."""
    an = analyse_encoder(unit.enc_truth, unit.enc_noise_lsb, unit.seed, unit.enc_faults)
    rows = [
        _row("enc_span", an.sweep_span_deg),
        _row("enc_home", abs(an.home_offset_deg)),
        _row("enc_h1", an.amp1_deg),
        _row("enc_h2", an.amp2_deg),
        _row("enc_backlash", an.backlash_deg),
        _row("enc_rms", an.residual_rms_deg),
        _row("enc_gain", an.reduction),
        _row("enc_glitches", float(an.n_glitches)),
        _row("enc_stuck", float(an.n_stuck)),
        _row("enc_missed", float(an.missed_counts)),
        _row("enc_noise", float(an.n_noise_spans)),
    ]
    return rows, an


def run_commissioning(unit: UnitSpec) -> CommissioningReport:
    """Run the whole gate on one unit and return every check with its status."""
    accel_rows, accel_cal, notes = commission_accel(unit)
    gyro_rows, gyro_an = commission_gyro(unit)
    enc_rows, enc_an = commission_encoder(unit)
    rows = accel_rows + gyro_rows + enc_rows
    return CommissioningReport(unit=unit, rows=rows, notes=notes,
                               accel=accel_cal, gyro=gyro_an, enc=enc_an)


def format_report(report: CommissioningReport) -> None:
    """Print one field commissioning report: every check, its limit and status."""
    u = report.unit
    p, w_, f = report.tally()
    print()
    print("  -- %s  %s --" % (u.key, u.title))
    print("    verdict: %-4s   checks %d (PASS %d / WARN %d / FAIL %d)"
          % (report.verdict, len(report.rows), p, w_, f))
    print("    %-8s %-31s %12s  %-11s %12s  %12s  %s"
          % ("GROUP", "METRIC", "VALUE", "UNIT", "WARN", "FAIL", "STATUS"))
    for r in report.rows:
        sp = r.spec
        print("    %-8s %-31s %12s  %-11s %12s  %12s  %s"
              % (sp.group, sp.label, sp.fmt.format(r.value) if r.value == r.value else "n/a",
                 sp.unit, sp.fmt.format(sp.warn), sp.fmt.format(sp.fail), r.status))
    for note in report.notes:
        print("    NOTE: %s" % note)
    bad = report.failed_or_warned()
    if bad:
        print("    flagged: %s" % "; ".join("%s %s (%s)" % (r.spec.label, r.spec.fmt.format(r.value), r.status)
                                          for r in bad))
    elif report.verdict == PASS:
        print("    action: accept - every acceptance check within its WARN limit")


# ============================================================================
# Section 5 -- Commissioning scenarios
# ============================================================================


def build_scenarios() -> List[UnitSpec]:
    """The units under test for the commissioning scenario suite."""
    all_poses = tuple(name for name, _ in ACCEL_POSES)
    nom_accel = ACCEL_TRUTH_NOMINAL
    nom_gyro = GYRO_TRUTH_NOMINAL
    nom_enc = ENC_TRUTH_NOMINAL

    c2a_accel = AccelTruth(M=build_accel_matrix((0.975, 1.031, 0.992), 0.45, 0.70, 0.60),
                           b=(0.185, -0.262, 0.108))
    c2b_accel = AccelTruth(M=build_accel_matrix((0.940, 1.065, 0.990), 0.30, 1.50, 0.90),
                           b=(0.185, -0.262, 0.108))
    c3_gyro = GyroTruth(
        b0=(0.0061, -0.0044, 0.0037),
        k1=(1.44e-3, -1.92e-3, 8.8e-4),
        k2=(3.2e-5, -2.0e-5, 2.4e-5),
        hyst=(1.5e-3, -1.2e-3, 1.0e-3),
        noise=3.0e-4,
    )
    c4_enc = encoder_model_from_deg(a0_deg=2.40, amp1_deg=0.180, phase1_deg=50.0,
                                    amp2_deg=0.045, phase2_deg=20.0, h_deg=0.120)
    c4_faults = EncoderFaults(
        glitches=((4000, 0.35), (11000, -0.28), (14500, 0.50)),
        stuck=((7000, 8),),
        steps=((9000, -3), (12500, -2)),
    )

    return [
        UnitSpec("C1", "nominal unit (healthy sensors)",
                 nom_accel, all_poses, nom_gyro, nom_enc),
        UnitSpec("C2a", "accel scale / non-orthogonality (WARN)",
                 c2a_accel, all_poses, nom_gyro, nom_enc),
        UnitSpec("C2b", "accel out of tolerance (FAIL)",
                 c2b_accel, all_poses, nom_gyro, nom_enc),
        UnitSpec("C3", "gyro excessive temperature drift (FAIL)",
                 nom_accel, all_poses, c3_gyro, nom_enc),
        UnitSpec("C4", "worn encoder: eccentricity / backlash (FAIL)",
                 nom_accel, all_poses, nom_gyro, c4_enc, c4_faults),
        UnitSpec("C5", "incomplete six-position capture (REJECTED)",
                 nom_accel, ("+X", "-X", "+Y", "-Y"), nom_gyro, nom_enc),
    ]


def section_commissioning_scenarios() -> List[Tuple[UnitSpec, CommissioningReport]]:
    section(5, "Commissioning scenarios - automated PASS / WARN / FAIL field report")
    print()
    print("    acceptance gate: value <= WARN limit -> PASS, <= FAIL limit -> WARN, else FAIL")
    print("    (higher-is-better checks: value >= WARN -> PASS, >= FAIL -> WARN, else FAIL)")

    scenarios = build_scenarios()
    reports: List[Tuple[UnitSpec, CommissioningReport]] = []
    for unit in scenarios:
        rep = run_commissioning(unit)
        format_report(rep)
        reports.append((unit, rep))

    by_key = {u.key: r for u, r in reports}

    # --- verdict assertions ---
    c1 = by_key["C1"]
    check(c1.verdict == PASS, "C1 nominal unit: overall verdict PASS")
    check(c1.tally() == (len(c1.rows), 0, 0), "C1 nominal unit: every check PASS")

    c2a = by_key["C2a"]
    check(c2a.verdict == WARN, "C2a: overall verdict WARN")
    check(not any(r.status == FAIL for r in c2a.rows), "C2a: no FAIL row")
    st = {r.spec.key: r.status for r in c2a.rows}
    check(st["accel_scale"] == WARN and st["accel_nonorth"] == WARN,
          "C2a: scale error and non-orthogonality are the WARN rows")
    check(st["accel_rms"] == PASS, "C2a: calibration still removes the residual (PASS)")

    c2b = by_key["C2b"]
    check(c2b.verdict == FAIL, "C2b: overall verdict FAIL")
    st = {r.spec.key: r.status for r in c2b.rows}
    check(st["accel_scale"] == FAIL and st["accel_nonorth"] == FAIL,
          "C2b: scale error and non-orthogonality are FAIL rows")

    c3 = by_key["C3"]
    check(c3.verdict == FAIL, "C3: overall verdict FAIL")
    st = {r.spec.key: r.status for r in c3.rows}
    check(st["gyro_span_drift"] == FAIL, "C3: uncompensated drift span FAIL")
    check(st["gyro_k1"] == FAIL, "C3: temperature sensitivity k1 FAIL")
    check(st["gyro_rms"] == FAIL, "C3: compensated residual RMSE FAIL (thermal hysteresis)")
    check(st["gyro_oos"] == FAIL, "C3: cooling out-of-sample RMSE FAIL")
    check(st["gyro_bias"] == PASS, "C3: the room-temperature bias itself is still in spec")
    check(st["accel_rms"] == PASS and st["enc_rms"] == PASS,
          "C3: the other subsystems of the unit still pass")

    c4 = by_key["C4"]
    check(c4.verdict == FAIL, "C4: overall verdict FAIL")
    st = {r.spec.key: r.status for r in c4.rows}
    check(st["enc_h1"] == FAIL and st["enc_backlash"] == FAIL, "C4: eccentricity and backlash FAIL")
    check(st["enc_h2"] == WARN, "C4: second harmonic WARN")
    check(st["enc_glitches"] == FAIL and st["enc_stuck"] == FAIL and st["enc_missed"] == FAIL,
          "C4: glitches, stuck reading and missed counts FAIL")
    check(st["enc_rms"] == PASS and st["enc_gain"] == PASS,
          "C4: after calibration the residual is still at the noise floor")
    check(c4.enc is not None and c4.enc.missed_counts == 5, "C4: 5 missed counts reported")
    check(c4.enc is not None and abs(c4.enc.model.a0 - c4.unit.enc_truth.a0) < math.radians(0.002),
          "C4: de-stepped refit still recovers a0 to 0.002 deg")

    c5 = by_key["C5"]
    check(c5.verdict == FAIL, "C5: overall verdict FAIL")
    check(c5.accel is None, "C5: accelerometer calibration rejected (no parameters fitted)")
    check(any("REJECTED" in n for n in c5.notes), "C5: report carries the rejection note")
    st = {r.spec.key: r.status for r in c5.rows}
    check(st["accel_poses"] == FAIL and st["accel_cond"] == FAIL, "C5: data-quality rows FAIL")
    check(st["gyro_rms"] == PASS and st["enc_rms"] == PASS,
          "C5: gyro and encoder checks are unaffected")
    keys = {r.spec.key for r in c5.rows}
    check("accel_rms" not in keys, "C5: accel calibration metrics are omitted after rejection")

    return reports


# ============================================================================
# Section 6 -- Field summary
# ============================================================================


def section_field_summary(reports: Sequence[Tuple[UnitSpec, CommissioningReport]]) -> None:
    section(6, "Field summary - commissioning outcomes across the scenarios")
    print("    scenario                                       verdict   P/W/F      headline")
    for unit, rep in reports:
        p, w_, f = rep.tally()
        bad = rep.failed_or_warned()
        if bad:
            head = ", ".join("%s %s" % (r.spec.label, r.status) for r in bad[:3])
            if len(bad) > 3:
                head += " (+%d more)" % (len(bad) - 3)
        else:
            head = "all %d checks within their WARN limits" % len(rep.rows)
        print("    %-46s  %-7s  %-8s  %s" % (unit.key + " " + unit.title, rep.verdict,
                                              "%d/%d/%d" % (p, w_, f), head))
    print()
    print(f"    total verification checks : {_CHECKS}")
    print()
    print("    ALL ASSERTIONS PASSED")


# === END OF MODULE ===


def main() -> None:
    print(EQ)
    print("IMU & Joint Encoder Field Calibration  --  2026-12-26 (Day 10)")
    print(EQ)
    section_accel_calibration()
    section_gyro_temperature()
    section_encoder_calibration()
    reports = section_commissioning_scenarios()
    section_field_summary(reports)
    print()
    print(EQ)
    print("End of report")
    print(EQ)


if __name__ == "__main__":
    main()
