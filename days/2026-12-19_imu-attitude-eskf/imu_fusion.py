#!/usr/bin/env python3
"""IMU sensor fusion for humanoid trunk attitude: complementary filter and 1D/2D ESKF.

This module estimates the roll and pitch of a humanoid trunk from a 6-axis
inertial measurement unit (a 3-axis gyroscope and a 3-axis accelerometer),
written out explicitly rather than wrapped around a filter library. It models
the problem the way a humanoid's state estimator sees it:

* the **gyroscope** measures body angular rate well at high frequency but is
  corrupted by a constant bias (order 1 deg/s for an uncalibrated MEMS part),
  bias random walk, and white noise -- integrating it alone drifts without
  bound;
* the **accelerometer** measures the gravity direction plus everything else
  the trunk is doing (gait accelerations, foot-strike impacts, a push), so its
  tilt reading is excellent in quiet standing and wrong during motion.

Four estimators are implemented and compared on the same synthetic humanoid
data stream:

1. ``ComplementaryFilter`` -- high-pass gyroscope + low-pass accelerometer,
   with a fixed time constant or an adaptive gain that closes the
   accelerometer path when the specific force departs from gravity;
2. ``ESKF1D`` -- a per-axis error-state Kalman filter for each of roll and
   pitch with state ``[angle, gyro_bias]``;
3. ``ESKF2D`` -- a coupled two-axis error-state Kalman filter: the nominal
   attitude is a rotation matrix propagated on SO(3), the error state is the
   two-dimensional world-frame tilt error plus the two gyroscope bias errors
   (4 states), the measurement is the full 3-vector specific force (gravity
   direction residual), and accelerometer outliers are rejected by a
   Mahalanobis (normalised innovation squared) gate and an acceleration-norm
   gate;
4. ``GyroOnly`` -- pure strapdown integration of the raw gyroscope, included
   as the drifting baseline.

Conventions
-----------
* Units: metres, seconds, radians, m/s^2. Gravity is ``9.80665 m/s^2``.
* World frame: ``x`` forward (sagittal), ``y`` left (lateral), ``z`` up.
* Attitude is the ZYX Euler triple ``(roll, pitch, yaw)`` of the rotation
  ``R = R_z(yaw) R_y(pitch) R_x(roll)`` that maps body coordinates to world
  coordinates. Because ``+y`` points left, a *positive pitch* is a forward
  lean (nose-down tilt about the left axis); a *positive roll* lifts the left
  side.
* The accelerometer measures *specific force* in the body frame:
  ``a_m = R^T (a_world + g e_z) + noise``. At rest it reads the reaction to
  gravity, i.e. ``g`` times the body-frame up vector
  ``u = R^T e_z = (-sin(pitch), sin(roll) cos(pitch), cos(roll) cos(pitch))``,
  from which the tilt observation is
  ``roll_acc = atan2(a_y, a_z)``, ``pitch_acc = atan2(-a_x, hyp(a_y, a_z))``.
* The gyroscope measures body angular rate ``p`` (about x), ``q`` (about y),
  ``r`` (about z), plus bias and noise.
* Signs: an accelerometer reads gravity along +z when standing upright, so
  ``a_m = g u + ...``.

Run with::

    python3 imu_fusion.py

The ``__main__`` block regenerates every number quoted in the README and
raises ``AssertionError`` if a kinematic identity, an estimator accuracy
bound, a gating check or a numerical-stability check fails. Exit status is 0
only when every check passes.

References
----------
* Mahony, R., Hamel, T. & Pflimlin, J.-M., "Nonlinear Complementary Filters
  on the Special Orthogonal Group", IEEE Trans. Automatic Control, 2008.
* Sola, J., "Quaternion kinematics for the error-state Kalman filter",
  arXiv:1711.02508, 2017.
* Roumeliotis, S. I., Sukkarieh, S. & Nebot, E. M., "Circumferential
  uncertainty representation for error-state Kalman filtering", 1998.
* Groves, P. D., Principles of GNSS, Inertial, and Multisensor Integrated
  Navigation Systems, 2nd ed., Artech House, 2013 (Ch. 14: attitude
  estimation and inertial sensor error models).
* Kajita, S. et al., Introduction to Humanoid Robotics, Springer, 2014.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]
Quat = Tuple[float, float, float, float]  # scalar first: (w, x, y, z)

GRAVITY = 9.80665
_TINY = 1e-15
_TWO_PI = 2.0 * math.pi


# --------------------------------------------------------------------------- #
# 3-D vector algebra
# --------------------------------------------------------------------------- #
def v_add(a: Vec3, b: Vec3) -> Vec3:
    """Component-wise sum of two 3-vectors."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    """Component-wise difference ``a - b``."""
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    """Scalar multiple of a 3-vector."""
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec3, b: Vec3) -> float:
    """Euclidean inner product."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    """Cross product ``a x b`` (right-hand rule)."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm(a: Vec3) -> float:
    """Euclidean length."""
    return math.sqrt(v_dot(a, a))


def v_str(a: Vec3, width: int = 7, digits: int = 4) -> str:
    """Fixed-width triple for report tables."""
    return "(" + ",".join(f"{c:>{width}.{digits}f}" for c in a) + ")"


def wrap_pi(angle: float) -> float:
    """Wrap an angle (radians) to ``(-pi, pi]``."""
    return (angle + math.pi) % _TWO_PI - math.pi


# --------------------------------------------------------------------------- #
# 3x3 rotation matrices (row-major tuples)
# --------------------------------------------------------------------------- #
IDENTITY3: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def mat_vec(m: Mat3, v: Vec3) -> Vec3:
    """Matrix-vector product ``m @ v``."""
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def mat_mul(a: Mat3, b: Mat3) -> Mat3:
    """Matrix product ``a @ b``."""
    return (
        (
            a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
            a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
        ),
        (
            a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
            a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
        ),
        (
            a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
            a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
            a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
        ),
    )


def mat_transpose(m: Mat3) -> Mat3:
    """Transpose ``m^T``."""
    return ((m[0][0], m[1][0], m[2][0]), (m[0][1], m[1][1], m[2][1]), (m[0][2], m[1][2], m[2][2]))


def mat_orthonormality_error(m: Mat3) -> float:
    """``max |m^T m - I|`` -- how far a matrix is from a rotation."""
    p = mat_mul(mat_transpose(m), m)
    return max(abs(p[i][j] - (1.0 if i == j else 0.0)) for i in range(3) for j in range(3))


def rot_x(angle: float) -> Mat3:
    """Rotation of ``angle`` radians about +x."""
    c, s = math.cos(angle), math.sin(angle)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def rot_y(angle: float) -> Mat3:
    """Rotation of ``angle`` radians about +y."""
    c, s = math.cos(angle), math.sin(angle)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def rot_z(angle: float) -> Mat3:
    """Rotation of ``angle`` radians about +z."""
    c, s = math.cos(angle), math.sin(angle)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def skew(v: Vec3) -> Mat3:
    """Skew-symmetric cross-product matrix ``[v]_x`` so that ``[v]_x u = v x u``."""
    x, y, z = v
    return ((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0))


def mat3_from_rotvec(rotvec: Vec3) -> Mat3:
    """Rotation matrix ``Exp([rotvec]_x)`` (Rodrigues' formula on a rotation vector)."""
    angle = v_norm(rotvec)
    if angle < 1e-12:
        # Series expansion: I + [v]_x + 0.5 [v]_x^2 is accurate to 1e-24 here.
        k = skew(rotvec)
        k2 = mat_mul(k, k)
        return tuple(  # type: ignore[return-value]
            tuple((1.0 if i == j else 0.0) + k[i][j] + 0.5 * k2[i][j] for j in range(3))
            for i in range(3)
        )
    axis = v_scale(rotvec, 1.0 / angle)
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    x, y, z = axis
    return (
        (c + x * x * C, x * y * C - z * s, x * z * C + y * s),
        (y * x * C + z * s, c + y * y * C, y * z * C - x * s),
        (z * x * C - y * s, z * y * C + x * s, c + z * z * C),
    )


# --------------------------------------------------------------------------- #
# Quaternions (scalar first)
# --------------------------------------------------------------------------- #
def quat_mul(a: Quat, b: Quat) -> Quat:
    """Hamilton product ``a * b``."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_normalize(q: Quat) -> Quat:
    """Unit quaternion along ``q``."""
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if n < _TINY:
        raise ValueError("cannot normalise a zero quaternion")
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def quat_from_rotvec(rotvec: Vec3) -> Quat:
    """Unit quaternion ``Exp(rotvec / 2)`` of a rotation vector."""
    angle = v_norm(rotvec)
    if angle < 1e-12:
        return quat_normalize((1.0, 0.5 * rotvec[0], 0.5 * rotvec[1], 0.5 * rotvec[2]))
    half = 0.5 * angle
    s = math.sin(half) / angle
    return (math.cos(half), rotvec[0] * s, rotvec[1] * s, rotvec[2] * s)


def quat_from_euler(roll: float, pitch: float, yaw: float) -> Quat:
    """Quaternion of the ZYX Euler triple: ``q = q_z(yaw) q_y(pitch) q_x(roll)``."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return (
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    )


def quat_to_mat3(q: Quat) -> Mat3:
    """Rotation matrix of a unit quaternion."""
    w, x, y, z = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def euler_from_mat3(r: Mat3) -> Tuple[float, float, float]:
    """ZYX Euler triple ``(roll, pitch, yaw)`` of a rotation matrix.

    ``roll = atan2(R21, R22)``, ``pitch = asin(-R20)``, ``yaw = atan2(R10, R00)``.
    Valid while ``|pitch| < 90 deg`` (true for a trunk).
    """
    pitch = math.asin(max(-1.0, min(1.0, -r[2][0])))
    roll = math.atan2(r[2][1], r[2][2])
    yaw = math.atan2(r[1][0], r[0][0])
    return roll, pitch, yaw


def euler_from_quat(q: Quat) -> Tuple[float, float, float]:
    """ZYX Euler triple ``(roll, pitch, yaw)`` of a unit quaternion."""
    return euler_from_mat3(quat_to_mat3(q))


# --------------------------------------------------------------------------- #
# Small dense linear algebra (lists of lists) used by the ESKF2D
# --------------------------------------------------------------------------- #
def inv3(m: Sequence[Sequence[float]]) -> List[List[float]]:
    """Inverse of a 3x3 matrix by the adjugate formula."""
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    c00 = e * i - f * h
    c10 = f * g - d * i
    c20 = d * h - e * g
    det = a * c00 + b * c10 + c * c20
    if abs(det) < 1e-300:
        raise ValueError("singular 3x3 matrix")
    inv_det = 1.0 / det
    return [
        [c00 * inv_det, (c * h - b * i) * inv_det, (b * f - c * e) * inv_det],
        [c10 * inv_det, (a * i - c * g) * inv_det, (c * d - a * f) * inv_det],
        [c20 * inv_det, (b * g - a * h) * inv_det, (a * e - b * d) * inv_det],
    ]


def symmetric_eigenvalues(a: Sequence[Sequence[float]], tol: float = 1e-18,
                          max_sweeps: int = 80) -> List[float]:
    """Eigenvalues of a small symmetric matrix by cyclic Jacobi rotations."""
    n = len(a)
    m = [[float(a[i][j]) for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        off = sum(m[i][j] * m[i][j] for i in range(n) for j in range(n) if i != j)
        if off < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = m[p][q]
                if abs(apq) < 1e-300:
                    continue
                theta = (m[q][q] - m[p][p]) / (2.0 * apq)
                t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1.0)) \
                    if theta != 0.0 else 1.0
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                app, aqq = m[p][p], m[q][q]
                m[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
                m[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
                m[p][q] = m[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp, akq = m[k][p], m[k][q]
                    m[k][p] = m[p][k] = c * akp - s * akq
                    m[k][q] = m[q][k] = s * akp + c * akq
    return sorted(m[i][i] for i in range(n))


# --------------------------------------------------------------------------- #
# Dual numbers: exact first derivatives of the analytic truth trajectory
# --------------------------------------------------------------------------- #
def _dual_pair(a: object, b: object) -> Tuple[float, float, float, float]:
    if isinstance(a, Dual):
        av, ad = a.v, a.d
    else:
        av, ad = float(a), 0.0  # type: ignore[arg-type]
    if isinstance(b, Dual):
        bv, bd = b.v, b.d
    else:
        bv, bd = float(b), 0.0  # type: ignore[arg-type]
    return av, ad, bv, bd


class Dual:
    """First-order dual number ``v + d * eps`` (``eps^2 = 0``).

    The truth trajectory is written once as ordinary arithmetic over ``Dual``;
    evaluating it at ``Dual(t, 1)`` returns the angle *and* its exact time
    derivative, so the true body rates need no hand-derived derivative and no
    finite differences.
    """

    __slots__ = ("v", "d")

    def __init__(self, v: float, d: float = 0.0) -> None:
        self.v = float(v)
        self.d = float(d)

    def __add__(self, other: object) -> "Dual":
        av, ad, bv, bd = _dual_pair(self, other)
        return Dual(av + bv, ad + bd)

    __radd__ = __add__

    def __neg__(self) -> "Dual":
        return Dual(-self.v, -self.d)

    def __sub__(self, other: object) -> "Dual":
        av, ad, bv, bd = _dual_pair(self, other)
        return Dual(av - bv, ad - bd)

    def __rsub__(self, other: object) -> "Dual":
        av, ad, bv, bd = _dual_pair(self, other)
        return Dual(bv - av, bd - ad)

    def __mul__(self, other: object) -> "Dual":
        av, ad, bv, bd = _dual_pair(self, other)
        return Dual(av * bv, ad * bv + av * bd)

    __rmul__ = __mul__

    def __truediv__(self, other: object) -> "Dual":
        av, ad, bv, bd = _dual_pair(self, other)
        return Dual(av / bv, (ad * bv - av * bd) / (bv * bv))

    def __rtruediv__(self, other: object) -> "Dual":
        av, ad, bv, bd = _dual_pair(self, other)
        return Dual(bv / av, (bd * av - bv * ad) / (av * av))


def dsin(x: object) -> Dual:
    """Sine of a dual number (or a constant)."""
    if isinstance(x, Dual):
        return Dual(math.sin(x.v), math.cos(x.v) * x.d)
    return Dual(math.sin(float(x)))  # type: ignore[arg-type]


def dcos(x: object) -> Dual:
    """Cosine of a dual number (or a constant)."""
    if isinstance(x, Dual):
        return Dual(math.cos(x.v), -math.sin(x.v) * x.d)
    return Dual(math.cos(float(x)))  # type: ignore[arg-type]


def dexp(x: object) -> Dual:
    """Exponential of a dual number (or a constant)."""
    if isinstance(x, Dual):
        e = math.exp(x.v)
        return Dual(e, e * x.d)
    return Dual(math.exp(float(x)))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Synthetic humanoid trunk trajectory
#   standing -> walking -> push recovery -> walking -> slow lean -> standing
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Timeline:
    """Phase schedule of the 60 s humanoid scenario (seconds)."""
    duration: float = 60.0
    sample_rate: float = 200.0
    walk_one: Tuple[float, float] = (4.5, 18.0)
    push_start: float = 18.4
    walk_two: Tuple[float, float] = (26.0, 44.0)
    lean_window: Tuple[float, float] = (49.0, 55.0)
    step_frequency: float = 1.8          # steps per second while walking
    walk_ramp: float = 0.6               # smooth phase-in / phase-out (s)
    lean_ramp: float = 1.5
    lean_pitch: float = 0.10             # rad, slow forward lean
    transient_tau: float = 0.035         # heel-strike transient decay (s)
    transient_freq: float = 7.5          # heel-strike transient frequency (Hz)
    transient_pitch: float = 0.011       # rad
    transient_roll: float = 0.007        # rad, alternating sign per step


TIMELINE = Timeline()


def _ramp_up(t: Dual, t0: float, length: float) -> Dual:
    """Smooth 0 -> 1 raised-cosine ramp starting at ``t0`` (C1: zero slope at both ends)."""
    if t.v <= t0:
        return Dual(0.0, 0.0)
    if t.v >= t0 + length:
        return Dual(1.0, 0.0)
    u = (t - t0) / length
    return 0.5 * (1.0 - dcos(math.pi * u))


def _window(t: Dual, t0: float, t1: float, ramp: float) -> Dual:
    """Smooth window: rises over ``[t0, t0+ramp]``, falls over ``[t1-ramp, t1]``."""
    return _ramp_up(t, t0, ramp) * (1.0 - _ramp_up(t, t1 - ramp, ramp))


def _heel_strikes(tl: Timeline) -> Tuple[Tuple[float, float], ...]:
    """Heel-strike times ``(time, alternating sign)`` inside the walking phases."""
    strikes: List[Tuple[float, float]] = []
    period = 1.0 / tl.step_frequency
    for t0, t1 in (tl.walk_one, tl.walk_two):
        k = 0
        while True:
            tk = t0 + 0.30 + k * period
            if tk > t1 - 0.30:
                break
            strikes.append((tk, 1.0 if k % 2 == 0 else -1.0))
            k += 1
    return tuple(strikes)


HEEL_STRIKES = _heel_strikes(TIMELINE)


def trunk_euler(t: Dual, tl: Timeline = TIMELINE) -> Tuple[Dual, Dual, Dual]:
    """True trunk ZYX Euler angles ``(roll, pitch, yaw)`` at (dual) time ``t``.

    Walking: step-frequency pitch sway and stride-frequency roll sway, plus a
    short 7.5 Hz damped transient at every heel strike. Push recovery: a
    forward pitch excursion (up to ~20 deg) followed by a decaying oscillation
    and a smaller roll/yaw wobble. Slow lean: a 6-second, 5.7 deg forward
    lean in the final standing phase. Breathing: sub-degree sway always on.
    """
    fs = tl.step_frequency
    w_walk = _window(t, tl.walk_one[0], tl.walk_one[1], tl.walk_ramp) \
        + _window(t, tl.walk_two[0], tl.walk_two[1], tl.walk_ramp)

    roll = w_walk * (0.058 * dsin(_TWO_PI * (0.5 * fs) * t + 0.4)
                     + 0.020 * dsin(_TWO_PI * fs * t + 1.1))
    pitch = w_walk * (0.075 * dsin(_TWO_PI * fs * t)
                      + 0.018 * dsin(_TWO_PI * 2.0 * fs * t + 0.7))
    yaw = w_walk * (0.024 * dsin(_TWO_PI * (0.5 * fs) * t + 0.9)
                    + 0.010 * dsin(_TWO_PI * fs * t))

    if w_walk.v > 0.0:
        for tk, sign in HEEL_STRIKES:
            tp = t.v - tk
            if 0.0 <= tp < 0.35:
                tt = t - tk
                env = dexp(tt * (-1.0 / tl.transient_tau)) * dsin(_TWO_PI * tl.transient_freq * tt)
                pitch = pitch + w_walk * (tl.transient_pitch * env)
                roll = roll + w_walk * (sign * tl.transient_roll * env)

    tp = t.v - tl.push_start
    if 0.0 <= tp < 7.5:
        tt = t - tl.push_start
        gate = 1.0 - dexp(tt * (-1.0 / 0.07))
        pitch = pitch + 0.46 * dexp(tt * (-1.0 / 1.15)) * dsin(_TWO_PI * 0.9 * tt) * gate
        roll = roll + 0.20 * dexp(tt * (-1.0 / 0.95)) * dsin(_TWO_PI * 1.15 * tt) * gate
        yaw = yaw + 0.045 * dexp(tt * (-1.0 / 1.3)) * dsin(_TWO_PI * 0.75 * tt) * gate

    # Breathing: sub-degree sway, with frequencies that complete an integer
    # number of cycles per scenario period so the 60 s loop repeats seamlessly
    # (13 and 19 cycles per 60 s = 0.217 Hz and 0.317 Hz).
    roll = roll + 0.004 * dsin(_TWO_PI * (13.0 / tl.duration) * t)
    pitch = pitch + 0.003 * dsin(_TWO_PI * (19.0 / tl.duration) * t + 1.0) \
        + tl.lean_pitch * _window(t, tl.lean_window[0], tl.lean_window[1], tl.lean_ramp)
    return roll, pitch, yaw


def trunk_linear_accel(t: Dual, tl: Timeline = TIMELINE) -> Tuple[Dual, Dual, Dual]:
    """True trunk linear acceleration in the world frame (m/s^2) at dual time ``t``.

    Walking: fore-aft at step frequency, lateral at stride frequency, vertical
    at twice the step frequency, plus a sharp heel-strike pulse (peak 8.5 m/s^2
    over a 4 ms time constant) on every footfall. Push recovery: a decaying
    ~3 m/s^2 fore-aft pulse lasting about a second.
    """
    fs = tl.step_frequency
    w_walk = _window(t, tl.walk_one[0], tl.walk_one[1], tl.walk_ramp) \
        + _window(t, tl.walk_two[0], tl.walk_two[1], tl.walk_ramp)

    ax = w_walk * (0.90 * dsin(_TWO_PI * fs * t + 0.5))
    ay = w_walk * (0.55 * dsin(_TWO_PI * (0.5 * fs) * t + 0.2))
    az = w_walk * (1.40 * dsin(_TWO_PI * 2.0 * fs * t + 1.2))

    if w_walk.v > 0.0:
        for tk, sign in HEEL_STRIKES:
            tp = t.v - tk
            if 0.0 <= tp < 0.08:
                tt = t - tk
                tau = 0.004
                pulse = (tt * (1.0 / tau)) * dexp(1.0 - tt * (1.0 / tau))
                az = az + w_walk * (8.5 * pulse)
                ax = ax + w_walk * (sign * 2.2 * pulse)

    tp = t.v - tl.push_start
    if 0.0 <= tp < 6.0:
        tt = t - tl.push_start
        gate = 1.0 - dexp(tt * (-1.0 / 0.06))
        decay = dexp(tt * (-1.0 / 0.45))
        ax = ax + 4.5 * decay * dcos(_TWO_PI * 1.0 * tt) * gate
        ay = ay + 1.3 * decay * dsin(_TWO_PI * 1.0 * tt) * gate

    return ax, ay, az


@dataclass(frozen=True)
class TruthState:
    """True trunk state at one sample instant."""
    roll: float
    pitch: float
    yaw: float
    quat: Quat
    omega: Vec3           # true body angular velocity (rad/s)
    lin_accel_world: Vec3  # true linear acceleration of the trunk in world frame (m/s^2)


def truth_state(t: float, period: Optional[float] = None, tl: Timeline = TIMELINE) -> TruthState:
    """Evaluate the analytic truth model at time ``t``.

    ``period`` repeats the 60 s scenario (used for the long-run stability test).
    Body rates follow from the exact ZYX Euler-rate mapping

        p = roll_dot - sin(pitch) yaw_dot
        q = cos(roll) pitch_dot + sin(roll) cos(pitch) yaw_dot
        r = -sin(roll) pitch_dot + cos(roll) cos(pitch) yaw_dot

    with the derivatives supplied by the dual-number evaluation.
    """
    tp = t if period is None else (t % period)
    td = Dual(tp, 1.0)
    roll, pitch, yaw = trunk_euler(td, tl)
    ax, ay, az = trunk_linear_accel(td, tl)
    sr, cr = math.sin(roll.v), math.cos(roll.v)
    sp, cp = math.sin(pitch.v), math.cos(pitch.v)
    p = roll.d - sp * yaw.d
    q = cr * pitch.d + sr * cp * yaw.d
    r = -sr * pitch.d + cr * cp * yaw.d
    quat = quat_from_euler(roll.v, pitch.v, yaw.v)
    return TruthState(roll.v, pitch.v, yaw.v, quat, (p, q, r), (ax.v, ay.v, az.v))


# --------------------------------------------------------------------------- #
# IMU error model and synthetic stream generator
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class IMUNoiseParams:
    """MEMS IMU error model, quoted as continuous densities (datasheet style)."""
    gyro_noise_density: float = 2.5e-4       # rad/s / sqrt(Hz)  (BMI088-class ~0.014 deg/s/rtHz)
    gyro_bias: Vec3 = (0.021, -0.017, 0.004)  # rad/s, switch-on bias (+ ~1.2 deg/s, -0.97 deg/s)
    gyro_bias_random_walk: float = 1.0e-4    # rad/s / sqrt(s)
    accel_noise_density: float = 1.7e-3      # m/s^2 / sqrt(Hz)  (BMI088-class ~175 ug/rtHz)
    gravity: float = GRAVITY


NOISE = IMUNoiseParams()


def phase_of(t: float, tl: Timeline = TIMELINE) -> str:
    """Scenario phase label for time ``t``."""
    if tl.walk_one[0] <= t < tl.walk_one[1] or tl.walk_two[0] <= t < tl.walk_two[1]:
        return "walking"
    if tl.walk_one[1] <= t < tl.walk_two[0]:
        return "push"
    if tl.lean_window[0] <= t < tl.lean_window[1]:
        return "lean"
    return "standing"


PHASE_ORDER = ("standing", "walking", "push", "lean")


@dataclass
class IMUStream:
    """Sampled synthetic IMU stream with the matching truth."""
    dt: float
    time: List[float]
    gyro: List[Vec3]
    accel: List[Vec3]
    truth: List[TruthState]
    bias: List[Vec3]
    phase: List[str]

    def __len__(self) -> int:
        return len(self.time)


def generate_stream(params: IMUNoiseParams = NOISE, duration: float = TIMELINE.duration,
                    sample_rate: float = TIMELINE.sample_rate, seed: int = 1,
                    glitches: Optional[Dict[int, Vec3]] = None,
                    period: Optional[float] = None,
                    tl: Timeline = TIMELINE) -> IMUStream:
    """Simulate a 6-axis IMU on the analytic trunk trajectory.

    * gyro  = true body rate + bias(t) + white noise (density / sqrt(dt))
    * bias  = switch-on bias + random walk (density * sqrt(dt) per sample)
    * accel = R^T (a_world + g e_z) + white noise + optional one-sample glitches
    """
    rng = random.Random(seed)
    dt = 1.0 / sample_rate
    n = int(round(duration * sample_rate))
    sigma_g = params.gyro_noise_density / math.sqrt(dt)
    sigma_a = params.accel_noise_density / math.sqrt(dt)
    sigma_b = params.gyro_bias_random_walk * math.sqrt(dt)
    bias = [params.gyro_bias[0], params.gyro_bias[1], params.gyro_bias[2]]

    time_list: List[float] = []
    gyro_list: List[Vec3] = []
    accel_list: List[Vec3] = []
    truth_list: List[TruthState] = []
    bias_list: List[Vec3] = []
    phase_list: List[str] = []

    for k in range(n):
        t = k * dt
        st = truth_state(t, period=period, tl=tl)
        if k > 0:
            bias[0] += rng.gauss(0.0, sigma_b)
            bias[1] += rng.gauss(0.0, sigma_b)
            bias[2] += rng.gauss(0.0, sigma_b)
        gx = st.omega[0] + bias[0] + rng.gauss(0.0, sigma_g)
        gy = st.omega[1] + bias[1] + rng.gauss(0.0, sigma_g)
        gz = st.omega[2] + bias[2] + rng.gauss(0.0, sigma_g)
        # Specific force in the body frame: f = R^T (a_world + g e_z).
        r = quat_to_mat3(st.quat)
        fw = (st.lin_accel_world[0], st.lin_accel_world[1],
              st.lin_accel_world[2] + params.gravity)
        fb = mat_vec(mat_transpose(r), fw)
        ax = fb[0] + rng.gauss(0.0, sigma_a)
        ay = fb[1] + rng.gauss(0.0, sigma_a)
        az = fb[2] + rng.gauss(0.0, sigma_a)
        if glitches is not None and k in glitches:
            dx, dy, dz = glitches[k]
            ax += dx
            ay += dy
            az += dz
        time_list.append(t)
        gyro_list.append((gx, gy, gz))
        accel_list.append((ax, ay, az))
        truth_list.append(st)
        bias_list.append((bias[0], bias[1], bias[2]))
        phase_list.append(phase_of(t, tl))

    return IMUStream(dt, time_list, gyro_list, accel_list, truth_list, bias_list, phase_list)


# --------------------------------------------------------------------------- #
# Shared observation model: accelerometer tilt and tilt-angle metrics
# --------------------------------------------------------------------------- #
def accel_tilt(accel: Vec3) -> Tuple[float, float]:
    """Roll and pitch implied by the specific force, assuming zero linear acceleration.

    ``roll = atan2(a_y, a_z)``, ``pitch = atan2(-a_x, hypot(a_y, a_z))``.
    Exact while ``|pitch| < 90 deg`` (a trunk never approaches gimbal lock).
    """
    ax, ay, az = accel
    return math.atan2(ay, az), math.atan2(-ax, math.hypot(ay, az))


def up_vector(roll: float, pitch: float) -> Vec3:
    """Body-frame gravity-up direction ``R^T e_z`` for a given roll and pitch (yaw-free)."""
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    return (-sp, sr * cp, cr * cp)


def tilt_error(roll_est: float, pitch_est: float, truth: TruthState) -> float:
    """Angle (radians) between the estimated and true gravity-up directions.

    This is the attitude-invariant tilt error: it equals
    ``sqrt(droll^2 + dpitch^2)`` for small errors and stays finite and
    well-defined even when the estimate (gyro-only) has drifted far.
    """
    ue = up_vector(roll_est, pitch_est)
    ut = up_vector(truth.roll, truth.pitch)
    d = ue[0] * ut[0] + ue[1] * ut[1] + ue[2] * ut[2]
    return math.acos(max(-1.0, min(1.0, d)))


# --------------------------------------------------------------------------- #
# Baseline estimators: gyro-only integration and accelerometer-only tilt
# --------------------------------------------------------------------------- #
class GyroOnly:
    """Strapdown integration of the raw gyroscope (no bias correction).

    The quaternion is propagated with the trapezoidal body rate over each
    sample interval: ``q <- q * Exp(0.5 (w_{k-1} + w_k) dt)``.
    """

    def __init__(self) -> None:
        self.q: Quat = (1.0, 0.0, 0.0, 0.0)

    def reset(self, accel: Vec3) -> Tuple[float, float]:
        """Start at the attitude implied by the first accelerometer reading."""
        roll, pitch = accel_tilt(accel)
        self.q = quat_from_euler(roll, pitch, 0.0)
        return roll, pitch

    def step(self, gyro_prev: Vec3, gyro: Vec3, accel: Vec3, dt: float) -> Tuple[float, float]:
        """Integrate the raw gyroscope over one sample interval."""
        w = v_scale(v_add(gyro_prev, gyro), 0.5)
        self.q = quat_normalize(quat_mul(self.q, quat_from_rotvec(v_scale(w, dt))))
        roll, pitch, _ = euler_from_quat(self.q)
        return roll, pitch


class AccelOnly:
    """Accelerometer-only tilt: the raw gravity direction, nothing else."""

    def reset(self, accel: Vec3) -> Tuple[float, float]:
        """Return the initial accelerometer tilt."""
        return accel_tilt(accel)

    def step(self, gyro_prev: Vec3, gyro: Vec3, accel: Vec3, dt: float) -> Tuple[float, float]:
        """Return the accelerometer tilt of the current sample."""
        return accel_tilt(accel)


# --------------------------------------------------------------------------- #
# Complementary filter
# --------------------------------------------------------------------------- #
class ComplementaryFilter:
    """High-pass gyroscope + low-pass accelerometer tilt filter.

    Fixed gain: the classic first-order blend

        angle <- angle + w dt + kappa * (angle_acc - angle),  kappa = 1 - exp(-dt / tau)

    with time constant ``tau``. The steady-state response to a gyro bias ``b``
    is an angle offset of ``b * tau`` -- the unavoidable price of a fixed
    blend, and the reason the Kalman filters estimate the bias explicitly.

    Adaptive gain (``adaptive=True``): the correction gain is
    ``(1 - exp(-dt / tau)) * weight`` with

        weight  = clip(w_norm * w_innov, min_weight, 1)
        w_norm  = exp(-0.5 ((||a|| - g) / norm_scale)^2)      (impact / spike gate)
        w_innov = 1                         if |d_angle| <= innovation_soft
                  (innovation_soft / |d|)^p otherwise        (soft Huber gate)

    so that linear accelerations and foot-strike spikes close the
    accelerometer path while the gyroscope carries the estimate, huge angle
    outliers are down-weighted instead of steering the filter, and the floor
    ``min_weight`` prevents a permanent lock-out (some correction always
    leaks through, because the filter has no bias state and would otherwise
    drift at the full gyro bias). A shorter time constant (0.2 s) is used
    while the accelerometer is clean so the bias offset stays small in quiet
    standing.
    """

    def __init__(self, time_constant: float = 0.2, adaptive: bool = True,
                 norm_scale: float = 1.5, innovation_soft: float = math.radians(3.0),
                 innovation_power: float = 1.0, min_weight: float = 0.1,
                 gravity: float = GRAVITY) -> None:
        self.time_constant = time_constant
        self.adaptive = adaptive
        self.norm_scale = norm_scale
        self.innovation_soft = innovation_soft
        self.innovation_power = innovation_power
        self.min_weight = min_weight
        self.gravity = gravity
        self.roll = 0.0
        self.pitch = 0.0
        self.gated_steps = 0
        self.total_steps = 0
        self.gated_indices: List[int] = []

    def reset(self, accel: Vec3) -> Tuple[float, float]:
        """Initialise at the accelerometer tilt of the first sample."""
        self.roll, self.pitch = accel_tilt(accel)
        return self.roll, self.pitch

    def step(self, gyro_prev: Vec3, gyro: Vec3, accel: Vec3, dt: float) -> Tuple[float, float]:
        """Propagate with the mean gyro rate, then blend in the accelerometer tilt."""
        self.total_steps += 1
        w = v_scale(v_add(gyro_prev, gyro), 0.5)
        self.roll += w[0] * dt
        self.pitch += w[1] * dt

        roll_acc, pitch_acc = accel_tilt(accel)
        d_roll = wrap_pi(roll_acc - self.roll)
        d_pitch = wrap_pi(pitch_acc - self.pitch)

        weight = 1.0
        if self.adaptive:
            norm_dev = abs(v_norm(accel) - self.gravity)
            w_norm = math.exp(-0.5 * (norm_dev / self.norm_scale) ** 2)
            err = math.hypot(d_roll, d_pitch)
            if err > self.innovation_soft:
                w_innov = (self.innovation_soft / err) ** self.innovation_power
            else:
                w_innov = 1.0
            weight = max(self.min_weight, min(1.0, w_norm * w_innov))
            if weight <= self.min_weight + 1e-12:
                self.gated_steps += 1
                self.gated_indices.append(self.total_steps - 1)

        gain = (1.0 - math.exp(-dt / self.time_constant)) * weight
        self.roll += gain * d_roll
        self.pitch += gain * d_pitch
        return self.roll, self.pitch


# --------------------------------------------------------------------------- #
# 1-D error-state Kalman filter (one per axis: roll and pitch)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ESKF1DSettings:
    """Tuning of the per-axis error-state filter (units: densities)."""
    gyro_noise_density: float = 2.5e-4       # rad/s/sqrt(Hz)
    gyro_bias_random_walk: float = 1.0e-4    # rad/s/sqrt(s)
    accel_noise_density: float = 1.7e-3      # m/s^2/sqrt(Hz)
    accel_norm_gate: float = 0.35            # m/s^2: skip update if |||a|| - g| exceeds this
    nis_gate: float = 10.83                  # chi^2(1 dof) 99.9 %
    initial_angle_std: float = math.radians(2.0)
    initial_bias_std: float = 0.03           # rad/s
    gravity: float = GRAVITY


class _Axis1D:
    """One axis of the 1-D ESKF: nominal angle, gyro bias, 2x2 error covariance.

    Error state ``dx = [d_angle, d_bias]`` with ``true = nominal + error``:

        d_angle_dot = -d_bias - n_g      (gyro white noise)
        d_bias_dot  = n_b                 (bias random walk)

    Discretised: ``F = [[1, -dt], [0, 1]]``, ``Q = diag(sigma_g^2 dt, sigma_b^2 dt)``.
    Measurement: ``z = angle_acc = angle_true + v``, ``H = [1, 0]``.
    """

    __slots__ = ("angle", "bias", "p00", "p01", "p11", "accepted", "rejected_norm",
                 "rejected_nis", "nis_sum", "nis_count")

    def __init__(self, angle: float, settings: ESKF1DSettings) -> None:
        self.angle = angle
        self.bias = 0.0
        p0 = settings.initial_angle_std ** 2
        pb = settings.initial_bias_std ** 2
        self.p00 = p0
        self.p01 = 0.0
        self.p11 = pb
        self.accepted = 0
        self.rejected_norm = 0
        self.rejected_nis = 0
        self.nis_sum = 0.0
        self.nis_count = 0

    def step(self, rate: float, accel_angle: float, norm_ok: bool, dt: float,
             settings: ESKF1DSettings) -> float:
        """Predict with the bias-corrected gyro rate, then update with the accel angle."""
        # --- predict ---------------------------------------------------- #
        self.angle += rate * dt
        q_angle = settings.gyro_noise_density ** 2 * dt
        q_bias = settings.gyro_bias_random_walk ** 2 * dt
        p00, p01, p11 = self.p00, self.p01, self.p11
        p00 = p00 - 2.0 * dt * p01 + dt * dt * p11 + q_angle
        p01 = p01 - dt * p11
        p11 = p11 + q_bias

        # --- measurement gates ------------------------------------------ #
        if not norm_ok:
            self.p00, self.p01, self.p11 = p00, p01, p11
            self.rejected_norm += 1
            return self.angle

        y = wrap_pi(accel_angle - self.angle)
        r_meas = settings.accel_noise_density ** 2 / (dt * settings.gravity ** 2)
        s = p00 + r_meas
        nis = y * y / s
        if nis > settings.nis_gate:
            self.p00, self.p01, self.p11 = p00, p01, p11
            self.rejected_nis += 1
            return self.angle

        # --- update (Joseph form, 2x2) ---------------------------------- #
        k0 = p00 / s
        k1 = p01 / s
        self.angle += k0 * y
        self.bias += k1 * y
        # A = I - K H = [[1-k0, 0], [-k1, 1]]
        a00 = 1.0 - k0
        a10 = -k1
        # A P A^T
        n00 = a00 * (a00 * p00) + 0.0
        n01 = a00 * (a10 * p00 + p01)
        n11 = a10 * (a10 * p00 + 2.0 * p01) + p11
        # + K R K^T  (R = r_meas)
        self.p00 = n00 + k0 * k0 * r_meas
        self.p01 = n01 + k0 * k1 * r_meas
        self.p11 = n11 + k1 * k1 * r_meas
        self.accepted += 1
        self.nis_sum += nis
        self.nis_count += 1
        return self.angle


class ESKF1D:
    """Two independent two-state error-state Kalman filters: roll and pitch.

    Each axis fuses a tilt rate with ``angle_acc``; the state is
    ``[angle, gyro_bias]`` per axis, the bias is treated as a random walk and
    learned online. The body rates are mapped to roll and pitch rates with
    the exact ZYX Euler-rate coupling, using the *current* angle estimates of
    the two axes,

        roll_rate  = (p - b_p) + (q - b_q) sin(roll) tan(pitch) + r cos(roll) tan(pitch)
        pitch_rate = (q - b_q) cos(roll) - r sin(roll)

    but the two 2x2 covariances are propagated independently (no cross-axis
    correlation, and the bias of one axis does not inform the other). The
    scalar angle observation uses the accelerometer tilt, gated by the
    acceleration norm and a 99.9 % chi-square NIS test. This is the standard
    "Kalman filter per axis" design; ``ESKF2D`` replaces it with a single
    coupled 4-state filter on the rotation group.
    """

    def __init__(self, settings: ESKF1DSettings = ESKF1DSettings()) -> None:
        self.settings = settings
        self._roll = _Axis1D(0.0, settings)
        self._pitch = _Axis1D(0.0, settings)

    def reset(self, accel: Vec3) -> Tuple[float, float]:
        """Initialise both axes from the first accelerometer tilt (bias estimate 0)."""
        roll, pitch = accel_tilt(accel)
        self._roll = _Axis1D(roll, self.settings)
        self._pitch = _Axis1D(pitch, self.settings)
        return roll, pitch

    @property
    def bias(self) -> Tuple[float, float]:
        """Current gyro bias estimate for (roll-rate axis, pitch-rate axis)."""
        return self._roll.bias, self._pitch.bias

    @property
    def diagnostics(self) -> Dict[str, float]:
        """Accept / reject counters and mean accepted NIS."""
        acc = self._roll.accepted + self._pitch.accepted
        nis_n = self._roll.nis_count + self._pitch.nis_count
        return {
            "accepted": acc,
            "rejected_norm": self._roll.rejected_norm + self._pitch.rejected_norm,
            "rejected_nis": self._roll.rejected_nis + self._pitch.rejected_nis,
            "nis_mean": (self._roll.nis_sum + self._pitch.nis_sum) / nis_n if nis_n else 0.0,
        }

    def step(self, gyro_prev: Vec3, gyro: Vec3, accel: Vec3, dt: float) -> Tuple[float, float]:
        """Run one predict/update cycle on both axes."""
        w = v_scale(v_add(gyro_prev, gyro), 0.5)
        roll_est, pitch_est = self._roll.angle, self._pitch.angle
        sr, cr = math.sin(roll_est), math.cos(roll_est)
        sp, cp = math.sin(pitch_est), math.cos(pitch_est)
        tp = sp / cp if abs(cp) > 1e-6 else 0.0
        p_c = w[0] - self._roll.bias
        q_c = w[1] - self._pitch.bias
        roll_rate = p_c + q_c * sr * tp + w[2] * cr * tp
        pitch_rate = q_c * cr - w[2] * sr
        roll_acc, pitch_acc = accel_tilt(accel)
        norm_ok = abs(v_norm(accel) - self.settings.gravity) <= self.settings.accel_norm_gate
        roll = self._roll.step(roll_rate, roll_acc, norm_ok, dt, self.settings)
        pitch = self._pitch.step(pitch_rate, pitch_acc, norm_ok, dt, self.settings)
        return roll, pitch


# --------------------------------------------------------------------------- #
# 2-D coupled error-state Kalman filter (SO(3) nominal + world tilt error)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ESKF2DSettings:
    """Tuning of the coupled 2-D ESKF (units: densities)."""
    gyro_noise_density: float = 2.5e-4       # rad/s/sqrt(Hz)
    gyro_bias_random_walk: float = 1.0e-4    # rad/s/sqrt(s)
    accel_noise_density: float = 1.7e-3      # m/s^2/sqrt(Hz)
    accel_norm_gate: float = 0.35            # m/s^2
    nis_gate: float = 13.82                  # chi^2(2 dof) 99.9 % on the tilt-plane innovation
    initial_tilt_std: float = math.radians(2.0)
    initial_bias_std: float = 0.03           # rad/s
    gravity: float = GRAVITY
    gauge_yaw: bool = True                   # keep the nominal attitude in the yaw-zero gauge


class ESKF2D:
    """Coupled two-axis error-state Kalman filter on the rotation group.

    Nominal state: the attitude rotation matrix ``R`` (body -> world) and the
    two gyroscope biases ``b = (b_x, b_y)``. Error state (4-D):

        dx = [e_x, e_y, db_x, db_y]

    where the true attitude is ``R_true = Exp(e_w) R`` with the *world-frame*
    tilt error ``e_w = (e_x, e_y, 0)``. A rotation about world z (heading) is
    unobservable from gravity and does not couple back into the tilt error, so
    the two horizontal components close exactly to first order:

        e_dot  = -R_xy db - R n_g         (gyro noise),     R_xy = R[0:2, 0:2]
        db_dot = n_b                      (bias random walk)

    Discrete transition ``Phi = I + A dt`` with ``A = [[0, -R_xy dt],[0, 0]]``
    (A^2 = 0, so the discrete map is exact for this linearisation).

    Heading is unobservable from gravity, so the nominal attitude is kept in
    the *yaw-zero gauge*: after every propagation and correction the ZYX yaw of
    the nominal rotation is rotated out,

        R <- R_z(-yaw) R,   yaw = atan2(R10, R00).

    That rotation is exactly the ZYX decomposition, so it leaves roll and pitch
    untouched. Tilt accuracy does not depend on it (the tilt error is invariant
    to heading: measured 0.205 deg without the gauge against 0.207 deg with),
    but the returned attitude does. Without the gauge the gyro z bias, which
    this filter never estimates, accumulates into heading -- 21 deg after two
    minutes and 138 deg after fourteen in a 15-minute run -- so ``R`` would
    carry an arbitrary yaw and drift towards gimbal lock. The setting
    ``ESKF2DSettings.gauge_yaw`` exists so that claim can be re-measured.

    Measurement: the full 3-vector specific force ``a_m`` versus gravity
    predicted in the body frame, ``g_b = R^T (g e_z) = g * row_3(R)``. The
    residual ``y = a_m - g_b`` has Jacobian ``H = [R^T [g_w]_x[:, :2], 0]``
    which is rank 2 -- the two tilt directions. A residual *along* the
    predicted gravity vector (a change of specific-force magnitude, e.g.
    vertical gait acceleration) produces exactly zero state correction in this
    filter, because the columns of ``H^T`` are body-frame horizontal axes
    orthogonal to ``R^T e_z``; the gate therefore tests only the 2-D
    tilt-plane component of the residual (chi-square, 2 DOF) and an
    acceleration-norm gate catches large impacts. The correction is applied
    to the nominal state and the covariance is updated in Joseph form.
    """

    def __init__(self, settings: ESKF2DSettings = ESKF2DSettings()) -> None:
        self.settings = settings
        self.R: Mat3 = IDENTITY3
        self.bx = 0.0
        self.by = 0.0
        self.P: List[List[float]] = []
        self.accepted = 0
        self.rejected_norm = 0
        self.rejected_nis = 0
        self.nis_sum = 0.0
        self.nis_count = 0
        self.max_nis_rejected = 0.0
        self.renormalizations = 0

    def reset(self, accel: Vec3) -> Tuple[float, float]:
        """Initialise the nominal attitude from the first accelerometer tilt."""
        roll, pitch = accel_tilt(accel)
        self.R = mat_mul(rot_y(pitch), rot_x(roll))
        self.bx = 0.0
        self.by = 0.0
        st = self.settings.initial_tilt_std ** 2
        sb = self.settings.initial_bias_std ** 2
        self.P = [[st, 0.0, 0.0, 0.0],
                  [0.0, st, 0.0, 0.0],
                  [0.0, 0.0, sb, 0.0],
                  [0.0, 0.0, 0.0, sb]]
        return roll, pitch

    @property
    def bias(self) -> Tuple[float, float]:
        """Current gyro bias estimate for (x body axis, y body axis), rad/s."""
        return self.bx, self.by

    @property
    def diagnostics(self) -> Dict[str, float]:
        """Accept / reject counters and mean accepted NIS."""
        return {
            "accepted": self.accepted,
            "rejected_norm": self.rejected_norm,
            "rejected_nis": self.rejected_nis,
            "nis_mean": self.nis_sum / self.nis_count if self.nis_count else 0.0,
        }

    def _predict_covariance(self, dt: float) -> None:
        """Propagate the 4x4 covariance: P <- Phi P Phi^T + Q with 2x2 blocks.

        P = [[A, B], [B^T, D]], Phi = [[I, -dt M], [0, I]] where M = R_xy.
        Phi P Phi^T = [[A - dt(M B^T + B M^T) + dt^2 M D M^T, B - dt M D],
                       [(B - dt M D)^T,                     D          ]]
        """
        r = self.R
        m00, m01, m10, m11 = r[0][0], r[0][1], r[1][0], r[1][1]
        p = self.P
        a00, a01, a10, a11 = p[0][0], p[0][1], p[1][0], p[1][1]
        b00, b01, b10, b11 = p[0][2], p[0][3], p[1][2], p[1][3]
        d00, d01, d10, d11 = p[2][2], p[2][3], p[3][2], p[3][3]

        # MBt = M @ B^T ; BMt = B @ M^T ; MD = M @ D ; MDMt = MD @ M^T
        mb00, mb01 = m00 * b00 + m01 * b01, m00 * b10 + m01 * b11
        mb10, mb11 = m10 * b00 + m11 * b01, m10 * b10 + m11 * b11
        bm00, bm01 = b00 * m00 + b01 * m01, b00 * m10 + b01 * m11
        bm10, bm11 = b10 * m00 + b11 * m01, b10 * m10 + b11 * m11
        md00, md01 = m00 * d00 + m01 * d10, m00 * d01 + m01 * d11
        md10, md11 = m10 * d00 + m11 * d10, m10 * d01 + m11 * d11
        mdmt00 = md00 * m00 + md01 * m01
        mdmt01 = md00 * m10 + md01 * m11
        mdmt10 = md10 * m00 + md11 * m01
        mdmt11 = md10 * m10 + md11 * m11

        q_g = self.settings.gyro_noise_density ** 2 * dt
        q_b = self.settings.gyro_bias_random_walk ** 2 * dt
        dt2 = dt * dt

        na00 = a00 - dt * (mb00 + bm00) + dt2 * mdmt00 + q_g
        na01 = a01 - dt * (mb01 + bm01) + dt2 * mdmt01
        na10 = a10 - dt * (mb10 + bm10) + dt2 * mdmt10
        na11 = a11 - dt * (mb11 + bm11) + dt2 * mdmt11 + q_g
        nb00, nb01 = b00 - dt * md00, b01 - dt * md01
        nb10, nb11 = b10 - dt * md10, b11 - dt * md11
        nd00, nd01 = d00 + q_b, d01
        nd10, nd11 = d10, d11 + q_b

        self.P = [
            [na00, na01, nb00, nb01],
            [na10, na11, nb10, nb11],
            [nb00, nb10, nd00, nd01],
            [nb01, nb11, nd10, nd11],
        ]

    def step(self, gyro_prev: Vec3, gyro: Vec3, accel: Vec3, dt: float) -> Tuple[float, float]:
        """Propagate the nominal attitude, then fuse the accelerometer measurement."""
        s = self.settings
        w = v_scale(v_add(gyro_prev, gyro), 0.5)
        wc = (w[0] - self.bx, w[1] - self.by, w[2])

        # --- nominal propagation on SO(3) -------------------------------- #
        self.R = mat_mul(self.R, mat3_from_rotvec(v_scale(wc, dt)))
        # Keep the nominal attitude in the yaw-zero gauge (heading is
        # unobservable from gravity): rotate out the ZYX yaw of the nominal.
        self._regauge()
        self._predict_covariance(dt)

        # --- measurement gates ------------------------------------------ #
        if abs(v_norm(accel) - s.gravity) > s.accel_norm_gate:
            self.rejected_norm += 1
            roll, pitch, _ = euler_from_mat3(self.R)
            return roll, pitch

        g = s.gravity
        R = self.R
        # Predicted specific force in body frame: g_b = R^T (g e_z) = g * row 3 of R.
        gb = (g * R[2][0], g * R[2][1], g * R[2][2])
        y0 = accel[0] - gb[0]
        y1 = accel[1] - gb[1]
        y2 = accel[2] - gb[2]

        # H^T (4x3): row 0 = g * row 1 of R, row 1 = -g * row 0 of R, rows 2-3 zero.
        h0x, h0y, h0z = g * R[1][0], g * R[1][1], g * R[1][2]
        h1x, h1y, h1z = -g * R[0][0], -g * R[0][1], -g * R[0][2]

        # PHt (4x3) = P @ H^T; only columns 0,1 of H are non-zero.
        p = self.P
        ph = [[0.0, 0.0, 0.0] for _ in range(4)]
        for i in range(4):
            pi0, pi1 = p[i][0], p[i][1]
            ph[i][0] = pi0 * h0x + pi1 * h1x
            ph[i][1] = pi0 * h0y + pi1 * h1y
            ph[i][2] = pi0 * h0z + pi1 * h1z

        r_meas = s.accel_noise_density ** 2 / dt
        # S = H PHt + r I  (3x3)
        s00 = h0x * ph[0][0] + h1x * ph[1][0] + r_meas
        s01 = h0x * ph[0][1] + h1x * ph[1][1]
        s02 = h0x * ph[0][2] + h1x * ph[1][2]
        s10 = h0y * ph[0][0] + h1y * ph[1][0]
        s11 = h0y * ph[0][1] + h1y * ph[1][1] + r_meas
        s12 = h0y * ph[0][2] + h1y * ph[1][2]
        s20 = h0z * ph[0][0] + h1z * ph[1][0]
        s21 = h0z * ph[0][1] + h1z * ph[1][1]
        s22 = h0z * ph[0][2] + h1z * ph[1][2] + r_meas

        # Tilt-plane Mahalanobis (NIS) gate: project y and S onto the plane
        # perpendicular to the predicted gravity direction u = R[2] using the
        # body-frame world axes e1 = R[0], e2 = R[1] (orthonormal, both perp u).
        e1x, e1y, e1z = R[0]
        e2x, e2y, e2z = R[1]
        yb0 = y0 * e1x + y1 * e1y + y2 * e1z
        yb1 = y0 * e2x + y1 * e2y + y2 * e2z
        se1x = s00 * e1x + s01 * e1y + s02 * e1z
        se1y = s10 * e1x + s11 * e1y + s12 * e1z
        se1z = s20 * e1x + s21 * e1y + s22 * e1z
        se2x = s00 * e2x + s01 * e2y + s02 * e2z
        se2y = s10 * e2x + s11 * e2y + s12 * e2z
        se2z = s20 * e2x + s21 * e2y + s22 * e2z
        sb00 = e1x * se1x + e1y * se1y + e1z * se1z
        sb01 = e1x * se2x + e1y * se2y + e1z * se2z
        sb11 = e2x * se2x + e2y * se2y + e2z * se2z
        det_b = sb00 * sb11 - sb01 * sb01
        nis = (sb11 * yb0 * yb0 - 2.0 * sb01 * yb0 * yb1 + sb00 * yb1 * yb1) / det_b
        if nis > s.nis_gate:
            self.rejected_nis += 1
            if nis > self.max_nis_rejected:
                self.max_nis_rejected = nis
            roll, pitch, _ = euler_from_mat3(self.R)
            return roll, pitch

        s_inv = inv3(((s00, s01, s02), (s10, s11, s12), (s20, s21, s22)))

        # --- gain and error-state estimate ------------------------------- #
        # K = PHt @ S^-1  (4x3)
        k = [[0.0, 0.0, 0.0] for _ in range(4)]
        for i in range(4):
            a0, a1, a2 = ph[i]
            k[i][0] = a0 * s_inv[0][0] + a1 * s_inv[1][0] + a2 * s_inv[2][0]
            k[i][1] = a0 * s_inv[0][1] + a1 * s_inv[1][1] + a2 * s_inv[2][1]
            k[i][2] = a0 * s_inv[0][2] + a1 * s_inv[1][2] + a2 * s_inv[2][2]

        dx0 = k[0][0] * y0 + k[0][1] * y1 + k[0][2] * y2
        dx1 = k[1][0] * y0 + k[1][1] * y1 + k[1][2] * y2
        dx2 = k[2][0] * y0 + k[2][1] * y1 + k[2][2] * y2
        dx3 = k[3][0] * y0 + k[3][1] * y1 + k[3][2] * y2

        # --- inject the correction into the nominal state ---------------- #
        self.R = mat_mul(mat3_from_rotvec((dx0, dx1, 0.0)), self.R)
        self._regauge()
        self.bx += dx2
        self.by += dx3

        # --- Joseph-form covariance update: P = (I-KH) P (I-KH)^T + K R K^T
        # A = I - K H ; H has non-zero columns only 0,1 (H[k][j] = h_k comp j).
        a = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        hcols = ((h0x, h0y, h0z), (h1x, h1y, h1z))
        for i in range(4):
            ki0, ki1, ki2 = k[i]
            a[i][0] -= ki0 * hcols[0][0] + ki1 * hcols[0][1] + ki2 * hcols[0][2]
            a[i][1] -= ki0 * hcols[1][0] + ki1 * hcols[1][1] + ki2 * hcols[1][2]

        ap = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            ai = a[i]
            for j in range(4):
                ap[i][j] = ai[0] * p[0][j] + ai[1] * p[1][j] + ai[2] * p[2][j] + ai[3] * p[3][j]
        apat = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                apat[i][j] = ap[i][0] * a[j][0] + ap[i][1] * a[j][1] \
                    + ap[i][2] * a[j][2] + ap[i][3] * a[j][3]

        # + r * K K^T (R_meas = r * I_3)
        new_p = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                kk = k[i][0] * k[j][0] + k[i][1] * k[j][1] + k[i][2] * k[j][2]
                new_p[i][j] = 0.5 * (apat[i][j] + apat[j][i]) + r_meas * kk
        self.P = new_p

        self.accepted += 1
        self.nis_sum += nis
        self.nis_count += 1

        # --- periodic re-orthonormalisation of R (cheap, keeps R^T R = I) -- #
        if self.accepted % 200 == 0:
            self._orthonormalize()

        roll, pitch, _ = euler_from_mat3(self.R)
        return roll, pitch

    def _regauge(self) -> None:
        """Rotate the ZYX yaw out of the nominal attitude (yaw-zero gauge).

        Heading is not observable from gravity, so it is not part of the
        state; projecting it away every step keeps the world-frame tilt error
        aligned with the tilt axes and stops an uncorrected gyro z bias from
        accumulating into a heading error that would eventually rotate those
        axes away from the body.
        """
        if not self.settings.gauge_yaw:
            return
        yaw_nom = math.atan2(self.R[1][0], self.R[0][0])
        if yaw_nom != 0.0:
            self.R = mat_mul(rot_z(-yaw_nom), self.R)

    def _orthonormalize(self) -> None:
        """Gram-Schmidt re-orthonormalisation of the nominal rotation matrix."""
        r = self.R
        c0 = (r[0][0], r[1][0], r[2][0])
        n0 = v_norm(c0)
        c0 = v_scale(c0, 1.0 / n0)
        c1 = (r[0][1], r[1][1], r[2][1])
        proj = v_dot(c0, c1)
        c1 = v_sub(c1, v_scale(c0, proj))
        n1 = v_norm(c1)
        c1 = v_scale(c1, 1.0 / n1)
        c2 = v_cross(c0, c1)
        self.R = (
            (c0[0], c1[0], c2[0]),
            (c0[1], c1[1], c2[1]),
            (c0[2], c1[2], c2[2]),
        )
        self.renormalizations += 1


# --------------------------------------------------------------------------- #
# Runner: feed a stream through an estimator and collect its trace
# --------------------------------------------------------------------------- #
@dataclass
class EstimateTrace:
    """Per-sample estimator output and diagnostics."""
    roll: List[float]
    pitch: List[float]
    bias_x: List[float]
    bias_y: List[float]
    accepted: int
    rejected_norm: int
    rejected_nis: int
    nis_mean: float


def run_estimator(stream: IMUStream, estimator: object) -> EstimateTrace:
    """Reset ``estimator`` on the first sample and step it through the stream."""
    n = len(stream)
    roll0, pitch0 = estimator.reset(stream.accel[0])  # type: ignore[attr-defined]
    rolls = [roll0]
    pitches = [pitch0]
    has_bias = hasattr(estimator, "bias")
    bx0, by0 = estimator.bias if has_bias else (0.0, 0.0)  # type: ignore[attr-defined]
    bias_x = [bx0]
    bias_y = [by0]
    dt = stream.dt
    for k in range(1, n):
        r, p = estimator.step(  # type: ignore[attr-defined]
            stream.gyro[k - 1], stream.gyro[k], stream.accel[k], dt)
        rolls.append(r)
        pitches.append(p)
        if has_bias:
            bx, by = estimator.bias  # type: ignore[attr-defined]
            bias_x.append(bx)
            bias_y.append(by)
        else:
            bias_x.append(0.0)
            bias_y.append(0.0)
    diag = estimator.diagnostics if hasattr(estimator, "diagnostics") else \
        {"accepted": 0, "rejected_norm": 0, "rejected_nis": 0, "nis_mean": 0.0}
    return EstimateTrace(rolls, pitches, bias_x, bias_y,
                         int(diag["accepted"]), int(diag["rejected_norm"]),
                         int(diag["rejected_nis"]), float(diag["nis_mean"]))


# --------------------------------------------------------------------------- #
# Error metrics
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ErrorStats:
    """Attitude error summary of one estimator over one set of samples."""
    count: int
    rmse_roll_deg: float
    rmse_pitch_deg: float
    rmse_tilt_deg: float
    mean_tilt_deg: float
    max_tilt_deg: float
    final_tilt_deg: float
    final_roll_err_deg: float
    final_pitch_err_deg: float


def compute_stats(stream: IMUStream, trace: EstimateTrace,
                  phase: Optional[str] = None) -> ErrorStats:
    """RMSE, max and final tilt error over the whole stream or one phase."""
    sq_roll = 0.0
    sq_pitch = 0.0
    sq_tilt = 0.0
    sum_tilt = 0.0
    max_tilt = 0.0
    count = 0
    last_i = -1
    for k in range(len(stream)):
        if phase is not None and stream.phase[k] != phase:
            continue
        th = stream.truth[k]
        dr = wrap_pi(trace.roll[k] - th.roll)
        dp = wrap_pi(trace.pitch[k] - th.pitch)
        te = tilt_error(trace.roll[k], trace.pitch[k], th)
        sq_roll += dr * dr
        sq_pitch += dp * dp
        sq_tilt += te * te
        sum_tilt += te
        if te > max_tilt:
            max_tilt = te
        count += 1
        last_i = k
    if count == 0:
        return ErrorStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    th = stream.truth[last_i]
    fr = wrap_pi(trace.roll[last_i] - th.roll)
    fp = wrap_pi(trace.pitch[last_i] - th.pitch)
    ft = tilt_error(trace.roll[last_i], trace.pitch[last_i], th)
    return ErrorStats(
        count=count,
        rmse_roll_deg=math.degrees(math.sqrt(sq_roll / count)),
        rmse_pitch_deg=math.degrees(math.sqrt(sq_pitch / count)),
        rmse_tilt_deg=math.degrees(math.sqrt(sq_tilt / count)),
        mean_tilt_deg=math.degrees(sum_tilt / count),
        max_tilt_deg=math.degrees(max_tilt),
        final_tilt_deg=math.degrees(ft),
        final_roll_err_deg=math.degrees(fr),
        final_pitch_err_deg=math.degrees(fp),
    )


def _header(text: str) -> None:
    """Print a report section header."""
    print()
    print(text)
    print("-" * len(text))


def _nan_free(values: Sequence[float]) -> bool:
    return all(v == v and abs(v) < 1e12 for v in values)


def main() -> int:
    print("=" * 78)
    print("IMU attitude estimation - complementary filter and 1D/2D error-state Kalman filters")
    print("=" * 78)
    tl = TIMELINE

    # ------------------------------------------------------------------ #
    _header("[1] Scenario and sensor model")
    print(f"    scenario           : {tl.duration:.0f} s humanoid trunk, sampled at "
          f"{tl.sample_rate:.0f} Hz ({int(tl.duration * tl.sample_rate)} samples)")
    print(f"    phases             : standing 0-{tl.walk_one[0]:.1f} s, walking "
          f"{tl.walk_one[0]:.1f}-{tl.walk_one[1]:.1f} s, push recovery "
          f"{tl.walk_one[1]:.1f}-{tl.walk_two[0]:.1f} s,")
    print(f"                         walking {tl.walk_two[0]:.1f}-{tl.walk_two[1]:.1f} s, "
          f"slow lean {tl.lean_window[0]:.0f}-{tl.lean_window[1]:.0f} s, standing to "
          f"{tl.duration:.0f} s")
    print(f"    step frequency     : {tl.step_frequency:.2f} steps/s, "
          f"{len(HEEL_STRIKES)} heel strikes with 7.5 Hz transients")
    print(f"    push               : {tl.push_start:.1f} s, damped excursion of amplitude "
          f"0.46 rad ({math.degrees(0.46):.1f} deg) with a 1.15 s decay")
    n_p = NOISE
    dt = 1.0 / tl.sample_rate
    print(f"    gyro noise density : {n_p.gyro_noise_density:.2e} rad/s/rtHz "
          f"-> {math.degrees(n_p.gyro_noise_density / math.sqrt(dt)):.3f} deg/s per sample")
    print(f"    accel noise density: {n_p.accel_noise_density:.2e} m/s^2/rtHz "
          f"-> {n_p.accel_noise_density / math.sqrt(dt):.4f} m/s^2 per sample")
    print(f"    gyro switch-on bias: {v_str(n_p.gyro_bias, 7, 4)} rad/s "
          f"= {v_str(tuple(math.degrees(b) for b in n_p.gyro_bias), 7, 3)} deg/s")
    print(f"    bias random walk   : {n_p.gyro_bias_random_walk:.1e} rad/s/rt(s) "
          f"({math.degrees(n_p.gyro_bias_random_walk):.1e} deg/s/rt(s))")
    print(f"    gravity            : {n_p.gravity:.5f} m/s^2")
    assert abs(tl.duration * tl.sample_rate - round(tl.duration * tl.sample_rate)) < 1e-9

    # ------------------------------------------------------------------ #
    _header("[2] Model identities (quaternions, dual numbers, strapdown)")
    # The truth trajectory is written once over dual numbers; evaluating it at
    # Dual(t, 1) yields the exact time derivative, so the body rate that drives
    # the gyroscope is audited against an independent quaternion difference.
    h = 1e-6
    worst_rate = 0.0
    for t0 in (0.4, 3.0, 7.25, 13.7, 18.55, 21.0, 33.3, 46.0, 52.0, 58.0):
        plus = quat_from_euler(*[a.v for a in trunk_euler(Dual(t0 + h, 1.0))])
        minus = quat_from_euler(*[a.v for a in trunk_euler(Dual(t0 - h, 1.0))])
        s0 = truth_state(t0)
        q0 = s0.quat
        # dq/dt = 0.5 q (x) (0, omega)  ->  omega = 2 * vee(q* (x) dq/dt)
        dq = tuple((plus[i] - minus[i]) / (2.0 * h) for i in range(4))
        qconj = (q0[0], -q0[1], -q0[2], -q0[3])
        prod = quat_mul(qconj, dq)
        omega_fd = (2.0 * prod[1], 2.0 * prod[2], 2.0 * prod[3])
        worst_rate = max(worst_rate,
                         max(abs(omega_fd[i] - s0.omega[i]) for i in range(3)))
    print(f"    body rate check     : quaternion central difference vs analytic omega, "
          f"max error {worst_rate:.1e} rad/s")
    st = truth_state(13.7)
    print(f"    at t = 13.7 s       : omega = ({st.omega[0]:+.4f}, {st.omega[1]:+.4f}, "
          f"{st.omega[2]:+.4f}) rad/s")
    assert worst_rate < 1e-6, "the dual-number derivative must match the quaternion rate"

    td = Dual(13.7, 1.0)
    r_d, p_d, y_d = trunk_euler(td)
    print(f"    dual-number d/dt    : roll_dot = {r_d.d:+.4f}, pitch_dot = {p_d.d:+.4f}, "
          f"yaw_dot = {y_d.d:+.4f} rad/s")
    print(f"    -> body rate        : omega = ({st.omega[0]:+.4f}, {st.omega[1]:+.4f}, "
          f"{st.omega[2]:+.4f}) rad/s via the ZYX Euler-rate mapping")

    # Quaternion vs rotation-matrix agreement, and the ZYX Euler round trip.
    worst_q = 0.0
    worst_e = 0.0
    for k in range(0, int(tl.duration * tl.sample_rate), 97):
        s_k = truth_state(k * dt)
        r_from_e = mat_mul(rot_y(s_k.pitch), rot_x(s_k.roll))
        r_from_e = mat_mul(rot_z(s_k.yaw), r_from_e)
        r_from_q = quat_to_mat3(s_k.quat)
        worst_q = max(worst_q, max(abs(r_from_e[i][j] - r_from_q[i][j])
                                   for i in range(3) for j in range(3)))
        e_back = euler_from_quat(s_k.quat)
        worst_e = max(worst_e, abs(wrap_pi(e_back[0] - s_k.roll)),
                      abs(wrap_pi(e_back[1] - s_k.pitch)), abs(wrap_pi(e_back[2] - s_k.yaw)))
    print(f"    quaternion vs matrix: max |R(q) - R_z R_y R_x| = {worst_q:.1e}")
    print(f"    Euler round trip    : max angle error = {worst_e:.1e} rad")
    assert worst_q < 1e-15 and worst_e < 1e-12

    # The accelerometer tilt observation is exact for the body-frame up vector.
    worst_tilt = 0.0
    for roll_deg in (-30.0, -10.0, 0.0, 12.0, 25.0):
        for pitch_deg in (-20.0, -5.0, 0.0, 8.0, 18.0):
            u = up_vector(math.radians(roll_deg), math.radians(pitch_deg))
            a = v_scale(u, n_p.gravity)
            r_est, p_est = accel_tilt(a)
            worst_tilt = max(worst_tilt, abs(math.degrees(r_est) - roll_deg),
                             abs(math.degrees(p_est) - pitch_deg))
    print(f"    accel tilt inverse  : max error over 25 (roll, pitch) pairs = "
          f"{worst_tilt:.1e} deg")
    assert worst_tilt < 1e-10

    # Integration consistency: the synthesised body rate must rotate the truth
    # attitude from t to t + h. This is the exact kinematics the filters assume.
    h = 1e-6
    worst_step = 0.0
    for k in range(0, int(tl.duration * tl.sample_rate), 613):
        t0 = k * dt
        s0 = truth_state(t0)
        s1 = truth_state(t0 + h)
        r_step = mat_mul(mat_transpose(quat_to_mat3(s0.quat)), quat_to_mat3(s1.quat))
        r_pred = mat3_from_rotvec(v_scale(s0.omega, h))
        worst_step = max(worst_step, max(abs(r_step[i][j] - r_pred[i][j])
                                         for i in range(3) for j in range(3)))
    print(f"    strapdown identity  : max |R(t)^T R(t+h) - Exp(omega h)| = {worst_step:.1e} "
          f"(h = {h:.0e} s)")
    assert worst_step < 1e-8

    # ------------------------------------------------------------------ #
    _header("[3] Synthetic stream: ranges and impact content")
    stream = generate_stream(NOISE, tl.duration, tl.sample_rate, seed=1)
    m = len(stream)
    roll_deg = [math.degrees(s.roll) for s in stream.truth]
    pitch_deg = [math.degrees(s.pitch) for s in stream.truth]
    yaw_deg = [math.degrees(s.yaw) for s in stream.truth]
    print(f"    true roll          : {min(roll_deg):+.2f} .. {max(roll_deg):+.2f} deg")
    print(f"    true pitch         : {min(pitch_deg):+.2f} .. {max(pitch_deg):+.2f} deg")
    print(f"    true yaw           : {min(yaw_deg):+.2f} .. {max(yaw_deg):+.2f} deg")
    body_rates = [(s.omega[0], s.omega[1], s.omega[2]) for s in stream.truth]
    peak_rate = max(abs(w[1]) for w in body_rates)
    print(f"    peak body rate     : {peak_rate:.3f} rad/s about y "
          f"({math.degrees(peak_rate):.0f} deg/s) during the push")
    norms = [v_norm(a) for a in stream.accel]
    print(f"    accel norm         : {min(norms):.2f} .. {max(norms):.2f} m/s^2 "
          f"(gravity {n_p.gravity:.2f})")
    walk_dev = [abs(v_norm(stream.accel[k]) - n_p.gravity)
                for k in range(m) if stream.phase[k] == "walking"]
    stand_dev = [abs(v_norm(stream.accel[k]) - n_p.gravity)
                 for k in range(m) if stream.phase[k] == "standing"]
    print(f"    |norm - g| walking : median {sorted(walk_dev)[len(walk_dev) // 2]:.2f} m/s^2, "
          f"99th pct {sorted(walk_dev)[int(0.99 * len(walk_dev))]:.2f} m/s^2")
    print(f"    |norm - g| standing: median {sorted(stand_dev)[len(stand_dev) // 2]:.3f} m/s^2, "
          f"max {max(stand_dev):.3f} m/s^2")
    tilt_only_err = max(math.degrees(abs(accel_tilt(a)[1] - s.pitch))
                        for a, s in zip(stream.accel, stream.truth))
    print(f"    accel tilt error   : up to {tilt_only_err:.1f} deg in pitch while walking "
          f"(linear acceleration, not noise)")
    assert max(norms) > 1.5 * n_p.gravity, "heel strikes must produce norm spikes"
    assert max(abs(r) for r in roll_deg) < 12.0
    assert max(pitch_deg) > 15.0, "the push must produce a visible pitch excursion"

    # ------------------------------------------------------------------ #
    _header("[4] Baseline: raw gyroscope integration (no bias correction)")
    gyro_tr = run_estimator(stream, GyroOnly())
    gyro_stats = compute_stats(stream, gyro_tr)
    bias_mag = v_norm(n_p.gyro_bias)
    print(f"    bias magnitude     : {bias_mag:.4f} rad/s = {math.degrees(bias_mag):.2f} deg/s")
    for seconds in (10, 30):
        k = seconds * int(tl.sample_rate)
        drift = math.degrees(tilt_error(gyro_tr.roll[k], gyro_tr.pitch[k], stream.truth[k]))
        print(f"    drift after {seconds:2d} s   : {drift:8.2f} deg")
    print(f"    drift after 60 s   : {gyro_stats.final_tilt_deg:8.2f} deg")
    print(f"    tilt RMSE          : {gyro_stats.rmse_tilt_deg:8.2f} deg")
    print(f"    predicted b*t      : {math.degrees(bias_mag * 10.0):8.2f} deg at 10 s, "
          f"{math.degrees(bias_mag * 60.0):8.2f} deg at 60 s")
    assert gyro_stats.final_tilt_deg > 60.0, "pure integration must have drifted far"
    assert abs(gyro_stats.final_tilt_deg - math.degrees(bias_mag * 60.0)) < 15.0

    # ------------------------------------------------------------------ #
    _header("[5] Baseline: accelerometer-only tilt")
    accel_tr = run_estimator(stream, AccelOnly())
    accel_stats = compute_stats(stream, accel_tr)
    print(f"    tilt RMSE (all)    : {accel_stats.rmse_tilt_deg:8.3f} deg")
    for ph in ("standing", "walking", "push"):
        print(f"    tilt RMSE {ph:<9}: "
              f"{compute_stats(stream, accel_tr, ph).rmse_tilt_deg:8.3f} deg")
    print(f"    max error          : {accel_stats.max_tilt_deg:8.3f} deg")
    assert accel_stats.rmse_tilt_deg < 5.0
    assert compute_stats(stream, accel_tr, "walking").rmse_tilt_deg > \
        3.0 * compute_stats(stream, accel_tr, "standing").rmse_tilt_deg, \
        "the accelerometer alone is much worse while the robot walks"

    # ------------------------------------------------------------------ #
    _header("[6] Complementary filter: fixed gain vs adaptive gain")
    cf_fixed = ComplementaryFilter(0.5, adaptive=False)
    cf_fixed_tr = run_estimator(stream, cf_fixed)
    cf_fixed_stats = compute_stats(stream, cf_fixed_tr)
    cf_ad = ComplementaryFilter()
    cf_ad_tr = run_estimator(stream, cf_ad)
    cf_ad_stats = compute_stats(stream, cf_ad_tr)

    print(f"    fixed (tau = 0.5 s)      tilt RMSE {cf_fixed_stats.rmse_tilt_deg:6.3f} deg   "
          f"max {cf_fixed_stats.max_tilt_deg:5.2f} deg   standing "
          f"{compute_stats(stream, cf_fixed_tr, 'standing').rmse_tilt_deg:5.2f} deg")
    print(f"    adaptive (tau = 0.2 s)   tilt RMSE {cf_ad_stats.rmse_tilt_deg:6.3f} deg   "
          f"max {cf_ad_stats.max_tilt_deg:5.2f} deg   standing "
          f"{compute_stats(stream, cf_ad_tr, 'standing').rmse_tilt_deg:5.2f} deg")
    print(f"    gating parameters        norm_scale {cf_ad.norm_scale:.1f} m/s^2, "
          f"innovation soft gate {math.degrees(cf_ad.innovation_soft):.1f} deg, "
          f"floor weight {cf_ad.min_weight:.2f}")
    print(f"    samples down-weighted    {cf_ad.gated_steps} of {cf_ad.total_steps} "
          f"({100.0 * cf_ad.gated_steps / cf_ad.total_steps:.1f} %)")
    heel = [t for t, _ in HEEL_STRIKES]
    near = sum(1 for k in cf_ad.gated_indices
               if min(abs(stream.time[k] - t) for t in heel) < 0.06)
    print(f"    ... of which at a heel strike (-60 ms to +60 ms): {near} of "
          f"{cf_ad.gated_steps} ({100.0 * near / max(cf_ad.gated_steps, 1):.0f} %)")

    # Steady-state bias offset of a fixed blend: the filter trades bias for
    # robustness, and the offset is b * tau by construction.
    tail = range(int(0.92 * m), m)

    def _mean_offset(trace_in: EstimateTrace) -> Tuple[float, float]:
        dr = sum(trace_in.roll[k] - stream.truth[k].roll for k in tail) / len(tail)
        dp = sum(trace_in.pitch[k] - stream.truth[k].pitch for k in tail) / len(tail)
        return math.degrees(dr), math.degrees(dp)

    off_roll, off_pitch = _mean_offset(cf_fixed_tr)
    ad_roll, ad_pitch = _mean_offset(cf_ad_tr)
    pred_roll = math.degrees(n_p.gyro_bias[0] * 0.5)
    pred_pitch = math.degrees(n_p.gyro_bias[1] * 0.5)
    print(f"    fixed-blend bias offset  roll {off_roll:+.3f} deg (b*tau = {pred_roll:+.3f}), "
          f"pitch {off_pitch:+.3f} deg (b*tau = {pred_pitch:+.3f})")
    print(f"    adaptive offset          roll {ad_roll:+.3f} deg, pitch {ad_pitch:+.3f} deg")
    print(f"    -> a fixed blend cannot do better than b*tau; only a bias state can.")
    assert cf_fixed_stats.rmse_tilt_deg < accel_stats.rmse_tilt_deg
    assert cf_fixed_stats.rmse_tilt_deg < gyro_stats.rmse_tilt_deg
    assert abs(off_roll - pred_roll) < 0.25 * abs(pred_roll) + 0.05
    assert abs(off_pitch - pred_pitch) < 0.25 * abs(pred_pitch) + 0.05
    assert cf_ad_stats.final_tilt_deg < 0.5 * cf_fixed_stats.final_tilt_deg, \
        "the adaptive filter must remove most of the bias offset"
    assert cf_ad.gated_steps > 50

    # ------------------------------------------------------------------ #
    _header("[7] Error-state Kalman filter, one two-state filter per axis")
    kf1 = ESKF1D()
    kf1_tr = run_estimator(stream, kf1)
    kf1_stats = compute_stats(stream, kf1_tr)
    print(f"    state per axis     : [angle, gyro bias], 2x2 covariance, H = [1, 0]")
    print(f"    process noise      : Q = diag(({ESKF1DSettings().gyro_noise_density:.1e})^2 dt, "
          f"({ESKF1DSettings().gyro_bias_random_walk:.1e})^2 dt)")
    print(f"    measurement noise  : R = (accel density)^2 / (dt g^2) = "
          f"{(ESKF1DSettings().accel_noise_density ** 2 / (dt * n_p.gravity ** 2)):.1e} rad^2")
    print(f"    gates              : |norm - g| < {ESKF1DSettings().accel_norm_gate:.2f} m/s^2, "
          f"NIS < {ESKF1DSettings().nis_gate:.2f} (chi^2, 1 dof, 99.9 %)")
    print(f"    tilt RMSE          : {kf1_stats.rmse_tilt_deg:6.3f} deg   max "
          f"{kf1_stats.max_tilt_deg:5.2f} deg   final {kf1_stats.final_tilt_deg:5.3f} deg")
    bx_true, by_true = stream.bias[-1][0], stream.bias[-1][1]
    bx_est, by_est = kf1.bias
    print(f"    bias estimate x    : {bx_est:+.5f} rad/s (true {bx_true:+.5f}, "
          f"error {abs(bx_est - bx_true):.1e})")
    print(f"    bias estimate y    : {by_est:+.5f} rad/s (true {by_true:+.5f}, "
          f"error {abs(by_est - by_true):.1e})")
    d1 = kf1.diagnostics
    print(f"    updates            : {d1['accepted']:.0f} accepted, "
          f"{d1['rejected_norm']:.0f} norm-gated, {d1['rejected_nis']:.0f} NIS-gated, "
          f"mean NIS {d1['nis_mean']:.2f}")
    print(f"    bias error at 10 s : x {abs(kf1_tr.bias_x[2000] - stream.bias[2000][0]):.1e}, "
          f"y {abs(kf1_tr.bias_y[2000] - stream.bias[2000][1]):.1e} rad/s")
    print(f"    bias error at 30 s : x {abs(kf1_tr.bias_x[6000] - stream.bias[6000][0]):.1e}, "
          f"y {abs(kf1_tr.bias_y[6000] - stream.bias[6000][1]):.1e} rad/s")
    print(f"    bias error at 60 s : x {abs(bx_est - bx_true):.1e}, "
          f"y {abs(by_est - by_true):.1e} rad/s")
    assert kf1_stats.rmse_tilt_deg < 0.5 * cf_ad_stats.rmse_tilt_deg
    assert abs(bx_est - bx_true) < 2e-3 and abs(by_est - by_true) < 2e-3
    assert abs(kf1_tr.bias_x[2000] - stream.bias[2000][0]) < 2e-3
    assert 0.5 < d1["nis_mean"] < 2.0, "the averaged NIS of accepted updates must be about 1"

    # ------------------------------------------------------------------ #
    _header("[8] Coupled two-axis ESKF on SO(3) (4 states, full specific force)")
    kf2 = ESKF2D()
    kf2_tr = run_estimator(stream, kf2)
    kf2_stats = compute_stats(stream, kf2_tr)
    print(f"    nominal state      : R in SO(3) kept in the yaw-zero gauge, bias (bx, by)")
    print(f"    error state        : [e_x, e_y, db_x, db_y], world-frame tilt error")
    print(f"    innovation         : 3-vector specific-force residual, H = [R^T [g]_x[:, :2], 0]")
    print(f"    gates              : |norm - g| < {ESKF2DSettings().accel_norm_gate:.2f} m/s^2, "
          f"tilt-plane NIS < {ESKF2DSettings().nis_gate:.2f} (chi^2, 2 dof, 99.9 %)")
    print(f"    tilt RMSE          : {kf2_stats.rmse_tilt_deg:6.3f} deg   max "
          f"{kf2_stats.max_tilt_deg:5.2f} deg   final {kf2_stats.final_tilt_deg:5.3f} deg")
    print(f"    bias estimate      : ({kf2.bias[0]:+.5f}, {kf2.bias[1]:+.5f}) rad/s, "
          f"true ({bx_true:+.5f}, {by_true:+.5f})")
    d2 = kf2.diagnostics
    print(f"    updates            : {d2['accepted']:.0f} accepted, "
          f"{d2['rejected_norm']:.0f} norm-gated, {d2['rejected_nis']:.0f} NIS-gated, "
          f"mean NIS {d2['nis_mean']:.2f} (expect 2)")
    print(f"    covariance trace   : {sum(kf2.P[i][i] for i in range(4)):.2e}")
    p_eigs = symmetric_eigenvalues(kf2.P)
    print(f"    covariance eigen   : {', '.join(f'{e:.1e}' for e in p_eigs)} (all > 0)")
    print(f"    R orthonormality   : max |R^T R - I| = {mat_orthonormality_error(kf2.R):.1e} "
          f"({kf2.renormalizations} Gram-Schmidt passes)")
    print(f"    roll / pitch RMSE  : {kf2_stats.rmse_roll_deg:.3f} deg / "
          f"{kf2_stats.rmse_pitch_deg:.3f} deg")

    # The heading gauge is a design choice, not an accuracy trick: measure both ways.
    gauge_on = []
    gauge_off = []
    yaw_off = 0.0
    for seed in (1, 2, 3):
        g_stream = generate_stream(NOISE, tl.duration, tl.sample_rate, seed=seed)
        gauge_on.append(compute_stats(g_stream, run_estimator(g_stream, ESKF2D())).rmse_tilt_deg)
        est_off = ESKF2D(ESKF2DSettings(gauge_yaw=False))
        tr_off = run_estimator(g_stream, est_off)
        gauge_off.append(compute_stats(g_stream, tr_off).rmse_tilt_deg)
        if seed == 1:
            yaw_off = math.degrees(abs(math.atan2(est_off.R[1][0], est_off.R[0][0])))
    print(f"    heading gauge      : RMSE {sum(gauge_on) / 3:.3f} deg with, "
          f"{sum(gauge_off) / 3:.3f} deg without (tilt is heading-invariant)")
    print(f"                         but without it the nominal yaw reaches {yaw_off:.1f} deg in "
          f"60 s from the unestimated gyro z bias")
    assert abs(sum(gauge_on) / 3 - sum(gauge_off) / 3) < 0.05
    assert yaw_off > 5.0
    assert kf2_stats.rmse_tilt_deg < 0.5 * cf_ad_stats.rmse_tilt_deg
    assert p_eigs[0] > 0.0 and p_eigs[-1] < 1e-2
    assert mat_orthonormality_error(kf2.R) < 1e-10
    assert 1.0 < d2["nis_mean"] < 3.5, "the roll-out NIS must be consistent with 2 DOF"

    # ------------------------------------------------------------------ #
    _header("[9] Head to head: tilt RMSE by phase (degrees)")
    print(f"    {'estimator':<26}{'all':>8}{'standing':>10}{'walking':>9}{'push':>8}{'lean':>8}"
          f"{'max':>8}{'final':>8}")
    rows = (("gyroscope only", gyro_tr), ("accelerometer only", accel_tr),
            ("complementary fixed", cf_fixed_tr), ("complementary adaptive", cf_ad_tr),
            ("ESKF 1D (per axis)", kf1_tr), ("ESKF 2D (coupled)", kf2_tr))
    for name, tr in rows:
        s_all = compute_stats(stream, tr)
        cells = [compute_stats(stream, tr, ph).rmse_tilt_deg for ph in PHASE_ORDER]
        print(f"    {name:<26}{s_all.rmse_tilt_deg:>8.3f}"
              + "".join(f"{c:>10.2f}" if i == 0 else f"{c:>9.2f}" if i == 1 else
                        f"{c:>8.2f}" for i, c in enumerate(cells))
              + f"{s_all.max_tilt_deg:>8.2f}{s_all.final_tilt_deg:>8.2f}")
    best = min(kf1_stats.rmse_tilt_deg, kf2_stats.rmse_tilt_deg)
    assert best < 0.5 * cf_ad_stats.rmse_tilt_deg
    assert cf_fixed_stats.rmse_tilt_deg < gyro_stats.rmse_tilt_deg
    # The adaptive blend trades a hair of walking RMSE for standing accuracy and
    # spike rejection: it is within 5 % of the fixed blend over the whole run.
    assert cf_ad_stats.rmse_tilt_deg < 1.05 * cf_fixed_stats.rmse_tilt_deg
    assert compute_stats(stream, kf2_tr, "push").rmse_tilt_deg < 0.5

    # ------------------------------------------------------------------ #
    _header("[10] Impact / glitch rejection (single-sample accelerometer outliers)")
    stand_only = Timeline(walk_one=(0.0, 0.0), walk_two=(0.0, 0.0), push_start=1e9,
                          lean_window=(1e9, 1e9 + 1.0))
    fs = 200.0
    glitch_times = (2.5, 4.0, 5.5, 7.0, 8.5, 10.0, 11.5, 13.0, 14.5, 16.0, 17.5, 19.0)
    glitch_deltas = ((18, 30, -12), (-28, 12, 20), (10, -40, 25), (45, 8, 35), (-20, 22, 18),
                     (15, 35, -30), (30, -15, 20), (-35, 25, 10), (22, 18, 42), (-12, -30, 15),
                     (38, 20, 10), (25, -25, -35))
    glitches = {int(round(t * fs)): d for t, d in zip(glitch_times, glitch_deltas)}
    glitch_stream = generate_stream(NOISE, 20.0, fs, seed=7, glitches=glitches, tl=stand_only)
    spike_norms = [v_norm(d) for d in glitch_deltas]
    print(f"    scenario           : 20 s standing, {len(glitches)} one-sample spikes adding "
          f"{min(spike_norms):.0f}-{max(spike_norms):.0f} m/s^2 "
          f"({min(spike_norms) / n_p.gravity:.1f}x-{max(spike_norms) / n_p.gravity:.1f}x gravity)")
    print(f"    {'estimator':<26}{'RMSE':>9}{'max':>8}{'final':>8}"
          f"{'norm-gated':>12}{'NIS-gated':>11}")
    glitch_res = {}
    for name, est in (("complementary fixed", ComplementaryFilter(0.5, adaptive=False)),
                      ("complementary adaptive", ComplementaryFilter()),
                      ("ESKF 1D", ESKF1D()), ("ESKF 2D", ESKF2D()),
                      ("ESKF 2D, gates off", ESKF2D(ESKF2DSettings(accel_norm_gate=1e9,
                                                                   nis_gate=1e12)))):
        tr = run_estimator(glitch_stream, est)
        s = compute_stats(glitch_stream, tr)
        glitch_res[name] = s.max_tilt_deg
        print(f"    {name:<26}{s.rmse_tilt_deg:>9.3f}{s.max_tilt_deg:>8.3f}"
              f"{s.final_tilt_deg:>8.3f}{tr.rejected_norm:>12}{tr.rejected_nis:>11}")
    assert glitch_res["ESKF 1D"] < 0.5 * glitch_res["ESKF 2D, gates off"], \
        "gating must reject the spikes"
    assert glitch_res["ESKF 2D"] < glitch_res["ESKF 2D, gates off"]
    assert glitch_res["complementary adaptive"] < glitch_res["complementary fixed"]

    # ------------------------------------------------------------------ #
    _header("[11] Sustained linear acceleration: 2.5 m/s^2 forward for 3 s")
    base = generate_stream(NOISE, 20.0, fs, seed=11, tl=stand_only)
    accel_biased = list(base.accel)
    acc_world = (2.5, 0.0, 0.0)
    for k in range(len(base)):
        if 5.0 <= base.time[k] < 8.0:
            rot_bw = mat_transpose(quat_to_mat3(base.truth[k].quat))
            accel_biased[k] = v_add(accel_biased[k], mat_vec(rot_bw, acc_world))
    lin_stream = IMUStream(base.dt, base.time, base.gyro, accel_biased, base.truth,
                           base.bias, base.phase)
    print(f"    the accelerometer now reads a tilt of "
          f"{math.degrees(math.atan2(2.5, n_p.gravity)):.1f} deg that does not exist")
    print(f"    {'estimator':<26}{'max error':>11}{'error at 8 s':>14}{'error at 12 s':>14}")
    lin_res = {}
    for name, est in (("complementary fixed", ComplementaryFilter(0.5, adaptive=False)),
                      ("complementary adaptive", ComplementaryFilter()),
                      ("ESKF 1D", ESKF1D()), ("ESKF 2D", ESKF2D()),
                      ("ESKF 2D, gates off", ESKF2D(ESKF2DSettings(accel_norm_gate=1e9,
                                                                   nis_gate=1e12)))):
        tr = run_estimator(lin_stream, est)
        errs = [math.degrees(tilt_error(tr.roll[k], tr.pitch[k], lin_stream.truth[k]))
                for k in range(len(lin_stream))]
        lin_res[name] = max(errs)
        print(f"    {name:<26}{max(errs):>11.2f}{errs[int(8.0 * fs)]:>14.2f}"
              f"{errs[int(12.0 * fs)]:>14.2f}")
    assert lin_res["ESKF 2D"] < 1.0, "the NIS gate must reject a sustained false tilt"
    assert lin_res["complementary adaptive"] > 5.0, \
        "a blend without a bias state cannot absorb a sustained linear acceleration"

    # ------------------------------------------------------------------ #
    _header("[12] Monte Carlo: 8 independent noise realisations (60 s each)")
    seeds = range(1, 9)
    mc = {name: [] for name in ("complementary fixed", "complementary adaptive", "ESKF 1D",
                                "ESKF 2D")}
    for seed in seeds:
        s_stream = generate_stream(NOISE, tl.duration, tl.sample_rate, seed=seed)
        for name, est in (("complementary fixed", ComplementaryFilter(0.5, adaptive=False)),
                          ("complementary adaptive", ComplementaryFilter()),
                          ("ESKF 1D", ESKF1D()), ("ESKF 2D", ESKF2D())):
            mc[name].append(compute_stats(s_stream, run_estimator(s_stream, est)).rmse_tilt_deg)
    print(f"    {'estimator':<26}{'mean RMSE':>11}{'std':>8}{'min':>8}{'max':>8}")
    for name, vals in mc.items():
        mean = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        print(f"    {name:<26}{mean:>11.3f}{sd:>8.3f}{min(vals):>8.3f}{max(vals):>8.3f}")
    for name in mc:
        assert _nan_free(mc[name])
    assert sum(mc["ESKF 1D"]) / len(seeds) < 0.35
    assert sum(mc["ESKF 2D"]) / len(seeds) < 0.35
    assert sum(mc["complementary adaptive"]) / len(seeds) < \
        sum(mc["complementary fixed"]) / len(seeds) * 1.05

    # ------------------------------------------------------------------ #
    _header("[13] Numerical stability over a 15-minute run (108,000 samples)")
    long_res = _long_run(duration=900.0, sample_rate=200.0, seed=3, period=tl.duration)
    print(f"    scenario           : the 60 s loop repeated 15 times, gyro bias random walk "
          f"continues")
    print(f"    ESKF 2D covariance : trace {long_res['trace_first']:.1e} after 1 min -> "
          f"{long_res['trace_last']:.1e} after 15 min")
    print(f"    covariance eigen   : {long_res['eig_min']:.1e} .. {long_res['eig_max']:.1e} "
          f"(positive definite: {long_res['spd']})")
    print(f"    R orthonormality   : {long_res['orth']:.1e} (worst mid-run "
          f"{long_res['orth_mid']:.1e})")
    print(f"    last-2-minute error: ESKF 1D max {long_res['max1']:.3f} deg, "
          f"ESKF 2D max {long_res['max2']:.3f} deg (the loop repeats every 60 s,")
    print(f"                         so this samples 15 cycles rather than 15 new minutes)")
    print(f"    bias after 15 min  : ESKF 2D ({long_res['bias2'][0]:+.5f}, "
          f"{long_res['bias2'][1]:+.5f}) vs true ({long_res['bias_true'][0]:+.5f}, "
          f"{long_res['bias_true'][1]:+.5f})")
    print(f"    finite everywhere  : {long_res['finite']}")
    assert long_res["spd"], "the covariance must stay positive definite"
    assert long_res["orth"] < 1e-10
    assert long_res["max2"] < 1.0 and long_res["max1"] < 1.0
    assert long_res["finite"]
    assert long_res["trace_last"] < 1e-4, "the covariance must not grow without bound"
    assert abs(long_res["bias2"][0] - long_res["bias_true"][0]) < 2e-3
    assert abs(long_res["bias2"][1] - long_res["bias_true"][1]) < 2e-3

    # ------------------------------------------------------------------ #
    _header("[14] Summary")
    print("    ALL CHECKS PASSED")
    print(f"    - the analytic trajectory, its exact dual-number derivative and the")
    print(f"      synthesised gyroscope agree to {worst_step:.0e} (strapdown identity)")
    print(f"    - raw gyroscope integration drifts {gyro_stats.final_tilt_deg:.0f} deg in 60 s, i.e.")
    print(f"      exactly the {math.degrees(bias_mag):.1f} deg/s switch-on bias times time")
    print(f"    - the accelerometer alone is good to "
          f"{compute_stats(stream, accel_tr, 'standing').rmse_tilt_deg:.2f} deg standing and "
          f"{compute_stats(stream, accel_tr, 'walking').rmse_tilt_deg:.1f} deg walking")
    print(f"    - a fixed complementary blend (tau = 0.5 s) reaches "
          f"{cf_fixed_stats.rmse_tilt_deg:.2f} deg but keeps a b*tau offset of "
          f"{off_roll:+.2f}/{off_pitch:+.2f} deg")
    print(f"    - adaptive gating cuts that offset to {ad_roll:+.2f}/{ad_pitch:+.2f} deg and")
    print(f"      reduces spike pickup "
          f"{glitch_res['complementary fixed'] / glitch_res['complementary adaptive']:.1f}x")
    print(f"    - ESKF 1D: {kf1_stats.rmse_tilt_deg:.2f} deg RMSE, bias learned to "
          f"{abs(bx_est - bx_true):.1e} rad/s")
    print(f"    - ESKF 2D: {kf2_stats.rmse_tilt_deg:.2f} deg RMSE, NIS "
          f"{d2['nis_mean']:.2f} (2 DOF consistent), R orthonormal to "
          f"{mat_orthonormality_error(kf2.R):.0e}")
    print(f"    - gating rejects {len(glitches)} spikes (max error {glitch_res['ESKF 2D']:.2f} deg vs "
          f"{glitch_res['ESKF 2D, gates off']:.2f} ungated) and a sustained 2.5 m/s^2")
    print(f"      acceleration ({lin_res['ESKF 2D']:.2f} deg vs "
          f"{lin_res['complementary adaptive']:.1f} deg for the adaptive blend)")
    print(f"    - 15 simulated minutes (108,000 samples): the covariance stays positive")
    print(f"      definite and constant, R orthonormal to {long_res['orth']:.0e}, the error stays")
    lr_bias_err = max(abs(long_res['bias2'][0] - long_res['bias_true'][0]),
                      abs(long_res['bias2'][1] - long_res['bias_true'][1]))
    print(f"      below {long_res['max2']:.2f} deg and the bias within {lr_bias_err:.0e} rad/s")
    print(f"      of a bias that is itself random-walking")
    print("=" * 78)
    return 0


def _long_run(duration: float, sample_rate: float, seed: int, period: float) -> Dict[str, object]:
    """Feed a long periodic stream through both Kalman filters, sampling on the fly.

    Simulating 15 minutes at 200 Hz in memory would hold 180,000 truth states;
    instead the IMU is generated one sample at a time, both filters are stepped
    immediately, and only the diagnostics are kept.
    """
    rng = random.Random(seed)
    dt = 1.0 / sample_rate
    n = int(round(duration * sample_rate))
    p = NOISE
    sigma_g = p.gyro_noise_density / math.sqrt(dt)
    sigma_a = p.accel_noise_density / math.sqrt(dt)
    sigma_b = p.gyro_bias_random_walk * math.sqrt(dt)
    bias = [p.gyro_bias[0], p.gyro_bias[1], p.gyro_bias[2]]

    est2 = ESKF2D()
    est1 = ESKF1D()
    first = truth_state(0.0, period=period)
    rot_bw = mat_transpose(quat_to_mat3(first.quat))
    f0 = mat_vec(rot_bw, (first.lin_accel_world[0], first.lin_accel_world[1],
                          first.lin_accel_world[2] + p.gravity))
    a0 = (f0[0] + rng.gauss(0.0, sigma_a), f0[1] + rng.gauss(0.0, sigma_a),
          f0[2] + rng.gauss(0.0, sigma_a))
    g0 = (first.omega[0] + bias[0] + rng.gauss(0.0, sigma_g),
          first.omega[1] + bias[1] + rng.gauss(0.0, sigma_g),
          first.omega[2] + bias[2] + rng.gauss(0.0, sigma_g))
    est2.reset(a0)
    est1.reset(a0)
    prev_gyro = g0

    sq1 = sq2 = 0.0
    count = 0
    max1 = max2 = 0.0
    trace_first = sum(est2.P[i][i] for i in range(4))
    trace_last = trace_first
    orth = 0.0
    orth_mid = 0.0
    finite = True
    window_start = duration - 120.0
    check_at = int(60.0 * sample_rate)

    for k in range(1, n):
        t = k * dt
        st = truth_state(t, period=period)
        for i in range(3):
            bias[i] += rng.gauss(0.0, sigma_b)
        gyro = (st.omega[0] + bias[0] + rng.gauss(0.0, sigma_g),
                st.omega[1] + bias[1] + rng.gauss(0.0, sigma_g),
                st.omega[2] + bias[2] + rng.gauss(0.0, sigma_g))
        rot_bw = mat_transpose(quat_to_mat3(st.quat))
        fw = (st.lin_accel_world[0], st.lin_accel_world[1], st.lin_accel_world[2] + p.gravity)
        fb = mat_vec(rot_bw, fw)
        accel = (fb[0] + rng.gauss(0.0, sigma_a), fb[1] + rng.gauss(0.0, sigma_a),
                 fb[2] + rng.gauss(0.0, sigma_a))
        r2, p2 = est2.step(prev_gyro, gyro, accel, dt)
        r1, p1 = est1.step(prev_gyro, gyro, accel, dt)
        prev_gyro = gyro
        if t >= window_start:
            e1 = tilt_error(r1, p1, st)
            e2 = tilt_error(r2, p2, st)
            sq1 += e1 * e1
            sq2 += e2 * e2
            max1 = max(max1, e1)
            max2 = max(max2, e2)
            count += 1
        if k == check_at:
            trace_first = sum(est2.P[i][i] for i in range(4))
        if k % 20000 == 0:
            orth_mid = max(orth_mid, mat_orthonormality_error(est2.R))
        if not _nan_free([r2, p2] + [est2.P[i][j] for i in range(4) for j in range(4)]):
            finite = False
            break
    trace_last = sum(est2.P[i][i] for i in range(4))
    orth = mat_orthonormality_error(est2.R)
    eigs = symmetric_eigenvalues(est2.P)
    return {
        "rmse1": math.sqrt(sq1 / max(count, 1)),
        "rmse2": math.sqrt(sq2 / max(count, 1)),
        "max1": math.degrees(max1),
        "max2": math.degrees(max2),
        "trace_first": trace_first,
        "trace_last": trace_last,
        "orth": orth,
        "orth_mid": orth_mid,
        "eig_min": eigs[0],
        "eig_max": eigs[-1],
        "spd": eigs[0] > 0.0,
        "bias2": est2.bias,
        "bias_true": (bias[0], bias[1]),
        "finite": finite,
    }


if __name__ == "__main__":
    raise SystemExit(main())
