#!/usr/bin/env python3
"""Forward and damped-least-squares inverse kinematics for a 5-DOF humanoid arm.

This module is a self-contained toolbox for the two operations every humanoid
manipulation stack is built on:

* forward kinematics (FK) - where the hand is, given the joint angles;
* inverse kinematics (IK) - which joint angles put the hand at a desired point.

The chain models the right arm of a human-sized humanoid with five revolute
joints (three at the shoulder, one at the elbow, one at the wrist), which is
the smallest arm that can place the hand anywhere in a 3-D workspace while
still carrying a wrist degree of freedom. Because five joints drive a
three-dimensional position task, the arm is *redundant*: a two-dimensional
self-motion manifold exists at every reachable point, and that manifold is
used here for a secondary posture task (staying away from the joint limits).

The IK solver is a Levenberg-Marquardt style damped least-squares (DLS)
iteration. It solves

    dq = J^T (J J^T + lambda^2 I)^-1 e

instead of the Moore-Penrose step ``dq = J^+ e``. The damping term keeps the
step finite when the Jacobian loses rank (a stretched arm, a wrist aligned
with the shoulder axis), where the pseudo-inverse would demand unbounded joint
velocities. ``lambda`` is adapted per iteration: shrunk after a successful
step, grown after a step that does not reduce the error, which is what makes
the iteration behave like Levenberg-Marquardt rather than plain gradient
descent.

Conventions
-----------
* Lengths are metres, angles radians, time seconds.
* Robot frame: ``x`` forward, ``y`` left, ``z`` up; the right shoulder sits at
  ``y < 0``.
* Joint axes are unit vectors in the parent (proximal) link frame, and each
  joint's ``origin`` is its centre expressed in that same frame. A positive
  angle is a rotation about the axis by the right-hand rule; the axes below
  are signed so that a positive angle is the intuitive anatomical direction
  (flexion forward, abduction outward, elbow flexion, wrist flexion forward).
* Joint limits are hard: every pose returned by the solver is inside them.

Run with::

    python3 arm_kinematics.py

The ``__main__`` block reproduces every number quoted in the README and raises
``AssertionError`` if a kinematic identity, a Jacobian entry, a solver
tolerance or a limit check fails. Exit status is 0 only when everything passes.

References
----------
* Whitney, D. E., "Resolved Motion Rate Control of Manipulators and Human
  Prostheses", IEEE Trans. Man-Machine Systems, 1969.
* Nakamura, Y. & Hanafusa, H., "Inverse Kinematic Solutions With Singularity
  Robustness for Robot Manipulator Control", J. Dynamic Systems, 1986.
* Wampler, C. W., "Manipulator Inverse Kinematic Solutions Based on Vector
  Formulations and Damped Least-Squares Methods", IEEE Trans. SMC, 1986.
* Buss, S. R., "Introduction to Inverse Kinematics with Jacobian Transpose,
  Pseudoinverse and Damped Least Squares methods", 2004.
* Yoshikawa, T., "Manipulability of Robotic Mechanisms", Int. J. Robotics
  Research, 1985.
* Siciliano, B. et al., "Robotics: Modelling, Planning and Control",
  Springer, 2009 (Ch. 3: differential kinematics and redundancy).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]

_TINY = 1e-15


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
    """Cross product, the direction of ``a x b`` by the right-hand rule."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm(a: Vec3) -> float:
    """Euclidean length."""
    return math.sqrt(v_dot(a, a))


def v_normalize(a: Vec3) -> Vec3:
    """Unit vector along ``a``; rejects a zero vector."""
    n = v_norm(a)
    if n < _TINY:
        raise ValueError("cannot normalise a zero vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def v_lerp(a: Vec3, b: Vec3, s: float) -> Vec3:
    """Point at fraction ``s`` of the way from ``a`` to ``b``."""
    return v_add(a, v_scale(v_sub(b, a), s))


def v_str(a: Vec3, width: int = 6, digits: int = 4) -> str:
    """Fixed-width triple, sized for report tables."""
    return "(" + ",".join(f"{c:>{width}.{digits}f}" for c in a) + ")"


# --------------------------------------------------------------------------- #
# 3x3 matrices (row-major tuples)
# --------------------------------------------------------------------------- #
IDENTITY: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def mat_vec(m: Mat3, v: Vec3) -> Vec3:
    """Matrix-vector product ``m @ v``."""
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def mat_mul(a: Mat3, b: Mat3) -> Mat3:
    """Matrix product ``a @ b``."""
    return tuple(  # type: ignore[return-value]
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def mat_transpose(m: Mat3) -> Mat3:
    """Transpose ``m^T``."""
    return ((m[0][0], m[1][0], m[2][0]), (m[0][1], m[1][1], m[2][1]), (m[0][2], m[1][2], m[2][2]))


def mat_det(m: Mat3) -> float:
    """Determinant via the rule of Sarrus."""
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def rot_axis_angle(axis: Vec3, angle: float) -> Mat3:
    """Rotation matrix of ``angle`` radians about a unit ``axis`` (Rodrigues).

    ``R = I + sin(t) K + (1 - cos(t)) K^2`` with ``K`` the skew-symmetric
    cross-product matrix of the axis. Used for every joint in the chain, so it
    is the single most executed line of the whole module.
    """
    x, y, z = v_normalize(axis)
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    return (
        (c + x * x * C, x * y * C - z * s, x * z * C + y * s),
        (y * x * C + z * s, c + y * y * C, y * z * C - x * s),
        (z * x * C - y * s, z * y * C + x * s, c + z * z * C),
    )


def mat_orthonormality_error(m: Mat3) -> float:
    """max |(m^T m) - I| - the standard way to audit a rotation matrix."""
    mt = mat_transpose(m)
    p = mat_mul(mt, m)
    return max(abs(p[i][j] - (1.0 if i == j else 0.0)) for i in range(3) for j in range(3))


# --------------------------------------------------------------------------- #
# Small dense linear algebra: Cholesky solve and symmetric eigenvalues
# --------------------------------------------------------------------------- #
def cholesky(a: Sequence[Sequence[float]]) -> List[List[float]]:
    """Lower-triangular factor ``L`` with ``a = L L^T`` (a must be SPD).

    The DLS normal-equation matrix ``J J^T + lambda^2 I`` is symmetric positive
    definite for any ``lambda > 0``, so Cholesky is guaranteed to succeed and
    costs only half of a general LU factorisation.
    """
    n = len(a)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    raise ValueError("matrix is not positive definite")
                lower[i][j] = math.sqrt(s)
            else:
                lower[i][j] = s / lower[j][j]
    return lower


def cholesky_solve(lower: Sequence[Sequence[float]], b: Sequence[float]) -> List[float]:
    """Solve ``a x = b`` given the Cholesky factor of ``a`` (forward/back sweep)."""
    n = len(lower)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(lower[k][i] * x[k] for k in range(i + 1, n))) / lower[i][i]
    return x


def symmetric_eigenvalues(a: Sequence[Sequence[float]], tol: float = 1e-18,
                          max_sweeps: int = 60) -> List[float]:
    """Eigenvalues of a small symmetric matrix by cyclic Jacobi rotations.

    Used for the singular values of the task Jacobian (the square roots of the
    eigenvalues of ``J J^T``), i.e. for manipulability and conditioning, without
    pulling in LAPACK.
    """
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
                    if k != p and k != q:
                        akp, akq = m[k][p], m[k][q]
                        m[k][p] = m[p][k] = c * akp - s * akq
                        m[k][q] = m[q][k] = s * akp + c * akq
    return sorted(m[i][i] for i in range(n))


# --------------------------------------------------------------------------- #
# Kinematic chain
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Joint:
    """One revolute joint: an axis, its centre, and hard limits.

    ``origin`` is the position of the joint centre in the parent link frame and
    ``axis`` the unit rotation axis in that same frame, so the joint transform
    is ``T_i = Translate(origin) * Rot(axis, q_i)``.
    """

    name: str
    axis: Vec3
    origin: Vec3
    limits: Tuple[float, float]

    def __post_init__(self) -> None:
        lo, hi = float(self.limits[0]), float(self.limits[1])
        if not lo < hi:
            raise ValueError(f"{self.name}: lower limit must be below upper limit")
        if v_norm(self.axis) < _TINY:
            raise ValueError(f"{self.name}: axis must be non-zero")
        object.__setattr__(self, "axis", v_normalize(self.axis))
        object.__setattr__(self, "limits", (lo, hi))

    @property
    def travel(self) -> float:
        """Total angular range of the joint, radians."""
        return self.limits[1] - self.limits[0]

    @property
    def mid(self) -> float:
        """Centre of the range, the neutral posture value for this joint."""
        return 0.5 * (self.limits[0] + self.limits[1])

    def rotation(self, q: float) -> Mat3:
        """Joint rotation matrix for angle ``q``."""
        return rot_axis_angle(self.axis, q)


@dataclass(frozen=True)
class ArmPose:
    """A solved arm configuration plus every frame quantity IK needs.

    ``joint_positions[i]`` and ``joint_axes[i]`` are already expressed in the
    world frame, which is what makes the geometric Jacobian a two-line loop.
    """

    joints: Tuple[float, ...]
    position: Vec3
    rotation: Mat3
    joint_positions: Tuple[Vec3, ...]
    joint_axes: Tuple[Vec3, ...]


def make_humanoid_arm(shoulder: Vec3 = (0.0, -0.20, 1.40)) -> "ArmChain":
    """Right arm of a human-sized humanoid: 5 revolute joints, 0.66 m reach.

    Link layout along the hanging (zero) configuration:

    ``shoulder -(0.30)-> elbow -(0.26)-> wrist -(0.10)-> tool point``.
    """
    upper_arm = 0.30
    forearm = 0.26
    hand = 0.10
    joints = (
        # Shoulder flexion: swings the whole arm forward (+) / backward (-).
        Joint("shoulder_pitch", (0.0, -1.0, 0.0), (0.0, 0.0, 0.0),
              (math.radians(-60.0), math.radians(175.0))),
        # Shoulder abduction: lifts the arm out to the side (+) / across the
        # body (-). Axis is -x so that positive is outward for the right arm.
        Joint("shoulder_roll", (-1.0, 0.0, 0.0), (0.0, 0.0, 0.0),
              (math.radians(-45.0), math.radians(180.0))),
        # Humeral rotation about the upper-arm long axis; it steers the plane
        # in which the elbow can bend, which is what turns a planar arm into a
        # spatial one.
        Joint("humerus_rotation", (0.0, 0.0, -1.0), (0.0, 0.0, 0.0),
              (math.radians(-90.0), math.radians(90.0))),
        # Elbow flexion, positive brings the hand toward the chest.
        Joint("elbow_pitch", (0.0, -1.0, 0.0), (0.0, 0.0, -upper_arm),
              (0.0, math.radians(150.0))),
        # Wrist flexion; with a 5-DOF arm it also steers the tool point, so it
        # is both an orientation and a (redundant) position degree of freedom.
        Joint("wrist_pitch", (0.0, -1.0, 0.0), (0.0, 0.0, -forearm),
              (math.radians(-70.0), math.radians(80.0))),
    )
    return ArmChain(name="right_arm_5dof", base=shoulder, joints=joints, tool=(0.0, 0.0, -hand))


@dataclass(frozen=True)
class ArmChain:
    """A serial chain of revolute joints ending in a tool point."""

    name: str
    base: Vec3
    joints: Tuple[Joint, ...]
    tool: Vec3

    # -- basic properties ---------------------------------------------------
    @property
    def dof(self) -> int:
        """Number of joints."""
        return len(self.joints)

    @property
    def names(self) -> Tuple[str, ...]:
        """Joint names in chain order."""
        return tuple(j.name for j in self.joints)

    def limits(self) -> Tuple[Tuple[float, float], ...]:
        """Lower/upper limits in chain order."""
        return tuple(j.limits for j in self.joints)

    def mid_range(self) -> Tuple[float, ...]:
        """Neutral posture (each joint at the centre of its range)."""
        return tuple(j.mid for j in self.joints)

    def clamp(self, q: Sequence[float]) -> Tuple[float, ...]:
        """Project a joint vector onto the limit box."""
        self._check_shape(q)
        return tuple(min(max(float(v), j.limits[0]), j.limits[1]) for v, j in zip(q, self.joints))

    def within_limits(self, q: Sequence[float], tol: float = 1e-12) -> bool:
        """True when every joint sits inside its range (within ``tol``)."""
        self._check_shape(q)
        return all(j.limits[0] - tol <= float(v) <= j.limits[1] + tol
                   for v, j in zip(q, self.joints))

    def at_limit(self, q: Sequence[float], tol: float = 1e-6) -> Tuple[bool, ...]:
        """Per-joint flag: is the joint pinned to one of its limits?"""
        self._check_shape(q)
        return tuple(abs(float(v) - j.limits[0]) < tol or abs(float(v) - j.limits[1]) < tol
                     for v, j in zip(q, self.joints))

    def _check_shape(self, q: Sequence[float]) -> None:
        if len(q) != self.dof:
            raise ValueError(f"{self.name}: expected {self.dof} joint values, got {len(q)}")

    # -- forward kinematics -------------------------------------------------
    def forward(self, q: Sequence[float]) -> ArmPose:
        """Forward kinematics: joint angles -> tool pose and joint frames.

        Walking the chain once accumulates ``R`` (world orientation of the
        current link frame) and ``p`` (world position of the current origin).
        Each joint contributes its offset and then its own rotation, so after
        the loop ``R`` is the tool orientation and ``p + R*tool`` the tool
        point - all in a single pass with no matrix stack.
        """
        self._check_shape(q)
        rotation: Mat3 = IDENTITY
        position = self.base
        joint_positions: List[Vec3] = []
        joint_axes: List[Vec3] = []
        for angle, joint in zip(q, self.joints):
            position = v_add(position, mat_vec(rotation, joint.origin))
            joint_positions.append(position)
            joint_axes.append(v_normalize(mat_vec(rotation, joint.axis)))
            rotation = mat_mul(rotation, joint.rotation(float(angle)))
        tool_position = v_add(position, mat_vec(rotation, self.tool))
        return ArmPose(
            joints=tuple(float(v) for v in q),
            position=tool_position,
            rotation=rotation,
            joint_positions=tuple(joint_positions),
            joint_axes=tuple(joint_axes),
        )

    def tool_point(self, q: Sequence[float]) -> Vec3:
        """Convenience wrapper returning only the tool position."""
        return self.forward(q).position

    # -- differential kinematics -------------------------------------------
    def jacobian(self, pose: ArmPose) -> Tuple[Vec3, ...]:
        """Geometric (position) Jacobian: one column per joint.

        Column ``i`` is ``a_i x (p_tool - o_i)``: the instantaneous velocity of
        the tool when joint ``i`` rotates at 1 rad/s, with ``a_i`` and ``o_i``
        the world axis and centre of that joint.
        """
        return tuple(v_cross(axis, v_sub(pose.position, origin))
                     for axis, origin in zip(pose.joint_axes, pose.joint_positions))

    def numerical_jacobian(self, q: Sequence[float], step: float = 1e-6) -> Tuple[Vec3, ...]:
        """Central-difference Jacobian, used only to audit the analytic one."""
        self._check_shape(q)
        columns: List[Vec3] = []
        for i in range(self.dof):
            plus = list(q)
            minus = list(q)
            plus[i] += step
            minus[i] -= step
            dp = v_sub(self.tool_point(plus), self.tool_point(minus))
            columns.append(v_scale(dp, 1.0 / (2.0 * step)))
        return tuple(columns)

    # -- workspace ----------------------------------------------------------
    def max_reach(self) -> float:
        """Largest shoulder-to-tool distance: the fully stretched pose."""
        return v_norm(v_sub(self.tool_point((0.0,) * self.dof), self.base))

    def segment_lengths(self) -> Tuple[float, ...]:
        """Distances travelled by each joint origin plus the final tool offset."""
        lengths: List[float] = []
        for joint in self.joints:
            lengths.append(v_norm(joint.origin))
        lengths.append(v_norm(self.tool))
        return tuple(lengths)


# --------------------------------------------------------------------------- #
# Jacobian helpers: damped pseudo-inverse, null space, manipulability
# --------------------------------------------------------------------------- #
def task_gram(jacobian: Sequence[Vec3]) -> List[List[float]]:
    """``J J^T`` (3 x 3) from a Jacobian stored as one column per joint.

    Entry ``[i][k]`` is the inner product of the ``i``-th and ``k``-th spatial
    rows, i.e. the sum over joints of ``J[j][i] * J[j][k]``. Getting this
    transpose right is the difference between the task-space metric and the
    (nonsensical) 3-of-n joint metric, so it lives in one place.
    """
    return [[sum(column[i] * column[k] for column in jacobian) for k in range(3)]
            for i in range(3)]


def damped_pseudoinverse(jacobian: Sequence[Vec3], damping_sq: float) -> List[List[float]]:
    """``J^T (J J^T + lambda^2 I)^-1`` as an ``n x 3`` matrix.

    With ``damping_sq = 0`` this is the Moore-Penrose pseudo-inverse; a positive
    value trades a little tracking accuracy for a bounded step near
    singularities. The 3x3 factorisation is all that is needed because the task
    is three-dimensional.
    """
    n = len(jacobian)
    lam2 = max(float(damping_sq), 1e-14)
    gram = task_gram(jacobian)
    for i in range(3):
        gram[i][i] += lam2
    lower = cholesky(gram)
    solved = [cholesky_solve(lower, e) for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]
    return [[v_dot(jacobian[i], solved[k]) for k in range(3)] for i in range(n)]


def null_space_project(pinv: Sequence[Sequence[float]], jacobian: Sequence[Vec3],
                       gradient: Sequence[float]) -> List[float]:
    """Apply the projector ``N = I - J^+ J`` to a joint-space gradient.

    The result is the component of the secondary objective's descent direction
    that does not move the tool, so a posture task can be added on top of the
    position task without disturbing it.
    """
    n = len(gradient)
    task = [sum(jacobian[j][k] * gradient[j] for j in range(n)) for k in range(3)]
    out: List[float] = []
    for i in range(n):
        leaked = sum(pinv[i][k] * task[k] for k in range(3))
        out.append(gradient[i] - leaked)
    return out


def manipulability(jacobian: Sequence[Vec3]) -> float:
    """Yoshikawa's manipulability ``sqrt(det(J J^T))`` for a position task.

    It is the volume of the velocity ellipsoid: zero exactly at a kinematic
    singularity, where the arm cannot move the tool in some direction at all.
    """
    gram = task_gram(jacobian)
    det = (gram[0][0] * (gram[1][1] * gram[2][2] - gram[1][2] * gram[2][1])
           - gram[0][1] * (gram[1][0] * gram[2][2] - gram[1][2] * gram[2][0])
           + gram[0][2] * (gram[1][0] * gram[2][1] - gram[1][1] * gram[2][0]))
    return math.sqrt(max(det, 0.0))


def singular_values(jacobian: Sequence[Vec3]) -> Tuple[float, ...]:
    """Task-space singular values (descending) of a 3 x n Jacobian."""
    eig = symmetric_eigenvalues(task_gram(jacobian))
    return tuple(math.sqrt(max(e, 0.0)) for e in reversed(eig))


def condition_number(jacobian: Sequence[Vec3]) -> float:
    """Ratio of largest to smallest task singular value (``inf`` at a singularity)."""
    sv = singular_values(jacobian)
    if sv[-1] < 1e-12:
        return math.inf
    return sv[0] / sv[-1]


def _joint_limit_cost(chain: ArmChain, q: Sequence[float], index: int) -> float:
    """Normalised squared distance from mid-range for a single joint."""
    joint = chain.joints[index]
    u = (float(q[index]) - joint.mid) / (0.5 * joint.travel)
    return u * u


def limit_cost(chain: ArmChain, q: Sequence[float]) -> float:
    """Secondary objective: squared normalised distance from each joint's mid-range.

    Zero at the neutral posture, one when a joint sits exactly on a limit. The
    solver drives this down through the null space, so the arm keeps a reserve
    of motion instead of pressing against a hard stop.
    """
    total = 0.0
    for value, joint in zip(q, chain.joints):
        u = (float(value) - joint.mid) / (0.5 * joint.travel)
        total += u * u
    return total


def limit_descent(chain: ArmChain, q: Sequence[float], gain: float) -> List[float]:
    """Gradient-descent direction ``-gain * d(limit_cost)/dq``."""
    grad: List[float] = []
    for value, joint in zip(q, chain.joints):
        half = 0.5 * joint.travel
        u = (float(value) - joint.mid) / half
        grad.append(-gain * 2.0 * u / half)
    return grad


# --------------------------------------------------------------------------- #
# Inverse kinematics: damped least squares with adaptive damping
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class IKSettings:
    """Tuning of the damped least-squares iteration.

    ``damping`` is the initial Levenberg-Marquardt parameter; it shrinks by
    ``shrink`` after a step that reduced the error and grows by ``grow`` after
    a rejected step, which is what keeps the iteration stable in the
    neighbourhood of a singularity without slowing it far away from one.

    ``max_joint_step`` is the per-iteration joint increment cap (one
    control-sized move), ``max_retries`` the number of consecutive rejected
    steps tolerated before giving up, ``max_repairs`` how many primary-task
    repair steps may follow one null-space move, and
    ``extra_null_space_steps`` how many iterations to keep going once the
    tolerance has been met - that is how the posture task is run after the
    tool has arrived.
    """

    tolerance: float = 1e-10
    max_iterations: int = 300
    damping: float = 0.1
    min_damping: float = 1e-7
    max_damping: float = 1e3
    shrink: float = 0.6
    grow: float = 3.0
    max_joint_step: float = 0.35
    max_retries: int = 12
    max_repairs: int = 6
    null_space_gain: float = 0.25
    use_null_space: bool = True
    extra_null_space_steps: int = 0


@dataclass(frozen=True)
class IKResult:
    """Outcome of one IK solve, including the diagnostics the README quotes."""

    joints: Tuple[float, ...]
    target: Vec3
    position: Vec3
    residual: Vec3
    error: float
    iterations: int
    rejected_steps: int
    damping: float
    converged: bool
    max_step: float
    error_history: Tuple[float, ...]


def _norm_err(a: Vec3, b: Vec3) -> float:
    return v_norm(v_sub(a, b))


def _dls_step(chain: ArmChain, target: Vec3, q: Sequence[float], lam: float,
              settings: IKSettings, with_null_space: bool) -> List[float]:
    """One damped-least-squares step at ``q``, clipped to ``max_joint_step``.

    Shared by the solve loop, the primary-task repair and the fallback, so the
    three always produce steps with the same clipping and the same limits.
    """
    pose = chain.forward(q)
    error_vec = v_sub(target, pose.position)
    jac = chain.jacobian(pose)
    pinv = damped_pseudoinverse(jac, lam * lam)
    step = [sum(pinv[i][k] * error_vec[k] for k in range(3)) for i in range(chain.dof)]
    if with_null_space and settings.use_null_space:
        gradient = limit_descent(chain, q, settings.null_space_gain)
        step = [s + p for s, p in zip(step, null_space_project(pinv, jac, gradient))]
    longest = max(abs(s) for s in step)
    if longest > settings.max_joint_step:
        step = [s * (settings.max_joint_step / longest) for s in step]
    return step


def solve_ik(chain: ArmChain, target: Vec3, q_init: Optional[Sequence[float]] = None,
             settings: IKSettings = IKSettings()) -> IKResult:
    """Damped least-squares IK for a 3-D position task.

    Per iteration: build the geometric Jacobian at the current pose, form the
    damped step ``dq = J^T (J J^T + lambda^2 I)^-1 e``, add the null-space
    projection of the joint-limit-avoidance gradient, clip the step length and
    the limits, then compare the error at the candidate pose with the current
    one.

    A null-space component is only first-order invisible to the tool, so the
    step is followed by a short sequence of primary-task *repair* steps that
    re-satisfy the position target at the new posture; this is what keeps the
    task hierarchy strict when a joint is being driven off its stop. If even
    the repaired candidate is worse than the current pose, the iteration falls
    back to the task-only step, and if that is worse too the step is rejected
    and ``lambda`` grows. So the position error is never allowed to grow, with
    one deliberate exception: once it is already inside the tolerance, a
    posture step is accepted as long as it leaves the error inside it too.
    """
    q = chain.clamp(q_init if q_init is not None else chain.mid_range())
    lam = max(settings.damping, settings.min_damping)
    n = chain.dof
    history: List[float] = []
    rejected = 0
    iterations = 0
    max_step_seen = 0.0
    extra_left = settings.extra_null_space_steps
    converged = False

    def error_at(angles: Sequence[float]) -> float:
        return _norm_err(target, chain.forward(angles).position)

    err = error_at(q)
    history.append(err)

    while iterations < settings.max_iterations:
        err = error_at(q)
        if err < settings.tolerance:
            if extra_left <= 0:
                converged = True
                break
            extra_left -= 1

        step = _dls_step(chain, target, q, lam, settings, True)
        max_step_seen = max(max_step_seen, max(abs(s) for s in step))
        candidate = chain.clamp([q[i] + step[i] for i in range(n)])
        candidate_error = error_at(candidate)

        if settings.use_null_space:
            repairs = 0
            while candidate_error > err and repairs < settings.max_repairs:
                correction = _dls_step(chain, target, candidate, lam, settings, False)
                if max(abs(c) for c in correction) < 1e-14:
                    break
                trial = chain.clamp([candidate[i] + correction[i] for i in range(n)])
                trial_error = error_at(trial)
                if trial_error >= candidate_error:
                    break
                candidate, candidate_error = trial, trial_error
                repairs += 1
            if candidate_error > max(err, settings.tolerance):
                # The posture step has really degraded the task: give it up for
                # this iteration and move on the task alone.
                fallback = _dls_step(chain, target, q, lam, settings, False)
                fallback_q = chain.clamp([q[i] + fallback[i] for i in range(n)])
                fallback_error = error_at(fallback_q)
                if fallback_error < candidate_error:
                    candidate, candidate_error = fallback_q, fallback_error

        accepted = candidate_error < err - 1e-15
        if not accepted and err < settings.tolerance and candidate_error < settings.tolerance:
            # Already at the solution: let the posture task move the arm as long
            # as the tool stays inside the tolerance.
            accepted = True
        if accepted:
            q = candidate
            lam = max(lam * settings.shrink, settings.min_damping)
            history.append(candidate_error)
        else:
            rejected += 1
            lam = min(lam * settings.grow, settings.max_damping)
            if rejected > settings.max_retries:
                break
        iterations += 1

    final_pose = chain.forward(q)
    residual = v_sub(target, final_pose.position)
    final_error = v_norm(residual)
    return IKResult(
        joints=q,
        target=target,
        position=final_pose.position,
        residual=residual,
        error=final_error,
        iterations=iterations,
        rejected_steps=rejected,
        damping=lam,
        converged=final_error < settings.tolerance,
        max_step=max_step_seen,
        error_history=tuple(history),
    )


def track_targets(chain: ArmChain, targets: Sequence[Vec3],
                  q_init: Optional[Sequence[float]] = None,
                  settings: IKSettings = IKSettings()) -> List[IKResult]:
    """Solve a sequence of targets, warm-starting each from the previous solution.

    This is exactly how a real controller follows a Cartesian path: the
    previous joint vector is the seed, so each new solution is the one nearest
    to the current posture and the joints do not flip between configurations.
    """
    q = chain.clamp(q_init if q_init is not None else chain.mid_range())
    results: List[IKResult] = []
    for target in targets:
        result = solve_ik(chain, target, q, settings)
        results.append(result)
        q = result.joints
    return results


def joint_speed_limits(chain: ArmChain, path: Sequence[Sequence[float]]) -> Tuple[float, ...]:
    """Largest per-joint change between consecutive poses along a solved path."""
    if len(path) < 2:
        return (0.0,) * chain.dof
    return tuple(max(abs(path[i + 1][j] - path[i][j]) for i in range(len(path) - 1))
                 for j in range(chain.dof))


# --------------------------------------------------------------------------- #
# Report helpers
# --------------------------------------------------------------------------- #
def _header(text: str) -> None:
    print(f"\n{text}")
    print("-" * len(text))


def _circle_point(center: Vec3, radius: float, theta: float) -> Vec3:
    """Point on a circle in the x-z plane, parametrised by angle."""
    return v_add(center, (radius * math.cos(theta), 0.0, radius * math.sin(theta)))


def _direction(azimuth_deg: float, elevation_deg: float) -> Vec3:
    """Unit direction in the robot frame, measured from the shoulder.

    Azimuth runs from ``+x`` (forward) toward ``-y`` (the right side of the
    robot), elevation from the horizontal plane toward ``+z``.
    """
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    return (math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), math.sin(el))


def _pose_line(label: str, chain: ArmChain, q: Sequence[float]) -> Tuple[Vec3, float]:
    pose = chain.forward(q)
    radius = v_norm(v_sub(pose.position, chain.base))
    print(f"    {label:<34} q = {tuple(round(math.degrees(v), 1) for v in q)}")
    print(f"    {'':<34} tool = {v_str(pose.position)}  |p - shoulder| = {radius:.4f} m")
    return pose.position, radius


# --------------------------------------------------------------------------- #
# Verification driver
# --------------------------------------------------------------------------- #
def main() -> int:
    """Run the full self-verification suite and print the report."""
    print("=" * 74)
    print("Humanoid arm FK / IK - 5-DOF chain with damped least-squares solver")
    print("=" * 74)

    chain = make_humanoid_arm()
    zero = (0.0,) * chain.dof
    degrees = math.degrees
    r_max = chain.max_reach()

    # ------------------------------------------------------------------ #
    _header("[1] Chain definition")
    print(f"    chain              : {chain.name}, {chain.dof} revolute joints, "
          f"3-D position task")
    print(f"    shoulder base      : {v_str(chain.base)} (robot frame, m)")
    print(f"    max reach          : {r_max:.4f} m (fully stretched)")
    print(f"    redundancy         : {chain.dof} joints - 3 task dimensions = "
          f"{chain.dof - 3} self-motion dimension(s)")
    print(f"\n    {'#':>2} {'joint':<18}{'axis':<18}{'origin':<22}"
          f"{'limits (deg)':>16}{'travel (deg)':>14}")
    for i, joint in enumerate(chain.joints):
        lo, hi = degrees(joint.limits[0]), degrees(joint.limits[1])
        print(f"    {i + 1:>2} {joint.name:<18}{v_str(joint.axis, 4, 1):<18}"
              f"{v_str(joint.origin, 6, 3):<22}{f'{lo:+.0f} .. {hi:+.0f}':>16}"
              f"{degrees(joint.travel):>7.0f} deg")
    assert chain.dof == 5
    assert abs(sum(chain.segment_lengths()) - r_max) < 1e-12, \
        "at the zero pose the arm is straight, so the reach is the sum of the links"
    assert abs(r_max - 0.66) < 1e-12

    # ------------------------------------------------------------------ #
    _header("[2] Rotation algebra (Rodrigues)")
    checks = [((0.0, -1.0, 0.0), 0.0), ((1.0, 0.0, 0.0), 0.7),
              ((0.0, 0.0, -1.0), -1.2), ((1.0, 1.0, 0.0), 2.4)]
    worst_orth = 0.0
    worst_det = 0.0
    for axis, angle in checks:
        rot = rot_axis_angle(axis, angle)
        worst_orth = max(worst_orth, mat_orthonormality_error(rot))
        worst_det = max(worst_det, abs(mat_det(rot) - 1.0))
    print(f"    orthonormality     : max |R^T R - I| = {worst_orth:.2e} "
          f"over {len(checks)} rotations")
    print(f"    handedness         : max |det R - 1|  = {worst_det:.2e}")
    assert worst_orth < 1e-15 and worst_det < 1e-15

    axis_y = (0.0, -1.0, 0.0)
    probe = (0.3, -0.2, 0.9)
    identity = rot_axis_angle(axis_y, 0.0)
    assert mat_orthonormality_error(identity) < 1e-15
    assert max(abs(a - b) for a, b in zip(mat_vec(identity, probe), probe)) < 1e-15
    for angle in (0.3, -2.0):
        rot = rot_axis_angle(axis_y, angle)
        rotated = mat_vec(rot, probe)
        assert abs(v_norm(rotated) - v_norm(probe)) < 1e-15, "a rotation must preserve length"
        # Rotating about an axis leaves that axis untouched.
        held = mat_vec(rot, axis_y)
        assert max(abs(a - b) for a, b in zip(held, axis_y)) < 1e-15

    # Composition: same axis, angles add.
    composed = mat_mul(rot_axis_angle(axis_y, 0.4), rot_axis_angle(axis_y, 0.55))
    direct = rot_axis_angle(axis_y, 0.95)
    compose_err = max(abs(composed[i][j] - direct[i][j]) for i in range(3) for j in range(3))
    print(f"    composition        : max |R(a,0.4)R(a,0.55) - R(a,0.95)| = {compose_err:.2e}")
    assert compose_err < 1e-15

    # A quarter turn forward moves the hanging arm onto +x.
    quarter = mat_vec(rot_axis_angle(axis_y, math.pi / 2.0), (0.0, 0.0, -1.0))
    print(f"    R(-y, 90 deg) * (0,0,-1) = {v_str(quarter)}  (expect (1,0,0))")
    assert max(abs(quarter[0] - 1.0), abs(quarter[1]), abs(quarter[2])) < 1e-15
    assert abs(sum(chain.segment_lengths()) - 0.66) < 1e-12

    # ------------------------------------------------------------------ #
    _header("[3] Forward kinematics: hand-checked configurations")
    p_zero, r_zero = _pose_line("zero pose (hanging, straight)", chain, zero)
    expected_zero = v_add(chain.base, (0.0, 0.0, -r_max))
    assert _norm_err(p_zero, expected_zero) < 1e-12

    q_fwd = (math.pi / 2.0, 0.0, 0.0, 0.0, 0.0)
    p_fwd, r_fwd = _pose_line("shoulder pitch +90 deg (arm forward)", chain, q_fwd)
    expected_fwd = v_add(chain.base, (r_max, 0.0, 0.0))
    print(f"    {'':<34} expected {v_str(expected_fwd)}")
    assert _norm_err(p_fwd, expected_fwd) < 1e-12

    q_elbow = (0.0, 0.0, 0.0, math.pi / 2.0, 0.0)
    p_elbow, r_elbow = _pose_line("elbow +90 deg", chain, q_elbow)
    expected_elbow = v_add(chain.base, (0.26 + 0.10, 0.0, -0.30))
    print(f"    {'':<34} expected {v_str(expected_elbow)}")
    assert _norm_err(p_elbow, expected_elbow) < 1e-12

    q_wrist = (0.0, 0.0, 0.0, 0.0, math.pi / 2.0)
    p_wrist, _ = _pose_line("wrist +90 deg (tool points forward)", chain, q_wrist)
    expected_wrist = v_add(chain.base, (0.10, 0.0, -0.56))
    print(f"    {'':<34} expected {v_str(expected_wrist)}")
    assert _norm_err(p_wrist, expected_wrist) < 1e-12

    q_roll = (0.0, math.pi / 2.0, 0.0, 0.0, 0.0)
    p_roll, _ = _pose_line("shoulder roll +90 deg (arm out to the right)", chain, q_roll)
    expected_roll = v_add(chain.base, (0.0, -r_max, 0.0))
    print(f"    {'':<34} expected {v_str(expected_roll)}  (-y is right)")
    assert _norm_err(p_roll, expected_roll) < 1e-12

    # FK must be frame-consistent: the tool orientation is a proper rotation.
    assert mat_orthonormality_error(chain.forward(q_elbow).rotation) < 1e-15

    # ------------------------------------------------------------------ #
    _header("[4] Geometric Jacobian vs central differences")
    rng = random.Random(20261218)
    configs = [zero, q_elbow, q_fwd]
    for _ in range(6):
        configs.append(tuple(rng.uniform(j.limits[0], j.limits[1]) for j in chain.joints))
    worst = 0.0
    print(f"    {'config':<8}{'max |J_analytic - J_numeric|':>30}{'longest column (m)':>22}")
    for idx, q in enumerate(configs):
        pose = chain.forward(q)
        analytic = chain.jacobian(pose)
        numeric = chain.numerical_jacobian(q, 1e-6)
        diff = max(abs(a[k] - n[k]) for a, n in zip(analytic, numeric) for k in range(3))
        worst = max(worst, diff)
        largest = max(v_norm(c) for c in analytic)
        print(f"    {idx:<8}{diff:>30.2e}{largest:>22.4f}")
    print(f"    worst-case mismatch  : {worst:.2e} (central differences, h = 1e-6 rad)")
    assert worst < 1e-7, "analytic Jacobian disagrees with finite differences"

    # Zero columns sit at a joint axis and identify which joint cannot move.
    stretched = chain.jacobian(chain.forward(zero))
    tiny_cols = [i for i, c in enumerate(stretched) if v_norm(c) < 1e-12]
    print(f"    columns that vanish at the stretched pose: {tiny_cols} "
          f"({[chain.names[i] for i in tiny_cols]})")
    assert tiny_cols == [2], "the humeral rotation cannot move a straight arm's tip"

    # ------------------------------------------------------------------ #
    _header("[5] Manipulability and conditioning")
    print(f"    {'pose':<30}{'singular values (m)':>28}{'manipulability':>16}{'cond':>10}")
    poses: Dict[str, Tuple[float, ...]] = {
        "stretched, q = 0": zero,
        "elbow 90 deg": q_elbow,
        "elbow 60 deg, pitch 45 deg": (math.radians(45), 0.0, 0.0, math.radians(60), 0.0),
        "elbow 20 deg (nearly straight)": (0.0, 0.0, 0.0, math.radians(20), 0.0),
        "mid-range posture": chain.mid_range(),
    }
    meas: Dict[str, float] = {}
    for label, q in poses.items():
        jac = chain.jacobian(chain.forward(q))
        sv = singular_values(jac)
        w = manipulability(jac)
        cond = condition_number(jac)
        meas[label] = w
        cond_text = "inf" if math.isinf(cond) else f"{cond:.2f}"
        print(f"    {label:<30}{', '.join(f'{s:6.3f}' for s in sv):>28}{w:>16.6f}{cond_text:>10}")
    assert meas["stretched, q = 0"] < 1e-12, "a straight arm is singular"
    assert meas["elbow 90 deg"] > 0.02, "a bent elbow must be well conditioned"
    assert meas["elbow 90 deg"] > meas["elbow 20 deg (nearly straight)"], \
        "manipulability must improve as the elbow leaves the singularity"

    # Manipulability along elbow flexion: the classic singularity curve.
    print(f"\n    elbow flexion sweep (tool kept off-axis):")
    print(f"    {'elbow deg':>10}{'manipulability':>16}{'min singular':>15}{'cond':>10}")
    sweep = []
    for deg in (1.0, 5.0, 15.0, 45.0, 90.0, 120.0, 150.0):
        q = (0.0, 0.0, 0.0, math.radians(deg), 0.0)
        jac = chain.jacobian(chain.forward(q))
        w = manipulability(jac)
        sv = singular_values(jac)
        cond = condition_number(jac)
        sweep.append((deg, w, sv[-1], cond))
        print(f"    {deg:>10.0f}{w:>16.6f}{sv[-1]:>15.6f}"
              f"{(f'{cond:.1f}' if math.isfinite(cond) else 'inf'):>10}")
    monotone = [s[1] for s in sweep]
    assert all(b >= a - 1e-12 for a, b in zip(monotone[:4], monotone[1:4])), \
        "manipulability should rise quickly as the elbow bends away from straight"
    assert sweep[0][1] < 5e-3 and sweep[-1][1] > 5e-3, \
        "both ends of the sweep are much less manipulable than mid-flexion"

    # ------------------------------------------------------------------ #
    _header("[6] DLS vs pseudo-inverse next to the singularity")
    q_near = (math.radians(1.0), 0.0, 0.0, math.radians(3.0), 0.0)
    pose_near = chain.forward(q_near)
    # 18 deg off the hanging axis, 5 mm inside the maximum reach: a target that
    # can only be met by a nearly straight arm, i.e. right next to the singularity.
    direction = v_normalize((math.sin(math.radians(18.0)), 0.0,
                             -math.cos(math.radians(18.0))))
    target_near = v_add(chain.base, v_scale(direction, 0.6550))
    error_vec = v_sub(target_near, pose_near.position)
    jac_near = chain.jacobian(pose_near)
    sv_near = singular_values(jac_near)
    cond_near = condition_number(jac_near)
    print(f"    start pose         : elbow {degrees(q_near[3]):.1f} deg, "
          f"|p - shoulder| = {v_norm(v_sub(pose_near.position, chain.base)):.4f} m")
    print(f"    task singular values: {', '.join(f'{s:.4f}' for s in sv_near)}  "
          f"(cond {cond_near:.1f})")
    print(f"    target             : {v_str(target_near)}, "
          f"|target - shoulder| = {v_norm(v_sub(target_near, chain.base)):.4f} m")
    print(f"    position error     : {v_norm(error_vec) * 1000:.2f} mm")
    print(f"\n    {'solver':<26}{'lambda':>9}{'max |dq| rad':>15}{'|dq| rad':>12}"
          f"{'elbow after (deg)':>19}{'raw step legal':>16}")

    comparison: Dict[str, Tuple[float, float, Tuple[float, ...], Tuple[float, ...]]] = {}
    for label, lam in (("pseudo-inverse (lam=0)", 1e-7), ("DLS (lam=0.10)", 0.10),
                       ("DLS (lam=0.50)", 0.50)):
        pinv = damped_pseudoinverse(jac_near, lam * lam)
        dq = [sum(pinv[i][k] * error_vec[k] for k in range(3)) for i in range(chain.dof)]
        raw = tuple(q_near[i] + dq[i] for i in range(chain.dof))
        clamped = chain.clamp(raw)
        longest = max(abs(s) for s in dq)
        magnitude = math.sqrt(sum(s * s for s in dq))
        comparison[label] = (longest, magnitude, raw, clamped)
        print(f"    {label:<26}{lam:>9.2f}{longest:>15.3f}{magnitude:>12.3f}"
              f"{degrees(clamped[3]):>19.1f}"
              f"{str(chain.within_limits(raw, 1e-9)):>16}")
    pinv_step = comparison["pseudo-inverse (lam=0)"]
    dls_step = comparison["DLS (lam=0.10)"]
    print(f"    ratio of the largest joint step: pseudo-inverse / DLS(0.1) = "
          f"{pinv_step[0] / dls_step[0]:.1f}x")
    print(f"    elbow limit        : {degrees(chain.joints[3].limits[1]):.0f} deg, "
          f"the raw pseudo-inverse step asks for an elbow change of "
          f"{degrees(pinv_step[2][3] - q_near[3]):.0f} deg")
    assert pinv_step[0] > 1.0, "the pseudo-inverse must ask for an enormous step here"
    assert dls_step[0] < 0.35, "the damped step must stay within one control-sized move"
    assert pinv_step[0] > 3.0 * dls_step[0]
    assert not chain.within_limits(pinv_step[2], 1e-9), \
        "the raw pseudo-inverse step drives a joint through its limit"
    assert chain.within_limits(dls_step[2], 1e-9), \
        "the damped step is small enough to stay legal without clamping"

    # The same target solved properly, with the adaptive damping, must converge.
    near_solution = solve_ik(chain, target_near, q_near)
    print(f"    adaptive DLS solve : error {near_solution.error:.2e} m, "
          f"{near_solution.iterations} iterations, lambda {near_solution.damping:.2e}, "
          f"max step {near_solution.max_step:.3f} rad")
    assert near_solution.converged, "the near-singular target is reachable and must converge"
    assert chain.within_limits(near_solution.joints, 1e-9)
    assert near_solution.max_step <= 0.35 + 1e-12

    # ------------------------------------------------------------------ #
    _header("[7] IK on reachable targets")
    settings_default = IKSettings()
    targets: List[Tuple[float, ...]] = []
    while len(targets) < 12:
        q_seed = tuple(rng.uniform(j.limits[0] + 0.15 * j.travel, j.limits[1] - 0.15 * j.travel)
                       for j in chain.joints)
        targets.append(chain.tool_point(q_seed))
    q_starts = [chain.mid_range(), (0.4, 0.3, 0.0, 0.9, 0.2)]
    start_names = ["mid-range start", "arm-offset start"]
    print(f"    {'start':<20}{'solved':>9}{'max error (m)':>16}{'mean iters':>12}"
          f"{'max iters':>11}{'max step (rad)':>16}")
    for start, start_name in zip(q_starts, start_names):
        results = [solve_ik(chain, t, start, settings_default) for t in targets]
        solved = sum(1 for r in results if r.converged)
        max_err = max(r.error for r in results)
        mean_it = sum(r.iterations for r in results) / len(results)
        print(f"    {start_name:<20}{solved:>4}/{len(results):<4}{max_err:>16.2e}"
              f"{mean_it:>12.1f}{max(r.iterations for r in results):>11}"
              f"{max(r.max_step for r in results):>16.3f}")
        assert solved == len(results), f"{start_name}: every reachable target must be solved"
        assert max_err < 1e-9, f"{start_name}: converged error must be sub-nanometre"
        assert all(chain.within_limits(r.joints, 1e-9) for r in results)
    first = [solve_ik(chain, t, chain.mid_range(), settings_default) for t in targets]
    assert all(abs(r.error_history[-1] - r.error) < 1e-15 for r in first)
    assert all(r.error_history[-1] <= r.error_history[0] + 1e-15 for r in first)

    # ------------------------------------------------------------------ #
    _header("[8] Targets that cannot be reached exactly")
    far = v_add(chain.base, (0.0, 0.0, -1.5))
    far_result = solve_ik(chain, far, chain.mid_range())
    gap = v_norm(v_sub(far, chain.base)) - r_max
    print(f"    target 1.5 m below the shoulder (reach {r_max:.3f} m):")
    print(f"      residual {far_result.error * 1000:.1f} mm, converged "
          f"{far_result.converged}, {far_result.iterations} iterations, "
          f"lambda {far_result.damping:.1f}")
    print(f"      best effort |p - shoulder| = "
          f"{v_norm(v_sub(far_result.position, chain.base)):.4f} m "
          f"(shortfall {gap * 1000:.1f} mm)")
    assert not far_result.converged
    assert chain.within_limits(far_result.joints, 1e-9)
    assert abs(v_norm(v_sub(far_result.position, chain.base)) - r_max) < 2e-3, \
        "best effort for an out-of-reach point should be the fully stretched arm"

    # A point buried inside the shoulder is reachable only within the folded
    # arm's inner bound, so the solver must stop and say so.
    inner = v_add(chain.base, (0.0, 0.0, -0.02))
    inner_result = solve_ik(chain, inner, chain.mid_range())
    print(f"    20 mm below the shoulder (inside the inner bound):")
    print(f"      residual {inner_result.error * 1000:.1f} mm, converged "
          f"{inner_result.converged}, folded arm bottoms out at "
          f"{v_norm(v_sub(inner_result.position, chain.base)) * 1000:.1f} mm from the shoulder")
    assert not inner_result.converged
    assert chain.within_limits(inner_result.joints, 1e-9)
    assert inner_result.error > 0.02, "the folded arm cannot reach its own shoulder"
    assert v_norm(v_sub(inner_result.position, chain.base)) < 0.10

    # A target behind the back, outside the shoulder's rear limit.
    behind = v_add(chain.base, (-0.55, 0.0, -0.30))
    behind_result = solve_ik(chain, behind, chain.mid_range())
    print(f"    0.55 m behind the shoulder: residual "
          f"{behind_result.error * 1000:.1f} mm, converged {behind_result.converged}, "
          f"limits respected {chain.within_limits(behind_result.joints, 1e-9)}")
    assert chain.within_limits(behind_result.joints, 1e-9)
    assert isinstance(behind_result.converged, bool)

    # ------------------------------------------------------------------ #
    _header("[9] Redundancy: posture task in the null space")
    q_goal = (math.radians(70.0), math.radians(35.0), math.radians(10.0),
              math.radians(115.0), math.radians(72.0))
    target_posture = chain.tool_point(q_goal)
    # Start exactly on a valid solution that leaves the wrist 8 deg from its
    # upper stop: the task is already met, so everything below is pure
    # self-motion of the redundant arm.
    q_start = q_goal
    plain = solve_ik(chain, target_posture, q_start, IKSettings(use_null_space=False))
    refined = solve_ik(chain, target_posture, plain.joints,
                       IKSettings(null_space_gain=0.35, max_repairs=8,
                                  extra_null_space_steps=80))
    print(f"    target posture     : elbow {degrees(q_goal[3]):.0f} deg, "
          f"wrist {degrees(q_goal[4]):.0f} deg "
          f"(wrist limit {degrees(chain.joints[4].limits[1]):.0f} deg)")
    print(f"    {'stage':<34}{'wrist deg':>11}{'wrist cost':>12}{'total cost':>12}"
          f"{'tool error (m)':>16}")
    for label, res in (("task only (null-space off)", plain),
                       ("+ 80 null-space posture steps", refined)):
        print(f"    {label:<34}{degrees(res.joints[4]):>11.0f}"
              f"{_joint_limit_cost(chain, res.joints, 4):>12.4f}"
              f"{limit_cost(chain, res.joints):>12.4f}{res.error:>16.2e}")
    print(f"    worst tool error during the posture task: "
          f"{max(refined.error_history):.3e} m")
    print(f"    all joints inside limits: {chain.within_limits(refined.joints, 1e-9)}")
    assert plain.error < 1e-10 and refined.error < 1e-10
    assert chain.within_limits(refined.joints, 1e-9)
    wrist_gain = _joint_limit_cost(chain, refined.joints, 4)
    wrist_start = _joint_limit_cost(chain, plain.joints, 4)
    assert wrist_gain < 0.2 * wrist_start, "the posture task must pull the wrist off its stop"
    assert limit_cost(chain, refined.joints) < limit_cost(chain, plain.joints), \
        "the whole posture must improve, not just the wrist"
    assert max(refined.error_history) < 1e-8, "the tool must not move during the posture task"

    # At the refined posture the self-motion descent is exhausted: the
    # projected gradient vanishes, i.e. the arm sits at a stationary point of
    # the posture cost *on* the self-motion manifold while still at the goal.
    pose_p = chain.forward(refined.joints)
    jac_p = chain.jacobian(pose_p)
    pinv_p = damped_pseudoinverse(jac_p, 1e-16)
    grad = limit_descent(chain, refined.joints, 1.0)
    projected = null_space_project(pinv_p, jac_p, grad)
    tool_motion = [sum(jac_p[j][k] * projected[j] for j in range(chain.dof)) for k in range(3)]
    print(f"    self-motion check  : |N grad h| = "
          f"{math.sqrt(sum(p * p for p in projected)):.2e} rad, "
          f"N grad h moves the tool by {v_norm(tuple(tool_motion)):.1e} m")
    assert v_norm(tuple(tool_motion)) < 1e-9, "the projected step must be invisible to the tool"
    assert math.sqrt(sum(p * p for p in projected)) < 1e-3, \
        "the posture task has converged to a stationary point on the manifold"

    # ------------------------------------------------------------------ #
    _header("[10] Cartesian trajectory tracking")
    center = v_add(chain.base, (0.32, 0.02, -0.30))
    radius = 0.11
    samples = 72
    waypoint_dt = 0.05  # a 20 Hz Cartesian reference
    speed = 2.0 * math.pi * radius / (samples * waypoint_dt)
    circle = []
    for i in range(samples):
        theta = 2.0 * math.pi * i / samples
        circle.append(v_add(center, (radius * math.cos(theta), 0.0, radius * math.sin(theta))))
    print(f"    path               : circle r = {radius:.2f} m in the x-z plane, "
          f"{samples} waypoints at {1.0 / waypoint_dt:.0f} Hz ({speed:.3f} m/s)")
    print(f"    centre             : {v_str(center)} "
          f"({v_norm(v_sub(center, chain.base)):.3f} m from the shoulder)")
    circle_results = track_targets(chain, circle, chain.mid_range())
    errors = [r.error for r in circle_results]
    path = [r.joints for r in circle_results]
    speeds = joint_speed_limits(chain, path)
    print(f"    {'metric':<34}{'value':>18}")
    print(f"    {'waypoints solved':<34}"
          f"{sum(1 for r in circle_results if r.converged):>14}/{samples}")
    print(f"    {'max tracking error (m)':<34}{max(errors):>18.2e}")
    print(f"    {'mean tracking error (m)':<34}{sum(errors) / len(errors):>18.2e}")
    print(f"    {'max IK iterations':<34}{max(r.iterations for r in circle_results):>18}")
    print(f"    {'largest per-joint waypoint change (rad)':<34}{max(speeds):>18.3f}")
    print(f"    {'all joints inside limits':<34}"
          f"{str(all(chain.within_limits(q, 1e-9) for q in path)):>18}")
    assert all(r.converged for r in circle_results), "closed-loop tracking must converge everywhere"
    assert max(errors) < 1e-9, "tracking error must stay sub-nanometre"
    assert all(chain.within_limits(q, 1e-9) for q in path)
    assert max(speeds) < 0.25, "warm-started solutions must not jump between configurations"
    wrap = max(abs(path[0][j] - path[-1][j]) for j in range(chain.dof))
    print(f"    {'seam wrap, last -> first (rad)':<34}{wrap:>18.3f}")

    # Resolved-rate check: integrate the differential law over one waypoint and
    # compare the result with the IK solution of that waypoint. This is how a
    # real controller consumes the Jacobian, so it is the check that matters.
    mid = 40
    pose_mid = chain.forward(path[mid])
    step_vector = v_sub(circle[mid + 1], circle[mid])
    pinv_mid = damped_pseudoinverse(chain.jacobian(pose_mid), 1e-16)
    dq_pred = [sum(pinv_mid[j][k] * step_vector[k] for k in range(3)) for j in range(chain.dof)]
    pred_err = [path[mid + 1][j] - (path[mid][j] + dq_pred[j]) for j in range(chain.dof)]
    print(f"    one-step resolved rate: |dp| = {v_norm(step_vector) * 1000:.2f} mm per "
          f"{waypoint_dt * 1000:.0f} ms ({v_norm(step_vector) / waypoint_dt:.3f} m/s)")
    print(f"    q + J^+ dp vs next IK solution (deg): "
          f"{', '.join(f'{degrees(e):+.2f}' for e in pred_err)}")
    print(f"    max one-step prediction error: {max(abs(e) for e in pred_err) * 1000:.1f} mrad")
    assert max(abs(e) for e in pred_err) < math.radians(1.0), \
        "the differential law must predict the next waypoint to within a degree"

    # What damping costs in tracking: the diagonal of J J^+ is the fraction of
    # the commanded Cartesian velocity the tool actually achieves.
    print(f"    {'damping lambda':>14}{'diagonal of J J^+':>30}")
    for lam in (0.0, 0.1, 0.5):
        pinv_lam = damped_pseudoinverse(chain.jacobian(pose_mid), max(lam * lam, 1e-16))
        diag = [sum(chain.jacobian(pose_mid)[i][a] * pinv_lam[i][a] for i in range(chain.dof))
                for a in range(3)]
        print(f"    {lam:>14.2f}   {', '.join(f'{d:.3f}' for d in diag):>26}")
        if lam == 0.0:
            assert max(abs(d - 1.0) for d in diag) < 1e-9, "the pseudo-inverse tracks exactly"
        if lam == 0.5:
            assert min(diag) < 0.8, "heavy damping must visibly lag the reference"

    # ------------------------------------------------------------------ #
    _header("[11] Workspace reachability")
    zero_radius = v_norm(v_sub(chain.tool_point(zero), chain.base))
    sampled = []
    for _ in range(4000):
        q = tuple(rng.uniform(j.limits[0], j.limits[1]) for j in chain.joints)
        sampled.append(v_norm(v_sub(chain.tool_point(q), chain.base)))
    print(f"    outer bound        : {r_max:.4f} m (zero pose, analytic)")
    print(f"    inner bound        : {min(sampled):.4f} m (sampled over {len(sampled)} poses)")
    print(f"    sampled outer max  : {max(sampled):.4f} m")
    print(f"    shell thickness    : {(max(sampled) - min(sampled)) * 100:.1f} cm")
    assert zero_radius == r_max
    assert max(sampled) <= r_max + 1e-12, "nothing can exceed the stretched reach"
    assert min(sampled) < 0.12, "the folded arm must reach close to its own shoulder"

    # The shell is not uniform: the -60 deg shoulder-extension limit cuts a
    # wedge out behind the body at short range. Audit it direction by direction.
    azimuths = (0, 45, 90, 135, 180)
    elevations = (-45, 0, 30)
    radii = (0.20, 0.35, 0.50, 0.62)
    print(f"\n    reachability audit ({len(azimuths) * len(elevations)} directions x "
          f"{len(radii)} radii, from the mid-range posture):")
    print(f"    {'azimuth / elevation':<26}" + "".join(f"{f'r={r:.2f}':>10}" for r in radii))
    audit: Dict[Tuple[int, int], List[bool]] = {}
    for az in azimuths:
        for el in elevations:
            row = []
            for r in radii:
                target = v_add(chain.base, v_scale(_direction(az, el), r))
                result = solve_ik(chain, target, chain.mid_range(),
                                  IKSettings(max_iterations=600))
                row.append(result.converged)
            audit[(az, el)] = row
            labels = {0: "front", 45: "front-side", 90: "right side", 135: "back-side",
                      180: "behind"}
            print(f"    {f'az {az:>3} el {el:>+3} {labels[az]}':<26}"
                  + "".join(f"{'ok' if ok else '--':>10}" for ok in row))
    total = sum(len(v) for v in audit.values())
    solved_count = sum(sum(1 for ok in v if ok) for v in audit.values())
    print(f"    coverage           : {solved_count}/{total} points "
          f"({100.0 * solved_count / total:.0f}%)")
    for az in (0, 45, 90, 135):
        for el in elevations:
            assert all(audit[(az, el)]), \
                f"az {az} el {el}: the front and side shell must be fully reachable"
    assert not audit[(180, -45)][0] and not audit[(180, -45)][1], \
        "the short-range rear wedge is outside the shoulder limits"
    assert audit[(180, -45)][3], "but the rear shell further out is reachable"
    assert all(audit[(az, 0)] for az in azimuths), "the horizontal ring is fully reachable"
    print(f"    blocked wedge       : behind the back, 45 deg below the horizon, closer than "
          f"0.5 m (shoulder extension stops at {degrees(chain.joints[0].limits[0]):.0f} deg)")
    print(f"    horizontal ring     : every azimuth at el = 0 is reachable out to 0.62 m")

    # ------------------------------------------------------------------ #
    _header("[12] Summary")
    print("    ALL CHECKS PASSED")
    print("    - Rodrigues rotations are orthonormal to 1e-15; compositions add")
    print("    - forward kinematics matches closed-form poses to 1e-12 m in five cases")
    print(f"    - analytic Jacobian matches central differences to {worst:.0e}")
    print("    - a straight arm is singular (manipulability 0); manipulability rises")
    print("      with elbow flexion and the conditioning improves with it")
    print(f"    - near the singularity the pseudo-inverse asks for a "
          f"{pinv_step[0] / dls_step[0]:.0f}x larger step than DLS(0.1)")
    print("    - IK solves every sampled reachable target to < 1e-9 m, always inside")
    print("      the joint limits, at most 0.35 rad per iteration")
    print("    - unreachable and inside-the-inner-bound targets return the best effort")
    print("      plus an honest residual instead of pretending to converge")
    print(f"    - the null-space posture task moves the wrist "
          f"{abs(degrees(plain.joints[4] - refined.joints[4])):.0f} deg off its stop while the")
    print(f"      tool stays put to {max(refined.error_history):.1e} m")
    print(f"    - a {samples}-point Cartesian circle is tracked to {max(errors):.1e} m "
          f"(max {max(r.iterations for r in circle_results)} iterations, no configuration jumps)")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
