#!/usr/bin/env python3
"""Planar 3-DOF humanoid leg dynamics and joint-torque control.

This module derives and verifies the rigid-body dynamics of a planar 3-DOF
humanoid leg (hip, knee, ankle) and uses them to compare three joint-torque
controllers:

1. ``PDController`` -- plain proportional-derivative feedback on joint
   position.  It has no model of gravity, so a held target droops (steady-state
   sag) by ``Kp^-1 g(q)``;
2. ``PDGravityController`` -- PD plus gravity compensation ``g(q)`` evaluated
   at the measured configuration.  It holds a constant target with zero
   steady-state error but lags behind a moving reference because it does not
   cancel the inertial and Coriolis torques;
3. ``ComputedTorqueController`` -- inverse-dynamics (computed-torque) control
   ``tau = M(q) (qdd_d + Kd edot + Kp e) + C(q, qd) qd + g(q)`` evaluated on a
   *nominal* model.  With an exact model the closed-loop error obeys
   ``e'' + Kd e' + Kp e = 0`` (exponential convergence, poles set by the
   gains alone).  The same controller is also evaluated against plants whose
   link masses and inertias are off by +/-20% (a sim-to-real model mismatch)
   and against a torque limit that is deliberately saturated.

Model
-----
The leg is a chain of three rigid links in the sagittal (x-z) plane, pinned at
the hip to a fixed pelvis:

* link 1: thigh, length ``L1 = 0.40 m``, mass ``m1 = 7.0 kg``;
* link 2: shank, length ``L2 = 0.40 m``, mass ``m2 = 3.5 kg``;
* link 3: foot,  length ``L3 = 0.20 m``, mass ``m3 = 1.2 kg``.

Each link is a uniform rod, so its centre of mass sits at its midpoint
(``c1 = 0.20``, ``c2 = 0.20``) or at ``c3 = 0.08 m`` from the ankle for the
foot, and its inertia about the centre of mass is ``m L^2 / 12``.

Conventions
-----------
* World frame: ``x`` forward (sagittal), ``z`` up.  The hip pin is the origin.
* ``theta_i`` is the *absolute* angle of link i measured from the downward
  vertical (``-z``) toward ``+x`` (forward, counter-clockwise in the x-z
  plane).  A point at distance ``r`` along link i from its proximal joint is
  at ``(x_prev + r sin(theta_i), z_prev - r cos(theta_i))``.
* Generalized coordinates are the relative joint angles
  ``q = (q1, q2, q3)`` with ``q1 = theta_1`` (hip),
  ``q2 = theta_2 - theta_1`` (knee), ``q3 = theta_3 - theta_2`` (ankle), so
  ``theta = A q`` with ``A`` lower-triangular ones.  For a human knee a
  *negative* ``q2`` is flexion (the shank folds backwards).
* Units: metres, kilograms, seconds, radians, Newton-metres.  Gravity is
  ``9.80665 m/s^2``.

Dynamics
--------
With absolute angles the kinetic energy has the closed form

    T = 1/2 * sum_i sum_j Mtilde_ij(theta) theta_dot_i theta_dot_j,
    Mtilde_ij = a_ij cos(theta_i - theta_j) + delta_ij I_i,
    a_ij = sum_k m_k r_ki r_kj,

where ``r_kj`` is the distance from joint j to the centre of mass of link k
along the chain (``L_j`` for ``j < k``, ``c_k`` for ``j == k``, 0 otherwise).
In relative coordinates ``M(q) = A^T Mtilde(A q) A``.  The potential energy is

    U(theta) = -g sum_j h_j cos(theta_j),
    h_j = m_j c_j + L_j sum_{k > j} m_k,

so gravity torques are ``gtilde_j = g h_j sin(theta_j)`` and
``g(q) = A^T gtilde(theta)``.  The Coriolis matrix ``C(q, qd)`` is built from
the Christoffel symbols of ``M(q)``,

    C_ij = sum_k 1/2 (dM_ij/dq_k + dM_ik/dq_j - dM_jk/dq_i) qd_k,

which guarantees ``Mdot - 2 C`` is skew-symmetric.  The equations of motion are

    M(q) qdd + C(q, qd) qd + g(q) = tau.

Both ``M(q)`` and its configuration derivatives are written analytically
(``dM/dq`` from the closed-form ``Mtilde``), so every identity can be checked
to machine precision instead of finite-difference accuracy.

Run with::

    python3 leg_torque_control.py

The ``__main__`` block prints a full verification report and raises
``AssertionError`` if any identity, conservation law, tracking bound or
controller comparison fails.  Exit status is 0 only when every check passes.

References
----------
* Spong, M. W., Hutchinson, S. & Vidyasagar, M., *Robot Modeling and
  Control*, 2nd ed., Wiley, 2006 -- Euler-Lagrange dynamics, Christoffel
  symbols, computed-torque control (Ch. 6, 8).
* Siciliano, B., Sciavicco, L., Villani, L. & Oriolo, G., *Robotics:
  Modelling, Planning and Control*, Springer, 2009 -- Ch. 7-8.
* Murray, R. M., Li, Z. & Sastry, S. S., *A Mathematical Introduction to
  Robotic Manipulation*, CRC Press, 1994 -- skew-symmetry of ``Mdot - 2C``.
* Kajita, S. et al., *Introduction to Humanoid Robotics*, Springer, 2014 --
  joint-torque control of legged robots.
* Luh, J. Y. S., Walker, M. W. & Paul, R. P. C., "On-line computational scheme
  for mechanical manipulators", *ASME J. Dynamic Systems, Measurement, and
  Control*, 102(2), 1980 -- the computed-torque method.
* Takegaki, M. & Arimoto, S., "A new feedback method for dynamic control of
  manipulators", *ASME J. Dynamic Systems, Measurement, and Control*, 103(2),
  1981 -- PD plus gravity compensation.
* Kelly, R., Santibanez, V. & Loria, A., *Control of Robot Manipulators in
  Joint Space*, Springer, 2005 -- joint-space PD+G and computed-torque control.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]

GRAVITY = 9.80665
_TWO_PI = 2.0 * math.pi

# Lower-triangular ones: theta = A q (absolute angles from relative angles).
A_MAT: Mat3 = (
    (1.0, 0.0, 0.0),
    (1.0, 1.0, 0.0),
    (1.0, 1.0, 1.0),
)


# --------------------------------------------------------------------------- #
# 3-vector and 3x3 matrix helpers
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
    """Euclidean inner product of two 3-vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_norm(a: Vec3) -> float:
    """Euclidean norm of a 3-vector."""
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_inf_norm(a: Vec3) -> float:
    """L-infinity (largest absolute component) norm of a 3-vector."""
    return max(abs(a[0]), abs(a[1]), abs(a[2]))


def v_str(a: Vec3, width: int = 8, digits: int = 4) -> str:
    """Format a 3-vector as a fixed-width tuple for report tables."""
    return "(" + ",".join(f"{v:>{width}.{digits}f}" for v in a) + ")"


def m_vec(a: Mat3, v: Vec3) -> Vec3:
    """Matrix-vector product ``a @ v``."""
    return (
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    )


def m_mul(a: Mat3, b: Mat3) -> Mat3:
    """Matrix-matrix product ``a @ b`` for 3x3 matrices."""
    return tuple(
        tuple(a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] for j in range(3))
        for i in range(3)
    )  # type: ignore[return-value]


def m_transpose(a: Mat3) -> Mat3:
    """Transpose of a 3x3 matrix."""
    return tuple(tuple(a[j][i] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def m_add(a: Mat3, b: Mat3) -> Mat3:
    """Sum of two 3x3 matrices."""
    return tuple(tuple(a[i][j] + b[i][j] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def m_sub(a: Mat3, b: Mat3) -> Mat3:
    """Difference ``a - b`` of two 3x3 matrices."""
    return tuple(tuple(a[i][j] - b[i][j] for j in range(3)) for i in range(3))  # type: ignore[return-value]


def m_scale(a: Mat3, s: float) -> Mat3:
    """Scalar multiple of a 3x3 matrix."""
    return tuple(tuple(a[i][j] * s for j in range(3)) for i in range(3))  # type: ignore[return-value]


def m_zeros() -> Mat3:
    """The 3x3 zero matrix."""
    return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def m_max_abs(a: Mat3) -> float:
    """Largest absolute entry of a 3x3 matrix."""
    return max(abs(a[i][j]) for i in range(3) for j in range(3))


def aT_vec(v: Vec3) -> Vec3:
    """Multiply by ``A^T``: ``(v1 + v2 + v3, v2 + v3, v3)``."""
    return (v[0] + v[1] + v[2], v[1] + v[2], v[2])


def symmetric_eigenvalues(a: Sequence[Sequence[float]]) -> List[float]:
    """Eigenvalues of a symmetric 3x3 matrix, ascending, by cyclic Jacobi."""
    m = [[float(a[i][j]) for j in range(3)] for i in range(3)]
    for _ in range(60):
        p, q, big = 0, 1, abs(m[0][1])
        for i in range(3):
            for j in range(i + 1, 3):
                if abs(m[i][j]) > big:
                    p, q, big = i, j, abs(m[i][j])
        if big < 1e-17:
            break
        app, aqq, apq = m[p][p], m[q][q], m[p][q]
        tau = (aqq - app) / (2.0 * apq)
        t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau)
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        for k in range(3):
            if k != p and k != q:
                akp, akq = m[k][p], m[k][q]
                m[k][p] = m[p][k] = c * akp - s * akq
                m[k][q] = m[q][k] = s * akp + c * akq
        m[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        m[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        m[p][q] = m[q][p] = 0.0
    return sorted(m[i][i] for i in range(3))


def solve_spd(a: Mat3, b: Vec3) -> Vec3:
    """Solve ``a x = b`` for symmetric positive-definite 3x3 ``a`` (Cholesky)."""
    l00 = math.sqrt(a[0][0])
    l10 = a[1][0] / l00
    l20 = a[2][0] / l00
    l11 = math.sqrt(a[1][1] - l10 * l10)
    l21 = (a[2][1] - l20 * l10) / l11
    l22 = math.sqrt(a[2][2] - l20 * l20 - l21 * l21)
    y0 = b[0] / l00
    y1 = (b[1] - l10 * y0) / l11
    y2 = (b[2] - l20 * y0 - l21 * y1) / l22
    x2 = y2 / l22
    x1 = (y1 - l21 * x2) / l11
    x0 = (y0 - l10 * x1 - l20 * x2) / l00
    return (x0, x1, x2)


# --------------------------------------------------------------------------- #
# Leg parameters and the Euler-Lagrange dynamics model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LegParams:
    """Inertial and geometric parameters of the planar 3-link leg.

    All lengths and COMs are in metres, masses in kilograms, inertias about
    each link's centre of mass in kg m^2, angles in radians.
    """

    length: Vec3      # (L1, L2, L3): thigh, shank, foot
    mass: Vec3        # (m1, m2, m3)
    com: Vec3         # (c1, c2, c3): proximal joint to link COM
    inertia: Vec3     # (I1, I2, I3): about each link COM
    gravity: float = GRAVITY

    def scaled(self, factors: Vec3) -> "LegParams":
        """Return a copy with each link's mass and inertia scaled by ``factors``.

        Lengths and COMs stay unchanged, which is what a payload or a
        mis-identified link mass looks like: the kinematics stay nominal and
        the inertial terms are wrong.
        """
        return LegParams(
            length=self.length,
            mass=tuple(self.mass[i] * factors[i] for i in range(3)),  # type: ignore[arg-type]
            com=self.com,
            inertia=tuple(self.inertia[i] * factors[i] for i in range(3)),  # type: ignore[arg-type]
            gravity=self.gravity,
        )


def nominal_leg_params() -> LegParams:
    """The nominal planar leg: uniform rods, 11.7 kg, 1.0 m hip-to-toe."""
    length = (0.40, 0.40, 0.20)
    mass = (7.0, 3.5, 1.2)
    com = (0.20, 0.20, 0.08)
    inertia = tuple(mass[i] * length[i] * length[i] / 12.0 for i in range(3))
    return LegParams(length=length, mass=mass, com=com, inertia=inertia)  # type: ignore[arg-type]


def abs_from_rel(q: Vec3) -> Vec3:
    """Absolute link angles ``theta = A q`` from relative joint angles."""
    return (q[0], q[0] + q[1], q[0] + q[1] + q[2])


def rel_from_abs(theta: Vec3) -> Vec3:
    """Relative joint angles ``q`` from absolute link angles ``theta``."""
    return (theta[0], theta[1] - theta[0], theta[2] - theta[1])


class LegModel:
    """Euler-Lagrange dynamics of the planar 3-link leg.

    The closed-form absolute-angle mass matrix and potential energy are
    transformed into relative joint coordinates with ``A^T (.) A``.  All
    quantities are analytic; nothing is differentiated numerically.
    """

    def __init__(self, params: LegParams):
        self.params = params
        length = params.length
        mass = params.mass
        com = params.com

        # r[k][j]: distance from joint j to link k's COM along the chain.
        r = [[0.0] * 3 for _ in range(3)]
        for k in range(3):
            for j in range(3):
                if j < k:
                    r[k][j] = length[j]
                elif j == k:
                    r[k][j] = com[k]
        self.r = r

        # a_ij = sum_k m_k r_ki r_kj (symmetric, configuration independent).
        a = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                a[i][j] = sum(mass[k] * r[k][i] * r[k][j] for k in range(3))
        self.a = a

        # h_j = m_j c_j + L_j * sum_{k > j} m_k : gravity first moment of joint j.
        h = [0.0] * 3
        for j in range(3):
            h[j] = mass[j] * com[j] + length[j] * sum(mass[k] for k in range(j + 1, 3))
        self.h = h

    # -- kinematics -------------------------------------------------------- #
    def absolute(self, q: Vec3) -> Vec3:
        """Absolute link angles ``theta`` for relative joint angles ``q``."""
        return abs_from_rel(q)

    def relative(self, theta: Vec3) -> Vec3:
        """Relative joint angles for absolute link angles."""
        return rel_from_abs(theta)

    def forward_kinematics(self, q: Vec3) -> Dict[str, Tuple[float, float]]:
        """2-D joint positions (x forward, z up) with the hip pin at the origin."""
        th = self.absolute(q)
        length = self.params.length
        com = self.params.com
        knee = (length[0] * math.sin(th[0]), -length[0] * math.cos(th[0]))
        ankle = (knee[0] + length[1] * math.sin(th[1]),
                 knee[1] - length[1] * math.cos(th[1]))
        toe = (ankle[0] + length[2] * math.sin(th[2]),
               ankle[1] - length[2] * math.cos(th[2]))
        # Link COMs: along each link from its proximal joint.
        c1 = (com[0] * math.sin(th[0]), -com[0] * math.cos(th[0]))
        c2 = (knee[0] + com[1] * math.sin(th[1]), knee[1] - com[1] * math.cos(th[1]))
        c3 = (ankle[0] + com[2] * math.sin(th[2]), ankle[1] - com[2] * math.cos(th[2]))
        return {"hip": (0.0, 0.0), "knee": knee, "ankle": ankle, "toe": toe,
                "com1": c1, "com2": c2, "com3": c3}

    # -- mass matrix ------------------------------------------------------- #
    def mass_matrix_abs(self, theta: Vec3) -> Mat3:
        """Mass matrix ``Mtilde(theta)`` in absolute-angle coordinates."""
        a = self.a
        inertia = self.params.inertia
        out = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                out[i][j] = a[i][j] * math.cos(theta[i] - theta[j])
            out[i][i] += inertia[i]
        return tuple(tuple(r) for r in out)  # type: ignore[return-value]

    def mass_matrix(self, q: Vec3) -> Mat3:
        """Joint-space mass matrix ``M(q) = A^T Mtilde(Aq) A`` (SPD)."""
        q0, q1, q2 = q
        t0, t1, t2 = q0, q0 + q1, q0 + q1 + q2
        a = self.a
        inertia = self.params.inertia
        c01 = math.cos(t0 - t1)
        c02 = math.cos(t0 - t2)
        c12 = math.cos(t1 - t2)
        g00 = a[0][0] + inertia[0]
        g01 = a[0][1] * c01
        g02 = a[0][2] * c02
        g11 = a[1][1] + inertia[1]
        g12 = a[1][2] * c12
        g22 = a[2][2] + inertia[2]
        # T = Mtilde A
        t00, t01, t02 = g00 + g01 + g02, g01 + g02, g02
        t10, t11, t12 = g01 + g11 + g12, g11 + g12, g12
        t20, t21, t22 = g02 + g12 + g22, g12 + g22, g22
        return ((t00 + t10 + t20, t01 + t11 + t21, t02 + t12 + t22),
                (t10 + t20, t11 + t21, t12 + t22),
                (t20, t21, t22))

    def _dm_dtheta(self, theta: Vec3) -> List[List[List[float]]]:
        """Analytic ``dMtilde/dtheta_m`` for m = 0, 1, 2 (nested lists).

        ``dMtilde_ij/dtheta_m = -a_ij sin(theta_i - theta_j) (delta_im - delta_jm)``
        so each ``dMtilde/dtheta_m`` is nonzero only in row m and column m.
        """
        a = self.a
        t0, t1, t2 = theta
        sin_d = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                if i != j:
                    sin_d[i][j] = a[i][j] * math.sin(theta[i] - theta[j])
        out: List[List[List[float]]] = []
        for m in range(3):
            g = [[0.0] * 3 for _ in range(3)]
            for j in range(3):
                if j != m:
                    g[m][j] = -sin_d[m][j]
                    g[j][m] = sin_d[j][m]
            out.append(g)
        return out

    def dm_dq(self, q: Vec3) -> List[Mat3]:
        """Analytic ``dM/dq_n`` for n = 0, 1, 2 (list of three 3x3 matrices).

        ``dM/dq_n = sum_{m >= n} dM/dtheta_m`` with
        ``dM/dtheta_m = A^T (dMtilde/dtheta_m) A``, evaluated analytically.
        """
        q0, q1, q2 = q
        theta = (q0, q0 + q1, q0 + q1 + q2)
        dmt = self._dm_dtheta(theta)
        dm_theta: List[Mat3] = []
        for g in dmt:
            # T = g A: column 0 is the row sum of g, column 1 the sum of
            # columns 1..2, column 2 is column 2.
            t = [[0.0] * 3 for _ in range(3)]
            for i in range(3):
                g0, g1, g2 = g[i]
                t[i][0] = g0 + g1 + g2
                t[i][1] = g1 + g2
                t[i][2] = g2
            b = [[0.0] * 3 for _ in range(3)]
            for j in range(3):
                b[2][j] = t[2][j]
                b[1][j] = t[1][j] + t[2][j]
                b[0][j] = t[0][j] + t[1][j] + t[2][j]
            dm_theta.append(((b[0][0], b[0][1], b[0][2]),
                             (b[1][0], b[1][1], b[1][2]),
                             (b[2][0], b[2][1], b[2][2])))
        d0, d1, d2 = dm_theta[0], dm_theta[1], dm_theta[2]
        out: List[Mat3] = [m_zeros(), m_zeros(), m_zeros()]
        out[2] = d2
        out[1] = tuple(
            tuple(d2[i][j] + d1[i][j] for j in range(3)) for i in range(3)
        )  # type: ignore[assignment]
        out[0] = tuple(
            tuple(d2[i][j] + d1[i][j] + d0[i][j] for j in range(3)) for i in range(3)
        )  # type: ignore[assignment]
        return out

    # -- Coriolis / centrifugal -------------------------------------------- #
    def christoffel_matrix(self, q: Vec3, qd: Vec3) -> Mat3:
        """Coriolis matrix from Christoffel symbols of the first kind."""
        dm = self.dm_dq(q)
        out = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                s = 0.0
                for k in range(3):
                    gamma = 0.5 * (dm[k][i][j] + dm[j][i][k] - dm[i][j][k])
                    s += gamma * qd[k]
                out[i][j] = s
        return tuple(tuple(row) for row in out)  # type: ignore[return-value]

    def coriolis_vector(self, q: Vec3, qd: Vec3) -> Vec3:
        """Generalized Coriolis/centrifugal force ``C(q, qd) qd``.

        Contracts the Christoffel symbols of ``M(q)`` directly:
        ``(C qd)_i = sum_jk (d_k M_ij - 1/2 d_i M_jk) qd_j qd_k``, which is
        algebraically identical to ``sum_jk Gamma_ijk qd_j qd_k`` because the
        first two Christoffel terms are equal after swapping j and k.  This
        avoids materialising the C matrix inside every RK4 stage; the full
        matrix is built explicitly by ``christoffel_matrix`` for the
        skew-symmetry check.
        """
        dm = self.dm_dq(q)
        q0, q1, q2 = qd
        qdv = (q0, q1, q2)
        m0, m1, m2 = dm[0], dm[1], dm[2]
        out = [0.0, 0.0, 0.0]
        for i in range(3):
            mi = dm[i]
            s = 0.0
            for j in range(3):
                mij = mi[j]
                t_km = m0[i][j] * q0 + m1[i][j] * q1 + m2[i][j] * q2
                t_i = mij[0] * q0 + mij[1] * q1 + mij[2] * q2
                s += (t_km - 0.5 * t_i) * qdv[j]
            out[i] = s
        return (out[0], out[1], out[2])

    def coriolis_vector_abs(self, theta: Vec3, thetad: Vec3) -> Vec3:
        """Closed-form Coriolis term in absolute angles.

        For a planar chain in absolute coordinates
        ``c_i = sum_j a_ij sin(theta_i - theta_j) theta_dot_j^2``; mapped back
        to relative coordinates this is ``A^T c``.  It is an independent check
        of the Christoffel construction.
        """
        a = self.a
        c = [0.0, 0.0, 0.0]
        for i in range(3):
            s = 0.0
            for j in range(3):
                s += a[i][j] * math.sin(theta[i] - theta[j]) * thetad[j] * thetad[j]
            c[i] = s
        return aT_vec((c[0], c[1], c[2]))

    # -- gravity / energy -------------------------------------------------- #
    def gravity(self, q: Vec3) -> Vec3:
        """Gravity torque vector ``g(q) = dU/dq`` (torque needed to hold)."""
        q0, q1, q2 = q
        t0, t1, t2 = q0, q0 + q1, q0 + q1 + q2
        gg = self.params.gravity
        h = self.h
        g0 = gg * h[0] * math.sin(t0)
        g1 = gg * h[1] * math.sin(t1)
        g2 = gg * h[2] * math.sin(t2)
        return (g0 + g1 + g2, g1 + g2, g2)

    def potential_energy(self, q: Vec3) -> float:
        """Gravitational potential ``U(q) = -g sum_j h_j cos(theta_j)``."""
        theta = self.absolute(q)
        return -self.params.gravity * sum(self.h[j] * math.cos(theta[j]) for j in range(3))

    def kinetic_energy(self, q: Vec3, qd: Vec3) -> float:
        """Kinetic energy ``1/2 qd^T M(q) qd``."""
        return 0.5 * v_dot(qd, m_vec(self.mass_matrix(q), qd))

    def total_energy(self, q: Vec3, qd: Vec3) -> float:
        """Mechanical energy ``K + U`` (the quantity conserved in free fall)."""
        return self.kinetic_energy(q, qd) + self.potential_energy(q)

    def com_position(self, q: Vec3) -> Tuple[float, float]:
        """Whole-leg centre of mass (x, z) in the hip frame."""
        fk = self.forward_kinematics(q)
        mass = self.params.mass
        mt = sum(mass)
        x = sum(mass[i] * fk[f"com{i + 1}"][0] for i in range(3)) / mt
        z = sum(mass[i] * fk[f"com{i + 1}"][1] for i in range(3)) / mt
        return (x, z)

    # -- dynamics ---------------------------------------------------------- #
    def inverse_dynamics(self, q: Vec3, qd: Vec3, qdd: Vec3) -> Vec3:
        """Joint torque ``tau = M(q) qdd + C(q, qd) qd + g(q)``."""
        inertial = m_vec(self.mass_matrix(q), qdd)
        coriolis = self.coriolis_vector(q, qd)
        grav = self.gravity(q)
        return v_add(v_add(inertial, coriolis), grav)

    def forward_dynamics(self, q: Vec3, qd: Vec3, tau: Vec3) -> Vec3:
        """Joint acceleration ``qdd = M(q)^-1 (tau - C(q, qd) qd - g(q))``."""
        m = self.mass_matrix(q)
        coriolis = self.coriolis_vector(q, qd)
        grav = self.gravity(q)
        rhs = (tau[0] - coriolis[0] - grav[0],
               tau[1] - coriolis[1] - grav[1],
               tau[2] - coriolis[2] - grav[2])
        return solve_spd(m, rhs)

    def rk4_step(self, q: Vec3, qd: Vec3, tau: Vec3, dt: float) -> Tuple[Vec3, Vec3]:
        """One classical Runge-Kutta step with a constant (zero-order-held) torque."""
        k1q = qd
        k1v = self.forward_dynamics(q, qd, tau)
        hdt = 0.5 * dt
        q2 = (q[0] + hdt * k1q[0], q[1] + hdt * k1q[1], q[2] + hdt * k1q[2])
        v2 = (qd[0] + hdt * k1v[0], qd[1] + hdt * k1v[1], qd[2] + hdt * k1v[2])
        k2q = v2
        k2v = self.forward_dynamics(q2, v2, tau)
        q3 = (q[0] + hdt * k2q[0], q[1] + hdt * k2q[1], q[2] + hdt * k2q[2])
        v3 = (qd[0] + hdt * k2v[0], qd[1] + hdt * k2v[1], qd[2] + hdt * k2v[2])
        k3q = v3
        k3v = self.forward_dynamics(q3, v3, tau)
        q4 = (q[0] + dt * k3q[0], q[1] + dt * k3q[1], q[2] + dt * k3q[2])
        v4 = (qd[0] + dt * k3v[0], qd[1] + dt * k3v[1], qd[2] + dt * k3v[2])
        k4q = v4
        k4v = self.forward_dynamics(q4, v4, tau)
        s = dt / 6.0
        qn = (q[0] + s * (k1q[0] + 2.0 * k2q[0] + 2.0 * k3q[0] + k4q[0]),
              q[1] + s * (k1q[1] + 2.0 * k2q[1] + 2.0 * k3q[1] + k4q[1]),
              q[2] + s * (k1q[2] + 2.0 * k2q[2] + 2.0 * k3q[2] + k4q[2]))
        vn = (qd[0] + s * (k1v[0] + 2.0 * k2v[0] + 2.0 * k3v[0] + k4v[0]),
              qd[1] + s * (k1v[1] + 2.0 * k2v[1] + 2.0 * k3v[1] + k4v[1]),
              qd[2] + s * (k1v[2] + 2.0 * k2v[2] + 2.0 * k3v[2] + k4v[2]))
        return qn, vn

    def euler_step(self, q: Vec3, qd: Vec3, tau: Vec3, dt: float) -> Tuple[Vec3, Vec3]:
        """One explicit forward-Euler step (used only as a contrasting baseline)."""
        acc = self.forward_dynamics(q, qd, tau)
        return (v_add(q, v_scale(qd, dt)), v_add(qd, v_scale(acc, dt)))


# --------------------------------------------------------------------------- #
# Poses, reference trajectories, and tasks
# --------------------------------------------------------------------------- #
# Standing pose: slightly bent knee, foot flat (theta_3 = 90 deg from the
# downward vertical, i.e. the foot points forward horizontally).
STAND_ABS: Vec3 = (0.10, -0.10, 0.5 * math.pi)
Q_STAND: Vec3 = rel_from_abs(STAND_ABS)          # (0.10, -0.20, 1.6708)

# "Knee-raised step" goal pose: hip flexed 0.78 rad, knee flexed 1.22 rad,
# foot pitched toe-down (theta_3 = 1.30 rad from the downward vertical).
LIFT_ABS: Vec3 = (0.78, -0.44, 1.30)
Q_LIFT: Vec3 = rel_from_abs(LIFT_ABS)            # (0.78, -1.22, 1.74)

# Sinusoidal squat: two 2 s cycles; hip folds forward, knee flexes, and the
# ankle compensates so the foot stays level (theta_3 = pi/2 throughout).
SQUAT_PERIOD = 2.0
SQUAT_CYCLES = 2
SQUAT_DURATION = SQUAT_PERIOD * SQUAT_CYCLES
SQUAT_AMP: Vec3 = (0.30, -0.62, 0.32)            # delta q at the bottom of the squat

# Sinusoidal swing: two 1.5 s cycles of a gait-like swing.  q_d(t) = centre
# + amp * sin(w t): hip sweeps +/-0.45 rad, the knee flexes in phase, the
# ankle pitches the foot.
SWING_PERIOD = 1.5
SWING_CYCLES = 2
SWING_DURATION = SWING_PERIOD * SWING_CYCLES
SWING_CENTER: Vec3 = (0.10, -0.50, Q_STAND[2])
SWING_AMP: Vec3 = (0.45, -0.30, 0.25)

# Minimum-jerk step-to-target: 1.2 s quintic move from Q_STAND to Q_LIFT,
# then 1.3 s of holding the target.
STEP_MOVE_TIME = 1.2
STEP_HOLD_TIME = 1.3
STEP_DURATION = STEP_MOVE_TIME + STEP_HOLD_TIME


def squat_reference(t: float) -> Tuple[Vec3, Vec3, Vec3]:
    """Sinusoidal squat reference ``(q_d, qd_d, qdd_d)`` at time ``t``."""
    w = _TWO_PI / SQUAT_PERIOD
    s = 0.5 * (1.0 - math.cos(w * t))
    sd = 0.5 * w * math.sin(w * t)
    sdd = 0.5 * w * w * math.cos(w * t)
    amp = SQUAT_AMP
    q = v_add(Q_STAND, v_scale(amp, s))
    qd = v_scale(amp, sd)
    qdd = v_scale(amp, sdd)
    return q, qd, qdd


def swing_reference(t: float) -> Tuple[Vec3, Vec3, Vec3]:
    """Gait-like sinusoidal swing reference ``(q_d, qd_d, qdd_d)``."""
    w = _TWO_PI / SWING_PERIOD
    sn = math.sin(w * t)
    cs = math.cos(w * t)
    q = v_add(SWING_CENTER, v_scale(SWING_AMP, sn))
    qd = v_scale(SWING_AMP, w * cs)
    qdd = v_scale(SWING_AMP, -w * w * sn)
    return q, qd, qdd


def _minjerk_profile(u: float) -> Tuple[float, float, float]:
    """Quintic minimum-jerk profile ``(s, ds/du, d2s/du2)`` for ``u`` in [0, 1]."""
    if u <= 0.0:
        return 0.0, 0.0, 0.0
    if u >= 1.0:
        return 1.0, 0.0, 0.0
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u
    u5 = u4 * u
    s = 10.0 * u3 - 15.0 * u4 + 6.0 * u5
    sd = 30.0 * u2 - 60.0 * u3 + 30.0 * u4
    sdd = 60.0 * u - 180.0 * u2 + 120.0 * u3
    return s, sd, sdd


def minjerk_reference(t: float) -> Tuple[Vec3, Vec3, Vec3]:
    """Minimum-jerk move ``Q_STAND -> Q_LIFT`` (1.2 s) and hold (to 2.5 s)."""
    u = t / STEP_MOVE_TIME
    s, sd, sdd = _minjerk_profile(u)
    delta = v_sub(Q_LIFT, Q_STAND)
    q = v_add(Q_STAND, v_scale(delta, s))
    qd = v_scale(delta, sd / STEP_MOVE_TIME)
    qdd = v_scale(delta, sdd / (STEP_MOVE_TIME * STEP_MOVE_TIME))
    return q, qd, qdd


def hold_reference(t: float) -> Tuple[Vec3, Vec3, Vec3]:
    """Constant setpoint at ``Q_LIFT`` (a step target to regulate onto)."""
    return Q_LIFT, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Task:
    """A reference-tracking scenario: reference plus the initial state offset.

    The initial state is ``q(0) = q_d(0) + initial_offset`` and
    ``qd(0) = qd_d(0) + initial_velocity_offset``.
    """

    key: str
    title: str
    duration: float
    reference: Callable[[float], Tuple[Vec3, Vec3, Vec3]]
    initial_offset: Vec3
    initial_velocity_offset: Vec3 = (0.0, 0.0, 0.0)


def make_tasks() -> Dict[str, Task]:
    """The four evaluation tasks used throughout the report."""
    return {
        "squat": Task(
            key="squat",
            title="Sinusoidal squat (2 x 2.0 s, foot level)",
            duration=SQUAT_DURATION,
            reference=squat_reference,
            initial_offset=(0.03, -0.04, 0.03),
        ),
        "swing": Task(
            key="swing",
            title="Sinusoidal swing (2 x 1.5 s, hip/knee/ankle)",
            duration=SWING_DURATION,
            reference=swing_reference,
            initial_offset=(0.05, -0.06, 0.04),
        ),
        "step": Task(
            key="step",
            title="Minimum-jerk step to target (1.2 s) + hold (1.3 s)",
            duration=STEP_DURATION,
            reference=minjerk_reference,
            initial_offset=(0.0, 0.0, 0.0),
        ),
        "hold": Task(
            key="hold",
            title="Constant setpoint (step target, 3.0 s)",
            duration=3.0,
            reference=hold_reference,
            initial_offset=(0.10, -0.14, 0.07),
        ),
    }


# --------------------------------------------------------------------------- #
# Controllers
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Gains:
    """Diagonal joint-space PD gains shared by all three controllers."""

    kp: Vec3 = (100.0, 100.0, 100.0)   # N m / rad
    kd: Vec3 = (20.0, 20.0, 20.0)      # N m s / rad


def default_gains() -> Gains:
    """Critically damped design: ``Kp = w^2``, ``Kd = 2 w`` with ``w = 10 rad/s``."""
    return Gains()


def _pd_terms(q: Vec3, qd: Vec3, ref: Tuple[Vec3, Vec3, Vec3]) -> Tuple[Vec3, Vec3]:
    """Position error ``q_d - q`` and velocity error ``qd_d - qd``."""
    q_d, qd_d, _ = ref
    e = (q_d[0] - q[0], q_d[1] - q[1], q_d[2] - q[2])
    ed = (qd_d[0] - qd[0], qd_d[1] - qd[1], qd_d[2] - qd[2])
    return e, ed


class PDController:
    """Plain PD feedback on joint angles -- no model of gravity."""

    label = "PD"

    def __init__(self, gains: Gains):
        self.gains = gains

    def torque(self, q: Vec3, qd: Vec3, ref: Tuple[Vec3, Vec3, Vec3]) -> Vec3:
        """Command ``tau = Kp e + Kd e_dot``."""
        e, ed = _pd_terms(q, qd, ref)
        kp, kd = self.gains.kp, self.gains.kd
        return tuple(kp[i] * e[i] + kd[i] * ed[i] for i in range(3))  # type: ignore[return-value]


class PDGravityController(PDController):
    """PD feedback plus gravity compensation ``g(q)`` at the measured pose."""

    label = "PD+G"

    def __init__(self, gains: Gains, nominal: LegModel):
        super().__init__(gains)
        self.nominal = nominal

    def torque(self, q: Vec3, qd: Vec3, ref: Tuple[Vec3, Vec3, Vec3]) -> Vec3:
        """Command ``tau = Kp e + Kd e_dot + g(q)``."""
        e, ed = _pd_terms(q, qd, ref)
        kp, kd = self.gains.kp, self.gains.kd
        g = self.nominal.gravity(q)
        return (kp[0] * e[0] + kd[0] * ed[0] + g[0],
                kp[1] * e[1] + kd[1] * ed[1] + g[1],
                kp[2] * e[2] + kd[2] * ed[2] + g[2])


class ComputedTorqueController:
    """Inverse-dynamics (computed-torque) control on a nominal model.

    ``tau = M_nom(q) (qdd_d + Kd e_dot + Kp e) + C_nom(q, qd) qd + g_nom(q)``

    With ``nominal`` equal to the plant this linearises the error dynamics to
    ``e'' + Kd e' + Kp e = 0``.
    """

    label = "CTC"

    def __init__(self, gains: Gains, nominal: LegModel):
        self.gains = gains
        self.nominal = nominal

    def torque(self, q: Vec3, qd: Vec3, ref: Tuple[Vec3, Vec3, Vec3]) -> Vec3:
        """Command the computed-torque law at the current state."""
        q_d, qd_d, qdd_d = ref
        e, ed = _pd_terms(q, qd, ref)
        kp, kd = self.gains.kp, self.gains.kd
        v = (qdd_d[0] + kd[0] * ed[0] + kp[0] * e[0],
             qdd_d[1] + kd[1] * ed[1] + kp[1] * e[1],
             qdd_d[2] + kd[2] * ed[2] + kp[2] * e[2])
        inertial = m_vec(self.nominal.mass_matrix(q), v)
        coriolis = self.nominal.coriolis_vector(q, qd)
        grav = self.nominal.gravity(q)
        return v_add(v_add(inertial, coriolis), grav)


class ComputedTorqueIntegralController:
    """Computed-torque control with an integral term (robust variant, CTC-I).

    ``tau = M_nom(q)(qdd_d + Kd e_dot + Kp e + Ki xi) + C_nom(q, qd) qd + g_nom(q)``
    with ``xi_dot = e``.  Under a constant gravity mismatch ``dg`` the plain
    CTC law settles at ``e = Kp^-1 M_nom^-1 dg``; the integrator drives that
    offset to zero.  With gains ``Kp = 3 w^2, Kd = 3 w, Ki = w^3`` the nominal
    closed-loop error equation is ``(s + w)^3 = 0`` (triple pole at ``-w``).

    The integrator is clamped to ``+/- xi_limit`` (anti-windup) and is reset
    by ``reset()`` at the start of every simulation.
    """

    label = "CTC-I"

    def __init__(self, gains: Gains, nominal: LegModel, ki: Vec3,
                 xi_limit: float = 1.0, dt: float = 1e-3):
        self.gains = gains
        self.nominal = nominal
        self.ki = ki
        self.xi_limit = xi_limit
        self.dt = dt
        self.xi = [0.0, 0.0, 0.0]

    def reset(self) -> None:
        """Zero the integral accumulator."""
        self.xi = [0.0, 0.0, 0.0]

    def torque(self, q: Vec3, qd: Vec3, ref: Tuple[Vec3, Vec3, Vec3]) -> Vec3:
        """Command the CTC law with integral action and advance the integral."""
        q_d, qd_d, qdd_d = ref
        e, ed = _pd_terms(q, qd, ref)
        kp, kd = self.gains.kp, self.gains.kd
        xi = self.xi
        ki = self.ki
        v = (qdd_d[0] + kd[0] * ed[0] + kp[0] * e[0] + ki[0] * xi[0],
             qdd_d[1] + kd[1] * ed[1] + kp[1] * e[1] + ki[1] * xi[1],
             qdd_d[2] + kd[2] * ed[2] + kp[2] * e[2] + ki[2] * xi[2])
        inertial = m_vec(self.nominal.mass_matrix(q), v)
        coriolis = self.nominal.coriolis_vector(q, qd)
        grav = self.nominal.gravity(q)
        # Semi-implicit update after computing the command; clamped (anti-windup).
        for i in range(3):
            x = xi[i] + e[i] * self.dt
            xi[i] = max(-self.xi_limit, min(self.xi_limit, x))
        return v_add(v_add(inertial, coriolis), grav)


# --------------------------------------------------------------------------- #
# Closed-loop simulation and metrics
# --------------------------------------------------------------------------- #
@dataclass
class SimTrace:
    """Per-tick record of a closed-loop simulation (control period ``dt``)."""

    dt: float
    q: List[Vec3]
    qd: List[Vec3]
    err: List[Vec3]        # q_d - q at each tick
    q_ref: List[Vec3]
    tau: List[Vec3]        # commanded torque after clamping
    tau_raw: List[Vec3]    # torque before clamping
    saturated: List[bool]


@dataclass
class SimMetrics:
    """Summary statistics of one closed-loop run."""

    rmse: float                 # sqrt(mean ||e||^2) over the whole run [rad]
    rmse_late: float            # same, over t >= 1.0 s (after the transient)
    rmse_joint: Vec3            # per-joint RMSE over the whole run
    max_err: float              # max ||e|| over the run [rad]
    max_err_joint: float        # max |e_i| over the run [rad]
    final_err: float            # ||e|| at the last tick [rad]
    steady_err: float           # mean ||e|| over the last 0.5 s [rad]
    steady_err_joint: Vec3      # mean |e_i| over the last 0.5 s [rad]
    tau_peak: Vec3              # max |tau_i| [N m]
    tau_rms: Vec3               # RMS tau_i [N m]
    saturated_ticks: int
    saturation_fraction: float
    limit_utilisation: float    # max_i tau_peak_i / tau_max_i
    finite: bool


def simulate(task: Task, controller: object, plant: LegModel, tau_max: Vec3,
             dt: float = 1e-3) -> SimTrace:
    """Run ``task`` under ``controller`` on ``plant`` with zero-order-held torque.

    The controller runs at ``1/dt`` Hz; its torque is clamped componentwise to
    ``[-tau_max, +tau_max]`` and the plant is integrated with one RK4 step per
    control tick.
    """
    n_steps = int(round(task.duration / dt))
    if hasattr(controller, "reset"):
        controller.reset()  # type: ignore[attr-defined]
    q_d0, qd_d0, _ = task.reference(0.0)
    q = v_add(q_d0, task.initial_offset)
    qd = v_add(qd_d0, task.initial_velocity_offset)

    trace = SimTrace(dt=dt, q=[], qd=[], err=[], q_ref=[], tau=[], tau_raw=[],
                     saturated=[])
    for k in range(n_steps + 1):
        t = k * dt
        ref = task.reference(t)
        q_d = ref[0]
        tau = controller.torque(q, qd, ref)  # type: ignore[attr-defined]
        clipped = (
            max(-tau_max[0], min(tau_max[0], tau[0])),
            max(-tau_max[1], min(tau_max[1], tau[1])),
            max(-tau_max[2], min(tau_max[2], tau[2])),
        )
        sat = (clipped[0] != tau[0]) or (clipped[1] != tau[1]) or (clipped[2] != tau[2])
        trace.q.append(q)
        trace.qd.append(qd)
        trace.q_ref.append(q_d)
        trace.err.append((q_d[0] - q[0], q_d[1] - q[1], q_d[2] - q[2]))
        trace.tau_raw.append(tau)
        trace.tau.append(clipped)
        trace.saturated.append(sat)
        if k < n_steps:
            q, qd = plant.rk4_step(q, qd, clipped, dt)
    return trace


def compute_metrics(trace: SimTrace, tau_max: Vec3,
                    late_start: float = 1.0) -> SimMetrics:
    """Summarise a trace: RMSE, peak error, steady-state error and torque usage."""
    dt = trace.dt
    n = len(trace.err)
    n_late = 0
    n_tail = max(1, int(round(0.5 / dt)))
    sq = 0.0
    sq_late = 0.0
    sq_joint = [0.0, 0.0, 0.0]
    max_err = 0.0
    max_err_joint = 0.0
    sq_tau = [0.0, 0.0, 0.0]
    peak = [0.0, 0.0, 0.0]
    sat = 0
    finite = True
    tail_sum = [0.0, 0.0, 0.0]
    for k in range(n):
        e = trace.err[k]
        ne = v_norm(e)
        sq += ne * ne
        for i in range(3):
            sq_joint[i] += e[i] * e[i]
        if k * dt >= late_start:
            sq_late += ne * ne
            n_late += 1
        if ne > max_err:
            max_err = ne
        mi = v_inf_norm(e)
        if mi > max_err_joint:
            max_err_joint = mi
        tau = trace.tau[k]
        for i in range(3):
            sq_tau[i] += tau[i] * tau[i]
            if abs(tau[i]) > peak[i]:
                peak[i] = abs(tau[i])
        if trace.saturated[k]:
            sat += 1
        if k >= n - n_tail:
            for i in range(3):
                tail_sum[i] += abs(e[i])
        vals = list(trace.q[k]) + list(trace.qd[k]) + list(tau)
        if any(v != v or abs(v) > 1e12 for v in vals):
            finite = False

    tail = trace.err[-1]
    tau_peak = (peak[0], peak[1], peak[2])
    util = max(tau_peak[i] / tau_max[i] for i in range(3))
    return SimMetrics(
        rmse=math.sqrt(sq / n),
        rmse_late=math.sqrt(sq_late / max(n_late, 1)),
        rmse_joint=tuple(math.sqrt(sq_joint[i] / n) for i in range(3)),  # type: ignore[arg-type]
        max_err=max_err,
        max_err_joint=max_err_joint,
        final_err=v_norm(tail),
        steady_err=v_norm(tuple(tail_sum[i] / min(n_tail, n) for i in range(3))),  # type: ignore[arg-type]
        steady_err_joint=tuple(tail_sum[i] / min(n_tail, n) for i in range(3)),  # type: ignore[arg-type]
        tau_peak=tau_peak,
        tau_rms=tuple(math.sqrt(sq_tau[i] / n) for i in range(3)),  # type: ignore[arg-type]
        saturated_ticks=sat,
        saturation_fraction=sat / n,
        limit_utilisation=util,
        finite=finite,
    )


# --------------------------------------------------------------------------- #
# Report formatting helpers
# --------------------------------------------------------------------------- #
def _header(text: str) -> None:
    """Print a report section header."""
    print()
    print(text)
    print("-" * len(text))


def _pt(p: Tuple[float, float]) -> str:
    """Format a 2-D point."""
    return f"({p[0]:+.4f}, {p[1]:+.4f})"


def _random_poses(rng: random.Random, count: int) -> List[Vec3]:
    """Sample joint configurations across the working range of the leg."""
    out: List[Vec3] = []
    for _ in range(count):
        out.append((rng.uniform(-1.5, 1.5),
                    rng.uniform(-2.4, 0.3),
                    rng.uniform(0.2, 2.8)))
    return out


def _random_states(rng: random.Random, count: int) -> List[Tuple[Vec3, Vec3]]:
    """Sample (q, qd) state pairs for the Coriolis / skew-symmetry audit."""
    out: List[Tuple[Vec3, Vec3]] = []
    for _ in range(count):
        q = (rng.uniform(-1.5, 1.5), rng.uniform(-2.4, 0.3), rng.uniform(0.2, 2.8))
        qd = (rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0))
        out.append((q, qd))
    return out


def _m_rows(m: Mat3, indent: str = "                        ") -> str:
    """Format a 3x3 matrix as three aligned, indented rows."""
    rows = []
    for i in range(3):
        body = "[ " + ", ".join(f"{m[i][j]:+8.4f}" for j in range(3)) + "]"
        rows.append(indent + body)
    return "\n".join(rows)


def free_fall_run(model: LegModel, q0: Vec3, qd0: Vec3, dt: float, duration: float,
                  stepper: str = "rk4") -> Dict[str, float]:
    """Integrate torque-free motion and report energy drift and speed range."""
    q, qd = q0, qd0
    e0 = model.total_energy(q, qd)
    n = int(round(duration / dt))
    worst = 0.0
    k_min = model.kinetic_energy(q, qd)
    k_max = k_min
    speed_max = 0.0
    for _ in range(n):
        if stepper == "rk4":
            q, qd = model.rk4_step(q, qd, (0.0, 0.0, 0.0), dt)
        else:
            q, qd = model.euler_step(q, qd, (0.0, 0.0, 0.0), dt)
        e = model.total_energy(q, qd)
        worst = max(worst, abs(e - e0))
        k = model.kinetic_energy(q, qd)
        k_min = min(k_min, k)
        k_max = max(k_max, k)
        speed_max = max(speed_max, v_inf_norm(qd))
    return {"energy0": e0, "drift": worst, "k_min": k_min, "k_max": k_max,
            "speed_max": speed_max, "final_q": q, "final_qd": qd}


def controller_table(traces: Dict[str, Tuple[SimTrace, SimMetrics]]) -> None:
    """Print the standard three-controller comparison table for one task."""
    print("    controller  RMSE(all)  RMSE(t>=1s)    max|e|   steady|e|      peak |tau| (N m)      sat ticks")
    for label in ("PD", "PD+G", "CTC"):
        _, m = traces[label]
        print(f"    {label:<6s}    {m.rmse:9.5f}  {m.rmse_late:11.6f}  {m.max_err:8.5f}  {m.steady_err:10.3e}  "
              f"({m.tau_peak[0]:6.2f},{m.tau_peak[1]:6.2f},{m.tau_peak[2]:6.2f})  {m.saturated_ticks:6d}")


# --------------------------------------------------------------------------- #
# Main verification report
# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 78)
    print("Planar 3-DOF humanoid leg dynamics and joint-torque control")
    print("Euler-Lagrange model, PD / PD+G / computed-torque control, model mismatch")
    print("=" * 78)

    params = nominal_leg_params()
    plant = LegModel(params)
    nominal = LegModel(params)
    gains = default_gains()
    tau_max: Vec3 = (100.0, 100.0, 25.0)
    tasks = make_tasks()
    rng = random.Random(20261220)

    # ------------------------------------------------------------------ #
    _header("[1] Planar 3-DOF leg model and verification poses")
    L = params.length
    mass = params.mass
    com = params.com
    inertia = params.inertia
    print(f"    links              : thigh L1 = {L[0]:.3f} m, m1 = {mass[0]:.2f} kg, c1 = {com[0]:.3f} m, "
          f"I1 = {inertia[0]:.3e} kg m^2")
    print(f"                         shank L2 = {L[1]:.3f} m, m2 = {mass[1]:.2f} kg, c2 = {com[1]:.3f} m, "
          f"I2 = {inertia[1]:.3e} kg m^2")
    print(f"                         foot  L3 = {L[2]:.3f} m, m3 = {mass[2]:.2f} kg, c3 = {com[2]:.3f} m, "
          f"I3 = {inertia[2]:.3e} kg m^2")
    print(f"    total mass         : {sum(mass):.2f} kg; hip-to-toe length {sum(L):.3f} m; "
          f"gravity {params.gravity:.5f} m/s^2")
    print(f"    coordinates        : q = (hip, knee, ankle) relative angles [rad]; "
          f"theta = A q absolute")
    print(f"    standing pose      : q = {v_str(Q_STAND, 8, 4)} rad   theta = "
          f"{v_str(abs_from_rel(Q_STAND), 8, 4)} rad")
    print(f"    step-target pose   : q = {v_str(Q_LIFT, 8, 4)} rad   theta = "
          f"{v_str(abs_from_rel(Q_LIFT), 8, 4)} rad")
    fk_s = plant.forward_kinematics(Q_STAND)
    fk_l = plant.forward_kinematics(Q_LIFT)
    print(f"    FK standing        : knee {_pt(fk_s['knee'])} m  ankle {_pt(fk_s['ankle'])} m  "
          f"toe {_pt(fk_s['toe'])} m")
    print(f"    FK step target     : knee {_pt(fk_l['knee'])} m  ankle {_pt(fk_l['ankle'])} m  "
          f"toe {_pt(fk_l['toe'])} m")

    # Link lengths and the flat foot of the standing pose.
    def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    d1 = _dist(fk_s["hip"], fk_s["knee"])
    d2 = _dist(fk_s["knee"], fk_s["ankle"])
    d3 = _dist(fk_s["ankle"], fk_s["toe"])
    assert abs(d1 - L[0]) < 1e-15 and abs(d2 - L[1]) < 1e-15 and abs(d3 - L[2]) < 1e-15
    assert abs(fk_s["toe"][1] - fk_s["ankle"][1]) < 1e-12
    assert abs(fk_s["ankle"][1] - (-(L[0] * math.cos(STAND_ABS[0]) + L[1] * math.cos(STAND_ABS[1])))) < 1e-12
    print(f"    FK checks          : |hip-knee| = {d1:.4f} m, |knee-ankle| = {d2:.4f} m, "
          f"|ankle-toe| = {d3:.4f} m, standing ankle drop {abs(fk_s['ankle'][1]):.4f} m, foot level")

    g_stand = plant.gravity(Q_STAND)
    g_lift = plant.gravity(Q_LIFT)
    print(f"    gravity torque     : g(standing) = {v_str(g_stand, 7, 2)} N m   "
          f"g(step target) = {v_str(g_lift, 7, 2)} N m")
    print(f"    potential energy   : U(standing) = {plant.potential_energy(Q_STAND):.4f} J,  "
          f"U(step target) = {plant.potential_energy(Q_LIFT):.4f} J")

    poses = [Q_STAND, Q_LIFT] + _random_poses(rng, 498)
    worst_static = 0.0
    for q in poses[:20]:
        acc = plant.forward_dynamics(q, (0.0, 0.0, 0.0), plant.gravity(q))
        worst_static = max(worst_static, v_inf_norm(acc))
    assert worst_static < 1e-12, "tau = g(q) must be a static equilibrium"
    free_acc = plant.forward_dynamics(Q_STAND, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    print(f"    static equilibrium : max |qdd| with tau = g(q) over 20 poses = {worst_static:.1e} rad/s^2")
    print(f"    torque off at rest : qdd(standing, tau = 0) = {v_str(free_acc, 7, 2)} rad/s^2 "
          f"(the leg collapses under its own weight)")

    worst_inv = 0.0
    for q, qd in _random_states(rng, 30):
        qdd = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-5, 5))
        tau = plant.inverse_dynamics(q, qd, qdd)
        back = plant.forward_dynamics(q, qd, tau)
        worst_inv = max(worst_inv, v_inf_norm(v_sub(back, qdd)))
    assert worst_inv < 1e-10, "inverse and forward dynamics must be exact inverses"
    print(f"    inverse / forward  : max |qdd_back - qdd| over 30 random states = {worst_inv:.1e} rad/s^2")

    # ------------------------------------------------------------------ #
    _header("[2] Mass matrix M(q): symmetry, positive definiteness, dM/dq")
    m_stand = plant.mass_matrix(Q_STAND)
    eigs_stand = symmetric_eigenvalues(m_stand)
    print("    M(standing)        :")
    print(_m_rows(m_stand))
    print(f"                         eigenvalues {eigs_stand[0]:.4e}, {eigs_stand[1]:.4e}, "
          f"{eigs_stand[2]:.4e} kg m^2 (condition {eigs_stand[2] / eigs_stand[0]:.1f})")
    worst_sym = 0.0
    min_eig = float("inf")
    max_eig = 0.0
    conds: List[float] = []
    for q in poses:
        mm = plant.mass_matrix(q)
        worst_sym = max(worst_sym, m_max_abs(m_sub(mm, m_transpose(mm))))
        ev = symmetric_eigenvalues(mm)
        min_eig = min(min_eig, ev[0])
        max_eig = max(max_eig, ev[2])
        conds.append(ev[2] / ev[0])
    conds_sorted = sorted(conds)
    cond_median = conds_sorted[len(conds_sorted) // 2]
    print(f"    poses audited      : {len(poses)} (2 named + {len(poses) - 2} random joint configurations)")
    print(f"    symmetry           : max |M - M^T| = {worst_sym:.1e}")
    print(f"    eigenvalues        : min {min_eig:.4e} kg m^2, max {max_eig:.4e} kg m^2 over all poses")
    print(f"    conditioning       : median {cond_median:.1f}, worst {conds_sorted[-1]:.1f}")
    print(f"    positive definite  : {min_eig > 0.0} (every pose)")
    assert worst_sym < 1e-15, "M(q) must be exactly symmetric"
    assert min_eig > 1e-4, "M(q) must be positive definite across the workspace"
    assert conds_sorted[-1] < 1e5

    # Analytic dM/dq against a central difference.
    h_fd = 1e-6
    worst_dm = 0.0
    for q in [Q_STAND, Q_LIFT] + _random_poses(rng, 8):
        dm_an = plant.dm_dq(q)
        for n in range(3):
            dq = [0.0, 0.0, 0.0]
            dq[n] = h_fd
            mp = plant.mass_matrix((q[0] + dq[0], q[1] + dq[1], q[2] + dq[2]))
            mm = plant.mass_matrix((q[0] - dq[0], q[1] - dq[1], q[2] - dq[2]))
            fd = m_scale(m_sub(mp, mm), 1.0 / (2.0 * h_fd))
            worst_dm = max(worst_dm, m_max_abs(m_sub(dm_an[n], fd)))
    print(f"    dM/dq              : analytic vs central difference (h = 1e-6), max error {worst_dm:.1e}")
    assert worst_dm < 1e-6, "analytic dM/dq must match the central difference"
    worst_cong = 0.0
    for q in [Q_STAND, Q_LIFT] + _random_poses(rng, 8):
        via_abs = m_mul(m_mul(m_transpose(A_MAT), plant.mass_matrix_abs(abs_from_rel(q))), A_MAT)
        worst_cong = max(worst_cong, m_max_abs(m_sub(via_abs, plant.mass_matrix(q))))
    print(f"    M = A^T Mtilde A   : max |A^T Mtilde(theta) A - M(q)| = {worst_cong:.1e}")
    assert worst_cong < 1e-14

    # ------------------------------------------------------------------ #
    _header("[3] Christoffel Coriolis matrix: skew-symmetry and gravity")
    states = _random_states(rng, 200)
    worst_skew = 0.0
    worst_quad = 0.0
    worst_cor = 0.0
    worst_cor_cf = 0.0
    for q, qd in states:
        dm = plant.dm_dq(q)
        mdot = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                mdot[i][j] = dm[0][i][j] * qd[0] + dm[1][i][j] * qd[1] + dm[2][i][j] * qd[2]
        mdot_t = tuple(tuple(row) for row in mdot)  # type: ignore[arg-type]
        c_mat = plant.christoffel_matrix(q, qd)
        s_mat = m_sub(mdot_t, m_scale(c_mat, 2.0))
        worst_skew = max(worst_skew, m_max_abs(m_add(s_mat, m_transpose(s_mat))))
        worst_quad = max(worst_quad, abs(v_dot(qd, m_vec(s_mat, qd))))
        cor = m_vec(c_mat, qd)
        worst_cor = max(worst_cor, v_inf_norm(v_sub(cor, plant.coriolis_vector(q, qd))))
        theta = plant.absolute(q)
        thetad = plant.absolute(qd)
        cor_cf = plant.coriolis_vector_abs(theta, thetad)
        worst_cor_cf = max(worst_cor_cf, v_inf_norm(v_sub(cor, cor_cf)))
    print(f"    states audited     : {len(states)} random (q, qd) pairs, C built from Christoffel symbols")
    print(f"    skew-symmetry      : max |(Mdot - 2C) + (Mdot - 2C)^T| = {worst_skew:.1e}  (tolerance 1e-12)")
    print(f"    quadratic form     : max |qd^T (Mdot - 2C) qd| = {worst_quad:.1e}")
    print(f"    Coriolis product   : max |C(q,qd) qd - closed form A^T c_abs| = {worst_cor_cf:.1e}")
    print(f"    contracted C qd    : max |C(q,qd) qd - direct contraction| = {worst_cor:.1e}")
    assert worst_skew < 1e-12, "Mdot - 2C must be skew-symmetric"
    assert worst_quad < 1e-12
    assert worst_cor_cf < 1e-12, "Christoffel C qd and the absolute-angle closed form must agree"
    assert worst_cor < 1e-12

    # gravity g(q) = dU/dq via central differences.
    worst_g = 0.0
    for q in [Q_STAND, Q_LIFT] + _random_poses(rng, 8):
        g_an = plant.gravity(q)
        fd = [0.0, 0.0, 0.0]
        for n in range(3):
            dq = [0.0, 0.0, 0.0]
            dq[n] = h_fd
            up = plant.potential_energy((q[0] + dq[0], q[1] + dq[1], q[2] + dq[2]))
            dn = plant.potential_energy((q[0] - dq[0], q[1] - dq[1], q[2] - dq[2]))
            fd[n] = (up - dn) / (2.0 * h_fd)
        worst_g = max(worst_g, v_inf_norm(v_sub(g_an, tuple(fd))))  # type: ignore[arg-type]
    print(f"    gravity vs dU/dq   : max error (central difference, h = 1e-6) = {worst_g:.1e} N m")
    assert worst_g < 1e-6, "g(q) must equal dU/dq"

    # A sample state for the report.
    q_s = (0.4, -0.8, 1.9)
    qd_s = (1.1, -2.0, 0.7)
    print(f"    sample state       : q = {v_str(q_s, 6, 2)}, qd = {v_str(qd_s, 6, 2)} rad/s")
    print(f"                         C(q,qd) qd = {v_str(plant.coriolis_vector(q_s, qd_s), 7, 3)} N m, "
          f"g(q) = {v_str(plant.gravity(q_s), 7, 2)} N m")

    # ------------------------------------------------------------------ #
    _header("[4] Torque-free free fall: energy conservation (RK4)")
    q_ff: Vec3 = (0.55, -1.0, 1.5)
    qd_ff: Vec3 = (0.0, 0.0, 0.0)
    ff = free_fall_run(plant, q_ff, qd_ff, dt=1e-4, duration=3.0)
    print(f"    initial state      : q = {v_str(q_ff, 6, 2)} rad, qd = 0, tau = 0, no friction/damping")
    print(f"    integration        : RK4, dt = 1.0e-04 s, duration 3.0 s (30,000 steps)")
    print(f"    initial energy     : E0 = K + U = {ff['energy0']:+.6f} J "
          f"(K = 0, U = {plant.potential_energy(q_ff):+.6f} J)")
    print(f"    energy drift       : max |E(t) - E0| = {ff['drift']:.2e} J "
          f"(relative {ff['drift'] / abs(ff['energy0']):.2e})")
    print(f"    motion             : kinetic energy 0 -> {ff['k_max']:.2f} J, "
          f"peak |qd| = {ff['speed_max']:.1f} rad/s (the leg is really moving)")
    assert ff["drift"] < 1e-9, "RK4 must conserve K + U in free fall"
    assert ff["k_max"] > 1.0, "the free-fall scenario must actually move"

    print("    RK4 convergence    : energy drift over 2.0 s at four step sizes")
    prev = None
    ratios: List[float] = []
    for h in (2e-3, 1e-3, 5e-4, 2.5e-4):
        r = free_fall_run(plant, q_ff, qd_ff, dt=h, duration=2.0)
        if prev is not None:
            ratios.append(prev / r["drift"])
            tag = f"x{prev / r['drift']:5.2f}"
        else:
            tag = "   -  "
        print(f"                         dt = {h:.4g} s -> max |dE| = {r['drift']:.3e} J  ({tag})")
        prev = r["drift"]
    for ratio in ratios:
        assert 12.0 < ratio < 20.0, "RK4 energy drift must fall as O(dt^4)"
    euler = free_fall_run(plant, q_ff, qd_ff, dt=1e-3, duration=2.0, stepper="euler")
    rk4_2s = free_fall_run(plant, q_ff, qd_ff, dt=1e-3, duration=2.0)
    print(f"    explicit Euler     : dt = 1e-3 s, 2.0 s -> max |dE| = {euler['drift']:.3e} J "
          f"(RK4: {rk4_2s['drift']:.3e} J, {euler['drift'] / rk4_2s['drift']:.1e}x worse)")
    assert euler["drift"] > 100.0 * rk4_2s["drift"], "RK4 should beat forward Euler by orders of magnitude"

    # ------------------------------------------------------------------ #
    _header("[5] Controllers, gains, torque limit and tasks")
    print(f"    shared gains       : Kp = {v_str(gains.kp, 5, 0)} N m/rad, Kd = {v_str(gains.kd, 5, 0)} N m s/rad")
    print(f"                         -> nominal CTC poles: s^2 + 20 s + 100 = (s + 10)^2 "
          f"(critically damped, w = 10 rad/s)")
    print(f"    torque limit       : tau_max = ({tau_max[0]:.0f}, {tau_max[1]:.0f}, {tau_max[2]:.0f}) N m "
          f"(hip, knee, ankle)")
    print(f"    control period     : dt = 1.0e-03 s, zero-order hold, one RK4 plant step per tick")
    print(f"    PD                 : tau = Kp e + Kd e_dot")
    print(f"    PD+G               : tau = Kp e + Kd e_dot + g(q)")
    print(f"    CTC                : tau = M(q) (qdd_d + Kd e_dot + Kp e) + C(q,qd) qd + g(q)")
    print(f"    CTC-I (robust)     : CTC + Ki * integral(e dt), Ki = 1000; triple pole (s + 10)^3")
    print(f"                         Kp = 300, Kd = 30  (integral clamped to +/-1 rad s)")
    for key in ("squat", "swing", "step", "hold"):
        t = tasks[key]
        print(f"    task {key:<5s}         : {t.title}; duration {t.duration:.1f} s, "
              f"initial error {v_str(t.initial_offset, 6, 3)} rad")

    ctrl = {
        "PD": PDController(gains),
        "PD+G": PDGravityController(gains, nominal),
        "CTC": ComputedTorqueController(gains, nominal),
    }
    w_triple = 10.0
    gains_i = Gains(kp=(3.0 * w_triple * w_triple,) * 3, kd=(3.0 * w_triple,) * 3)  # type: ignore[arg-type]
    ctrl_i = ComputedTorqueIntegralController(
        gains_i, nominal, ki=(w_triple ** 3,) * 3, xi_limit=1.0, dt=1e-3)

    results: Dict[str, Dict[str, Tuple[SimTrace, SimMetrics]]] = {}
    for key in ("hold", "step", "squat", "swing"):
        results[key] = {}
        for label, c in ctrl.items():
            tr = simulate(tasks[key], c, plant, tau_max, dt=1e-3)
            results[key][label] = (tr, compute_metrics(tr, tau_max))

    # ------------------------------------------------------------------ #
    _header("[6] Task: constant setpoint (step target) - steady-state error")
    print(f"    target             : Q_LIFT = {v_str(Q_LIFT, 7, 4)} rad; "
          f"start from a {v_norm(tasks['hold'].initial_offset):.3f} rad offset, hold 3.0 s")
    controller_table(results["hold"])
    tr_h, m_h = results["hold"]["CTC"]
    # PD equilibrium: Kp e = g(q_d - e), solved by fixed-point iteration.
    e_fp = (0.0, 0.0, 0.0)
    for _ in range(500):
        q_ss = v_sub(Q_LIFT, e_fp)
        ge = nominal.gravity(q_ss)
        e_new = tuple(ge[i] / gains.kp[i] for i in range(3))
        e_fp = tuple(0.7 * e_fp[i] + 0.3 * e_new[i] for i in range(3))  # type: ignore[assignment]
    pred_norm = v_norm(e_fp)
    first_order = tuple(g_lift[i] / gains.kp[i] for i in range(3))
    tr_pd, m_pd = results["hold"]["PD"]
    e_pd_vec = v_sub(Q_LIFT, tr_pd.q[-1])
    print(f"    PD sag (measured)  : e = {v_str(e_pd_vec, 7, 4)} rad, |e| = {v_norm(e_pd_vec):.5f} rad "
          f"({math.degrees(v_norm(e_pd_vec)):.2f} deg)")
    print(f"    PD equilibrium     : fixed point Kp e = g(q_d - e): e = {v_str(e_fp, 7, 4)} rad, "
          f"|e| = {pred_norm:.5f} rad")
    print(f"    first-order estimate: Kp^-1 g(q_d) = {v_str(first_order, 7, 4)} rad, "
          f"|e| = {v_norm(first_order):.5f} rad (ignores that the sag moves the leg)")
    print(f"    -> measured PD sag matches the fixed point to {abs(v_norm(e_pd_vec) - pred_norm):.1e} rad; "
          f"PD+G and CTC hold with zero steady-state error")

    # Settling time: last time the error is above 1 % of the initial error.
    def _settle_time(trace: SimTrace, threshold: float) -> Optional[float]:
        for k in range(len(trace.err) - 1, -1, -1):
            if v_norm(trace.err[k]) > threshold:
                return (k + 1) * trace.dt
        return 0.0

    thr = 0.01 * v_norm(tasks["hold"].initial_offset)
    st_pdg = _settle_time(results["hold"]["PD+G"][0], thr)
    st_ctc = _settle_time(results["hold"]["CTC"][0], thr)
    print(f"    settle to 1 % of the initial error ({thr:.5f} rad): "
          f"PD+G {st_pdg:.3f} s, CTC {st_ctc:.3f} s (PD never settles: it holds the sag)")
    assert m_pd.steady_err > 0.1, "PD must show a gravity sag"
    assert abs(v_norm(e_pd_vec) - pred_norm) < 2e-4, "PD sag must match the equilibrium fixed point"
    assert results["hold"]["PD+G"][1].steady_err < 1e-6, "PD+G must hold with zero steady-state error"
    assert m_h.steady_err < 1e-6, "CTC must hold with zero steady-state error"
    assert results["hold"]["CTC"][1].rmse_late < results["hold"]["PD+G"][1].rmse_late
    assert st_ctc < st_pdg
    for label in ("PD", "PD+G", "CTC"):
        assert results["hold"][label][1].saturated_ticks == 0
        assert results["hold"][label][1].limit_utilisation < 1.0

    # ------------------------------------------------------------------ #
    _header("[7] Task: sinusoidal squat (2 x 2.0 s, 3 joints, foot level)")
    controller_table(results["squat"])
    sq = results["squat"]
    print(f"    -> CTC tracks the moving reference: late RMSE {sq['CTC'][1].rmse_late:.6f} rad "
          f"vs PD+G {sq['PD+G'][1].rmse_late:.6f} rad, PD {sq['PD'][1].rmse_late:.6f} rad")
    assert sq["CTC"][1].rmse_late < 0.002
    assert sq["CTC"][1].rmse_late < sq["PD+G"][1].rmse_late < sq["PD"][1].rmse_late
    assert sq["PD"][1].rmse_late > 0.03, "PD must sag while tracking"
    for label in ("PD", "PD+G", "CTC"):
        assert sq[label][1].saturated_ticks == 0 and sq[label][1].finite

    # ------------------------------------------------------------------ #
    _header("[8] Task: sinusoidal swing (2 x 1.5 s, hip / knee / ankle)")
    controller_table(results["swing"])
    sw = results["swing"]
    print(f"    -> CTC late RMSE {sw['CTC'][1].rmse_late:.6f} rad; PD+G lags dynamically "
          f"({sw['PD+G'][1].rmse_late:.4f} rad) because it has no inertial feed-forward")
    print(f"    note: on this fast swing the uncompensated gravity torque of plain PD happens to")
    print(f"          oppose the inertial torque (w^2 M = 43 vs dg/dq = 32 N m/rad at the hip), so")
    print(f"          PD's {sw['PD'][1].rmse_late:.4f} rad RMSE is an accidental cancellation; PD+G removes the gravity")
    print(f"          bias and exposes the full inertial lag ({sw['PD+G'][1].rmse_late:.4f} rad), which CTC cancels")
    assert sw["CTC"][1].rmse_late < 0.002
    assert sw["CTC"][1].rmse_late < sw["PD"][1].rmse_late
    assert sw["CTC"][1].rmse_late < sw["PD+G"][1].rmse_late
    assert sw["PD+G"][1].rmse_late > 0.05, "PD+G must show dynamic lag on the fast swing"
    for label in ("PD", "PD+G", "CTC"):
        assert sw[label][1].saturated_ticks == 0 and sw[label][1].finite

    # ------------------------------------------------------------------ #
    _header("[9] Task: minimum-jerk step to target (1.2 s) + hold (1.3 s)")
    controller_table(results["step"])
    st = results["step"]
    print(f"    -> hold window (last 0.5 s): PD sag {st['PD'][1].steady_err:.5f} rad, "
          f"PD+G {st['PD+G'][1].steady_err:.2e} rad, CTC {st['CTC'][1].steady_err:.2e} rad")
    assert st["CTC"][1].rmse < 0.002, "CTC must follow the minimum-jerk move closely"
    assert st["CTC"][1].rmse_late < st["PD+G"][1].rmse_late
    assert st["PD"][1].steady_err > 0.1
    assert st["PD+G"][1].steady_err < 0.01
    assert st["CTC"][1].steady_err < 1e-5
    for label in ("PD", "PD+G", "CTC"):
        assert st[label][1].saturated_ticks == 0 and st[label][1].finite

    # ------------------------------------------------------------------ #
    _header("[10] CTC closed-loop error: exponential (critically damped) convergence")
    w_n = 10.0
    task_conv = Task(key="conv", title="CTC convergence", duration=1.2,
                     reference=hold_reference,
                     initial_offset=(-0.12, 0.18, -0.12),
                     initial_velocity_offset=(-0.50, 0.70, -0.40))
    tr_c = simulate(task_conv, ComputedTorqueController(gains, nominal), plant, tau_max, dt=1e-3)
    e0 = (0.12, -0.18, 0.12)
    v0 = (0.50, -0.70, 0.40)
    print(f"    initial error      : e(0) = {v_str(e0, 6, 2)} rad, e_dot(0) = {v_str(v0, 6, 2)} rad/s")
    print(f"    closed loop        : e(t) = [e0 + (e_dot0 + w e0) t] exp(-w t), w = 10 rad/s (exact for a matched model)")
    worst_conv = 0.0
    print("      t [s]    |e| measured    |e| analytic    deviation [rad]")
    for k in range(0, len(tr_c.err), 100):
        t_k = k * tr_c.dt
        e_k = tr_c.err[k]
        an = tuple((e0[i] + (v0[i] + w_n * e0[i]) * t_k) * math.exp(-w_n * t_k) for i in range(3))
        dev = v_inf_norm(v_sub(e_k, an))
        worst_conv = max(worst_conv, dev)
        print(f"    {t_k:6.1f}     {v_norm(e_k):10.6f}     {v_norm(an):10.6f}     {dev:10.2e}")
    # Also audit every tick.
    for k in range(len(tr_c.err)):
        t_k = k * tr_c.dt
        an = tuple((e0[i] + (v0[i] + w_n * e0[i]) * t_k) * math.exp(-w_n * t_k) for i in range(3))
        worst_conv = max(worst_conv, v_inf_norm(v_sub(tr_c.err[k], an)))
    norm0 = v_norm(e0)
    t_1pct = next((k * tr_c.dt for k in range(len(tr_c.err)) if v_norm(tr_c.err[k]) <= 0.01 * norm0), None)
    t_01pct = next((k * tr_c.dt for k in range(len(tr_c.err)) if v_norm(tr_c.err[k]) <= 0.001 * norm0), None)
    print(f"    analytic agreement : max |e_measured - e_analytic| = {worst_conv:.2e} rad")
    print(f"    decay              : |e| falls below 1 % of |e0| at {t_1pct:.3f} s, "
          f"below 0.1 % at {t_01pct:.3f} s; final |e| = {v_norm(tr_c.err[-1]):.2e} rad")
    assert worst_conv < 1e-3, "CTC must reproduce the analytic critically damped response"
    assert t_1pct is not None and 0.65 <= t_1pct <= 0.72
    assert t_01pct is not None and 0.90 <= t_01pct <= 1.0
    assert v_norm(tr_c.err[-1]) < 1e-4
    assert tr_c.saturated[0] is False

    # ------------------------------------------------------------------ #
    _header("[11] Sim-to-real model mismatch: +/-20 % mass and inertia")
    plants_mm: List[Tuple[str, LegModel, Vec3]] = [
        ("nominal", LegModel(params.scaled((1.0, 1.0, 1.0))), (1.0, 1.0, 1.0)),
        ("+20% mass/inertia", LegModel(params.scaled((1.2, 1.2, 1.2))), (1.2, 1.2, 1.2)),
        ("-20% mass/inertia", LegModel(params.scaled((0.8, 0.8, 0.8))), (0.8, 0.8, 0.8)),
        ("mixed +20/-20/+20", LegModel(params.scaled((1.2, 0.8, 1.2))), (1.2, 0.8, 1.2)),
    ]
    mismatch_rows: Dict[str, Dict[str, Dict[str, SimMetrics]]] = {"CTC": {}, "CTC-I": {}}
    for law in ("CTC", "CTC-I"):
        for name, pl, _ in plants_mm:
            row: Dict[str, SimMetrics] = {}
            for key in ("hold", "step", "swing", "squat"):
                if law == "CTC" and name == "nominal":
                    row[key] = results[key]["CTC"][1]
                else:
                    c_obj = ctrl["CTC"] if law == "CTC" else ctrl_i
                    tr_m = simulate(tasks[key], c_obj, pl, tau_max, dt=1e-3)
                    row[key] = compute_metrics(tr_m, tau_max)
            mismatch_rows[law][name] = row
    print("    law    plant               hold steady   step RMSE   swing RMSE   squat RMSE   max util  sat")
    for law in ("CTC", "CTC-I"):
        for name, _, _ in plants_mm:
            r = mismatch_rows[law][name]
            util = max(r[k].limit_utilisation for k in ("hold", "step", "swing", "squat"))
            sat = sum(r[k].saturated_ticks for k in ("hold", "step", "swing", "squat"))
            print(f"    {law:<6s} {name:<19s} {r['hold'].steady_err:11.3e}  {r['step'].rmse:10.5f}  "
                  f"{r['swing'].rmse:11.5f}  {r['squat'].rmse:11.5f}  {util:8.2f}  {sat:3d}")
    # Prediction for the plain CTC gravity-mismatch offset: e = Kp^-1 M^-1 dg.
    for pl_index in (1, 2, 3):
        name, pl, fac = plants_mm[pl_index]
        dg = v_scale(g_lift, fac[0] - 1.0) if pl_index != 3 else v_sub(pl.gravity(Q_LIFT), g_lift)
        pred_e = v_scale(solve_spd(nominal.mass_matrix(Q_LIFT), dg), 1.0 / gains.kp[0])
        meas = mismatch_rows["CTC"][name]["hold"].steady_err
        print(f"    CTC {name:<19s} predicted |Kp^-1 M^-1 dg| = {v_norm(pred_e):.4f} rad, "
              f"measured steady |e| = {meas:.4f} rad")
        assert abs(v_norm(pred_e) - meas) < 0.02, "mismatch offset must match Kp^-1 M^-1 dg"
    for law in ("CTC", "CTC-I"):
        for name, _, _ in plants_mm:
            r = mismatch_rows[law][name]
            for key in ("hold", "step", "swing", "squat"):
                assert r[key].finite, f"{law} {name} {key} must stay finite"
                assert r[key].saturated_ticks == 0, f"{law} {name} {key} must stay within tau_max"
    # Plain CTC stays stable under mismatch but carries a visible offset ...
    for name in ("+20% mass/inertia", "-20% mass/inertia", "mixed +20/-20/+20"):
        r = mismatch_rows["CTC"][name]
        assert r["hold"].steady_err > 0.08, "plain CTC shows the gravity-mismatch offset"
        assert r["swing"].rmse < 0.25, "plain CTC stays stable under mismatch"
        ri = mismatch_rows["CTC-I"][name]
        # ... which the integral term removes: zero steady offset, robust tracking.
        assert ri["hold"].steady_err < 1e-4
        assert ri["step"].steady_err < 1e-3
        assert ri["step"].rmse < 0.03
        assert ri["swing"].rmse < 0.04
        assert ri["squat"].rmse < 0.03
        assert ri["swing"].rmse < 0.35 * r["swing"].rmse, "integral action must improve mismatch tracking"
    # Nominal CTC-I is as accurate as the plain law.
    assert mismatch_rows["CTC-I"]["nominal"]["step"].rmse < 1e-3
    assert mismatch_rows["CTC-I"]["nominal"]["swing"].rmse < 0.02

    # ------------------------------------------------------------------ #
    _header("[12] Torque saturation: nominal limit and stressed limit")
    peak_hip = max(results[k][lab][1].tau_peak[0] for k in results for lab in ("PD", "PD+G", "CTC"))
    peak_knee = max(results[k][lab][1].tau_peak[1] for k in results for lab in ("PD", "PD+G", "CTC"))
    peak_ankle = max(results[k][lab][1].tau_peak[2] for k in results for lab in ("PD", "PD+G", "CTC"))
    sat_nominal = sum(results[k][lab][1].saturated_ticks for k in results for lab in ("PD", "PD+G", "CTC"))
    print(f"    nominal limit      : tau_max = ({tau_max[0]:.0f}, {tau_max[1]:.0f}, {tau_max[2]:.0f}) N m")
    print(f"    all 12 runs (4 tasks x 3 controllers): {sat_nominal} saturated ticks")
    print(f"    peak |tau|         : hip {peak_hip:.2f} N m ({100 * peak_hip / tau_max[0]:.0f} %), "
          f"knee {peak_knee:.2f} N m ({100 * peak_knee / tau_max[1]:.0f} %), "
          f"ankle {peak_ankle:.2f} N m ({100 * peak_ankle / tau_max[2]:.0f} %)")
    assert sat_nominal == 0, "the designed tasks must fit inside tau_max without saturating"
    # Stressed limit: squeeze the actuators to (5, 5, 1) N m and repeat the swing task.
    tau_stress: Vec3 = (5.0, 5.0, 1.0)
    sw_demand = tuple(max(results["swing"][lab][1].tau_peak[i] for lab in ("PD", "PD+G", "CTC"))
                      for i in range(3))
    print(f"    stressed limit     : tau_max = ({tau_stress[0]:.0f}, {tau_stress[1]:.0f}, {tau_stress[2]:.0f}) N m "
          f"on the swing task (nominal peak demand is {sw_demand[0]:.1f} / {sw_demand[1]:.1f} / {sw_demand[2]:.1f} N m)")
    print("    controller  saturated   RMSE(all)    max|e|   peak |tau| (N m)   max|q| [rad]  finite")
    for label in ("PD", "PD+G", "CTC"):
        tr_s = simulate(tasks["swing"], ctrl[label], plant, tau_stress, dt=1e-3)
        ms = compute_metrics(tr_s, tau_stress)
        max_q = max(max(abs(v) for v in q) for q in tr_s.q)
        print(f"    {label:<6s}     {100 * ms.saturation_fraction:7.1f} %  {ms.rmse:9.5f}  {ms.max_err:8.5f}  "
              f"({ms.tau_peak[0]:5.2f},{ms.tau_peak[1]:5.2f},{ms.tau_peak[2]:5.2f})  {max_q:10.3f}    {ms.finite}")
        assert ms.saturation_fraction > 0.5, "the stressed limit must actually bind"
        assert ms.finite, "saturated closed loop must stay finite"
        assert ms.tau_peak[0] <= tau_stress[0] + 1e-12
        assert ms.tau_peak[1] <= tau_stress[1] + 1e-12
        assert ms.tau_peak[2] <= tau_stress[2] + 1e-12
        assert max_q < 2.5, "saturated closed loop must stay bounded near the reference"
        assert ms.rmse > results["swing"][label][1].rmse, "saturation must degrade tracking"

    # ------------------------------------------------------------------ #
    _header("[13] Summary")
    print("    ALL CHECKS PASSED")
    print(f"    - Euler-Lagrange leg model: max |M - M^T| = {worst_sym:.1e}, M(q) positive")
    print(f"      definite over {len(poses)} poses (min eigenvalue {min_eig:.2e} kg m^2); analytic")
    print(f"      dM/dq matches central differences to {worst_dm:.1e}")
    print(f"    - Christoffel C(q,qd): Mdot - 2C skew-symmetric to {worst_skew:.1e} (< 1e-12);")
    print(f"      C qd agrees with the absolute-angle closed form to {worst_cor_cf:.1e}")
    print(f"    - free fall (tau = 0, RK4, dt = 1e-4, 3 s): |K + U - E0| <= {ff['drift']:.1e} J;")
    print(f"      drift falls 16x per halving of dt (measured {ratios[-1]:.1f}x)")
    print(f"    - PD: steady-state sag {m_pd.steady_err:.4f} rad ({math.degrees(m_pd.steady_err):.1f} deg),")
    print(f"      matching the fixed point Kp e = g(q_d - e) to {abs(v_norm(e_pd_vec) - pred_norm):.1e} rad")
    print(f"    - PD+G: zero steady offset (|e| {results['hold']['PD+G'][1].steady_err:.1e} rad), but")
    print(f"      dynamic lag {sw['PD+G'][1].rmse_late:.4f} rad on the swing vs {sw['CTC'][1].rmse_late:.5f} rad for CTC")
    print(f"    - CTC: reproduces the analytic (1 + w t) e^-wt closed loop to {worst_conv:.1e} rad;")
    print(f"      late RMSE {sq['CTC'][1].rmse_late:.5f} rad (squat), {sw['CTC'][1].rmse_late:.5f} rad (swing);")
    print(f"      RMSE {st['CTC'][1].rmse:.2e} rad over the whole min-jerk step")
    print(f"    - model mismatch +/-20%: plain CTC stays stable but leaves {mismatch_rows['CTC']['+20% mass/inertia']['hold'].steady_err:.3f} rad")
    print(f"      offset; CTC-I drives it to {mismatch_rows['CTC-I']['+20% mass/inertia']['hold'].steady_err:.1e} rad and holds")
    print(f"      swing RMSE at {mismatch_rows['CTC-I']['+20% mass/inertia']['swing'].rmse:.4f} rad (vs {mismatch_rows['CTC']['+20% mass/inertia']['swing'].rmse:.4f} rad)")
    print(f"    - torque: all 12 nominal runs within tau_max (peak {100 * max(peak_hip / tau_max[0], peak_knee / tau_max[1], peak_ankle / tau_max[2]):.0f} % of limit, 0 saturated ticks);")
    print("      with the limit squeezed to (5, 5, 1) N m every controller clamps, stays finite")
    print("      and bounded, and degrades gracefully")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
