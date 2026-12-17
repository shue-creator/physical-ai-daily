#!/usr/bin/env python3
"""Zero Moment Point (ZMP) and Linear Inverted Pendulum Model (LIPM) balance controller.

This module implements a compact, dependency-free toolbox for the most common
balance abstraction used in humanoid robotics:

* ``SupportPolygon``  - the convex region on the ground inside which the ZMP
  (centre of pressure) must be kept for the robot to stay balanced.
* ``LIPM``            - the linear inverted pendulum model that relates the
  centre of mass (CoM) motion to the ZMP.
* ``ZMPBalanceController`` - a CoM feedback law that produces a ZMP command and
  saturates it inside the support polygon.
* ``simulate_standing_balance`` - closed-loop standing balance with a push
  disturbance.
* ``simulate_walking`` - a periodic sagittal gait with capture-point based
  footstep placement and per-step ZMP margin verification.

Conventions
-----------
* Lengths are metres, angles radians, time seconds.
* ``x`` is the forward (sagittal) axis, ``y`` the lateral axis, ``z`` up.
* The ZMP is a 2-D point ``(x, y)`` on the ground plane ``z = 0``.

Run with::

    python3 zmp_balance.py

The ``__main__`` block reproduces every number quoted in the README and raises
``AssertionError`` if any physical or numerical check fails.

References
----------
* Vukobratovic, M. & Borovac, B., "Zero-moment point - thirty five years of
  its life", Int. J. Humanoid Robotics, 2004.
* Kajita, S. et al., "Biped Walking Pattern Generation by using Preview
  Control of Zero-Moment Point", ICRA 2003.
* Kajita, S. et al., "Introduction to Humanoid Robotics", Springer, 2014.
* Pratt, J. et al., "Capture Point: A Step toward Humanoid Push Recovery",
  Humanoids 2006.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Tuple

Point2D = Tuple[float, float]

# Numerical tolerance used when clamping a point onto a polygon boundary.
_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Geometry: convex support polygon
# --------------------------------------------------------------------------- #
@dataclass
class SupportPolygon:
    """A convex polygon on the ground plane that bounds the admissible ZMP.

    For a biped robot the polygon is the convex hull of the feet that are
    currently in contact with the ground (a rectangle during single support,
    a wider hull during double support). The ZMP must stay strictly inside
    this region; the distance from the ZMP to the closest edge is the
    *stability margin*.

    The vertices are normalised to counter-clockwise order on construction so
    that "inside" always means "left of every directed edge".
    """

    vertices: Sequence[Point2D]
    name: str = "support"

    def __post_init__(self) -> None:
        pts = [self._as_point(p) for p in self.vertices]
        if len(pts) < 3:
            raise ValueError("a support polygon needs at least 3 vertices")
        self.vertices = tuple(pts if self._is_ccw(pts) else list(reversed(pts)))

    # -- construction helpers -------------------------------------------------
    @staticmethod
    def _as_point(p: Point2D) -> Point2D:
        x, y = float(p[0]), float(p[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"non-finite vertex: {p!r}")
        return (x, y)

    @staticmethod
    def _is_ccw(pts: Sequence[Point2D]) -> bool:
        area2 = 0.0
        for i, (x0, y0) in enumerate(pts):
            x1, y1 = pts[(i + 1) % len(pts)]
            area2 += x0 * y1 - x1 * y0
        return area2 > 0.0

    @classmethod
    def rectangle(
        cls,
        center: Point2D,
        half_length: float,
        half_width: float,
        name: str = "rectangle",
    ) -> "SupportPolygon":
        """Axis-aligned rectangular support polygon (a flat foot sole)."""
        if half_length <= 0.0 or half_width <= 0.0:
            raise ValueError("half_length and half_width must be positive")
        cx, cy = center
        return cls(
            (
                (cx - half_length, cy - half_width),
                (cx + half_length, cy - half_width),
                (cx + half_length, cy + half_width),
                (cx - half_length, cy + half_width),
            ),
            name=name,
        )

    @classmethod
    def convex_hull(cls, points: Iterable[Point2D], name: str = "hull") -> "SupportPolygon":
        """Andrew monotone chain hull, used for the double-support region."""
        pts = sorted(cls._as_point(p) for p in points)
        if len(pts) < 3:
            raise ValueError("need at least 3 points to build a hull")

        def cross(o: Point2D, a: Point2D, b: Point2D) -> float:
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower: List[Point2D] = []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
                lower.pop()
            lower.append(p)
        upper: List[Point2D] = []
        for p in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
                upper.pop()
            upper.append(p)
        hull = lower[:-1] + upper[:-1]
        if len(hull) < 3:
            raise ValueError("degenerate point set: collinear points do not form a polygon")
        return cls(hull, name=name)

    # -- queries --------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.vertices)

    def area(self) -> float:
        """Shoelace area of the polygon (positive for CCW orientation)."""
        pts = self.vertices
        area2 = 0.0
        for i, (x0, y0) in enumerate(pts):
            x1, y1 = pts[(i + 1) % len(pts)]
            area2 += x0 * y1 - x1 * y0
        return 0.5 * area2

    def centroid(self) -> Point2D:
        """Area centroid of the polygon (used as a fallback ZMP target)."""
        pts = self.vertices
        area2 = cx = cy = 0.0
        for i, (x0, y0) in enumerate(pts):
            x1, y1 = pts[(i + 1) % len(pts)]
            cross = x0 * y1 - x1 * y0
            area2 += cross
            cx += (x0 + x1) * cross
            cy += (y0 + y1) * cross
        if abs(area2) < _EPS:
            # Degenerate polygon: fall back to the vertex average.
            n = len(pts)
            return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)
        return (cx / (3.0 * area2), cy / (3.0 * area2))

    def signed_margin(self, point: Point2D) -> float:
        """Signed distance from ``point`` to the polygon boundary.

        Positive inside, negative outside, zero on the boundary. Because the
        polygon is convex and stored counter-clockwise, the distance to the
        closest edge line is an exact inside/outside test and an exact margin.
        """
        px, py = self._as_point(point)
        best = math.inf
        pts = self.vertices
        for i, (ax, ay) in enumerate(pts):
            bx, by = pts[(i + 1) % len(pts)]
            ex, ey = bx - ax, by - ay
            length = math.hypot(ex, ey)
            if length < _EPS:
                continue
            # Positive on the left side of a CCW edge, i.e. inside.
            d = (ex * (py - ay) - ey * (px - ax)) / length
            best = min(best, d)
        return best

    def contains(self, point: Point2D, tol: float = 0.0) -> bool:
        """True when ``point`` lies inside (or within ``tol`` of) the polygon."""
        return self.signed_margin(point) >= -abs(tol)

    def clamp(self, point: Point2D, margin: float = 0.0) -> Point2D:
        """Project ``point`` inside the polygon while keeping at least ``margin``.

        The projection walks toward the centroid, so the returned ZMP stays
        inside the same convex region and never jumps across an edge. Returns
        the input unchanged when it already satisfies the margin.
        """
        if margin < 0.0:
            raise ValueError("margin must be non-negative")
        if self.signed_margin(point) >= margin:
            return point
        target = self.centroid()
        lo, hi = 0.0, 1.0  # lo: outside the margin, hi: inside the margin
        if self.signed_margin(target) < margin:
            # The requested margin is wider than the polygon can offer.
            return target
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            test = (
                point[0] + mid * (target[0] - point[0]),
                point[1] + mid * (target[1] - point[1]),
            )
            if self.signed_margin(test) >= margin:
                hi = mid
            else:
                lo = mid
        return (
            point[0] + hi * (target[0] - point[0]),
            point[1] + hi * (target[1] - point[1]),
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SupportPolygon({self.name}, {len(self)} vertices, area={self.area():.4f} m^2)"


# --------------------------------------------------------------------------- #
# Dynamics: Linear Inverted Pendulum Model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CoMState:
    """Horizontal centre-of-mass state for one axis (position and velocity)."""

    position: float
    velocity: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.position) and math.isfinite(self.velocity)):
            raise ValueError("CoM state must be finite")

    def shifted(self, dx: float) -> "CoMState":
        return CoMState(self.position + dx, self.velocity)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"CoMState(x={self.position:+.4f} m, v={self.velocity:+.4f} m/s)"


@dataclass(frozen=True)
class LIPM:
    """Linear Inverted Pendulum Model with a constant CoM height.

    The model assumes the CoM travels on the plane ``z = z_com`` at a constant
    height, so the horizontal dynamics reduce to a linear unstable system::

        x_ddot = omega**2 * (x - x_zmp),      omega = sqrt(g / z_com)

    Equivalently, the ZMP that a given CoM motion produces is::

        x_zmp = x - x_ddot / omega**2

    ``omega`` is the natural frequency of the pendulum: the CoM state diverges
    from the ZMP with time constant ``1 / omega`` unless the ZMP is moved.
    """

    com_height: float = 0.80
    gravity: float = 9.81

    def __post_init__(self) -> None:
        if self.com_height <= 0.0:
            raise ValueError("com_height must be positive")
        if self.gravity <= 0.0:
            raise ValueError("gravity must be positive")

    @property
    def omega(self) -> float:
        """Natural frequency ``sqrt(g / z_com)`` in rad/s."""
        return math.sqrt(self.gravity / self.com_height)

    def acceleration(self, position: float, zmp: float) -> float:
        """CoM acceleration that places the ZMP at ``zmp`` for a CoM at ``position``."""
        return self.omega**2 * (position - zmp)

    def zmp(self, position: float, acceleration: float) -> float:
        """ZMP location implied by a CoM at ``position`` with ``acceleration``."""
        return position - acceleration / self.omega**2

    def capture_point(self, state: CoMState) -> float:
        """Divergent component of motion (DCM) / capture point.

        ``xi = x + v / omega`` is the point where the CoM would come to rest if
        the ZMP were held there. If the capture point leaves the support
        polygon the robot must take a step; this is the basis of push recovery.
        """
        return state.position + state.velocity / self.omega

    def propagate(self, state: CoMState, zmp: float, duration: float) -> CoMState:
        """Exact LIPM propagation with the ZMP held constant (``cosh``/``sinh``).

        Using the closed-form solution instead of numerical integration keeps
        the simulation free of discretisation drift, so the reported margins
        are properties of the controller and not of the integrator.
        """
        if duration < 0.0:
            raise ValueError("duration must be non-negative")
        if duration == 0.0:
            return state
        w = self.omega
        wt = w * duration
        ch, sh = math.cosh(wt), math.sinh(wt)
        dx = state.position - zmp
        position = zmp + dx * ch + (state.velocity / w) * sh
        velocity = dx * w * sh + state.velocity * ch
        return CoMState(position, velocity)

    def step_required(self, state: CoMState, polygon: "SupportPolygon") -> bool:
        """True when the capture point has left ``polygon`` and a step is needed.

        Ankle-only balance is impossible once the capture point (the point where
        the CoM would come to rest) can no longer be placed inside the support
        polygon, because the CoM can only be stopped by putting the ZMP there.
        """
        return not polygon.contains((self.capture_point(state), polygon.centroid()[1]), tol=1e-12)


# --------------------------------------------------------------------------- #
# Controller: CoM feedback mapped onto a ZMP command
# --------------------------------------------------------------------------- #
@dataclass
class ZMPBalanceController:
    """Standing balance controller that moves the ZMP (centre of pressure).

    The only physical input of a standing biped is the centre of pressure, so
    the controller acts on the ZMP::

        x_zmp = x_ref + kp * (x - x_ref) + kd * x_dot

    Substituting into the LIPM gives the closed-loop error dynamics::

        e_ddot = omega**2 * (1 - kp) * e - omega**2 * kd * e_dot

    which is stable when ``kp > 1`` and ``kd > 0`` (equivalent to a second-order
    system with ``omega_n = omega * sqrt(kp - 1)`` and ``zeta = kd * omega / (2 *
    sqrt(kp - 1))``). The command is saturated by the support polygon, so the
    realised margin never goes negative even for large disturbances.
    """

    model: LIPM
    kp: float = 1.5
    kd: float = 0.36
    polygon: SupportPolygon = field(
        default_factory=lambda: SupportPolygon.rectangle((0.0, 0.0), 0.12, 0.05)
    )
    saturation_margin: float = 0.01
    x_reference: float = 0.0
    y_zmp: float = 0.0

    def __post_init__(self) -> None:
        if self.kp <= 1.0:
            raise ValueError("kp must be > 1 for the closed-loop LIPM to be stable")
        if self.kd <= 0.0:
            raise ValueError("kd must be > 0 for damping")

    @property
    def natural_frequency(self) -> float:
        """Closed-loop undamped natural frequency in rad/s."""
        return self.model.omega * math.sqrt(self.kp - 1.0)

    @property
    def damping_ratio(self) -> float:
        """Closed-loop damping ratio (-)."""
        return self.kd * self.model.omega / (2.0 * math.sqrt(self.kp - 1.0))

    def raw_zmp_command(self, state: CoMState) -> float:
        """Unconstrained ZMP command from the CoM feedback law (metres)."""
        error = state.position - self.x_reference
        return self.x_reference + self.kp * error + self.kd * state.velocity

    def zmp_command(self, state: CoMState) -> float:
        """ZMP command saturated inside the support polygon."""
        raw = self.raw_zmp_command(state)
        clamped = self.polygon.clamp((raw, self.y_zmp), self.saturation_margin)
        return clamped[0]

    def is_saturated(self, state: CoMState) -> bool:
        """True when the current command is limited by the foot geometry."""
        return abs(self.zmp_command(state) - self.raw_zmp_command(state)) > 1e-9

    def settle_time(
        self, state: CoMState, zmp: float, tolerance: float = 1e-3, horizon: float = 20.0
    ) -> float:
        """Time for the closed loop to bring ``|x - x_ref|`` under ``tolerance``.

        Returns ``inf`` if the state does not settle inside ``horizon``.
        """
        dt = 1.0e-3
        t = 0.0
        current = state
        while t < horizon:
            if abs(current.position - self.x_reference) < tolerance and abs(
                current.velocity
            ) < tolerance:
                return t
            current = self.model.propagate(current, self.zmp_command(current), dt)
            t += dt
        return math.inf


# --------------------------------------------------------------------------- #
# Standing balance simulation
# --------------------------------------------------------------------------- #
@dataclass
class BalanceReport:
    """Outcome of one standing-balance simulation."""

    label: str
    push_speed: float
    peak_deviation: float
    settle_time: float
    peak_zmp: float
    min_zmp_margin: float
    saturated_ms: float
    recovered: bool
    diverged: bool

    @property
    def verdict(self) -> str:
        if self.recovered:
            return "recovered (ankle)"
        if self.diverged:
            return "diverged (step required)"
        return "not settled"


def simulate_standing_balance(
    controller: ZMPBalanceController,
    push_speed: float,
    duration: float = 8.0,
    dt: float = 1.0e-3,
    label: str = "push",
) -> BalanceReport:
    """Simulate standing balance after a horizontal push on the CoM.

    The push is applied as an instantaneous CoM velocity of ``push_speed``.
    Every sample checks the realised ZMP margin, and the run counts how long
    the ZMP command stayed saturated against the foot edge.
    """
    model = controller.model
    state = CoMState(controller.x_reference, push_speed)
    peak_dev = abs(state.position - controller.x_reference)
    peak_zmp = 0.0
    min_margin = math.inf
    saturated_time = 0.0

    steps = int(round(duration / dt))
    diverged = False
    for _ in range(steps):
        zmp = controller.zmp_command(state)
        margin = controller.polygon.signed_margin((zmp, controller.y_zmp))
        if margin < min_margin:
            min_margin = margin
        if margin < 0.0:
            raise AssertionError("ZMP left the support polygon: the controller is unstable")
        peak_zmp = max(peak_zmp, abs(zmp))
        if controller.is_saturated(state):
            saturated_time += dt
        state = model.propagate(state, zmp, dt)
        peak_dev = max(peak_dev, abs(state.position - controller.x_reference))
        if abs(state.position - controller.x_reference) > 1.0:
            # The CoM left the foot by more than a metre: this is a fall.
            diverged = True
            break

    settled = controller.settle_time(CoMState(controller.x_reference, push_speed), 0.0)
    final_err = abs(state.position - controller.x_reference)
    recovered = (not diverged) and final_err < 1.0e-3 and abs(state.velocity) < 1.0e-3

    return BalanceReport(
        label=label,
        push_speed=push_speed,
        peak_deviation=peak_dev,
        settle_time=settled,
        peak_zmp=peak_zmp,
        min_zmp_margin=min_margin,
        saturated_ms=1000.0 * saturated_time,
        recovered=recovered,
        diverged=diverged,
    )


# --------------------------------------------------------------------------- #
# Walking: periodic sagittal gait with capture-point footstep placement
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GaitParameters:
    """Planar walking parameters for a straight sagittal gait."""

    step_time: float = 0.40
    stride: float = 0.20
    foot_half_length: float = 0.12
    foot_half_width: float = 0.05
    foot_separation: float = 0.20  # lateral distance between the two foot centres

    def __post_init__(self) -> None:
        if self.step_time <= 0.0:
            raise ValueError("step_time must be positive")
        if self.stride <= 0.0:
            raise ValueError("stride must be positive")
        if self.foot_half_length <= 0.0 or self.foot_half_width <= 0.0:
            raise ValueError("foot dimensions must be positive")


@dataclass
class StepRecord:
    """One single-support phase of the walking simulation."""

    index: int
    stance_side: str
    stance_center: float
    com_start: CoMState
    com_end: CoMState
    capture_point_end: float
    zmp: float
    support_polygon: SupportPolygon
    zmp_margin: float
    capture_margin: float
    foot_step: float


def dcm_footstep(model: LIPM, xi_end: float, xi_offset: float, duration: float) -> float:
    """Footstep centre that leaves the DCM at ``foot + xi_offset`` after a phase.

    During a phase with the ZMP held at the foot centre ``p`` the DCM obeys
    ``xi_dot = omega * (xi - p)``, so ``xi(T) = p + (xi(0) - p) * exp(omega*T)``.
    Requiring the terminal DCM to sit a fixed offset ahead of the new foot,
    ``xi(T) = p + xi_offset``, gives the exact (deadbeat) footstep::

        p = xi(T) - xi_offset * exp(-omega*T)

    For the periodic gait ``xi_offset = stride / (1 - exp(-omega*T))``, so the
    rule reduces to ``p = previous_foot + stride``. With a feedback gain ``k``
    blending between the nominal stride position and this solution, the DCM
    error shrinks by the factor ``exp(omega*T) * (1 - k)`` per step: the gait is
    stabilised only for ``k > 1 - exp(-omega*T)``, and ``k = 1`` removes a
    single perturbation's error in one step.
    """
    return xi_end - xi_offset * math.exp(-model.omega * duration)


def periodic_gait_start(
    model: LIPM, gait: GaitParameters
) -> CoMState:
    """CoM state at the start of a phase of the symmetric periodic gait.

    For a steady gait the CoM must return to the same relative state after one
    step, ``x(T) = x(0) + stride`` and ``v(T) = v(0)``. Solving the LIPM
    closed form for those boundary conditions gives::

        x(0) = -A * tanh(omega*T/2)
        v(0) =  omega * A,   A = stride / (2 * tanh(omega*T/2))

    with the stance foot centre at the ZMP (``x_zmp = 0`` in the phase frame).
    """
    w = model.omega
    wT = w * gait.step_time
    tanh_half = math.tanh(0.5 * wT)
    amplitude = gait.stride / (2.0 * tanh_half)
    return CoMState(-amplitude * tanh_half, w * amplitude)


def simulate_walking(
    model: LIPM,
    gait: GaitParameters,
    num_steps: int = 6,
    feedback_gain: float = 1.0,
    perturbation: float = 0.0,
    stance_side: str = "left",
) -> List[StepRecord]:
    """Walk ``num_steps`` steps, verifying the ZMP margin in every phase.

    Each phase holds the ZMP at the centre of the stance foot and propagates
    the CoM analytically. The next footstep blends the nominal stride position
    with the exact DCM terminal-reference solution (see ``dcm_footstep``)::

        foot_next = foot_nominal + k * (foot_dcm - foot_nominal)

    so a CoM perturbation is absorbed by adjusting the step length instead of
    being allowed to grow. ``k = 0`` disables the correction and is used as the
    "why feedback is needed" baseline.
    """
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    if not 0.0 <= feedback_gain <= 1.0:
        raise ValueError("feedback_gain must lie in [0, 1]")

    reference = periodic_gait_start(model, gait)
    # Nominal DCM at the end of a phase, expressed as an offset from the stance foot.
    x_ref_end, v_ref_end = _propagate_phase(model, reference, 0.0, gait.step_time)
    xi_offset = x_ref_end + v_ref_end / model.omega

    foot_x = 0.0
    state = CoMState(reference.position + perturbation, reference.velocity)
    records: List[StepRecord] = []

    for k in range(num_steps):
        side = stance_side if k % 2 == 0 else ("right" if stance_side == "left" else "left")
        y = -0.5 * gait.foot_separation if side == "left" else 0.5 * gait.foot_separation
        polygon = SupportPolygon.rectangle(
            (foot_x, y), gait.foot_half_length, gait.foot_half_width, name=f"{side}_foot_{k}"
        )

        start_state = state
        end_state = model.propagate(state, foot_x, gait.step_time)
        xi_end = model.capture_point(end_state)

        zmp = (foot_x, y)
        margin = polygon.signed_margin(zmp)
        if margin <= 0.0:
            raise AssertionError(f"phase {k}: ZMP outside the stance foot (margin {margin:.4f} m)")

        # Place the next footstep: nominal stride blended with the DCM solution.
        nominal_next = foot_x + gait.stride
        next_side = "right" if side == "left" else "left"
        y_next = -0.5 * gait.foot_separation if next_side == "left" else 0.5 * gait.foot_separation
        dcm_next = dcm_footstep(model, xi_end, xi_offset, gait.step_time)
        if feedback_gain == 0.0:
            next_foot = nominal_next
        else:
            next_foot = nominal_next + feedback_gain * (dcm_next - nominal_next)

        # The capture point must still be catchable by the foot that lands next.
        next_polygon = SupportPolygon.rectangle(
            (next_foot, y_next),
            gait.foot_half_length,
            gait.foot_half_width,
            name=f"{next_side}_foot_{k + 1}",
        )
        capture_margin = next_polygon.signed_margin((xi_end, y_next))

        records.append(
            StepRecord(
                index=k,
                stance_side=side,
                stance_center=foot_x,
                com_start=start_state,
                com_end=end_state,
                capture_point_end=xi_end,
                zmp=foot_x,
                support_polygon=polygon,
                zmp_margin=margin,
                capture_margin=capture_margin,
                foot_step=next_foot - nominal_next,
            )
        )

        foot_x = next_foot
        state = CoMState(end_state.position, end_state.velocity)

    return records


def dcm_errors(records: Sequence[StepRecord], xi_offset: float) -> List[float]:
    """DCM error at the end of each phase, measured against its own stance foot.

    A steady gait keeps ``xi(T) - foot = xi_offset`` every step, so this error
    is the quantity the footstep feedback is supposed to drive to zero.
    """
    return [r.capture_point_end - (r.stance_center + xi_offset) for r in records]


def _propagate_phase(model: LIPM, state: CoMState, zmp: float, duration: float) -> Tuple[float, float]:
    """Propagate one phase and return the end ``(position, velocity)``."""
    end = model.propagate(state, zmp, duration)
    return end.position, end.velocity


# --------------------------------------------------------------------------- #
# Verification helpers
# --------------------------------------------------------------------------- #
def rk4_reference(model: LIPM, state: CoMState, zmp: float, duration: float, h: float = 1e-5) -> CoMState:
    """Integrate the LIPM with classical RK4 as an independent reference."""

    def derivative(x: float, v: float) -> Tuple[float, float]:
        return (v, model.omega**2 * (x - zmp))

    x, v = state.position, state.velocity
    steps = int(round(duration / h))
    for _ in range(steps):
        k1x, k1v = derivative(x, v)
        k2x, k2v = derivative(x + 0.5 * h * k1x, v + 0.5 * h * k1v)
        k3x, k3v = derivative(x + 0.5 * h * k2x, v + 0.5 * h * k2v)
        k4x, k4v = derivative(x + h * k3x, v + h * k3v)
        x += h * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0
        v += h * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0
    return CoMState(x, v)


def main() -> int:
    """Run every verification and print a reproducible report."""
    print("=" * 74)
    print("ZMP / LIPM bipedal balance controller - verification report")
    print("=" * 74)

    # ------------------------------------------------------------------ #
    print("\n[1] Model parameters")
    model = LIPM(com_height=0.80, gravity=9.81)
    print(f"    CoM height          : {model.com_height:.2f} m")
    print(f"    gravity             : {model.gravity:.2f} m/s^2")
    print(f"    natural frequency   : {model.omega:.4f} rad/s "
          f"(time constant {1.0 / model.omega:.4f} s)")

    # ------------------------------------------------------------------ #
    print("\n[2] Closed-form LIPM propagation vs. RK4 integration (T = 0.40 s)")
    state = CoMState(0.0, 0.25)
    zmp = 0.0
    analytic = model.propagate(state, zmp, 0.40)
    reference = rk4_reference(model, state, zmp, 0.40)
    err_x = abs(analytic.position - reference.position)
    err_v = abs(analytic.velocity - reference.velocity)
    print(f"    analytic x(0.40)    : {analytic.position:+.9f} m")
    print(f"    RK4      x(0.40)    : {reference.position:+.9f} m")
    print(f"    |error| position    : {err_x:.3e} m   velocity: {err_v:.3e} m/s")
    assert err_x < 1e-9 and err_v < 1e-9, "closed form disagrees with RK4"

    # The ZMP implied by the propagated state must return to the commanded ZMP.
    implied = model.zmp(analytic.position, model.acceleration(analytic.position, zmp))
    print(f"    ZMP round-trip      : {implied:.3e} m error")
    assert abs(implied - zmp) < 1e-12

    # Divergence check: without moving the ZMP the CoM runs away.
    free = model.propagate(state, 0.0, 2.0)
    print(f"    free CoM drift @2 s : x = {free.position:+.4f} m, v = {free.velocity:+.4f} m/s "
          "(unstable pole, needs a step)")

    # ------------------------------------------------------------------ #
    print("\n[3] Support polygon geometry")
    foot = SupportPolygon.rectangle((0.05, -0.10), 0.12, 0.05, name="left_foot")
    right = SupportPolygon.rectangle((0.05, 0.10), 0.12, 0.05, name="right_foot")
    double = SupportPolygon.convex_hull(
        list(foot.vertices) + list(right.vertices), name="double_support"
    )
    print(f"    single support      : {foot!r}, area = {foot.area():.4f} m^2")
    print(f"    double support      : {double!r}, area = {double.area():.4f} m^2")
    print(f"    margin at centre    : {foot.signed_margin((0.05, -0.10)):.4f} m")
    print(f"    centroid            : ({double.centroid()[0]:.4f}, {double.centroid()[1]:.4f})")
    print(f"    10 mm outside toe   : {foot.signed_margin((0.18, -0.10)):+.4f} m")
    assert abs(foot.signed_margin((0.05, -0.10)) - 0.05) < 1e-12
    assert foot.signed_margin((0.18, -0.10)) < 0.0
    assert double.area() > 2.0 * foot.area() - 1e-12
    clamped = foot.clamp((0.40, -0.10), margin=0.01)
    print(f"    clamp (0.40, -0.10) -> ({clamped[0]:.4f}, {clamped[1]:.4f}), "
          f"margin {foot.signed_margin(clamped):.4f} m")
    assert foot.signed_margin(clamped) >= 0.01 - 1e-9

    # ------------------------------------------------------------------ #
    print("\n[4] Standing balance: CoM feedback -> saturated ZMP command")
    controller = ZMPBalanceController(
        model=model,
        kp=1.5,
        kd=0.36,
        polygon=SupportPolygon.rectangle((0.0, 0.0), 0.12, 0.05, name="both_feet"),
        saturation_margin=0.01,
    )
    print(f"    gains               : kp = {controller.kp:.2f}, kd = {controller.kd:.2f}")
    print(f"    closed-loop         : omega_n = {controller.natural_frequency:.4f} rad/s, "
          f"zeta = {controller.damping_ratio:.4f}")
    assert controller.natural_frequency > 0.0 and controller.damping_ratio > 0.0

    print(f"    {'case':<16}{'push':>8}{'peak |x|':>11}{'settle':>9}{'peak ZMP':>11}"
          f"{'min margin':>12}{'sat':>8}   verdict")
    reports = []
    for label, push in (("mild push", 0.25), ("strong push", 0.60)):
        report = simulate_standing_balance(controller, push_speed=push, label=label)
        reports.append(report)
        settle = f"{report.settle_time:.2f} s" if math.isfinite(report.settle_time) else "never"
        print(
            f"    {report.label:<16}{report.push_speed:>5.2f} m/s"
            f"{report.peak_deviation:>8.4f} m"
            f"{settle:>9}"
            f"{report.peak_zmp:>8.4f} m"
            f"{report.min_zmp_margin:>9.4f} m"
            f"{report.saturated_ms:>6.0f} ms   {report.verdict}"
        )
        assert report.min_zmp_margin > 0.0, f"{label}: ZMP left the foot"
        assert report.peak_zmp <= 0.12 - 0.01 + 1e-9, f"{label}: ZMP exceeded the foot"

    mild, strong = reports
    assert mild.recovered and not mild.diverged, "mild push should be absorbed by the ankle"
    assert strong.saturated_ms > 0.0, "strong push should saturate the ZMP command"
    assert strong.diverged and not strong.recovered, "strong push exceeds ankle capability"

    # Saturated command is clipped exactly at the safety margin.
    extreme = CoMState(0.0, 0.60)
    raw = controller.raw_zmp_command(extreme)
    clipped = controller.zmp_command(extreme)
    print(f"    raw ZMP @0.60 m/s   : {raw:+.4f} m -> clipped {clipped:+.4f} m "
          f"(foot limit {0.12 - 0.01:.4f} m)")
    assert controller.is_saturated(extreme)
    assert abs(clipped - (0.12 - 0.01)) < 1e-6

    # The capture point explains the failure: 0.60 m/s pushes it past the toe.
    both_feet = SupportPolygon.rectangle((0.0, 0.0), 0.12, 0.05, name="both_feet")
    for push in (0.25, 0.60):
        xi = model.capture_point(CoMState(0.0, push))
        need_step = model.step_required(CoMState(0.0, push), both_feet)
        print(f"    capture point @{push:.2f} m/s: {xi:+.4f} m -> "
              f"{'step required' if need_step else 'inside foot'}")
    assert not model.step_required(CoMState(0.0, 0.25), both_feet)
    assert model.step_required(CoMState(0.0, 0.60), both_feet)

    # ------------------------------------------------------------------ #
    print("\n[5] Walking: periodic gait + capture-point footstep placement")
    gait = GaitParameters()
    start = periodic_gait_start(model, gait)
    print(f"    step time           : {gait.step_time:.2f} s, stride {gait.stride:.2f} m")
    print(f"    periodic CoM start  : x = {start.position:+.4f} m, v = {start.velocity:+.4f} m/s")
    x1, v1 = _propagate_phase(model, start, 0.0, gait.step_time)
    xi_offset = x1 + v1 / model.omega
    print(f"    after one step      : x = {x1:+.4f} m (expected {start.position + gait.stride:+.4f}), "
          f"v = {v1:+.4f} m/s (expected {start.velocity:+.4f})")
    print(f"    DCM offset per phase: xi(T) - foot = {xi_offset:.4f} m")
    assert abs(x1 - (start.position + gait.stride)) < 1e-9
    assert abs(v1 - start.velocity) < 1e-9

    print(f"\n    {'step':>5}{'stance':>8}{'foot x':>9}{'x_end':>9}{'v_end':>9}"
          f"{'xi_end':>9}{'ZMP margin':>12}{'next-foot capture':>19}")
    records = simulate_walking(model, gait, num_steps=6)
    for rec in records:
        print(
            f"    {rec.index:>5}{rec.stance_side:>8}{rec.stance_center:>9.4f}"
            f"{rec.com_end.position:>9.4f}{rec.com_end.velocity:>9.4f}"
            f"{rec.capture_point_end:>9.4f}{rec.zmp_margin:>11.4f} m{rec.capture_margin:>15.4f} m"
        )
    margins = [r.zmp_margin for r in records]
    captures = [r.capture_margin for r in records]
    print(f"    minimum ZMP margin  : {min(margins):.4f} m over {len(records)} phases")
    print(f"    min capture margin  : {min(captures):.4f} m inside the foot that catches it")
    assert min(margins) > 0.0, "ZMP left the support polygon during walking"
    assert min(captures) > 0.0, "capture point landed outside the next foot"
    assert max(abs(e) for e in dcm_errors(records, xi_offset)) < 1e-9, \
        "steady-state gait drifted away from the DCM reference"
    # Stride recovered from the steady gait must match the plan.
    steps = [records[i + 1].stance_center - records[i].stance_center for i in range(len(records) - 1)]
    print(f"    measured stride     : {min(steps):.4f} .. {max(steps):.4f} m "
          f"(planned {gait.stride:.4f} m)")
    assert all(abs(s - gait.stride) < 1e-6 for s in steps)

    # ------------------------------------------------------------------ #
    print("\n[6] Push recovery by footstep adjustment (DCM feedback)")
    perturbation = 0.03
    horizon = 5
    e_step = math.exp(model.omega * gait.step_time)
    k_min = 1.0 - 1.0 / e_step
    print(f"    CoM perturbation    : +{perturbation * 1000:.0f} mm at the start of step 0")
    print(f"    DCM gain per step   : exp(omega*T) = {e_step:.4f} (error x{e_step:.2f} without feedback)")
    print(f"    stability threshold : gain k > 1 - exp(-omega*T) = {k_min:.4f}")
    print(f"\n    {'gain':>6}   " + "".join(f"{'step ' + str(i):>10}" for i in range(horizon))
          + f"{'missed steps':>14}{'verdict':>12}")
    gain_runs = {}
    for gain in (0.0, 0.5, 0.8, 1.0):
        recs = simulate_walking(
            model, gait, num_steps=horizon, feedback_gain=gain, perturbation=perturbation
        )
        errs = dcm_errors(recs, xi_offset)
        gain_runs[gain] = (recs, errs)
        missed = sum(1 for r in recs if r.capture_margin <= 0.0)
        verdict = "diverges" if abs(errs[-1]) > abs(errs[0]) + 1e-9 else "converges"
        print(f"    {gain:>6.2f}   " + "".join(f"{e:>10.4f}" for e in errs)
              + f"{missed:>14}{verdict:>12}")
    print("    (DCM error in metres at the end of each step, foot-relative;")
    print("     a missed step means the capture point landed outside the next foot)")

    recs_open, errs_open = gain_runs[0.0]
    recs_full, errs_full = gain_runs[1.0]
    recs_half, errs_half = gain_runs[0.5]

    # Without feedback the 30 mm offset grows by exp(omega*T) every step.
    for prev, cur in zip(errs_open[:-1], errs_open[1:]):
        assert abs(cur / prev - e_step) < 1e-6, "open-loop DCM must grow by exp(omega*T)"
    # Half gain is below the threshold, so it grows (more slowly).
    assert abs(errs_half[-1]) > abs(errs_half[0]), "k = 0.5 should stay unstable"
    # Full gain cancels the perturbation in a single step, at the cost of a long step.
    assert abs(errs_full[1]) < 1e-9, "k = 1 should be deadbeat"
    assert all(abs(e) < 1e-9 for e in errs_full[1:]), "k = 1 should stay at zero error"
    for gain, (recs, _) in gain_runs.items():
        assert all(r.zmp_margin > 0.0 for r in recs), f"gain {gain}: ZMP left the foot"
    for gain in (0.8, 1.0):
        recs = gain_runs[gain][0]
        assert all(r.capture_margin > 0.0 for r in recs), f"gain {gain}: missed footstep"
    assert any(r.capture_margin <= 0.0 for r in recs_open), \
        "without feedback the footstep should miss the capture point"
    print(f"    k = 1.00 deadbeat    : DCM error {errs_full[0]:+.4f} m -> {errs_full[1]:+.4f} m "
          f"after one step, footstep adjusted {recs_full[0].foot_step:+.4f} m "
          f"(step length {gait.stride + recs_full[0].foot_step:.4f} m)")
    print(f"    k = 0.00 open loop   : DCM error {errs_open[-1]:+.4f} m after {horizon} steps")
    print(f"    k = 0.50 under-damped: DCM error {errs_half[-1]:+.4f} m after {horizon} steps")

    # Verification of the exact footstep solution on a clean periodic gait.
    clean = simulate_walking(model, gait, num_steps=3, feedback_gain=1.0)
    for rec in clean:
        assert abs(rec.foot_step) < 1e-9, "nominal gait must not need footstep corrections"
    print("    nominal gait         : footstep correction < 1e-9 m in every steady-state step")

    # ------------------------------------------------------------------ #
    print("\n[7] Summary")
    print("    ALL CHECKS PASSED")
    print("    - closed-form LIPM matches RK4 to < 1e-9 m")
    print("    - 0.25 m/s push is absorbed by the ankle; 0.60 m/s push is reported")
    print("      as beyond ankle capability (capture point outside the foot)")
    print("    - ZMP stayed inside the foot polygon in every standing and walking phase")
    print("    - periodic gait reproduces stride and velocity to < 1e-9")
    print("    - DCM footstep feedback: deadbeat at k = 1, unstable below k = 0.7536")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
