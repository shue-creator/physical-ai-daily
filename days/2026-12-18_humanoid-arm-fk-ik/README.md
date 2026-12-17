# Humanoid Arm Forward & Inverse Kinematics (5-DOF, Damped Least Squares)

**Date:** 2026-12-18
**Topic:** Forward kinematics and Levenberg–Marquardt damped-least-squares inverse kinematics for a 5-DOF humanoid arm, with singularity-robust stepping, hard joint limits and a null-space posture task
**Language:** Python 3 (standard library only — `math`, `dataclasses`, `typing`)
**Files:** [`arm_kinematics.py`](./arm_kinematics.py)

---

## Overview

This module implements the pair of operations every manipulation stack is built on:
forward kinematics, which answers *where is the hand?*, and inverse kinematics, which
answers *what joint angles put the hand there?* Both are written out explicitly rather
than wrapped around a solver library, so every derivative in the loop can be inspected
and every claim can be checked numerically.

The chain is the right arm of a human-sized humanoid: five revolute joints (shoulder
flexion, shoulder abduction, humeral rotation, elbow flexion, wrist flexion) driving a
tool point through 0.30 m + 0.26 m + 0.10 m of link. Five joints on a three-dimensional
position task means the arm is **redundant by two degrees of freedom**: at every reachable
point there is a two-parameter family of postures that put the hand in the same place.
The module uses that family for a secondary task — keeping the joints away from their
hard stops — instead of letting the arm press against a limit.

What is provided:

1. **Kinematics** (`ArmChain`) — one forward pass that accumulates the frame chain,
   the geometric Jacobian in closed form, a finite-difference Jacobian used only to
   audit it, and workspace bounds.
2. **A solver** (`solve_ik`) — damped least squares with Levenberg–Marquardt damping
   adaptation, a per-iteration joint-step cap, hard limit projection, a primary-task
   repair step after each null-space move, and an honest failure path for targets that
   cannot be reached.
3. **Diagnostics** — Yoshikawa manipulability, task-space singular values and condition
   number (via Jacobi eigenvalues of `J J^T`), the residual, the iteration count and the
   damping at exit.

Everything is deterministic and self-verifying: `main()` recomputes every number quoted
below and raises `AssertionError` if a kinematic identity, a Jacobian entry, a solver
tolerance or a limit check fails.

## Physical AI & Humanoid Relevance

* **The arm is the part of a humanoid that touches the world.** Walking gets the robot
  to the shelf; the arm has to reach the box on it. Every grasp starts as a hand pose in
  Cartesian space that some IK layer must convert into joint commands at control rate,
  and how that layer behaves at the edge of the workspace is what decides whether the
  robot looks competent or breaks a wrist.
* **Humanoid arms are deliberately redundant.** Real shoulders have three degrees of
  freedom, the elbow and wrist four more; seven-DOF arms are the norm. Redundancy is what
  lets a robot keep its elbow out of a doorframe, or hold a cup level while the shoulder
  moves — the same self-motion freedom used here for limit avoidance, at a smaller scale.
* **Singularities are the failure mode that actually happens.** A fully extended arm
  cannot move its hand radially: the Jacobian loses rank, the pseudo-inverse asks for
  infinite joint velocity, and the controller either saturates or shakes. Damping the
  inverse is the standard fix (Wampler 1986, Nakamura & Hanafusa 1986) and is what every
  production IK — including the ones behind motion planners and teleoperation stacks —
  does in some form. Section [6] measures the difference: the same step that the
  pseudo-inverse prices at 3.05 rad of joint motion is 0.19 rad when damped, and the
  pseudo-inverse answer would have pushed the elbow 175° through a 150° stop.
* **This is the layer learned policies hand their output to.** Vision-language-action
  models emit end-effector poses; whole-body controllers turn them into joint targets.
  Whatever produced the Cartesian target, the questions of reachability, joint limits and
  conditioning are answered by kinematics of exactly this kind, and a policy that reaches
  outside the workspace is indistinguishable from one that is badly trained unless the IK
  layer reports the residual instead of silently failing.
* **Hard limits are not a detail.** A humanoid arm that solves the geometry perfectly but
  ignores shoulder-extension limits tears its own cabling. The solver here clamps on every
  step, reports which joints are pinned, and refuses to call a solution converged when a
  limit is what stands between it and the target.

## Mathematical Formulation

### Frames, joints and the chain

The robot frame is `x` forward, `y` left, `z` up, with the right shoulder at
`y = -0.20 m`. Joint `i` is a revolute joint with unit axis `a_i` and centre `o_i`, both
expressed in the frame of the previous link, so its transform is

```
T_i(q_i) = Trans(o_i) · Rot(a_i, q_i)
```

and the tool point in world coordinates is

```
p(q) = o_1 + R_1 (o_2 + R_2 ( ... + R_n t ))
```

with `R_i = R_{i-1} Rot(a_i, q_i)` and `t` the tool offset in the last frame. The module
evaluates this with a single accumulator `(p, R)` — no matrix stack, no allocation per
joint.

`Rot(a, θ)` is Rodrigues' formula,

```
Rot(a, θ) = I + sin θ [a]_x + (1 - cos θ) [a]_x^2
```

which is orthonormal to machine precision (measured: `max |R^T R - I| = 6.7e-16`) and
composes additively for a common axis (`R(a, 0.4) R(a, 0.55) = R(a, 0.95)` to 2.2e-16).

| # | joint | axis (parent frame) | origin (m) | limits | role |
|---|-------|--------------------|------------|--------|------|
| 1 | `shoulder_pitch` | `(0, -1, 0)` | `(0, 0, 0)` | −60° … +175° | flexion forward / extension back |
| 2 | `shoulder_roll` | `(-1, 0, 0)` | `(0, 0, 0)` | −45° … +180° | abduction out to the side |
| 3 | `humerus_rotation` | `(0, 0, -1)` | `(0, 0, 0)` | −90° … +90° | upper-arm twist (steers the elbow plane) |
| 4 | `elbow_pitch` | `(0, -1, 0)` | `(0, 0, -0.30)` | 0° … +150° | elbow flexion |
| 5 | `wrist_pitch` | `(0, -1, 0)` | `(0, 0, -0.26)` | −70° … +80° | wrist flexion, tool offset 0.10 m |

The axes are signed so that a positive angle is the intuitive anatomical direction. With
`q = 0` the arm hangs straight down and the tool sits at `(0, -0.20, 0.74)`, i.e. 0.66 m
below the shoulder — the maximum reach, since the stretched arm is the sum of its links.

### Geometric Jacobian

For a revolute joint the instantaneous tool velocity is `a_i × (p - o_i)` per rad/s, so
the position Jacobian is the 3 × 5 matrix whose `i`-th column is

```
J_i = a_i × (p(q) - o_i)
```

with `a_i` and `o_i` already rotated into the world frame. That is two vector operations
per joint once the forward pass has produced the joint frames, and it is what makes the
analytic Jacobian cheap enough to run inside the IK loop. Verified against central
differences (`h = 1e-6 rad`) at nine configurations: worst mismatch `2.0e-10`.

At the stretched pose (`q = 0`) the third column vanishes identically — twisting the
upper arm about its own axis cannot move a point on that axis — and the matrix has rank
two. That rank deficiency is the *elbow-locked singularity*, and it is why the hand
cannot move straight down when the arm is already fully extended.

### Damped least squares (Levenberg–Marquardt)

The first-order task relation is `J dq = e` with `e = p_target - p(q)`. The
Moore–Penrose solution `dq = J^+ e` minimises `|dq|` subject to that constraint, but `J^+`
blows up as the smallest singular value goes to zero. Damping replaces it with

```
dq = J^T (J J^T + λ² I)^-1 e
```

which is the exact solution of the regularised problem
`min |J dq - e|² + λ² |dq|²`. The 3 × 3 matrix `J J^T + λ² I` is symmetric positive
definite for any `λ > 0`, so a Cholesky factorisation (implemented here, 20 lines) solves
it in a third of the work of an LU decomposition. As `λ → 0` the step becomes the
pseudo-inverse; as `λ` grows it becomes a short gradient-descent step.

`λ` is adapted per iteration in Levenberg–Marquardt fashion: after a step that reduces
the error it is multiplied by 0.6 (down to `1e-7`), after a rejected step by 3 (up to
`1e3`), and the iterate is retried. Far from a singularity the damping vanishes and the
iteration converges quadratically; near one it grows and the step stays bounded.

Two more mechanisms keep the loop honest:

* **Step cap.** Every increment is clipped to `max_joint_step = 0.35 rad`, so no single
  control tick can command a jump even where the damping is momentarily too small.
* **Repair, then fallback.** A null-space component is only *first-order* invisible to the
  tool; its second-order effect would otherwise stall the solver (observed before the
  repair step existed: a residual of 1.9e-4 m with the damping inflated to `1e3`). After
  a null-space move the primary task is re-satisfied with up to six task-only steps at the
  new posture, and if the repaired candidate is still worse than the current iterate the
  iteration falls back to the task-only step. The consequence is a strict task hierarchy:
  the tool error never degrades, and the posture task only moves when it is free to.

### Null-space posture task

With five joints and a three-dimensional task the null space of `J` is two-dimensional.
Damping gives the weighted pseudo-inverse `J⁺ = J^T (J J^T + λ² I)^-1`, and

```
N = I - J⁺ J
```

projects any joint-space direction onto the self-motion manifold. The secondary objective
is a normalised squared distance from each joint's mid-range,

```
h(q) = Σ_i u_i²,     u_i = (q_i - mid_i) / (0.5 * travel_i)
```

so `h = 0` at the neutral posture and `h_i = 1` when joint `i` sits exactly on a stop. Its
descent direction `-∇h` is projected with `N` and added to the primary step. The
refinement is iterated (`extra_null_space_steps`) after the tolerance has been met, and it
converges when `N ∇h → 0`, i.e. at a stationary point of the posture cost *on* the
self-motion manifold — which is exactly what section [9] measures.

### Manipulability, conditioning and workspace

Yoshikawa's manipulability `w = sqrt(det(J J^T))` is the volume of the velocity ellipsoid;
it is zero exactly at a singularity. The task singular values are the square roots of the
eigenvalues of `J J^T`, computed with a cyclic Jacobi rotation (no LAPACK), and the
condition number is their ratio. Both are reported per pose and across an elbow sweep:

| elbow flexion | manipulability | smallest singular value | condition number |
|---|---|---|---|
| 1° | 0.00129 | 0.00258 | 294 |
| 5° | 0.00644 | 0.0129 | 58.8 |
| 15° | 0.0190 | 0.0385 | 19.5 |
| 45° | 0.0484 | 0.112 | 6.3 |
| 90° | 0.0525 | 0.198 | 2.9 |
| 120° | 0.0324 | 0.214 | 2.1 |
| 150° | 0.0101 | 0.144 | 2.7 |

The reachable set is a spherical shell: the outer bound is the stretched reach
`0.660 m`, the inner bound is `0.0568 m` (the folded arm cannot touch its own shoulder),
and the shell is 60.3 cm thick. It is not uniform — the −60° shoulder-extension limit
removes a wedge behind the back at short range — which is why the module audits
reachability direction by direction instead of trusting the two radii alone.

## How It Works

One solve runs the same sequence a resolved-rate controller runs, with two extra guards:

1. **Forward pass** — `ArmChain.forward(q)` walks the chain once and returns the tool
   point, the tool rotation, and every joint's world axis and centre.
2. **Error and Jacobian** — `e = p_target - p(q)`; `J` is assembled from the joint frames
   with four vector operations per joint.
3. **Damped step** — `dq = J^T (J J^T + λ² I)^-1 e` is solved with a 3 × 3 Cholesky
   factorisation, the null-space posture gradient is projected in with `N = I - J⁺ J`,
   and the increment is clipped to 0.35 rad and to the joint limits.
4. **Accept, repair, or damp harder** — the candidate pose is evaluated by forward
   kinematics. If it reduces the error it is accepted and `λ` shrinks (× 0.6). If it does
   not, the primary task is repaired at the candidate posture, the task-only step is tried
   as a fallback, and if everything fails `λ` grows (× 3) and the same iterate is retried.

The loop stops at `1e-10 m`, at `max_iterations`, or after twelve consecutive rejected
steps — the last case being how an unreachable target is reported honestly instead of
being dressed up as a solution.

### Code Architecture

| Component | Responsibility |
|---|---|
| `v_*`, `mat_*` | 3-vector and 3×3 matrix algebra on plain tuples |
| `rot_axis_angle`, `mat_orthonormality_error` | Rodrigues rotation and its audit |
| `cholesky`, `cholesky_solve` | Symmetric positive-definite solve for the damped normal equations |
| `symmetric_eigenvalues` | Jacobi eigenvalues — singular values, manipulability, conditioning |
| `Joint`, `ArmChain`, `ArmPose` | Chain description, forward kinematics, analytic and numerical Jacobians, limits, workspace |
| `task_gram`, `damped_pseudoinverse` | `J J^T` and `J^T (J J^T + λ² I)^-1` as an `n × 3` matrix |
| `null_space_project`, `limit_cost`, `limit_descent` | Posture objective and its projection onto the self-motion manifold |
| `manipulability`, `singular_values`, `condition_number` | Diagnostics |
| `IKSettings`, `IKResult`, `_dls_step`, `solve_ik` | The damped least-squares solver and its report |
| `track_targets`, `joint_speed_limits` | Warm-started Cartesian path following |
| `main` | The twelve-section verification report |

## Usage

```bash
python3 arm_kinematics.py     # prints the report below; exit status 0 only if every check passes
```

As a library:

```python
from arm_kinematics import IKSettings, make_humanoid_arm, solve_ik, track_targets

chain = make_humanoid_arm()                       # right arm, 5 DOF, 0.66 m reach
target = (0.30, -0.25, 1.15)                      # a point in the robot frame

result = solve_ik(chain, target)
print(result.converged, result.error)             # True 7.3e-11
print(result.joints)                              # radians, inside the limits

# Follow a Cartesian path at control rate, warm-starting from the last solution.
path = track_targets(chain, [target, (0.32, -0.25, 1.14), (0.34, -0.25, 1.12)])

# Start with heavier damping and no posture task (e.g. right next to a singularity).
loose = solve_ik(chain, target, settings=IKSettings(damping=0.5, use_null_space=False))
```

## Verified Output

```text
==========================================================================
Humanoid arm FK / IK - 5-DOF chain with damped least-squares solver
==========================================================================

[1] Chain definition
--------------------
    chain              : right_arm_5dof, 5 revolute joints, 3-D position task
    shoulder base      : (0.0000,-0.2000,1.4000) (robot frame, m)
    max reach          : 0.6600 m (fully stretched)
    redundancy         : 5 joints - 3 task dimensions = 2 self-motion dimension(s)

     # joint             axis              origin                    limits (deg)  travel (deg)
     1 shoulder_pitch    ( 0.0,-1.0, 0.0)  ( 0.000, 0.000, 0.000)     -60 .. +175    235 deg
     2 shoulder_roll     (-1.0, 0.0, 0.0)  ( 0.000, 0.000, 0.000)     -45 .. +180    225 deg
     3 humerus_rotation  ( 0.0, 0.0,-1.0)  ( 0.000, 0.000, 0.000)      -90 .. +90    180 deg
     4 elbow_pitch       ( 0.0,-1.0, 0.0)  ( 0.000, 0.000,-0.300)      +0 .. +150    150 deg
     5 wrist_pitch       ( 0.0,-1.0, 0.0)  ( 0.000, 0.000,-0.260)      -70 .. +80    150 deg

[2] Rotation algebra (Rodrigues)
--------------------------------
    orthonormality     : max |R^T R - I| = 6.66e-16 over 4 rotations
    handedness         : max |det R - 1|  = 7.77e-16
    composition        : max |R(a,0.4)R(a,0.55) - R(a,0.95)| = 2.22e-16
    R(-y, 90 deg) * (0,0,-1) = (1.0000,0.0000,-0.0000)  (expect (1,0,0))

[3] Forward kinematics: hand-checked configurations
---------------------------------------------------
    zero pose (hanging, straight)      q = (0.0, 0.0, 0.0, 0.0, 0.0)
                                       tool = (0.0000,-0.2000,0.7400)  |p - shoulder| = 0.6600 m
    shoulder pitch +90 deg (arm forward) q = (90.0, 0.0, 0.0, 0.0, 0.0)
                                       tool = (0.6600,-0.2000,1.4000)  |p - shoulder| = 0.6600 m
                                       expected (0.6600,-0.2000,1.4000)
    elbow +90 deg                      q = (0.0, 0.0, 0.0, 90.0, 0.0)
                                       tool = (0.3600,-0.2000,1.1000)  |p - shoulder| = 0.4686 m
                                       expected (0.3600,-0.2000,1.1000)
    wrist +90 deg (tool points forward) q = (0.0, 0.0, 0.0, 0.0, 90.0)
                                       tool = (0.1000,-0.2000,0.8400)  |p - shoulder| = 0.5689 m
                                       expected (0.1000,-0.2000,0.8400)
    shoulder roll +90 deg (arm out to the right) q = (0.0, 90.0, 0.0, 0.0, 0.0)
                                       tool = (0.0000,-0.8600,1.4000)  |p - shoulder| = 0.6600 m
                                       expected (0.0000,-0.8600,1.4000)  (-y is right)

[4] Geometric Jacobian vs central differences
---------------------------------------------
    config    max |J_analytic - J_numeric|    longest column (m)
    0                             1.34e-11                0.6600
    1                             5.84e-11                0.4686
    2                             5.84e-11                0.6600
    3                             8.56e-11                0.6519
    4                             2.03e-10                0.6045
    5                             1.75e-10                0.6511
    6                             8.10e-11                0.5344
    7                             1.44e-10                0.6156
    8                             1.56e-10                0.5925
    worst-case mismatch  : 2.03e-10 (central differences, h = 1e-6 rad)
    columns that vanish at the stretched pose: [2] (['humerus_rotation'])

[5] Manipulability and conditioning
-----------------------------------
    pose                                   singular values (m)  manipulability      cond
    stretched, q = 0                     0.758,  0.660,  0.000        0.000000       inf
    elbow 90 deg                         0.566,  0.469,  0.198        0.052527      2.85
    elbow 60 deg, pitch 45 deg           0.668,  0.572,  0.145        0.055561      4.60
    elbow 20 deg (nearly straight)       0.748,  0.650,  0.051        0.024921     14.60
    mid-range posture                    0.626,  0.393,  0.089        0.021847      7.04

    elbow flexion sweep (tool kept off-axis):
     elbow deg  manipulability   min singular      cond
             1        0.001291       0.002579     294.0
             5        0.006442       0.012892      58.8
            15        0.018985       0.038549      19.5
            45        0.048363       0.112162       6.3
            90        0.052527       0.198170       2.9
           120        0.032428       0.214239       2.1
           150        0.010110       0.144040       2.7

[6] DLS vs pseudo-inverse next to the singularity
-------------------------------------------------
    start pose         : elbow 3.0 deg, |p - shoulder| = 0.6598 m
    task singular values: 0.7582, 0.6598, 0.0077  (cond 98.0)
    target             : (0.2024,-0.2000,0.7771), |target - shoulder| = 0.6550 m
    position error     : 175.81 mm

    solver                       lambda   max |dq| rad    |dq| rad  elbow after (deg)  raw step legal
    pseudo-inverse (lam=0)         0.00          3.054       3.520              150.0           False
    DLS (lam=0.10)                 0.10          0.186       0.226               10.1            True
    DLS (lam=0.50)                 0.50          0.139       0.160                7.4            True
    ratio of the largest joint step: pseudo-inverse / DLS(0.1) = 16.5x
    elbow limit        : 150 deg, the raw pseudo-inverse step asks for an elbow change of 175 deg
    adaptive DLS solve : error 9.58e-11 m, 23 iterations, lambda 7.90e-07, max step 0.350 rad

[7] IK on reachable targets
---------------------------
    start                  solved   max error (m)  mean iters  max iters  max step (rad)
    mid-range start       12/12          9.28e-11        33.6         53           0.350
    arm-offset start      12/12          9.68e-11        38.2         48           0.350

[8] Targets that cannot be reached exactly
------------------------------------------
    target 1.5 m below the shoulder (reach 0.660 m):
      residual 840.0 mm, converged False, 36 iterations, lambda 0.8
      best effort |p - shoulder| = 0.6600 m (shortfall 840.0 mm)
    20 mm below the shoulder (inside the inner bound):
      residual 34.4 mm, converged False, folded arm bottoms out at 54.4 mm from the shoulder
    0.55 m behind the shoulder: residual 15.2 mm, converged False, limits respected True

[9] Redundancy: posture task in the null space
----------------------------------------------
    target posture     : elbow 115 deg, wrist 72 deg (wrist limit 80 deg)
    stage                               wrist deg  wrist cost  total cost  tool error (m)
    task only (null-space off)                 72      0.7980      1.1896        0.00e+00
    + 80 null-space posture steps              28      0.0905      0.7077        1.39e-16
    worst tool error during the posture task: 5.130e-13 m
    all joints inside limits: True
    self-motion check  : |N grad h| = 1.08e-12 rad, N grad h moves the tool by 5.8e-14 m

[10] Cartesian trajectory tracking
----------------------------------
    path               : circle r = 0.11 m in the x-z plane, 72 waypoints at 20 Hz (0.192 m/s)
    centre             : (0.3200,-0.1800,1.1000) (0.439 m from the shoulder)
    metric                                         value
    waypoints solved                              72/72
    max tracking error (m)                      9.99e-11
    mean tracking error (m)                     8.06e-11
    max IK iterations                                 40
    largest per-joint waypoint change (rad)             0.036
    all joints inside limits                        True
    seam wrap, last -> first (rad)                 0.024
    one-step resolved rate: |dp| = 9.60 mm per 50 ms (0.192 m/s)
    q + J^+ dp vs next IK solution (deg): -0.34, -0.32, +0.49, -0.03, +0.06
    max one-step prediction error: 8.6 mrad
    damping lambda             diagonal of J J^+
              0.00          1.000, 1.000, 1.000
              0.10          0.896, 0.920, 0.896
              0.50          0.362, 0.379, 0.355

[11] Workspace reachability
---------------------------
    outer bound        : 0.6600 m (zero pose, analytic)
    inner bound        : 0.0568 m (sampled over 4000 poses)
    sampled outer max  : 0.6599 m
    shell thickness    : 60.3 cm

    reachability audit (15 directions x 4 radii, from the mid-range posture):
    azimuth / elevation           r=0.20    r=0.35    r=0.50    r=0.62
    az   0 el -45 front               ok        ok        ok        ok
    az   0 el  +0 front               ok        ok        ok        ok
    az   0 el +30 front               ok        ok        ok        ok
    az  45 el -45 front-side          ok        ok        ok        ok
    az  45 el  +0 front-side          ok        ok        ok        ok
    az  45 el +30 front-side          ok        ok        ok        ok
    az  90 el -45 right side          ok        ok        ok        ok
    az  90 el  +0 right side          ok        ok        ok        ok
    az  90 el +30 right side          ok        ok        ok        ok
    az 135 el -45 back-side           ok        ok        ok        ok
    az 135 el  +0 back-side           ok        ok        ok        ok
    az 135 el +30 back-side           ok        ok        ok        ok
    az 180 el -45 behind              --        --        ok        ok
    az 180 el  +0 behind              ok        ok        ok        ok
    az 180 el +30 behind              ok        ok        ok        ok
    coverage           : 58/60 points (97%)
    blocked wedge       : behind the back, 45 deg below the horizon, closer than 0.5 m (shoulder extension stops at -60 deg)
    horizontal ring     : every azimuth at el = 0 is reachable out to 0.62 m

[12] Summary
------------
    ALL CHECKS PASSED
    - Rodrigues rotations are orthonormal to 1e-15; compositions add
    - forward kinematics matches closed-form poses to 1e-12 m in five cases
    - analytic Jacobian matches central differences to 2e-10
    - a straight arm is singular (manipulability 0); manipulability rises
      with elbow flexion and the conditioning improves with it
    - near the singularity the pseudo-inverse asks for a 16x larger step than DLS(0.1)
    - IK solves every sampled reachable target to < 1e-9 m, always inside
      the joint limits, at most 0.35 rad per iteration
    - unreachable and inside-the-inner-bound targets return the best effort
      plus an honest residual instead of pretending to converge
    - the null-space posture task moves the wrist 44 deg off its stop while the
      tool stays put to 5.1e-13 m
    - a 72-point Cartesian circle is tracked to 1.0e-10 m (max 40 iterations, no configuration jumps)
==========================================================================
```

## What Is Checked

* **Rotation algebra** — orthonormality, determinant +1, identity at zero angle,
  length preservation, axis invariance, additive composition (all ≤ 2.2e-16).
* **Forward kinematics** — five configurations with hand-computed answers: the hanging
  pose, shoulder pitch 90° (arm forward), elbow 90°, wrist 90°, shoulder roll 90° (arm
  out to the side). All agree to 1e-12 m.
* **Jacobian** — analytic columns against central differences at nine configurations
  (worst 2.0e-10); the expected zero column at the stretched pose is identified by index.
* **Singularities** — manipulability is zero for the straight arm, rises with elbow
  flexion, and the condition number improves with it; the sweep is checked for the
  expected monotone rise away from the lock.
* **Damped vs pseudo-inverse step** — at a pose with condition number 98 the
  pseudo-inverse asks for a 3.05 rad joint step (an elbow change of 175° through a 150°
  stop), 16.5× the damped step of 0.186 rad, which stays legal without clamping.
* **IK convergence** — 12 sampled reachable targets, from two different seeds, all solved
  to < 1e-9 m with every joint inside its limits; the error history is verified to be
  non-increasing.
* **Honest failure** — a target 0.84 m beyond the reach returns the fully stretched
  best effort; a target 20 mm below the shoulder stops at the folded arm's 54.4 mm inner
  bound; a target behind the back reports the residual instead of pretending.
* **Redundancy** — 80 null-space steps pull the wrist from 72° (8° from its stop) to 28°
  while the tool stays put to 5.1e-13 m, the total posture cost falls from 1.19 to 0.71,
  and the projected gradient at the result is 1.1e-12 rad.
* **Tracking** — a 72-waypoint 0.11 m circle at 0.192 m/s is followed to 9.99e-11 m, with
  at most 0.036 rad of joint change between waypoints and no limit violations.
* **Differential kinematics** — `q + J⁺ Δp` predicts the next IK solution to within 8.6
  mrad; the diagonal of `J J⁺` is 1.000 undamped and degrades to 0.36 at λ = 0.5, which is
  the price damping charges in tracking accuracy.

## Limitations and Next Steps

* **Position only.** The task is the 3-D tool point; orientation is not regulated. A
  real grasp needs at least a 6-D task (or a 6-D task plus redundancy for a 7-DOF arm),
  which means a 6 × n Jacobian and the same damped solve on a 6 × 6 system.
* **Point Jacobian, no dynamics.** No masses, no torques, no joint velocity or
  acceleration limits. Feeding `qdot = J⁺ ẋ` into a torque controller without a
  velocity-limit and singularity-margin check is how real robots hit their brakes.
* **Local solver.** Damped least squares converges to the nearest solution in the
  warm-started basin; it cannot choose between elbow-up and elbow-down branches. A
  production stack seeds the solver from several postures, or plans the Cartesian path so
  the branch never changes.
* **Limits are a clamp, not a constraint.** Joint limits are enforced by projection, which
  can stall the iteration at a stop instead of sliding along it. An active-set or
  task-priority QP formulation handles the boundary without the projection artefact.
* **Next entries in this series** could add: the 6-D orientation task and its angular
  Jacobian, a whole-body QP that couples both arms with the balance constraint from
  day 1, and a trajectory-level time parametrisation that respects the joint velocity
  limits that this module only reports as waypoint deltas.

## References

* Whitney, D. E., "Resolved Motion Rate Control of Manipulators and Human Prostheses",
  *IEEE Trans. Man-Machine Systems*, 1969.
* Nakamura, Y. & Hanafusa, H., "Inverse Kinematic Solutions With Singularity Robustness
  for Robot Manipulator Control", *J. Dynamic Systems, Measurement, and Control*, 1986.
* Wampler, C. W., "Manipulator Inverse Kinematic Solutions Based on Vector Formulations
  and Damped Least-Squares Methods", *IEEE Trans. Systems, Man, and Cybernetics*, 1986.
* Buss, S. R., "Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse
  and Damped Least Squares Methods", 2004.
* Yoshikawa, T., "Manipulability of Robotic Mechanisms", *Int. J. Robotics Research*,
  1985.
* Siciliano, B., Sciavicco, L., Villani, L. & Oriolo, G., *Robotics: Modelling, Planning
  and Control*, Springer, 2009 — Ch. 3 (differential kinematics, redundancy).
* Kajita, S. et al., *Introduction to Humanoid Robotics*, Springer, 2014 — arm kinematics
  and joint-limit handling in humanoid platforms.
