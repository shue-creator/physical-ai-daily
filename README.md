# Physical AI Daily

A daily log of hand-written Python implementations of concepts from **physical AI, humanoid
robotics, and robot learning** — one self-contained, runnable module per day.

Each entry lives in `days/YYYY-MM-DD_<topic>/` and contains:

- a dependency-free Python module (standard library, or `numpy` at most) that models the
  concept and verifies itself when run,
- an English `README.md` with the formulation, the code architecture, usage, and the
  actual verified output of the program.

Nothing here is a wrapper around a library: the point is the control law, the estimator,
or the dynamics written out explicitly, checked numerically, and reproducible on any
machine with `python3`.

## Repository Layout

```
days/
  2026-12-17_zmp-bipedal-balance/
    zmp_balance.py       # ZMP / LIPM balance controller (stdlib only)
    README.md            # formulation, architecture, usage, verified output
  2026-12-18_humanoid-arm-fk-ik/
    arm_kinematics.py    # 5-DOF arm FK + damped-least-squares IK (stdlib only)
    README.md
  2026-12-19_imu-attitude-eskf/
    imu_fusion.py        # IMU attitude: complementary filter + 1D/2D ESKF (stdlib only)
    README.md
  2026-12-20_computed-torque-leg-control/
    leg_torque_control.py  # 3-DOF leg Euler-Lagrange dynamics + PD / PD+G / CTC (stdlib only)
    README.md
  2026-12-21_gait-phase-swing-trajectory/
    gait_phase_swing.py    # gait phase FSM (debounced contact) + swing-foot trajectory + swing-leg IK (stdlib only)
    README.md
  2026-12-22_actuator-fault-diagnostics/
    actuator_diagnostics.py  # actuator fault detection, I^2 t thermal derating and safety interlock FSM (stdlib only)
    README.md
  2026-12-23_can-uart-frame-diagnostics/
    actuator_bus_diagnostics.py  # COBS frame codec, CRC-8/CRC-16, CAN error FSM, bus health logger + troubleshooting report (stdlib only)
    README.md
  2026-12-24_ros2-qos-control-node/
    ros2_qos_simulator.py  # ROS 2-style topic/QoS broker, executor model and FSE loop-health report (stdlib only)
    README.md
  2026-12-25_force-torque-grasp-slip-controller/
    grasp_slip_controller.py  # friction cone + contact models, tactile/F-T sensors, slip detector, grasp FSM (stdlib only)
    README.md
  2026-12-26_imu-encoder-field-calibration/
    sensor_calibration.py  # six-position accel fit, gyro temperature drift + Allan deviation, encoder harmonics/backlash + anomaly detection, commissioning gate (stdlib only)
    README.md
```

## Daily Index

| Date | Topic | Module | Notes |
| --- | --- | --- | --- |
| 2026-12-26 | IMU & joint encoder field calibration + commissioning gate: accelerometer six-position least squares (`m = M a + b`; bias, scale, non-orthogonality; closed-form cross-check; design rank & condition number), gyroscope temperature-drift model (constant / linear / quadratic fit, thermal hysteresis, out-of-sample check, overlapping Allan deviation), encoder harmonic + backlash model (home index offset, 1st/2nd harmonic eccentricity, hysteresis loop width, fixed-point inverse), anomaly detection (glitches, stuck reading, noise burst, missed counts with de-stepping and refit), and a WARN / FAIL acceptance gate over 6 commissioning scenarios | [`sensor_calibration.py`](days/2026-12-26_imu-encoder-field-calibration/sensor_calibration.py) | [README](days/2026-12-26_imu-encoder-field-calibration/README.md) |
| 2026-12-25 | Tactile / force-torque grasp controller & slip detection: two-pad Coulomb friction cone, Hunt-Crossley and Kelvin-Voigt contact models, 6x6 tactile taxel pads (parabolic contact patch, noise, bias drift, 300 Hz slip vibration) and a 6-axis wrist F/T sensor with a least-squares tare, a three-channel slip detector (vibration energy, load residual, friction margin) with on/off debounce, and an IDLE / APPROACH / CONTACT / HOLD / SLIP_RECOVERY / RELEASE / FAULT controller with feed-forward + PI force control, `mu_hat` adaptation, crush ceiling and drop latch, verified over 6 scenarios | [`grasp_slip_controller.py`](days/2026-12-25_force-torque-grasp-slip-controller/grasp_slip_controller.py) | [README](days/2026-12-25_force-torque-grasp-slip-controller/README.md) |
| 2026-12-24 | ROS 2-compatible control node, topic/QoS broker & executor simulator: typed topics (`/joint_states`, `/cmd_torque`, `/imu/data`, `/diagnostics`, `/e_stop`, `/robot_config`), QoS profiles (Reliability / Durability / History / Deadline / Liveliness) with Request-vs-Offered compatibility matching, TRANSIENT_LOCAL late join, RELIABLE retransmission vs BEST_EFFORT on a lossy / jittery link, deadline & liveliness monitors driving a latched E-Stop fail-safe, Single-Threaded vs Multi-Threaded executor head-of-line blocking, and a rule-based FSE/FAE field summary over 6 verified scenarios | [`ros2_qos_simulator.py`](days/2026-12-24_ros2-qos-control-node/ros2_qos_simulator.py) | [README](days/2026-12-24_ros2-qos-control-node/README.md) |
| 2026-12-23 | Actuator bus frame parser, CRC verification & field diagnostics: COBS-framed binary frames (header CRC-8 + frame CRC-16), checksum detection bounds, CAN `TEC`/`REC` error-confinement state machine (`ERROR_PASSIVE`, `BUS_OFF`, 128 × 11 recessive-bit recovery), stream parser error taxonomy, sequence-gap loss, latency p99 / jitter, bus load and offline timeout metrics, and a rule-based FSE troubleshooting report over 7 scenarios | [`actuator_bus_diagnostics.py`](days/2026-12-23_can-uart-frame-diagnostics/actuator_bus_diagnostics.py) | [README](days/2026-12-23_can-uart-frame-diagnostics/README.md) |
| 2026-12-17 | ZMP balance & LIPM walking: support-polygon stability margins, ankle strategy, capture-point footstep placement | [`zmp_balance.py`](days/2026-12-17_zmp-bipedal-balance/zmp_balance.py) | [README](days/2026-12-17_zmp-bipedal-balance/README.md) |
| 2026-12-18 | Humanoid arm forward & inverse kinematics: 5-DOF chain, geometric Jacobian, Levenberg–Marquardt damped least squares, joint limits, null-space posture task, manipulability & workspace | [`arm_kinematics.py`](days/2026-12-18_humanoid-arm-fk-ik/arm_kinematics.py) | [README](days/2026-12-18_humanoid-arm-fk-ik/README.md) |
| 2026-12-19 | IMU attitude estimation: complementary filter with adaptive gain, per-axis `[angle, bias]` error-state Kalman filter, coupled 4-state ESKF on SO(3), Mahalanobis gating, synthetic humanoid walking / push-recovery data | [`imu_fusion.py`](days/2026-12-19_imu-attitude-eskf/imu_fusion.py) | [README](days/2026-12-19_imu-attitude-eskf/README.md) |
| 2026-12-20 | Planar 3-DOF humanoid leg dynamics & joint-torque control: analytic Euler–Lagrange model (`M`, Christoffel `C`, gravity), free-fall energy conservation, PD / PD+gravity / computed-torque control, CTC with integral action under ±20 % mass-inertia mismatch, torque saturation | [`leg_torque_control.py`](days/2026-12-20_computed-torque-leg-control/leg_torque_control.py) | [README](days/2026-12-20_computed-torque-leg-control/README.md) |
| 2026-12-21 | Bipedal gait phase state machine & swing-foot trajectory: double/single-support FSM with 5/3 ms contact debouncing and fault guards, minimum-jerk horizontal + smootherstep vertical swing path, cycloid/cubic profile comparison, closed-form swing-leg IK with joint-limit audit, late/early touchdown, contact-spike, bounce, missed-contact and stance-loss stress tests | [`gait_phase_swing.py`](days/2026-12-21_gait-phase-swing-trajectory/gait_phase_swing.py) | [README](days/2026-12-21_gait-phase-swing-trajectory/README.md) |
| 2026-12-22 | Actuator fault detection, I²t thermal derating & safety interlock FSM: PMSM/BLDC torque–current–voltage model, first-order winding thermal replica + I²t accumulator, debounced diagnostics (peak/sustained over-current, DC-bus over/under-voltage, thermal warn/trip, encoder jump residual & back-EMF freeze check, watchdog), linear torque derating with solved thermal equilibrium, and INIT → READY → ACTIVE → DERATED → FAULT_LATCHED → E_STOP with explicit `clear_fault()` recovery conditions, validated over 8 commissioning scenarios | [`actuator_diagnostics.py`](days/2026-12-22_actuator-fault-diagnostics/actuator_diagnostics.py) | [README](days/2026-12-22_actuator-fault-diagnostics/README.md) |

## Running an Entry

```bash
cd days/2026-12-26_imu-encoder-field-calibration
python3 sensor_calibration.py
```

Each module exits with status `0` and prints a report only if every internal assertion
passes. Day 1 compares its closed-form pendulum dynamics against an independent RK4
integrator and checks a stability margin at every simulated control tick; day 2 compares
its analytic Jacobian against central differences, its damped iteration against
closed-form and hand-computed poses, and its joint limits and residuals against the
physical reach of the arm; day 3 generates a 60 s humanoid IMU stream from an analytic
trajectory, checks the trajectory's dual-number derivative against a quaternion
difference, and scores four estimators against the truth by RMSE, bias convergence,
outlier rejection and 15-minute numerical stability; day 4 builds a 3-link planar leg's
Euler–Lagrange dynamics from closed-form expressions, checks the mass matrix and the
skew-symmetry of `Mdot - 2C`, conserves free-fall energy with RK4, and compares PD,
PD+gravity and computed-torque control (plus an integral variant) on sinusoidal,
minimum-jerk and step-hold references under model mismatch and torque saturation;
day 5 drives a contact-debounced gait phase FSM over a 24-step walk against a
simulated contact timeline, checks the swing-foot trajectory endpoints, peaks and
clearances, audits the closed-form swing-leg IK over the whole walk, and injects a
late touchdown, an early touchdown, a 2 ms in-air contact spike, a touchdown
bounce, a missed contact and a stance-foot loss; day 6 models a 48 V humanoid
joint actuator from the drive side — torque/current/voltage and DC-bus models,
a first-order winding thermal model with an I²t accumulator, eight debounced
fault channels (over-current peak and sustained, bus over/under-voltage,
thermal warning and trip, encoder jump and freeze, watchdog), a linear torque
derating curve whose equilibrium it solves and reproduces, and a latched
safety interlock state machine whose recovery conditions it probes (rejected
pulses, trip latencies, recovery dwell, encoder resync, cool-down); day 7
builds the bus diagnostics layer — a COBS-framed binary frame codec with a
CRC-8 header guard and a CRC-16 frame checksum and measured error-detection
bounds, a CAN error-counter confinement state machine (TEC/REC,
ERROR_PASSIVE, BUS_OFF, 128 x 11 recessive-bit recovery), an incremental
stream parser with eleven error classes that resynchronises after any bad
block, and a telemetry logger that measures sequence-gap loss, latency
percentiles, inter-arrival jitter, bus load and per-node offline timeouts,
feeding a rule-based field troubleshooting report — verified over seven
scenarios from a nominal 6-node 1 kHz bus to EMI bit flips, COBS framing
corruption, drop bursts with transmit stalls, a node disconnect, a BUS_OFF
recovery and a mixed field incident; day 8 wires a five-node ROS 2-style control
stack through a typed publish/subscribe broker - QoS profiles with RxO matching,
TRANSIENT_LOCAL retained state for late joiners, a lossy / jittery link with
RELIABLE retransmission compared against BEST_EFFORT, deadline and liveliness
monitors driving a latched E-Stop fail-safe, and single-threaded vs multi-threaded
executor head-of-line blocking - and closes with a rule-based FSE/FAE loop-health
summary, verified over six scenarios; day 9 builds the contact layer - a two-pad
Coulomb friction cone with Hunt-Crossley / Kelvin-Voigt contact models, a 6x6 tactile
taxel array and a 6-axis wrist force/torque sensor with noise, bias drift and a
least-squares tare, a three-channel slip detector (vibration energy, load residual,
friction margin), and a grasp-force state machine (ramp + PI + feed-forward, slip
recovery with friction adaptation, crush ceiling and drop latch) - verified over six
scenarios from a nominal hold to an oily film, transport acceleration, sensor drift
and fault latches; day 10 builds the sensor commissioning layer - a six-position
accelerometer least-squares fit that equals the closed-form solution and drives the
norm residual to the noise floor, a gyroscope temperature-drift model checked out of
sample and by overlapping Allan deviation, an encoder harmonic + backlash model with
glitch / stuck / noise-burst / missed-count detection that de-steps and refits, and
a WARN / FAIL commissioning gate over six scenarios from a healthy unit to an
incomplete pose set.
A failing check raises `AssertionError`, so a green run is a real verification rather
than a printout.

## Conventions

- SI units throughout: metres, seconds, radians, kilograms.
- Robot frame: `x` forward (sagittal), `y` lateral, `z` up; the ground plane is `z = 0`.
- Every module is executable as `python3 <module>.py` with no arguments and no network
  access.

## Requirements

Python 3.9 or newer. No third-party packages are required by the current entries.
