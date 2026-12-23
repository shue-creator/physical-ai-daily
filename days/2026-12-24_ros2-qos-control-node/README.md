# ROS 2-Compatible Control Node, Topic/QoS Broker and Executor Simulator

**Date:** 2026-12-24
**Topic:** ROS 2 / DDS publish-subscribe middleware and executor model for a 1 kHz humanoid control stack - typed topics, QoS profiles (Reliability, Durability, History, Deadline, Liveliness), RxO compatibility matching, TRANSIENT_LOCAL late join, lossy and jittery links with RELIABLE retransmission, deadline / liveliness monitors driving a latched E-Stop fail-safe, and Single-Threaded vs Multi-Threaded executor head-of-line blocking, exercised on six scenarios and a rule-based FSE/FAE field report.
**Language:** Python 3 (standard library only - `math`, `random`, `textwrap`, `collections`, `dataclasses`, `enum`, `typing`)
**Files:** [`ros2_qos_simulator.py`](./ros2_qos_simulator.py)

---

## Overview

Days 1-7 built the motion stack (balance, arm kinematics, attitude estimation,
leg dynamics and torque control, gait phase, actuator protection, actuator bus
diagnostics). Every one of those pieces ultimately runs as **nodes talking to
each other over a publish-subscribe middleware** - and in ROS 2 the failure
modes that look like "the controller is bad" are often sitting in the QoS
configuration or the executor. This day builds that layer explicitly and runs
it tick by tick (1 tick = 1 ms) so the integration behaviour is measured, not
assumed:

* **QoS policy model.** `Reliability` (RELIABLE / BEST_EFFORT), `Durability`
  (VOLATILE / TRANSIENT_LOCAL), `History` (KEEP_LAST(depth) / KEEP_ALL),
  `Deadline` and `Liveliness` lease periods, and the DDS Request-vs-Offered
  (RxO) compatibility rules in `check_compatibility()` - each violation names
  the policy, the requested and offered values, the reason and a concrete fix.
* **Typed topics and a broker.** Six topics carry frozen dataclass messages
  (`/joint_states`, `/cmd_torque`, `/imu/data`, `/diagnostics`, `/e_stop`,
  `/robot_config`); the broker checks the message class at advertise,
  subscribe and publish time, performs RxO matching on every (publisher,
  subscription) pair regardless of creation order, keeps a TRANSIENT_LOCAL
  publisher's last `depth` samples for late joiners, and holds a per-reader
  `KEEP_LAST(depth)` history queue.
* **Deterministic simulation engine.** A link model (base latency, uniform
  jitter, per-attempt drop, RELIABLE retransmission after `retransmit_ms` up
  to `max_retransmits`, per-writer ordered delivery with a reorder buffer),
  a deadline monitor, a liveliness lease monitor, and a Single-Threaded /
  Multi-Threaded executor over mutually exclusive callback groups with
  per-callback durations. Channel noise is drawn from a hash of
  `(seed, publisher, seq, attempt, subscription)` - common random numbers, so
  two configurations that differ only in QoS see the same channel.
* **Six scenarios, all asserted.** S1 nominal 1 kHz closed loop; S2 QoS
  incompatibility and rejected links; S3 late-joining subscriber
  (TRANSIENT_LOCAL vs VOLATILE, plus retained depth); S4 lossy link trade-off
  (RELIABLE + KEEP_LAST(1), RELIABLE + KEEP_LAST(10), BEST_EFFORT +
  KEEP_LAST(1)); S5 deadline misses and liveliness expiry driving a latched
  E-Stop; S6 a 25 ms slow callback head-of-line blocking a 1 kHz loop in a
  single-threaded executor vs isolated callback groups on a
  MultiThreadedExecutor.
* **FSE / FAE field summary.** A rule-based diagnosis (`diagnose_loop()`)
  turns the measured counters into ranked findings with scores, a verdict
  (`OK` / `WARN` / `CRITICAL`) and a first-check action per rule:
  `QOS_INCOMPATIBLE`, `LATE_JOIN_STALE`, `PACKET_LOSS`, `DEADLINE_MISS`,
  `LIVELINESS_EXPIRED`, `HOL_BLOCKING`, `HEALTHY`.

| # | component | what it does | verified by |
|---|---|---|---|
| 1 | `QoSProfile`, `check_compatibility` | five QoS policies + RxO rules with explained violations and fixes | 2x2 reliability, 2x2 durability, 5 deadline cases, 5 liveliness cases, 2x2 history, 6x6 named matrix, 3 invalid profiles |
| 2 | `TOPIC_TYPES`, `Publisher`, `Subscription`, `Sim.advertise/subscribe` | typed topics, both creation orders, RxO matching, retained history, reader queue | section [2] unit checks, S1-S6 |
| 3 | `LinkConfig`, `_transmit`, `_arrive`, `_advance_ordered` | latency, jitter, drop, RELIABLE retries, per-writer ordering, KEEP_LAST / KEEP_ALL | S4 lossy link, S1 nominal |
| 4 | deadline + liveliness monitors | `DeadlineMiss`, `LivelinessEvent`, event hooks | S5 deadline / liveliness fail-safe |
| 5 | `Executor`, `Timer`, callback groups | single vs multi threaded, per-callback duration, missed-period accounting | S6 three executor configurations |
| 6 | `diagnose_loop`, `LoopHealthReport`, `Finding` | score, rank, verdict and action per rule | one diagnosis per scenario + section [9] |
| 7 | `ControlStack`, `scenario_1..6` | 5-node control stack and the six scenarios | 181 checks, `ALL ASSERTIONS PASSED` |

### Headline results (all measured by the program)

| what | result |
|---|---|
| RxO matrix | reliability 2x2: **3 matched / 1 rejected**; durability 2x2: **3 / 1**; deadline 5 cases: **3 / 2**; liveliness 5 cases: **3 / 2**; history/depth 2x2: **4 / 0** (no RxO rule); 6 named profiles (36 pairs): **14 matched / 22 rejected** |
| typed broker | 6 topics; unknown topic / wrong publish class / wrong subscribe class raise `TopicTypeError`; matching is creation-order independent (sub-then-pub and pub-then-sub); echo 1 publish -> 1 callback at tick 1 |
| **S1 nominal (2.0 s)** | 2001 ticks, **9 matched / 0 rejected** links; published `/imu/data` 2001, `/cmd_torque` 2001, `/joint_states` 2000, `/e_stop` 1, `/diagnostics` 20; **0 loss, 0 duplicates, 0 history overwrites, 0 deadline misses on all 9 subscriptions**, max inter-arrival gap 1 ms, consume age p99 1.0 ms; control timer **2001 fires, max delay 0 ms, mean period 1.000 ms**; closed-loop plant max abs q **0.0477 rad**; verdict **OK** |
| **S2 QoS incompatibility** | 6 subscriptions on `/imu/data` -> **2 matched / 4 rejected / 5 policy violations** (reliability 2, durability 1, deadline 1, liveliness 1); the 2 matched readers received 1000/1000 samples each, the 4 rejected ones 0; verdict `QOS_INCOMPATIBLE` **85.0 WARN** |
| **S3 late join** | TRANSIENT_LOCAL late joiner got the retained `/e_stop` seq 1 (`engaged=True, latched=True`) at **t=501** (+1 ms after joining at 500) and `/robot_config` (control period 1 ms, `torque_pd`) at 501; the VOLATILE late joiner received **0** samples by t=1000 and only the live release at 1501 - it **never saw the engaged state**; retained depth: `/e_stop` depth 1 -> 1 sample, `/diagnostics` depth 3 -> depth-3 reader got `[2, 3, 4]`, depth-1 reader got only `[4]` (2 overwritten); verdict `LATE_JOIN_STALE` **50.0 WARN** |
| **S4 lossy link (15 % drop, jitter 0..3 ms, retry 2 ms x3, 3001 ticks)** | RELIABLE + KEEP_LAST(10): **99.87 % delivery**, 0 lost, 0 % overwrite, 498 retries, age p99 **8.0 ms**, 22 deadline misses (max callback gap 9 ms), fresh <= 2 ms 24.3 %; RELIABLE + KEEP_LAST(1): 49.55 % delivery (**50.32 % overwritten** when a retransmission releases a burst), age p99 5.0 ms; BEST_EFFORT + KEEP_LAST(1): 61.21 % delivery, **421 lost (14.03 %)**, 0 retries, age p99 **4.0 ms**, 1 deadline miss (max gap 6 ms), fresh <= 2 ms 61.6 %; verdict `DEADLINE_MISS` 62.6 WARN, `PACKET_LOSS` 61.0 WARN |
| **S5 deadline + liveliness** | **3 deadline misses** at t=603 (gap 4 ms), t=803 (gap 11 ms), t=1203 (gap 301 ms), **0 in the nominal window**; liveliness lease 20 ms from last publish 1199 -> **LIVELINESS_LOST at 1219 ms** -> E-Stop published same tick, `drive_fw` receives at **1220 ms** (+1 ms), zero-torque command at **1221 ms** (+2 ms from expiry), engaged + latched; regained 1500 ms, operator reset received 1701, torque resumes 1702; 480 zero-torque commands in [1221, 1700]; verdict `DEADLINE_MISS` **82.0 CRITICAL** + `LIVELINESS_EXPIRED` 74.0 WARN |
| **S6 HOL blocking (25 ms callback every 100 ms, 19 callbacks)** | single-threaded: control timer **1544 fires**, max delay **24 ms**, 19 delayed, **456 missed ticks**, max period 25 ms, imu timer 1544 fires, `/cmd_torque` max gap 25 ms, 19 deadline misses; multi-threaded in one group: identical; multi-threaded with split callback groups: **2000 fires, 0 ms delay, 0 missed ticks, max period 1 ms, `/cmd_torque` gap 1 ms, 0 deadline misses**; verdict `HOL_BLOCKING` **95.0 CRITICAL** -> **OK** with split groups |
| field summary | 6 scenarios: S1 `OK`, S2 `WARN`, S3 `WARN`, S4 `WARN`, S5 `CRITICAL`, S6 `CRITICAL`; **181 checks**; `ALL ASSERTIONS PASSED` |

---

## ROS 2 / DDS Concepts and Humanoid Relevance

* **QoS is the contract between a talker and a listener.** In ROS 2 a
  publisher and a subscription only connect when every Request-vs-Offer (RxO)
  policy is compatible. A `BEST_EFFORT` sensor publisher silently refuses a
  `RELIABLE` subscriber - no error at runtime, just no data. In a humanoid, an
  IMU driver written as a sensor stream (`BEST_EFFORT`, `KEEP_LAST(1)`) and a
  state-estimator subscriber left at the default `RELIABLE` produces exactly
  that: an estimator that never receives a sample while the graph looks
  "connected". Section [4] shows the diagnosis a field engineer needs:
  which policy failed, requested vs offered, and the one-line fix.
* **Durability is what late joiners see.** `/e_stop` and `/robot_config` are
  state, not streams: a safety supervisor or a motion controller that starts
  after the E-Stop was pressed must still learn that the robot is latched.
  With `TRANSIENT_LOCAL` the writer keeps the last `depth` samples and hands
  them to a late-joining `TRANSIENT_LOCAL` reader as soon as it matches
  (measured: retained `/e_stop` delivered 1 ms after the join at t=500); with
  a `VOLATILE` reader the transition is simply missed until the next publish
  (section [5]).
* **Reliability is not free.** `RELIABLE` retransmits a lost sample, but
  ordered delivery holds the samples behind the gap until the retransmission
  arrives. Under 15 % loss and 0..3 ms jitter the 5 ms deadline is missed 22
  times in 3 s with `KEEP_LAST(10)`, while `BEST_EFFORT + KEEP_LAST(1)` misses
  it once and loses 14 % of the stream. Depth matters at the reader too: a
  `KEEP_LAST(1)` reader cache keeps only the newest sample of each recovery
  burst (50 % overwritten in the measurement). Section [6] lays the three
  configurations side by side instead of arguing in the abstract.
* **Deadline and Liveliness are the watchdog hooks.** A `Deadline` on the
  subscription fires when the gap between two samples exceeds the requested
  period; a `Liveliness` lease fires when the publisher's lease expires
  without a publish. In section [7] a single dropped beat trips the 3 ms
  deadline (gap 4 ms), a 10 ms outage trips it once more, and the publisher
  stopping at 1200 ms lets the 20 ms lease expire at 1219 ms: the safety node
  latches `/e_stop`, the drive receives it one tick later and commands zero
  torque at 1221 ms - 2 ms after expiry and 21 ms after the last sample. The
  latch persists when the publisher resumes and needs an explicit reset.
* **The executor is part of the timing budget.** A 1 kHz control loop is only
  1 kHz if its callback actually starts every millisecond. A 25 ms
  diagnostics callback in the same mutually exclusive callback group of a
  single-threaded executor stalls the loop for 24 ms each time it runs (456
  missed ticks in 2 s, `/cmd_torque` gap 25 ms). Moving the slow work into its
  own callback group and running a `MultiThreadedExecutor` restores 2000/2000
  fires with 0 ms delay - the exact change a ROS 2 field application engineer
  recommends after reading `ros2 topic hz` and the callback timing.
* **FSE triage on the graph, not on guessing.** The rule-based summary
  (section [9]) ranks the findings that the numbers support - QoS mismatch,
  stale late join, packet loss, deadline miss, liveliness expiry, head-of-line
  blocking - each with the evidence that produced it and the first field
  check.

---

## QoS Model and RxO Compatibility Rules

### Policies

| policy | values used here | meaning |
|---|---|---|
| `Reliability` | `RELIABLE`, `BEST_EFFORT` | `RELIABLE` retransmits lost samples and delivers per writer in sequence; `BEST_EFFORT` never retries |
| `Durability` | `VOLATILE`, `TRANSIENT_LOCAL` | `TRANSIENT_LOCAL` keeps the last `depth` samples for late-joining readers |
| `History` | `KEEP_LAST(depth)`, `KEEP_ALL` | reader/writer cache size; a full `KEEP_LAST(depth)` cache drops the oldest sample (`history_dropped`) |
| `Deadline` | `None` (infinite) or N ms | maximum allowed gap between consecutive samples on a subscription |
| `Liveliness` | `None` (infinite) or N ms | lease a publisher must renew by publishing (AUTOMATIC) before the reader declares `LIVELINESS_LOST` |

Named profiles: `control_cmd` (REL/VOL/KL1/D2/L20), `control_state`
(REL/VOL/KL1/D3/L20), `sensor_stream` (BE/VOL/KL1/D3/L20), `latched_safety`
(REL/TL/KL1/Dinf/Linf), `diagnostics` (BE/VOL/KL10/Dinf/L500), `robot_config`
(REL/TL/KL1/Dinf/Linf).

### Request-vs-Offered rules implemented in `check_compatibility()`

| policy | compatible when | incompatible example |
|---|---|---|
| reliability | offered `RELIABLE` satisfies any request; offered `BEST_EFFORT` satisfies only `BEST_EFFORT` | offered `BEST_EFFORT`, requested `RELIABLE` |
| durability | offered `TRANSIENT_LOCAL` satisfies any request; offered `VOLATILE` satisfies only `VOLATILE` | offered `VOLATILE`, requested `TRANSIENT_LOCAL` |
| deadline | offered period <= requested period (requested `None` accepts anything) | offered `3 ms`, requested `1 ms`; offered infinite, requested `5 ms` |
| liveliness | offered lease <= requested lease (requested `None` accepts anything) | offered `20 ms`, requested `10 ms`; offered infinite, requested `20 ms` |
| history / depth | no RxO rule (local setting) | - |

Each violation becomes an `Incompatibility(policy, requested, offered, detail,
fix)`; any violation rejects the (publisher, subscription) pair, records an
`IncompatibleConnection` and leaves the subscription attached to nothing.

### Deadline and liveliness timing

* Deadline: for a connected subscription with `deadline_ms = D` and last
  accepted arrival `t_rx`, a `DeadlineMiss` is raised at tick `t = t_rx + D` if
  no arrival happened at or before `t`; one event per gap, and `gap_ms` is
  filled in when the stream resumes (`arrival - t_rx`).
* Liveliness: for a publisher with `liveliness_ms = L` that has published at
  least once, the lease expires at `t = t_last_pub + L`; a later publish
  emits a `regained` event. With `AUTOMATIC` liveliness every publish renews
  the lease.

### Diagnosis scores (`diagnose_loop()`)

| rule | fires when | severity | score |
|---|---|---|---|
| `QOS_INCOMPATIBLE` | `incompatible_links > 0` | WARN | `min(90, 55 + 5*links + 2*violations)` |
| `LATE_JOIN_STALE` | `late_state_missed > 0` | WARN | `min(70, 45 + 5*missed)` |
| `PACKET_LOSS` | `packet_loss_pct > 1.0` | WARN | `min(80, 40 + 1.5*min(loss_pct, 20))` |
| `DEADLINE_MISS` | `deadline_misses > 0` | CRITICAL if `worst_gap > 3*deadline` else WARN | `min(90, 55 + 4*min(misses, 8) + 3*min(gap/deadline, 5))` |
| `LIVELINESS_EXPIRED` | `liveliness_lost > 0` | WARN if latched fail-safe <= 2 ms else CRITICAL | `min(96, 70/88 + 4*min(lost, 3))` |
| `HOL_BLOCKING` | `control_jitter_max_ms > 1` | CRITICAL if jitter > 5 ms else WARN | `min(95, 50 + 2*min(jitter, 25))` |
| `HEALTHY` | no finding | OK | 0 |

Findings are ranked by score (rule name breaks ties) and the overall verdict
is the worst severity present.

---

## Simulation Model

* **Tick = 1 ms, integer time.** `Sim.run(end_t_ms)` executes ticks
  `0..end_t_ms`; at each tick it runs (1) scheduled scenario script hooks,
  (2) due retransmissions, (3) due arrivals, (4) the deadline monitor,
  (5) the liveliness monitor, (6) one executor step.
* **Transmission.** Attempt `a` of a sample draws `(u_drop, u_jitter)` from a
  splitmix64 hash of `(seed, pub_id, seq, attempt, sub_id)`, so the noise is
  identical across configurations that differ only in QoS (common random
  numbers). Delay is `base_latency_ms + U{0..jitter_ms}`; the attempt is
  dropped when `u_drop < drop_prob`. A dropped RELIABLE sample is retried at
  `start_ms + retransmit_ms` up to `max_retransmits` times; a RELIABLE sample
  still undelivered afterwards is counted in `lost_after_retries` and its
  sequence slot is skipped. BEST_EFFORT drops count in `network_lost`.
* **Ordering and reader history.** RELIABLE subscriptions deliver per writer
  in sequence: out-of-order arrivals wait in a reorder buffer until the gap is
  filled (by a retry) or declared lost, then the consecutive run is released
  to the reader queue. The queue is `KEEP_LAST(depth)` (oldest sample dropped,
  counted in `history_dropped`) or unbounded for `KEEP_ALL`. BEST_EFFORT
  deliveries go straight into the queue.
* **Timers and executor.** A periodic timer `period_ms` has at most one
  pending firing. When a firing starts `delay` ticks late it skips
  `delay // period_ms` periods (`missed_ticks`) and re-arms on the original
  grid (`next_due += (missed + 1) * period`). The executor keeps candidate
  callbacks ordered by `(ready_ms, kind rank, id)` with rank timer 0, event
  hook 1, subscription 2; a callback with `duration_ms` occupies its worker
  (single mode) or its callback group (multi mode) until `t + duration_ms`.
  `single` has one worker for every group; `multi` has one worker per
  mutually exclusive callback group, so separate groups run concurrently.
* **Hooks.** Deadline and liveliness events post a hook into the executor at
  the detection tick; with the worker free it runs in the same tick, which is
  where the safety node publishes the latched `/e_stop`.

---

## How It Works

`ros2_qos_simulator.py` is a single dependency-free module (~2,300 lines);
`main()` runs these sections in order:

1. **QoS model** - `Reliability`, `Durability`, `History`, `LivelinessKind`,
   `QoSProfile` (frozen, validated), the six named profiles and
   `check_compatibility()` / `profiles_compatible()`. Section `[1]` prints the
   profile table, sweeps the 2x2 reliability and durability matrices, the five
   deadline and five liveliness cases, the 2x2 history check, the 6x6 named
   matrix and three invalid profiles.
2. **Typed topics** - `JointState`, `CmdTorque`, `ImuData`, `Diagnostics`,
   `EStop`, `RobotConfig`, `TOPIC_TYPES`, `TopicTypeError` and
   `validate_topic_type()`. Section `[2]` checks type errors and both creation
   orders plus an echo round trip.
3. **Engine** - `LinkConfig`, `Sample`, `Publisher` (retained history,
   liveliness regain), `Subscription` (queue, reorder buffer, counters),
   `Timer`, `Executor`, `_Hook`, `DeadlineMiss`, `LivelinessEvent`,
   `IncompatibleConnection`, `Sim` (`advertise`, `subscribe`, `add_timer`,
   `schedule`, `run`).
4. **Control stack** - `ControlStack` wires `imu_drv`, `drive_fw`,
   `motion_ctrl`, `safety_sup` and `diag` over the six topics, with a PD
   posture controller at 1 kHz and a first-order 6-joint plant.
5. **Scenarios** - `scenario_1_nominal()` (section `[3]`),
   `scenario_2_qos_incompatibility()` (`[4]`), `scenario_3_late_join()` (`[5]`),
   `run_lossy_stream()` + `scenario_4_lossy_link()` (`[6]`),
   `scenario_5_deadline_liveliness()` (`[7]`), `run_hol_config()` +
   `scenario_6_hol_blocking()` (`[8]`).
6. **Diagnosis** - `LoopMetrics`, `Finding`, `LoopHealthReport`,
   `diagnose_loop()`, `print_diagnosis()` and `print_field_summary()` (section
   `[9]`, the FSE / FAE summary table and playbook).
7. **Checks** - `check(condition, message)` counts every verification step and
   raises `AssertionError` on failure; the run prints `total verification
   checks` and `ALL ASSERTIONS PASSED` only when all of them hold.

Every scenario section ends with its own assertions on the measured numbers
(see `What Is Checked`), so a green run is a real verification rather than a
printout.

---

## Usage

Run from the repository root (no arguments, no network, no third-party
packages):

```bash
python3 days/2026-12-24_ros2-qos-control-node/ros2_qos_simulator.py
```

It exits with status `0` and prints the full report only when every assertion
passes (~1.0 s, 225 lines, byte-identical on re-runs). The module can also be
imported and driven directly:

```python
import sys
sys.path.insert(0, "days/2026-12-24_ros2-qos-control-node")
from ros2_qos_simulator import (
    QoSProfile, Reliability, Durability, History, QOS_SENSOR_STREAM,
    check_compatibility, run_lossy_stream, LinkConfig, Sim, imu_message, ImuData,
)

# RxO: a RELIABLE request against a BEST_EFFORT sensor publisher
req = QoSProfile("req", Reliability.RELIABLE, Durability.VOLATILE, History.KEEP_LAST, 1,
                 deadline_ms=3, liveliness_ms=20)
issues = check_compatibility(QOS_SENSOR_STREAM, req)
print([i.policy for i in issues])            # ['reliability']
print(issues[0].fix)                         # set the subscription Reliability to BEST_EFFORT ...

# 1 kHz stream over a 15 % drop / 0..3 ms jitter link: RELIABLE + KEEP_LAST(10)
res = run_lossy_stream("probe", Reliability.RELIABLE, 10,
                       LinkConfig(jitter_ms=3, drop_prob=0.15, seed=20261224))
print(round(res.delivery_pct, 2), res.lost, res.age.p99, res.retransmissions)
# 99.87 0 8.0 498

# One typed publish/subscribe round trip through the broker
sim = Sim(LinkConfig(seed=1))
pub = sim.advertise("imu_drv", "/imu/data", ImuData, QOS_SENSOR_STREAM)
got = []
sim.subscribe("ctrl", "/imu/data", ImuData, QOS_SENSOR_STREAM, lambda m: got.append(m.roll))
pub.publish(imu_message(sim.t, 0))
sim.run(3)
print(len(got))                              # 1
```

To change the design, edit the profiles at the top (`QOS_CONTROL_CMD`,
`QOS_SENSOR_STREAM`, `QOS_LATCHED_SAFETY`, ...), the control constants
(`KP`, `KD`, `TORQUE_LIMIT_NM`, `PLANT_*`) or the scenario parameters
(`LinkConfig`, scenario timelines in `scenario_5_deadline_liveliness`,
`run_hol_config`); every number in the report is re-measured.

---

## Verified Output

Output of `python3 days/2026-12-24_ros2-qos-control-node/ros2_qos_simulator.py`
(exit status 0, 225 lines, byte-identical on re-runs from a clean clone;
captured from the repository checkout):

```text
==============================================================================
ROS2-Compatible Control Node & Topic/QoS Simulator  --  2026-12-24 (Day 8)
==============================================================================

==============================================================================
[1] QoS policy model and RxO (Request-vs-Offered) compatibility matrix
==============================================================================
    profile        short QoS               reliability  durability       history        deadline  liveliness
    control_cmd    REL/VOL/KL1/D2/L20      RELIABLE     VOLATILE       KEEP_LAST(1)   2 ms      20 ms
    control_state  REL/VOL/KL1/D3/L20      RELIABLE     VOLATILE       KEEP_LAST(1)   3 ms      20 ms
    sensor_stream  BE/VOL/KL1/D3/L20       BEST_EFFORT  VOLATILE       KEEP_LAST(1)   3 ms      20 ms
    latched_safety REL/TL/KL1/Dinf/Linf    RELIABLE     TRANSIENT_LOCAL KEEP_LAST(1)   infinite  infinite
    diagnostics    BE/VOL/KL10/Dinf/L500   BEST_EFFORT  VOLATILE       KEEP_LAST(10)  infinite  500 ms
    robot_config   REL/TL/KL1/Dinf/Linf    RELIABLE     TRANSIENT_LOCAL KEEP_LAST(1)   infinite  infinite
    RxO reliability (2x2)     : 3 matched / 1 rejected  (BEST_EFFORT offer cannot satisfy a RELIABLE request)
    RxO durability (2x2)      : 3 matched / 1 rejected  (VOLATILE offer cannot satisfy TRANSIENT_LOCAL)
    RxO deadline (5 cases)     : 3 matched / 2 rejected  (infinite offer fails a finite request; 10 ms offer fails a 5 ms request)
    RxO liveliness (5 cases)   : 3 matched / 2 rejected  (infinite lease fails a finite request; 50 ms lease fails a 20 ms request)
    history/depth (2x2)        : 4 matched / 0 rejected  (local reader/writer setting, no RxO rule)
    named profiles (6x6 = 36)  : 14 matched / 22 rejected
    invalid profiles           : depth=0, deadline=0, liveliness=0 -> ValueError (3/3)
    QoS model and RxO matcher verified

==============================================================================
[2] Typed topics and broker matching: type checks and creation-order independence
==============================================================================
    topic registry             : 6 topics -> /joint_states=JointState, /cmd_torque=CmdTorque, /imu/data=ImuData, /diagnostics=Diagnostics, /e_stop=EStop, /robot_config=RobotConfig
    unknown topic              : TopicTypeError -> "unknown topic '/bogus'; registered: ['/cmd_torque', '/diagnostics', '/e_stop', '/imu/data', '/joint_states', '/robot_config']"
    wrong publish message      : TopicTypeError -> "publisher 'motion_ctrl/cmd_torque' on '/cmd_torque' expects CmdTorque, got ImuData"
    wrong subscription message : TopicTypeError -> "topic '/imu/data' carries ImuData, not CmdTorque"
    creation order (sub first) : TRANSIENT_LOCAL sub + late VOLATILE pub -> rejected (durability)
    creation order (sub first) : TRANSIENT_LOCAL sub + late TRANSIENT_LOCAL pub -> matched
    echo round trip            : 1 publish -> 1 callback at tick 1, message identical, 0 loss
    typed topics and broker matching verified

==============================================================================
[3] S1 - Nominal 1 kHz control loop: matched QoS, zero loss, zero deadline misses, zero jitter
==============================================================================
    simulation                 : 2001 ticks (0..2000 ms), single-threaded executor, link base 1 ms / jitter 0 ms / drop 0 %
    publishers                 : /imu/data 2001  /cmd_torque 2001  /joint_states 2000  /e_stop 1  /diagnostics 20
    QoS links                  : 9 matched / 0 rejected
    subscription                rx    cb  lost  dup hdrop dl_miss max_gap  age_p99  age_max
    drive_fw/cmd_torque         2000  2000     0    0     0       0        1      1.0        1
    drive_fw/e_stop                1     1     0    0     0       0        0      1.0        1
    motion_ctrl/joint_states    1999  1999     0    0     0       0        1      1.0        1
    motion_ctrl/imu_data        2000  2000     0    0     0       0        1      1.0        1
    safety_sup/joint_states     1999  1999     0    0     0       0        1      1.0        1
    safety_sup/imu_data         2000  2000     0    0     0       0        1      1.0        1
    safety_sup/cmd_torque       2000  2000     0    0     0       0        1      1.0        1
    safety_sup/e_stop              1     1     0    0     0       0        0      1.0        1
    safety_sup/diagnostics        19    19     0    0     0       0      100      1.0        1
    timer motion_ctrl@1kHz     : 2001 fires, max start delay 0 ms, missed ticks 0, mean period 1.000 ms
    timer imu_drv@1kHz         : 2001 fires, max start delay 0 ms, missed ticks 0
    timer diag@100ms           : 20 fires, callback 0 ms
    closed-loop plant          : 6 joints, max |q| = 0.0477 rad, torque limit 30 N*m, torque enabled = True
    diagnosis                  : OK (top rule HEALTHY 0.0)
      #1 HEALTHY              OK         0.0  loop
         evidence: nominal 1 kHz loop: 9/9 QoS links matched, 0 deadline misses, 0 loss, 0 ms
         jitter, plant bounded |q| < 0.09 rad
         action  : none

==============================================================================
[4] S2 - QoS incompatibility: RxO mismatch detected, link rejected with a diagnosis
==============================================================================
    publisher                  : imu_drv/imu_data on /imu/data, offered sensor_stream (BE/VOL/KL1/D3/L20)
    subscriptions on /imu/data : 6 -> 2 matched / 4 rejected / 5 policy violations
    subscription                    requested QoS          offered QoS            result    policies
    ctrl/imu_data                   BE/VOL/KL1/D3/L20      BE/VOL/KL1/D3/L20      MATCHED   -
    logger/imu_reliable             REL/VOL/KL1/D3/L20     BE/VOL/KL1/D3/L20      REJECTED  reliability
    logger/imu_latched              REL/TL/KL1/D3/L20      BE/VOL/KL1/D3/L20      REJECTED  reliability,durability
    deadline_guard/imu_tight_dl     BE/VOL/KL1/D1/L20      BE/VOL/KL1/D3/L20      REJECTED  deadline
    liveliness_guard/imu_tight_lv   BE/VOL/KL1/D3/L10      BE/VOL/KL1/D3/L20      REJECTED  liveliness
    diagnostics/imu_loose           BE/VOL/KL1/D10/L100    BE/VOL/KL1/D3/L20      MATCHED   -

    [REJECTED] 'logger/imu_reliable' <- 'imu_drv/imu_data' on /imu/data
      reliability: requested RELIABLE, offered BEST_EFFORT - subscriber requests
      RELIABLE delivery but the publisher only offers BEST_EFFORT
      fix: set the subscription Reliability to BEST_EFFORT (matching the sensor
      publisher) or change the publisher to RELIABLE
    [REJECTED] 'logger/imu_latched' <- 'imu_drv/imu_data' on /imu/data
      reliability: requested RELIABLE, offered BEST_EFFORT - subscriber requests
      RELIABLE delivery but the publisher only offers BEST_EFFORT
      fix: set the subscription Reliability to BEST_EFFORT (matching the sensor
      publisher) or change the publisher to RELIABLE
      durability: requested TRANSIENT_LOCAL, offered VOLATILE - subscriber requests
      TRANSIENT_LOCAL history but the publisher is VOLATILE (it keeps no samples for
      late joiners)
      fix: make the publisher TRANSIENT_LOCAL (latched) or use VOLATILE on the
      subscription
    [REJECTED] 'deadline_guard/imu_tight_dl' <- 'imu_drv/imu_data' on /imu/data
      deadline: requested 1 ms, offered 3 ms - requested deadline 1 ms is tighter than
      the offered deadline (3 ms)
      fix: relax the requested deadline to >= 3 ms or tighten the publisher deadline to
      <= 1 ms
    [REJECTED] 'liveliness_guard/imu_tight_lv' <- 'imu_drv/imu_data' on /imu/data
      liveliness: requested 10 ms, offered 20 ms - requested liveliness lease 10 ms is
      tighter than the offered lease (20 ms)
      fix: relax the requested liveliness to >= 20 ms or shorten the publisher lease to
      <= 10 ms

    measured over 1001 ticks    : imu_data rx=1000  imu_reliable rx=0  imu_latched rx=0  imu_tight_dl rx=0  imu_tight_lv rx=0  imu_loose rx=1000
    diagnosis                  : WARN (top rule QOS_INCOMPATIBLE 85.0)
      #1 QOS_INCOMPATIBLE     WARN      85.0  rxo_match
         evidence: 4 endpoint link(s) rejected with 5 RxO policy violation(s)
         action  : align subscriber Reliability/Durability/Deadline/Liveliness with the
         offered QoS (ros2 topic info -v) or change the publisher

==============================================================================
[5] S3 - Late-joining subscribers: TRANSIENT_LOCAL delivers the retained state, VOLATILE misses it
==============================================================================
    timeline                   : t=0 boot /e_stop + /robot_config, 5 /diagnostics events (t=10..50); t=200 /e_stop ENGAGED
                                 (latched); t=500 six late joiners; t=1500 /e_stop released (latched)
    early subscriber (TL)      : rx 3  seq [0, 1, 2]  at t=[1, 201, 1501]  engaged=[False, True, False]
    late joiner                    topic          requested QoS         at 1000 ms  final rx  seqs        first sample
    estop_late_latched             /e_stop        REL/TL/KL1/Dinf/Linf            1         2  [1, 2]       t=501 seq=1 engaged=True
    estop_late_volatile            /e_stop        REL/VOL/KL1/Dinf/Linf           0         1  [2]          t=1501 seq=2 engaged=False
    config_late_latched            /robot_config  REL/TL/KL1/Dinf/Linf            1         1  [0]          t=501 seq=0 period=1 ms
    config_late_volatile           /robot_config  REL/VOL/KL1/Dinf/Linf           0         0  []           never
    diag_late_tl_depth3            /diagnostics   REL/TL/KL3/Dinf/Linf            3         3  [2, 3, 4]    t=501 seq=2
    diag_late_tl_depth1            /diagnostics   REL/TL/KL1/Dinf/Linf            3         3  [4]          t=501 seq=4
    retained history           : /e_stop depth 1 -> 1 held; /diagnostics depth 3 -> 3 held (seqs [2, 3, 4])
    diagnosis                  : WARN (top rule LATE_JOIN_STALE 50.0)
      #1 LATE_JOIN_STALE      WARN      50.0  durability
         evidence: late joiner missed 1 latched state transition(s); 2 retained sample(s)
         delivered with TRANSIENT_LOCAL
         action  : make the state topic TRANSIENT_LOCAL (latched) and subscribe with
         TRANSIENT_LOCAL so late joiners receive the last state immediately

==============================================================================
[6] S4 - Lossy, jittery link: RELIABLE + KEEP_LAST vs BEST_EFFORT + KEEP_LAST(1) trade-off
==============================================================================
    link                       : base 1 ms + uniform jitter 0..3 ms, drop 15 %/attempt, RELIABLE retry after 2 ms x3, seed 20261224
    stream                     : /imu/data 1 kHz x 3001 ticks, deadline 5 ms, liveliness 100 ms, consumer callback 0 ms
    config                        delivery%  loss%  lost_n  overwrite%  retry  dl_miss  transit_p99  age_mean  age_p99  age_max  fresh<=2ms  cb_gap_max
    RELIABLE + KEEP_LAST(1)          49.55   0.00       0       50.32    498       22          8.0      2.69      5.0        7        41.2           9
    RELIABLE + KEEP_LAST(10)         99.87   0.00       0        0.00    498       22          8.0      3.37      8.0       10        24.3           9
    BEST_EFFORT + KEEP_LAST(1)       61.21  14.03     421       24.73      0        1          4.0      2.18      4.0        4        61.6           6
    reading                    : RELIABLE+KEEP_LAST(10) delivers 99.87 % (lost 0, overwrites 0.00 %) with age p99 8.0 ms;
                                 RELIABLE+KEEP_LAST(1) overwrites 50.32 % at the reader when a retransmission releases a
                                 burst of held samples; BEST_EFFORT+KEEP_LAST(1) loses 14.03 % on the wire but has the lowest
                                 age p99 (4.0 ms).
    ordering cost              : ordered RELIABLE delivery holds later samples while a gap is retransmitted -> 22 deadline
                                 misses (max callback gap 9 ms) vs 1 on BEST_EFFORT (max gap 6 ms).
    diagnosis                  : WARN (top rule DEADLINE_MISS 62.6)
      #1 DEADLINE_MISS        WARN      62.6  /imu/data
         evidence: 1 deadline miss(es), worst gap 6 ms vs deadline 5 ms (1.2x)
         action  : check the publisher rate and the executor: split callback groups / move
         blocking work off the control executor
      #2 PACKET_LOSS          WARN      61.0  link
         evidence: 14.0% of samples lost, delivery 61.2%, age p99 4.0 ms
         action  : use RELIABLE + KEEP_LAST(depth) on the stream or fix the link (EMI, load,
         termination)

==============================================================================
[7] S5 - Deadline violation and Liveliness expiry: publisher stall -> automatic latched E-Stop
==============================================================================
    setup                      : /imu/data 1 kHz BEST_EFFORT, deadline 3 ms, liveliness lease 20 ms -> safety_sup hooks
    injected script            : 4 ms gap at t=600..603, 10 ms outage at 800..809, publisher stop at 1200..1499, resume 1500,
                                 operator reset 1700
    deadline misses            : 3 -> t=603 (last_rx 600, gap 4 ms), t=803 (last_rx 800, gap 11 ms), t=1203 (last_rx 1200, gap 301 ms)
    nominal window 0..599      : 0 deadline misses
    liveliness                 : last publish 1199 ms -> LIVELINESS_LOST at 1219 ms (lease 20 ms), regained at 1500 ms
    fail-safe reaction         : E-Stop published 1219 ms (same tick as expiry), received by drive_fw 1220 ms (+1 ms),
                                 zero-torque cmd 1221 ms (+2 ms from expiry)
    E-Stop latch               : engaged=True latched=True reason=liveliness_lost:/imu/data; latch holds while /imu/data resumes at 1500 ms
    recovery                   : liveliness regained 1500 ms; manual reset received 1701 ms -> drive_fw torque enabled again
    torque while latched       : 480 zero-torque commands in [1221, 1700] ms, all zero = True; torque resumes at 1702 ms (next 1 kHz tick after the 1701 reset callback)
    diagnosis                  : CRITICAL (top rule DEADLINE_MISS 82.0)
      #1 DEADLINE_MISS        CRITICAL  82.0  /imu/data
         evidence: 3 deadline miss(es), worst gap 301 ms vs deadline 3 ms (100.3x)
         action  : check the publisher rate and the executor: split callback groups / move
         blocking work off the control executor
      #2 LIVELINESS_EXPIRED   WARN      74.0  publisher lease
         evidence: publisher lease expired 1x -> latched E-Stop in 2 ms
         action  : keep the latched E-Stop, find the stalled publisher (heartbeat / watchdog)
         and require a manual reset after recovery

==============================================================================
[8] S6 - Slow callback (25 ms) head-of-line blocking: single-threaded vs isolated callback groups
==============================================================================
    setup                      : diag timer every 100 ms with a 25 ms callback in the same node graph as the 1 kHz control loop
    simulation                 : 2000 ticks (0..1999 ms), 19 slow diag callbacks, 1 ms link, no loss
    config                    executor  callback groups        ctrl_fires  max_delay  delayed  missed_ticks  max_period  imu_fires  cmd_max_gap  cmd_dl_miss  diag_fires
    A single-threaded         single    1 exclusive group             1544         24       19           456          25       1544           25          19          19
    B multi, one group        multi     1 exclusive group             1544         24       19           456          25       1544           25          19          19
    C multi, split groups     multi     control + diag groups         2000          0        0             0           1       2000            1           0          19

    diagnosis                  : CRITICAL (top rule HOL_BLOCKING 95.0)
      #1 HOL_BLOCKING         CRITICAL  95.0  executor
         evidence: slow callback 25 ms delayed the 1 kHz loop by 24 ms (456 missed ticks,
         executor=single-threaded)
         action  : put the slow work in its own callback group and run a
         MultiThreadedExecutor, or move it into a separate node / process
      #2 DEADLINE_MISS        CRITICAL  90.0  /cmd_torque
         evidence: 19 deadline miss(es), worst gap 25 ms vs deadline 2 ms (12.5x)
         action  : check the publisher rate and the executor: split callback groups / move
         blocking work off the control executor
    isolated fix (config C)    : OK - separate callback group + MultiThreadedExecutor: 0 ms jitter, 0 missed ticks

==============================================================================
[9] FSE / FAE field summary - QoS and loop-health diagnosis across all scenarios
==============================================================================
    ID   verdict   top finding            score  headline
    S1   OK        HEALTHY                   0.0  nominal 1 kHz loop: 9/9 QoS links matched, 0 deadline misse...
    S2   WARN      QOS_INCOMPATIBLE         85.0  4 endpoint link(s) rejected with 5 RxO policy violation(s)
    S3   WARN      LATE_JOIN_STALE          50.0  late joiner missed 1 latched state transition(s); 2 retaine...
    S4   WARN      DEADLINE_MISS            62.6  1 deadline miss(es), worst gap 6 ms vs deadline 5 ms (1.2x)
    S5   CRITICAL  DEADLINE_MISS            82.0  3 deadline miss(es), worst gap 301 ms vs deadline 3 ms (100...
    S6   CRITICAL  HOL_BLOCKING             95.0  slow callback 25 ms delayed the 1 kHz loop by 24 ms (456 mi...

    playbook (top finding -> first field check):
      QOS_INCOMPATIBLE -> `ros2 topic info -v`: align Reliability/Durability/Deadline/Liveliness (RxO)
      LATE_JOIN_STALE  -> make the state topic TRANSIENT_LOCAL so late joiners get /e_stop, /robot_config
      PACKET_LOSS      -> RELIABLE + KEEP_LAST(depth) on the stream, or check EMI / load
      DEADLINE_MISS    -> publisher rate + executor starvation (`ros2 topic hz`, callback timing)
      LIVELINESS_LOST  -> publisher heartbeat/watchdog; keep the latched E-Stop until manual reset
      HOL_BLOCKING     -> own callback group + MultiThreadedExecutor, or a separate node / process

    total verification checks  : 181

    ALL ASSERTIONS PASSED

==============================================================================
End of report
==============================================================================
```

---

## What Is Checked

Every check calls `check(condition, message)`, which counts the verification
step and raises `AssertionError` on failure (181 checks in total):

* **Section [1] QoS matrix.** Reliability 2x2 (1 rejection, policy tag
  `reliability`), durability 2x2 (1 rejection, `durability`), deadline 5 cases
  (infinite offer fails finite request, 10 ms offer fails 5 ms request),
  liveliness 5 cases (infinite lease fails finite request, 50 ms lease fails
  20 ms request), history 2x2 (no rule), 6x6 named profile total = 36,
  `short()` strings, invalid profiles (`depth=0`, `deadline_ms=0`,
  `liveliness_ms=0`) raise `ValueError`.
* **Section [2] typed broker.** Unknown topic, wrong publish class, wrong
  subscription class and wrong advertise class raise `TopicTypeError` with a
  message naming the type; a TRANSIENT_LOCAL subscription plus a late
  VOLATILE publisher is rejected (durability) while a late TRANSIENT_LOCAL
  publisher matches; echo round trip delivers the identical message at tick 1.
* **S1 nominal.** 9 matched / 0 rejected; every 1 kHz subscription gets 2000
  (cmd, imu) or 1999 (joint_states) samples with 0 loss, 0 duplicates, 0
  history overwrites, 0 deadline misses and 1 ms cadence; the 10 Hz
  `/diagnostics` gets 19 of 20 published samples inside the window; both
  timers fire 2001 times with 0 ms start delay and a 1.000 ms mean period;
  the plant stays inside the 0.1 rad target envelope; diagnosis `OK`.
* **S2 incompatibility.** Exactly 2 matched, 4 rejected, 5 violations with
  the expected policy tags; only the 2 compatible subscriptions attach to the
  publisher; they receive 1000/1000 samples and 1000 callbacks while the
  rejected subscriptions receive 0; publisher sent 1001 samples; every
  violation has a detail and a fix; diagnosis `QOS_INCOMPATIBLE` WARN.
* **S3 late join.** Early subscriber timeline `[0, 1, 2]` at
  `[1, 201, 1501]`; TRANSIENT_LOCAL late joiner has 1 sample at t=1000 and
  `[1, 2]` at the end with first sample `seq=1, engaged=True, latched=True`
  at t=501; the VOLATILE late joiner has 0 at t=1000, only `[2]`
  (release, `engaged=False`) at the end and never sees the engaged state;
  `/robot_config` delivered to the TRANSIENT_LOCAL joiner with the payload
  intact and never to the VOLATILE one; retained depth semantics (depth 3 ->
  `[2, 3, 4]`, depth 1 -> `[4]` with 2 history drops); retained delivery
  latency 1 ms; diagnosis `LATE_JOIN_STALE` WARN.
* **S4 lossy link.** Every configuration publishes 3001 samples; BEST_EFFORT
  loses > 10 % (421 lost, 14.03 %) and delivers < 90 %; RELIABLE reports 0
  samples lost after retries and RELIABLE + KEEP_LAST(10) delivers > 99.5 %;
  deeper history delivers more samples than depth 1 and more than
  BEST_EFFORT; BEST_EFFORT has the lower age p99 (4.0 vs 8.0 ms); depth 1
  overwrites more history than depth 10 (which overwrites none); 498
  retransmissions on both RELIABLE configurations and 0 for BEST_EFFORT;
  ordered RELIABLE recovery causes at least as many 5 ms deadline misses as
  BEST_EFFORT (22 vs 1); worst callback gap stays within 10 ms.
* **S5 deadline and liveliness.** Deadline misses exactly at 603, 803, 1203
  with gaps 4, 11, 301 ms and the 3 ms deadline attached to each; 0 misses in
  the nominal window 0..599; one liveliness loss at 1219 ms (last publish
  1199 + lease 20) and regain at 1500 ms; E-Stop published at 1219, received
  at 1220, zero-torque command at 1221 (+2 ms); E-Stop engaged and latched
  with the liveliness reason; manual reset received at 1701 and torque
  resumes at 1702; all 480 control ticks in [1221, 1700] command zero torque;
  1487 samples received (1488 published, last arrival at 1801); control timer
  unaffected; diagnosis CRITICAL with `DEADLINE_MISS` first and
  `LIVELINESS_EXPIRED` WARN because the fail-safe latched within 2 ms.
* **S6 head-of-line blocking.** 19 slow callbacks in every configuration;
  single-threaded: 24 ms max delay on 19 fires, 456 missed ticks (24 per slow
  callback), 25 ms max period, imu timer stalls identically, `/cmd_torque`
  gap 25 ms -> 19 deadline misses; multi-threaded with one callback group is
  identical to single-threaded; multi-threaded with split callback groups:
  2000/2000 control and imu fires, 0 ms delay, 0 missed ticks, 1 ms period,
  1 ms `/cmd_torque` gap and 0 deadline misses; diagnosis switches from
  `HOL_BLOCKING` CRITICAL to `OK`.

---

## Limitations and Next Steps

* **Tick granularity is 1 ms.** A recovery burst released in the same tick
  fills a `KEEP_LAST(1)` reader cache with several samples before the
  executor runs, so the reader keeps only the newest (50.32 % overwritten in
  S4). On a real host the callback could drain between individual packets
  inside the same millisecond, lowering the overwrite share; the model
  deliberately shows the cache depth requirement under the worst-case burst.
* **Simplified DDS transport.** There is no RTPS heartbeat / ACKNACK
  negotiation, no writer-side history depth blocking, no fragmentation and no
  multicast discovery; RELIABLE retransmission is a fixed-interval retry
  (`retransmit_ms`) rather than an ack-driven exchange. Latency is one
  base-plus-jitter hop per publish with no queueing, so the numbers isolate
  QoS and executor effects rather than link-layer contention.
* **Callback groups are mutually exclusive only.** Reentrant callback groups
  (parallel callbacks of the same group) and executor priority or
  time-budgeted executors are not modelled; the `multi` mode gives each
  mutually exclusive group its own worker, which is the setting that matters
  for the head-of-line case in S6.
* **Liveliness is AUTOMATIC only.** `MANUAL_BY_TOPIC` (`assert_liveliness()`)
  is defined in the enum but every publisher renews its lease by publishing;
  the lease expiry is evaluated from the writer's last publish time, without
  the reader-side heartbeat delay of a real RTPS implementation.
* **Deadline is evaluated at the subscription** (`last_rx + deadline`), one
  event per gap; offered deadline on the writer is used only by RxO matching.
* **Diagnosis is threshold-scored.** Rule scores are relative priorities and
  the severity cut-offs (for example a deadline miss is CRITICAL when the
  worst gap exceeds 3x the deadline) are explicit heuristics, not a calibrated
  failure probability.
* **Next steps** - add RTPS heartbeat/ACKNACK and writer history depth,
  reentrant callback groups, a ROS 2 `qos_overrides` / `ros2 topic info -v`
  text parser to diff a live graph against the expected profiles, and feed
  the diagnosis findings into the Day 6 safety interlock as structured
  diagnostics messages.

---

## References

* ROS 2 Documentation, "About QoS settings" and "Quality of Service
  policies" - Reliability, Durability, History, Deadline, Liveliness and the
  Request-vs-Offer compatibility table implemented in `check_compatibility()`.
* OMG DDS Specification 1.4 (formal/2015-04-10) - section 2.2.2.4.2.6 QoS
  policies (RELIABILITY, DURABILITY, HISTORY, DEADLINE, LIVELINESS,
  LIVELINESS_DURATION) and section 2.2.3 statuses REQUESTED_DEADLINE_MISSED
  and LIVELINESS_LOST.
* rclcpp / rclpy `Executor`, `MultiThreadedExecutor` and
  `CallbackGroup` (MutuallyExclusive / Reentrant) documentation.
* ROS 2 Design, "Executors" (ros2/design, `executors.md`) - starvation and
  head-of-line blocking by long callbacks in one mutually exclusive group.
* ROS 2 Tutorials, "Understanding QoS settings" and `ros2 topic info -v` /
  `ros2 topic hz` - the field commands cited in the diagnosis actions.
* Steel, D. & Vinoski, S., "QoS for Distributed Object Computing",
  *Queue* 4(3), 2006 - the Request-vs-Offer model and the trade-off between
  reliability, timeliness and resource use.
