# Actuator Fault Detection, I²t Thermal Derating and Safety Interlock FSM

**Date:** 2026-12-22
**Topic:** Field-commissioning diagnostics for a 48 V humanoid joint actuator — PMSM/BLDC electrical and first-order thermal model with an I²t accumulator, multi-channel fault detection with millisecond debouncing (over-current peak / sustained, DC-bus over- and under-voltage, thermal warning and trip, encoder jump and freeze plausibility, communication watchdog), a linear torque-derating curve, and a safety interlock state machine (`INIT → READY → ACTIVE → DERATED → FAULT_LATCHED → E_STOP`) with explicit recovery conditions.
**Language:** Python 3 (standard library only — `math`, `random`, `dataclasses`, `enum`, `collections`, `typing`)
**Files:** [`actuator_diagnostics.py`](./actuator_diagnostics.py)

---

## Overview

Days 1–5 built the motion layer: balance (ZMP/LIPM), arm kinematics, attitude
estimation, leg dynamics and torque control, and the gait phase state machine.
This day builds the layer that watches that motion from the *drive side*: the
**fault detection, thermal protection and safety interlock** that every real
servo drive in a humanoid carries in front of its control loops.

A humanoid joint actuator is a 48 V three-phase PMSM/BLDC drive with a
field-oriented current loop. The module models it end to end:

* **Electrical / torque chain** — q-axis current `i_q` produces torque
  `τ = K_t i_q`; the drive is limited to `75 A` peak (`33.75 N·m`); the q-axis
  voltage is `v_q = R_phase i_q + K_e ω`, which caps the achievable current at
  speed through the SVPWM envelope `V_bus/√3`; and the DC bus is a source with
  output resistance (`V_oc = 48 V`, `R_src = 0.06 Ω`) so the bus sags under
  load and rises under regeneration.
* **Thermal chain** — copper loss `P_cu = R_eq i_q²` heats the winding through
  a first-order model `C_th dT_w/dt = P_cu − (T_w − T_amb)/R_th`
  (`τ_th = R_th C_th = 18 s`, `T_amb = 25 °C`), and an I²t accumulator tracks
  the cumulative copper energy `E = ∫ i_q² dt`. The adiabatic estimate
  `T_amb + R_eq E / C_th` is a strict upper bound on `T_w` and is asserted at
  every tick.
* **Protection chain** — eight fault channels, each debounced on a 1 kHz
  stream: instantaneous peak over-current (110 A / 2 ms), sustained
  over-current (70 A / 20 ms), DC-bus over-voltage (58 V / 5 ms) and
  under-voltage (36 V / 10 ms), thermal trip (110 °C / 20 ms) with a thermal
  warning at 85 °C that starts the derating, encoder jump (increment residual
  0.02 rad / 2 ms) and encoder freeze (count static while the back-EMF says
  the rotor turns faster than 1 rad/s / 10 ms), and the host-heartbeat
  watchdog (20 ms).
* **Safety interlock FSM** — `INIT → READY → ACTIVE → DERATED →
  FAULT_LATCHED → E_STOP`. The torque limit derates linearly from 100 % at
  85 °C to 25 % at 110 °C; both `FAULT_LATCHED` and `E_STOP` command zero
  torque immediately and latch; the only way out is `clear_fault()`, which
  verifies every recovery condition (cause cleared and quiet for 100 ms,
  E-stop released, encoder re-plausible or re-zeroed, `T_w < 83 °C`, bus
  inside its 37–57 V window) and returns to `READY` — never directly to
  `ACTIVE`.

| # | component | what it does | verified by |
|---|---|---|---|
| 1 | `JointActuatorPlant` | mechanics with holding brake, exact-exponential first-order thermal model, I²t and excess-I²t accumulators, adiabatic bound | RC step response vs closed form (`1.45e-11 K`), derating table, adiabatic bound at every tick |
| 2 | `Debouncer` | confirm-window debouncer with preserved onset time | boundary sweep: pulse width `W` rejected, `W+1` trips at exactly `W` ms for `W` = 2/5/10/20 ms |
| 3 | `EncoderPlausibility` | increment-residual jump observer + back-EMF freeze check + 5 ms velocity estimate | glitch rejection, persistent offset jump, freeze latency, residual margin |
| 4 | `Diagnostics` | 8 debounced fault channels, thermal warn, watchdog | every channel tripped at its exact confirm latency; rejected pulses leave 0 latched faults |
| 5 | `SafetySupervisor` | interlock FSM, derated torque authority, `clear_fault()` recovery logic | 8 commissioning scenarios, state sequences, rejection reasons |
| 6 | `run_scenario` / `ScenarioSpec` | 1 kHz simulation harness with fault injection | deterministic (fixed seeds), byte-identical output on re-runs |

### Headline results (all measured by the program)

| what | result |
|---|---|
| ratings | `K_t = K_e = 0.45`, `R_eq = 0.08 Ω`, peak `33.75 N·m` (`75 A`), continuous `18.37 N·m` (`I_cont = 40.82 A`), `τ_th = 18.0 s`, `T_warn = 85 °C`, `T_trip = 110 °C`, `42,500 A²·s` adiabatic trip energy |
| thermal model | 45 A step: `P_cu = 162.0 W`, `ΔT_ss = 72.90 K`, `T_ss = 97.90 °C`; discrete vs closed-form max error `1.45e-11 K` over 60 s |
| derating curve | `k(85) = 1.000`, `k(90) = 0.850`, `k(95) = 0.700`, `k(100) = 0.550`, `k(105) = 0.400`, `k(110) = 0.250` (slope `−0.0300 /K`) |
| debouncer sweep | confirm 2 / 5 / 10 / 20 ms: a pulse of exactly the window is rejected, window + 1 ms trips at exactly the window after its onset |
| **S1 nominal walking (60 s)** | `INIT → READY` at 50 ms, `READY → ACTIVE` at 51 ms; `I_rms = 25.42 A`, `I_peak = 37.58 A` (92.0 % of `I_cont`); `T_w` max **47.62 °C**, final 47.226 °C (analytic 47.425 °C); `V_bus` min 47.495 V; encoder speed error 0.458 rad/s max / 0.165 RMS; **0 faults, 0 false alarms**, derating never active |
| **S2 gradual over-heat (90 s)** | `T_warn` crossing **24.395 s** (analytic 24.759 s); `DERATED` at 24,485 ms; the limit starts binding at 32,296 ms and clips **33.7 %** of derated ticks; equilibrium **T\* = 96.143 °C**, `τ_lim = 22.47 N·m` (mean loss 158.10 W = cooling); simulated last-second mean 96.139 °C (`|Δ| = 0.004 K`); peak 96.384 °C — **never trips** |
| **S3 thermal trip + recovery** | cooling lost at 600 ms → `DERATED` at 10,301 ms → `THERMAL_TRIP` onset 19,861 ms, latch **19,881 ms** (latency 20 ms) at 110.131 °C; brake standstill 1 ms later; `clear_fault` rejected at 22,000 ms (105.53 °C, `temperature_above_recovery_limit`), accepted at 29,000 ms (79.58 °C, RC decay matches) → `READY` → `ACTIVE` 29,001 ms |
| **S4 over-current** | 140 A peak spike: 2 ms **rejected**, 3 ms trips `OC_PEAK` at 1,502 ms (**latency 2 ms**); 80 A sustained: 15 ms **rejected**, 25 ms trips `OC_SUSTAINED` at 2,020 ms (**latency 20 ms**); recovery dwell boundary: 76 ms / 99 ms rejected, **100 ms accepted** |
| **S5 encoder plausibility** | single-sample +0.45 rad glitch (residual 0.478 rad) **rejected**, trusted state untouched; persistent +0.45 rad offset trips `ENC_JUMP` in **2 ms**; freeze trips `ENC_FREEZE` in **10 ms** (count 8324 frozen at 11.96 rad/s, 26.0 A); both need a maintenance resync + 100 ms quiet before `clear_fault` succeeds |
| **S6 DC bus** | UV: 5 ms dip to 30 V **rejected**, 30 ms sag to 33 V trips at **10 ms** (V_bus 32.64 V); 36.6 V held after the sag is outside the 37 V recovery window (`bus_voltage_out_of_window`). OV: 2 ms surge to 62 V **rejected**, 8 ms trips at **5 ms** (61.81 V) |
| **S7 E-stop** | asserted at 1500 ms → `E_STOP` at the **same tick** (no debounce), zero torque, brake standstill 4 ms later; `clear_fault` rejected while engaged and for the 100 ms dwell; accepted at 1700 ms → `READY` → `ACTIVE` 1701 ms; no direct `E_STOP → ACTIVE` transition |
| **S8 watchdog** | frames every 5 ms, host stops after the 995 ms frame → `COMM_TIMEOUT` at **1015 ms** (20 ms timeout); `clear_fault` rejected at 1040/1120 ms, accepted at 1130 ms → `READY` → `ACTIVE` 1131 ms |

---

## Physical AI & Humanoid Relevance

* **The drive is the last line of defence.** A humanoid joint runs a current
  loop at ~1 kHz in front of the motion controller. Over-current, DC-bus
  excursions, winding over-temperature and encoder loss are all detected at
  that level because the motion controller is too slow (and, after a fault,
  too trusting) to react in milliseconds.
* **Field commissioning is mostly diagnostics.** An FSE / FAE bringing up a
  joint checks the same things these scenarios check: what trips the drive,
  how long the confirmation takes, whether a single noisy sample can stop the
  robot, what the safe state is, and what has to be true before the robot is
  allowed to move again.
* **I²t and first-order thermal protection.** Winding insulation life is
  driven by temperature, and the winding temperature is not measured directly
  in most joints — it is reconstructed from the current through a thermal
  replica (`IEC 60255-8/149`). The module shows both the first-order thermal
  model and the raw I²t energy and proves the adiabatic bound
  (`T_w ≤ T_amb + R_eq E / C_th`) at every tick.
* **Derating beats tripping.** Instead of stopping the robot the moment the
  winding gets warm, a servo drive reduces its torque limit linearly between
  `T_warn` and `T_trip`. Scenario 2 solves the resulting fixed point
  analytically (`T* = 96.14 °C`, `τ_lim = 22.47 N·m`) and the 90 s simulation
  settles within 0.004 K of it — the robot keeps moving at a reduced torque
  instead of tripping, which is exactly what thermal protection should buy.
* **Debounce is a safety parameter.** A single 1 ms sample must never stop
  the robot, but a real fault must stop it within milliseconds. Every channel
  is therefore specified as *(threshold, confirm window)* and the report
  measures the trip latency of each one: 2 ms for the peak over-current and
  encoder jump, 5 ms for over-voltage, 10 ms for under-voltage and encoder
  freeze, 20 ms for sustained over-current and thermal trip.
* **Recovery is a state machine, not a reset.** After a protective stop the
  drive must prove the cause is gone: a 100 ms fault-free dwell, the E-stop
  released, the bus inside its hysteresis window, the winding cool enough and
  the encoder re-plausible (a jump or freeze requires maintenance re-zeroing).
  And the drive returns to `READY`, never straight to `ACTIVE`: the host must
  re-assert enable, which keeps a latched fault from turning into an automatic
  restart.

---

## Mathematical Formulation

### 1. Electrical and torque chain, DC bus, voltage envelope

```
τ      = K_t i_q                  K_t = 0.45 N·m/A,  |i_q| ≤ 75 A  ->  τ_peak = 33.75 N·m
P_cu   = R_eq i_q²                R_eq = 1.5 R_phase = 0.08 Ω  (R_phase = 0.0533 Ω)
v_q    = R_phase i_q + K_e ω      K_e = 0.45 V·s/rad
|v_q| ≤ V_bus / √3                SVPWM phase-voltage ceiling
```

The voltage envelope gives the torque the drive can still push at speed ω:

```
i_avail(V_bus, ω) = (V_bus/√3 − K_e |ω|) / R_phase
τ_ceiling         = K_t · min(I_peak_limit, max(0, i_avail))
```

| `V_bus` | max speed at 45 A | max speed at 75 A |
|---|---|---|
| 48 V | 56.25 rad/s | 52.70 rad/s |
| 36 V (UV threshold) | 40.85 rad/s | 37.30 rad/s |
| 33 V | 37.01 rad/s | 33.45 rad/s |

The DC bus is a source of open-circuit voltage `V_oc` behind a resistance
`R_src = 0.06 Ω`; with `P_dc = K_t i_q ω + R_eq i_q²` (motoring positive,
regeneration negative) and `V_bus = V_oc − R_src P_dc / V_bus`:

```
V_bus = ( V_oc + √(V_oc² − 4 R_src P_dc) ) / 2
```

At 45 A and 10 rad/s the bus drops 0.460 V (47.540 V); at −45 A and 25 rad/s
it rises 0.427 V (48.427 V).

### 2. First-order thermal model and I²t energy

```
C_th dT_w/dt = R_eq i_q² − (T_w − T_amb) / R_th
τ_th = R_th C_th = 0.45 K/W · 40 J/K = 18.0 s
T_w(t) = T_amb + R_th R_eq I² (1 − e^(−t/τ_th))     step current I
```

The plant integrates the model with the exact exponential step of a
zero-order-held loss, so a 45 A step matches the closed form to `1.45e-11 K`
at 1/9/18/36/60 s (`T_ss = 25 + 72.90 = 97.90 °C`, `T(τ) = 71.08 °C`).

The continuous current rating is the current whose steady state is `T_warn`:

```
I_cont = √( (T_warn − T_amb) / (R_eq R_th) ) = √(60 / 0.036) = 40.82 A   ->  τ_cont = 18.37 N·m
```

Two I²t accumulators run alongside the thermal model:

```
E(t)        = ∫ i_q² dt                       cumulative copper energy [A²·s]
E_excess(t) = ∫ max(0, i_q² − I_cont²) dt     overload exposure above the continuous rating
E_trip      = C_th (T_trip − T_amb) / R_eq = 42,500 A²·s   (adiabatic trip energy)
T_adiab(t)  = T_amb + R_eq E(t) / C_th        strict upper bound on T_w(t)
```

Because cooling always removes heat, `T_w ≤ T_adiab` holds at every tick and
is asserted in the simulation. In the 60 s nominal run `E = 38,728 A²·s`
(91 % of the adiabatic trip energy) while the actual winding stays at 47 °C —
the illustration of why I²t energy alone over-estimates temperature and the
first-order model is needed.

### 3. Linear torque derating and its equilibrium

The torque limit is `τ_lim(T_w) = τ_peak · k(T_w)` with

```
k(T_w) = 1                                              T_w ≤ T_warn = 85 °C
k(T_w) = 1 − (1 − k_min)(T_w − T_warn)/(T_trip − T_warn) 85 < T_w < 110 °C,  k_min = 0.25
k(T_w) = k_min                                          T_w ≥ T_trip = 110 °C
```

| `T_w` [°C] | 85 | 90 | 95 | 100 | 105 | 110 |
|---|---|---|---|---|---|---|
| `k` | 1.000 | 0.850 | 0.700 | 0.550 | 0.400 | 0.250 |
| `τ_lim` [N·m] | 33.75 | 28.69 | 23.62 | 18.56 | 13.50 | 8.44 |

When a torque demand exceeds the limit, the delivered torque is the limit and
the coil current (and therefore the heating) falls. A thermal equilibrium
solves

```
mean_over_period( R_eq · (min(τ_dem(t), τ_lim(T*)) / K_t)² ) = (T* − T_amb) / R_th
```

The module finds `T*` by bisection over `[T_warn, T_trip]` (Scenario 2:
`T* = 96.14 °C`, `k = 0.6657`, `τ_lim = 22.47 N·m`) and asserts that the
90 s simulation settles to that fixed point.

### 4. Debounced fault channels

Each channel is a raw boolean condition on the 1 kHz measurement stream fed
through a confirm-window debouncer (`Debouncer`): the condition must still be
present `confirm_ms` after its first sample (`onset`) to set the debounced
output, and the debounced rise is timestamped at `onset + confirm_ms`.
A pulse of width `W ≤ confirm` is therefore rejected; `W = confirm + 1`
trips with latency exactly `confirm`.

| fault | raw condition | threshold | confirm | S1–S8 latency measured |
|---|---|---|---|---|
| `OC_PEAK` | `|i_q| > I_oc_peak` | 110 A | 2 ms | 2 ms (S4A) |
| `OC_SUSTAINED` | `|i_q| > I_oc_sustained` | 70 A | 20 ms | 20 ms (S4B) |
| `OV` | `V_bus > V_ov` | 58 V | 5 ms | 5 ms (S6B) |
| `UV` | `V_bus < V_uv` | 36 V | 10 ms | 10 ms (S6A) |
| `THERMAL_TRIP` | `T_w > T_trip` | 110 °C | 20 ms | 20 ms (S3) |
| thermal warn | `T_w > T_warn` | 85 °C | 10 ms | 10 ms (S2 entry) |
| `ENC_JUMP` | residual `|Δθ − ω̂ dt| > 0.02 rad` | 0.02 rad | 2 ms | 2 ms (S5A) |
| `ENC_FREEZE` | count static, `|i_q| > 5 A`, `|ω_emf| > 1 rad/s` | — | 10 ms | 10 ms (S5B) |
| `COMM_TIMEOUT` | heartbeat age `≥ 20 ms` | 20 ms | 0 ms | 20 ms after last frame (S8) |

### 5. Encoder plausibility: residual jump observer and back-EMF freeze check

**Jump.** The observer keeps a *trusted* position `θ_trust` and a trusted speed
`ω̂` (5 ms differencing window on accepted samples). Each sample is predicted
as `θ_trust + ω̂ dt` and its residual `r = θ_meas − θ_pred` is compared with
`0.02 rad` (≈ 13 encoder counts at 4096 CPR, about ten times the worst normal
prediction error of `1.8e-3 rad`):

* `|r| ≤ 0.02 rad` → the sample is accepted, `θ_trust` and `ω̂` are updated;
* `|r| > 0.02 rad` → the sample is **suspect** and is *not* accepted into the
  trusted state; the suspect condition must persist for `2 ms` to raise
  `ENC_JUMP`.

A single-sample glitch therefore produces one residual spike and is rejected
without polluting the trusted state (the next sample returns inside the
threshold and clears the suspect flag), while a persistent offset jump keeps
the residual outside the threshold and is confirmed 2 ms after it appears.

**Freeze.** The drive knows the q-axis voltage it applies, so

```
ω_emf = (v_q − R_phase i_q) / K_e
```

is an independent speed estimate from the winding back-EMF. `ENC_FREEZE` is
raised when, for 10 ms, the encoder count does not change while the drive is
pushing current (`|i_q| > 5 A`) and the back-EMF says the rotor turns faster
than `1 rad/s`. A mechanically blocked joint (stall) has no back-EMF and is
therefore not misreported as a sensor fault.

### 6. Safety interlock state machine

```
INIT ──(healthy for 50 ms)──▶ READY ──(enable & healthy)──▶ ACTIVE ◀──(T_w < T_warn − 2 K)── DERATED
  │                              │                             │                                  │
  │                              │                             └────(thermal warn confirmed)────▶┘
  │                              │                             │
  └──────────── fault trip ──────┴──── fault trip ─────▶ FAULT_LATCHED ◀── fault trip (any state)
                                                         │
   E-stop line asserted (any state, same tick) ───────▶ E_STOP
                                                         │
                          clear_fault() when all recovery conditions hold ──▶ READY ──(enable)──▶ ACTIVE
```

* `INIT → READY` after `res.healthy` has held for `init_hold_ms = 50 ms`:
  bus inside `[37 V, 57 V]`, watchdog alive, no debounced fault, `T_w < 85 °C`,
  encoder plausible, `|i_q| ≤ 70 A`.
* `ACTIVE → DERATED` on the confirmed thermal warning; `DERATED → ACTIVE`
  only below `T_warn − 2 K` (hysteresis).
* Torque authority: in `ACTIVE`/`DERATED`, `τ_out = clamp(τ_demand, ±τ_lim)`
  with `τ_lim = min(τ_peak k(T_w), τ_ceiling(V_bus, ω̂))`; in every other state
  `τ_out = 0` and the normally-closed holding brake engages.
* `FAULT_LATCHED` and `E_STOP` are latched. Only `clear_fault(sample)` leaves
  them, and only if **every** check passes (it returns `(ok, reason)`):

| # | recovery condition | rejection reason if it fails |
|---|---|---|
| 1 | state is `FAULT_LATCHED` or `E_STOP` | `no_latched_fault` |
| 2 | E-stop line released | `e_stop_engaged` |
| 3 | encoder re-plausible: no encoder fault pending resync, no suspect residual | `encoder_not_plausible` |
| 4 | no raw fault cause active (OC / UV / OV / trip / watchdog) | `fault_condition_present` |
| 5 | all raw causes quiet for `recovery_dwell_ms = 100 ms` | `recovery_dwell_not_met` |
| 6 | `T_w < T_warn − 2 K = 83 °C` | `temperature_above_recovery_limit` |
| 7 | `37 V ≤ V_bus ≤ 57 V` (hysteresis around the bus thresholds) | `bus_voltage_out_of_window` |

On success the latched faults are cleared, the debouncers are reset and the
state goes to `READY`; `ACTIVE` is reached only on a later enable tick.

### 7. Commissioning scenarios (1 kHz, 1 ms ticks, fixed noise seeds)

| scenario | load profile (inverse dynamics `τ_dem = τ_load + (b + c) ω_ref + J ω̇_ref`) | injected event(s) |
|---|---|---|
| S1 nominal walking, 60 s | `ω_ref = 10 + 7 sin`, `τ_load = 10 + 6 sin` N·m | none — startup self-test, clean run |
| S2 gradual over-heat, 90 s | `ω_ref = 7.5 + 2.5 sin`, `τ_load = 11.5 + 2.5 sin + 1.2 ω` N·m | none — sustained overload drives `T_w` past `T_warn` |
| S3 thermal trip, 29.25 s | `ω_ref = 14 + 2.5 sin`, `τ_load = 4.5 + 1.0 sin + 1.35 ω` N·m | cooling scaled to 0 (adiabatic) from 600 ms to 21 s; restored at 21 s |
| S4 over-current | walking profile | 140 A current spikes (2 and 3 samples); 80 A override pulses (15 and 25 ms) |
| S5 encoder | walking profile | single-sample +0.45 rad glitch; persistent +0.45 rad offset; frozen count; maintenance resync |
| S6 DC bus | walking profile | `V_oc` dips to 30 V (5 ms) and 33 V (30 ms); 36.6 V plateau; 62 V surges (2 and 8 ms) |
| S7 E-stop | walking profile | E-stop line asserted 1500–1599 ms; clear attempts 1520/1550/1610/1700 ms |
| S8 watchdog | walking profile | heartbeat frames every 5 ms, gap 1000–1029 ms; clear attempts 1040/1120/1130 ms |

Sensor noise: `i_q` σ = 0.35 A, `V_bus` σ = 0.05 V, `T_w` σ = 0.10 K and
`v_q` σ = 0.02 V from a per-scenario seeded `random.Random`; the encoder is a
4096 CPR quantiser. All scenarios start from `INIT` with the holding brake
engaged; the load profile begins with the first `ACTIVE` tick (t = 51 ms).

---

## How It Works

`actuator_diagnostics.py` is a single dependency-free module (~2,100 lines)
organised in layers; the `main()` report runs them in this order:

1. **Configuration and relationships** — `ActuatorConfig` (frozen dataclass
   with derived ratings `torque_peak`, `r_phase`, `i_cont`, `tau_cont`,
   `thermal_tau_s`, `encoder_lsb`, `i2t_trip_adiabatic`), `derate_factor`,
   `torque_limit`, `voltage_torque_ceiling`, `bus_voltage`,
   `quantize_position`.
2. **`Debouncer`** — confirm/release timing with `onset_ms`, `rise_ms`,
   `fall_ms` and `reset()`.
3. **`EncoderPlausibility`** — trusted state, 5 ms velocity window, jump
   residual and freeze check, `resync()`, counters (`glitch_rejections`,
   `max_abs_residual`, `max_emf_mismatch`). **`Watchdog`** — heartbeat age and
   expiry.
4. **`Diagnostics`** — owns the 8 `Debouncer`s and the warning debouncer,
   updates the plausibility observer and the watchdog, and returns a
   `DiagnosticResult` with `raw_*` flags, `tripped_now` (`(code, onset, rise)`),
   `fault_active`, `warn_active`/`warn_rose` and `healthy`.
5. **`SafetySupervisor`** — the interlock FSM, latched-fault bookkeeping
   (`latched`, `latch_onsets`, never-cleared `fault_history`), the state log,
   `authorize_torque()` and `clear_fault()`, plus `resync_encoder()`.
6. **`JointActuatorPlant`** — mechanical state with the holding brake, the
   exact-exponential thermal step (or adiabatic when `cooling_scale = 0`),
   the I²t accumulators and the adiabatic-bound counter.
7. **`JointProfile` / `ScenarioSpec` / `run_scenario`** — the periodic load
   profiles (`WALK`, `HEAVY`, `LIFT`), the injection script dataclasses
   (`EncoderFaultScript`) and the 1 kHz harness that produces a `Telemetry`
   record per tick (state, demand, torque, limits, current, temperatures,
   bus, speeds, encoder estimate, derate factor).
8. **Sections `[1]`–`[10]`** — model verification, the eight scenarios and
   the commissioning summary; each ends with its assertions.

Every check raises `AssertionError` on failure; the `[10]` summary prints the
headline numbers of all eight scenarios and ends with `ALL ASSERTIONS PASSED`.

---

## Usage

Run from the repository root (no arguments, no network, no third-party
packages):

```bash
python3 days/2026-12-22_actuator-fault-diagnostics/actuator_diagnostics.py
```

It exits with status `0` and prints the full report only when every assertion
passes (~3.8 s). The module can also be imported and driven directly:

```python
from actuator_diagnostics import (
    CFG, SafetyState, SafetySupervisor, SensorSample,
    torque_limit, derate_factor, voltage_torque_ceiling, bus_voltage,
)

# Protection curve and bus model
print(derate_factor(95.0), torque_limit(95.0))        # 0.7   23.625 N m
print(bus_voltage(48.0, 10.0, 45.0))                  # 47.540 V at 45 A, 10 rad/s
print(voltage_torque_ceiling(48.0, 17.0))             # 33.75 N m (no envelope limit)

# One supervisor tick: healthy startup, then an over-temperature derating event
sup = SafetySupervisor(CFG, seed=1)
for t in range(0, 60):
    s = SensorSample(t_ms=t, i_q=0.0, v_bus=48.0, theta_enc=0.0, enc_count=0,
                     t_w=25.0, v_q=0.0, heartbeat=(t % 5 == 0), e_stop=False, enable=True)
    sup.update(s)
print(sup.state)                                      # SafetyState.READY (INIT self-test done at 50 ms)
```

To change the protection design, edit `ActuatorConfig` (thresholds, confirm
windows, thermal constants, derating curve) or the profiles `WALK`, `HEAVY`,
`LIFT`; the report re-solves the derating equilibrium and re-measures every
latency automatically.

---

## Verified Output

Output of `python3 days/2026-12-22_actuator-fault-diagnostics/actuator_diagnostics.py`
(exit status 0, 217 lines, byte-identical on re-runs from a clean clone;
captured from the repository checkout):

```text
==============================================================================
Actuator Fault Detection, I^2 t Thermal Derating & Safety Interlock FSM  --  2026-12-22 (Day 6)
==============================================================================

==============================================================================
[1] Actuator model verification (thermal RC, derating curve, bus, debouncers)
==============================================================================
    ratings                   : K_t 0.45 N m/A, K_e 0.45 V s/rad, R_eq 0.080 ohm (R_phase 0.0533 ohm)
    torque envelope           : peak 33.75 N m (75 A), continuous 18.37 N m (I_cont 40.82 A at T_warn)
    thermal                   : R_th 0.45 K/W, C_th 40.0 J/K -> tau_th 18.0 s; T_warn 85 C, T_trip 110 C
    I^2 t                     : adiabatic trip energy 42500 A^2 s; continuous current I_cont 40.82 A (T_ss = T_warn)
    encoder                   : 4096 CPR -> LSB 0.001534 rad (1.534 rad/s at 1 ms); jump threshold 0.020 rad
    fault channels (threshold -> confirm window):
        OC_PEAK       |i_q| > 110 A                                   ->  2 ms
        OC_SUSTAINED  |i_q| >  70 A                                   -> 20 ms
        OV            V_bus >  58 V                                   ->  5 ms
        UV            V_bus <  36 V                                   -> 10 ms
        THERMAL_TRIP  T_w > 110 C                                     -> 20 ms
        thermal warn  T_w >  85 C                                     -> 10 ms
        ENC_JUMP      |theta residual| > 0.020 rad                    ->  2 ms
        ENC_FREEZE    count static, |i_q| > 5 A, |omega_emf| > 1.0    -> 10 ms
        COMM_TIMEOUT  heartbeat age >= 20 ms                          ->  0 ms

    thermal step 45 A         : P_cu 162.0 W, dT_ss 72.90 K, T_ss 97.90 C, tau 18.0 s
    model vs closed form      : max abs error over t = 1/9/18/36/60 s: 1.45e-11 K
    tau_th check              : T(tau) = 71.0816 C = T_amb + dT_ss (1 - 1/e) = 71.0816 C
    adiabatic bound           : T_w 95.2994 C <= T_amb + R_eq E/C_th 268.0000 C after 60 s at 45 A

    derating curve  T_w [C] -> factor k -> torque limit [N m]
          85.0  ->  1.0000  ->   33.75
          90.0  ->  0.8500  ->   28.69
          95.0  ->  0.7000  ->   23.62
         100.0  ->  0.5500  ->   18.56
         105.0  ->  0.4000  ->   13.50
         110.0  ->  0.2500  ->    8.44
    curve checks              : k(85)=1.000, k(110)=0.250 = derate_min, slope -0.0300 /K, k(80)=1.000 (clamped)

    bus sag example           : 48 V source, 45 A at 10 rad/s -> V_bus 47.540 V (drop 0.460 V)
    bus regen example         : 48 V source, -45 A at 25 rad/s -> V_bus 48.427 V (rise 0.427 V)
    voltage envelope  V_bus 48 V: max speed at 45 A = 56.25 rad/s, at 75 A = 52.70 rad/s
    voltage envelope  V_bus 36 V: max speed at 45 A = 40.85 rad/s, at 75 A = 37.30 rad/s
    voltage envelope  V_bus 33 V: max speed at 45 A = 37.01 rad/s, at 75 A = 33.45 rad/s

    debouncer boundary sweep (confirm window W ms: pulse width W rejected, W+1 trips at W ms)
        confirm  2 ms: width  2 ms -> rejected | width  3 ms -> rise at 2 ms
        confirm  5 ms: width  5 ms -> rejected | width  6 ms -> rise at 5 ms
        confirm 10 ms: width 10 ms -> rejected | width 11 ms -> rise at 10 ms
        confirm 20 ms: width 20 ms -> rejected | width 21 ms -> rise at 20 ms
    onset preserved           : pulse at 1100 ms, confirm 5 ms -> rise 1105 ms, latency 5 ms; release 1109 ms
    [1] OK

==============================================================================
[2] Scenario 1 -- Startup self-test and nominal walking load (60 s)
==============================================================================
    startup sequence          : INIT -> READY at 50 ms (self-test 50 ms) -> ACTIVE at 51 ms
    current                   : RMS 25.42 A, peak 37.58 A (= 16.91 N m, 50.1 % of I_peak_limit, 92.0 % of I_cont)
    mean copper loss          : 51.68 W -> steady-state dT 23.26 K -> T_ss 48.26 C (tau 18.0 s)
    winding temperature       : max 47.620 C, final 47.226 C, margin to T_warn 37.4 K
    RC model check            : final vs analytic mean 47.425 C after 59.9 s (diff -0.198 K; +/-0.24 K load ripple)
    I^2 t                     : E = 38728 A^2 s (91.1 % of adiabatic trip energy), excess over I_cont = 0.0 A^2 s
    adiabatic bound           : T_adiabatic = 102.5 C vs T_w = 47.23 C; violations 0
    encoder speed (5 ms)      : max |omega_enc - omega| 0.458 rad/s, RMS 0.165 rad/s (1 LSB / 5 ms = 0.307 rad/s)
    encoder residual          : max |residual| 0.00184 rad (threshold 0.020 rad), glitch rejections 0
    speed tracking            : max |omega - omega_ref| after 3 s: 0.0275 rad/s
    DC bus                    : min 47.495 V, max 48.000 V; voltage-limited ticks 0
    voltage demand            : peak |v_q| 9.65 V vs SVPWM limit 27.71 V (34.8 % used)
    faults / false alarms     : latched 0, clear attempts 0, state changes 2
    [2] OK

==============================================================================
[3] Scenario 2 -- Gradual over-heat, linear torque derating and equilibrium (90 s)
==============================================================================
    load profile              : tau_dem = 20.88 + 5.62 sin + 0.314 cos N m; load = 11.5 + 2.5 sin + 1.2 omega N m
    no-derating prediction    : RMS 47.23 A, P 178.4 W, T_ss 105.29 C, T_warn at 24.76 s (if not derated)
    state sequence            : INIT->READY 50 ms, READY->ACTIVE 51 ms, ACTIVE->DERATED 24485 ms (t_rel 24.434 s)
    T_warn crossing           : true T_w crosses 85 C at 24.395 s (analytic 24.759 s, diff -0.364 s)
    DERATED entry             : t = 24485 ms (first confirm rise at 24485 ms = onset 24475 ms + confirm 10 ms)
    limit starts binding      : t = 32296 ms (t_rel 32.245 s), T_w 91.981 C, tau_lim 26.40 N m, demand 26.51 N m
    limit compliance          : max(tau_out - tau_lim(T_meas)) = +0.00e+00 N m
      vs true T_w             : max(tau_out - tau_lim(T_w)) = +0.4587 N m (0.1 K sensor noise band)
    torque tracking           : unclipped ticks deliver the full demand; clipped ticks -> exactly tau_lim
      clipped share           : 22107 / 65515 derated ticks (33.7 %)
    equilibrium (solved)      : T* 96.143 C -> k 0.6657 -> tau_lim 22.47 N m (mean loss 158.10 W = cooling 158.10 W)
    equilibrium (simulated)   : last-second mean T_w 96.139 C (instant 95.892 C), |T_sim - T*| 0.004 K
      simulated tau_lim       : last-second mean 22.48 N m vs solved 22.47 N m
    peak temperature          : max T_w 96.384 C (13.62 K below T_trip); never tripped
    derated speed             : omega_ref 5.0-10.0 rad/s -> actual omega 5.00-8.28 rad/s over the last 5 s
    I^2 t                     : E = 187545 A^2 s, excess over I_cont = 48617 A^2 s
    adiabatic bound           : T_amb + R_eq E / C_th = 400.1 C (violations 0)
    final state               : DERATED, latched faults 0
    [3] OK

==============================================================================
[4] Scenario 3 -- Thermal trip under cooling loss, cool-down and recovery
==============================================================================
    load profile              : tau_dem = 24.10 + 4.50 sin + 0.314 cos N m (RMS 54.0 A)
      load torque             : 4.5 + 1.0 sin + 1.35 omega N m (constant + viscous part)
    cooling loss              : R_th -> infinite from 600 ms to 21000 ms (adiabatic), T_amb 25 C
    state sequence            : INIT->READY @50ms | READY->ACTIVE @51ms | ACTIVE->DERATED @10301ms
      (continued)             : DERATED->FAULT_LATCHED @19881ms | FAULT_LATCHED->READY @29000ms | READY->ACTIVE @29001ms
    DERATED                   : entered at 10301 ms (t_rel 10.25 s), T_w 85.14 C
    THERMAL_TRIP              : raw T>110 C onset 19861 ms, latched 19881 ms -> latency 20 ms (confirm 20 ms), T_w 110.131 C
    trip time                 : t = 19881 ms (t_rel 19.830 s) from 25 C with cooling blocked from 600 ms
    safe stop                 : zero torque/current from tick 19881; brake standstill at tick 19882 (1 ms after)
      held                    : joint stays at standstill from tick 19882 until clear_fault at 29000 ms
    cool-down                 : after cooling restored at 21000 ms: T_w(21.9 s) 105.53 C, T_w(28.9 s) 79.58 C
    clear @ 22000 ms          : rejected (temperature_above_recovery_limit) at T_w 105.53 C >= 83 C recovery limit
    clear @ 29000 ms          : accepted (cleared) at T_w 79.58 C -> READY, re-enabled 29001 ms
    cool-down check           : T_w(29000 ms) = 79.58 C vs RC decay 79.58 C
    recovery                  : faults cleared 1 time(s); final state ACTIVE
    [4] OK

==============================================================================
[5] Scenario 4 -- Over-current: spike rejection vs sustained trip
==============================================================================
    4A spikes                 : 140 A injected: 2-sample spike at 1000 ms (rejected), 3-sample spike at 1500 ms (trips)
    4A OC_PEAK latch          : onset 1500 ms -> latch 1502 ms (latency 2 ms, confirm 2 ms)
    4A safe stop              : zero torque/current from tick 1502; state ACTIVE -> FAULT_LATCHED
    4A clear @1580 ms         : rejected (recovery_dwell_not_met)
    4A clear @1610 ms         : accepted (cleared) -> READY, ACTIVE at 1611 ms
    4B sustained 80 A         : 15 ms pulse at 1000 ms rejected; 25 ms pulse at 2000 ms trips
    4B OC_SUSTAINED latch     : onset 2000 ms -> latch 2020 ms (latency 20 ms, confirm 20 ms)
    4B clear @2100 ms         : rejected (recovery_dwell_not_met): pulse ended at sample 2024, dwell 76 ms < 100 ms
    4B clear @2123 ms         : rejected (recovery_dwell_not_met): dwell 99 ms = 100 ms - 1
    4B clear @2124 ms         : accepted (cleared): dwell 100 ms == 100 ms -> READY, ACTIVE at 2125 ms
    [5] OK

==============================================================================
[6] Scenario 5 -- Encoder plausibility: glitch rejection, jump and freeze
==============================================================================
    5A glitch @1000 ms        : single-sample +0.45 rad -> max residual 0.478 rad > 0.020 threshold -> rejected
    5A glitch rejected        : glitch_rejections = 1, no fault before 2000 ms, state stays ACTIVE
    5A offset jump @2000 ms   : +0.45 rad persistent -> onset 2000 ms, latch 2002 ms (latency 2 ms, confirm 2 ms)
    5A safe stop              : zero torque/current from tick 2002 (state FAULT_LATCHED)
    5A clear @2100 ms         : rejected (encoder_not_plausible) while the encoder is still offset
    5A resync @2500 ms        : encoder replaced and plausibility observer re-zeroed (trust 15.6190 rad)
    5A clear @2550 ms         : rejected (recovery_dwell_not_met)
    5A clear @2650 ms         : accepted (cleared) -> READY, ACTIVE at 2651 ms
    5B freeze @1500 ms        : encoder count frozen at 8324 while the joint is moving at 11.96 rad/s and 26.0 A
    5B ENC_FREEZE latch       : onset 1500 ms -> latch 1510 ms (latency 10 ms, confirm 10 ms)
    5B clear @1700 ms         : rejected (encoder_not_plausible)
    5B resync @2000 ms        : encoder re-seated, observer re-zeroed
    5B clear @2050 ms         : rejected (recovery_dwell_not_met)
    5B clear @2110 ms         : accepted (cleared) -> READY, ACTIVE at 2111 ms
    5B velocity estimate      : omega_enc decays to 0.0000 rad/s while frozen (true 11.54 rad/s)
    [6] OK

==============================================================================
[7] Scenario 6 -- DC-bus under-voltage and over-voltage
==============================================================================
    6A UV sag                 : 5 ms dip to 30 V at 1000 ms (V_bus 29.80 V) rejected; 30 ms sag to 33 V at 1500 ms
    6A UV latch               : onset 1500 ms (V_bus 32.64 V) -> latch 1510 ms (latency 10 ms, confirm 10 ms)
    6A clear @1560 ms         : rejected (recovery_dwell_not_met)
    6A clear @1640 ms         : rejected (bus_voltage_out_of_window) at V_bus 36.60 V (recovery window 37-57 V)
    6A clear @1750 ms         : accepted (cleared) at V_bus 48.00 V -> READY, ACTIVE at 1751 ms
    6B OV surge               : 2 ms surge to 62 V at 1000 ms (V_bus 61.91 V) rejected; 8 ms surge at 1500 ms
    6B OV latch               : onset 1500 ms (V_bus 61.81 V) -> latch 1505 ms (latency 5 ms, confirm 5 ms)
    6B clear @1560 ms         : rejected (recovery_dwell_not_met)
    6B clear @1610 ms         : accepted (cleared) -> READY, ACTIVE at 1611 ms
    [7] OK

==============================================================================
[8] Scenario 7 -- E-stop latch and recovery state machine
==============================================================================
    state sequence            : READY@50 ms -> ACTIVE@51 ms -> E_STOP@1500 ms -> READY@1700 ms -> ACTIVE@1701 ms
    E-stop asserted @1500 ms  : state E_STOP at tick 1500 (same-tick reaction, no debounce); tau_out 0.0 N m, i_q 0.0 A
    brake stop                : joint 11.96 rad/s at 1500 ms -> standstill at tick 1504 (4 ms later), theta 20.6531 rad
    clear @1520 ms            : rejected (e_stop_engaged) - E-stop line still asserted
    clear @1550 ms            : rejected (e_stop_engaged)
    clear @1610 ms            : rejected (recovery_dwell_not_met) - 11 ms after E-stop release (< 100 ms dwell)
    clear @1700 ms            : accepted (cleared) -> READY, ACTIVE at 1701 ms (enable re-asserted)
    post-recovery             : tau_out 4.85 N m at tick 1701; omega -0.07 -> 7.44 rad/s (ref 7.92) at 2600; no new fault
    [8] OK

==============================================================================
[9] Scenario 8 -- Communication watchdog timeout and recovery
==============================================================================
    heartbeat                 : frames every 5 ms; host stops after the frame at 995 ms; timeout 20 ms
    COMM_TIMEOUT latch        : watchdog expired at 1015 ms -> 20 ms after the last valid frame (age 20 ms)
    safe stop                 : zero torque/current from tick 1015 (state FAULT_LATCHED)
    clear @1040 ms            : rejected (recovery_dwell_not_met): frames resumed 1030 ms, 11 ms quiet < 100 ms
    clear @1120 ms            : rejected (recovery_dwell_not_met)
    clear @1130 ms            : accepted (cleared) -> READY, ACTIVE at 1131 ms
    frame stats               : valid frames 354, final watchdog age 4 ms
    [9] OK

==============================================================================
[10] Summary -- field commissioning report
==============================================================================
    Scenario 1  nominal walking (60 s)   : T_w max 47.62 C (final 47.23 C, analytic 47.42 C), I_rms 25.42 A,
                                           I_peak 37.58 A, V_bus min 47.49 V, encoder err 0.458 rad/s,
                                           faults 0, false alarms 0, derating never active
    Scenario 2  gradual overheat (90 s)  : T_warn crossing 24.39 s (predicted 24.76 s), DERATED at tick 24485,
                                           limit binds from tick 32296 (33.7 % of ticks), equilibrium T* 96.14 C,
                                           final T_w 96.14 C, final tau_lim 22.48 N m, peak 96.38 C < 110 C, trip 0
    Scenario 3  thermal trip / recovery  : DERATED at 10301 ms, THERMAL_TRIP at 19881 ms (latency 20 ms),
                                           clear rejected at 22000 ms (T_w 105.53 C), cool-down to 79.58 C,
                                           cleared at 29000 ms -> READY -> ACTIVE at 29001 ms
    Scenario 4  over-current             : peak spike 2 ms rejected / 3 ms trips in 2 ms; sustained 15 ms rejected /
                                           25 ms trips at 2020 ms (latency 20 ms); clear after 100 ms quiet -> ACTIVE
    Scenario 5  encoder plausibility     : glitch +0.45 rad (residual 0.478 rad) rejected; offset jump trips in 2 ms;
                                           freeze trips in 10 ms; both need resync + 100 ms quiet before clear
    Scenario 6  DC bus                   : UV 5 ms dip rejected / 30 ms sag trips in 10 ms; OV 2 ms rejected /
                                           8 ms surge trips in 5 ms; 36.6 V held outside the 37 V recovery window
    Scenario 7  E-stop                   : same-tick E_STOP at 1500 ms, brake standstill 4 ms later, clear blocked while
                                           engaged and during dwell; clear at 1700 ms -> READY -> ACTIVE at 1701 ms
    Scenario 8  communication watchdog   : last frame 995 ms -> COMM_TIMEOUT 1015 ms (20 ms timeout),
                                           cleared at 1130 ms -> READY -> ACTIVE at 1131 ms

    aggregate: 8 scenarios, 0 false trips on nominal and rejected-disturbance windows,
               every recovery went through READY (no direct E_STOP/FAULT -> ACTIVE transition).

    ALL ASSERTIONS PASSED

==============================================================================
End of report
==============================================================================
```

---

## What Is Checked

* **Thermal RC model** — closed-form step response vs the discrete model at
  1/9/18/36/60 s (max error `1.45e-11 K`), `τ_th = 18.0 s`, `T(τ) = 71.0816 °C`,
  the adiabatic bound `T_w ≤ T_amb + R_eq E / C_th` and `0` violations over
  every simulated tick.
* **Derating curve** — endpoints `k(85) = 1`, `k(110) = derate_min`, exact
  slope `−0.0300 /K` per 5 K step, clamping at 80 °C and 120 °C.
* **Bus and envelope** — load sag 47.540 V, regeneration rise 48.427 V, the
  maximum speed at 45 A and at 75 A for 48/36/33 V, `τ_ceiling` equal to
  `K_t·I` at the computed speed and strictly below it one step faster.
* **Debouncer** — boundary sweep for confirm 2/5/10/20 ms (width `W` rejected,
  `W+1` rises at exactly `W`), onset preserved for latency accounting,
  release timing.
* **S1 nominal walking** — `INIT → READY` at 50 ms, `READY → ACTIVE` at 51 ms,
  state stays `ACTIVE`, `I_rms = 25.42 A`, `I_peak = 37.58 A < I_cont`,
  `E_excess = 0`, `T_w` follows the analytic mean at 1/9/18/36/60 s, max
  `47.62 °C`, `V_bus` min 47.495 V, voltage envelope never binds, encoder
  speed error ≤ 0.458 rad/s, residual ≤ 0.00184 rad, speed tracking
  0.0275 rad/s after 3 s, 0 latched faults.
* **S2 gradual over-heat** — `ACTIVE → DERATED` at the confirmed warn rise
  (24,485 ms), true `T_warn` crossing 24.395 s vs analytic 24.759 s (± 0.5 s,
  load ripple), the limit binds from 32,296 ms, every derated tick is either
  the full demand or exactly `τ_lim`, clipped share 33.7 %, simulated
  last-second mean `96.139 °C` vs solved `T* = 96.143 °C`, peak 96.384 °C,
  never trips, no faults.
* **S3 thermal trip and recovery** — state sequence `INIT→READY→ACTIVE→
  DERATED→FAULT_LATCHED→READY→ACTIVE`, `THERMAL_TRIP` latency exactly 20 ms,
  zero torque and current from the latch tick, brake standstill 1 ms later and
  held until clear, `clear_fault` at 22 s rejected with
  `temperature_above_recovery_limit`, at 29 s accepted with the RC decay
  matched to 0.3 K, re-enabled one tick after `READY`.
* **S4 over-current** — 2-sample 140 A spike rejected (state stays `ACTIVE`),
  3-sample spike trips `OC_PEAK` with latency 2 ms; 15 ms 80 A pulse rejected,
  25 ms pulse trips `OC_SUSTAINED` with latency 20 ms; zero torque from the
  latch tick; clear rejected at 76 ms and 99 ms dwell and accepted at exactly
  100 ms; returns through `READY` to `ACTIVE` one tick later.
* **S5 encoder plausibility** — single-sample +0.45 rad glitch rejected
  (`glitch_rejections = 1`, trusted state untouched, no fault), persistent
  offset jump trips `ENC_JUMP` in 2 ms, freeze trips `ENC_FREEZE` in 10 ms
  with the velocity estimate decaying to 0 while the true speed is 11.54
  rad/s; `clear_fault` rejected with `encoder_not_plausible` until maintenance
  resync, then rejected during the 100 ms dwell and accepted after it.
* **S6 DC bus** — 5 ms dip rejected, 30 ms sag trips `UV` in 10 ms, clear
  rejected during dwell and while the bus sits at 36.6 V outside the 37 V
  recovery window, accepted at 48 V; 2 ms surge rejected, 8 ms surge trips
  `OV` in 5 ms, clear rejected during dwell and accepted after it.
* **S7 E-stop** — `E_STOP` in the same tick as the line assertion, zero
  torque/current immediately, brake standstill 4 ms later, clear rejected
  `e_stop_engaged` while held and `recovery_dwell_not_met` 11 ms after
  release, accepted at 100 ms, no direct `E_STOP → ACTIVE` transition,
  torque authorised again on the next enable tick.
* **S8 watchdog** — `COMM_TIMEOUT` exactly 20 ms after the last frame
  (1015 ms), zero torque from that tick, clear rejected at 11 ms and 91 ms
  quiet, accepted at 100 ms, `READY → ACTIVE` one tick later, final watchdog
  age 4 ms.

---

## Limitations and Next Steps

* **Single joint, scalar mechanics.** The plant is one rotational joint with a
  viscous + constant load and a holding brake; the thermal model is
  single-node (winding only). Real humanoid actuators couple several joints
  thermally (shared housing, ambient from the robot's own heat) and use a
  two-node winding/housing model for accurate cool-down prediction.
* **Encoder freeze threshold.** The back-EMF check cannot distinguish a frozen
  encoder below about `1 rad/s` (the back-EMF is inside the voltage noise);
  very slow drift would need a redundant sensor or a torque-vs-acceleration
  observer.
* **Jump observer needs a trusted start.** After a confirmed jump or freeze,
  the plausibility observer must be re-zeroed by maintenance (`resync`), which
  the scenario models explicitly — an automatic homing routine is out of scope.
* **Model-based current and temperature.** Current-loop dynamics, inductance
  `L di/dt`, field weakening and parameter drift with temperature are omitted;
  the measured temperature is the plant state plus 0.1 K noise, whereas a real
  drive runs the thermal model as its own estimator.
* **Next steps** — a multi-joint shared-thermal-bus version, a HIL telemetry
  logger with the same fault records, and a CAN/CiA 402 fault-code mapping
  for the eight channels.

---

## References

* IEC 60255-8 / IEC 60255-149 — thermal replica over-load protection; the
  `∫ (i/I_rated)² dt` thermal accumulator used by motor protection relays.
* Krishnan, R., *Permanent Magnet Synchronous and Brushless DC Motor Drives*,
  CRC Press, 2010 — loss model, torque/current constant, voltage envelope.
* CiA 402 (IEC 61800-7-201) — drive profile state machine, quick-stop and
  fault-latch / recovery semantics of servo drives.
* ISO 13849-1 / IEC 62061 — safety-related control functions, stop categories,
  and latching of protective stops.
* Lorenz, R. D. & Patwardhan, A., "A survey of motion control for high
  performance machines", IEEE Industry Applications — current-loop and
  sensor-monitoring practice.
* Texas Instruments, *TMS320F2803x Piccolo InstaSPIN-FOC and InstaSPIN-MOTION
  User's Guide* — over-current, over-voltage, under-voltage and over-temperature
  protection thresholds in motor-control software.
