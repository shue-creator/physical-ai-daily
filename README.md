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
    zmp_balance.py    # ZMP / LIPM balance controller (stdlib only)
    README.md         # formulation, architecture, usage, verified output
```

## Daily Index

| Date | Topic | Module | Notes |
| --- | --- | --- | --- |
| 2026-12-17 | ZMP balance & LIPM walking: support-polygon stability margins, ankle strategy, capture-point footstep placement | [`zmp_balance.py`](days/2026-12-17_zmp-bipedal-balance/zmp_balance.py) | [README](days/2026-12-17_zmp-bipedal-balance/README.md) |

## Running an Entry

```bash
cd days/2026-12-17_zmp-bipedal-balance
python3 zmp_balance.py
```

Each module exits with status `0` and prints a report only if every internal assertion
passes: closed-form dynamics are compared against an independent RK4 integrator, and
stability margins are checked at every simulated control tick. A failing check raises
`AssertionError`, so a green run is a real verification rather than a printout.

## Conventions

- SI units throughout: metres, seconds, radians, kilograms.
- Robot frame: `x` forward (sagittal), `y` lateral, `z` up; the ground plane is `z = 0`.
- Every module is executable as `python3 <module>.py` with no arguments and no network
  access.

## Requirements

Python 3.9 or newer. No third-party packages are required by the current entries.
