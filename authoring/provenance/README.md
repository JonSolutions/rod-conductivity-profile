# Provenance

All runs are synthetic and seeded.

* `rodsim.py`: truth simulator (240-cell finite volumes, Crank-Nicolson,
  2 s steps, exact first-order heater lag). Halving the grid and step changes
  temperatures by about 1e-4 K; estimator-sized grids agree to about 1e-3 K,
  far below the 0.02-0.05 K thermocouple noise.
* `generate.py SEED OUT_DIR [TRUTH_JSON]`: draws a rod (two alloys with a
  smooth transition plus a local variation, 14-55 W/(m K)), a heater lag of
  80-300 s, clock offsets of 40-200 s (either sign) on the two auxiliary
  loggers, per-channel thermocouple offsets (sd 0.15 K), ambient 19-23 C,
  noise sd 0.02-0.05 K with 0.01 C rounding, a 5-hour heating schedule and a
  hidden 3-hour validation schedule.
* `score.py`: the two graded quantities.

Seeds: visible `exp1` = 11, `exp2` = 12; held-out `run01`-`run08` =
5000-5007; calibration 1000-1029 (never shipped).
