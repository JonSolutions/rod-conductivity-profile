# Heated-rod experiments: data conventions

Each experiment directory (`exp1/`, `exp2/`, and the held-out runs used for
grading) holds one run on one rod.

## The rig

A metal rod lies in an insulating sleeve, so heat flows only along its axis.
Position `x` is measured in metres from the heater face at `x = 0`. An
electric heater pad on that face supplies the heat. The far end, at
`x = length_m`, is clamped in a water bath held at room temperature. Before
the heater is switched on, the whole rod sits at room temperature.

The rod's volumetric heat capacity `rho_c_J_per_m3K` (density times specific
heat) is known and uniform along the rod. Its thermal conductivity `k(x)`
(W/(m K)) is not known and varies along the rod.

## Files

- `rod.json`: `length_m`, `rho_c_J_per_m3K`, `report_grid_m` (the positions
  at which `k` is to be reported), and `thermocouples`, a list of
  `{channel, position_m, logger}`.
- `heater.csv`: `main_time_s, setpoint_W_per_m2`. The heater controller's
  setpoint, in watts per square metre of heater face, as written by the main
  logger every 20 s.
- `readings.csv`: `logger, logger_time_s, channel, temperature_C`. Every
  thermocouple reading in degrees Celsius, rounded to 0.01 °C. Each channel is
  wired to one logger, and `logger_time_s` is that logger's own clock, in
  seconds since it started recording.

Each run starts with about 20 minutes of recording before the heater is first
switched on.
