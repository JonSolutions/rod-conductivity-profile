"""Generate one heated-rod experiment (logged data) plus its hidden truth.

    python3 generate.py SEED OUT_DIR [TRUTH_JSON]

Data written to OUT_DIR (what the lab has): rod.json, heater.csv,
readings.csv.  The truth (conductivity parameters, heater lag, logger clock
offsets, channel biases, ambient, noise level, and a validation heater
schedule) is written to TRUTH_JSON and never shipped to the agent.
"""
import csv, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rodsim as R

L = 0.40
RHO_C = 3.6e6
DT_LOG = 20.0
T_PRE = 1200.0
T_END = 18000.0


def schedule(r, t_start, t_end, dwell, levels):
    ts, vs = [0.0], [0.0]
    t = t_start
    while t < t_end:
        ts.append(t); vs.append(float(r.choice(levels)))
        t += DT_LOG * r.integers(dwell[0] // 20, dwell[1] // 20 + 1)
    return np.array(ts), np.array(vs)


def make(seed):
    r = np.random.default_rng(seed)
    ka, kb = sorted(r.uniform([14, 30], [30, 55]))
    if r.random() < 0.5:
        ka, kb = kb, ka
    kp = dict(k_a=float(ka), k_b=float(kb), x_w=float(r.uniform(0.12, 0.26)),
              w=float(r.uniform(0.008, 0.03)), bump=float(r.uniform(-0.2, 0.2)),
              x_c=float(r.uniform(0.04, 0.30)), s_c=float(r.uniform(0.015, 0.04)))
    tau = float(r.uniform(80, 300))
    offs = {g: float(r.choice([-1, 1]) * r.uniform(40, 200)) for g in ("aux-A", "aux-B")}
    x_last = float(r.uniform(0.32, 0.35))
    inner = np.sort(r.uniform(0.02, x_last - 0.02, 6))
    while np.min(np.diff(np.concatenate([[0], inner, [x_last]]))) < 0.02:
        inner = np.sort(r.uniform(0.02, x_last - 0.02, 6))
    pos = np.round(np.concatenate([[0.0], inner, [x_last]]), 4)
    loggers = ["main", "main", "main", "aux-A", "aux-A", "aux-A", "aux-B", "aux-B"]
    order = r.permutation(np.arange(1, 8))
    lg = ["main"] + [loggers[1:][i - 1] for i in order]  # heater-face sensor stays on main
    bias = r.normal(0, 0.15, 8)
    ambient = float(r.uniform(19.0, 23.0))
    sigma = float(r.uniform(0.02, 0.05))
    st, sv = schedule(r, T_PRE, T_END - 1200, (600, 2400), [600, 1200, 1800, 2400, 3000, 3500])
    vt, vv = schedule(r, 600, 9600, (300, 700), [0, 800, 1600, 2400, 3200])
    return dict(kp=kp, tau=tau, offs=offs, pos=pos.tolist(), loggers=lg, bias=bias.tolist(),
                ambient=ambient, sigma=sigma, sched=(st.tolist(), sv.tolist()),
                val_sched=(vt.tolist(), vv.tolist()), x_last=x_last, seed=int(seed))


def write(truth, out_dir, truth_path=None):
    r = np.random.default_rng(truth["seed"] + 991)
    os.makedirs(out_dir, exist_ok=True)
    kf = lambda x: R.k_profile(x, truth["kp"])
    st, sv = map(np.array, truth["sched"])
    pos = np.array(truth["pos"])
    t, U = R.simulate(kf, L, RHO_C, truth["tau"], st, sv, T_END + 400, dt=2.0, N=240, probes=pos)
    grid = np.round(np.linspace(0.0, truth["x_last"], 18), 4).tolist()
    rod = {"length_m": L, "rho_c_J_per_m3K": RHO_C,
           "cold_end": "clamped in a water bath held at room temperature",
           "heater_end": "x = 0; heat enters through the heater face",
           "report_grid_m": grid,
           "thermocouples": [{"channel": f"T{i}", "position_m": float(p), "logger": g}
                             for i, (p, g) in enumerate(zip(pos, truth["loggers"]))]}
    json.dump(rod, open(os.path.join(out_dir, "rod.json"), "w"), indent=1)
    with open(os.path.join(out_dir, "heater.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(["main_time_s", "setpoint_W_per_m2"])
        for tl in np.arange(0, T_END + 1e-9, DT_LOG):
            w.writerow([f"{tl:.0f}", f"{float(R.setpoint_at(tl + 1e-9, st, sv)):.0f}"])
    rows = []
    for i, (p, g) in enumerate(zip(pos, truth["loggers"])):
        off = 0.0 if g == "main" else truth["offs"][g]
        t_log = np.arange(0, T_END + 1e-9, DT_LOG)
        t_true = t_log - off                     # this logger's clock runs ahead by `off`
        u = np.interp(np.clip(t_true, 0, None), t, U[:, i])
        vals = truth["ambient"] + truth["bias"][i] + u + r.normal(0, truth["sigma"], len(t_log))
        vals = np.round(vals, 2)
        for tl, v in zip(t_log, vals):
            rows.append((g, int(tl), f"T{i}", f"{v:.2f}"))
    rows.sort(key=lambda z: (z[1], z[2]))
    with open(os.path.join(out_dir, "readings.csv"), "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(["logger", "logger_time_s", "channel", "temperature_C"])
        w.writerows(rows)
    if truth_path:
        json.dump(truth, open(truth_path, "w"), indent=1)


if __name__ == "__main__":
    tr = make(int(sys.argv[1]))
    write(tr, sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
