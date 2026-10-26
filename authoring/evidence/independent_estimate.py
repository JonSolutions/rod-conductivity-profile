#!/usr/bin/env python3
"""Independent estimator (authoring evidence): same physics, different route.

    python3 independent_estimate.py DATA_DIR OUT.json

Differences from the reference: k is piecewise constant on 16 zones (reference:
piecewise-linear log k on 14 nodes); implicit Euler on 100 cells with 10 s
steps (reference: Crank-Nicolson, 60 cells, 20 s); scipy's trust-region
least_squares with finite-difference Jacobian (reference: hand-written
Levenberg-Marquardt); first-difference smoothness penalty on log k chosen by
the discrepancy principle over a coarser weight ladder.
"""
import csv, json, sys
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import least_squares

N, DT = 100, 10.0


def main(d, out_path):
    rod = json.load(open(f"{d}/rod.json"))
    L, rc = rod["length_m"], rod["rho_c_J_per_m3K"]
    H = [(float(r["main_time_s"]), float(r["setpoint_W_per_m2"])) for r in csv.DictReader(open(f"{d}/heater.csv"))]
    ht = np.array([h[0] for h in H]); hs = np.array([h[1] for h in H])
    tcs = sorted(rod["thermocouples"], key=lambda c: c["position_m"])
    raw = {c["channel"]: [] for c in tcs}
    for r in csv.DictReader(open(f"{d}/readings.csv")):
        raw[r["channel"]].append((float(r["logger_time_s"]), float(r["temperature_C"])))
    t_on = ht[np.argmax(hs > 0)]
    data, noise = [], []
    for c in tcs:
        a = np.array(raw[c["channel"]]); pre = a[:, 0] < t_on - 300
        z = np.median(a[pre, 1]); noise.append(a[pre, 1] - z)
        data.append((a[:, 0], a[:, 1] - z, c["logger"], c["position_m"]))
    sig = float(np.std(np.concatenate(noise)))
    aux = sorted({c["logger"] for c in tcs} - {"main"})
    x_last = tcs[-1]["position_m"]
    edges = np.linspace(0, x_last, 16)                 # 15 zones up to the last sensor
    nz = len(edges)                                    # + one zone for the rest of the rod
    dx = L / N; xf = np.arange(N + 1) * dx; xc = xf[:-1] + dx / 2
    t_end = max(t.max() for t, *_ in data) + 400
    nst = int(np.ceil(t_end / DT)); tg = np.arange(nst + 1) * DT
    idx = np.searchsorted(ht, tg[:-1] + 1e-9, side="right") - 1
    sp = np.where(idx >= 0, hs[np.clip(idx, 0, None)], 0.0)
    pos = np.array([p for *_, p in data])

    def kf_of(lk):
        zone = np.clip(np.searchsorted(edges, xf, side="right") - 1, 0, nz - 1)
        return np.exp(lk[zone])

    def sim(lk, tau):
        kf = kf_of(lk); g = kf[1:N] / dx
        dia = np.zeros(N); dia[:-1] += g; dia[1:] += g; dia[-1] += kf[N] / (dx / 2)
        cap = rc * dx
        ab = np.zeros((3, N)); ab[0, 1:] = -DT * g / cap; ab[1] = 1 + DT * dia / cap; ab[2, :-1] = -DT * g / cap
        u = np.zeros(N); q = 0.0; e = np.exp(-DT / tau); out = np.zeros((nst + 1, len(pos)))
        for n in range(nst):
            q = sp[n] + (q - sp[n]) * e
            rhs = u.copy(); rhs[0] += DT * q / cap
            u = solve_banded((1, 1), ab, rhs)
            surf = u[0] + q * (dx / 2) / kf[0]
            out[n + 1] = np.where(pos < xc[0], surf + (u[0] - surf) * pos / xc[0], np.interp(pos, xc, u))
        return out

    def resid(p, lam):
        lk, tau, offs = p[:nz], np.exp(p[nz]), p[nz + 1:]
        U = sim(lk, tau); r = []
        for j, (tl, y, lg, _) in enumerate(data):
            sh = 0.0 if lg == "main" else offs[aux.index(lg)]
            r.append((np.interp(np.clip(tl - sh, 0, None), tg, U[:, j]) - y) / sig)
        return np.concatenate(r + [np.sqrt(lam) * np.diff(lk[:-1])])

    p = np.concatenate([np.full(nz, np.log(30.0)), [np.log(100.0)], np.zeros(len(aux))])
    ndata = sum(len(tl) for tl, *_ in data)
    chosen = p
    for lam in [3e4, 3e3, 3e2, 3e1, 3.0]:
        sol = least_squares(resid, p, args=(lam,), method="trf", x_scale="jac", max_nfev=60)
        p = sol.x; chosen = p
        rms = np.sqrt(np.mean(sol.fun[:ndata] ** 2))
        if rms <= 1.10:
            break
    grid = np.array(rod["report_grid_m"])
    zone = np.clip(np.searchsorted(edges, grid, side="right") - 1, 0, nz - 1)
    # report the zone value, smoothed by linear interpolation between zone centres
    centres = np.concatenate([(edges[:-1] + edges[1:]) / 2, [(x_last + L) / 2]])
    kz = np.exp(chosen[:nz])
    json.dump({"k_W_per_mK": [float(v) for v in np.interp(grid, centres, kz)]}, open(out_path, "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
