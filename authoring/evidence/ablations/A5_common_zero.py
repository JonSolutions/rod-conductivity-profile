#!/usr/bin/env python3
"""ABLATION A5_common_zero: both effects fitted, one common zero (ambient) for all channels instead of per-channel baselines

Reference estimator: conductivity profile of a heated rod from logged data.

    python3 estimate.py DATA_DIR OUT.json

Choices made (other valid routes exist; the verifier checks only the result):
* Each channel's pre-heat readings give its own zero (ambient plus the
  thermocouple's offset) and a direct estimate of the measurement noise.
* The heater is modelled as following its logged setpoint through a
  first-order lag whose time constant is estimated.
* Channels on the auxiliary loggers are allowed a constant clock offset per
  logger, estimated jointly; the main logger's clock is the time reference.
* log k(x) is piecewise linear on nodes spanning the thermocouples plus one
  node at the cold end, with a second-difference smoothness penalty whose
  weight is chosen by the discrepancy principle (the smoothest profile whose
  misfit is consistent with the measured noise).
* The model is a 60-cell finite-volume discretisation, Crank-Nicolson in time,
  fitted by Levenberg-Marquardt.
"""
import csv
import json
import sys

import numpy as np
from scipy.linalg import solve_banded

NCELL = 60
DT = 20.0


def load(d):
    rod = json.load(open(f"{d}/rod.json"))
    ht, hs = [], []
    for row in csv.DictReader(open(f"{d}/heater.csv")):
        ht.append(float(row["main_time_s"])); hs.append(float(row["setpoint_W_per_m2"]))
    chans = {c["channel"]: c for c in rod["thermocouples"]}
    series = {c: ([], []) for c in chans}
    for row in csv.DictReader(open(f"{d}/readings.csv")):
        s = series[row["channel"]]
        s[0].append(float(row["logger_time_s"])); s[1].append(float(row["temperature_C"]))
    return rod, np.array(ht), np.array(hs), chans, {c: (np.array(a), np.array(b)) for c, (a, b) in series.items()}


class Model:
    def __init__(self, rod, ht, hs, t_end):
        self.L = rod["length_m"]; self.rc = rod["rho_c_J_per_m3K"]
        self.dx = self.L / NCELL
        self.xc = (np.arange(NCELL) + 0.5) * self.dx
        self.xf = np.arange(NCELL + 1) * self.dx
        self.nsteps = int(np.ceil(t_end / DT))
        self.times = np.arange(self.nsteps + 1) * DT
        # setpoint held over each step (logged every 20 s on the main clock)
        self.s = np.interp(self.times[:-1], ht, hs, left=0.0)
        idx = np.searchsorted(ht, self.times[:-1] + 1e-9, side="right") - 1
        self.s = np.where(idx >= 0, hs[np.clip(idx, 0, None)], 0.0)

    def run(self, kf, tau, probes):
        N, dx, dt = NCELL, self.dx, DT
        g = kf[1:N] / dx
        g_end = kf[N] / (dx / 2)
        dia = np.zeros(N); dia[:-1] -= g; dia[1:] -= g; dia[-1] -= g_end
        cap = self.rc * dx
        ab = np.zeros((3, N))
        ab[0, 1:] = -0.5 * dt * g / cap
        ab[1] = 1 - 0.5 * dt * dia / cap
        ab[2, :-1] = -0.5 * dt * g / cap
        u = np.zeros(N); q = 0.0
        e = np.exp(-dt / tau)
        W = self._weights(probes)
        out = np.zeros((self.nsteps + 1, len(probes)))
        for n in range(self.nsteps):
            s = self.s[n]
            qn = s + (q - s) * e
            Au = dia * u
            Au[:-1] += g * u[1:]
            Au[1:] += g * u[:-1]
            rhs = u + 0.5 * dt * Au / cap
            rhs[0] += dt * 0.5 * (q + qn) / cap
            u = solve_banded((1, 1), ab, rhs)
            q = qn
            out[n + 1] = W @ u + self._surf_w * q / kf[0]
        return out

    def _weights(self, probes):
        N = NCELL
        W = np.zeros((len(probes), N))
        self._surf_w = np.zeros(len(probes))
        for j, p in enumerate(probes):
            if p <= self.xc[0]:
                # heater face: u0 + q*(dx/2)/k0, blended linearly to the first centre
                a = p / self.xc[0]
                W[j, 0] = 1.0
                self._surf_w[j] = (1 - a) * self.dx / 2
            elif p >= self.xc[-1]:
                W[j, -1] = (self.L - p) / (self.L - self.xc[-1])
            else:
                i = np.searchsorted(self.xc, p) - 1
                a = (p - self.xc[i]) / self.dx
                W[j, i] = 1 - a; W[j, i + 1] = a
        return W


def main(d, out_path):
    rod, ht, hs, chans, series = load(d)
    names = sorted(chans, key=lambda c: chans[c]["position_m"])
    probes = np.array([chans[c]["position_m"] for c in names])
    groups = sorted({chans[c]["logger"] for c in names} - {"main"})
    t_on = ht[np.argmax(hs > 0)]
    # --- per-channel zero and noise from the pre-heat readings ---
    ys, ts, base_res = [], [], []
    for c in names:
        tl, v = series[c]
        pre = tl < t_on - 300.0
        z = None
        base_res.append(v[pre]); ys.append(v); ts.append(tl)
    z0 = float(np.mean(np.concatenate(base_res)))
    base_res = [b - z0 for b in base_res]; ys = [v - z0 for v in ys]
    sigma = float(np.sqrt(np.mean(np.concatenate(base_res) ** 2)))
    t_end = max(t.max() for t in ts) + 400.0
    M = Model(rod, ht, hs, t_end)
    x_last = probes.max()
    nodes = np.concatenate([np.linspace(0.0, x_last, 13), [rod["length_m"]]])
    nk = len(nodes)
    gi = {g: i for i, g in enumerate(groups)}

    def kfun(logk):
        return np.exp(np.interp(M.xf, nodes, logk))

    def predict(theta, U=None):
        logk, ltau, offs = theta[:nk], theta[nk], theta[nk + 1:]
        if U is None:
            U = M.run(kfun(logk), np.exp(ltau), probes)
        pr = []
        for j, c in enumerate(names):
            lg = chans[c]["logger"]
            shift = 0.0 if lg == "main" else offs[gi[lg]]
            pr.append(np.interp(np.clip(ts[j] - shift, 0, None), M.times, U[:, j]))
        return pr, U

    y = np.concatenate(ys)
    D = np.diff(np.eye(nk - 1), 2, axis=0)
    D = np.hstack([D, np.zeros((D.shape[0], 1))])   # the cold-end node is not smoothed

    def residuals(theta, lam, U=None):
        pr, U = predict(theta, U)
        rd = (np.concatenate(pr) - y) / sigma
        return rd, np.sqrt(lam) * (D @ theta[:nk]), U

    def jac(theta, lam, U0, r0):
        cols = []
        for i in range(nk + 1):
            th = theta.copy(); h = 1e-4; th[i] += h
            ri, _, _ = residuals(th, lam)
            cols.append((ri - r0) / h)
        # clock offsets: analytic, the shifted series moves by -du/dt
        dU = np.gradient(U0, M.times, axis=0)
        for g, k in gi.items():
            col = []
            for j, c in enumerate(names):
                if chans[c]["logger"] != g:
                    col.append(np.zeros(len(ts[j]))); continue
                tt = np.clip(ts[j] - theta[nk + 1 + k], 0, None)
                col.append(-np.interp(tt, M.times, dU[:, j]) / sigma)
            cols.append(np.concatenate(col))
        return np.array(cols).T

    def fit(theta, lam, iters=25):
        mu = 1e-2
        rd, rr, U = residuals(theta, lam)
        cost = rd @ rd + rr @ rr
        for _ in range(iters):
            J = jac(theta, lam, U, rd)
            Jr = np.zeros((len(rr), len(theta))); Jr[:, :nk] = np.sqrt(lam) * D
            A = J.T @ J + Jr.T @ Jr
            gvec = J.T @ rd + Jr.T @ rr
            improved = False
            for _ in range(8):
                step = -np.linalg.solve(A + mu * np.diag(np.diag(A) + 1e-9), gvec)
                th2 = theta + step
                rd2, rr2, U2 = residuals(th2, lam)
                c2 = rd2 @ rd2 + rr2 @ rr2
                if c2 < cost:
                    theta, rd, rr, U, cost = th2, rd2, rr2, U2, c2
                    mu = max(mu / 3, 1e-6); improved = True
                    break
                mu *= 4
            if not improved or np.max(np.abs(step)) < 1e-5:
                break
        return theta, float(np.sqrt(np.mean(rd ** 2)))

    theta = np.concatenate([np.full(nk, np.log(30.0)), [np.log(120.0)], np.zeros(len(groups))])
    chosen = None
    for lam in [1e5, 1e4, 3e3, 1e3, 3e2, 1e2, 3e1, 1e1, 3.0, 1.0]:
        theta, rms = fit(theta, lam)
        chosen = theta.copy()
        if rms <= 1.10:
            break
    logk, ltau = chosen[:nk], chosen[nk]
    grid = np.array(rod["report_grid_m"])
    out = {"k_W_per_mK": [float(v) for v in np.exp(np.interp(grid, nodes, logk))],
           "heater_lag_s": float(np.exp(ltau)),
           "logger_offsets_s": {g: float(chosen[nk + 1 + i]) for g, i in gi.items()}}
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
