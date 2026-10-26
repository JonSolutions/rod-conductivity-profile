"""Truth simulator for a heated rod (authoring and verifier use only).

Physics: rho_c * du/dt = d/dx( k(x) du/dx ) on 0 < x < L, u = temperature rise
above ambient.  Heat enters at x = 0 with flux q(t) (W/m^2): -k du/dx = q.
The far end x = L is held at ambient (u = 0).  The heater follows its
controller setpoint s(t) with a first-order lag: tau dq/dt = s - q.

Discretisation: cell-centred finite volumes (N cells), Crank-Nicolson in time
with a constant step; the heater lag is integrated exactly for piecewise-
constant setpoints.  The truth runs use a much finer grid than any estimator
is expected to use.
"""
import numpy as np
from scipy.linalg import solve_banded


def k_profile(x, p):
    """Two alloys joined by a smooth transition, plus a local variation."""
    s = 1.0 / (1.0 + np.exp(-(x - p["x_w"]) / p["w"]))
    base = p["k_a"] + (p["k_b"] - p["k_a"]) * s
    return base * (1.0 + p["bump"] * np.exp(-((x - p["x_c"]) / p["s_c"]) ** 2))


def setpoint_at(t, sched_t, sched_v):
    idx = np.searchsorted(sched_t, t, side="right") - 1
    return np.where(idx >= 0, sched_v[np.clip(idx, 0, None)], 0.0)


def simulate(kfun, L, rho_c, tau, sched_t, sched_v, t_end, dt=2.0, N=240, probes=()):
    """Return (times, U) with U[:, j] the temperature at probe positions."""
    dx = L / N
    xc = (np.arange(N) + 0.5) * dx
    xf = np.arange(N + 1) * dx
    kf = kfun(xf)
    g = kf[1:N] / dx
    g_end = kf[N] / (dx / 2)
    A_diag = np.zeros(N); A_up = np.zeros(N); A_lo = np.zeros(N)
    A_diag[:-1] -= g; A_diag[1:] -= g
    A_up[1:] = g; A_lo[:-1] = g
    A_diag[-1] -= g_end
    cap = rho_c * dx
    ab = np.zeros((3, N))
    ab[0, 1:] = -0.5 * dt * A_up[1:] / cap
    ab[1, :] = 1.0 - 0.5 * dt * A_diag / cap
    ab[2, :-1] = -0.5 * dt * A_lo[:-1] / cap

    def apply_A(u):
        r = A_diag * u
        r[:-1] += A_up[1:] * u[1:]
        r[1:] += A_lo[:-1] * u[:-1]
        return r
    nsteps = int(round(t_end / dt))
    times = np.arange(nsteps + 1) * dt
    u = np.zeros(N)
    q = 0.0
    probes = np.asarray(probes, float)
    k0 = kf[0]
    out = np.zeros((nsteps + 1, len(probes)))

    def read(u, q):
        vals = np.interp(probes, xc, u)
        surf = u[0] + q * (dx / 2) / k0
        vals = np.where(probes < xc[0], surf + (u[0] - surf) * probes / xc[0], vals)
        last = probes > xc[-1]
        vals = np.where(last, u[-1] * (L - probes) / (L - xc[-1]), vals)
        return vals
    out[0] = read(u, q)
    for n in range(nsteps):
        t0 = times[n]
        s = float(setpoint_at(t0 + 1e-9, sched_t, sched_v))
        e = np.exp(-dt / tau)
        q_new = s + (q - s) * e
        q_mid = 0.5 * (q + q_new)
        rhs = u + 0.5 * dt * apply_A(u) / cap
        rhs[0] += dt * q_mid / cap
        u = solve_banded((1, 1), ab, rhs)
        q = q_new
        out[n + 1] = read(u, q)
    return times, out
