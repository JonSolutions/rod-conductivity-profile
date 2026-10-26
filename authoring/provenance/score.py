"""Score an estimate against the hidden truth of one experiment.

k_error:    relative RMS error of k on the report grid.
pred_rmse:  RMS error (K) at the thermocouple positions when the estimated
            k (linear between report-grid points; the true k beyond them)
            predicts a hidden validation heating schedule, compared with the
            true rod.  The true heater lag is used for both, so only the
            reported k is graded.
"""
import numpy as np
import rodsim as R

L, RHO_C = 0.40, 3.6e6


def score(truth, est, grid):
    kp = truth["kp"]
    grid = np.asarray(grid, float)
    k_true = R.k_profile(grid, kp)
    k_est = np.asarray(est["k_W_per_mK"], float)
    k_err = float(np.sqrt(np.mean(((k_est - k_true) / k_true) ** 2)))
    vt, vv = map(np.array, truth["val_sched"])
    pos = np.asarray(truth["pos"])

    def k_model(x):
        x = np.asarray(x, float)
        inside = x <= grid[-1]
        return np.where(inside, np.interp(x, grid, k_est), R.k_profile(x, kp))
    _, Ut = R.simulate(lambda x: R.k_profile(x, kp), L, RHO_C, truth["tau"], vt, vv, 10800, dt=4.0, N=160, probes=pos)
    _, Ue = R.simulate(k_model, L, RHO_C, truth["tau"], vt, vv, 10800, dt=4.0, N=160, probes=pos)
    pred = float(np.sqrt(np.mean((Ue - Ut) ** 2)))
    return {"k_error": k_err, "pred_rmse": pred}
