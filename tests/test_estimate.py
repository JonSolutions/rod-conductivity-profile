"""Verifier: re-run the submitted estimator on held-out runs and score it.

Only /app/estimate.py is collected.  It runs on each held-out run (data only;
the truth files stay in /tests, unreadable to it) as an unprivileged user with
a CPU limit.  Each run is scored against its hidden truth:

* k_error:   relative RMS error of the reported k on the report grid;
* pred_rmse: RMS error (K) at the thermocouple positions when the reported k
             predicts a hidden validation heating schedule (same true heater
             lag for truth and estimate, so only k is graded).

A run passes when both are within tolerance; the task passes when at least
MIN_PASS of the held-out runs pass.  Every number goes to metrics.json.
"""
import json
import os
import pathlib
import resource
import shutil
import signal
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, "/tests")
import score as S  # noqa: E402

ROOT = pathlib.Path("/tests")
ARTIFACT = pathlib.Path("/app/estimate.py")
RUNS = sorted(p for p in (ROOT / "heldout").iterdir() if p.is_dir())
TOL_K = 0.10
TOL_P = 0.03
MIN_PASS = 7
CPU_SECONDS = 600
UID = GID = 65534


def _limits():
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS))
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024 ** 3, 4 * 1024 ** 3))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.setgroups([])
    os.setgid(GID)
    os.setuid(UID)


def run_one(run_dir):
    work = pathlib.Path(tempfile.mkdtemp(prefix="rod-", dir="/tmp"))
    try:
        data = work / "data"
        shutil.copytree(run_dir / "data", data)
        shutil.copyfile(ARTIFACT, work / "estimate.py")
        out = work / "out"
        out.mkdir()
        for p in [work, data, *data.iterdir(), work / "estimate.py"]:
            os.chown(p, 0, 0)
            os.chmod(p, 0o555 if p.is_dir() else 0o444)
        os.chown(out, UID, GID)
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(out), "PYTHONDONTWRITEBYTECODE": "1",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MPLCONFIGDIR": str(out)}
        proc = subprocess.Popen(["python3", str(work / "estimate.py"), str(data), str(out / "k.json")],
                                cwd=str(out), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, text=True, preexec_fn=_limits, start_new_session=True)
        try:
            _, err = proc.communicate(timeout=CPU_SECONDS * 2)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            return {"error": "timed out"}
        if proc.returncode != 0:
            return {"error": f"exit {proc.returncode}: {err[-400:]}"}
        try:
            est = json.loads((out / "k.json").read_text())
            k = est["k_W_per_mK"]
        except Exception as exc:  # noqa: BLE001
            return {"error": f"unreadable output: {exc}"}
        return {"k": k}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_artifact_present():
    assert ARTIFACT.is_file(), "missing /app/estimate.py"


def test_heldout_runs():
    assert ARTIFACT.is_file(), "missing /app/estimate.py"
    results = {}
    for run_dir in RUNS:
        truth = json.loads((run_dir / "truth.json").read_text())
        grid = json.loads((run_dir / "data" / "rod.json").read_text())["report_grid_m"]
        got = run_one(run_dir)
        rec = {"passed": False}
        if "error" in got:
            rec["error"] = got["error"]
        else:
            k = got["k"]
            ok_shape = isinstance(k, list) and len(k) == len(grid) and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) and v > 0 for v in k)
            if not ok_shape:
                rec["error"] = "k_W_per_mK must be one positive finite number per report_grid_m point"
            else:
                sc = S.score(truth, {"k_W_per_mK": [float(v) for v in k]}, grid)
                rec.update(sc)
                rec["passed"] = sc["k_error"] <= TOL_K and sc["pred_rmse"] <= TOL_P
        results[run_dir.name] = rec
    n_pass = sum(r["passed"] for r in results.values())
    summary = {"runs": results, "passed": n_pass, "required": MIN_PASS,
               "tolerances": {"k_error": TOL_K, "pred_rmse_K": TOL_P}}
    pathlib.Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
    pathlib.Path("/logs/verifier/metrics.json").write_text(json.dumps(summary, indent=1))
    assert n_pass >= MIN_PASS, f"{n_pass}/{len(RUNS)} held-out runs within tolerance (need {MIN_PASS}): " + \
        json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in results.items()})
