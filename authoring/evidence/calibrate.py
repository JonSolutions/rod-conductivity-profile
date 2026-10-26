"""Run an estimator over seeded experiments and score it against the truth.

    python3 calibrate.py ESTIMATOR.py SEED_START COUNT OUT.jsonl
"""
import json, os, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "provenance"))
import generate as G, score as S

est_path, s0, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
with open(out, "a") as fh:
    for seed in range(s0, s0 + n):
        d = tempfile.mkdtemp()
        tr = G.make(seed); G.write(tr, d)
        t = time.time()
        r = subprocess.run(["python3", est_path, d, d + "/est.json"], capture_output=True, text=True, timeout=600)
        dt = time.time() - t
        if r.returncode != 0:
            rec = {"seed": seed, "error": r.stderr[-300:], "sec": dt}
        else:
            rod = json.load(open(d + "/rod.json"))
            rec = {"seed": seed, "sec": round(dt, 1), **S.score(tr, json.load(open(d + "/est.json")), rod["report_grid_m"])}
        fh.write(json.dumps(rec) + "\n"); fh.flush()
