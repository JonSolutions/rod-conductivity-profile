"""Regenerate every shipped run from its seed (run from this directory).

Visible: environment/data/exp1 (seed 11), exp2 (seed 12).
Held-out: tests/heldout/run01..run08 (seeds 5000-5007), data plus truth.json.
Calibration seeds 1000-1029 are used only by authoring/evidence/calibrate.py.
"""
import os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate as G

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for name, seed in (("exp1", 11), ("exp2", 12)):
    d = f"{ROOT}/environment/data/{name}"; shutil.rmtree(d, ignore_errors=True)
    G.write(G.make(seed), d)
for i in range(8):
    base = f"{ROOT}/tests/heldout/run{i + 1:02d}"; shutil.rmtree(base, ignore_errors=True); os.makedirs(base)
    G.write(G.make(5000 + i), base + "/data", base + "/truth.json")
print("regenerated 2 visible and 8 held-out runs")
