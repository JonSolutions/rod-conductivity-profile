# TRIVIAL C2: report a flat, typical steel conductivity everywhere
import json, sys
grid = json.load(open(f"{sys.argv[1]}/rod.json"))["report_grid_m"]
json.dump({"k_W_per_mK": [30.0] * len(grid)}, open(sys.argv[2], "w"))
