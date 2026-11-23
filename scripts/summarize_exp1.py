"""Aggregate probe results over seeds.

  python scripts/summarize_exp1.py runs/exp1/d768

Prints test mAP mean +- std per mode and K, then paired per-seed differences
against `raw` (same seed => same test subsets), which is the comparison that
matters for the pass criterion.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
res = defaultdict(dict)                       # res[mode][(seed, k)] = dict
for f in sorted(root.glob("seed*/probe_*.json")):
    d = json.loads(f.read_text())
    for r in d["rows"]:
        res[d["mode"]][(d["seed"], r["k"])] = r
modes = [m for m in ["raw", "untrained", "student", "raw+untrained", "raw+student"] if m in res]
ks = sorted({k for m in res for (_, k) in res[m]})
seeds = sorted({s for m in res for (s, _) in res[m]})
print(f"seeds {seeds}; cells = test mAP mean +- std (n seeds)")
print("mode".ljust(15) + "".join(f"K={k}".rjust(20) for k in ks))
for m in modes:
    row = m.ljust(15)
    for k in ks:
        v = np.array([res[m][(s, k)]["test_map"] for s in seeds if (s, k) in res[m]])
        row += (f"{v.mean():.4f} +- {v.std(ddof=1) if len(v) > 1 else 0:.4f} ({len(v)})").rjust(20)
    print(row)
for key in ["seen", "unseen"]:
    print(f"\n{key} AP")
    for m in modes:
        row = m.ljust(15)
        for k in ks:
            v = np.array([res[m][(s, k)][key] for s in seeds if (s, k) in res[m]])
            row += f"{v.mean():.4f}".rjust(20)
        print(row)
print("\npaired difference vs raw (mean over seeds, [min, max])")
for m in modes:
    if m == "raw":
        continue
    row = m.ljust(15)
    for k in ks:
        d = np.array([res[m][(s, k)]["test_map"] - res["raw"][(s, k)]["test_map"]
                      for s in seeds if (s, k) in res[m] and (s, k) in res["raw"]])
        row += (f"{d.mean():+.4f} [{d.min():+.3f},{d.max():+.3f}]" if len(d) else "-").rjust(20)
    print(row)
