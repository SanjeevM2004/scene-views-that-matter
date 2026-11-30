"""Aggregate counting-probe results over seeds.

  python scripts/summarize_counts.py runs/exp1/d768

Per metric: mean +- std over seeds per mode and K, then paired per-seed differences vs `raw`
(same seed and K => identical test view subsets). Lower MAE is better.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
res = defaultdict(dict)
for f in sorted(root.glob("seed*/count_*.json")):
    d = json.loads(f.read_text())
    for r in d["rows"]:
        res[d["mode"]][(d["seed"], r["k"])] = r
order = ["mean", "raw", "raw2x2", "raw+pose", "untrained", "student", "supervised", "raw+untrained", "raw+student"]
modes = [m for m in order if m in res]
ks = sorted({k for m in res for (_, k) in res[m]})
seeds = sorted({s for m in res for (s, _) in res[m]})
print(f"seeds {seeds}")
for metric in ["mae_present", "acc_present", "mae_present_seen", "mae_present_unseen", "mae_all"]:
    print(f"\n{metric} (mean +- std over seeds)")
    print("mode".ljust(15) + "".join(f"K={k}".rjust(18) for k in ks))
    for m in modes:
        row = m.ljust(15)
        for k in ks:
            v = np.array([res[m][(s, k)][metric] for s in seeds if (s, k) in res[m]])
            row += (f"{v.mean():.3f} +- {v.std(ddof=1) if len(v) > 1 else 0:.3f}" if len(v) else "-").rjust(18)
        print(row)
print("\npaired difference in mae_present vs raw (mean [min, max] over seeds; negative = better than raw)")
for m in modes:
    if m == "raw" or "raw" not in res:
        continue
    row = m.ljust(15)
    for k in ks:
        d = np.array([res[m][(s, k)]["mae_present"] - res["raw"][(s, k)]["mae_present"]
                      for s in seeds if (s, k) in res[m] and (s, k) in res["raw"]])
        row += (f"{d.mean():+.3f} [{d.min():+.3f},{d.max():+.3f}]" if len(d) else "-").rjust(18)
    print(row)
present = [res["raw"][(s, k)]["n_present_unseen"] / res["raw"][(s, k)]["n_present"]
           for s in seeds for k in ks if (s, k) in res.get("raw", {})]
if present:
    print("\nshare of present classes not visible in any context view (raw rows), by K:",
          {k: round(float(np.mean([res['raw'][(s, k)]['n_present_unseen'] / res['raw'][(s, k)]['n_present']
                                   for s in seeds if (s, k) in res['raw']])), 3) for k in ks})
