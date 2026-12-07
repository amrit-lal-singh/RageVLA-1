#!/usr/bin/env python3
"""LIBERO-PRO table from a pass-major run (run_eval.py --pass-major --modes file): success rate per suite x column, in the leaderboard layout
(Goal, Spatial, 10, Object x Obj Pos Sem Task Env; Total = mean of the 20 PRO cells), plus the standard LIBERO column.
Reportable only when every cell has 10 tasks x 50 initial states = 500 episodes; until then it prints the number of complete passes.
usage: pro_table_summary.py runs/eval/NAME [--per-pass]"""
import json, sys, collections
from pathlib import Path
d = Path(sys.argv[1]); R = [json.loads(l) for l in open(d / "results.jsonl")]
SU = [("libero_goal", "Goal"), ("libero_spatial", "Spatial"), ("libero_10", "10"), ("libero_object", "Object")]; CO = [("obj", "Obj"), ("pos", "Pos"), ("sem", "Sem"), ("task", "Task"), ("env", "Env")]
cell = collections.defaultdict(list); per_ep = collections.Counter()
for r in R: cell[(r["suite"], r["column"])].append(r["completed"]); per_ep[r["ep"]] += 1
ntask = collections.Counter((r["suite"], r["column"]) for r in R if r["ep"] == 0)
full = sorted(e for e, n in per_ep.items() if n >= 240); passes = 0
while passes in full: passes += 1
f = lambda k: (sum(cell[k]) / len(cell[k])) if cell[k] else float("nan")
print(f"episodes {len(R)} / 12000 | complete passes (initial states 0..k-1 for all 240 column x task pairs): {passes} / 50 | errors {sum(1 for r in R if r.get('error'))}")
print(f"{'':8s}" + "".join(f"{s:>8s}" for _, s in SU))
for c, cn in [("std", "Std")] + CO: print(f"{cn:8s}" + "".join(f"{f((s, c)):8.3f}" for s, _ in SU) + f"   n={[len(cell[(s, c)]) for s, _ in SU]}")
pro = [f((s, c)) for s, _ in SU for c, _ in CO if cell[(s, c)]]; print(f"Total (mean of {len(pro)} PRO cells) {sum(pro) / max(len(pro), 1):.3f}")
print("leaderboard row:", " ".join(f"{f((s, c)):.2f}" for s, _ in SU for c, _ in CO), f"{sum(pro) / max(len(pro), 1):.2f}")
if "--per-pass" in sys.argv:
    for e in sorted(per_ep):
        rr = [r for r in R if r["ep"] == e]; print(f"state {e:2d}: n={len(rr)} " + " ".join(f"{c}={sum(r['completed'] for r in rr if r['column'] == c) / max(1, sum(1 for r in rr if r['column'] == c)):.2f}" for c in ["std", "obj", "pos", "sem", "task", "env"]))
