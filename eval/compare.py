"""
Paired comparison of two scored runs on asserted-set F1 (score.py writes <run>.scores.json).

Reports means on all shared items, on the original 35 (seed 2027) and on the items added with --extend
(seed 2027-extend, unseen while the planner fixes were made), with a paired bootstrap 95% CI of B - A.

Run: cd eval && python compare.py output/runs/A.scores.json output/runs/B.scores.json
     With repeats, give comma-separated runs per system; each item's score is averaged over its runs first:
     python compare.py output/runs/full_r1.scores.json,output/runs/full_r2.scores.json,... output/runs/single_r1...
"""

import json
import random
import statistics
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent


def bootstrap(diffs, n=10000, seed=0):
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def load(spec):
    """Per-item rows from one or more runs; aF1 averaged over the runs that contain the item."""
    paths = [Path(p) for p in spec.split(",")]
    runs = [{r["id"]: r for r in json.loads(p.read_text())} for p in paths]
    merged = {}
    for i in set.intersection(*(set(r) for r in runs)):
        merged[i] = dict(runs[0][i], aF1=statistics.mean(r[i]["aF1"] for r in runs))
    run_means = [statistics.mean(r[i]["aF1"] for i in merged) for r in runs]
    return merged, paths, run_means


def main():
    (a, a_paths, a_runs), (b, b_paths, b_runs) = load(sys.argv[1]), load(sys.argv[2])
    if len(a_paths) > 1 or len(b_paths) > 1:
        fmt = lambda xs: ", ".join(f"{x:.2f}" for x in xs)
        print(f"run means  A: {fmt(a_runs)}  (spread {max(a_runs) - min(a_runs):.2f})")
        print(f"run means  B: {fmt(b_runs)}  (spread {max(b_runs) - min(b_runs):.2f})")
    items = {}  # both item sets: the dev benchmark and the template set (paper Table 2)
    for name in ("benchmark_draft.jsonl", "template_dataset.jsonl"):
        items.update({json.loads(l)["id"]: json.loads(l) for l in open(EVAL_DIR / "output" / name)})
    shared = sorted(set(a) & set(b))
    added = {i for i in shared if str(items.get(i, {}).get("sample_seed", "")).endswith("extend")}
    print(f"A = {', '.join(p.name for p in a_paths)}\nB = {', '.join(p.name for p in b_paths)}")
    for label, ids in [("all", shared), ("original", [i for i in shared if i not in added]),
                       ("added (unseen)", sorted(added))]:
        if not ids:
            continue
        diffs = [b[i]["aF1"] - a[i]["aF1"] for i in ids]
        lo, hi = bootstrap(diffs) if len(ids) > 1 else (float("nan"), float("nan"))
        wins = sum(d > 0 for d in diffs)
        losses = sum(d < 0 for d in diffs)
        print(f"  {label:15} n={len(ids):2d}  A={statistics.mean(a[i]['aF1'] for i in ids):.2f}  "
              f"B={statistics.mean(b[i]['aF1'] for i in ids):.2f}  B-A={statistics.mean(diffs):+.2f} "
              f"[{lo:+.2f}, {hi:+.2f}]  B wins {wins}, loses {losses}")
    families = sorted({a[i]["family"] for i in shared})
    print("  per family (A -> B): " + "; ".join(
        f"{f} {statistics.mean(a[i]['aF1'] for i in shared if a[i]['family'] == f):.2f} -> "
        f"{statistics.mean(b[i]['aF1'] for i in shared if b[i]['family'] == f):.2f}" for f in families))


if __name__ == "__main__":
    main()
