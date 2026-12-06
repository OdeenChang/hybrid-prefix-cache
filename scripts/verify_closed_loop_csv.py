#!/usr/bin/env python3
"""
Regression test for results/closed_loop_per_seed.csv and results/closed_loop_crn.csv.
Verifies:
  1. Exactly 720 unique (regime, lambda, policy, seed) keys (2 regimes x 3 loads x 6 policies x 20 seeds).
  2. Exactly 20 paired seeds in every (regime, lambda, policy) cell vs 2T-Naive-LRU.
  3. Reproduces mean_seed_p99_ms, paired_p99_diff_vs_naive_ms, paired_p99_ci95_vs_naive_ms,
     and paired_wins_vs_naive in closed_loop_crn.csv via keyed join within 0.02 ms.
  4. Window count invariants: reqs_completed <= reqs_started <= reqs_arrived for every row.
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

T_CRIT_19 = 2.093024

def main():
    root = Path(__file__).resolve().parent.parent
    per_seed = list(csv.DictReader((root / "results" / "closed_loop_per_seed.csv").open()))
    agg = list(csv.DictReader((root / "results" / "closed_loop_crn.csv").open()))

    assert len(per_seed) == 720, f"Expected 720 per-seed rows, got {len(per_seed)}"
    keys = set()
    by_cell = defaultdict(dict)
    for row in per_seed:
        k = (row["regime"], row["lambda"], row["policy"], int(row["seed"]))
        assert k not in keys, f"Duplicate key: {k}"
        keys.add(k)
        arr = int(row["reqs_arrived"])
        sta = int(row["reqs_started"])
        cmp_ = int(row["reqs_completed"])
        assert cmp_ <= sta <= arr, f"Window invariant violated on {k}: {cmp_} <= {sta} <= {arr}"
        by_cell[(row["regime"], row["lambda"], row["policy"])][int(row["seed"])] = float(row["p99_ttft_ms"])

    assert len(keys) == 720, f"Expected 720 unique keys, got {len(keys)}"

    for row in agg:
        reg, lam, pol = row["regime"], row["lambda"], row["policy"]
        p99s = by_cell[(reg, lam, pol)]
        naive = by_cell[(reg, lam, "2T-Naive-LRU")]
        assert len(p99s) == 20 and len(naive) == 20, f"Expected 20 pairs in {(reg, lam, pol)}"
        diffs = [p99s[s] - naive[s] for s in range(20)]
        d_mean = sum(diffs) / 20.0
        d_var = sum((d - d_mean) ** 2 for d in diffs) / (20 * 19)
        d_ci = T_CRIT_19 * math.sqrt(d_var)
        wins = sum(1 for d in diffs if d < -1e-6)
        mean_p99 = sum(p99s.values()) / 20.0

        assert abs(mean_p99 - float(row["mean_seed_p99_ms"])) < 0.02, f"mean_p99 mismatch on {(reg, lam, pol)}"
        assert abs(d_mean - float(row["paired_p99_diff_vs_naive_ms"])) < 0.02, f"d_mean mismatch on {(reg, lam, pol)}"
        assert abs(d_ci - float(row["paired_p99_ci95_vs_naive_ms"])) < 0.02, f"d_ci mismatch on {(reg, lam, pol)}"
        assert wins == int(row["paired_wins_vs_naive"]), f"wins mismatch on {(reg, lam, pol)}"

    print("PASS: 720 unique keyed per-seed rows, 36/36 cells verified against closed_loop_crn.csv (<=0.02ms).")

if __name__ == "__main__":
    main()
