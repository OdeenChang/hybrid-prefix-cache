#!/usr/bin/env python3
"""
Exact Causal HiGHS MILP Offline Oracle for Paper C:
Coupled Heterogeneous Prefix Caching (KV Blocks + Recurrent State Checkpoints)

Fixes & Verifies:
1. Causal checkpoint & KV generation: a node u at depth d(u) on path[t] can only
   be newly materialized at step t if step t resumes at depth k < d(u) (i.e., the
   forward pass actually executes through u):
       y[t, u] <= y[t-1, u] + sum_{k < d(u)} h[t, k]
       x[t, u] <= x[t-1, u] + sum_{k < d(u)} h[t, k]
2. Unit test on [a,b], [a,b], [a,c] (M=4, gamma=2, alpha=1, beta=0): exact saved = 2/6.
3. Exact Price of Alignment (OPT_Coupled vs OPT_Align(S=gamma)) at 0.0 MIP gap across
   30 random multi-turn/branching traces (both beta=0.05 and beta=0.0).
4. Zero-Orphan optimality verification on all 30 causal trajectories.
"""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix


def solve_exact_coupled_offline(reqs, M, gamma, alpha=1.0, beta=0.05,
                                align_stride=None, enforce_zero_orphan=False):
    # Build prefix tree (0 = virtual root)
    parent = [0]
    depth = [0]
    children = [{}]
    paths = []
    for req in reqs:
        cur = 0
        p = []
        for b in req:
            if b not in children[cur]:
                nid = len(parent)
                children[cur][b] = nid
                parent.append(cur)
                depth.append(depth[cur] + 1)
                children.append({})
            cur = children[cur][b]
            p.append(cur)
        paths.append(p)

    N = len(parent) - 1  # nodes 1..N
    T = len(reqs)

    # Precompute subtree descendants (including self) for optional Zero-Orphan check
    subtree = [[u] for u in range(N + 1)]
    for u in range(N, 0, -1):
        p = parent[u]
        if p >= 1:
            subtree[p].extend(subtree[u])

    off_x = 0
    off_y = T * N
    off_h = 2 * T * N
    h_starts = []
    cur_h = off_h
    for p in paths:
        h_starts.append(cur_h)
        cur_h += len(p) + 1
    n_vars = cur_h

    c = np.zeros(n_vars)
    lb = np.zeros(n_vars)
    ub = np.ones(n_vars)

    def range_cost(k):
        return k * alpha + beta * k * (k - 1) * 0.5

    for t, p in enumerate(paths):
        for k in range(1, len(p) + 1):
            c[h_starts[t] + k] = -range_cost(k)

    # Alignment constraint
    if align_stride is not None:
        for t in range(T):
            for u in range(1, N + 1):
                if depth[u] % align_stride != 0:
                    ub[off_y + t * N + (u - 1)] = 0.0

    rows, cols, vals = [], [], []
    lhs, rhs = [], []
    r_idx = 0

    def add_row(entries, lo, hi):
        nonlocal r_idx
        for col, val in entries:
            rows.append(r_idx)
            cols.append(col)
            vals.append(val)
        lhs.append(lo)
        rhs.append(hi)
        r_idx += 1

    # 1. Capacity per step t
    for t in range(T):
        ent = []
        for u in range(1, N + 1):
            ent.append((off_x + t * N + (u - 1), 1.0))
            ent.append((off_y + t * N + (u - 1), float(gamma)))
        add_row(ent, -np.inf, float(M))

    # 2. Prefix closure (x[t,u] <= x[t,parent(u)]) & Interleaved Hybrid Law (y[t,u] <= x[t,u])
    for t in range(T):
        for u in range(1, N + 1):
            xu = off_x + t * N + (u - 1)
            yu = off_y + t * N + (u - 1)
            add_row([(yu, 1.0), (xu, -1.0)], -np.inf, 0.0)
            par = parent[u]
            if par >= 1:
                xp = off_x + t * N + (par - 1)
                add_row([(xu, 1.0), (xp, -1.0)], -np.inf, 0.0)
            if enforce_zero_orphan:
                # x[t, u] <= sum_{v in subtree(u)} y[t, v]
                ent = [(xu, 1.0)] + [(off_y + t * N + (v - 1), -1.0) for v in subtree[u]]
                add_row(ent, -np.inf, 0.0)

    # 3. Exact Causal Generation:
    #    - Off-path nodes cannot be newly created.
    #    - On-path node u at depth d(u) can ONLY be newly created if step t resumed at k < d(u)
    #      (i.e. forward pass actually computed state u).
    for t, p in enumerate(paths):
        pos_map = {u: idx + 1 for idx, u in enumerate(p)}  # node -> depth (1..len(p))
        for u in range(1, N + 1):
            xu = off_x + t * N + (u - 1)
            yu = off_y + t * N + (u - 1)
            if u not in pos_map:
                if t == 0:
                    ub[xu] = 0.0
                    ub[yu] = 0.0
                else:
                    add_row([(xu, 1.0), (off_x + (t - 1) * N + (u - 1), -1.0)], -np.inf, 0.0)
                    add_row([(yu, 1.0), (off_y + (t - 1) * N + (u - 1), -1.0)], -np.inf, 0.0)
            else:
                if t >= 1:
                    d_u = pos_map[u]
                    # y[t, u] - y[t-1, u] - sum_{k=0}^{d_u - 1} h[t, k] <= 0
                    h_terms = [(h_starts[t] + k, -1.0) for k in range(d_u)]
                    add_row([(yu, 1.0), (off_y + (t - 1) * N + (u - 1), -1.0)] + h_terms, -np.inf, 0.0)
                    add_row([(xu, 1.0), (off_x + (t - 1) * N + (u - 1), -1.0)] + h_terms, -np.inf, 0.0)

    # 4. Hit selection: sum_k h[t,k] == 1, and h[t,k] <= y[t-1, path[t][k-1]]
    for t, p in enumerate(paths):
        add_row([(h_starts[t] + k, 1.0) for k in range(len(p) + 1)], 1.0, 1.0)
        for k in range(1, len(p) + 1):
            hk = h_starts[t] + k
            if t == 0:
                ub[hk] = 0.0
            else:
                u = p[k - 1]
                add_row([(hk, 1.0), (off_y + (t - 1) * N + (u - 1), -1.0)], -np.inf, 0.0)

    A = csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    res = milp(
        c=c,
        integrality=np.ones(n_vars),
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, lhs, rhs),
        options={"mip_rel_gap": 0.0},
    )
    assert res.success, f"MILP failed: {res.message}"
    total_comp = sum(range_cost(len(p)) for p in paths)
    saved = -res.fun
    return saved, total_comp, 100.0 * saved / total_comp


def main():
    # Unit test: causal generation counterexample [a,b], [a,b], [a,c]
    # M=4, gamma=2, alpha=1, beta=0: cannot materialize shallower checkpoint 'a' on a full hit at 'b'!
    saved_u, tot_u, _ = solve_exact_coupled_offline(
        [[1, 2], [1, 2], [1, 3]], M=4, gamma=2, alpha=1.0, beta=0.0
    )
    assert abs(saved_u - 2.0) < 1e-6 and abs(tot_u - 6.0) < 1e-6, (
        f"Causal unit test failed: got {saved_u}/{tot_u}, expected 2/6"
    )
    print(f"[Causal Unit Test] [a,b],[a,b],[a,c] (M=4,g=2): saved = {saved_u:.1f}/{tot_u:.1f} (PASS: exact 2/6)")

    rng = np.random.default_rng(20261204)
    gamma = 4
    M = 14
    n_trials = 30

    traces = []
    for _ in range(n_trials):
        sys_prompt = [100 + i for i in range(int(rng.integers(2, 5)))]
        reqs = []
        hist = list(sys_prompt)
        for _t in range(10):
            if rng.random() < 0.35:
                cut = int(rng.integers(len(sys_prompt), max(len(sys_prompt) + 1, len(hist))))
                hist = hist[:cut]
            add_len = int(rng.integers(1, 4))
            for _ in range(add_len):
                hist.append(int(rng.integers(1000, 99999)))
            if len(hist) > 10:
                hist = list(sys_prompt) + [int(rng.integers(1000, 99999)) for _ in range(2)]
            reqs.append(list(hist))
        traces.append(reqs)

    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_csv = []

    for beta in [0.05, 0.0]:
        opt_csrs, opt_zo_csrs, align_csrs = [], [], []
        for idx, reqs in enumerate(traces):
            _, _, csr_opt = solve_exact_coupled_offline(reqs, M=M, gamma=gamma, alpha=1.0, beta=beta, align_stride=None)
            _, _, csr_zo = solve_exact_coupled_offline(reqs, M=M, gamma=gamma, alpha=1.0, beta=beta, align_stride=None, enforce_zero_orphan=True)
            _, _, csr_aln = solve_exact_coupled_offline(reqs, M=M, gamma=gamma, alpha=1.0, beta=beta, align_stride=gamma)
            assert abs(csr_opt - csr_zo) < 1e-5, f"Zero-orphan mismatch on trial {idx}: {csr_opt} vs {csr_zo}"
            opt_csrs.append(csr_opt)
            opt_zo_csrs.append(csr_zo)
            align_csrs.append(csr_aln)
            rows_csv.append({
                "beta": beta, "trial": idx,
                "opt_coupled_csr": f"{csr_opt:.6f}",
                "opt_zero_orphan_csr": f"{csr_zo:.6f}",
                "opt_align_csr": f"{csr_aln:.6f}",
                "gap_pp": f"{csr_opt - csr_aln:.6f}",
            })

        mean_opt = float(np.mean(opt_csrs))
        mean_aln = float(np.mean(align_csrs))
        diffs = np.array(opt_csrs) - np.array(align_csrs)
        max_gap = float(np.max(diffs))
        zero_align_cnt = int(np.sum(np.array(align_csrs) < 1e-6))
        print(f"\n=== Exact Causal HiGHS Coupled MILP ({n_trials} branching traces, M={M}, gamma={gamma}, beta={beta}, 0-gap) ===")
        print(f"  Mean Exact Offline OPT_Coupled CSR : {mean_opt:.2f}% (Zero-Orphan max diff = {np.max(np.abs(np.array(opt_csrs)-np.array(opt_zo_csrs))):.2e})")
        print(f"  Mean Exact Offline OPT_Align(S=g)  : {mean_aln:.2f}% (Price of Alignment = -{mean_opt - mean_aln:.2f} pp)")
        print(f"  Max Single-Trace Alignment Penalty : -{max_gap:.2f} pp")
        print(f"  Traces where OPT_Align hit 0.00%   : {zero_align_cnt}/{n_trials}")
        assert mean_opt > mean_aln + 10.0, "Expected large Price of Alignment!"

    with open(out_dir / "milp_traces.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["beta", "trial", "opt_coupled_csr", "opt_zero_orphan_csr", "opt_align_csr", "gap_pp"])
        w.writeheader()
        w.writerows(rows_csv)
    print("\nPASS: Exact Causal MILP & Zero-Orphan Optimality verified on all 30 traces (0.0 MIP gap)!")


if __name__ == "__main__":
    main()
