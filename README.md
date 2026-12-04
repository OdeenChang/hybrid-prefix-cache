# The Alignment Cliff and the Asymmetric State Law: Coupled Single- and Multi-Tier Prefix Caching for Hybrid Linear–Sparse LLMs

**Author**: Yuyang Zhang (`OdeenZhang` / `OdeenChang`, Chengdu University of Technology)  
**License**: Apache-2.0

Self-contained reproducible artifact for Paper C (C++20/OpenMP/`libzstd` 1.26B-block streaming simulator with hard per-request capacity & prefix-closure assertions, exact causal HiGHS coupled MILP verifier, 20-seed True-CRN true closed-loop queueing simulator with exact piecewise-NHPP arrivals, repo-local RTX 5060 8GB + Samsung PM9C1a profiling JSON, and LaTeX manuscript).

## Quick Reproduction

All scripts accept `DATA_DIR=/path/to/traces` (no hardcoded machine paths required for reproduction or figure rebuilding):

```bash
make verify   # Verify Theorems 1-3, Prop. 4, and Reviewer #2 counterexamples -> results/theorems_verified.txt
make milp     # Exact causal HiGHS coupled MILP (0.0 MIP gap, 30 traces) -> results/milp_verified.txt & results/milp_traces.csv
make bench    # Self-tests + 15K stride sweep + Mooncake + FULL freeinference (656M) + FULL chutes (604M)
make ablation # Same-budget gamma, S_anc/gamma, beta/alpha, p_prior, and DRAM/NVMe Pareto sweeps -> results/sensitivity_sweeps.csv
make crn      # 20-seed True-CRN true closed-loop queueing study -> results/closed_loop_crn.csv & closed_loop_per_seed.csv
make figures  # Rebuild all 5 vector PDF figures directly from repo-local CSV/JSON files
make paper    # Build figures + compile paper/main.pdf & double-blind paper/main_anonymous.pdf (0 identity leaks)
```

## Input Data Index & SHA-256 Checksums

Place the four public production traces in `$DATA_DIR`:

| File | Source | Scale | SHA-256 |
|---|---|---|---|
| `conversation_trace.jsonl` | Mooncake FAST'25 | 12,031 reqs / 288,500 blocks (512-tok) | `b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df` |
| `toolagent_trace.jsonl` | Mooncake FAST'25 | 23,608 reqs / 409,616 blocks (512-tok) | `48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71` |
| `freeinference.lcp.zst` | LCP public trace | 327,502 reqs / 656,240,179 blocks (16-tok) | `39f75bbba1ce912546517802719ef7742d0db7fa53dcbc66681bba090aa5d1f7` |
| `chutes.lcp.zst` | LCP public trace | 456,161 reqs / 603,642,254 blocks (16-tok) | `da57f89c74db817c121d24d3d6e4bc415eb7dd54aa72548c6971a991bd99970b` |
| `results/rtx5060_qwen4_bench.json` | Bundled in repo | RTX 5060 8GB + PM9C1a NVMe profiling | `7cbed493466d13245b27a82954f743c5f0cb4ff284f7a7f25d53d6b71b9f448c` |

## Directory Layout
- `src/verify_theorems.cpp` — C++20 formal verifier for Theorems 1–3, Proposition 4, and exact rational counterexamples
- `scripts/exact_milp_verify.py` — Exact causal offline HiGHS coupled MILP oracle (`0.0` MIP gap + Zero-Orphan check)
- `src/hybrid_full_benchmark.cpp` — Hardened streaming engine (`selftest`, `stride_sweep`, `mooncake`, `freeinference`, `chutes`, `sensitivity`)
- `src/closed_loop_hybrid_crn.cpp` — 20-seed True-CRN true closed-loop queueing simulator with exact piecewise-NHPP inversion
- `scripts/make_figures.py` — Vector PDF figure generator (`paper/figures/fig1..fig5.pdf`) from repo-local CSV/JSON only
- `scripts/finalize_paper.py` — Automated figure rebuild, double-blind anonymizer, zero-leakage auditor, and `tectonic` build
- `paper/main.tex` & `paper/main_anonymous.tex` — Manuscript sources
