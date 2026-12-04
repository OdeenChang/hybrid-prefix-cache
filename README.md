# The Alignment Cliff and the Asymmetric State Law: Optimal Single- and Multi-Tier Prefix Caching for Hybrid Linear–Sparse LLMs

**Author**: Yuyang Zhang (`OdeenZhang` / `OdeenChang`, Chengdu University of Technology)  
**License**: Apache-2.0  

Complete reproducible artifact (C++20/OpenMP/`libzstd` 1.26B-block streaming simulator, exact HiGHS coupled MILP verifier, 20-seed True-CRN closed-loop simulator, real RTX 5060 8GB `Qwen4-35B-A3B` profiling data, and LaTeX manuscript).

## Quick Reproduction

```bash
make verify   # Verify Theorems 1-4 (hard assertions -> results/theorems_verified.txt)
make milp     # Exact HiGHS coupled MILP (-20.20 pp Price of Alignment -> results/milp_verified.txt)
make bench    # Stride sweep + 4-trace 1.26B-block streaming benchmarks -> results/full_*.csv
make crn      # 20-seed True-CRN closed-loop queueing study -> results/closed_loop_crn.csv
make paper    # Generate 4 vector PDF figures + compile paper/main.pdf & main_anonymous.pdf
```

## Directory Layout
- `src/verify_theorems.cpp` — Independent C++20 formal verifier for Theorems 1–4
- `src/hybrid_full_benchmark.cpp` — Memory-bounded $O(\log N)$ streaming engine across 1.26B real blocks (`Mooncake-Conv/Tool`, `freeinference`, `chutes`)
- `src/stride_sweep.cpp` — Alignment Cliff vs. Fork-Blindness stride sweep (`fig1a`)
- `src/closed_loop_hybrid_crn.cpp` — 20-seed event-accurate True-CRN closed-loop queueing simulator
- `scripts/exact_milp_verify.py` — Exact offline HiGHS coupled MILP oracle
- `scripts/make_figures.py` — Vector PDF figure generator (`paper/figures/fig1..fig4.pdf`)
- `scripts/finalize_paper.py` — Automated CSV-to-LaTeX sync, double-blind anonymizer & zero-leakage auditor
- `paper/main.tex` & `paper/main_anonymous.tex` — Manuscript sources
