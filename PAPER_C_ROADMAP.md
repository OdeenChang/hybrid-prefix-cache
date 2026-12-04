# Paper C Research Roadmap (Trilogy Finale: Hybrid Linear–Sparse LLMs)

**Working Title**: *The Alignment Cliff and the Asymmetric State Law: Optimal Single- and Multi-Tier Prefix Caching for Hybrid Linear–Sparse LLMs*  
**Author**: Yuyang Zhang (`OdeenZhang` / `OdeenChang`, Solo Author)  
**Target Venues**: ACM SIGMETRICS / EuroSys / OSDI / SOSP / MLSys / USENIX FAST  
**Status**: Phase-0.5 Pilot Verified Across All 4 Production Traces (`Mooncake-Conv`, `Mooncake-Tool`, `freeinference`, `chutes`) at Exact `Qwen4-35B-A3B` Physics (2026-12-04)

---

## 1. Position in the Research Trilogy (A -> B -> C)

| Paper | Target Architecture | Memory Hierarchy | Core Discovery / Law |
|---|---|---|---|
| **Paper A** (`prefix-cache-convexity`) | Dense Full-Attention | Single-Tier HBM | Convexity Law & Price of Prefix-Closure $\Theta(1+\rho(L))$; `APL` |
| **Paper B** (`multitier-prefix-cache`) | Dense Full-Attention | Multi-Tier HBM+RDMA+NVMe | Telescoping Value Law: *Shallow-Recompute, Deep-Offload* (`ContigSplit`) |
| **Paper C** (`hybrid-prefix-cache`) | **Interleaved Hybrid Linear–Sparse MoE** (`Qwen4-35B-A3B`: 30 DeltaNet + 10 QSA + 20.5B Engram) | **Coupled Heterogeneous 2-Tier / 3-Tier (HBM + DRAM/NVMe)** | **Alignment Cliff vs. Fork-Blindness Dilemma** + **Asymmetric Checkpoint-First Offload Law** (`HybridAnchor-APL` / `AsymAnchor`) |

---

## 2. Three Novel Theoretical Pillars (Not Covered by Marconi, Sparse-PC 2605.05219, HybridCache, or SuffixReplay)

1. **Theorem 1 — The Alignment Cliff & Fork-Blindness Tradeoff ($\Theta(\gamma)$ Dual Impossibility)**:
   - Let $\gamma = s_{\text{SSM}} / s_{\text{KV}}$ be the Checkpoint-to-KV size ratio (`Qwen4-35B-A3B`: `62.5 MiB` DeltaNet state vs `328 KiB` FP16 16-tok KV block $\Rightarrow \gamma \approx 200$; `Q8_0` KV $\Rightarrow \gamma \approx 374$).
   - **Alignment Cliff (vLLM `--mamba-cache-mode align`)**: Any static stride $S$ incurs an unavoidable quantization-vs-bloat tradeoff—large $S \approx \gamma$ destroys multi-turn hit rates on unaligned turn ends (`Mooncake-Conv`: `0.31%` vs `4.44%`; `freeinference`: `-10` to `-14 pp` CSR), while small $S \ll \gamma$ triggers $\gamma/S$-fold checkpoint memory bloat (`freeinference`: `stride=50` collapses to `40.27%` CSR!).
   - **Fork-Blindness (Pure Turn-End Checkpointing / Naive SGLang)**: Checkpointing only at request ends fails catastrophically on wide-branching first-fork workloads (`chutes`: `53.47%` vs `vLLM-Align 59.08%`), because the first interior fork at depth $b < L_1$ has no checkpoint at $b$ and suffers a 100% miss despite cached KV.
   - **Resolution (`HybridAnchor`)**: Combining exact turn-end + ungated proven-branch checkpoints with **low-credit sparse interior anchors** (stride $S_{\text{anc}} = \Theta(\gamma)$ on long spans only) simultaneously eliminates both failure modes with strictly bounded memory overhead.

2. **Theorem 2 — Coupled Zero-Orphan Invariant & Bundle-Landlord Competitive Analysis**:
   - In interleaved hybrid architectures (`L-L-L-F`), a cached KV block is usable *iff* a descendant checkpoint is cached, and a checkpoint at $c$ is usable *iff* all prefix KV blocks $1 \dots c$ are cached.
   - Treating each checkpoint + its exclusively owned KV suffix as a coupled bundle of size $\gamma + \Delta$ with atomic orphan reclamation yields a cost-independent competitive bound under `HybridAnchor-APL`, avoiding short-turn checkpoint thrashing that defeats LRU and Marconi-style heuristics.

3. **Theorem 3 — The Asymmetric Checkpoint-First Multi-Tier Law (Reversing Dense Homogeneity)**:
   - On real hardware (`RTX 5060 8GB` + `Samsung PM9C1a NVMe` measured in `/home/odeen/01-projects/prefix-cache-theory/qwen4_profiling/REPORT.md`):
     - Contiguous `62.5 MiB` checkpoint DMA reads achieve peak sequential throughput (`1.85 GB/s` NVMe, `11.4 GB/s` PCIe DRAM) — **`2.23x` faster per byte** than fragmented 256 KB KV reads (`0.83 GB/s` NVMe).
     - Offloading **1 cold checkpoint** frees $\gamma = 200\text{–}374$ KV slots in HBM in a single DMA burst while keeping shared KV trunks hot in HBM.
   - Combined with **reuse-gated Tier-2 admission** (filtering 1-hit trash from touching SSD—crucial when `Qwen4`'s 20.5B Engram table is simultaneously issuing `62 us` 4KB random NVMe reads!), `AsymAnchor-Offload` dominates naive 2-tier LRU in **both** NetLSR and SSD endurance.

---

## 3. Verified Phase-0.5 Pilot Results (`phase0_hybrid_probe.cpp`, Qwen4-35B-A3B Physics)

### Single-Tier HBM (`HybridAnchor-APL` wins 6/6 against all baselines)
| Trace (Qwen4 Setting) | Pure-KV Ceiling ($\gamma=0$) | `vLLM-Align` | `Turn-LRU` | `Marconi-Score` | **`HybridAnchor-APL` (Ours)** |
|---|---:|---:|---:|---:|---:|
| `Mooncake-Conv` ($\gamma=6$) | 5.17% | 0.31% | 4.26% | 4.15% | **4.36%** (+4.05 pp vs vLLM) |
| `Mooncake-Conv` ($\gamma=12$) | 5.17% | 0.32% | 4.15% | 4.07% | **4.44%** (+4.12 pp vs vLLM) |
| `Mooncake-Tool` ($\gamma=6$) | 33.67% | 26.39% | 32.93% | 32.48% | **33.11%** (+6.72 pp vs vLLM) |
| `Mooncake-Tool` ($\gamma=12$) | 33.67% | 26.46% | 32.81% | 30.32% | **33.15%** (+6.69 pp vs vLLM) |
| `freeinference-15k` ($\gamma=200$) | 84.84% | 62.54% | 72.28% | 54.52% | **72.55%** (+10.01 pp vs vLLM) |
| `chutes-15k` ($\gamma=200$) | 68.39% | 59.08% | 53.47% | 38.43% | **59.81%** (+6.34 pp vs Turn-LRU) |

### Two-Tier HBM + Tier-2 (`AsymAnchor-Offload` vs `2-Tier Naive-Offload`)
| Trace (Qwen4 Setting) | `2T Naive` CSR | **`AsymAnchor` CSR** | `2T Naive` NetLSR | **`AsymAnchor` NetLSR** | Tier-2 KV Write Reduction |
|---|---:|---:|---:|---:|---:|
| `Mooncake-Conv` ($\gamma=6$) | 9.49% | **14.62% (+5.13 pp)** | -11.45% | **-5.83% (+5.62 pp)** | **-65.3%** |
| `Mooncake-Conv` ($\gamma=12$) | 8.08% | **13.64% (+5.56 pp)** | -12.41% | **-1.74% (+10.67 pp)** | **-66.1%** |
| `Mooncake-Tool` ($\gamma=12$) | 33.91% | **37.05% (+3.14 pp)** | 17.17% | **18.11% (+0.94 pp)** | **-68.0%** |
| `freeinference-15k` ($\gamma=200$) | 90.63% | **92.43% (+1.80 pp)** | 86.52% | **91.75% (+5.23 pp)** | **-79.3% (4.82x SSD life!)** |
| `chutes-15k` ($\gamma=200$) | 60.84% | **68.53% (+7.69 pp)** | 57.06% | **66.55% (+9.49 pp)** | **-43.4%** |

---

## 4. Next Steps to Scale Phase-0.5 -> Full Top-Venue Paper C
1. **Tighten Tier-2 Checkpoint Admission**: Apply Ski-Rental / 2-hit gating to speculative interior anchors before writing to Tier-2 so `NetLSR` turns strictly positive even on low-locality `Mooncake-Conv` and wins `6/6` on `NetLSR` + `CkptWr`.
2. **Scale to Full 1.26B Blocks (`freeinference` 656M + `chutes` 604M)** using an $O(1)$-amortized flat-hash + min-heap C++20 streaming engine (matching Paper A/B engineering rigor) + add `Sparse-PC (arXiv:2605.05219)` offline DP baseline & `HiGHS` exact coupled MILP oracle.
3. **Add Real Qwen4-35B-A3B Hardware Coupling Experiment**: Plug our measured RTX 5060 `MoE-vs-KV` trade-off (`43.84 -> 37.23 tok/s`) and `Engram 4KB NVMe vs Tier-2 62.5MB Checkpoint vs 256KB KV` contention numbers into the closed-loop CRN simulator.
4. **Formal Proofs + Independent Adversarial Verifier**: Prove Theorems 1–3 and verify every bound with a zero-bug C++20 verifier before writing `main.tex`.
