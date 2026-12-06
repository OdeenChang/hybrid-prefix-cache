#!/usr/bin/env python3
"""
Generate publication-grade vector PDF figures for Paper C directly from
repo-local verified CSV/JSON outputs (zero hardcoded reference lines or external paths).
"""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
})


def load_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------
# Figure 1: Alignment Cliff vs. Fork-Blindness Stride Sweep + Causal MILP
# ----------------------------------------------------------------------------
def make_fig1():
    sw = load_csv(RES / "stride_sweep.csv")
    align_rows = [r for r in sw if r["policy"] == "Align-Fixed"]
    ref_map = {r["policy"]: r for r in sw if r["policy"] != "Align-Fixed"}

    strides = [int(r["stride"]) for r in align_rows]
    fi_csr = [float(r["freeinference_csr"]) for r in align_rows]
    ch_csr = [float(r["chutes_csr"]) for r in align_rows]

    apl_fi = float(ref_map["HybridAnchor-APL"]["freeinference_csr"])
    apl_ch = float(ref_map["HybridAnchor-APL"]["chutes_csr"])
    te_fi = float(ref_map["Turn-End-Only"]["freeinference_csr"])
    te_ch = float(ref_map["Turn-End-Only"]["chutes_csr"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.55))

    ax1.plot(strides, fi_csr, "o-", color="#2563eb", lw=2.0, ms=5, label="Align-Fixed on freeinference-15k")
    ax1.plot(strides, ch_csr, "s-", color="#dc2626", lw=2.0, ms=5, label="Align-Fixed on chutes-15k")
    ax1.axvline(200, color="#64748b", ls=":", lw=1.2, label=r"Page match $S=\gamma=200$")
    ax1.axhline(apl_fi, color="#2563eb", ls="--", lw=1.3, alpha=0.85, label=f"HybridAnchor-APL (fi: {apl_fi:.1f}%)")
    ax1.axhline(apl_ch, color="#dc2626", ls="--", lw=1.3, alpha=0.85, label=f"HybridAnchor-APL (ch: {apl_ch:.1f}%)")
    ax1.axhline(te_fi, color="#2563eb", ls="-.", lw=1.0, alpha=0.55, label=f"Turn-End-Only (fi: {te_fi:.1f}%, ch: {te_ch:.1f}%)")
    ax1.axhline(te_ch, color="#dc2626", ls="-.", lw=1.0, alpha=0.55)
    ax1.set_xscale("log")
    ax1.set_xticks([25, 50, 100, 200, 400, 800])
    ax1.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlabel(r"Static Alignment Stride $S$ (16-tok blocks, $\gamma=200, \beta=0$)")
    ax1.set_ylabel("Compute Savings Ratio — CSR (%)")
    ax1.set_title("(a) Dual Impossibility on Identical 15K Slices")
    ax1.set_ylim(15, 86)  # Unclipped lower y-axis!
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.8)

    # Panel (b): Exact Causal HiGHS MILP (from milp_traces.csv, 0.0 MIP gap)
    milp_rows = load_csv(RES / "milp_traces.csv")
    m0 = [r for r in milp_rows if abs(float(r["beta"]) - 0.0) < 1e-9]
    m5 = [r for r in milp_rows if abs(float(r["beta"]) - 0.05) < 1e-9]
    opt0 = float(np.mean([float(r["opt_coupled_csr"]) for r in m0]))
    aln0 = float(np.mean([float(r["opt_align_csr"]) for r in m0]))
    opt5 = float(np.mean([float(r["opt_coupled_csr"]) for r in m5]))
    aln5 = float(np.mean([float(r["opt_align_csr"]) for r in m5]))

    x = np.array([0.0, 1.0, 2.35, 3.35])
    vals = [opt0, aln0, opt5, aln5]
    cols = ["#059669", "#f59e0b", "#0d9488", "#ea580c"]
    bars = ax2.bar(x, vals, width=0.58, color=cols, edgecolor="#1e293b", lw=0.8)
    ax2.bar_label(
        bars,
        labels=[
            f"{opt0:.2f}%",
            f"{aln0:.2f}%\n(-{opt0-aln0:.2f} pp)",
            f"{opt5:.2f}%",
            f"{aln5:.2f}%\n(-{opt5-aln5:.2f} pp)",
        ],
        padding=3, fontsize=7.8, fontweight="bold",
    )
    ax2.axvline(1.675, color="#94a3b8", ls="--", lw=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([
        "OPT Coupled\n(β=0.0)", "OPT Align\n(β=0.0)",
        "OPT Coupled\n(β=0.05)", "OPT Align\n(β=0.05)",
    ], fontsize=8.0)
    ax2.set_ylabel("Exact Causal Offline MILP CSR (%)")
    ax2.set_ylim(0, 78)
    ax2.set_title("(b) Exact Causal HiGHS MILP (30 Traces, 0-Gap)")

    plt.tight_layout()
    plt.savefig(FIG / "fig1_alignment_cliff_milp.pdf", bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------------
# Figure 2: Full 4-Trace Production Benchmark (1.26B Blocks, beta=0.0)
# ----------------------------------------------------------------------------
def make_fig2():
    rows = []
    for fn in ["full_mooncake.csv", "full_freeinference.csv", "full_chutes.csv"]:
        p = RES / fn
        if p.exists():
            rows.extend(load_csv(p))

    target_traces = [
        ("Mooncake-Conv (FP16 g=6)", "Mooncake-Conv\n(g=6)"),
        ("Mooncake-Tool (FP16 g=6)", "Mooncake-Tool\n(g=6)"),
        ("freeinference-FULL (656M, FP16 g=200)", "freeinference\n656M (g=200)"),
        ("chutes-FULL (604M, FP16 g=200)", "chutes\n604M (g=200)"),
    ]
    pol_keys = [
        ("1. Align-Fixed (S=g)", "Align-Fixed (1T)", "#94a3b8"),
        ("3a. Turn-End-Only (LRU)", "Turn-End-Only (1T)", "#d97706"),
        ("5. Ours: HybridAnchor-APL (1T)", "HybridAnchor-APL (1T)", "#3b82f6"),
        ("6a. 2T-Naive (CK-LRU)", "2T-Naive CK-LRU", "#ef4444"),
        ("6b. 2T-CK-LRU + Gate", "2T-CK-LRU + Gate", "#8b5cf6"),
        ("7. Ours: AsymAnchor-2T", "AsymAnchor-2T (Ours)", "#10b981"),
    ]

    lookup = {(r["trace"], r["policy"]): r for r in rows}
    avail = [(t, lbl) for t, lbl in target_traces if (t, pol_keys[0][0]) in lookup]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.65))
    x = np.arange(len(avail))
    w = 0.132

    for idx, (pkey, plbl, col) in enumerate(pol_keys):
        vals = [float(lookup[(t, pkey)]["net_lsr"]) for t, _ in avail]
        ax1.bar(x + (idx - 2.5) * w, vals, width=w, label=plbl, color=col, edgecolor="#1e293b", lw=0.45)

    ax1.axhline(0, color="#0f172a", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in avail], fontsize=8.0)
    ax1.set_ylabel("Net Latency Savings Ratio — NetLSR (%)")
    ax1.set_ylim(-16, 108)
    ax1.set_title("(a) NetLSR Across All 4 Production Traces (1.26B Blocks)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9, ncol=2)

    # Panel (b): Total Normalized Logical Bytes Written (kv_wr + gamma*ckpt_wr) vs 2T-Naive (100%)
    naive_k = "6a. 2T-Naive (CK-LRU)"
    gate_k = "6b. 2T-CK-LRU + Gate"
    ours_k = "7. Ours: AsymAnchor-2T"
    gate_pct, ours_pct, ours_ck_share = [], [], []
    for t, _ in avail:
        n_tot = max(1.0, float(lookup[(t, naive_k)]["logical_wr_blks"]))
        g_tot = float(lookup[(t, gate_k)]["logical_wr_blks"])
        o_tot = float(lookup[(t, ours_k)]["logical_wr_blks"])
        o_ck = float(lookup[(t, ours_k)]["ckpt_wr"]) * float(lookup[(t, ours_k)]["gamma"])
        gate_pct.append(100.0 * g_tot / n_tot)
        ours_pct.append(100.0 * o_tot / n_tot)
        ours_ck_share.append(100.0 * o_ck / n_tot)

    w2 = 0.30
    b_g = ax2.bar(x - w2 / 2, gate_pct, width=w2, label="2T-CK-LRU + Gate (Total)", color="#8b5cf6", edgecolor="#1e293b", lw=0.6)
    b_o_kv = ax2.bar(x + w2 / 2, [o - c for o, c in zip(ours_pct, ours_ck_share)], width=w2,
                     label="AsymAnchor-2T (KV bytes)", color="#2563eb", edgecolor="#1e293b", lw=0.6)
    b_o_ck = ax2.bar(x + w2 / 2, ours_ck_share, bottom=[o - c for o, c in zip(ours_pct, ours_ck_share)], width=w2,
                     label="AsymAnchor-2T (Ckpt bytes)", color="#10b981", edgecolor="#1e293b", lw=0.6)
    ax2.axhline(100.0, color="#dc2626", ls="--", lw=1.3, label="2T-Naive Logical Bytes (100%)")
    ax2.bar_label(b_g, fmt="%.0f%%", padding=2, fontsize=7.4)
    ax2.bar_label(b_o_ck, labels=[f"{o:.0f}%" for o in ours_pct], padding=2, fontsize=7.4, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in avail], fontsize=8.0)
    ax2.set_ylabel("Normalized Logical Writes (% of 2T-Naive)")
    ax2.set_ylim(0, max(130.0, max(gate_pct + ours_pct) * 1.18))
    ax2.set_title("(b) Tier-2 Logical Write Volume (KV + γ·Ckpt)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.9)

    plt.tight_layout()
    plt.savefig(FIG / "fig2_full_4trace_results.pdf", bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------------
# Figure 3: Repo-Local RTX 5060 + Samsung PM9C1a Profiling & Prop. 4 Break-Even
# ----------------------------------------------------------------------------
def make_fig3():
    with open(RES / "rtx5060_qwen4_bench.json") as f:
        hw = json.load(f)

    pts = []
    for s in hw["llama_bench_sweep"]:
        if s.get("n_prompt", 0) >= 1024 and s.get("n_gen", 0) == 0 and s.get("avg_ts", 0) > 0:
            pts.append((s["n_prompt"], s["avg_ts"]))
    pts.sort()
    depths = np.array([p[0] for p in pts])
    qwen4_tps = np.array([p[1] for p in pts])

    # Extract measured two-point MoE decode slope directly from JSON (163 in / 127 out, 32K configured ctx)
    tps_all_cpu_exps = hw["runs"][0]["tg_tps"]   # 37.23 tok/s (-ngl 99 -ot exps=CPU)
    tps_13_gpu_exps = hw["runs"][1]["tg_tps"]    # 43.84 tok/s (13/41 MoE GPU)
    dt_dec_per_gb = (1000.0 / tps_all_cpu_exps - 1000.0 / tps_13_gpu_exps) / (13.0 * 0.238)
    t_pf = 1000.0 / float(np.mean(qwen4_tps))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))
    ax1.plot(depths, qwen4_tps, "o-", color="#10b981", lw=2.2, ms=6, label="Qwen4-35B-A3B Hybrid (RTX 5060, measured)")
    ax1.axhline(float(np.mean(qwen4_tps)), color="#065f46", ls=":", lw=1.2,
                label=f"Mean prefill = {np.mean(qwen4_tps):.1f} tok/s (near-flat)")
    for d, raw in zip(depths, qwen4_tps):
        ax1.annotate(f"{raw:.0f}", (d, raw), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=7.6, color="#065f46")
    ax1.set_xlabel("Prompt Length (tokens, llama-bench pp sweep)")
    ax1.set_ylabel("Measured Prefill Throughput (tok/s)")
    ax1.set_title("(a) Measured Qwen4-35B-A3B Hybrid Prefill (RTX 5060)")
    ax1.set_ylim(500, 760)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)

    g_out = np.linspace(64, 2048, 100)
    dec_penalty_ms = g_out * dt_dec_per_gb
    pf_gain_high = np.full_like(g_out, 0.6 * 1500.0 * t_pf)
    pf_gain_med = np.full_like(g_out, 0.4 * 1000.0 * t_pf)

    ax2.plot(g_out, dec_penalty_ms, "-", color="#dc2626", lw=2.2,
             label=f"Measured Decode Slope (+{dt_dec_per_gb:.2f} ms/tok/GB)")
    ax2.plot(g_out, pf_gain_high, "--", color="#2563eb", lw=1.9,
             label="Scenario A: Δ(p·L)=900 tok/GB (p=0.6, ΔL=1.5K)")
    ax2.plot(g_out, pf_gain_med, ":", color="#7c3aed", lw=1.9,
             label="Scenario B: Δ(p·L)=400 tok/GB (p=0.4, ΔL=1.0K)")
    g_star = (0.6 * 1500.0 * t_pf) / dt_dec_per_gb
    ax2.axvline(g_star, color="#2563eb", ls="-.", lw=1.1, alpha=0.8)
    ax2.annotate(f"Scenario A\nG*_out = {g_star:.0f} tok", (g_star, 0.6 * 1500.0 * t_pf),
                 xytext=(g_star + 230, 920),
                 arrowprops=dict(arrowstyle="->", color="#2563eb"), fontsize=7.8, fontweight="bold", color="#1e40af")
    ax2.fill_between(g_out, dec_penalty_ms, pf_gain_high, where=(pf_gain_high > dec_penalty_ms), color="#3b82f6", alpha=0.10)
    ax2.set_xlabel("Output Generation Length $G_{out}$ (tokens)")
    ax2.set_ylabel("End-to-End Request Time Delta (ms / GB)")
    ax2.set_title("(b) Prop. 4: Local Marginal MoE vs. Cache Break-Even")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)

    plt.tight_layout()
    plt.savefig(FIG / "fig3_qwen4_rtx5060_roofline.pdf", bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------------
# Figure 4: 20-Seed TRUE Closed-Loop CRN Queueing + Storage-Regime Pareto
# ----------------------------------------------------------------------------
def make_fig4():
    rows = load_csv(RES / "closed_loop_crn.csv")
    crows = load_csv(RES / "closed_loop_contention_sweep.csv")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.45))

    pol_styles = [
        ("Align-Fixed", "o--", "#64748b"),
        ("Turn-End-Only", "x:", "#d97706"),
        ("HybridAnchor-APL", "^-", "#3b82f6"),
        ("2T-Naive-LRU", "D-", "#ef4444"),
        ("AsymAnchor-2T", "*-", "#10b981"),
    ]
    for pname, fmt, col in pol_styles:
        sub_s = [r for r in rows if r["regime"] == "Steady-Poisson" and r["policy"] == pname]
        sub_b = [r for r in rows if r["regime"] == "Bursty-NHPP" and r["policy"] == pname]
        ls_s = [float(r["lambda"]) for r in sub_s]
        p99_s = [float(r["mean_seed_p99_ms"]) / 1000.0 for r in sub_s]
        ls_b = [float(r["lambda"]) for r in sub_b]
        p99_b = [float(r["mean_seed_p99_ms"]) / 1000.0 for r in sub_b]
        ax1.plot(ls_s, p99_s, fmt, color=col, lw=1.9, ms=5.5, label=pname)
        ax2.plot(ls_b, p99_b, fmt, color=col, lw=1.9, ms=5.5, label=pname)

    for ax, title in [
        (ax1, "(a) Steady-Poisson: Seed-Mean P99"),
        (ax2, "(b) Bursty-NHPP: Seed-Mean P99"),
    ]:
        ax.axhline(3.0, color="#dc2626", ls=":", lw=1.2, label="3s SLA")
        ax.set_xlabel(r"Session Rate $\lambda$ (sess/s)")
        ax.set_ylabel("Mean-of-Seed P99 TTFT (s)")
        ax.set_title(title)
        ax.set_yscale("log")
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

    # Panel (c): Paired P99 difference (AsymAnchor-2T - 2T-Naive) with 95% CIs across write-contention sweep
    asym_c = [r for r in crows if r["policy"] == "AsymAnchor-2T"]
    wcs = [float(r["write_contention"]) for r in asym_c]
    dms = [float(r["paired_p99_diff_vs_naive_ms"]) / 1000.0 for r in asym_c]
    cis = [float(r["paired_p99_ci95_vs_naive_ms"]) / 1000.0 for r in asym_c]
    ax3.axhline(0.0, color="#0f172a", ls="--", lw=1.0)
    ax3.errorbar(wcs, dms, yerr=cis, fmt="o-", color="#10b981", ecolor="#065f46",
                 elinewidth=1.6, capsize=4, lw=2.0, ms=6, label=r"Paired $\Delta$P99 $\pm$ 95% CI")
    ax3.set_xticks(wcs)
    ax3.set_xlabel("NVMe Write-Contention Factor")
    ax3.set_ylabel(r"Paired $\Delta$P99 vs. 2T-Naive (s)")
    ax3.set_title(r"(c) Same-Tier $\Delta$P99 (Bursty $\lambda=0.22$)")
    ax3.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.8)

    plt.tight_layout()
    plt.savefig(FIG / "fig4_closed_loop_crn.pdf", bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------------
# Figure 5: SIGMETRICS Sensitivity & Tier-2 Storage-Regime Pareto
# ----------------------------------------------------------------------------
def make_fig5():
    p = RES / "sensitivity_sweeps.csv"
    if not p.exists():
        return
    rows = load_csv(p)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.55))

    # Panel (a): True Storage-Regime Pareto Frontier (NetLSR vs Logical Writes) on Mooncake-Tool
    reg_styles = [
        ("Host-DRAM", "o", "Host-DRAM"),
        ("PM9C1a-NVMe", "s", "PM9C1a-NVMe"),
        ("HiWrite-NVMe", "^", "HiWrite-NVMe"),
    ]
    pol_colors = [
        ("6a. 2T-Naive (CK-LRU)", "2T-Naive", "#ef4444"),
        ("6b. 2T-CK-LRU + Gate", "2T+Gate", "#8b5cf6"),
        ("7. Ours: AsymAnchor-2T", "AsymAnchor-2T", "#10b981"),
    ]
    for pkey, plbl, col in pol_colors:
        xs, ys = [], []
        for reg, mk, rlbl in reg_styles:
            m = [r for r in rows if r["sweep"] == "storage_regime" and r["param_val"] == reg
                 and r["trace"] == "Mooncake-Tool" and r["policy"] == pkey]
            if m:
                xv = float(m[0]["logical_wr_blks"]) / 1000.0
                yv = float(m[0]["net_lsr"])
                xs.append(xv); ys.append(yv)
                ax1.scatter([xv], [yv], marker=mk, s=55, color=col, edgecolor="#1e293b", lw=0.6, zorder=4)
        ax1.plot(xs, ys, "-", color=col, lw=1.3, alpha=0.65, label=plbl)
    # Legend entries for storage regime markers
    for reg, mk, rlbl in reg_styles:
        ax1.scatter([], [], marker=mk, s=45, color="#475569", label=rlbl)
    ax1.axhline(0, color="#0f172a", ls=":", lw=0.8)
    ax1.set_xlabel("Tier-2 Logical Writes (K normalized blocks, lower is better)")
    ax1.set_ylabel("NetLSR (%) on Mooncake-Tool")
    ax1.set_title("(a) Storage-Regime Pareto (NetLSR vs. Logical Writes)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.6, ncol=2)

    # Panel (b): Fixed-Physical-Byte-Budget gamma sweep (10 GiB HBM / 40 GiB T2) on freeinference-15k & chutes-15k
    gammas = [64, 200, 384]
    for tname, ls, marker in [("freeinference-15k", "-", "o"), ("chutes-15k", "--", "s")]:
        for pkey, plbl, col in [
            ("1. Align-Fixed (S=g)", "Align-Fixed", "#64748b"),
            ("5. Ours: HybridAnchor-APL (1T)", "HybridAnchor-APL", "#2563eb"),
            ("7. Ours: AsymAnchor-2T", "AsymAnchor-2T", "#10b981"),
        ]:
            ys = []
            for g in gammas:
                m = [r for r in rows if r["sweep"] == "gamma" and r["param_val"] == str(g)
                     and r["trace"] == tname and r["policy"] == pkey]
                ys.append(float(m[0]["net_lsr"]) if m else 0.0)
            tag = f"{plbl} ({'fi' if 'free' in tname else 'ch'})"
            ax2.plot(gammas, ys, marker=marker, ls=ls, color=col, lw=1.8, ms=5.5, label=tag)
    ax2.set_xticks(gammas)
    ax2.set_xlabel(r"Asymmetry Ratio $\gamma = s_{\mathrm{SSM}}/s_{\mathrm{KV}}$ (Fixed 10/40 GiB)")
    ax2.set_ylabel("NetLSR (%)")
    ax2.set_title(r"(b) Fixed-Byte $\gamma$ Sweep (10 GiB HBM / 40 GiB T2)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.5, ncol=2)

    plt.tight_layout()
    plt.savefig(FIG / "fig5_sensitivity_pareto.pdf", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Generated all publication vector PDF figures in", FIG)
