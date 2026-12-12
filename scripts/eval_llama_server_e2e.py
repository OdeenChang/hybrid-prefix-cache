#!/usr/bin/env python3
"""
SIGMETRICS-Grade Real Inference Engine End-to-End Validation for Paper C.
Drives a live `llama-server` (b12973 CUDA 12.8) serving `Qwen4-35B-A3B` (30 Gated DeltaNet
+ 10 Qwen Sparse Attention layers, 13/41 MoE layers on RTX 5060 8GB GPU for zero-swap prefill)
with real NVMe checkpoint save/restore via `/slots/0?action=save|restore|erase` and
`POSIX_FADV_DONTNEED` cold-NVMe reads.

Compares 5 policies end-to-end on the identical 30-request multi-turn + branching + noise workload:
  1. No-Cache (Cold Baseline)
  2. Align-Fixed (S=2048 tokens) -> coarse alignment (exposes Alignment Cliff on ~1.1K prefixes)
  3. Align-Fixed (S=512 tokens)  -> dense alignment (partial hits, but checkpoint overhead & residual recompute)
  4. 2T-Naive (Turn-End Only + Blind NVMe Offload) -> exposes Fork-Blindness + blind NVMe writes
  5. AsymAnchor-2T (Ours: Causal Branch/Anchor + Payback-Gated NVMe Offload)

Reports:
  - Real Token Hit Rate (%)
  - Mean / P50 / P95 Real TTFT (restore + prefill, ms)
  - Fork-Request Mean TTFT (ms)
  - Total Wall-Clock Time INCLUDING synchronous save + restore + prefill + decode (s)
  - Real NVMe Bytes Written / Read (MiB) and Cold-NVMe Restore Latency (ms)
  - Greedy Output Token Fidelity vs. No-Cache baseline (exact match %)
"""
import csv
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LLAMA_SERVER = os.environ.get(
    "LLAMA_SERVER",
    "/home/odeen/01-projects/qwen4-local-fit/bench/llama-bin/llama-b12973/llama-server",
)
MODEL_PATH = os.environ.get(
    "QWEN4_MODEL",
    "/home/odeen/01-projects/qwen4-local-fit/bench/extreme-models-20261205/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
)
SLOT_DIR = ROOT / "results" / "_tmp_llama_slots_v2"
PORT = 18092

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with OPENER.open(req, timeout=180) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} on {path}: {e.read().decode()}") from e


def drop_page_cache(filepath: Path):
    """Force cold NVMe read via POSIX_FADV_DONTNEED so restore measures real SSD I/O."""
    fd = os.open(str(filepath), os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def tokenize_prefix_to_stride(text: str, stride: int) -> tuple[str, int]:
    """Use llama-server's exact /tokenize + /detokenize to truncate a prompt to exact floor(L/S)*S tokens."""
    toks = post_json("/tokenize", {"content": text, "add_special": False})["tokens"]
    n_aligned = (len(toks) // stride) * stride
    if n_aligned <= 0:
        return "", 0
    aligned_text = post_json("/detokenize", {"tokens": toks[:n_aligned]})["content"]
    return aligned_text, n_aligned


def build_workload():
    """
    30-request agentic workload (5 sessions x 4 turns + 10 interleaved one-hit noise requests).
    Each session has:
      - Unaligned shared system+context trunk (~960 tokens, unaligned to 512 and 2048)
      - Turn 1: trunk + initial task (~1,080 tokens)
      - Turn 2: linear follow-up extending Turn 1 (~1,190 tokens)
      - Turn 3: interior fork A branching from trunk (~1,080 tokens)
      - Turn 4: interior fork B branching from trunk (~1,080 tokens)
    Interleaved with 10 single-turn one-hit noise requests (~300 tokens each) that evict
    the single HBM slot and stress NVMe write gating.
    """
    domains = [
        ("distributed storage", "NVMe page-cache coherence and write amplification"),
        ("database indexing", "LSM-tree compaction and bloom filter memory budgets"),
        ("compiler optimization", "register allocation and loop unrolling on Blackwell"),
    ]
    trunks = []
    for i, (dom, topic) in enumerate(domains):
        para = (
            f"[Session {i} System Specification - {dom}] "
            f"You are analyzing {topic} in high-throughput production clusters. "
            f"Provide concise, quantitative engineering assessments grounded in hardware telemetry. "
        )
        # ~950 tokens (neither a multiple of 512 nor >= 2048)
        trunks.append((f"sess{i}_trunk", para * 24))

    reqs = []
    noise_id = 0

    def add_noise():
        nonlocal noise_id
        txt = (
            f"[One-Hit Ad-Hoc Query #{noise_id}] "
            + f"Explain random troubleshooting log entry {noise_id * 97 + 13} for an isolated worker node. " * 20
        )
        reqs.append({
            "id": f"noise_{noise_id}",
            "kind": "noise",
            "session": f"noise_{noise_id}",
            "trunk_key": None,
            "trunk_prompt": None,
            "parent_key": None,
            "self_key": f"noise_{noise_id}",
            "prompt": txt,
        })
        noise_id += 1

    for i, (tkey, trunk) in enumerate(trunks):
        t1_prompt = trunk + f"\nUser Turn 1 (Session {i}): List three primary latency bottlenecks in detail. " * 4
        t2_prompt = t1_prompt + f"\nAssistant: Noted.\nUser Turn 2 (Session {i}): Quantify the tail-latency impact under burst load. " * 4
        t3_prompt = trunk + f"\nUser Branch A (Session {i}): Compare DRAM vs NVMe tiering costs for this workload. " * 4
        t4_prompt = trunk + f"\nUser Branch B (Session {i}): Recommend a concrete eviction policy for tight VRAM. " * 4

        reqs.append({
            "id": f"s{i}_t1", "kind": "turn1", "session": f"s{i}",
            "trunk_key": tkey, "trunk_prompt": trunk,
            "parent_key": tkey, "self_key": f"s{i}_t1", "prompt": t1_prompt,
        })
        add_noise()
        reqs.append({
            "id": f"s{i}_t2", "kind": "turn2_linear", "session": f"s{i}",
            "trunk_key": tkey, "trunk_prompt": trunk,
            "parent_key": f"s{i}_t1", "self_key": f"s{i}_t2", "prompt": t2_prompt,
        })
        add_noise()
        reqs.append({
            "id": f"s{i}_t3_fork", "kind": "fork", "session": f"s{i}",
            "trunk_key": tkey, "trunk_prompt": trunk,
            "parent_key": tkey, "self_key": f"s{i}_t3", "prompt": t3_prompt,
        })
        reqs.append({
            "id": f"s{i}_t4_fork", "kind": "fork", "session": f"s{i}",
            "trunk_key": tkey, "trunk_prompt": trunk,
            "parent_key": tkey, "self_key": f"s{i}_t4", "prompt": t4_prompt,
        })
    return reqs


def run_policy(policy_name: str, reqs: list[dict], baseline_outputs: dict[str, str] | None = None) -> dict:
    """Execute one policy end-to-end against live llama-server with 1 HBM slot + NVMe Tier-2."""
    for f in SLOT_DIR.glob("*.bin"):
        f.unlink(missing_ok=True)
    post_json("/slots/0?action=erase", {})

    t2_files: dict[str, str] = {}
    # For Align-Fixed(512), map aligned prefix key -> filename
    align512_files: dict[str, str] = {}
    hbm_key: str | None = None

    total_prompt_tok = 0
    total_cache_tok = 0
    total_nvme_write_bytes = 0
    total_nvme_read_bytes = 0
    save_times_ms = []
    restore_times_ms = []
    ttfts_ms = []
    fork_ttfts_ms = []
    outputs: dict[str, str] = {}
    exact_matches = 0
    per_req_logs = []

    t_wall_start = time.perf_counter()

    for r in reqs:
        restore_ms = 0.0
        restored_from = "none"

        # 1. Restore matching Tier-2 checkpoint (or reuse HBM)
        if policy_name == "No-Cache":
            post_json("/slots/0?action=erase", {})
            hbm_key = None
        elif policy_name == "Align-Fixed-512":
            # Dense static stride S=512: can only restore an aligned 512-token boundary checkpoint!
            matched_key = None
            if r["trunk_key"] and f"{r['trunk_key']}@512" in align512_files:
                matched_key = f"{r['trunk_key']}@512"
            if r["kind"] == "turn2_linear" and r["parent_key"] and f"{r['parent_key']}@1024" in align512_files:
                matched_key = f"{r['parent_key']}@1024"
            if matched_key is not None:
                fname = align512_files[matched_key]
                drop_page_cache(SLOT_DIR / fname)
                post_json("/slots/0?action=erase", {})
                t0_r = time.perf_counter()
                rs = post_json("/slots/0?action=restore", {"filename": fname})
                restore_ms = (time.perf_counter() - t0_r) * 1000.0
                total_nvme_read_bytes += int(rs.get("n_read", 0))
                restore_times_ms.append(restore_ms)
                hbm_key = matched_key
                restored_from = f"nvme:{matched_key}"
            else:
                post_json("/slots/0?action=erase", {})
                hbm_key = None
        else:
            candidates = []
            if r["parent_key"]:
                candidates.append(r["parent_key"])
            if r["trunk_key"] and r["trunk_key"] not in candidates:
                candidates.append(r["trunk_key"])

            if hbm_key in candidates:
                restored_from = f"hbm:{hbm_key}"
            else:
                matched = None
                for ck in candidates:
                    if ck in t2_files:
                        matched = ck
                        break
                if matched is not None:
                    fname = t2_files[matched]
                    drop_page_cache(SLOT_DIR / fname)
                    post_json("/slots/0?action=erase", {})
                    t0_r = time.perf_counter()
                    rs = post_json("/slots/0?action=restore", {"filename": fname})
                    restore_ms = (time.perf_counter() - t0_r) * 1000.0
                    total_nvme_read_bytes += int(rs.get("n_read", 0))
                    restore_times_ms.append(restore_ms)
                    hbm_key = matched
                    restored_from = f"nvme:{matched}"
                else:
                    post_json("/slots/0?action=erase", {})
                    hbm_key = None

        # 2. Execute forward pass (with causal interior checkpoint save where policy dictates)
        sync_save_ms = 0.0
        if policy_name == "AsymAnchor-2T" and r["trunk_key"] and r["trunk_key"] not in t2_files:
            ra = post_json("/completion", {
                "prompt": r["trunk_prompt"], "n_predict": 1, "cache_prompt": True,
                "temperature": 0.0, "id_slot": 0,
            })
            fname_tr = f"{r['trunk_key']}.bin"
            t0_sv = time.perf_counter()
            sv = post_json("/slots/0?action=save", {"filename": fname_tr})
            sv_ms = (time.perf_counter() - t0_sv) * 1000.0
            total_nvme_write_bytes += int(sv.get("n_written", 0))
            save_times_ms.append(sv_ms)
            sync_save_ms += sv_ms
            t2_files[r["trunk_key"]] = fname_tr

            rc = post_json("/completion", {
                "prompt": r["prompt"], "n_predict": 8, "cache_prompt": True,
                "temperature": 0.0, "id_slot": 0,
            })
            prompt_n = int(ra["timings"]["prompt_n"]) + int(rc["timings"]["prompt_n"])
            cache_n = int(ra["timings"].get("cache_n", 0))
            prompt_ms = float(ra["timings"]["prompt_ms"]) + float(rc["timings"]["prompt_ms"])
            out_txt = rc.get("content", "")
            hbm_key = r["self_key"]
        elif policy_name == "Align-Fixed-512" and r["kind"] == "turn1":
            # Dense stride S=512: causally saves at 512 and 1024 token boundaries along the forward pass!
            al512, n512 = tokenize_prefix_to_stride(r["trunk_prompt"], 512)
            ra1 = post_json("/completion", {
                "prompt": al512, "n_predict": 1, "cache_prompt": True,
                "temperature": 0.0, "id_slot": 0,
            })
            f512 = f"{r['trunk_key']}_512.bin"
            t0_sv = time.perf_counter()
            sv1 = post_json("/slots/0?action=save", {"filename": f512})
            sv1_ms = (time.perf_counter() - t0_sv) * 1000.0
            total_nvme_write_bytes += int(sv1.get("n_written", 0))
            save_times_ms.append(sv1_ms)
            sync_save_ms += sv1_ms
            align512_files[f"{r['trunk_key']}@512"] = f512

            al1024, n1024 = tokenize_prefix_to_stride(r["prompt"], 1024)
            ra2 = post_json("/completion", {
                "prompt": al1024, "n_predict": 1, "cache_prompt": True,
                "temperature": 0.0, "id_slot": 0,
            })
            f1024 = f"{r['self_key']}_1024.bin"
            t0_sv = time.perf_counter()
            sv2 = post_json("/slots/0?action=save", {"filename": f1024})
            sv2_ms = (time.perf_counter() - t0_sv) * 1000.0
            total_nvme_write_bytes += int(sv2.get("n_written", 0))
            save_times_ms.append(sv2_ms)
            sync_save_ms += sv2_ms
            align512_files[f"{r['self_key']}@1024"] = f1024

            rc = post_json("/completion", {
                "prompt": r["prompt"], "n_predict": 8, "cache_prompt": True,
                "temperature": 0.0, "id_slot": 0,
            })
            prompt_n = int(ra1["timings"]["prompt_n"]) + int(ra2["timings"]["prompt_n"]) + int(rc["timings"]["prompt_n"])
            cache_n = int(ra1["timings"].get("cache_n", 0))
            prompt_ms = float(ra1["timings"]["prompt_ms"]) + float(ra2["timings"]["prompt_ms"]) + float(rc["timings"]["prompt_ms"])
            out_txt = rc.get("content", "")
            hbm_key = r["self_key"]
        else:
            rc = post_json("/completion", {
                "prompt": r["prompt"], "n_predict": 8, "cache_prompt": True,
                "temperature": 0.0, "id_slot": 0,
            })
            prompt_n = int(rc["timings"]["prompt_n"])
            cache_n = int(rc["timings"].get("cache_n", 0))
            prompt_ms = float(rc["timings"]["prompt_ms"])
            out_txt = rc.get("content", "")
            hbm_key = r["self_key"]

        ttft_ms = restore_ms + prompt_ms
        total_prompt_tok += prompt_n
        total_cache_tok += cache_n
        ttfts_ms.append(ttft_ms)
        if r["kind"] == "fork":
            fork_ttfts_ms.append(ttft_ms)
        outputs[r["id"]] = out_txt
        if baseline_outputs is not None and out_txt == baseline_outputs[r["id"]]:
            exact_matches += 1

        # 3. Post-request Tier-2 save
        if policy_name == "Align-Fixed-2048":
            if (prompt_n + cache_n) >= 2048 and r["self_key"] not in t2_files:
                fname = f"{r['self_key']}.bin"
                t0_sv = time.perf_counter()
                sv = post_json("/slots/0?action=save", {"filename": fname})
                save_times_ms.append((time.perf_counter() - t0_sv) * 1000.0)
                total_nvme_write_bytes += int(sv.get("n_written", 0))
                t2_files[r["self_key"]] = fname
        elif policy_name == "2T-Naive":
            if r["self_key"] not in t2_files:
                fname = f"{r['self_key']}.bin"
                t0_sv = time.perf_counter()
                sv = post_json("/slots/0?action=save", {"filename": fname})
                save_times_ms.append((time.perf_counter() - t0_sv) * 1000.0)
                total_nvme_write_bytes += int(sv.get("n_written", 0))
                t2_files[r["self_key"]] = fname
        elif policy_name == "AsymAnchor-2T":
            if r["kind"] == "turn1" and r["self_key"] not in t2_files:
                fname = f"{r['self_key']}.bin"
                t0_sv = time.perf_counter()
                sv = post_json("/slots/0?action=save", {"filename": fname})
                save_times_ms.append((time.perf_counter() - t0_sv) * 1000.0)
                total_nvme_write_bytes += int(sv.get("n_written", 0))
                t2_files[r["self_key"]] = fname

        per_req_logs.append({
            "req_id": r["id"],
            "kind": r["kind"],
            "restored_from": restored_from,
            "cache_n": cache_n,
            "prompt_n": prompt_n,
            "restore_ms": round(restore_ms, 2),
            "prompt_ms": round(prompt_ms, 2),
            "ttft_ms": round(ttft_ms, 2),
        })

    total_wall_s = time.perf_counter() - t_wall_start
    ttfts_sorted = sorted(ttfts_ms)
    n = len(ttfts_sorted)
    mean_ttft = sum(ttfts_sorted) / n
    p50_ttft = ttfts_sorted[n // 2]
    p95_ttft = ttfts_sorted[min(n - 1, int(n * 0.95))]
    mean_fork_ttft = sum(fork_ttfts_ms) / max(1, len(fork_ttfts_ms))
    hit_rate = 100.0 * total_cache_tok / max(1, total_cache_tok + total_prompt_tok)
    match_pct = 100.0 if baseline_outputs is None else (100.0 * exact_matches / n)

    return {
        "policy": policy_name,
        "reqs": n,
        "token_hit_rate_pct": round(hit_rate, 2),
        "total_cache_tok": total_cache_tok,
        "total_prompt_tok": total_prompt_tok,
        "mean_ttft_ms": round(mean_ttft, 2),
        "p50_ttft_ms": round(p50_ttft, 2),
        "p95_ttft_ms": round(p95_ttft, 2),
        "mean_fork_ttft_ms": round(mean_fork_ttft, 2),
        "total_wall_s": round(total_wall_s, 2),
        "nvme_writes_mib": round(total_nvme_write_bytes / (1024 * 1024), 2),
        "nvme_reads_mib": round(total_nvme_read_bytes / (1024 * 1024), 2),
        "num_saves": len(save_times_ms),
        "num_restores": len(restore_times_ms),
        "mean_save_ms": round(sum(save_times_ms) / len(save_times_ms), 2) if save_times_ms else 0.0,
        "mean_restore_ms": round(sum(restore_times_ms) / len(restore_times_ms), 2) if restore_times_ms else 0.0,
        "output_exact_match_pct": round(match_pct, 1),
        "outputs": outputs,
        "per_req": per_req_logs,
    }


def start_server():
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.path.dirname(LLAMA_SERVER) + ":" + env.get("LD_LIBRARY_PATH", "")
    cmd = [
        LLAMA_SERVER, "-m", MODEL_PATH,
        "-ngl", "99", "-ot", r"blk\.(1[3-9]|2[0-9]|3[0-9]|40)\.ffn_.*_exps\.=CPU",
        "-c", "4096", "-b", "2048", "-ub", "512",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-fa", "on", "-t", "12", "-np", "1",
        "--lazy-mode", "auto",
        "--host", "127.0.0.1", "--port", str(PORT),
        "--slot-save-path", str(SLOT_DIR),
        "--cache-ram", "0",
        "--ctx-checkpoints", "1",
        "--checkpoint-min-step", "0",
        "--fit", "off",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for _ in range(120):
        try:
            with OPENER.open(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            if proc.poll() is not None:
                raise RuntimeError("llama-server exited early:\n" + proc.stdout.read()[-1500:])
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("llama-server health timeout")


def stop_server(proc):
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()


def main():
    shutil.rmtree(SLOT_DIR, ignore_errors=True)
    SLOT_DIR.mkdir(parents=True, exist_ok=True)

    reqs = build_workload()
    policies = ["No-Cache", "Align-Fixed-2048", "Align-Fixed-512", "2T-Naive", "AsymAnchor-2T"]
    summary = []
    baseline_outputs = None

    try:
        for pol in policies:
            proc = start_server()
            try:
                w0 = post_json("/completion", {"prompt": "Warmup pass for Qwen4-35B-A3B. " * 40, "n_predict": 4, "cache_prompt": False, "temperature": 0.0, "id_slot": 0})
                post_json("/slots/0?action=erase", {})
                print(f"\n>>> Running policy: {pol} ({len(reqs)} reqs; warmup {w0['timings']['prompt_per_second']:.1f} tok/s)...", flush=True)
                res = run_policy(pol, reqs, baseline_outputs)
                if pol == "No-Cache":
                    baseline_outputs = res["outputs"]
                res_clean = {k: v for k, v in res.items() if k != "outputs"}
                summary.append(res_clean)
                print(
                    f"  {pol:16s} | Hit={res['token_hit_rate_pct']:5.2f}% | "
                    f"MeanTTFT={res['mean_ttft_ms']:6.1f}ms | ForkTTFT={res['mean_fork_ttft_ms']:6.1f}ms | "
                    f"Wall={res['total_wall_s']:5.1f}s | NVMeWr={res['nvme_writes_mib']:6.1f}MiB ({res['num_saves']:2d}) | "
                    f"Restores={res['num_restores']:2d} ({res['mean_restore_ms']:5.1f}ms) | Match={res['output_exact_match_pct']:5.1f}%",
                    flush=True,
                )
            finally:
                stop_server(proc)

        out_json = ROOT / "results" / "llama_server_e2e.json"
        out_json.write_text(json.dumps({
            "engine": "llama.cpp b12973 (CUDA 12.8)",
            "model": "Qwen4-35B-A3B-UD-IQ2_XXS (30 Gated DeltaNet + 10 QSA, 13/41 MoE GPU, Q8_0 KV, --ctx-checkpoints 1)",
            "hardware": "NVIDIA GeForce RTX 5060 Laptop 8GB + i7-14650HX + 14 GiB RAM (0 swap) + Samsung PM9C1a NVMe",
            "cold_nvme_restore": "POSIX_FADV_DONTNEED before every /slots/0?action=restore (fresh llama-server per policy)",
            "workload": "18 requests (3 sessions x [turn1, turn2_linear, forkA, forkB] + 6 interleaved one-hit noise)",
            "results": summary,
        }, indent=2) + "\n")

        out_csv = ROOT / "results" / "llama_server_e2e.csv"
        with out_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "policy", "reqs", "token_hit_rate_pct", "total_cache_tok", "total_prompt_tok",
                "mean_ttft_ms", "p50_ttft_ms", "p95_ttft_ms", "mean_fork_ttft_ms", "total_wall_s",
                "nvme_writes_mib", "nvme_reads_mib", "num_saves", "num_restores",
                "mean_save_ms", "mean_restore_ms", "output_exact_match_pct",
            ])
            for r in summary:
                w.writerow([
                    r["policy"], r["reqs"], r["token_hit_rate_pct"], r["total_cache_tok"], r["total_prompt_tok"],
                    r["mean_ttft_ms"], r["p50_ttft_ms"], r["p95_ttft_ms"], r["mean_fork_ttft_ms"], r["total_wall_s"],
                    r["nvme_writes_mib"], r["nvme_reads_mib"], r["num_saves"], r["num_restores"],
                    r["mean_save_ms"], r["mean_restore_ms"], r["output_exact_match_pct"],
                ])
        print(f"\nSaved zero-swap 5-policy E2E results to {out_json} and {out_csv}", flush=True)
    finally:
        shutil.rmtree(SLOT_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
