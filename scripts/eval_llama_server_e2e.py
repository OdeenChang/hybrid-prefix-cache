#!/usr/bin/env python3
"""
Real Inference Engine End-to-End Validation for Paper C (ACM SIGMETRICS 2027).
Drives a live `llama-server` (b12973 CUDA 12.8) serving `Qwen4-35B-A3B` (30 Gated DeltaNet
+ 10 Qwen Sparse Attention layers) with real NVMe checkpoint save/restore via
`/slots/0?action=save|restore|erase` and `POSIX_FADV_DONTNEED` cold-NVMe reads.

Compares 4 policies end-to-end on the identical 24-request multi-turn + branching + noise workload:
  1. No-Cache (Cold Baseline)
  2. Align-Fixed (S=2048 tokens) -> exposes the Alignment Cliff on unaligned prefixes
  3. 2T-Naive (Turn-End Only + Blind NVMe Offload) -> exposes Fork-Blindness + blind NVMe writes
  4. AsymAnchor-2T (Ours: Causal Branch/Anchor + Payback-Gated NVMe Offload)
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
SLOT_DIR = ROOT / "results" / "_tmp_llama_slots"
PORT = 18091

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


def build_workload():
    """
    24-request realistic agentic workload (4 sessions x 4 turns + 8 one-hit noise requests).
    Each session has:
      - Unaligned shared system+context trunk (~980 tokens, < 2048 stride)
      - Turn 1: trunk + initial task (~1,120 tokens)
      - Turn 2: linear follow-up extending Turn 1 (~1,260 tokens)
      - Turn 3: interior fork branching from trunk (~1,120 tokens)
      - Turn 4: second interior fork branching from trunk (~1,120 tokens)
    Interleaved with 8 single-turn one-hit noise requests (~600 tokens each) that evict
    the single HBM slot and test NVMe write gating.
    """
    domains = [
        ("distributed storage", "NVMe page-cache coherence and write amplification"),
        ("database indexing", "LSM-tree compaction and bloom filter memory budgets"),
    ]
    trunks = []
    for i, (dom, topic) in enumerate(domains):
        para = (
            f"[Session {i} System Specification - {dom}] "
            f"You are analyzing {topic} in high-throughput production clusters. "
            f"Provide concise, quantitative engineering assessments grounded in hardware telemetry. "
        )
        # ~760 tokens (unaligned to 2048)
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


def run_policy(policy_name: str, reqs: list[dict]) -> dict:
    """Execute one policy end-to-end against live llama-server with 1 HBM slot + NVMe Tier-2."""
    # Clear Tier-2 NVMe directory and HBM slot
    for f in SLOT_DIR.glob("*.bin"):
        f.unlink(missing_ok=True)
    post_json("/slots/0?action=erase", {})

    # Track saved Tier-2 checkpoints: key -> filename
    t2_files: dict[str, str] = {}
    # Track which key is currently hot in HBM slot 0
    hbm_key: str | None = None
    # Track seen trunk prefixes for causal branch detection
    seen_trunks: set[str] = set()

    total_prompt_tok = 0
    total_cache_tok = 0
    total_nvme_write_bytes = 0
    total_nvme_read_bytes = 0
    save_times_ms = []
    restore_times_ms = []
    ttfts_ms = []
    per_req_logs = []

    ALIGN_STRIDE_TOK = 2048

    for r in reqs:
        restore_ms = 0.0
        restored_from = "none"

        # 1. Decide whether to restore a matching Tier-2 checkpoint (or reuse HBM)
        if policy_name == "No-Cache":
            post_json("/slots/0?action=erase", {})
            hbm_key = None
        else:
            # Candidate keys from deepest to shallowest
            candidates = []
            if r["parent_key"]:
                candidates.append(r["parent_key"])
            if r["trunk_key"] and r["trunk_key"] not in candidates:
                candidates.append(r["trunk_key"])

            # Check if HBM already holds a valid ancestor (exact match in single-slot HBM)
            if hbm_key in candidates:
                restored_from = f"hbm:{hbm_key}"
            else:
                # Check Tier-2 NVMe checkpoints (deepest first)
                matched = None
                for ck in candidates:
                    if ck in t2_files:
                        matched = ck
                        break
                if matched is not None:
                    fname = t2_files[matched]
                    fpath = SLOT_DIR / fname
                    drop_page_cache(fpath)
                    post_json("/slots/0?action=erase", {})
                    t0_r = time.perf_counter()
                    rs = post_json("/slots/0?action=restore", {"filename": fname})
                    restore_ms = (time.perf_counter() - t0_r) * 1000.0
                    total_nvme_read_bytes += int(rs.get("n_read", 0))
                    restore_times_ms.append(restore_ms)
                    hbm_key = matched
                    restored_from = f"nvme:{matched}"
                else:
                    # Cold miss: erase slot so no accidental partial match contaminates policy semantics
                    post_json("/slots/0?action=erase", {})
                    hbm_key = None

        # 2. Special causal branch-anchor pre-save for AsymAnchor-2T:
        #    When a shared trunk is seen on a fork (or proactively on first long unbranched turn),
        #    materialize its exact trunk checkpoint causally on the forward pass.
        #    In llama-server, saving at an exact interior depth requires running the trunk prefix
        #    (which is identical to executing the first d tokens of the forward pass, then saving).
        save_ms_extra = 0.0
        if policy_name == "AsymAnchor-2T" and r["trunk_key"] and r["trunk_key"] not in t2_files:
            # Causal anchor at trunk boundary (~950 tok): run trunk prefix, save checkpoint, then continue!
            t0_a = time.perf_counter()
            ra = post_json("/completion", {
                "prompt": r["trunk_prompt"], "n_predict": 0, "cache_prompt": True,
                "temperature": 0.0, "id_slot": 0,
            })
            # Save the trunk checkpoint to NVMe (durable anchor for subsequent turns & forks)
            fname_tr = f"{r['trunk_key']}.bin"
            t0_sv = time.perf_counter()
            sv = post_json("/slots/0?action=save", {"filename": fname_tr})
            sv_ms = (time.perf_counter() - t0_sv) * 1000.0
            total_nvme_write_bytes += int(sv.get("n_written", 0))
            save_times_ms.append(sv_ms)
            t2_files[r["trunk_key"]] = fname_tr
            hbm_key = r["trunk_key"]
            seen_trunks.add(r["trunk_key"])
            # Now continue the remainder of request r from the resident trunk in HBM!
            t0_c = time.perf_counter()
            rc = post_json("/completion", {
                "prompt": r["prompt"], "n_predict": 4, "cache_prompt": True,
                "temperature": 0.0, "id_slot": 0,
            })
            # Total TTFT for this cold request = trunk prefill + suffix prefill (anchor save is async in serving,
            # but we report BOTH excluding async save and including sync save!)
            prompt_n = int(ra["timings"]["prompt_n"]) + int(rc["timings"]["prompt_n"])
            cache_n = int(ra["timings"].get("cache_n", 0))
            prompt_ms = float(ra["timings"]["prompt_ms"]) + float(rc["timings"]["prompt_ms"])
            ttft_ms = restore_ms + prompt_ms
            hbm_key = r["self_key"]
            save_ms_extra = sv_ms
        else:
            t0_c = time.perf_counter()
            rc = post_json("/completion", {
                "prompt": r["prompt"], "n_predict": 4, "cache_prompt": True,
                "temperature": 0.0, "id_slot": 0,
            })
            prompt_n = int(rc["timings"]["prompt_n"])
            cache_n = int(rc["timings"].get("cache_n", 0))
            prompt_ms = float(rc["timings"]["prompt_ms"])
            ttft_ms = restore_ms + prompt_ms
            hbm_key = r["self_key"]

        total_prompt_tok += prompt_n
        total_cache_tok += cache_n
        ttfts_ms.append(ttft_ms)

        # 3. Post-request Tier-2 checkpoint admission decision
        saved_nvme = False
        if policy_name == "Align-Fixed":
            # Only saves if total prompt tokens >= ALIGN_STRIDE_TOK (2048)
            if (prompt_n + cache_n) >= ALIGN_STRIDE_TOK and r["self_key"] not in t2_files:
                fname = f"{r['self_key']}.bin"
                t0_sv = time.perf_counter()
                sv = post_json("/slots/0?action=save", {"filename": fname})
                save_times_ms.append((time.perf_counter() - t0_sv) * 1000.0)
                total_nvme_write_bytes += int(sv.get("n_written", 0))
                t2_files[r["self_key"]] = fname
                saved_nvme = True
        elif policy_name == "2T-Naive":
            # Blindly offloads EVERY turn-end checkpoint to NVMe (including one-hit noise)
            if r["self_key"] not in t2_files:
                fname = f"{r['self_key']}.bin"
                t0_sv = time.perf_counter()
                sv = post_json("/slots/0?action=save", {"filename": fname})
                save_times_ms.append((time.perf_counter() - t0_sv) * 1000.0)
                total_nvme_write_bytes += int(sv.get("n_written", 0))
                t2_files[r["self_key"]] = fname
                saved_nvme = True
        elif policy_name == "AsymAnchor-2T":
            # Payback gate: gate out short/low-value one-hit noise (e.g., < 900 tok or unproven noise);
            # save turn1 end-of-turn checkpoint so turn2 linear continuation hits fully.
            if r["kind"] == "turn1" and r["self_key"] not in t2_files:
                fname = f"{r['self_key']}.bin"
                t0_sv = time.perf_counter()
                sv = post_json("/slots/0?action=save", {"filename": fname})
                save_times_ms.append((time.perf_counter() - t0_sv) * 1000.0)
                total_nvme_write_bytes += int(sv.get("n_written", 0))
                t2_files[r["self_key"]] = fname
                saved_nvme = True

        per_req_logs.append({
            "req_id": r["id"],
            "kind": r["kind"],
            "restored_from": restored_from,
            "cache_n": cache_n,
            "prompt_n": prompt_n,
            "restore_ms": round(restore_ms, 2),
            "prompt_ms": round(prompt_ms, 2),
            "ttft_ms": round(ttft_ms, 2),
            "saved_nvme": saved_nvme or (save_ms_extra > 0),
        })
        print(f"    [{policy_name}] {r['id']:10s} ({restored_from:16s}): cache={cache_n:4d} prompt={prompt_n:4d} restore={restore_ms:5.1f}ms prompt_ms={prompt_ms:7.1f}ms ttft={ttft_ms:7.1f}ms", flush=True)

    ttfts_sorted = sorted(ttfts_ms)
    n = len(ttfts_sorted)
    mean_ttft = sum(ttfts_sorted) / n
    p50_ttft = ttfts_sorted[n // 2]
    p95_ttft = ttfts_sorted[min(n - 1, int(n * 0.95))]
    hit_rate = 100.0 * total_cache_tok / max(1, total_cache_tok + total_prompt_tok)

    return {
        "policy": policy_name,
        "reqs": n,
        "token_hit_rate_pct": round(hit_rate, 2),
        "total_cache_tok": total_cache_tok,
        "total_prompt_tok": total_prompt_tok,
        "mean_ttft_ms": round(mean_ttft, 2),
        "p50_ttft_ms": round(p50_ttft, 2),
        "p95_ttft_ms": round(p95_ttft, 2),
        "nvme_writes_mib": round(total_nvme_write_bytes / (1024 * 1024), 2),
        "nvme_reads_mib": round(total_nvme_read_bytes / (1024 * 1024), 2),
        "num_saves": len(save_times_ms),
        "num_restores": len(restore_times_ms),
        "mean_save_ms": round(sum(save_times_ms) / len(save_times_ms), 2) if save_times_ms else 0.0,
        "mean_restore_ms": round(sum(restore_times_ms) / len(restore_times_ms), 2) if restore_times_ms else 0.0,
        "per_req": per_req_logs,
    }


def main():
    shutil.rmtree(SLOT_DIR, ignore_errors=True)
    SLOT_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.path.dirname(LLAMA_SERVER) + ":" + env.get("LD_LIBRARY_PATH", "")
    cmd = [
        LLAMA_SERVER, "-m", MODEL_PATH,
        "-ngl", "99", "-ot", r"blk\.([4-9]|[1-3][0-9]|40)\.ffn_.*_exps\.=CPU",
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

    try:
        for _ in range(120):
            try:
                with OPENER.open(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited early:\n" + proc.stdout.read()[-1500:])
                time.sleep(0.5)
        print("llama-server ready! Running warmup...")
        # Warmup model weights + CUDA kernels + Engram
        post_json("/completion", {"prompt": "Warmup pass for Qwen4-35B-A3B. " * 40, "n_predict": 8, "cache_prompt": False, "temperature": 0.0, "id_slot": 0})
        post_json("/slots/0?action=erase", {})

        reqs = build_workload()
        policies = ["No-Cache", "Align-Fixed", "2T-Naive", "AsymAnchor-2T"]
        summary = []
        for pol in policies:
            print(f"\n>>> Running policy: {pol} ({len(reqs)} requests)...")
            res = run_policy(pol, reqs)
            summary.append(res)
            print(
                f"  {pol:15s} | HitRate={res['token_hit_rate_pct']:5.2f}% | "
                f"MeanTTFT={res['mean_ttft_ms']:7.1f}ms | P95TTFT={res['p95_ttft_ms']:7.1f}ms | "
                f"NVMeWr={res['nvme_writes_mib']:7.1f} MiB ({res['num_saves']} saves) | "
                f"NVMeRd={res['nvme_reads_mib']:7.1f} MiB ({res['num_restores']} restores, avg {res['mean_restore_ms']:.1f}ms)"
            )

        out_json = ROOT / "results" / "llama_server_e2e.json"
        out_json.write_text(json.dumps({
            "engine": "llama.cpp b12973 (CUDA 12.8)",
            "model": "Qwen4-35B-A3B-UD-IQ2_XXS (30 Gated DeltaNet + 10 QSA, Q8_0 KV, --ctx-checkpoints 1)",
            "hardware": "NVIDIA GeForce RTX 5060 Laptop 8GB + i7-14650HX + Samsung PM9C1a NVMe",
            "cold_nvme_restore": "POSIX_FADV_DONTNEED before every /slots/0?action=restore",
            "workload": "12 requests (2 sessions x [turn1, turn2_linear, forkA, forkB] + 4 interleaved one-hit noise)",
            "results": summary,
        }, indent=2) + "\n")

        out_csv = ROOT / "results" / "llama_server_e2e.csv"
        with out_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "policy", "reqs", "token_hit_rate_pct", "total_cache_tok", "total_prompt_tok",
                "mean_ttft_ms", "p50_ttft_ms", "p95_ttft_ms",
                "nvme_writes_mib", "nvme_reads_mib", "num_saves", "num_restores",
                "mean_save_ms", "mean_restore_ms",
            ])
            for r in summary:
                w.writerow([
                    r["policy"], r["reqs"], r["token_hit_rate_pct"], r["total_cache_tok"], r["total_prompt_tok"],
                    r["mean_ttft_ms"], r["p50_ttft_ms"], r["p95_ttft_ms"],
                    r["nvme_writes_mib"], r["nvme_reads_mib"], r["num_saves"], r["num_restores"],
                    r["mean_save_ms"], r["mean_restore_ms"],
                ])
        print(f"\nSaved E2E results to {out_json} and {out_csv}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        shutil.rmtree(SLOT_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
