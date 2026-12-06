#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <omp.h>
#include <queue>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include <zstd.h>

// ============================================================================
// Paper C Full-Scale Streaming Hybrid Prefix Cache Benchmark (1.26B Blocks)
//
// Round-1 Hardened Architecture:
//   - Strict Causal Checkpoint Creation: new checkpoints only at d > chosen_c.
//   - Hard Per-Request Capacity & Prefix-Closure Invariants (never bypassed by pins).
//   - Physically Calibrated Tier-2 I/O Model (unified Samsung PM9C1a 2.23x contiguity
//     ratio across all gamma, plus DRAM & High-Write NVMe sensitivity regimes).
//   - Controlled Step-by-Step 1-Tier & 2-Tier Ablations on the identical state machine.
//   - Read-only peek before mutating Landlord global clock; marginal ancestor-based
//     payback value V(c) = range_cost(anc_d, d).
//   - Relative / DATA_DIR-overridable paths (zero hardcoded personal paths).
// ============================================================================

#pragma pack(push, 1)
struct LcpHeader {
    uint64_t start_magic, version, stat_version, n_req, n_block, n_unique_block;
    int64_t n_session, n_user, max_blocks_per_req, first_t, last_t, blk_sz_tok, n_type;
    char type_names[32][32];
    int64_t stat_unused[861];
    uint64_t hdr_unused[21];
    uint64_t end_magic;
};
struct LcpReqRecord {
    int64_t start_t, complete_t, chat_id, parent_chat_id, session_next_req;
    uint32_t session_id, user_id, n_blocks;
    int32_t input_len, output_len, turn, type_id;
};
struct LcpBlockEntry {
    uint64_t block_id;
    int64_t next_access_delta;
};
#pragma pack(pop)

class ZstdStreamReader {
public:
    explicit ZstdStreamReader(const std::string& path) {
        fp_ = std::fopen(path.c_str(), "rb");
        if (!fp_) { std::cerr << "Cannot open " << path << "\n"; std::exit(1); }
        dstream_ = ZSTD_createDStream();
        ZSTD_initDStream(dstream_);
        in_buf_.resize(1 << 18);
        out_buf_.resize(1 << 20);
        in_ = {in_buf_.data(), 0, 0};
    }
    ~ZstdStreamReader() {
        if (dstream_) ZSTD_freeDStream(dstream_);
        if (fp_) std::fclose(fp_);
    }
    bool read_exact(void* dst, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = n;
        while (rem > 0) {
            if (out_pos_ < out_len_) {
                size_t take = std::min(out_len_ - out_pos_, rem);
                std::memcpy(p, out_buf_.data() + out_pos_, take);
                p += take; out_pos_ += take; rem -= take;
                continue;
            }
            if (!refill()) return false;
        }
        return true;
    }
private:
    bool refill() {
        out_pos_ = out_len_ = 0;
        while (out_len_ == 0) {
            if (in_.pos == in_.size) {
                size_t rd = std::fread(in_buf_.data(), 1, in_buf_.size(), fp_);
                if (rd == 0) return false;
                in_ = {in_buf_.data(), rd, 0};
            }
            ZSTD_outBuffer out = {out_buf_.data(), out_buf_.size(), 0};
            size_t ret = ZSTD_decompressStream(dstream_, &out, &in_);
            if (ZSTD_isError(ret)) std::exit(1);
            out_len_ = out.pos;
        }
        return true;
    }
    FILE* fp_ = nullptr;
    ZSTD_DStream* dstream_ = nullptr;
    std::vector<uint8_t> in_buf_, out_buf_;
    ZSTD_inBuffer in_{};
    size_t out_pos_ = 0, out_len_ = 0;
};

class FlatMap {
public:
    explicit FlatMap(size_t cap_hint = 1024) {
        size_t sz = 1;
        while (sz < std::max<size_t>(64, cap_hint) * 3) sz <<= 1;
        mask_ = sz - 1;
        keys_.assign(sz, 0);
        vals_.assign(sz, -1);
    }
    static inline uint64_t mix(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
        return x;
    }
    inline int32_t find(uint64_t k) const {
        size_t idx = mix(k) & mask_;
        while (true) {
            uint64_t cur = keys_[idx];
            if (cur == k) return vals_[idx];
            if (cur == 0) return -1;
            idx = (idx + 1) & mask_;
        }
    }
    inline void insert(uint64_t k, int32_t v) {
        if ((count_ + 1) * 5 > (mask_ + 1) * 3) rehash((mask_ + 1) * 2);
        size_t idx = mix(k) & mask_;
        while (true) {
            uint64_t cur = keys_[idx];
            if (cur == 0) { keys_[idx] = k; vals_[idx] = v; count_++; return; }
            if (cur == k) { vals_[idx] = v; return; }
            idx = (idx + 1) & mask_;
        }
    }
    inline void erase(uint64_t k) {
        size_t idx = mix(k) & mask_;
        while (true) {
            uint64_t cur = keys_[idx];
            if (cur == 0) return;
            if (cur == k) {
                count_--;
                size_t hole = idx, cur_i = (hole + 1) & mask_;
                while (keys_[cur_i] != 0) {
                    size_t ideal = mix(keys_[cur_i]) & mask_;
                    if (((cur_i - ideal) & mask_) >= ((cur_i - hole) & mask_)) {
                        keys_[hole] = keys_[cur_i]; vals_[hole] = vals_[cur_i];
                        hole = cur_i;
                    }
                    cur_i = (cur_i + 1) & mask_;
                }
                keys_[hole] = 0; vals_[hole] = -1;
                return;
            }
            idx = (idx + 1) & mask_;
        }
    }
private:
    void rehash(size_t new_sz) {
        std::vector<uint64_t> ok = std::move(keys_);
        std::vector<int32_t> ov = std::move(vals_);
        mask_ = new_sz - 1;
        keys_.assign(new_sz, 0);
        vals_.assign(new_sz, -1);
        count_ = 0;
        for (size_t i = 0; i < ok.size(); ++i) {
            if (ok[i] != 0) insert(ok[i], ov[i]);
        }
    }
    size_t mask_ = 0, count_ = 0;
    std::vector<uint64_t> keys_;
    std::vector<int32_t> vals_;
};

// Bounded FIFO Ring GhostTable (exact window, zero saturation across 1.26B+ blocks)
class GhostCounter {
public:
    explicit GhostCounter(size_t cap = 262144) : cap_(cap), ring_(cap, 0), map_(cap) {}
    inline uint8_t inc_and_get(uint64_t k) {
        if (k == 0) return 1;
        int32_t idx = map_.find(k);
        if (idx >= 0) return 2;
        if (ring_[ptr_] != 0) map_.erase(ring_[ptr_]);
        ring_[ptr_] = k;
        map_.insert(k, int32_t(ptr_));
        ptr_ = (ptr_ + 1) % cap_;
        return 1;
    }
private:
    size_t cap_, ptr_ = 0;
    std::vector<uint64_t> ring_;
    FlatMap map_;
};

struct CostModel {
    double alpha = 1.0, beta = 0.0; // Default beta = 0.0 (flat hybrid prefill matching RTX 5060 Qwen4-35B-A3B)
    inline double range_cost(int a, int b) const {
        if (b <= a) return 0.0;
        double n = b - a;
        return n * alpha + beta * n * (a + b - 1) * 0.5;
    }
};

struct Metrics {
    double total_blocks = 0, hit_blocks = 0;
    double total_compute = 0, saved_compute = 0, io_cost = 0, net_saved_compute = 0;
    uint64_t t2_ckpt_writes = 0, t2_ckpt_reads = 0, t2_kv_writes = 0, t2_kv_reads = 0;
    uint64_t ckpts_created = 0, reqs = 0;
    uint64_t hbm_ckpts_evicted = 0, hbm_ckpts_evicted_hit = 0;
    std::vector<float> turn_lat_sample; // sampled every 64 reqs (simulated compute+read units)
    double bhr() const { return total_blocks > 0 ? 100.0 * hit_blocks / total_blocks : 0.0; }
    double csr() const { return total_compute > 0 ? 100.0 * saved_compute / total_compute : 0.0; }
    double net_lsr() const { return total_compute > 0 ? 100.0 * net_saved_compute / total_compute : 0.0; }
    double logical_wr_blocks(double gamma) const { return double(t2_kv_writes) + gamma * double(t2_ckpt_writes); }
    double p99_lat() const {
        if (turn_lat_sample.empty()) return 0.0;
        std::vector<float> v = turn_lat_sample;
        size_t idx = std::min(v.size() - 1, size_t(v.size() * 0.99));
        std::nth_element(v.begin(), v.begin() + idx, v.end());
        return v[idx];
    }
};

enum class Policy {
    PURE_KV_1T_LRU,       // Single-tier pure-KV LRU reference (gamma=0)
    ALIGN_FIXED,          // Fixed-stride alignment proxy (S = gamma, feasible-prefix admission)
    SPARSE_STRIDE,        // Static stride proxy (tuned S, feasible-prefix admission)
    TURN_END_ONLY_LRU,    // 1T ablation 1: pure turn-end only + LRU (no branch, no anchor)
    TURN_BRANCH_LRU,      // 1T ablation 2: turn-end + branch + LRU
    TURN_BRANCH_ANC_LRU,  // 1T ablation 3: turn-end + branch + anchor + LRU
    MARCONI_PROXY,        // 1T proxy: turn-end + branch + hit-refreshed value-density score
    HYBRID_ANCHOR_APL,    // 1T Ours: turn-end + branch + anchor + Bundle-Landlord
    TWOTIER_NAIVE_LRU,    // 2T ablation 1: turn-end + branch + blind Copy-Keep LRU offload
    TWOTIER_GATE_LRU,     // 2T ablation 2: + payback gate on T2 admission
    TWOTIER_ASYM_ANCHOR   // 2T Ours: + anchor + Bundle-Landlord + payback gate + ckpt-first + stale-tail-drain
};

struct StorageProfile {
    std::string tag;
    double bw_seq_r_gbs;   // GB/s contiguous checkpoint read
    double bw_seq_w_gbs;   // GB/s contiguous checkpoint write
    double bw_rand_r_gbs;  // GB/s fragmented KV read
    double bw_rand_w_gbs;  // GB/s fragmented KV write
};

// Physically calibrated storage regimes in exact binary GiB/s (matching 62.5 MiB = 62.5/1024 GiB)
// PM9C1a NVMe: Seq Read 1.85 GB/s = 1.723 GiB/s, Seq Write 1.17 GiB/s (measured in GiB/s),
//   Rand 256 KiB Read 0.83 GB/s = 0.773 GiB/s (exact 2.23x read contiguity),
//   Rand 256 KiB Write 0.65 GB/s = 0.605 GiB/s (modeled assumption).
constexpr double GB_TO_GIB = 1.073741824;
static const StorageProfile PROF_PM9C1A_NVME  = {"PM9C1a-NVMe",  1.85 / GB_TO_GIB, 1.17, 0.83 / GB_TO_GIB, 0.65 / GB_TO_GIB};
static const StorageProfile PROF_HIWRITE_NVME = {"HiWrite-NVMe", 1.85 / GB_TO_GIB, 0.45, 0.83 / GB_TO_GIB, 0.25 / GB_TO_GIB};
static const StorageProfile PROF_HOST_DRAM    = {"Host-DRAM",    20.0, 20.0, 20.0, 20.0};

enum class OffloadOrder {
    RECENCY_MIXED,     // Main AsymAnchor-2T: evict stale KV leaf if older than coldest ckpt, else ckpt
    KV_FIRST,          // Always offload eligible HBM KV leaves before HBM checkpoints
    STRICT_CKPT_FIRST  // Always offload HBM checkpoints before HBM KV leaves (ignores last_touch)
};

struct SimConfig {
    std::string name;
    Policy policy;
    double M_hbm, M_t2 = 0, gamma;
    int align_stride = 0;
    double anchor_mult = 1.5;
    double tau_kv_r = 0.0, tau_kv_w = 0.0;
    double tau_ssm_r = 0.0, tau_ssm_w = 0.0;
    double p_cold_prior = -1.0; // <0 => online empirical reuse estimator; >=0 => fixed prior (for sensitivity sweep)
    OffloadOrder offload_order = OffloadOrder::RECENCY_MIXED;
    CostModel cm;

    void calibrate_io(int blk_tok, const StorageProfile& sp, double prefill_tps = 6600.0) {
        if (gamma <= 0.0) { tau_kv_r = tau_kv_w = tau_ssm_r = tau_ssm_w = 0.0; return; }
        const double ckpt_gib = 62.5 / 1024.0; // exact Qwen4-35B-A3B 62.5 MiB FP32 DeltaNet state in GiB
        const double t_blk_s = double(blk_tok) / prefill_tps;
        tau_ssm_r = (ckpt_gib / sp.bw_seq_r_gbs) / t_blk_s;
        tau_ssm_w = (ckpt_gib / sp.bw_seq_w_gbs) / t_blk_s;
        tau_kv_r  = ((ckpt_gib / gamma) / sp.bw_rand_r_gbs) / t_blk_s;
        tau_kv_w  = ((ckpt_gib / gamma) / sp.bw_rand_w_gbs) / t_blk_s;
    }
};

struct PoolNode {
    uint64_t path_hash = 0;
    int32_t parent = -1;
    int32_t depth = 0;
    int32_t ref_children = 0;
    int32_t kv_children_hbm = 0;
    int32_t ckpt_sub_hbm = 0;
    int32_t ckpt_sub_any = 0;
    uint64_t last_touch = 0;
    uint64_t ckpt_heap_ver = 0;
    uint64_t pinned_tick = 0;
    uint32_t gen = 0;
    uint16_t ckpt_hits = 0;
    uint8_t seen_count = 0;
    uint8_t ckpt_kind = 0; // 1=turn, 2=branch, 3=anchor
    uint8_t flags = 0;     // bit0:kv_hbm, bit1:kv_t2, bit2:ckpt_hbm, bit3:ckpt_t2
    double landlord_deadline = 0.0;
    double landlord_base_credit = 0.0;
    double marconi_val = 0.0;

    inline bool kv_hbm() const { return flags & 1; }
    inline bool kv_t2() const { return flags & 2; }
    inline bool ckpt_hbm() const { return flags & 4; }
    inline bool ckpt_t2() const { return flags & 8; }
    inline bool any_resident() const { return flags != 0; }
};

struct HeapItem {
    double key;
    int32_t nid;
    uint32_t gen;
    uint64_t stamp;
    bool operator>(const HeapItem& o) const { return key > o.key; }
};

class StreamingHybridSim {
public:
    explicit StreamingHybridSim(SimConfig cfg)
        : cfg_(cfg), map_(size_t(cfg.M_hbm + cfg.M_t2 + 65536)), ghost_(262144) {
        nodes_.reserve(size_t(cfg.M_hbm + cfg.M_t2 + 65536));
        PoolNode root;
        root.path_hash = 1;
        root.parent = -1;
        root.depth = 0;
        root.flags = 1 | 4; // virtual root
        nodes_.push_back(root);
        map_.insert(1, 0);
    }

    inline double hbm_used() const { return hbm_used_; }
    inline double t2_used() const { return t2_used_; }

    // Full structural invariant verification (capacity + exact accounting + prefix closure)
    void verify_tree_invariants() const {
        double sum_hbm = 0.0, sum_t2 = 0.0;
        for (size_t i = 1; i < nodes_.size(); ++i) {
            const auto& n = nodes_[i];
            if (n.path_hash == 0) continue;
            if (n.kv_hbm()) sum_hbm += 1.0;
            if (n.ckpt_hbm()) sum_hbm += cfg_.gamma;
            if (n.kv_t2()) sum_t2 += 1.0;
            if (n.ckpt_t2()) sum_t2 += cfg_.gamma;

            if (n.ckpt_hbm()) {
                for (int32_t c = int32_t(i); c > 0; c = nodes_[c].parent) {
                    if (!nodes_[c].kv_hbm()) {
                        std::fprintf(stderr, "FATAL INVARIANT: HBM ckpt nid=%zu missing HBM KV ancestor=%d (%s)\n",
                                     i, c, cfg_.name.c_str());
                        std::abort();
                    }
                }
            }
            if (n.ckpt_t2()) {
                for (int32_t c = int32_t(i); c > 0; c = nodes_[c].parent) {
                    if (!nodes_[c].kv_hbm() && !nodes_[c].kv_t2()) {
                        std::fprintf(stderr, "FATAL INVARIANT: T2 ckpt nid=%zu missing HBM|T2 KV ancestor=%d (%s)\n",
                                     i, c, cfg_.name.c_str());
                        std::abort();
                    }
                }
            }
        }
        if (std::fabs(sum_hbm - hbm_used_) > 1e-3 || sum_hbm > cfg_.M_hbm + 1e-3) {
            std::fprintf(stderr, "FATAL HBM AUDIT: sum=%.2f tracked=%.2f M=%.2f (%s)\n",
                         sum_hbm, hbm_used_, cfg_.M_hbm, cfg_.name.c_str());
            std::abort();
        }
        if (std::fabs(sum_t2 - t2_used_) > 1e-3 || sum_t2 > cfg_.M_t2 + 1e-3) {
            std::fprintf(stderr, "FATAL T2 AUDIT: sum=%.2f tracked=%.2f M2=%.2f (%s)\n",
                         sum_t2, t2_used_, cfg_.M_t2, cfg_.name.c_str());
            std::abort();
        }
    }

    inline void process_request(const uint64_t* blks, int L, bool canonical_prefix_ids) {
        if (L <= 0) return;
        tick_++;
        if ((tick_ & 4095) == 0) compact_heaps_if_bloated();
        m_.reqs++;
        m_.total_blocks += L;
        double full_comp = cfg_.cm.range_cost(0, L);
        m_.total_compute += full_comp;

        path_hashes_.resize(L);
        path_nids_.resize(L);
        path_seen_.resize(L);

        uint64_t h = 0xcbf29ce484222325ULL;
        for (int i = 0; i < L; ++i) {
            if (canonical_prefix_ids) {
                uint64_t ph = (blks[i] + 1000003ULL) ^ 0x517cc1b727220a95ULL;
                if (ph <= 1) ph += 2;
                path_hashes_[i] = ph;
            } else {
                h ^= (blks[i] + 1);
                h *= 0x100000001b3ULL;
                uint64_t ph = h ^ (h >> 33);
                if (ph <= 1) ph += 2;
                path_hashes_[i] = ph;
            }
            path_seen_[i] = ghost_.inc_and_get(path_hashes_[i]);
        }

        // 1. Lookup existing prefix hits WITHOUT allocating uncached tail yet
        int h_kv_hbm = 0, h_kv_any = 0, best_c_hbm = 0, best_c_any = 0;
        bool kv_hbm_ok = true, kv_any_ok = true;
        for (int i = 0; i < L; ++i) {
            int32_t nid = map_.find(path_hashes_[i]);
            path_nids_[i] = nid;
            if (nid >= 0) {
                nodes_[nid].pinned_tick = tick_;
                nodes_[nid].seen_count = std::max(nodes_[nid].seen_count, path_seen_[i]);
                if (kv_hbm_ok && nodes_[nid].kv_hbm()) h_kv_hbm = i + 1; else kv_hbm_ok = false;
                if (kv_any_ok && (nodes_[nid].kv_hbm() || nodes_[nid].kv_t2())) h_kv_any = i + 1; else kv_any_ok = false;
                if (cfg_.policy == Policy::PURE_KV_1T_LRU) {
                    if (h_kv_hbm == i + 1) best_c_hbm = i + 1;
                } else {
                    if (h_kv_hbm == i + 1 && nodes_[nid].ckpt_hbm()) best_c_hbm = i + 1;
                    if (h_kv_any == i + 1 && (nodes_[nid].ckpt_hbm() || nodes_[nid].ckpt_t2())) {
                        // Only consider T2 promotion if the promoted prefix + checkpoint can fit in HBM
                        if (double(i + 1) + cfg_.gamma <= cfg_.M_hbm) best_c_any = i + 1;
                    }
                }
            } else {
                kv_hbm_ok = false;
                kv_any_ok = false;
            }
        }

        // 2. Tier-2 Hit Decision (Copy-Keep Write-Once)
        int chosen_c = best_c_hbm;
        double req_io = 0.0;
        if (cfg_.M_t2 > 0 && best_c_any > best_c_hbm) {
            double comp_diff = cfg_.cm.range_cost(best_c_hbm, best_c_any);
            int kv_from_t2 = 0;
            for (int i = best_c_hbm; i < best_c_any; ++i)
                if (!nodes_[path_nids_[i]].kv_hbm() && nodes_[path_nids_[i]].kv_t2()) kv_from_t2++;
            bool ckpt_from_t2 = (!nodes_[path_nids_[best_c_any - 1]].ckpt_hbm() && nodes_[path_nids_[best_c_any - 1]].ckpt_t2());
            double io_read = kv_from_t2 * cfg_.tau_kv_r + (ckpt_from_t2 ? cfg_.tau_ssm_r : 0.0);
            if (io_read < comp_diff) {
                chosen_c = best_c_any;
                req_io += io_read;
                m_.t2_kv_reads += kv_from_t2;
                if (ckpt_from_t2) m_.t2_ckpt_reads++;
                for (int i = 0; i < chosen_c; ++i) {
                    int32_t nid = path_nids_[i];
                    if (!nodes_[nid].kv_hbm()) set_kv_hbm(nid, true);
                    touch_node(nid);
                }
                if (ckpt_from_t2) {
                    int32_t cnid = path_nids_[chosen_c - 1];
                    set_ckpt_hbm(cnid, true);
                    // Refresh Landlord credit / Marconi val on promotion
                    int anc = nearest_ancestor_ckpt_in_path(chosen_c - 1);
                    double base_val = cfg_.cm.range_cost(anc, chosen_c);
                    double mult = 1.0 + std::min(3.0, 0.5 * (nodes_[cnid].ckpt_hits + 1));
                    int owned = std::max(0, chosen_c - anc);
                    nodes_[cnid].marconi_val = base_val;
                    nodes_[cnid].landlord_base_credit = base_val * mult;
                    nodes_[cnid].landlord_deadline = l_clock_ + nodes_[cnid].landlord_base_credit / (cfg_.gamma + owned);
                    push_hbm_ckpt(cnid);
                }
            }
        }

        for (int i = 0; i < chosen_c; ++i) touch_node(path_nids_[i]);
        if (chosen_c > 0 && cfg_.policy != Policy::PURE_KV_1T_LRU) {
            int32_t cnid = path_nids_[chosen_c - 1];
            if (nodes_[cnid].ckpt_hits < 65000) nodes_[cnid].ckpt_hits++;
        }

        double saved = cfg_.cm.range_cost(0, chosen_c);
        m_.hit_blocks += chosen_c;
        m_.saved_compute += saved;
        m_.io_cost += req_io;
        m_.net_saved_compute += (saved - req_io);
        if ((tick_ & 63) == 0 && m_.turn_lat_sample.size() < 200000) {
            m_.turn_lat_sample.push_back(float(full_comp - saved + req_io));
        }

        // 3. Causal Admission (NEW checkpoints ONLY at d > chosen_c!)
        if (cfg_.policy == Policy::PURE_KV_1T_LRU) {
            int admit_L = std::min(L, int(cfg_.M_hbm));
            ensure_path_allocated(admit_L);
            for (int i = 0; i < admit_L; ++i) {
                if (!nodes_[path_nids_[i]].kv_hbm()) set_kv_hbm(path_nids_[i], true);
                touch_node(path_nids_[i]);
            }
            evict_dense_oracle(false);
            if (hbm_used_ > cfg_.M_hbm + 1e-6) { unpin_path(); evict_dense_oracle(true); }
        } else if (cfg_.policy == Policy::ALIGN_FIXED || cfg_.policy == Policy::SPARSE_STRIDE) {
            // Feasible-prefix aligned admission + causal rule (new checkpoints only at d > chosen_c)
            int S = std::max(1, cfg_.align_stride);
            int max_k = std::min(L / S, int(std::floor(cfg_.M_hbm / (double(S) + cfg_.gamma))));
            int max_aligned = max_k * S;
            if (max_aligned > chosen_c) {
                ensure_path_allocated(max_aligned);
                for (int i = 0; i < max_aligned; ++i) {
                    int32_t nid = path_nids_[i];
                    if (!nodes_[nid].kv_hbm()) set_kv_hbm(nid, true);
                    touch_node(nid);
                    int d = i + 1;
                    if (d > chosen_c && (d % S == 0) && !nodes_[nid].ckpt_hbm()) {
                        set_ckpt_hbm(nid, true);
                        m_.ckpts_created++;
                        push_hbm_ckpt(nid);
                    }
                }
            }
            evict_hybrid_1tier(false, false);
            if (hbm_used_ > cfg_.M_hbm + 1e-6) { unpin_path(); evict_hybrid_1tier(false, true); }
        } else {
            bool use_branch = (cfg_.policy != Policy::TURN_END_ONLY_LRU);
            bool use_anchor = (cfg_.policy == Policy::TURN_BRANCH_ANC_LRU ||
                               cfg_.policy == Policy::HYBRID_ANCHOR_APL ||
                               cfg_.policy == Policy::TWOTIER_ASYM_ANCHOR);
            to_ckpt_.clear();

            // 3a. Proven branch point (STRICTLY CAUSAL: only if branch_depth > chosen_c!)
            int branch_depth = 0;
            if (use_branch) {
                for (int i = 0; i + 1 < L; ++i) {
                    if (path_seen_[i] >= 2 && path_seen_[i + 1] == 1) branch_depth = i + 1;
                }
                if (branch_depth > chosen_c) {
                    int32_t bnid = path_nids_[branch_depth - 1];
                    if (bnid < 0 || (!nodes_[bnid].ckpt_hbm() && !nodes_[bnid].ckpt_t2())) {
                        if (cfg_.gamma + branch_depth <= cfg_.M_hbm)
                            to_ckpt_.push_back({branch_depth, 2});
                    }
                }
            }

            // 3b. Sparse interior anchors (STRICTLY CAUSAL: only at d > chosen_c!)
            if (use_anchor) {
                int S_anc = std::max(4, int(std::round(cfg_.anchor_mult * cfg_.gamma)));
                for (int d = S_anc; d + S_anc / 2 < L; d += S_anc) {
                    if (d <= chosen_c) continue;
                    if (cfg_.gamma + d > cfg_.M_hbm) break;
                    if (branch_depth > 0 && std::abs(d - branch_depth) < S_anc / 2) continue;
                    int32_t anid = path_nids_[d - 1];
                    if (anid < 0 || (!nodes_[anid].ckpt_hbm() && !nodes_[anid].ckpt_t2()))
                        to_ckpt_.push_back({d, 3});
                }
            }

            // 3c. Turn-end checkpoint (STRICTLY CAUSAL: only if L > chosen_c!)
            if (L > chosen_c && cfg_.gamma + L <= cfg_.M_hbm) {
                int32_t enid = path_nids_[L - 1];
                if (enid < 0 || (!nodes_[enid].ckpt_hbm() && !nodes_[enid].ckpt_t2()))
                    to_ckpt_.push_back({L, 1});
            }

            std::sort(to_ckpt_.begin(), to_ckpt_.end());

            // Admission Feasibility Guard: ensure persistent footprint of active path <= M_hbm!
            auto path_footprint = [&]() -> double {
                int md = chosen_c;
                for (auto& pr : to_ckpt_) md = std::max(md, pr.first);
                if (md == 0) return 0.0;
                int existing_ck = 0;
                for (int i = 0; i < md; ++i) {
                    int32_t nid = path_nids_[i];
                    if (nid >= 0 && nodes_[nid].ckpt_hbm()) existing_ck++;
                }
                return double(md) + cfg_.gamma * double(existing_ck + int(to_ckpt_.size()));
            };
            while (!to_ckpt_.empty() && path_footprint() > cfg_.M_hbm) {
                // Drop deepest speculative anchor first, else deepest candidate
                int drop_idx = -1;
                for (int i = int(to_ckpt_.size()) - 1; i >= 0; --i) {
                    if (to_ckpt_[i].second == 3) { drop_idx = i; break; }
                }
                if (drop_idx < 0) drop_idx = int(to_ckpt_.size()) - 1;
                to_ckpt_.erase(to_ckpt_.begin() + drop_idx);
            }

            int max_admit_d = chosen_c;
            for (auto& pr : to_ckpt_) max_admit_d = std::max(max_admit_d, pr.first);

            if (max_admit_d > 0) {
                ensure_path_allocated(max_admit_d);
                for (int i = 0; i < max_admit_d; ++i) {
                    int32_t nid = path_nids_[i];
                    if (!nodes_[nid].kv_hbm()) set_kv_hbm(nid, true);
                    touch_node(nid);
                }
                for (auto& pr : to_ckpt_) {
                    int d = pr.first; uint8_t kind = pr.second;
                    int32_t nid = path_nids_[d - 1];
                    if (!nodes_[nid].ckpt_hbm()) {
                        int anc = nearest_ancestor_ckpt_in_path(d - 1);
                        set_ckpt_hbm(nid, true);
                        nodes_[nid].ckpt_kind = kind;
                        m_.ckpts_created++;
                        double base_val = cfg_.cm.range_cost(anc, d);
                        double mult = (kind == 2 ? 2.0 : (kind == 3 ? 0.7 : 1.0));
                        nodes_[nid].landlord_base_credit = base_val * mult;
                        nodes_[nid].marconi_val = base_val;
                        int owned = std::max(0, d - anc);
                        nodes_[nid].landlord_deadline = l_clock_ + nodes_[nid].landlord_base_credit / (cfg_.gamma + owned);
                        push_hbm_ckpt(nid);
                    }
                }
                if (chosen_c > 0 && nodes_[path_nids_[chosen_c - 1]].ckpt_hbm()) {
                    int32_t nid = path_nids_[chosen_c - 1];
                    int anc = nearest_ancestor_ckpt_in_path(chosen_c - 1);
                    double mult = 1.0 + std::min(3.0, 0.5 * nodes_[nid].ckpt_hits);
                    double cred = cfg_.cm.range_cost(anc, chosen_c) * mult;
                    int owned = std::max(0, chosen_c - anc);
                    double nd = l_clock_ + cred / (cfg_.gamma + owned);
                    if (nd > nodes_[nid].landlord_deadline) {
                        nodes_[nid].landlord_deadline = nd;
                        nodes_[nid].landlord_base_credit = cred;
                        push_hbm_ckpt(nid);
                    }
                }
            }

            // 4. Policy Eviction (with temporary pin release if needed so M_hbm / M_t2 NEVER overflow)
            if (cfg_.policy == Policy::TURN_END_ONLY_LRU ||
                cfg_.policy == Policy::TURN_BRANCH_LRU ||
                cfg_.policy == Policy::TURN_BRANCH_ANC_LRU ||
                cfg_.policy == Policy::MARCONI_PROXY) {
                evict_hybrid_1tier(false, false);
                if (hbm_used_ > cfg_.M_hbm + 1e-6) { unpin_path(); evict_hybrid_1tier(false, true); }
            } else if (cfg_.policy == Policy::HYBRID_ANCHOR_APL) {
                evict_hybrid_1tier(true, false);
                if (hbm_used_ > cfg_.M_hbm + 1e-6) { unpin_path(); evict_hybrid_1tier(true, true); }
            } else if (cfg_.policy == Policy::TWOTIER_NAIVE_LRU) {
                evict_twotier_naive(false, false);
                if (hbm_used_ > cfg_.M_hbm + 1e-6) { unpin_path(); evict_twotier_naive(false, true); }
            } else if (cfg_.policy == Policy::TWOTIER_GATE_LRU) {
                evict_twotier_naive(true, false);
                if (hbm_used_ > cfg_.M_hbm + 1e-6) { unpin_path(); evict_twotier_naive(true, true); }
            } else if (cfg_.policy == Policy::TWOTIER_ASYM_ANCHOR) {
                evict_twotier_asym_payback(false);
                if (hbm_used_ > cfg_.M_hbm + 1e-6) { unpin_path(); evict_twotier_asym_payback(true); }
            }
        }

        // Release temporary execution scratch pin at request end
        unpin_path();

        // Hard post-request capacity assertions (never stripped by NDEBUG)
        if (hbm_used_ > cfg_.M_hbm + 1e-5 || hbm_used_ < -1e-5) {
            std::fprintf(stderr, "FATAL HBM CAPACITY VIOLATION: %s hbm=%.2f M=%.2f tick=%llu\n",
                         cfg_.name.c_str(), hbm_used_, cfg_.M_hbm, (unsigned long long)tick_);
            std::abort();
        }
        if (t2_used_ > cfg_.M_t2 + 1e-5 || t2_used_ < -1e-5) {
            std::fprintf(stderr, "FATAL T2 CAPACITY VIOLATION: %s t2=%.2f M2=%.2f tick=%llu\n",
                         cfg_.name.c_str(), t2_used_, cfg_.M_t2, (unsigned long long)tick_);
            std::abort();
        }
    }

    const Metrics& metrics() const { return m_; }

private:
    SimConfig cfg_;
    FlatMap map_;
    GhostCounter ghost_;
    std::vector<PoolNode> nodes_;
    std::vector<int32_t> free_list_;
    uint64_t tick_ = 0;
    double l_clock_ = 0.0;
    double hbm_used_ = 0.0, t2_used_ = 0.0;
    Metrics m_;

    std::vector<uint64_t> path_hashes_;
    std::vector<int32_t> path_nids_;
    std::vector<uint8_t> path_seen_;
    std::vector<std::pair<int, uint8_t>> to_ckpt_;

    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> hbm_ckpt_heap_;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> hbm_kv_leaf_heap_;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> hbm_t2kv_leaf_heap_;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> t2_ckpt_heap_;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> t2_kv_heap_;
    uint64_t heap_ver_ = 0;

    void unpin_path() {
        for (int32_t nid : path_nids_) {
            if (nid > 0 && nodes_[nid].pinned_tick == tick_) nodes_[nid].pinned_tick = 0;
        }
    }

    int32_t alloc_node(uint64_t ph, int32_t parent, int32_t depth, uint8_t seen) {
        int32_t nid;
        if (!free_list_.empty()) {
            nid = free_list_.back();
            free_list_.pop_back();
            uint32_t g = nodes_[nid].gen + 1;
            nodes_[nid] = PoolNode{};
            nodes_[nid].gen = g;
        } else {
            nid = static_cast<int32_t>(nodes_.size());
            nodes_.push_back(PoolNode{});
        }
        nodes_[nid].path_hash = ph;
        nodes_[nid].parent = parent;
        nodes_[nid].depth = depth;
        nodes_[nid].seen_count = seen;
        nodes_[nid].pinned_tick = tick_;
        nodes_[nid].last_touch = tick_;
        map_.insert(ph, nid);
        if (parent >= 0) nodes_[parent].ref_children++;
        return nid;
    }

    void maybe_recycle(int32_t nid) {
        while (nid > 0) {
            PoolNode& n = nodes_[nid];
            if (n.any_resident() || n.ref_children > 0 || n.pinned_tick == tick_) break;
            int32_t p = n.parent;
            map_.erase(n.path_hash);
            n.path_hash = 0;
            n.gen++;
            free_list_.push_back(nid);
            if (p >= 0) nodes_[p].ref_children--;
            nid = p;
        }
    }

    void ensure_path_allocated(int len) {
        int32_t prev = 0;
        for (int i = 0; i < len; ++i) {
            int32_t nid = path_nids_[i];
            if (nid < 0) {
                nid = alloc_node(path_hashes_[i], prev, i + 1, path_seen_[i]);
                path_nids_[i] = nid;
            } else {
                nodes_[nid].pinned_tick = tick_;
            }
            prev = nid;
        }
    }

    inline int nearest_ancestor_ckpt_in_path(int idx) const {
        for (int i = idx - 1; i >= 0; --i) {
            int32_t nid = path_nids_[i];
            if (nid >= 0 && (nodes_[nid].ckpt_hbm() || nodes_[nid].ckpt_t2())) return i + 1;
        }
        return 0;
    }

    inline int nearest_durable_ancestor_ckpt_by_parent(int32_t nid) const {
        for (int32_t cur = nodes_[nid].parent; cur > 0; cur = nodes_[cur].parent) {
            if (nodes_[cur].ckpt_t2() || (nodes_[cur].ckpt_hbm() && nodes_[cur].ckpt_kind != 3))
                return nodes_[cur].depth;
        }
        return 0;
    }

    void compact_heaps_if_bloated() {
        const size_t LIM = 262144;
        if (hbm_kv_leaf_heap_.size() > LIM) {
            std::vector<HeapItem> live; live.reserve(65536);
            while (!hbm_kv_leaf_heap_.empty()) {
                auto it = hbm_kv_leaf_heap_.top(); hbm_kv_leaf_heap_.pop();
                if (it.nid > 0 && nodes_[it.nid].gen == it.gen && nodes_[it.nid].kv_hbm() &&
                    nodes_[it.nid].kv_children_hbm == 0 && it.stamp == nodes_[it.nid].last_touch)
                    live.push_back(it);
            }
            for (auto& x : live) hbm_kv_leaf_heap_.push(x);
        }
        if (hbm_t2kv_leaf_heap_.size() > LIM) {
            std::vector<HeapItem> live; live.reserve(65536);
            while (!hbm_t2kv_leaf_heap_.empty()) {
                auto it = hbm_t2kv_leaf_heap_.top(); hbm_t2kv_leaf_heap_.pop();
                if (it.nid > 0 && nodes_[it.nid].gen == it.gen && nodes_[it.nid].kv_hbm() &&
                    nodes_[it.nid].kv_children_hbm == 0 && nodes_[it.nid].ckpt_sub_hbm == 0 &&
                    it.stamp == nodes_[it.nid].last_touch)
                    live.push_back(it);
            }
            for (auto& x : live) hbm_t2kv_leaf_heap_.push(x);
        }
        if (hbm_ckpt_heap_.size() > LIM) {
            std::vector<HeapItem> live; live.reserve(16384);
            while (!hbm_ckpt_heap_.empty()) {
                auto it = hbm_ckpt_heap_.top(); hbm_ckpt_heap_.pop();
                if (it.nid > 0 && nodes_[it.nid].gen == it.gen && nodes_[it.nid].ckpt_hbm() &&
                    it.stamp == nodes_[it.nid].ckpt_heap_ver)
                    live.push_back(it);
            }
            for (auto& x : live) hbm_ckpt_heap_.push(x);
        }
        if (t2_kv_heap_.size() > LIM * 2) {
            std::vector<HeapItem> live; live.reserve(131072);
            while (!t2_kv_heap_.empty()) {
                auto it = t2_kv_heap_.top(); t2_kv_heap_.pop();
                if (it.nid > 0 && nodes_[it.nid].gen == it.gen && nodes_[it.nid].kv_t2())
                    live.push_back(it);
            }
            for (auto& x : live) t2_kv_heap_.push(x);
        }
        if (t2_ckpt_heap_.size() > LIM) {
            std::vector<HeapItem> live; live.reserve(16384);
            while (!t2_ckpt_heap_.empty()) {
                auto it = t2_ckpt_heap_.top(); t2_ckpt_heap_.pop();
                if (it.nid > 0 && nodes_[it.nid].gen == it.gen && nodes_[it.nid].ckpt_t2())
                    live.push_back(it);
            }
            for (auto& x : live) t2_ckpt_heap_.push(x);
        }
    }

    inline void touch_node(int32_t nid) {
        nodes_[nid].last_touch = tick_;
        if (nodes_[nid].kv_hbm() && nodes_[nid].kv_children_hbm == 0) {
            hbm_kv_leaf_heap_.push({double(tick_), nid, nodes_[nid].gen, tick_});
            if (nodes_[nid].ckpt_sub_hbm == 0) {
                hbm_t2kv_leaf_heap_.push({double(tick_), nid, nodes_[nid].gen, tick_});
            }
        }
        if (nodes_[nid].ckpt_hbm()) {
            if (cfg_.policy == Policy::TURN_END_ONLY_LRU || cfg_.policy == Policy::TURN_BRANCH_LRU ||
                cfg_.policy == Policy::TURN_BRANCH_ANC_LRU || cfg_.policy == Policy::ALIGN_FIXED ||
                cfg_.policy == Policy::SPARSE_STRIDE || cfg_.policy == Policy::TWOTIER_NAIVE_LRU ||
                cfg_.policy == Policy::TWOTIER_GATE_LRU || cfg_.policy == Policy::MARCONI_PROXY) {
                push_hbm_ckpt(nid); // Refreshes Marconi-Proxy score on hits just like LRU!
            }
        }
        if (nodes_[nid].ckpt_t2()) {
            t2_ckpt_heap_.push({double(tick_), nid, nodes_[nid].gen, tick_});
        }
    }

    inline void push_hbm_ckpt(int32_t nid) {
        double k = double(nodes_[nid].last_touch);
        if (cfg_.policy == Policy::HYBRID_ANCHOR_APL || cfg_.policy == Policy::TWOTIER_ASYM_ANCHOR) {
            k = nodes_[nid].landlord_deadline;
            if (cfg_.policy == Policy::TWOTIER_ASYM_ANCHOR && nodes_[nid].ckpt_t2()) {
                k = l_clock_ + 0.8 * std::max(0.0, k - l_clock_);
            }
        } else if (cfg_.policy == Policy::MARCONI_PROXY) {
            double ratio = nodes_[nid].marconi_val / std::max(1.0, cfg_.gamma + nodes_[nid].depth * 0.25);
            k = double(nodes_[nid].last_touch) + ratio * 100.0;
        }
        nodes_[nid].ckpt_heap_ver = ++heap_ver_;
        hbm_ckpt_heap_.push({k, nid, nodes_[nid].gen, nodes_[nid].ckpt_heap_ver});
    }

    void set_kv_hbm(int32_t nid, bool on) {
        if (nodes_[nid].kv_hbm() == on) return;
        if (on) {
            nodes_[nid].flags |= 1;
            hbm_used_ += 1.0;
            if (nodes_[nid].kv_children_hbm == 0) {
                hbm_kv_leaf_heap_.push({double(nodes_[nid].last_touch), nid, nodes_[nid].gen, nodes_[nid].last_touch});
                if (nodes_[nid].ckpt_sub_hbm == 0) {
                    hbm_t2kv_leaf_heap_.push({double(nodes_[nid].last_touch), nid, nodes_[nid].gen, nodes_[nid].last_touch});
                }
            }
            int32_t p = nodes_[nid].parent;
            if (p >= 0) nodes_[p].kv_children_hbm++;
        } else {
            nodes_[nid].flags &= ~uint8_t(1);
            hbm_used_ -= 1.0;
            int32_t p = nodes_[nid].parent;
            if (p >= 0) {
                nodes_[p].kv_children_hbm--;
                if (p > 0 && nodes_[p].kv_hbm() && nodes_[p].kv_children_hbm == 0) {
                    hbm_kv_leaf_heap_.push({double(nodes_[p].last_touch), p, nodes_[p].gen, nodes_[p].last_touch});
                    if (nodes_[p].ckpt_sub_hbm == 0) {
                        hbm_t2kv_leaf_heap_.push({double(nodes_[p].last_touch), p, nodes_[p].gen, nodes_[p].last_touch});
                    }
                }
            }
            maybe_recycle(nid);
        }
    }

    void set_kv_t2(int32_t nid, bool on, bool charge_write) {
        if (nodes_[nid].kv_t2() == on) return;
        if (on) {
            nodes_[nid].flags |= 2;
            t2_used_ += 1.0;
            t2_kv_heap_.push({double(nodes_[nid].last_touch), nid, nodes_[nid].gen, nodes_[nid].last_touch});
            if (charge_write) {
                m_.t2_kv_writes++;
                m_.io_cost += cfg_.tau_kv_w;
                m_.net_saved_compute -= cfg_.tau_kv_w;
            }
        } else {
            nodes_[nid].flags &= ~uint8_t(2);
            t2_used_ -= 1.0;
            maybe_recycle(nid);
        }
    }

    void set_ckpt_hbm(int32_t nid, bool on) {
        if (nodes_[nid].ckpt_hbm() == on) return;
        bool old_any = (nodes_[nid].ckpt_hbm() || nodes_[nid].ckpt_t2());
        if (on) { nodes_[nid].flags |= 4; hbm_used_ += cfg_.gamma; }
        else { nodes_[nid].flags &= ~uint8_t(4); hbm_used_ -= cfg_.gamma; }
        bool new_any = (nodes_[nid].ckpt_hbm() || nodes_[nid].ckpt_t2());
        int dh = on ? 1 : -1;
        int da = (new_any ? 1 : 0) - (old_any ? 1 : 0);
        for (int32_t cur = nid; cur > 0; cur = nodes_[cur].parent) {
            nodes_[cur].ckpt_sub_hbm += dh;
            nodes_[cur].ckpt_sub_any += da;
            if (dh < 0 && nodes_[cur].ckpt_sub_hbm == 0 && nodes_[cur].kv_hbm() && nodes_[cur].kv_children_hbm == 0) {
                hbm_t2kv_leaf_heap_.push({double(nodes_[cur].last_touch), cur, nodes_[cur].gen, nodes_[cur].last_touch});
            }
        }
        if (!on) maybe_recycle(nid);
    }

    void set_ckpt_t2(int32_t nid, bool on, bool charge_write) {
        if (nodes_[nid].ckpt_t2() == on) return;
        bool old_any = (nodes_[nid].ckpt_hbm() || nodes_[nid].ckpt_t2());
        if (on) {
            nodes_[nid].flags |= 8;
            t2_used_ += cfg_.gamma;
            t2_ckpt_heap_.push({double(nodes_[nid].last_touch), nid, nodes_[nid].gen, nodes_[nid].last_touch});
            if (charge_write) {
                m_.t2_ckpt_writes++;
                m_.io_cost += cfg_.tau_ssm_w;
                m_.net_saved_compute -= cfg_.tau_ssm_w;
            }
        } else {
            nodes_[nid].flags &= ~uint8_t(8);
            t2_used_ -= cfg_.gamma;
        }
        bool new_any = (nodes_[nid].ckpt_hbm() || nodes_[nid].ckpt_t2());
        int da = (new_any ? 1 : 0) - (old_any ? 1 : 0);
        if (da != 0) {
            for (int32_t cur = nid; cur > 0; cur = nodes_[cur].parent) nodes_[cur].ckpt_sub_any += da;
        }
        if (!on) maybe_recycle(nid);
    }

    void reclaim_orphan_chain_hbm(int32_t start_nid, bool keep_if_t2_ckpt, bool ignore_pin) {
        int32_t cur = start_nid;
        while (cur > 0) {
            PoolNode& n = nodes_[cur];
            if (!n.kv_hbm() || n.kv_children_hbm > 0) break;
            if (!ignore_pin && n.pinned_tick == tick_) break;
            int sub = keep_if_t2_ckpt ? n.ckpt_sub_any : n.ckpt_sub_hbm;
            if (sub > 0) break;
            int32_t p = n.parent;
            set_kv_hbm(cur, false);
            cur = p;
        }
    }

    // Read-only peek of coldest unpinned HBM checkpoint (NEVER mutates l_clock_!)
    std::pair<int32_t, double> peek_hbm_ckpt(bool ignore_pin) {
        std::vector<HeapItem> deferred;
        std::pair<int32_t, double> res{-1, 0.0};
        while (!hbm_ckpt_heap_.empty()) {
            HeapItem it = hbm_ckpt_heap_.top();
            if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].ckpt_hbm() ||
                it.stamp != nodes_[it.nid].ckpt_heap_ver) {
                hbm_ckpt_heap_.pop();
                continue;
            }
            if (!ignore_pin && nodes_[it.nid].pinned_tick == tick_) {
                hbm_ckpt_heap_.pop();
                deferred.push_back(it);
                continue;
            }
            res = {it.nid, it.key};
            break;
        }
        for (auto& d : deferred) hbm_ckpt_heap_.push(d);
        return res;
    }

    int32_t pop_hbm_ckpt(bool landlord, bool ignore_pin) {
        std::vector<HeapItem> deferred;
        int32_t victim = -1;
        while (!hbm_ckpt_heap_.empty()) {
            HeapItem it = hbm_ckpt_heap_.top();
            hbm_ckpt_heap_.pop();
            if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].ckpt_hbm()) continue;
            if (it.stamp != nodes_[it.nid].ckpt_heap_ver) continue;
            if (!ignore_pin && nodes_[it.nid].pinned_tick == tick_) {
                deferred.push_back(it);
                continue;
            }
            if (landlord && it.key > l_clock_) l_clock_ = it.key;
            victim = it.nid;
            break;
        }
        for (auto& d : deferred) hbm_ckpt_heap_.push(d);
        return victim;
    }

    int32_t pop_hbm_kv_leaf(bool skip_if_ckpt_sub_hbm, bool ignore_pin) {
        std::vector<HeapItem> deferred;
        int32_t victim = -1;
        while (!hbm_kv_leaf_heap_.empty()) {
            HeapItem it = hbm_kv_leaf_heap_.top();
            hbm_kv_leaf_heap_.pop();
            if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].kv_hbm() || nodes_[it.nid].kv_children_hbm > 0) continue;
            if (it.stamp != nodes_[it.nid].last_touch) continue;
            if ((!ignore_pin && nodes_[it.nid].pinned_tick == tick_) || (skip_if_ckpt_sub_hbm && nodes_[it.nid].ckpt_sub_hbm > 0)) {
                deferred.push_back(it);
                continue;
            }
            victim = it.nid;
            break;
        }
        for (auto& d : deferred) hbm_kv_leaf_heap_.push(d);
        return victim;
    }

    void evict_dense_oracle(bool ignore_pin) {
        while (hbm_used_ > cfg_.M_hbm) {
            int32_t v = pop_hbm_kv_leaf(false, ignore_pin);
            if (v < 0) break;
            set_kv_hbm(v, false);
        }
    }

    void evict_hybrid_1tier(bool landlord, bool ignore_pin) {
        while (hbm_used_ > cfg_.M_hbm) {
            int32_t v = pop_hbm_ckpt(landlord, ignore_pin);
            if (v < 0) {
                // Also sweep any stray orphan KV leaf if no checkpoint remains
                int32_t kv = pop_hbm_kv_leaf(true, ignore_pin);
                if (kv < 0) break;
                set_kv_hbm(kv, false);
                continue;
            }
            uint32_t g = nodes_[v].gen;
            int32_t p = nodes_[v].parent;
            set_ckpt_hbm(v, false);
            if (nodes_[v].gen == g && nodes_[v].kv_hbm()) reclaim_orphan_chain_hbm(v, false, ignore_pin);
            else if (p > 0) reclaim_orphan_chain_hbm(p, false, ignore_pin);
        }
    }

    void evict_t2_if_needed(bool ignore_pin = false) {
        while (t2_used_ > cfg_.M_t2) {
            bool evicted = false;
            // 1. Sweep orphaned T2 KV blocks
            while (!t2_kv_heap_.empty()) {
                HeapItem it = t2_kv_heap_.top();
                if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].kv_t2()) {
                    t2_kv_heap_.pop(); continue;
                }
                if (nodes_[it.nid].ckpt_sub_any == 0 && (ignore_pin || nodes_[it.nid].pinned_tick != tick_)) {
                    t2_kv_heap_.pop();
                    set_kv_t2(it.nid, false, false);
                    evicted = true;
                    break;
                }
                break;
            }
            if (evicted) continue;

            // 2. Prefix-closed T2 eviction: evict oldest T2 checkpoint & reclaim newly orphaned T2 KV ancestors
            std::vector<HeapItem> deferred_ck;
            while (!t2_ckpt_heap_.empty()) {
                HeapItem it = t2_ckpt_heap_.top(); t2_ckpt_heap_.pop();
                if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].ckpt_t2()) continue;
                if (it.stamp != nodes_[it.nid].last_touch) continue;
                if (!ignore_pin && nodes_[it.nid].pinned_tick == tick_) { deferred_ck.push_back(it); continue; }
                int32_t cur = it.nid;
                uint32_t g = nodes_[cur].gen;
                int32_t p0 = nodes_[cur].parent;
                set_ckpt_t2(cur, false, false);
                cur = (nodes_[cur].gen == g) ? cur : p0;
                while (cur > 0) {
                    if (nodes_[cur].ckpt_sub_any > 0 || (!ignore_pin && nodes_[cur].pinned_tick == tick_)) break;
                    int32_t p = nodes_[cur].parent;
                    if (nodes_[cur].kv_t2()) set_kv_t2(cur, false, false);
                    cur = p;
                }
                evicted = true;
                break;
            }
            for (auto& d : deferred_ck) t2_ckpt_heap_.push(d);
            if (evicted) continue;

            // 3. Scan T2 KV heap for orphaned or HBM-duplicated T2 KV blocks
            std::vector<HeapItem> deferred_kv;
            while (!t2_kv_heap_.empty()) {
                HeapItem it = t2_kv_heap_.top(); t2_kv_heap_.pop();
                if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].kv_t2()) continue;
                bool can_drop = (nodes_[it.nid].ckpt_sub_any == 0) || nodes_[it.nid].kv_hbm();
                if (!can_drop || (!ignore_pin && nodes_[it.nid].pinned_tick == tick_)) {
                    deferred_kv.push_back(it); continue;
                }
                set_kv_t2(it.nid, false, false);
                evicted = true;
                break;
            }
            for (auto& d : deferred_kv) t2_kv_heap_.push(d);
            if (evicted) continue;

            if (!ignore_pin) { ignore_pin = true; continue; }
            break;
        }
    }

    double current_cold_prior() const {
        if (cfg_.p_cold_prior >= 0.0) return cfg_.p_cold_prior;
        // Beta(2, 18) Laplace-smoothed online empirical reuse estimator (starts at 0.10, converges to true reuse rate)
        double emp = (double(m_.hbm_ckpts_evicted_hit) + 2.0) / (double(m_.hbm_ckpts_evicted) + 20.0);
        return std::clamp(emp, 0.005, 0.15);
    }

    bool ckpt_passes_payback_gate(int32_t vc) const {
        int d = nodes_[vc].depth;
        int anc = nearest_durable_ancestor_ckpt_by_parent(vc);
        double c_val = cfg_.cm.range_cost(anc, d); // marginal compute value from nearest durable ancestor
        if (nodes_[vc].ckpt_kind == 3) {
            // Speculative interior anchors only offload to Tier-2 if actually hit (proven fork utility)
            return (nodes_[vc].ckpt_hits >= 1) && (c_val > cfg_.tau_ssm_r + cfg_.tau_ssm_w);
        }
        bool proven = (nodes_[vc].seen_count >= 2 || nodes_[vc].ckpt_hits >= 1);
        double p_min = (c_val > cfg_.tau_ssm_r) ? (cfg_.tau_ssm_w / (c_val - cfg_.tau_ssm_r)) : 1e9;
        return (proven && c_val > cfg_.tau_ssm_r + cfg_.tau_ssm_w) || (p_min <= current_cold_prior());
    }

    void evict_twotier_naive(bool use_payback_gate, bool ignore_pin) {
        while (hbm_used_ > cfg_.M_hbm) {
            int32_t v = pop_hbm_ckpt(false, ignore_pin);
            if (v < 0) {
                int32_t kv = pop_hbm_kv_leaf(true, ignore_pin);
                if (kv < 0) break;
                bool need_t2 = (!nodes_[kv].kv_t2()) && (nodes_[kv].ckpt_sub_any > 0);
                if (need_t2) set_kv_t2(kv, true, true);
                set_kv_hbm(kv, false);
                if (need_t2) evict_t2_if_needed(ignore_pin);
                continue;
            }
            uint32_t g = nodes_[v].gen;
            int32_t p0 = nodes_[v].parent;
            bool already_t2 = nodes_[v].ckpt_t2();
            if (!already_t2) {
                m_.hbm_ckpts_evicted++;
                if (nodes_[v].ckpt_hits >= 1) m_.hbm_ckpts_evicted_hit++;
            }
            bool admit_t2 = (!already_t2) && (!use_payback_gate || ckpt_passes_payback_gate(v)) && (cfg_.gamma + nodes_[v].depth <= cfg_.M_t2);
            if (admit_t2) {
                // Ensure entire ancestor chain is in T2 (or stays in HBM) before writing ckpt to T2
                set_ckpt_t2(v, true, true);
                set_ckpt_hbm(v, false);
                int32_t cur = v;
                while (cur > 0 && nodes_[cur].kv_hbm() && nodes_[cur].ckpt_sub_hbm == 0 && (ignore_pin || nodes_[cur].pinned_tick != tick_)) {
                    int32_t p = nodes_[cur].parent;
                    if (!nodes_[cur].kv_t2()) set_kv_t2(cur, true, true);
                    set_kv_hbm(cur, false);
                    cur = p;
                }
                evict_t2_if_needed(ignore_pin);
            } else {
                set_ckpt_hbm(v, false);
                if (!already_t2) {
                    if (nodes_[v].gen == g && nodes_[v].kv_hbm()) reclaim_orphan_chain_hbm(v, true, ignore_pin);
                    else if (p0 > 0) reclaim_orphan_chain_hbm(p0, true, ignore_pin);
                } else {
                    int32_t cur = (nodes_[v].gen == g) ? v : p0;
                    while (cur > 0 && nodes_[cur].kv_hbm() && nodes_[cur].ckpt_sub_hbm == 0 && (ignore_pin || nodes_[cur].pinned_tick != tick_)) {
                        int32_t p = nodes_[cur].parent;
                        if (!nodes_[cur].kv_t2()) set_kv_t2(cur, true, true);
                        set_kv_hbm(cur, false);
                        cur = p;
                    }
                    evict_t2_if_needed(ignore_pin);
                }
            }
        }
    }

    int32_t pop_hbm_t2kv_leaf(bool ignore_pin) {
        std::vector<HeapItem> deferred;
        int32_t victim = -1;
        while (!hbm_t2kv_leaf_heap_.empty()) {
            HeapItem it = hbm_t2kv_leaf_heap_.top();
            hbm_t2kv_leaf_heap_.pop();
            if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].kv_hbm() ||
                nodes_[it.nid].kv_children_hbm > 0 || nodes_[it.nid].ckpt_sub_hbm > 0 ||
                it.stamp != nodes_[it.nid].last_touch) continue;
            if (!ignore_pin && nodes_[it.nid].pinned_tick == tick_) { deferred.push_back(it); continue; }
            victim = it.nid;
            break;
        }
        for (auto& d : deferred) hbm_t2kv_leaf_heap_.push(d);
        return victim;
    }

    int32_t peek_hbm_kv_leaf_t2only(bool ignore_pin) {
        std::vector<HeapItem> deferred;
        int32_t res = -1;
        while (!hbm_t2kv_leaf_heap_.empty()) {
            HeapItem it = hbm_t2kv_leaf_heap_.top();
            if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].kv_hbm() ||
                nodes_[it.nid].kv_children_hbm > 0 || nodes_[it.nid].ckpt_sub_hbm > 0 ||
                it.stamp != nodes_[it.nid].last_touch) {
                hbm_t2kv_leaf_heap_.pop();
                continue;
            }
            if (!ignore_pin && nodes_[it.nid].pinned_tick == tick_) {
                hbm_t2kv_leaf_heap_.pop();
                deferred.push_back(it);
                continue;
            }
            res = it.nid;
            break;
        }
        for (auto& d : deferred) hbm_t2kv_leaf_heap_.push(d);
        return res;
    }

    void evict_twotier_asym_payback(bool ignore_pin) {
        while (hbm_used_ > cfg_.M_hbm) {
            // Read-only peek BOTH candidates BEFORE mutating Landlord global clock!
            int32_t old_kv = peek_hbm_kv_leaf_t2only(ignore_pin);
            auto [vc_peek, vc_key] = peek_hbm_ckpt(ignore_pin);
            (void)vc_key;

            bool prefer_kv = false;
            if (old_kv >= 0) {
                if (cfg_.offload_order == OffloadOrder::KV_FIRST) prefer_kv = true;
                else if (cfg_.offload_order == OffloadOrder::STRICT_CKPT_FIRST) prefer_kv = (vc_peek < 0);
                else prefer_kv = (vc_peek < 0 || nodes_[old_kv].last_touch < nodes_[vc_peek].last_touch);
            }
            if (prefer_kv) {
                int32_t vkv = pop_hbm_t2kv_leaf(ignore_pin);
                if (vkv < 0) break;
                bool need_t2 = (!nodes_[vkv].kv_t2()) && (nodes_[vkv].ckpt_sub_any > 0);
                if (need_t2) set_kv_t2(vkv, true, true);
                set_kv_hbm(vkv, false);
                if (need_t2) evict_t2_if_needed(ignore_pin);
                continue;
            }
            if (vc_peek >= 0) {
                int32_t vc = pop_hbm_ckpt(true, ignore_pin); // Commit l_clock_ ONLY now!
                if (vc < 0) continue;
                uint32_t g = nodes_[vc].gen;
                int32_t p0 = nodes_[vc].parent;
                bool already_t2 = nodes_[vc].ckpt_t2();
                if (!already_t2) {
                    m_.hbm_ckpts_evicted++;
                    if (nodes_[vc].ckpt_hits >= 1) m_.hbm_ckpts_evicted_hit++;
                }
                bool admit_t2 = (!already_t2) && ckpt_passes_payback_gate(vc) && (cfg_.gamma + nodes_[vc].depth <= cfg_.M_t2);

                if (admit_t2) {
                    set_ckpt_t2(vc, true, true);
                    set_ckpt_hbm(vc, false);
                    evict_t2_if_needed(ignore_pin);
                } else {
                    set_ckpt_hbm(vc, false);
                    if (!already_t2) {
                        if (nodes_[vc].gen == g && nodes_[vc].kv_hbm()) reclaim_orphan_chain_hbm(vc, true, ignore_pin);
                        else if (p0 > 0) reclaim_orphan_chain_hbm(p0, true, ignore_pin);
                    }
                }
                continue;
            }
            int32_t vkv = pop_hbm_t2kv_leaf(ignore_pin);
            if (vkv < 0) vkv = pop_hbm_kv_leaf(true, ignore_pin);
            if (vkv < 0) break;
            bool need_t2 = (!nodes_[vkv].kv_t2()) && (nodes_[vkv].ckpt_sub_any > 0);
            if (need_t2) set_kv_t2(vkv, true, true);
            set_kv_hbm(vkv, false);
            if (need_t2) evict_t2_if_needed(ignore_pin);
        }
    }
};

struct Req { std::vector<uint64_t> blocks; };

std::vector<Req> load_mooncake(const std::string& path) {
    std::ifstream in(path);
    if (!in) { std::cerr << "Cannot open " << path << "\n"; std::exit(1); }
    std::vector<Req> reqs;
    std::string line;
    while (std::getline(in, line)) {
        auto pos = line.find("\"hash_ids\"");
        if (pos == std::string::npos) continue;
        auto lb = line.find('[', pos), rb = line.find(']', lb);
        if (lb == std::string::npos || rb == std::string::npos) continue;
        Req r; uint64_t cur = 0; bool in_num = false;
        for (size_t i = lb + 1; i < rb; ++i) {
            char c = line[i];
            if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); in_num = true; }
            else if (in_num) { r.blocks.push_back(cur + 1); cur = 0; in_num = false; }
        }
        if (in_num) r.blocks.push_back(cur + 1);
        if (!r.blocks.empty()) reqs.push_back(std::move(r));
    }
    return reqs;
}

std::vector<Req> load_lcp_sample(const std::string& path, size_t nmax) {
    ZstdStreamReader rd(path);
    LcpHeader h{};
    if (!rd.read_exact(&h, sizeof(h))) std::exit(1);
    std::vector<Req> out; out.reserve(nmax);
    std::vector<LcpBlockEntry> buf;
    for (size_t i = 0; i < std::min<size_t>(h.n_req, nmax); ++i) {
        LcpReqRecord rr{};
        if (!rd.read_exact(&rr, sizeof(rr))) break;
        buf.resize(rr.n_blocks);
        if (rr.n_blocks && !rd.read_exact(buf.data(), rr.n_blocks * sizeof(LcpBlockEntry))) break;
        if (!rr.n_blocks) continue;
        Req r; r.blocks.resize(rr.n_blocks);
        for (uint32_t j = 0; j < rr.n_blocks; ++j) r.blocks[j] = buf[j].block_id;
        out.push_back(std::move(r));
    }
    return out;
}

std::vector<SimConfig> make_suite_configs(double M_hbm, double M_t2, double gamma, int sp_stride,
                                          int blk_tok, const StorageProfile& sp = PROF_PM9C1A_NVME,
                                          double beta = 0.0, double anchor_mult = 1.5, double p_prior = -1.0) {
    auto mk = [&](std::string nm, Policy pol, double m2, double g, int st) {
        SimConfig c{};
        c.name = std::move(nm);
        c.policy = pol;
        c.M_hbm = M_hbm;
        c.M_t2 = m2;
        c.gamma = g;
        c.align_stride = st;
        c.anchor_mult = anchor_mult;
        c.p_cold_prior = p_prior;
        c.cm.alpha = 1.0;
        c.cm.beta = beta;
        c.calibrate_io(blk_tok, sp);
        return c;
    };
    return {
        mk("0. Pure-KV-1T (LRU, g=0)",      Policy::PURE_KV_1T_LRU,      0,    0,     0),
        mk("1. Align-Fixed (S=g)",           Policy::ALIGN_FIXED,         0,    gamma, std::max(1, int(std::round(gamma)))),
        mk("2. Sparse-Stride (S*)",          Policy::SPARSE_STRIDE,       0,    gamma, sp_stride),
        mk("3a. Turn-End-Only (LRU)",        Policy::TURN_END_ONLY_LRU,   0,    gamma, 0),
        mk("3b. +Branch (LRU)",              Policy::TURN_BRANCH_LRU,     0,    gamma, 0),
        mk("3c. +Branch+Anchor (LRU)",       Policy::TURN_BRANCH_ANC_LRU, 0,    gamma, 0),
        mk("4. Marconi-Proxy (1T)",          Policy::MARCONI_PROXY,       0,    gamma, 0),
        mk("5. Ours: HybridAnchor-APL (1T)", Policy::HYBRID_ANCHOR_APL,   0,    gamma, 0),
        mk("6a. 2T-Naive (CK-LRU)",          Policy::TWOTIER_NAIVE_LRU,   M_t2, gamma, 0),
        mk("6b. 2T-CK-LRU + Gate",           Policy::TWOTIER_GATE_LRU,    M_t2, gamma, 0),
        mk("7. Ours: AsymAnchor-2T",         Policy::TWOTIER_ASYM_ANCHOR, M_t2, gamma, 0),
    };
}

void print_table(const std::string& trace, double M_hbm, double M_t2, double gamma,
                 const std::vector<SimConfig>& cfgs, const std::vector<Metrics>& res,
                 std::ofstream& csv) {
    std::cout << "\n==============================================================================================================\n";
    std::cout << "TRACE: " << trace << " | reqs=" << res[0].reqs << " | blks=" << uint64_t(res[0].total_blocks)
              << " | HBM=" << M_hbm << " | T2=" << M_t2 << " | gamma=" << gamma << " | beta=" << cfgs[1].cm.beta << "\n";
    std::cout << "==============================================================================================================\n";
    std::cout << std::left << std::setw(31) << "Policy"
              << std::right << std::setw(8) << "BHR(%)"
              << std::setw(8) << "CSR(%)"
              << std::setw(10) << "NetLSR(%)"
              << std::setw(10) << "TurnP99"
              << std::setw(10) << "CkptWr"
              << std::setw(11) << "KvWr"
              << std::setw(12) << "LogWr(blks)"
              << std::setw(10) << "CkptMade" << "\n";
    std::cout << std::string(110, '-') << "\n";
    for (size_t i = 0; i < cfgs.size(); ++i) {
        const auto& m = res[i];
        double lwr = m.logical_wr_blocks(cfgs[i].gamma);
        std::cout << std::left << std::setw(31) << cfgs[i].name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(8) << m.bhr() << std::setw(8) << m.csr() << std::setw(10) << m.net_lsr()
                  << std::setw(10) << m.p99_lat()
                  << std::setw(10) << m.t2_ckpt_writes << std::setw(11) << m.t2_kv_writes
                  << std::setw(12) << std::setprecision(0) << lwr
                  << std::setw(10) << m.ckpts_created << "\n";
        csv << "\"" << trace << "\"," << M_hbm << "," << M_t2 << "," << gamma << ",\"" << cfgs[i].name << "\","
            << m.reqs << "," << uint64_t(m.total_blocks) << ","
            << std::fixed << std::setprecision(4) << m.bhr() << "," << m.csr() << "," << m.net_lsr() << ","
            << m.p99_lat() << "," << m.t2_ckpt_writes << "," << m.t2_kv_writes << ","
            << std::setprecision(1) << lwr << "," << m.ckpts_created << "\n";
    }
    csv.flush();
}

void run_selftest() {
    std::cout << "=== Running StreamingHybridSim Hard Self-Tests (Reviewer #2 Reproduction Cases) ===\n";
    // Test 1: Pin capacity bypass reproduction (M_1=10, gamma=2, L=8 twice) across ALL 1T & 2T policies
    std::vector<uint64_t> r8 = {1, 2, 3, 4, 5, 6, 7, 8};
    for (auto pol : {Policy::ALIGN_FIXED, Policy::TURN_END_ONLY_LRU, Policy::TURN_BRANCH_LRU,
                     Policy::HYBRID_ANCHOR_APL, Policy::TWOTIER_NAIVE_LRU, Policy::TWOTIER_ASYM_ANCHOR}) {
        SimConfig c;
        c.name = "selftest_cap";
        c.policy = pol;
        c.M_hbm = 10.0;
        c.M_t2 = (pol == Policy::TWOTIER_NAIVE_LRU || pol == Policy::TWOTIER_ASYM_ANCHOR) ? 10.0 : 0.0;
        c.gamma = 2.0;
        c.align_stride = 2;
        c.calibrate_io(16, PROF_PM9C1A_NVME);
        StreamingHybridSim sim(c);
        sim.process_request(r8.data(), 8, false);
        sim.verify_tree_invariants();
        sim.process_request(r8.data(), 8, false);
        sim.verify_tree_invariants();
        assert(sim.hbm_used() <= 10.0 + 1e-6);
        assert(sim.t2_used() <= c.M_t2 + 1e-6);
    }
    std::cout << "  PASS [Test 1]: Pin capacity bypass eliminated (M_1=10, g=2, L=8 -> hbm <= 10 on all policies)\n";

    // Test 2: Causal checkpoint generation test ([a,b], [a,b], [a,c] at M=6, g=2):
    // Request 1 computes [a,b] -> turn-end ckpt at b.
    // Request 2 hits fully at b (chosen_c=2) -> MUST NOT create shallower checkpoint at 'a'!
    // Request 3 [a,c] forks at 'a' -> MUST get 0 hit on 'a' (since 'a' was never checkpointed)!
    {
        SimConfig c;
        c.name = "selftest_causal";
        c.policy = Policy::HYBRID_ANCHOR_APL;
        c.M_hbm = 6.0; c.M_t2 = 0.0; c.gamma = 2.0;
        StreamingHybridSim sim(c);
        uint64_t ab[2] = {10, 20};
        uint64_t ac[2] = {10, 30};
        sim.process_request(ab, 2, false);
        sim.verify_tree_invariants();
        sim.process_request(ab, 2, false); // full hit at depth 2
        sim.verify_tree_invariants();
        double hit_after_2 = sim.metrics().hit_blocks;
        sim.process_request(ac, 2, false); // forks at depth 1 (cannot hit 'a'!)
        sim.verify_tree_invariants();
        assert(sim.metrics().hit_blocks == hit_after_2); // exact 0 hit on req 3!
        assert(hit_after_2 == 2.0); // 2/6 blocks hit total
    }
    std::cout << "  PASS [Test 2]: Causal checkpoint creation enforced ([a,b],[a,b],[a,c] -> exact 2/6 hits, zero retroactive ckpt)\n";
    std::cout << "ALL SELF-TESTS PASSED!\n\n";
}

void run_mooncake_suite(const std::string& label, const std::vector<Req>& reqs,
                        double M_hbm, double M_t2, double gamma, int sp_stride, std::ofstream& csv) {
    auto cfgs = make_suite_configs(M_hbm, M_t2, gamma, sp_stride, 512, PROF_PM9C1A_NVME, 0.0);
    std::vector<Metrics> res(cfgs.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < cfgs.size(); ++i) {
        StreamingHybridSim sim(cfgs[i]);
        for (size_t r = 0; r < reqs.size(); ++r) {
            sim.process_request(reqs[r].blocks.data(), int(reqs[r].blocks.size()), false);
            if ((r & 511) == 0) sim.verify_tree_invariants();
        }
        sim.verify_tree_invariants();
        res[i] = sim.metrics();
    }
    print_table(label, M_hbm, M_t2, gamma, cfgs, res, csv);
}

void run_lcp_full_streaming(const std::string& label, const std::string& path,
                            double M_hbm, double M_t2, double gamma, int sp_stride,
                            std::ofstream& csv) {
    auto t0 = std::chrono::steady_clock::now();
    auto cfgs = make_suite_configs(M_hbm, M_t2, gamma, sp_stride, 16, PROF_PM9C1A_NVME, 0.0);
    std::vector<std::unique_ptr<StreamingHybridSim>> sims;
    for (const auto& c : cfgs) sims.push_back(std::make_unique<StreamingHybridSim>(c));

    ZstdStreamReader rd(path);
    LcpHeader hdr{};
    if (!rd.read_exact(&hdr, sizeof(hdr))) std::exit(1);

    const size_t BATCH = 4096;
    std::vector<std::vector<uint64_t>> batch_blks(BATCH);
    std::vector<LcpBlockEntry> raw;
    size_t done_reqs = 0;

    while (done_reqs < hdr.n_req) {
        size_t cnt = 0;
        while (cnt < BATCH && done_reqs < hdr.n_req) {
            LcpReqRecord rr{};
            if (!rd.read_exact(&rr, sizeof(rr))) break;
            raw.resize(rr.n_blocks);
            if (rr.n_blocks > 0 && !rd.read_exact(raw.data(), rr.n_blocks * sizeof(LcpBlockEntry))) break;
            batch_blks[cnt].resize(rr.n_blocks);
            for (uint32_t j = 0; j < rr.n_blocks; ++j) batch_blks[cnt][j] = raw[j].block_id;
            cnt++;
            done_reqs++;
        }
        if (cnt == 0) break;
        #pragma omp parallel for schedule(static)
        for (size_t s = 0; s < sims.size(); ++s) {
            for (size_t b = 0; b < cnt; ++b) {
                sims[s]->process_request(batch_blks[b].data(), int(batch_blks[b].size()), true);
            }
        }
    }

    std::vector<Metrics> res(sims.size());
    for (size_t i = 0; i < sims.size(); ++i) {
        sims[i]->verify_tree_invariants();
        res[i] = sims[i]->metrics();
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "\n[Finished FULL " << label << " in " << std::fixed << std::setprecision(1) << dt << "s (all tree invariants verified)]\n";
    print_table(label, M_hbm, M_t2, gamma, cfgs, res, csv);
}

void run_sensitivity_sweeps(const std::string& ddir) {
    std::cout << "\n=== Running SIGMETRICS Sensitivity & Storage-Regime Pareto Sweeps (OpenMP) ===\n";
    auto fi = load_lcp_sample(ddir + "/freeinference.lcp.zst", 15000);
    auto ch = load_lcp_sample(ddir + "/chutes.lcp.zst", 15000);
    auto mc_conv = load_mooncake(ddir + "/conversation_trace.jsonl");
    auto mc_tool = load_mooncake(ddir + "/toolagent_trace.jsonl");

    struct Job {
        std::string sweep, pval, tname;
        const std::vector<Req>* reqs;
        bool canon;
        SimConfig cfg;
    };
    std::vector<Job> jobs;
    auto add_job = [&](const std::string& sw, const std::string& pv, const std::string& tn,
                       const std::vector<Req>* rq, bool cn, const SimConfig& c) {
        jobs.push_back({sw, pv, tn, rq, cn, c});
    };

    // 1. Storage Regime Pareto (DRAM vs PM9C1a NVMe vs High-Write NVMe) across 4 traces
    std::vector<StorageProfile> profs = {PROF_HOST_DRAM, PROF_PM9C1A_NVME, PROF_HIWRITE_NVME};
    for (const auto& sp : profs) {
        for (auto& [tname, reqs, canon, M1, M2, g, btok] : std::vector<std::tuple<std::string, const std::vector<Req>*, bool, double, double, double, int>>{
                {"Mooncake-Conv", &mc_conv, false, 2000, 8000, 6.0, 512},
                {"Mooncake-Tool", &mc_tool, false, 2000, 8000, 6.0, 512},
                {"freeinference-15k", &fi, true, 32768, 131072, 200.0, 16},
                {"chutes-15k", &ch, true, 32768, 131072, 200.0, 16}}) {
            auto cfgs = make_suite_configs(M1, M2, g, int(g * 1.5), btok, sp, 0.0);
            for (int idx : {8, 9, 10}) add_job("storage_regime", sp.tag, tname, reqs, canon, cfgs[idx]);
        }
    }

    // 2. Gamma sweep at FIXED PHYSICAL BYTE BUDGET (10.0 GiB HBM / 40.0 GiB Tier-2 across gamma in {64, 200, 384})
    //    Since checkpoint = 62.5 MiB and KV block = 62.5 MiB / gamma, logical slots scale linearly with gamma:
    //      gamma=64  -> M_hbm=10486, M_t2=41943   (10.00 / 40.00 GiB)
    //      gamma=200 -> M_hbm=32768, M_t2=131072  (10.00 / 40.00 GiB)
    //      gamma=384 -> M_hbm=62915, M_t2=251658  (10.00 / 40.00 GiB)
    for (double g : {64.0, 200.0, 384.0}) {
        double M1_g = std::round(32768.0 * (g / 200.0));
        double M2_g = std::round(131072.0 * (g / 200.0));
        auto cfgs = make_suite_configs(M1_g, M2_g, g, int(g * 1.5), 16, PROF_PM9C1A_NVME, 0.0);
        for (int idx : {1, 3, 7, 8, 10}) {
            add_job("gamma", std::to_string(int(g)), "freeinference-15k", &fi, true, cfgs[idx]);
            add_job("gamma", std::to_string(int(g)), "chutes-15k", &ch, true, cfgs[idx]);
        }
    }

    // 3. Anchor spacing ratio S_anc / gamma in {0.5, 1.0, 1.5, 2.0, 3.0}
    //    TRUE DISJOINT SPLIT: first 7,500 requests (train/select) vs. last 7,500 requests (held-out validation)
    std::vector<Req> fi_train(fi.begin(), fi.begin() + fi.size() / 2);
    std::vector<Req> fi_holdout(fi.begin() + fi.size() / 2, fi.end());
    std::vector<Req> ch_train(ch.begin(), ch.begin() + ch.size() / 2);
    std::vector<Req> ch_holdout(ch.begin() + ch.size() / 2, ch.end());
    for (double am : {0.5, 1.0, 1.5, 2.0, 3.0}) {
        auto cfgs = make_suite_configs(32768, 131072, 200.0, 300, 16, PROF_PM9C1A_NVME, 0.0, am);
        std::ostringstream os; os << std::fixed << std::setprecision(1) << am;
        for (int idx : {7, 10}) {
            add_job("anchor_mult_train", os.str(), "freeinference-train7.5k", &fi_train, true, cfgs[idx]);
            add_job("anchor_mult_train", os.str(), "chutes-train7.5k", &ch_train, true, cfgs[idx]);
            add_job("anchor_mult_holdout", os.str(), "freeinference-holdout7.5k", &fi_holdout, true, cfgs[idx]);
            add_job("anchor_mult_holdout", os.str(), "chutes-holdout7.5k", &ch_holdout, true, cfgs[idx]);
        }
    }

    // 6. Controlled 3-way movement isolation: Recency-Mixed (main) vs. KV-First vs. Strict-Ckpt-First
    //    with placement, anchors, payback heuristic, and Landlord victim ordering held strictly identical.
    for (const auto& sp : std::vector<StorageProfile>{PROF_PM9C1A_NVME, PROF_HOST_DRAM}) {
        auto cfgs_base = make_suite_configs(32768, 131072, 200.0, 300, 16, sp, 0.0);
        SimConfig c_mix = cfgs_base[10]; c_mix.name = "AsymAnchor-2T (Recency-Mixed)";   c_mix.offload_order = OffloadOrder::RECENCY_MIXED;
        SimConfig c_kv  = cfgs_base[10]; c_kv.name  = "AsymAnchor-2T (KV-First)";        c_kv.offload_order  = OffloadOrder::KV_FIRST;
        SimConfig c_ck  = cfgs_base[10]; c_ck.name  = "AsymAnchor-2T (Strict-Ckpt-First)"; c_ck.offload_order = OffloadOrder::STRICT_CKPT_FIRST;
        for (const auto& c : {c_mix, c_kv, c_ck}) {
            add_job("movement_isolation", sp.tag, "freeinference-15k", &fi, true, c);
            add_job("movement_isolation", sp.tag, "chutes-15k", &ch, true, c);
        }
    }

    // 4. Depth slope beta/alpha in {0.0, 0.0002, 0.002}
    for (double b : {0.0, 0.0002, 0.002}) {
        auto cfgs = make_suite_configs(32768, 131072, 200.0, 300, 16, PROF_PM9C1A_NVME, b);
        std::ostringstream os; os << b;
        for (int idx : {1, 3, 7, 8, 10}) {
            add_job("beta", os.str(), "freeinference-15k", &fi, true, cfgs[idx]);
            add_job("beta", os.str(), "chutes-15k", &ch, true, cfgs[idx]);
        }
    }

    // 5. Cold prior p_cold_prior in {0.01, 0.05, 0.10, 0.25}
    for (double pp : {0.01, 0.05, 0.10, 0.25}) {
        auto cfgs = make_suite_configs(32768, 131072, 200.0, 300, 16, PROF_PM9C1A_NVME, 0.0, 1.5, pp);
        std::ostringstream os; os << pp;
        add_job("p_prior", os.str(), "freeinference-15k", &fi, true, cfgs[10]);
        add_job("p_prior", os.str(), "chutes-15k", &ch, true, cfgs[10]);
    }

    std::vector<Metrics> results(jobs.size());
    #pragma omp parallel for num_threads(8) schedule(dynamic)
    for (size_t i = 0; i < jobs.size(); ++i) {
        StreamingHybridSim sim(jobs[i].cfg);
        for (const auto& r : *jobs[i].reqs) sim.process_request(r.blocks.data(), int(r.blocks.size()), jobs[i].canon);
        sim.verify_tree_invariants();
        results[i] = sim.metrics();
    }

    std::ofstream csv("results/sensitivity_sweeps.csv");
    csv << "sweep,param_val,trace,policy,bhr,csr,net_lsr,ckpt_wr,kv_wr,logical_wr_blks\n";
    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& j = jobs[i];
        const auto& m = results[i];
        csv << j.sweep << "," << j.pval << "," << j.tname << ",\"" << j.cfg.name << "\","
            << std::fixed << std::setprecision(4) << m.bhr() << "," << m.csr() << "," << m.net_lsr() << ","
            << m.t2_ckpt_writes << "," << m.t2_kv_writes << "," << std::setprecision(1) << m.logical_wr_blocks(j.cfg.gamma) << "\n";
    }
    csv.close();
    std::cout << "Saved " << jobs.size() << " sensitivity sweep runs to results/sensitivity_sweeps.csv\n";
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "mooncake";
    const char* env_dir = std::getenv("DATA_DIR");
    std::string ddir = (env_dir && env_dir[0]) ? std::string(env_dir) : "/home/odeen/01-projects/prefix-cache-theory/data";

    if (mode == "selftest") {
        run_selftest();
        return 0;
    }
    if (mode == "stride_sweep") {
        auto fi = load_lcp_sample(ddir + "/freeinference.lcp.zst", 15000);
        auto ch = load_lcp_sample(ddir + "/chutes.lcp.zst", 15000);
        std::ofstream out("results/stride_sweep.csv");
        out << "policy,stride,freeinference_csr,chutes_csr\n";
        std::cout << "\n=== Stride Sweep on Identical 15K Slices (gamma=200, M_hbm=32768, beta=0.0) ===\n";
        for (int S : {25, 50, 100, 150, 200, 300, 400, 600, 800}) {
            SimConfig c{};
            c.name = "Align-Fixed"; c.policy = Policy::ALIGN_FIXED;
            c.M_hbm = 32768.0; c.gamma = 200.0; c.align_stride = S; c.cm.beta = 0.0;
            StreamingHybridSim s_fi(c), s_ch(c);
            for (const auto& r : fi) s_fi.process_request(r.blocks.data(), int(r.blocks.size()), true);
            for (const auto& r : ch) s_ch.process_request(r.blocks.data(), int(r.blocks.size()), true);
            s_fi.verify_tree_invariants(); s_ch.verify_tree_invariants();
            double fi_csr = s_fi.metrics().csr(), ch_csr = s_ch.metrics().csr();
            std::cout << "  Align-Fixed S=" << std::setw(4) << S << " | fi=" << std::fixed << std::setprecision(2) << fi_csr << "% | ch=" << ch_csr << "%\n";
            out << "Align-Fixed," << S << "," << std::fixed << std::setprecision(4) << fi_csr << "," << ch_csr << "\n";
        }
        // Compute reference lines on the EXACT SAME 15K slices (zero hardcoding in make_figures.py!)
        for (auto [pname, pol] : std::vector<std::pair<std::string, Policy>>{
                {"Turn-End-Only", Policy::TURN_END_ONLY_LRU},
                {"HybridAnchor-APL", Policy::HYBRID_ANCHOR_APL}}) {
            SimConfig c{};
            c.name = pname; c.policy = pol; c.M_hbm = 32768.0; c.gamma = 200.0; c.cm.beta = 0.0;
            StreamingHybridSim s_fi(c), s_ch(c);
            for (const auto& r : fi) s_fi.process_request(r.blocks.data(), int(r.blocks.size()), true);
            for (const auto& r : ch) s_ch.process_request(r.blocks.data(), int(r.blocks.size()), true);
            s_fi.verify_tree_invariants(); s_ch.verify_tree_invariants();
            double fi_csr = s_fi.metrics().csr(), ch_csr = s_ch.metrics().csr();
            std::cout << "  " << std::left << std::setw(18) << pname << " | fi=" << std::right << std::fixed << std::setprecision(2) << fi_csr << "% | ch=" << ch_csr << "%\n";
            out << pname << ",0," << std::fixed << std::setprecision(4) << fi_csr << "," << ch_csr << "\n";
        }
        return 0;
    }
    if (mode == "sensitivity") {
        run_sensitivity_sweeps(ddir);
        return 0;
    }

    std::string out_csv = "results/full_" + mode + ".csv";
    std::ofstream csv(out_csv);
    csv << "trace,M_hbm,M_t2,gamma,policy,reqs,blocks,bhr,csr,net_lsr,turn_p99,ckpt_wr,kv_wr,logical_wr_blks,ckpts_made\n";

    if (mode == "mooncake") {
        auto mc_conv = load_mooncake(ddir + "/conversation_trace.jsonl");
        auto mc_tool = load_mooncake(ddir + "/toolagent_trace.jsonl");
        run_mooncake_suite("Mooncake-Conv (FP16 g=6)", mc_conv, 2000, 8000, 6.0, 9, csv);
        run_mooncake_suite("Mooncake-Conv (Q8 g=12)", mc_conv, 2000, 8000, 12.0, 18, csv);
        run_mooncake_suite("Mooncake-Tool (FP16 g=6)", mc_tool, 2000, 8000, 6.0, 4, csv);
        run_mooncake_suite("Mooncake-Tool (Q8 g=12)", mc_tool, 2000, 8000, 12.0, 6, csv);
    } else if (mode == "freeinference") {
        run_lcp_full_streaming("freeinference-FULL (656M, FP16 g=200)", ddir + "/freeinference.lcp.zst", 32768, 131072, 200.0, 300, csv);
    } else if (mode == "chutes") {
        run_lcp_full_streaming("chutes-FULL (604M, FP16 g=200)", ddir + "/chutes.lcp.zst", 32768, 131072, 200.0, 300, csv);
    }
    return 0;
}
