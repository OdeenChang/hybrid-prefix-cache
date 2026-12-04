#include <algorithm>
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
#include <omp.h>
#include <queue>
#include <string>
#include <vector>
#include <zstd.h>

// ============================================================================
// Paper C Full-Scale Streaming Hybrid Prefix Cache Benchmark (1.26B Blocks)
//
// Memory-bounded O(M_hbm + M_t2) pool with immediate node recycling,
// FlatMap open addressing, fixed-memory 2-bit Ghost filter, and O(log N)
// lazy min-heaps (exact Landlord Global Clock + LRU heaps).
//
// Modes:
//   ./hybrid_full_benchmark mooncake        (Mooncake-Conv & Tool, gamma=6 & 12)
//   ./hybrid_full_benchmark freeinference   (FULL 656M blocks, gamma=200 & 384)
//   ./hybrid_full_benchmark chutes          (FULL 604M blocks, gamma=200 & 384)
//   ./hybrid_full_benchmark stride_sweep    (Alignment Cliff vs Fork-Blindness curve)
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

// Fast power-of-2 open-addressing map (key=0 is empty sentinel)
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

// Exact bounded FIFO Ring GhostTable (zero saturation even across 1.26B+ blocks!)
class GhostCounter {
public:
    explicit GhostCounter(size_t cap = 262144) : cap_(cap), ring_(cap, 0), map_(cap) {}
    inline uint8_t inc_and_get(uint64_t k) {
        if (k == 0) return 1;
        int32_t idx = map_.find(k);
        if (idx >= 0) return 2; // Seen within recent 262K-block ghost window!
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
    double alpha = 1.0, beta = 0.002;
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
    std::vector<float> turn_lat_sample; // sampled every K reqs for TurnP99
    double bhr() const { return total_blocks > 0 ? 100.0 * hit_blocks / total_blocks : 0.0; }
    double csr() const { return total_compute > 0 ? 100.0 * saved_compute / total_compute : 0.0; }
    double net_lsr() const { return total_compute > 0 ? 100.0 * net_saved_compute / total_compute : 0.0; }
    double p99_lat() const {
        if (turn_lat_sample.empty()) return 0.0;
        std::vector<float> v = turn_lat_sample;
        size_t idx = std::min(v.size() - 1, size_t(v.size() * 0.99));
        std::nth_element(v.begin(), v.begin() + idx, v.end());
        return v[idx];
    }
};

enum class Policy {
    DENSE_KV_ORACLE,
    ALIGN_VLLM,
    SPARSE_PC_STATIC,
    TURN_LRU,
    MARCONI_SCORE,
    HYBRID_ANCHOR_APL,
    TWOTIER_NAIVE_LRU,
    TWOTIER_ASYM_ANCHOR
};

struct SimConfig {
    std::string name;
    Policy policy;
    double M_hbm, M_t2 = 0, gamma;
    int align_stride = 0;
    double tau_kv_r = 0.50, tau_kv_w = 0.15;
    double tau_ssm_r = 3.0, tau_ssm_w = 1.0;
    double p_cold_prior = 0.005;
    CostModel cm;
};

struct PoolNode {
    uint64_t path_hash = 0;
    int32_t parent = -1;
    int32_t depth = 0;
    int32_t ref_children = 0;     // live children in pool
    int32_t kv_children_hbm = 0;
    int32_t ckpt_sub_hbm = 0;
    int32_t ckpt_sub_any = 0;
    uint64_t last_touch = 0;
    uint64_t ckpt_heap_ver = 0;   // exact monotonic version for O(log N) lazy checkpoint heap
    uint64_t pinned_tick = 0;     // == tick_ iff currently pinned by active request
    uint32_t gen = 0;             // incremented on recycle to invalidate stale heap entries
    uint16_t ckpt_hits = 0;
    uint8_t seen_count = 0;
    uint8_t ckpt_kind = 0;        // 1=turn, 2=branch, 3=anchor
    uint8_t flags = 0;            // bit0:kv_hbm, bit1:kv_t2, bit2:ckpt_hbm, bit3:ckpt_t2
    double landlord_deadline = 0.0; // exact O(log N) Landlord deadline = clock + credit/size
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
    uint64_t stamp; // last_touch or version
    bool operator>(const HeapItem& o) const { return key > o.key; }
};

class StreamingHybridSim {
public:
    explicit StreamingHybridSim(SimConfig cfg)
        : cfg_(cfg), map_(size_t(cfg.M_hbm + cfg.M_t2 + 65536)), ghost_(262144) {
        nodes_.reserve(size_t(cfg.M_hbm + cfg.M_t2 + 65536));
        // Slot 0 is permanent root
        PoolNode root;
        root.path_hash = 1;
        root.parent = -1;
        root.depth = 0;
        root.flags = 1 | 4; // kv_hbm | ckpt_hbm
        nodes_.push_back(root);
        map_.insert(1, 0);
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

        // Compute canonical prefix-path hash for each depth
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
                if (cfg_.policy == Policy::DENSE_KV_ORACLE) {
                    if (h_kv_hbm == i + 1) best_c_hbm = i + 1;
                } else {
                    if (h_kv_hbm == i + 1 && nodes_[nid].ckpt_hbm()) best_c_hbm = i + 1;
                    if (h_kv_any == i + 1 && (nodes_[nid].ckpt_hbm() || nodes_[nid].ckpt_t2())) best_c_any = i + 1;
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
                    push_hbm_ckpt(cnid);
                }
            }
        }

        for (int i = 0; i < chosen_c; ++i) touch_node(path_nids_[i]);
        if (chosen_c > 0 && cfg_.policy != Policy::DENSE_KV_ORACLE) {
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

        // 3. Admission
        if (cfg_.policy == Policy::DENSE_KV_ORACLE) {
            int admit_L = std::min(L, int(cfg_.M_hbm));
            ensure_path_allocated(admit_L);
            for (int i = 0; i < admit_L; ++i) {
                if (!nodes_[path_nids_[i]].kv_hbm()) set_kv_hbm(path_nids_[i], true);
                touch_node(path_nids_[i]);
            }
            evict_dense_oracle();
        } else if (cfg_.policy == Policy::ALIGN_VLLM || cfg_.policy == Policy::SPARSE_PC_STATIC) {
            int S = std::max(1, cfg_.align_stride);
            int max_aligned = (L / S) * S;
            if (max_aligned > 0 && max_aligned + (max_aligned / S) * cfg_.gamma <= cfg_.M_hbm) {
                ensure_path_allocated(max_aligned);
                for (int i = 0; i < max_aligned; ++i) {
                    int32_t nid = path_nids_[i];
                    if (!nodes_[nid].kv_hbm()) set_kv_hbm(nid, true);
                    touch_node(nid);
                    if ((i + 1) % S == 0 && !nodes_[nid].ckpt_hbm()) {
                        set_ckpt_hbm(nid, true);
                        m_.ckpts_created++;
                        push_hbm_ckpt(nid);
                    }
                }
            }
            evict_hybrid_1tier(false, false);
        } else {
            bool is_anchor = (cfg_.policy == Policy::HYBRID_ANCHOR_APL || cfg_.policy == Policy::TWOTIER_ASYM_ANCHOR);
            to_ckpt_.clear();

            // 1. Proven branch point (NEVER gated!)
            int branch_depth = 0;
            for (int i = 0; i + 1 < L; ++i) {
                if (path_seen_[i] >= 2 && path_seen_[i + 1] == 1) branch_depth = i + 1;
            }
            if (branch_depth > 0) {
                int32_t bnid = path_nids_[branch_depth - 1];
                if (bnid < 0 || (!nodes_[bnid].ckpt_hbm() && !nodes_[bnid].ckpt_t2())) {
                    if (cfg_.gamma + branch_depth <= cfg_.M_hbm || cfg_.M_t2 > 0)
                        to_ckpt_.push_back({branch_depth, 2});
                }
            }

            // 2. Sparse Interior Anchors for long unbranched spans (S_anc = 1.5 * gamma)
            if (is_anchor) {
                int S_anc = std::max(4, int(std::round(1.5 * cfg_.gamma)));
                for (int d = S_anc; d + S_anc / 2 < L; d += S_anc) {
                    if (cfg_.gamma + d > cfg_.M_hbm && cfg_.M_t2 <= 0) break;
                    if (branch_depth > 0 && std::abs(d - branch_depth) < S_anc / 2) continue;
                    int32_t anid = path_nids_[d - 1];
                    if (anid < 0 || (!nodes_[anid].ckpt_hbm() && !nodes_[anid].ckpt_t2()))
                        to_ckpt_.push_back({d, 3});
                }
            }

            // 3. Turn-end checkpoint
            if (cfg_.gamma + L <= cfg_.M_hbm || cfg_.M_t2 > 0) {
                int32_t enid = path_nids_[L - 1];
                if (enid < 0 || (!nodes_[enid].ckpt_hbm() && !nodes_[enid].ckpt_t2()))
                    to_ckpt_.push_back({L, 1});
            }

            std::sort(to_ckpt_.begin(), to_ckpt_.end());
            int max_admit_d = chosen_c;
            for (auto& pr : to_ckpt_) max_admit_d = std::max(max_admit_d, pr.first);

            if (max_admit_d > 0) {
                ensure_path_allocated(max_admit_d);
                for (int i = 0; i < max_admit_d; ++i) {
                    int32_t nid = path_nids_[i];
                    if (!nodes_[nid].kv_hbm()) set_kv_hbm(nid, true);
                    touch_node(nid);
                }
                int last_anc_d = 0;
                for (int i = 0; i < max_admit_d; ++i) {
                    if (nodes_[path_nids_[i]].ckpt_hbm() || nodes_[path_nids_[i]].ckpt_t2()) {
                        // Track nearest ancestor before each new ckpt
                    }
                }
                for (auto& pr : to_ckpt_) {
                    int d = pr.first; uint8_t kind = pr.second;
                    int32_t nid = path_nids_[d - 1];
                    if (!nodes_[nid].ckpt_hbm()) {
                        int anc = nearest_ancestor_ckpt(d - 1);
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
                    last_anc_d = d;
                }
                (void)last_anc_d;
                if (chosen_c > 0 && nodes_[path_nids_[chosen_c - 1]].ckpt_hbm()) {
                    int32_t nid = path_nids_[chosen_c - 1];
                    int anc = nearest_ancestor_ckpt(chosen_c - 1);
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

            if (cfg_.policy == Policy::TURN_LRU) evict_hybrid_1tier(false, false);
            else if (cfg_.policy == Policy::MARCONI_SCORE) evict_hybrid_1tier(true, false);
            else if (cfg_.policy == Policy::HYBRID_ANCHOR_APL) evict_hybrid_1tier(false, true);
            else if (cfg_.policy == Policy::TWOTIER_NAIVE_LRU) evict_twotier_naive();
            else if (cfg_.policy == Policy::TWOTIER_ASYM_ANCHOR) evict_twotier_asym_payback();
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

    // Lazy O(log N) min-heaps
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> hbm_ckpt_heap_;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> hbm_kv_leaf_heap_;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> hbm_t2kv_leaf_heap_; // ONLY ckpt_sub_hbm == 0 leaves!
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> t2_ckpt_heap_;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> t2_kv_heap_;
    uint64_t heap_ver_ = 0;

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

    inline int nearest_ancestor_ckpt(int idx) const {
        for (int i = idx - 1; i >= 0; --i) {
            int32_t nid = path_nids_[i];
            if (nid >= 0 && (nodes_[nid].ckpt_hbm() || nodes_[nid].ckpt_t2())) return i + 1;
        }
        return 0;
    }

    // Bound lazy heap memory to O(M_hbm + M_t2) — prevents stale-entry bloat across 656M+ blocks!
    void compact_heaps_if_bloated() {
        const size_t LIM = 262144;
        if (hbm_kv_leaf_heap_.size() > LIM) {
            std::vector<HeapItem> live;
            live.reserve(65536);
            while (!hbm_kv_leaf_heap_.empty()) {
                auto it = hbm_kv_leaf_heap_.top(); hbm_kv_leaf_heap_.pop();
                if (it.nid > 0 && nodes_[it.nid].gen == it.gen && nodes_[it.nid].kv_hbm() &&
                    nodes_[it.nid].kv_children_hbm == 0 && it.stamp == nodes_[it.nid].last_touch)
                    live.push_back(it);
            }
            for (auto& x : live) hbm_kv_leaf_heap_.push(x);
        }
        if (hbm_t2kv_leaf_heap_.size() > LIM) {
            std::vector<HeapItem> live;
            live.reserve(65536);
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
            std::vector<HeapItem> live;
            live.reserve(16384);
            while (!hbm_ckpt_heap_.empty()) {
                auto it = hbm_ckpt_heap_.top(); hbm_ckpt_heap_.pop();
                if (it.nid > 0 && nodes_[it.nid].gen == it.gen && nodes_[it.nid].ckpt_hbm() &&
                    it.stamp == nodes_[it.nid].ckpt_heap_ver)
                    live.push_back(it);
            }
            for (auto& x : live) hbm_ckpt_heap_.push(x);
        }
        if (t2_kv_heap_.size() > LIM * 2) {
            std::vector<HeapItem> live;
            live.reserve(131072);
            while (!t2_kv_heap_.empty()) {
                auto it = t2_kv_heap_.top(); t2_kv_heap_.pop();
                if (it.nid > 0 && nodes_[it.nid].gen == it.gen && nodes_[it.nid].kv_t2())
                    live.push_back(it);
            }
            for (auto& x : live) t2_kv_heap_.push(x);
        }
        if (t2_ckpt_heap_.size() > LIM) {
            std::vector<HeapItem> live;
            live.reserve(16384);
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
        if (nodes_[nid].ckpt_hbm() && (cfg_.policy == Policy::TURN_LRU || cfg_.policy == Policy::ALIGN_VLLM ||
                                       cfg_.policy == Policy::SPARSE_PC_STATIC || cfg_.policy == Policy::TWOTIER_NAIVE_LRU)) {
            nodes_[nid].ckpt_heap_ver = ++heap_ver_;
            hbm_ckpt_heap_.push({double(tick_), nid, nodes_[nid].gen, nodes_[nid].ckpt_heap_ver});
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
        } else if (cfg_.policy == Policy::MARCONI_SCORE) {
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

    // Reclaim orphaned HBM KV chain upward starting at `start_nid` in O(chain_len)
    void reclaim_orphan_chain_hbm(int32_t start_nid, bool keep_if_t2_ckpt) {
        int32_t cur = start_nid;
        while (cur > 0) {
            PoolNode& n = nodes_[cur];
            if (!n.kv_hbm() || n.kv_children_hbm > 0 || n.pinned_tick == tick_) break;
            int sub = keep_if_t2_ckpt ? n.ckpt_sub_any : n.ckpt_sub_hbm;
            if (sub > 0) break;
            int32_t p = n.parent;
            set_kv_hbm(cur, false);
            cur = p;
        }
    }

    int32_t pop_hbm_ckpt(bool landlord) {
        std::vector<HeapItem> deferred;
        int32_t victim = -1;
        while (!hbm_ckpt_heap_.empty()) {
            HeapItem it = hbm_ckpt_heap_.top();
            hbm_ckpt_heap_.pop();
            if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].ckpt_hbm()) continue;
            if (it.stamp != nodes_[it.nid].ckpt_heap_ver) continue;
            if (nodes_[it.nid].pinned_tick == tick_) {
                deferred.push_back(it);
                continue;
            }
            if (landlord) {
                if (it.key > l_clock_) l_clock_ = it.key;
            }
            victim = it.nid;
            break;
        }
        for (auto& d : deferred) hbm_ckpt_heap_.push(d);
        return victim;
    }

    int32_t pop_hbm_kv_leaf(bool skip_if_ckpt_sub_hbm) {
        std::vector<HeapItem> deferred;
        int32_t victim = -1;
        while (!hbm_kv_leaf_heap_.empty()) {
            HeapItem it = hbm_kv_leaf_heap_.top();
            hbm_kv_leaf_heap_.pop();
            if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].kv_hbm() || nodes_[it.nid].kv_children_hbm > 0) continue;
            if (it.stamp != nodes_[it.nid].last_touch) continue;
            if (nodes_[it.nid].pinned_tick == tick_ || (skip_if_ckpt_sub_hbm && nodes_[it.nid].ckpt_sub_hbm > 0)) {
                deferred.push_back(it);
                continue;
            }
            victim = it.nid;
            break;
        }
        for (auto& d : deferred) hbm_kv_leaf_heap_.push(d);
        return victim;
    }

    void evict_dense_oracle() {
        while (hbm_used_ > cfg_.M_hbm) {
            int32_t v = pop_hbm_kv_leaf(false);
            if (v < 0) break;
            set_kv_hbm(v, false);
        }
    }

    void evict_hybrid_1tier(bool marconi, bool landlord) {
        (void)marconi;
        while (hbm_used_ > cfg_.M_hbm) {
            int32_t v = pop_hbm_ckpt(landlord);
            if (v < 0) break;
            uint32_t g = nodes_[v].gen;
            int32_t p = nodes_[v].parent;
            set_ckpt_hbm(v, false);
            if (nodes_[v].gen == g && nodes_[v].kv_hbm()) reclaim_orphan_chain_hbm(v, false);
            else if (p > 0) reclaim_orphan_chain_hbm(p, false);
        }
    }

    void evict_t2_if_needed() {
        while (t2_used_ > cfg_.M_t2) {
            // First sweep any already-orphaned T2 KV blocks (ckpt_sub_any == 0)
            bool evicted = false;
            while (!t2_kv_heap_.empty()) {
                HeapItem it = t2_kv_heap_.top();
                if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].kv_t2()) {
                    t2_kv_heap_.pop(); continue;
                }
                if (nodes_[it.nid].ckpt_sub_any == 0 && nodes_[it.nid].pinned_tick != tick_) {
                    t2_kv_heap_.pop();
                    set_kv_t2(it.nid, false, false);
                    evicted = true;
                    break;
                }
                break; // top is still backed by a live checkpoint -> evict oldest T2 checkpoint below
            }
            if (evicted) continue;

            // Prefix-closed T2 eviction: evict oldest T2 checkpoint & reclaim ALL orphaned T2 KV ancestors!
            while (!t2_ckpt_heap_.empty()) {
                HeapItem it = t2_ckpt_heap_.top(); t2_ckpt_heap_.pop();
                if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].ckpt_t2()) continue;
                if (it.stamp != nodes_[it.nid].last_touch) continue;
                if (nodes_[it.nid].pinned_tick == tick_) continue;
                int32_t cur = it.nid;
                uint32_t g = nodes_[cur].gen;
                int32_t p0 = nodes_[cur].parent;
                set_ckpt_t2(cur, false, false);
                cur = (nodes_[cur].gen == g) ? cur : p0;
                // Walk all the way up until a node with another live checkpoint (ckpt_sub_any > 0)!
                // Do NOT break on !kv_t2() because intermediate nodes may still be in HBM only!
                while (cur > 0) {
                    if (nodes_[cur].ckpt_sub_any > 0 || nodes_[cur].pinned_tick == tick_) break;
                    int32_t p = nodes_[cur].parent;
                    if (nodes_[cur].kv_t2()) set_kv_t2(cur, false, false);
                    cur = p;
                }
                evicted = true;
                break;
            }
            if (evicted) continue;
            // Final fallback: scan t2_kv_heap_ for any orphaned T2 KV
            while (!t2_kv_heap_.empty()) {
                HeapItem it = t2_kv_heap_.top(); t2_kv_heap_.pop();
                if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].kv_t2()) continue;
                if (nodes_[it.nid].pinned_tick == tick_ || nodes_[it.nid].ckpt_sub_any > 0) continue;
                set_kv_t2(it.nid, false, false);
                evicted = true;
                break;
            }
            if (!evicted) break;
        }
    }

    void evict_twotier_naive() {
        while (hbm_used_ > cfg_.M_hbm) {
            int32_t v = pop_hbm_ckpt(false);
            if (v < 0) break;
            if (!nodes_[v].ckpt_t2()) set_ckpt_t2(v, true, true);
            set_ckpt_hbm(v, false);
            int32_t cur = v;
            while (cur > 0 && nodes_[cur].kv_hbm() && nodes_[cur].ckpt_sub_hbm == 0 && nodes_[cur].pinned_tick != tick_) {
                int32_t p = nodes_[cur].parent;
                if (!nodes_[cur].kv_t2()) set_kv_t2(cur, true, true);
                set_kv_hbm(cur, false);
                cur = p;
            }
            evict_t2_if_needed();
        }
    }

    int32_t pop_hbm_t2kv_leaf() {
        std::vector<HeapItem> deferred;
        int32_t victim = -1;
        while (!hbm_t2kv_leaf_heap_.empty()) {
            HeapItem it = hbm_t2kv_leaf_heap_.top();
            hbm_t2kv_leaf_heap_.pop();
            if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].kv_hbm() ||
                nodes_[it.nid].kv_children_hbm > 0 || nodes_[it.nid].ckpt_sub_hbm > 0 ||
                it.stamp != nodes_[it.nid].last_touch) continue;
            if (nodes_[it.nid].pinned_tick == tick_) { deferred.push_back(it); continue; }
            victim = it.nid;
            break;
        }
        for (auto& d : deferred) hbm_t2kv_leaf_heap_.push(d);
        return victim;
    }

    int32_t peek_hbm_kv_leaf_t2only() {
        while (!hbm_t2kv_leaf_heap_.empty()) {
            HeapItem it = hbm_t2kv_leaf_heap_.top();
            if (it.nid <= 0 || nodes_[it.nid].gen != it.gen || !nodes_[it.nid].kv_hbm() ||
                nodes_[it.nid].kv_children_hbm > 0 || nodes_[it.nid].ckpt_sub_hbm > 0 ||
                it.stamp != nodes_[it.nid].last_touch) {
                hbm_t2kv_leaf_heap_.pop();
                continue;
            }
            if (nodes_[it.nid].pinned_tick == tick_) return -1;
            return it.nid;
        }
        return -1;
    }

    void evict_twotier_asym_payback() {
        while (hbm_used_ > cfg_.M_hbm) {
            int32_t old_kv = peek_hbm_kv_leaf_t2only();
            int32_t vc = pop_hbm_ckpt(true);
            // If we have a T2-only KV leaf (whose checkpoint was ALREADY offloaded earlier) that is
            // strictly older than the coldest HBM checkpoint, drain that stale KV tail first!
            if (old_kv >= 0 && (vc < 0 || nodes_[old_kv].last_touch < nodes_[vc].last_touch)) {
                if (vc >= 0) push_hbm_ckpt(vc);
                int32_t vkv = pop_hbm_t2kv_leaf();
                if (vkv < 0) break;
                bool need_t2 = (!nodes_[vkv].kv_t2()) && (nodes_[vkv].ckpt_sub_any > 0);
                if (need_t2) set_kv_t2(vkv, true, true);
                set_kv_hbm(vkv, false);
                if (need_t2) evict_t2_if_needed();
                continue;
            }
            if (vc >= 0) {
                uint32_t g = nodes_[vc].gen;
                bool already_t2 = nodes_[vc].ckpt_t2();
                int d = nodes_[vc].depth;
                bool proven = (nodes_[vc].seen_count >= 2 || nodes_[vc].ckpt_hits >= 1);
                double c_val = cfg_.cm.range_cost(0, d);
                double p_min = (c_val > cfg_.tau_ssm_r) ? (cfg_.tau_ssm_w / (c_val - cfg_.tau_ssm_r)) : 1e9;
                bool admit_t2 = (proven && c_val > cfg_.tau_ssm_r + cfg_.tau_ssm_w) || (p_min <= cfg_.p_cold_prior);

                if (!already_t2 && admit_t2) {
                    set_ckpt_t2(vc, true, true);
                    set_ckpt_hbm(vc, false);
                    evict_t2_if_needed();
                } else {
                    int32_t p = nodes_[vc].parent;
                    set_ckpt_hbm(vc, false);
                    if (!already_t2) {
                        if (nodes_[vc].gen == g && nodes_[vc].kv_hbm()) reclaim_orphan_chain_hbm(vc, true);
                        else if (p > 0) reclaim_orphan_chain_hbm(p, true);
                    }
                }
                continue;
            }
            int32_t vkv = pop_hbm_t2kv_leaf();
            if (vkv < 0) vkv = pop_hbm_kv_leaf(true);
            if (vkv < 0) break;
            bool need_t2 = (!nodes_[vkv].kv_t2()) && (nodes_[vkv].ckpt_sub_any > 0);
            if (need_t2) set_kv_t2(vkv, true, true);
            set_kv_hbm(vkv, false);
            if (need_t2) evict_t2_if_needed();
        }
    }
};

struct Req { std::vector<uint64_t> blocks; };

std::vector<Req> load_mooncake(const std::string& path) {
    std::ifstream in(path);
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

std::vector<SimConfig> make_suite_configs(double M_hbm, double M_t2, double gamma, int sp_stride) {
    return {
        {"0. Pure-KV Ceiling (gamma=0)", Policy::DENSE_KV_ORACLE, M_hbm, 0, 0, 0},
        {"1. vLLM-Align (S=gamma)", Policy::ALIGN_VLLM, M_hbm, 0, gamma, std::max(1, int(std::round(gamma)))},
        {"2. Sparse-PC Static", Policy::SPARSE_PC_STATIC, M_hbm, 0, gamma, sp_stride},
        {"3. Turn-LRU (1-Tier)", Policy::TURN_LRU, M_hbm, 0, gamma, 0},
        {"4. Marconi-Score (1-Tier)", Policy::MARCONI_SCORE, M_hbm, 0, gamma, 0},
        {"5. Ours: HybridAnchor-APL (1T)", Policy::HYBRID_ANCHOR_APL, M_hbm, 0, gamma, 0},
        {"6. 2-Tier Naive (CK-LRU)", Policy::TWOTIER_NAIVE_LRU, M_hbm, M_t2, gamma, 0},
        {"7. Ours: AsymAnchor-2T", Policy::TWOTIER_ASYM_ANCHOR, M_hbm, M_t2, gamma, 0},
    };
}

void print_table(const std::string& trace, double M_hbm, double M_t2, double gamma,
                 const std::vector<SimConfig>& cfgs, const std::vector<Metrics>& res,
                 std::ofstream& csv) {
    std::cout << "\n==================================================================================================\n";
    std::cout << "TRACE: " << trace << " | reqs=" << res[0].reqs << " | blks=" << uint64_t(res[0].total_blocks)
              << " | HBM=" << M_hbm << " | T2=" << M_t2 << " | gamma=" << gamma << "\n";
    std::cout << "==================================================================================================\n";
    std::cout << std::left << std::setw(31) << "Policy"
              << std::right << std::setw(8) << "BHR(%)"
              << std::setw(8) << "CSR(%)"
              << std::setw(10) << "NetLSR(%)"
              << std::setw(10) << "TurnP99"
              << std::setw(10) << "CkptWr"
              << std::setw(11) << "KvWr"
              << std::setw(10) << "CkptMade" << "\n";
    std::cout << std::string(98, '-') << "\n";
    for (size_t i = 0; i < cfgs.size(); ++i) {
        const auto& m = res[i];
        std::cout << std::left << std::setw(31) << cfgs[i].name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(8) << m.bhr() << std::setw(8) << m.csr() << std::setw(10) << m.net_lsr()
                  << std::setw(10) << m.p99_lat()
                  << std::setw(10) << m.t2_ckpt_writes << std::setw(11) << m.t2_kv_writes
                  << std::setw(10) << m.ckpts_created << "\n";
        csv << "\"" << trace << "\"," << M_hbm << "," << M_t2 << "," << gamma << ",\"" << cfgs[i].name << "\","
            << m.reqs << "," << uint64_t(m.total_blocks) << ","
            << std::fixed << std::setprecision(4) << m.bhr() << "," << m.csr() << "," << m.net_lsr() << ","
            << m.p99_lat() << "," << m.t2_ckpt_writes << "," << m.t2_kv_writes << "," << m.ckpts_created << "\n";
    }
    csv.flush();
}

void run_mooncake_suite(const std::string& label, const std::vector<Req>& reqs,
                        double M_hbm, double M_t2, double gamma, int sp_stride, std::ofstream& csv) {
    auto cfgs = make_suite_configs(M_hbm, M_t2, gamma, sp_stride);
    std::vector<Metrics> res(cfgs.size());
    #pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < cfgs.size(); ++i) {
        StreamingHybridSim sim(cfgs[i]);
        for (const auto& r : reqs) sim.process_request(r.blocks.data(), int(r.blocks.size()), false);
        res[i] = sim.metrics();
    }
    print_table(label, M_hbm, M_t2, gamma, cfgs, res, csv);
}

void run_lcp_full_streaming(const std::string& label, const std::string& path,
                            double M_hbm, double M_t2, double gamma, int sp_stride,
                            std::ofstream& csv) {
    auto t0 = std::chrono::steady_clock::now();
    auto cfgs = make_suite_configs(M_hbm, M_t2, gamma, sp_stride);
    std::vector<std::unique_ptr<StreamingHybridSim>> sims;
    for (const auto& c : cfgs) sims.push_back(std::make_unique<StreamingHybridSim>(c));

    // Stream trace once in chunks of 4096 requests, step all 8 simulators in parallel via OpenMP!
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
    for (size_t i = 0; i < sims.size(); ++i) res[i] = sims[i]->metrics();
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "\n[Finished FULL " << label << " in " << std::fixed << std::setprecision(1) << dt << "s]\n";
    print_table(label, M_hbm, M_t2, gamma, cfgs, res, csv);
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "mooncake";
    std::string ddir = "/home/odeen/01-projects/prefix-cache-theory/data/";
    std::string out_csv = "/home/odeen/01-projects/hybrid-prefix-cache/results/full_" + mode + ".csv";
    std::ofstream csv(out_csv);
    csv << "trace,M_hbm,M_t2,gamma,policy,reqs,blocks,bhr,csr,net_lsr,turn_p99,ckpt_wr,kv_wr,ckpts_made\n";

    if (mode == "mooncake") {
        auto mc_conv = load_mooncake(ddir + "conversation_trace.jsonl");
        auto mc_tool = load_mooncake(ddir + "toolagent_trace.jsonl");
        run_mooncake_suite("Mooncake-Conv (FP16 g=6)", mc_conv, 2000, 8000, 6.0, 9, csv);
        run_mooncake_suite("Mooncake-Conv (Q8 g=12)", mc_conv, 2000, 8000, 12.0, 18, csv);
        run_mooncake_suite("Mooncake-Tool (FP16 g=6)", mc_tool, 2000, 8000, 6.0, 4, csv);
        run_mooncake_suite("Mooncake-Tool (Q8 g=12)", mc_tool, 2000, 8000, 12.0, 6, csv);
    } else if (mode == "freeinference") {
        run_lcp_full_streaming("freeinference-FULL (656M, FP16 g=200)", ddir + "freeinference.lcp.zst", 32768, 131072, 200.0, 300, csv);
    } else if (mode == "chutes") {
        run_lcp_full_streaming("chutes-FULL (604M, FP16 g=200)", ddir + "chutes.lcp.zst", 32768, 131072, 200.0, 300, csv);
    }
    return 0;
}
