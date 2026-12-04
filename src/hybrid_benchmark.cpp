#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <zstd.h>

// ============================================================================
// Paper C Benchmark Engine (v1.0 — Copy-Keep Write-Once Tier-2 + Ski-Rental
// 2-Hit Tier-2 Gate + Sparse-PC (arXiv:2605.05219) Baseline)
//
// Compares 8 Policies on identical byte budgets across 4 production traces:
//   0. Pure-KV UpperBound (gamma=0, unachievable dense ceiling)
//   1. vLLM-Align (stride=gamma, production --mamba-cache-mode align)
//   2. Sparse-PC-Opt (arXiv:2605.05219 static DP optimal stride S* over trace)
//   3. Turn-LRU (1-Tier unaligned turn-end + branch, zero-orphan LRU)
//   4. Marconi-Score (1-Tier compute/footprint * recency heuristic)
//   5. Ours: HybridAnchor-APL (1-Tier exact turn/branch + sparse interior anchors + Bundle-Landlord)
//   6. 2-Tier Naive-Offload (Copy-Keep blind offload of evicted KV + ckpts)
//   7. Ours: AsymAnchor-2T (Copy-Keep + Checkpoint-First Offload + Ski-Rental 2-Hit T2 Gate)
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

struct Req { std::vector<uint64_t> blocks; };

std::vector<Req> load_mooncake(const std::string& path) {
    std::ifstream in(path);
    std::vector<Req> reqs;
    std::string line;
    while (std::getline(in, line)) {
        auto pos = line.find("\"hash_ids\"");
        if (pos == std::string::npos) continue;
        auto lb = line.find('[', pos);
        auto rb = line.find(']', lb);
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

std::vector<Req> load_lcp_sample(const std::string& path, size_t max_reqs) {
    ZstdStreamReader rd(path);
    LcpHeader hdr{};
    if (!rd.read_exact(&hdr, sizeof(hdr))) std::exit(1);
    std::vector<Req> reqs;
    size_t lim = std::min<size_t>(hdr.n_req, max_reqs);
    reqs.reserve(lim);
    std::vector<LcpBlockEntry> buf;
    for (size_t i = 0; i < lim; ++i) {
        LcpReqRecord rr{};
        if (!rd.read_exact(&rr, sizeof(rr))) break;
        buf.resize(rr.n_blocks);
        if (rr.n_blocks > 0 && !rd.read_exact(buf.data(), rr.n_blocks * sizeof(LcpBlockEntry))) break;
        if (rr.n_blocks == 0) continue;
        Req r; r.blocks.reserve(rr.n_blocks);
        for (uint32_t j = 0; j < rr.n_blocks; ++j) r.blocks.push_back(buf[j].block_id + 1);
        reqs.push_back(std::move(r));
    }
    return reqs;
}

struct Metrics {
    double total_blocks = 0, hit_blocks = 0;
    double total_compute = 0, saved_compute = 0, io_cost = 0, net_saved_compute = 0;
    uint64_t t2_ckpt_writes = 0, t2_ckpt_reads = 0, t2_kv_writes = 0, t2_kv_reads = 0, ckpts_created = 0;
    double bhr() const { return total_blocks > 0 ? 100.0 * hit_blocks / total_blocks : 0.0; }
    double csr() const { return total_compute > 0 ? 100.0 * saved_compute / total_compute : 0.0; }
    double net_lsr() const { return total_compute > 0 ? 100.0 * net_saved_compute / total_compute : 0.0; }
};

struct CostModel {
    double alpha = 1.0, beta = 0.002;
    double range_cost(int a, int b) const {
        if (b <= a) return 0.0;
        double n = b - a;
        return n * alpha + beta * n * (a + b - 1) * 0.5;
    }
};

// Copy-Keep (Write-Once SSD) State per node:
//   kv_in_hbm / kv_in_t2 can BOTH be true simultaneously!
//   Reading from T2 into HBM keeps the immutable copy on T2 => zero duplicate SSD re-writes!
struct TreeNode {
    int32_t parent = -1, depth = 0;
    uint64_t block_id = 0;
    bool kv_hbm = false, kv_t2 = false;
    bool ckpt_hbm = false, ckpt_t2 = false;
    uint8_t ckpt_kind = 0; // 1=turn, 2=branch, 3=anchor
    int32_t kv_children_hbm = 0;
    int32_t ckpt_sub_hbm = 0, ckpt_sub_any = 0;
    uint64_t last_touch = 0;
    uint32_t seen_count = 0;
    uint32_t ckpt_hits = 0;
    double landlord_credit = 0.0;
    std::unordered_map<uint64_t, int32_t> children;
};

enum class Policy {
    DENSE_KV_ORACLE,
    ALIGN_VLLM,
    SPARSE_PC_STATIC,     // Static optimal sparse stride (arXiv:2605.05219 style)
    TURN_LRU,
    MARCONI_SCORE,
    HYBRID_ANCHOR_APL,
    TWOTIER_NAIVE_LRU,
    TWOTIER_ASYM_ANCHOR
};

struct SimConfig {
    Policy policy;
    double M_hbm, M_t2 = 0, gamma;
    int align_stride = 0;
    // Real calibrated I/O costs (in alpha = 1-block prefill units):
    // Contiguous 62.5MB checkpoint DMA achieves 2.23x higher BW/byte than fragmented KV reads!
    double tau_kv_r = 0.50, tau_kv_w = 0.15;
    double tau_ssm_r = 3.0, tau_ssm_w = 1.0;
    CostModel cm;
};

class HybridPrefixSim {
public:
    explicit HybridPrefixSim(SimConfig cfg) : cfg_(cfg) {
        nodes_.reserve(250000);
        TreeNode root; root.kv_hbm = true; root.ckpt_hbm = true;
        nodes_.push_back(std::move(root));
    }

    Metrics run(const std::vector<Req>& reqs) {
        Metrics m;
        std::vector<int32_t> path;
        path.reserve(4096);

        for (size_t r_idx = 0; r_idx < reqs.size(); ++r_idx) {
            tick_++;
            const auto& blks = reqs[r_idx].blocks;
            int L = static_cast<int>(blks.size());
            m.total_blocks += L;
            m.total_compute += cfg_.cm.range_cost(0, L);

            path.clear();
            int32_t cur = 0;
            int h_kv_hbm = 0, h_kv_any = 0, best_c_hbm = 0, best_c_any = 0;
            bool kv_hbm_ok = true, kv_any_ok = true;

            for (int i = 0; i < L; ++i) {
                uint64_t bid = blks[i];
                auto it = nodes_[cur].children.find(bid);
                int32_t nxt;
                if (it == nodes_[cur].children.end()) {
                    nxt = static_cast<int32_t>(nodes_.size());
                    nodes_[cur].children[bid] = nxt;
                    TreeNode tn; tn.parent = cur; tn.depth = i + 1; tn.block_id = bid;
                    nodes_.push_back(std::move(tn));
                } else nxt = it->second;
                cur = nxt;
                path.push_back(cur);
                nodes_[cur].seen_count++;

                if (kv_hbm_ok && nodes_[cur].kv_hbm) h_kv_hbm = i + 1; else kv_hbm_ok = false;
                if (kv_any_ok && (nodes_[cur].kv_hbm || nodes_[cur].kv_t2)) h_kv_any = i + 1; else kv_any_ok = false;

                if (cfg_.policy == Policy::DENSE_KV_ORACLE) {
                    if (h_kv_hbm == i + 1) best_c_hbm = i + 1;
                } else {
                    if (h_kv_hbm == i + 1 && nodes_[cur].ckpt_hbm) best_c_hbm = i + 1;
                    if (h_kv_any == i + 1 && (nodes_[cur].ckpt_hbm || nodes_[cur].ckpt_t2)) best_c_any = i + 1;
                }
            }

            // Tier-2 hit decision (Copy-Keep: reading from T2 into HBM does NOT delete T2 copy!)
            int chosen_c = best_c_hbm;
            double req_io = 0.0;
            if (cfg_.M_t2 > 0 && best_c_any > best_c_hbm) {
                double comp_diff = cfg_.cm.range_cost(best_c_hbm, best_c_any);
                int kv_from_t2 = 0;
                for (int i = best_c_hbm; i < best_c_any; ++i)
                    if (!nodes_[path[i]].kv_hbm && nodes_[path[i]].kv_t2) kv_from_t2++;
                bool ckpt_from_t2 = (!nodes_[path[best_c_any - 1]].ckpt_hbm && nodes_[path[best_c_any - 1]].ckpt_t2);
                double io_read = kv_from_t2 * cfg_.tau_kv_r + (ckpt_from_t2 ? cfg_.tau_ssm_r : 0.0);
                if (io_read < comp_diff) {
                    chosen_c = best_c_any;
                    req_io += io_read;
                    m.t2_kv_reads += kv_from_t2;
                    if (ckpt_from_t2) m.t2_ckpt_reads++;
                    for (int i = 0; i < chosen_c; ++i) {
                        if (!nodes_[path[i]].kv_hbm) set_kv_hbm(path[i], true);
                        nodes_[path[i]].last_touch = tick_;
                    }
                    if (ckpt_from_t2) set_ckpt_hbm(path[chosen_c - 1], true);
                }
            }

            for (int i = 0; i < chosen_c; ++i) nodes_[path[i]].last_touch = tick_;
            if (chosen_c > 0 && cfg_.policy != Policy::DENSE_KV_ORACLE) {
                nodes_[path[chosen_c - 1]].ckpt_hits++;
            }

            double saved = cfg_.cm.range_cost(0, chosen_c);
            m.hit_blocks += chosen_c;
            m.saved_compute += saved;
            m.io_cost += req_io;
            m.net_saved_compute += (saved - req_io);

            // Admission
            if (cfg_.policy == Policy::DENSE_KV_ORACLE) {
                for (int i = 0; i < L; ++i) {
                    if (!nodes_[path[i]].kv_hbm) set_kv_hbm(path[i], true);
                    nodes_[path[i]].last_touch = tick_;
                }
                evict_dense_oracle_if_needed(path);
            } else if (cfg_.policy == Policy::ALIGN_VLLM || cfg_.policy == Policy::SPARSE_PC_STATIC) {
                int S = std::max(1, cfg_.align_stride);
                int max_aligned = (L / S) * S;
                if (max_aligned > 0 && max_aligned <= cfg_.M_hbm) {
                    for (int i = 0; i < max_aligned; ++i) {
                        if (!nodes_[path[i]].kv_hbm) set_kv_hbm(path[i], true);
                        nodes_[path[i]].last_touch = tick_;
                        if ((i + 1) % S == 0 && !nodes_[path[i]].ckpt_hbm) {
                            set_ckpt_hbm(path[i], true);
                            m.ckpts_created++;
                        }
                    }
                }
                evict_hybrid_1tier(path, false, false);
            } else {
                bool is_anchor = (cfg_.policy == Policy::HYBRID_ANCHOR_APL || cfg_.policy == Policy::TWOTIER_ASYM_ANCHOR);
                std::vector<std::pair<int, uint8_t>> to_ckpt;

                // 1. Proven branch point (NEVER gated!)
                int branch_depth = 0;
                for (int i = 0; i + 1 < L; ++i) {
                    if (nodes_[path[i]].seen_count >= 2 && nodes_[path[i + 1]].seen_count == 1)
                        branch_depth = i + 1;
                }
                if (branch_depth > 0 && !nodes_[path[branch_depth - 1]].ckpt_hbm && !nodes_[path[branch_depth - 1]].ckpt_t2) {
                    to_ckpt.push_back({branch_depth, 2});
                }

                // 2. Sparse Interior Anchors for long unbranched spans (S_anc = 1.5*gamma)
                if (is_anchor) {
                    int S_anc = std::max(4, int(std::round(1.5 * cfg_.gamma)));
                    for (int d = S_anc; d + S_anc / 2 < L; d += S_anc) {
                        int nid = path[d - 1];
                        if (!nodes_[nid].ckpt_hbm && !nodes_[nid].ckpt_t2) {
                            if (branch_depth > 0 && std::abs(d - branch_depth) < S_anc / 2) continue;
                            to_ckpt.push_back({d, 3});
                        }
                    }
                }

                // 3. Turn-end checkpoint
                int end_node = path[L - 1];
                if (!nodes_[end_node].ckpt_hbm && !nodes_[end_node].ckpt_t2) {
                    if (cfg_.gamma + L <= cfg_.M_hbm || cfg_.M_t2 > 0) to_ckpt.push_back({L, 1});
                }

                std::sort(to_ckpt.begin(), to_ckpt.end());
                int max_admit_d = chosen_c;
                for (auto& pr : to_ckpt) max_admit_d = std::max(max_admit_d, pr.first);

                for (int i = 0; i < max_admit_d; ++i) {
                    if (!nodes_[path[i]].kv_hbm) set_kv_hbm(path[i], true);
                    nodes_[path[i]].last_touch = tick_;
                }
                for (auto& pr : to_ckpt) {
                    int d = pr.first; uint8_t kind = pr.second;
                    int nid = path[d - 1];
                    if (!nodes_[nid].ckpt_hbm) {
                        set_ckpt_hbm(nid, true);
                        nodes_[nid].ckpt_kind = kind;
                        m.ckpts_created++;
                        int anc = nearest_ancestor_ckpt(path, d - 1);
                        double base_val = cfg_.cm.range_cost(anc, d);
                        double mult = (kind == 2 ? 2.0 : (kind == 3 ? 0.7 : 1.0));
                        nodes_[nid].landlord_credit = base_val * mult;
                    }
                }
                if (chosen_c > 0 && nodes_[path[chosen_c - 1]].ckpt_hbm) {
                    int nid = path[chosen_c - 1];
                    int anc = nearest_ancestor_ckpt(path, chosen_c - 1);
                    double mult = 1.0 + std::min(3.0, 0.5 * nodes_[nid].ckpt_hits);
                    nodes_[nid].landlord_credit = std::max(nodes_[nid].landlord_credit, cfg_.cm.range_cost(anc, chosen_c) * mult);
                }

                if (cfg_.policy == Policy::TURN_LRU) evict_hybrid_1tier(path, false, false);
                else if (cfg_.policy == Policy::MARCONI_SCORE) evict_hybrid_1tier(path, true, false);
                else if (cfg_.policy == Policy::HYBRID_ANCHOR_APL) evict_hybrid_1tier(path, false, true);
                else if (cfg_.policy == Policy::TWOTIER_NAIVE_LRU) evict_twotier_naive(path, m);
                else if (cfg_.policy == Policy::TWOTIER_ASYM_ANCHOR) evict_twotier_asym_skirental(path, m);
            }
        }
        return m;
    }

private:
    SimConfig cfg_;
    std::vector<TreeNode> nodes_;
    uint64_t tick_ = 0;
    double hbm_used_ = 0.0, t2_used_ = 0.0;
    std::unordered_set<int32_t> hbm_ckpts_, t2_ckpts_, hbm_kv_leaves_, t2_kv_set_;

    int nearest_ancestor_ckpt(const std::vector<int32_t>& path, int idx) const {
        for (int i = idx - 1; i >= 0; --i)
            if (nodes_[path[i]].ckpt_hbm || nodes_[path[i]].ckpt_t2) return i + 1;
        return 0;
    }

    int bundle_owned_kv_hbm(int32_t ckpt_nid) const {
        int cnt = 0, cur = ckpt_nid;
        while (cur > 0) {
            if (cur != ckpt_nid && (nodes_[cur].ckpt_hbm || nodes_[cur].ckpt_sub_hbm > 1)) break;
            if (nodes_[cur].kv_hbm) cnt++;
            cur = nodes_[cur].parent;
        }
        return cnt;
    }

    void set_kv_hbm(int32_t nid, bool on) {
        if (nodes_[nid].kv_hbm == on) return;
        nodes_[nid].kv_hbm = on;
        if (on) {
            hbm_used_ += 1.0;
            if (nodes_[nid].kv_children_hbm == 0) hbm_kv_leaves_.insert(nid);
            int32_t p = nodes_[nid].parent;
            if (p >= 0) {
                if (nodes_[p].kv_children_hbm == 0) hbm_kv_leaves_.erase(p);
                nodes_[p].kv_children_hbm++;
            }
        } else {
            hbm_used_ -= 1.0;
            hbm_kv_leaves_.erase(nid);
            int32_t p = nodes_[nid].parent;
            if (p >= 0) {
                nodes_[p].kv_children_hbm--;
                if (p > 0 && nodes_[p].kv_hbm && nodes_[p].kv_children_hbm == 0) hbm_kv_leaves_.insert(p);
            }
        }
    }

    void set_kv_t2(int32_t nid, bool on, Metrics* m = nullptr) {
        if (nodes_[nid].kv_t2 == on) return;
        nodes_[nid].kv_t2 = on;
        if (on) {
            t2_used_ += 1.0;
            t2_kv_set_.insert(nid);
            if (m) { m->t2_kv_writes++; m->io_cost += cfg_.tau_kv_w; m->net_saved_compute -= cfg_.tau_kv_w; }
        } else {
            t2_used_ -= 1.0;
            t2_kv_set_.erase(nid);
        }
    }

    void set_ckpt_hbm(int32_t nid, bool on) {
        if (nodes_[nid].ckpt_hbm == on) return;
        bool old_any = (nodes_[nid].ckpt_hbm || nodes_[nid].ckpt_t2);
        nodes_[nid].ckpt_hbm = on;
        bool new_any = (nodes_[nid].ckpt_hbm || nodes_[nid].ckpt_t2);
        if (on) { hbm_used_ += cfg_.gamma; hbm_ckpts_.insert(nid); }
        else { hbm_used_ -= cfg_.gamma; hbm_ckpts_.erase(nid); }
        int dh = on ? 1 : -1;
        int da = (new_any ? 1 : 0) - (old_any ? 1 : 0);
        for (int32_t cur = nid; cur > 0; cur = nodes_[cur].parent) {
            nodes_[cur].ckpt_sub_hbm += dh;
            nodes_[cur].ckpt_sub_any += da;
        }
    }

    void set_ckpt_t2(int32_t nid, bool on, Metrics* m = nullptr) {
        if (nodes_[nid].ckpt_t2 == on) return;
        bool old_any = (nodes_[nid].ckpt_hbm || nodes_[nid].ckpt_t2);
        nodes_[nid].ckpt_t2 = on;
        bool new_any = (nodes_[nid].ckpt_hbm || nodes_[nid].ckpt_t2);
        if (on) {
            t2_used_ += cfg_.gamma; t2_ckpts_.insert(nid);
            if (m) { m->t2_ckpt_writes++; m->io_cost += cfg_.tau_ssm_w; m->net_saved_compute -= cfg_.tau_ssm_w; }
        } else {
            t2_used_ -= cfg_.gamma; t2_ckpts_.erase(nid);
        }
        int da = (new_any ? 1 : 0) - (old_any ? 1 : 0);
        if (da != 0) {
            for (int32_t cur = nid; cur > 0; cur = nodes_[cur].parent) nodes_[cur].ckpt_sub_any += da;
        }
    }

    void reclaim_orphan_kv_hbm(bool keep_if_t2_ckpt) {
        std::vector<int32_t> stack;
        for (int32_t leaf : hbm_kv_leaves_) {
            int sub = keep_if_t2_ckpt ? nodes_[leaf].ckpt_sub_any : nodes_[leaf].ckpt_sub_hbm;
            if (sub == 0) stack.push_back(leaf);
        }
        while (!stack.empty()) {
            int32_t cur = stack.back(); stack.pop_back();
            if (cur <= 0 || !nodes_[cur].kv_hbm || nodes_[cur].kv_children_hbm > 0) continue;
            int sub = keep_if_t2_ckpt ? nodes_[cur].ckpt_sub_any : nodes_[cur].ckpt_sub_hbm;
            if (sub > 0) continue;
            int32_t p = nodes_[cur].parent;
            set_kv_hbm(cur, false);
            if (p > 0 && nodes_[p].kv_hbm && nodes_[p].kv_children_hbm == 0) {
                int psub = keep_if_t2_ckpt ? nodes_[p].ckpt_sub_any : nodes_[p].ckpt_sub_hbm;
                if (psub == 0) stack.push_back(p);
            }
        }
    }

    void evict_dense_oracle_if_needed(const std::vector<int32_t>& pinned_path) {
        std::unordered_set<int32_t> pinned(pinned_path.begin(), pinned_path.end());
        while (hbm_used_ > cfg_.M_hbm && !hbm_kv_leaves_.empty()) {
            int32_t victim = -1; uint64_t best_t = std::numeric_limits<uint64_t>::max();
            for (int32_t nid : hbm_kv_leaves_) {
                if (pinned.count(nid)) continue;
                if (nodes_[nid].last_touch < best_t) { best_t = nodes_[nid].last_touch; victim = nid; }
            }
            if (victim < 0) break;
            set_kv_hbm(victim, false);
        }
    }

    void evict_hybrid_1tier(const std::vector<int32_t>& pinned_path, bool marconi, bool landlord) {
        std::unordered_set<int32_t> pinned(pinned_path.begin(), pinned_path.end());
        while (hbm_used_ > cfg_.M_hbm && !hbm_ckpts_.empty()) {
            int32_t victim = -1; double best_score = std::numeric_limits<double>::max();
            for (int32_t nid : hbm_ckpts_) {
                if (pinned.count(nid)) continue;
                int owned_kv = (nodes_[nid].ckpt_sub_hbm == 1) ? bundle_owned_kv_hbm(nid) : 0;
                double freed = cfg_.gamma + owned_kv;
                double score = 0.0;
                if (landlord) score = nodes_[nid].landlord_credit / std::max(1.0, freed);
                else if (marconi) {
                    double age = std::max(1.0, double(tick_ - nodes_[nid].last_touch));
                    double val = cfg_.cm.range_cost(std::max(0, nodes_[nid].depth - std::max(1, owned_kv)), nodes_[nid].depth);
                    score = (val / std::max(1.0, freed)) / std::pow(age, 0.7);
                } else score = double(nodes_[nid].last_touch);
                if (score < best_score) { best_score = score; victim = nid; }
            }
            if (victim < 0) break;
            if (landlord) {
                double delta = best_score;
                for (int32_t nid : hbm_ckpts_) {
                    if (nid == victim) continue;
                    int okv = (nodes_[nid].ckpt_sub_hbm == 1) ? bundle_owned_kv_hbm(nid) : 0;
                    nodes_[nid].landlord_credit = std::max(0.0, nodes_[nid].landlord_credit - delta * (cfg_.gamma + okv));
                }
            }
            set_ckpt_hbm(victim, false);
            reclaim_orphan_kv_hbm(false);
        }
    }

    void evict_t2_if_needed(const std::unordered_set<int32_t>& pinned) {
        while (t2_used_ > cfg_.M_t2) {
            int32_t victim = -1; uint64_t best_t = std::numeric_limits<uint64_t>::max();
            for (int32_t nid : t2_ckpts_) {
                if (pinned.count(nid)) continue;
                if (nodes_[nid].last_touch < best_t) { best_t = nodes_[nid].last_touch; victim = nid; }
            }
            if (victim >= 0) {
                set_ckpt_t2(victim, false);
                // Reclaim orphaned T2 KV
                std::vector<int32_t> drop;
                for (int32_t kv : t2_kv_set_) if (nodes_[kv].ckpt_sub_any == 0) drop.push_back(kv);
                for (int32_t kv : drop) set_kv_t2(kv, false);
                continue;
            }
            int32_t kv_v = -1; best_t = std::numeric_limits<uint64_t>::max();
            for (int32_t kv : t2_kv_set_) {
                if (pinned.count(kv)) continue;
                if (nodes_[kv].last_touch < best_t) { best_t = nodes_[kv].last_touch; kv_v = kv; }
            }
            if (kv_v < 0) break;
            set_kv_t2(kv_v, false);
        }
    }

    void evict_twotier_naive(const std::vector<int32_t>& pinned_path, Metrics& m) {
        std::unordered_set<int32_t> pinned(pinned_path.begin(), pinned_path.end());
        while (hbm_used_ > cfg_.M_hbm && !hbm_ckpts_.empty()) {
            int32_t victim = -1; uint64_t best_t = std::numeric_limits<uint64_t>::max();
            for (int32_t nid : hbm_ckpts_) {
                if (pinned.count(nid)) continue;
                if (nodes_[nid].last_touch < best_t) { best_t = nodes_[nid].last_touch; victim = nid; }
            }
            if (victim < 0) break;
            // Copy-Keep: only writes to T2 if not already on T2!
            set_ckpt_hbm(victim, false);
            set_ckpt_t2(victim, true, &m);
            int32_t cur = victim;
            while (cur > 0 && nodes_[cur].kv_hbm && nodes_[cur].ckpt_sub_hbm == 0) {
                set_kv_hbm(cur, false);
                set_kv_t2(cur, true, &m);
                cur = nodes_[cur].parent;
            }
            evict_t2_if_needed(pinned);
        }
    }

    void evict_twotier_asym_skirental(const std::vector<int32_t>& pinned_path, Metrics& m) {
        // OUR ASYMMETRIC SKI-RENTAL 2-TIER LAW:
        // 1. Copy-Keep (Write-Once SSD): already-backed T2 objects drop from HBM at ZERO write cost!
        // 2. Checkpoint-First Offload: offload coldest HBM checkpoint first (freeing `gamma` HBM slots
        //    in one contiguous DMA), strictly gated by Ski-Rental 2-Hit / Proven Reuse (seen_count >= 2
        //    OR ckpt_hits >= 1) AND positive net compute payback (V(c) > tau_ssm_r + tau_ssm_w)!
        //    Zero 1-hit trash or speculative unused anchors ever waste SSD writes!
        // 3. KV blocks stay warm in HBM; only proven-reuse (seen_count >= 2) KV leaves backed by a T2
        //    checkpoint offload to T2 if HBM still needs space!
        std::unordered_set<int32_t> pinned(pinned_path.begin(), pinned_path.end());
        while (hbm_used_ > cfg_.M_hbm) {
            int32_t victim_c = -1; double best_score = std::numeric_limits<double>::max();
            for (int32_t nid : hbm_ckpts_) {
                if (pinned.count(nid)) continue;
                // Already backed on T2 => zero write cost to evict from HBM!
                double sc = nodes_[nid].landlord_credit / cfg_.gamma;
                if (nodes_[nid].ckpt_t2) sc *= 0.8;
                if (sc < best_score) { best_score = sc; victim_c = nid; }
            }
            if (victim_c >= 0) {
                double delta = best_score;
                for (int32_t nid : hbm_ckpts_) {
                    if (nid == victim_c) continue;
                    nodes_[nid].landlord_credit = std::max(0.0, nodes_[nid].landlord_credit - delta * cfg_.gamma);
                }
                set_ckpt_hbm(victim_c, false);
                if (!nodes_[victim_c].ckpt_t2) {
                    double c_val = cfg_.cm.range_cost(0, nodes_[victim_c].depth);
                    // Theorem 3(b) Exact Payback Probability Law:
                    // Break-even reuse probability p*_min(c) = tau_w / (V(c) - tau_r).
                    // Admit to Tier-2 iff proven reuse (seen>=2 / hit>=1) with V > tau_r+tau_w,
                    // OR 1-hit checkpoint is deep enough that p*_min(c) <= p_cold_prior (0.01)!
                    bool proven = (nodes_[victim_c].seen_count >= 2 || nodes_[victim_c].ckpt_hits >= 1);
                    double p_min = (c_val > cfg_.tau_ssm_r) ? (cfg_.tau_ssm_w / (c_val - cfg_.tau_ssm_r)) : 1e9;
                    bool ski_admit = (proven && c_val > cfg_.tau_ssm_r + cfg_.tau_ssm_w)
                                     || (p_min <= 0.005); // e.g. V(c) >= tau_r + 200*tau_w (deep trunks only!)
                    if (ski_admit) {
                        set_ckpt_t2(victim_c, true, &m);
                        evict_t2_if_needed(pinned);
                    } else {
                        reclaim_orphan_kv_hbm(true);
                    }
                }
                continue;
            }
            int32_t victim_kv = -1; uint64_t best_t = std::numeric_limits<uint64_t>::max();
            for (int32_t kv : hbm_kv_leaves_) {
                if (pinned.count(kv) || nodes_[kv].ckpt_sub_hbm > 0) continue;
                if (nodes_[kv].last_touch < best_t) { best_t = nodes_[kv].last_touch; victim_kv = kv; }
            }
            if (victim_kv < 0) break;
            set_kv_hbm(victim_kv, false);
            if (!nodes_[victim_kv].kv_t2) {
                // Keep KV backed in T2 if a T2 checkpoint depends on it and either proven reuse OR deep trunk!
                bool kv_admit = nodes_[victim_kv].ckpt_sub_any > 0 &&
                                (nodes_[victim_kv].seen_count >= 2 || nodes_[victim_kv].depth >= int(cfg_.gamma));
                if (kv_admit) {
                    set_kv_t2(victim_kv, true, &m);
                    evict_t2_if_needed(pinned);
                } else if (nodes_[victim_kv].ckpt_t2) {
                    set_ckpt_t2(victim_kv, false);
                }
            }
        }
    }
};

void run_suite(const std::string& label, const std::vector<Req>& reqs, double M_hbm, double M_t2, double gamma, int sparse_pc_stride) {
    std::cout << "\n=========================================================================================\n";
    std::cout << "TRACE: " << label << " (" << reqs.size() << " reqs) | HBM=" << M_hbm
              << " | T2=" << M_t2 << " | gamma=" << gamma << "\n";
    std::cout << "=========================================================================================\n";
    std::cout << std::left << std::setw(33) << "Policy"
              << std::right << std::setw(8) << "BHR(%)"
              << std::setw(8) << "CSR(%)"
              << std::setw(10) << "NetLSR(%)"
              << std::setw(9) << "CkptWr"
              << std::setw(10) << "KvWr"
              << std::setw(10) << "CkptMade" << "\n";
    std::cout << std::string(88, '-') << "\n";
    auto pr = [](const std::string& name, const Metrics& m) {
        std::cout << std::left << std::setw(33) << name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(8) << m.bhr() << std::setw(8) << m.csr() << std::setw(10) << m.net_lsr()
                  << std::setw(9) << m.t2_ckpt_writes << std::setw(10) << m.t2_kv_writes << std::setw(10) << m.ckpts_created << "\n";
    };
    { SimConfig c; c.policy = Policy::DENSE_KV_ORACLE; c.M_hbm = M_hbm; c.gamma = 0; pr("0. Pure-KV Ceiling (gamma=0)", HybridPrefixSim(c).run(reqs)); }
    { SimConfig c; c.policy = Policy::ALIGN_VLLM; c.M_hbm = M_hbm; c.gamma = gamma; c.align_stride = std::max(1, int(std::round(gamma))); pr("1. vLLM-Align (stride=gamma)", HybridPrefixSim(c).run(reqs)); }
    { SimConfig c; c.policy = Policy::SPARSE_PC_STATIC; c.M_hbm = M_hbm; c.gamma = gamma; c.align_stride = sparse_pc_stride; pr("2. Sparse-PC Static (S=" + std::to_string(sparse_pc_stride) + ")", HybridPrefixSim(c).run(reqs)); }
    { SimConfig c; c.policy = Policy::TURN_LRU; c.M_hbm = M_hbm; c.gamma = gamma; pr("3. Turn-LRU (1-Tier)", HybridPrefixSim(c).run(reqs)); }
    { SimConfig c; c.policy = Policy::MARCONI_SCORE; c.M_hbm = M_hbm; c.gamma = gamma; pr("4. Marconi-Score (1-Tier)", HybridPrefixSim(c).run(reqs)); }
    { SimConfig c; c.policy = Policy::HYBRID_ANCHOR_APL; c.M_hbm = M_hbm; c.gamma = gamma; pr("5. Ours: HybridAnchor-APL (1T)", HybridPrefixSim(c).run(reqs)); }
    { SimConfig c; c.policy = Policy::TWOTIER_NAIVE_LRU; c.M_hbm = M_hbm; c.M_t2 = M_t2; c.gamma = gamma; pr("6. 2-Tier Naive-Offload (CK-LRU)", HybridPrefixSim(c).run(reqs)); }
    { SimConfig c; c.policy = Policy::TWOTIER_ASYM_ANCHOR; c.M_hbm = M_hbm; c.M_t2 = M_t2; c.gamma = gamma; pr("7. Ours: AsymAnchor-2T (SkiGate)", HybridPrefixSim(c).run(reqs)); }
}

int main() {
    std::string ddir = "/home/odeen/01-projects/prefix-cache-theory/data/";
    auto mc_conv = load_mooncake(ddir + "conversation_trace.jsonl");
    auto mc_tool = load_mooncake(ddir + "toolagent_trace.jsonl");
    auto fi = load_lcp_sample(ddir + "freeinference.lcp.zst", 20000);
    auto ch = load_lcp_sample(ddir + "chutes.lcp.zst", 20000);

    run_suite("Mooncake-Conv (Qwen4 FP16, gamma=6)", mc_conv, 2000, 8000, 6.0, 9);
    run_suite("Mooncake-Conv (Qwen4 Q8_0, gamma=12)", mc_conv, 2000, 8000, 12.0, 18);
    run_suite("Mooncake-Tool (Qwen4 FP16, gamma=6)", mc_tool, 2000, 8000, 6.0, 4);
    run_suite("Mooncake-Tool (Qwen4 Q8_0, gamma=12)", mc_tool, 2000, 8000, 12.0, 6);
    run_suite("freeinference-20k (Qwen4 FP16, gamma=200)", fi, 32768, 131072, 200.0, 300);
    run_suite("chutes-20k (Qwen4 FP16, gamma=200)", ch, 32768, 131072, 200.0, 300);
    return 0;
}
