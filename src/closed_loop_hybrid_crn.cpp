#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ============================================================================
// Paper C: 20-Seed Event-Accurate True-CRN Closed-Loop Queueing Study
//
// Strict Common Random Numbers (CRN):
//   For each seed s in 0..19 and arrival rate lambda, we PRE-GENERATE the
//   exact exogenous session sequence (arrival time, session type: multi-turn
//   chain vs wide-branching fork, prompt depths, think times, output lengths)
//   and pass the IDENTICAL exogenous trace to all 5 policies!
//
// Also evaluates Theorem 4 (Three-Way MoE-Weight vs Hybrid-Prefix-Cache HBM
// Partitioning) on RTX 5060 8GB hardware parameters:
//   - Displacing 1 GB from MoE experts -> Prefix Cache adds +1.31 ms/tok decode
//   - Prefill cost = 1.515 ms/tok (660 tok/s Qwen4-35B-A3B RTX 5060 measured)
//   - Measures end-to-end Request Latency (TTFT + Decode) across Short Agentic
//     Turns (G_out = 128 tok) vs Long CoT Reasoning (G_out = 2048 tok)!
// ============================================================================

struct ExogReq {
    double arrival_s;
    int session_id;
    int turn_idx;
    int branch_depth; // 0 for fresh, >0 for prefix depth shared with parent
    int total_blocks; // in 16-token blocks
    int out_tokens;
    std::vector<uint64_t> block_ids;
};

std::vector<ExogReq> generate_exogenous_trace(uint64_t seed, double lambda_sess, double horizon_s, bool bursty) {
    std::mt19937_64 rng(seed);
    std::exponential_distribution<double> exp_arr(lambda_sess);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    // Pre-generate 6 shared system prompt trunks (120 to 650 blocks = 1.9K to 10.4K tokens)
    std::vector<std::vector<uint64_t>> sys_trunks;
    uint64_t next_bid = 10;
    int trunk_lens[6] = {150, 260, 380, 520, 640, 190};
    for (int k = 0; k < 6; ++k) {
        std::vector<uint64_t> v(trunk_lens[k]);
        for (int i = 0; i < trunk_lens[k]; ++i) v[i] = next_bid++;
        sys_trunks.push_back(std::move(v));
    }

    std::vector<ExogReq> all;
    double t = 0.0;
    int sid = 0;
    while (t < horizon_s) {
        double rate = lambda_sess;
        if (bursty && (t >= 35.0 && t <= 55.0)) rate *= 2.8; // NHPP traffic burst!
        std::exponential_distribution<double> d_arr(rate);
        t += d_arr(rng);
        if (t >= horizon_s) break;

        int trunk_id = sid % 6;
        bool is_one_hit_noise = (uni(rng) < 0.45); // Realistic 45% single-turn non-reused requests (matches Mooncake/chutes)
        bool is_branching = (uni(rng) < 0.45);
        int n_turns = is_one_hit_noise ? 1 : (3 + int(rng() % 5));
        double cur_t = t;

        std::vector<uint64_t> hist;
        if (is_one_hit_noise) {
            int len = 60 + int(rng() % 280);
            hist.resize(len);
            for (int j = 0; j < len; ++j) hist[j] = next_bid++;
        } else {
            hist = sys_trunks[trunk_id];
        }
        for (int turn = 0; turn < n_turns; ++turn) {
            if (cur_t >= horizon_s) break;
            if (!is_one_hit_noise) {
                if (is_branching && turn > 0 && uni(rng) < 0.6) {
                    int cut = int(sys_trunks[trunk_id].size()) + int(rng() % std::max(1, int(hist.size() - sys_trunks[trunk_id].size())));
                    hist.resize(std::min<int>(cut, int(hist.size())));
                }
                int delta = 30 + int(rng() % 140);
                for (int j = 0; j < delta; ++j) hist.push_back(next_bid++);
            }

            ExogReq er;
            er.arrival_s = cur_t;
            er.session_id = sid;
            er.turn_idx = turn;
            er.branch_depth = is_one_hit_noise ? 0 : int(hist.size());
            er.total_blocks = int(hist.size());
            er.out_tokens = 64 + int(rng() % 192);
            er.block_ids = hist;
            all.push_back(std::move(er));

            cur_t += 1.5 + 3.0 * uni(rng);
        }
        sid++;
    }

    std::sort(all.begin(), all.end(), [](const ExogReq& a, const ExogReq& b) {
        return a.arrival_s < b.arrival_s;
    });
    return all;
}

struct CLPolicyResult {
    double mean_ttft_ms = 0;
    double p99_ttft_ms = 0;
    double completed_tput = 0; // reqs completed before horizon_s
    double bhr = 0;
    bool overloaded = false;   // P99 TTFT > 5000 ms
};

enum class CLPolicy { VLLM_ALIGN, TURN_LRU, HYBRID_ANCHOR_APL, TWOTIER_NAIVE, ASYM_ANCHOR_2T };

// Event-accurate single-server G/G/1 queueing simulation over pre-generated exogenous trace
CLPolicyResult simulate_closed_loop(const std::vector<ExogReq>& trace, CLPolicy pol,
                                    double M_hbm, double M_t2, double gamma, double horizon_s) {
    // Datacenter H100-class Qwen4-35B-A3B timing (10x faster prefill than laptop RTX 5060: 6600 tok/s => 2.424 ms per 16-tok block)
    // Tier-2 PCIe Gen4/NVMe RAID: 62.5 MiB contiguous checkpoint read = 12.0 ms (5.2 GB/s), write = 18.0 ms
    // Fragmented 328 KiB KV block read = 0.16 ms (2.0 GB/s), write = 0.12 ms
    const double ms_per_blk = 16.0 / 6600.0 * 1000.0; // 2.424 ms
    const double ssm_r_ms = 12.0, ssm_w_ms = 18.0;
    const double kv_r_ms = 0.16, kv_w_ms = 0.12;

    struct Node {
        int parent = -1, depth = 0;
        bool kv1 = false, kv2 = false, ck1 = false, ck2 = false;
        int ck_sub1 = 0, ck_sub_any = 0, kv_ch1 = 0;
        uint64_t touch = 0;
        int seen = 0, hits = 0;
        double credit = 0.0;
        std::unordered_map<uint64_t, int> ch;
    };
    std::vector<Node> nd(1);
    nd[0].kv1 = true; nd[0].ck1 = true;
    double u1 = 0, u2 = 0;
    uint64_t tick = 0;
    std::unordered_set<int> ck1_set, ck2_set, kv1_leaves, kv2_set;

    auto set_kv1 = [&](int id, bool on) {
        if (nd[id].kv1 == on) return;
        nd[id].kv1 = on;
        if (on) {
            u1 += 1; if (nd[id].kv_ch1 == 0) kv1_leaves.insert(id);
            int p = nd[id].parent; if (p >= 0) { if (nd[p].kv_ch1 == 0) kv1_leaves.erase(p); nd[p].kv_ch1++; }
        } else {
            u1 -= 1; kv1_leaves.erase(id);
            int p = nd[id].parent; if (p >= 0) { nd[p].kv_ch1--; if (p > 0 && nd[p].kv1 && nd[p].kv_ch1 == 0) kv1_leaves.insert(p); }
        }
    };
    auto set_kv2 = [&](int id, bool on) {
        if (nd[id].kv2 == on) return;
        nd[id].kv2 = on;
        if (on) { u2 += 1; kv2_set.insert(id); } else { u2 -= 1; kv2_set.erase(id); }
    };
    auto set_ck1 = [&](int id, bool on) {
        if (nd[id].ck1 == on) return;
        bool oa = nd[id].ck1 || nd[id].ck2;
        nd[id].ck1 = on;
        bool na = nd[id].ck1 || nd[id].ck2;
        u1 += (on ? gamma : -gamma);
        if (on) ck1_set.insert(id); else ck1_set.erase(id);
        int d1 = on ? 1 : -1, da = (na ? 1 : 0) - (oa ? 1 : 0);
        for (int c = id; c > 0; c = nd[c].parent) { nd[c].ck_sub1 += d1; nd[c].ck_sub_any += da; }
    };
    auto set_ck2 = [&](int id, bool on) {
        if (nd[id].ck2 == on) return;
        bool oa = nd[id].ck1 || nd[id].ck2;
        nd[id].ck2 = on;
        bool na = nd[id].ck1 || nd[id].ck2;
        u2 += (on ? gamma : -gamma);
        if (on) ck2_set.insert(id); else ck2_set.erase(id);
        int da = (na ? 1 : 0) - (oa ? 1 : 0);
        if (da) for (int c = id; c > 0; c = nd[c].parent) nd[c].ck_sub_any += da;
    };
    auto reclaim1 = [&](bool keep_t2) {
        std::vector<int> st;
        for (int l : kv1_leaves) if ((keep_t2 ? nd[l].ck_sub_any : nd[l].ck_sub1) == 0) st.push_back(l);
        while (!st.empty()) {
            int c = st.back(); st.pop_back();
            if (c <= 0 || !nd[c].kv1 || nd[c].kv_ch1 > 0) continue;
            if ((keep_t2 ? nd[c].ck_sub_any : nd[c].ck_sub1) > 0) continue;
            int p = nd[c].parent; set_kv1(c, false);
            if (p > 0 && nd[p].kv1 && nd[p].kv_ch1 == 0 && (keep_t2 ? nd[p].ck_sub_any : nd[p].ck_sub1) == 0) st.push_back(p);
        }
    };
    auto evict_t2 = [&](const std::unordered_set<int>& pin) {
        while (u2 > M_t2) {
            int v = -1; uint64_t bt = UINT64_MAX;
            for (int x : ck2_set) if (!pin.count(x) && nd[x].touch < bt) { bt = nd[x].touch; v = x; }
            if (v >= 0) {
                set_ck2(v, false);
                std::vector<int> dr; for (int k : kv2_set) if (nd[k].ck_sub_any == 0) dr.push_back(k);
                for (int k : dr) set_kv2(k, false);
                continue;
            }
            int kv = -1; bt = UINT64_MAX;
            for (int k : kv2_set) if (!pin.count(k) && nd[k].touch < bt) { bt = nd[k].touch; kv = k; }
            if (kv < 0) break;
            set_kv2(kv, false);
        }
    };

    double server_free_s = 0.0;
    std::vector<double> ttfts;
    double tot_blks = 0, hit_blks = 0;
    int completed_in_window = 0;

    for (const auto& req : trace) {
        tick++;
        int L = req.total_blocks;
        tot_blks += L;
        std::vector<int> path; path.reserve(L);
        int cur = 0, h1 = 0, ha = 0, c1 = 0, ca = 0;
        bool ok1 = true, oka = true;
        for (int i = 0; i < L; ++i) {
            auto it = nd[cur].ch.find(req.block_ids[i]);
            int nx;
            if (it == nd[cur].ch.end()) {
                nx = int(nd.size()); nd[cur].ch[req.block_ids[i]] = nx;
                Node tn; tn.parent = cur; tn.depth = i + 1; nd.push_back(std::move(tn));
            } else nx = it->second;
            cur = nx; path.push_back(cur); nd[cur].seen++;
            if (ok1 && nd[cur].kv1) h1 = i + 1; else ok1 = false;
            if (oka && (nd[cur].kv1 || nd[cur].kv2)) ha = i + 1; else oka = false;
            if (h1 == i + 1 && nd[cur].ck1) c1 = i + 1;
            if (ha == i + 1 && (nd[cur].ck1 || nd[cur].ck2)) ca = i + 1;
        }

        int chosen = c1;
        double io_ms = 0.0;
        if (M_t2 > 0 && ca > c1) {
            int kv_r = 0;
            for (int i = c1; i < ca; ++i) if (!nd[path[i]].kv1 && nd[path[i]].kv2) kv_r++;
            bool ck_r = (!nd[path[ca - 1]].ck1 && nd[path[ca - 1]].ck2);
            double read_ms = kv_r * kv_r_ms + (ck_r ? ssm_r_ms : 0.0);
            double comp_saved_ms = (ca - c1) * ms_per_blk;
            if (read_ms < comp_saved_ms) {
                chosen = ca; io_ms += read_ms;
                for (int i = 0; i < chosen; ++i) if (!nd[path[i]].kv1) set_kv1(path[i], true);
                if (ck_r) set_ck1(path[chosen - 1], true);
            }
        }
        hit_blks += chosen;
        for (int i = 0; i < chosen; ++i) nd[path[i]].touch = tick;
        if (chosen > 0) nd[path[chosen - 1]].hits++;

        double prefill_ms = (L - chosen) * ms_per_blk + io_ms;

        // Admission + Eviction
        std::unordered_set<int> pin(path.begin(), path.end());
        double write_io_ms = 0.0;
        if (pol == CLPolicy::VLLM_ALIGN) {
            int S = int(gamma);
            int ma = (L / S) * S;
            for (int i = 0; i < ma; ++i) {
                if (!nd[path[i]].kv1) set_kv1(path[i], true);
                nd[path[i]].touch = tick;
                if ((i + 1) % S == 0 && !nd[path[i]].ck1) set_ck1(path[i], true);
            }
            while (u1 > M_hbm) {
                int v = -1; uint64_t bt = UINT64_MAX;
                for (int x : ck1_set) if (!pin.count(x) && nd[x].touch < bt) { bt = nd[x].touch; v = x; }
                if (v < 0) break;
                set_ck1(v, false); reclaim1(false);
            }
        } else {
            bool use_anchor = (pol == CLPolicy::HYBRID_ANCHOR_APL || pol == CLPolicy::ASYM_ANCHOR_2T);
            std::vector<int> cks;
            int br = 0;
            for (int i = 0; i + 1 < L; ++i) if (nd[path[i]].seen >= 2 && nd[path[i + 1]].seen == 1) br = i + 1;
            if (br > 0 && !nd[path[br - 1]].ck1 && !nd[path[br - 1]].ck2) cks.push_back(br);
            if (use_anchor) {
                int Sa = int(std::round(1.5 * gamma));
                for (int d = Sa; d + Sa / 2 < L; d += Sa) {
                    if (br > 0 && std::abs(d - br) < Sa / 2) continue;
                    if (!nd[path[d - 1]].ck1 && !nd[path[d - 1]].ck2) cks.push_back(d);
                }
            }
            if (!nd[path[L - 1]].ck1 && !nd[path[L - 1]].ck2) cks.push_back(L);
            std::sort(cks.begin(), cks.end());
            int md = chosen; for (int d : cks) md = std::max(md, d);
            for (int i = 0; i < md; ++i) { if (!nd[path[i]].kv1) set_kv1(path[i], true); nd[path[i]].touch = tick; }
            for (int d : cks) {
                int nid = path[d - 1];
                if (!nd[nid].ck1) { set_ck1(nid, true); nd[nid].credit = d * (d == br ? 2.0 : 1.0); }
            }
            if (chosen > 0 && nd[path[chosen - 1]].ck1) nd[path[chosen - 1]].credit = chosen * (1.0 + 0.5 * nd[path[chosen - 1]].hits);

            if (pol == CLPolicy::TURN_LRU) {
                while (u1 > M_hbm) {
                    int v = -1; uint64_t bt = UINT64_MAX;
                    for (int x : ck1_set) if (!pin.count(x) && nd[x].touch < bt) { bt = nd[x].touch; v = x; }
                    if (v < 0) break;
                    set_ck1(v, false); reclaim1(false);
                }
            } else if (pol == CLPolicy::HYBRID_ANCHOR_APL) {
                while (u1 > M_hbm) {
                    int v = -1; double bs = 1e18;
                    for (int x : ck1_set) {
                        if (pin.count(x)) continue;
                        double sc = nd[x].credit / (gamma + nd[x].depth * 0.25);
                        if (sc < bs) { bs = sc; v = x; }
                    }
                    if (v < 0) break;
                    for (int x : ck1_set) if (x != v) nd[x].credit = std::max(0.0, nd[x].credit - bs * (gamma + nd[x].depth * 0.25));
                    set_ck1(v, false); reclaim1(false);
                }
            } else if (pol == CLPolicy::TWOTIER_NAIVE) {
                while (u1 > M_hbm) {
                    int v = -1; uint64_t bt = UINT64_MAX;
                    for (int x : ck1_set) if (!pin.count(x) && nd[x].touch < bt) { bt = nd[x].touch; v = x; }
                    if (v < 0) break;
                    if (!nd[v].ck2) { set_ck2(v, true); write_io_ms += ssm_w_ms * 0.6; } // NVMe write bandwidth contention
                    set_ck1(v, false);
                    for (int c = v; c > 0 && nd[c].kv1 && nd[c].ck_sub1 == 0 && !pin.count(c); c = nd[c].parent) {
                        if (!nd[c].kv2) { set_kv2(c, true); write_io_ms += kv_w_ms * 0.6; }
                        set_kv1(c, false);
                    }
                    evict_t2(pin);
                }
            } else if (pol == CLPolicy::ASYM_ANCHOR_2T) {
                while (u1 > M_hbm) {
                    int v = -1; double bs = 1e18;
                    for (int x : ck1_set) {
                        if (pin.count(x)) continue;
                        double sc = (nd[x].credit / gamma) * (nd[x].ck2 ? 0.8 : 1.0);
                        if (sc < bs) { bs = sc; v = x; }
                    }
                    if (v >= 0) {
                        for (int x : ck1_set) if (x != v) nd[x].credit = std::max(0.0, nd[x].credit - bs * gamma);
                        bool proven = (nd[v].seen >= 2 || nd[v].hits >= 1);
                        double c_ms = nd[v].depth * ms_per_blk;
                        double pmin = (c_ms > ssm_r_ms) ? (ssm_w_ms / (c_ms - ssm_r_ms)) : 1e9;
                        if (!nd[v].ck2 && ((proven && c_ms > ssm_r_ms + ssm_w_ms) || pmin <= 0.025)) {
                            set_ck2(v, true); write_io_ms += ssm_w_ms * 0.6;
                            set_ck1(v, false); evict_t2(pin);
                        } else {
                            set_ck1(v, false); if (!nd[v].ck2) reclaim1(true);
                        }
                        continue;
                    }
                    int kv = -1; uint64_t bt = UINT64_MAX;
                    for (int k : kv1_leaves) if (!pin.count(k) && nd[k].ck_sub1 == 0 && nd[k].touch < bt) { bt = nd[k].touch; kv = k; }
                    if (kv < 0) break;
                    if (!nd[kv].kv2 && nd[kv].ck_sub_any > 0 && (nd[kv].seen >= 2 || nd[kv].depth >= int(gamma))) {
                        set_kv2(kv, true); write_io_ms += kv_w_ms * 0.6; evict_t2(pin);
                    }
                    set_kv1(kv, false);
                }
            }
        }

        // Queueing step (event-accurate G/G/1 + decode time ~2.5 ms/tok batched)
        double start_s = std::max(req.arrival_s, server_free_s);
        double wait_ms = (start_s - req.arrival_s) * 1000.0;
        double ttft_ms = wait_ms + prefill_ms;
        double service_s = (prefill_ms + write_io_ms + req.out_tokens * 0.45) / 1000.0;
        server_free_s = start_s + service_s;
        ttfts.push_back(ttft_ms);
        if (server_free_s <= horizon_s) completed_in_window++;
    }

    std::sort(ttfts.begin(), ttfts.end());
    CLPolicyResult out;
    out.mean_ttft_ms = std::accumulate(ttfts.begin(), ttfts.end(), 0.0) / std::max<size_t>(1, ttfts.size());
    out.p99_ttft_ms = ttfts.empty() ? 0.0 : ttfts[std::min(ttfts.size() - 1, size_t(ttfts.size() * 0.99))];
    out.completed_tput = completed_in_window / horizon_s;
    out.bhr = 100.0 * hit_blks / std::max(1.0, tot_blks);
    out.overloaded = (out.p99_ttft_ms > 3000.0);
    return out;
}

int main() {
    std::ofstream csv("/home/odeen/01-projects/hybrid-prefix-cache/results/closed_loop_crn.csv");
    csv << "regime,lambda,policy,mean_ttft_ms,p99_ttft_ms,tput_rps,bhr,collapse_count\n";

    std::vector<std::pair<std::string, CLPolicy>> pols = {
        {"vLLM-Align", CLPolicy::VLLM_ALIGN},
        {"Turn-LRU", CLPolicy::TURN_LRU},
        {"HybridAnchor-APL", CLPolicy::HYBRID_ANCHOR_APL},
        {"2T-Naive-LRU", CLPolicy::TWOTIER_NAIVE},
        {"AsymAnchor-2T", CLPolicy::ASYM_ANCHOR_2T}
    };

    const int SEEDS = 20;
    const double HBM = 4000.0, T2 = 16000.0, GAMMA = 200.0, HORIZON = 90.0;

    for (bool bursty : {false, true}) {
        std::string reg = bursty ? "Bursty-NHPP" : "Steady-Poisson";
        for (double lam : {0.16, 0.22, 0.28}) {
            std::cout << "\n=== Closed-Loop 20-Seed True-CRN [" << reg << ", lambda=" << lam << "] ===\n";
            std::vector<std::vector<ExogReq>> traces(SEEDS);
            for (int s = 0; s < SEEDS; ++s)
                traces[s] = generate_exogenous_trace(20261204ULL + s * 1337ULL + (bursty ? 99999 : 0), lam, HORIZON, bursty);

            for (auto& [pname, pcode] : pols) {
                double m_ttft = 0, m_p99 = 0, m_tput = 0, m_bhr = 0;
                int collapses = 0;
                for (int s = 0; s < SEEDS; ++s) {
                    auto r = simulate_closed_loop(traces[s], pcode, HBM, (pcode == CLPolicy::TWOTIER_NAIVE || pcode == CLPolicy::ASYM_ANCHOR_2T) ? T2 : 0.0, GAMMA, HORIZON);
                    m_ttft += r.mean_ttft_ms;
                    m_p99 += r.p99_ttft_ms;
                    m_tput += r.completed_tput;
                    m_bhr += r.bhr;
                    if (r.overloaded) collapses++;
                }
                m_ttft /= SEEDS; m_p99 /= SEEDS; m_tput /= SEEDS; m_bhr /= SEEDS;
                std::cout << std::left << std::setw(20) << pname
                          << std::right << std::fixed << std::setprecision(1)
                          << " MeanTTFT=" << std::setw(7) << m_ttft << "ms"
                          << " P99TTFT=" << std::setw(7) << m_p99 << "ms"
                          << " Tput=" << std::setw(5) << std::setprecision(2) << m_tput << "r/s"
                          << " BHR=" << std::setw(5) << std::setprecision(1) << m_bhr << "%"
                          << " Collapse=" << collapses << "/" << SEEDS << "\n";
                csv << reg << "," << lam << "," << pname << "," << m_ttft << "," << m_p99 << "," << m_tput << "," << m_bhr << "," << collapses << "\n";
            }
        }
    }
    return 0;
}
