#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
// Paper C: 20-Seed Event-Accurate True-CRN TRUE Closed-Loop Queueing Study
//
// Key Methodological Guarantees (Round-1 Hardened):
//   1. Exact Piecewise-NHPP Session Arrivals via exact cumulative hazard
//      inversion Lambda^{-1}(E_i) across [0, 35s), [35s, 55s], (55s, H].
//   2. TRUE Closed-Loop Per-Session Feedback: only session arrival t0, turn
//      block payloads, output lengths, and post-turn think times are exogenous;
//      turn j+1 is enqueued ONLY at t_done(turn_j) + think_time_j under each
//      policy's own queueing & caching trajectory!
//   3. Strict Causal Checkpoint Creation (new checkpoints only at d > chosen)
//      and Hard Per-Request Capacity Assertions (u1 <= M_hbm, u2 <= M_t2).
//   4. Unified Samsung PM9C1a NVMe (2.23x read / 1.97x round-trip contiguity)
//      + Datacenter H100-class timing (6,600 tok/s prefill, p_cold_prior=0.02).
//   5. Exports both per-seed CSV and 20-seed summary with paired 95% CIs,
//      pooled P99, mean-of-seed P99, throughput, and logical writes.
// ============================================================================

struct ExogTurn {
    std::vector<uint64_t> block_ids;
    int out_tokens;
    double think_time_s;
};

struct ExogSession {
    int session_id;
    double t0_s;
    std::vector<ExogTurn> turns;
};

// Exact inverse of piecewise-linear cumulative hazard Lambda(t):
//   rate(t) = lam          for t in [0, 35) U (55, inf)
//   rate(t) = burst * lam  for t in [35, 55]
static double invert_piecewise_nhpp(double E, double lam, bool bursty, double burst_mult = 2.8) {
    if (!bursty) return E / lam;
    const double t1 = 35.0, t2 = 55.0;
    const double L1 = lam * t1;
    const double L2 = L1 + (burst_mult * lam) * (t2 - t1);
    if (E <= L1) return E / lam;
    if (E <= L2) return t1 + (E - L1) / (burst_mult * lam);
    return t2 + (E - L2) / lam;
}

std::vector<ExogSession> generate_exogenous_sessions(uint64_t seed, double lambda_sess, double horizon_s, bool bursty) {
    std::mt19937_64 rng(seed);
    std::exponential_distribution<double> exp1(1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    // 6 shared system prompt trunks (150 to 640 16-tok blocks = 2.4K to 10.2K tokens)
    std::vector<std::vector<uint64_t>> sys_trunks;
    uint64_t next_bid = 10;
    int trunk_lens[6] = {150, 260, 380, 520, 640, 190};
    for (int k = 0; k < 6; ++k) {
        std::vector<uint64_t> v(trunk_lens[k]);
        for (int i = 0; i < trunk_lens[k]; ++i) v[i] = next_bid++;
        sys_trunks.push_back(std::move(v));
    }

    std::vector<ExogSession> sessions;
    double E = 0.0;
    int sid = 0;
    while (true) {
        E += exp1(rng);
        double t0 = invert_piecewise_nhpp(E, lambda_sess, bursty, 2.8);
        if (t0 >= horizon_s) break;

        int trunk_id = sid % 6;
        bool is_one_hit_noise = (uni(rng) < 0.45);
        bool is_branching = (uni(rng) < 0.45);
        int n_turns = is_one_hit_noise ? 1 : (3 + int(rng() % 5));

        ExogSession sess;
        sess.session_id = sid;
        sess.t0_s = t0;

        std::vector<uint64_t> hist;
        if (is_one_hit_noise) {
            int len = 60 + int(rng() % 280);
            hist.resize(len);
            for (int j = 0; j < len; ++j) hist[j] = next_bid++;
        } else {
            hist = sys_trunks[trunk_id];
        }

        for (int turn = 0; turn < n_turns; ++turn) {
            if (!is_one_hit_noise) {
                if (is_branching && turn > 0 && uni(rng) < 0.6) {
                    int cut = int(sys_trunks[trunk_id].size()) +
                              int(rng() % std::max(1, int(hist.size() - sys_trunks[trunk_id].size())));
                    hist.resize(std::min<int>(cut, int(hist.size())));
                }
                int delta = 30 + int(rng() % 140);
                for (int j = 0; j < delta; ++j) hist.push_back(next_bid++);
            }
            ExogTurn tr;
            tr.block_ids = hist;
            tr.out_tokens = 64 + int(rng() % 192);
            tr.think_time_s = 1.5 + 3.0 * uni(rng);
            sess.turns.push_back(std::move(tr));
        }
        sessions.push_back(std::move(sess));
        sid++;
    }
    return sessions;
}

struct CLPolicyResult {
    double mean_ttft_ms = 0;
    double p99_ttft_ms = 0;
    double completed_tput = 0;
    double bhr = 0;
    double logical_wr_blks = 0;        // arrival-cohort logical writes (arrived < horizon_s)
    double window_logical_wr_blks = 0; // window logical writes (started < horizon_s)
    int reqs_arrived = 0;
    int reqs_started = 0;
    int reqs_completed = 0;
    bool overloaded = false;
    std::vector<double> ttfts;
};

enum class CLPolicy {
    ALIGN_FIXED,
    TURN_END_ONLY,
    TURN_BRANCH_LRU,
    HYBRID_ANCHOR_APL,
    TWOTIER_NAIVE,
    ASYM_ANCHOR_2T
};

struct ArrivalEvent {
    double arrival_s;
    int sess_idx;
    int turn_idx;
    bool operator>(const ArrivalEvent& o) const {
        if (arrival_s != o.arrival_s) return arrival_s > o.arrival_s;
        if (sess_idx != o.sess_idx) return sess_idx > o.sess_idx;
        return turn_idx > o.turn_idx;
    }
};

CLPolicyResult simulate_true_closed_loop(const std::vector<ExogSession>& sessions, CLPolicy pol,
                                         double M_hbm, double M_t2, double gamma, double horizon_s,
                                         double write_contention = 0.50) {
    // Unified physical Samsung PM9C1a NVMe (strict binary GiB/s) + Datacenter H100-class timing (6,600 tok/s prefill):
    //   16-tok block prefill = 16 / 6600 * 1000 = 2.4242 ms
    //   62.5 MiB checkpoint = 0.061035 GiB:
    //     Seq Read  1.85 GB/s = 1.723 GiB/s -> 35.42 ms (14.61 compute blks)
    //     Seq Write 1.17 GiB/s (measured in GiB/s) -> 52.17 ms (21.52 compute blks)
    //   320 KiB KV block (gamma=200):
    //     Rand Read  0.83 GB/s = 0.773 GiB/s -> 0.395 ms (exact 2.23x read contiguity)
    //     Rand Write 0.65 GB/s = 0.605 GiB/s (modeled assumption) -> 0.504 ms
    const double ms_per_blk = 16.0 / 6600.0 * 1000.0;
    const double ckpt_gib = 62.5 / 1024.0;
    constexpr double GB_TO_GIB = 1.073741824;
    const double ssm_r_ms = (ckpt_gib / (1.85 / GB_TO_GIB)) * 1000.0;
    const double ssm_w_ms = (ckpt_gib / 1.17) * 1000.0;
    const double kv_r_ms  = ((ckpt_gib / gamma) / (0.83 / GB_TO_GIB)) * 1000.0;
    const double kv_w_ms  = ((ckpt_gib / gamma) / (0.65 / GB_TO_GIB)) * 1000.0;

    struct Node {
        int parent = -1, depth = 0;
        bool kv1 = false, kv2 = false, ck1 = false, ck2 = false;
        int ck_sub1 = 0, ck_sub_any = 0, kv_ch1 = 0;
        uint64_t touch = 0;
        int seen = 0, hits = 0, kind = 0;
        double credit = 0.0;
        std::unordered_map<uint64_t, int> ch;
    };
    std::vector<Node> nd(1);
    nd[0].kv1 = true; nd[0].ck1 = true;
    double u1 = 0, u2 = 0;
    uint64_t tick = 0;
    std::unordered_set<int> ck1_set, ck2_set, kv1_leaves, kv2_set;
    uint64_t ck_wr = 0, kv_wr = 0;
    uint64_t ev_ck = 0, ev_ck_hit = 0;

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
        if (on) { u2 += 1; kv2_set.insert(id); kv_wr++; } else { u2 -= 1; kv2_set.erase(id); }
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
        if (on) { ck2_set.insert(id); ck_wr++; } else ck2_set.erase(id);
        int da = (na ? 1 : 0) - (oa ? 1 : 0);
        if (da) for (int c = id; c > 0; c = nd[c].parent) nd[c].ck_sub_any += da;
    };
    auto reclaim1 = [&](bool keep_t2, const std::unordered_set<int>* pin) {
        std::vector<int> st;
        for (int l : kv1_leaves) {
            if ((keep_t2 ? nd[l].ck_sub_any : nd[l].ck_sub1) == 0 && (!pin || !pin->count(l))) st.push_back(l);
        }
        while (!st.empty()) {
            int c = st.back(); st.pop_back();
            if (c <= 0 || !nd[c].kv1 || nd[c].kv_ch1 > 0) continue;
            if (pin && pin->count(c)) continue;
            if ((keep_t2 ? nd[c].ck_sub_any : nd[c].ck_sub1) > 0) continue;
            int p = nd[c].parent; set_kv1(c, false);
            if (p > 0 && nd[p].kv1 && nd[p].kv_ch1 == 0 && (keep_t2 ? nd[p].ck_sub_any : nd[p].ck_sub1) == 0) st.push_back(p);
        }
    };
    auto evict_t2 = [&](const std::unordered_set<int>* pin) {
        bool ignore_pin = (pin == nullptr);
        while (u2 > M_t2) {
            int v = -1; uint64_t bt = UINT64_MAX;
            for (int x : ck2_set) if ((ignore_pin || !pin->count(x)) && nd[x].touch < bt) { bt = nd[x].touch; v = x; }
            if (v >= 0) {
                set_ck2(v, false);
                std::vector<int> dr;
                for (int k : kv2_set) if (nd[k].ck_sub_any == 0 && (ignore_pin || !pin->count(k))) dr.push_back(k);
                for (int k : dr) set_kv2(k, false);
                continue;
            }
            int kv = -1; bt = UINT64_MAX;
            for (int k : kv2_set) {
                bool can = (nd[k].ck_sub_any == 0 || nd[k].kv1);
                if (can && (ignore_pin || !pin->count(k)) && nd[k].touch < bt) { bt = nd[k].touch; kv = k; }
            }
            if (kv >= 0) { set_kv2(kv, false); continue; }
            if (!ignore_pin) { ignore_pin = true; continue; }
            break;
        }
    };
    auto nearest_anc_depth = [&](int nid) -> int {
        for (int c = nd[nid].parent; c > 0; c = nd[c].parent) {
            if (nd[c].ck1 || nd[c].ck2) return nd[c].depth;
        }
        return 0;
    };
    auto nearest_durable_anc_depth = [&](int nid) -> int {
        for (int c = nd[nid].parent; c > 0; c = nd[c].parent) {
            if (nd[c].ck2 || (nd[c].ck1 && nd[c].kind != 3)) return nd[c].depth;
        }
        return 0;
    };

    // Event-driven closed-loop priority queue
    std::priority_queue<ArrivalEvent, std::vector<ArrivalEvent>, std::greater<ArrivalEvent>> pq;
    for (int s = 0; s < int(sessions.size()); ++s) {
        if (!sessions[s].turns.empty() && sessions[s].t0_s < horizon_s) {
            pq.push({sessions[s].t0_s, s, 0});
        }
    }

    double server_free_s = 0.0;
    std::vector<double> ttfts;
    double tot_blks = 0, hit_blks = 0;
    double window_wr_blks = 0.0;
    int arrived_in_window = 0, completed_in_window = 0, started_in_window = 0;

    while (!pq.empty()) {
        ArrivalEvent ev = pq.top(); pq.pop();
        if (ev.arrival_s >= horizon_s) break;
        const ExogSession& sess = sessions[ev.sess_idx];
        const ExogTurn& req = sess.turns[ev.turn_idx];

        tick++;
        arrived_in_window++;
        uint64_t kv_wr_before = kv_wr, ck_wr_before = ck_wr;
        int L = int(req.block_ids.size());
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
            if (ha == i + 1 && (nd[cur].ck1 || nd[cur].ck2) && (double(i + 1) + gamma <= M_hbm)) ca = i + 1;
        }

        int chosen = c1;
        double read_io_ms = 0.0;
        if (M_t2 > 0 && ca > c1) {
            int kv_r = 0;
            for (int i = c1; i < ca; ++i) if (!nd[path[i]].kv1 && nd[path[i]].kv2) kv_r++;
            bool ck_r = (!nd[path[ca - 1]].ck1 && nd[path[ca - 1]].ck2);
            double r_ms = kv_r * kv_r_ms + (ck_r ? ssm_r_ms : 0.0);
            double comp_saved_ms = (ca - c1) * ms_per_blk;
            if (r_ms < comp_saved_ms) {
                chosen = ca; read_io_ms += r_ms;
                for (int i = 0; i < chosen; ++i) if (!nd[path[i]].kv1) set_kv1(path[i], true);
                if (ck_r) set_ck1(path[chosen - 1], true);
            }
        }
        hit_blks += chosen;
        for (int i = 0; i < chosen; ++i) nd[path[i]].touch = tick;
        if (chosen > 0) nd[path[chosen - 1]].hits++;

        double prefill_ms = (L - chosen) * ms_per_blk + read_io_ms;

        // Causal Admission + Eviction
        std::unordered_set<int> pin(path.begin(), path.end());
        double write_io_ms = 0.0;

        auto run_1t_evict = [&](bool landlord, const std::unordered_set<int>* pset) {
            while (u1 > M_hbm) {
                int v = -1;
                if (!landlord) {
                    uint64_t bt = UINT64_MAX;
                    for (int x : ck1_set) if ((!pset || !pset->count(x)) && nd[x].touch < bt) { bt = nd[x].touch; v = x; }
                } else {
                    double bs = 1e18;
                    for (int x : ck1_set) {
                        if (pset && pset->count(x)) continue;
                        int anc = nearest_anc_depth(x);
                        double sc = nd[x].credit / (gamma + std::max(0, nd[x].depth - anc));
                        if (sc < bs) { bs = sc; v = x; }
                    }
                    if (v >= 0) {
                        for (int x : ck1_set) if (x != v) {
                            int anc = nearest_anc_depth(x);
                            nd[x].credit = std::max(0.0, nd[x].credit - bs * (gamma + std::max(0, nd[x].depth - anc)));
                        }
                    }
                }
                if (v < 0) { reclaim1(false, pset); break; }
                set_ck1(v, false);
                reclaim1(false, pset);
            }
        };

        if (pol == CLPolicy::ALIGN_FIXED) {
            int S = int(gamma);
            int max_k = std::min(L / S, int(std::floor(M_hbm / (double(S) + gamma))));
            int ma = max_k * S;
            if (ma > chosen) {
                for (int i = 0; i < ma; ++i) {
                    if (!nd[path[i]].kv1) set_kv1(path[i], true);
                    nd[path[i]].touch = tick;
                    int d = i + 1;
                    if (d > chosen && (d % S == 0) && !nd[path[i]].ck1) set_ck1(path[i], true);
                }
            }
            run_1t_evict(false, &pin);
            if (u1 > M_hbm + 1e-6) run_1t_evict(false, nullptr);
        } else {
            bool use_branch = (pol != CLPolicy::TURN_END_ONLY);
            bool use_anchor = (pol == CLPolicy::HYBRID_ANCHOR_APL || pol == CLPolicy::ASYM_ANCHOR_2T);
            std::vector<std::pair<int, int>> cks; // (depth, kind: 1=turn, 2=branch, 3=anchor)

            int br = 0;
            if (use_branch) {
                for (int i = 0; i + 1 < L; ++i) if (nd[path[i]].seen >= 2 && nd[path[i + 1]].seen == 1) br = i + 1;
                if (br > chosen && (gamma + br <= M_hbm) && !nd[path[br - 1]].ck1 && !nd[path[br - 1]].ck2)
                    cks.push_back({br, 2});
            }
            if (use_anchor) {
                int Sa = int(std::round(1.5 * gamma));
                for (int d = Sa; d + Sa / 2 < L; d += Sa) {
                    if (d <= chosen) continue;
                    if (gamma + d > M_hbm) break;
                    if (br > 0 && std::abs(d - br) < Sa / 2) continue;
                    if (!nd[path[d - 1]].ck1 && !nd[path[d - 1]].ck2) cks.push_back({d, 3});
                }
            }
            if (L > chosen && (gamma + L <= M_hbm) && !nd[path[L - 1]].ck1 && !nd[path[L - 1]].ck2)
                cks.push_back({L, 1});
            std::sort(cks.begin(), cks.end());

            // Feasibility guard so active path never exceeds M_hbm
            auto path_fp = [&]() {
                int md = chosen;
                for (auto& pr : cks) md = std::max(md, pr.first);
                int ex = 0;
                for (int i = 0; i < md; ++i) if (nd[path[i]].ck1) ex++;
                return double(md) + gamma * double(ex + int(cks.size()));
            };
            while (!cks.empty() && path_fp() > M_hbm) {
                int drop = -1;
                for (int i = int(cks.size()) - 1; i >= 0; --i) if (cks[i].second == 3) { drop = i; break; }
                if (drop < 0) drop = int(cks.size()) - 1;
                cks.erase(cks.begin() + drop);
            }

            int md = chosen; for (auto& pr : cks) md = std::max(md, pr.first);
            for (int i = 0; i < md; ++i) { if (!nd[path[i]].kv1) set_kv1(path[i], true); nd[path[i]].touch = tick; }
            for (auto& pr : cks) {
                int d = pr.first, kind = pr.second;
                int nid = path[d - 1];
                if (!nd[nid].ck1) {
                    int anc = nearest_anc_depth(nid);
                    set_ck1(nid, true);
                    nd[nid].kind = kind;
                    double mult = (kind == 2 ? 2.0 : (kind == 3 ? 0.7 : 1.0));
                    nd[nid].credit = double(d - anc) * mult;
                }
            }
            if (chosen > 0 && nd[path[chosen - 1]].ck1) {
                int nid = path[chosen - 1];
                int anc = nearest_anc_depth(nid);
                nd[nid].credit = double(chosen - anc) * (1.0 + std::min(3.0, 0.5 * nd[nid].hits));
            }

            if (pol == CLPolicy::TURN_END_ONLY || pol == CLPolicy::TURN_BRANCH_LRU) {
                run_1t_evict(false, &pin);
                if (u1 > M_hbm + 1e-6) run_1t_evict(false, nullptr);
            } else if (pol == CLPolicy::HYBRID_ANCHOR_APL) {
                run_1t_evict(true, &pin);
                if (u1 > M_hbm + 1e-6) run_1t_evict(true, nullptr);
            } else if (pol == CLPolicy::TWOTIER_NAIVE) {
                auto ev_naive = [&](const std::unordered_set<int>* pset) {
                    while (u1 > M_hbm) {
                        int v = -1; uint64_t bt = UINT64_MAX;
                        for (int x : ck1_set) if ((!pset || !pset->count(x)) && nd[x].touch < bt) { bt = nd[x].touch; v = x; }
                        if (v < 0) break;
                        bool fit_t2 = (gamma + nd[v].depth <= M_t2);
                        if (fit_t2 && !nd[v].ck2) { set_ck2(v, true); write_io_ms += ssm_w_ms * write_contention; }
                        set_ck1(v, false);
                        for (int c = v; c > 0 && nd[c].kv1 && nd[c].ck_sub1 == 0 && (!pset || !pset->count(c)); c = nd[c].parent) {
                            if (nd[c].ck_sub_any > 0 && !nd[c].kv2) { set_kv2(c, true); write_io_ms += kv_w_ms * write_contention; }
                            set_kv1(c, false);
                        }
                        evict_t2(pset);
                    }
                };
                ev_naive(&pin);
                if (u1 > M_hbm + 1e-6) ev_naive(nullptr);
            } else if (pol == CLPolicy::ASYM_ANCHOR_2T) {
                auto ev_asym = [&](const std::unordered_set<int>* pset) {
                    while (u1 > M_hbm) {
                        // Read-only peek stale T2-only KV leaf AND coldest HBM checkpoint BEFORE deducting Landlord credits
                        int old_kv = -1; uint64_t kv_bt = UINT64_MAX;
                        for (int k : kv1_leaves) {
                            if ((!pset || !pset->count(k)) && nd[k].ck_sub1 == 0 && nd[k].touch < kv_bt) {
                                kv_bt = nd[k].touch; old_kv = k;
                            }
                        }
                        int vc = -1; double bs = 1e18;
                        for (int x : ck1_set) {
                            if (pset && pset->count(x)) continue;
                            double sc = (nd[x].credit / gamma) * (nd[x].ck2 ? 0.8 : 1.0);
                            if (sc < bs) { bs = sc; vc = x; }
                        }
                        if (old_kv >= 0 && (vc < 0 || nd[old_kv].touch < nd[vc].touch)) {
                            if (!nd[old_kv].kv2 && nd[old_kv].ck_sub_any > 0) {
                                set_kv2(old_kv, true); write_io_ms += kv_w_ms * write_contention; evict_t2(pset);
                            }
                            set_kv1(old_kv, false);
                            continue;
                        }
                        if (vc >= 0) {
                            // Commit Landlord deduction ONLY now
                            for (int x : ck1_set) if (x != vc) nd[x].credit = std::max(0.0, nd[x].credit - bs * gamma);
                            if (!nd[vc].ck2) {
                                ev_ck++;
                                if (nd[vc].hits >= 1) ev_ck_hit++;
                            }
                            double p_emp = std::clamp((double(ev_ck_hit) + 2.0) / (double(ev_ck) + 20.0), 0.005, 0.15);
                            int anc = nearest_durable_anc_depth(vc);
                            double c_ms = double(nd[vc].depth - anc) * ms_per_blk; // marginal value from nearest durable ancestor
                            bool gate_ok = false;
                            if (nd[vc].kind == 3) {
                                gate_ok = (nd[vc].hits >= 1) && (c_ms > ssm_r_ms + ssm_w_ms);
                            } else {
                                bool proven = (nd[vc].seen >= 2 || nd[vc].hits >= 1);
                                double pmin = (c_ms > ssm_r_ms) ? (ssm_w_ms / (c_ms - ssm_r_ms)) : 1e9;
                                gate_ok = (proven && c_ms > ssm_r_ms + ssm_w_ms) || (pmin <= p_emp);
                            }
                            bool admit_t2 = (!nd[vc].ck2) && (gamma + nd[vc].depth <= M_t2) && gate_ok;
                            if (admit_t2) {
                                set_ck2(vc, true); write_io_ms += ssm_w_ms * write_contention;
                                set_ck1(vc, false); evict_t2(pset);
                            } else {
                                set_ck1(vc, false);
                                if (!nd[vc].ck2) reclaim1(true, pset);
                            }
                            continue;
                        }
                        break;
                    }
                };
                ev_asym(&pin);
                if (u1 > M_hbm + 1e-6) ev_asym(nullptr);
            }
        }

        // Hard per-request capacity assertions
        if (u1 > M_hbm + 1e-5 || u2 > M_t2 + 1e-5) {
            std::fprintf(stderr, "FATAL CL CAPACITY VIOLATION: pol=%d u1=%.2f/%.2f u2=%.2f/%.2f\n",
                         int(pol), u1, M_hbm, u2, M_t2);
            std::abort();
        }

        // Event-accurate G/G/1 server step + TRUE CLOSED-LOOP next-turn scheduling!
        double start_s = std::max(ev.arrival_s, server_free_s);
        if (start_s < horizon_s) {
            started_in_window++;
            window_wr_blks += double(kv_wr - kv_wr_before) + gamma * double(ck_wr - ck_wr_before);
        }
        double wait_ms = (start_s - ev.arrival_s) * 1000.0;
        double ttft_ms = wait_ms + prefill_ms;
        double service_s = (prefill_ms + write_io_ms + req.out_tokens * 0.45) / 1000.0;
        double t_done = start_s + service_s;
        server_free_s = t_done;

        ttfts.push_back(ttft_ms);
        if (t_done <= horizon_s) completed_in_window++;

        // Enqueue turn j+1 ONLY after turn j completes under THIS policy + exogenous think time!
        if (ev.turn_idx + 1 < int(sess.turns.size())) {
            double next_arr = t_done + req.think_time_s;
            if (next_arr < horizon_s) {
                pq.push({next_arr, ev.sess_idx, ev.turn_idx + 1});
            }
        }
    }

    std::vector<double> sorted_ttft = ttfts;
    std::sort(sorted_ttft.begin(), sorted_ttft.end());
    CLPolicyResult out;
    out.mean_ttft_ms = std::accumulate(sorted_ttft.begin(), sorted_ttft.end(), 0.0) / std::max<size_t>(1, sorted_ttft.size());
    out.p99_ttft_ms = sorted_ttft.empty() ? 0.0 : sorted_ttft[std::min(sorted_ttft.size() - 1, size_t(sorted_ttft.size() * 0.99))];
    out.completed_tput = completed_in_window / horizon_s;
    out.bhr = 100.0 * hit_blks / std::max(1.0, tot_blks);
    out.logical_wr_blks = double(kv_wr) + gamma * double(ck_wr);
    out.window_logical_wr_blks = window_wr_blks;
    out.reqs_arrived = arrived_in_window;
    out.reqs_started = started_in_window;
    out.reqs_completed = completed_in_window;
    out.overloaded = (out.p99_ttft_ms > 3000.0);
    out.ttfts = std::move(ttfts);
    return out;
}

int main() {
    std::ofstream csv("results/closed_loop_crn.csv");
    csv << "regime,lambda,policy,mean_ttft_ms,mean_seed_p99_ms,pooled_p99_ms,tput_rps,bhr,logical_wr_blks,window_logical_wr_blks,mean_reqs_arrived,mean_reqs_started,mean_reqs_completed,collapse_count,paired_p99_diff_vs_naive_ms,paired_p99_ci95_vs_naive_ms,paired_wins_vs_naive\n";

    std::ofstream pcsv("results/closed_loop_per_seed.csv");
    pcsv << "regime,lambda,seed,policy,mean_ttft_ms,p99_ttft_ms,tput_rps,bhr,logical_wr_blks,window_logical_wr_blks,reqs_arrived,reqs_started,reqs_completed,overloaded\n";

    std::vector<std::pair<std::string, CLPolicy>> pols = {
        {"Align-Fixed",      CLPolicy::ALIGN_FIXED},
        {"Turn-End-Only",    CLPolicy::TURN_END_ONLY},
        {"+Branch-LRU",      CLPolicy::TURN_BRANCH_LRU},
        {"HybridAnchor-APL", CLPolicy::HYBRID_ANCHOR_APL},
        {"2T-Naive-LRU",     CLPolicy::TWOTIER_NAIVE},
        {"AsymAnchor-2T",    CLPolicy::ASYM_ANCHOR_2T}
    };

    const int SEEDS = 20;
    const double T_CRIT_19 = 2.093024; // 95% two-sided t-critical value for df = 19
    const double HBM = 4000.0, T2 = 16000.0, GAMMA = 200.0, HORIZON = 90.0;

    for (bool bursty : {false, true}) {
        std::string reg = bursty ? "Bursty-NHPP" : "Steady-Poisson";
        for (double lam : {0.16, 0.22, 0.28}) {
            std::cout << "\n=== TRUE Closed-Loop 20-Seed CRN [" << reg << ", lambda="
                      << std::fixed << std::setprecision(2) << lam << "] ===\n";
            std::vector<std::vector<ExogSession>> traces(SEEDS);
            for (int s = 0; s < SEEDS; ++s) {
                traces[s] = generate_exogenous_sessions(20261204ULL + s * 1337ULL + (bursty ? 99999 : 0), lam, HORIZON, bursty);
            }

            // Store per-seed results for all policies so we can compute exact paired differences & 95% CIs
            std::vector<std::vector<CLPolicyResult>> all_res(pols.size(), std::vector<CLPolicyResult>(SEEDS));
            for (size_t pi = 0; pi < pols.size(); ++pi) {
                auto [pname, pcode] = pols[pi];
                bool is_2t = (pcode == CLPolicy::TWOTIER_NAIVE || pcode == CLPolicy::ASYM_ANCHOR_2T);
                for (int s = 0; s < SEEDS; ++s) {
                    all_res[pi][s] = simulate_true_closed_loop(traces[s], pcode, HBM, is_2t ? T2 : 0.0, GAMMA, HORIZON);
                    const auto& r = all_res[pi][s];
                    pcsv << reg << "," << std::fixed << std::setprecision(2) << lam << "," << s << "," << pname << ","
                         << std::fixed << std::setprecision(2) << r.mean_ttft_ms << "," << r.p99_ttft_ms << ","
                         << std::setprecision(4) << r.completed_tput << "," << std::setprecision(2) << r.bhr << ","
                         << std::setprecision(0) << r.logical_wr_blks << "," << r.window_logical_wr_blks << ","
                         << r.reqs_arrived << "," << r.reqs_started << ","
                         << r.reqs_completed << "," << (r.overloaded ? 1 : 0) << "\n";
                }
            }

            const size_t NAIVE_IDX = 4;
            for (size_t pi = 0; pi < pols.size(); ++pi) {
                const std::string& pname = pols[pi].first;
                double m_ttft = 0, m_p99 = 0, m_tput = 0, m_bhr = 0, m_lwr = 0, m_wwr = 0;
                double m_arr = 0, m_sta = 0, m_cmp = 0;
                int collapses = 0, wins_vs_naive = 0;
                std::vector<double> pooled, diffs;
                for (int s = 0; s < SEEDS; ++s) {
                    const auto& r = all_res[pi][s];
                    m_ttft += r.mean_ttft_ms;
                    m_p99 += r.p99_ttft_ms;
                    m_tput += r.completed_tput;
                    m_bhr += r.bhr;
                    m_lwr += r.logical_wr_blks;
                    m_wwr += r.window_logical_wr_blks;
                    m_arr += r.reqs_arrived;
                    m_sta += r.reqs_started;
                    m_cmp += r.reqs_completed;
                    if (r.overloaded) collapses++;
                    pooled.insert(pooled.end(), r.ttfts.begin(), r.ttfts.end());
                    double d = r.p99_ttft_ms - all_res[NAIVE_IDX][s].p99_ttft_ms;
                    diffs.push_back(d);
                    if (d < -1e-6) wins_vs_naive++;
                }
                m_ttft /= SEEDS; m_p99 /= SEEDS; m_tput /= SEEDS; m_bhr /= SEEDS; m_lwr /= SEEDS; m_wwr /= SEEDS;
                m_arr /= SEEDS; m_sta /= SEEDS; m_cmp /= SEEDS;
                std::sort(pooled.begin(), pooled.end());
                double pooled_p99 = pooled.empty() ? 0.0 : pooled[std::min(pooled.size() - 1, size_t(pooled.size() * 0.99))];

                double d_mean = std::accumulate(diffs.begin(), diffs.end(), 0.0) / SEEDS;
                double d_var = 0.0;
                for (double d : diffs) d_var += (d - d_mean) * (d - d_mean);
                double d_se = std::sqrt(d_var / (SEEDS * (SEEDS - 1)));
                double d_ci95 = T_CRIT_19 * d_se;

                std::cout << std::left << std::setw(18) << pname
                          << std::right << std::fixed << std::setprecision(1)
                          << " Mean=" << std::setw(6) << m_ttft << "ms"
                          << " SeedP99=" << std::setw(7) << m_p99 << "ms"
                          << " PoolP99=" << std::setw(7) << pooled_p99 << "ms"
                          << " Tput=" << std::setw(5) << std::setprecision(3) << m_tput << "r/s"
                          << " BHR=" << std::setw(5) << std::setprecision(1) << m_bhr << "%"
                          << " LogWr=" << std::setw(6) << std::setprecision(0) << m_lwr
                          << " WinWr=" << std::setw(6) << std::setprecision(0) << m_wwr
                          << " Col=" << collapses << "/" << SEEDS
                          << " dP99=" << std::showpos << std::setprecision(0) << d_mean << "+-" << std::noshowpos << d_ci95 << "ms"
                          << " (wins=" << wins_vs_naive << "/20)\n";

                csv << reg << "," << std::fixed << std::setprecision(2) << lam << "," << pname << ","
                    << std::fixed << std::setprecision(2) << m_ttft << "," << m_p99 << "," << pooled_p99 << ","
                    << std::setprecision(4) << m_tput << "," << std::setprecision(2) << m_bhr << ","
                    << std::setprecision(0) << m_lwr << "," << m_wwr << ","
                    << std::setprecision(1) << m_arr << "," << m_sta << "," << m_cmp << ","
                    << collapses << ","
                    << std::setprecision(2) << d_mean << "," << d_ci95 << "," << wins_vs_naive << "\n";
            }
        }
    }

    // Write-contention service penalty sensitivity sweep at Bursty-NHPP, lambda=0.22
    std::ofstream ccsv("results/closed_loop_contention_sweep.csv");
    ccsv << "write_contention,policy,mean_ttft_ms,mean_seed_p99_ms,pooled_p99_ms,tput_rps,logical_wr_blks,paired_p99_diff_vs_naive_ms,paired_p99_ci95_vs_naive_ms\n";
    std::vector<std::vector<ExogSession>> bursty22(SEEDS);
    for (int s = 0; s < SEEDS; ++s) {
        bursty22[s] = generate_exogenous_sessions(20261204ULL + s * 1337ULL + 99999, 0.22, HORIZON, true);
    }
    for (double wc : {0.0, 0.25, 0.50, 1.00}) {
        std::vector<CLPolicyResult> r_naive(SEEDS), r_asym(SEEDS);
        for (int s = 0; s < SEEDS; ++s) {
            r_naive[s] = simulate_true_closed_loop(bursty22[s], CLPolicy::TWOTIER_NAIVE, HBM, T2, GAMMA, HORIZON, wc);
            r_asym[s]  = simulate_true_closed_loop(bursty22[s], CLPolicy::ASYM_ANCHOR_2T, HBM, T2, GAMMA, HORIZON, wc);
        }
        for (int k = 0; k < 2; ++k) {
            const auto& arr = (k == 0) ? r_naive : r_asym;
            const std::string pn = (k == 0) ? "2T-Naive-LRU" : "AsymAnchor-2T";
            double mt = 0, mp = 0, tput = 0, lwr = 0;
            std::vector<double> pooled, diffs;
            for (int s = 0; s < SEEDS; ++s) {
                mt += arr[s].mean_ttft_ms; mp += arr[s].p99_ttft_ms;
                tput += arr[s].completed_tput; lwr += arr[s].logical_wr_blks;
                pooled.insert(pooled.end(), arr[s].ttfts.begin(), arr[s].ttfts.end());
                diffs.push_back(arr[s].p99_ttft_ms - r_naive[s].p99_ttft_ms);
            }
            mt /= SEEDS; mp /= SEEDS; tput /= SEEDS; lwr /= SEEDS;
            std::sort(pooled.begin(), pooled.end());
            double pp99 = pooled.empty() ? 0.0 : pooled[std::min(pooled.size() - 1, size_t(pooled.size() * 0.99))];
            double dm = std::accumulate(diffs.begin(), diffs.end(), 0.0) / SEEDS;
            double dv = 0.0;
            for (double d : diffs) dv += (d - dm) * (d - dm);
            double dci = T_CRIT_19 * std::sqrt(dv / (SEEDS * (SEEDS - 1)));
            ccsv << std::fixed << std::setprecision(2) << wc << "," << pn << ","
                 << mt << "," << mp << "," << pp99 << ","
                 << std::setprecision(4) << tput << "," << std::setprecision(0) << lwr << ","
                 << std::setprecision(2) << dm << "," << dci << "\n";
        }
    }
    return 0;
}
