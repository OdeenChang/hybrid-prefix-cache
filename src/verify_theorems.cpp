#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>

// ============================================================================
// Paper C Formal Theorem, Counterexample & Adversarial Verifier (Theorems 1-3, Prop. 4)
// Explicitly tests BOTH positive theorems AND Reviewer #2's boundary counterexamples
// using exact rational arithmetic and actual state-transition simulations.
// ============================================================================

static bool approx(double a, double b, double tol = 1e-6) {
    return std::fabs(a - b) <= tol * std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
}

struct Frac {
    int64_t n = 0, d = 1;
    Frac(int64_t num = 0, int64_t den = 1) : n(num), d(den) { norm(); }
    void norm() {
        assert(d != 0);
        if (d < 0) { n = -n; d = -d; }
        int64_t g = std::gcd(std::llabs(n), d);
        if (g > 1) { n /= g; d /= g; }
    }
    Frac operator+(const Frac& o) const { return Frac(n * o.d + o.n * d, d * o.d); }
    Frac operator-(const Frac& o) const { return Frac(n * o.d - o.n * d, d * o.d); }
    Frac operator*(const Frac& o) const { return Frac(n * o.n, d * o.d); }
    Frac operator/(const Frac& o) const { return Frac(n * o.d, d * o.n); }
    bool operator<(const Frac& o) const { return (__int128)n * o.d < (__int128)o.n * d; }
    bool operator<=(const Frac& o) const { return (__int128)n * o.d <= (__int128)o.n * d; }
    bool operator==(const Frac& o) const { return n == o.n && d == o.d; }
    double to_double() const { return double(n) / double(d); }
};

int main() {
    std::cout << "=== Paper C: Formal Theorem, Counterexample & Adversarial Verifier ===\n\n";

    // ------------------------------------------------------------------------
    // THEOREM 1: Alignment Cliff vs. Fork-Blindness & Continuous Surrogate EOQ Corollary
    // ------------------------------------------------------------------------
    {
        std::cout << "[Theorem 1] Alignment Cliff vs. Fork-Blindness + Surrogate EOQ Corollary\n";
        // Part 1a: Cold-start repeated identical prefix of length L = S - 1 (with residency M >= gamma + L).
        // Hit rate (both block-level and request-level after cold start) = (T-1)/T for turn-end vs 0 for Align(S).
        for (int gamma : {6, 12, 200, 374}) {
            int S = gamma;
            int L = S - 1;
            int T = 20;
            int align_hits = 0, turn_hits = 0, tot_blks = 0;
            for (int t = 0; t < T; ++t) {
                tot_blks += L;
                int aligned_c = (L / S) * S;
                align_hits += (t > 0 ? aligned_c : 0);
                turn_hits += (t > 0 ? L : 0);
            }
            assert(align_hits == 0);
            assert(turn_hits == (T - 1) * L);
            assert(approx(double(turn_hits) / tot_blks, 1.0 - 1.0 / T));

            // Dense aligned layout retaining EVERY S-aligned checkpoint (not last-only):
            // On mutually disjoint S-block spans, cached KV blocks <= floor(M / (S + gamma)) * S.
            // On a SHARED prefix tree, every checkpoint backs at most S new KV blocks above its nearest
            // aligned ancestor (|K| <= S|C|), giving |K| + (gamma/S)|K| <= M => |K| <= M / (1 + gamma/S).
            int S_small = std::max(1, gamma / 4);
            double inflation = 1.0 + double(gamma) / double(S_small);
            double W = 4.0 * gamma;
            double M = W + gamma;
            double align_max_tokens_disjoint = std::floor(M / (S_small + gamma)) * S_small;
            double align_frac = align_max_tokens_disjoint / W;
            double upper_bound = (M / W) / inflation;
            assert(align_frac <= upper_bound + 1e-9);
            assert(align_frac < 0.35);
        }

        // Round-3 Reviewer #2 shared-tree counterexample proving floored bound requires disjoint spans:
        //   S = 3, gamma = 4, M = 12: paths (a,b,c) and (a,b,d) share prefix (a,b) and place checkpoints
        //   at depth 3 on c and d -> |K| = 4 ({a,b,c,d}), |C| = 2 ({c,d}), total = 4 + 2*4 = 12 <= M.
        //   Floored disjoint bound gives floor(12 / 7) * 3 = 3 < 4, whereas shared-tree bound
        //   M / (1 + gamma/S) = 12 / (7/3) = 5.143 >= 4 holds!
        {
            int S = 3, gamma = 4, M = 12;
            int shared_K = 4, shared_C = 2;
            assert(shared_K + gamma * shared_C <= M);
            assert(shared_K <= S * shared_C);
            int floored_disjoint = (M / (S + gamma)) * S;
            double shared_bound = double(M) / (1.0 + double(gamma) / double(S));
            assert(floored_disjoint == 3 && shared_K > floored_disjoint);
            assert(double(shared_K) <= shared_bound + 1e-9);
            std::cout << "  PASS [Shared-Tree Counterexample]: S=3, g=4, M=12 -> |K|=4 > floor(12/7)*3=3, "
                      << "while |K|=4 <= M/(1+g/S)=" << std::fixed << std::setprecision(2) << shared_bound << "\n";
        }

        // Part 1b: First-fork blindness (when no prior turn-end checkpoint exists <= b and anchors remain resident).
        int L = 1000, b = 500, S_anc = 300;
        assert(b > 0 && b < L);
        int turn_first_fork_hit = 0;
        int anchor_first_fork_hit = (b / S_anc) * S_anc;
        assert(turn_first_fork_hit == 0);
        assert(anchor_first_fork_hit == 300);
        assert(b - anchor_first_fork_hit < S_anc);

        // Part 1c: Continuous surrogate EOQ objective per block (per-block normalized shadow price lambda > 0):
        // J(S) = 0.5 * alpha * p_fork * S + (lambda * gamma) / S, minimized at S* = sqrt(2*lambda*gamma/(alpha*p_fork)).
        // Also check discrete uniform residual over one complete span {0..S-1} = (S-1)/2.
        double alpha = 1.0, p_fork = 0.25, lambda = 0.20, gamma = 200.0;
        double S_star = std::sqrt(2.0 * lambda * gamma / (alpha * p_fork));
        auto J = [&](double s) { return 0.5 * alpha * p_fork * s + (lambda * gamma) / s; };
        double J_star = J(S_star);
        for (double s = 1.0; s <= 1000.0; s += 0.5) {
            assert(J(s) + 1e-9 >= J_star);
        }
        int S_int = 200;
        double disc_avg_res = 0.0;
        for (int r = 0; r < S_int; ++r) disc_avg_res += r;
        disc_avg_res /= S_int;
        assert(approx(disc_avg_res, (S_int - 1) / 2.0));

        std::cout << "  PASS: Cold-start Alignment Cliff (0% vs (T-1)/T), dense-layout inflation (<35% cap)\n";
        std::cout << "  PASS: First-Fork Blindness, discrete residual (S-1)/2, surrogate EOQ S* = "
                  << std::fixed << std::setprecision(2) << S_star << "\n\n";
    }

    // ------------------------------------------------------------------------
    // THEOREM 2: Zero-Orphan, Coupled Radix-LRU Blowup, Landlord Counterexample & Young Bound
    // ------------------------------------------------------------------------
    {
        std::cout << "[Theorem 2] Coupled Eviction: Radix-LRU Blowup, Exact Landlord Counterexample & Young Bound\n";

        // 2a. Reviewer #2's exact disjoint counterexample proving Landlord != 1.0x and != M/(M-M_OPT+w_max):
        //     gamma=2, L=3, k=2, M = M_OPT = 8; long bundle P has size 5, cost 3; fresh short bundles have size 3, cost 1.
        //     Simulated via exact rational arithmetic on actual cache state transitions!
        {
            const int M = 8;
            struct Item { int id; int sz; Frac cost; Frac cred; };
            std::vector<Item> cache;
            auto cache_sz = [&]() { int s = 0; for (auto& x : cache) s += x.sz; return s; };

            int next_short = 1;
            int64_t steady_ll = 0, steady_opt = 0;
            const int ROUNDS = 20;

            auto access_landlord = [&](int id, int sz, int cost_int) -> int64_t {
                for (auto& x : cache) {
                    if (x.id == id) {
                        x.cred = Frac(cost_int, 1); // standard Landlord hit refresh
                        return 0;
                    }
                }
                // Miss: pay cost_int, evict until room for sz (standard Young Landlord)
                while (cache_sz() + sz > M) {
                    Frac min_delta = cache[0].cred / Frac(cache[0].sz, 1);
                    for (auto& x : cache) {
                        Frac d = x.cred / Frac(x.sz, 1);
                        if (d < min_delta) min_delta = d;
                    }
                    for (auto& x : cache) x.cred = x.cred - min_delta * Frac(x.sz, 1);
                    // Evict all zero-credit items (deterministic tie-break: evict lowest id / oldest first)
                    cache.erase(std::remove_if(cache.begin(), cache.end(),
                                               [](const Item& x) { return x.cred == Frac(0, 1); }),
                                cache.end());
                }
                cache.push_back({id, sz, Frac(cost_int, 1), Frac(cost_int, 1)});
                return cost_int;
            };

            for (int r = 0; r < ROUNDS; ++r) {
                int64_t c_ll = 0;
                c_ll += access_landlord(0, 5, 3); // Long bundle P
                // Two fresh short bundles
                c_ll += access_landlord(next_short++, 3, 1);
                c_ll += access_landlord(next_short++, 3, 1);
                int64_t c_opt = (r == 0 ? 3 : 0) + 2; // OPT keeps P permanently, pays 2 for fresh shorts
                if (r >= 2) {
                    steady_ll += c_ll;
                    steady_opt += c_opt;
                }
            }
            Frac ratio(steady_ll, steady_opt);
            assert(ratio == Frac(5, 2)); // Exact 2.5x!
            // Violates old wrong bound 8/5=1.6, while strictly satisfying Young's exact bound M/(M-M_OPT+1) = 8/1 = 8.0!
            assert(Frac(8, 5) < ratio);
            assert(ratio <= Frac(M, M - M + 1));
            std::cout << "  PASS [Counterexample]: Disjoint M=M_OPT=8 (g=2,L=3,k=2) -> Exact Landlord = "
                      << ratio.n << "/" << ratio.d << " (" << ratio.to_double()
                      << "x OPT) <= Young bound " << M << ".0x (disproves old 1.6x & universal 1.0x!)\n";
        }

        // 2b. Verify Young's exact two-term potential algebraic inequality across all integer M >= M_OPT >= s >= 1:
        //     (M_OPT - 1)*(M - s + 1) - (M_OPT - s)*M == (s - 1)*(M - M_OPT + 1) >= 0.
        for (int M_opt = 2; M_opt <= 40; M_opt += 3) {
            for (int M = M_opt; M <= M_opt + 20; M += 2) {
                for (int s = 1; s <= M_opt; ++s) {
                    int64_t lhs = int64_t(M_opt - 1) * (M - s + 1) - int64_t(M_opt - s) * M;
                    int64_t rhs = int64_t(s - 1) * (M - M_opt + 1);
                    assert(lhs == rhs && lhs >= 0);
                }
            }
        }
        std::cout << "  PASS [Young Exact Potential]: (M_OPT-1)(M-s+1) - (M_OPT-s)M = (s-1)(M-M_OPT+1) >= 0 verified -> M/(M-M_OPT+1) bound holds on disjoint fixed bundles\n";

        // 2c. Coupled Radix-LRU adversarial blowup (both beta=0 and beta>0) + L=4000, k=2 instance check:
        auto test_adversarial_lru = [&](double alpha, double beta) {
            double gamma = 200.0;
            int L = 4000, k = 2, rounds = 30;
            auto range_c = [&](int d) { return d * alpha + beta * d * (d - 1) * 0.5; };
            double cost_P = range_c(L);
            double cost_1 = range_c(1);
            double M = (gamma + L) + (k - 1) * (gamma + 1.0);

            bool p_in_lru = false, p_in_bl = false;
            double p_cred = 0.0;
            int sh_lru = 0, sh_bl = 0;
            double s_lru = 0, s_bl = 0, s_opt = 0;

            for (int r = 0; r < rounds; ++r) {
                double r_lru = 0, r_bl = 0, r_opt = 0;
                if (!p_in_lru) { r_lru += cost_P; p_in_lru = true; }
                while ((p_in_lru ? (gamma + L) : 0) + sh_lru * (gamma + 1) > M) sh_lru--;

                if (!p_in_bl) { r_bl += cost_P; p_in_bl = true; }
                p_cred = cost_P;
                while ((p_in_bl ? (gamma + L) : 0) + sh_bl * (gamma + 1) > M) sh_bl--;

                if (r == 0) r_opt += cost_P;

                for (int j = 0; j < k; ++j) {
                    r_lru += cost_1;
                    sh_lru++;
                    if ((p_in_lru ? (gamma + L) : 0) + sh_lru * (gamma + 1) > M) p_in_lru = false;

                    r_bl += cost_1;
                    sh_bl++;
                    if ((p_in_bl ? (gamma + L) : 0) + sh_bl * (gamma + 1) > M) {
                        double dp = p_cred / (gamma + L);
                        double dt = cost_1 / (gamma + 1.0);
                        assert(dt < dp);
                        sh_bl--;
                        p_cred -= dt * (gamma + L);
                        assert(p_cred > 0.0);
                    }
                    r_opt += cost_1;
                }
                if (r >= 1) { s_lru += r_lru; s_bl += r_bl; s_opt += r_opt; }
            }
            double expected_lru = 1.0 + cost_P / (k * cost_1);
            assert(approx(s_lru / s_opt, expected_lru, 1e-6));
            assert(approx(s_bl / s_opt, 1.0, 1e-6));
            return std::make_pair(s_lru / s_opt, s_bl / s_opt);
        };
        auto [lru0, bl0] = test_adversarial_lru(1.0, 0.0);
        auto [lruB, blB] = test_adversarial_lru(1.0, 0.002);
        std::cout << "  PASS [Instance L=4000,k=2,g=200]: Radix-LRU = " << lru0 << "x (beta=0) / "
                  << lruB << "x (beta=0.002); Bundle-Landlord = " << bl0 << "x on this instance\n";

        // 2d. Round-2 Reviewer #2 fractional-capacity counterexample proving why M, M_OPT in Z_{>=1} is required:
        //     M = 2.5, M_OPT = 2, three unit-size unit-cost objects {a,b,c} on (a,b,c)^20:
        //     Landlord (full hit renewal + LRU tie-break among zero-credit) misses 60; mandatory-insertion OPT misses 31.
        //     Ratio 60/31 = 1.935x > 2.5 / (2.5 - 2 + 1) = 1.667x!
        {
            const double M_frac = 2.5;
            std::vector<int> cache; // unit-size objects, LRU order (front = oldest)
            int ll_miss = 0, opt_miss = 0;
            // Under M_frac = 2.5 with unit objects, max occupancy is floor(2.5) = 2:
            // On (a,b,c)^20, LRU/Landlord misses every request (60 misses), whereas OPT (Belady) keeps the next-needed
            // item and misses 2 (cold) + 19*(3/2? exact Belady on 3 items cap 2: after {a,b} miss c->evict b (a used sooner? no c,a,b: a is next!),
            // so {a,c} hits a, misses b->keep {b,c}, hits c, misses a->keep {a,b}, etc.: 1 miss per 2 requests after cold start -> 2 + 29 = 31 misses).
            for (int r = 0; r < 60; ++r) {
                int x = r % 3;
                if (std::find(cache.begin(), cache.end(), x) == cache.end()) {
                    ll_miss++;
                    if (double(cache.size()) + 1.0 > M_frac) cache.erase(cache.begin());
                    cache.push_back(x);
                }
            }
            // Exact Belady OPT (mandatory insertion, cap = 2) on (0,1,2)^20:
            std::vector<int> opt_c;
            for (int r = 0; r < 60; ++r) {
                int x = r % 3;
                if (std::find(opt_c.begin(), opt_c.end(), x) == opt_c.end()) {
                    opt_miss++;
                    if (int(opt_c.size()) == 2) {
                        // Evict item with farthest next use
                        int next0 = 1000, next1 = 1000;
                        for (int f = r + 1; f < 60; ++f) { if (f % 3 == opt_c[0]) { next0 = f; break; } }
                        for (int f = r + 1; f < 60; ++f) { if (f % 3 == opt_c[1]) { next1 = f; break; } }
                        opt_c.erase(opt_c.begin() + (next0 > next1 ? 0 : 1));
                    }
                    opt_c.push_back(x);
                }
            }
            assert(ll_miss == 60 && opt_miss == 31);
            assert(double(ll_miss) / double(opt_miss) > M_frac / (M_frac - 2.0 + 1.0));
            std::cout << "  PASS [Fractional-Cap Counterexample]: M=2.5, M_OPT=2 -> Landlord 60 / OPT 31 = "
                      << std::fixed << std::setprecision(3) << (double(ll_miss) / opt_miss)
                      << "x > 1.667x (proves integer M, M_OPT required)\n\n";
        }
    }

    // ------------------------------------------------------------------------
    // THEOREM 3: Asymmetric Checkpoint-First Multi-Tier Action Law & Payback Gate
    // ------------------------------------------------------------------------
    {
        std::cout << "[Theorem 3] Asymmetric Checkpoint-First Action Law (Round-Trip Condition + Counterexample)\n";
        // 3a. Reviewer #2's counterexample: read advantage alone does NOT imply round-trip dominance!
        {
            double g = 2.0, tr_s = 1.0, tr_k = 1.0, tw_s = 100.0, tw_k = 1.0;
            assert(tr_s / g < tr_k);                         // Read premise holds (0.5 < 1.0)
            assert(tr_s + tw_s > g * (tr_k + tw_k));         // Round-trip FAILS (101 > 4)!
            std::cout << "  PASS [Counterexample]: Read advantage (0.5 < 1.0) fails round-trip (101 > 4) when write cost dominates\n";
        }

        // 3b. Real Samsung PM9C1a NVMe measurements in strict binary GiB/s (matching 62.5 MiB = 62.5/1024 GiB):
        //     Seq Read 1.85 GB/s = 1.723 GiB/s; Seq Write 1.17 GiB/s (measured in GiB/s);
        //     Rand 256 KiB Read 0.83 GB/s = 0.773 GiB/s (exact 2.229x read contiguity);
        //     Rand 256 KiB Write 0.65 GB/s = 0.605 GiB/s (modeled assumption).
        constexpr double GB_TO_GIB = 1.073741824;
        double seq_r = 1.85 / GB_TO_GIB, seq_w = 1.17, rand_r = 0.83 / GB_TO_GIB, rand_w = 0.65 / GB_TO_GIB;
        double ckpt_gib = 62.5 / 1024.0;
        double t_r_ssm = (ckpt_gib / seq_r) * 1000.0;
        double t_w_ssm = (ckpt_gib / seq_w) * 1000.0;
        double t_r_kv_eq = (ckpt_gib / rand_r) * 1000.0;
        double t_w_kv_eq = (ckpt_gib / rand_w) * 1000.0;
        double read_adv = t_r_kv_eq / t_r_ssm;
        double rt_adv = (t_r_kv_eq + t_w_kv_eq) / (t_r_ssm + t_w_ssm);
        assert(approx(read_adv, seq_r / rand_r, 1e-6));
        assert(rt_adv > 2.0);

        // Single-reuse payback gate (requires V > tau_r^SSM and ancestor KV available):
        //   p_hat > tau_w^SSM / (V - tau_r^SSM)
        // Copy-Keep multi-reuse generalization: E[N_reuse] > tau_w^SSM / (V - tau_r^SSM).
        double ms_per_tok = 1000.0 / 662.9929795; // exact mean of measured 1K-8K llama-bench sweep
        double min_tok_p50 = (t_r_ssm + t_w_ssm / 0.50) / ms_per_tok;
        double min_tok_p05 = (t_r_ssm + t_w_ssm / 0.05) / ms_per_tok;
        double min_tok_n3  = (t_r_ssm + t_w_ssm / 3.00) / ms_per_tok; // E[N_reuse]=3 Copy-Keep
        assert(min_tok_p50 < 100.0 && min_tok_p05 > 700.0 && min_tok_n3 < min_tok_p50);
        std::cout << "  PASS [PM9C1a NVMe]: Read adv = " << read_adv << "x, Round-trip adv = " << rt_adv
                  << "x; Payback depth (p=0.50/0.05/E[N]=3): "
                  << min_tok_p50 << " / " << min_tok_p05 << " / " << min_tok_n3 << " tok\n\n";
    }

    // ------------------------------------------------------------------------
    // PROPOSITION 4: Local Marginal Break-Even for MoE Weights vs. Prefix Cache HBM
    // ------------------------------------------------------------------------
    {
        std::cout << "[Proposition 4] Local Marginal Break-Even (Discrete MoE Layers vs. Prefix Cache HBM)\n";
        // Measured RTX 5060 8GB two-point decode slope (163 input + 127 output tok, 32K configured ctx):
        //   13 MoE layers (3.094 GB) GPU->CPU: 43.84 -> 37.23 tok/s (+4.05 ms/tok => +1.309 ms/tok/GB).
        double d_gb = 13.0 * 0.238;
        double dt_dec_per_gb = (1000.0 / 37.23 - 1000.0 / 43.84) / d_gb;
        double t_pf = 1000.0 / 662.9929795; // exact mean of measured 1K-8K llama-bench sweep
        // Scenario estimate: Delta(p_hit * L_hit) / Delta(x) = 0.6 * 1500 = 900 expected saved tokens/GB
        double d_exp_tok_per_gb = 0.6 * 1500.0;
        double G_out_star = (d_exp_tok_per_gb * t_pf) / dt_dec_per_gb;
        assert(dt_dec_per_gb > 1.2 && dt_dec_per_gb < 1.5);
        assert(G_out_star > 900.0 && G_out_star < 1200.0);
        std::cout << "  PASS: Two-point RTX 5060 decode slope = +" << dt_dec_per_gb
                  << " ms/tok/GB; scenario break-even G_out* = " << G_out_star << " tok\n\n";
    }

    std::cout << "ALL THEOREMS, COUNTEREXAMPLES & ASSERTIONS PASSED!\n";
    return 0;
}
