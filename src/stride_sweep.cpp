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

// Fast stride sweep for Figure 1(b): vLLM-Align stride S in {25, 50, 100, 150, 200, 300, 400, 600}
// vs Turn-LRU vs HybridAnchor-APL on freeinference-15k & chutes-15k (gamma=200, HBM=32768).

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
struct LcpBlockEntry { uint64_t block_id; int64_t next_access_delta; };
#pragma pack(pop)

class ZstdStreamReader {
public:
    explicit ZstdStreamReader(const std::string& path) {
        fp_ = std::fopen(path.c_str(), "rb");
        dstream_ = ZSTD_createDStream(); ZSTD_initDStream(dstream_);
        in_buf_.resize(1 << 18); out_buf_.resize(1 << 20); in_ = {in_buf_.data(), 0, 0};
    }
    ~ZstdStreamReader() { if (dstream_) ZSTD_freeDStream(dstream_); if (fp_) std::fclose(fp_); }
    bool read_exact(void* dst, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(dst); size_t rem = n;
        while (rem > 0) {
            if (out_pos_ < out_len_) { size_t t = std::min(out_len_ - out_pos_, rem); std::memcpy(p, out_buf_.data() + out_pos_, t); p += t; out_pos_ += t; rem -= t; continue; }
            out_pos_ = out_len_ = 0;
            while (out_len_ == 0) {
                if (in_.pos == in_.size) { size_t rd = std::fread(in_buf_.data(), 1, in_buf_.size(), fp_); if (!rd) return false; in_ = {in_buf_.data(), rd, 0}; }
                ZSTD_outBuffer out = {out_buf_.data(), out_buf_.size(), 0};
                if (ZSTD_isError(ZSTD_decompressStream(dstream_, &out, &in_))) std::exit(1);
                out_len_ = out.pos;
            }
        }
        return true;
    }
private:
    FILE* fp_ = nullptr; ZSTD_DStream* dstream_ = nullptr;
    std::vector<uint8_t> in_buf_, out_buf_; ZSTD_inBuffer in_{}; size_t out_pos_ = 0, out_len_ = 0;
};

struct Req { std::vector<uint64_t> blocks; };
std::vector<Req> load_sample(const std::string& path, size_t nmax) {
    ZstdStreamReader rd(path); LcpHeader h{}; rd.read_exact(&h, sizeof(h));
    std::vector<Req> out; out.reserve(nmax); std::vector<LcpBlockEntry> buf;
    for (size_t i = 0; i < std::min<size_t>(h.n_req, nmax); ++i) {
        LcpReqRecord rr{}; if (!rd.read_exact(&rr, sizeof(rr))) break;
        buf.resize(rr.n_blocks); if (rr.n_blocks && !rd.read_exact(buf.data(), rr.n_blocks * sizeof(LcpBlockEntry))) break;
        if (!rr.n_blocks) continue;
        Req r; r.blocks.reserve(rr.n_blocks);
        for (uint32_t j = 0; j < rr.n_blocks; ++j) r.blocks.push_back(buf[j].block_id + 1);
        out.push_back(std::move(r));
    }
    return out;
}

double run_align_stride(const std::vector<Req>& reqs, int S, double M, double gamma) {
    struct N { int p = -1, kc = 0, cs = 0; bool kv = false, ck = false; uint64_t t = 0; std::unordered_map<uint64_t, int> ch; };
    std::vector<N> nd(1); nd[0].kv = true; nd[0].ck = true;
    double used = 0, tot_c = 0, sav_c = 0; uint64_t tick = 0;
    std::unordered_set<int> cks, kv_l;
    auto rc = [](int a, int b) { double n = b - a; return n > 0 ? n + 0.002 * n * (a + b - 1) * 0.5 : 0.0; };
    auto set_kv = [&](int id, bool on) {
        if (nd[id].kv == on) return;
        nd[id].kv = on; used += (on ? 1 : -1);
        if (on) { if (!nd[id].kc) kv_l.insert(id); if (nd[id].p >= 0) { if (!nd[nd[id].p].kc) kv_l.erase(nd[id].p); nd[nd[id].p].kc++; } }
        else { kv_l.erase(id); if (nd[id].p >= 0) { nd[nd[id].p].kc--; if (nd[id].p > 0 && nd[nd[id].p].kv && !nd[nd[id].p].kc) kv_l.insert(nd[id].p); } }
    };
    auto set_ck = [&](int id, bool on) {
        if (nd[id].ck == on) return;
        nd[id].ck = on; used += (on ? gamma : -gamma);
        if (on) cks.insert(id); else cks.erase(id);
        int d = on ? 1 : -1;
        for (int c = id; c > 0; c = nd[c].p) nd[c].cs += d;
    };
    for (const auto& r : reqs) {
        tick++; int L = int(r.blocks.size()); tot_c += rc(0, L);
        std::vector<int> path; path.reserve(L);
        int cur = 0, hk = 0, bc = 0; bool ok = true;
        for (int i = 0; i < L; ++i) {
            auto it = nd[cur].ch.find(r.blocks[i]);
            int nx = (it == nd[cur].ch.end()) ? (int(nd.size())) : it->second;
            if (it == nd[cur].ch.end()) { nd[cur].ch[r.blocks[i]] = nx; N tn; tn.p = cur; nd.push_back(std::move(tn)); }
            cur = nx; path.push_back(cur);
            if (ok && nd[cur].kv) hk = i + 1; else ok = false;
            if (hk == i + 1 && nd[cur].ck) bc = i + 1;
        }
        sav_c += rc(0, bc);
        int ma = (L / S) * S;
        if (ma > 0 && ma + (ma / S) * gamma <= M) {
            for (int i = 0; i < ma; ++i) {
                set_kv(path[i], true); nd[path[i]].t = tick;
                if ((i + 1) % S == 0) set_ck(path[i], true);
            }
        }
        std::unordered_set<int> pin(path.begin(), path.end());
        while (used > M && !cks.empty()) {
            int v = -1; uint64_t bt = UINT64_MAX;
            for (int x : cks) if (!pin.count(x) && nd[x].t < bt) { bt = nd[x].t; v = x; }
            if (v < 0) break;
            set_ck(v, false);
            for (int c = v; c > 0 && nd[c].kv && !nd[c].kc && !nd[c].cs && !pin.count(c); c = nd[c].p) set_kv(c, false);
        }
    }
    return 100.0 * sav_c / tot_c;
}

int main() {
    std::string ddir = "/home/odeen/01-projects/prefix-cache-theory/data/";
    auto fi = load_sample(ddir + "freeinference.lcp.zst", 15000);
    auto ch = load_sample(ddir + "chutes.lcp.zst", 15000);
    std::ofstream out("/home/odeen/01-projects/hybrid-prefix-cache/results/stride_sweep.csv");
    out << "stride,freeinference_csr,chutes_csr\n";
    for (int S : {25, 50, 100, 150, 200, 300, 400, 600, 800}) {
        double fi_csr = run_align_stride(fi, S, 32768.0, 200.0);
        double ch_csr = run_align_stride(ch, S, 32768.0, 200.0);
        std::cout << "S=" << std::setw(4) << S << " | freeinference=" << std::fixed << std::setprecision(2) << fi_csr << "% | chutes=" << ch_csr << "%\n";
        out << S << "," << fi_csr << "," << ch_csr << "\n";
    }
    return 0;
}
