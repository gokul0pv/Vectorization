// pal.hpp - GSP1, a colour-index coder for screenshots and flat art, shared by
// the encoder (gsimg/ac_native.cpp pal_put) and the decoder (gsq_view), so
// both run the very same integer code.
//
// Pixels in raster order. Each pixel is one of:
//   - a repeat of a neighbour's colour: the distinct colours of W, N, NE, NW,
//     WW, NN in that order are tried one by one ("is it this one?");
//   - a colour seen before (not among the neighbours): its index in the list
//     of colours in order of first appearance, MSB first;
//   - a new colour: G, R - G, B - G as differences from the left pixel (or the
//     one above), each as a binarised magnitude and a sign.
// Every yes/no decision is a logistic mix of adaptive counters under several
// contexts (gsmix::Model of mix.hpp): the equality pattern of the neighbours,
// their colour ids, how the neighbours themselves were coded, run lengths.
// GSP2 (ver 2) adds a match model: the colour that followed the last place
// with the same 2-D neighbourhood (10 neighbours' ids, else 4) is offered as
// one more candidate, and whether a candidate is that colour (and how long the
// match has held) is a context. Repeated glyphs, rows and icons get cheap.
// Lossy (encoder only, lam > 0): per pixel the option with the least
// squared RGB error + lam * bits, the bits estimated from the live model:
// each neighbour colour, the nearest seen colour, or the exact colour.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "mix.hpp"

namespace gspal {
using gsmix::Model;
using gsmix::Stop;

// Bit-cost estimator (encoder only): nothing is written, the model is not updated.
struct CostIO {
    static constexpr bool DEC = false;
    double bits = 0;
    // The option costs e + lam * (pre + bits). Once that reaches best it cannot win and the
    // rest is not priced (bits is then too low, but the score is still not below best).
    double e = 0, lam = 0, pre = 0, best = 1e300;
    bool lost() const { return e + lam * (pre + bits) >= best; }
    int bit(int p1, int y) {
        bits += gsmix::cost_tab()[size_t(y ? p1 : 4096 - p1)];
        return y;
    }
    uint64_t raw(uint64_t v, int k) { bits += k; return v; }
};

// Forwards to the real coder and counts the bits spent (for per-pixel costs).
template <class IO>
struct Track {
    IO& in;
    double bits = 0;
    static constexpr bool DEC = IO::DEC;
    int bit(int p1, int y) {
        y = in.bit(p1, y);
        bits += gsmix::cost_tab()[size_t(y ? p1 : 4096 - p1)];
        return y;
    }
    uint64_t raw(uint64_t v, int k) { bits += k; return in.raw(v, k); }
};

template <class IO>
bool lost(const IO& io) {
    if constexpr (std::is_same_v<IO, CostIO>) return io.lost();
    else return false;
}

template <class IO>
int cbit(Model& M, IO& io, const uint64_t* ctx, int nin, int mix, int actx, int mix2, int y) {
    Model::Pred P;
    M.predict(P, ctx, nin, mix, actx, mix2);
    y = io.bit(P.p1, IO::DEC ? 0 : y);
    if constexpr (!std::is_same_v<IO, CostIO>) M.update(P, y);
    return y;
}

inline uint64_t hv_more(uint64_t h, int64_t x) { return Model::hash(h ^ uint64_t(x + 0x1000)); }
inline uint64_t hv(std::initializer_list<int64_t> v) {
    uint64_t h = 0x243F6A8885A308D3ULL;
    for (int64_t x : v) h = hv_more(h, x);
    return h;
}

// Signed value: |v| > 0, > 1, ... > 14 under contexts, Exp-Golomb of |v| - 15, sign.
template <class IO>
int64_t code_signed(Model& M, IO& io, int kind, uint64_t c1, uint64_t c2, int64_t v, int mb = 900, int salt = 0) {
    const int64_t a_in = v < 0 ? -v : v;
    int64_t a = 0;
    uint64_t ctx[4];
    for (int j = 0; j < 15; ++j) {
        ctx[0] = hv({100 + salt, kind, j});
        ctx[1] = hv({101 + salt, kind, j, int64_t(c1)});
        ctx[2] = hv({102 + salt, kind, j, int64_t(c2)});
        ctx[3] = hv({103 + salt, kind, j, int64_t(c1), int64_t(c2)});
        const int y = cbit(M, io, ctx, 4, mb + kind * 16 + j, -1, -1, int(a_in > j));
        if (lost(io)) return 0;
        if (!y) break;
        a = j + 1;
    }
    if (a == 15) {
        if (IO::DEC) {
            int n = 0;
            while (io.raw(0, 1) == 0) ++n;
            const uint64_t x = (uint64_t(1) << n) | (n ? io.raw(0, n) : 0);
            a = 15 + int64_t(x) - 1;
        } else {
            const uint64_t x = uint64_t(a_in - 15) + 1;
            int n = 0;
            while ((x >> (n + 1)) != 0) ++n;
            io.raw(0, n);
            io.raw(x, n + 1);
            a = a_in;
        }
    }
    if (!a) return 0;
    ctx[0] = hv({110 + salt, kind});
    ctx[1] = hv({111 + salt, kind, int64_t(c1)});
    const int neg = cbit(M, io, ctx, 2, mb + 60 + kind, -1, -1, int(v < 0));
    return neg ? -a : a;
}

// rgb: H x W x 3 (encoder: the picture in, the decoded picture out; decoder:
// output). id: H x W colour ids (output). lam: 0 = lossless (encoder).
// pcost (optional, H x W, out): bits spent per pixel (encoder, for GSH1's tile choice).
// fade, edge (encoder, lossy): factors on lam for pixels whose original differs from the
// nearer of W / N by 1..6 levels, and by more. An error on a flat pixel is copied on by
// its neighbours, one on an edge is not, so edges can take more. 1, 1: lam everywhere.
// skip (optional, H x W): pixels not coded here (GSH1 hybrid: coded by the
// transform coder); they count as outside the picture and keep id -1.
// stop (encoder, optional): see Stop; checked once per row.
// Returns the number of colours, or -1 if stopped.
template <class IO>
int64_t walk(IO& io_in, int64_t H, int64_t W, uint8_t* rgb, int32_t* id, double lam, int ver = 1,
             const uint8_t* skip = nullptr, float* pcost = nullptr, int near = 0, int rare = 0,
             double fade = 1, double edge = 1, const Stop* stop = nullptr) {
    Track<IO> io{io_in};   // pcost (optional, H x W): bits spent on each pixel
    // ver | 16 (GSP6/GSP7 = GSP2/GSP3 + near byte + blend symbol): after the neighbours,
    // a pixel may take A + alpha/16 (B - A), alpha 1..15, of a pair of the first 4
    // distinct candidate colours, with no residual (anti-aliased edges over fades)
    const bool bsym = (ver & 16) != 0;
    ver &= 15;
    constexpr int BL = 99;   // encoder "want": the blend symbol
    std::vector<uint8_t> bal(bsym ? size_t(H * W) : 0, 0);   // alpha of blend-coded pixels, else 0
    std::unordered_map<uint32_t, int32_t> dmap;              // decoder: packed rgb -> first id (bsym)
    // near > 0 (GSP4/GSP5): a new colour may be snapped to multiples of Q (per-colour flag);
    // rare (encoder): only colours with at most this many pixels in the picture (0: any)
    const int64_t Q = 2 * int64_t(near) + 1;
    auto clamp8 = [](int64_t v) { return int(v < 0 ? 0 : v > 255 ? 255 : v); };
    std::vector<uint16_t> cnt(!IO::DEC && near > 0 && rare > 0 ? size_t(1) << 24 : 0, 0);
    for (int64_t j = 0; !cnt.empty() && j < H * W; ++j) {
        if (skip && skip[j]) continue;
        uint16_t& c = cnt[size_t(rgb[j * 3]) << 16 | size_t(rgb[j * 3 + 1]) << 8 | rgb[j * 3 + 2]];
        if (c < 65535) ++c;
    }
    std::vector<uint8_t> crs(size_t(H * W), 0);   // 1: this pixel's new colour was snapped
    int last_coarse = 0;
    const double lam0 = lam;   // lam: this pixel's
    const bool by_class = !IO::DEC && lam0 > 0 && (fade != 1 || edge != 1);
    const std::vector<uint8_t> org(rgb, rgb + (by_class ? H * W * 3 : 0));   // rgb turns into the decoded picture
    auto step_to = [&](int64_t i, int64_t j) {   // largest channel difference in the original
        int d = 0;
        for (int k = 0; k < 3; ++k) d = std::max(d, std::abs(int(org[size_t(i * 3 + k)]) - int(org[size_t(j * 3 + k)])));
        return d;
    };
    Model M;
    const bool v2 = ver >= 2;   // GSP2+: match model; GSP3: MED prediction of new colours
    const int SEEN = v2 ? 7 : 6, NEW = v2 ? 8 : 7, OUT = v2 ? 9 : 8, HB = v2 ? 10 : 9;   // "how" codes
    const int MS = v2 ? 1200 : 1000, MI = v2 ? 1230 : 1030, MN = v2 ? 1100 : 900;     // weight-set bases
    constexpr int TB = 20;                       // match tables: 2^TB positions
    std::vector<int32_t> tl(v2 ? size_t(1) << TB : 0, -1), ts(v2 ? size_t(1) << TB : 0, -1);
    int mlen = 0;
    std::vector<std::array<uint8_t, 3>> cols;
    std::vector<int32_t> lookup;                 // packed rgb -> id + 1 (encoder)
    if (!IO::DEC) lookup.assign(size_t(1) << 24, 0);
    // lossy encoder: colour ids bucketed on a 32^3 grid (8 levels per cell) so the
    // nearest seen colour is an exact shell search, not a scan of every colour
    constexpr int GS = 3, GN = 256 >> GS;
    std::vector<std::vector<int32_t>> grid(!IO::DEC && lam > 0 ? size_t(GN * GN * GN) : 0);
    auto gcell = [&](int r, int g, int b) { return size_t(((r >> GS) * GN + (g >> GS)) * GN + (b >> GS)); };
    std::vector<uint8_t> how(size_t(H * W), 0);  // 0..5 neighbour j, 6 seen, 7 new
    std::vector<int32_t> run(size_t(H * W), 0);  // pixels to the left with the same id
    auto at = [&](int64_t y, int64_t x) -> int32_t { return (y < 0 || x < 0 || x >= W) ? -1 : id[y * W + x]; };
    auto hw = [&](int64_t y, int64_t x) -> int { return (y < 0 || x < 0 || x >= W) ? OUT : how[size_t(y * W + x)]; };
    auto err = [&](const uint8_t* p, int32_t c) {
        int64_t e = 0;
        for (int k = 0; k < 3; ++k) { const int64_t d = int64_t(p[k]) - cols[size_t(c)][size_t(k)]; e += d * d; }
        return e;
    };
    int64_t sse = 0;   // squared error so far (only with stop)
    // Speed only: repeated surroundings give the same hashes, so they are kept.
    std::array<int32_t, 10> around;   // the ids that the next lines were made from
    around.fill(-2);
    uint64_t hl = 0, hs = 0;
    int32_t near6[6] = {};
    int nnear = 0, p6 = 0, pred[3] = {}, act[3] = {};
    int lg = 0;                       // bits of an index: 2^lg >= number of colours
    struct Cand {                     // "is it neighbour k?": everything its contexts use, and their counters
        std::array<int32_t, 7> ids;
        uint64_t rest = ~uint64_t(0);
        uint32_t* c[9];
    };
    constexpr int CB = 11;
    std::vector<Cand> found(size_t(1) << CB);
    uint64_t index_pre[6] = {};       // index(): hashes of {30..35, lg}
    int index_lg = -1;
    for (int64_t y = 0; y < H; ++y) {
        if (stop && stop->passed(sse)) return -1;
        for (int64_t x = 0; x < W; ++x) {
            const int64_t i = y * W + x;
            uint8_t* px = rgb + i * 3;
            const double bits0 = io.bits;
            if (skip && skip[i]) {
                id[i] = -1;
                how[size_t(i)] = uint8_t(OUT);
                mlen = 0;
                continue;
            }
            const int32_t w = at(y, x - 1), n = at(y - 1, x), ne = at(y - 1, x + 1), nw = at(y - 1, x - 1),
                          ww = at(y, x - 2), nn = at(y - 2, x);
            const std::array<int32_t, 10> ar = {w, ww, nw, n, ne, nn, at(y - 2, x + 1), at(y - 1, x - 2), at(y - 1, x + 2), at(y - 2, x - 1)};
            if (ar != around) {
                around = ar;
                nnear = 0;   // the distinct colours around
                for (int32_t c : {w, n, ne, nw, ww, nn}) {
                    if (c < 0) continue;
                    bool dup = false;
                    for (int k = 0; k < nnear; ++k) dup |= near6[k] == c;
                    if (!dup) near6[nnear++] = c;
                }
                p6 = 0;
                const int32_t pr[6][2] = {{w, n}, {w, nw}, {w, ne}, {n, nw}, {n, ne}, {nw, ne}};
                for (int k = 0; k < 6; ++k) p6 |= int(pr[k][0] >= 0 && pr[k][0] == pr[k][1]) << k;
                if (v2) {
                    hl = hv({200, w, ww, nw, n, ne, nn, ar[6], ar[7], ar[8], ar[9]}) >> (64 - TB);
                    hs = hv({201, w, nw, n, ne}) >> (64 - TB);
                }
                const int32_t pc = w >= 0 ? w : n;
                for (int c = 0; c < 3; ++c) {   // new-colour prediction and local activity per channel
                    pred[c] = pc >= 0 ? cols[size_t(pc)][size_t(c)] : 128;
                    act[c] = 0;
                    if (ver >= 3 && w >= 0 && n >= 0 && nw >= 0) {   // GSP3: MED of W, N, NW (as LOCO-I)
                        const int a = cols[size_t(w)][size_t(c)], b = cols[size_t(n)][size_t(c)], d = cols[size_t(nw)][size_t(c)];
                        pred[c] = int(gsmix::med(a, b, d));
                        const int g = std::abs(a - d) + std::abs(b - d);
                        act[c] = g == 0 ? 0 : g < 4 ? 1 : g < 12 ? 2 : g < 32 ? 3 : g < 96 ? 4 : 5;
                    }
                }
            }
            int32_t cand[7];
            int nc = nnear;
            std::copy(near6, near6 + 6, cand);
            const int hW = hw(y, x - 1), hN = hw(y - 1, x), hNE = hw(y - 1, x + 1), hNW = hw(y - 1, x - 1);
            const int rW = x > 0 ? std::min(run[size_t(i - 1)], 15) : 0;
            const int rN = y > 0 ? std::min(run[size_t(i - W)], 15) : 0;
            int32_t m = -1;   // match model (GSP2)
            if (v2) {
                const int32_t pl = tl[size_t(hl)], ps = ts[size_t(hs)];
                m = pl >= 0 ? id[pl] : ps >= 0 ? id[ps] : -1;
                bool dup = m < 0;
                for (int k = 0; k < nc; ++k) dup |= cand[k] == m;
                if (!dup) cand[nc++] = m;
            }
            const int ml = std::min(mlen, 7);
            const int64_t ns = int64_t(cols.size());
            while ((int64_t(1) << lg) < ns) ++lg;   // ns never falls
            const int pr0 = pred[0], pg = pred[1], pb = pred[2];

            // the three kinds of decision, as functions of the IO (real or cost estimate)
            const std::array<int32_t, 7> ids = {w, n, ne, nw, ww, nn, m};   // they set cand, nc and p6
            const uint64_t rest0 = uint64_t(((((((hW * 16 + hN) * 16 + hNE) * 16 + hNW) * 16 + rW) * 16 + rN) * 8 + ml) * 8);
            const uint64_t slot0 = uint64_t(uint32_t(w)) * 0x9E3779B1u + uint64_t(uint32_t(n)) * 0x85EBCA77u +
                                   uint64_t(uint32_t(nw)) * 0xC2B2AE3Du + uint64_t(uint32_t(ne)) * 0x27D4EB2Fu;
            auto cand_pred = [&](int k, Model::Pred& P) {   // "is it neighbour k?" (pure)
                const int mix = k * 64 + p6, mix2 = 384 + (k * HB + hW) * HB + hN;
                const uint64_t rest = rest0 + uint64_t(k);
                Cand& F = found[size_t(((slot0 + rest) * 0x9E3779B97F4A7C15ULL) >> (64 - CB))];
                if (F.rest != rest || F.ids != ids) {
                    F.rest = rest;
                    F.ids = ids;
                    uint64_t ctx[9];
                    const int32_t ck = cand[k];
                    ctx[0] = hv({1, k, p6});
                    ctx[1] = hv({2, k, p6, hW, hN});
                    ctx[2] = hv({3, k, w, n, ne});
                    ctx[3] = v2 ? hv({4, k, int(ck == m), ml, nc, int(m == w)}) : hv({4, k, ck, nc});
                    ctx[4] = hv({5, k, w, nw, n, ne, ww, nn});
                    ctx[5] = hv({6, k, rW, p6 & 7});
                    ctx[6] = hv({7, k, hN, hNE, hW, hNW});
                    ctx[7] = hv({8, k, ck, w});
                    ctx[8] = hv({9, k, rN, p6, hNE});
                    M.find(F.c, ctx, 9);
                }
                std::copy(F.c, F.c + 9, P.c);
                M.predict_found(P, 9, mix, k < 6 ? mix : -1, mix2);
            };
            Model::Pred first;         // cand_pred(0), if the encoder's choice below made it (the
            bool has_first = false;    // model does not change between that and the coding)
            auto cands = [&](auto& io2, int want) {
                using IO2 = std::decay_t<decltype(io2)>;
                for (int k = 0; k < nc; ++k) {
                    Model::Pred P;
                    if (k == 0 && has_first) P = first;
                    else cand_pred(k, P);
                    const int y = io2.bit(P.p1, IO2::DEC ? 0 : int(want == k));
                    if constexpr (!std::is_same_v<IO2, CostIO>) M.update(P, y);
                    if (y) return k;
                }
                return -1;
            };
            auto seen_bit = [&](auto& io2, int y1) {
                uint64_t ctx[4] = {hv({20, nc, p6}), hv({21, hW, hN, nc}), hv({22, lg}), hv({23, w, n})};
                return cbit(M, io2, ctx, 4, MS + std::min(nc, 7), -1, MS + 10 + std::min(hW, 9), y1);
            };
            auto index = [&](auto& io2, int32_t target) {
                int64_t v = 0;
                uint64_t ctx[6];
                if (index_lg != lg) {
                    index_lg = lg;
                    for (int j = 0; j < 6; ++j) index_pre[j] = hv({30 + j, lg});
                }
                for (int b = lg - 1; b >= 0; --b) {   // MSB first; node = the prefix so far
                    const int64_t node = (int64_t(1) << (lg - 1 - b)) | (v >> (b + 1));
                    for (int j = 0; j < 6; ++j) ctx[j] = hv_more(index_pre[j], node);   // hv({30 + j, lg, node, ...})
                    ctx[1] = hv_more(ctx[1], w);
                    ctx[2] = hv_more(ctx[2], n);
                    ctx[3] = hv_more(hv_more(ctx[3], w), n);
                    ctx[4] = hv_more(ctx[4], ne);
                    ctx[5] = hv_more(ctx[5], hW);
                    const int depth = std::min(lg - 1 - b, 15);
                    const int bit = cbit(M, io2, ctx, 6, MI + depth, -1, MI + 20 + depth, int((target >> b) & 1));
                    v |= int64_t(bit) << b;
                    if (lost(io2)) break;
                }
                return int32_t(v);
            };
            // GSP3 blend prediction: A + alpha / 16 * (B - A) for a pair of the first 4
            // distinct neighbour colours (anti-aliased edges are such blends)
            const int c4 = ver >= 3 ? std::min(nc, 4) : 0, npair = c4 * (c4 - 1) / 2;
            auto pair_of = [&](int k, int& a, int& b) {
                for (int u = 0, t = 0; u < c4; ++u)
                    for (int v = u + 1; v < c4; ++v, ++t)
                        if (t == k) { a = cand[u]; b = cand[v]; return; }
            };
            auto blend = [&](int k, int al, int* out) {
                int a, b;
                pair_of(k, a, b);
                for (int c = 0; c < 3; ++c)
                    out[c] = (cols[size_t(a)][size_t(c)] * (16 - al) + cols[size_t(b)][size_t(c)] * al + 8) >> 4;
            };
            // encoder: the pair and alpha whose blend is nearest (L1), as k * 17 + alpha; -1 none
            auto best_blend = [&](const uint8_t* p) {
                int bk = -1, be = 1 << 30;
                for (int k = 0; k < npair; ++k)
                    for (int al = 0; al <= 16; ++al) {
                        int q[3];
                        blend(k, al, q);
                        const int e = std::abs(p[0] - q[0]) + std::abs(p[1] - q[1]) + std::abs(p[2] - q[2]);
                        if (e < be) { be = e; bk = k * 17 + al; }
                    }
                return bk;
            };
            // bm: -1 = MED / W prediction, else k * 17 + alpha (encoder; the decoder reads it)
            // cz (near > 0, GSP4/GSP5): 1 = the colour snapped to the grid of multiples of
            // Q = 2 near + 1 (the encoder's choice; a coded flag), 0 = exact. A snapped colour
            // depends only on the original, so a repeated colour keeps one id.
            const int cW = x > 0 ? crs[size_t(i - 1)] : 2, cN = y > 0 ? crs[size_t(i - W)] : 2;
            auto newcol = [&](auto& io2, const uint8_t* p, int bm, int cz) {
                const bool v3 = ver >= 3;
                int P[3] = {pr0, pg, pb}, salt = 0, mb = MN;
                int coarse = 0;
                if (near > 0) {
                    uint64_t cx[3] = {hv({70, act[1]}), hv({71, hW, hN}), hv({72, cW, cN})};
                    coarse = cbit(M, io2, cx, 3, 1450, -1, 1451 + std::min(hW, 9), cz);
                }
                last_coarse = coarse;
                if (npair > 0) {
                    uint64_t ctx[3] = {hv({60, npair}), hv({61, npair, hW, hN}), hv({62, act[1]})};
                    const int use = cbit(M, io2, ctx, 3, 1400, -1, 1401 + std::min(hW, 9), int(bm >= 0));
                    if (use) {
                        int k = 0;
                        for (; k < npair - 1; ++k) {   // which pair: unary
                            uint64_t c2[2] = {hv({63, k, npair}), hv({64, k, npair, hW})};
                            if (cbit(M, io2, c2, 2, 1420 + k, -1, -1, int(bm / 17 == k))) break;
                        }
                        int al = 0;
                        for (int b = 4; b >= 0; --b) {   // alpha 0..16: 5 bits, MSB first
                            const int node = (1 << (4 - b)) | (al >> (b + 1));
                            uint64_t c3[3] = {hv({65, node}), hv({66, node, k}), hv({67, node, npair})};
                            al |= cbit(M, io2, c3, 3, 1430 + (4 - b), -1, -1, int(((bm % 17) >> b) & 1)) << b;
                        }
                        blend(k, std::min(al, 16), P);
                        salt = 1000;
                        mb = 1300;
                    }
                }
                if (coarse) {   // grid indices: (v + near) / Q, value = index * Q (clamped)
                    const int64_t i0 = (P[0] + near) / Q, i1 = (P[1] + near) / Q, i2 = (P[2] + near) / Q;
                    int64_t kg = IO::DEC ? 0 : (p[1] + near) / Q - i1;
                    kg = code_signed(M, io2, 0, uint64_t(act[1] * 16 + std::min(hW, 15)), uint64_t(nc), kg, mb, salt + 500);
                    const uint64_t ag = uint64_t(std::min<int64_t>(kg < 0 ? -kg : kg, 31));
                    int64_t kr = IO::DEC ? 0 : (p[0] + near) / Q - i0 - kg;
                    kr = code_signed(M, io2, 1, ag, uint64_t(act[0] * 2 + (kg < 0)), kr, mb, salt + 500);
                    int64_t kb = IO::DEC ? 0 : (p[2] + near) / Q - i2 - kg;
                    const uint64_t ar = uint64_t(std::min<int64_t>(kr < 0 ? -kr : kr, 31));
                    kb = code_signed(M, io2, 2, ag, ar * 8 + uint64_t(act[2]), kb, mb, salt + 500);
                    return std::array<uint8_t, 3>{uint8_t(clamp8((i0 + kg + kr) * Q)), uint8_t(clamp8((i1 + kg) * Q)),
                                                  uint8_t(clamp8((i2 + kg + kb) * Q))};
                }
                int64_t dg = IO::DEC ? 0 : int64_t(p[1]) - P[1];
                dg = code_signed(M, io2, 0, uint64_t(v3 ? act[1] * 16 + std::min(hW, 15) : hW), uint64_t(nc), dg, mb, salt);
                const uint64_t ag = uint64_t(std::min<int64_t>(dg < 0 ? -dg : dg, 31));
                int64_t dr = IO::DEC ? 0 : (int64_t(p[0]) - P[0]) - dg;
                dr = code_signed(M, io2, 1, ag, v3 ? uint64_t(act[0] * 2 + (dg < 0)) : uint64_t(dg < 0), dr, mb, salt);
                int64_t db = IO::DEC ? 0 : (int64_t(p[2]) - P[2]) - dg;
                const uint64_t ar = uint64_t(std::min<int64_t>(dr < 0 ? -dr : dr, 31));
                db = code_signed(M, io2, 2, ag, v3 ? ar * 8 + uint64_t(act[2]) : ar, db, mb, salt);
                return std::array<uint8_t, 3>{uint8_t(P[0] + dr + dg), uint8_t(P[1] + dg), uint8_t(P[2] + db + dg)};
            };
            // encoder: MED or the best blend, whichever the model codes in fewer bits
            auto pick_mode = [&](const uint8_t* p, int cz) {
                const int bb = npair > 0 ? best_blend(p) : -1;
                if (bb < 0) return -1;
                CostIO c0, c1;
                newcol(c0, p, -1, cz);
                c1.lam = 1;
                c1.best = c0.bits;
                newcol(c1, p, bb, cz);
                return c1.bits < c0.bits ? bb : -1;
            };
            // blend symbol (bsym): bm = k * 16 + alpha, k the pair of the first 4 distinct candidates
            const int b4 = bsym ? std::min(nc, 4) : 0, nbp = b4 * (b4 - 1) / 2;
            const int blW = bsym && x > 0 ? bal[size_t(i - 1)] : 0, blN = bsym && y > 0 ? bal[size_t(i - W)] : 0;
            auto bcol = [&](int k, int al) {
                int a = -1, b = -1;
                for (int u = 0, t = 0; u < b4; ++u)
                    for (int v = u + 1; v < b4; ++v, ++t)
                        if (t == k) { a = cand[u]; b = cand[v]; }
                std::array<uint8_t, 3> q;
                for (int c = 0; c < 3; ++c)
                    q[size_t(c)] = uint8_t((cols[size_t(a)][size_t(c)] * (16 - al) + cols[size_t(b)][size_t(c)] * al + 8) >> 4);
                return q;
            };
            auto blend_bit = [&](auto& io2, int y1) {
                uint64_t ctx[4] = {hv({80, nbp, p6}), hv({81, hW, hN, int(blW > 0), int(blN > 0)}), hv({82, nc, ml}), hv({83, w, n})};
                return cbit(M, io2, ctx, 4, 1470 + nbp, -1, 1480 + int(blW > 0) * 2 + int(blN > 0), y1);
            };
            auto blend_sym = [&](auto& io2, int bm) {   // pair (unary), alpha - 1 (4 bits MSB first)
                int k = 0;
                for (; k < nbp - 1; ++k) {
                    uint64_t c2[3] = {hv({84, k, nbp}), hv({85, k, nbp, hW}), hv({86, k, int(blW > 0), int(blN > 0)})};
                    if (cbit(M, io2, c2, 3, 1490 + k, -1, -1, int(bm / 16 == k))) break;
                }
                int a = 0;
                for (int b = 3; b >= 0; --b) {
                    const int node = (1 << (3 - b)) | (a >> (b + 1));
                    uint64_t c3[4] = {hv({87, node}), hv({88, node, k, nbp}), hv({89, node, blW}), hv({90, node, blN})};
                    a |= cbit(M, io2, c3, 4, 1500 + (3 - b), -1, 1510 + (3 - b), int((((bm % 16) - 1) >> b) & 1)) << b;
                }
                return k * 16 + std::min(a + 1, 15);
            };
            // encoder: the pair and alpha with the least squared error (be), or -1
            auto best_bsym = [&](const uint8_t* p, int64_t& be) {
                int bm = -1;
                be = INT64_MAX;
                for (int k = 0; k < nbp; ++k)
                    for (int al = 1; al <= 15; ++al) {
                        const std::array<uint8_t, 3> q = bcol(k, al);
                        int64_t e = 0;
                        for (int c = 0; c < 3; ++c) { const int64_t d = int64_t(p[c]) - q[size_t(c)]; e += d * d; }
                        if (e < be) { be = e; bm = k * 16 + al; }
                    }
                return bm;
            };
            int want_bm = -1;

            // encoder: what to code
            int want = -1;           // neighbour k, or 6 seen / 7 new
            int want_cz = 0;         // new colour: snapped (near > 0)
            int32_t target = -1;     // id for "seen"
            if (!IO::DEC) {
                const uint32_t key = uint32_t(px[0]) << 16 | uint32_t(px[1]) << 8 | px[2];
                const int32_t exact = lookup[key] - 1;
                for (int k = 0; k < nc && want < 0; ++k)
                    if (cand[k] == exact) want = k;
                if (want < 0) {
                    want = exact >= 0 ? SEEN : NEW;
                    target = exact;
                }
                if (lam == 0 && nbp > 0 && want >= SEEN) {   // lossless: an exact blend, if it codes cheaper
                    int64_t be;
                    const int bm = best_bsym(px, be);
                    if (be == 0) {
                        CostIO cb, co;
                        blend_bit(cb, 1);
                        blend_sym(cb, bm);
                        blend_bit(co, 0);
                        if (want == SEEN) {
                            seen_bit(co, 1);
                            index(co, target);
                        } else {
                            if (ns > 0) seen_bit(co, 0);
                            newcol(co, px, pick_mode(px, 0), 0);
                        }
                        if (cb.bits < co.bits) { want = BL; want_bm = bm; }
                    }
                }
                if (by_class) {
                    const int d = std::min(x > 0 ? step_to(i, i - 1) : 999, y > 0 ? step_to(i, i - W) : 999);
                    lam = lam0 * (d == 0 ? 1.0 : d <= 6 ? fade : edge);
                }
                if (lam > 0) {   // rate-distortion choice among the options
                    double best = 1e300;
                    int bw = want;
                    int32_t bt = target;
                    // one prediction per neighbour (CostIO never updates the model, so
                    // "is it k" costs the "no"s before k plus "yes" at k, summed in order)
                    double pre = 0;   // bits of "no" for the neighbours before k
                    // every later option pays pre too, so once that alone reaches the best
                    // score none of them can win (flat areas: after the first neighbour)
                    auto open = [&] { return lam * pre < best; };
                    for (int k = 0; k < nc && open(); ++k) {
                        Model::Pred P;
                        cand_pred(k, P);
                        if (k == 0) { first = P; has_first = true; }
                        const double j = double(err(px, cand[k])) + lam * (pre + gsmix::cost_tab()[size_t(P.p1)]);
                        if (j < best) { best = j; bw = k; bt = -1; }
                        pre += gsmix::cost_tab()[size_t(4096 - P.p1)];
                    }
                    if (nbp > 0 && open()) {   // blend symbol; seen and new then pay its "no"
                        int64_t be;
                        const int bm = best_bsym(px, be);
                        CostIO cb{0, double(be), lam, pre, best}, cn;
                        if (!cb.lost()) blend_bit(cb, 1);
                        if (!cb.lost()) blend_sym(cb, bm);
                        const double j = double(be) + lam * (pre + cb.bits);
                        if (j < best) { best = j; bw = BL; bt = -1; want_bm = bm; }
                        blend_bit(cn, 0);
                        pre += cn.bits;
                    }
                    if (ns > 0 && open()) {   // nearest seen colour that is not a neighbour's
                        int32_t s = -1;
                        int64_t se = INT64_MAX;
                        // exact: shells of grid cells around px until no unvisited cell can
                        // hold a colour as near (ties go to the lower id, as a full scan would)
                        auto try_col = [&](int32_t c) {
                            for (int k = 0; k < nc; ++k)
                                if (cand[k] == c) return;
                            const int64_t e = err(px, c);
                            if (e < se || (e == se && c < s)) { se = e; s = c; }
                        };
                        const int c0[3] = {px[0] >> GS, px[1] >> GS, px[2] >> GS};
                        int64_t work = 0;   // cells looked at; past ns a plain scan is cheaper
                        for (int r = 0;; ++r) {
                            for (int a = std::max(c0[0] - r, 0); a <= std::min(c0[0] + r, GN - 1); ++a)
                                for (int b = std::max(c0[1] - r, 0); b <= std::min(c0[1] + r, GN - 1); ++b) {
                                    const bool face = std::abs(a - c0[0]) == r || std::abs(b - c0[1]) == r;
                                    const int step = (face || r == 0) ? 1 : 2 * r;   // inside: only d = c0 -+ r
                                    for (int d = c0[2] - r; d <= c0[2] + r; d += step) {
                                        if (d < 0 || d >= GN) continue;
                                        ++work;
                                        for (int32_t c : grid[size_t((a * GN + b) * GN + d)]) try_col(c);
                                    }
                                }
                            // nearest a colour outside the visited box can be
                            int64_t gap = INT64_MAX;
                            for (int k = 0; k < 3; ++k) {
                                if (c0[k] - r > 0) gap = std::min<int64_t>(gap, px[k] - ((c0[k] - r) << GS) + 1);
                                if (c0[k] + r < GN - 1) gap = std::min<int64_t>(gap, ((c0[k] + r + 1) << GS) - px[k]);
                            }
                            if (gap == INT64_MAX || (s >= 0 && se < gap * gap)) break;
                            if (work > ns) {   // sparse colours: finish with a full scan (same answer)
                                for (int32_t c = 0; c < int32_t(ns); ++c) try_col(c);
                                break;
                            }
                        }
                        if (s >= 0) {
                            CostIO ce{0, double(se), lam, pre, best};
                            if (!ce.lost()) seen_bit(ce, 1);
                            if (!ce.lost()) index(ce, s);
                            const double j = double(se) + lam * (pre + ce.bits);
                            if (j < best) { best = j; bw = SEEN; bt = s; }
                        }
                    }
                    if (want == NEW && open()) {
                        // near > 0: exact, or snapped if the colour is rare in the picture
                        // (a frequent colour is copied many times; its error would be too)
                        const uint32_t key = uint32_t(px[0]) << 16 | uint32_t(px[1]) << 8 | px[2];
                        const int ncz = near > 0 && (rare <= 0 || cnt[key] <= rare) ? 2 : 1;
                        for (int cz = 0; cz < ncz; ++cz) {
                            CostIO ce{0, 0, lam, pre, best};
                            if (ns > 0) seen_bit(ce, 0);
                            if (ce.lost()) continue;
                            const std::array<uint8_t, 3> c = newcol(ce, px, pick_mode(px, cz), cz);
                            int64_t e = 0;
                            for (int k = 0; k < 3; ++k) e += (int64_t(px[k]) - c[size_t(k)]) * (int64_t(px[k]) - c[size_t(k)]);
                            const double j = double(e) + lam * (pre + ce.bits);
                            if (j < best) { best = j; bw = NEW; bt = -1; want_cz = cz; }
                        }
                    }
                    want = bw;
                    target = bt;
                }
            }
            int32_t cid;
            const int got = cands(io, want);
            if (got >= 0) {
                cid = cand[got];
                how[size_t(i)] = uint8_t(got);
            } else if (nbp > 0 && blend_bit(io, int(want == BL))) {
                const int bm = blend_sym(io, want_bm);
                const std::array<uint8_t, 3> c = bcol(bm / 16, bm % 16);
                const uint32_t key = uint32_t(c[0]) << 16 | uint32_t(c[1]) << 8 | c[2];
                if (IO::DEC) {
                    const auto it = dmap.find(key);
                    cid = it == dmap.end() ? -1 : it->second;
                } else {
                    cid = lookup[key] - 1;
                }
                if (cid < 0) {
                    cid = int32_t(cols.size());
                    cols.push_back(c);
                    if (IO::DEC) dmap.emplace(key, cid);
                    else {
                        lookup[key] = cid + 1;
                        if (!grid.empty()) grid[gcell(c[0], c[1], c[2])].push_back(cid);
                    }
                }
                how[size_t(i)] = uint8_t(NEW);
                bal[size_t(i)] = uint8_t(bm % 16);
            } else if (ns > 0 && seen_bit(io, int(want == SEEN))) {
                cid = index(io, target);
                how[size_t(i)] = uint8_t(SEEN);
            } else {
                const std::array<uint8_t, 3> c = newcol(io, px, IO::DEC ? -1 : pick_mode(px, want_cz), want_cz);
                crs[size_t(i)] = uint8_t(last_coarse);
                cid = int32_t(cols.size());
                cols.push_back(c);
                if (!IO::DEC) {
                    const uint32_t key = uint32_t(c[0]) << 16 | uint32_t(c[1]) << 8 | c[2];
                    if (!lookup[key]) lookup[key] = cid + 1;
                    if (!grid.empty()) grid[gcell(c[0], c[1], c[2])].push_back(cid);
                } else if (bsym) {
                    dmap.emplace(uint32_t(c[0]) << 16 | uint32_t(c[1]) << 8 | c[2], cid);
                }
                how[size_t(i)] = uint8_t(NEW);
            }
            id[i] = cid;
            if (pcost) pcost[i] = float(io.bits - bits0);
            if (v2) {
                mlen = (m >= 0 && m == cid) ? mlen + 1 : 0;
                tl[size_t(hl)] = int32_t(i);
                ts[size_t(hs)] = int32_t(i);
            }
            run[size_t(i)] = (w == cid) ? (x > 0 ? run[size_t(i - 1)] + 1 : 0) : 0;
            if (stop) sse += err(px, cid);
            for (int k = 0; k < 3; ++k) px[k] = cols[size_t(cid)][size_t(k)];   // the decoded colour
        }
    }
    return int64_t(cols.size());
}
}  // namespace gspal
