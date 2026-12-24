// tree_enc.hpp - encoder-only parts of gsimg/tree.py and resid.py that were numpy:
// forward DCTs, the partition cost, and the decoded picture with deblocking.
// The Python decoder keeps its numpy version, so each decode checks picture().
// The DCT matrices (n x n) and the zigzag orders come from Python (Tab), so both
// use the very same doubles.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace treeenc {
struct Tab {              // of one size n
    const double* D;      // DCT matrix, row = frequency
    const int64_t* zz;    // zigzag position -> v * n + u
    const int64_t* band;  // zigzag position -> 0..3
};
inline int index_of(int n) { return n == 4 ? 0 : n == 8 ? 1 : n == 16 ? 2 : 3; }   // the order of the tables

template <int L, size_t... I>
inline void weighted(const double* c, const double (*r)[L], double* o, std::index_sequence<I...>) {
    for (int x = 0; x < L; ++x) o[x] = ((c[I] * r[I][x]) + ...);
}
// The N-point DCT of the L columns of r (destroyed): rows 0, S, 2 S, ... of o. D is the
// L x L matrix; its rows are even or odd, so sums and differences halve the work each time.
template <int L, int N, int S>
inline void columns(const double* D, double (*r)[L], double (*o)[L]) {
    if constexpr (N == 1) {
        for (int x = 0; x < L; ++x) o[0][x] = D[0] * r[0][x];
    } else {
        constexpr int H = N / 2;
        double odd[H][L];
        for (int i = 0; i < H; ++i)
            for (int x = 0; x < L; ++x) {
                const double a = r[i][x], b = r[N - 1 - i][x];
                r[i][x] = a + b;
                odd[i][x] = a - b;
            }
        for (int k = 0; k < H; ++k) weighted<L>(D + (2 * k + 1) * S * L, odd, o[(2 * k + 1) * S], std::make_index_sequence<H>());
        columns<L, H, 2 * S>(D, r, o);
    }
}
// The same DCT with the roundings of numpy's D @ x @ D.T on a Mac (Accelerate): whole and
// half levels are common (flat areas at step 5), and the last bit decides which way they
// round, so this keeps the files of before. Each sum runs over k upwards; split: even and
// odd k apart, then added.
inline double fused(double a, double b, double c) {
#if defined(__aarch64__) || defined(__FMA__)
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}
template <int L, int K, int Step>
inline double chain(const double* c, const double (*r)[L], int x) {
    if constexpr (K < Step) return c[K] * r[K][x];
    else return fused(c[K], r[K][x], chain<L, K - Step, Step>(c, r, x));
}
template <int n, bool Split>
inline void product(const double* D, const double (*r)[n], double (*o)[n]) {
    for (int k = 0; k < n; ++k)
        for (int x = 0; x < n; ++x)
            if constexpr (Split) o[k][x] = chain<n, n - 2, 2>(D + k * n, r, x) + chain<n, n - 1, 2>(D + k * n, r, x);
            else o[k][x] = chain<n, n - 1, 1>(D + k * n, r, x);
}

// c[u * n + v] (transposed) of the n x n block at x; false if the block is all zero.
// Exact: with product, else with columns, which is faster.
template <int n, bool Exact>
bool forward(const double* D, const double* x, int64_t stride, double* c) {
    double a[n][n], b[n][n];
    bool some = false;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) a[i][j] = x[i * stride + j];
    for (int i = 0; i < n && !some; ++i)
        for (int j = 0; j < n; ++j) some |= a[i][j] != 0;
    if (!some) return false;
    if constexpr (Exact) product<n, n <= 8>(D, a, b);
    else columns<n, n, 1>(D, a, b);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) a[j][i] = b[i][j];
    double (*o)[n] = reinterpret_cast<double (*)[n]>(c);
    if constexpr (Exact) product<n, n == 4>(D, a, o);
    else columns<n, n, 1>(D, a, o);
    return true;
}
template <bool Exact>
bool forward(int n, const double* D, const double* x, int64_t stride, double* c) {
    return n == 4 ? forward<4, Exact>(D, x, stride, c) : n == 8 ? forward<8, Exact>(D, x, stride, c)
         : n == 16 ? forward<16, Exact>(D, x, stride, c) : forward<32, Exact>(D, x, stride, c);
}
// zz for the transposed coefficients of forward().
inline std::vector<int> turned(const Tab& t, int n) {
    std::vector<int> z(size_t(n * n));
    for (int k = 0; k < n * n; ++k) z[size_t(k)] = int(t.zz[k] % n * n + t.zz[k] / n);
    return z;
}

// Leaves in coding order (tree.leaves): f(cy, cx, n).
template <class F>
void node(const int32_t* size, int64_t bw, int cs, int64_t y, int64_t x, int n, F& f) {
    if (n == cs || size[y * bw + x] == n) return f(y, x, n);
    const int64_t h = n / 2 / cs;
    for (int q = 0; q < 4; ++q) node(size, bw, cs, y + (q >> 1) * h, x + (q & 1) * h, n / 2, f);
}
template <class F>
void leaves(const int32_t* size, int64_t bh, int64_t bw, int cs, F f) {
    for (int64_t y = 0; y < bh; y += 32 / cs)
        for (int64_t x = 0; x < bw; x += 32 / cs) node(size, bw, cs, y, x, 32, f);
}

// Adaptive code length of the levels of one block (sizes m, those of the left and upper
// block l and u), as tree._est_bits describes it. seen: 36 contexts x (15 + escape, total),
// as 1 + inc * count and 16 + inc * count. The logarithm is taken of the product of the
// probabilities. end: from there on, m, l and u are 0.
struct Counts {
    double c[36][17];
    void reset() {
        for (auto& r : c) {
            std::fill(r, r + 16, 1.0);
            r[16] = 16.0;
        }
    }
};
inline double code_length(Counts& C, const int32_t* m, const int32_t* l, const int32_t* u, const int64_t* band, int nn, int end,
                          const int* band_end, double inc) {
    double bits = 0, p = 1;
    int nz = 0;
    auto flush = [&] {
        if (p < 1e-200) {
            bits -= std::log2(p);
            p = 1;
        }
    };
    for (int i = 0; i < end; ++i) {
        const int32_t v = m[i], lu = std::min(l[i] + u[i], 2);
        double* r = C.c[(band[i] * 3 + nz) * 3 + lu];
        double& s = r[std::min(v, 15)];
        p *= s / r[16];
        s += inc;
        r[16] += inc;
        flush();
        if (v) {
            ++bits;
            if (v >= 15) {
                ++bits;
                for (int32_t x = (v - 14) >> 1; x; x >>= 1) bits += 2;
            }
            if (nz < 2) ++nz;
        }
    }
    for (int i = end; i < nn;) {   // zeros in one context per band, four at a time
        const int b = int(band[i]), stop = band_end[b];
        double* r = C.c[(b * 3 + nz) * 3];
        double s = r[0], t = r[16];
        for (; i + 4 <= stop; i += 4) {   // s (s + inc) (s + 2 inc) (s + 3 inc)
            const double a = s * (s + 3 * inc), d = t * (t + 3 * inc), k = 2 * inc * inc;
            p *= a * (a + k) / (d * (d + k));
            s += 4 * inc;
            t += 4 * inc;
            flush();
        }
        for (; i < stop; ++i) {
            p *= s / t;
            s += inc;
            t += inc;
            flush();
        }
        r[0] = s;
        r[16] = t;
    }
    return bits - std::log2(p);
}

// Partition cost of one channel at one block size: for the blocks of x (H x W, multiples of
// n), the squared error e and, for each DC mode (dcs: prediction on or off), the bits
// (modes x blocks). Strips of a picture come from top to bottom with the same Cost.
struct Cost {
    int n, nn;
    int64_t bw;
    Tab t;
    std::vector<int> zz, dcs;
    int band_end[4];
    std::vector<Counts> counts;            // per mode
    struct Row {
        std::vector<int32_t> m, pdc;       // sizes of the levels (bw x nn), of the coded DC (modes x bw)
        std::vector<int64_t> dc;           // DC levels with their sign
        std::vector<int> end;              // after the last AC level that is not 0 (at least 1)
    } cur, up;                             // up: zeros above the picture
    std::vector<int32_t> zero;
    bool first = true;
    Cost(const Tab& t_, int n_, int64_t W, const int32_t* modes, int nmodes)
        : n(n_), nn(n_ * n_), bw(W / n_), t(t_), zz(turned(t_, n_)), dcs(modes, modes + nmodes), counts(size_t(nmodes)),
          zero(size_t(nn)) {
        for (auto& c : counts) c.reset();
        for (int k = 0; k < nn; ++k) band_end[t.band[k]] = k + 1;
        cur.m.resize(size_t(bw * nn));
        cur.pdc.resize(size_t(bw * nmodes));
        cur.dc.resize(size_t(bw));
        cur.end.assign(size_t(bw), 1);
        up = cur;
    }
    // Levels of one block into cur; returns the squared error.
    double quantise(const double* x, int64_t W, int64_t b, double step, double deadzone) {
        double c[1024], err = 0;
        int32_t q[1024];
        int32_t* m = cur.m.data() + b * nn;
        int end = 1;
        const bool some = forward<false>(n, t.D, x, W, c);
        if (some) {
            const bool neg = c[0] < 0;
            for (int i = 0; i < nn; ++i) {
                const double a = std::fabs(c[i]);
                q[i] = int32_t(a / step + 0.5 - deadzone);
                c[i] = a - q[i] * step;
            }
            for (int i = 0; i < nn; ++i) err += c[i] * c[i];
            for (int k = 0; k < nn; ++k) m[k] = q[zz[size_t(k)]];
            for (end = nn; end > 1 && !m[end - 1];) --end;
            cur.dc[size_t(b)] = neg ? -m[0] : m[0];
        } else {
            std::fill(m, m + nn, 0);
            cur.dc[size_t(b)] = 0;
        }
        cur.end[size_t(b)] = end;
        return err;
    }
    int64_t predicted(int64_t b) const {   // MED of the DC levels (tree._med_dc)
        if (first) return b ? cur.dc[size_t(b - 1)] : 0;
        const int64_t U = up.dc[size_t(b)];
        if (!b) return U;
        const int64_t L = cur.dc[size_t(b - 1)], UL = up.dc[size_t(b - 1)], lo = std::min(L, U), hi = std::max(L, U);
        return UL >= hi ? lo : UL <= lo ? hi : L + U - UL;
    }
    void strip(const double* x, int64_t H, int64_t W, double step, double deadzone, double inc, double* e, double* bits) {
        const int64_t rows = H / n;
        for (int64_t y = 0; y < rows; ++y) {
            for (int64_t b = 0; b < bw; ++b) e[y * bw + b] = quantise(x + y * n * W + b * n, W, b, step, deadzone);
            for (size_t d = 0; d < dcs.size(); ++d) {
                int32_t* pdc = cur.pdc.data() + int64_t(d) * bw;
                const int32_t* above = up.pdc.data() + int64_t(d) * bw;
                for (int64_t b = 0; b < bw; ++b) {
                    const int64_t v = cur.dc[size_t(b)] - (dcs[d] ? predicted(b) : 0);
                    pdc[b] = int32_t(v < 0 ? -v : v);
                    int32_t *m = cur.m.data() + b * nn, *u = up.m.data() + b * nn, *l = b ? m - nn : zero.data();
                    const int end = std::max({cur.end[size_t(b)], b ? cur.end[size_t(b - 1)] : 1, up.end[size_t(b)]});
                    m[0] = pdc[b];
                    u[0] = above[b];
                    l[0] = b ? pdc[b - 1] : 0;
                    bits[(int64_t(d) * rows + y) * bw + b] = code_length(counts[d], m, l, u, t.band, nn, end, band_end, inc);
                }
            }
            std::swap(cur, up);
            first = false;
        }
    }
};

// DCT coefficients of one channel (W wide) in coding order (tree.gather, on a Mac the same doubles).
inline void gather(const double* x, int64_t W, const int32_t* size, int64_t bh, int64_t bw, int cs, const Tab* tabs, double* out) {
    std::vector<int> zz[4];
    for (int i = 0; i < 4; ++i) zz[i] = turned(tabs[i], 4 << i);
    leaves(size, bh, bw, cs, [&](int64_t cy, int64_t cx, int n) {
        const int i = index_of(n), nn = n * n;
        double c[1024];
        if (forward<true>(n, tabs[i].D, x + cy * cs * W + cx * cs, W, c))
            for (int k = 0; k < nn; ++k) out[k] = c[zz[i][size_t(k)]];
        else
            std::fill(out, out + nn, 0.0);
        out += nn;
    });
}

// ---- the decoded picture: the same doubles as resid._reconstruct_tree, so no fused
// multiply-add, and sums in its order (terms that are 0 left out) ----
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
template <int n>
void inverse(const Tab& t, const int64_t* q, double step, double* out, int64_t W) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    int64_t c[n * n];
    double tmp[n][n], o[n][n] = {};
    bool some = false;
    for (int k = 0; k < n * n; ++k) {
        c[t.zz[k]] = q[k];
        some |= q[k] != 0;
    }
    for (int r = 0; r < n && some; ++r) {
        bool row = false;
        for (int k = 0; k < n; ++k) {
            if (!c[r * n + k]) continue;
            if (!row) std::fill(tmp[r], tmp[r] + n, 0.0);
            row = true;
            const double v = double(c[r * n + k]) * step, *D = t.D + k * n;
            for (int x = 0; x < n; ++x) tmp[r][x] += v * D[x];
        }
        if (!row) continue;
        const double* D = t.D + r * n;
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) o[y][x] += D[y] * tmp[r][x];
    }
    for (int y = 0; y < n; ++y) std::copy(o[y], o[y] + n, out + y * W);
}
// The filter of resid._deblock_axis on the n pixels at q0; d: the distance across the edge.
inline void deblock_edge(double* q0, int64_t d, int n, int64_t next, double step) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    const double alpha = 1.0 * step, beta = 0.5 * step, tc = 0.25 * step;
    for (int i = 0; i < n; ++i, q0 += next) {
        const double P1 = q0[-2 * d], P0 = q0[-d], Q0 = q0[0], Q1 = q0[d];
        if (P0 == Q0 && P1 == Q1) continue;   // nothing to add
        if (!(std::fabs(Q0 - P0) < alpha && std::fabs(P1 - P0) < beta && std::fabs(Q1 - Q0) < beta)) continue;
        const double v = std::min(std::max((4 * (Q0 - P0) + (P1 - Q1)) / 8, -tc), tc);
        q0[-d] = P0 + v;
        q0[0] = Q0 - v;
    }
}
// q: levels of the 3 channels (coding order); base and out: H x W x 3, H = bh * cs, W = bw * cs.
inline void picture(const int64_t* const* q, const double* steps, const int32_t* size, int64_t bh, int64_t bw, int cs,
                    const Tab* tabs, bool filter, const uint8_t* base, uint8_t* out) {
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
    const int64_t H = bh * cs, W = bw * cs;
    std::vector<double> r[3];
    std::vector<int32_t> id(size_t(bh * bw));
    for (int ch = 0; ch < 3; ++ch) {
        r[ch].resize(size_t(H * W));
        double* const p = r[ch].data();
        const int64_t* v = q[ch];
        int32_t count = 0;
        leaves(size, bh, bw, cs, [&](int64_t cy, int64_t cx, int n) {
            double* const o = p + cy * cs * W + cx * cs;
            const Tab& t = tabs[index_of(n)];
            n == 4 ? inverse<4>(t, v, steps[ch], o, W) : n == 8 ? inverse<8>(t, v, steps[ch], o, W)
                : n == 16 ? inverse<16>(t, v, steps[ch], o, W) : inverse<32>(t, v, steps[ch], o, W);
            v += n * n;
            if (ch == 0) {
                for (int64_t y = cy; y < cy + n / cs; ++y) std::fill_n(id.data() + y * bw + cx, n / cs, count);
                ++count;
            }
        });
        if (!filter) continue;
        for (int64_t y = 0; y < bh; ++y)
            for (int64_t x = 1; x < bw; ++x)
                if (id[size_t(y * bw + x)] != id[size_t(y * bw + x - 1)]) deblock_edge(p + y * cs * W + x * cs, 1, cs, W, steps[ch]);
        for (int64_t y = 1; y < bh; ++y)
            for (int64_t x = 0; x < bw; ++x)
                if (id[size_t(y * bw + x)] != id[size_t((y - 1) * bw + x)]) deblock_edge(p + y * cs * W + x * cs, W, cs, 1, steps[ch]);
    }
    for (int64_t i = 0; i < H * W; ++i) {
        const double Y = r[0][size_t(i)], co = r[1][size_t(i)], cg = r[2][size_t(i)];
        const double rgb[3] = {Y + co - cg, Y + cg, Y - co - cg};
        for (int c = 0; c < 3; ++c)
            out[i * 3 + c] = uint8_t(std::min(std::max(std::nearbyint(double(base[i * 3 + c]) + rgb[c]), 0.0), 255.0));
    }
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
}  // namespace treeenc
