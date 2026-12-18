// loopf.hpp - the GSRD / GSRE loop filter (gsimg/loopf.py), decoder side.
// Integer only: gives the same pixels as the Python decoder.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace loopf {
constexpr int NT = 12, NC = 6, QS = 7, CTU = 64;
constexpr int OFFS[NT][2] = {{0, 1}, {0, 2}, {0, 3}, {1, -2}, {1, -1}, {1, 0}, {1, 1}, {1, 2}, {2, -1}, {2, 0}, {2, 1}, {3, 0}};
constexpr int64_t EDGES[5] = {100, 250, 500, 1000, 2000};
constexpr int CLIPK[4] = {0, 1, 2, 4};

struct BitR {
    const uint8_t* p;
    size_t n, i = 0;
    int get(int k) {
        int v = 0;
        for (int j = 0; j < k; ++j) {
            if (i >= n * 8) throw std::runtime_error("loop filter section too short");
            v = (v << 1) | ((p[i >> 3] >> (7 - (i & 7))) & 1);
            ++i;
        }
        return v;
    }
    int eg(int k = 1) {
        int z = 0;
        while (get(1) == 0)
            if (++z > 30) throw std::runtime_error("bad Exp-Golomb code");
        const int nb = z + k + 1;
        int64_t u = (int64_t(1) << (nb - 1)) | get(nb - 1);
        u -= int64_t(1) << k;
        return int(u & 1 ? (u + 1) / 2 : -(u / 2));
    }
};

inline int clip_of(float step, int ci) {
    const int s16 = int(double(step) * 16 + 0.5);
    const int k = CLIPK[ci];
    return k == 0 ? 255 : std::max(1, (k * s16 + 8) >> 4);
}

// img: H x W x 3 uint8, row-major; filtered in place.
inline void apply(const uint8_t* sec, size_t n, std::vector<uint8_t>& img, int H, int W, float step) {
    if (!n) return;
    auto cy = [&](int y) { return std::clamp(y, 0, H - 1); };
    auto cx = [&](int x) { return std::clamp(x, 0, W - 1); };
    const std::vector<uint8_t> src = img;
    auto px = [&](int y, int x, int c) { return int64_t(src[(size_t(cy(y)) * size_t(W) + size_t(cx(x))) * 3 + size_t(c)]); };
    std::vector<int64_t> L(size_t(H) * size_t(W)), g(size_t(H) * size_t(W));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) L[size_t(y) * size_t(W) + size_t(x)] = px(y, x, 0) + 2 * px(y, x, 1) + px(y, x, 2);
    auto Lp = [&](int y, int x) { return L[size_t(cy(y)) * size_t(W) + size_t(cx(x))]; };
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            g[size_t(y) * size_t(W) + size_t(x)] = std::llabs(2 * Lp(y, x) - Lp(y, x - 1) - Lp(y, x + 1)) +
                                                   std::llabs(2 * Lp(y, x) - Lp(y - 1, x) - Lp(y + 1, x));
    std::vector<uint8_t> cls(size_t(H) * size_t(W));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            int64_t a = 0;
            for (int dy = -2; dy <= 2; ++dy)
                for (int dx = -2; dx <= 2; ++dx) a += g[size_t(cy(y + dy)) * size_t(W) + size_t(cx(x + dx))];
            int k = 0;
            while (k < 5 && a > EDGES[k]) ++k;   // numpy searchsorted (left)
            cls[size_t(y) * size_t(W) + size_t(x)] = uint8_t(k);
        }
    BitR br{sec, n};
    const int th = (H + CTU - 1) / CTU, tw = (W + CTU - 1) / CTU;
    for (int ch = 0; ch < 3; ++ch) {
        if (!br.get(1)) continue;
        const int64_t c = clip_of(step, br.get(2));
        int mask[NC];
        for (int k = 0; k < NC; ++k) mask[k] = br.get(1);
        int64_t taps[NC][NT] = {};
        for (int k = 0; k < NC; ++k)
            if (mask[k])
                for (int j = 0; j < NT; ++j) taps[k][j] = br.eg();
        std::vector<uint8_t> flags(size_t(th) * size_t(tw));
        for (auto& f : flags) f = uint8_t(br.get(1));
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                if (!flags[size_t(y / CTU) * size_t(tw) + size_t(x / CTU)]) continue;
                const int k = cls[size_t(y) * size_t(W) + size_t(x)];
                if (!mask[k]) continue;
                const int64_t v = px(y, x, ch);
                int64_t d = 0;
                for (int j = 0; j < NT; ++j) {
                    const int64_t a = std::clamp(px(y + OFFS[j][0], x + OFFS[j][1], ch) - v, -c, c);
                    const int64_t b = std::clamp(px(y - OFFS[j][0], x - OFFS[j][1], ch) - v, -c, c);
                    d += taps[k][j] * (a + b);
                }
                img[(size_t(y) * size_t(W) + size_t(x)) * 3 + size_t(ch)] = uint8_t(std::clamp(v + ((d + (1 << (QS - 1))) >> QS), int64_t(0), int64_t(255)));
            }
    }
}
}  // namespace loopf
