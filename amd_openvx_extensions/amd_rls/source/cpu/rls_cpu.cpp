/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// CPU implementation of the vx_rls kernels (reference and host target), float32 internally.
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

#include "rls_compute.h"

namespace rls {
namespace {

struct cf {
    float re, im;
};

// W4096^k = exp(-j 2 pi k / 4096), k = 0..2047. A size-n FFT uses stride 4096/n; because the
// stride is a power of two this gives exactly the per-size tables exp(-j 2 pi j / n). The HIP
// back end uses the same table.
const cf* twiddles() {
    static const std::vector<cf> w = [] {
        std::vector<cf> t(kMaxFft / 2);
        for (int k = 0; k < kMaxFft / 2; ++k) {
            const double a = -2.0 * M_PI * k / (double)kMaxFft;
            t[k] = {(float)std::cos(a), (float)std::sin(a)};
        }
        return t;
    }();
    return w.data();
}

inline cf cmul(cf a, cf b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }

void bit_reverse(cf* x, int n) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
}

// In-place radix-2 DIT forward FFT, n a power of two <= kMaxFft, unscaled.
// exact_quarter: multiply by the quarter-turn twiddle as an exact -j (used for the elevation FFT).
void fft(cf* x, int n, bool exact_quarter = false) {
    const cf* w = twiddles();
    bit_reverse(x, n);
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1, step = kMaxFft / len;
        for (int i = 0; i < n; i += len)
            for (int j = 0; j < half; ++j) {
                const cf a = x[i + j], b = x[i + j + half];
                const cf v = (exact_quarter && j * step == kMaxFft / 4) ? cf{b.im, -b.re} : cmul(b, w[j * step]);
                x[i + j] = {a.re + v.re, a.im + v.im};
                x[i + j + half] = {a.re - v.re, a.im - v.im};
            }
    }
}

template <class F>
void parallel_for(int nthreads, int total, F f) {
    if (nthreads <= 0) nthreads = (int)std::max(1u, std::thread::hardware_concurrency());
    nthreads = std::min(nthreads, total);
    if (nthreads <= 1) {
        for (int i = 0; i < total; ++i) f(i);
        return;
    }
    std::atomic<int> next(0);
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t)
        pool.emplace_back([&] {
            for (int i; (i = next.fetch_add(1)) < total;) f(i);
        });
    for (auto& th : pool) th.join();
}

inline void store(int16_t* p, cf v, float scale) {
    p[0] = round_sat_i16(v.re * scale);
    p[1] = round_sat_i16(v.im * scale);
}

inline size_t doppler_bin(const Shape& s, int v, int h, int tx) {
    return (size_t)((v + s.vel() * h + s.vel() * tx) & (s.chirps - 1));
}

// Gather the virtual array of cell (r, vi) from the Doppler cube into A[e*C + c].
void gather_cell(const int16_t* D, const Shape& s, const int16_t* lut, int h, int r, int vi, cf* A) {
    const int v = vi - s.vel() / 2;
    for (int j = 0; j < s.rows * s.cols; ++j) {
        const int tx = lut[j] / s.rx, rx = lut[j] % s.rx;
        const int16_t* p = D + (((size_t)r * s.chirps + doppler_bin(s, v, h, tx)) * s.rx + rx) * 2;
        A[j] = {(float)p[0], (float)p[1]};
    }
}

// Azimuth FFT on each row of A, then write B[r][vi][a][e] (optionally after the elevation FFT).
void beamform_cell(cf* A, const Shape& s, int mode, int16_t* out_cell) {
    const int E = s.rows, C = s.cols;
    for (int e = 0; e < E; ++e) fft(&A[e * C], C);
    cf col[kMaxRows];
    const float scale = 1.0f / (float)(mode == BEAMFORM_AZIMUTH ? C : C * E);
    for (int a = 0; a < C; ++a) {
        for (int e = 0; e < E; ++e) col[e] = A[e * C + a];
        if (mode == BEAMFORM_AZIMUTH_ELEVATION) fft(col, E, true);
        for (int e = 0; e < E; ++e) store(out_cell + ((size_t)a * E + e) * 2, col[e], scale);
    }
}

}  // namespace

const char* check_doppler_shape(int chirps, int rx, int ranges) {
    if (!is_pow2(chirps) || chirps < 2 || chirps > kMaxFft) return "chirps must be a power of two in [2, 4096]";
    if (rx < 1 || ranges < 1) return "RX and range counts must be positive";
    return nullptr;
}

const char* check_array_shape(const Shape& s) {
    if (const char* e = check_doppler_shape(s.chirps, s.rx, s.ranges)) return e;
    if (!is_pow2(s.tx) || s.tx > s.chirps / 2) return "TX count must be a power of two and at most chirps/2";
    if (!is_pow2(s.rows) || s.rows > kMaxRows) return "array rows must be a power of two <= 16";
    if (!is_pow2(s.cols) || s.cols < 2) return "array columns must be a power of two >= 2";
    if ((long)s.rows * s.cols > kMaxChannels) return "virtual array larger than 1024 elements";
    if ((long)s.tx * s.rx != (long)s.rows * s.cols) return "TX * RX must equal rows * columns";
    return nullptr;
}

const char* build_gather_lut(const Shape& s, const int32_t* map, std::vector<int16_t>& lut) {
    const int n = s.rows * s.cols;
    lut.assign(n, -1);
    for (int tx = 0; tx < s.tx; ++tx)
        for (int rx = 0; rx < s.rx; ++rx) {
            int row, col;
            if (map) {
                row = map[(tx * s.rx + rx) * 2 + 0];
                col = map[(tx * s.rx + rx) * 2 + 1];
            } else {
                if (s.cols % s.rx) return "default layout needs columns to be a multiple of RX; supply a map";
                const int tiles = s.cols / s.rx;
                row = tx / tiles;
                col = s.rx * (tx % tiles) + rx;
            }
            if (row < 0 || row >= s.rows || col < 0 || col >= s.cols) return "map entry outside the virtual array";
            int16_t& slot = lut[row * s.cols + col];
            if (slot >= 0) return "map assigns two channels to the same virtual element";
            slot = (int16_t)(tx * s.rx + rx);
        }
    return nullptr;
}

void doppler_fft_cpu(const int16_t* in, int16_t* out, int chirps, int rx, int ranges, const float* window,
                     int num_threads) {
    const float scale = 1.0f / (float)chirps;
    parallel_for(num_threads, rx * ranges, [&](int item) {
        thread_local std::vector<cf> s;
        s.resize(chirps);
        const int x = item / ranges, r = item % ranges;  // all ranges of RX0, then RX1, ...
        for (int c = 0; c < chirps; ++c) {
            const int16_t* p = in + (((size_t)c * rx + x) * ranges + r) * 2;
            s[c] = window ? cf{p[0] * window[c], p[1] * window[c]} : cf{(float)p[0], (float)p[1]};
        }
        fft(s.data(), chirps);
        for (int b = 0; b < chirps; ++b) store(out + (((size_t)r * chirps + b) * rx + x) * 2, s[b], scale);
    });
}

void ddma_map_cpu(const int16_t* in, int16_t* out, const Shape& s, const int16_t* lut, int h, int num_threads) {
    const int n = s.rows * s.cols;
    parallel_for(num_threads, s.ranges * s.vel(), [&](int cell) {
        const int r = cell / s.vel(), vi = cell % s.vel(), v = vi - s.vel() / 2;
        int16_t* o = out + (size_t)cell * n * 2;
        for (int j = 0; j < n; ++j) {
            const int tx = lut[j] / s.rx, rx = lut[j] % s.rx;
            const int16_t* p = in + (((size_t)r * s.chirps + doppler_bin(s, v, h, tx)) * s.rx + rx) * 2;
            o[2 * j] = p[0];
            o[2 * j + 1] = p[1];
        }
    });
}

void beamform_fft_cpu(const int16_t* in, int16_t* out, const Shape& s, int mode, int num_threads) {
    const int n = s.rows * s.cols;
    parallel_for(num_threads, s.ranges * s.vel(), [&](int cell) {
        thread_local std::vector<cf> A;
        A.resize(n);
        const int16_t* p = in + (size_t)cell * n * 2;
        for (int j = 0; j < n; ++j) A[j] = {(float)p[2 * j], (float)p[2 * j + 1]};
        beamform_cell(A.data(), s, mode, out + (size_t)cell * n * 2);
    });
}

void ddma_beamform_cpu(const int16_t* in, int16_t* out, const Shape& s, const int16_t* lut, int h, int mode,
                       int num_threads) {
    const int n = s.rows * s.cols;
    parallel_for(num_threads, s.ranges * s.vel(), [&](int cell) {
        thread_local std::vector<cf> A;
        A.resize(n);
        gather_cell(in, s, lut, h, cell / s.vel(), cell % s.vel(), A.data());
        beamform_cell(A.data(), s, mode, out + (size_t)cell * n * 2);
    });
}

}  // namespace rls
