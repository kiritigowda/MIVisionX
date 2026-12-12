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

// Lane-parallel CPU kernels. Included by rls_cpu_{baseline,avx2,avx512}.cpp with
//   RLS_SIMD_W      lanes (independent transforms processed together)
//   RLS_SIMD_TABLE  name of the Kernels table to define
//   RLS_SIMD_F16C   1: convert fp16 with the F16C instructions (_Float16); 0: in software
// and compiled with the matching instruction-set flags and -ffp-contract=off.
//
// Data is held structure-of-arrays: element i of the W transforms is re[i*W + 0..W), so every
// butterfly is a W-wide vector operation with a broadcast twiddle and the compiler vectorizes the
// lane loops. Each lane performs exactly the operations of the scalar reference in the same order
// (no FMA contraction), so results are bit-identical to it.
//
// See rls_cpu_internal.h: no std:: templates or header inline functions in this file.
#include "rls_cpu_internal.h"

namespace rls {
namespace cpu {
namespace {

constexpr int W = RLS_SIMD_W;

inline int imin(int a, int b) { return a < b ? a : b; }
inline int imax(int a, int b) { return a > b ? a : b; }

// Round to nearest-even and saturate to int16, identical to round_sat_i16: clamping first and
// then rounding gives the same result for every finite input. Adding and subtracting 1.5 * 2^23
// rounds to an integer in the current (round-to-nearest-even) mode for |x| <= 2^22.
inline int16_t quantize(float x) {
    x = x < -32768.f ? -32768.f : x;
    x = x > 32767.f ? 32767.f : x;
    return (int16_t)(int)((x + 12582912.f) - 12582912.f);
}

// In-place radix-2 DIT FFT of length n on W lanes; element i of lane l is at re/im[i*stride + l]
// and the input is already in bit-reversed order. exact_quarter: the quarter-turn twiddle is
// applied as an exact -j (elevation FFT), as in the scalar reference.
template <bool EXACT_QUARTER>
void fft_lanes(float* re, float* im, int n, int stride) {
    const float* wr = twiddle_re();
    const float* wi = twiddle_im();
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1, step = kMaxFft / len;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; ++j) {
                float* __restrict ar = re + (size_t)(i + j) * stride;
                float* __restrict ai = im + (size_t)(i + j) * stride;
                float* __restrict br = re + (size_t)(i + j + half) * stride;
                float* __restrict bi = im + (size_t)(i + j + half) * stride;
                if (EXACT_QUARTER && j * step == kMaxFft / 4) {
                    for (int l = 0; l < W; ++l) {
                        const float vr = bi[l], vi = -br[l], xr = ar[l], xi = ai[l];
                        ar[l] = xr + vr;
                        ai[l] = xi + vi;
                        br[l] = xr - vr;
                        bi[l] = xi - vi;
                    }
                } else {
                    const float c = wr[j * step], s = wi[j * step];
                    for (int l = 0; l < W; ++l) {
                        const float vr = br[l] * c - bi[l] * s, vi = br[l] * s + bi[l] * c;
                        const float xr = ar[l], xi = ai[l];
                        ar[l] = xr + vr;
                        ai[l] = xi + vi;
                        br[l] = xr - vr;
                        bi[l] = xi - vi;
                    }
                }
            }
        }
    }
}

// Holds the library's shared large buffer for the duration of one kernel call.
struct SharedBuffer {
    void* data;
    explicit SharedBuffer(size_t bytes) : data(shared_acquire(bytes)) {}
    ~SharedBuffer() { shared_release(); }
};

// fp16 <-> float. float -> fp16 rounds to nearest-even in both paths, so the F16C and software
// conversions give identical bits.
#if RLS_SIMD_F16C
inline float h2f(uint16_t b) {
    _Float16 h;
    __builtin_memcpy(&h, &b, sizeof(h));
    return (float)h;
}
inline uint16_t f2h(float x) {
    const _Float16 h = (_Float16)x;
    uint16_t b;
    __builtin_memcpy(&b, &h, sizeof(b));
    return b;
}
#else
inline float h2f(uint16_t b) { return half_to_float(b); }
inline uint16_t f2h(float x) { return float_to_half(x); }
#endif

// Round to nearest-even and saturate to int32, identical to round_sat_i32. Below 2^23 in
// magnitude, adding and subtracting 2^23 (with the sign of x) rounds to an integer; larger floats
// are already integers.
inline int32_t quantize32(float x) {
    x = x < -2147483648.f ? -2147483648.f : x;
    x = x > 2147483520.f ? 2147483520.f : x;
    const float a = x < 0.f ? -x : x;
    const float r = x < 0.f ? (x - 8388608.f) + 8388608.f : (x + 8388608.f) - 8388608.f;
    return (int32_t)(a < 8388608.f ? r : x);
}

// Storage of one value of data type T, and conversion to / from float:
// int16 / int32 round to nearest-even and saturate; fp16 saturates to +-65504 and rounds to
// nearest-even; float32 is stored unchanged.
template <int T> struct Elem;
template <> struct Elem<DATA_INT16> { using type = int16_t; };
template <> struct Elem<DATA_FLOAT16> { using type = uint16_t; };
template <> struct Elem<DATA_INT32> { using type = int32_t; };
template <> struct Elem<DATA_FLOAT32> { using type = float; };

template <int T>
inline float to_float(typename Elem<T>::type v) {
    if constexpr (T == DATA_FLOAT16) return h2f(v);
    else return (float)v;
}
template <int T>
inline typename Elem<T>::type from_float(float x) {
    if constexpr (T == DATA_INT16) {
        return quantize(x);
    } else if constexpr (T == DATA_FLOAT16) {
        x = x < -65504.f ? -65504.f : x;
        x = x > 65504.f ? 65504.f : x;
        return f2h(x);
    } else if constexpr (T == DATA_INT32) {
        return quantize32(x);
    } else {
        return x;
    }
}

// Scale and convert count values from re/im into SoA arrays qr/qi of output type OUT.
template <int OUT>
void quantize_lanes(const float* re, const float* im, typename Elem<OUT>::type* qr, typename Elem<OUT>::type* qi,
                    size_t count, float scale) {
    for (size_t i = 0; i < count; ++i) {
        qr[i] = from_float<OUT>(re[i] * scale);
        qi[i] = from_float<OUT>(im[i] * scale);
    }
}

// One complex sample moved as a single word: 32 bits for 16-bit types, 64 bits for 32-bit types.
template <size_t BYTES> struct WordOf { using type = uint32_t; };
template <> struct WordOf<4> { using type = uint64_t; };
template <int T>
using Word = typename WordOf<sizeof(typename Elem<T>::type)>::type;

// Calls f.template run<IN, OUT>() for the runtime types (16 combinations).
template <int IN, class F>
void dispatch_out(int out, F& f) {
    switch (out) {
        case DATA_FLOAT16: f.template run<IN, DATA_FLOAT16>(); break;
        case DATA_INT32: f.template run<IN, DATA_INT32>(); break;
        case DATA_FLOAT32: f.template run<IN, DATA_FLOAT32>(); break;
        default: f.template run<IN, DATA_INT16>();
    }
}
template <class F>
void dispatch(IoTypes io, F& f) {
    switch (io.in) {
        case DATA_FLOAT16: dispatch_out<DATA_FLOAT16>(io.out, f); break;
        case DATA_INT32: dispatch_out<DATA_INT32>(io.out, f); break;
        case DATA_FLOAT32: dispatch_out<DATA_FLOAT32>(io.out, f); break;
        default: dispatch_out<DATA_INT16>(io.out, f);
    }
}

// ---------------------------------------------------------------- Doppler FFT
// Two passes, both streaming through memory in long contiguous runs:
//  1. Work item = (RX channel x) x (run of SB consecutive range bins, SB a multiple of W). For
//     each chirp the item reads SB contiguous samples, so it touches few pages per byte; the
//     run is split into blocks of W range bins processed in SIMD lanes. Results are written to a
//     temporary cube T[x][r][b] (one contiguous run of N bins per range bin).
//  2. Transpose T[x][r][b] -> D[r][b][x]: every output cache line is written exactly once.
// Reading [chirp][rx][range] and writing [range][bin][rx] directly would either touch a new
// page per sample or rewrite every output line once per RX.
struct DopplerArgs {
    const void* in;
    void* out;
    void* tmp;
    const float* window;
    int chirps, rx, ranges, run, runs;
    float scale;
};

template <int IN, int OUT>
void doppler_fft_item(void* ctx, int item) {
    using TI = typename Elem<IN>::type;
    using TO = typename Elem<OUT>::type;
    const DopplerArgs& a = *(const DopplerArgs*)ctx;
    const int N = a.chirps, RX = a.rx, R = a.ranges;
    const int x = item / a.runs, r_begin = (item % a.runs) * a.run, r_end = imin(R, r_begin + a.run);
    const int blocks = (r_end - r_begin + W - 1) / W;
    float* re = (float*)scratch(0, (size_t)blocks * N * W * 2 * sizeof(float));
    float* im = re + (size_t)blocks * N * W;  // block k: re/im + k * N * W
    const uint16_t* rev = bit_reverse_table(N);
    for (int c = 0; c < N; ++c) {
        const TI* __restrict p = (const TI*)a.in + (((size_t)c * RX + x) * R + r_begin) * 2;
        const float wc = a.window ? a.window[c] : 1.0f;
        for (int k = 0; k < blocks; ++k, p += 2 * W) {
            float* __restrict dr = re + ((size_t)k * N + rev[c]) * W;
            float* __restrict di = im + ((size_t)k * N + rev[c]) * W;
            const int nl = imin(W, r_end - r_begin - k * W);
            if (nl == W && a.window) {
                for (int l = 0; l < W; ++l) {
                    dr[l] = to_float<IN>(p[2 * l]) * wc;
                    di[l] = to_float<IN>(p[2 * l + 1]) * wc;
                }
            } else if (nl == W) {
                for (int l = 0; l < W; ++l) {
                    dr[l] = to_float<IN>(p[2 * l]);
                    di[l] = to_float<IN>(p[2 * l + 1]);
                }
            } else {
                for (int l = 0; l < W; ++l) {
                    const float vr = l < nl ? to_float<IN>(p[2 * l]) : 0.0f;
                    const float vi = l < nl ? to_float<IN>(p[2 * l + 1]) : 0.0f;
                    dr[l] = a.window ? vr * wc : vr;
                    di[l] = a.window ? vi * wc : vi;
                }
            }
        }
    }
    TO* qr = (TO*)scratch(1, (size_t)N * W * 2 * sizeof(TO));
    TO* qi = qr + (size_t)N * W;
    for (int k = 0; k < blocks; ++k) {
        float* br = re + (size_t)k * N * W;
        float* bi = im + (size_t)k * N * W;
        fft_lanes<false>(br, bi, N, W);
        quantize_lanes<OUT>(br, bi, qr, qi, (size_t)N * W, a.scale);
        const int r0 = r_begin + k * W, nl = imin(W, r_end - r0);
        for (int l = 0; l < nl; ++l) {
            TO* __restrict t = (TO*)a.tmp + ((size_t)x * R + r0 + l) * N * 2;
            for (int b = 0; b < N; ++b) {
                t[2 * b] = qr[(size_t)b * W + l];
                t[2 * b + 1] = qi[(size_t)b * W + l];
            }
        }
    }
}

// Transpose rows r of T[x][r][b] into D[r][b][x], one complex sample per word.
template <class WORD>
void doppler_transpose_item(void* ctx, int r) {
    const DopplerArgs& a = *(const DopplerArgs*)ctx;
    const int N = a.chirps, RX = a.rx, R = a.ranges;
    WORD* __restrict o = (WORD*)a.out + (size_t)r * N * RX;
    const WORD* t = (const WORD*)a.tmp;
    for (int b = 0; b < N; ++b)
        for (int x = 0; x < RX; ++x) o[(size_t)b * RX + x] = t[((size_t)x * R + r) * N + b];
}

struct DopplerRun {
    DopplerArgs* a;
    int threads;
    template <int IN, int OUT>
    void run() {
        parallel_run(threads, a->rx * a->runs, doppler_fft_item<IN, OUT>, a);
        parallel_run(threads, a->ranges, doppler_transpose_item<Word<OUT>>, a);
    }
};

void doppler(const void* in, void* out, int chirps, int rx, int ranges, const float* window, int num_threads,
             IoTypes io) {
    const int threads = resolve_threads(num_threads);
    // Range run per item: as long as the lane buffers stay within ~1 MiB, but short enough to
    // give every thread a couple of items.
    const int max_run = imax(W, ((1 << 20) / (chirps * 8)) / W * W);
    const int want_runs = imax(1, (2 * threads + rx - 1) / rx);
    int run = ((ranges + want_runs - 1) / want_runs + W - 1) / W * W;
    run = imax(W, imin(run, max_run));
    const int runs = (ranges + run - 1) / run;
    const size_t out_bytes = io.out == DATA_INT32 || io.out == DATA_FLOAT32 ? 4 : 2;
    SharedBuffer tmp((size_t)chirps * rx * ranges * 2 * out_bytes);
    DopplerArgs a = {in, out, tmp.data, window, chirps, rx, ranges, run, runs, 1.0f / (float)chirps};
    DopplerRun f = {&a, threads};
    dispatch(io, f);
}

// ---------------------------------------------------------------- beamforming
// Work item = (range bin) x (group of W consecutive velocity cells); the lanes are the cells.
struct BeamformArgs {
    const void* in;
    void* out;
    const int16_t* lut;  // fused DDMA gather when non-null
    const int* dst;      // element j of the virtual array -> its bit-reversed row position
    int N, RX, NV, E, C, h, mode, groups;
    float scale;
};

template <int IN, int OUT>
void beamform_item(void* ctx, int item) {
    using TI = typename Elem<IN>::type;
    using TO = typename Elem<OUT>::type;
    const BeamformArgs& a = *(const BeamformArgs*)ctx;
    const int E = a.E, C = a.C, EC = E * C, NV = a.NV;
    const int r = item / a.groups, v0 = (item % a.groups) * W, nl = imin(W, NV - v0);
    float* re = (float*)scratch(0, ((size_t)EC + E) * W * 2 * sizeof(float));
    float* im = re + (size_t)EC * W;
    float* cr = im + (size_t)EC * W;  // one column (E elements) for the elevation FFT
    float* ci = cr + (size_t)E * W;
    TO* qr = (TO*)scratch(1, (size_t)EC * W * 2 * sizeof(TO));
    TO* qi = qr + (size_t)EC * W;

    // Gather the virtual arrays of the W cells, each row in bit-reversed order.
    if (a.lut) {
        const TI* D = (const TI*)a.in + (size_t)r * a.N * a.RX * 2;
        const int mask = a.N - 1;
        for (int j = 0; j < EC; ++j) {
            const int tx = a.lut[j] / a.RX, x = a.lut[j] % a.RX;
            const int base = v0 - NV / 2 + NV * a.h + NV * tx;
            float* __restrict dr = re + (size_t)a.dst[j] * W;
            float* __restrict di = im + (size_t)a.dst[j] * W;
            for (int l = 0; l < W; ++l) {
                const TI* p = D + ((size_t)((base + (l < nl ? l : 0)) & mask) * a.RX + x) * 2;
                dr[l] = to_float<IN>(p[0]);
                di[l] = to_float<IN>(p[1]);
            }
        }
    } else {
        for (int l = 0; l < W; ++l) {
            const TI* p = (const TI*)a.in + (size_t)(r * NV + v0 + (l < nl ? l : 0)) * EC * 2;
            for (int j = 0; j < EC; ++j) {
                re[(size_t)a.dst[j] * W + l] = to_float<IN>(p[2 * j]);
                im[(size_t)a.dst[j] * W + l] = to_float<IN>(p[2 * j + 1]);
            }
        }
    }

    // Azimuth FFT along every row.
    for (int e = 0; e < E; ++e) fft_lanes<false>(re + (size_t)e * C * W, im + (size_t)e * C * W, C, W);

    // Output order [az a][elev e]; optional elevation FFT across the rows of each column.
    const uint16_t* rev_e = bit_reverse_table(E);
    for (int col = 0; col < C; ++col) {
        if (a.mode == BEAMFORM_AZIMUTH_ELEVATION) {
            for (int e = 0; e < E; ++e) {
                const float* sr = re + ((size_t)e * C + col) * W;
                const float* si = im + ((size_t)e * C + col) * W;
                float* __restrict tr = cr + (size_t)rev_e[e] * W;
                float* __restrict ti = ci + (size_t)rev_e[e] * W;
                for (int l = 0; l < W; ++l) {
                    tr[l] = sr[l];
                    ti[l] = si[l];
                }
            }
            fft_lanes<true>(cr, ci, E, W);
            quantize_lanes<OUT>(cr, ci, qr + (size_t)col * E * W, qi + (size_t)col * E * W, (size_t)E * W, a.scale);
        } else {
            for (int e = 0; e < E; ++e)
                quantize_lanes<OUT>(re + ((size_t)e * C + col) * W, im + ((size_t)e * C + col) * W,
                                    qr + ((size_t)col * E + e) * W, qi + ((size_t)col * E + e) * W, W, a.scale);
        }
    }

    // Each cell's output is contiguous: [az][elev] complex.
    for (int l = 0; l < nl; ++l) {
        TO* __restrict o = (TO*)a.out + (size_t)(r * NV + v0 + l) * EC * 2;
        for (int i = 0; i < EC; ++i) {
            o[2 * i] = qr[(size_t)i * W + l];
            o[2 * i + 1] = qi[(size_t)i * W + l];
        }
    }
}

struct BeamformRun {
    BeamformArgs* a;
    int threads, items;
    template <int IN, int OUT>
    void run() {
        parallel_run(threads, items, beamform_item<IN, OUT>, a);
    }
};

void beamform(const void* in, void* out, const Shape& s, const int16_t* lut, int h, int mode, int num_threads,
              IoTypes io) {
    const int E = s.rows, C = s.cols, NV = s.chirps / s.tx;
    int dst[kMaxChannels];
    const uint16_t* rev_c = bit_reverse_table(C);
    for (int j = 0; j < E * C; ++j) dst[j] = (j / C) * C + rev_c[j % C];
    const int groups = (NV + W - 1) / W;
    BeamformArgs a = {in, out, lut, dst, s.chirps, s.rx, NV, E, C, h, mode, groups,
                      1.0f / (float)(mode == BEAMFORM_AZIMUTH ? C : C * E)};
    BeamformRun f = {&a, resolve_threads(num_threads), s.ranges * groups};
    dispatch(io, f);
}

}  // namespace

extern const Kernels RLS_SIMD_TABLE;
const Kernels RLS_SIMD_TABLE = {RLS_SIMD_NAME, doppler, beamform};

}  // namespace cpu
}  // namespace rls
