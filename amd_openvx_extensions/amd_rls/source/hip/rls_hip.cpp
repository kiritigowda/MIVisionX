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

// HIP back end of the vx_rls kernels (float32 internal; int16, fp16, int32 or float32 I/O), device
// pointers only.
//
// Doppler FFT : a workgroup walks work items of ROWS = min(64, 8192/N) FFT rows: XT receive
//               channels x ROWS/XT consecutive ranges (XT = 4, 2 or 1, dividing RX), so the D
//               stores cover XT adjacent channels. The radix-2 stages run in groups of up to 4 in
//               registers (one shared-memory exchange per group, not per stage); the first group
//               reads the cube directly and the last one writes it.
// Beamforming : a workgroup walks work items of max(1, 2048/(E*C)) cells (range, velocity); the
//               virtual arrays are gathered (from the Doppler cube via the DDMA table, or from a
//               mapped cube) in bit-reversed order, E*FFT-C per cell (radix-2 stages in register
//               groups of 3), then per azimuth bin either a scaled pack of the E rows or an
//               elevation FFT-E.
// DDMA map    : one thread per output element (pure gather).
// Work distribution is grid-stride, so any workgroup count produces the full output.
#include <hip/hip_runtime.h>

#if RLS_HAVE_ROCFFT
#include <rocfft/rocfft.h>
#endif

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <type_traits>

#include "rls_compute.h"

#define RLS_HIP_CHECK(call)                                                                                    \
    do {                                                                                                       \
        hipError_t e_ = (call);                                                                                \
        if (e_ != hipSuccess) {                                                                                \
            fprintf(stderr, "vx_rls: HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__);     \
            return -1;                                                                                         \
        }                                                                                                      \
    } while (0)

namespace rls {
namespace {

constexpr int kThreads = 256;
constexpr int kDopplerComplex = 8192;    // Doppler: complex values of shared memory per workgroup (64 KiB)
constexpr int kBeamformComplex = 2048;   // beamforming: complex values per workgroup (16 KiB)

// W4096^k = exp(-j 2 pi k / 4096); a size-n FFT uses stride 4096/n (same table as the CPU path).
__device__ float2 g_tw[kMaxFft / 2];

__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Values of data type T to float and back. int16 / int32: round to nearest-even and saturate.
// fp16: saturate to +-65504 (NaN passes through, as on the CPU) and round to nearest-even.
// float32: unchanged. A complex sample {re, im} is moved as one word: 32 bits for the 16-bit
// types, 64 bits (uint2) for the 32-bit types.
template <int T> struct WordOf { using type = uint32_t; };
template <> struct WordOf<DATA_INT32> { using type = uint2; };
template <> struct WordOf<DATA_FLOAT32> { using type = uint2; };
template <int T>
using Word = typename WordOf<T>::type;

template <int T>
__device__ __forceinline__ float to_float(uint32_t b) {
    if constexpr (T == DATA_FLOAT16) return (float)__builtin_bit_cast(_Float16, (uint16_t)b);
    else if constexpr (T == DATA_INT32) return (float)(int32_t)b;
    else if constexpr (T == DATA_FLOAT32) return __uint_as_float(b);
    else return (float)(int16_t)b;
}

template <int T>
__device__ __forceinline__ uint32_t from_float(float x) {
    if constexpr (T == DATA_FLOAT16) {
        x = x < -65504.f ? -65504.f : x;
        x = x > 65504.f ? 65504.f : x;
        return __builtin_bit_cast(uint16_t, (_Float16)x);
    } else if constexpr (T == DATA_INT32) {
        return (uint32_t)(int32_t)fminf(fmaxf(rintf(x), -2147483648.f), 2147483520.f);
    } else if constexpr (T == DATA_FLOAT32) {
        return __float_as_uint(x);
    } else {
        return (uint32_t)(int)fminf(fmaxf(rintf(x), -32768.f), 32767.f) & 0xFFFFu;
    }
}

template <int T>
__device__ __forceinline__ Word<T> pack(float re, float im) {
    if constexpr (sizeof(Word<T>) == 4) return from_float<T>(re) | (from_float<T>(im) << 16);
    else return make_uint2(from_float<T>(re), from_float<T>(im));
}

template <int T>
__device__ __forceinline__ float2 unpack(Word<T> w) {
    if constexpr (sizeof(Word<T>) == 4) return make_float2(to_float<T>(w & 0xFFFFu), to_float<T>(w >> 16));
    else return make_float2(to_float<T>(w.x), to_float<T>(w.y));
}

__device__ __forceinline__ unsigned brev(unsigned v, int log2n) { return log2n ? __brev(v) >> (32 - log2n) : 0; }

// ---------------------------------------------------------------------------------------------
// Doppler FFT-N over chirps: X[chirp][rx][range] -> D[range][bin][rx]
// Radix-2 DIT on bit-reversed input; the stages run in groups of G <= 4: a thread holds the 2^G
// elements of one butterfly group in registers and applies the G stages, with the same butterflies,
// twiddles and operation order as a stage-by-stage FFT (results are bit-identical to it).
// ---------------------------------------------------------------------------------------------
template <int LOG2N>
struct DopplerTile {
    static constexpr int N = 1 << LOG2N;
    static constexpr int ROWS = std::min(64, kDopplerComplex / N);  // FFT rows per work item
    static constexpr int LOG2ROWS = __builtin_ctz(ROWS);
    static constexpr int GMAX = 4, NG = (LOG2N + GMAX - 1) / GMAX;  // stage groups
    // Row rr stores element p at rr * N + (p ^ (rr & SWZ)): spreads the rows over the LDS banks
    // when consecutive threads walk rows.
    static constexpr int SWZ = std::min(N, 8) - 1;
};

template <int LOG2N, int IN, int OUT, int S0, int G, bool FIRST, bool LAST>
__device__ __forceinline__ void doppler_group(float2* __restrict__ buf, const Word<IN>* __restrict__ in,
                                              Word<OUT>* __restrict__ out, const float* __restrict__ window, int x0,
                                              int r0, int rt_log, int RX, int R) {
    using T = DopplerTile<LOG2N>;
    constexpr int N = T::N, ROWS = T::ROWS, M = 1 << G, H = 1 << S0, PER_ROW = N / M;
    // The first and last groups touch global memory: consecutive threads take consecutive rows
    // (adjacent ranges / channels). The others take consecutive butterfly groups of one row.
    constexpr bool ROW_INNER = FIRST || LAST;
    for (int w = threadIdx.x; w < ROWS * PER_ROW; w += kThreads) {
        const int rr = ROW_INNER ? w % ROWS : w / PER_ROW, g = ROW_INNER ? w / ROWS : w % PER_ROW;
        const int j0 = g & (H - 1), base = (g >> S0) * H * M + j0;
        const int x = x0 + (rr >> rt_log), r = r0 + (rr & ((1 << rt_log) - 1));
        float2* row = buf + rr * N;
        const int swz = rr & T::SWZ;
        float2 e[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int p = base + m * H;
            if constexpr (FIRST) {
                const int c = brev(p, LOG2N);
                e[m] = make_float2(0.f, 0.f);
                if (r < R) {
                    e[m] = unpack<IN>(in[((size_t)c * RX + x) * R + r]);
                    if (window) e[m] = make_float2(e[m].x * window[c], e[m].y * window[c]);
                }
            } else {
                e[m] = row[p ^ swz];
            }
        }
#pragma unroll
        for (int k = 0; k < G; ++k) {
            const int step = kMaxFft / (H << (k + 1));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m & (1 << k)) continue;
                const int j = j0 + (m & ((1 << k) - 1)) * H;  // position in the half-length block
                const float2 u = e[m], v = cmul(e[m + (1 << k)], g_tw[j * step]);
                e[m] = make_float2(u.x + v.x, u.y + v.y);
                e[m + (1 << k)] = make_float2(u.x - v.x, u.y - v.y);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int p = base + m * H;
            if constexpr (LAST) {
                constexpr float scale = 1.0f / (float)N;
                if (r < R) out[((size_t)r * N + p) * RX + x] = pack<OUT>(e[m].x * scale, e[m].y * scale);
            } else {
                row[p ^ swz] = e[m];
            }
        }
    }
    __syncthreads();
}

template <int LOG2N, int IN, int OUT, int GI>
__device__ __forceinline__ void doppler_groups(float2* buf, const Word<IN>* in, Word<OUT>* out, const float* window,
                                               int x0, int r0, int rt_log, int RX, int R) {
    constexpr int NG = DopplerTile<LOG2N>::NG;
    if constexpr (GI < NG) {
        // LOG2N stages split as evenly as possible, larger groups first.
        constexpr int base = LOG2N / NG, extra = LOG2N % NG;
        constexpr int G = base + (GI < extra ? 1 : 0), S0 = GI * base + (GI < extra ? GI : extra);
        doppler_group<LOG2N, IN, OUT, S0, G, GI == 0, GI == NG - 1>(buf, in, out, window, x0, r0, rt_log, RX, R);
        doppler_groups<LOG2N, IN, OUT, GI + 1>(buf, in, out, window, x0, r0, rt_log, RX, R);
    }
}

// Work item = XT = 2^xt_log channels x RT = ROWS / XT ranges; rtiles = ceil(R / RT).
template <int LOG2N, int IN, int OUT>
__global__ __launch_bounds__(kThreads) void doppler_kernel(const void* __restrict__ in_, void* __restrict__ out_,
                                                           const float* __restrict__ window, int RX, int R,
                                                           int xt_log, int rtiles) {
    using T = DopplerTile<LOG2N>;
    __shared__ float2 buf[T::ROWS * T::N];
    const Word<IN>* __restrict__ in = (const Word<IN>*)in_;
    Word<OUT>* __restrict__ out = (Word<OUT>*)out_;
    const int rt_log = T::LOG2ROWS - xt_log, total_items = (RX >> xt_log) * rtiles;
    for (int item = blockIdx.x; item < total_items; item += gridDim.x) {
        const int x0 = (item / rtiles) << xt_log, r0 = (item % rtiles) << rt_log;
        doppler_groups<LOG2N, IN, OUT, 0>(buf, in, out, window, x0, r0, rt_log, RX, R);
    }
}

// ---------------------------------------------------------------------------------------------
// DDMA map: D[range][bin][rx] -> V[range][vel][row][col]
// ---------------------------------------------------------------------------------------------
template <int IN, int OUT>
__global__ __launch_bounds__(kThreads) void ddma_map_kernel(const void* __restrict__ in_, void* __restrict__ out_,
                                                            const int16_t* __restrict__ lut, int N, int RX, int NV,
                                                            int n, int h, size_t total) {
    const Word<IN>* __restrict__ in = (const Word<IN>*)in_;
    Word<OUT>* __restrict__ out = (Word<OUT>*)out_;
    for (size_t idx = (size_t)blockIdx.x * kThreads + threadIdx.x; idx < total; idx += (size_t)gridDim.x * kThreads) {
        const size_t cell = idx / n;
        const int j = (int)(idx - cell * n);
        const int r = (int)(cell / NV), v = (int)(cell % NV) - NV / 2;
        const int src = lut[j], tx = src / RX, rx = src - tx * RX;
        const int k = (v + NV * h + NV * tx) & (N - 1);
        const Word<IN> w = in[((size_t)r * N + k) * RX + rx];
        if constexpr (IN == OUT) out[idx] = w;
        else {
            const float2 f = unpack<IN>(w);
            out[idx] = pack<OUT>(f.x, f.y);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Beamforming: azimuth FFT-C per row, then pack (/C) or elevation FFT-E (/(C*E)).
// FROM_DOPPLER: input is the Doppler cube, gathered through the DDMA table (fused DDMA).
// otherwise   : input is the mapped virtual-array cube V.
// ---------------------------------------------------------------------------------------------
template <int E>
__device__ __forceinline__ void fft_rows(float2* x) {
    // In-place FFT-E (E <= 16) in registers; quarter-turn twiddle applied as an exact -j.
    for (int i = 1, j = 0; i < E; ++i) {
        int bit = E >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { const float2 tmp = x[i]; x[i] = x[j]; x[j] = tmp; }
    }
#pragma unroll
    for (int len = 2; len <= E; len <<= 1) {
        const int half = len >> 1, step = kMaxFft / len;
#pragma unroll
        for (int i = 0; i < E; i += len)
#pragma unroll
            for (int j = 0; j < half; ++j) {
                const float2 a = x[i + j], b = x[i + j + half];
                const float2 v = (j * step == kMaxFft / 4) ? make_float2(b.y, -b.x) : cmul(b, g_tw[j * step]);
                x[i + j] = make_float2(a.x + v.x, a.y + v.y);
                x[i + j + half] = make_float2(a.x - v.x, a.y - v.y);
            }
    }
}

// Virtual-array element j (= row * C + column) of a cell.
template <bool FROM_DOPPLER, int IN>
__device__ __forceinline__ float2 fetch_element(const Word<IN>* __restrict__ in, const int16_t* __restrict__ lut,
                                                int cell, int j, int n, int N, int RX, int NV, int h) {
    if (FROM_DOPPLER) {
        const int r = cell / NV, vel = cell - r * NV - NV / 2;
        const int src = lut[j], tx = src / RX, rx = src - tx * RX;
        const int k = (vel + NV * h + NV * tx) & (N - 1);
        return unpack<IN>(in[((size_t)r * N + k) * RX + rx]);
    }
    return unpack<IN>(in[(size_t)cell * n + j]);
}

template <bool FROM_DOPPLER, int E, int IN, int OUT>
__global__ __launch_bounds__(kThreads) void beamform_kernel(const void* __restrict__ in_, void* __restrict__ out_,
                                                            const int16_t* __restrict__ lut, int N, int RX, int NV,
                                                            int C, int log2C, int h, int mode, int cpb, int ncells) {
    extern __shared__ float2 s[];  // [cpb][E][C]; element p of a row holds column brev(p)
    const Word<IN>* __restrict__ in = (const Word<IN>*)in_;
    Word<OUT>* __restrict__ out = (Word<OUT>*)out_;
    const int t = threadIdx.x, n = E * C, half_c = C >> 1;
    const int total_items = (ncells + cpb - 1) / cpb;
    const float scale = 1.0f / (float)(mode == BEAMFORM_AZIMUTH ? C : C * E);

    for (int item = blockIdx.x; item < total_items; item += gridDim.x) {
        const int cell0 = item * cpb;
        if (C >= 8) {
            // Radix-2 stages in groups of 3 in registers: a thread holds the 8 elements
            // base + m*H, m < 8, and applies the group's stages (strides H, 2H, 4H). The last
            // group may hold fewer stages; it then keeps H = C/8 and applies only its upper ones.
            // The first group reads the input directly.
            const int per_row_log = log2C - 3, groups = (log2C + 2) / 3;
            for (int gi = 0; gi < groups; ++gi) {
                const int s_lo = 3 * gi, s_hi = min(s_lo + 3, log2C), s0 = min(s_lo, log2C - 3), H = 1 << s0;
                const int k_lo = s_lo - s0, k_hi = s_hi - s0;
                for (int w = t; w < (cpb * E) << per_row_log; w += kThreads) {
                    const int rr = w >> per_row_log, g = w & ((1 << per_row_log) - 1);
                    const int j0 = g & (H - 1), base = ((g >> s0) << (s0 + 3)) + j0;
                    float2* row = s + rr * C;
                    float2 e[8];
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const int p = base + m * H;
                        if (gi == 0) {
                            const int cell = cell0 + rr / E;
                            e[m] = cell < ncells ? fetch_element<FROM_DOPPLER, IN>(in, lut, cell, (rr % E) * C + (int)brev(p, log2C), n, N, RX, NV, h)
                                                 : make_float2(0.f, 0.f);
                        } else {
                            e[m] = row[p];
                        }
                    }
#pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        if (k < k_lo || k >= k_hi) continue;
                        const int step = kMaxFft / (H << (k + 1));
#pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            if (m & (1 << k)) continue;
                            const int j = j0 + (m & ((1 << k) - 1)) * H;  // position in the half-length block
                            const float2 u = e[m], v = cmul(e[m + (1 << k)], g_tw[j * step]);
                            e[m] = make_float2(u.x + v.x, u.y + v.y);
                            e[m + (1 << k)] = make_float2(u.x - v.x, u.y - v.y);
                        }
                    }
#pragma unroll
                    for (int m = 0; m < 8; ++m) row[base + m * H] = e[m];
                }
                __syncthreads();
            }
        } else {  // C = 2 or 4: one stage per pass
            for (int idx = t; idx < cpb * n; idx += kThreads) {
                const int c = idx / n, j = idx - c * n, cell = cell0 + c;
                const int e = j / C, a = j - e * C;
                const float2 v = cell < ncells ? fetch_element<FROM_DOPPLER, IN>(in, lut, cell, j, n, N, RX, NV, h)
                                               : make_float2(0.f, 0.f);
                s[c * n + e * C + brev(a, log2C)] = v;
            }
            __syncthreads();
            for (int len = 2; len <= C; len <<= 1) {
                const int half = len >> 1, step = kMaxFft / len;
                for (int b = t; b < cpb * E * half_c; b += kThreads) {
                    const int row = b / half_c, bb = b - row * half_c;
                    const int j = bb & (half - 1), i = ((bb - j) << 1) + j;
                    float2* base = s + row * C;
                    const float2 u = base[i], v = cmul(base[i + half], g_tw[j * step]);
                    base[i] = make_float2(u.x + v.x, u.y + v.y);
                    base[i + half] = make_float2(u.x - v.x, u.y - v.y);
                }
                __syncthreads();
            }
        }
        // One thread per (cell, azimuth bin): E elevation values, contiguous in the output.
        for (int idx = t; idx < cpb * C; idx += kThreads) {
            const int c = idx / C, a = idx - c * C, cell = cell0 + c;
            if (cell >= ncells) continue;
            float2 x[E];
#pragma unroll
            for (int e = 0; e < E; ++e) x[e] = s[c * n + e * C + a];
            if (mode == BEAMFORM_AZIMUTH_ELEVATION) fft_rows<E>(x);
            Word<OUT>* o = out + ((size_t)cell * C + a) * E;
            if constexpr (sizeof(Word<OUT>) == 4 && E % 4 == 0) {  // 16-byte stores: 4 samples
#pragma unroll
                for (int e = 0; e < E; e += 4)
                    *(uint4*)(o + e) = make_uint4(pack<OUT>(x[e].x * scale, x[e].y * scale),
                                                  pack<OUT>(x[e + 1].x * scale, x[e + 1].y * scale),
                                                  pack<OUT>(x[e + 2].x * scale, x[e + 2].y * scale),
                                                  pack<OUT>(x[e + 3].x * scale, x[e + 3].y * scale));
            } else if constexpr (sizeof(Word<OUT>) == 8 && E % 2 == 0) {  // 16-byte stores: 2 samples
#pragma unroll
                for (int e = 0; e < E; e += 2) {
                    const uint2 w0 = pack<OUT>(x[e].x * scale, x[e].y * scale);
                    const uint2 w1 = pack<OUT>(x[e + 1].x * scale, x[e + 1].y * scale);
                    *(uint4*)(o + e) = make_uint4(w0.x, w0.y, w1.x, w1.y);
                }
            } else {
#pragma unroll
                for (int e = 0; e < E; ++e) o[e] = pack<OUT>(x[e].x * scale, x[e].y * scale);
            }
        }
        __syncthreads();
    }
}

int log2i(int v) {
    int l = 0;
    while ((1 << l) < v) ++l;
    return l;
}

int init_twiddles() {
    static std::mutex m;
    static bool done = false;
    std::lock_guard<std::mutex> lock(m);
    if (done) return 0;
    static float2 tw[kMaxFft / 2];
    for (int k = 0; k < kMaxFft / 2; ++k) {
        const double a = -2.0 * M_PI * k / (double)kMaxFft;
        tw[k] = make_float2((float)std::cos(a), (float)std::sin(a));
    }
    RLS_HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(g_tw), tw, sizeof(tw)));
    done = true;
    return 0;
}

int resolve_blocks(int requested, long items) {
    if (requested > 0) return (int)std::min<long>(requested, items);
    int cus = 0;
    if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, 0) != hipSuccess || cus <= 0) cus = 32;
    return (int)std::max<long>(1, std::min<long>(items, (long)cus * 8));
}

// Calls f(std::integral_constant<int, IN>, std::integral_constant<int, OUT>) for the runtime
// types (16 combinations).
template <int IN, class F>
void with_out_type(int out, F& f) {
    switch (out) {
        case DATA_FLOAT16: f(std::integral_constant<int, IN>{}, std::integral_constant<int, DATA_FLOAT16>{}); break;
        case DATA_INT32: f(std::integral_constant<int, IN>{}, std::integral_constant<int, DATA_INT32>{}); break;
        case DATA_FLOAT32: f(std::integral_constant<int, IN>{}, std::integral_constant<int, DATA_FLOAT32>{}); break;
        default: f(std::integral_constant<int, IN>{}, std::integral_constant<int, DATA_INT16>{});
    }
}

template <class F>
void with_types(IoTypes io, F f) {
    switch (io.in) {
        case DATA_FLOAT16: with_out_type<DATA_FLOAT16>(io.out, f); break;
        case DATA_INT32: with_out_type<DATA_INT32>(io.out, f); break;
        case DATA_FLOAT32: with_out_type<DATA_FLOAT32>(io.out, f); break;
        default: with_out_type<DATA_INT16>(io.out, f);
    }
}

template <bool FROM_DOPPLER>
int launch_beamform(const void* d_in, void* d_out, const Shape& sh, const int16_t* d_lut, int h, int mode,
                    int num_blocks, void* stream, IoTypes io) {
    if (init_twiddles()) return -1;
    const int n = sh.rows * sh.cols, cpb = std::max(1, kBeamformComplex / n), ncells = sh.ranges * sh.vel();
    const int blocks = resolve_blocks(num_blocks, (ncells + cpb - 1) / cpb);
    const size_t shmem = (size_t)cpb * n * sizeof(float2);
    const int log2C = log2i(sh.cols);
    const void* in = d_in;
    void* out = d_out;
    auto st = (hipStream_t)stream;
    if (sh.rows < 1 || sh.rows > 16 || (sh.rows & (sh.rows - 1))) return -1;
    with_types(io, [&](auto I, auto O) {
        constexpr int IN = decltype(I)::value, OUT = decltype(O)::value;
#define RLS_LAUNCH_BF(E_)                                                                                         \
    hipLaunchKernelGGL((beamform_kernel<FROM_DOPPLER, E_, IN, OUT>), dim3(blocks), dim3(kThreads), shmem, st, in, \
                       out, d_lut, sh.chirps, sh.rx, sh.vel(), sh.cols, log2C, h, mode, cpb, ncells)
        switch (sh.rows) {
            case 1: RLS_LAUNCH_BF(1); break;
            case 2: RLS_LAUNCH_BF(2); break;
            case 4: RLS_LAUNCH_BF(4); break;
            case 8: RLS_LAUNCH_BF(8); break;
            default: RLS_LAUNCH_BF(16); break;
        }
#undef RLS_LAUNCH_BF
    });
    RLS_HIP_CHECK(hipGetLastError());
    return 0;
}


#if RLS_HAVE_ROCFFT
namespace {
// Lightweight per-process rocFFT cache. We create one plan per (N, batch_count) shape.
struct RocfftDopplerPlan {
    rocfft_plan plan = nullptr;
    int N = 0;
    int64_t batches = 0;
    size_t work_size = 0;
    void* work_buf = nullptr;
    rocfft_execution_info info = nullptr;
};

static std::mutex g_rocfft_mutex;
static std::vector<RocfftDopplerPlan> g_rocfft_plans;
static std::mutex g_temp_mutex;
static void* g_temp_buf = nullptr;
static size_t g_temp_size = 0;

static float2* get_temp_buffer(size_t bytes) {
    std::lock_guard<std::mutex> lock(g_temp_mutex);
    if (g_temp_size < bytes) {
        hipFree(g_temp_buf);
        if (hipMalloc(&g_temp_buf, bytes) != hipSuccess) { g_temp_buf = nullptr; g_temp_size = 0; return nullptr; }
        g_temp_size = bytes;
    }
    return (float2*)g_temp_buf;
}

static void free_temp_buffer() {
    std::lock_guard<std::mutex> lock(g_temp_mutex);
    hipFree(g_temp_buf);
    g_temp_buf = nullptr;
    g_temp_size = 0;
}

static RocfftDopplerPlan* get_rocfft_plan(int N, int64_t batches, hipStream_t stream) {
    std::lock_guard<std::mutex> lock(g_rocfft_mutex);
    for (auto& p : g_rocfft_plans) {
        if (p.N == N && p.batches == batches) return &p;
    }
    rocfft_setup();
    RocfftDopplerPlan p;
    p.N = N;
    p.batches = batches;
    size_t length = (size_t)N;
    rocfft_status s = rocfft_plan_create(&p.plan, rocfft_placement_notinplace,
        rocfft_transform_type_complex_forward, rocfft_precision_single,
        1, &length, batches, nullptr);
    if (s != rocfft_status_success) {
        fprintf(stderr, "vx_rls: rocfft_plan_create failed\n");
        return nullptr;
    }
    rocfft_plan_get_work_buffer_size(p.plan, &p.work_size);
    if (p.work_size > 0) {
        if (hipMalloc(&p.work_buf, p.work_size) != hipSuccess) { p.work_buf = nullptr; }
    }
    rocfft_execution_info_create(&p.info);
    if (p.work_buf) {
        rocfft_execution_info_set_work_buffer(p.info, p.work_buf, p.work_size);
    }
    g_rocfft_plans.push_back(p);
    return &g_rocfft_plans.back();
}

}  // namespace
#endif  // RLS_HAVE_ROCFFT

// [batch][chirp] where batch = rx * ranges. The output of rocFFT is also [batch][chirp].
// Unpack+window one chirp c across all batches. Each block handles one chirp c.
// Input for chirp c: X[c][rx][r] = in[(c*RX + rx)*R + r] (contiguous for fixed c).
// Output: tmp[batch][c] where batch = rx*R + r. We scatter writes across batches.
// Use LDS to stage a warp/block of input values and coalesce the strided writes.
template <int IN>
__global__ void doppler_unpack_window_kernel(const void* __restrict__ in_, float2* __restrict__ out,
                                             const float* __restrict__ window, int N, int RX, int R) {
    const Word<IN>* __restrict__ in = (const Word<IN>*)in_;
    const int c = blockIdx.x;
    if (c >= N) return;
    const int rx = blockIdx.y;
    if (rx >= RX) return;
    const int64_t base_in = ((int64_t)c * RX + rx) * R;
    // Process this (c, rx) row of R ranges in tiles using LDS for coalesced scatter.
    __shared__ float2 tile[256];
    const float wval = window ? window[c] : 1.0f;
    for (int tile_start = 0; tile_start < R; tile_start += 256) {
        int r = tile_start + threadIdx.x;
        float2 v = (r < R) ? unpack<IN>(in[base_in + r]) : make_float2(0.f, 0.f);
        if (window && r < R) v = make_float2(v.x * wval, v.y * wval);
        tile[threadIdx.x] = v;
        __syncthreads();
        // Write tile to tmp[batch][c], batch = rx*R + r, so consecutive r are consecutive in tmp.
        // Each thread writes one element; memory is coalesced because base offset = (rx*R + tile_start)*N + c.
        if (r < R) {
            int64_t batch = (int64_t)rx * R + r;
            out[batch * N + c] = tile[threadIdx.x];
        }
        __syncthreads();
    }
}

template <int OUT>
__global__ void doppler_pack_kernel(const float2* __restrict__ in_, void* __restrict__ out_, int N, int RX, int R) {
    Word<OUT>* __restrict__ out = (Word<OUT>*)out_;
    // One block per (rx, r), threads cover bins. Fuses 1/N scaling with packing.
    const int rx = blockIdx.x;
    const int r = blockIdx.y;
    if (rx >= RX || r >= R) return;
    const int64_t base_tmp = ((int64_t)rx * R + r) * N;
    const int64_t base_out = ((int64_t)r * N) * RX + rx;
    const float scale = 1.0f / N;
    for (int bin = threadIdx.x; bin < N; bin += blockDim.x) {
        float2 v = in_[base_tmp + bin];
        v.x *= scale; v.y *= scale;
        out[base_out + (int64_t)bin * RX] = pack<OUT>(v.x, v.y);
    }
}

}  // namespace

// Forward declaration of the optimized mixed-radix Doppler FFT kernels.
template <int N, int IN, int OUT>
__global__ __launch_bounds__(kThreads) void doppler_r8_kernel(const void* __restrict__ in_, void* __restrict__ out_,
                                                               const float* __restrict__ window, int RX, int R);

int hip_doppler_fft(const void* d_in, void* d_out, int chirps, int rx, int ranges, const float* d_window,
                    int num_blocks, void* stream, IoTypes io) {
    if (init_twiddles()) return -1;
    const int log2n = log2i(chirps);
    if (chirps < 2 || chirps > kMaxFft || (1 << log2n) != chirps || rx < 1 || ranges < 1) return -1;
    auto st = (hipStream_t)stream;

#if RLS_HAVE_ROCFFT
    {
        const char* env = getenv("RLS_HIP_DOPPLER_USE_ROCFFT");
        if (env && env[0] == '1') {
            const int64_t batches = (int64_t)rx * ranges;
            const size_t float2_count = (size_t)batches * chirps;
            const size_t float2_bytes = float2_count * sizeof(float2);
            RocfftDopplerPlan* plan = get_rocfft_plan(chirps, batches, st);
            if (!plan) return -1;

            float2* tmp = get_temp_buffer(float2_bytes);
            if (!tmp) return -1;

            with_types(io, [&](auto I, auto O) {
                constexpr int IN = decltype(I)::value, OUT = decltype(O)::value;
                dim3 grid_u(chirps, rx, 1);
                hipLaunchKernelGGL((doppler_unpack_window_kernel<IN>), grid_u, dim3(256), 0, st,
                                   d_in, tmp, d_window, chirps, rx, ranges);
            });

            float2* in_ptr = tmp;
            float2* out_ptr = tmp;
            rocfft_status rs = rocfft_execute(plan->plan, (void**)&in_ptr, (void**)&out_ptr, plan->info);
            if (rs != rocfft_status_success) { fprintf(stderr, "vx_rls: rocfft_execute failed\n"); return -1; }

            with_types(io, [&](auto I2, auto O) {
                (void)I2;
                constexpr int OUT = decltype(O)::value;
                dim3 grid_p(rx, ranges, 1);
                hipLaunchKernelGGL((doppler_pack_kernel<OUT>), grid_p, dim3(256), 0, st,
                                   tmp, d_out, chirps, rx, ranges);
            });
            RLS_HIP_CHECK(hipGetLastError());
            return 0;
        }
    }
#endif  // RLS_HAVE_ROCFFT

    // Optional v2 mixed-radix kernel (env-opt-in while validating).
    {
        const char* env_v2 = getenv("RLS_HIP_DOPPLER_USE_V2");
        if (env_v2 && env_v2[0] == '1' && (chirps == 512 || chirps == 1024 || chirps == 2048)) {
            const int blocks = resolve_blocks(num_blocks, (long)rx * ranges);
            const size_t shmem = (size_t)chirps * sizeof(float2);
            with_types(io, [&](auto I, auto O) {
                constexpr int IN = decltype(I)::value, OUT = decltype(O)::value;
                dim3 grid(blocks);
                dim3 wg(chirps / 8);
                if (chirps == 512)
                    hipLaunchKernelGGL((doppler_r8_kernel<512, IN, OUT>), grid, wg, shmem, st,
                                       d_in, d_out, d_window, rx, ranges);
                else if (chirps == 1024)
                    hipLaunchKernelGGL((doppler_r8_kernel<1024, IN, OUT>), grid, wg, shmem, st,
                                       d_in, d_out, d_window, rx, ranges);
                else
                    hipLaunchKernelGGL((doppler_r8_kernel<2048, IN, OUT>), grid, wg, shmem, st,
                                       d_in, d_out, d_window, rx, ranges);
            });
            RLS_HIP_CHECK(hipGetLastError());
            return 0;
        }
    }

    const int rows = std::min(64, kDopplerComplex / chirps);
    const int xt = std::min(rows, rx % 4 == 0 ? 4 : rx % 2 == 0 ? 2 : 1);  // channels per work item
    const int xt_log = log2i(xt), rt = rows / xt, rtiles = (ranges + rt - 1) / rt;
    const int blocks = resolve_blocks(num_blocks, (long)(rx / xt) * rtiles);
    with_types(io, [&](auto I, auto O) {
        constexpr int IN = decltype(I)::value, OUT = decltype(O)::value;
#define RLS_LAUNCH_DOPPLER(L)                                                                                \
    case L:                                                                                                   \
        hipLaunchKernelGGL((doppler_kernel<L, IN, OUT>), dim3(blocks), dim3(kThreads), 0, st, d_in, d_out,    \
                           d_window, rx, ranges, xt_log, rtiles);                                             \
        break
        switch (log2n) {
            RLS_LAUNCH_DOPPLER(1); RLS_LAUNCH_DOPPLER(2); RLS_LAUNCH_DOPPLER(3); RLS_LAUNCH_DOPPLER(4);
            RLS_LAUNCH_DOPPLER(5); RLS_LAUNCH_DOPPLER(6); RLS_LAUNCH_DOPPLER(7); RLS_LAUNCH_DOPPLER(8);
            RLS_LAUNCH_DOPPLER(9); RLS_LAUNCH_DOPPLER(10); RLS_LAUNCH_DOPPLER(11); RLS_LAUNCH_DOPPLER(12);
        }
#undef RLS_LAUNCH_DOPPLER
    });
    RLS_HIP_CHECK(hipGetLastError());
    return 0;
}

// =============================================================================================
// Optimized Doppler FFT v2: mixed-radix (radix-8 / radix-4) Stockham DIF, one transform per row
// (rx, r), multiple rows per workgroup, natural-order coalesced loads, bit-reversal handled in
// LDS, then coalesced natural-order scaled output stores.  The goal is to beat rocFFT on every
// input/output type while staying within the numerical tolerances used by rls_accuracy.
// =============================================================================================
// Local helpers for the optimized mixed-radix Doppler FFT path.

// Correct radix-8 DIF butterfly on 8 complex values.  Output overwrites input.
// Implements the 3-stage radix-8 DIF with internal twiddles W8^1, W8^2, W8^3.
__device__ __forceinline__ void r8dif(float2* a) {
    const float c = 0.7071067811865476f; // sqrt(2)/2

    // Stage 0: distance 4
    float2 t0 = a[0], t4 = a[4];
    a[0] = make_float2(t0.x + t4.x, t0.y + t4.y);
    a[4] = make_float2(t0.x - t4.x, t0.y - t4.y);

    t0 = a[1]; t4 = a[5];
    float2 d = make_float2(t0.x - t4.x, t0.y - t4.y); // (x1 - x5)
    a[1] = make_float2(t0.x + t4.x, t0.y + t4.y);
    a[5] = make_float2(( d.x + d.y) * c, (-d.x + d.y) * c); // * W8^1

    t0 = a[2]; t4 = a[6];
    d = make_float2(t0.x - t4.x, t0.y - t4.y);
    a[2] = make_float2(t0.x + t4.x, t0.y + t4.y);
    a[6] = make_float2(d.y, -d.x); // * W8^2 = -j

    t0 = a[3]; t4 = a[7];
    d = make_float2(t0.x - t4.x, t0.y - t4.y);
    a[3] = make_float2(t0.x + t4.x, t0.y + t4.y);
    a[7] = make_float2((-d.x + d.y) * c, (-d.x - d.y) * c); // * W8^3

    // Stage 1: distance 2
    t0 = a[0]; float2 t2 = a[2];
    a[0] = make_float2(t0.x + t2.x, t0.y + t2.y);
    a[2] = make_float2(t0.x - t2.x, t0.y - t2.y);

    t0 = a[1]; t2 = a[3];
    d = make_float2(t0.x - t2.x, t0.y - t2.y);
    a[1] = make_float2(t0.x + t2.x, t0.y + t2.y);
    a[3] = make_float2(d.y, -d.x); // * -j

    t0 = a[4]; t2 = a[6];
    a[4] = make_float2(t0.x + t2.x, t0.y + t2.y);
    a[6] = make_float2(t0.x - t2.x, t0.y - t2.y);

    t0 = a[5]; t2 = a[7];
    d = make_float2(t0.x - t2.x, t0.y - t2.y);
    a[5] = make_float2(t0.x + t2.x, t0.y + t2.y);
    a[7] = make_float2(d.y, -d.x); // * -j

    // Stage 2: distance 1
    t0 = a[0]; float2 t1 = a[1];
    a[0] = make_float2(t0.x + t1.x, t0.y + t1.y);
    a[1] = make_float2(t0.x - t1.x, t0.y - t1.y);

    t0 = a[2]; t1 = a[3];
    a[2] = make_float2(t0.x + t1.x, t0.y + t1.y);
    a[3] = make_float2(t0.x - t1.x, t0.y - t1.y);

    t0 = a[4]; t1 = a[5];
    a[4] = make_float2(t0.x + t1.x, t0.y + t1.y);
    a[5] = make_float2(t0.x - t1.x, t0.y - t1.y);

    t0 = a[6]; t1 = a[7];
    a[6] = make_float2(t0.x + t1.x, t0.y + t1.y);
    a[7] = make_float2(t0.x - t1.x, t0.y - t1.y);
}

// Correct radix-4 DIF butterfly on 4 complex values.
__device__ __forceinline__ void r4dif(float2* a) {
    // Stage 0: distance 2
    float2 t0 = a[0], t2 = a[2];
    a[0] = make_float2(t0.x + t2.x, t0.y + t2.y);
    a[2] = make_float2(t0.x - t2.x, t0.y - t2.y);

    t0 = a[1]; t2 = a[3];
    float2 d = make_float2(t0.x - t2.x, t0.y - t2.y);
    a[1] = make_float2(t0.x + t2.x, t0.y + t2.y);
    a[3] = make_float2(d.y, -d.x); // (a1 - a3) * (-j)

    // Stage 1: distance 1
    t0 = a[0]; float2 t1 = a[1];
    a[0] = make_float2(t0.x + t1.x, t0.y + t1.y);
    a[1] = make_float2(t0.x - t1.x, t0.y - t1.y);

    t0 = a[2]; t1 = a[3];
    a[2] = make_float2(t0.x + t1.x, t0.y + t1.y);
    a[3] = make_float2(t0.x - t1.x, t0.y - t1.y);
}

// Bit-reverse an integer v in LOG2N bits.
__device__ __forceinline__ unsigned brev_local(unsigned v, int log2n) {
    return log2n ? (__brev(v) >> (32 - log2n)) : 0;
}

// Generic twiddle table entry.  g_tw stores kMaxFft/2 entries for angles 0..pi.
// Reduce k*(kMaxFft/stride) into that range, flipping the sign when crossing pi.
__device__ __forceinline__ float2 twid(int k, int stride) {
    int idx = k * (kMaxFft / stride);
    if (idx >= kMaxFft) idx -= kMaxFft;
    if (idx >= kMaxFft / 2) {
        idx -= kMaxFft / 2;
        const float2 t = g_tw[idx];
        return make_float2(-t.x, -t.y);
    }
    return g_tw[idx];
}

// Load one transform row (N complex samples) in natural order, coalesced across threads.
// Each thread loads 8 consecutive complex samples.
template <int IN>
__device__ __forceinline__ void load_row_natural(const Word<IN>* __restrict__ in, float2* s, int N, int RX, int R,
                                                  int rx, int r, const float* window) {
    const int64_t base_in = ((int64_t)0 * RX + rx) * R + r; // sample (c=0, rx, r)
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const int c = i;
        float2 v = unpack<IN>(in[base_in + (int64_t)c * RX * R]);
        if (window) v = make_float2(v.x * window[c], v.y * window[c]);
        s[i] = v;
    }
}

// Store one transform row (N complex samples) in natural order, coalesced, with 1/N scaling.
template <int OUT>
__device__ __forceinline__ void store_row_natural(const float2* s, Word<OUT>* __restrict__ out, int N,
                                                   int RX, int r, int rx) {
    const float scale = 1.0f / (float)N;
    const int64_t base_out = ((int64_t)r * N) * RX + rx;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        const float2 v = s[i];
        out[base_out + (int64_t)i * RX] = pack<OUT>(v.x * scale, v.y * scale);
    }
}

// -----------------------------------------------------------------------------
// Doppler FFT v2 kernel.  Register-distributed radix-2 DIT, one transform per block,
// W = N/8 threads.  Each thread holds 8 elements in registers; stages are processed
// in groups of up to 3 between LDS transposes.  LDS = N * sizeof(float2).
// Natural-order coalesced load, LDS bit-reversal, grouped radix-2 stages, coalesced
// scaled store.  This is mathematically identical to a stage-by-stage radix-2 DIT
// and produces natural-order output, so only a binary bit-reversal is required.
// -----------------------------------------------------------------------------
template <int N, int IN, int OUT>
__global__ __launch_bounds__(N / 8) void doppler_r8_kernel(const void* __restrict__ in_, void* __restrict__ out_,
                                                              const float* __restrict__ window, int RX, int R) {
    extern __shared__ float2 sh[];
    const Word<IN>* __restrict__ in = (const Word<IN>*)in_;
    Word<OUT>* __restrict__ out = (Word<OUT>*)out_;

    constexpr int W = N / 8;
    constexpr int LOG2N = 31 - __builtin_clz(N);
    const int tid = threadIdx.x;

    const int total_transforms = RX * R;
    for (int batch = blockIdx.x; batch < total_transforms; batch += gridDim.x) {
        const int rx = batch / R;
        const int r = batch - rx * R;

        // Coalesced natural-order load.
        if (rx < RX && r < R) load_row_natural<IN>(in, sh, N, RX, R, rx, r, window);
        __syncthreads();

        // Bit-reverse input in LDS.
        for (int i = tid; i < N; i += W) {
            const int j = brev_local(i, LOG2N);
            if (i < j) {
                const float2 tmp = sh[i];
                sh[i] = sh[j];
                sh[j] = tmp;
            }
        }
        __syncthreads();

        // Grouped radix-2 DIT stages (G=3, M=8).
        float2 e[8];
        for (int stage = 0; stage < LOG2N; stage += 3) {
            constexpr int GMAX = 3;
            const int G = (stage + GMAX <= LOG2N) ? GMAX : LOG2N - stage;
            const int H = 1 << stage;
            const int M = 1 << G;
            const int per_row = N / M;
            for (int g = tid; g < per_row; g += W) {
                const int j0 = g & (H - 1);
                const int base = ((g >> stage) * M + (j0 >> 0)) * H + j0; // contiguous M-element block
                // Simpler base: the M elements of group g are at base + m*H for m=0..M-1
                const int base2 = ((g >> stage) * M) * H + j0;
                for (int m = 0; m < M; ++m) e[m] = sh[base2 + m * H];
                for (int k = 0; k < G; ++k) {
                    const int half = 1 << k;
                    const int step = kMaxFft / (H << (k + 1));
                    for (int m = 0; m < M; ++m) {
                        if (m & half) continue;
                        const int j = j0 + ((m & (half - 1)) * H);
                        const float2 u = e[m];
                        const float2 vv = e[m + half];
                        const float2 v = (j ? cmul(vv, g_tw[j * step]) : vv);
                        e[m] = make_float2(u.x + v.x, u.y + v.y);
                        e[m + half] = make_float2(u.x - v.x, u.y - v.y);
                    }
                }
                for (int m = 0; m < M; ++m) sh[base2 + m * H] = e[m];
            }
            __syncthreads();
        }

        // Coalesced scaled store.
        if (rx < RX && r < R) store_row_natural<OUT>(sh, out, N, RX, r, rx);
    }
}

int hip_ddma_map(const void* d_in, void* d_out, const Shape& s, const int16_t* d_lut, int h, void* stream, IoTypes io) {
    const size_t total = s.array_complex();
    const int blocks = resolve_blocks(0, (long)((total + kThreads - 1) / kThreads));
    with_types(io, [&](auto I, auto O) {
        hipLaunchKernelGGL((ddma_map_kernel<decltype(I)::value, decltype(O)::value>), dim3(blocks), dim3(kThreads), 0,
                           (hipStream_t)stream, d_in, d_out, d_lut, s.chirps, s.rx,
                           s.vel(), s.rows * s.cols, h, total);
    });
    RLS_HIP_CHECK(hipGetLastError());
    return 0;
}

int hip_beamform_fft(const void* d_in, void* d_out, const Shape& s, int mode, int num_blocks, void* stream,
                     IoTypes io) {
    return launch_beamform<false>(d_in, d_out, s, nullptr, 0, mode, num_blocks, stream, io);
}

int hip_ddma_beamform(const void* d_in, void* d_out, const Shape& s, const int16_t* d_lut, int h, int mode,
                      int num_blocks, void* stream, IoTypes io) {
    return launch_beamform<true>(d_in, d_out, s, d_lut, h, mode, num_blocks, stream, io);
}

}  // namespace rls
