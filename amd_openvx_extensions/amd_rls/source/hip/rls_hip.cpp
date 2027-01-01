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
//               With a workspace (two passes): XT = 1, so a work item reads ROWS consecutive
//               ranges, and the last group writes rows T[rx][range][bin] (contiguous bins); a tiled
//               transpose (16 channels x 64 bins) then writes D. The cube reads and the D writes
//               are then contiguous, which the single pass cannot have at once (its reads and
//               writes want different tile shapes); single-pass relies on the caches.
// Beamforming : a workgroup walks work items of max(1, 2048/(E*C)) cells (range, velocity); the
//               virtual arrays are gathered (from the Doppler cube via the DDMA table, or from a
//               mapped cube) in bit-reversed order, E*FFT-C per cell (radix-2 stages in register
//               groups of 3), then per azimuth bin either a scaled pack of the E rows or an
//               elevation FFT-E.
// DDMA map    : one thread per output element (pure gather).
// Work distribution is grid-stride, so any workgroup count produces the full output.
#include <hip/hip_runtime.h>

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

template <int LOG2N, int IN, int OUT, int S0, int G, bool FIRST, bool LAST, bool TMP>
__device__ __forceinline__ void doppler_group(float2* __restrict__ buf, const Word<IN>* __restrict__ in,
                                              Word<OUT>* __restrict__ out, const float* __restrict__ window, int x0,
                                              int r0, int rt_log, int RX, int R) {
    using T = DopplerTile<LOG2N>;
    constexpr int N = T::N, ROWS = T::ROWS, M = 1 << G, H = 1 << S0, PER_ROW = N / M;
    // The first and last groups touch global memory: consecutive threads take consecutive rows
    // (adjacent ranges / channels). The others take consecutive butterfly groups of one row.
    // TMP: the last group writes rows T[x][r][bin] (contiguous bins), so it walks bins.
    constexpr bool ROW_INNER = FIRST || (LAST && !TMP);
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
                if (r < R) {
                    const size_t o = TMP ? ((size_t)x * R + r) * N + p : ((size_t)r * N + p) * RX + x;
                    out[o] = pack<OUT>(e[m].x * scale, e[m].y * scale);
                }
            } else {
                row[p ^ swz] = e[m];
            }
        }
    }
    __syncthreads();
}

template <int LOG2N, int IN, int OUT, bool TMP, int GI>
__device__ __forceinline__ void doppler_groups(float2* buf, const Word<IN>* in, Word<OUT>* out, const float* window,
                                               int x0, int r0, int rt_log, int RX, int R) {
    constexpr int NG = DopplerTile<LOG2N>::NG;
    if constexpr (GI < NG) {
        // LOG2N stages split as evenly as possible, larger groups first.
        constexpr int base = LOG2N / NG, extra = LOG2N % NG;
        constexpr int G = base + (GI < extra ? 1 : 0), S0 = GI * base + (GI < extra ? GI : extra);
        doppler_group<LOG2N, IN, OUT, S0, G, GI == 0, GI == NG - 1, TMP>(buf, in, out, window, x0, r0, rt_log, RX, R);
        doppler_groups<LOG2N, IN, OUT, TMP, GI + 1>(buf, in, out, window, x0, r0, rt_log, RX, R);
    }
}

// Work item = XT = 2^xt_log channels x RT = ROWS / XT ranges; rtiles = ceil(R / RT).
template <int LOG2N, int IN, int OUT, bool TMP>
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
        doppler_groups<LOG2N, IN, OUT, TMP, 0>(buf, in, out, window, x0, r0, rt_log, RX, R);
    }
}

// T[x][r][bin] -> D[r][bin][x] (words of the output type): tiles of 16 channels x 64 bins through
// shared memory, so both the reads (bins) and the writes (channels, then bins) are contiguous.
template <class WD>
__global__ __launch_bounds__(kThreads) void doppler_transpose_kernel(const WD* __restrict__ t, WD* __restrict__ d,
                                                                     int N, int RX, int R) {
    constexpr int TX = 16, TB = 64;
    __shared__ WD tile[TX][TB + 1];
    const int bt = (N + TB - 1) / TB, xtl = (RX + TX - 1) / TX;
    const long total = (long)R * bt * xtl;
    for (long item = blockIdx.x; item < total; item += gridDim.x) {
        const int r = (int)(item / ((long)bt * xtl)), rem = (int)(item % ((long)bt * xtl));
        const int b0 = (rem % bt) * TB, x0 = (rem / bt) * TX;
        for (int i = threadIdx.x; i < TX * TB; i += kThreads) {
            const int xi = i / TB, bi = i % TB, x = x0 + xi, b = b0 + bi;
            if (x < RX && b < N) tile[xi][bi] = t[((size_t)x * R + r) * N + b];
        }
        __syncthreads();
        const int xn = min(TX, RX - x0);
        for (int i = threadIdx.x; i < TB * xn; i += kThreads) {
            const int bi = i / xn, xi = i % xn, b = b0 + bi;
            if (b < N) d[((size_t)r * N + b) * RX + x0 + xi] = tile[xi][bi];
        }
        __syncthreads();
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

// If stream is non-null, return it. Otherwise return a cached per-process default stream that
// honors MIVISIONX_HIP_CU_COUNT the same way the OpenVX graph scheduler does. This lets the RLS
// compute API (used by rls_bench, rls_frame_bench, and other direct callers) respect the same
// CU-limiting env var as graph-scheduled RLS kernels.
//
// The cached stream is recreated if the active HIP device changes, so multi-GPU callers that
// switch devices still get a stream tied to the current device. Failures are logged to stderr.
struct rls_hip_stream {
    hipStream_t stream = nullptr;
    int device = -1;
    bool limited = false;
};

static hipStream_t create_cu_limited_stream(const char* env, int dev) {
    char* end_ptr = nullptr;
    const long requested_cu = std::strtol(env, &end_ptr, 10);
    if (end_ptr == env || *end_ptr != '\0' || requested_cu <= 0) {
        std::fprintf(stderr, "vx_rls: ignoring malformed MIVISIONX_HIP_CU_COUNT='%s'\n", env);
        return nullptr;
    }

    hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        std::fprintf(stderr, "vx_rls: hipGetDeviceProperties failed for device %d\n", dev);
        return nullptr;
    }

    int max_mask_bits = prop.multiProcessorCount;
    if (max_mask_bits <= 0) {
        std::fprintf(stderr, "vx_rls: device %d reports invalid multiProcessorCount\n", dev);
        return nullptr;
    }

    bool wgp_mode = (prop.major >= 10);
    if (wgp_mode) {
        const char* wgp_env = std::getenv("GPU_ENABLE_WGP_MODE");
        if (wgp_env && wgp_env[0]) wgp_mode = (wgp_env[0] != '0');
    }

    long requested_mask_bits = wgp_mode ? (requested_cu / 2) + (requested_cu % 2 ? 1 : 0) : requested_cu;
    if (requested_mask_bits < 1) requested_mask_bits = 1;
    if (requested_mask_bits > max_mask_bits) requested_mask_bits = max_mask_bits;

    size_t mask_words = (max_mask_bits + 31) / 32;
    std::vector<uint32_t> cu_mask(mask_words, 0);
    for (int i = 0; i < requested_mask_bits; ++i) cu_mask[i / 32] |= (1u << (i % 32));

    long actual_cu = wgp_mode ? requested_mask_bits * 2 : requested_mask_bits;
    hipStream_t s;
    hipError_t err = hipExtStreamCreateWithCUMask(&s, mask_words, cu_mask.data());
    if (err != hipSuccess) {
        std::fprintf(stderr,
                     "vx_rls: hipExtStreamCreateWithCUMask failed on device %d (%s); falling back to all CUs.\n",
                     dev, hipGetErrorString(err));
        return nullptr;
    }
    std::fprintf(stderr,
                 "vx_rls: limiting HIP compute stream on device %d to %ld CUs (%ld mask bits) out of %d mask bits\n",
                 dev, actual_cu, requested_mask_bits, max_mask_bits);
    return s;
}

static hipStream_t get_rls_hip_stream(void* stream) {
    if (stream) return (hipStream_t)stream;

    static rls_hip_stream cached;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        std::fprintf(stderr, "vx_rls: hipGetDevice failed; using caller-provided stream is required\n");
        return nullptr;
    }

    if (cached.stream != nullptr && cached.device == dev) return cached.stream;

    const char* env = std::getenv("MIVISIONX_HIP_CU_COUNT");
    hipStream_t s = nullptr;
    if (env && env[0]) {
        s = create_cu_limited_stream(env, dev);
        cached.limited = (s != nullptr);
    }
    if (!s) {
        if (hipStreamCreate(&s) != hipSuccess) {
            std::fprintf(stderr, "vx_rls: hipStreamCreate failed for device %d\n", dev);
            cached.stream = nullptr;
            cached.device = -1;
            cached.limited = false;
            return nullptr;
        }
        cached.limited = false;
    }

    // Destroy any previously cached stream for a different device before replacing it.
    if (cached.stream && cached.device != dev) {
        if (hipStreamDestroy(cached.stream) != hipSuccess) {
            std::fprintf(stderr, "vx_rls: hipStreamDestroy failed for previous device %d stream\n", cached.device);
        }
    }
    cached.stream = s;
    cached.device = dev;
    return cached.stream;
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
    auto st = get_rls_hip_stream(stream);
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

}  // namespace

size_t hip_doppler_workspace_bytes(int chirps, int rx, int ranges, IoTypes io) {
    return (size_t)chirps * rx * ranges * 2 * data_type_size(io.out);
}

bool hip_doppler_two_pass_preferred(int chirps, int, int, IoTypes) {
    // Measured (N = 512..2048, 16 RX, 512 / 4096 ranges, int16 / float32): on an integrated GPU
    // (gfx1151) the two passes are 1.3-3.7x faster at every size; on an RX 7900 XT (80 MB Infinity
    // Cache) the single pass is faster up to 1024 chirps and the two passes from 2048 (1.3-1.8x),
    // where a single-pass work item holds only one range bin per channel.
    int dev = 0, integrated = 0;
    if (hipGetDevice(&dev) != hipSuccess ||
        hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev) != hipSuccess)
        integrated = 0;
    return integrated || chirps >= 2048;
}

int hip_doppler_fft(const void* d_in, void* d_out, int chirps, int rx, int ranges, const float* d_window,
                    int num_blocks, void* stream, IoTypes io, void* d_work) {
    if (init_twiddles()) return -1;
    const int log2n = log2i(chirps);
    if (chirps < 2 || chirps > kMaxFft || (1 << log2n) != chirps || rx < 1 || ranges < 1) return -1;
    const bool two_pass = d_work != nullptr;
    const int rows = std::min(64, kDopplerComplex / chirps);
    // Channels per work item. Two-pass: one, so the rows of a work item are consecutive ranges
    // (contiguous cube reads); the transpose pass makes the D writes contiguous.
    const int xt = two_pass ? 1 : std::min(rows, rx % 4 == 0 ? 4 : rx % 2 == 0 ? 2 : 1);
    const int xt_log = log2i(xt), rt = rows / xt, rtiles = (ranges + rt - 1) / rt;
    const int blocks = resolve_blocks(num_blocks, (long)(rx / xt) * rtiles);
    auto st = get_rls_hip_stream(stream);
    void* dst = two_pass ? d_work : d_out;
    with_types(io, [&](auto I, auto O) {
        constexpr int IN = decltype(I)::value, OUT = decltype(O)::value;
#define RLS_LAUNCH_DOPPLER(L)                                                                                       \
    case L:                                                                                                          \
        if (two_pass)                                                                                                \
            hipLaunchKernelGGL((doppler_kernel<L, IN, OUT, true>), dim3(blocks), dim3(kThreads), 0, st, d_in, dst,   \
                               d_window, rx, ranges, xt_log, rtiles);                                                \
        else                                                                                                         \
            hipLaunchKernelGGL((doppler_kernel<L, IN, OUT, false>), dim3(blocks), dim3(kThreads), 0, st, d_in, dst,  \
                               d_window, rx, ranges, xt_log, rtiles);                                                \
        break
        switch (log2n) {
            RLS_LAUNCH_DOPPLER(1); RLS_LAUNCH_DOPPLER(2); RLS_LAUNCH_DOPPLER(3); RLS_LAUNCH_DOPPLER(4);
            RLS_LAUNCH_DOPPLER(5); RLS_LAUNCH_DOPPLER(6); RLS_LAUNCH_DOPPLER(7); RLS_LAUNCH_DOPPLER(8);
            RLS_LAUNCH_DOPPLER(9); RLS_LAUNCH_DOPPLER(10); RLS_LAUNCH_DOPPLER(11); RLS_LAUNCH_DOPPLER(12);
        }
#undef RLS_LAUNCH_DOPPLER
        if (two_pass) {
            using WD = Word<OUT>;
            const long items = (long)ranges * ((chirps + 63) / 64) * ((rx + 15) / 16);
            hipLaunchKernelGGL((doppler_transpose_kernel<WD>), dim3(resolve_blocks(0, items)), dim3(kThreads), 0, st,
                               (const WD*)d_work, (WD*)d_out, chirps, rx, ranges);
        }
    });
    RLS_HIP_CHECK(hipGetLastError());
    return 0;
}

int hip_ddma_map(const void* d_in, void* d_out, const Shape& s, const int16_t* d_lut, int h, void* stream, IoTypes io) {
    const size_t total = s.array_complex();
    const int blocks = resolve_blocks(0, (long)((total + kThreads - 1) / kThreads));
    with_types(io, [&](auto I, auto O) {
        hipLaunchKernelGGL((ddma_map_kernel<decltype(I)::value, decltype(O)::value>), dim3(blocks), dim3(kThreads), 0,
                           get_rls_hip_stream(stream), d_in, d_out, d_lut, s.chirps, s.rx,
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
