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

// HIP back end of the vx_rls kernels (float32 internal, int16 I/O), device pointers only.
//
// Doppler FFT : a workgroup walks work items (rx, tile of ranges); tile = 4096/N ranges so the
//               FFTs of one item fit in 32 KiB of shared memory.
// Beamforming : a workgroup walks work items of max(1, 512/(E*C)) cells (range, velocity); the
//               virtual arrays are gathered (from the Doppler cube via the DDMA table, or from a
//               mapped cube) into shared memory in bit-reversed order, E*FFT-C per cell, then per
//               azimuth bin either a scaled pack of the E rows or an elevation FFT-E.
// DDMA map    : one thread per output element (pure gather).
// Work distribution is grid-stride, so any workgroup count produces the full output.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <mutex>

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
constexpr int kSharedComplex = 4096;  // complex values of shared memory per workgroup (32 KiB)

// W4096^k = exp(-j 2 pi k / 4096); a size-n FFT uses stride 4096/n (same table as the CPU path).
__device__ float2 g_tw[kMaxFft / 2];

__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Round to nearest-even + saturate, pack {re, im} as a little-endian int16 pair.
__device__ __forceinline__ uint32_t pack_i16(float re, float im) {
    const int r = (int)fminf(fmaxf(rintf(re), -32768.f), 32767.f);
    const int i = (int)fminf(fmaxf(rintf(im), -32768.f), 32767.f);
    return (uint32_t)(r & 0xFFFF) | ((uint32_t)(i & 0xFFFF) << 16);
}

__device__ __forceinline__ float2 unpack_i16(uint32_t w) {
    return make_float2((float)(int16_t)(w & 0xFFFF), (float)(int16_t)(w >> 16));
}

__device__ __forceinline__ unsigned brev(unsigned v, int log2n) { return log2n ? __brev(v) >> (32 - log2n) : 0; }

// ---------------------------------------------------------------------------------------------
// Doppler FFT-N over chirps: X[chirp][rx][range] -> D[range][bin][rx]
// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void doppler_kernel(const uint32_t* __restrict__ in, uint32_t* __restrict__ out,
                                                           const float* __restrict__ window, int N, int log2N, int RX,
                                                           int R, int tile, int tiles_per_rx) {
    extern __shared__ float2 buf[];  // [tile][N]
    const int t = threadIdx.x, total_items = RX * tiles_per_rx, half_n = N >> 1;
    const float scale = 1.0f / (float)N;

    for (int item = blockIdx.x; item < total_items; item += gridDim.x) {
        const int x = item / tiles_per_rx, r0 = (item % tiles_per_rx) * tile;
        // Load X[c][x][r0 .. r0+tile) (contiguous ranges), bit-reversed placement.
        for (int idx = t; idx < tile * N; idx += kThreads) {
            const int c = idx / tile, rr = idx - c * tile, r = r0 + rr;
            float2 v = make_float2(0.f, 0.f);
            if (r < R) {
                v = unpack_i16(in[((size_t)c * RX + x) * R + r]);
                if (window) v = make_float2(v.x * window[c], v.y * window[c]);
            }
            buf[rr * N + brev(c, log2N)] = v;
        }
        __syncthreads();
        for (int len = 2; len <= N; len <<= 1) {
            const int half = len >> 1, step = kMaxFft / len;
            for (int b = t; b < tile * half_n; b += kThreads) {
                const int rr = b / half_n, bb = b - rr * half_n;
                const int j = bb & (half - 1), i = ((bb - j) << 1) + j;
                float2* row = buf + rr * N;
                const float2 u = row[i], v = cmul(row[i + half], g_tw[j * step]);
                row[i] = make_float2(u.x + v.x, u.y + v.y);
                row[i + half] = make_float2(u.x - v.x, u.y - v.y);
            }
            __syncthreads();
        }
        // D[r][bin][x]. 4 B stores at RX*4 B stride; widening them is a tuning item.
        for (int idx = t; idx < tile * N; idx += kThreads) {
            const int rr = idx >> log2N, bin = idx & (N - 1), r = r0 + rr;
            if (r < R) {
                const float2 s = buf[idx];
                out[((size_t)r * N + bin) * RX + x] = pack_i16(s.x * scale, s.y * scale);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------
// DDMA map: D[range][bin][rx] -> V[range][vel][row][col]
// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void ddma_map_kernel(const uint32_t* __restrict__ in, uint32_t* __restrict__ out,
                                                            const int16_t* __restrict__ lut, int N, int RX, int NV,
                                                            int n, int h, size_t total) {
    for (size_t idx = (size_t)blockIdx.x * kThreads + threadIdx.x; idx < total; idx += (size_t)gridDim.x * kThreads) {
        const size_t cell = idx / n;
        const int j = (int)(idx - cell * n);
        const int r = (int)(cell / NV), v = (int)(cell % NV) - NV / 2;
        const int src = lut[j], tx = src / RX, rx = src - tx * RX;
        const int k = (v + NV * h + NV * tx) & (N - 1);
        out[idx] = in[((size_t)r * N + k) * RX + rx];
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

template <bool FROM_DOPPLER, int E>
__global__ __launch_bounds__(kThreads) void beamform_kernel(const uint32_t* __restrict__ in, uint32_t* __restrict__ out,
                                                            const int16_t* __restrict__ lut, int N, int RX, int NV,
                                                            int C, int log2C, int h, int mode, int cpb, int ncells) {
    extern __shared__ float2 s[];  // [cpb][E][C], rows in bit-reversed order
    const int t = threadIdx.x, n = E * C, half_c = C >> 1;
    const int total_items = (ncells + cpb - 1) / cpb;
    const float scale = 1.0f / (float)(mode == BEAMFORM_AZIMUTH ? C : C * E);

    for (int item = blockIdx.x; item < total_items; item += gridDim.x) {
        const int cell0 = item * cpb;
        for (int idx = t; idx < cpb * n; idx += kThreads) {
            const int c = idx / n, j = idx - c * n, cell = cell0 + c;
            const int e = j / C, a = j - e * C;
            float2 v = make_float2(0.f, 0.f);
            if (cell < ncells) {
                if (FROM_DOPPLER) {
                    const int r = cell / NV, vel = cell - r * NV - NV / 2;
                    const int src = lut[j], tx = src / RX, rx = src - tx * RX;
                    const int k = (vel + NV * h + NV * tx) & (N - 1);
                    v = unpack_i16(in[((size_t)r * N + k) * RX + rx]);
                } else {
                    v = unpack_i16(in[(size_t)cell * n + j]);
                }
            }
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
        // One thread per (cell, azimuth bin): E elevation values, contiguous in the output.
        for (int idx = t; idx < cpb * C; idx += kThreads) {
            const int c = idx / C, a = idx - c * C, cell = cell0 + c;
            if (cell >= ncells) continue;
            float2 x[E];
#pragma unroll
            for (int e = 0; e < E; ++e) x[e] = s[c * n + e * C + a];
            if (mode == BEAMFORM_AZIMUTH_ELEVATION) fft_rows<E>(x);
            uint32_t* o = out + ((size_t)cell * C + a) * E;
            if constexpr (E % 4 == 0) {
#pragma unroll
                for (int e = 0; e < E; e += 4)
                    *(uint4*)(o + e) = make_uint4(pack_i16(x[e].x * scale, x[e].y * scale),
                                                  pack_i16(x[e + 1].x * scale, x[e + 1].y * scale),
                                                  pack_i16(x[e + 2].x * scale, x[e + 2].y * scale),
                                                  pack_i16(x[e + 3].x * scale, x[e + 3].y * scale));
            } else {
#pragma unroll
                for (int e = 0; e < E; ++e) o[e] = pack_i16(x[e].x * scale, x[e].y * scale);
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

template <bool FROM_DOPPLER>
int launch_beamform(const int16_t* d_in, int16_t* d_out, const Shape& sh, const int16_t* d_lut, int h, int mode,
                    int num_blocks, void* stream) {
    if (init_twiddles()) return -1;
    const int n = sh.rows * sh.cols, cpb = std::max(1, 512 / n), ncells = sh.ranges * sh.vel();
    const int blocks = resolve_blocks(num_blocks, (ncells + cpb - 1) / cpb);
    const size_t shmem = (size_t)cpb * n * sizeof(float2);
    const int log2C = log2i(sh.cols);
    auto in = (const uint32_t*)d_in;
    auto out = (uint32_t*)d_out;
    auto st = (hipStream_t)stream;
#define RLS_LAUNCH_BF(E_)                                                                                       \
    hipLaunchKernelGGL((beamform_kernel<FROM_DOPPLER, E_>), dim3(blocks), dim3(kThreads), shmem, st, in, out, \
                       d_lut, sh.chirps, sh.rx, sh.vel(), sh.cols, log2C, h, mode, cpb, ncells)
    switch (sh.rows) {
        case 1: RLS_LAUNCH_BF(1); break;
        case 2: RLS_LAUNCH_BF(2); break;
        case 4: RLS_LAUNCH_BF(4); break;
        case 8: RLS_LAUNCH_BF(8); break;
        case 16: RLS_LAUNCH_BF(16); break;
        default: return -1;
    }
#undef RLS_LAUNCH_BF
    RLS_HIP_CHECK(hipGetLastError());
    return 0;
}

}  // namespace

int hip_doppler_fft(const int16_t* d_in, int16_t* d_out, int chirps, int rx, int ranges, const float* d_window,
                    int num_blocks, void* stream) {
    if (init_twiddles()) return -1;
    const int tile = std::min(kSharedComplex / chirps, ranges);
    const int tiles_per_rx = (ranges + tile - 1) / tile;
    const int blocks = resolve_blocks(num_blocks, (long)rx * tiles_per_rx);
    hipLaunchKernelGGL(doppler_kernel, dim3(blocks), dim3(kThreads), (size_t)tile * chirps * sizeof(float2),
                       (hipStream_t)stream, (const uint32_t*)d_in, (uint32_t*)d_out, d_window, chirps, log2i(chirps),
                       rx, ranges, tile, tiles_per_rx);
    RLS_HIP_CHECK(hipGetLastError());
    return 0;
}

int hip_ddma_map(const int16_t* d_in, int16_t* d_out, const Shape& s, const int16_t* d_lut, int h, void* stream) {
    const size_t total = s.array_complex();
    const int blocks = resolve_blocks(0, (long)((total + kThreads - 1) / kThreads));
    hipLaunchKernelGGL(ddma_map_kernel, dim3(blocks), dim3(kThreads), 0, (hipStream_t)stream, (const uint32_t*)d_in,
                       (uint32_t*)d_out, d_lut, s.chirps, s.rx, s.vel(), s.rows * s.cols, h, total);
    RLS_HIP_CHECK(hipGetLastError());
    return 0;
}

int hip_beamform_fft(const int16_t* d_in, int16_t* d_out, const Shape& s, int mode, int num_blocks, void* stream) {
    return launch_beamform<false>(d_in, d_out, s, nullptr, 0, mode, num_blocks, stream);
}

int hip_ddma_beamform(const int16_t* d_in, int16_t* d_out, const Shape& s, const int16_t* d_lut, int h, int mode,
                      int num_blocks, void* stream) {
    return launch_beamform<true>(d_in, d_out, s, d_lut, h, mode, num_blocks, stream);
}

}  // namespace rls
