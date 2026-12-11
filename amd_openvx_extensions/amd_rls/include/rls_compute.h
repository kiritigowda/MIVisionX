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

// Internal compute API of vx_rls (CPU reference and HIP back end). Not installed.
//
// Data conventions: complex int16, I/Q interleaved, rightmost index contiguous.
//   Raw cube      X[chirp N][rx RX][range R]
//   Doppler cube  D[range R][bin N][rx RX]
//   Virtual array V[range R][vel NV][row E][col C]      (DDMA map output)
//   Beam cube     B[range R][vel NV][az C][elev E]      (beamforming output)
// DDMA: NV = N / TX velocity bins, residual v = -NV/2 .. NV/2-1 stored at v + NV/2;
// virtual element (e, c) of TX tx / RX rx reads D[r][(v + NV*h + NV*tx) mod N][rx].
// Arithmetic is float32; outputs are rounded to nearest-even and saturated to int16.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rls {

constexpr int kMaxFft = 4096;     // largest Doppler FFT
constexpr int kMaxChannels = 1024;  // largest virtual array (E * C)
constexpr int kMaxRows = 16;      // largest elevation FFT

enum BeamformMode : int { BEAMFORM_AZIMUTH = 0, BEAMFORM_AZIMUTH_ELEVATION = 1 };

struct Shape {
    int chirps = 0;  // N, Doppler FFT length
    int rx = 0;      // RX
    int tx = 0;      // TX
    int ranges = 0;  // R
    int rows = 0;    // E, virtual array rows (elevation)
    int cols = 0;    // C, virtual array columns (azimuth)
    int vel() const { return tx ? chirps / tx : 0; }
    size_t cube_complex() const { return (size_t)chirps * rx * ranges; }               // raw / Doppler cube
    size_t array_complex() const { return (size_t)ranges * vel() * rows * cols; }      // virtual array / beam cube
};

inline bool is_pow2(long v) { return v > 0 && (v & (v - 1)) == 0; }

// Returns nullptr if valid, else a short reason.
const char* check_doppler_shape(int chirps, int rx, int ranges);
const char* check_array_shape(const Shape& s);

// Gather table: lut[e * C + c] = tx * RX + rx for every virtual element.
// map (optional) is int32 [TX][RX][2] = (row, col); nullptr selects the default layout,
// TX tiles of RX columns laid out row-major: row = tx / (C/RX), col = RX*(tx % (C/RX)) + rx.
// Returns nullptr on success, else a reason (map not a bijection onto E x C, ...).
const char* build_gather_lut(const Shape& s, const int32_t* map, std::vector<int16_t>& lut);

inline int16_t round_sat_i16(float x) {
    float r = std::nearbyint(x);
    if (r > 32767.f) return 32767;
    if (r < -32768.f) return -32768;
    return (int16_t)r;
}

// ---- CPU instruction set ----
// The CPU kernels run W transforms side by side in SIMD lanes. The widest variant the CPU
// supports is selected at first use; RLS_CPU_ISA=scalar|baseline|avx2|avx512 overrides it.
// All variants, including the scalar reference, give bit-identical results.
enum CpuIsa : int { CPU_ISA_SCALAR = 0, CPU_ISA_BASELINE = 1, CPU_ISA_AVX2 = 2, CPU_ISA_AVX512 = 3 };
CpuIsa cpu_isa();
bool set_cpu_isa(CpuIsa isa);  // false if this CPU or build does not support it
const char* cpu_isa_name(CpuIsa isa);

// ---- CPU (host target). num_threads <= 0: hardware concurrency. ----
void doppler_fft_cpu(const int16_t* in, int16_t* out, int chirps, int rx, int ranges, const float* window,
                     int num_threads);
void ddma_map_cpu(const int16_t* in, int16_t* out, const Shape& s, const int16_t* lut, int h, int num_threads);
void beamform_fft_cpu(const int16_t* in, int16_t* out, const Shape& s, int mode, int num_threads);
void ddma_beamform_cpu(const int16_t* in, int16_t* out, const Shape& s, const int16_t* lut, int h, int mode,
                       int num_threads);

// ---- HIP (device pointers, asynchronous on `stream`). Return 0 on success. ----
// num_blocks: workgroups launched; <= 0 selects automatically.
int hip_doppler_fft(const int16_t* d_in, int16_t* d_out, int chirps, int rx, int ranges, const float* d_window,
                    int num_blocks, void* stream);
int hip_ddma_map(const int16_t* d_in, int16_t* d_out, const Shape& s, const int16_t* d_lut, int h, void* stream);
int hip_beamform_fft(const int16_t* d_in, int16_t* d_out, const Shape& s, int mode, int num_blocks, void* stream);
int hip_ddma_beamform(const int16_t* d_in, int16_t* d_out, const Shape& s, const int16_t* d_lut, int h, int mode,
                      int num_blocks, void* stream);

}  // namespace rls
