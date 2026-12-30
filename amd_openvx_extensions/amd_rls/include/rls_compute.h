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
// Data conventions: complex int16 or fp16, I/Q interleaved, rightmost index contiguous.
//   Raw cube      X[chirp N][rx RX][range R]
//   Doppler cube  D[range R][bin N][rx RX]
//   Virtual array V[range R][vel NV][row E][col C]      (DDMA map output)
//   Beam cube     B[range R][vel NV][az C][elev E]      (beamforming output)
// DDMA: NV = N / TX velocity bins, residual v = -NV/2 .. NV/2-1 stored at v + NV/2;
// virtual element (e, c) of TX tx / RX rx reads D[r][(v + NV*h + NV*tx) mod N][rx].
// Arithmetic is float32; see DataType for the output rounding.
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

// Round to nearest-even and saturate to int32. 2147483520 is the largest float below 2^31.
inline int32_t round_sat_i32(float x) {
    x = x < -2147483648.f ? -2147483648.f : x;
    x = x > 2147483520.f ? 2147483520.f : x;
    return (int32_t)std::nearbyint(x);
}

// ---- Element types ----
// Cubes hold complex samples, I/Q interleaved, as pairs of int16, IEEE binary16 (fp16), int32 or
// float32 values; input and output types are independent. Arithmetic is float32 in every case.
//   int16 output: round to nearest-even, saturate to [-32768, 32767].
//   fp16 output:  saturate to [-65504, 65504], round to nearest-even fp16 (no integer rounding).
//   int32 output: round to nearest-even, saturate to the int32 range.
//   float32 output: the float32 result, unchanged.
// int32 input above 2^24 in magnitude is rounded to the nearest float32.
enum DataType : int { DATA_INT16 = 0, DATA_FLOAT16 = 1, DATA_INT32 = 2, DATA_FLOAT32 = 3 };
constexpr int kNumDataTypes = 4;
// Bytes per value (a complex sample is two values).
inline size_t data_type_size(DataType t) { return t == DATA_INT32 || t == DATA_FLOAT32 ? 4 : 2; }
struct IoTypes {
    DataType in = DATA_INT16;
    DataType out = DATA_INT16;
};
// Exact IEEE binary16 <-> float32 conversion (round to nearest-even, no saturation).
float half_to_float(uint16_t h);
uint16_t float_to_half(float f);

// ---- CPU instruction set ----
// The CPU kernels run W transforms side by side in SIMD lanes. The widest variant the CPU
// supports is selected at first use; RLS_CPU_ISA=scalar|baseline|avx2|avx512 overrides it.
// All variants, including the scalar reference, give bit-identical results.
enum CpuIsa : int { CPU_ISA_SCALAR = 0, CPU_ISA_BASELINE = 1, CPU_ISA_AVX2 = 2, CPU_ISA_AVX512 = 3 };
CpuIsa cpu_isa();
bool set_cpu_isa(CpuIsa isa);  // false if this CPU or build does not support it
const char* cpu_isa_name(CpuIsa isa);

// ---- CPU (host target). num_threads <= 0: default_cpu_threads(). ----
// One thread per physical core the process may run on (Linux: from the affinity mask and the CPU
// topology; elsewhere, or without topology information: the logical CPU count). Larger requests
// are capped at the logical CPU count.
int default_cpu_threads();
void doppler_fft_cpu(const void* in, void* out, int chirps, int rx, int ranges, const float* window,
                     int num_threads, IoTypes io = {});
void ddma_map_cpu(const void* in, void* out, const Shape& s, const int16_t* lut, int h, int num_threads,
                  IoTypes io = {});
void beamform_fft_cpu(const void* in, void* out, const Shape& s, int mode, int num_threads, IoTypes io = {});
void ddma_beamform_cpu(const void* in, void* out, const Shape& s, const int16_t* lut, int h, int mode,
                       int num_threads, IoTypes io = {});

// ---- HIP (device pointers, asynchronous on `stream`). Return 0 on success. ----
// num_blocks: workgroups launched; <= 0 selects automatically.
// Doppler FFT: with a device workspace d_work of hip_doppler_workspace_bytes() it runs in two passes
// (FFT into rows T[rx][range][bin], then a tiled transpose to D), which keeps both the cube reads and
// the D writes contiguous; without one (d_work = nullptr) it runs as a single pass, whose strided
// accesses rely on the GPU caches. Both give identical results.
// hip_doppler_two_pass_preferred: whether the two-pass form is the faster one on the current
// device (measured: integrated GPUs, e.g. gfx1151, at every size; discrete GPUs from 2048 chirps;
// an RX 7900 XT is faster single-pass up to 1024 chirps).
size_t hip_doppler_workspace_bytes(int chirps, int rx, int ranges, IoTypes io = {});
bool hip_doppler_two_pass_preferred(int chirps, int rx, int ranges, IoTypes io = {});
int hip_doppler_fft(const void* d_in, void* d_out, int chirps, int rx, int ranges, const float* d_window,
                    int num_blocks, void* stream, IoTypes io = {}, void* d_work = nullptr);
int hip_ddma_map(const void* d_in, void* d_out, const Shape& s, const int16_t* d_lut, int h, void* stream,
                 IoTypes io = {});
int hip_beamform_fft(const void* d_in, void* d_out, const Shape& s, int mode, int num_blocks, void* stream,
                     IoTypes io = {});
int hip_ddma_beamform(const void* d_in, void* d_out, const Shape& s, const int16_t* d_lut, int h, int mode,
                      int num_blocks, void* stream, IoTypes io = {});

}  // namespace rls
