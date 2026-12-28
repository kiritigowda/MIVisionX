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

// Internal interface between the CPU dispatcher (rls_cpu.cpp) and the SIMD kernel variants
// (rls_cpu_simd.inc compiled once per instruction set).
//
// The SIMD translation units are built with ISA flags such as -mavx512f. They must not
// instantiate or odr-use inline functions or templates that other translation units also use
// (std::vector, std::min, Shape::vel(), ...): the linker keeps one copy of such weak symbols
// and could pick the AVX-512 one for code that runs on a CPU without AVX-512. Everything they
// need from the rest of the library is therefore declared here as plain non-inline functions.
#pragma once
#include <cstddef>
#include <cstdint>

#include "rls_compute.h"

namespace rls {
namespace cpu {

// Twiddles W4096^k = exp(-j 2 pi k / 4096), k = 0..2047, as separate real / imaginary tables.
const float* twiddle_re();
const float* twiddle_im();
// Bit-reversal permutation of 0..n-1 for a power of two n <= kMaxFft.
const uint16_t* bit_reverse_table(int n);
// Number of worker threads for a num_threads argument (<= 0 selects the default).
int resolve_threads(int num_threads);
// Runs fn(ctx, i) for i in [0, total) on up to num_threads threads (persistent pool).
void parallel_run(int num_threads, int total, void (*fn)(void* ctx, int i), void* ctx);
// Per-thread scratch buffer `slot` (0 or 1) of at least `bytes` bytes, 64-byte aligned.
void* scratch(int slot, size_t bytes);
// Large buffer kept between calls (e.g. the Doppler transpose cube). shared_acquire locks it for
// the caller until shared_release; concurrent callers wait.
void* shared_acquire(size_t bytes);
void shared_release();

// One SIMD variant of the CPU kernels. Samples are int16 or fp16 (io); see rls_compute.h.
struct Kernels {
    const char* name;
    void (*doppler)(const void* in, void* out, int chirps, int rx, int ranges, const float* window,
                    int num_threads, IoTypes io);
    // lut != nullptr: `in` is the Doppler cube and the DDMA gather is fused; otherwise `in` is
    // the virtual array cube.
    void (*beamform)(const void* in, void* out, const Shape& s, const int16_t* lut, int h, int mode,
                     int num_threads, IoTypes io);
};

extern const Kernels kKernelsBaseline;
#if RLS_HAVE_AVX2
extern const Kernels kKernelsAvx2;
#endif
#if RLS_HAVE_AVX512
extern const Kernels kKernelsAvx512;
#endif

}  // namespace cpu
}  // namespace rls
