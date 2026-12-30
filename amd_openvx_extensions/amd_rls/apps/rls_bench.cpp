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

// rls_bench: latency of the vx_rls compute kernels on CPU or HIP (device-resident buffers).
//   rls_bench <doppler|map|beamform|fused> <cpu|hip> [mode=1] [frames=100] [workers=0]
//            [N=1024 RX=16 TX=16 R=512 E=4] [--io=<in>:<out>]
// mode: 0 azimuth, 1 azimuth + elevation. workers: CPU threads or HIP workgroups (0 = auto).
// --io: input and output data types, each i16, f16, i32 or f32 (default i16:i16).
// Each frame is synchronized before the stop timestamp. For HIP the result is compared with the CPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "rls_compute.h"
#if ENABLE_HIP
#include <hip/hip_runtime.h>
#endif
using namespace rls;
using clk = std::chrono::steady_clock;

static const char* const kTypeName[] = {"i16", "f16", "i32", "f32"};
static int parse_type(const std::string& v) {
    for (int t = 0; t < kNumDataTypes; ++t)
        if (v == kTypeName[t]) return t;
    return -1;
}
// Value i of a buffer of type t, as double.
static double value(const std::vector<int32_t>& b, size_t i, DataType t) {
    switch (t) {
        case DATA_INT16: return ((const int16_t*)b.data())[i];
        case DATA_FLOAT16: return half_to_float(((const uint16_t*)b.data())[i]);
        case DATA_INT32: return ((const int32_t*)b.data())[i];
        default: return ((const float*)b.data())[i];
    }
}

int main(int argc, char** argv) {
    IoTypes io;
    // HIP Doppler FFT form: the device's preferred one, or forced with --single-pass / --two-pass.
    int doppler_pass = 0;
    for (int i = 1; i < argc; ++i)
        if (!strcmp(argv[i], "--single-pass") || !strcmp(argv[i], "--two-pass")) {
            doppler_pass = argv[i][2] == 's' ? 1 : 2;
            for (int j = i; j + 1 < argc; ++j) argv[j] = argv[j + 1];
            --argc;
            --i;
        }
    for (int i = 1; i < argc; ++i)
        if (!strncmp(argv[i], "--io=", 5)) {
            const std::string v = argv[i] + 5;
            const size_t colon = v.find(':');
            const int ti = colon == std::string::npos ? -1 : parse_type(v.substr(0, colon));
            const int to = colon == std::string::npos ? -1 : parse_type(v.substr(colon + 1));
            if (ti < 0 || to < 0) {
                fprintf(stderr, "bad --io: use <in>:<out> with i16, f16, i32 or f32\n");
                return 2;
            }
            io.in = (DataType)ti;
            io.out = (DataType)to;
            for (int j = i; j + 1 < argc; ++j) argv[j] = argv[j + 1];
            --argc;
            --i;
        }
    if (argc < 3) {
        fprintf(stderr, "usage: %s <doppler|map|beamform|fused> <cpu|hip> [mode] [frames] [workers] [N RX TX R E] "
                "[--io=<i16|f16|i32|f32>:<i16|f16|i32|f32>] [--single-pass|--two-pass]\n",
                argv[0]);
        return 2;
    }
    const std::string op = argv[1];
    const bool hip = !strcmp(argv[2], "hip");
    const int mode = argc > 3 ? atoi(argv[3]) : BEAMFORM_AZIMUTH_ELEVATION;
    const int frames = argc > 4 ? atoi(argv[4]) : 100;
    const int workers = argc > 5 ? atoi(argv[5]) : 0;
    Shape s = {1024, 16, 16, 512, 4, 64};
    if (argc > 10) {
        s = {atoi(argv[6]), atoi(argv[7]), atoi(argv[8]), atoi(argv[9]), atoi(argv[10]), 0};
        s.cols = s.tx * s.rx / std::max(1, s.rows);
    }
    if (const char* e = check_array_shape(s)) { fprintf(stderr, "invalid shape: %s\n", e); return 2; }
    if (op != "doppler" && op != "map" && op != "beamform" && op != "fused") { fprintf(stderr, "bad op\n"); return 2; }
#if !ENABLE_HIP
    if (hip) { fprintf(stderr, "built without HIP\n"); return 2; }
#endif
    std::vector<int16_t> lut;
    build_gather_lut(s, nullptr, lut);
    const int h = 4;
    const size_t in_n = (op == "beamform" ? s.array_complex() : s.cube_complex()) * 2;
    const size_t out_n = (op == "doppler" ? s.cube_complex() : s.array_complex()) * 2;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-3000, 3000);
    // Raw storage, 4 bytes per value (enough for every type).
    std::vector<int32_t> in(in_n), out(out_n), ref(out_n);
    for (size_t i = 0; i < in_n; ++i) {
        const int v = dist(rng);
        switch (io.in) {
            case DATA_FLOAT16: ((uint16_t*)in.data())[i] = float_to_half((float)v); break;
            case DATA_INT32: ((int32_t*)in.data())[i] = v; break;
            case DATA_FLOAT32: ((float*)in.data())[i] = (float)v; break;
            default: ((int16_t*)in.data())[i] = (int16_t)v;
        }
    }
    const size_t in_bytes = in_n * data_type_size(io.in), out_bytes = out_n * data_type_size(io.out);

    auto run_cpu = [&](std::vector<int32_t>& o, int threads) {
        if (op == "doppler") doppler_fft_cpu(in.data(), o.data(), s.chirps, s.rx, s.ranges, nullptr, threads, io);
        else if (op == "map") ddma_map_cpu(in.data(), o.data(), s, lut.data(), h, threads, io);
        else if (op == "beamform") beamform_fft_cpu(in.data(), o.data(), s, mode, threads, io);
        else ddma_beamform_cpu(in.data(), o.data(), s, lut.data(), h, mode, threads, io);
    };
    std::function<int()> step = [&] { run_cpu(out, workers); return 0; };
#if ENABLE_HIP
    int16_t *d_in = nullptr, *d_out = nullptr, *d_lut = nullptr;
    void* d_work = nullptr;
    if (hip) {
        if (hipMalloc((void**)&d_in, in_bytes) || hipMalloc((void**)&d_out, out_bytes) ||
            hipMalloc((void**)&d_lut, lut.size() * 2) ||
            (op == "doppler" &&
             (doppler_pass ? doppler_pass == 2 : hip_doppler_two_pass_preferred(s.chirps, s.rx, s.ranges, io)) &&
             hipMalloc(&d_work, hip_doppler_workspace_bytes(s.chirps, s.rx, s.ranges, io))) ||
            hipMemcpy(d_in, in.data(), in_bytes, hipMemcpyHostToDevice) ||
            hipMemcpy(d_lut, lut.data(), lut.size() * 2, hipMemcpyHostToDevice))
            return 1;
        step = [&] {
            int rc;
            if (op == "doppler")
                rc = hip_doppler_fft(d_in, d_out, s.chirps, s.rx, s.ranges, nullptr, workers, nullptr, io, d_work);
            else if (op == "map") rc = hip_ddma_map(d_in, d_out, s, d_lut, h, nullptr, io);
            else if (op == "beamform") rc = hip_beamform_fft(d_in, d_out, s, mode, workers, nullptr, io);
            else rc = hip_ddma_beamform(d_in, d_out, s, d_lut, h, mode, workers, nullptr, io);
            return rc ? rc : (int)hipDeviceSynchronize();
        };
    }
#endif
    std::vector<double> ms;
    for (int f = 0; f < frames + std::max(1, frames / 10); ++f) {
        const auto t0 = clk::now();
        if (step()) { fprintf(stderr, "run failed\n"); return 1; }
        const auto t1 = clk::now();
        if (f >= std::max(1, frames / 10)) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    const size_t n = ms.size();
    const double median = n % 2 ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]);
    const double p95 = ms[std::min(n - 1, (size_t)std::ceil(0.95 * n) - 1)];
    const char* const* tn = kTypeName;
    printf("%s (mode %d) %s->%s on %s, N=%d RX=%d TX=%d R=%d E=%d C=%d, %zu frames: median %.3f ms, P95 %.3f ms, "
           "max %.3f ms\n",
           op.c_str(), mode, tn[io.in], tn[io.out], hip ? "HIP" : (std::string("CPU/") + cpu_isa_name(cpu_isa())).c_str(),
           s.chirps, s.rx, s.tx, s.ranges, s.rows, s.cols, n, median, p95, ms.back());
#if ENABLE_HIP
    if (hip) {
        if (hipMemcpy(out.data(), d_out, out_bytes, hipMemcpyDeviceToHost)) return 1;
        run_cpu(ref, 0);
        double maxe = 0;
        for (size_t i = 0; i < out_n; ++i)
            maxe = std::max(maxe, std::fabs(value(out, i, io.out) - value(ref, i, io.out)));
        if (op == "doppler") printf("HIP Doppler FFT: %s\n", d_work ? "two passes (workspace)" : "single pass");
        printf("HIP vs CPU: max |diff| %g\n", maxe);
        (void)hipFree(d_in); (void)hipFree(d_out); (void)hipFree(d_lut); (void)hipFree(d_work);
        return maxe <= 1 ? 0 : 1;
    }
#endif
    return 0;
}
