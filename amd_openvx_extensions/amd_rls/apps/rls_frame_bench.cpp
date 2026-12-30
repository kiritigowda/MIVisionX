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

// rls_frame_bench: frame-level performance of a radar frame, Doppler FFT -> fused DDMA beamforming
// (azimuth + elevation).   rls_frame_bench [--shape=N,RX,TX,R,E] [--frames=F]
//   1. GPU time of every operation, device-resident cubes, per data type (hipEvent, median)
//   2. host <-> device copy of one cube (pinned and pageable)
//   3. frame latency, one frame at a time: copy in, Doppler, beamforming, copy out
//   4. pipelined: upload, compute and download streams over three frame buffers, so copies overlap
//      compute; frame period, latency under load, and how many sensors of this size at 20 / 30
//      frames/s one GPU could serve (GPU fully used by this work)
//   5. CPU frame time, Doppler then beamforming as a frame sequence (timing each kernel alone
//      would keep its data in the last-level cache and under-report)
// Sections 1-4 need a HIP build.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "rls_compute.h"
#if ENABLE_HIP
#include <hip/hip_runtime.h>
#define CHECK(x)                                                                                   \
    do {                                                                                           \
        hipError_t e_ = (x);                                                                       \
        if (e_ != hipSuccess) {                                                                    \
            fprintf(stderr, "HIP error %s at line %d\n", hipGetErrorString(e_), __LINE__);         \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)
#endif
using namespace rls;
using clk = std::chrono::steady_clock;

static float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
static float ms_since(clk::time_point t0) { return std::chrono::duration<float, std::milli>(clk::now() - t0).count(); }

struct IoSet {
    const char* name;
    IoTypes io;
};
static const IoSet kIo[] = {{"i16", {DATA_INT16, DATA_INT16}},     {"f16", {DATA_FLOAT16, DATA_FLOAT16}},
                            {"i32", {DATA_INT32, DATA_INT32}},     {"f32", {DATA_FLOAT32, DATA_FLOAT32}},
                            {"i16>f32", {DATA_INT16, DATA_FLOAT32}}};

#if ENABLE_HIP
// Median GPU time of f() on stream st.
static float gpu_ms(hipStream_t st, const std::function<void()>& f, int iters) {
    hipEvent_t a, b;
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    for (int i = 0; i < 10; ++i) f();
    CHECK(hipStreamSynchronize(st));
    std::vector<float> ms;
    for (int i = 0; i < iters; ++i) {
        CHECK(hipEventRecord(a, st));
        f();
        CHECK(hipEventRecord(b, st));
        CHECK(hipEventSynchronize(b));
        float m;
        CHECK(hipEventElapsedTime(&m, a, b));
        ms.push_back(m);
    }
    CHECK(hipEventDestroy(a));
    CHECK(hipEventDestroy(b));
    return median(ms);
}

static void gpu_sections(const Shape& s, int H, const std::vector<int16_t>& lut, const std::vector<int32_t>& host_in,
                         int iters) {
    const int N = s.chirps, RX = s.rx, R = s.ranges;
    const size_t n = s.cube_complex() * 2, na = s.array_complex() * 2, nmax = std::max(n, na);
    auto ok = [](int rc) {
        if (rc) { fprintf(stderr, "launch failed\n"); exit(1); }
    };
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    printf("GPU %s (%s), %d compute units\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);
    void *d_in, *d_dop, *d_arr, *d_out;
    int16_t* d_lut;
    CHECK(hipMalloc(&d_in, n * 4));
    CHECK(hipMalloc(&d_dop, n * 4));
    CHECK(hipMalloc(&d_arr, na * 4));
    CHECK(hipMalloc(&d_out, na * 4));
    CHECK(hipMalloc((void**)&d_lut, lut.size() * 2));
    void* d_work;  // two-pass Doppler workspace, sized for the largest output type; one stream at a time uses it
    CHECK(hipMalloc(&d_work, hip_doppler_workspace_bytes(N, RX, R, {DATA_INT16, DATA_FLOAT32})));
    // The device's preferred Doppler form (two passes: with the workspace).
    auto work = [&](IoTypes io) { return hip_doppler_two_pass_preferred(N, RX, R, io) ? d_work : nullptr; };
    CHECK(hipMemcpy(d_lut, lut.data(), lut.size() * 2, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_in, host_in.data(), n * 4, hipMemcpyHostToDevice));
    hipStream_t st;
    CHECK(hipStreamCreate(&st));

    printf("\n1. GPU time per operation, device-resident cubes (ms, median of %d)\n", iters);
    printf("   %-34s", "operation");
    for (const auto& x : kIo) printf(" %8s", x.name);
    printf("\n");
    struct Op {
        const char* name;
        std::function<int(IoTypes)> f;
    };
    const Op ops[] = {
        {"Doppler FFT", [&](IoTypes io) { return hip_doppler_fft(d_in, d_dop, N, RX, R, nullptr, 0, st, io, work(io)); }},
        {"Doppler FFT (single pass)", [&](IoTypes io) { return hip_doppler_fft(d_in, d_dop, N, RX, R, nullptr, 0, st, io); }},
        {"Doppler FFT (two passes)", [&](IoTypes io) { return hip_doppler_fft(d_in, d_dop, N, RX, R, nullptr, 0, st, io, d_work); }},
        {"DDMA map", [&](IoTypes io) { return hip_ddma_map(d_dop, d_arr, s, d_lut, H, st, io); }},
        {"beamform az", [&](IoTypes io) { return hip_beamform_fft(d_arr, d_out, s, BEAMFORM_AZIMUTH, 0, st, io); }},
        {"beamform az+el", [&](IoTypes io) { return hip_beamform_fft(d_arr, d_out, s, BEAMFORM_AZIMUTH_ELEVATION, 0, st, io); }},
        {"fused DDMA + beamform az", [&](IoTypes io) { return hip_ddma_beamform(d_dop, d_out, s, d_lut, H, BEAMFORM_AZIMUTH, 0, st, io); }},
        {"fused DDMA + beamform az+el",
         [&](IoTypes io) { return hip_ddma_beamform(d_dop, d_out, s, d_lut, H, BEAMFORM_AZIMUTH_ELEVATION, 0, st, io); }},
    };
    for (const Op& op : ops) {
        printf("   %-34s", op.name);
        for (const auto& x : kIo) printf(" %8.3f", gpu_ms(st, [&] { ok(op.f(x.io)); }, iters));
        printf("\n");
    }
    printf("   %-34s", "frame: Doppler -> fused az+el");
    for (const auto& x : kIo) {
        const IoTypes io = x.io;
        printf(" %8.3f", gpu_ms(st, [&] {
            ok(hip_doppler_fft(d_in, d_dop, N, RX, R, nullptr, 0, st, io, work(io)));
            ok(hip_ddma_beamform(d_dop, d_out, s, d_lut, H, BEAMFORM_AZIMUTH_ELEVATION, 0, st, {io.out, io.out}));
        }, iters));
    }
    printf("\n");

    printf("\n2. Host <-> device copy of one cube (ms, median of %d)\n", iters);
    void *h_in, *h_out;
    CHECK(hipHostMalloc(&h_in, nmax * 4));
    CHECK(hipHostMalloc(&h_out, nmax * 4));
    memcpy(h_in, host_in.data(), n * 4);
    std::vector<int32_t> h_page(nmax);
    for (size_t bytes : {n * 2, n * 4}) {
        const float hp = gpu_ms(st, [&] { CHECK(hipMemcpyAsync(d_in, h_in, bytes, hipMemcpyHostToDevice, st)); }, iters);
        const float dp = gpu_ms(st, [&] { CHECK(hipMemcpyAsync(h_out, d_dop, bytes, hipMemcpyDeviceToHost, st)); }, iters);
        const float hg = gpu_ms(st, [&] { CHECK(hipMemcpyAsync(d_in, h_page.data(), bytes, hipMemcpyHostToDevice, st)); }, 50);
        const float dg = gpu_ms(st, [&] { CHECK(hipMemcpyAsync(h_page.data(), d_dop, bytes, hipMemcpyDeviceToHost, st)); }, 50);
        printf("   %5.1f MiB: to device pinned %.3f (%.1f GB/s), to host pinned %.3f (%.1f GB/s); pageable %.3f / %.3f\n",
               bytes / 1048576.0, hp, bytes / hp / 1e6, dp, bytes / dp / 1e6, hg, dg);
    }
    memcpy(h_in, host_in.data(), n * 4);
    CHECK(hipMemcpy(d_in, host_in.data(), n * 4, hipMemcpyHostToDevice));

    printf("\n3. Frame latency, one frame at a time: copy in, Doppler, fused az+el, copy out (pinned; ms, median)\n");
    for (int k : {0, 1, 3, 4}) {
        const IoTypes io = kIo[k].io;
        const size_t ib = n * data_type_size(io.in), ob = na * data_type_size(io.out);
        auto frame = [&] {
            CHECK(hipMemcpyAsync(d_in, h_in, ib, hipMemcpyHostToDevice, st));
            ok(hip_doppler_fft(d_in, d_dop, N, RX, R, nullptr, 0, st, io, work(io)));
            ok(hip_ddma_beamform(d_dop, d_out, s, d_lut, H, BEAMFORM_AZIMUTH_ELEVATION, 0, st, {io.out, io.out}));
            CHECK(hipMemcpyAsync(h_out, d_out, ob, hipMemcpyDeviceToHost, st));
        };
        const float gpu = gpu_ms(st, frame, iters);
        std::vector<float> wall;
        for (int i = 0; i < iters; ++i) {
            const auto t0 = clk::now();
            frame();
            CHECK(hipStreamSynchronize(st));
            wall.push_back(ms_since(t0));
        }
        printf("   %-8s %.3f ms GPU timeline, %.3f ms host wall clock (launch to completion)\n", kIo[k].name, gpu, median(wall));
    }

    printf("\n4. Pipelined: upload / compute / download streams, 3 frame buffers (pinned)\n");
    for (int k : {0, 1, 3, 4}) {
        const IoTypes io = kIo[k].io;
        const size_t ib = n * data_type_size(io.in), ob = na * data_type_size(io.out);
        const int NS = 3, FRAMES = std::max(100, 3 * iters);
        hipStream_t up, comp, down;
        CHECK(hipStreamCreateWithFlags(&up, hipStreamNonBlocking));
        CHECK(hipStreamCreateWithFlags(&comp, hipStreamNonBlocking));
        CHECK(hipStreamCreateWithFlags(&down, hipStreamNonBlocking));
        void *di[NS], *dd[NS], *dob[NS], *hi[NS], *ho[NS];
        hipEvent_t uploaded[NS], consumed[NS], computed[NS], downloaded[NS];
        for (int j = 0; j < NS; ++j) {
            CHECK(hipMalloc(&di[j], ib));
            CHECK(hipMalloc(&dd[j], n * data_type_size(io.out)));
            CHECK(hipMalloc(&dob[j], ob));
            CHECK(hipHostMalloc(&hi[j], ib));
            CHECK(hipHostMalloc(&ho[j], ob));
            memcpy(hi[j], host_in.data(), ib);
            for (hipEvent_t* e : {&uploaded[j], &consumed[j], &computed[j], &downloaded[j]}) CHECK(hipEventCreate(e));
        }
        std::vector<hipEvent_t> t_start(FRAMES), t_end(FRAMES);
        for (int f = 0; f < FRAMES; ++f) {
            CHECK(hipEventCreate(&t_start[f]));
            CHECK(hipEventCreate(&t_end[f]));
        }
        auto frame = [&](int f, bool timed) {
            const int j = f % NS;
            CHECK(hipStreamWaitEvent(up, consumed[j], 0));  // input buffer no longer read
            if (timed) CHECK(hipEventRecord(t_start[f], up));
            CHECK(hipMemcpyAsync(di[j], hi[j], ib, hipMemcpyHostToDevice, up));
            CHECK(hipEventRecord(uploaded[j], up));
            CHECK(hipStreamWaitEvent(comp, uploaded[j], 0));
            CHECK(hipStreamWaitEvent(comp, downloaded[j], 0));  // output buffer already copied out
            ok(hip_doppler_fft(di[j], dd[j], N, RX, R, nullptr, 0, comp, io, work(io)));
            CHECK(hipEventRecord(consumed[j], comp));
            ok(hip_ddma_beamform(dd[j], dob[j], s, d_lut, H, BEAMFORM_AZIMUTH_ELEVATION, 0, comp, {io.out, io.out}));
            CHECK(hipEventRecord(computed[j], comp));
            CHECK(hipStreamWaitEvent(down, computed[j], 0));
            CHECK(hipMemcpyAsync(ho[j], dob[j], ob, hipMemcpyDeviceToHost, down));
            CHECK(hipEventRecord(downloaded[j], down));
            if (timed) CHECK(hipEventRecord(t_end[f], down));
        };
        for (int f = 0; f < 30; ++f) frame(f, false);
        CHECK(hipDeviceSynchronize());
        const auto t0 = clk::now();
        for (int f = 0; f < FRAMES; ++f) frame(f, true);
        CHECK(hipDeviceSynchronize());
        const double period = ms_since(t0) / FRAMES;
        std::vector<float> lat;
        for (int f = FRAMES / 10; f < FRAMES; ++f) {
            float m;
            CHECK(hipEventElapsedTime(&m, t_start[f], t_end[f]));
            lat.push_back(m);
        }
        printf("   %-8s a frame every %.3f ms (%.0f frames/s: %d sensors at 20 frames/s, %d at 30); latency under load %.3f ms\n",
               kIo[k].name, period, 1000.0 / period, (int)(1000.0 / period / 20), (int)(1000.0 / period / 30), median(lat));
        for (int f = 0; f < FRAMES; ++f) {
            CHECK(hipEventDestroy(t_start[f]));
            CHECK(hipEventDestroy(t_end[f]));
        }
        for (int j = 0; j < NS; ++j) {
            CHECK(hipFree(di[j]));
            CHECK(hipFree(dd[j]));
            CHECK(hipFree(dob[j]));
            CHECK(hipHostFree(hi[j]));
            CHECK(hipHostFree(ho[j]));
            for (hipEvent_t e : {uploaded[j], consumed[j], computed[j], downloaded[j]}) CHECK(hipEventDestroy(e));
        }
        for (hipStream_t x : {up, comp, down}) CHECK(hipStreamDestroy(x));
    }
    CHECK(hipHostFree(h_in));
    CHECK(hipHostFree(h_out));
    for (void* p : {d_in, d_dop, d_arr, d_out, (void*)d_lut}) CHECK(hipFree(p));
    CHECK(hipStreamDestroy(st));
}
#endif

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    Shape s;
    s.chirps = 1024; s.rx = 16; s.tx = 16; s.ranges = 512; s.rows = 4; s.cols = 64;
    int iters = 200;
    const int H = 4;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (!a.compare(0, 8, "--shape=") &&
            sscanf(a.c_str() + 8, "%d,%d,%d,%d,%d", &s.chirps, &s.rx, &s.tx, &s.ranges, &s.rows) == 5) {
            s.cols = s.rows > 0 ? s.tx * s.rx / s.rows : 0;
        } else if (!a.compare(0, 9, "--frames=")) {
            iters = std::max(10, atoi(a.c_str() + 9));
        } else {
            fprintf(stderr, "usage: rls_frame_bench [--shape=N,RX,TX,R,E] [--frames=F]\n");
            return 2;
        }
    }
    if (const char* e = check_array_shape(s)) { fprintf(stderr, "bad shape: %s\n", e); return 2; }
    std::vector<int16_t> lut;
    build_gather_lut(s, nullptr, lut);
    const size_t n = s.cube_complex() * 2, na = s.array_complex() * 2;
    printf("rls_frame_bench: N=%d chirps, RX=%d, TX=%d, R=%d ranges, %dx%d array; one int16 cube = %.1f MiB\n", s.chirps,
           s.rx, s.tx, s.ranges, s.rows, s.cols, n * 2 / 1048576.0);
    // Raw cube valid for every input type: int16 noise in the first half, reused as 32-bit values.
    std::vector<int32_t> host_in(n);
    std::mt19937 rng(5);
    for (size_t i = 0; i < n; ++i) ((int16_t*)host_in.data())[i] = (int16_t)std::uniform_int_distribution<int>(-3000, 3000)(rng);
#if ENABLE_HIP
    int devices = 0;
    if (hipGetDeviceCount(&devices) == hipSuccess && devices > 0) gpu_sections(s, H, lut, host_in, iters);
    else printf("no HIP device: CPU only\n");
#endif

    printf("\n5. CPU frame time: Doppler then fused az+el as a frame sequence (ms, median; %s, default %d threads)\n",
           cpu_isa_name(cpu_isa()), default_cpu_threads());
    std::vector<int32_t> c_dop(n), c_out(na);
    const int logical = (int)std::max(1u, std::thread::hardware_concurrency());
    std::vector<int> counts = {1, default_cpu_threads()};
    if (logical != default_cpu_threads()) counts.push_back(logical);
    for (int k : {0, 3}) {
        const IoTypes io = kIo[k].io;
        for (int t : counts) {
            const int frames = t == 1 ? 5 : 30;
            std::vector<float> d, b, f;
            for (int i = 0; i <= frames; ++i) {
                const auto t0 = clk::now();
                doppler_fft_cpu(host_in.data(), c_dop.data(), s.chirps, s.rx, s.ranges, nullptr, t, io);
                const float td = ms_since(t0);
                const auto t1 = clk::now();
                ddma_beamform_cpu(c_dop.data(), c_out.data(), s, lut.data(), H, BEAMFORM_AZIMUTH_ELEVATION, t, {io.out, io.out});
                const float tb = ms_since(t1);
                if (i == 0) continue;  // warm-up
                d.push_back(td);
                b.push_back(tb);
                f.push_back(td + tb);
            }
            printf("   %-4s %2d threads%s: Doppler %7.3f + fused az+el %7.3f = %7.3f ms per frame (%.0f frames/s)\n",
                   kIo[k].name, t, t == default_cpu_threads() ? " (default)" : "          ", median(d), median(b), median(f),
                   1000.0 / median(f));
        }
    }
    return 0;
}
