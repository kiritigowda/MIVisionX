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

// Verify that the RLS compute API honors MIVISIONX_HIP_CU_COUNT when the caller
// passes stream == nullptr. Each CU limit is measured in a separate child process
// so the per-process cached HIP stream is created fresh for that env var value.
//
// This test is intentionally lenient (uses medians, warm-up, and generous
// ratios) so it remains stable on CI runners and thermal-throttling laptops.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <unistd.h>
#include <wait.h>

#include <hip/hip_runtime.h>

#include "rls_compute.h"
using namespace rls;
using clk = std::chrono::steady_clock;

static const int kWarmup = 5;
static const int kIters = 20;

static bool set_env(const char* name, const char* value) {
#ifdef _WIN32
    return _putenv_s(name, value) == 0;
#else
    if (value) return setenv(name, value, 1) == 0;
    return unsetenv(name) == 0;
#endif
}

static bool check_hip(hipError_t err, const char* what) {
    if (err == hipSuccess) return true;
    std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(err));
    return false;
}

static double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Child mode: set MIVISIONX_HIP_CU_COUNT to the requested value (or unset it for
// negative requests), run hip_doppler_fft on the default stream, and print the
// median execution time as a single line: "MEDIAN <ms>".
static int child_mode(int cu_count, int N, int RX, int R) {
    if (cu_count < 0) {
        set_env("MIVISIONX_HIP_CU_COUNT", nullptr);
    } else {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%d", cu_count);
        if (!set_env("MIVISIONX_HIP_CU_COUNT", buf)) {
            std::fprintf(stderr, "Failed to set MIVISIONX_HIP_CU_COUNT\n");
            return 1;
        }
    }

    const Shape s{N, RX, 1, R, 1, RX};
    const size_t in_bytes = s.cube_complex() * 2 * data_type_size(DATA_INT16);
    const size_t out_bytes = in_bytes;

    int16_t* d_in = nullptr;
    int16_t* d_out = nullptr;
    if (!check_hip(hipMalloc((void**)&d_in, in_bytes), "hipMalloc d_in") ||
        !check_hip(hipMalloc((void**)&d_out, out_bytes), "hipMalloc d_out")) {
        return 1;
    }
    if (!check_hip(hipMemset(d_in, 0, in_bytes), "hipMemset")) {
        check_hip(hipFree(d_in), "hipFree d_in");
        check_hip(hipFree(d_out), "hipFree d_out");
        return 1;
    }

    // Warm up so the first timed iteration does not pay stream-creation overhead.
    for (int i = 0; i < kWarmup; ++i) {
        if (hip_doppler_fft(d_in, d_out, N, RX, R, nullptr, 0, nullptr, {DATA_INT16, DATA_INT16}, nullptr) != 0) {
            std::fprintf(stderr, "hip_doppler_fft warmup failed\n");
            return 1;
        }
        if (!check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup")) return 1;
    }

    std::vector<double> ms;
    for (int i = 0; i < kIters; ++i) {
        if (!check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize pre")) return 1;
        const auto t0 = clk::now();
        if (hip_doppler_fft(d_in, d_out, N, RX, R, nullptr, 0, nullptr, {DATA_INT16, DATA_INT16}, nullptr) != 0) {
            std::fprintf(stderr, "hip_doppler_fft run failed\n");
            return 1;
        }
        if (!check_hip(hipDeviceSynchronize(), "hipDeviceSynchronize post")) return 1;
        const auto t1 = clk::now();
        ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    check_hip(hipFree(d_in), "hipFree d_in");
    check_hip(hipFree(d_out), "hipFree d_out");

    const double med = median(ms);
    std::printf("MEDIAN %.3f\n", med);
    return 0;
}

// Invoke this binary in child mode for the given CU count and return the median.
// Uses fork/exec to avoid shell quoting issues and to keep the child environment clean.
static double measure_in_child(const char* self, int cu_count, int N, int RX, int R) {
    char cu_arg[32], n_arg[32], rx_arg[32], r_arg[32];
    std::snprintf(cu_arg, sizeof(cu_arg), "%d", cu_count);
    std::snprintf(n_arg, sizeof(n_arg), "%d", N);
    std::snprintf(rx_arg, sizeof(rx_arg), "%d", RX);
    std::snprintf(r_arg, sizeof(r_arg), "%d", R);

    int pipefd[2];
    if (pipe(pipefd) != 0) {
        std::fprintf(stderr, "pipe failed for CU count %d\n", cu_count);
        return -1.0;
    }

    pid_t pid = fork();
    if (pid < 0) {
        std::fprintf(stderr, "fork failed for CU count %d\n", cu_count);
        close(pipefd[0]); close(pipefd[1]);
        return -1.0;
    }

    if (pid == 0) {
        // Child: set env var, redirect stdout to the pipe, and exec this binary in run mode.
        close(pipefd[0]);
        if (dup2(pipefd[1], STDOUT_FILENO) < 0) _exit(1);
        close(pipefd[1]);

        if (cu_count < 0) {
            unsetenv("MIVISIONX_HIP_CU_COUNT");
        } else {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%d", cu_count);
            setenv("MIVISIONX_HIP_CU_COUNT", buf, 1);
        }

        execl(self, self, "run", cu_arg, n_arg, rx_arg, r_arg, (char*)nullptr);
        _exit(1);
    }

    // Parent: read the child's MEDIAN line.
    close(pipefd[1]);
    char line[256];
    double med = -1.0;
    FILE* fp = fdopen(pipefd[0], "r");
    if (fp) {
        while (std::fgets(line, sizeof(line), fp)) {
            double v;
            if (std::sscanf(line, "MEDIAN %lf", &v) == 1) med = v;
        }
        std::fclose(fp);
    } else {
        close(pipefd[0]);
    }

    int status;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::fprintf(stderr, "Child measurement failed for CU count %d\n", cu_count);
        return -1.0;
    }
    if (med < 0) {
        std::fprintf(stderr, "Failed to parse median for CU count %d\n", cu_count);
        return -1.0;
    }
    return med;
}

int main(int argc, char** argv) {
    // Use a shape large enough to dominate GPU execution time over launch/sync
    // overhead, but small enough to finish quickly on modest GPUs.
    const int N = 1024, RX = 16, R = 2048;

    // Child mode: invoked as "test_rls_hip_cu_count run <cu> <N> <RX> <R>".
    if (argc > 1 && std::strcmp(argv[1], "run") == 0) {
        if (argc < 6) {
            std::fprintf(stderr, "usage: %s run <cu_count|-1> <N> <RX> <R>\n", argv[0]);
            return 1;
        }
        return child_mode(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]));
    }

    // Parent mode: measure each CU limit in a fresh child process.
    double t_all = measure_in_child(argv[0], -1, N, RX, R);
    double t2 = measure_in_child(argv[0], 4, N, RX, R);    // 2 HIP MPs
    double t10 = measure_in_child(argv[0], 20, N, RX, R);  // 10 HIP MPs
    double t20 = measure_in_child(argv[0], 40, N, RX, R);  // 20 HIP MPs
    if (t_all < 0 || t2 < 0 || t10 < 0 || t20 < 0) return 1;

    std::printf("\n=== RLS HIP CU count scaling ===\n");
    std::printf("unset: %.3f ms\n", t_all);
    std::printf("4 CUs (2 MPs):  %.3f ms\n", t2);
    std::printf("20 CUs (10 MPs): %.3f ms\n", t10);
    std::printf("40 CUs (20 MPs): %.3f ms\n", t20);

    // Strict monotonicity is ideal; we require a clear trend instead, because
    // tiny GPU timing variations can invert adjacent points.
    const bool ok = (t2 > 1.50 * t20) && (t10 > 1.20 * t20);
    std::printf("\nCU scaling check: %.3f ms (2 MPs) / %.3f ms (20 MPs) = %.2fx, "
                "%.3f ms (10 MPs) / %.3f ms (20 MPs) = %.2fx\n",
                t2, t20, t2 / t20, t10, t20, t10 / t20);
    std::printf("Thresholds: 2 MPs >= 1.50x 20 MPs, 10 MPs >= 1.20x 20 MPs\n");
    std::printf("%s\n", ok ? "RLS HIP CU COUNT TEST OK" : "RLS HIP CU COUNT TEST FAILED");
    return ok ? 0 : 1;
}
