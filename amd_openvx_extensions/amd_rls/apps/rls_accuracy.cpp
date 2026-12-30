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

// rls_accuracy: every vx_rls output (CPU, and HIP when built) against the exact result.
//   rls_accuracy [--shape=N,RX,TX,R,E] [--h=H] [--input=raw.bin] [--golden=<prefix>] [--seed=S]
//
// Input: a synthetic radar scene (point targets + noise, int16), or --input: a raw int16 cube
// [chirp][rx][range][re, im]. For nine input -> Doppler -> beam type configurations the Doppler FFT
// and the fused DDMA beamforming (azimuth and azimuth + elevation) run on the CPU and on the GPU;
// each output is compared with the exact (double precision) result of that operation on the input
// it was given:
//   integer output : must equal the exact value rounded to nearest; a miss is accepted only at a
//                    rounding tie (exact value within 1e-4 of .5), where float32 may round either way
//   float32 output : |error| <= 2e-6 x the largest exact magnitude of that output
//   fp16 output    : within half an fp16 ULP of the exact value, + 1e-3
//   beam peak      : the exact peak cell, or one whose exact power is within rounding of it
//   HIP            : bit-identical to the CPU
// --golden=<prefix>: also compare the int16 pipeline with <prefix>_doppler.bin, _bf.bin (azimuth +
// elevation) and _bf1d.bin (azimuth), int16 golden cubes in the output layouts (differences at
// rounding ties are expected: the reference may round them the other way).
// Exit status 0 when every check passes.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "rls_compute.h"
#if ENABLE_HIP
#include <hip/hip_runtime.h>
#endif
using namespace rls;
using cd = std::complex<double>;
using Buf = std::vector<int32_t>;  // raw storage for values of any data type

static const char* const kTypeName[] = {"i16", "f16", "i32", "f32"};

static double value(const Buf& b, size_t i, DataType t) {
    switch (t) {
        case DATA_INT16: return ((const int16_t*)b.data())[i];
        case DATA_FLOAT16: return half_to_float(((const uint16_t*)b.data())[i]);
        case DATA_INT32: return ((const int32_t*)b.data())[i];
        default: return ((const float*)b.data())[i];
    }
}
static void store(Buf& b, size_t i, double v, DataType t) {
    switch (t) {
        case DATA_INT16: ((int16_t*)b.data())[i] = (int16_t)v; break;
        case DATA_FLOAT16: ((uint16_t*)b.data())[i] = float_to_half((float)v); break;
        case DATA_INT32: ((int32_t*)b.data())[i] = (int32_t)v; break;
        default: ((float*)b.data())[i] = (float)v;
    }
}
static double fp16_ulp(double x) {
    x = std::fabs(x);
    if (x < 6.103515625e-05) return 5.9604644775390625e-08;  // subnormal spacing
    int e;
    std::frexp(x, &e);
    return std::ldexp(1.0, e - 11);
}
template <class F>
static void parallel_for(int n, F f) {
    const int nt = std::max(1, default_cpu_threads());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) th.emplace_back([=] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

// Exact Doppler: X[c][x][r] -> D[r][bin][x], FFT-N / N in double.
static std::vector<double> exact_doppler(const Shape& s, const Buf& in, DataType t) {
    const int N = s.chirps, RX = s.rx, R = s.ranges;
    int log2n = 0;
    while ((1 << log2n) < N) ++log2n;
    std::vector<double> d(s.cube_complex() * 2);
    std::vector<cd> tw(std::max(1, N / 2));
    for (int k = 0; k < N / 2; ++k) tw[k] = std::polar(1.0, -2.0 * M_PI * k / N);
    parallel_for(RX * R, [&](int col) {
        const int x = col / R, r = col % R;
        std::vector<cd> a(N);
        for (int c = 0; c < N; ++c) {
            int rc = 0;
            for (int b = 0; b < log2n; ++b) rc |= ((c >> b) & 1) << (log2n - 1 - b);
            const size_t i = (((size_t)c * RX + x) * R + r) * 2;
            a[rc] = cd(value(in, i, t), value(in, i + 1, t));
        }
        for (int len = 2; len <= N; len <<= 1)
            for (int i = 0; i < N; i += len)
                for (int j = 0; j < len / 2; ++j) {
                    const cd u = a[i + j], v = a[i + j + len / 2] * tw[j * (N / len)];
                    a[i + j] = u + v;
                    a[i + j + len / 2] = u - v;
                }
        for (int b = 0; b < N; ++b) {
            const size_t o = (((size_t)r * N + b) * RX + x) * 2;
            d[o] = a[b].real() / N;
            d[o + 1] = a[b].imag() / N;
        }
    });
    return d;
}

// Exact DDMA gather + beamforming of a Doppler cube: az+el [cell][az][el] / (C*E) and az [cell][az][row] / C.
static void exact_beams(const Shape& s, const Buf& dop, DataType t, const std::vector<int16_t>& lut, int h,
                        std::vector<double>& bf, std::vector<double>& bf1d) {
    const int N = s.chirps, RX = s.rx, NV = s.vel(), C = s.cols, E = s.rows;
    bf.assign(s.array_complex() * 2, 0);
    bf1d.assign(bf.size(), 0);
    std::vector<cd> wc(C), we(E);
    for (int k = 0; k < C; ++k) wc[k] = std::polar(1.0, -2.0 * M_PI * k / C);
    for (int k = 0; k < E; ++k) we[k] = std::polar(1.0, -2.0 * M_PI * k / E);
    parallel_for(s.ranges * NV, [&](int cell) {
        const int r = cell / NV, v = cell % NV - NV / 2;
        std::vector<cd> g((size_t)E * C), A((size_t)E * C);
        for (int j = 0; j < E * C; ++j) {
            const int tx = lut[j] / RX, rx = lut[j] % RX, k = (v + NV * h + NV * tx) & (N - 1);
            const size_t i = (((size_t)r * N + k) * RX + rx) * 2;
            g[j] = cd(value(dop, i, t), value(dop, i + 1, t));
        }
        for (int e = 0; e < E; ++e)
            for (int a = 0; a < C; ++a) {
                cd sum = 0;
                for (int c = 0; c < C; ++c) sum += g[(size_t)e * C + c] * wc[(size_t)a * c % C];
                A[(size_t)e * C + a] = sum / (double)C;
            }
        for (int a = 0; a < C; ++a)
            for (int el = 0; el < E; ++el) {
                cd sum = 0;
                for (int e = 0; e < E; ++e) sum += A[(size_t)e * C + a] * we[el * e % E];
                sum /= (double)E;
                const size_t o = (((size_t)cell * C + a) * E + el) * 2;
                bf[o] = sum.real();
                bf[o + 1] = sum.imag();
                bf1d[o] = A[(size_t)el * C + a].real();
                bf1d[o + 1] = A[(size_t)el * C + a].imag();
            }
    });
}

static int g_failures = 0;
static long g_ties = 0;

// One output against its exact reference. Returns the report line; counts failures.
static std::string check(const Buf& out, DataType t, const std::vector<double>& ref, bool beams) {
    const size_t n = ref.size();
    double max_err = 0, max_ref = 0, worst_tie = 0;
    size_t miss = 0, not_tie = 0, f16_off = 0;
    const bool integer = t == DATA_INT16 || t == DATA_INT32;
    for (size_t i = 0; i < n; ++i) {
        const double v = value(out, i, t), r = ref[i], d = std::fabs(v - r);
        max_err = std::max(max_err, d);
        max_ref = std::max(max_ref, std::fabs(r));
        if (integer) {
            if (v != std::nearbyint(r)) {
                ++miss;
                const double tie = std::fabs(std::fabs(r - std::floor(r)) - 0.5);
                worst_tie = std::max(worst_tie, tie);
                not_tie += tie > 1e-4;
            }
        } else if (t == DATA_FLOAT16) {
            f16_off += d > 0.5 * fp16_ulp(r) + 1e-3;
        }
    }
    char line[200];
    bool ok = true;
    if (integer) {
        g_ties += miss - not_tie;
        ok = not_tie == 0;
        if (not_tie)
            snprintf(line, sizeof(line), "%zu values are not the rounded exact value (not ties)", not_tie);
        else
            snprintf(line, sizeof(line), "rounded exact values, except %zu rounding ties (within %.0e of .5)", miss,
                     worst_tie);
    } else if (t == DATA_FLOAT16) {
        ok = f16_off == 0;
        snprintf(line, sizeof(line), "max |err| %.4f, %zu values beyond fp16 rounding", max_err, f16_off);
    } else {
        const double tol = 2e-6 * max_ref;
        ok = max_err <= tol;
        snprintf(line, sizeof(line), "max |err| %.2e (limit %.2e)", max_err, tol);
    }
    std::string s = line;
    if (beams) {
        size_t po = 0, pr = 0;
        double bo = -1, br = -1;
        for (size_t i = 0; i < n / 2; ++i) {
            const double a = value(out, 2 * i, t), b = value(out, 2 * i + 1, t), p = a * a + b * b;
            const double q = ref[2 * i] * ref[2 * i] + ref[2 * i + 1] * ref[2 * i + 1];
            if (p > bo) { bo = p; po = i; }
            if (q > br) { br = q; pr = i; }
        }
        const double qo = ref[2 * po] * ref[2 * po] + ref[2 * po + 1] * ref[2 * po + 1];
        const bool same = po == pr, tie = !same && br - qo <= 2.0 * std::sqrt(br) + 1.0;
        ok = ok && (same || tie);
        s += same ? ", peak = exact peak" : tie ? ", peak tie" : ", PEAK DIFFERS";
    }
    if (!ok) ++g_failures;
    return (ok ? "ok    " : "FAIL  ") + s;
}

static bool read_file(const std::string& path, void* data, size_t bytes) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    const bool ok = fread(data, 1, bytes, f) == bytes;
    fclose(f);
    return ok;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    Shape s;
    s.chirps = 1024; s.rx = 16; s.tx = 16; s.ranges = 512; s.rows = 4; s.cols = 64;
    int h = 4;
    unsigned seed = 1;
    std::string input, golden;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (!a.compare(0, 8, "--shape=")) {
            if (sscanf(a.c_str() + 8, "%d,%d,%d,%d,%d", &s.chirps, &s.rx, &s.tx, &s.ranges, &s.rows) != 5) {
                fprintf(stderr, "--shape=N,RX,TX,R,E\n");
                return 2;
            }
            s.cols = s.rows > 0 ? s.tx * s.rx / s.rows : 0;
        } else if (!a.compare(0, 4, "--h=")) {
            h = atoi(a.c_str() + 4);
        } else if (!a.compare(0, 8, "--input=")) {
            input = a.substr(8);
        } else if (!a.compare(0, 9, "--golden=")) {
            golden = a.substr(9);
        } else if (!a.compare(0, 7, "--seed=")) {
            seed = (unsigned)atoi(a.c_str() + 7);
        } else {
            fprintf(stderr, "usage: rls_accuracy [--shape=N,RX,TX,R,E] [--h=H] [--input=raw.bin] [--golden=<prefix>] [--seed=S]\n");
            return 2;
        }
    }
    if (const char* e = check_array_shape(s)) { fprintf(stderr, "bad shape: %s\n", e); return 2; }
    std::vector<int16_t> lut;
    if (const char* e = build_gather_lut(s, nullptr, lut)) { fprintf(stderr, "map: %s\n", e); return 2; }
    const size_t n = s.cube_complex() * 2, na = s.array_complex() * 2;

    // Input: int16 raw cube [chirp][rx][range].
    std::vector<int16_t> raw(n);
    if (!input.empty()) {
        if (!read_file(input, raw.data(), n * 2)) { fprintf(stderr, "cannot read %zu bytes from %s\n", n * 2, input.c_str()); return 2; }
    } else {  // three point targets (range, Doppler and RX phase progressions) in noise
        std::mt19937 rng(seed);
        std::normal_distribution<double> noise(0.0, 16.0);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        struct Target { double range, doppler, phase, amp; } tg[3];
        for (auto& t : tg) t = {u(rng) * (s.ranges - 1), u(rng) - 0.5, u(rng) - 0.5, 600 + 1200 * u(rng)};
        for (int c = 0; c < s.chirps; ++c)
            for (int x = 0; x < s.rx; ++x)
                for (int r = 0; r < s.ranges; ++r) {
                    cd z(noise(rng), noise(rng));
                    for (const auto& t : tg) {
                        const double dr = r - t.range;
                        z += t.amp * std::exp(-0.5 * dr * dr) * std::polar(1.0, 2 * M_PI * (t.doppler * c + t.phase * x));
                    }
                    const size_t i = (((size_t)c * s.rx + x) * s.ranges + r) * 2;
                    raw[i] = (int16_t)std::max(-32768.0, std::min(32767.0, std::nearbyint(z.real())));
                    raw[i + 1] = (int16_t)std::max(-32768.0, std::min(32767.0, std::nearbyint(z.imag())));
                }
    }
    printf("rls_accuracy: N=%d RX=%d TX=%d R=%d, %dx%d array, h=%d, input %s, CPU %s x %d threads%s\n", s.chirps, s.rx,
           s.tx, s.ranges, s.rows, s.cols, h, input.empty() ? "synthetic" : input.c_str(), cpu_isa_name(cpu_isa()),
           default_cpu_threads(), ENABLE_HIP ? ", HIP" : "");

    Buf inputs[kNumDataTypes];
    for (int t = 0; t < kNumDataTypes; ++t) {
        inputs[t].assign(n, 0);
        for (size_t i = 0; i < n; ++i) store(inputs[t], i, raw[i], (DataType)t);
    }
    const std::vector<double> exact_dop = exact_doppler(s, inputs[DATA_INT16], DATA_INT16);
#if ENABLE_HIP
    void *d_in = nullptr, *d_dop = nullptr, *d_out = nullptr, *d_work = nullptr;
    int16_t* d_lut = nullptr;
    bool hip_ok = hipMalloc(&d_in, n * 4) == hipSuccess && hipMalloc(&d_dop, n * 4) == hipSuccess &&
                  hipMalloc(&d_work, n * 4) == hipSuccess &&  // two-pass Doppler workspace (largest type)
                  hipMalloc(&d_out, na * 4) == hipSuccess && hipMalloc((void**)&d_lut, lut.size() * 2) == hipSuccess &&
                  hipMemcpy(d_lut, lut.data(), lut.size() * 2, hipMemcpyHostToDevice) == hipSuccess;
    if (!hip_ok) printf("HIP unavailable: CPU only\n");
#endif
    struct Cfg { DataType in, mid, out; };
    const Cfg cfgs[] = {
        {DATA_INT16, DATA_INT16, DATA_INT16},       {DATA_INT16, DATA_FLOAT16, DATA_FLOAT16},
        {DATA_FLOAT16, DATA_FLOAT16, DATA_FLOAT16}, {DATA_INT16, DATA_FLOAT32, DATA_FLOAT32},
        {DATA_FLOAT32, DATA_FLOAT32, DATA_FLOAT32}, {DATA_FLOAT32, DATA_FLOAT32, DATA_INT16},
        {DATA_INT32, DATA_INT32, DATA_INT32},       {DATA_INT16, DATA_INT32, DATA_INT32},
        {DATA_FLOAT32, DATA_INT32, DATA_FLOAT32},
    };
    for (const Cfg& c : cfgs) {
        printf("%s -> %s -> %s\n", kTypeName[c.in], kTypeName[c.mid], kTypeName[c.out]);
        Buf dop(n), bf(na), bf1d(na);
        doppler_fft_cpu(inputs[c.in].data(), dop.data(), s.chirps, s.rx, s.ranges, nullptr, 0, {c.in, c.mid});
        ddma_beamform_cpu(dop.data(), bf.data(), s, lut.data(), h, BEAMFORM_AZIMUTH_ELEVATION, 0, {c.mid, c.out});
        ddma_beamform_cpu(dop.data(), bf1d.data(), s, lut.data(), h, BEAMFORM_AZIMUTH, 0, {c.mid, c.out});
        // fp16 input rounds the int16 values above 2048: its exact Doppler cube is that of the rounded input.
        const std::vector<double> xd = c.in == DATA_FLOAT16 ? exact_doppler(s, inputs[c.in], c.in) : exact_dop;
        std::vector<double> xb, xa;
        exact_beams(s, dop, c.mid, lut, h, xb, xa);
        printf("  CPU Doppler        %s\n", check(dop, c.mid, xd, false).c_str());
        printf("  CPU beams az+el    %s\n", check(bf, c.out, xb, true).c_str());
        printf("  CPU beams az       %s\n", check(bf1d, c.out, xa, true).c_str());
#if ENABLE_HIP
        if (hip_ok) {
            Buf hd(n), hd1(n), hb(na), ha(na);
            const size_t ib = n * data_type_size(c.in), mb = n * data_type_size(c.mid), ob = na * data_type_size(c.out);
            // Doppler both ways: single pass (hd1), then two passes with the workspace (hd, used below).
            bool ran = hipMemcpy(d_in, inputs[c.in].data(), ib, hipMemcpyHostToDevice) == hipSuccess &&
                       !hip_doppler_fft(d_in, d_dop, s.chirps, s.rx, s.ranges, nullptr, 0, nullptr, {c.in, c.mid}) &&
                       hipMemcpy(hd1.data(), d_dop, mb, hipMemcpyDeviceToHost) == hipSuccess &&
                       !hip_doppler_fft(d_in, d_dop, s.chirps, s.rx, s.ranges, nullptr, 0, nullptr, {c.in, c.mid},
                                        d_work) &&
                       hipMemcpy(hd.data(), d_dop, mb, hipMemcpyDeviceToHost) == hipSuccess &&
                       !hip_ddma_beamform(d_dop, d_out, s, d_lut, h, BEAMFORM_AZIMUTH_ELEVATION, 0, nullptr, {c.mid, c.out}) &&
                       hipMemcpy(hb.data(), d_out, ob, hipMemcpyDeviceToHost) == hipSuccess &&
                       !hip_ddma_beamform(d_dop, d_out, s, d_lut, h, BEAMFORM_AZIMUTH, 0, nullptr, {c.mid, c.out}) &&
                       hipMemcpy(ha.data(), d_out, ob, hipMemcpyDeviceToHost) == hipSuccess;
            const bool same = ran && !memcmp(hd.data(), dop.data(), mb) && !memcmp(hd1.data(), dop.data(), mb) &&
                              !memcmp(hb.data(), bf.data(), ob) &&
                              !memcmp(ha.data(), bf1d.data(), ob);
            if (!same) ++g_failures;
            printf("  HIP                %s\n", same ? "ok    bit-identical to the CPU" : ran ? "FAIL  differs from the CPU" : "FAIL  HIP error");
        }
#endif
    }
    if (!golden.empty()) {  // the int16 pipeline against int16 golden cubes
        Buf dop(n), bf(na), bf1d(na);
        doppler_fft_cpu(inputs[DATA_INT16].data(), dop.data(), s.chirps, s.rx, s.ranges, nullptr, 0, {});
        ddma_beamform_cpu(dop.data(), bf.data(), s, lut.data(), h, BEAMFORM_AZIMUTH_ELEVATION, 0, {});
        ddma_beamform_cpu(dop.data(), bf1d.data(), s, lut.data(), h, BEAMFORM_AZIMUTH, 0, {});
        const char* const suffix[3] = {"_doppler.bin", "_bf.bin", "_bf1d.bin"};
        const Buf* const ours[3] = {&dop, &bf, &bf1d};
        const size_t count[3] = {n, na, na};
        printf("int16 pipeline vs golden %s*\n", golden.c_str());
        for (int k = 0; k < 3; ++k) {
            std::vector<int16_t> g(count[k]);
            if (!read_file(golden + suffix[k], g.data(), count[k] * 2)) {
                printf("  %-12s cannot read\n", suffix[k]);
                ++g_failures;
                continue;
            }
            size_t diff = 0, big = 0;
            for (size_t i = 0; i < count[k]; ++i) {
                const int d = std::abs(((const int16_t*)ours[k]->data())[i] - g[i]);
                diff += d != 0;
                big += d > 1;
            }
            if (big) ++g_failures;
            printf("  %-12s %s %zu of %zu values differ (by at most 1 LSB: rounding ties)\n", suffix[k], big ? "FAIL " : "ok   ",
                   diff, count[k]);
        }
    }
#if ENABLE_HIP
    if (d_in) (void)hipFree(d_in);
    if (d_dop) (void)hipFree(d_dop);
    if (d_work) (void)hipFree(d_work);
    if (d_out) (void)hipFree(d_out);
    if (d_lut) (void)hipFree(d_lut);
#endif
    printf("%s: %d failed checks, %ld integer values at rounding ties\n", g_failures ? "FAILED" : "PASSED", g_failures, g_ties);
    return g_failures ? 1 : 0;
}
