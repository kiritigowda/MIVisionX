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

// CPU compute self-test: checks the vx_rls CPU kernels against an independent double-precision
// DFT model (sampled cells) over several array configurations, and checks that
//   DDMAMap + BeamformFFT == DDMABeamform (bit-exact), threaded == sequential (bit-exact),
// and that every SIMD variant the CPU supports is bit-identical to the scalar reference.
#include <algorithm>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

#include "rls_compute.h"
using namespace rls;
using cd = std::complex<double>;
using Cube = std::vector<int16_t>;

static int16_t ref_q(double x) { return (int16_t)std::max(-32768.0, std::min(32767.0, std::nearbyint(x))); }
static cd dft_tw(long k, long n) { return std::polar(1.0, -2.0 * M_PI * (double)(k % n) / (double)n); }

struct Preset {
    const char* name;
    Shape s;
    int h;
    bool custom_map, window;
};

static bool run(const Preset& p, std::mt19937& rng) {
    const Shape& s = p.s;
    const int N = s.chirps, RX = s.rx, TX = s.tx, R = s.ranges, E = s.rows, C = s.cols, NV = s.vel();
    if (const char* e = check_array_shape(s)) { printf("  %s: bad preset: %s\n", p.name, e); return false; }
    std::uniform_int_distribution<int> d(-3000, 3000);
    Cube X(s.cube_complex() * 2), D(X.size()), Dt(X.size());
    for (auto& v : X) v = (int16_t)d(rng);

    // Optional custom antenna map: a random bijection of (tx, rx) onto the E x C array.
    std::vector<int32_t> map;
    if (p.custom_map) {
        std::vector<int> slots(E * C);
        std::iota(slots.begin(), slots.end(), 0);
        std::shuffle(slots.begin(), slots.end(), rng);
        map.resize((size_t)TX * RX * 2);
        for (int i = 0; i < TX * RX; ++i) { map[2 * i] = slots[i] / C; map[2 * i + 1] = slots[i] % C; }
    }
    std::vector<int16_t> lut;
    if (const char* e = build_gather_lut(s, p.custom_map ? map.data() : nullptr, lut)) {
        printf("  %s: lut: %s\n", p.name, e);
        return false;
    }
    // Position of each (tx, rx) in the array, from first principles (not from the lut).
    auto pos = [&](int tx, int rx, int& row, int& col) {
        if (p.custom_map) { row = map[(tx * RX + rx) * 2]; col = map[(tx * RX + rx) * 2 + 1]; }
        else { const int tiles = C / RX; row = tx / tiles; col = RX * (tx % tiles) + rx; }
    };
    std::vector<float> win;
    if (p.window) {
        win.resize(N);
        for (int c = 0; c < N; ++c) win[c] = (float)(0.5 - 0.5 * std::cos(2 * M_PI * c / N));
    }

    doppler_fft_cpu(X.data(), D.data(), N, RX, R, p.window ? win.data() : nullptr, 1);
    doppler_fft_cpu(X.data(), Dt.data(), N, RX, R, p.window ? win.data() : nullptr, 0);
    bool same = D == Dt;

    // Doppler vs double DFT on sampled (r, rx).
    int errD = 0;
    for (int t = 0; t < 3; ++t) {
        const int r = (t * 97 + 5) % R, rx = (t * 5 + 1) % RX;
        for (int b = 0; b < N; b += std::max(1, N / 256)) {
            cd acc = 0;
            for (int c = 0; c < N; ++c) {
                const int16_t* q = &X[(((size_t)c * RX + rx) * R + r) * 2];
                const double w = p.window ? (double)win[c] : 1.0;
                acc += cd(q[0] * w, q[1] * w) * dft_tw((long)b * c, N);
            }
            const int16_t* o = &D[(((size_t)r * N + b) * RX + rx) * 2];
            errD = std::max({errD, std::abs(o[0] - ref_q(acc.real() / N)), std::abs(o[1] - ref_q(acc.imag() / N))});
        }
    }

    // Beamforming in all three forms, both modes.
    const size_t arr = s.array_complex() * 2;
    int errB[2] = {0, 0};
    for (int mode = 0; mode < 2; ++mode) {
        Cube V(arr), Bc(arr), Bf(arr), Bt(arr);
        ddma_map_cpu(D.data(), V.data(), s, lut.data(), p.h, 1);
        beamform_fft_cpu(V.data(), Bc.data(), s, mode, 1);
        ddma_beamform_cpu(D.data(), Bf.data(), s, lut.data(), p.h, mode, 1);
        ddma_beamform_cpu(D.data(), Bt.data(), s, lut.data(), p.h, mode, 0);
        same &= Bc == Bf && Bt == Bf;
        for (int t = 0; t < 4; ++t) {
            const int r = (t * 131 + 3) % R, vi = (t * 11 + 2) % NV, v = vi - NV / 2;
            std::vector<cd> A((size_t)E * C);
            for (int tx = 0; tx < TX; ++tx)
                for (int rx = 0; rx < RX; ++rx) {
                    int row, col;
                    pos(tx, rx, row, col);
                    const long k = (((long)v + (long)NV * p.h + (long)NV * tx) % N + N) % N;
                    const int16_t* q = &D[(((size_t)r * N + k) * RX + rx) * 2];
                    A[(size_t)row * C + col] = cd(q[0], q[1]);
                }
            for (int a = 0; a < C; ++a) {
                std::vector<cd> Z(E);
                for (int e = 0; e < E; ++e)
                    for (int c = 0; c < C; ++c) Z[e] += A[(size_t)e * C + c] * dft_tw((long)a * c, C);
                const int16_t* o = &Bf[((((size_t)r * NV + vi) * C + a) * E) * 2];
                for (int m = 0; m < E; ++m) {
                    cd y = Z[m] / (double)C;
                    if (mode == BEAMFORM_AZIMUTH_ELEVATION) {
                        y = 0;
                        for (int e = 0; e < E; ++e) y += Z[e] * dft_tw((long)e * m, E);
                        y /= (double)C * E;
                    }
                    errB[mode] = std::max({errB[mode], std::abs(o[2 * m] - ref_q(y.real())),
                                           std::abs(o[2 * m + 1] - ref_q(y.imag()))});
                }
            }
        }
    }
    const bool ok = same && errD <= 1 && errB[0] <= 1 && errB[1] <= 1;
    printf("  %-28s N=%-4d RX=%-2d TX=%-2d R=%-3d E=%-2d C=%-3d h=%-2d: Doppler %d LSB, BF az %d LSB, BF az+el %d LSB, "
           "chain==fused==threaded: %s  %s\n",
           p.name, N, RX, TX, R, E, C, p.h, errD, errB[0], errB[1], same ? "yes" : "NO", ok ? "OK" : "FAILED");
    return ok;
}

// Every kernel under every supported instruction set must match the scalar reference exactly.
static bool isa_check(const Preset& p, std::mt19937& rng) {
    const Shape& s = p.s;
    std::uniform_int_distribution<int> d(-3000, 3000);
    Cube X(s.cube_complex() * 2);
    for (auto& v : X) v = (int16_t)d(rng);
    std::vector<float> win(s.chirps);
    for (int c = 0; c < s.chirps; ++c) win[c] = (float)(0.54 - 0.46 * std::cos(2 * M_PI * c / s.chirps));
    std::vector<int16_t> lut;
    build_gather_lut(s, nullptr, lut);
    auto run_all = [&](std::vector<Cube>& o) {
        const size_t arr = s.array_complex() * 2;
        o.assign(7, Cube());
        o[0].resize(X.size()); o[1].resize(X.size());
        doppler_fft_cpu(X.data(), o[0].data(), s.chirps, s.rx, s.ranges, nullptr, 0);
        doppler_fft_cpu(X.data(), o[1].data(), s.chirps, s.rx, s.ranges, win.data(), 0);
        Cube V(arr);
        ddma_map_cpu(o[0].data(), V.data(), s, lut.data(), p.h, 0);
        for (int mode = 0; mode < 2; ++mode) {
            o[2 + mode].resize(arr); o[4 + mode].resize(arr);
            beamform_fft_cpu(V.data(), o[2 + mode].data(), s, mode, 0);
            ddma_beamform_cpu(o[0].data(), o[4 + mode].data(), s, lut.data(), p.h, mode, 3);
        }
    };
    const CpuIsa saved = cpu_isa();
    std::vector<Cube> ref, got;
    set_cpu_isa(CPU_ISA_SCALAR);
    run_all(ref);
    bool ok = true;
    printf("  %-28s", p.name);
    for (int i = CPU_ISA_BASELINE; i <= CPU_ISA_AVX512; ++i) {
        if (!set_cpu_isa((CpuIsa)i)) continue;
        run_all(got);
        const bool same = got == ref;
        printf(" %s %s", cpu_isa_name((CpuIsa)i), same ? "==" : "!=");
        ok &= same;
    }
    printf(" scalar  %s\n", ok ? "OK" : "FAILED");
    set_cpu_isa(saved);
    return ok;
}

int main() {
    std::mt19937 rng(1);
    const Preset presets[] = {
        {"16x16 MIMO, 4x64 array", {1024, 16, 16, 512, 4, 64}, 1, false, false},
        {"small, 2x16, negative h", {256, 8, 4, 64, 2, 16}, -3, false, false},
        {"small, custom map, window", {256, 8, 4, 64, 2, 16}, 2, true, true},
        {"N=4096, single row", {4096, 4, 8, 16, 1, 32}, 0, false, true},
        {"16-row elevation", {64, 4, 16, 8, 16, 4}, 5, false, false},
        {"37 range bins (partial blocks)", {128, 4, 4, 37, 2, 8}, -2, false, true},
    };
    bool ok = true;
    printf("CPU instruction set: %s\n", cpu_isa_name(cpu_isa()));
    for (const Preset& p : presets) ok &= run(p, rng);
    printf("SIMD variants vs scalar reference (bit-exact):\n");
    for (const Preset& p : presets) ok &= isa_check(p, rng);

    // Shape / map validation.
    std::vector<int16_t> lut;
    const Shape bad = {1000, 16, 16, 512, 4, 64};
    const Shape good = {256, 8, 4, 64, 2, 16};
    std::vector<int32_t> dup((size_t)4 * 8 * 2, 0);  // every pair mapped to (0, 0)
    const bool rejects = check_array_shape(bad) && build_gather_lut(good, dup.data(), lut);
    printf("  rejects non-power-of-two N and non-bijective map: %s\n", rejects ? "yes" : "NO");
    ok &= rejects;
    printf("%s\n", ok ? "COMPUTE TEST OK" : "COMPUTE TEST FAILED");
    return ok ? 0 : 1;
}
