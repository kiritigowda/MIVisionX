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
// that every SIMD variant the CPU supports is bit-identical to the scalar reference for every
// combination of int16 / fp16 / int32 / float32 input and output, the data-type conversions, and
// the fp16, float32 and int32 accuracy.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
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

// ---------------------------------------------------------------- fp16
static float h2f(int16_t b) { return half_to_float((uint16_t)b); }
static int16_t f2h(float x) { return (int16_t)float_to_half(x); }
// Spacing of fp16 values around |y| (normal range; 2^-24 below it).
static double half_ulp(double y) {
    const double a = std::fabs(y);
    return a < 6.103515625e-05 ? std::ldexp(1.0, -24) : std::ldexp(1.0, (int)std::floor(std::log2(a)) - 10);
}

// The software conversions: every fp16 value round-trips exactly, and float -> fp16 rounds to
// nearest-even (checked against the compiler's _Float16 conversion where available).
static bool half_conversion_check(std::mt19937& rng) {
    int bad_round_trip = 0;
    for (int b = 0; b < 65536; ++b) {
        const float f = half_to_float((uint16_t)b);
        const bool nan = ((b >> 10) & 31) == 31 && (b & 0x3FF);
        if (nan ? !std::isnan(f) : float_to_half(f) != (uint16_t)b) ++bad_round_trip;
    }
    int bad_rounding = 0;
#ifdef __FLT16_MAX__
    std::uniform_int_distribution<uint32_t> bits;
    for (int i = 0; i < 2000000; ++i) {
        uint32_t u = bits(rng);
        if ((u & 0x7F800000u) == 0x7F800000u) continue;  // Inf / NaN
        if (i & 1) u = (u & 0x8FFFFFFFu) | 0x30000000u;  // half of them near the fp16 range
        float f;
        std::memcpy(&f, &u, sizeof(f));
        const _Float16 h = (_Float16)f;
        uint16_t ref;
        std::memcpy(&ref, &h, sizeof(ref));
        if (float_to_half(f) != ref) ++bad_rounding;
    }
    const char* how = "vs _Float16";
#else
    (void)rng;
    const char* how = "(no _Float16 to compare)";
#endif
    const bool ok = !bad_round_trip && !bad_rounding;
    printf("  fp16 conversions: %d round-trip errors, %d rounding errors %s  %s\n", bad_round_trip, bad_rounding, how,
           ok ? "OK" : "FAILED");
    return ok;
}

// fp16 accuracy against the double-precision model, and agreement with the int16 path.
static bool fp16_accuracy(const Preset& p, std::mt19937& rng) {
    const Shape& s = p.s;
    const int N = s.chirps, RX = s.rx, TX = s.tx, R = s.ranges, E = s.rows, C = s.cols, NV = s.vel();
    std::uniform_int_distribution<int> d(-3000, 3000);
    Cube X(s.cube_complex() * 2), Xh(X.size()), Di(X.size()), Dh(X.size()), Dhh(X.size());
    for (size_t i = 0; i < X.size(); ++i) {
        X[i] = (int16_t)d(rng);
        Xh[i] = f2h(X[i]);
    }
    std::vector<int16_t> lut;
    build_gather_lut(s, nullptr, lut);
    const IoTypes ih{DATA_INT16, DATA_FLOAT16}, hh{DATA_FLOAT16, DATA_FLOAT16};
    doppler_fft_cpu(X.data(), Di.data(), N, RX, R, nullptr, 0);
    doppler_fft_cpu(X.data(), Dh.data(), N, RX, R, nullptr, 0, ih);
    doppler_fft_cpu(Xh.data(), Dhh.data(), N, RX, R, nullptr, 0, hh);
    // excess: error beyond the fp16 rounding (half an fp16 ulp), from float32 arithmetic.
    double excess = 0, vs_i16 = 0;
    auto doppler_err = [&](const Cube& in, bool half_in, const Cube& out) {
        for (int t = 0; t < 3; ++t) {
            const int r = (t * 97 + 5) % R, rx = (t * 5 + 1) % RX;
            for (int b = 0; b < N; b += std::max(1, N / 256)) {
                cd acc = 0;
                for (int c = 0; c < N; ++c) {
                    const int16_t* q = &in[(((size_t)c * RX + rx) * R + r) * 2];
                    acc += (half_in ? cd(h2f(q[0]), h2f(q[1])) : cd(q[0], q[1])) * dft_tw((long)b * c, N);
                }
                acc /= (double)N;
                const size_t o = (((size_t)r * N + b) * RX + rx) * 2;
                excess = std::max({excess, std::fabs(h2f(out[o]) - acc.real()) - 0.5 * half_ulp(acc.real()),
                                   std::fabs(h2f(out[o + 1]) - acc.imag()) - 0.5 * half_ulp(acc.imag())});
            }
        }
    };
    doppler_err(X, false, Dh);
    doppler_err(Xh, true, Dhh);
    for (size_t i = 0; i < Di.size(); ++i) vs_i16 = std::max(vs_i16, (double)std::fabs(h2f(Dh[i]) - Di[i]));

    // Fused beamforming from the fp16 Doppler cube, both modes, fp16 out.
    const size_t arr = s.array_complex() * 2;
    for (int mode = 0; mode < 2; ++mode) {
        Cube B(arr);
        ddma_beamform_cpu(Dh.data(), B.data(), s, lut.data(), p.h, mode, 0, hh);
        for (int t = 0; t < 4; ++t) {
            const int r = (t * 131 + 3) % R, vi = (t * 11 + 2) % NV, v = vi - NV / 2;
            std::vector<cd> A((size_t)E * C);
            for (int j = 0; j < E * C; ++j) {
                const int tx = lut[j] / RX, rx = lut[j] % RX;
                const long k = (((long)v + (long)NV * p.h + (long)NV * tx) % N + N) % N;
                const int16_t* q = &Dh[(((size_t)r * N + k) * RX + rx) * 2];
                A[j] = cd(h2f(q[0]), h2f(q[1]));
            }
            for (int a = 0; a < C; ++a) {
                std::vector<cd> Z(E);
                for (int e = 0; e < E; ++e)
                    for (int c = 0; c < C; ++c) Z[e] += A[(size_t)e * C + c] * dft_tw((long)a * c, C);
                for (int m = 0; m < E; ++m) {
                    cd y = Z[m] / (double)C;
                    if (mode == BEAMFORM_AZIMUTH_ELEVATION) {
                        y = 0;
                        for (int e = 0; e < E; ++e) y += Z[e] * dft_tw((long)e * m, E);
                        y /= (double)C * E;
                    }
                    const size_t o = ((((size_t)r * NV + vi) * C + a) * E + m) * 2;
                    excess = std::max({excess, std::fabs(h2f(B[o]) - y.real()) - 0.5 * half_ulp(y.real()),
                                       std::fabs(h2f(B[o + 1]) - y.imag()) - 0.5 * half_ulp(y.imag())});
                }
            }
        }
    }
    // float32 arithmetic error stays far below one int16 LSB; fp16 output differs from the int16
    // output by its rounding (<= 0.5) plus the int16 rounding (<= 0.5) plus fp16 spacing above 2048.
    const bool ok = excess <= 0.05 && vs_i16 <= 1.0;
    printf("  %-28s fp16 out: max error beyond fp16 rounding %.4f; max |fp16 - int16 output| %.3f  %s\n", p.name, excess,
           vs_i16, ok ? "OK" : "FAILED");
    return ok;
}

// ---------------------------------------------------------------- int16 / fp16 / int32 / float32
// Raw cube storage for any data type: n values (4 bytes each, enough for every type).
using Buf = std::vector<int32_t>;
static const char* const kTypeName[] = {"i16", "f16", "i32", "f32"};
static void put_val(Buf& b, size_t i, double v, DataType t) {
    switch (t) {
        case DATA_INT16: ((int16_t*)b.data())[i] = (int16_t)v; break;
        case DATA_FLOAT16: ((uint16_t*)b.data())[i] = float_to_half((float)v); break;
        case DATA_INT32: ((int32_t*)b.data())[i] = (int32_t)v; break;
        default: ((float*)b.data())[i] = (float)v;
    }
}
static double get_val(const Buf& b, size_t i, DataType t) {
    switch (t) {
        case DATA_INT16: return ((const int16_t*)b.data())[i];
        case DATA_FLOAT16: return half_to_float(((const uint16_t*)b.data())[i]);
        case DATA_INT32: return ((const int32_t*)b.data())[i];
        default: return ((const float*)b.data())[i];
    }
}
// The output conversion every kernel applies to its float32 result.
static void convert_out(const Buf& f32, Buf& o, size_t n, DataType t) {
    o.assign(f32.size(), 0);
    for (size_t i = 0; i < n; ++i) {
        float x = ((const float*)f32.data())[i];
        switch (t) {
            case DATA_INT16: ((int16_t*)o.data())[i] = round_sat_i16(x); break;
            case DATA_FLOAT16:
                x = std::max(-65504.f, std::min(65504.f, x));
                ((uint16_t*)o.data())[i] = float_to_half(x);
                break;
            case DATA_INT32: ((int32_t*)o.data())[i] = round_sat_i32(x); break;
            default: ((float*)o.data())[i] = x;
        }
    }
}

// Every kernel under every supported instruction set must match the scalar reference exactly,
// for all 16 input / output type combinations.
static bool isa_check(const Preset& p, std::mt19937& rng) {
    const Shape& s = p.s;
    const size_t nx = s.cube_complex() * 2, arr = s.array_complex() * 2;
    std::vector<float> win(s.chirps);
    for (int c = 0; c < s.chirps; ++c) win[c] = (float)(0.54 - 0.46 * std::cos(2 * M_PI * c / s.chirps));
    std::vector<int16_t> lut;
    build_gather_lut(s, nullptr, lut);
    const CpuIsa saved = cpu_isa();
    int combos = 0, passed = 0;
    std::string failures;
    for (int ti = 0; ti < kNumDataTypes; ++ti)
        for (int to = 0; to < kNumDataTypes; ++to) {
            const IoTypes io{(DataType)ti, (DataType)to}, back{(DataType)to, (DataType)ti};
            // Input values per type: int16 +-3000; fp16 / float32 fractional; int32 up to +-200000
            // (saturates int16 outputs, exercises the int32 range).
            Buf X(nx);
            std::uniform_real_distribution<double> d(-3000, 3000);
            for (size_t i = 0; i < nx; ++i) {
                const double v = d(rng);
                put_val(X, i, ti == DATA_INT32 ? std::nearbyint(v * 66.7) : ti == DATA_INT16 ? std::nearbyint(v) : v,
                        (DataType)ti);
            }
            // Doppler in -> out; the following stages take the Doppler output in the output type and
            // produce the input type, so every conversion direction is covered.
            auto run_all = [&](std::vector<Buf>& o) {
                o.assign(7, Buf());
                o[0].assign(nx, 0); o[1].assign(nx, 0); o[6].assign(arr, 0);
                doppler_fft_cpu(X.data(), o[0].data(), s.chirps, s.rx, s.ranges, nullptr, 0, io);
                doppler_fft_cpu(X.data(), o[1].data(), s.chirps, s.rx, s.ranges, win.data(), 0, io);
                ddma_map_cpu(o[0].data(), o[6].data(), s, lut.data(), p.h, 0, back);
                Buf V(arr);
                ddma_map_cpu(o[0].data(), V.data(), s, lut.data(), p.h, 0, {io.out, io.out});
                for (int mode = 0; mode < 2; ++mode) {
                    o[2 + mode].assign(arr, 0); o[4 + mode].assign(arr, 0);
                    beamform_fft_cpu(V.data(), o[2 + mode].data(), s, mode, 0, back);
                    ddma_beamform_cpu(o[0].data(), o[4 + mode].data(), s, lut.data(), p.h, mode, 3, back);
                }
            };
            std::vector<Buf> ref, got;
            set_cpu_isa(CPU_ISA_SCALAR);
            run_all(ref);
            bool same = true;
            for (int i = CPU_ISA_BASELINE; i <= CPU_ISA_AVX512; ++i) {
                if (!set_cpu_isa((CpuIsa)i)) continue;
                run_all(got);
                if (got != ref) {
                    same = false;
                    failures += std::string(" ") + kTypeName[ti] + "->" + kTypeName[to] + "@" + cpu_isa_name((CpuIsa)i);
                }
            }
            ++combos;
            passed += same;
        }
    set_cpu_isa(saved);
    std::string isas;
    for (int i = CPU_ISA_BASELINE; i <= CPU_ISA_AVX512; ++i)
        if (set_cpu_isa((CpuIsa)i)) isas += std::string(" ") + cpu_isa_name((CpuIsa)i);
    set_cpu_isa(saved);
    const bool ok = passed == combos;
    printf("  %-30s %d/%d type combinations,%s == scalar%s  %s\n", p.name, passed, combos, isas.c_str(),
           failures.c_str(), ok ? "OK" : "FAILED");
    return ok;
}

// Data-type behaviour:
//  * input: the same values in any input type give bit-identical results;
//  * output: every output type is exactly the conversion of the float32 output;
//  * float32 output against the double-precision model;
//  * int32 beyond the int16 range, against the double-precision model.
static bool types_check(const Preset& p, std::mt19937& rng) {
    const Shape& s = p.s;
    const int N = s.chirps, RX = s.rx, R = s.ranges, E = s.rows, C = s.cols, NV = s.vel();
    const size_t nx = s.cube_complex() * 2, arr = s.array_complex() * 2;
    std::vector<int16_t> lut;
    build_gather_lut(s, nullptr, lut);
    std::uniform_int_distribution<int> d(-2000, 2000);  // exact in every type
    Buf X16(nx);
    for (size_t i = 0; i < nx; ++i) put_val(X16, i, d(rng), DATA_INT16);
    const IoTypes to_f32{DATA_INT16, DATA_FLOAT32};

    // Input types: X as each type; the Doppler cube (float32) as each type for the beamformer.
    Buf Df(nx), Bf(arr);
    doppler_fft_cpu(X16.data(), Df.data(), N, RX, R, nullptr, 0, to_f32);
    ddma_beamform_cpu(Df.data(), Bf.data(), s, lut.data(), p.h, 1, 0, {DATA_FLOAT32, DATA_FLOAT32});
    bool in_same = true;
    for (int t = 0; t < kNumDataTypes; ++t) {
        Buf X(nx), D(nx), Dt(nx), Dt32(nx), B(arr), B32(arr);
        for (size_t i = 0; i < nx; ++i) put_val(X, i, get_val(X16, i, DATA_INT16), (DataType)t);
        doppler_fft_cpu(X.data(), D.data(), N, RX, R, nullptr, 0, {(DataType)t, DATA_FLOAT32});
        in_same &= D == Df;
        // Doppler cube stored as type t (rounded for integer / fp16 types) vs the same values in float32.
        for (size_t i = 0; i < nx; ++i) {
            double v = get_val(Df, i, DATA_FLOAT32);
            if (t == DATA_INT16 || t == DATA_INT32) v = std::nearbyint(v);
            put_val(Dt, i, v, (DataType)t);
            put_val(Dt32, i, get_val(Dt, i, (DataType)t), DATA_FLOAT32);
        }
        ddma_beamform_cpu(Dt.data(), B.data(), s, lut.data(), p.h, 1, 0, {(DataType)t, DATA_FLOAT32});
        ddma_beamform_cpu(Dt32.data(), B32.data(), s, lut.data(), p.h, 1, 0, {DATA_FLOAT32, DATA_FLOAT32});
        in_same &= B == B32;
    }

    // Output types: each equals the conversion of the float32 output (Doppler, map, chain, fused).
    bool out_same = true;
    Buf Vf(arr), Cf(arr);
    ddma_map_cpu(Df.data(), Vf.data(), s, lut.data(), p.h, 0, {DATA_FLOAT32, DATA_FLOAT32});
    beamform_fft_cpu(Vf.data(), Cf.data(), s, 0, 0, {DATA_FLOAT32, DATA_FLOAT32});
    for (int t = 0; t < kNumDataTypes; ++t) {
        const DataType o = (DataType)t;
        Buf D(nx), V(arr), Cb(arr), B(arr), want;
        doppler_fft_cpu(X16.data(), D.data(), N, RX, R, nullptr, 0, {DATA_INT16, o});
        convert_out(Df, want, nx, o);
        out_same &= D == want;
        ddma_map_cpu(Df.data(), V.data(), s, lut.data(), p.h, 0, {DATA_FLOAT32, o});
        convert_out(Vf, want, arr, o);
        out_same &= V == want;
        beamform_fft_cpu(Vf.data(), Cb.data(), s, 0, 0, {DATA_FLOAT32, o});
        convert_out(Cf, want, arr, o);
        out_same &= Cb == want;
        ddma_beamform_cpu(Df.data(), B.data(), s, lut.data(), p.h, 1, 0, {DATA_FLOAT32, o});
        convert_out(Bf, want, arr, o);
        out_same &= B == want;
    }

    // Accuracy against the double-precision model, on sampled cells: float32 output (inputs +-2000)
    // and int32 in / out with inputs up to +-10^6 (outputs far beyond the int16 range).
    auto model_err = [&](const Buf& X, DataType tx, const Buf& D, const Buf& B, DataType to, double& dmax,
                         double& bmax, double& ymax) {
        dmax = bmax = ymax = 0;
        for (int t = 0; t < 3; ++t) {
            const int r = (t * 97 + 5) % R, rx = (t * 5 + 1) % RX;
            for (int b = 0; b < N; b += std::max(1, N / 256)) {
                cd acc = 0;
                for (int c = 0; c < N; ++c) {
                    const size_t i = (((size_t)c * RX + rx) * R + r) * 2;
                    acc += cd(get_val(X, i, tx), get_val(X, i + 1, tx)) * dft_tw((long)b * c, N);
                }
                acc /= (double)N;
                const size_t o = (((size_t)r * N + b) * RX + rx) * 2;
                dmax = std::max({dmax, std::fabs(get_val(D, o, to) - acc.real()), std::fabs(get_val(D, o + 1, to) - acc.imag())});
                ymax = std::max({ymax, std::fabs(acc.real()), std::fabs(acc.imag())});
            }
        }
        for (int t = 0; t < 4; ++t) {  // fused, azimuth + elevation, from the kernel's own Doppler cube
            const int r = (t * 131 + 3) % R, vi = (t * 11 + 2) % NV, v = vi - NV / 2;
            std::vector<cd> A((size_t)E * C);
            for (int j = 0; j < E * C; ++j) {
                const int tx = lut[j] / RX, rx = lut[j] % RX;
                const long k = (((long)v + (long)NV * p.h + (long)NV * tx) % N + N) % N;
                const size_t i = (((size_t)r * N + k) * RX + rx) * 2;
                A[j] = cd(get_val(D, i, to), get_val(D, i + 1, to));
            }
            for (int a = 0; a < C; ++a) {
                std::vector<cd> Z(E);
                for (int e = 0; e < E; ++e)
                    for (int c = 0; c < C; ++c) Z[e] += A[(size_t)e * C + c] * dft_tw((long)a * c, C);
                for (int m = 0; m < E; ++m) {
                    cd y = 0;
                    for (int e = 0; e < E; ++e) y += Z[e] * dft_tw((long)e * m, E);
                    y /= (double)C * E;
                    const size_t o = ((((size_t)r * NV + vi) * C + a) * E + m) * 2;
                    bmax = std::max({bmax, std::fabs(get_val(B, o, to) - y.real()), std::fabs(get_val(B, o + 1, to) - y.imag())});
                }
            }
        }
    };
    double f_d, f_b, f_y, i_d, i_b, i_y;
    model_err(X16, DATA_INT16, Df, Bf, DATA_FLOAT32, f_d, f_b, f_y);
    Buf X32(nx), D32(nx), B32(arr);
    std::uniform_int_distribution<int> big(-1000000, 1000000);
    for (size_t i = 0; i < nx; ++i) put_val(X32, i, big(rng), DATA_INT32);
    const IoTypes ii{DATA_INT32, DATA_INT32};
    doppler_fft_cpu(X32.data(), D32.data(), N, RX, R, nullptr, 0, ii);
    ddma_beamform_cpu(D32.data(), B32.data(), s, lut.data(), p.h, 1, 0, ii);
    model_err(X32, DATA_INT32, D32, B32, DATA_INT32, i_d, i_b, i_y);
    // float32: error from float32 arithmetic only; relative to the largest output value.
    // int32: within 1 of the exact value (rounding 0.5 + float32 error).
    const double f_rel = std::max(f_d, f_b) / f_y;
    const bool ok = in_same && out_same && f_rel < 1e-5 && i_d <= 1.0 && i_b <= 1.0;
    printf("  %-30s inputs %s, outputs %s; f32 max error %.2e (rel %.1e); i32 (|out| <= %.0f) max error "
           "Doppler %.3f BF %.3f  %s\n",
           p.name, in_same ? "identical" : "DIFFER", out_same ? "== converted f32" : "DIFFER", std::max(f_d, f_b), f_rel,
           i_y, i_d, i_b, ok ? "OK" : "FAILED");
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
    printf("SIMD variants vs scalar reference (bit-exact), all int16 / fp16 / int32 / float32 input -> output types:\n");
    for (const Preset& p : presets) ok &= isa_check(p, rng);
    printf("Data types:\n");
    for (const Preset& p : presets) ok &= types_check(p, rng);
    printf("fp16:\n");
    ok &= half_conversion_check(rng);
    for (const Preset& p : presets) ok &= fp16_accuracy(p, rng);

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
