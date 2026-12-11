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

// CPU implementation of the vx_rls kernels, float32 internally: shared tables, thread pool,
// instruction-set dispatch, and the scalar reference. The vectorized kernels are in
// rls_cpu_simd.inc (one build per instruction set); they are bit-identical to the reference.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#include "rls_compute.h"
#include "rls_cpu_internal.h"

namespace rls {
namespace {

struct cf {
    float re, im;
};

// W4096^k = exp(-j 2 pi k / 4096), k = 0..2047. A size-n FFT uses stride 4096/n; because the
// stride is a power of two this gives exactly the per-size tables exp(-j 2 pi j / n). The HIP
// back end uses the same table.
const cf* twiddles() {
    static const std::vector<cf> w = [] {
        std::vector<cf> t(kMaxFft / 2);
        for (int k = 0; k < kMaxFft / 2; ++k) {
            const double a = -2.0 * M_PI * k / (double)kMaxFft;
            t[k] = {(float)std::cos(a), (float)std::sin(a)};
        }
        return t;
    }();
    return w.data();
}

inline cf cmul(cf a, cf b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }

void bit_reverse(cf* x, int n) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
}

// In-place radix-2 DIT forward FFT, n a power of two <= kMaxFft, unscaled.
// exact_quarter: multiply by the quarter-turn twiddle as an exact -j (used for the elevation FFT).
void fft(cf* x, int n, bool exact_quarter = false) {
    const cf* w = twiddles();
    bit_reverse(x, n);
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1, step = kMaxFft / len;
        for (int i = 0; i < n; i += len)
            for (int j = 0; j < half; ++j) {
                const cf a = x[i + j], b = x[i + j + half];
                const cf v = (exact_quarter && j * step == kMaxFft / 4) ? cf{b.im, -b.re} : cmul(b, w[j * step]);
                x[i + j] = {a.re + v.re, a.im + v.im};
                x[i + j + half] = {a.re - v.re, a.im - v.im};
            }
    }
}

template <class F>
void parallel_for(int nthreads, int total, F f) {
    cpu::parallel_run(nthreads, total, [](void* ctx, int i) { (*(F*)ctx)(i); }, &f);
}

inline void store(int16_t* p, cf v, float scale) {
    p[0] = round_sat_i16(v.re * scale);
    p[1] = round_sat_i16(v.im * scale);
}

inline size_t doppler_bin(const Shape& s, int v, int h, int tx) {
    return (size_t)((v + s.vel() * h + s.vel() * tx) & (s.chirps - 1));
}

// Gather the virtual array of cell (r, vi) from the Doppler cube into A[e*C + c].
void gather_cell(const int16_t* D, const Shape& s, const int16_t* lut, int h, int r, int vi, cf* A) {
    const int v = vi - s.vel() / 2;
    for (int j = 0; j < s.rows * s.cols; ++j) {
        const int tx = lut[j] / s.rx, rx = lut[j] % s.rx;
        const int16_t* p = D + (((size_t)r * s.chirps + doppler_bin(s, v, h, tx)) * s.rx + rx) * 2;
        A[j] = {(float)p[0], (float)p[1]};
    }
}

// Azimuth FFT on each row of A, then write B[r][vi][a][e] (optionally after the elevation FFT).
void beamform_cell(cf* A, const Shape& s, int mode, int16_t* out_cell) {
    const int E = s.rows, C = s.cols;
    for (int e = 0; e < E; ++e) fft(&A[e * C], C);
    cf col[kMaxRows];
    const float scale = 1.0f / (float)(mode == BEAMFORM_AZIMUTH ? C : C * E);
    for (int a = 0; a < C; ++a) {
        for (int e = 0; e < E; ++e) col[e] = A[e * C + a];
        if (mode == BEAMFORM_AZIMUTH_ELEVATION) fft(col, E, true);
        for (int e = 0; e < E; ++e) store(out_cell + ((size_t)a * E + e) * 2, col[e], scale);
    }
}

}  // namespace

const char* check_doppler_shape(int chirps, int rx, int ranges) {
    if (!is_pow2(chirps) || chirps < 2 || chirps > kMaxFft) return "chirps must be a power of two in [2, 4096]";
    if (rx < 1 || ranges < 1) return "RX and range counts must be positive";
    return nullptr;
}

const char* check_array_shape(const Shape& s) {
    if (const char* e = check_doppler_shape(s.chirps, s.rx, s.ranges)) return e;
    if (!is_pow2(s.tx) || s.tx > s.chirps / 2) return "TX count must be a power of two and at most chirps/2";
    if (!is_pow2(s.rows) || s.rows > kMaxRows) return "array rows must be a power of two <= 16";
    if (!is_pow2(s.cols) || s.cols < 2) return "array columns must be a power of two >= 2";
    if ((long)s.rows * s.cols > kMaxChannels) return "virtual array larger than 1024 elements";
    if ((long)s.tx * s.rx != (long)s.rows * s.cols) return "TX * RX must equal rows * columns";
    return nullptr;
}

const char* build_gather_lut(const Shape& s, const int32_t* map, std::vector<int16_t>& lut) {
    const int n = s.rows * s.cols;
    lut.assign(n, -1);
    for (int tx = 0; tx < s.tx; ++tx)
        for (int rx = 0; rx < s.rx; ++rx) {
            int row, col;
            if (map) {
                row = map[(tx * s.rx + rx) * 2 + 0];
                col = map[(tx * s.rx + rx) * 2 + 1];
            } else {
                if (s.cols % s.rx) return "default layout needs columns to be a multiple of RX; supply a map";
                const int tiles = s.cols / s.rx;
                row = tx / tiles;
                col = s.rx * (tx % tiles) + rx;
            }
            if (row < 0 || row >= s.rows || col < 0 || col >= s.cols) return "map entry outside the virtual array";
            int16_t& slot = lut[row * s.cols + col];
            if (slot >= 0) return "map assigns two channels to the same virtual element";
            slot = (int16_t)(tx * s.rx + rx);
        }
    return nullptr;
}

static void doppler_fft_scalar(const int16_t* in, int16_t* out, int chirps, int rx, int ranges, const float* window,
                     int num_threads) {
    const float scale = 1.0f / (float)chirps;
    parallel_for(num_threads, rx * ranges, [&](int item) {
        cf* s = (cf*)cpu::scratch(0, sizeof(cf) * chirps);
        const int x = item / ranges, r = item % ranges;  // all ranges of RX0, then RX1, ...
        for (int c = 0; c < chirps; ++c) {
            const int16_t* p = in + (((size_t)c * rx + x) * ranges + r) * 2;
            s[c] = window ? cf{p[0] * window[c], p[1] * window[c]} : cf{(float)p[0], (float)p[1]};
        }
        fft(s, chirps);
        for (int b = 0; b < chirps; ++b) store(out + (((size_t)r * chirps + b) * rx + x) * 2, s[b], scale);
    });
}

void ddma_map_cpu(const int16_t* in, int16_t* out, const Shape& s, const int16_t* lut, int h, int num_threads) {
    const int n = s.rows * s.cols;
    parallel_for(num_threads, s.ranges * s.vel(), [&](int cell) {
        const int r = cell / s.vel(), vi = cell % s.vel(), v = vi - s.vel() / 2;
        int16_t* o = out + (size_t)cell * n * 2;
        for (int j = 0; j < n; ++j) {
            const int tx = lut[j] / s.rx, rx = lut[j] % s.rx;
            const int16_t* p = in + (((size_t)r * s.chirps + doppler_bin(s, v, h, tx)) * s.rx + rx) * 2;
            o[2 * j] = p[0];
            o[2 * j + 1] = p[1];
        }
    });
}

static void beamform_fft_scalar(const int16_t* in, int16_t* out, const Shape& s, int mode, int num_threads) {
    const int n = s.rows * s.cols;
    parallel_for(num_threads, s.ranges * s.vel(), [&](int cell) {
        cf* A = (cf*)cpu::scratch(0, sizeof(cf) * n);
        const int16_t* p = in + (size_t)cell * n * 2;
        for (int j = 0; j < n; ++j) A[j] = {(float)p[2 * j], (float)p[2 * j + 1]};
        beamform_cell(A, s, mode, out + (size_t)cell * n * 2);
    });
}

static void ddma_beamform_scalar(const int16_t* in, int16_t* out, const Shape& s, const int16_t* lut, int h, int mode,
                       int num_threads) {
    const int n = s.rows * s.cols;
    parallel_for(num_threads, s.ranges * s.vel(), [&](int cell) {
        cf* A = (cf*)cpu::scratch(0, sizeof(cf) * n);
        gather_cell(in, s, lut, h, cell / s.vel(), cell % s.vel(), A);
        beamform_cell(A, s, mode, out + (size_t)cell * n * 2);
    });
}

// ------------------------------------------------------------------ shared tables and threads
namespace cpu {

namespace {
struct Tables {
    float re[kMaxFft / 2], im[kMaxFft / 2];
    uint16_t rev[2 * kMaxFft];  // permutation for size n at offset n
    Tables() {
        for (int k = 0; k < kMaxFft / 2; ++k) {
            const double a = -2.0 * M_PI * k / (double)kMaxFft;
            re[k] = (float)std::cos(a);
            im[k] = (float)std::sin(a);
        }
        for (int n = 1; n <= kMaxFft; n <<= 1) {
            int bits = 0;
            while ((1 << bits) < n) ++bits;
            for (int i = 0; i < n; ++i) {
                int r = 0;
                for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
                rev[n + i] = (uint16_t)r;
            }
        }
    }
};
const Tables& tables() {
    static const Tables t;
    return t;
}

// Index of the calling thread in the pool: 0 for the caller of parallel_run, 1.. for workers.
// Plain data, so it registers no thread-exit destructor (the module must stay unloadable).
thread_local int t_worker = 0;

// Persistent worker pool. One job runs at a time (concurrent callers are serialized); the
// calling thread takes part, and each participant owns two scratch buffers.
class Pool {
public:
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        start_.notify_all();
        for (auto& t : workers_) t.join();
        for (auto& b : buffers_)
            for (int s = 0; s < 2; ++s) ::operator delete(b.p[s], std::align_val_t(64));
    }

    void run(int threads, int total, void (*fn)(void*, int), void* ctx) {
        std::lock_guard<std::mutex> job(job_);
        threads = std::max(1, std::min(threads, total));
        grow(threads);
        if (threads == 1) {
            for (int i = 0; i < total; ++i) fn(ctx, i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            fn_ = fn;
            ctx_ = ctx;
            total_ = total;
            next_.store(0);
            helpers_ = threads - 1;
            pending_ = helpers_;
            ++generation_;
        }
        start_.notify_all();
        work();
        std::unique_lock<std::mutex> lk(m_);
        done_.wait(lk, [&] { return pending_ == 0; });
    }

    // Only called from inside a job, by its participants.
    void* scratch(int slot, size_t bytes) {
        Buffer& b = buffers_[t_worker];
        if (b.size[slot] < bytes) {
            ::operator delete(b.p[slot], std::align_val_t(64));
            b.p[slot] = ::operator new(bytes, std::align_val_t(64));
            b.size[slot] = bytes;
        }
        return b.p[slot];
    }

private:
    struct Buffer {
        void* p[2] = {nullptr, nullptr};
        size_t size[2] = {0, 0};
    };

    // Called with job_ held: make sure `threads` participants (caller + workers) exist.
    void grow(int threads) {
        if (buffers_.size() < (size_t)threads) buffers_.resize(threads);
        while ((int)workers_.size() < threads - 1) {
            const int id = (int)workers_.size() + 1;
            workers_.emplace_back([this, id] { loop(id); });
        }
    }

    void work() {
        for (int i; (i = next_.fetch_add(1)) < total_;) fn_(ctx_, i);
    }

    void loop(int id) {
        t_worker = id;
        unsigned long long seen = 0;
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            start_.wait(lk, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            if (id > helpers_) continue;
            lk.unlock();
            work();
            lk.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }

    std::mutex job_, m_;
    std::condition_variable start_, done_;
    std::vector<std::thread> workers_;
    std::vector<Buffer> buffers_ = std::vector<Buffer>(1);
    void (*fn_)(void*, int) = nullptr;
    void* ctx_ = nullptr;
    int total_ = 0, helpers_ = 0, pending_ = 0;
    std::atomic<int> next_{0};
    unsigned long long generation_ = 0;
    bool stop_ = false;
};

Pool& pool() {
    static Pool p;
    return p;
}
}  // namespace

const float* twiddle_re() { return tables().re; }
const float* twiddle_im() { return tables().im; }
const uint16_t* bit_reverse_table(int n) { return tables().rev + n; }

int resolve_threads(int num_threads) {
    return num_threads > 0 ? num_threads : (int)std::max(1u, std::thread::hardware_concurrency());
}

void parallel_run(int num_threads, int total, void (*fn)(void* ctx, int i), void* ctx) {
    if (total > 0) pool().run(resolve_threads(num_threads), total, fn, ctx);
}

void* scratch(int slot, size_t bytes) { return pool().scratch(slot, bytes); }

namespace {
struct Shared {
    std::mutex m;
    void* p = nullptr;
    size_t size = 0;
    ~Shared() { ::operator delete(p, std::align_val_t(64)); }
};
Shared& shared() {
    static Shared s;
    return s;
}
}  // namespace

void* shared_acquire(size_t bytes) {
    Shared& s = shared();
    s.m.lock();
    if (s.size < bytes) {
        ::operator delete(s.p, std::align_val_t(64));
        s.p = ::operator new(bytes, std::align_val_t(64));
        s.size = bytes;
    }
    return s.p;
}

void shared_release() { shared().m.unlock(); }

}  // namespace cpu

// ------------------------------------------------------------------ instruction-set dispatch
namespace {

bool isa_supported(CpuIsa isa) {
    switch (isa) {
        case CPU_ISA_SCALAR:
        case CPU_ISA_BASELINE:
            return true;
#if RLS_HAVE_AVX2
        case CPU_ISA_AVX2:
            return __builtin_cpu_supports("avx2");
#endif
#if RLS_HAVE_AVX512
        case CPU_ISA_AVX512:
            return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                   __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl");
#endif
        default:
            return false;
    }
}

std::atomic<int> g_isa{-1};

const cpu::Kernels* kernels(CpuIsa isa) {
    switch (isa) {
#if RLS_HAVE_AVX512
        case CPU_ISA_AVX512:
            return &cpu::kKernelsAvx512;
#endif
#if RLS_HAVE_AVX2
        case CPU_ISA_AVX2:
            return &cpu::kKernelsAvx2;
#endif
        case CPU_ISA_BASELINE:
            return &cpu::kKernelsBaseline;
        default:
            return nullptr;  // scalar reference
    }
}

}  // namespace

const char* cpu_isa_name(CpuIsa isa) {
    static const char* const names[] = {"scalar", "baseline", "avx2", "avx512"};
    return isa >= CPU_ISA_SCALAR && isa <= CPU_ISA_AVX512 ? names[isa] : "unknown";
}

CpuIsa cpu_isa() {
    int isa = g_isa.load();
    if (isa < 0) {
        isa = CPU_ISA_BASELINE;
        for (int i = CPU_ISA_AVX512; i > CPU_ISA_BASELINE; --i)
            if (isa_supported((CpuIsa)i)) {
                isa = i;
                break;
            }
        // RLS_CPU_ISA=scalar|baseline|avx2|avx512 selects another supported path.
        if (const char* env = std::getenv("RLS_CPU_ISA"))
            for (int i = CPU_ISA_SCALAR; i <= CPU_ISA_AVX512; ++i)
                if (!std::strcmp(env, cpu_isa_name((CpuIsa)i)) && isa_supported((CpuIsa)i)) isa = i;
        g_isa.store(isa);
    }
    return (CpuIsa)isa;
}

bool set_cpu_isa(CpuIsa isa) {
    if (!isa_supported(isa)) return false;
    g_isa.store(isa);
    return true;
}

void doppler_fft_cpu(const int16_t* in, int16_t* out, int chirps, int rx, int ranges, const float* window,
                     int num_threads) {
    if (const cpu::Kernels* k = kernels(cpu_isa())) k->doppler(in, out, chirps, rx, ranges, window, num_threads);
    else doppler_fft_scalar(in, out, chirps, rx, ranges, window, num_threads);
}

void beamform_fft_cpu(const int16_t* in, int16_t* out, const Shape& s, int mode, int num_threads) {
    if (const cpu::Kernels* k = kernels(cpu_isa())) k->beamform(in, out, s, nullptr, 0, mode, num_threads);
    else beamform_fft_scalar(in, out, s, mode, num_threads);
}

void ddma_beamform_cpu(const int16_t* in, int16_t* out, const Shape& s, const int16_t* lut, int h, int mode,
                       int num_threads) {
    if (const cpu::Kernels* k = kernels(cpu_isa())) k->beamform(in, out, s, lut, h, mode, num_threads);
    else ddma_beamform_scalar(in, out, s, lut, h, mode, num_threads);
}

}  // namespace rls
