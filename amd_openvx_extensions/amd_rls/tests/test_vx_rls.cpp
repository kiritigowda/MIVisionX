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

// OpenVX test of vx_rls: loads the module with vxLoadKernels, runs
//   DopplerFFT -> DDMAMap -> BeamformFFT   and   DopplerFFT -> DDMABeamform
// in one graph (virtual intermediates), compares with the compute API, checks validator
// rejections and the module lifecycle.   usage: rls_test_vx [cpu|gpu]
#include <VX/vx.h>
#include <vx_ext_amd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "rls_compute.h"
#include "vx_ext_rls.h"
using namespace rls;
using Cube = std::vector<int16_t>;

static bool ok = true;
static void check(bool cond, const char* what) {
    printf("  %-62s %s\n", what, cond ? "ok" : "FAILED");
    ok &= cond;
}
static vx_tensor tensor(vx_context c, std::initializer_list<vx_size> dims, vx_enum type = VX_TYPE_INT16) {
    return vxCreateTensor(c, dims.size(), dims.begin(), type, 0);
}
static vx_status copy(vx_tensor t, void* p, vx_enum usage) {
    vx_size nd = 0, dims[6] = {0}, start[6] = {0}, stride[6];
    vx_enum type = 0;
    vxQueryTensor(t, VX_TENSOR_NUMBER_OF_DIMS, &nd, sizeof(nd));
    vxQueryTensor(t, VX_TENSOR_DIMS, dims, sizeof(vx_size) * nd);
    vxQueryTensor(t, VX_TENSOR_DATA_TYPE, &type, sizeof(type));
    stride[0] = type == VX_TYPE_INT16 ? 2 : 4;
    for (vx_size i = 1; i < nd; ++i) stride[i] = stride[i - 1] * dims[i - 1];
    return vxCopyTensorPatch(t, nd, start, dims, stride, p, usage, VX_MEMORY_TYPE_HOST);
}
static int max_diff(const Cube& a, const Cube& b) {
    int m = 0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}
static vx_scalar i32(vx_context c, vx_int32 v) { return vxCreateScalar(c, VX_TYPE_INT32, &v); }

int main(int argc, char** argv) {
    const bool gpu = argc > 1 && !strcmp(argv[1], "gpu");
    vx_context ctx = vxCreateContext();
    if (gpu) {
        AgoTargetAffinityInfo affinity = {AGO_TARGET_AFFINITY_GPU, 0, 0, 0};
        vxSetContextAttribute(ctx, VX_CONTEXT_ATTRIBUTE_AMD_AFFINITY, &affinity, sizeof(affinity));
    }
    printf("vx_rls OpenVX test, context affinity %s\n", gpu ? "GPU" : "CPU");
    check(vxLoadKernels(ctx, "vx_rls") == VX_SUCCESS, "vxLoadKernels(vx_rls)");
    vx_kernel k = vxGetKernelByEnum(ctx, VX_KERNEL_RLS_DDMA_BEAMFORM);
    char name[VX_MAX_KERNEL_NAME] = {0};
    vxQueryKernel(k, VX_KERNEL_NAME, name, sizeof(name));
    check(!strcmp(name, VX_KERNEL_RLS_DDMA_BEAMFORM_NAME), "kernel enum resolves to org.rls.DDMABeamform");
    vxReleaseKernel(&k);

    // Array: N=256 chirps, 8 RX, 4 TX, 64 ranges, 2 x 16 virtual array, custom map, Hann window.
    const Shape s = {256, 8, 4, 64, 2, 16};
    const int N = s.chirps, RX = s.rx, TX = s.tx, R = s.ranges, E = s.rows, C = s.cols, NV = s.vel(), h = -1;
    std::mt19937 rng(3);
    std::uniform_int_distribution<int> d(-3000, 3000);
    Cube x(s.cube_complex() * 2);
    for (auto& v : x) v = (int16_t)d(rng);
    std::vector<float> win(N);
    for (int c = 0; c < N; ++c) win[c] = (float)(0.5 - 0.5 * std::cos(2 * M_PI * c / N));
    std::vector<int32_t> map((size_t)TX * RX * 2);
    std::vector<int> slots(E * C);
    std::iota(slots.begin(), slots.end(), 0);
    std::shuffle(slots.begin(), slots.end(), rng);
    for (int i = 0; i < TX * RX; ++i) { map[2 * i] = slots[i] / C; map[2 * i + 1] = slots[i] % C; }

    vx_tensor tx_in = tensor(ctx, {2, (vx_size)R, (vx_size)RX, (vx_size)N});
    vx_tensor t_win = tensor(ctx, {(vx_size)N}, VX_TYPE_FLOAT32);
    vx_tensor t_map = tensor(ctx, {2, (vx_size)RX, (vx_size)TX}, VX_TYPE_INT32);
    vx_tensor t_chain = tensor(ctx, {2 * (vx_size)E, (vx_size)C, (vx_size)NV, (vx_size)R});
    vx_tensor t_fused = tensor(ctx, {2 * (vx_size)E, (vx_size)C, (vx_size)NV, (vx_size)R});
    vx_scalar s_h = i32(ctx, h), s_tx = i32(ctx, TX), s_rows = i32(ctx, E);
    vx_scalar s_mode = i32(ctx, VX_RLS_BEAMFORM_AZIMUTH_ELEVATION);
    copy(t_win, win.data(), VX_WRITE_ONLY);
    copy(t_map, map.data(), VX_WRITE_ONLY);

    vx_graph g = vxCreateGraph(ctx);
    vx_size dd[4] = {2, (vx_size)RX, (vx_size)N, (vx_size)R}, vd[4] = {2 * (vx_size)C, (vx_size)E, (vx_size)NV, (vx_size)R};
    vx_tensor t_dop = vxCreateVirtualTensor(g, 4, dd, VX_TYPE_INT16, 0);
    vx_tensor t_arr = vxCreateVirtualTensor(g, 4, vd, VX_TYPE_INT16, 0);
    vxExtRlsDopplerFFT(g, tx_in, t_dop, t_win);
    vxExtRlsDDMAMap(g, t_dop, t_arr, s_h, s_tx, s_rows, t_map);
    vxExtRlsBeamformFFT(g, t_arr, t_chain, s_mode);
    vxExtRlsDDMABeamform(g, t_dop, t_fused, s_h, s_tx, s_rows, s_mode, t_map);
    check(vxVerifyGraph(g) == VX_SUCCESS, "vxVerifyGraph (chain + fused, virtual intermediates)");
    copy(tx_in, x.data(), VX_WRITE_ONLY);
    check(vxProcessGraph(g) == VX_SUCCESS, "vxProcessGraph");
    Cube chain(s.array_complex() * 2), fused(chain.size()), ref(chain.size()), dop(x.size());
    copy(t_chain, chain.data(), VX_READ_ONLY);
    copy(t_fused, fused.data(), VX_READ_ONLY);

    std::vector<int16_t> lut;
    build_gather_lut(s, map.data(), lut);
    doppler_fft_cpu(x.data(), dop.data(), N, RX, R, win.data(), 0);
    ddma_beamform_cpu(dop.data(), ref.data(), s, lut.data(), h, VX_RLS_BEAMFORM_AZIMUTH_ELEVATION, 0);
    check(chain == fused, "DDMAMap + BeamformFFT == DDMABeamform (bit-exact)");
    const int diff = max_diff(fused, ref);
    char what[96];
    snprintf(what, sizeof(what), "graph vs compute API: max |diff| %d LSB (%s)", diff, gpu ? "<= 1" : "== 0");
    check(gpu ? diff <= 1 : diff == 0, what);
    check(vxProcessGraph(g) == VX_SUCCESS, "vxProcessGraph again (cached map / tables)");
    vxReleaseGraph(&g);

    // Validator rejections at vxVerifyGraph.
    auto rejects = [&](auto build) {
        vx_graph gb = vxCreateGraph(ctx);
        build(gb);
        const bool r = vxVerifyGraph(gb) != VX_SUCCESS;
        vxReleaseGraph(&gb);
        return r;
    };
    vx_tensor t_bad_n = tensor(ctx, {2, (vx_size)R, (vx_size)RX, 1000});
    vx_tensor t_out = tensor(ctx, {2, (vx_size)RX, 1000, (vx_size)R});
    vx_tensor t_dop2 = tensor(ctx, {2, (vx_size)RX, (vx_size)N, (vx_size)R});
    vx_tensor t_bad_map = tensor(ctx, {2, (vx_size)TX, (vx_size)RX}, VX_TYPE_INT32);
    vx_scalar s_bad_mode = i32(ctx, 7), s_bad_rows = i32(ctx, 3);
    check(rejects([&](vx_graph gb) { vxExtRlsDopplerFFT(gb, t_bad_n, t_out, nullptr); }),
          "rejects non-power-of-two Doppler length");
    check(rejects([&](vx_graph gb) {
              vxExtRlsDDMABeamform(gb, t_dop2, t_fused, s_h, s_tx, s_rows, s_bad_mode, nullptr);
          }),
          "rejects unknown beamforming mode");
    check(rejects([&](vx_graph gb) {
              vxExtRlsDDMABeamform(gb, t_dop2, t_fused, s_h, s_tx, s_bad_rows, s_mode, nullptr);
          }),
          "rejects array rows that do not divide TX*RX into a power of two");
    check(rejects([&](vx_graph gb) {
              vxExtRlsDDMABeamform(gb, t_dop2, t_fused, s_h, s_tx, s_rows, s_mode, t_bad_map);
          }),
          "rejects map tensor with wrong dims");

    for (vx_tensor* t : {&tx_in, &t_win, &t_map, &t_chain, &t_fused, &t_bad_n, &t_out, &t_dop2, &t_bad_map})
        vxReleaseTensor(t);
    for (vx_scalar* sc : {&s_h, &s_tx, &s_rows, &s_mode, &s_bad_mode, &s_bad_rows}) vxReleaseScalar(sc);
    check(vxUnloadKernels(ctx, "vx_rls") == VX_SUCCESS, "vxUnloadKernels after graph use");
    check(vxReleaseContext(&ctx) == VX_SUCCESS, "vxReleaseContext");

    // Load -> unload -> reload in a fresh context: unpublish removes every kernel.
    vx_context c2 = vxCreateContext();
    bool cycle = vxLoadKernels(c2, "vx_rls") == VX_SUCCESS && vxUnloadKernels(c2, "vx_rls") == VX_SUCCESS;
    for (vx_enum id : {VX_KERNEL_RLS_DOPPLER_FFT, VX_KERNEL_RLS_DDMA_MAP, VX_KERNEL_RLS_BEAMFORM_FFT,
                       VX_KERNEL_RLS_DDMA_BEAMFORM}) {
        vx_kernel kk = vxGetKernelByEnum(c2, id);
        if (vxGetStatus((vx_reference)kk) == VX_SUCCESS) { cycle = false; vxReleaseKernel(&kk); }
    }
    cycle = cycle && vxLoadKernels(c2, "vx_rls") == VX_SUCCESS;
    check(cycle, "load / unload (all kernels removed) / reload");
    check(vxReleaseContext(&c2) == VX_SUCCESS, "vxReleaseContext (fresh context)");
    printf("%s\n", ok ? "OPENVX TEST OK" : "OPENVX TEST FAILED");
    return ok ? 0 : 1;
}
