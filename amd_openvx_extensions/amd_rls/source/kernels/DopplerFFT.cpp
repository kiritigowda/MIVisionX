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

// org.rls.DopplerFFT: raw cube {2, R, RX, N} -> Doppler cube {2, RX, N, R}, optional window {N}.
#include "internal_rls.h"

#if ENABLE_HIP
#include <hip/hip_runtime.h>
#endif

namespace rls {
namespace {

struct DopplerLocalData {
    NodeExec exec;
    int chirps, rx, ranges;
    IoTypes io;
    void* work = nullptr;  // GPU: two-pass workspace of hip_doppler_workspace_bytes()

    ~DopplerLocalData() {
#if ENABLE_HIP
        if (work) (void)hipFree(work);
#endif
    }
};

vx_status VX_CALLBACK validateDopplerFFT(vx_node node, const vx_reference p[], vx_uint32 num, vx_meta_format meta[]) {
    TensorInfo in;
    if (num != 3 || !query_tensor(p[0], in) || !is_sample_type(in.dtype) || in.nd != 4 || in.dims[0] != 2)
        return VX_ERROR_INVALID_FORMAT;
    const vx_size R = in.dims[1], RX = in.dims[2], N = in.dims[3];
    if (const char* err = check_doppler_shape((int)N, (int)RX, (int)R)) {
        vxAddLogEntry((vx_reference)node, VX_ERROR_INVALID_DIMENSION, "vx_rls DopplerFFT: %s\n", err);
        return VX_ERROR_INVALID_DIMENSION;
    }
    if (p[2] && !tensor_is(p[2], VX_TYPE_FLOAT32, 1, &N)) return VX_ERROR_INVALID_DIMENSION;
    const vx_size out[4] = {2, RX, N, R};
    return set_tensor_meta(meta[1], output_sample_type(p[1]), 4, out);
}

vx_status VX_CALLBACK initializeDopplerFFT(vx_node node, const vx_reference p[], vx_uint32) {
    TensorInfo in;
    if (!query_tensor(p[0], in)) return VX_ERROR_INVALID_PARAMETERS;
    auto* data = new DopplerLocalData{};
    data->ranges = (int)in.dims[1];
    data->rx = (int)in.dims[2];
    data->chirps = (int)in.dims[3];
    data->io = io_types(p[0], p[1]);
    vx_status s = query_node_exec(node, data->exec);
#if ENABLE_HIP
    // GPU: a workspace selects the two-pass Doppler FFT (contiguous cube reads and D writes), used
    // where it is the faster form. Without it (or on allocation failure) the single pass gives the
    // same results.
    if (s == VX_SUCCESS && data->exec.gpu &&
        hip_doppler_two_pass_preferred(data->chirps, data->rx, data->ranges, data->io) &&
        hipMalloc(&data->work, hip_doppler_workspace_bytes(data->chirps, data->rx, data->ranges, data->io)) !=
            hipSuccess)
        data->work = nullptr;
#endif
    if (s == VX_SUCCESS) s = vxSetNodeAttribute(node, VX_NODE_LOCAL_DATA_PTR, &data, sizeof(data));
    if (s != VX_SUCCESS) delete data;
    return s;
}

vx_status VX_CALLBACK processDopplerFFT(vx_node node, const vx_reference p[], vx_uint32) {
    DopplerLocalData* data = nullptr;
    vx_status s = vxQueryNode(node, VX_NODE_LOCAL_DATA_PTR, &data, sizeof(data));
    if (s != VX_SUCCESS || !data) return VX_FAILURE;
    const void* in = tensor_data(p[0], data->exec);
    void* out = tensor_data(p[1], data->exec);
    auto window = (const float*)tensor_data(p[2], data->exec);
    if (!in || !out || (p[2] && !window)) return VX_ERROR_INVALID_REFERENCE;
    if (data->exec.gpu)
        return hip_doppler_fft(in, out, data->chirps, data->rx, data->ranges, window, 0, data->exec.stream, data->io,
                               data->work)
                   ? VX_FAILURE
                   : VX_SUCCESS;
    doppler_fft_cpu(in, out, data->chirps, data->rx, data->ranges, window, data->exec.cpu_threads, data->io);
    return VX_SUCCESS;
}

vx_status VX_CALLBACK uninitializeDopplerFFT(vx_node node, const vx_reference*, vx_uint32) {
    DopplerLocalData* data = nullptr;
    vxQueryNode(node, VX_NODE_LOCAL_DATA_PTR, &data, sizeof(data));
    delete data;
    return VX_SUCCESS;
}

}  // namespace

vx_status DopplerFFT_Register(vx_context context) {
    const vx_enum types[] = {VX_TYPE_TENSOR, VX_TYPE_TENSOR, VX_TYPE_TENSOR};
    const vx_enum dirs[] = {VX_INPUT, VX_OUTPUT, VX_INPUT};
    return register_kernel(context, VX_KERNEL_RLS_DOPPLER_FFT_NAME, VX_KERNEL_RLS_DOPPLER_FFT, processDopplerFFT, 3,
                           types, dirs, 1u << 2, validateDopplerFFT, initializeDopplerFFT, uninitializeDopplerFFT);
}

}  // namespace rls
