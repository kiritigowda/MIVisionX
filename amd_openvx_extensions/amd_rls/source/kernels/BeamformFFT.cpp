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

// org.rls.BeamformFFT: virtual array cube {2C, E, NV, R} -> beam cube {2E, C, NV, R}.
// Parameters: 0 input, 1 output, 2 mode.
#include "internal_rls.h"

namespace rls {
namespace {

struct BeamformLocalData {
    NodeExec exec;
    Shape shape;  // chirps = NV, tx = 1, rx = E*C so that vel() == NV
    IoTypes io;
};

vx_status beamform_shape(vx_node node, vx_reference input, Shape& s) {
    TensorInfo in;
    if (!query_tensor(input, in) || !is_sample_type(in.dtype) || in.nd != 4 || in.dims[0] % 2)
        return VX_ERROR_INVALID_FORMAT;
    s.cols = (int)(in.dims[0] / 2);
    s.rows = (int)in.dims[1];
    s.chirps = (int)in.dims[2];
    s.ranges = (int)in.dims[3];
    s.tx = 1;
    s.rx = s.rows * s.cols;
    const bool ok = is_pow2(s.rows) && s.rows <= kMaxRows && is_pow2(s.cols) && s.cols >= 2 &&
                    (long)s.rows * s.cols <= kMaxChannels && s.chirps >= 1 && s.ranges >= 1;
    if (!ok) {
        vxAddLogEntry((vx_reference)node, VX_ERROR_INVALID_DIMENSION,
                      "vx_rls BeamformFFT: rows must be a power of two <= 16, columns a power of two >= 2, "
                      "rows * columns <= 1024\n");
        return VX_ERROR_INVALID_DIMENSION;
    }
    return VX_SUCCESS;
}

bool read_mode(vx_reference ref, vx_int32& mode) {
    return read_i32(ref, mode) && (mode == VX_RLS_BEAMFORM_AZIMUTH || mode == VX_RLS_BEAMFORM_AZIMUTH_ELEVATION);
}

vx_status VX_CALLBACK validateBeamformFFT(vx_node node, const vx_reference p[], vx_uint32 num, vx_meta_format meta[]) {
    vx_int32 mode = 0;
    if (num != 3) return VX_ERROR_INVALID_PARAMETERS;
    if (!read_mode(p[2], mode)) return VX_ERROR_INVALID_VALUE;
    Shape s;
    vx_status st = beamform_shape(node, p[0], s);
    if (st != VX_SUCCESS) return st;
    const vx_size out[4] = {2 * (vx_size)s.rows, (vx_size)s.cols, (vx_size)s.vel(), (vx_size)s.ranges};
    return set_tensor_meta(meta[1], output_sample_type(p[1]), 4, out);
}

vx_status VX_CALLBACK initializeBeamformFFT(vx_node node, const vx_reference p[], vx_uint32) {
    auto* data = new BeamformLocalData{};
    vx_status s = beamform_shape(node, p[0], data->shape);
    data->io = io_types(p[0], p[1]);
    if (s == VX_SUCCESS) s = query_node_exec(node, data->exec);
    if (s == VX_SUCCESS) s = vxSetNodeAttribute(node, VX_NODE_LOCAL_DATA_PTR, &data, sizeof(data));
    if (s != VX_SUCCESS) delete data;
    return s;
}

vx_status VX_CALLBACK processBeamformFFT(vx_node node, const vx_reference p[], vx_uint32) {
    BeamformLocalData* data = nullptr;
    vx_status s = vxQueryNode(node, VX_NODE_LOCAL_DATA_PTR, &data, sizeof(data));
    if (s != VX_SUCCESS || !data) return VX_FAILURE;
    vx_int32 mode = 0;
    if (!read_mode(p[2], mode)) return VX_ERROR_INVALID_VALUE;
    const void* in = tensor_data(p[0], data->exec);
    void* out = tensor_data(p[1], data->exec);
    if (!in || !out) return VX_ERROR_INVALID_REFERENCE;
    if (data->exec.gpu)
        return hip_beamform_fft(in, out, data->shape, mode, 0, data->exec.stream, data->io) ? VX_FAILURE : VX_SUCCESS;
    beamform_fft_cpu(in, out, data->shape, mode, data->exec.cpu_threads, data->io);
    return VX_SUCCESS;
}

vx_status VX_CALLBACK uninitializeBeamformFFT(vx_node node, const vx_reference*, vx_uint32) {
    BeamformLocalData* data = nullptr;
    vxQueryNode(node, VX_NODE_LOCAL_DATA_PTR, &data, sizeof(data));
    delete data;
    return VX_SUCCESS;
}

}  // namespace

vx_status BeamformFFT_Register(vx_context context) {
    const vx_enum types[] = {VX_TYPE_TENSOR, VX_TYPE_TENSOR, VX_TYPE_SCALAR};
    const vx_enum dirs[] = {VX_INPUT, VX_OUTPUT, VX_INPUT};
    return register_kernel(context, VX_KERNEL_RLS_BEAMFORM_FFT_NAME, VX_KERNEL_RLS_BEAMFORM_FFT, processBeamformFFT, 3,
                           types, dirs, 0, validateBeamformFFT, initializeBeamformFFT, uninitializeBeamformFFT);
}

}  // namespace rls
