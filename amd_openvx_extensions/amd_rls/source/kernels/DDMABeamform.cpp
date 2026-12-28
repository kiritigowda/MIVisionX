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

// org.rls.DDMABeamform: Doppler cube {2, RX, N, R} -> beam cube {2E, C, NV, R} (DDMAMap + BeamformFFT
// fused, no intermediate virtual array cube).
// Parameters: 0 input, 1 output, 2 hypothesis, 3 num_tx, 4 array_rows, 5 mode, 6 map (optional).
#include "internal_rls.h"

namespace rls {
namespace {

struct DDMABeamformLocalData {
    NodeExec exec;
    Shape shape;
    GatherTable table;
    IoTypes io;
};

bool read_mode(vx_reference ref, vx_int32& mode) {
    return read_i32(ref, mode) && (mode == VX_RLS_BEAMFORM_AZIMUTH || mode == VX_RLS_BEAMFORM_AZIMUTH_ELEVATION);
}

vx_status VX_CALLBACK validateDDMABeamform(vx_node node, const vx_reference p[], vx_uint32 num,
                                           vx_meta_format meta[]) {
    vx_int32 h = 0, mode = 0;
    if (num != 7 || !read_i32(p[2], h)) return VX_ERROR_INVALID_PARAMETERS;
    if (!read_mode(p[5], mode)) return VX_ERROR_INVALID_VALUE;
    Shape s;
    vx_status st = ddma_shape(node, p[0], p[3], p[4], p[6], s);
    if (st != VX_SUCCESS) return st;
    const vx_size out[4] = {2 * (vx_size)s.rows, (vx_size)s.cols, (vx_size)s.vel(), (vx_size)s.ranges};
    return set_tensor_meta(meta[1], output_sample_type(p[1]), 4, out);
}

vx_status VX_CALLBACK initializeDDMABeamform(vx_node node, const vx_reference p[], vx_uint32) {
    auto* data = new DDMABeamformLocalData{};
    vx_status s = ddma_shape(node, p[0], p[3], p[4], p[6], data->shape);
    data->io = io_types(p[0], p[1]);
    if (s == VX_SUCCESS) s = query_node_exec(node, data->exec);
    if (s == VX_SUCCESS) s = vxSetNodeAttribute(node, VX_NODE_LOCAL_DATA_PTR, &data, sizeof(data));
    if (s != VX_SUCCESS) delete data;
    return s;
}

vx_status VX_CALLBACK processDDMABeamform(vx_node node, const vx_reference p[], vx_uint32) {
    DDMABeamformLocalData* data = nullptr;
    vx_status s = vxQueryNode(node, VX_NODE_LOCAL_DATA_PTR, &data, sizeof(data));
    if (s != VX_SUCCESS || !data) return VX_FAILURE;
    vx_int32 h = 0, mode = 0;
    if (!read_i32(p[2], h)) return VX_ERROR_INVALID_PARAMETERS;
    if (!read_mode(p[5], mode)) return VX_ERROR_INVALID_VALUE;
    const int16_t* lut = nullptr;
    s = data->table.update(p[6], data->shape, data->exec, lut);
    if (s != VX_SUCCESS) return s;
    const void* in = tensor_data(p[0], data->exec);
    void* out = tensor_data(p[1], data->exec);
    if (!in || !out) return VX_ERROR_INVALID_REFERENCE;
    if (data->exec.gpu)
        return hip_ddma_beamform(in, out, data->shape, lut, h, mode, 0, data->exec.stream, data->io) ? VX_FAILURE
                                                                                                       : VX_SUCCESS;
    ddma_beamform_cpu(in, out, data->shape, lut, h, mode, data->exec.cpu_threads, data->io);
    return VX_SUCCESS;
}

vx_status VX_CALLBACK uninitializeDDMABeamform(vx_node node, const vx_reference*, vx_uint32) {
    DDMABeamformLocalData* data = nullptr;
    vxQueryNode(node, VX_NODE_LOCAL_DATA_PTR, &data, sizeof(data));
    delete data;
    return VX_SUCCESS;
}

}  // namespace

vx_status DDMABeamform_Register(vx_context context) {
    const vx_enum types[] = {VX_TYPE_TENSOR, VX_TYPE_TENSOR, VX_TYPE_SCALAR, VX_TYPE_SCALAR,
                             VX_TYPE_SCALAR, VX_TYPE_SCALAR, VX_TYPE_TENSOR};
    const vx_enum dirs[] = {VX_INPUT, VX_OUTPUT, VX_INPUT, VX_INPUT, VX_INPUT, VX_INPUT, VX_INPUT};
    return register_kernel(context, VX_KERNEL_RLS_DDMA_BEAMFORM_NAME, VX_KERNEL_RLS_DDMA_BEAMFORM, processDDMABeamform,
                           7, types, dirs, 1u << 6, validateDDMABeamform, initializeDDMABeamform,
                           uninitializeDDMABeamform);
}

}  // namespace rls
