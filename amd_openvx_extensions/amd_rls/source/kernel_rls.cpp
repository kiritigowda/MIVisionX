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

// vxExtRls* node helpers.
#include "vx_ext_rls.h"

namespace {

// Create a node of `kernel_enum` and set its parameters (null entries are left unset, which is
// how optional parameters are omitted). Returns nullptr on failure; check with vxGetStatus.
vx_node create_node(vx_graph graph, vx_enum kernel_enum, const vx_reference* params, vx_uint32 num) {
    vx_context context = vxGetContext((vx_reference)graph);
    vx_kernel kernel = vxGetKernelByEnum(context, kernel_enum);
    if (vxGetStatus((vx_reference)kernel) != VX_SUCCESS) {
        vxAddLogEntry((vx_reference)graph, VX_ERROR_NOT_SUPPORTED,
                      "vx_rls: kernel 0x%x not found; call vxLoadKernels(context, \"vx_rls\") first\n", kernel_enum);
        return nullptr;
    }
    vx_node node = vxCreateGenericNode(graph, kernel);
    vxReleaseKernel(&kernel);
    if (vxGetStatus((vx_reference)node) != VX_SUCCESS) return nullptr;
    for (vx_uint32 i = 0; i < num; ++i) {
        if (params[i] && vxSetParameterByIndex(node, i, params[i]) != VX_SUCCESS) {
            vxAddLogEntry((vx_reference)graph, VX_ERROR_INVALID_PARAMETERS,
                          "vx_rls: kernel 0x%x: invalid parameter %u\n", kernel_enum, i);
            vxReleaseNode(&node);
            return nullptr;
        }
    }
    return node;
}

}  // namespace

extern "C" {

SHARED_PUBLIC vx_node VX_API_CALL vxExtRlsDopplerFFT(vx_graph graph, vx_tensor input, vx_tensor output,
                                                    vx_tensor window) {
    const vx_reference params[] = {(vx_reference)input, (vx_reference)output, (vx_reference)window};
    return create_node(graph, VX_KERNEL_RLS_DOPPLER_FFT, params, 3);
}

SHARED_PUBLIC vx_node VX_API_CALL vxExtRlsDDMAMap(vx_graph graph, vx_tensor input, vx_tensor output,
                                                 vx_scalar hypothesis, vx_scalar num_tx, vx_scalar array_rows,
                                                 vx_tensor map) {
    const vx_reference params[] = {(vx_reference)input,  (vx_reference)output,     (vx_reference)hypothesis,
                                   (vx_reference)num_tx, (vx_reference)array_rows, (vx_reference)map};
    return create_node(graph, VX_KERNEL_RLS_DDMA_MAP, params, 6);
}

SHARED_PUBLIC vx_node VX_API_CALL vxExtRlsBeamformFFT(vx_graph graph, vx_tensor input, vx_tensor output,
                                                     vx_scalar mode) {
    const vx_reference params[] = {(vx_reference)input, (vx_reference)output, (vx_reference)mode};
    return create_node(graph, VX_KERNEL_RLS_BEAMFORM_FFT, params, 3);
}

SHARED_PUBLIC vx_node VX_API_CALL vxExtRlsDDMABeamform(vx_graph graph, vx_tensor input, vx_tensor output,
                                                      vx_scalar hypothesis, vx_scalar num_tx,
                                                      vx_scalar array_rows, vx_scalar mode, vx_tensor map) {
    const vx_reference params[] = {(vx_reference)input,      (vx_reference)output, (vx_reference)hypothesis,
                                   (vx_reference)num_tx,     (vx_reference)array_rows, (vx_reference)mode,
                                   (vx_reference)map};
    return create_node(graph, VX_KERNEL_RLS_DDMA_BEAMFORM, params, 7);
}

}  // extern "C"
