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

// Internal helpers shared by the vx_rls kernels. Not installed.
#ifndef INTERNAL_RLS_H
#define INTERNAL_RLS_H

#include <VX/vx.h>
#include <vx_ext_amd.h>

#include <cstdint>
#include <vector>

#include "rls_compute.h"
#include "vx_ext_rls.h"

namespace rls {

constexpr int kMaxDims = 6;

struct TensorInfo {
    vx_size nd = 0;
    vx_size dims[kMaxDims] = {0};
    vx_enum dtype = 0;
};

// Query rank, dims and data type; false if ref is not a valid tensor.
bool query_tensor(vx_reference ref, TensorInfo& info);
// True if ref is a tensor of the given type with exactly the given dims.
bool tensor_is(vx_reference ref, vx_enum dtype, vx_size nd, const vx_size* dims);
// Read a VX_TYPE_INT32 scalar; false if ref is not one.
bool read_i32(vx_reference ref, vx_int32& value);
vx_status set_tensor_meta(vx_meta_format meta, vx_enum dtype, vx_size nd, const vx_size* dims);

// Sample data types: VX_TYPE_INT16, VX_TYPE_FLOAT16, VX_TYPE_INT32 or VX_TYPE_FLOAT32 (complex I/Q
// interleaved).
bool is_sample_type(vx_enum dtype);
// Output data type of a node: the declared type of the output tensor when it is a sample type,
// otherwise VX_TYPE_INT16.
vx_enum output_sample_type(vx_reference output);
// Input / output sample types of a node, from its input and output tensors.
IoTypes io_types(vx_reference input, vx_reference output);

// Validator helper for DDMAMap / DDMABeamform: derives the array shape from the Doppler cube
// {2, RX, N, R} and the num_tx / array_rows scalars, and checks the optional map tensor.
vx_status ddma_shape(vx_node node, vx_reference input, vx_reference num_tx, vx_reference array_rows,
                     vx_reference map, Shape& shape);

// Execution target of a node, fixed when the graph is verified.
struct NodeExec {
    bool gpu = false;
    void* stream = nullptr;  // hipStream_t of the graph (GPU)
    int cpu_threads = 0;     // <= 0: hardware concurrency (CPU)
};
vx_status query_node_exec(vx_node node, NodeExec& exec);
// Host or device data pointer of a tensor for the node's target (nullptr for a null reference).
void* tensor_data(vx_reference ref, const NodeExec& exec);

// DDMA gather table built from the optional map tensor (or the default layout) and cached
// (host + device copy); rebuilt only when the map contents change.
class GatherTable {
public:
    ~GatherTable();
    // Returns VX_SUCCESS and sets `table` to a host (CPU) or device (GPU) pointer.
    vx_status update(vx_reference map, const Shape& shape, const NodeExec& exec, const int16_t*& table);

private:
    std::vector<int32_t> map_;
    std::vector<int16_t> lut_;
    bool built_ = false;
    bool from_map_ = false;
    int16_t* device_ = nullptr;
};

// Kernel registration with the AMD target attributes. `types` and `dirs` give each parameter;
// `optional_mask` has bit i set for optional parameter i.
vx_status register_kernel(vx_context context, const char* name, vx_enum id, vx_kernel_f process, vx_uint32 nparams,
                          const vx_enum* types, const vx_enum* dirs, vx_uint32 optional_mask,
                          vx_kernel_validate_f validate, vx_kernel_initialize_f init,
                          vx_kernel_deinitialize_f deinit);

vx_status DopplerFFT_Register(vx_context context);
vx_status DDMAMap_Register(vx_context context);
vx_status BeamformFFT_Register(vx_context context);
vx_status DDMABeamform_Register(vx_context context);

}  // namespace rls

#endif  // INTERNAL_RLS_H
