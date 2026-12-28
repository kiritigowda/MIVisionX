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

#include "internal_rls.h"

#if ENABLE_HIP
#include <hip/hip_runtime.h>
#endif

namespace rls {

bool query_tensor(vx_reference ref, TensorInfo& info) {
    vx_tensor t = (vx_tensor)ref;
    if (!ref || vxQueryTensor(t, VX_TENSOR_NUMBER_OF_DIMS, &info.nd, sizeof(info.nd)) != VX_SUCCESS) return false;
    if (info.nd < 1 || info.nd > kMaxDims) return false;
    return vxQueryTensor(t, VX_TENSOR_DIMS, info.dims, sizeof(vx_size) * info.nd) == VX_SUCCESS &&
           vxQueryTensor(t, VX_TENSOR_DATA_TYPE, &info.dtype, sizeof(info.dtype)) == VX_SUCCESS;
}

bool tensor_is(vx_reference ref, vx_enum dtype, vx_size nd, const vx_size* dims) {
    TensorInfo info;
    if (!query_tensor(ref, info) || info.dtype != dtype || info.nd != nd) return false;
    for (vx_size i = 0; i < nd; ++i)
        if (info.dims[i] != dims[i]) return false;
    return true;
}

bool read_i32(vx_reference ref, vx_int32& value) {
    vx_enum type = 0;
    return ref && vxQueryScalar((vx_scalar)ref, VX_SCALAR_TYPE, &type, sizeof(type)) == VX_SUCCESS &&
           type == VX_TYPE_INT32 &&
           vxCopyScalar((vx_scalar)ref, &value, VX_READ_ONLY, VX_MEMORY_TYPE_HOST) == VX_SUCCESS;
}

vx_status set_tensor_meta(vx_meta_format meta, vx_enum dtype, vx_size nd, const vx_size* dims) {
    vx_int8 fixed_point = 0;
    vx_status s = vxSetMetaFormatAttribute(meta, VX_TENSOR_NUMBER_OF_DIMS, &nd, sizeof(nd));
    if (s == VX_SUCCESS) s = vxSetMetaFormatAttribute(meta, VX_TENSOR_DIMS, dims, sizeof(vx_size) * nd);
    if (s == VX_SUCCESS) s = vxSetMetaFormatAttribute(meta, VX_TENSOR_DATA_TYPE, &dtype, sizeof(dtype));
    if (s == VX_SUCCESS)
        s = vxSetMetaFormatAttribute(meta, VX_TENSOR_FIXED_POINT_POSITION, &fixed_point, sizeof(fixed_point));
    return s;
}

bool is_sample_type(vx_enum dtype) {
    return dtype == VX_TYPE_INT16 || dtype == VX_TYPE_FLOAT16 || dtype == VX_TYPE_INT32 || dtype == VX_TYPE_FLOAT32;
}

vx_enum output_sample_type(vx_reference output) {
    TensorInfo out;
    return query_tensor(output, out) && is_sample_type(out.dtype) ? out.dtype : (vx_enum)VX_TYPE_INT16;
}

namespace {
DataType data_type(vx_enum dtype) {
    switch (dtype) {
        case VX_TYPE_FLOAT16: return DATA_FLOAT16;
        case VX_TYPE_INT32: return DATA_INT32;
        case VX_TYPE_FLOAT32: return DATA_FLOAT32;
        default: return DATA_INT16;
    }
}
}  // namespace

IoTypes io_types(vx_reference input, vx_reference output) {
    TensorInfo in;
    IoTypes io;
    io.in = query_tensor(input, in) ? data_type(in.dtype) : DATA_INT16;
    io.out = data_type(output_sample_type(output));
    return io;
}

vx_status ddma_shape(vx_node node, vx_reference input, vx_reference num_tx, vx_reference array_rows,
                     vx_reference map, Shape& shape) {
    TensorInfo in;
    vx_int32 tx = 0, rows = 0;
    if (!query_tensor(input, in) || !is_sample_type(in.dtype) || in.nd != 4 || in.dims[0] != 2)
        return VX_ERROR_INVALID_FORMAT;
    if (!read_i32(num_tx, tx) || !read_i32(array_rows, rows)) return VX_ERROR_INVALID_TYPE;
    shape.rx = (int)in.dims[1];
    shape.chirps = (int)in.dims[2];
    shape.ranges = (int)in.dims[3];
    shape.tx = tx;
    shape.rows = rows;
    shape.cols = rows > 0 && ((long)tx * shape.rx) % rows == 0 ? (int)((long)tx * shape.rx / rows) : 0;
    if (const char* err = check_array_shape(shape)) {
        vxAddLogEntry((vx_reference)node, VX_ERROR_INVALID_DIMENSION, "vx_rls: %s\n", err);
        return VX_ERROR_INVALID_DIMENSION;
    }
    const vx_size map_dims[3] = {2, (vx_size)shape.rx, (vx_size)shape.tx};
    if (map && !tensor_is(map, VX_TYPE_INT32, 3, map_dims)) return VX_ERROR_INVALID_DIMENSION;
    return VX_SUCCESS;
}

namespace {

// All vx_rls nodes of a context run on the context's device (as in vx_rpp): GPU when the
// context affinity is GPU on a HIP build, otherwise CPU.
bool context_uses_gpu(vx_context context) {
#if ENABLE_HIP
    AgoTargetAffinityInfo affinity = {};
    return vxQueryContext(context, VX_CONTEXT_ATTRIBUTE_AMD_AFFINITY, &affinity, sizeof(affinity)) == VX_SUCCESS &&
           affinity.device_type == AGO_TARGET_AFFINITY_GPU;
#else
    (void)context;
    return false;
#endif
}

vx_status VX_CALLBACK query_target_support(vx_graph graph, vx_node, vx_bool, vx_uint32& supported) {
    supported = context_uses_gpu(vxGetContext((vx_reference)graph)) ? AGO_TARGET_AFFINITY_GPU : AGO_TARGET_AFFINITY_CPU;
    return VX_SUCCESS;
}

}  // namespace

vx_status query_node_exec(vx_node node, NodeExec& exec) {
    AgoTargetAffinityInfo affinity = {};
    vx_status s = vxQueryNode(node, VX_NODE_ATTRIBUTE_AMD_AFFINITY, &affinity, sizeof(affinity));
    if (s != VX_SUCCESS) return s;
    exec = NodeExec();
#if ENABLE_HIP
    exec.gpu = affinity.device_type == AGO_TARGET_AFFINITY_GPU;
    if (exec.gpu) {
        hipStream_t stream = nullptr;
        s = vxQueryNode(node, VX_NODE_ATTRIBUTE_AMD_HIP_STREAM, &stream, sizeof(stream));
        exec.stream = stream;
        return s;
    }
#else
    if (affinity.device_type == AGO_TARGET_AFFINITY_GPU) return VX_ERROR_NOT_SUPPORTED;
#endif
    vx_uint32 threads = 0;
    if (vxQueryNode(node, VX_NODE_ATTRIBUTE_AMD_CPU_NUM_THREADS, &threads, sizeof(threads)) == VX_SUCCESS)
        exec.cpu_threads = (int)threads;
    return VX_SUCCESS;
}

void* tensor_data(vx_reference ref, const NodeExec& exec) {
    if (!ref) return nullptr;
    void* ptr = nullptr;
#if ENABLE_HIP
    if (exec.gpu) {
        vxQueryTensor((vx_tensor)ref, VX_TENSOR_BUFFER_HIP, &ptr, sizeof(ptr));
        return ptr;
    }
#endif
    (void)exec;
    vxQueryTensor((vx_tensor)ref, VX_TENSOR_BUFFER_HOST, &ptr, sizeof(ptr));
    return ptr;
}

GatherTable::~GatherTable() {
#if ENABLE_HIP
    if (device_) (void)hipFree(device_);
#endif
}

vx_status GatherTable::update(vx_reference map, const Shape& shape, const NodeExec& exec, const int16_t*& table) {
    bool changed = !built_ || from_map_ != (map != nullptr);
    if (map) {
        // The map is small (TX*RX pairs); read it every frame and rebuild only if it changed.
        std::vector<int32_t> current((size_t)shape.tx * shape.rx * 2);
        const vx_size start[3] = {0, 0, 0}, end[3] = {2, (vx_size)shape.rx, (vx_size)shape.tx};
        const vx_size stride[3] = {sizeof(int32_t), 2 * sizeof(int32_t), 2 * sizeof(int32_t) * shape.rx};
        vx_status s = vxCopyTensorPatch((vx_tensor)map, 3, start, end, stride, current.data(), VX_READ_ONLY,
                                        VX_MEMORY_TYPE_HOST);
        if (s != VX_SUCCESS) return s;
        changed |= current != map_;
        map_.swap(current);
    }
    if (changed) {
        if (const char* err = build_gather_lut(shape, map ? map_.data() : nullptr, lut_)) {
            vxAddLogEntry(map, VX_ERROR_INVALID_VALUE, "vx_rls: invalid DDMA map: %s\n", err);
            built_ = false;
            return VX_ERROR_INVALID_VALUE;
        }
        built_ = true;
        from_map_ = map != nullptr;
#if ENABLE_HIP
        if (exec.gpu) {
            if (!device_ && hipMalloc((void**)&device_, kMaxChannels * sizeof(int16_t)) != hipSuccess)
                return VX_ERROR_NO_MEMORY;
            if (hipMemcpyAsync(device_, lut_.data(), lut_.size() * sizeof(int16_t), hipMemcpyHostToDevice,
                               (hipStream_t)exec.stream) != hipSuccess ||
                hipStreamSynchronize((hipStream_t)exec.stream) != hipSuccess)
                return VX_FAILURE;
        }
#endif
    }
    table = exec.gpu ? device_ : lut_.data();
    return VX_SUCCESS;
}

vx_status register_kernel(vx_context context, const char* name, vx_enum id, vx_kernel_f process, vx_uint32 nparams,
                          const vx_enum* types, const vx_enum* dirs, vx_uint32 optional_mask,
                          vx_kernel_validate_f validate, vx_kernel_initialize_f init,
                          vx_kernel_deinitialize_f deinit) {
    vx_kernel k = vxAddUserKernel(context, name, id, process, nparams, validate, init, deinit);
    vx_status s = vxGetStatus((vx_reference)k);
    if (s != VX_SUCCESS) return s;
    amd_kernel_query_target_support_f query = query_target_support;
    s = vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_QUERY_TARGET_SUPPORT, &query, sizeof(query));
#if ENABLE_HIP
    if (s == VX_SUCCESS && context_uses_gpu(context)) {
        // Process callbacks receive device buffers (VX_TENSOR_BUFFER_HIP); no host staging.
        vx_bool enable = vx_true_e;
        s = vxSetKernelAttribute(k, VX_KERNEL_ATTRIBUTE_AMD_GPU_BUFFER_ACCESS_ENABLE, &enable, sizeof(enable));
    }
#endif
    for (vx_uint32 i = 0; i < nparams && s == VX_SUCCESS; ++i)
        s = vxAddParameterToKernel(k, i, dirs[i], types[i],
                                   (optional_mask >> i) & 1 ? VX_PARAMETER_STATE_OPTIONAL
                                                            : VX_PARAMETER_STATE_REQUIRED);
    if (s == VX_SUCCESS) s = vxFinalizeKernel(k);
    if (s != VX_SUCCESS) {
        vxRemoveKernel(k);
        return s;
    }
    // The context keeps the finalized kernel; drop the reference returned by vxAddUserKernel.
    return vxReleaseKernel(&k);
}

}  // namespace rls
