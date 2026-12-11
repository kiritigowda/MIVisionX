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

// vx_rls module entry points: vxLoadKernels(context, "vx_rls") calls vxPublishKernels;
// vxUnloadKernels and context release call vxUnpublishKernels.
#include "internal_rls.h"

namespace {

struct KernelEntry {
    const char* name;
    vx_status (*registrar)(vx_context);
};

const KernelEntry kKernels[] = {
    {VX_KERNEL_RLS_DOPPLER_FFT_NAME, rls::DopplerFFT_Register},
    {VX_KERNEL_RLS_DDMA_MAP_NAME, rls::DDMAMap_Register},
    {VX_KERNEL_RLS_BEAMFORM_FFT_NAME, rls::BeamformFFT_Register},
    {VX_KERNEL_RLS_DDMA_BEAMFORM_NAME, rls::DDMABeamform_Register},
};

// Remove a kernel published by this module (no-op if it is not registered).
vx_status remove_kernel(vx_context context, const char* name) {
    vx_kernel k = vxGetKernelByName(context, name);
    if (vxGetStatus((vx_reference)k) != VX_SUCCESS) return VX_SUCCESS;
    return vxRemoveKernel(k);
}

}  // namespace

extern "C" SHARED_PUBLIC vx_status VX_API_CALL vxPublishKernels(vx_context context) {
    for (size_t i = 0; i < sizeof(kKernels) / sizeof(kKernels[0]); ++i) {
        const vx_status s = kKernels[i].registrar(context);
        if (s != VX_SUCCESS) {
            vxAddLogEntry((vx_reference)context, s, "vx_rls: failed to publish %s\n", kKernels[i].name);
            while (i-- > 0) remove_kernel(context, kKernels[i].name);  // leave the context unchanged
            return s;
        }
    }
    return VX_SUCCESS;
}

extern "C" SHARED_PUBLIC vx_status VX_API_CALL vxUnpublishKernels(vx_context context) {
    vx_status status = VX_SUCCESS;
    for (const KernelEntry& k : kKernels) {
        const vx_status s = remove_kernel(context, k.name);
        if (status == VX_SUCCESS) status = s;
    }
    return status;
}
