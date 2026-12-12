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

#ifndef VX_EXT_RLS_H
#define VX_EXT_RLS_H

/*!
 * \file
 * \brief AMD OpenVX Radar & Lidar Sensing (vx_rls) extension.
 * \defgroup group_vx_rls Extension: AMD Radar & Lidar Sensing
 * \brief Radar signal-processing kernels for OpenVX graphs: Doppler FFT, DDMA (Doppler-division
 * multiple access) demultiplexing into the virtual MIMO array, and azimuth / elevation beamforming
 * FFTs, with CPU and HIP implementations.
 *
 * Load with <tt>vxLoadKernels(context, "vx_rls")</tt> (GDF: <tt>import vx_rls</tt>).
 *
 * Data: cubes are \ref VX_TYPE_INT16, \ref VX_TYPE_FLOAT16 (IEEE binary16), \ref VX_TYPE_INT32 or
 * \ref VX_TYPE_FLOAT32 tensors of complex
 * samples with I/Q interleaved, so dims[0] == 2 (2*C for the virtual array, 2*E for the beam cube).
 * Each node takes its input type from the input tensor and its output type from the output
 * tensor, in any combination. OpenVX tensor dims are innermost-first:
 * a cube described as [range][bin][rx] has dims {2, RX, N, R}.
 *  - Raw cube      [chirp N][rx RX][range R]           dims {2, R, RX, N}
 *  - Doppler cube  [range R][bin N][rx RX]             dims {2, RX, N, R}
 *  - Virtual array [range R][vel NV][row E][col C]     dims {2*C, E, NV, R}
 *  - Beam cube     [range R][vel NV][az C][elev E]     dims {2*E, C, NV, R}
 *
 * Arithmetic is float32. INT16 outputs are rounded to nearest-even and saturated to int16;
 * FLOAT16 outputs are saturated to +-65504 and rounded to nearest-even (no rounding to integers);
 * INT32 outputs are rounded to nearest-even and saturated to int32; FLOAT32 outputs are the float32
 * result unchanged.
 * Sizes: N, TX, E, C powers of two; N <= 4096; E <= 16; E*C <= 1024; TX*RX == E*C; NV = N/TX.
 *
 * Device: when the context affinity is GPU (\ref VX_CONTEXT_ATTRIBUTE_AMD_AFFINITY, RunVX
 * <tt>-affinity:GPU</tt>) on a HIP build, the kernels run on the GPU and operate directly on device
 * buffers, so cubes stay in device memory between nodes; otherwise they run on the CPU.
 */

#include <VX/vx.h>

#ifndef SHARED_PUBLIC
#if _WIN32
#define SHARED_PUBLIC __declspec(dllexport)
#else
/*! \def SHARED_PUBLIC
 *  \brief A macro to specify public visibility for shared library symbols.
 */
#define SHARED_PUBLIC __attribute__((visibility("default")))
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief The vx_rls library ID within the AMD vendor ID space (RPP uses 5). */
#define VX_LIBRARY_RLS 6

/*! \brief vx_rls kernel enumerations. \ingroup group_vx_rls */
enum vx_kernel_ext_amd_rls_e {
    VX_KERNEL_RLS_DOPPLER_FFT = VX_KERNEL_BASE(VX_ID_AMD, VX_LIBRARY_RLS) + 0x001,
    VX_KERNEL_RLS_DDMA_MAP = VX_KERNEL_BASE(VX_ID_AMD, VX_LIBRARY_RLS) + 0x002,
    VX_KERNEL_RLS_BEAMFORM_FFT = VX_KERNEL_BASE(VX_ID_AMD, VX_LIBRARY_RLS) + 0x003,
    VX_KERNEL_RLS_DDMA_BEAMFORM = VX_KERNEL_BASE(VX_ID_AMD, VX_LIBRARY_RLS) + 0x004,
};

/*! \brief vx_rls kernel names. \ingroup group_vx_rls */
#define VX_KERNEL_RLS_DOPPLER_FFT_NAME "org.rls.DopplerFFT"
#define VX_KERNEL_RLS_DDMA_MAP_NAME "org.rls.DDMAMap"
#define VX_KERNEL_RLS_BEAMFORM_FFT_NAME "org.rls.BeamformFFT"
#define VX_KERNEL_RLS_DDMA_BEAMFORM_NAME "org.rls.DDMABeamform"

/*! \brief Beamforming modes (value of the \c mode scalar). \ingroup group_vx_rls */
enum vx_rls_beamform_mode_e {
    /*! \brief Azimuth FFT-C on every array row; output keeps the E rows untransformed, scaled by 1/C. */
    VX_RLS_BEAMFORM_AZIMUTH = 0,
    /*! \brief Azimuth FFT-C, then elevation FFT-E across rows (from float32 data), scaled by 1/(C*E). */
    VX_RLS_BEAMFORM_AZIMUTH_ELEVATION = 1,
};

/*! \brief [Graph] Doppler FFT: FFT-N over chirps for every (range, RX), scaled by 1/N.
 * \param [in] graph The graph.
 * \param [in] input Raw cube (INT16, FLOAT16, INT32 or FLOAT32), dims {2, R, RX, N}.
 * \param [out] output Doppler cube (INT16, FLOAT16, INT32 or FLOAT32), dims {2, RX, N, R}.
 * \param [in] window Optional slow-time window, \ref VX_TYPE_FLOAT32, dims {N}; NULL for rectangular.
 * \return A node; check with \ref vxGetStatus. \ingroup group_vx_rls */
SHARED_PUBLIC vx_node VX_API_CALL vxExtRlsDopplerFFT(vx_graph graph, vx_tensor input, vx_tensor output,
                                                    vx_tensor window);

/*! \brief [Graph] DDMA map: demultiplexes the Doppler cube into the virtual array of every
 * (range, velocity) cell. TX \c tx is read at Doppler bin (v + NV*h + NV*tx) mod N. A lossless
 * gather when the input and output types match; otherwise each value is converted.
 * \param [in] input Doppler cube, dims {2, RX, N, R}.
 * \param [out] output Virtual array cube, dims {2*C, E, NV, R}.
 * \param [in] hypothesis \ref VX_TYPE_INT32 scalar: velocity-ambiguity hypothesis h (supplied, not estimated).
 * \param [in] num_tx \ref VX_TYPE_INT32 scalar: number of TX (NV = N / TX).
 * \param [in] array_rows \ref VX_TYPE_INT32 scalar: virtual array rows E (C = TX*RX/E).
 * \param [in] map Optional \ref VX_TYPE_INT32 tensor dims {2, RX, TX}: (row, col) of every TX/RX pair.
 *   NULL selects TX tiles of RX columns laid out row-major: row = tx/(C/RX), col = RX*(tx%(C/RX)) + rx.
 * \ingroup group_vx_rls */
SHARED_PUBLIC vx_node VX_API_CALL vxExtRlsDDMAMap(vx_graph graph, vx_tensor input, vx_tensor output,
                                                 vx_scalar hypothesis, vx_scalar num_tx, vx_scalar array_rows,
                                                 vx_tensor map);

/*! \brief [Graph] Beamforming FFT on a virtual array cube.
 * \param [in] input Virtual array cube, dims {2*C, E, NV, R}.
 * \param [out] output Beam cube, dims {2*E, C, NV, R}.
 * \param [in] mode \ref VX_TYPE_INT32 scalar, \ref vx_rls_beamform_mode_e.
 * \ingroup group_vx_rls */
SHARED_PUBLIC vx_node VX_API_CALL vxExtRlsBeamformFFT(vx_graph graph, vx_tensor input, vx_tensor output,
                                                     vx_scalar mode);

/*! \brief [Graph] Fused DDMA map + beamforming FFT: Doppler cube to beam cube without the
 * intermediate virtual array cube. Identical results to DDMAMap followed by BeamformFFT.
 * \ingroup group_vx_rls */
SHARED_PUBLIC vx_node VX_API_CALL vxExtRlsDDMABeamform(vx_graph graph, vx_tensor input, vx_tensor output,
                                                      vx_scalar hypothesis, vx_scalar num_tx,
                                                      vx_scalar array_rows, vx_scalar mode, vx_tensor map);

#ifdef __cplusplus
}
#endif
#endif  // VX_EXT_RLS_H
