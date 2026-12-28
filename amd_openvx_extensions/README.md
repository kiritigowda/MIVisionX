# AMD OpenVX&trade; Extensions

The OpenVX framework provides a mechanism for vendors to add new vision functions. MIVisionX ships the following extension modules on top of the [AMD OpenVX&trade;](../amd_openvx/README.md#amd-openvx) core engine:

* [amd_rpp](amd_rpp/README.md): Exposes [ROCm Performance Primitives (RPP)](https://github.com/ROCm/rpp) image and tensor augmentation functions as OpenVX kernels. Used by [rocAL](https://github.com/ROCm/rocAL) for data augmentation pipelines.
* [amd_rls](amd_rls/README.md): AMD Radar & Lidar Sensing. Radar Doppler FFT, DDMA mapping and beamforming FFT kernels (lidar kernels planned) that run in OpenVX graphs alongside vision nodes.

> [!NOTE]
> The AMD OpenVX&trade; core engine supports the `CPU`, `HIP`, and `OpenCL` backends. `amd_rpp` and `amd_rls` support the `CPU` and `HIP` backends only (RPP has dropped OpenCL support); when the core is built with the `OpenCL` backend, both are built in CPU-only mode.

OpenVX and the OpenVX logo are trademarks of the Khronos Group Inc.
