# VX RLS Tests

Tests for the `vx_rls` OpenVX extension (AMD Radar & Lidar Sensing): radar Doppler FFT, DDMA
mapping, and beamforming FFT kernels.

## Prerequisites

MIVisionX must be installed (or built from source) with the `amd_rls` extension. The `CPU` and `HIP`
backends are supported; with the `OpenCL` backend `vx_rls` runs on the CPU.

## Running the GDF tests

```shell
# From the MIVisionX repo root, with runvx on PATH
export PATH=$PATH:/opt/rocm/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/rocm/lib

runvx -dump-profile file tests/vx_rls_tests/gdf/test_vx_rls.gdf
runvx -affinity:GPU -dump-profile file tests/vx_rls_tests/gdf/test_vx_rls.gdf   # HIP builds
runvx -dump-profile file tests/vx_rls_tests/gdf/test_vx_rls_azimuth.gdf
```

| GDF | Graph |
|-----|-------|
| `test_vx_rls.gdf` | 16 TX x 16 RX DDMA-MIMO radar, 4 x 64 array: `DopplerFFT` -> `DDMAMap` -> `BeamformFFT` and `DopplerFFT` -> `DDMABeamform` (azimuth + elevation, window tensor) |
| `test_vx_rls_azimuth.gdf` | 4 TX x 8 RX, 2 x 16 array, azimuth-only fused beamforming, negative hypothesis, no window |

Numerical checks (against a double-precision DFT model and reference golden data) are in the
extension's C++ tests, built with `-DRLS_BUILD_TESTS=ON`; see `amd_openvx_extensions/amd_rls/README.md`.
