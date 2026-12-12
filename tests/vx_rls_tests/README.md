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
runvx -dump-profile file tests/vx_rls_tests/gdf/test_vx_rls_fp16.gdf
runvx -dump-profile file tests/vx_rls_tests/gdf/test_vx_rls_fp32.gdf
```

| GDF | Graph |
|-----|-------|
| `test_vx_rls.gdf` | 16 TX x 16 RX DDMA-MIMO radar, 4 x 64 array: `DopplerFFT` -> `DDMAMap` -> `BeamformFFT` and `DopplerFFT` -> `DDMABeamform` (azimuth + elevation, window tensor) |
| `test_vx_rls_azimuth.gdf` | 4 TX x 8 RX, 2 x 16 array, azimuth-only fused beamforming, negative hypothesis, no window |
| `test_vx_rls_fp16.gdf` | The `test_vx_rls.gdf` graph with `FLOAT16` cubes: fp16 input, fp16 virtual intermediates and fp16 beams; the fused node writes `INT16` beams from the fp16 Doppler cube |
| `test_vx_rls_fp32.gdf` | The same graph with `FLOAT32` input and Doppler cube, an `INT32` virtual array and `FLOAT32` beams; the fused node writes `INT32` beams |

Numerical checks (against a double-precision DFT model and reference golden data) are in the
extension's C++ tests, built with `-DRLS_BUILD_TESTS=ON`; see `amd_openvx_extensions/amd_rls/README.md`.
