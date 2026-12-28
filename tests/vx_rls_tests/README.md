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
runvx -root:tests/vx_rls_tests file tests/vx_rls_tests/gdf/test_vx_rls_golden.gdf   # compares with golden data
```

| GDF | Graph |
|-----|-------|
| `test_vx_rls.gdf` | 16 TX x 16 RX DDMA-MIMO radar, 4 x 64 array: `DopplerFFT` -> `DDMAMap` -> `BeamformFFT` and `DopplerFFT` -> `DDMABeamform` (azimuth + elevation, window tensor) |
| `test_vx_rls_azimuth.gdf` | 4 TX x 8 RX, 2 x 16 array, azimuth-only fused beamforming, negative hypothesis, no window |
| `test_vx_rls_fp16.gdf` | The `test_vx_rls.gdf` graph with `FLOAT16` cubes: fp16 input, fp16 virtual intermediates and fp16 beams; the fused node writes `INT16` beams from the fp16 Doppler cube |
| `test_vx_rls_fp32.gdf` | The same graph with `FLOAT32` input and Doppler cube, an `INT32` virtual array and `FLOAT32` beams; the fused node writes `INT32` beams |
| `test_vx_rls_golden.gdf` | Reads a synthetic radar cube from [inputs](inputs/README.md) and compares the Doppler cube, the chain and fused azimuth + elevation beams and the fused azimuth beams with the golden data, exactly (`INT16`, max error 0). `-root` must point at `tests/vx_rls_tests` (the GDF uses `~/inputs/...`) |

Further numerical checks (against a double-precision DFT model and the full-size golden data) are in the
extension's C++ tests, built with `-DRLS_BUILD_TESTS=ON`; see `amd_openvx_extensions/amd_rls/README.md`.

## Performance GDFs

[perf/runRlsPerf.py](perf/runRlsPerf.py) generates one GDF per operation and data-type configuration in
`perf/gdf` (40 graphs: Doppler FFT, DDMA map, beamform azimuth and azimuth + elevation, fused DDMA +
beamform in both modes, the three-node chain and the Doppler -> fused frame, each with `i16`, `f16`,
`i32`, `f32` cubes and with an `INT16` input and `FLOAT32` cubes after it), all for the 16 TX x 16 RX,
1024-chirp, 512-range, 4 x 64 array preset. It runs every GDF with `runvx` for the warm-up frames plus the
timed frames (default 10 + 1000) on each requested affinity and reports the graph time per frame: the
first frame as the cold start, then median, mean, p95, p99, minimum and maximum over the timed frames.

```shell
python3 tests/vx_rls_tests/perf/runRlsPerf.py --runvx <build>/bin/runvx --lib-dir <build>/lib \
    --affinity CPU,GPU --csv rls_perf.csv          # --frames 1000 --warmup 10 --filter fused
python3 tests/vx_rls_tests/perf/runRlsPerf.py --generate-only    # only (re)write perf/gdf
```

On GPU affinity the cubes stay in device memory between frames, so the times cover the kernels and the
graph overhead but not host <-> device copies; `rls_frame_bench` (built with `-DRLS_BUILD_TESTS=ON`)
measures those and the pipelined frame rate.
