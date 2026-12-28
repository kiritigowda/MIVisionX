# AMD Radar & Lidar Sensing Extension (`vx_rls`)

The AMD VX RLS extension (`vx_rls`) is an OpenVX module that adds radar (and, in future releases,
lidar) signal-processing kernels to OpenVX graphs. Sensor-processing stages run as ordinary OpenVX
nodes next to vision nodes: one graph, one scheduler, one memory model. On HIP builds the data
cubes stay in GPU memory from node to node.

The current release covers the core of a DDMA-MIMO (Doppler-division multiple access,
multiple-input multiple-output) radar chain:

```
raw cube --DopplerFFT--> Doppler cube --DDMAMap--> virtual array --BeamformFFT--> beam cube
                                     \----------------DDMABeamform (fused)-----------/
```

Load the extension at runtime with:

```c
vxLoadKernels(context, "vx_rls");
```

or, in a GDF file run by [RunVX](../../utilities/runvx/README.md#amd-runvx):

```
import vx_rls
```

> [!NOTE]
> `vx_rls` supports the `CPU` and `HIP` backends. With the `OpenCL` backend it is built in
> CPU-only mode.

## Available kernels

| Kernel name | Node helper | Description |
|-------------|-------------|-------------|
| `org.rls.DopplerFFT` | `vxExtRlsDopplerFFT` | Doppler (slow-time) FFT over the chirps of every range bin and RX channel, with an optional window |
| `org.rls.DDMAMap` | `vxExtRlsDDMAMap` | DDMA demultiplexing: gathers each TX's Doppler bins into the virtual MIMO array of every (range, velocity) cell |
| `org.rls.BeamformFFT` | `vxExtRlsBeamformFFT` | Beamforming FFT across the virtual array: azimuth, or azimuth + elevation |
| `org.rls.DDMABeamform` | `vxExtRlsDDMABeamform` | Fused `DDMAMap` + `BeamformFFT`, with no intermediate virtual array cube. Bit-exact with the two-node chain |

Kernel enums are fixed in the AMD vendor ID space
(`VX_KERNEL_RLS_* = VX_KERNEL_BASE(VX_ID_AMD, VX_LIBRARY_RLS) + n`), so kernels can be looked
up by enum or by name. For the full API see [include/vx_ext_rls.h](include/vx_ext_rls.h).

## Data layout

Cubes are tensors of complex samples with I/Q interleaved, of type `VX_TYPE_INT16`,
`VX_TYPE_FLOAT16` (IEEE binary16), `VX_TYPE_INT32` or `VX_TYPE_FLOAT32`. Each node takes its input
type from the input tensor and its output type from the output tensor, so any combination works.
For example: a float32 Doppler cube from int16 ADC data, an fp16 chain with an int16 beam cube at
the end, or float32 throughout. OpenVX tensor dims are listed innermost first, so a cube indexed
`[range][bin][rx]` has dims `{2, RX, N, R}`.

| Type | Bytes per value | Use |
|------|-----------------|-----|
| `INT16` | 2 | Fixed-point radar data, as from the ADC and DSP chains |
| `FLOAT16` | 2 | Same size as int16; keeps fractions and a range up to +-65504 |
| `INT32` | 4 | Integer data beyond the int16 range, without saturation |
| `FLOAT32` | 4 | No quantization; host software, simulation and reference work |

| Cube | Index order | OpenVX dims |
|------|-------------|-------------|
| Raw (ADC after range FFT) | `[chirp N][rx RX][range R]` | `{2, R, RX, N}` |
| Doppler | `[range R][bin N][rx RX]` | `{2, RX, N, R}` |
| Virtual array | `[range R][velocity NV][row E][col C]` | `{2*C, E, NV, R}` |
| Beam | `[range R][velocity NV][azimuth C][elevation E]` | `{2*E, C, NV, R}` |

Where `N` is the number of chirps, `RX`/`TX` the receive/transmit channels, `R` the range bins,
`E x C` the virtual array (rows x columns), and `NV = N / TX` the unambiguous velocity bins.

## Parameters

| Parameter | Kernels | Type | Description |
|-----------|---------|------|-------------|
| `window` | DopplerFFT | optional `VX_TYPE_FLOAT32` tensor `{N}` | Per-chirp weights (Hann, Hamming, ...). Omitted means a rectangular window |
| `hypothesis` | DDMAMap, DDMABeamform | `VX_TYPE_INT32` scalar | Velocity-ambiguity hypothesis `h`. TX `tx` is read at Doppler bin `(v + NV*h + NV*tx) mod N`, with `v = -NV/2 .. NV/2-1`. Supplied by the application; it can change every frame |
| `num_tx` | DDMAMap, DDMABeamform | `VX_TYPE_INT32` scalar | Number of TX channels |
| `array_rows` | DDMAMap, DDMABeamform | `VX_TYPE_INT32` scalar | Virtual array rows `E`; columns are `C = TX*RX/E` |
| `map` | DDMAMap, DDMABeamform | optional `VX_TYPE_INT32` tensor `{2, RX, TX}` | `(row, col)` of every TX/RX pair in the virtual array; must be a bijection. Omitted means TX tiles of RX columns laid out row-major: `row = tx/(C/RX)`, `col = RX*(tx%(C/RX)) + rx` |
| `mode` | BeamformFFT, DDMABeamform | `VX_TYPE_INT32` scalar | `VX_RLS_BEAMFORM_AZIMUTH`: FFT-C per row, scaled 1/C. `VX_RLS_BEAMFORM_AZIMUTH_ELEVATION`: plus FFT-E across rows, scaled 1/(C*E) |

Sizes are taken from the tensor dims and checked by the kernel validators:

* `N`, `TX`, `E` and `C` are powers of two
* `2 <= N <= 4096`, `NV = N/TX >= 2`
* `E <= 16`, `C >= 2`, `E*C <= 1024`
* `TX*RX == E*C`
* with the default map, `C` is a multiple of `RX`

## Numerics

Internal arithmetic is float32 with radix-2 FFTs, whatever the data types. The Doppler FFT is
scaled by 1/N. Outputs are converted as follows:

* `INT16`: rounded to nearest-even and saturated to [-32768, 32767]
* `FLOAT16`: saturated to +-65504 and rounded to nearest-even; there is no rounding to integers,
  so fp16 cubes keep the fraction that int16 cubes drop
* `INT32`: rounded to nearest-even and saturated to the int32 range
* `FLOAT32`: the float32 result, unchanged

So every output type is exactly the float32 result converted to that type, and the same values
give the same result in any input type. int16 values above 2048 in magnitude and int32 values
above 2^24 are not all representable in fp16 and float32 respectively, and are rounded to the
nearest representable value. `DDMAMap` copies samples unchanged when the input and output types
match.

All CPU paths and the HIP path give bit-identical results for every type combination: they use
the same twiddle table and butterfly order, and both are built without fused multiply-add
(`-ffp-contract=off`).

The kernels have been validated against independent reference golden data for a 16 TX x 16 RX
radar (1024 chirps, 512 range bins, 4 x 64 array) over five velocity hypotheses:

* int16: beamforming in both modes is bit-exact; the Doppler FFT is bit-exact except for
  isolated values that differ by 1 LSB
* int32: identical to int16 (no golden value comes near the int16 limits)
* float32: every Doppler value rounds to the golden integer. The beams, computed from the
  unrounded Doppler cube, are within 0.62 of the golden int16 value, which itself carries up to
  0.5 of rounding
* fp16 (fp16 input, Doppler cube and beams): every value is within 0.62 of the golden int16
  value. At least 99.97% of the values round to the golden integer
* in every configuration the beam peak is the golden peak, or a cell of equal golden magnitude
  when the target lies between two bins

## Execution targets

The target follows the OpenVX context affinity, in the same way as `vx_rpp`:

* **CPU** (default). Kernels read host buffers and run multithreaded on a persistent thread
  pool. The thread count is set by `VX_NODE_ATTRIBUTE_AMD_CPU_NUM_THREADS`; the default is one
  thread per physical core the process may run on (SMT siblings share the FFT units and the
  cache, so a second thread per core is slower). The FFTs run several transforms side by side in SIMD lanes, using the widest
  instruction set the CPU supports (AVX-512, AVX2, or the baseline SSE2 build), selected at run
  time. The AVX-512 and AVX2 paths convert fp16 with the F16C instructions; the others convert in
  software. `RLS_CPU_ISA=scalar|baseline|avx2|avx512` selects another path. Every path gives
  bit-identical results.
* **GPU** (HIP builds). Set `VX_CONTEXT_ATTRIBUTE_AMD_AFFINITY` to `AGO_TARGET_AFFINITY_GPU`
  before loading the module (RunVX: `-affinity:GPU`). The kernels then:
  * work directly on device buffers (`VX_TENSOR_BUFFER_HIP`)
  * launch on the graph's HIP stream
  * keep intermediate cubes, including virtual tensors, in device memory
  * give the same bits as the CPU path

  Applications can supply device-resident input with `vxCreateTensorFromHandle(...,
  VX_MEMORY_TYPE_HIP)` and `vxSwapTensorHandle`.

## Example

```c
#include <VX/vx.h>
#include <vx_ext_rls.h>

// 16 TX x 16 RX, 1024 chirps, 512 range bins, 4 x 64 virtual array -> NV = 64 velocity bins
vx_context context = vxCreateContext();
vxLoadKernels(context, "vx_rls");
vx_graph graph = vxCreateGraph(context);

vx_size raw_dims[4] = {2, 512, 16, 1024}, dop_dims[4] = {2, 16, 1024, 512};
vx_size beam_dims[4] = {8, 64, 64, 512};
vx_tensor raw = vxCreateTensor(context, 4, raw_dims, VX_TYPE_INT16, 0);
vx_tensor doppler = vxCreateVirtualTensor(graph, 4, dop_dims, VX_TYPE_INT16, 0);
vx_tensor beams = vxCreateTensor(context, 4, beam_dims, VX_TYPE_INT16, 0);

vx_int32 h = 0, num_tx = 16, rows = 4, mode = VX_RLS_BEAMFORM_AZIMUTH_ELEVATION;
vx_scalar s_h = vxCreateScalar(context, VX_TYPE_INT32, &h);
vx_scalar s_tx = vxCreateScalar(context, VX_TYPE_INT32, &num_tx);
vx_scalar s_rows = vxCreateScalar(context, VX_TYPE_INT32, &rows);
vx_scalar s_mode = vxCreateScalar(context, VX_TYPE_INT32, &mode);

vxExtRlsDopplerFFT(graph, raw, doppler, NULL);
vxExtRlsDDMABeamform(graph, doppler, beams, s_h, s_tx, s_rows, s_mode, NULL);
vxVerifyGraph(graph);
// per frame: write raw (vxCopyTensorPatch or vxSwapTensorHandle), update s_h, vxProcessGraph(graph)
```

The same graph in GDF, with the separate `DDMAMap` and `BeamformFFT` stages, is in
[tests/vx_rls_tests/gdf/test_vx_rls.gdf](../../tests/vx_rls_tests/gdf/test_vx_rls.gdf):

```shell
runvx -dump-profile file tests/vx_rls_tests/gdf/test_vx_rls.gdf
runvx -affinity:GPU -dump-profile file tests/vx_rls_tests/gdf/test_vx_rls.gdf
```

## Prerequisites

* AMD OpenVX&trade; library (`libopenvx.so`), built as part of MIVisionX
* HIP from the ROCm Core SDK, for the GPU path
* CMake `3.10` or later

## Build and test

`amd_rls` is built as part of the top-level MIVisionX CMake build. The HIP kernels are compiled
for `GPU_TARGETS` when the backend is `HIP`; otherwise only the CPU path is built.
`-DRLS_BUILD_TESTS=ON` adds these test and performance programs:

| Program | What it checks |
|---------|----------------|
| `rls_compute_test` | CPU kernels against a double-precision DFT model over several array configurations; chain == fused == multithreaded; every SIMD path bit-identical to the scalar reference for all 16 int16 / fp16 / int32 / float32 type combinations; input and output type conversions; float32, int32 and fp16 accuracy; shape and map validation |
| `rls_test_vx [cpu\|gpu]` | Loads the module through OpenVX and runs a graph with virtual intermediates (chain and fused, window, custom map, negative hypothesis), then with fp16 tensors and with float32 / int32 tensors; every output must equal the CPU compute API exactly, on either affinity. Also checks validator rejections and load / unload / reload |
| `rls_bench` | Per-kernel latency on the CPU or HIP with device-resident buffers. HIP results are compared with the CPU |
| `rls_accuracy` | Every kernel and type combination against exact double-precision results on a synthetic scene or a raw int16 cube (`--input=raw.bin`): integer outputs equal the rounded exact value except at .5 ties, float outputs within rounding error, beam peaks in the same cell. HIP must equal the CPU bit for bit. `--golden=<prefix>` also compares the int16 pipeline with reference files `<prefix>_doppler.bin`, `_bf.bin`, `_bf1d.bin` |
| `rls_frame_bench` | Frame-level performance: GPU time per operation and type, host <-> device copies, single-frame latency, a pipelined upload / compute / download frame rate (and how many sensors one GPU serves at 20 / 30 frames/s), and the CPU frame time timed as a frame sequence |

```shell
cmake .. -DBACKEND=HIP -DRLS_BUILD_TESTS=ON
make -j$(nproc)
./bin/rls_compute_test
LD_LIBRARY_PATH=$PWD/lib ./bin/rls_test_vx gpu
./bin/rls_bench fused hip 1 100     # <doppler|map|beamform|fused> <cpu|hip> [mode] [frames] [workers] [N RX TX R E]
./bin/rls_bench fused hip --io=f32:f32   # input:output types: i16, f16, i32 or f32 (default i16:i16)
./bin/rls_accuracy                  # [--shape=N,RX,TX,R,E] [--h=H] [--input=raw.bin] [--golden=prefix]
./bin/rls_frame_bench               # [--shape=N,RX,TX,R,E] [--frames=F]
```

The GDF tests in [tests/vx_rls_tests](../../tests/vx_rls_tests/README.md) run under CTest as
`vx_rls_test`, `vx_rls_azimuth_test`, `vx_rls_fp16_test` and `vx_rls_fp32_test`.

## Known performance notes

### CPU vs HIP on current hardware

Recent benchmarking on an AMD Ryzen AI MAX+ PRO 395 CPU (16 cores, AVX-512) and an AMD Radeon 8060S GPU (`gfx1151`, 40 CUs) shows the HIP kernels are functionally bit-identical to the CPU path and already much faster on most operations, with one clear exception.

| Kernel | GPU vs 16-core AVX-512 CPU | Notes |
|--------|----------------------------|-------|
| `DDMAMap` | ~7–18x faster | Pure gather/compute; scales very well with CUs |
| `BeamformFFT` | ~2–7x faster | Strong win, especially for int16 paths |
| `DDMABeamform` (fused) | ~7–18x faster | Avoids the intermediate cube; best overall path |
| `DopplerFFT` | **~1.0–1.5x slower for f32/i32**, tied/slightly slower for i16, modest win only for i16→f32 | Custom radix-2 kernel underperforms the CPU SIMD FFT |

End-to-end frame (i16): the GPU still wins because map + beamform dominate, reaching ~249 fps pipelined. However, replacing or optimizing the custom Doppler FFT is the largest remaining performance opportunity.

### HIP CU scaling

The kernels scale with the number of exposed CUs when run through a CU-limited stream (`MIVISIONX_HIP_CU_COUNT` + `hipExtStreamCreateWithCUMask`). Examples for the test configuration above:

| Kernel | 2 CUs | 4 CUs | 8 CUs | 16 CUs | default (40 CUs) | default / 2 CUs |
|--------|-------|-------|-------|--------|------------------|-----------------|
| DopplerFFT i16→i16 | 12.60 ms | 7.83 ms | 5.36 ms | 3.60 ms | 2.45 ms | 5.15x |
| DopplerFFT f32→f32 | 29.50 ms | 15.81 ms | 11.32 ms | 9.61 ms | 5.58 ms | 5.29x |
| DDMABeamform fused i16→i16 | 5.27 ms | 2.61 ms | 1.32 ms | 0.79 ms | 0.29 ms | 18.2x |
| DDMABeamform fused f32→f32 | 4.97 ms | 2.50 ms | 1.28 ms | 0.81 ms | 0.37 ms | 13.3x |

Most kernels are close to default performance by ~16 CUs; Doppler FFT keeps scaling all the way to 40 CUs but still loses to the CPU.

### Optimization opportunities for Doppler FFT on HIP

1. **Use rocFFT/hipFFT** for the batched N-point FFTs instead of the current custom radix-2 kernel. This is the highest-impact change (expected 3–10x speedup on typical radar sizes).
2. **Coarsen the workgroup tiling** and increase arithmetic intensity; the current block processes only 8 FFT rows and is dominated by launch/sync overhead relative to the work done.
3. **Improve the input memory access pattern** — bit-reversed chirp reads are strided by `RX * R` samples, which hurts cache locality. A transpose or vectorized/coalesced load path would help.
4. **Reduce shared-memory pressure** if it limits occupancy (currently 64 KiB per block for N=1024).
5. **Vectorize the per-element type conversion** (`unpack`/`pack`) for int16/int32 paths.

A detailed benchmark report, corrected CU scaling CSV, and CPU-vs-HIP analysis are available in the PR discussion.

## Optional rocFFT fast path for Doppler FFT

When MIVisionX is built with rocFFT available, `rls_hip` adds an optional, opt-in fast path for the Doppler FFT node. The default custom HIP kernel remains unchanged and remains bit-identical to the CPU reference.

| Environment variable | Effect |
| -------------------- | ------ |
| `RLS_HIP_DOPPLER_USE_ROCFFT=1` | Use rocFFT for every Doppler FFT call. |
| unset / `0` / other | Use the custom, bit-exact HIP Doppler FFT kernel. |

Performance on an AMD Radeon 8060S (`gfx1151`, 40 CUs) for a 16 TX × 16 RX, 512-range radar cube (i16 input, i16 output):

| Chirps N | Default custom HIP | rocFFT path | Speedup | Accuracy vs CPU |
| -------- | ----------------- | ----------- | ------- | --------------- |
| 512      | 0.29 ms           | 0.96 ms     | 0.30×   | within 1 LSB    |
| 1024     | 2.57 ms           | 2.38 ms     | 1.08×   | within 1 LSB    |
| 2048     | 6.99 ms           | 4.87 ms     | 1.43×   | within 1 LSB    |

The rocFFT path is currently a win for larger FFT sizes (N ≥ 1024, strongly at N = 2048) but loses for small N because the data-layout transposition (input `X[chirp][rx][range]` → rocFFT batch layout → output `D[range][bin][rx]`) dominates. In a full sensor-frame pipeline the rocFFT path improves f32 frame time from ~10.6 ms to ~5.4 ms, while i16→f32 is essentially unchanged.

> [!NOTE]
> The rocFFT path is **not bit-identical** to the CPU reference because rocFFT uses a different FFT decomposition. Differences are small (within 1 LSB for int16 output) but `rls_accuracy` detects them. Use it only when that tolerance is acceptable.

### Why not just rewrite the custom HIP Doppler FFT kernel?

We also prototyped a fully custom Doppler FFT kernel that applies the same techniques rocFFT uses (coalesced natural-order loads, LDS bit-reversal, and grouped radix-2 butterflies). It correctly matched the CPU reference, but on this hardware it was **not faster** than the existing custom kernel for the tested sizes. The reason is that the existing kernel is already very well fused:

* It processes the FFT, windowing, type conversion, and output scaling in one kernel with only 2–3 shared-memory syncs.
* Its thread assignment keeps the input and output loads coalesced across the innermost `range` dimension, even though the *chirp* index is bit-reversed.
* Adding a separate pre-load pass or increasing the LDS working set either added overhead or hit the 64 KiB LDS limit per block.

The practical speedups come from **changing the algorithm/data flow**, not from a local kernel rewrite. Options with higher impact are:

1. Use the rocFFT path for large N (already implemented above).
2. Keep the intermediate Doppler buffer in a rocFFT-friendly layout between graph nodes so the transpose cost disappears.
3. Fuse the Doppler FFT with the preceding range-FFT / type-conversion node so the input is produced already in the right layout.

## Roadmap

* Lidar processing kernels
* Additional radar stages: range FFT, CFAR detection, and angle and velocity estimation

OpenVX and the OpenVX logo are trademarks of the Khronos Group Inc.
