# vx_rls golden test data

Input and reference outputs for [`../gdf/test_vx_rls_golden.gdf`](../gdf/test_vx_rls_golden.gdf). All files are
raw little-endian `INT16`, complex samples stored as interleaved I/Q pairs.

All data is synthetic: no sensor recordings. The input is a simulated 16 TX x 16 RX DDMA-MIMO radar
frame (77 GHz, 1024 chirps, 512 range bins, 4 x 64 virtual array) with one ideal far-field target at
34 m, receding at 10 m/s, azimuth +10 deg, elevation +1 deg, plus Gaussian noise (sigma 16, fixed
seed); DDMA hypothesis 4, no Doppler window. The reference outputs come from an independent Python
reference pipeline (float32 radix-2 FFTs, rounded to `INT16` after each stage), not from vx_rls.
Every stage works on each range bin on its own, so these files keep range bins 134..141 (8 of 512,
the bins holding the target and the strongest beam) and are exactly the reference outputs for those
bins.

| File | Contents | Layout (outermost first) |
|------|----------|--------------------------|
| `input.bin` | raw cube, input of `DopplerFFT` | `[chirp 1024][rx 16][range 8][I/Q]` |
| `golden_doppler.bin` | Doppler cube | `[range 8][Doppler bin 1024][rx 16][I/Q]` |
| `golden_beams.bin` | beams, azimuth + elevation | `[range 8][velocity 64][azimuth 64][elevation 4][I/Q]` |
| `golden_beams_az.bin` | beams, azimuth only (each array row on its own) | `[range 8][velocity 64][azimuth 64][row 4][I/Q]` |

```shell
runvx -root:tests/vx_rls_tests file tests/vx_rls_tests/gdf/test_vx_rls_golden.gdf
runvx -affinity:GPU -root:tests/vx_rls_tests file tests/vx_rls_tests/gdf/test_vx_rls_golden.gdf
```

Each output must match its file exactly; runvx prints `COMPARE MATCHED` per output and exits non-zero
on a mismatch.
