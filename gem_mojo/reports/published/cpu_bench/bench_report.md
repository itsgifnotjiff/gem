# GEM-Mojo full-suite thread-scaling benchmark

- Grid: `medium` (nk=40, nj=64, ni=64)
- Yin-Yang panel: nj=32, ni=48
- Tracers: 16
- Iterations: 3
- Threads: 1, 4, 8, 16
- Backend: `mojo` (compiled Mojo kernels: True)
- Timestamp (UTC): 2027-01-02T19:23:16Z
- Platform: linux-x86_64

Mojo kernels cap workers with `_effective_workers()`, which reads `OMP_NUM_THREADS`.

## OMP_NUM_THREADS=1

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 0.9487 | 177.011 | 2.8995 | 3.06x |
| `diag_mu` | 1 | mojo | 0.6777 | 241.775 | 2.4730 | 3.65x |
| `tricubic_batched_3d` | 2 | mojo | 486.8952 | 5.384 | 2236.0438 | 4.59x |
| `matvec_p` | 3 | mojo | 1.5322 | 106.934 | 1.6794 | 1.10x |
| `solve_helmholtz_direct` | 3 | numpy | 4.5929 | 35.672 | 4.4624 | 0.97x |
| `fislp_rhs` | 4 | mojo | 9.3344 | 17.552 | 18.1862 | 1.95x |
| `apply_horizontal_diffusion` | 4 | mojo | 1.4864 | 110.229 | 4.8192 | 3.24x |
| `yyg_exchange_scalar` | 5 | mojo | 1.4606 | 84.127 | 156.4265 | 107.09x |
| `matvec_hlt_15pt` | 6 | mojo | 7.2116 | 22.719 | 10.0193 | 1.39x |

## OMP_NUM_THREADS=4

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 0.6253 | 268.550 | 2.6991 | 4.32x |
| `diag_mu` | 1 | mojo | 0.7040 | 232.725 | 2.4999 | 3.55x |
| `tricubic_batched_3d` | 2 | mojo | 123.4814 | 21.229 | 2207.5512 | 17.88x |
| `matvec_p` | 3 | mojo | 0.5467 | 299.690 | 1.6469 | 3.01x |
| `solve_helmholtz_direct` | 3 | numpy | 4.5739 | 35.821 | 4.5109 | 0.99x |
| `fislp_rhs` | 4 | mojo | 6.3187 | 25.929 | 18.1646 | 2.87x |
| `apply_horizontal_diffusion` | 4 | mojo | 1.3121 | 124.873 | 4.6716 | 3.56x |
| `yyg_exchange_scalar` | 5 | mojo | 1.1256 | 109.170 | 159.5561 | 141.75x |
| `matvec_hlt_15pt` | 6 | mojo | 2.0480 | 79.998 | 10.3711 | 5.06x |

## OMP_NUM_THREADS=8

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 0.5307 | 316.466 | 2.9169 | 5.50x |
| `diag_mu` | 1 | mojo | 0.4220 | 388.206 | 2.4933 | 5.91x |
| `tricubic_batched_3d` | 2 | mojo | 63.7383 | 41.128 | 2180.8637 | 34.22x |
| `matvec_p` | 3 | mojo | 0.9315 | 175.894 | 1.5254 | 1.64x |
| `solve_helmholtz_direct` | 3 | numpy | 4.8001 | 34.132 | 4.4874 | 0.93x |
| `fislp_rhs` | 4 | mojo | 5.9336 | 27.612 | 18.1820 | 3.06x |
| `apply_horizontal_diffusion` | 4 | mojo | 0.8056 | 203.370 | 4.6619 | 5.79x |
| `yyg_exchange_scalar` | 5 | mojo | 0.6663 | 184.424 | 160.9247 | 241.52x |
| `matvec_hlt_15pt` | 6 | mojo | 0.9936 | 164.903 | 10.0413 | 10.11x |

## OMP_NUM_THREADS=16

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 0.4873 | 344.661 | 2.9022 | 5.96x |
| `diag_mu` | 1 | mojo | 0.4514 | 362.992 | 2.4974 | 5.53x |
| `tricubic_batched_3d` | 2 | mojo | 30.5671 | 85.760 | 2156.7448 | 70.56x |
| `matvec_p` | 3 | mojo | 0.4508 | 363.458 | 1.6300 | 3.62x |
| `solve_helmholtz_direct` | 3 | numpy | 4.4413 | 36.890 | 4.4933 | 1.01x |
| `fislp_rhs` | 4 | mojo | 5.7661 | 28.414 | 18.0079 | 3.12x |
| `apply_horizontal_diffusion` | 4 | mojo | 0.8156 | 200.877 | 4.5908 | 5.63x |
| `yyg_exchange_scalar` | 5 | mojo | 0.7356 | 167.056 | 158.4289 | 215.38x |
| `matvec_hlt_15pt` | 6 | mojo | 0.9320 | 175.790 | 10.0058 | 10.74x |

