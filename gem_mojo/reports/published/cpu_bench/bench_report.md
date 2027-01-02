# GEM-Mojo full-suite thread-scaling benchmark

- Grid: `medium` (nk=40, nj=64, ni=64)
- Yin-Yang panel: nj=32, ni=48
- Tracers: 16
- Iterations: 3
- Threads: 1, 4, 8, 16
- Backend: `mojo` (compiled Mojo kernels: True)
- Timestamp (UTC): 2027-01-02T15:37:34Z
- Platform: linux-x86_64

Mojo kernels cap workers with `_effective_workers()`, which reads `OMP_NUM_THREADS`.

## OMP_NUM_THREADS=1

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 5.8161 | 28.874 | 2.6655 | 0.46x |
| `diag_mu` | 1 | mojo | 3.8166 | 42.929 | 2.1118 | 0.55x |
| `tricubic_batched_3d` | 2 | mojo | 482.2066 | 5.436 | 2090.4776 | 4.34x |
| `matvec_p` | 3 | mojo | 20.1186 | 8.144 | 1.4043 | 0.07x |
| `solve_helmholtz_direct` | 3 | numpy | 4.5597 | 35.932 | 4.3404 | 0.95x |
| `fislp_rhs` | 4 | mojo | 25.7568 | 6.361 | 17.4080 | 0.68x |
| `apply_horizontal_diffusion` | 4 | mojo | 7.5264 | 21.769 | 4.2533 | 0.57x |
| `yyg_exchange_scalar` | 5 | mojo | 1.4754 | 83.288 | 158.4466 | 107.39x |
| `matvec_hlt_15pt` | 6 | mojo | 6.9477 | 23.582 | 10.1064 | 1.45x |

## OMP_NUM_THREADS=4

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 1.4032 | 119.677 | 2.5418 | 1.81x |
| `diag_mu` | 1 | mojo | 1.0312 | 158.875 | 2.1655 | 2.10x |
| `tricubic_batched_3d` | 2 | mojo | 121.2075 | 21.628 | 2038.8732 | 16.82x |
| `matvec_p` | 3 | mojo | 5.0526 | 32.427 | 1.4548 | 0.29x |
| `solve_helmholtz_direct` | 3 | numpy | 4.3230 | 37.900 | 4.5013 | 1.04x |
| `fislp_rhs` | 4 | mojo | 9.9088 | 16.535 | 17.0895 | 1.72x |
| `apply_horizontal_diffusion` | 4 | mojo | 4.0010 | 40.949 | 4.2891 | 1.07x |
| `yyg_exchange_scalar` | 5 | mojo | 0.6850 | 179.398 | 158.6826 | 231.67x |
| `matvec_hlt_15pt` | 6 | mojo | 1.8304 | 89.512 | 9.7473 | 5.33x |

## OMP_NUM_THREADS=8

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 0.7736 | 217.097 | 2.5972 | 3.36x |
| `diag_mu` | 1 | mojo | 0.5664 | 289.265 | 2.1027 | 3.71x |
| `tricubic_batched_3d` | 2 | mojo | 60.7386 | 43.159 | 2067.7403 | 34.04x |
| `matvec_p` | 3 | mojo | 2.5736 | 63.662 | 1.4296 | 0.56x |
| `solve_helmholtz_direct` | 3 | numpy | 4.4492 | 36.824 | 4.4423 | 1.00x |
| `fislp_rhs` | 4 | mojo | 7.4278 | 22.058 | 16.7835 | 2.26x |
| `apply_horizontal_diffusion` | 4 | mojo | 4.6281 | 35.401 | 4.3021 | 0.93x |
| `yyg_exchange_scalar` | 5 | mojo | 0.6871 | 178.844 | 155.8178 | 226.78x |
| `matvec_hlt_15pt` | 6 | mojo | 1.1600 | 141.247 | 9.6898 | 8.35x |

## OMP_NUM_THREADS=16

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 0.5283 | 317.868 | 2.9286 | 5.54x |
| `diag_mu` | 1 | mojo | 0.4189 | 391.118 | 2.4169 | 5.77x |
| `tricubic_batched_3d` | 2 | mojo | 30.9312 | 84.751 | 2026.9687 | 65.53x |
| `matvec_p` | 3 | mojo | 1.3820 | 118.549 | 1.3272 | 0.96x |
| `solve_helmholtz_direct` | 3 | numpy | 4.3766 | 37.435 | 4.4540 | 1.02x |
| `fislp_rhs` | 4 | mojo | 6.0771 | 26.960 | 17.4416 | 2.87x |
| `apply_horizontal_diffusion` | 4 | mojo | 3.6775 | 44.552 | 4.2745 | 1.16x |
| `yyg_exchange_scalar` | 5 | mojo | 0.7437 | 165.224 | 155.8935 | 209.61x |
| `matvec_hlt_15pt` | 6 | mojo | 0.7590 | 215.861 | 9.6564 | 12.72x |

