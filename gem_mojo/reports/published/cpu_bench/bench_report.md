# GEM-Mojo full-suite thread-scaling benchmark

- Grid: `medium` (nk=40, nj=64, ni=64)
- Yin-Yang panel: nj=32, ni=48
- Tracers: 16
- Iterations: 3
- Threads: 1, 4, 8, 16
- Backend: `mojo` (compiled Mojo kernels: True)
- Timestamp (UTC): 2027-01-02T15:05:27Z
- Platform: linux-x86_64

Mojo kernels cap workers with `_effective_workers()`, which reads `OMP_NUM_THREADS`.

## OMP_NUM_THREADS=1

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 5.7490 | 29.211 | 2.9964 | 0.52x |
| `diag_mu` | 1 | mojo | 3.7844 | 43.294 | 2.4993 | 0.66x |
| `tricubic_batched_3d` | 2 | mojo | 453.7659 | 5.777 | 2165.4873 | 4.77x |
| `matvec_p` | 3 | mojo | 19.9458 | 8.214 | 4.2808 | 0.21x |
| `solve_helmholtz_direct` | 3 | numpy | 11.5458 | 14.190 | 4.2743 | 0.37x |
| `fislp_rhs` | 4 | mojo | 26.5887 | 6.162 | 18.4380 | 0.69x |
| `apply_horizontal_diffusion` | 4 | mojo | 7.3184 | 22.388 | 4.8129 | 0.66x |
| `yyg_exchange_scalar` | 5 | mojo | 1.4942 | 82.235 | 156.3762 | 104.65x |
| `matvec_hlt_15pt` | 6 | mojo | 6.9459 | 23.588 | 9.7356 | 1.40x |

## OMP_NUM_THREADS=4

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 1.3789 | 121.794 | 2.7741 | 2.01x |
| `diag_mu` | 1 | mojo | 1.0078 | 162.579 | 2.4921 | 2.47x |
| `tricubic_batched_3d` | 2 | mojo | 122.3937 | 21.418 | 2158.7853 | 17.64x |
| `matvec_p` | 3 | mojo | 5.3994 | 30.344 | 4.1229 | 0.76x |
| `solve_helmholtz_direct` | 3 | numpy | 11.3038 | 14.494 | 4.4784 | 0.40x |
| `fislp_rhs` | 4 | mojo | 10.2940 | 15.916 | 18.1118 | 1.76x |
| `apply_horizontal_diffusion` | 4 | mojo | 2.8675 | 57.137 | 4.5731 | 1.59x |
| `yyg_exchange_scalar` | 5 | mojo | 0.6021 | 204.078 | 157.5661 | 261.68x |
| `matvec_hlt_15pt` | 6 | mojo | 1.8387 | 89.107 | 9.5550 | 5.20x |

## OMP_NUM_THREADS=8

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 0.6978 | 240.655 | 2.9395 | 4.21x |
| `diag_mu` | 1 | mojo | 0.5436 | 301.418 | 2.4785 | 4.56x |
| `tricubic_batched_3d` | 2 | mojo | 61.4361 | 42.669 | 2085.6098 | 33.95x |
| `matvec_p` | 3 | mojo | 2.5899 | 63.260 | 3.9924 | 1.54x |
| `solve_helmholtz_direct` | 3 | numpy | 11.2205 | 14.602 | 4.3922 | 0.39x |
| `fislp_rhs` | 4 | mojo | 7.6700 | 21.361 | 17.7920 | 2.32x |
| `apply_horizontal_diffusion` | 4 | mojo | 2.5259 | 64.865 | 4.2752 | 1.69x |
| `yyg_exchange_scalar` | 5 | mojo | 0.4822 | 254.809 | 157.5830 | 326.77x |
| `matvec_hlt_15pt` | 6 | mojo | 0.9433 | 173.695 | 9.6211 | 10.20x |

## OMP_NUM_THREADS=16

| Kernel | Phase | Backend | ms | Mcells/s | NumPy ms | Speedup vs NumPy |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| `diag_fip` | 1 | mojo | 0.4322 | 388.591 | 2.9702 | 6.87x |
| `diag_mu` | 1 | mojo | 0.4235 | 386.843 | 2.4767 | 5.85x |
| `tricubic_batched_3d` | 2 | mojo | 30.0994 | 87.093 | 2056.5473 | 68.33x |
| `matvec_p` | 3 | mojo | 1.3293 | 123.251 | 4.0677 | 3.06x |
| `solve_helmholtz_direct` | 3 | numpy | 11.2398 | 14.577 | 4.4018 | 0.39x |
| `fislp_rhs` | 4 | mojo | 6.3692 | 25.724 | 17.6447 | 2.77x |
| `apply_horizontal_diffusion` | 4 | mojo | 2.7098 | 60.463 | 4.2669 | 1.57x |
| `yyg_exchange_scalar` | 5 | mojo | 0.5029 | 244.343 | 157.0177 | 312.22x |
| `matvec_hlt_15pt` | 6 | mojo | 0.5091 | 321.813 | 9.5226 | 18.70x |

