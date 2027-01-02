# GEM-Mojo Stage 3 GPU vs. CPU Mojo Benchmark

- Grids: medium, gdps
- Iterations: 5 (steady-state device-resident delta over 10 launches)
- Timestamp (UTC): 2027-01-02T19:46:54Z
- Platform: linux-x86_64

| Grid | Shape | Kernel | CPU Mojo ms | GPU E2E ms | GPU Resident ms | Speedup (E2E) | Speedup (Resident) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `medium` | 40x64x64 | `diag_fip` | 0.3116 | 0.4285 | — | 0.73x | — |
| `medium` | 40x64x64 | `diag_mu` | 0.2984 | 0.2957 | 0.0037 | 1.01x | 81.35x |
| `medium` | 40x64x64 | `tricubic_batched_3d` | 21.0804 | 4.2518 | 0.5335 | 4.96x | 39.51x |
| `medium` | 40x64x64 | `matvec_p` | 0.3286 | 0.2528 | 0.0068 | 1.30x | 48.12x |
| `medium` | 40x64x64 | `matvec_hlt_15pt` | 0.8911 | 1.2886 | 0.0076 | 0.69x | 117.90x |
| `medium` | 40x64x64 | `hzd_del2n` | 0.4764 | 0.8756 | — | 0.54x | — |
| `medium` | 40x64x64 | `fislp_rhs` | 3.8838 | 1.5853 | 0.0082 | 2.45x | 471.85x |
| `gdps` | 80x128x256 | `diag_fip` | 1.0757 | 3.4530 | — | 0.31x | — |
| `gdps` | 80x128x256 | `diag_mu` | 0.9395 | 2.4645 | 0.0262 | 0.38x | 35.85x |
| `gdps` | 80x128x256 | `tricubic_batched_3d` | 966.0306 | 137.7441 | 29.2536 | 7.01x | 33.02x |
| `gdps` | 80x128x256 | `matvec_p` | 2.7848 | 2.2814 | 0.1090 | 1.22x | 25.55x |
| `gdps` | 80x128x256 | `matvec_hlt_15pt` | 8.1569 | 29.4221 | 0.0892 | 0.28x | 91.43x |
| `gdps` | 80x128x256 | `hzd_del2n` | 8.8273 | 10.0113 | — | 0.88x | — |
| `gdps` | 80x128x256 | `fislp_rhs` | 52.9952 | 45.6200 | 0.0750 | 1.16x | 706.27x |
