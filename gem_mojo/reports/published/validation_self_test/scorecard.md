# GEM / GEM-MACH Validation Harness Self-Test

**Overall Status:** `PASS — NO REGRESSIONS DETECTED`  
**Timestamp:** 2027-01-02 15:00:14 UTC  
**Reference Oracle:** `executable-math-spec (float64)` (GEM `ea21c260`, `DYNAMICS_FISL_P`)  
**Candidate Backend:** `gem-val-self-check (CPU)` (`float64`)

## Stage-by-Stage Parity Summary

| Stage | Status | Field | Dtype | L1_rel | L2_rel | L2_tol | Linf_rel | Worst k | Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `GRID` | **PASS** | `Lz_eigen_check` | `float64` | `2.12e-14` | `5.90e-15` | `1.0e-13` | `3.39e-15` | `-` | ok |
| `RHS` | **PASS** | `diag_fip_isothermal` | `float64` | `0.00e+00` | `0.00e+00` | `1.0e-13` | `0.00e+00` | `0` | ok |
| `RHS` | **PASS** | `diag_mu_hydrostatic` | `float64` | `0.00e+00` | `0.00e+00` | `1.0e-13` | `0.00e+00` | `0` | ok |
| `CANONICAL` | **PASS** | `bubble_theta` | `float64` | `0.00e+00` | `0.00e+00` | `1.0e-11` | `0.00e+00` | `0` | ok |
| `CANONICAL` | **PASS** | `wil2_phi` | `float64` | `0.00e+00` | `0.00e+00` | `1.0e-11` | `0.00e+00` | `0` | ok |

## Conservation Ledger

- **Dry-air mass relative drift:** `0.000e+00` (initial `4.795398e+17`, final `4.795398e+17`)

## Column Physics / GEM-MACH Bus Contract

- **Status:** `PASS`
- **Column-permutation max diff:** `0.000e+00`
- **Tracer family `total_sulfur` mass rel error:** `2.215e-16`
