# GEM 5.2 Fortran Golden vs. gem_mojo Parity Report

**Overall Status:** `FAIL — REGRESSION DETECTED`  
**Timestamp:** 2027-01-02 19:47:59 UTC  
**Reference Oracle:** `fortran-gem-5.2` (GEM `ea21c260`, `DYNAMICS_FISL_P`)  
**Candidate Backend:** `gem-mojo` (`float64`)

## Stage-by-Stage Parity Summary

| Stage | Status | Field | Dtype | L1_rel | L2_rel | L2_tol | Linf_rel | Worst k | Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `RHS` | **PASS** | `orhsc` | `float64` | `0.00e+00` | `0.00e+00` | `1.0e-06` | `0.00e+00` | `0` | ok |
| `RHS` | **FAIL** | `orhsf` | `float64` | `2.10e-06` | `2.27e-06` | `1.0e-06` | `3.28e-06` | `149` | L2_rel=2.269e-06 > tol=1.000e-06 |
| `RHS` | **PASS** | `orhst` | `float64` | `2.65e-08` | `3.08e-08` | `1.0e-06` | `4.78e-08` | `22` | ok |
| `RHS` | **FAIL** | `orhsu` | `float64` | `7.88e-04` | `6.86e-04` | `1.0e-06` | `9.32e-04` | `149` | L2_rel=6.861e-04 > tol=1.000e-06; Linf_rel=9.321e-04 > tol=1.000e-05 |
| `RHS` | **PASS** | `orhsv` | `float64` | `0.00e+00` | `0.00e+00` | `1.0e-06` | `0.00e+00` | `0` | ok |
| `RHS` | **PASS** | `orhsw` | `float64` | `0.00e+00` | `0.00e+00` | `1.0e-06` | `0.00e+00` | `0` | ok |
