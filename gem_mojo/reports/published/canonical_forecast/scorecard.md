# GEM-Mojo Multi-Step Canonical Forecast Scorecard

- Backend: `numpy-pydev`
- Steps: 20
- Overall: **PASS**
- Timestamp (UTC): 2027-01-02T16:57:31Z
- Platform: windows-AMD64

| Case | Shape | dt (s) | Hydrostatic | Max Mass Rel Drift | Max |u| (m/s) | Max |w| (m/s) | T Range (K) | Status |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- | :--- |
| `robert_warm_bubble_nh` | 12x16x16 | 5.0 | False | 0.00e+00 | 0.5682 | 0.6535 | 239.67–240.45 | PASS |
| `hydrostatic_gravity_wave` | 12x16x16 | 10.0 | True | 2.91e-16 | 1.7011 | 1.8704 | 239.49–240.51 | PASS |
