# Shared GEM physical constants, row-major indexing, and HPC worker helpers.
# Aligned with Mojo 1.2 / MAX 26.7 conventions in external/genphysx.

from std.os import getenv
from std.sys.info import num_physical_cores

alias EARTH_RADIUS: Float64 = 6.37122e6  # Dcst_rayt_8 [m]
alias OMEGA: Float64 = 7.2921e-5         # Dcst_omega_8 [rad/s]
alias GRAV: Float64 = 9.80616            # grav_8 [m/s^2]
alias RGASD: Float64 = 287.05            # rgasd_8 [J/(kg K)]
alias CPD: Float64 = 1004.675            # cpd_8 [J/(kg K)]
alias CAPPA: Float64 = RGASD / CPD       # cappa_8
alias PREF: Float64 = 100000.0           # Cstv_pref_8 [Pa]


@always_inline
def _idx2(j: Int, i: Int, ni: Int) -> Int:
    return j * ni + i


@always_inline
def _idx3(k: Int, j: Int, i: Int, nj: Int, ni: Int) -> Int:
    return (k * nj + j) * ni + i


def _effective_workers() -> Int:
    """Respect PBS Pro / OpenMP cgroup quota (OMP_NUM_THREADS) on HPC nodes."""
    var hw = max(1, num_physical_cores())
    var cap = min(hw, 32)
    var env_val = getenv("OMP_NUM_THREADS")
    if env_val.byte_length() > 0:
        try:
            var parsed = Int(env_val)
            if parsed > 0:
                return min(parsed, hw)
        except:
            pass
    return cap
