# Shared GEM physical constants, row-major indexing, and HPC worker helpers.
# Aligned with Mojo 1.2 / MAX 26.7 conventions in external/genphysx.

from std.math import max, min
from std.os import getenv
from std.python import PythonObject
from std.sys.info import num_physical_cores, simd_width_of

comptime SIMD_F64: Int = simd_width_of[DType.float64]()
comptime EARTH_RADIUS: Float64 = 6.37122e6  # Dcst_rayt_8 [m]
comptime OMEGA: Float64 = 7.2921e-5         # Dcst_omega_8 [rad/s]
comptime GRAV: Float64 = 9.80616            # grav_8 [m/s^2]
comptime RGASD: Float64 = 287.05            # rgasd_8 [J/(kg K)]
comptime CPD: Float64 = 1004.675            # cpd_8 [J/(kg K)]
comptime CAPPA: Float64 = RGASD / CPD       # cappa_8
comptime PREF: Float64 = 100000.0           # Cstv_pref_8 [Pa]


@always_inline
def _idx2(j: Int, i: Int, ni: Int) -> Int:
    return j * ni + i


@always_inline
def _idx3(k: Int, j: Int, i: Int, nj: Int, ni: Int) -> Int:
    return (k * nj + j) * ni + i


def _flat_numpy(arr: PythonObject) raises -> PythonObject:
    """1-D view required by Mojo 1.2 `from_numpy_array` (C-contiguous buffers)."""
    return arr.reshape(-1)


def _effective_workers() -> Int:
    """Respect PBS Pro / OpenMP cgroup quota (OMP_NUM_THREADS, PBS_NCPUS)."""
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
    var pbs_val = getenv("PBS_NCPUS")
    if pbs_val.byte_length() > 0:
        try:
            var parsed = Int(pbs_val)
            if parsed > 0:
                return min(parsed, hw)
        except:
            pass
    return cap
