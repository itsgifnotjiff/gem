# ===----------------------------------------------------------------------=== #
# gem_mojo Mojo 1.2 kernel registry (Phase 1: grid_metrics, diagnostics)
# ===----------------------------------------------------------------------=== #

from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from gem_mojo_kernels.grid_metrics import (
    py_build_horizontal_metrics,
    py_build_vertical_grid_fislp,
)
from gem_mojo_kernels.diagnostics import (
    py_diag_fip_fislp,
    py_diag_mu_fislp,
)
from gem_mojo_kernels.advection import (
    py_trilinear_vec3_3d,
    py_tricubic_batched_3d,
    py_tricubic_mono_3d,
    py_adz_traject,
    py_adz_interp_traj_uv,
)


@export
def PyInit_gem_mojo_kernels() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("gem_mojo_kernels")
        m.def_function[py_build_horizontal_metrics]("build_horizontal_metrics")
        m.def_function[py_build_vertical_grid_fislp]("build_vertical_grid_fislp")
        m.def_function[py_diag_fip_fislp]("diag_fip_fislp")
        m.def_function[py_diag_mu_fislp]("diag_mu_fislp")
        m.def_function[py_trilinear_vec3_3d]("trilinear_vec3_3d")
        m.def_function[py_tricubic_batched_3d]("tricubic_batched_3d")
        m.def_function[py_tricubic_mono_3d]("tricubic_mono_3d")
        m.def_function[py_adz_traject]("adz_traject")
        m.def_function[py_adz_interp_traj_uv]("adz_interp_traj_uv")
        return m.finalize()
    except e:
        abort(String("Failed to initialize gem_mojo_kernels: ", e))
