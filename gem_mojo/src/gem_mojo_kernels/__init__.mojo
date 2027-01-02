# ===----------------------------------------------------------------------=== #
# gem_mojo Mojo 1.2 kernel registry
# Phases 1-5: grid_metrics, diagnostics, advection, solver, fislp, diffusion, yinyang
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
from gem_mojo_kernels.solver import (
    py_matvec_p_periodic,
    py_thomas_batch_y,
)
from gem_mojo_kernels.fislp import (
    py_fislp_rhs,
    py_fislp_pre,
    py_fislp_nli,
    py_fislp_bac,
)
from gem_mojo_kernels.diffusion import (
    py_hzd_del2_periodic,
    py_hzd_del2n_periodic,
    py_vspng_apply,
)
from gem_mojo_kernels.yinyang import (
    py_yyg_exchange_scalar,
    py_yyg_exchange_vector_uv,
    py_yyg_blend_scalar,
)
from gem_mojo_kernels.fislh import (
    py_matvec_hlt_15pt_periodic,
    py_fislh_vertical_metrics,
)
from gem_mojo_kernels.mach_column import (
    py_mach_vert_diff_tridiag,
    py_mach_adom2kpp_ros2,
    py_mach_cam2bins_step,
)
from gem_mojo_kernels.gpu_kernels import (
    py_gpu_available,
    py_gpu_diag_fip_fislp,
    py_gpu_diag_mu_fislp,
    py_gpu_tricubic_batched_3d,
    py_gpu_matvec_p_periodic,
    py_gpu_matvec_hlt_15pt_periodic,
    py_gpu_hzd_del2n_periodic,
    py_gpu_fislp_rhs,
    py_gpu_fislp_pre,
    py_gpu_fislp_bac,
)


@export
def PyInit_gem_mojo_kernels() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("gem_mojo_kernels")
        # Phase 1: Grid metrics & diagnostics
        m.def_function[py_build_horizontal_metrics]("build_horizontal_metrics")
        m.def_function[py_build_vertical_grid_fislp]("build_vertical_grid_fislp")
        m.def_function[py_diag_fip_fislp]("diag_fip_fislp")
        m.def_function[py_diag_mu_fislp]("diag_mu_fislp")
        # Phase 2: Dynamic 3D Semi-Lagrangian advection (ADZ)
        m.def_function[py_trilinear_vec3_3d]("trilinear_vec3_3d")
        m.def_function[py_tricubic_batched_3d]("tricubic_batched_3d")
        m.def_function[py_tricubic_mono_3d]("tricubic_mono_3d")
        m.def_function[py_adz_traject]("adz_traject")
        m.def_function[py_adz_interp_traj_uv]("adz_interp_traj_uv")
        # Phase 3: 3D Elliptic Helmholtz solver (SOL)
        m.def_function[py_matvec_p_periodic]("matvec_p_periodic")
        m.def_function[py_thomas_batch_y]("thomas_batch_y")
        # Phase 4.1-4.3: FISL-P dynamical core (RHS, PRE, NLI, BAC)
        m.def_function[py_fislp_rhs]("fislp_rhs")
        m.def_function[py_fislp_pre]("fislp_pre")
        m.def_function[py_fislp_nli]("fislp_nli")
        m.def_function[py_fislp_bac]("fislp_bac")
        # Phase 4.4: Horizontal diffusion & vertical sponge (HZD)
        m.def_function[py_hzd_del2_periodic]("hzd_del2_periodic")
        m.def_function[py_hzd_del2n_periodic]("hzd_del2n_periodic")
        m.def_function[py_vspng_apply]("vspng_apply")
        # Phase 5.1: Yin-Yang pilot exchange & wind rotation (YYG)
        m.def_function[py_yyg_exchange_scalar]("yyg_exchange_scalar")
        m.def_function[py_yyg_exchange_vector_uv]("yyg_exchange_vector_uv")
        m.def_function[py_yyg_blend_scalar]("yyg_blend_scalar")
        # Phase 6.1-6.2: FISL-H height metrics & 15-point implicit stencil
        m.def_function[py_matvec_hlt_15pt_periodic]("matvec_hlt_15pt_periodic")
        m.def_function[py_fislh_vertical_metrics]("fislh_vertical_metrics")
        # Phase 7.2: GEM-MACH 3.2 column chemistry & vertical diffusion
        m.def_function[py_mach_vert_diff_tridiag]("mach_vert_diff_tridiag")
        m.def_function[py_mach_adom2kpp_ros2]("mach_adom2kpp_ros2")
        m.def_function[py_mach_cam2bins_step]("mach_cam2bins_step")
        # Stage 3: MAX 26.7 GPU kernels
        m.def_function[py_gpu_available]("gpu_available")
        m.def_function[py_gpu_diag_fip_fislp]("gpu_diag_fip_fislp")
        m.def_function[py_gpu_diag_mu_fislp]("gpu_diag_mu_fislp")
        m.def_function[py_gpu_tricubic_batched_3d]("gpu_tricubic_batched_3d")
        m.def_function[py_gpu_matvec_p_periodic]("gpu_matvec_p_periodic")
        m.def_function[py_gpu_matvec_hlt_15pt_periodic]("gpu_matvec_hlt_15pt_periodic")
        m.def_function[py_gpu_hzd_del2n_periodic]("gpu_hzd_del2n_periodic")
        m.def_function[py_gpu_fislp_rhs]("gpu_fislp_rhs")
        m.def_function[py_gpu_fislp_pre]("gpu_fislp_pre")
        m.def_function[py_gpu_fislp_bac]("gpu_fislp_bac")
        return m.finalize()
    except e:
        abort(String("Failed to initialize gem_mojo_kernels: ", e))
