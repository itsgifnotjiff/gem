# Fortran GEM Golden Fixture Dumper (`gem_val_dump.F90`)

Use this standalone Fortran 2008 module on your Linux HPC build of GEM 5.2 to export
single-PE (or gathered) golden tensors at any stage of `tstpdyn.F90`, `fislh_tstpdyn.F90`,
or `itf_phy_step.F90`.

## Example Call Site in `src/gemdyn/src/base/tstpdyn.F90`

Right after `call fislp_rhs(...)` on `Step_kount == 1`:

```fortran
use gem_val_dump_mod
...
if (Step_kount == 1 .and. F_icn == 1) then
   call gem_val_dump_3d_r4('golden_rhs', 'orhsu', orhsu(1:l_ni, 1:l_nj, 1:l_nk))
   call gem_val_dump_3d_r4('golden_rhs', 'orhsv', orhsv(1:l_ni, 1:l_nj, 1:l_nk))
   call gem_val_dump_3d_r4('golden_rhs', 'orhsc', orhsc(1:l_ni, 1:l_nj, 1:l_nk))
   call gem_val_dump_3d_r4('golden_rhs', 'orhst', orhst(1:l_ni, 1:l_nj, 1:l_nk))
   call gem_val_dump_3d_r4('golden_rhs', 'orhsf', orhsf(1:l_ni, 1:l_nj, 1:l_nk))
   call gem_val_dump_2d_r8('golden_rhs', 'geomh_area_mask_8', geomh_area_mask_8(1:l_ni, 1:l_nj))

   call gem_val_write_manifest_start(u, 'golden_rhs', 'RHS', trim(Dynamics_Kernel_S), &
        Dynamics_hydro_L, Grd_yinyang_L, l_ni, l_nj, l_nk, 0, 0, Cstv_dt_8, Step_kount)
   call gem_val_write_manifest_tensor(u, 'orhsu', [l_nk, l_nj, l_ni], 'float32', 'U', .false.)
   call gem_val_write_manifest_tensor(u, 'orhsv', [l_nk, l_nj, l_ni], 'float32', 'V', .false.)
   call gem_val_write_manifest_tensor(u, 'orhsc', [l_nk, l_nj, l_ni], 'float32', 'M', .false.)
   call gem_val_write_manifest_tensor(u, 'orhst', [l_nk, l_nj, l_ni], 'float32', 'T', .false.)
   call gem_val_write_manifest_tensor(u, 'orhsf', [l_nk, l_nj, l_ni], 'float32', 'T', .false.)
   call gem_val_write_manifest_tensor(u, 'geomh_area_mask_8', [l_nj, l_ni], 'float64', 'S', .true.)
   call gem_val_write_manifest_end(u)
end if
```

Then verify any Mojo candidate output against it with:

```bash
pixi run gem-val verify --golden golden_rhs --candidate mojo_rhs --out reports/rhs_parity
```
