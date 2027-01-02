!------------------------------------------------------------------------------
! gem_val_dump.F90 — Non-intrusive Fortran 2008 golden fixture exporter for GEM
!
! Writes raw little-endian IEEE-754 binary files + manifest.json readable
! directly by validation/gem_val/schema.py (RawFortranBinaryAdapter) with
! zero external dependencies beyond iso_fortran_env.
!
! Fortran writes column-major (ni, nj, nk), which RawFortranBinaryAdapter reads
! zero-copy as C-order (nk, nj, ni).
!------------------------------------------------------------------------------
module gem_val_dump_mod
   use, intrinsic :: iso_fortran_env, only: REAL32, REAL64
   implicit none
   private
   public :: gem_val_dump_1d_r4, gem_val_dump_1d_r8
   public :: gem_val_dump_3d_r4, gem_val_dump_3d_r8, gem_val_dump_2d_r4, gem_val_dump_2d_r8
   public :: gem_val_write_manifest_start, gem_val_write_manifest_tensor, gem_val_write_manifest_end
   public :: gem_val_write_grid_meta

contains

   subroutine gem_val_dump_1d_r4(dir_path, name, arr)
      character(len=*), intent(in) :: dir_path, name
      real(kind=REAL32), intent(in) :: arr(:)
      integer :: u
      open(newunit=u, file=trim(dir_path)//'/'//trim(name)//'.bin', &
           access='stream', form='unformatted', convert='little_endian', &
           status='replace', action='write')
      write(u) arr
      close(u)
   end subroutine gem_val_dump_1d_r4

   subroutine gem_val_dump_1d_r8(dir_path, name, arr)
      character(len=*), intent(in) :: dir_path, name
      real(kind=REAL64), intent(in) :: arr(:)
      integer :: u
      open(newunit=u, file=trim(dir_path)//'/'//trim(name)//'.bin', &
           access='stream', form='unformatted', convert='little_endian', &
           status='replace', action='write')
      write(u) arr
      close(u)
   end subroutine gem_val_dump_1d_r8

   subroutine gem_val_write_grid_meta(dir_path, inv_dx, inv_dy, b_a, tstr)
      character(len=*), intent(in) :: dir_path
      real(kind=REAL64), intent(in) :: inv_dx, inv_dy, b_a, tstr
      integer :: u
      open(newunit=u, file=trim(dir_path)//'/grid_meta.json', &
           status='replace', action='write')
      write(u, '(A)') '{'
      write(u, '(A,ES22.15,A)') '  "inv_dx": ', inv_dx, ','
      write(u, '(A,ES22.15,A)') '  "inv_dy": ', inv_dy, ','
      write(u, '(A,ES22.15,A)') '  "b_a": ', b_a, ','
      write(u, '(A,ES22.15)') '  "tstr": ', tstr
      write(u, '(A)') '}'
      close(u)
   end subroutine gem_val_write_grid_meta

   subroutine gem_val_dump_3d_r4(dir_path, name, arr)
      character(len=*), intent(in) :: dir_path, name
      real(kind=REAL32), intent(in) :: arr(:,:,:)
      integer :: u
      open(newunit=u, file=trim(dir_path)//'/'//trim(name)//'.bin', &
           access='stream', form='unformatted', convert='little_endian', &
           status='replace', action='write')
      write(u) arr
      close(u)
   end subroutine gem_val_dump_3d_r4

   subroutine gem_val_dump_3d_r8(dir_path, name, arr)
      character(len=*), intent(in) :: dir_path, name
      real(kind=REAL64), intent(in) :: arr(:,:,:)
      integer :: u
      open(newunit=u, file=trim(dir_path)//'/'//trim(name)//'.bin', &
           access='stream', form='unformatted', convert='little_endian', &
           status='replace', action='write')
      write(u) arr
      close(u)
   end subroutine gem_val_dump_3d_r8

   subroutine gem_val_dump_2d_r4(dir_path, name, arr)
      character(len=*), intent(in) :: dir_path, name
      real(kind=REAL32), intent(in) :: arr(:,:)
      integer :: u
      open(newunit=u, file=trim(dir_path)//'/'//trim(name)//'.bin', &
           access='stream', form='unformatted', convert='little_endian', &
           status='replace', action='write')
      write(u) arr
      close(u)
   end subroutine gem_val_dump_2d_r4

   subroutine gem_val_dump_2d_r8(dir_path, name, arr)
      character(len=*), intent(in) :: dir_path, name
      real(kind=REAL64), intent(in) :: arr(:,:)
      integer :: u
      open(newunit=u, file=trim(dir_path)//'/'//trim(name)//'.bin', &
           access='stream', form='unformatted', convert='little_endian', &
           status='replace', action='write')
      write(u) arr
      close(u)
   end subroutine gem_val_dump_2d_r8

   subroutine gem_val_write_manifest_start(u, dir_path, stage, kernel, hydro_L, yyg_L, &
                                           ni, nj, nk, halox, haloy, dt, step)
      integer, intent(out) :: u
      character(len=*), intent(in) :: dir_path, stage, kernel
      logical, intent(in) :: hydro_L, yyg_L
      integer, intent(in) :: ni, nj, nk, halox, haloy, step
      real(kind=REAL64), intent(in) :: dt

      open(newunit=u, file=trim(dir_path)//'/manifest.json', &
           status='replace', action='write')
      write(u, '(A)') '{'
      write(u, '(A)') '  "schema_version": "1.0.0",'
      write(u, '(A)') '  "gem_commit": "ea21c260",'
      write(u, '(A,A,A)') '  "kernel": "', trim(kernel), '",'
      write(u, '(A,A,A)') '  "hydrostatic": ', merge('true ', 'false', hydro_L), ','
      write(u, '(A,A,A)') '  "is_yinyang": ', merge('true ', 'false', yyg_L), ','
      write(u, '(A,I0,A)') '  "ni": ', ni, ','
      write(u, '(A,I0,A)') '  "nj": ', nj, ','
      write(u, '(A,I0,A)') '  "nk": ', nk, ','
      write(u, '(A,I0,A)') '  "halox": ', halox, ','
      write(u, '(A,I0,A)') '  "haloy": ', haloy, ','
      write(u, '(A,ES22.15,A)') '  "dt": ', dt, ','
      write(u, '(A,I0,A)') '  "step": ', step, ','
      write(u, '(A,A,A)') '  "stage": "', trim(stage), '",'
      write(u, '(A)') '  "backend": "fortran-gem-5.2",'
      write(u, '(A)') '  "precision_mode": "mixed-f32-f64",'
      write(u, '(A)') '  "tensors": {'
   end subroutine gem_val_write_manifest_start

   subroutine gem_val_write_manifest_tensor(u, name, shape_c_order, dtype_str, staggering, is_last)
      integer, intent(in) :: u
      character(len=*), intent(in) :: name, dtype_str, staggering
      integer, intent(in) :: shape_c_order(:)
      logical, intent(in) :: is_last
      integer :: idx

      write(u, '(A,A,A)') '    "', trim(name), '": {'
      write(u, '(A,A,A)') '      "name": "', trim(name), '",'
      write(u, '(A)', advance='no') '      "shape": ['
      do idx = 1, size(shape_c_order)
         if (idx > 1) write(u, '(A)', advance='no') ', '
         write(u, '(I0)', advance='no') shape_c_order(idx)
      end do
      write(u, '(A)') '],'
      write(u, '(A,A,A)') '      "dtype": "', trim(dtype_str), '",'
      write(u, '(A,A,A)') '      "staggering": "', trim(staggering), '",'
      write(u, '(A,A,A)') '      "filename": "', trim(name), '.bin"'
      if (is_last) then
         write(u, '(A)') '    }'
      else
         write(u, '(A)') '    },'
      end if
   end subroutine gem_val_write_manifest_tensor

   subroutine gem_val_write_manifest_end(u)
      integer, intent(in) :: u
      write(u, '(A)') '  }'
      write(u, '(A)') '}'
      close(u)
   end subroutine gem_val_write_manifest_end

end module gem_val_dump_mod
