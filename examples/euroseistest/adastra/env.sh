# Environment of sem3d-fwi on the MI250 nodes of Adastra (CINES): SEM3D modules (those of the CINES GPU build of
# SEM3D), the Python venv, and the SEM3D build: KIND=gpu (default) or cpu, SEM3D_SUFFIX for another build.
# Before: E2VP2_DIR, the E2VP2-MODEL directory (licence unknown: in a directory only its owner reads).
module purge > /dev/null 2>&1
module load cpe/25.09 PrgEnv-cray craype-accel-amd-gfx90a craype-x86-trento cmake rocm develop zlib/1.3.2 > /dev/null 2>&1
module load python/3.12.1 > /dev/null 2>&1
# parallel HDF5 1.14 built with these modules (the one of the CINES build, in the shared directory of the project)
export HDF5_ROOT=${HDF5_ROOT:-$WORK_SHARED/hdf5_install/linux-zen3/hdf5-1.14.6-jxqx}
export CMAKE_PREFIX_PATH=$HDF5_ROOT:${CMAKE_PREFIX_PATH:-}
export LD_LIBRARY_PATH=$HDF5_ROOT/lib:${LD_LIBRARY_PATH:-}
export CRAY_ACCEL_TARGETS=gfx90a
export SEMFWI_SRC=${SEMFWI_SRC:-$WORK/sem3d-fwi}
export SEM3D_BIN=$WORK/install/sem3d-adjoint-${KIND:-gpu}${SEM3D_SUFFIX:-}/bin
export SEMFWI_RUNS=${SEMFWI_RUNS:-$SCRATCH/semfwi/runs}
export PYTHONPATH=$SEMFWI_SRC
[ -f $WORK/venvs/semfwi/bin/activate ] && source $WORK/venvs/semfwi/bin/activate
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY   # ArmoniK's client on localhost
# SEM3D sends device buffers through MPI (host_data use_device in algo_comm.f90): GPU-aware Cray MPICH, else
# MPI_Waitall fails at the first exchange
[ "${KIND:-gpu}" = gpu ] && export MPICH_GPU_SUPPORT_ENABLED=1
ulimit -s unlimited
