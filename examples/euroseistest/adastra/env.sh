# Environment of sem3d-fwi on Adastra (CINES), GENOA nodes. CHANGE_ME: to confirm on site with `module avail`
# (same MPI and HDF5 to build SEM3D and to run it; GCC 13.2 or later for GENOA, says the CINES documentation).
module purge
module load cpe/24.07 craype-x86-genoa PrgEnv-gnu
module load cray-hdf5-parallel cray-python   # CHANGE_ME: names not checked
export SEMFWI_SRC=${SEMFWI_SRC:-$WORKDIR/sem3d-fwi}                # this repository
export SEM3D_BIN=${E2VP_SEM3D_BIN:-$WORKDIR/install/sem3d-adjoint-ngll5/bin}  # sem3d.exe and mesher, branch adjoint of SEM
export SEMFWI_RUNS=${SEMFWI_RUNS:-$SCRATCHDIR/semfwi-runs}         # large files; $SCRATCHDIR is purged after 30 days
export PYTHONPATH=$SEMFWI_SRC
export SEMFWI_MPIRUN="srun -n {n} --cpus-per-task=1 --threads-per-core=1"
source "$WORKDIR/venvs/semfwi/bin/activate"                        # numpy, h5py, pillow
