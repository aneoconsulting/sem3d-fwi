# EUROSEISTEST 3-D on Adastra

**Nothing here has run on Adastra yet.** The Slurm syntax is that of the CINES documentation
(<https://dci.dci-gitlab.cines.fr/webextranet/user_support/index.html>): `--constraint=GENOA`, 192 physical cores per
node, 24 h at most, no `--qos` (the site chooses it). The lines marked CHANGE_ME in `env.sh` are to confirm on site.

## Setup

```bash
export SBATCH_ACCOUNT=...                        # never in the repository
export E2VP2_DIR=$WORKDIR/data/E2VP2-MODEL       # licence unknown: not in a shared directory, not in the repository
git clone -b adjoint https://github.com/aneojgurhem/SEM $WORKDIR/SEM
git clone -b euroseistest https://github.com/aneoconsulting/sem3d-fwi $WORKDIR/sem3d-fwi && cd $WORKDIR/sem3d-fwi
# modules of env.sh, then the Python environment and SEM3D for ngll = 5
python -m venv $WORKDIR/venvs/semfwi && source examples/euroseistest/adastra/env.sh
pip install numpy h5py pytest pillow
cmake -S $WORKDIR/SEM -B $WORKDIR/build/sem3d-adjoint-ngll5 -DCMAKE_BUILD_TYPE=Release -DOPT_VEC=8 -DOPT_MPI=ON \
      -DCMAKE_Fortran_FLAGS=-march=znver4 -DCMAKE_C_FLAGS=-march=znver4 -DCMAKE_Fortran_COMPILER=ftn \
      -DCMAKE_C_COMPILER=cc -DCMAKE_CXX_COMPILER=CC -DCMAKE_INSTALL_PREFIX=$WORKDIR/install/sem3d-adjoint-ngll5
cmake --build $WORKDIR/build/sem3d-adjoint-ngll5 -j 4 && cmake --install $WORKDIR/build/sem3d-adjoint-ngll5
(cd examples/euroseistest && python run_e2vp3d.py prepare)   # basin.npz
```

Copy `bedrock_f1_t24.npz` and `bedrock_f1_t24_mean.npz` to `$SEMFWI_RUNS/e2vp3d` (derived from simulations, not in the
repository). A negative value after `--h` is written `-0.001`: argparse takes `-1e-3` for an option.

## Runs, in this order

Below, `RUN=examples/euroseistest/adastra/run.slurm`.

1. The machine gives the results of the reference one: the gradient at 0.5 Hz, adjoint against centered difference
   4.2e-3 for K and for G (3 earthquakes, the 1-D start). Few elements: 48 ranks.

   ```bash
   RANKS=48 sbatch --nodes=1 --time=01:00:00 $RUN gradcheck --fmax 0.5 --h 1e-2 -0.01
   ```

2. The gradient at 2 Hz, 71 % wrong for K before the damping of the PMLs was frozen on the start model
   (`model.write_pml_materials`), which explained the error at 0.5 Hz; whether it explains this one is what the check tells.
   Nothing is inverted above 1 Hz before this passes (1 % on the centered difference).
   The forward simulation writes its displacement every 0.02 s: 11 GB per earthquake at 0.5 Hz, about 64 times the points
   at 2 Hz, so several hundred GB on `$SCRATCHDIR`, deleted after each gradient.

   ```bash
   sbatch --nodes=1 --time=12:00:00 $RUN gradcheck --fmax 2 --bedrock f1_t24 --nsources 1 --h 1e-3 -0.001
   ```

3. The convergence with the mesh at 0.75 and 1 Hz (7 GLL at 0.75 Hz did not fit in 7.6 GB), on 8-node then 27-node
   elements: every run with the PMLs of the reference (4 elements), so that the difference is that of the mesh alone,
   then the current PMLs (3 elements).

   ```bash
   for f in 0.75 1; do
     sbatch --nodes=1 --time=04:00:00 $RUN forward --fmax $f --npml 4 --ngll 7
     sbatch --nodes=1 --time=01:00:00 $RUN forward --fmax $f --npml 4
     sbatch --nodes=1 --time=01:00:00 $RUN forward --fmax $f --npml 4 --hex27
     sbatch --nodes=1 --time=01:00:00 $RUN forward --fmax $f --npml 3
   done
   # once they are done, source env.sh, then (a few seconds, on a login node)
   for f in 0.75 1; do
     (cd examples/euroseistest && python run_e2vp3d.py compare --ref f${f}_npml4_g7 --tags f${f}_npml4 f${f}_npml4_h27 f${f}_npml3)
   done
   ```

   At 0.5 Hz: 0.67 % on all the traces and 2.2 % at the worst station for the current mesh, the same with 27 nodes.

3b. The PMLs and the simulated time at 1 then 2 Hz, over 24 s: 2, 3, 4 and 6 elements (the width of an element is
   125 m / fmax, so a number of elements is the same width in wavelengths at every frequency). `compare` splits the
   traces at 12 s: before, the error of each PML against the widest; after, whether it grows (`late_peak` above 1:
   in November the widest PMLs grew after 14 s at 2 Hz); `late_energy` is the part of the energy after 12 s.

   ```bash
   for f in 1 2; do
     for n in 2 3 4 6; do sbatch --nodes=1 --time=06:00:00 $RUN forward --fmax $f --time 24 --npml $n; done
   done
   for f in 1 2; do
     (cd examples/euroseistest && python run_e2vp3d.py compare --ref f${f}_t24_npml6 --tags f${f}_t24 f${f}_t24_npml3 f${f}_t24_npml4)
   done
   ```

   At 0.5 Hz: 0.3 % of the energy after 12 s, and 3 elements of PML at 0.39 % of 4.


4. The same inversion on 27-node elements and on the GLL parameter grid, at 0.5 Hz:

   ```bash
   C="campaign --fmax 0.5 --param interface --bedrocks f1_t24 f1_t24_mean --pmls 3,10 --nsources 3 --iters 10"
   RANKS=48 sbatch --nodes=1 --time=12:00:00 $RUN $C
   RANKS=48 sbatch --nodes=1 --time=12:00:00 $RUN $C --hex27
   RANKS=48 sbatch --nodes=1 --time=12:00:00 $RUN $C --grid gll --top-split 2
   ```

5. The campaign with a selection of the best members, new ones started around them, another step tried at each iteration
   and a query on the next earthquake to add:

   ```bash
   RANKS=48 sbatch --nodes=1 --time=24:00:00 $RUN $C --iters 4 --elite 0.5 --more 6 --renew 2 --explore 1 --query 3
   ```

A campaign does not resume after the time limit: the first runs tell how many iterations fit. `--graph local` runs its
simulations one after the other; several at once on a node, or ArmoniK, come after these checks.
