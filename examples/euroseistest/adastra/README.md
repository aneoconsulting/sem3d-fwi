# EUROSEISTEST 3-D on Adastra

On the MI250 nodes of Adastra (CINES): 4 MI250X per node, each two GCDs, so 8 GPUs as Slurm and ROCm see them. SEM3D runs
on them with OpenACC (Cray Fortran), one MPI rank per GCD. What has run (20 December 2026):

| Check | Result |
|---|---|
| Gradient at 0.5 Hz, bedrock (`interface`), 1 earthquake, 4 ranks | adjoint -2.022360e-12, centered difference -2.022270e-12, relative gap 4.44e-5, on GPU and on CPU: the numbers of the gfortran build of the reference machine |
| Time of that check (4 simulations of 3462 steps) | 50 s on 4 GCDs, 8 min 12 s on 4 CPU cores |
| Synthetic campaign on ArmoniK (`examples/synth`, 4 members, selection, renewal, vote, query, `--explore 1`), 8 workers of 1 GCD | the J, selections, vote and query of the same campaign on the reference machine; 7 min 48 s against 23 min |
| ArmoniK per task (median) | 0.01 s waiting, 0.01 s fetching the inputs, 28 to 55 s of computation per evaluation |

Nothing else has run: the runs at the end are the next ones.

## Setup

The account goes in the `sbatch` command (`-A`), never in the repository. `$WORK`, `$SCRATCH` and `$WORK_SHARED` are those of
the project.

```bash
export E2VP2_DIR=$WORK/data/E2VP2-MODEL           # licence unknown: chmod 700, not in $WORK_SHARED, not in the repository
git clone -b adjoint https://github.com/aneojgurhem/SEM $WORK/SEM
git clone -b euroseistest https://github.com/aneoconsulting/sem3d-fwi $WORK/sem3d-fwi && cd $WORK/sem3d-fwi
A=examples/euroseistest/adastra
module load python/3.12.1 && python -m venv $WORK/venvs/semfwi
source $A/env.sh && pip install numpy h5py scipy pytest pillow matplotlib armonik && pip install -e .
$A/build_sem3d.sh gpu && $A/build_sem3d.sh cpu   # $WORK/install/sem3d-adjoint-{gpu,cpu}, about 10 min each
(cd examples/euroseistest && python run_e2vp3d.py prepare)   # basin.npz
```

`env.sh` loads the modules of the CINES GPU build of SEM3D and uses its parallel HDF5 (`HDF5_ROOT`, in `$WORK_SHARED`).
Copy `bedrock_f1_t24.npz` and `bedrock_f1_t24_mean.npz` to `$SEMFWI_RUNS/e2vp3d` (derived from simulations, not in the
repository). A negative value after `--h` is written `-0.01`: argparse takes `-1e-2` for an option.

What SEM3D needed on Adastra, all in the branch `adjoint` or in these scripts:

- the fixes of the CINES build to compile with Cray Fortran (`optims.h`, `loops.h`, `solid_fluid_coupling.f90`,
  `calcul_forces_int_pml_acc.inc`);
- `strain_output.F90` at `-O1` with Cray Fortran (`SEM3D/CMakeLists.txt`): at `-O2` the forward simulation of a gradient
  faults at its first step, on CPU (segmentation fault) and on GPU (memory access fault); the cause is not known;
- its OpenACC kernels take the arrays of the domain, not the domain: Cray did not find the derived type on the GPU;
- `MPICH_GPU_SUPPORT_ENABLED=1` (`env.sh`): SEM3D sends device buffers through MPI;
- `gcd.sh`: SEM3D does not choose a GPU per rank, so every rank was on GCD 0;
- `OPT_VEC=32` and `OPT_MIN_GLL_OPT=3` on GPU (`build_sem3d.sh`), the setting of the H100 build of Jean Zay.

## Runs, one command

`run.slurm` runs one command of `run_e2vp3d.py` on a node, its simulations one after the other, each on `RANKS` GCDs
(default 4). From the root of the clone:

```bash
sbatch -A <project> examples/euroseistest/adastra/run.slurm gradcheck --fmax 0.5 --param interface --bedrock f1_t24 --nsources 1 --h 1e-2 -0.01
KIND=cpu sbatch -A <project> examples/euroseistest/adastra/run.slurm gradcheck ...   # the same on the CPU build
```

## Campaigns on ArmoniK

`campaign.sh` deploys ArmoniK in the job (ArmoniK.Infra, `singularity/`), the control plane, the database and the queue on
the node, and native semfwi workers (`semfwi_worker.sh`, no container): one per simulation running at a time, with as many
GCDs as the simulation has ranks, so that the 8 GCDs work (8 workers for `synth`, 2 of 4 GCDs for `e2vp3d`). The agent
runs natively too: its container could not bind its sockets on Adastra. From the deployment directory of ArmoniK.Infra:

```bash
export AGENT_NATIVE=$WORK_SHARED/install/armonik-core/0.42.0-native.sha.ef458bfa
export ARMONIK_VERSION=0.42.1-featbroker.248.sha.e4dc5894
sbatch -A <project> -C MI250 -N 1 --time=00:30:00 --export=ALL,CLIENT_MINUTES=22 adastra.slurm.sh \
  $WORK/sem3d-fwi/examples/euroseistest/adastra/campaign.sh synth --members 4 --niter 1 --elite 0.5 --more 1 --renew 2 --explore 1 --query
```

The client log and `timings_<job>.csv` (each task: waiting, fetching, run, storing; `ak_timings.py`) go to
`$SCRATCH/semfwi/out`. `--store DIR` puts the mesh, problems, inputs and data in files of `DIR` that every worker reads,
instead of data of the graph: the same J, and no gain measured at the size of `synth`.

## Next runs

None of these has run on Adastra; the lines "At 0.5 Hz" are results of the reference machine.

1. The gradient at 2 Hz (71 % wrong for K before the damping of the PMLs was frozen on the start model). Nothing is
   inverted above 1 Hz before this passes (1 % on the centered difference). The forward simulation writes its
   displacement every 0.02 s: about 64 times the points of 0.5 Hz, several hundred GB on `$SCRATCH`, deleted after each
   gradient. The ranks a simulation at 2 Hz needs on the GCDs (64 GB each) is to find.

   ```bash
   sbatch -A <project> --time=12:00:00 $RUN gradcheck --fmax 2 --bedrock f1_t24 --nsources 1 --h 1e-3 -0.001
   ```

2. The convergence with the mesh at 0.75 and 1 Hz, on 8-node then 27-node elements, every run with the PMLs of the
   reference (4 elements), then the current PMLs (3 elements); `compare` on a login node once they are done.

   ```bash
   for f in 0.75 1; do
     sbatch -A <project> --time=04:00:00 $RUN forward --fmax $f --npml 4 --ngll 7
     sbatch -A <project> $RUN forward --fmax $f --npml 4
     sbatch -A <project> $RUN forward --fmax $f --npml 4 --hex27
     sbatch -A <project> $RUN forward --fmax $f --npml 3
   done
   for f in 0.75 1; do
     (cd examples/euroseistest && python run_e2vp3d.py compare --ref f${f}_npml4_g7 --tags f${f}_npml4 f${f}_npml4_h27 f${f}_npml3)
   done
   ```

   At 0.5 Hz: 0.67 % on all the traces and 2.2 % at the worst station for the current mesh, the same with 27 nodes.

3. The PMLs and the simulated time at 1 then 2 Hz, over 24 s: 2, 3, 4 and 6 elements. `compare` splits the traces at
   12 s: before, the error of each PML against the widest; after, whether it grows (`late_peak` above 1).

   ```bash
   for f in 1 2; do
     for n in 2 3 4 6; do sbatch -A <project> --time=06:00:00 $RUN forward --fmax $f --time 24 --npml $n; done
   done
   for f in 1 2; do
     (cd examples/euroseistest && python run_e2vp3d.py compare --ref f${f}_t24_npml6 --tags f${f}_t24 f${f}_t24_npml3 f${f}_t24_npml4)
   done
   ```

   At 0.5 Hz: 0.3 % of the energy after 12 s, and 3 elements of PML at 0.39 % of 4.

4. The campaigns of the bedrock on ArmoniK, with the data on another mesh (`--data-nsed 5 --data-hex27`), then on finer
   meshes than the reference machine allows.

Above, `RUN=examples/euroseistest/adastra/run.slurm`. A campaign does not resume after the time limit: the first runs tell
how many iterations fit.
