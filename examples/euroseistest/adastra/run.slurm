#!/bin/bash
# EUROSEISTEST 3-D on Adastra: one command of run_e2vp3d.py, every simulation on every core of the allocated nodes, one
# after the other. From the root of the sem3d-fwi clone, E2VP2_DIR and SBATCH_ACCOUNT exported (README.md):
#   sbatch --nodes=1 --time=01:00:00 examples/euroseistest/adastra/run.slurm gradcheck --fmax 0.5 --h 1e-2 -0.01
# RANKS (exported): ranks of each simulation, by default 192 per node, the physical cores of a GENOA node.
#SBATCH --job-name=e2vp3d
#SBATCH --constraint=GENOA
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

: "${E2VP2_DIR:?export E2VP2_DIR (the E2VP2-MODEL directory)}"
export SEMFWI_SRC=$PWD
source examples/euroseistest/adastra/env.sh || exit 1
cd examples/euroseistest || exit 1
python -u run_e2vp3d.py "$@" --nprocs "${RANKS:-$((192 * SLURM_JOB_NUM_NODES))}"
