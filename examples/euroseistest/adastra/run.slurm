#!/bin/bash
# EUROSEISTEST 3-D on an MI250 node of Adastra: one command of run_e2vp3d.py, its simulations one after the other,
# each on RANKS GCDs (default 4, one rank per GCD; --nprocs other than 4 is part of the names of the runs).
#   sbatch -A <project> examples/euroseistest/adastra/run.slurm gradcheck --fmax 0.5 --param interface --bedrock f1_t24 --nsources 1 --h 1e-2 -0.01
# KIND=cpu: the CPU build, RANKS ranks on the cores. From the root of the clone, E2VP2_DIR exported (README.md).
#SBATCH --job-name=e2vp3d
#SBATCH --constraint=MI250
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
: "${E2VP2_DIR:?export E2VP2_DIR (the E2VP2-MODEL directory)}"
A=$PWD/examples/euroseistest/adastra
export SEMFWI_SRC=$PWD KIND=${KIND:-gpu}
source $A/env.sh
if [ $KIND = gpu ]; then
  export SEMFWI_MPIRUN="srun --overlap -N 1 -n {n} --cpus-per-task=8 $A/gcd.sh"
else
  export SEMFWI_MPIRUN="srun --overlap -N 1 -n {n} --cpus-per-task=1"
fi
cd examples/euroseistest || exit 1
python -u run_e2vp3d.py "$@" ${RANKS:+--nprocs $RANKS}
