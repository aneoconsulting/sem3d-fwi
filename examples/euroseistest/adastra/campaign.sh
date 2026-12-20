#!/bin/bash
# A campaign of semfwi on an ArmoniK deployed in the job (ArmoniK.Infra, singularity/, native semfwi workers).
# From the deployment directory of ArmoniK.Infra, E2VP2_DIR exported for e2vp3d:
#   sbatch -A <project> -C MI250 -N 1 --time=01:00:00 adastra.slurm.sh $SEMFWI_SRC/examples/euroseistest/adastra/campaign.sh <script> <args>
# <script>: synth (examples/synth/run_campaign.py) or e2vp3d (examples/euroseistest/run_e2vp3d.py campaign).
# On GPU every GCD of the node works: a worker per simulation running at a time, each with as many GCDs as the
# simulation has MPI ranks (--nprocs: 1 for synth, 4 by default for e2vp3d), so 8 / ranks workers.
# KIND=cpu: NUM_COMPUTE_FIRST workers (default 8). CLIENT_MINUTES: the client stops after that many minutes
# (default 20), before the end of the job, so that the timings of the tasks are kept. OUT: where the client log and
# the timings go (default $SCRATCH/semfwi/out).
A=${SEMFWI_SRC:-$WORK/sem3d-fwi}/examples/euroseistest/adastra
export WORKER_IMAGE=native WORKER_CMD=$A/semfwi_worker.sh KIND=${KIND:-gpu}
ranks=1
[ "$1" = e2vp3d ] && ranks=4
prev=; for a in "$@"; do [ "$prev" = --nprocs ] && ranks=$a; prev=$a; done
if [ $KIND = gpu ]; then
  [ $(( 8 % ranks )) = 0 ] || { echo "--nprocs $ranks does not divide the 8 GCDs of the node"; exit 1; }
  export GPUS_PER_WORKER=$ranks NUM_COMPUTE_FIRST=$(( 8 / ranks ))
else
  export NUM_COMPUTE_FIRST=${NUM_COMPUTE_FIRST:-8}
fi
source singularity/deploy.slurm.sh
set +x
which=$1; shift
source $A/env.sh
export ARMONIK_ENDPOINT=http://localhost:1080
# the client simulates the data before the graph starts (the workers wait): rank k on GCD k
if [ $KIND = gpu ]; then
  export SEMFWI_MPIRUN="srun --overlap -N 1 -n {n} -w $(hostname) --cpus-per-task=1 $A/gcd.sh"
else
  export SEMFWI_MPIRUN="srun --overlap -N 1 -n {n} -w $(hostname) --cpus-per-task=1"
fi
case $which in
  synth) script=$SEMFWI_SRC/examples/synth/run_campaign.py ;;
  e2vp3d) script="$SEMFWI_SRC/examples/euroseistest/run_e2vp3d.py campaign" ;;
  *) echo "synth or e2vp3d, not $which"; exit 1 ;;
esac
OUT=${OUT:-$SCRATCH/semfwi/out}; mkdir -p $OUT
echo "$(date +%T) client: $script $* (KIND=$KIND, $NUM_COMPUTE_FIRST workers of ${GPUS_PER_WORKER:-0} GCDs)"
start=$SECONDS
timeout $(( ${CLIENT_MINUTES:-20} * 60 )) python -u $script --graph armonik "$@" > $OUT/client_$SLURM_JOB_ID.log 2>&1
rc=$?
echo "$(date +%T) client exit=$rc after $((SECONDS - start)) s"
tail -30 $OUT/client_$SLURM_JOB_ID.log
python $A/ak_timings.py $OUT/timings_$SLURM_JOB_ID.csv
exit $rc
