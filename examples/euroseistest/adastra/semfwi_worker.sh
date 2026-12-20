#!/bin/bash
# Native semfwi worker of ArmoniK on an MI250 node (WORKER_IMAGE=native, WORKER_CMD=this script, see campaign.sh).
# Compute <i> of the node (from the path of its socket, .../compute<i>/sock/...) gets GPUS_PER_WORKER (default 1) of
# the 8 GCDs; its SEM3D runs are srun steps on this node, rank k on the k-th of them (gcd.sh).
A=$(dirname $(readlink -f $0))
i=$(echo "$ComputePlane__WorkerChannel__Address" | sed -n 's|.*/compute0*\([0-9][0-9]*\)/sock/.*|\1|p')
g=${GPUS_PER_WORKER:-1}
first=$(( (i - 1) * g % 8 ))
type module > /dev/null 2>&1 || source $LMOD_PKG/init/bash
export KIND=${KIND:-gpu}
source $A/env.sh
export SEMFWI_SCRATCH=$SCRATCH/semfwi/worker/$SLURM_JOB_ID/$(hostname)
mkdir -p $SEMFWI_SCRATCH
if [ $KIND = gpu ]; then
  export GCD_LIST=$(seq -s, $first $((first + g - 1)))
  export SEMFWI_MPIRUN="srun --overlap -N 1 -n {n} -w $(hostname) --cpus-per-task=1 $A/gcd.sh"
else
  export SEMFWI_MPIRUN="srun --overlap -N 1 -n {n} -w $(hostname) --cpus-per-task=1"
fi
echo "semfwi worker $i on $(hostname): GCDs ${GCD_LIST:-none}, SEM3D_BIN=$SEM3D_BIN"
exec python -u -m semfwi.armonik_worker
