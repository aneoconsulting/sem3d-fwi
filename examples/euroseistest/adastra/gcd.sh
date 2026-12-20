#!/bin/bash
# One GCD (half of an MI250) per rank of an srun step: SEM3D never calls acc_set_device_num, so every rank would use
# device 0. Rank SLURM_LOCALID sees only entry SLURM_LOCALID of GCD_LIST (comma-separated, default 0,...,7).
IFS=, read -ra gcds <<< "${GCD_LIST:-0,1,2,3,4,5,6,7}"
# more ranks than GCDs would put the extra ones on every GCD
[ $SLURM_LOCALID -lt ${#gcds[@]} ] || { echo "rank $SLURM_LOCALID: only ${#gcds[@]} GCDs (${GCD_LIST})" >&2; exit 1; }
export ROCR_VISIBLE_DEVICES=${gcds[$SLURM_LOCALID]}
exec "$@"
