#!/usr/bin/env bash
# File: run_dapo_distributed.sh
set -euo pipefail

############################################
# Tunables (edit if paths differ on your box)
############################################
# Nodefile (one hostname per line)
NODEFILE="${NODEFILE:-$HOME/hostname.txt}"

# Repo dir that contains your appended script 
REPO_DIR="${REPO_DIR:-/work/nvme/begd/mtian8/verl/recipe/dapo}"

# Your container image
SIF_IMAGE="${SIF_IMAGE:-/work/nvme/begd/mtian8/verl/recipe/dapo/container/vllm_nccl.sif}"

# The appended script to run inside the container
APPENDED_SCRIPT="${APPENDED_SCRIPT:-${REPO_DIR}/test_dapo_7b_math.sh}"

# Optional CUDA/Triton settings
TRITON_LIBCUDA_PATH_DEFAULT="/usr/local/cuda/compat/lib.real"
MASTER_PORT_DEFAULT="29500"

############################################
# Discover nodes and ranks (robust matching)
############################################
mapfile -t nodes_array < <(grep -v '^[[:space:]]*$' "$NODEFILE")
if [[ ${#nodes_array[@]} -eq 0 ]]; then
  echo "ERROR: No nodes in $NODEFILE"
  exit 1
fi

local_hostname="$(hostname -s)"
NODEID=""
for i in "${!nodes_array[@]}"; do
  short="${nodes_array[$i]%%.*}"   # compare short hostnames
  if [[ "$short" == "$local_hostname" ]]; then
    NODEID="$i"
    break
  fi
done

if [[ -z "$NODEID" ]]; then
  echo "ERROR: NODEID not found (hostname '$local_hostname' not in $NODEFILE?)"
  exit 1
fi

NNODES=${#nodes_array[@]}
GPUS_PER_NODE=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d '[:space:]')

HEAD_NODE_HOST="${nodes_array[0]}"
MASTER_ADDR="$HEAD_NODE_HOST"
MASTER_PORT="${MASTER_PORT:-$MASTER_PORT_DEFAULT}"

WORLD_SIZE=$((NNODES * GPUS_PER_NODE))

# Provide multiple naming conventions for downstream tools
export HEAD_NODE_IP="$HEAD_NODE_HOST"
export MASTER_ADDR MASTER_PORT
export NNODES GPUS_PER_NODE WORLD_SIZE
export NODE_RANK="$NODEID" RANK="$NODEID"
export SLURM_NNODES="$NNODES" SLURM_GPUS_PER_NODE="$GPUS_PER_NODE"
export NGPUS_PER_NODE="$GPUS_PER_NODE"             # what your appended script reads
export TRITON_LIBCUDA_PATH="${TRITON_LIBCUDA_PATH:-$TRITON_LIBCUDA_PATH_DEFAULT}"

############################################
# Sanity checks
############################################
[[ -f "$SIF_IMAGE" ]] || { echo "ERROR: Missing apptainer image: $SIF_IMAGE"; exit 1; }
[[ -d "$REPO_DIR"  ]] || { echo "ERROR: Missing repo dir: $REPO_DIR"; exit 1; }
[[ -f "$APPENDED_SCRIPT" ]] || { echo "ERROR: Missing appended script: $APPENDED_SCRIPT"; exit 1; }

echo "== DAPO launcher =="
echo " Rank: $NODEID / $NNODES"
echo " GPUs per node: $GPUS_PER_NODE  (WORLD_SIZE=$WORLD_SIZE)"
echo " Master: $MASTER_ADDR:$MASTER_PORT"
echo " Image: $SIF_IMAGE"
echo " Workdir: $REPO_DIR"
echo " Script: $APPENDED_SCRIPT"
echo

############################################
# Run the script inside the container
############################################
# This is equivalent to:
#   apptainer shell --nv ... /path/to.sif
#   cd $REPO_DIR
#   bash $APPENDED_SCRIPT
# but automated/non-interactive via `exec`.
apptainer exec --nv \
  --env NNODES="$NNODES" \
  --env NGPUS_PER_NODE="$GPUS_PER_NODE" \
  --env MASTER_ADDR="$MASTER_ADDR" \
  --env MASTER_PORT="$MASTER_PORT" \
  --env TRITON_LIBCUDA_PATH="$TRITON_LIBCUDA_PATH" \
  --env APPENDED_SCRIPT="$APPENDED_SCRIPT" \
  --bind /projects \
  --bind /work \
  --bind /u/mtian8/local/local_vllm_nccl:/u/mtian8/.local \
  --pwd "$REPO_DIR" \
  "$SIF_IMAGE" /bin/bash -lc 'set -euo pipefail; bash "$APPENDED_SCRIPT"'
