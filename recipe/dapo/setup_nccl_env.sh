#!/bin/bash
# This script sets up NCCL environment variables for distributed training
# It should be sourced or run on both nodes

# NCCL Configuration for AWS Libfabric
export TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib.real
export NCCL_NET="AWS Libfabric"
export NCCL_IB_DISABLE=0
export NCCL_PLUGIN_P2P=1
export NCCL_CROSS_NIC=1
export NCCL_SOCKET_IFNAME=hsn
export NCCL_NET_GDR_LEVEL=5
export NCCL_P2P_DISABLE=0
export NCCL_DEBUG=INFO

# Add libfabric library paths
export LD_LIBRARY_PATH="/usr/lib64:${LD_LIBRARY_PATH}"

echo "NCCL environment configured:"
echo "NCCL_NET=$NCCL_NET"
echo "NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME"
echo "TRITON_LIBCUDA_PATH=$TRITON_LIBCUDA_PATH"
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"