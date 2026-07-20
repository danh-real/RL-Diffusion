#!/bin/bash -l

# usage: ./train.sh [CONFIG_FILE] [PORT]
# example: ./train.sh normal_lora.yaml 41353

CONFIG_FILE=${1:-"lora_full_grpo.yaml"}
PORT=${2:-41353}

export XFL_CONFIG=./config/${CONFIG_FILE}
echo "Using config: $XFL_CONFIG"
export TOKENIZERS_PARALLELISM=true
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=0,1,2,3
# Reduces allocator fragmentation -- full_grpo's rollout/recompute passes cycle through many
# different-sized activation tensors per step, and the policy GPU already runs close to full
# (frozen transformer+T5 alone is ~34GB of the 47.5GB card). See PyTorch's own suggestion in the
# "reserved but unallocated" OOM message.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# # Debugging variable
# export NCCL_DEBUG=INFO
# export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# export TORCH_DISTRIBUTED_DEBUG=DETAIL

accelerate launch --num_processes 3 --main_process_port ${PORT} -m src.train.train_moe