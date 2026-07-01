#!/bin/bash
# Mid-training of Qwen2.5-7B: general pretrain text (full loss) + agent trajectories (SFT-style,
# controllable tool-response masking). One ablation arm per run, selected by TOOL_RESPONSE_MASK_RATIO.
#
# Ablation arms (paper 4.2): run this 5 times with RATIO in {1.0, 0.0, 0.3, 0.5, 0.7}
#   1.0 = Full Masking (baseline, observation excluded)   0.0 = No Masking (joint action+observation)
#   0.3 / 0.5 / 0.7 = Partial Masking
#
# Prereqs (run once):
#   1) pip install zstandard
#   2) Build the mixed dataset:
#        python examples/midtrain_tool_mask/prepare_data.py \
#          --dolma-dir /mnt/project/llm/users/yanxu.chen/data/dolma3_dolmino_mix-100B-1025 \
#          --output ./data/midtrain/mix.jsonl --max-docs 2000000 \
#          --agent-data ./data/midtrain/agent_trajectories.jsonl        # optional
#   3) Convert HF checkpoint -> torch_dist (Megatron) for --ref-load (see CONVERT block below).

set -ex
export PYTHONUNBUFFERED=1

# ---------------------------------------------------------------------------- paths
MODEL_DIR=/mnt/project/llm/users/yanxu.chen/model/Qwen2.5-7B
MEGATRON_LM=${MEGATRON_LM:-/mnt/project/llm/users/yanxu.chen/midtrain_tool_mask/Megatron-LM}
DATA=${DATA:-./data/midtrain/mix.jsonl}
REF_LOAD=${REF_LOAD:-${MODEL_DIR}_torch_dist}

# Ablation variable: fraction of <tool_response> content tokens to MASK for agent samples.
TOOL_RESPONSE_MASK_RATIO=${TOOL_RESPONSE_MASK_RATIO:-1.0}
SAVE=${SAVE:-./checkpoints/midtrain_qwen2.5_7b_toolmask_${TOOL_RESPONSE_MASK_RATIO}}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
source "${SCRIPT_DIR}/../../scripts/models/qwen2.5-7B.sh"   # sets MODEL_ARGS (incl. rotary-base 1000000)

# ---- CONVERT (run once, then comment out) --------------------------------------
# PYTHONPATH=${MEGATRON_LM} python tools/convert_hf_to_torch_dist.py \
#     ${MODEL_ARGS[@]} --hf-checkpoint ${MODEL_DIR} --save ${REF_LOAD}
# --------------------------------------------------------------------------------

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
[ "$NVLINK_COUNT" -gt 0 ] && HAS_NVLINK=1 || HAS_NVLINK=0

CKPT_ARGS=(
   --hf-checkpoint ${MODEL_DIR}
   --ref-load ${REF_LOAD}
   --save ${SAVE}
   --save-interval 1000
)

SFT_ARGS=(
   --rollout-function-path slime.rollout.sft_rollout.generate_rollout
   --prompt-data ${DATA}
   --input-key messages
   --tool-key tools
   --metadata-key metadata
   --rollout-shuffle          # slime shuffles (and interleaves full/agent) every epoch, seeded
   --num-epoch 1
   --rollout-batch-size 256
   --global-batch-size 256

   --loss-type sft_loss
   --calculate-per-token-loss
   --disable-compute-advantages-and-returns
   --debug-train-only

   # --- tool-response masking (this file's experiment) ---
   --loss-mask-type qwen_agent
   --tool-response-mask-ratio ${TOOL_RESPONSE_MASK_RATIO}
   --tool-response-mask-seed 42
   --sample-mask-mode-key mask_mode
   --default-mask-mode full   # rows missing mask_mode -> pretraining-style full loss
   # --pretrain-append-eos is on by default; use --no-pretrain-append-eos to disable
)

PERF_ARGS=(
   --tensor-model-parallel-size 2
   --sequence-parallel
   --pipeline-model-parallel-size 1
   --context-parallel-size 1
   --expert-model-parallel-size 1
   --expert-tensor-parallel-size 1

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --use-dynamic-batch-size
   --max-tokens-per-gpu 16384
)

OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-5
   --lr-decay-style cosine
   --min-lr 1e-6
   --lr-warmup-fraction 0.03
   --weight-decay 0.1
   --adam-beta1 0.9
   --adam-beta2 0.95
)

WANDB_ARGS=(
   --use-wandb
   --wandb-project midtrain-tool-mask
   --wandb-group qwen2.5-7b-ratio-${TOOL_RESPONSE_MASK_RATIO}
   --wandb-key ${WANDB_KEY}
)

MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address ${MASTER_ADDR} --num-gpus 8 --disable-usage-stats \
   --dashboard-host=0.0.0.0 --dashboard-port=8265

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${MEGATRON_LM}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"expandable_segments:True\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train_async.py \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 8 \
   ${MODEL_ARGS[@]} \
   ${CKPT_ARGS[@]} \
   ${SFT_ARGS[@]} \
   ${OPTIMIZER_ARGS[@]} \
   ${WANDB_ARGS[@]} \
   ${PERF_ARGS[@]} \
   ${MISC_ARGS[@]}
