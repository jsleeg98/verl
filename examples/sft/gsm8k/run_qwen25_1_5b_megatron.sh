#!/usr/bin/env bash
# Qwen2.5-1.5B-Instruct SFT with Megatron backend (1~2 GPU, single node)
#
# Why this script exists:
#   원래 요청은 "Gemma-4-E2B (≈2B) 을 Megatron 으로 SFT" 였으나, verl 의
#   Megatron 모델 레지스트리(verl/models/mcore/registry.py::SupportedModel)
#   에는 Gemma 계열이 없고 Gemma-4 자체가 공개된 모델이 아님. 따라서 같은
#   2B 급 대체 모델로 Qwen2.5-1.5B-Instruct 를 선택(Qwen2 아키텍처 → 정식 지원).
#
# References:
#   - examples/sft/gsm8k/run_qwen3_5_megatron.sh  : 대규모판 (16노드 * 8GPU)
#   - examples/sft/gsm8k/run_gemma_2b.sh          : FSDP 2B 비교용
#   - examples/sft/gsm8k/RUNBOOK_qwen25_1_5b_megatron.md : 사용법/트러블슈팅
#
# Prereqs:
#   - Megatron-LM==0.16.0 / mbridge / flash-attn 설치
#   - 데이터: examples/data_preprocess/gsm8k_multiturn_sft.py 선행 실행
#
# Usage:
#   NUM_GPUS=1 bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh   # 1 GPU
#   NUM_GPUS=2 bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh   # 2 GPU (DP=2)

set -xeuo pipefail

# ============================================================
# Distributed
# ============================================================
NUM_GPUS=${NUM_GPUS:-2}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-29500}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}

# ============================================================
# Data
# ============================================================
DATASET_DIR=${DATASET_DIR:-$HOME/data/gsm8k_sft}
TRAIN_FILES=${TRAIN_FILES:-${DATASET_DIR}/train.parquet}
VAL_FILES=${VAL_FILES:-${DATASET_DIR}/test.parquet}

# ============================================================
# Model
# ============================================================
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}

# ============================================================
# Parallelism
#   2B 급은 TP/PP/EP 를 올려도 득이 없음. 전부 1로 두고 DP=NUM_GPUS 로 간다.
# ============================================================
TP_SIZE=${TP_SIZE:-1}
PP_SIZE=${PP_SIZE:-1}
EP_SIZE=${EP_SIZE:-1}
CP_SIZE=${CP_SIZE:-1}

# ============================================================
# Training
# ============================================================
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-2}
MAX_TOKEN_LEN=${MAX_TOKEN_LEN:-4096}
LR=${LR:-1e-5}
MIN_LR=${MIN_LR:-1e-6}
DTYPE=${DTYPE:-bfloat16}

BACKEND=megatron
RESUME_MODE=${RESUME_MODE:-disable}

project_name=verl_sft_qwen25
dp_size=$((NUM_GPUS / TP_SIZE / PP_SIZE))
exp_name=qwen25-1_5b-${BACKEND}-tp${TP_SIZE}-pp${PP_SIZE}-dp${dp_size}
ckpts_home=${ckpts_home:-$HOME/verl/checkpoints/${project_name}/${exp_name}}
mkdir -p "${ckpts_home}"

# ============================================================
# Engine / Optimizer config
#   Qwen2 계열은 THD(packed sequence) 포맷 지원하므로 use_remove_padding=True.
#   model.use_remove_padding 과 engine.use_remove_padding 은 반드시 동일값.
# ============================================================
ENGINE_CONFIG="\
    engine=${BACKEND} \
    optim=${BACKEND} \
    optim.lr=${LR} \
    optim.min_lr=${MIN_LR} \
    optim.lr_warmup_steps=10 \
    optim.weight_decay=0.1 \
    optim.betas='[0.9,0.95]' \
    optim.clip_grad=1.0 \
    optim.lr_warmup_init=0 \
    optim.lr_decay_style=cosine \
    engine.tensor_model_parallel_size=${TP_SIZE} \
    engine.pipeline_model_parallel_size=${PP_SIZE} \
    engine.expert_model_parallel_size=${EP_SIZE} \
    engine.context_parallel_size=${CP_SIZE} \
    engine.use_mbridge=True \
    engine.vanilla_mbridge=True \
    engine.dtype=${DTYPE} \
    engine.use_remove_padding=True \
    engine.override_transformer_config.attention_backend=flash"

# ============================================================
# Launch
# ============================================================
torchrun \
    --nproc_per_node=${NUM_GPUS} \
    --nnodes=${NNODES} \
    --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    -m verl.trainer.sft_trainer \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.micro_batch_size_per_gpu=${MICRO_BATCH_SIZE} \
    data.max_token_len_per_gpu=${MAX_TOKEN_LEN} \
    data.max_length=${MAX_TOKEN_LEN} \
    data.pad_mode=no_padding \
    data.use_dynamic_bsz=True \
    data.truncation=error \
    data.messages_key=messages \
    model.path=${MODEL_PATH} \
    model.use_remove_padding=True \
    model.trust_remote_code=False \
    ${ENGINE_CONFIG} \
    trainer.nnodes=${NNODES} \
    trainer.n_gpus_per_node=${NUM_GPUS} \
    trainer.total_epochs=1 \
    trainer.save_freq=200 \
    trainer.test_freq=200 \
    trainer.logger="['console']" \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.default_local_dir="${ckpts_home}" \
    trainer.resume_mode=${RESUME_MODE} \
    "$@"
