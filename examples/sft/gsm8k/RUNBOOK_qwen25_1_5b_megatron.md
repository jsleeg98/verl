# Qwen2.5-1.5B-Instruct × GSM8K SFT (Megatron backend) — Runbook

## 0. 모델 선택 배경 (꼭 먼저 읽기)

원 요청은 **"Gemma-4-E2B 를 Megatron 으로 SFT"** 였지만 현재 verl 상태로는 그대로 실행할 수 없습니다.

- `verl/models/mcore/registry.py` 의 `SupportedModel` Enum 에 Gemma 계열 아키텍처가 **하나도 등록되어 있지 않음** (Llama / Qwen2 / Qwen2-MoE / Qwen3 / Qwen3-MoE / Mixtral / DeepSeek-V3 / GLM4-MoE / GPT-OSS / MiMo 등만).
- `Gemma3nForConditionalGeneration`, `GemmaForCausalLM` 둘 다 레포 어디에도 참조 없음.
- `examples/sft/gsm8k/run_gemma_2b.sh` 는 **FSDP 전용**.
- 2026-04-23 기준 "Gemma 4" 자체가 공개된 적 없음.

따라서 **같은 2B 급 + Megatron 정식 지원** 조합으로 `Qwen/Qwen2.5-1.5B-Instruct` 를 선택했습니다(Qwen2 아키텍처, `SupportedModel.QWEN2 = "Qwen2ForCausalLM"`).

> Gemma 계열을 꼭 써야 한다면 FSDP 로 내려가거나, mcore 에 Gemma 레지스트리 신규 구현이 필요합니다 (config/weight/initializer 3종). 본 런북 범위 밖.

---

## 1. 사전 준비

### 1.1 Python 환경 (verl 기본 가이드)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
```

### 1.2 Megatron 경로 추가 의존성

```bash
pip install -U "transformers>=4.44"
pip install flash-attn --no-build-isolation        # attention_backend=flash 사용
pip install -U "megatron-core==0.16.0"             # 또는 Megatron-LM 0.16.0 소스 빌드
pip install -U git+https://github.com/ISEEKYAN/mbridge.git
```

`run_qwen3_5_megatron.sh` 와 달리 `flash-linear-attention` 은 **불필요**합니다 (GDN 미사용).

### 1.3 하드웨어 요구

| 구성 | 최소 | 권장 |
|---|---|---|
| 단일 GPU | 16 GB (bf16, micro_bs=1, seqlen=2048) | 24 GB+ |
| 2 GPU    | 16 GB × 2 (DP=2) | 24 GB × 2 |

24 GB 미만 GPU 면 Section 5 의 offload / 축소 옵션 참고.

### 1.4 Sanity check

```bash
python -c "from verl.models.mcore.registry import SupportedModel; \
           print('Qwen2ForCausalLM' in [m.value for m in SupportedModel])"
# True 출력되어야 함.
```

---

## 2. 데이터 준비 (GSM8K multiturn SFT)

```bash
python examples/data_preprocess/gsm8k_multiturn_sft.py \
  --local_save_dir ~/data/gsm8k_sft
```

생성 결과:

```
~/data/gsm8k_sft/train.parquet
~/data/gsm8k_sft/test.parquet
```

스키마 (row 1 예시):

```python
{
  "messages": [
    {"role": "user",      "content": "Natalia sold ...  Let's think step by step and output the final answer after \"####\"."},
    {"role": "assistant", "content": "Natalia sold ... #### 72"}
  ]
}
```

`sft_trainer_engine.yaml` 기본값 `data.messages_key=messages` 와 그대로 맞춰져 있음.

---

## 3. 학습 실행

### 3.1 1 GPU 스모크 테스트 (20 step)

```bash
NUM_GPUS=1 \
TRAIN_BATCH_SIZE=4 \
MICRO_BATCH_SIZE=1 \
MAX_TOKEN_LEN=1024 \
bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh \
  trainer.total_training_steps=20
```

정상이면 20 step 까지 로그가 찍히고 체크포인트 하나 생성됩니다.

### 3.2 2 GPU 본 학습

```bash
NUM_GPUS=2 bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh
```

기본값:
- `TRAIN_BATCH_SIZE=16`, `MICRO_BATCH_SIZE=2`, `MAX_TOKEN_LEN=4096`
- `LR=1e-5` → cosine decay, warmup 10 step
- `total_epochs=1`, `save_freq=200`, `test_freq=200`
- TP=PP=EP=CP=1, DP=2
- `use_mbridge=True` → HF 체크포인트를 런타임에 Megatron 분산 포맷으로 변환 (사전 변환 불필요)

### 3.3 오버라이드 예시

환경변수로 덮어쓰거나 스크립트 뒤에 hydra 인자를 직접 붙일 수 있습니다 (스크립트 끝 `"$@"` 가 forward 함):

```bash
# 학습률만 교체
NUM_GPUS=2 bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh optim.lr=5e-6

# W&B 로거 켜기
NUM_GPUS=2 bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh \
  "trainer.logger=['console','wandb']" \
  trainer.project_name=my_sft_qwen25
```

---

## 4. 체크포인트 구조

```
~/verl/checkpoints/verl_sft_qwen25/qwen25-1_5b-megatron-tp1-pp1-dp2/
├── global_step_200/
│   ├── model/           # Megatron sharded (TP×PP×DP 랭크별)
│   ├── optimizer/
│   └── extra/
├── global_step_400/
└── ...
```

- 기본 `checkpoint.save_contents=['model','optimizer','extra']` 이므로 재개용 풀 체크포인트.
- HF 포맷으로 내보내려면 추가 변환 필요 — `scripts/converter_hf_to_mcore.py` 의 **역방향** 변환기가 verl 에 아직 단독 제공되지 않으므로, 필요 시 mcore→HF 경로는 `verl/models/mcore/weight_converter.py` 의 `McoreToHFWeightConverterDense` 를 직접 호출하는 별도 유틸 작성이 필요합니다 (본 런북 범위 외).

---

## 5. OOM / 작은 GPU 대응

메모리가 부족하면 아래를 순서대로 시도:

1) **시퀀스/배치 축소**
   ```bash
   NUM_GPUS=1 MICRO_BATCH_SIZE=1 MAX_TOKEN_LEN=2048 TRAIN_BATCH_SIZE=4 \
     bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh
   ```

2) **Recompute 켜기** (기본은 꺼져 있음)
   ```bash
   ... bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh \
     +engine.override_transformer_config.recompute_granularity=full \
     +engine.override_transformer_config.recompute_method=uniform \
     +engine.override_transformer_config.recompute_num_layers=1
   ```

3) **Offload 활성화** (param/grad/optimizer 를 CPU 로)
   ```bash
   ... bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh \
     engine.param_offload=True \
     engine.grad_offload=True \
     engine.optimizer_offload=True \
     +optim.override_optimizer_config.optimizer_cpu_offload=True \
     +optim.override_optimizer_config.use_precision_aware_optimizer=True \
     +optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True
   ```

---

## 6. 자주 만나는 문제

| 증상 | 원인 / 해결 |
|---|---|
| `ModuleNotFoundError: megatron` / `mbridge` | Section 1.2 설치 누락 |
| `assert use_remove_padding == ...` 류 에러 | `model.use_remove_padding` 과 `engine.use_remove_padding` 를 **같은 값**으로 둬야 함. 스크립트 기본은 둘 다 True |
| HF 다운로드 느림 | `HF_HUB_CACHE=/path/to/cache` 또는 사전 `huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct` |
| attention_backend flash 관련 에러 | `engine.override_transformer_config.attention_backend=auto` 로 변경 |
| 체크포인트 재개 안 됨 | `trainer.resume_mode=auto` 로 두고 `trainer.default_local_dir` 가 이전 실행과 동일한지 확인 |
| `val_files` 없음으로 평가 skip | `VAL_FILES=~/data/gsm8k_sft/test.parquet` 가 실제로 생성되었는지 확인 |

---

## 7. FSDP 로 바꾸고 싶다면

Megatron 대신 FSDP 로 같은 학습을 돌리려면 다음 세 가지만 바꾸면 됩니다 (다른 플래그는 대부분 공용):

```bash
BACKEND=fsdp \
NUM_GPUS=2 bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh \
  engine=fsdp optim=fsdp \
  ~engine.override_transformer_config ~engine.use_mbridge ~engine.vanilla_mbridge
```

(`~` 는 hydra 에서 키를 삭제하는 prefix — Megatron 전용 키 제거용.)

Gemma 를 원래대로 FSDP 로 돌리고 싶으면 `examples/sft/gsm8k/run_gemma_2b.sh` 가 이미 준비되어 있으니 그쪽을 사용하세요.

---

## 8. 참고 파일

| 역할 | 경로 |
|---|---|
| SFT 진입점 | `verl/trainer/sft_trainer.py` |
| 기본 설정 | `verl/trainer/config/sft_trainer_engine.yaml` |
| Megatron 엔진 설정 | `verl/trainer/config/engine/megatron.yaml` |
| Megatron 옵티마 설정 | `verl/trainer/config/optim/megatron.yaml` |
| SFT 데이터셋 | `verl/utils/dataset/multiturn_sft_dataset.py` |
| 지원 모델 Enum | `verl/models/mcore/registry.py` |
| 대규모판 Megatron SFT 참고 | `examples/sft/gsm8k/run_qwen3_5_megatron.sh` |
| FSDP Gemma-2B 참고 | `examples/sft/gsm8k/run_gemma_2b.sh` |
