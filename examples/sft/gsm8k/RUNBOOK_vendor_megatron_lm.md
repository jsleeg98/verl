# Custom Megatron-LM 을 verl 레포에 Git Submodule 로 가져오기 — 상세 가이드

## 0. 이 문서는 무엇인가

사용자가 현재 쓰는 **커스텀 Megatron-LM fork** (원격 Git 리포지토리) 를 verl 레포 안으로 **git submodule** 로 가져와서, verl 의 모든 `from megatron.core import ...` 가 자동으로 그 fork 를 해석하도록 만드는 작업의 **단계별 실행 가이드**.

### 확정 사항

| 항목 | 값 |
|---|---|
| 벤더링 방식 | Git submodule |
| 배치 경로 | `third_party/Megatron-LM/` |
| 이번 작업 범위 | **벤더링까지만** (verl 소스 코드는 건드리지 않음) |
| Megatron-LM 원본 위치 | 원격 Git 리포 (사내 또는 GitHub fork) |

### 이번 작업으로 **바뀌는 것**

- `.gitmodules` 에 `third_party/Megatron-LM` 항목 한 줄 추가
- `third_party/Megatron-LM/` 디렉토리에 서브모듈 체크아웃
- verl venv 의 `site-packages` 에서 `megatron-core` 가 제거되고, editable link 가 `third_party/Megatron-LM` 로 걸림

### 이번 작업에서 **건드리지 않는 것** (다음 단계에서)

- `verl/workers/engine/megatron/transformer_impl.py` — `use_mbridge` assert 완화 (Case β)
- `verl/models/mcore/model_initializer.py` — `MyModelInitializer` 추가 (Case β)
- `verl/models/mcore/registry.py` — `SupportedModel.MY_MODEL` 등록 (Case β)
- 사용자 `MyGPTModel` 로 실제 SFT 실행

---

## 1. 조사 결과 (왜 이 방식이 맞는가)

| 사실 | 근거 |
|---|---|
| verl 이 이미 submodule 패턴을 씀 | `.gitmodules` 에 `recipe` 항목 있음 (`verl-project/verl-recipe.git`) |
| verl 은 `from megatron.core import ...` 평범한 import 만 사용 | `verl/workers/engine/megatron/transformer_impl.py:23-24`, `verl/utils/megatron_utils.py:29-38`, `verl/models/mcore/model_initializer.py:21-22` |
| pypi `megatron-core` 를 editable install 로 덮어쓰는 선례 존재 | `docker/rocm/Dockerfile.rocm:234-236` 의 `pip uninstall -y megatron-core && <custom install>` |
| `pyproject.toml` / `requirements.txt` 에 `megatron-core` **없음** | grep 결과 0건. Megatron 은 docker 이미지 또는 사용자가 별도 설치해야 함 → editable install 이 유일한 진실 공급원이 될 수 있음 |

**결론**: verl 소스 한 줄도 수정하지 않고 Python 의 import resolution 만으로 커스텀 Megatron-LM 이 활성화됨.

---

## 2. 사전 준비 (실행 전 확인할 것)

### 2.1 필요한 입력값

실제 명령을 돌리기 전에 본인이 알고 있어야 함:

| 변수 | 예시 | 설명 |
|---|---|---|
| `MEGATRON_URL` | `git@github.com:myorg/Megatron-LM.git` 또는 `https://github.com/myorg/Megatron-LM.git` | 본인 fork 의 Git URL |
| `MEGATRON_REF` | `main` / `v0.16.0-custom` / `abc123f` | 체크아웃할 브랜치/태그/커밋 |

### 2.2 검증해야 할 것 (fork 쪽)

1. **fork 루트에 `setup.py` 또는 `pyproject.toml` 이 있는가?** — 없으면 `pip install -e` 실패. NVIDIA Megatron-LM 공식 레포는 있음.
2. **fork 의 public API 가 Megatron-LM 0.16.0 과 호환되는가?** — 호환(Case α) 이면 verl 코드 수정 불필요. 비호환(Case γ) 이면 다음 단계에서 import wrapper 작업 추가 필요.
3. **fork 가 자체적으로 다른 submodule 을 가지는가?** — 가지면 `--recursive` 로 받아야 함.

### 2.3 작업 디렉토리 / venv

```bash
# 위치 확인
cd /home/dhyeon/Repo/verl
pwd                              # → /home/dhyeon/Repo/verl

# venv 활성화 (verl 의 uv venv)
source .venv/bin/activate

# 현재 Python / pip 확인
which python                     # → /home/dhyeon/Repo/verl/.venv/bin/python
pip --version
```

### 2.4 (중요) 기존 megatron-core 흔적 확인

```bash
pip show megatron-core 2>&1 | head -20
# 'WARNING: Package(s) not found' 이면 OK (설치 안 돼 있음)
# 'Name: megatron-core ...' 이 나오면 3단계 Step 1 에서 지워야 함

pip show megatron-lm 2>&1 | head -20
# 같은 방식으로 확인
```

### 2.5 백업 스냅샷 (선택이지만 권장)

```bash
git status                                           # 깨끗해야 함
git stash push -u -m "pre-vendoring snapshot"        # 지저분하면 임시 저장
```

---

## 3. 실행 단계

### Step 1 — 기존 megatron-core 제거

```bash
pip uninstall -y megatron-core megatron-lm
```

**기대 출력**:
```
Found existing installation: megatron-core 0.16.0
Uninstalling megatron-core-0.16.0:
  Successfully uninstalled megatron-core-0.16.0
```
(없으면 `WARNING: Skipping megatron-core as it is not installed.` — 이것도 OK)

**검증**:
```bash
python -c "import megatron" 2>&1 | head -3
# 'ModuleNotFoundError: No module named "megatron"' 가 나와야 정상
```

### Step 2 — Submodule 추가

URL 과 ref 를 본인 값으로 치환:

```bash
export MEGATRON_URL="<본인 fork URL>"
export MEGATRON_REF="<브랜치/태그/커밋>"

cd /home/dhyeon/Repo/verl
mkdir -p third_party
git submodule add "${MEGATRON_URL}" third_party/Megatron-LM
```

**기대 출력**:
```
Cloning into '/home/dhyeon/Repo/verl/third_party/Megatron-LM'...
remote: Enumerating objects: XXXXX, done.
...
```

### Step 3 — 원하는 ref 체크아웃 + 내부 submodule 초기화

```bash
git -C third_party/Megatron-LM checkout "${MEGATRON_REF}"
git submodule update --init --recursive
```

**검증**:
```bash
git submodule status
# ' <sha>  third_party/Megatron-LM (<ref>)' 형태 한 줄 출력돼야 함
# (앞의 공백 하나는 "최신 commit 과 동일" 이라는 표시)

cat .gitmodules
# [submodule "recipe"] ... + [submodule "third_party/Megatron-LM"] 두 항목이 보여야 함

ls third_party/Megatron-LM/
# megatron/  setup.py (또는 pyproject.toml)  README.md  ... 등이 있어야 함
```

**`setup.py` / `pyproject.toml` 이 없으면 Step 4 는 실패함** — fork 확인 필요.

### Step 4 — Editable install

```bash
pip install -e third_party/Megatron-LM
```

**기대 출력 (뒷부분)**:
```
Successfully installed megatron-core-<버전>
```
또는 `setup.py develop` 경로면:
```
Installed /home/dhyeon/Repo/verl/third_party/Megatron-LM
```

**만약 build isolation 관련 오류**:
```bash
pip install -e third_party/Megatron-LM --no-build-isolation
```

**Megatron-LM 이 별도 native extension (apex / transformer-engine / flash-attn) 을 요구하면**:
```bash
# 각각 별도 설치 (이미 설치돼 있으면 스킵)
pip install transformer_engine
pip install flash-attn --no-build-isolation
# apex 는 NVIDIA 공식 빌드 가이드 따르기
```

### Step 5 — 커밋 (선택)

```bash
git add .gitmodules third_party/Megatron-LM
git status                                     # 변경 확인
git commit -m "vendor: add custom Megatron-LM as submodule at third_party/Megatron-LM"
```

> ⚠️ `third_party/Megatron-LM` 은 submodule 포인터만 커밋됨 (내용 전체가 아니라 sha 한 개). 팀원이 `git clone` 후 `git submodule update --init --recursive` 해야 동일 상태 재현.

---

## 4. 검증 (반드시 통과시킬 것)

### 4.1 import 경로 확인

```bash
python -c "import megatron; print(megatron.__file__)"
```
**기대 출력**:
```
/home/dhyeon/Repo/verl/third_party/Megatron-LM/megatron/__init__.py
```
**이게 site-packages 경로를 가리키면 실패** — Step 1 uninstall 이 불완전했거나, editable link 가 site-packages 의 것을 못 덮음.

```bash
python -c "from megatron.core import parallel_state; print(parallel_state.__file__)"
```
**기대 출력**:
```
/home/dhyeon/Repo/verl/third_party/Megatron-LM/megatron/core/parallel_state.py
```

### 4.2 verl 이 쓰는 핵심 Megatron API 7종이 import 되는지 (Case α 판정)

```bash
python <<'PY'
from megatron.core import parallel_state as mpu
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.transformer import MLATransformerConfig, TransformerConfig
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec, get_gpt_mtp_block_spec
from megatron.core.models.gpt.gpt_model import GPTModel
print("all verl-required megatron imports ok")
PY
```

**기대 출력**: `all verl-required megatron imports ok`

이게 깨지면 **Case γ (API 비호환)** — 다음 플랜에서 verl 의 import 지점을 wrapper 로 감싸는 작업 필요.

### 4.3 기존 SFT 스크립트 스모크 (옵션이지만 권장)

이전에 만든 `examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh` 를 짧게 돌려 벤더링된 Megatron 으로도 전체 플로우가 도는지 확인:

```bash
# 사전 조건: ~/data/gsm8k_sft/{train,test}.parquet 가 이미 있어야 함
# 없으면: python examples/data_preprocess/gsm8k_multiturn_sft.py --local_save_dir ~/data/gsm8k_sft

NUM_GPUS=1 TRAIN_BATCH_SIZE=4 MICRO_BATCH_SIZE=1 MAX_TOKEN_LEN=1024 \
  bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh \
    trainer.total_training_steps=5 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1
```

**기대**: 5 step 까지 loss 로그가 찍히고 정상 종료. 실패 시 stderr 의 첫 traceback 이 어느 `megatron.core.*` 모듈에서 나는지 보고 Case γ 여부 판정.

### 4.4 (메타) 어디가 shadowed 됐는지 확인

```bash
pip show megatron-core 2>&1 | head -10
# Name: megatron-core
# Location: /home/dhyeon/Repo/verl/third_party/Megatron-LM    ← 이게 핵심
# Editable project location: /home/dhyeon/Repo/verl/third_party/Megatron-LM
```

`Location` 이 site-packages 가 아닌 `third_party/Megatron-LM` 을 가리켜야 함.

---

## 5. 트러블슈팅

| 증상 | 원인 | 해결 |
|---|---|---|
| `import megatron` 후 `megatron.__file__` 이 site-packages 를 가리킴 | Step 1 uninstall 이 불완전 | `pip uninstall -y megatron-core megatron-lm` 반복, `pip cache purge`, 재설치 |
| `pip install -e` 에서 `error: multiple top-level packages discovered` | Megatron-LM 의 pyproject 설정이 엄격함 | `pip install -e third_party/Megatron-LM --config-settings=...` 조정 또는 fork 의 setup 설정 수정 |
| `ImportError: cannot import name 'DistributedDataParallelConfig'` | fork 가 구버전 (API 비호환, Case γ) | 해당 심볼을 fork 에 re-export 추가 또는 verl import 위치 수정 (다음 플랜) |
| `git submodule add` 가 `already exists in the index` | 이전에 추가했다가 지운 흔적 | `git rm -f --cached third_party/Megatron-LM`, `rm -rf .git/modules/third_party/Megatron-LM`, 다시 시도 |
| 권한 에러 (`Permission denied`) | SSH key 가 fork repo 에 등록되지 않음 | `ssh -T git@github.com` 으로 확인, 또는 URL 을 https+token 으로 |
| `torchrun` 실행 중 `RuntimeError: CUDA out of memory` | 1 GPU 에 메모리 부족 | `MICRO_BATCH_SIZE=1 MAX_TOKEN_LEN=512 engine.param_offload=True engine.optimizer_offload=True` 로 재시도 |

---

## 6. 롤백

벤더링이 문제를 일으켜 되돌려야 하면:

```bash
# 1) editable install 해제
pip uninstall -y megatron-core

# 2) submodule 제거
git submodule deinit -f third_party/Megatron-LM
git rm -f third_party/Megatron-LM
rm -rf .git/modules/third_party/Megatron-LM
rm -rf third_party/Megatron-LM                # 남은 잔재 정리

# 3) .gitmodules 에 third_party 항목만 남았으면 수동 삭제
# (이번 작업 이전에 recipe 만 있었는지 확인 후 해당 블록 제거)

# 4) pypi 복원
pip install megatron-core==0.16.0

# 5) 커밋
git add .gitmodules
git commit -m "revert: remove vendored Megatron-LM submodule"
```

---

## 7. 이번 작업의 결과 파일/변경

| 경로 | 변경 종류 |
|---|---|
| `/home/dhyeon/Repo/verl/.gitmodules` | 수정 (항목 추가) |
| `/home/dhyeon/Repo/verl/third_party/` | **신규 디렉토리** |
| `/home/dhyeon/Repo/verl/third_party/Megatron-LM/` | **신규 submodule** |
| `/home/dhyeon/Repo/verl/.venv/lib/python*/site-packages/megatron-core.egg-link` (또는 `.pth`) | pip editable 생성물 |
| verl 패키지 본체 | **수정 없음** |

---

## 8. 다음 단계 예고 (별도 작업)

벤더링 + 검증 4.1/4.2/4.3 이 전부 통과하면 **Case β** (내 `MyGPTModel` 로 SFT 돌리기) 로 이동. 그때 수정할 파일:

| 파일 | 수정 요지 |
|---|---|
| `verl/workers/engine/megatron/transformer_impl.py` | L85 assert 완화 (`use_mbridge=False` 허용) + `_build_tf_config` 에 no-bridge 분기 |
| `verl/models/mcore/model_initializer.py` | `MyModelInitializer` 클래스 추가 (내 `MyGPTModel` 생성) |
| `verl/models/mcore/registry.py` | `SupportedModel.MY_MODEL` + 4개 레지스트리 dict 에 엔트리 |
| `/my/hf_stub_dir/config.json` 등 | tokenizer + minimal HF config 스텁 (`architectures=["MyModelForCausalLM"]`) |

그리고 실행 커맨드:
```bash
NUM_GPUS=2 MODEL_PATH=/my/hf_stub_dir \
  bash examples/sft/gsm8k/run_qwen25_1_5b_megatron.sh \
    engine.use_mbridge=False \
    engine.use_dist_checkpointing=True \
    engine.dist_checkpointing_path=/my/mcore_ckpt
```

그 단계 진입 전에 필요한 추가 정보:
1. `MyGPTModel` 클래스의 import 경로 (예: `my_megatron_ext.models.MyGPTModel`)
2. Layer spec 빌더 경로 (예: `my_megatron_ext.layer_specs.build_my_layer_spec`)
3. `config.json:architectures[0]` 에 넣을 아키텍처 이름 (예: `"MyModelForCausalLM"`)
4. Megatron dist_checkpointing ckpt 경로

---

## 9. Quick-Reference: 복붙용 전체 스크립트

사전에 `MEGATRON_URL`, `MEGATRON_REF` 두 값만 정하면 아래를 한 번에 돌릴 수 있음 (실패 지점에서 멈추도록 `set -e`):

```bash
#!/usr/bin/env bash
set -euo pipefail

# ── 본인 값으로 치환 ──
MEGATRON_URL="<본인 fork URL>"
MEGATRON_REF="<브랜치/태그/커밋>"

# ── 고정 ──
VERL_ROOT="/home/dhyeon/Repo/verl"
cd "${VERL_ROOT}"
source .venv/bin/activate

# 1) 기존 pypi 제거
pip uninstall -y megatron-core megatron-lm || true

# 2) submodule 추가 + 체크아웃
mkdir -p third_party
git submodule add "${MEGATRON_URL}" third_party/Megatron-LM
git -C third_party/Megatron-LM checkout "${MEGATRON_REF}"
git submodule update --init --recursive

# 3) editable install
pip install -e third_party/Megatron-LM

# 4) 검증 4.1
python -c "
import megatron
assert 'third_party/Megatron-LM' in megatron.__file__, megatron.__file__
print('megatron resolves to:', megatron.__file__)
"

# 5) 검증 4.2 (Case α 판정)
python <<'PY'
from megatron.core import parallel_state as mpu
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.transformer import MLATransformerConfig, TransformerConfig
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec, get_gpt_mtp_block_spec
from megatron.core.models.gpt.gpt_model import GPTModel
print("Case alpha confirmed — verl-required megatron imports all succeed")
PY

echo "vendoring complete. next: run sanity 4.3 smoke test."
```

---

## 10. 체크리스트 (실행 전/후 한눈에)

실행 전:
- [ ] `MEGATRON_URL`, `MEGATRON_REF` 확정
- [ ] fork 루트에 `setup.py` 또는 `pyproject.toml` 존재 확인
- [ ] `git status` 깨끗 (또는 stash)
- [ ] verl venv 활성화 (`which python` 으로 확인)

실행 후:
- [ ] `pip show megatron-core` 의 Location 이 `third_party/Megatron-LM`
- [ ] `python -c "import megatron; print(megatron.__file__)"` 가 submodule 경로 출력
- [ ] 검증 4.2 의 7개 import 스니펫 전부 성공
- [ ] (옵션) 4.3 의 5-step smoke 정상 종료
- [ ] `git submodule status` 에 항목 보임
- [ ] `.gitmodules` 에 `third_party/Megatron-LM` 블록 추가됨

전부 체크되면 Case β (모델 연결) 단계로 넘어갈 준비 완료.
