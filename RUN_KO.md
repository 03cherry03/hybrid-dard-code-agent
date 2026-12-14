# HybridDARD 통합 실행: Orchestrator + 코드 테스트 통과율 + DARD 프로파일링

최종 통합 ZIP의 Linux/H100 실행 안내입니다. Windows 실행과 전체 구성은
[README.md](README.md)를 참고하세요. 압축을 푼 `hybrid-dard-workspace`에서 시작합니다.

**이 폴더 하나로 실험합니다.** 원본 GitHub 프로젝트 + 앞서 제작한 Orchestrator + H100 4-GPU Slurm 실행기를 합쳤습니다. `run_hybrid_profile_grade_h100_4gpu.sbatch`가 주 실행 파일이며, 이전에 사용한 이름인 `run_dard_profile_h100_4gpu.sbatch`도 **동일한 통합 실행 파일**로 갱신되어 있습니다.

## 1. 디렉터리

```text
hybrid-dard-workspace/
├── code/
│   ├── models.py, dard_decoder.py, evaluation.py, ...  # 원본 코드
│   ├── orchestration/hybrid_orchestrator.py            # 추가한 모델 전환 제어기
│   ├── scripts/run_hybrid_orchestrator.py              # 한 모델/언어 실험
│   ├── scripts/summarize_hybrid_gpu_run.py             # 4GPU 결과 취합
│   ├── scripts/download_hybrid_models.py              # cpGRPO와 Qwen 준비
│   └── tests/test_hybrid_orchestrator.py
├── data/
│   ├── frozen/ce-only-r32-1200-v1/
│   │   ├── validation_tasks.jsonl                      # 273개
│   │   └── holdout_tasks.jsonl                         # 273개, 기본 실험에서 사용 안 함
│   ├── models/ce-only-r32-1200-v1/adapter/             # 실제 LoRA 가중치 배치 필요
│   ├── envs/, datasets/, cache/, work/
├── out/                                               # 로그/성능/프로파일링 결과
├── setup_profile.sh
├── run_hybrid_profile_grade_h100_4gpu.sbatch          # 권장 실행
├── run_dard_profile_h100_4gpu.sbatch                  # 동일한 코드, 옛 파일명 호환
└── RUN_KO.md
```

**코드의 역사적 자료는 `code/artifacts/`에도 그대로 보존**했습니다. Slurm 통합 실험은 `data/frozen/`에서 문제를, `data/models/`에서 LoRA 어댑터를 읽습니다.

## 2. GPU 서버 최초 준비 (로그인 노드, 한 번만)

```bash
cd /path/to/hybrid-dard-workspace  # 실제 압축 해제 위치로 변경
bash setup_profile.sh init
bash setup_profile.sh env            # Conda 설치/패키지/언어 툴체인 (대용량)
bash setup_profile.sh datasets       # 공식 HumanEval/MBPP/MultiPL-E/EvalPlus 데이터
bash setup_profile.sh hybrid-models  # Qwen2.5-Coder-7B-Instruct + DiffuCoder-7B-cpGRPO
bash setup_profile.sh verify
```

`setup_profile.sh models`는 **기존 DiffuCoder-Instruct**를 받습니다. 이 통합 실험은 중간발표에서 사용한 **cpGRPO 모델 + CE LoRA**이므로 반드시 `hybrid-models`를 사용합니다. 다운로드와 환경 생성은 Slurm 실행 시 자동으로 진행하지 않습니다.

### 실제 LoRA 가중치가 반드시 필요함

제공한 GitHub ZIP의 `adapter_model.safetensors`는 **134바이트 Git LFS 포인터**입니다. 이 파일로는 CE-only 모델을 실행할 수 없습니다. Git 저장소를 별도 clone 한 후 LFS 실제 데이터를 내려받거나, 팀원이 가진 실제 모델 파일을 아래 경로로 배치하세요.

```bash
# 실제 학습된 파일을 보유한 Git clone 저장소에서
# git lfs install && git lfs pull

# 실제 weights (수백 MB)를 data 모델 디렉터리로 복사
cp /path/to/real/adapter/adapter_model.safetensors \
  data/models/ce-only-r32-1200-v1/adapter/adapter_model.safetensors

ls -lh data/models/ce-only-r32-1200-v1/adapter/adapter_model.safetensors
```

`adapter_config.json`은 함께 들어 있습니다. 잘못된 포인터가 남아 있으면 **batch가 GPU에서 모델을 적재하기 전에** 명확한 오류와 함께 중단됩니다. LoRA 없이 구조만 확인하려면 `BASE_DIFFUSION=1`로 실행할 수 있지만, **그 결과는 중간발표의 CE-only 모델 결과와 비교할 수 없습니다.**

## 3. 제출 (기본: 네 언어 × 3문제, 다섯 방식 + 프로파일링)

실행 전 `.sbatch` 파일의 `--partition`, `--account`, `--gres`를 사용할 서버의
설정에 맞추세요. 포함된 값은 기존 H100 서버용 예시입니다. Slurm 로그 경로로
사용하는 `out/` 폴더는 작업을 제출하기 전에 존재해야 합니다.

```bash
cd /path/to/hybrid-dard-workspace  # 실제 압축 해제 위치로 변경
mkdir -p out
sbatch --export=ALL run_hybrid_profile_grade_h100_4gpu.sbatch
```

| GPU | 언어 | 같은 검증 문제를 실행하는 비교군 |
| --- | --- | --- |
| 0 | Python (`py`) | AR only / AR+Repair / DARD only / DARD+Repair / Hybrid |
| 1 | Rust (`rs`) | 동일 |
| 2 | JavaScript (`js`) | 동일 |
| 3 | C++ (`cpp`) | 동일 |

**기본 실행은 각 언어 3문제 = 총 12개의 Validation 문제**에 대해 다섯 방식(AR only, **AR+Repair**, DARD only, DARD+Repair, Hybrid)을 각각 평가합니다. 각 방식의 **최종 기능 테스트(Pass Rate)**를 포함하고, `Hybrid`는 **DARD 최초 생성 → 공개 테스트 → DARD 수정 최대 2회 → 공개 테스트 실패 시 AR fallback 최대 1회 → 최종 독립 테스트** 순서입니다.

또한 각 언어에서 **별도 1문제**를 `--diagnostics profile`로 재실행하여 DARD의 `component_wall_s` 등을 수집합니다. 정확도·비교용 시간은 `summary` 모드의 **메인 실험**에서, 프로파일링 상세 시간은 별도 실행에서 가져와 섞이지 않도록 구성했습니다.

### 더 크게 평가하려면 (Validation 전체 273문제)

```bash
LIMIT=0 PROFILE_LIMIT=1 sbatch --export=ALL run_hybrid_profile_grade_h100_4gpu.sbatch
```

평가 전 `LIMIT=3`으로 오류 없이 한 번 통과하는 것을 확인하세요. `LIMIT=0`은 전체 273개를 네 언어로 **중복 없이 분리**해서 처리합니다. 모델 호출/평가가 많아 시간·자원이 크게 필요할 수 있습니다.

전체 Validation의 실제 언어별 구성은 **Python 113 / Rust 50 / JavaScript 55 / C++ 55개**입니다.

### 프로파일링만 빼고 비교하려면

```bash
PROFILE_ENABLED=0 LIMIT=10 sbatch --export=ALL run_hybrid_profile_grade_h100_4gpu.sbatch
```

### 비교군을 줄여 실행하려면 (AR Repair 생략)

```bash
MODES=ar_only,dard_only,dard_repair,hybrid LIMIT=3 \
  sbatch --export=ALL run_hybrid_profile_grade_h100_4gpu.sbatch
```

- `ar_repair`: AR 최초 생성 + AR 수정 최대 `AR_REPAIR_BUDGET=3`회. Hybrid의 최대 4번 모델 호출과 시도 예산을 맞춘 비교군입니다. 실제 호출 횟수는 공개 테스트 결과에 따라 달라집니다.
- `dard_only`: 코드 1회 생성 및 최종 테스트. 내부의 DARD incomplete 상태와 코드 테스트 실패는 다릅니다.
- `dard_repair`: 공개 테스트 실패 시 DARD가 수정.
- `hybrid`: 위 Repair 뒤에도 공개 테스트에 실패한 문제만 AR이 이어받음.

**실제 오케스트레이션의 한계:** 제공한 Validation 273문제 중 공개 **기능** 테스트가 있는 문제는 48개이고, 나머지 225개는 공개 단계에서 주로 문법/컴파일만 검사합니다. 후자의 논리 오류는 최종 채점까지 검출되지 않으므로 AR fallback이 적게 발생할 수 있습니다. 최종 테스트 결과를 모델에 돌려주지 않습니다(데이터 누출 방지).

## 4. 결과 파일 확인

```bash
squeue -u "$USER"
ls -lt out/
# out/hybrid_dard_grade_JOBID.log  또는 out/hybrid_grade_profile_JOBID/... 검색
```

실험 종료 시 `out/hybrid_grade_profile_JOBID/` 안에 다음이 생성됩니다.

```text
out/hybrid_grade_profile_JOBID/
├── aggregate_summary.json              # 4GPU 합친 정확도·호출 수·평균 시간
├── grade_table.csv                      # Excel 등에서 바로 읽는 성능 표
├── RESULTS_KO.md                        # 발표용 Markdown 정리
├── aggregation.log
├── py/
│   ├── ar_only/{case_results.jsonl,summary.json,...}
│   ├── ar_repair/{case_results.jsonl,summary.json,...}
│   ├── dard_only/{case_results.jsonl,summary.json,...}
│   ├── dard_repair/{case_results.jsonl,summary.json,...}
│   ├── hybrid/{case_results.jsonl,summary.json,...}
│   └── profile_dard_only/{case_results.jsonl,summary.json,...}
├── rs/ (동일)
├── js/ (동일)
└── cpp/ (동일)
```

- `passed / cases`: **전체 선택 문제에 대한 최종 테스트 통과율** (인프라 오류는 별도 `unknown_infrastructure`).
- `pass_rate_graded_only`: 실제 채점 성공/실패가 확정된 문제 내 통과율. 인프라 오류와 함께 제시하세요.
- `fallback_cases`: AR 모델로 전환된 문제 수.
- `mean_generation_wall_s_excl_loading`: 문제당 생성시간 총합 평균. 모델 최초 로딩·전환 시간 제외.
- `mean_active_wall_s_excl_model_loading`: 모델 생성 + 공개 테스트·최종 테스트 등 활성 소요 시간. 진짜 사용자 단일 요청 end-to-end latency가 아닙니다.
- `profile_dard_only/`: DARD 프로파일링 데이터. 프로파일링은 CUDA synchronization을 사용하므로 **계측 시간이 실제 생성 시간을 변화시킵니다.** `summary` 결과와 구분하세요.

## 5. 중요한 주의사항

1. **원본 통합본 작성 당시 실제 H100 추론은 수행하지 않았습니다.** 당시 검증은 CLI 인자/결과 집계/CPU mock 테스트였습니다. 최종 ZIP 정리 과정의 검증 범위는 [README.md](README.md)에 기록합니다.
2. **최종 Holdout은 기본 실험에 사용하지 않습니다.** Validation으로 정책을 고정한 다음, 최종 평가를 한 번만 수행해야 합니다. `TASKS_FILE=data/frozen/ce-only-r32-1200-v1/holdout_tasks.jsonl ALLOW_HOLDOUT=1`은 그때만 사용하세요.
3. 기존 `evaluation.py`는 프로세스 시간·출력 제한만 있는 **로컬 코드 실행기**입니다. Docker/VM처럼 OS 권한이 격리된 안전한 Sandbox가 아닙니다. 학교 서버의 보안 규정에 맞는 신뢰할 수 있는 실행 환경에서만 사용하세요.
4. H100 네 장을 병렬 사용하지만 **데이터 병렬 학습/DDP가 아니라 언어별 독립 추론**입니다. 네 작업이 서버 CPU·I/O를 공유하므로 latency 수치는 주의해서 해석해야 합니다.
5. 앞서 작성했던 `run_profile.sh`는 원본의 **생성만 측정하는 유틸리티**로 남겨두었습니다. **이번 통합 실험은 반드시 `run_hybrid_profile_grade_h100_4gpu.sbatch`를 사용**하세요.

## 6. GPU 없는 코드 점검

```bash
# 현재 환경에 inference conda가 없다면 시스템 python3로 명령만 출력
DRY_RUN=1 PYTHON_BIN=python3 bash run_hybrid_profile_grade_h100_4gpu.sbatch

cd code
python3 -m unittest tests.test_hybrid_orchestrator tests.test_hybrid_gpu_reporting -v
```

위 `DRY_RUN=1`은 모델, GPU, 코드 테스트를 실행하지 않고 실행 명령만 표시합니다. GPU job은 먼저 모델, 어댑터 및 평가용 컴파일러가 준비되어야 실행됩니다.
