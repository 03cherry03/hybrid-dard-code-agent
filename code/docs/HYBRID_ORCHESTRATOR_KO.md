# HybridDARD Orchestrator — 구현 및 실행 가이드

> 최종 통합본의 시작 안내는 상위 `../../README.md`입니다. 이 문서의 공통 CLI 예시는 `hybrid-dard-workspace/code/` 안에서 실행합니다.

> **새로 추가한 기능:** 기존 `models.py`의 `create_backend`/`generate`와 `evaluation.py`의 공개 테스트/최종 테스트를 연결해 **DARD 생성 → 공개 피드백 기반 수정 → AR fallback → 봉인된 최종 채점**을 자동화한다.
>
> **구현 범위:** 함수 단위 Python·C++·JavaScript·Rust 코드 생성/수정 에이전트의 MVP. 원래 제안했던 저장소 탐색, 다중 파일 변경, AR planner/reviewer까지 완성한 것은 **아니다**.

## 1. 실제 코드 구조

| 파일 | 역할 |
| --- | --- |
| `hybrid_orchestrator.py` | `HybridOrchestrator`, `HybridPolicy`, `CaseState`: 모델 선택·수정 횟수·공개 테스트·fallback·최종 채점 제어 |
| `scripts/run_hybrid_orchestrator.py` | 기존 벤치마크 `Task` 로드, 단일 GPU 2단계 실행, 검증/최종 결과·로그 저장, 실행 재개 |
| `tests/test_hybrid_orchestrator.py` | GPU 없는 mock 기반 테스트: 수정, fallback, 데이터 누출 방지, 인프라 실패, 재개 등 |

**동작 흐름**

```text
Validation Task (문제 설명 / 공개 테스트 / 별도 최종 테스트)
         │
         ▼
 DiffuCoder + CE LoRA + DARD
         │
         ▼
 공개 테스트 (feedback, 컴파일/기능 테스트)
         ├── 통과 ───────────────────→ 코드 확정
         ├── 모델/하네스 오류 ────────→ 미확정 상태로 기록, fallback 금지
         └── 코드 오류
               │
               ▼
          DARD 재생성 (기본 최대 2회)
               │
               ├── 통과 ─────────────→ 코드 확정
               └── 반복 오류 ────────→ AR 모델 Qwen2.5-Coder-7B-Instruct
                                       │
                                       └── 공개 테스트 → 코드 확정

 [모든 모델 결정 완료 / 더 이상 생성·수정하지 않음]
         ▼
 봉인된 최종 평가 (sealed final grading)
         ▼
 case_results.jsonl + summary.json
```

**절대 중요한 규칙:** 최종 테스트 결과는 모델의 수정 프롬프트나 fallback 판단에 사용하지 않는다. 공개 테스트가 통과해도 최종 테스트는 실패할 수 있으며, 최종 테스트 실패를 이유로 모델을 다시 실행하지 않는다.

## 2. 서버에서 먼저 준비

프로젝트 루트에서 실행한다. 기존 README의 데이터 준비/모델 다운로드/Conda 환경 설정을 마친 상태를 전제로 한다.

```bash
# GPU 없이 입력 데이터와 실행 계획만 확인
python scripts/run_hybrid_orchestrator.py \
  --dry-run --limit 3 --output /data/hybrid-dard/results/hybrid-dry-run

# 실제 CE-only 학습 weight (Git LFS가 필요)
# 주의: ZIP 압축 해제 폴더에는 .git이 없어서 git lfs pull을 실행할 수 없음.
# 원래 GitHub 저장소를 git clone 한 폴더(.git 존재)에서 아래 명령을 실행:
git lfs install
git lfs pull
# 그곳의 실제 adapter_model.safetensors를 이 ZIP 프로젝트 경로로 복사하거나,
# 실행 명령에 --adapter-path /실제/어댑터/폴더 를 지정할 것.
ls -lh artifacts/ce-only-r32-1200-v1/adapter/adapter_model.safetensors
```

**주의 — 업로드된 ZIP 안에는 진짜 LoRA weight 대신 134바이트 Git LFS 포인터만 들어 있다.** 실제 학습된 약 323MB weight를 **원본 Git 저장소에서** `git lfs pull`로 받아 이 프로젝트에 복사하거나, 실제 weight가 있는 위치를 `--adapter-path`로 지정해야 한다. 스크립트는 포인터를 확인하고 실행을 막는다. 관련 base model도 서버 캐시 또는 Hugging Face에서 준비해야 한다.

아래 명령은 기존 CE-only 보고서의 cpGRPO 기반 모델, LoRA, DARD 정책(`block=128`, `steps=64`, `tau_c=.4`, `tau_u=.75`, `transfer=8`, `resample_then_verify/2`)을 기본값으로 적용한다. **새로운 실험으로 재실행하는 것이며 기존 35.16% 결과를 재현하거나 개선했다는 뜻은 아니다.**

```bash
# 기본: validation 문제 3개, DARD 최초 생성 + 최대 2회 수정 → AR 1회
/data/hybrid-dard/envs/inference/bin/python scripts/run_hybrid_orchestrator.py \
  --tasks-file artifacts/ce-only-r32-1200-v1/data/validation_tasks.jsonl \
  --mode hybrid --limit 3 --device cuda:0 \
  --output /data/hybrid-dard/results/hybrid-validation-smoke
```

모델이 아직 로컬 캐시에 없으면 기존 `scripts/download_models.py` 등의 명령으로 다운로드하고, 필요한 경우에만 `--allow-download` 옵션을 사용한다. `--adapter-path`로 다른 실제 체크포인트를 지정할 수 있다. `--base-diffusion`은 의도적으로 학습 어댑터를 **제외**해 비교할 때만 사용한다.

## 3. 같은 Validation 데이터에서 비교군 실행

결과 디렉터리는 **서로 달라야 한다.** 두 모델의 계산 시간이나 정확도 비교에서는 테스트·생성 예산 등을 고정한다.

```bash
# A. AR 1회 생성
python scripts/run_hybrid_orchestrator.py --mode ar_only --limit 3 \
  --output /data/hybrid-dard/results/hybrid-ar-only

# B. AR 1회 생성 + 최대 2회 AR 수정 (재시도 기회가 동일한 비교군)
python scripts/run_hybrid_orchestrator.py --mode ar_repair --max-ar-repairs 2 --limit 3 \
  --output /data/hybrid-dard/results/hybrid-ar-repair

# C. DARD 최초 생성 + 최대 2회 DARD 수정
python scripts/run_hybrid_orchestrator.py --mode dard_repair --max-dard-repairs 2 --limit 3 \
  --output /data/hybrid-dard/results/hybrid-dard-repair

# D. DARD 최초 생성 + 최대 2회 수정 + AR 1회 fallback
python scripts/run_hybrid_orchestrator.py --mode hybrid --max-dard-repairs 2 --max-ar-repairs 0 \
  --limit 3 --output /data/hybrid-dard/results/hybrid-full
```

검증을 반복할 때는 Validation에서 횟수/설정을 선택한다. 최종 Holdout은 정책을 완전히 확정한 후 별도 경로에서 한 번 수행한다. 안전 확인용으로 `--allow-holdout` 옵션이 필요하다.

```bash
python scripts/run_hybrid_orchestrator.py \
  --tasks-file artifacts/ce-only-r32-1200-v1/data/holdout_tasks.jsonl \
  --allow-holdout --mode hybrid --limit 0 \
  --output /data/hybrid-dard/results/hybrid-holdout-final
```

실험이 중단된 경우 **동일한 코드·설정·문제파일**로 `--resume`을 덧붙인다. 변경된 설정과 같은 출력 디렉터리의 혼합을 거부한다. 이전에 완료된 문제/단계는 다시 생성하지 않는다.

## 4. 결과물과 지표

| 파일 | 내용 |
| --- | --- |
| `config.json` | 고정된 문제·모델·정책·코드 hash |
| `dard_progress.jsonl` | DARD 단계가 끝난 각 문제 상태 (AR 필요 여부 포함) |
| `ar_progress.jsonl` | AR Fallback(또는 AR-only) 단계 기록 |
| `case_results.jsonl` | 최종 코드·공개 테스트 기록·봉인된 최종 채점·호출 횟수 |
| `phase_events.jsonl` | 모델 로딩과 전환 비용, phase 경과 시간 |
| `summary.json` | 최종 해결률, 평가된 문제 수, 미확정/인프라 오류, fallback 사용률, 언어별 결과 |

- **Final solve rate**: 최종 테스트가 성공한 문제 수 / 최종 채점이 실제로 된 문제 수. 인프라 오류는 별도 미확정으로 기록.
- **Fallback rate**: AR이 실제로 호출된 문제 수 / 전체 선택 문제 수.
- **Summed active wall time**: 모델 호출과 공개 테스트 및 최종 테스트의 개별 활성 시간 합. **모델 로딩·전환은 포함하지 않음**. 모델 로딩 비용은 `backend_model_load_wall_s`로 별도 측정.
- **실시간 사용자 체감 latency와는 다름**: 한 GPU에서 모델 로드를 반복하지 않기 위해 전체 DARD 문제를 먼저 처리하고, AR이 필요한 문제들을 한꺼번에 처리한다. 따라서 대기/큐잉 시간을 배제한 활성 시간은 실제 1개 요청의 end-to-end wall latency가 아니다. 실시간 API 환경의 latency 비교는 별도 실험 필요.

## 5. 현재 설계의 한계 (최종발표 때 반드시 언급)

1. **공개 기능 테스트가 없는 문제가 대부분이다.** 번들 Validation 273개 중 48개만 공개 기능 테스트가 있고, 나머지 225개는 공개 피드백 단계에서 문법/컴파일 검사만 가능하다. 이 225개에서는 로직이 틀려도 컴파일이 되면 일단 코드가 확정되어 AR Fallback이 호출되지 않을 수 있다. 따라서 `DARD+Repair+AR fallback`의 **기능 오류 자동 수정 능력이 아직 모든 문제에서 검증된 것은 아니다.** 새롭게 공개 테스트를 구성하는 경우 평가 데이터 누출 없이 Validation 단계에서만 결정해야 한다.
2. **최종 테스트를 모델에 보여주지 않는다.** 최종 grading의 실패 이유로 수정을 지시하지 않으므로 기존 평가 프로토콜을 유지한다.
3. **원래 제안한 AR planner/reviewer와 저장소 수준 도구는 포함하지 않는다.** 이번 구현은 함수 단위 agent orchestrator의 MVP이다.
4. **Docker 보안 샌드박스가 아니다.** 기존 `evaluation.py`는 임시 디렉터리와 실행 시간/출력 제한을 제공하지만 OS 권한이 격리된 적대적 코드 실행 환경은 아니다. 신뢰할 수 없는 코드 실행 시 별도 컨테이너/VM 격리가 필요하다.
5. **GPU 모델 실행은 이 코드로 아직 검증되지 않았다.** Mock 테스트는 실제 코드 흐름/피드백 분리/모델 생명주기를 확인하지만, 진짜 7B checkpoint와 전체 벤치마크에서의 성공·속도는 서버 측 실행으로 확인해야 한다.

## 6. GPU 없이 개발 로직 검증

```bash
python -m unittest tests.test_hybrid_orchestrator -v
```

단위 테스트로 검증하는 내용: DARD public-feedback repair, DARD→AR fallback, hidden grading 정보 비사용, 평가 인프라 오류 처리, 미완료 상태이더라도 공개 테스트 통과 시 오동작 방지, 단일 GPU에 한 모델만 적재, restart/resume 설정 무결성.
