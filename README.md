# HybriDARD Orchestrator V3

**DARD 코드 생성 → 공개 검사 → repair → AR fallback → 최종 채점**

HybriDARD Orchestrator는 DiffuCoder에 DARD decoding을 적용해 코드를 생성하고, 공개 테스트와 생성 상태를 바탕으로 추가 수정이나 Qwen AR 모델 호출을 결정하는 **함수 단위 코드 생성·수정 프로토타입**입니다. 다섯 비교 모드로 정확도, 모델 호출 수, 처리시간, 오류 탐지와 복구를 분석합니다.

이 문서는 **`orchestrator_v3` 브랜치의 루트 README**입니다. 프로젝트 전체 개요와 기본 모델 비교·CE-only 학습 기록은 [`main` 브랜치](https://github.com/03cherry03/hybrid-dard-code-agent/tree/main)를 참고하세요.

| 실행 구성 | 목적 |
| --- | --- |
| **Windows MBPP12 × 5모드** | 공개 테스트·uncertainty routing·repair·AR fallback 비교 |
| **Windows MBPP80 × 2모드** | 기존 12문제와 겹치지 않는 문제에서 AR·DARD의 성능과 상호보완성 분석 |
| **Linux H100 × 4 GPU** | Python·Rust·JavaScript·C++의 언어별 독립 평가와 DARD profiling |

## 목차

- [동작 원리](#동작-원리)
- [비교 모드와 실행 설정](#비교-모드와-실행-설정)
- [데이터와 평가 원칙](#데이터와-평가-원칙)
- [실험 결과](#실험-결과)
- [Windows 실행](#windows-실행)
- [Linux H100 실행](#linux-h100-실행)
- [코드 구조와 결과 파일](#코드-구조와-결과-파일)
- [검증과 현재 한계](#검증과-현재-한계)
- [상세 문서와 참고 자료](#상세-문서와-참고-자료)

## 동작 원리

### Hybrid 처리 흐름

아래는 **Windows MBPP12 V3의 기본 Hybrid 정책**입니다. Linux 프로필은 repair 예산과 활성화된 옵션이 다릅니다.

```mermaid
flowchart TD
    P["문제 설명"] --> D["DARD 코드 생성"]
    D --> C{"공개 실패 또는 불확실성 신호?"}
    C -- "없음" --> S["공개 검사 기준으로 후보 선택"]
    C -- "있음" --> R["DARD repair: 최대 1회"]
    R --> C2{"신호가 남는가?"}
    C2 -- "없음" --> S
    C2 -- "있음" --> A["AR fallback 및 필요시 길이 재시도"]
    A --> S
    S --> F["최종 코드 고정"]
    F --> T["Sealed tests로 최종 채점"]
```

**공개 검사**는 문법·컴파일 확인과 문제별 공개 기능 테스트를 사용합니다. `dard_repair`와 `hybrid`는 uncertainty routing이 활성화된 경우 DARD의 미완료 상태, 남은 mask, 낮은 verified-token confidence도 추가 시도의 신호로 사용합니다. Windows MBPP12의 기본 confidence 임계값은 `0.85`이며, 코드의 정답 확률로 보정된 값은 아닙니다.

**DARD**는 토큰을 Masked(M), Candidate(C), Unmasked(U) 상태로 구분하고 후보 검증과 remasking을 수행하는 decoding 방법입니다. 이 저장소는 Dream 계열 DiffuCoder에 맞춘 독립 adapter 구현을 사용합니다. 토큰 검증 통과와 코드의 최종 테스트 통과는 별개입니다. [DARD 구현](code/dard_decoder.py) · [원 논문](https://arxiv.org/abs/2608.26574)

### V3의 주요 기능

- **공개 테스트 계약 점검:** 문제 설명이 뒷받침하는 조건으로 테스트를 구성하고, 명세가 일부 불충분한 문제를 따로 기록합니다.
- **모델별 토큰 예산:** Windows MBPP12·80에서는 DARD 128토큰, AR 384토큰을 사용합니다.
- **AR length retry:** 길이 제한으로 종료된 AR 출력을 최대 768토큰으로 한 번 새로 생성합니다. 일반 repair 예산과 별도입니다.
- **동일 코드 반복 중단:** 같은 decoder가 직전과 동일한 코드를 반환하고 공개 실패·불확실성·길이 제한 종료 상태가 남으면 추가 반복을 중단합니다.
- **공개 통과 후보 보존:** 뒤의 repair나 fallback 결과가 공개 검사에 실패하면 앞서 공개 검사를 통과한 후보를 복구할 수 있습니다.
- **최종 채점 피드백 분리:** 최종 코드를 선택한 뒤 sealed tests를 실행하며, 그 결과로 repair·fallback·후보 선택을 변경하지 않습니다.

AR fallback은 상황에 따라 입력이 달라집니다. 공개 검사 실패 시에는 이전 코드와 공개 오류를 전달할 수 있고, 공개 검사는 통과했지만 DARD가 불확실한 경우에는 원래 문제로 독립적인 해답을 요청합니다. 공개 통과 후보가 양쪽 모델에 있으면 AR 후보를 우선합니다. 인프라 오류는 코드 오답과 구분해 `unknown_infrastructure`로 기록하며, 이를 이유로 fallback하지 않습니다. [정책 구현](code/orchestration/hybrid_orchestrator.py)

단일 GPU에서는 전체 DARD 작업을 처리한 뒤 모델을 해제하고 AR이 필요한 문제를 처리합니다. 두 7B 모델을 동시에 적재하지 않는 방식이며, 문제별 활성 시간의 합은 사용자 한 요청의 실제 end-to-end 지연 시간과 다릅니다.

## 비교 모드와 실행 설정

### 다섯 비교 모드

아래 호출 한도는 **Windows MBPP12 V3 기본값**이며, 실제 호출 수는 공개 검사와 생성 상태에 따라 줄어듭니다.

| 모드 | 처리 방식 | 문제당 최대 모델 호출 |
| --- | --- | --- |
| `ar_only` | AR 생성, 필요하면 길이 재시도 | AR 2회 |
| `ar_repair` | AR 생성 + 일반 repair 최대 2회 + 길이 재시도 최대 1회 | AR 4회 |
| `dard_only` | DARD 생성 후 최종 채점 | DARD 1회 |
| `dard_repair` | DARD 생성 + 공개 실패·불확실성에 따른 repair 최대 1회 | DARD 2회 |
| `hybrid` | DARD 생성·repair 후 필요한 문제에 AR fallback | DARD 2회 + AR 2회 |

`only`는 일반 repair와 모델 전환을 하지 않는 모드명입니다. **AR length retry는 `ar_only`에도 적용**되므로 반드시 한 번만 생성한다는 뜻은 아닙니다. 모델 호출 수는 DARD 내부의 denoising step이나 forward 횟수와 구분합니다.

### 실행기별 기본 설정

Diffusion 모델은 [`apple/DiffuCoder-7B-cpGRPO`](https://huggingface.co/apple/DiffuCoder-7B-cpGRPO), AR 모델은 [`Qwen/Qwen2.5-Coder-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)입니다.

| 항목 | Windows MBPP12 | Windows MBPP80 | Linux H100 |
| --- | --- | --- | --- |
| 기본 비교 | 5모드 | AR-only / DARD-only | 5모드 |
| 기본 입력 | Python MBPP 12문제 | Python MBPP 80문제 | 4개 언어 × 3문제 |
| 정밀도 | 4-bit NF4 | 4-bit NF4 | BF16 |
| CE-only LoRA | 미적용 | 미적용 | 기본 적용 |
| DARD / AR 출력 예산 | 128 / 384토큰 | 128 / 384토큰 | 512 / 512토큰 |
| AR 길이 재시도 | 768토큰, 최대 1회 | 768토큰, 최대 1회 | 기본 비활성화 |
| DARD block / steps per block | 64 / 최대 16 | 64 / 최대 16 | 128 / 최대 64 |
| DARD repair | 최대 1회 | 0회 | 최대 2회 |
| AR 일반 repair | `ar_repair` 최대 2회, Hybrid 0회 | 0회 | `ar_repair` 최대 3회, Hybrid 0회 |
| Uncertainty routing | `dard_repair`·`hybrid`에서 활성화 | 비활성화 | 기본 비활성화 |
| 동일 코드 반복 중단 | 활성화 | 활성화하나 일반 repair 없음 | 기본 비활성화 |

작은 demo 실행기 `run_windows_5060ti.cmd`는 별도 설정입니다. 기본 1문제이며 AR·DARD 모두 128토큰, uncertainty routing·AR length retry·동일 코드 반복 중단은 기본 비활성화입니다.

## 데이터와 평가 원칙

### Windows 데이터

| 구분 | MBPP12 | MBPP80 |
| --- | --- | --- |
| 목적 | 오케스트레이션 정책과 복구 동작 분석 | 두 모델의 성능·상호보완성 분석 |
| 계획된 최종 제출 수 | 12 × 5모드 = 60개 | 80 × 2모드 = 160개 |
| 구성 | 정책 개발 중 검토한 12문제 | 기존 12문제를 제외한 validation 47 + 이전 holdout 33문제 |
| 공개 기능 테스트 | 12문제 모두 있음 | 없음. 공개 단계는 문법 검사 |
| 일반 repair / fallback | 모드에 따라 수행 | 수행하지 않음 |
| 해석 | 개발용 실험 | 맞춤형 개발·분석 cohort |

MBPP12의 공개 테스트는 [`windows_mbpp12_public_v2.json`](data/public_tests/windows_mbpp12_public_v2.json)을 사용합니다. 6문제는 명세가 명확하고, 6문제는 일부 명세가 불충분해 prompt에서 정당화할 수 있는 조건만 검사합니다. 파일명의 `v2`는 공개 테스트 fixture 버전이며, 오케스트레이터 V3와 구분합니다.

MBPP80는 정수·비트 12개, 수학·기하·통계 13개, 문자열·정규식 14개, 리스트·시퀀스 12개, 구조화 데이터 10개, 정렬·빈도·lambda 10개, 조합·DP·재귀 9개입니다. 유형·난도 태그는 prompt 기반 수동·휴리스틱 분류입니다. [`문제 목록`](data/mbpp80/MBPP80_problem_list.csv) · [`catalog`](data/mbpp80/catalog.json)

두 실험은 공식 MBPP 전체 평가 또는 독립적인 공식 Pass@1 결과가 아닙니다. MBPP80에 사용한 이전 holdout 33문제도 분석 이후에는 개발에 노출된 데이터로 취급합니다.

### Linux 데이터와 공개·최종 평가 분리

Linux 기본 12문제는 Python·Rust·JavaScript·C++에서 각각 3문제를 선택한 것으로, Windows MBPP12와 다릅니다. 전체 validation은 273개 task이며 언어별 Python 113 / Rust 50 / JavaScript 55 / C++ 55개입니다. 공개 기능 테스트가 있는 문제는 48개이고 나머지 225개는 주로 문법·컴파일 검사에 의존합니다. [Linux 평가 설명](RUN_KO.md)

공개 테스트 결과와 허용된 생성 진단만 repair·routing에 사용합니다. **최종 코드를 고정한 뒤 실행하는 sealed tests의 assertions와 결과는 생성 prompt·repair 피드백·후보 선택에 사용하지 않습니다.** 이는 프로그램 흐름에서의 논리적 분리입니다. 원본 task 파일에 최종 테스트가 존재하며 OS 권한으로 접근을 격리하는 구조는 아닙니다.

## 실험 결과

> **수치의 출처:** 아래 Windows 표는 프로젝트에서 제공된 실험 요약을 반영한 것입니다. 대응하는 V3·MBPP80 원시 `case_results.jsonl`과 실행 manifest는 확인한 브랜치에 포함되어 있지 않아, 공개 저장소만으로 모든 수치를 재계산할 수는 없습니다. 기존 `diagnostics.zip`은 AR 128토큰 설정의 **V2 결과**이며 아래 표의 근거 로그와 다릅니다.

### MBPP12 — 오케스트레이션 비교

참조 환경은 RTX 5060 Ti 16GB, 4-bit 모델입니다. 시간은 모델 로딩·대기를 제외한 문제별 활성 처리시간의 누적값입니다.

| 방법 | 최종 테스트 통과 | 모델 생성 호출 수 | 누적 처리시간 |
| --- | ---: | ---: | ---: |
| DARD only | 7/12 · 58.33% | 12 | 31.93 s |
| DARD + repair | 7/12 · 58.33% | 13 | 36.19 s |
| AR only | **9/12 · 75.00%** | 12 | **24.78 s** |
| AR + repair | 미보고 | 13 | 29.17 s |
| Hybrid | **8/12 · 66.67%** | 14 | 40.18 s |

AR + repair의 최종 통과 수는 제공된 요약에 없어 추정하지 않았습니다.

제공된 문제별 분석에서는 Hybrid가 DARD의 정답 7개를 유지하고 **MBPP #314를 AR fallback으로 추가 해결**했습니다. **#228은 AR 단독으로 해결 가능했지만 전환 신호가 발생하지 않아** DARD의 오답이 선택됐습니다. Hybrid의 공개 테스트 통과는 12/12, 최종 테스트 통과는 8/12였으며, 명확한 명세 그룹은 6/6, 일부 명세가 불충분한 그룹은 2/6이었습니다.

이 결과는 공개 검사의 탐지 범위가 실제 복구 가능성을 제한할 수 있음을 보여주는 사례입니다. 해당 실험에서 Hybrid는 DARD 단독보다 한 문제를 더 해결했지만, AR 단독보다 정확하거나 빠르지는 않았습니다.

### MBPP80 — 모델 상호보완성

이 실험은 **AR-only와 DARD-only 비교**이며 Hybrid 실행 결과를 포함하지 않습니다.

| 지표 | AR only | DARD only |
| --- | ---: | ---: |
| 최종 테스트 통과 | **45/80 · 56.25%** | 32/80 · 40.00% |
| 누적 처리시간 | **174.29 s** | 221.26 s |
| 문제당 평균 처리시간 | **2.18 s** | 2.77 s |

| 정답 조합 | DARD 통과 | DARD 실패 |
| --- | ---: | ---: |
| AR 통과 | 28 | 17 |
| AR 실패 | 4 | 31 |

AR이 맞힌 45문제와 DARD만 맞힌 4문제를 합치면 **49/80 = 61.25%**입니다. 이는 두 단독 실행의 정답을 사후에 완벽히 선택한다는 가정의 **oracle 선택 상한**입니다. 실제 Hybrid 점수나, repair로 새 코드를 만드는 모든 정책의 성능 상한을 의미하지 않습니다.

현재 요약에서는 AR의 평균 성능이 더 높고 DARD만 해결한 문제도 관찰됩니다. 다음 과제는 이런 상호보완성을 최종 정답을 모르는 상황에서 감지하고 추가 호출 비용과 함께 평가하는 것입니다.

## Windows 실행

### 1. 브랜치 받기

**Python 3.11 x64와 `py` launcher**가 필요합니다. 실제 추론은 CUDA 사용 가능한 NVIDIA GPU를 사용하며, 참조 환경은 RTX 5060 Ti 16GB입니다.

PowerShell에서:

```powershell
git clone --branch orchestrator_v3 --single-branch https://github.com/03cherry03/hybrid-dard-code-agent.git hybrid-dard-orchestrator
Set-Location hybrid-dard-orchestrator
```

GitHub Desktop으로 이미 받았다면 `orchestrator_v3`를 선택하고 `code/`, `data/`, `.cmd` 파일이 있는 저장소 루트에서 PowerShell을 엽니다.

### 2. 모델 없이 실행 계획 확인

```powershell
py -3.11 code\scripts\run_windows_5060ti_12x5.py --dry-run
py -3.11 code\scripts\run_windows_5060ti_mbpp80.py --dry-run
```

Dry run은 모델을 적재하거나 생성 코드를 실행하지 않습니다. 입력과 실행 명령을 점검하고 `out/`에 계획 파일을 기록합니다. MBPP12에서는 공개 기능 테스트 12/12, 불충분 명세 6/12가 표시됩니다.

### 3. GPU 환경 설치와 실제 실행

```powershell
.\setup_windows_5060ti.cmd
```

설치기는 `.venv_5060ti`에 PyTorch 2.7.1의 CUDA 12.8 wheel, Transformers 4.51.3 및 4-bit 추론 의존성을 설치합니다. [정확한 의존성](setup_windows_5060ti.cmd)

실제 평가는 생성된 Python 코드를 로컬 프로세스에서 실행하며 OS sandbox를 제공하지 않습니다. 아래 `--allow-local-code-execution`은 해당 실행을 허용하는 옵션입니다. 첫 실행에서는 캐시에 없는 base model을 다운로드할 수 있습니다.

```powershell
# 12문제 × 5모드
.\run_windows_5060ti_12x5.cmd --allow-local-code-execution

# 별도 80문제 × AR/DARD 2모드
.\run_windows_5060ti_mbpp80.cmd --allow-local-code-execution
```

작게 시작하거나 설정을 명시하려면:

```powershell
# 1문제 Hybrid demo: MBPP12와 기본 설정이 다름
.\run_windows_5060ti.cmd --allow-local-code-execution

# MBPP80 catalog에서 50문제만 선택
.\run_windows_5060ti_mbpp80.cmd --size 50 --allow-local-code-execution

# MBPP12 설정을 명시한 dry run
.\run_windows_5060ti_12x5.cmd --dry-run --ar-tokens 384 --ar-length-retry-tokens 768 --max-dard-repairs 1 --max-ar-repairs 2
```

### 4. 결과와 재개

결과는 `out/windows_5060ti_12x5_시간/` 또는 `out/windows_5060ti_mbpp80_시간/` 아래 생성됩니다. **MBPP80는 `--output`과 `--resume`으로 동일 실행을 재개**할 수 있습니다. 다음 경로는 실제 중단된 실행 폴더로 바꿉니다.

```powershell
.\run_windows_5060ti_mbpp80.cmd --output ".\out\windows_5060ti_mbpp80_실제폴더명" --resume --allow-local-code-execution
```

50문제로 시작했다면 재개 시에도 `--size 50`을 지정하고 사용한 토큰·시간 설정을 유지합니다. **MBPP12의 12×5 wrapper에는 `--resume`이 없으므로** 다시 실행할 때 새 output 폴더를 사용합니다. Dry run도 계획 파일을 작성하므로, 직접 `--output`을 지정했다면 실제 실행용으로 새 경로를 선택합니다. 공통 오케스트레이터 CLI의 재개 방법은 [구현 가이드](code/docs/HYBRID_ORCHESTRATOR_KO.md)를 참고합니다.

MBPP80의 AR·DARD 두 모드가 모두 완료됐다면, 모델 추론 없이 보고서만 다시 만들 수 있습니다.

```powershell
py -3.11 code\scripts\run_windows_5060ti_mbpp80.py --report-only ".\out\완료된_실행폴더"
```

## Linux H100 실행

`orchestrator_v3` 브랜치의 저장소 루트에서 실행합니다. 환경 준비에는 설치된 Conda가 필요하며, 실제 추론·작업 제출에는 CUDA GPU와 Slurm 환경을 사용합니다.

### 1. 실행 계획과 환경 준비

모델·GPU 없이 Slurm 실행 명령 구성을 확인합니다.

```bash
DRY_RUN=1 PYTHON_BIN=python3 bash run_hybrid_profile_grade_h100_4gpu.sbatch
```

실제 실행 환경 준비:

```bash
bash setup_profile.sh init
bash setup_profile.sh env
bash setup_profile.sh datasets
bash setup_profile.sh hybrid-models
bash setup_profile.sh verify
```

`hybrid-models`는 cpGRPO·Qwen 모델을 준비합니다. `setup_profile.sh models`는 다른 Instruct checkpoint를 준비하는 명령이므로 구분합니다.

### 2. 실제 CE LoRA weight 준비

Linux 기본 실험은 CE-only LoRA를 적용합니다. GitHub 소스 ZIP에서 확인한 `adapter_model.safetensors`는 **134-byte Git LFS pointer**이므로 실제 모델 weight가 필요합니다. Git LFS 원본 객체를 받거나 보유한 실제 adapter를 다음 위치에 준비합니다.

```text
data/models/ce-only-r32-1200-v1/adapter/adapter_config.json
data/models/ce-only-r32-1200-v1/adapter/adapter_model.safetensors
```

별도 adapter 위치는 `ADAPTER_PATH`로 지정할 수 있습니다. `BASE_DIFFUSION=1`은 CE adapter를 제외하는 별도 실험 설정이며, CE LoRA 실행과 결과를 구분합니다. Windows MBPP12·80 기본 실행에는 이 adapter가 필요하지 않습니다.

### 3. 작업 제출

`.sbatch`의 partition·account·GPU 자원 요청을 사용하는 cluster에 맞춘 뒤 제출합니다.

```bash
mkdir -p out
sbatch --export=ALL run_hybrid_profile_grade_h100_4gpu.sbatch
```

기본은 **언어별 3문제 × 4개 언어 × 5모드**입니다. 정확도·시간 비교용 실행과 별도로 각 언어 1문제의 DARD profiling을 수행합니다. GPU 4개는 언어별 독립 추론에 사용되며 DDP 학습이 아닙니다.

전체 validation 273개 task를 평가하려면:

```bash
LIMIT=0 PROFILE_LIMIT=1 sbatch --export=ALL run_hybrid_profile_grade_h100_4gpu.sbatch
```

Profiling의 계측 시간은 기본 비교 시간과 분리해 해석합니다. `sbatch`를 다시 제출하면 새 작업과 결과 폴더가 만들어지며 이전 실행이 자동 재개되지는 않습니다. 상세 자원 설정, 출력과 옵션은 [Linux 실행 안내](RUN_KO.md)에 있습니다.

## 코드 구조와 결과 파일

### 주요 코드와 입력

| 경로 | 역할 |
| --- | --- |
| [`code/orchestration/hybrid_orchestrator.py`](code/orchestration/hybrid_orchestrator.py) | `HybridPolicy`, `CaseState`, 모델 전환·repair·후보 선택·최종 채점 |
| [`code/scripts/run_hybrid_orchestrator.py`](code/scripts/run_hybrid_orchestrator.py) | 공통 CLI, 실행 계획, 모델 phase와 재개 |
| [`code/scripts/run_windows_5060ti.py`](code/scripts/run_windows_5060ti.py) | Windows 공통 모델 실행기 |
| [`code/scripts/run_windows_5060ti_12x5.py`](code/scripts/run_windows_5060ti_12x5.py) | MBPP12 선정·공개 테스트·5모드 실행·집계 |
| [`code/scripts/run_windows_5060ti_mbpp80.py`](code/scripts/run_windows_5060ti_mbpp80.py) | MBPP50·80 선정·2모드 실행·유형별 집계 |
| [`code/scripts/summarize_hybrid_gpu_run.py`](code/scripts/summarize_hybrid_gpu_run.py) | Linux 언어별 GPU 결과 통합 |
| [`data/frozen/`](data/frozen/) | validation·holdout task 원본 |
| [`data/public_tests/`](data/public_tests/) | MBPP12 공개 테스트·명세 계약 |
| [`data/mbpp80/`](data/mbpp80/) | 문제 catalog와 유형 분류 |
| [`code/tests/`](code/tests/) | 오케스트레이션·데이터·집계 단위 테스트 |
| [`out/`](out/) | 실행 시 생성되는 로그·코드·평가 결과 |

### Windows 결과를 읽는 순서

1. **`experiment_manifest.json`**에서 실제 문제 목록, 토큰 예산, 정책과 입력 hash를 확인합니다.
2. **`grade_table.csv`**에서 모드별 통과 수·호출 수·시간을 비교합니다.
3. **`case_comparison.csv`**에서 어느 모델이 어떤 문제를 해결했는지 확인합니다.
4. **`<mode>/case_results.jsonl`**에서 각 시도의 코드·공개 피드백·선택 결과와 최종 채점을 검토합니다.

Linux 결과는 `out/hybrid_grade_profile_<JOBID>/`의 `grade_table.csv`와 `aggregate_summary.json`에서 전체 집계를 확인합니다. 개별 설정과 생성·채점 기록은 `<language>/<mode>/config.json`, `<language>/<mode>/case_results.jsonl`에 있습니다.

추가 출력은 실행기에 따라 다릅니다. 아래 표의 `<mode>/` 경로는 Windows 기준이며 Linux에서는 앞에 `<language>/`가 붙습니다.

| 파일 | 내용 |
| --- | --- |
| `<mode>/config.json` | 공통 오케스트레이터의 정책·입력·주요 코드 hash |
| `<mode>/phase_events.jsonl` | 실제 모델 identity, 로딩·해제와 phase 시간 |
| `<mode>/summary.json` | 통과·실패·인프라 오류와 호출·시간 집계 |
| `public_feedback_table.csv` | MBPP12 공개 실패·추가 호출·길이 재시도·동일 코드 반복 중단 |
| `public_spec_contracts.csv`, `contract_group_table.csv` | MBPP12 명세 계약과 그룹별 결과 |
| `topic_comparison.csv`, `skill_comparison.csv` | MBPP80 유형·기술 태그별 성능 |
| `aggregate_summary.json` | 여러 모드 또는 언어의 통합 집계 |

**지표 해석:** `final_solve_rate_graded`는 채점이 확정된 문제의 통과율이며, `unknown_infrastructure`와 평가 coverage를 함께 확인합니다. `active_wall_s`는 생성 시도·공개 검사·최종 채점 시간의 합으로 모델 로딩과 cohort 대기를 제외합니다. 모델 로딩 시간은 별도 지표로 보고합니다. 이 값은 실제 서비스의 요청별 end-to-end latency가 아닙니다.

## 검증과 현재 한계

### 코드 검증

구현 확인 기준은 [`23ad1b1`](https://github.com/03cherry03/hybrid-dard-code-agent/commit/23ad1b1a93e2ce06dc64c26d94806be4b5e366a7)입니다. 기존 코드 점검에서 다음 5개 모듈의 **CPU 단위 테스트 41개가 통과**했습니다.

```powershell
Set-Location code
py -3.11 -B -m unittest tests.test_hybrid_orchestrator tests.test_hybrid_gpu_reporting tests.test_orchestration_v3 tests.test_windows_mbpp12_public_tests tests.test_windows_mbpp80 -v
Set-Location ..
```

Linux에서는 `py -3.11 -B`를 `python3 -B`로 바꿉니다. 검증 범위는 repair·fallback, 최종 피드백 분리, 후보 보존, length retry, 반복 코드 감지, 데이터 선정과 결과 집계입니다. 모델 없는 demo·MBPP12·MBPP50·80 및 Slurm dry run도 점검했습니다. [검증 기록](VALIDATION_REPORT_KO.md)

CPU 테스트와 dry run은 실제 Windows CUDA 설치, 7B 모델 추론, Slurm 제출 또는 성능 결과의 검증과 별도입니다. 위 Windows 결과 요약을 원시 로그로 재검증했다는 의미는 아닙니다.

### 해석의 한계와 다음 과제

- **오류 탐지:** 공개 테스트가 약하거나 prompt가 불충분하면 최종 오답을 미리 탐지하지 못합니다. 더 나은 공개 계약과 생성 진단이 필요합니다.
- **실험 조건:** Windows에서는 AR과 DARD의 출력 예산이 다르고 Linux는 CE adapter·정밀도·문제 구성이 다릅니다. 조건을 명시하고 설정별 비교로 해석합니다.
- **표본과 노출:** MBPP12는 정책 개발에 사용했고 MBPP80도 맞춤형 개발 cohort입니다. 더 큰 미사용 평가 집합과 반복 실험으로 확장할 필요가 있습니다.
- **결과 공개:** 제공된 V3·MBPP80 요약의 manifest·문제별 원시 로그를 함께 보존하고, 미보고된 AR + repair 정답 수를 확인해야 합니다.
- **구현 범위:** 현재는 함수 단위입니다. 저장소 탐색·다중 파일 수정·AR planner/reviewer는 후속 구현·평가 과제입니다.

## 상세 문서와 참고 자료

| 문서 | 내용 |
| --- | --- |
| [Orchestration V3](README_ORCHESTRATION_V3.md) | V3 변경점·공개 계약·길이 재시도 |
| [Windows MBPP12](README_WINDOWS_12x5.txt) | 12문제 × 5모드 실행 |
| [Windows MBPP80](README_WINDOWS_MBPP80_KO.md) | 50·80문제 유형별 비교와 재개 |
| [Public tests](README_PUBLIC_TESTS_MBPP12.txt) | 공개 테스트 작성 원칙 |
| [Uncertainty routing](README_UNCERTAINTY_ROUTING_KO.txt) | 미완료·confidence 기반 routing |
| [공통 구현 가이드](code/docs/HYBRID_ORCHESTRATOR_KO.md) | 오케스트레이터 상태·CLI·출력 |
| [Linux / H100](RUN_KO.md) | 환경 준비·Slurm·집계·profiling |
| [검증 기록](VALIDATION_REPORT_KO.md) | 실제 코드 점검의 범위 |

- **DARD:** Park et al., *Dependency-Aware Revocable Decoding for Efficient Diffusion Large Language Model Inference.* [arXiv:2608.26574](https://arxiv.org/abs/2608.26574)
- **DiffuCoder:** [공식 저장소](https://github.com/apple/ml-diffucoder) · [cpGRPO 모델](https://huggingface.co/apple/DiffuCoder-7B-cpGRPO)
- **Qwen:** [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)
- **MBPP:** [Google Research 공식 데이터](https://github.com/google-research/google-research/tree/master/mbpp)

현재 브랜치 루트에는 별도 `LICENSE` 파일이 없습니다. 모델·데이터·외부 코드의 사용 조건은 각 원출처를 따릅니다. 결과를 인용할 때는 사용한 커밋과 실험 manifest를 함께 기록합니다.
