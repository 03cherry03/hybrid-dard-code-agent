# HybridDARD Orchestrator — 최종 업로드 통합본

기존 **V3 오케스트레이터와 MBPP80 유형별 비교 실행기**를 하나로 정리한 소스 배포본입니다.
압축을 해제하면 `hybrid-dard-workspace/` 하나가 생기며, 이전 patch ZIP을 다시 적용할 필요가 없습니다.

## 1. 구현 범위

함수 단위 코드 생성·수정 파이프라인입니다. DARD로 생성한 코드를 공개 테스트로
확인하고, 정책에 따라 DARD repair와 AR fallback을 수행한 뒤 최종 테스트로 채점합니다.
최종 채점 결과는 repair나 fallback 판단에 되돌려 보내지 않습니다.

다섯 비교 모드를 지원합니다: `ar_only`, `ar_repair`, `dard_only`, `dard_repair`, `hybrid`.
V3에는 uncertainty routing, AR 출력 길이 초과 시 재생성, 동일한 수정 반복 중단,
공개 테스트를 통과한 후보 보존이 포함됩니다.

구현은 함수 단위 MVP입니다. AR planner/reviewer를 포함한 저장소 전체 변경 에이전트가
완성되었다는 의미는 아닙니다. 세부 동작은 `code/docs/HYBRID_ORCHESTRATOR_KO.md`와
`README_ORCHESTRATION_V3.md`를 참고하세요.

## 2. 폴더 구성

| 경로 | 역할 |
| --- | --- |
| `code/orchestration/hybrid_orchestrator.py` | 모델 전환, repair, fallback, 최종 채점 제어 |
| `code/scripts/run_hybrid_orchestrator.py` | 공통 CLI와 실험 실행·재개 |
| `code/scripts/run_windows_5060ti*.py` | Windows demo / 12×5 / MBPP50·80 실행 |
| `code/tests/` | 기존 CPU 단위 테스트 |
| `code/artifacts/` | 기존 CE-only 실험의 설정·데이터·기록 |
| `data/` | frozen data, demo, 공개 테스트, MBPP80 catalog |
| `out/` | 실행 시 새로 만들어지는 결과의 저장 위치 |
| `run_hybrid_profile_grade_h100_4gpu.sbatch` | Linux H100 4-GPU 실행 템플릿 |
| `VALIDATION_REPORT_KO.md` | 이번 패키징의 실제 검증 결과 |
| `PACKAGE_MANIFEST.json` | 배포 파일 목록·SHA-256·원본 출처 |

## 3. Windows에서 실행

압축을 푼 **`hybrid-dard-workspace` 폴더 안에서 PowerShell을 여세요.**
Python 3.11 x64와 Python launcher(`py`)가 필요합니다.

### 모델 없이 입력·실행 계획 확인

```powershell
py -3.11 code\scripts\run_windows_5060ti_12x5.py --dry-run
py -3.11 code\scripts\run_windows_5060ti_mbpp80.py --dry-run
```

GPU나 모델을 불러오지 않습니다. `out/`에 실행 계획과 선택한 입력 파일을 기록할 수
있으며, 실제 추론 결과는 만들지 않습니다.

### GPU 환경 설치 및 실행

```powershell
.\setup_windows_5060ti.cmd
.\run_windows_5060ti_12x5.cmd --dry-run
.\run_windows_5060ti_12x5.cmd --allow-local-code-execution
```

설치 명령은 `.venv_5060ti`를 만들고 GPU 추론 패키지를 설치합니다. 같은 폴더에 정상
설치된 환경이 있으면 설치를 반복할 필요가 없습니다. 실제 첫 실행에서는 캐시에 없는
base model을 다운로드할 수 있습니다.

생성 코드는 로컬 Python 프로세스로 실행됩니다. 이 실행기는 OS 보안 sandbox가 아니며,
`--allow-local-code-execution`은 실제 코드 실행을 허용하는 기존 옵션입니다.

| 실행 | 명령 | 내용 |
| --- | --- | --- |
| 작은 demo | `.\run_windows_5060ti.cmd --allow-local-code-execution` | 1문제 Hybrid smoke run |
| V3 오케스트레이터 비교 | `.\run_windows_5060ti_12x5.cmd --allow-local-code-execution` | 개발용 12문제 × 5모드 |
| 유형별 모델 비교 | `.\run_windows_5060ti_mbpp80.cmd --allow-local-code-execution` | 별도 80문제 × AR/DARD 2모드 |
| 유형별 작은 비교 | `.\run_windows_5060ti_mbpp80.cmd --size 50 --allow-local-code-execution` | 50문제 × 2모드 |

Windows runner의 기본은 **4-bit base DiffuCoder cpGRPO + Qwen AR**입니다.
CE-only LoRA를 적용한 Linux 기본 설정과 구분하세요. 기존 설정을 바꾸지 않았으며,
AR 384-token / length retry 768-token, DARD 128-token 설정도 유지했습니다.

결과는 `out/` 아래 새 실행 폴더에 기록됩니다. 자세한 방법과 해석은
`README_WINDOWS_5060TI_KO.md`, `README_ORCHESTRATION_V3.md`,
`README_WINDOWS_MBPP80_KO.md`에 있습니다.

## 4. Linux / Slurm에서 실행

workspace 루트에서 모델 없는 명령 구성 점검:

```bash
DRY_RUN=1 bash run_hybrid_profile_grade_h100_4gpu.sbatch
```

실제 서버 준비는 `RUN_KO.md`를 따릅니다. Slurm 파일의 partition, account, GPU 종류와
자원 요청량은 기존 서버의 예시이므로 사용하는 cluster 설정에 맞게 바꿉니다.
`out/` 폴더는 로그 경로에 필요하며 이 ZIP에 포함되어 있습니다.

Linux 기본 CE LoRA 실험은 **실제 adapter weight**가 필요합니다.
ZIP의 두 `adapter_model.safetensors`는 모두 **134-byte Git LFS pointer**이며 실제
가중치가 아닙니다. 실제 weight를 가진 원본 Git clone에서 받아
`data/models/ce-only-r32-1200-v1/adapter/`에 배치하거나 `ADAPTER_PATH`로 지정하세요.
`BASE_DIFFUSION=1`은 LoRA를 의도적으로 제외하는 별도 실험 설정입니다.

## 5. GitHub에 소스로 올릴 때

저장소 루트에 **`hybrid-dard-workspace` 내부 내용**을 넣으면 됩니다.
`code/`, `data/`, `out/`의 상대 구조는 유지하세요. ZIP 자체를 제출하는 경우에는
이 배포 ZIP 하나를 사용하면 됩니다.

`.gitignore`는 실행에 필요한 demo·frozen·public tests·MBPP80 catalog를 포함하고,
새 실험 결과와 cache·설치 환경을 제외하도록 수정했습니다. `.gitattributes`는 hash
검증에 쓰이는 데이터의 줄바꿈 변환을 방지하고 adapter 경로를 Git LFS로 표시합니다.
실제 대용량 모델 weight를 일반 Git 파일로 올리지 마세요.

중복된 구버전 프로젝트, 이전 V2 실행 결과인 `diagnostics.zip`, 생성된 dry-run 결과,
가상환경 및 cache는 배포 ZIP에서 제외했습니다. 기존 `code/artifacts/` 기록은 보존했습니다.

## 6. 재현 확인과 결과 해석

GPU 없는 오케스트레이터 관련 테스트:

```powershell
Set-Location code
py -3.11 -B -m unittest tests.test_hybrid_orchestrator tests.test_hybrid_gpu_reporting tests.test_orchestration_v3 tests.test_windows_mbpp12_public_tests tests.test_windows_mbpp80 -v
Set-Location ..
```

Linux에서는 같은 명령의 `py -3.11 -B`를 `python3 -B`로 바꾸면 됩니다.
전체 프로젝트의 다른 테스트에는 PyTorch 등 추가 의존성이 필요할 수 있습니다.

이번 배포는 기존 구현과 원본 입력을 묶은 패키징 결과입니다. **새 GPU 추론이나 성능
측정은 수행하지 않았습니다.** 12문제 결과는 개발용 비교이며, MBPP80은 기존 validation
47개와 holdout 33개를 사용한 맞춤형 cohort입니다. 공식 MBPP Pass@1 또는 미사용
holdout 성적으로 해석하지 않습니다. 검증 기록은 `VALIDATION_REPORT_KO.md`에 있습니다.
