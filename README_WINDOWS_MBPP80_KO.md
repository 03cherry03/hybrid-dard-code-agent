# HybridDARD: MBPP 80개 유형별 AR vs DARD 실험

## 핵심

기존 실험에 사용한 MBPP 12문제는 **전부 제외**했습니다. 프로젝트에 이미 포함된 미사용 MBPP 106문제 중 80개를 골라, 7개 기술 범주에 걸쳐 **AR Only와 DARD Only를 먼저 비교**합니다.

- 기본 실행: **80문제 × 2개 모델 = 총 160건의 최종 코드 평가**.
- 50문제만 먼저 실행하려면 `--size 50` (각 범주 최소 7문제).
- 동일한 v3 4-bit 모델 / RTX 5060 Ti 16GB 환경: Qwen2.5-Coder-7B-Instruct (AR), apple/DiffuCoder-7B-cpGRPO (DARD).
- v3와 동일한 생성 토큰 설정: AR 384, 길이 초과 재생성 768, DARD 128, 16 denoising steps.
- 공개 기능 테스트는 **이번에 0개**: 새 유형 실험의 1차 목표가 **두 모델의 독립적 능력과 상호보완성**이므로 Repair/Fallback 없이 평가합니다. 코드 **문법만 먼저 확인**, 원래 제공된 MBPP `test_source`는 **최종 평가에만** 사용합니다.
- **실험 실행은 아직 이 배포 환경에서 수행하지 않았습니다.** GPU 실측 정답률은 사용자의 RTX 5060 Ti에서 실행한 결과가 있어야 판단할 수 있습니다.

### 유형별 문제 수

| 유형 코드 | 의미 | 80개 중 개수 |
|---|---|---:|
| number_bits | 정수·소수/약수·비트 연산 | 12 |
| arith_geometry | 수열·수학 계산·기하·통계 | 13 |
| strings_regex | 문자열 처리·정규표현식 | 14 |
| lists_sequences | 리스트·배열·시퀀스 | 12 |
| structured_data | 튜플·딕셔너리·중첩 구조 | 10 |
| sorting_counting_lambda | 정렬·빈도·lambda 함수 | 10 |
| combinatorial_dp | 조합 탐색·DP·재귀 | 9 |
| **합계** | | **80** |

`data/mbpp80/MBPP80_problem_list.csv`: 실제 선정된 80문제 목록. `data/mbpp80/MBPP80_type_inventory.csv`: 50/80 표본 범주별 구성. 모든 유형과 난도 태그는 **프롬프트 기반 수동/휴리스틱 분류**이며 객관적 난도 측정이 아닙니다.

## PowerShell 실행 (한 줄씩)

이미 설치되어 있는 `hybrid-dard-workspace` 폴더 기준입니다. ***이전 v3 결과는 덮어쓰지 않습니다.***

```powershell
cd "C:\Users\03che\Downloads\HybridDARD_Windows_5060Ti_16GB_full\hybrid-dard-workspace"
Expand-Archive -Path "$HOME\Downloads\HybridDARD_Windows_5060Ti_MBPP80_TypeStudy_patch.zip" -DestinationPath . -Force
.\run_windows_5060ti_mbpp80.cmd --dry-run
```

기본 실행은 80개입니다. 먼저 50개만 점검하려면:

```powershell
.\run_windows_5060ti_mbpp80.cmd --dry-run --size 50
```

**보안:** 이 실험의 최종 채점기는 LLM이 생성한 Python 코드를 OS-level 샌드박스 없이 실행합니다. 파일/인증 정보가 없는 별도의 격리된 Windows VM 또는 일회용 GPU 환경에서만 수행하세요. 아래 명령의 플래그는 해당 위험을 이해한 경우의 명시적 opt-in입니다.

```powershell
.\run_windows_5060ti_mbpp80.cmd --allow-local-code-execution
```

50개 선택 시 (`--size 50`, 별도의 실행 폴더 생성):

```powershell
.\run_windows_5060ti_mbpp80.cmd --size 50 --allow-local-code-execution
```

### 중단되었을 때

실제 실행 출력에 표시된 `out\windows_5060ti_mbpp80_YYYYMMDD_HHMMSS` 폴더 이름을 사용하세요. 완료된 모드는 건너뛰고, 부분 완료된 모드는 기존 시스템의 `--resume`을 사용합니다.

```powershell
.\run_windows_5060ti_mbpp80.cmd --output ".\out\windows_5060ti_mbpp80_실제폴더명" --resume --allow-local-code-execution
```

`--size 50`으로 실행한 경우 재개할 때도 `--size 50`을 지정해야 합니다. 사용했던 다른 토큰 옵션도 동일해야 합니다.

## 결과 위치 및 제출

실행 종료 시 `out\windows_5060ti_mbpp80_시간` 폴더에 아래 파일이 생깁니다.

| 파일 | 내용 |
|---|---|
| `grade_table.csv` | AR/DARD 각각 총 성공률, 호출, 총 처리시간 |
| `topic_comparison.csv` | **7가지 문제 유형별** AR/DARD 성공률·시간·전용 정답 수 |
| `skill_comparison.csv` | regex, bitwise, DP, lambda 등 겹치는 기술 태그별 비교 |
| `case_comparison.csv` | **개별 80문제** 정답/오답, 생성 토큰 수, 시간, 어느 모델만 해결했는지 |
| `difficulty_comparison.csv` | 참고용 주관적 난도 태그별 비교 |
| `RESULTS_KO.txt` | 정답률, 범주별 요약, AR-only/DARD-only 문제 목록 |
| `aggregate_summary.json` | 집계 결과 및 해석상 주의사항 |
| `experiment_manifest.json` | 원본/정책/선정 문제/해시 기록 |
| `ar_only/case_results.jsonl`, `dard_only/case_results.jsonl` | 생성 코드 및 세부 진단 자료 |

**종료 후** `grade_table.csv`, `topic_comparison.csv`, `skill_comparison.csv`, `case_comparison.csv`를 보내면 실제로 DARD가 AR보다 유리한 유형, oracle 상한, GPU 속도 차이를 분석할 수 있습니다. 실패 코드까지 보려면 두 모드의 `case_results.jsonl`을 함께 압축하여 보내세요.

## 연구 해석상의 중요한 제한

1. **MBPP 공식 Pass@1이 아닙니다.** 설치본의 `ce-only-r32-1200-v1` 원본 Validation 47개와 이전에 사용되지 않은 Holdout 33개를 조합한 맞춤형 80문제입니다. 공식 MBPP는 원래 **ID 11~510 테스트, 511~600 검증, 601~974 학습** 구분을 사용하지만 이 맞춤형 선택은 이를 혼합합니다. 공식 MBPP 점수와 직접 비교하지 마세요.
2. **26개의 설치본 Holdout MBPP 문제는 미사용 상태로 남겨두었습니다.** 이번에 사용하는 33개 Holdout은 이제 개발·분석에 노출되므로 향후 '완전히 새 평가 데이터'로 재사용하지 마세요.
3. 전체 80문제는 기존 12문제와 겹치지 않지만, 공개 MBPP 데이터는 두 pretrained 모델의 학습 데이터와 중복되었을 가능성이 있습니다. 새로운 연구 결과라고 단정하지 마세요.
4. 이 단계에서 공개 기능 테스트를 임의로 만들어 넣거나 최종 평가용 asserts를 '공개 테스트'로 복사하지 않았습니다. **두 모델의 개별 코딩 능력**을 먼저 확인한 뒤, 오답 양상과 독립적으로 작성한 기능 테스트를 별도 검증하고 Hybrid v4 설계를 평가하는 순서가 바람직합니다.
5. 유형별 표본 수는 9~14개로 작습니다. 표에 보이는 비율 차이를 통계적으로 유의한 성능 우위로 해석하지 마세요. 처리 시간은 모델 로딩을 제외한 **active time**과 로딩 시간을 별도로 구분합니다.

출처: Google Research의 공식 MBPP 저장소 `https://github.com/google-research/google-research/tree/master/mbpp` 및 설치 프로젝트에 포함된 frozen data. 선정/분류에는 최종 채점용 `test_source`의 기대값을 사용하지 않았습니다.
