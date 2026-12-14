# 최종 배포본 검증 기록

검증일: 2026-12-14 (KST 기준 작업일)

이 기록은 이번 통합·패키징에서 직접 수행한 검증입니다. 기존 문서에 있는 과거 패치의
검증 수치나 과거 모델 결과와 구분합니다.

## 1. 구성 근거

- `hybrid-dard-code-agent-orchestrator_v3 (1).zip`의 최신 코드를 기준으로 사용했습니다.
- 기본 ZIP의 최상위와 `_test.zip`의 171개 파일은 모두 byte 단위로 동일했습니다.
- 기본 ZIP 내부의 중복 `hybrid-dard-code-agent-main/`에만 있는 기능도 V3에 포함되어 있었습니다.
- 누락된 입력은 이전 원본 Windows full / V3 patch / MBPP80 patch ZIP에서 복원했습니다.
- 문제와 테스트를 새로 생성하지 않았고, 기존 DARD/AR 정책과 모델·decoder 구현은 변경하지 않았습니다.
- `diagnostics.zip`은 V2 과거 결과이므로 최종 소스 패키지에 포함하지 않았습니다.

## 2. CPU 단위 테스트

최종 staging의 파일로 다시 실행한 결과 **41개 통과 / 실패 0 / 오류 0 / skip 0**입니다.

| 모듈 | 개수 | 결과 |
| --- | ---: | --- |
| `tests.test_hybrid_orchestrator` | 16 | 통과 |
| `tests.test_hybrid_gpu_reporting` | 2 | 통과 |
| `tests.test_orchestration_v3` | 13 | 통과 |
| `tests.test_windows_mbpp12_public_tests` | 7 | 통과 |
| `tests.test_windows_mbpp80` | 3 | 통과 |

검증한 내용은 repair/fallback 전환, 최종 채점 피드백 분리, retry와 중복 수정 중단,
공개 테스트 계약, 모드별 집계, MBPP80 선택의 고유성·이전 12문제 제외·범주 구성입니다.
Mock 모델 및 검토된 reference Python 코드만 사용했습니다.

실행 위치: `hybrid-dard-workspace/code/`

```bash
python3 -B -m unittest tests.test_hybrid_orchestrator tests.test_hybrid_gpu_reporting tests.test_orchestration_v3 tests.test_windows_mbpp12_public_tests tests.test_windows_mbpp80 -v
```

## 3. 모델 없는 실행 경로 확인

| 실행 경로 | 결과 |
| --- | --- |
| Windows demo Python runner `--dry-run` | 정상, 1문제 계획 |
| Windows 12×5 Python runner `--dry-run` | 정상, 공개 테스트 12/12 및 불충분 명세 6/12 확인 |
| Windows MBPP80 Python runner `--dry-run` | 정상, 80문제 × 2모드 계획 |
| Windows MBPP50 Python runner `--dry-run --size 50` | 정상, 50문제 × 2모드 계획 |
| H100 Slurm runner `DRY_RUN=1` | 정상, 4개 언어 × 5모드 및 별도 프로파일링 명령 구성 |
| Windows demo runner `-h`, `--help` | 정상 종료 코드 0, 도움말 표시 |
| Windows demo runner 실행 동의 없이 호출 | 기존 실행 동의 검사에서 중단 |

Python 소스 **146개**를 AST 파싱하고 shell/Slurm 스크립트 **11개**를 `bash -n`으로
검사했습니다. Windows용 Python 실행기는 Linux 검증 환경에서 dry-run 경로를
실행했습니다. 실제 Windows CMD, CUDA 패키지 설치, GPU 모델 적재를 검증한 것은 아닙니다.

## 4. 데이터 및 Git 업로드 확인

- `data/frozen/`의 validation/holdout 각각 273개가 `code/artifacts/` 원본과 동일합니다.
- V3 공개 테스트 fixture와 MBPP80 catalog/CSV는 회수한 원본 patch와 byte 단위로 동일합니다.
- 실행 입력 및 `out/README.md` 등 필요한 경로 11개가 Git에서 무시되지 않는지 확인했습니다.
- cache, 설치 환경, 런타임 데이터, 새 결과 등 예시 경로 6개는 Git에서 제외되는지 확인했습니다.
- `.gitattributes`가 frozen data 줄바꿈 변환을 끄고 adapter를 Git LFS로 지정하는지 확인했습니다.
- 중복 프로젝트, `diagnostics.zip`, 가상환경, bytecode, 이번 dry-run 결과는 ZIP에 넣지 않았습니다.

| 원본 파일 | SHA-256 |
| --- | --- |
| `validation_tasks.jsonl` | `f97432bb495d3670e4fddfaa3a132a3badb9f714e1e916421e0dac63ef8843ca` |
| `holdout_tasks.jsonl` | `56f5b21b0a04f5894c58a5cd66b8d82b80968ea3c68f9cc046f74b0113b544b4` |

## 5. 이번에 수정한 범위

1. 누락된 작은 데이터 파일과 `out/README.md` 복원.
2. 업로드 시 해당 데이터를 유지하는 `.gitignore`, 줄바꿈과 LFS를 지정하는 `.gitattributes` 추가.
3. 루트 README와 기존 안내를 단독 통합 ZIP에 맞게 정리; 이전 패치 재적용 및 개인 경로 제거.
4. Windows demo의 도움말이 실행 동의 검사에서 막히던 문제 수정.
5. `code/tests/__init__.py`를 추가해 외부 `tests` 패키지와 이름 충돌 방지.
6. 파일 목록·출처·hash manifest와 이 검증 기록 추가.

## 6. 검증하지 않은 부분

실제 7B GPU 추론, Windows GPU 환경 설치, 전체 벤치마크 정답률·속도 측정,
Slurm 작업 제출은 실행하지 않았습니다. 이번 ZIP에 새 GPU 실험 결과는 없습니다.
두 adapter 파일은 134-byte Git LFS pointer입니다. 실제 base model 및 LoRA weight는
별도로 준비해야 합니다. Windows 기본 4-bit runner는 CE LoRA를 적용하지 않습니다.
