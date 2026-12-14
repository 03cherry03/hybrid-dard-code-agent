# 실행 입력과 런타임 데이터

이번 통합본에는 아래의 작은 실행 입력이 실제로 포함되어 있습니다.

| 경로 | 내용 |
| --- | --- |
| `demo/windows_5060ti_demo_tasks.jsonl` | Windows 단일 문제 smoke demo |
| `frozen/ce-only-r32-1200-v1/validation_tasks.jsonl` | 기존 validation 273문제 원본 |
| `frozen/ce-only-r32-1200-v1/holdout_tasks.jsonl` | 기존 holdout 273문제 원본 |
| `public_tests/windows_mbpp12_public_v2.json` | V3 12문제 실행기의 공개 테스트와 contract metadata |
| `mbpp80/catalog.json` | 기존 MBPP 50/80문제 선택·유형·원본 hash |
| `mbpp80/*.csv` | MBPP80 문제 목록과 유형 구성 |
| `models/ce-only-r32-1200-v1/adapter/` | 기존 adapter 설정과 Git LFS pointer |

`code/artifacts/`에 보존된 frozen data와 `data/frozen/`은 byte 단위로 동일합니다.
이전 패치에서 누락된 입력을 원본 ZIP에서 복원했으며 문제, 공개 테스트,
최종 테스트 및 모델 정책을 새로 만들거나 바꾸지 않았습니다.

7B base model, 실제 LoRA weight, 설치 환경, Hugging Face cache 및 공식 suite 전체
다운로드는 포함하지 않습니다. `adapter_model.safetensors`는 134-byte Git LFS
pointer입니다. Linux CE LoRA 실행에는 실제 weight가 별도로 필요합니다.
Windows 4-bit runner는 기본적으로 `--base-diffusion`을 사용하므로 CE LoRA를 쓰지 않습니다.

Windows 설치와 실행은 상위 `README.md`를 확인하세요. Linux의 공식 suite와 모델
준비는 상위 `RUN_KO.md` 및 `setup_profile.sh`를 사용합니다. Orchestrator 모델을
준비할 때는 `bash setup_profile.sh hybrid-models`를 사용합니다.

MBPP80 구성은 기존 validation 47개와 holdout 33개를 사용한 개발용 cohort입니다.
해당 33문제는 분석에 사용한 뒤 새로운 holdout으로 취급하지 않습니다.
