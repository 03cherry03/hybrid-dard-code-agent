# RTX 5060 Ti 16GB / Windows 11 native pilot

최종 통합 ZIP의 `hybrid-dard-workspace`에서 실행합니다. 전체 구성과 시작 순서는
[README.md](README.md)를 참고하세요. 이 데모와 입력 데이터는 통합본에 포함되어 있습니다.

이 구성은 **WSL/Slurm 없이 Windows CMD 또는 PowerShell에서** HybridDARD의 `DARD → 공개 테스트 → Repair → AR Fallback → 최종 테스트`를 시도하기 위한 **2문제 Python 데모**다.

- **실제 GPU 실행 검증은 안 됨.** 코드 문법, 모의 backend end-to-end 및 dry-run만 검증.
- 기존 AR/DARD 모델은 **각각 7B**, `4-bit NF4`, `cuda:0`, **순차 로딩**. 16GB GPU라면 실험 가능성이 있으나 메모리/비트앤바이트스/remote code 연산 호환성이 보장되지 않음.
- 기본은 **`--base-diffusion`**: Git LFS 포인터인 CE-only LoRA는 사용하지 않는다.
- 기존 서버 Linux 전용 테스트 러너가 `/bin/sh`, 리눅스 툴체인, 리소스 제한에 의존하므로 Windows에서는 별도의 **Python 데모 테스트 러너**를 주입한다. 이 러너는 **EvalPlus 공식 점수가 아님**, **Python 2개 데모만** 대상으로 한다.
- **중요한 보안 위험:** 생성된 코드를 Windows Python subprocess로 실행하며, `-I`, 타임아웃, 임시 디렉터리는 샌드박스가 **아니다**. 코드가 사용자 문서, 자격증명 또는 네트워크에 접근할 수 있다. 중요한 개인 파일이 있는 PC에서는 테스트 실행을 권장하지 않는다. **가능하면 Windows Sandbox/격리 VM을 사용**한다. `--allow-local-code-execution` 옵션을 써야 실제 코드를 실행한다.

## 1. 준비

Python 3.11 (64-bit, `py` 런처 포함)과 최신 NVIDIA 그래픽 드라이버 설치. 저장 공간은 두 개 7B 모델과 PyTorch 및 캐시 때문에 **수십 GB**가 필요하다.

압축 해제 후 `hybrid-dard-workspace` 폴더에서 **CMD 또는 PowerShell** 터미널로 실행:

```bat
.\setup_windows_5060ti.cmd
```

PyTorch `2.7.1+cu128`을 설치하고 GPU 텐서 연산을 테스트한다. 실패하면 이 단계부터 해결해야 한다.

## 2. 안전한 dry-run (GPU 모델 미로드, 코드 미실행)

```bat
.\run_windows_5060ti.cmd --dry-run
```

## 3. 실제 1문제 파일로 시도 (격리 VM에서만 권장)

**중요: 모델이 생성한 Python 코드를 로컬에서 실행하는 데 명시적으로 동의하는 경우에만 실행.**

```bat
.\run_windows_5060ti.cmd --allow-local-code-execution --limit 1
```

기본 데모 문제 1개(`increment`). 2개 데모 모두 실행하려면:

```bat
.\run_windows_5060ti.cmd --allow-local-code-execution --limit 2
```

결과: `out/windows_5060ti_YYYYMMDD_HHMMSS/summary.json`, `case_results.jsonl`, `phase_events.jsonl`, `dard_progress.jsonl`, `ar_progress.jsonl`.

모델 다운로드는 최초 실행 때 허용되어 있다. 원본 huggingface 모델의 **remote Python code**를 신뢰하고 다운로드한다는 점을 알고 실행할 것. 캐시는 `data/cache/huggingface`.

## 4. 유의사항

- **이 데모의 통과율은 정식 Validation/Holdout Pass Rate가 아니다.** 이는 공개/최종 테스트를 분리한 작동 검증 목적이다.
- 테스트 결과가 공식 성능 비교를 대체할 수 없음. Rust, JavaScript, C++ / EvalPlus 점수를 원한다면 별도 Linux 서버 러너 필요.
- 실제 16GB VRAM에서 DARD 4-bit 실행 가능 여부는 실측 필요. CUDA OOM 시 다른 VRAM 사용 앱 종료, `--tokens 64 --block-size 32 --dard-steps 8 --standard-steps 8`처럼 축소를 검토한다. 이 값은 **기능 테스트용**이며 성능 비교용이 아님.
- 기본 `--mode hybrid`는 공개 테스트 실패 시에만 repair/fallback 수행한다. 처음부터 공개 테스트가 통과하면 AR 단계가 수행되지 않는 것이 정상.
- AR만 모델 환경을 먼저 검증하려면 `--mode ar_only`를 붙일 수 있음.
- 기본 5060 Ti CLI는 BF16 compute가 가능한 최신 GPU의 **4-bit 양자화**를 사용한다. 메모리 문제를 해결하기 위해 토큰 수를 줄이는 것은 부차적인 방법이다.

## 5. (선택) 실제 Validation의 Python/MBPP 1문제

다음 예제는 번들 Validation 코호트에서 **Python 필터 후 26번째(`--start 25`)**, 자체 `legacy_assert` 최종 테스트가 포함된 한 문제를 사용한다. 다만 그 문제에는 공개 기능 테스트가 없어 수리/AR fallback은 **문법 오류 같은 공개 단계 실패가 아닐 경우 실행되지 않는다**. EvalPlus 공식 지표와 직접 비교할 수 없다.

```bat
.\run_windows_5060ti.cmd --dry-run --tasks-file data\frozen\ce-only-r32-1200-v1\validation_tasks.jsonl --start 25 --limit 1
```

격리 환경에서 로컬 코드 실행을 명시적으로 수락한 경우에만:

```bat
.\run_windows_5060ti.cmd --allow-local-code-execution --tasks-file data\frozen\ce-only-r32-1200-v1\validation_tasks.jsonl --start 25 --limit 1
```
