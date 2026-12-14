# orchestrator_v3 → 최종본 변경 파일 패치

## 무엇을 적용하나요?

기존에 제공한 `hybrid-dard-code-agent-orchestrator_v3 (1).zip`과 최종 통합 ZIP을
비교해 추가 20개·수정 14개, 총 34개 파일만 담았습니다. 이 안내와 패치 manifest 2개가
추가로 포함되어 있습니다. 현재 GitHub 브랜치 자체를 조회해 만든 diff는 아닙니다.

첨부했던 `diagnostics(1).zip`은 기존 V3의 `diagnostics.zip`과 byte 단위로 동일한
과거 V2 실행 결과입니다. 코드 업데이트에는 필요하지 않으며 이 패치에 넣지 않았습니다.

## GitHub Desktop / Windows에서 적용

이 패치는 GitHub에 올릴 소스 저장소용입니다. 실제 LoRA 가중치가 이미 준비된 실행
폴더에 적용한다면 `data/models/ce-only-r32-1200-v1/adapter/adapter_model.safetensors`는
기존 실제 파일을 유지하세요. 패치의 동명 파일은 134-byte Git LFS pointer이므로
실제 가중치를 대체하는 업데이트가 아닙니다. 그런 경우 `data/models/`는 제외하고 복사합니다.

1. 로컬 저장소의 현재 브랜치를 `orchestrator_v3`로 선택합니다.
2. 그 저장소에서 `code/`, `data/`, `run_windows_5060ti.cmd`가 있는 폴더를 엽니다.
3. 이 ZIP의 내부 내용을 해당 폴더에 합쳐서 덮어씁니다.
   ZIP 안에는 별도 상위 폴더가 없습니다. 기존 `code/` 안에 다시 `code/`를 만들지 마세요.
4. GitHub Desktop에서 변경 파일을 확인하고 commit, push합니다.

PowerShell로 압축을 풀 경우, 2번 폴더에서 아래 명령을 실행할 수 있습니다.
다운로드 파일이 다른 곳에 있다면 `-LiteralPath`만 실제 ZIP 경로로 바꿉니다.

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\orchestrator_v3_to_final_patch.zip" -DestinationPath . -Force
```

이 명령은 같은 경로의 파일을 업데이트하며 `.git/`이나 기존 실행 결과를 삭제하지 않습니다.
이미 반영된 파일은 Git 변경 목록에 다시 표시되지 않습니다. 처음부터 제공한 V3와 같았다면
`data`와 `.gitignore` 등 여러 파일이 변경/추가로 표시되어야 합니다.

## 반영하는 내용

- `data/`: demo, frozen validation/holdout, 공개 테스트 V2 fixture, MBPP80 catalog/CSV,
  adapter 설정 및 Git LFS pointer, 작은 폴더 placeholder 복원.
- `.gitignore`: 필요한 입력 데이터를 Git에 포함하고 cache·환경·새 실행 결과는 제외.
- `.gitattributes`: checksum 확인용 데이터의 줄바꿈 보존, adapter Git LFS 지정.
- README 및 실행 안내: 단독 통합본 기준으로 수정.
- `code/scripts/run_windows_5060ti.py`: `--help`가 정상 표시되도록 수정.
- `code/tests/__init__.py`: 테스트 패키지 이름 충돌 방지.
- 검증 기록·최종 파일 manifest·`out/README.md` 포함.

DARD/AR 모델 구현, decoder, repair/fallback 정책 및 diagnostics 수집 로직은
기존 V3와 동일합니다. 실제 모델 가중치는 포함하지 않습니다.

## diagnostics.zip 처리

이 패치는 기존 파일을 자동 삭제하지 않습니다. 기존 `diagnostics.zip`은 그대로 남을 수
있으며 실행에는 사용되지 않습니다. 깨끗한 최종 소스 ZIP에서는 과거 결과를 제외했지만,
이 업데이트를 적용하기 위해 과거 결과를 지울 필요는 없습니다.

## 검증

추가·수정 파일 34개는 이전에 전달한 최종 통합 ZIP과 byte 단위로 동일합니다.
제공한 V3에 이 파일들을 덮어쓰는 것을 재구성하여 최종 ZIP의 225개 파일이 모두
동일해지는지 확인했습니다. 과거 diagnostics와 이 패치의 안내·manifest는 추가로 남습니다.
최종 코드의 CPU 테스트 41개, 주요 dry-run 결과는 `VALIDATION_REPORT_KO.md`에 있습니다.
이 패치를 위해 새 GPU 추론·성능 측정을 실행하지 않았습니다.
