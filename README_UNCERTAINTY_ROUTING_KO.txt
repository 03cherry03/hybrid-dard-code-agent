HybridDARD 5060 Ti: Public-test + DARD uncertainty orchestration v2
===============================================================

개선된 흐름 (Windows MBPP12 12x5 기본값 ON)
  DARD 생성
    -> 공개 기능 테스트 + DARD 내부 진단
    -> 기능 테스트 실패 OR DARD 미완료 OR 낮은 verified-token confidence
    -> DARD Repair (기본 최대 2회, 동일한 공개 테스트로 검사)
    -> 여전히 실패/불확실하면 AR Fallback (1회 독립 생성)
    -> 최종 코드 고정 후 Sealed Test 1회

이번 변경의 실제 코드 동작
- dard_decoder.py: 출력에 실제 내부 verified-token 확률의 평균/개수 기록.
  최종 정답일 확률로 해석할 수 없으며 accuracy calibrated 값이 아님.
  미완료/마스크 잔류는 별도 신호로 보고, 측정값 없으면 low confidence로 간주하지 않음.
- 하이브리드 오케스트레이터: 공개 기능 테스트 실패뿐 아니라 decoder_stop_reason
  'incomplete', incomplete True, unfilled MASK, 또는 confidence 임계값 미만을 감지.
- public-pass이지만 uncertainty인 경우에도 DARD Repair 시도. 실제 공개 테스트가
  통과했다는 사실을 프롬프트에 명시하며, 실패했다고 잘못 말하지 않음.
- DARD 공개 테스트 통과 후보는 보관: Repair/AR Fallback이 공개 테스트 실패 시
  기존 공개 통과 후보를 선택해 퇴행을 줄임. Hidden/Sealed verdict는 사용하지 않음.
- 공개 테스트를 통과했지만 불확실한 DARD 후보가 존재할 때는 AR에 DARD 코드를
  보여주지 않고 독립적으로 풀이하게 함. 공개 테스트 실패 시에는 이전 코드와
  공개 오류 피드백을 기존처럼 AR에 전달.
- GPU 메모리 절약: DARD cohort 종료/모델 해제 후 AR fallback cohort 실행.
- 코드를 고정한 뒤에만 sealed grading. 이후 어떠한 Repair/Fallback도 없음.
- 변경된 정책/소스 해시가 config.json에 기록되어 resume 정책 재현성 확보.

실험 구성
  ar_only      : AR 단독(unchanged)
  ar_repair    : AR + 공개 테스트 Repair (unchanged)
  dard_only    : DARD 단독(uncertainty 경로를 적용하지 않음)
  dard_repair  : DARD + 공개 실패/불확실성 Repair
  hybrid       : DARD + 공개 실패/불확실성 Repair + AR Fallback

기본 임계값 0.85는 exploratory setting이다. DARD 내부 verified U token의 평균
확률(0~1), test pass probability가 아니며 calibrated correctness confidence 아님.
예: 0.85 아래로 측정되면 low_dard_confidence 라벨.
이미 원래 12개 문제 결과를 확인한 상태이므로 이 실험은 development study이고
clean holdout 결과가 아니다. 새로운 holdout에서 평가하기 전에 임계값 고정 필요.

기존 Windows 작업공간에 패치 적용 (새 PowerShell, 기존 프로젝트 폴더)
  cd "C:\Users\03che\Downloads\HybridDARD_Windows_5060Ti_16GB_full\hybrid-dard-workspace"
  Expand-Archive -Path "$HOME\Downloads\HybridDARD_Windows_5060Ti_Orchestration_v2_patch.zip" -DestinationPath . -Force

실행 계획만 확인 (GPU/모델 필요 없음)
  .\run_windows_5060ti_12x5.cmd --dry-run
  -> 'Public functional tests: 12 / 12'
  -> 'Uncertainty routing: ON | DARD confidence threshold: 0.85'

공개 테스트만 사용하는 A/B ablation
  .\run_windows_5060ti_12x5.cmd --no-uncertainty-routing --dry-run

초기 syntax-only 통제 조건 (둘 다 OFF)
  .\run_windows_5060ti_12x5.cmd --no-public-tests --no-uncertainty-routing --dry-run

임계값 실험 예시 (실험 전 고정 필수)
  .\run_windows_5060ti_12x5.cmd --dard-confidence-threshold 0.90 --dry-run

실제 평가 (중요: Windows runner는 OS 샌드박스 없이 모델 생성 코드를 실행함)
  .\run_windows_5060ti_12x5.cmd --allow-local-code-execution
  => 비밀 정보가 없는 격리된 VM/샌드박스에서만 실행 권장.

모델 재다운로드/venv 재설치 불필요. 기존 out 디렉터리는 건드리지 않음.
새 결과는 out/windows_5060ti_12x5_<timestamp>/
  grade_table.csv             : 최종 pass, model call, active wall 시간
  case_comparison.csv         : 각 문제별 hybrid fallback 이유/선택된 모델/복구 여부
  public_feedback_table.csv   : 최초 public fail, uncertainty, fallback, 복구 집계
  RESULTS.txt                 : 사람이 읽는 전체 요약
  <mode>/case_results.jsonl   : 각 생성의 uncertainty 및 공개 테스트 피드백 전체
  experiment_manifest.json    : 정책 및 공개 test fixture hash

검증 수준
- CPU unit tests / mocked phased campaign + original regression tests 통과.
- Windows 5060 Ti 실제 7B 5-mode 재실행은 수행하지 않음.
- 새 confidence는 모델 내부 진단 지표이지 확률적으로 보정된 correctness가 아니며,
  Fallback 증가가 반드시 pass rate 개선을 보장하지 않음.
