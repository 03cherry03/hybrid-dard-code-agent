# 통합본 변경 사항

## 출처

- 원본: `hybrid-dard-code-agent-main.zip` (GitHub 다운로드본)
- Orchestrator: 이전에 전달한 `HybridDARD_Orchestrator_changed_files.zip`
- 프로파일링 작업공간: `HybridDARD_code_data_out_profile_with_sbatch.zip`의 `code/data/out` 구조

## 이번 통합에서 추가/변경한 파일

- `code/orchestration/hybrid_orchestrator.py`: DARD Repair → 공개 피드백 실패 시 AR Fallback → 봉인된 최종 채점. 기존 생성 진단 정보(`diagnostics`) 저장 기능 추가.
- `code/scripts/run_hybrid_orchestrator.py`: `--language`(분할 전에 필터), `--diagnostics`, `--max-step-records`를 추가. LoRA cpGRPO와 DARD 파라미터를 고정하여 동작.
- `code/scripts/summarize_hybrid_gpu_run.py`: 네 언어/여러 모델의 결과를 합쳐 `aggregate_summary.json`, `grade_table.csv`, `RESULTS_KO.md` 생성. 인프라 미확정 결과를 별도 표기. 프로파일링은 별도 요약.
- `code/scripts/download_hybrid_models.py`: 원본의 DiffuCoder-Instruct 모델 준비 명령과 별개로, **cpGRPO 핀 리비전 + Qwen AR** 준비.
- `setup_profile.sh`: `hybrid-models` 명령 추가.
- `run_hybrid_profile_grade_h100_4gpu.sbatch`: H100×4에서 언어별 독립 워커로 AR/DARD/Repair/Hybrid 및 DARD 프로파일링을 한 번에 실행.
- `run_dard_profile_h100_4gpu.sbatch`: 예전 파일명으로도 새 통합 실행 가능하도록 위 스크립트와 내용 동일.
- `code/tests/test_hybrid_orchestrator.py` 및 `code/tests/test_hybrid_gpu_reporting.py`: 공개/최종 테스트 누출 방지, 언어 필터, 진단 기록, 집계 검증.
- `data/frozen/ce-only-r32-1200-v1`: 원본 Validation/Holdout JSONL 스냅샷 복사. Validation이 기본값.
- `data/models/ce-only-r32-1200-v1/adapter`: 어댑터 설정 및 **Git LFS pointer 파일** 포함. 실제 학습 가중치는 서버에서 별도로 받아야 함.

## 검증 상태

- CPU 단위 테스트: 72개 통과 (Orchestrator, 집계, DARD 디코딩 및 Attention).
- `bash -n`: 통합 Slurm 스크립트 정상.
- `DRY_RUN=1`: 4 GPU × 비교군 5개(AR Repair 포함) + 별도 4개 프로파일링 명령 생성 확인.
- Git LFS 가중치 사전검사: 실제 가중치가 없으면 Slurm GPU 추론 전 실패하도록 확인.
- **H100 실모델 추론·생성 코드 채점은 미실행.** 실측 성능은 `out/` 결과가 생긴 후에만 알 수 있음.
