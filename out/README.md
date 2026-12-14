# 실험 결과 저장 공간

통합 실행 `run_hybrid_profile_grade_h100_4gpu.sbatch`는 이 폴더에
`hybrid_grade_profile_JOBID` 디렉터리를 생성합니다.

결과 표는 `aggregate_summary.json`, `grade_table.csv`, `RESULTS_KO.md`입니다.
언어별 상세 결과는 `{py,rs,js,cpp}/{ar_only,ar_repair,dard_only,dard_repair,hybrid}/` 아래에 있습니다.
프로파일링 상세는 `{language}/profile_dard_only/`에 별도로 저장됩니다.
