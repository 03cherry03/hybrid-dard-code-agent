HybridDARD Windows 5060 Ti 16GB: MBPP 12 tasks x 5 modes, public tests + uncertainty routing v2.

The provided cumulative patch can be extracted over an existing workspace.
It includes the prior 12 public test snippets (12/12), plus the revised
orchestrator, DARD confidence telemetry, tests and reporting.

Default: public tests ON; uncertainty routing ON for dard_repair and hybrid;
uncertainty routing OFF for ar_only, ar_repair, dard_only baselines.
The default exploratory mean verified-token probability threshold is 0.85.
This is NOT calibrated probability of code correctness.

PowerShell (one line at a time, in hybrid-dard-workspace):
  .\run_windows_5060ti_12x5.cmd --dry-run
  .\run_windows_5060ti_12x5.cmd --no-uncertainty-routing --dry-run
  .\run_windows_5060ti_12x5.cmd --no-public-tests --no-uncertainty-routing --dry-run

Real run (WARNING: generated code executes without an OS sandbox):
  .\run_windows_5060ti_12x5.cmd --allow-local-code-execution

Use a disposable GPU-capable isolated environment without sensitive files,
credentials, or unrestricted network. Windows Python -I is NOT a secure sandbox.

Outputs in new time-stamped out/windows_5060ti_12x5_<timestamp>/:
  grade_table.csv, case_comparison.csv, public_feedback_table.csv,
  RESULTS.txt, experiment_manifest.json and per-mode case_results.jsonl.
Existing models/venv and previous output folders are untouched.

Scientific limitations: these 12 MBPP tasks are a development cohort already
inspected in previous experiments, not a pristine holdout. Some public tests
are deliberately limited by prompt ambiguity; sealed assertions never drive
routing. Measurements and decision thresholds must be frozen before holdout.

For detailed Korean instructions: README_UNCERTAINTY_ROUTING_KO.txt
