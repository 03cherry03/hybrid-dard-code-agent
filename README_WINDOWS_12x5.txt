HybridDARD Windows 5060 Ti 16GB: MBPP 12 tasks x 5 modes, Orchestration V3.

Extract the final ZIP and open a terminal in hybrid-dard-workspace.
The standalone package includes the 12 V2 public-contract fixtures (12/12),
the V3 orchestrator, DARD confidence telemetry, tests and reporting.
Earlier patch ZIPs are not required. See [README.md](README.md) for setup and
[README_ORCHESTRATION_V3.md](README_ORCHESTRATION_V3.md) for the current policy.

Default: public tests ON; uncertainty routing ON for dard_repair and hybrid;
uncertainty routing OFF for ar_only, ar_repair, dard_only baselines.
The default exploratory mean verified-token probability threshold is 0.85.
This is NOT calibrated probability of code correctness.
V3 defaults: DARD 128 tokens; AR 384 tokens; one 768-token retry after AR
length exhaustion; DARD repair up to 1; AR-repair baseline up to 2 repairs.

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
Prepared models/venv may be reused; a fresh installation needs the setup
described in README.md. Each run uses a new output folder.

Scientific limitations: these 12 MBPP tasks are a development cohort already
inspected in previous experiments, not a pristine holdout. Some public tests
are deliberately limited by prompt ambiguity; sealed assertions never drive
routing. Measurements and decision thresholds must be frozen before holdout.

For detailed Korean instructions: README_UNCERTAINTY_ROUTING_KO.txt
