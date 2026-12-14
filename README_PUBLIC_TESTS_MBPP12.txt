HybridDARD Windows 5060 Ti: independent public functional tests for the 12x5 pilot
================================================================================

This describes the public-test feature introduced before V3, with the V2
prompt-contract fixture used by the final V3 package. Start with
[README.md](README.md); current policy details are in
[README_ORCHESTRATION_V3.md](README_ORCHESTRATION_V3.md).

PUBLIC TESTS INCLUDED IN THE FINAL PACKAGE
- 12 newly written public test snippets, one for each selected Python MBPP task.
- Runtime public suite: data/public_tests/windows_mbpp12_public_v2.json
- The earlier V1 fixture is historical and is not included in this package.
- The runner injects them into feedback_test_source in a COPY of task records.
- Original data/frozen/.../validation_tasks.jsonl is NOT modified.
- Original test_source (sealed final test assertions) is NOT copied or read to
  create public tests. The final grader still runs only after a code submission
  is frozen, never to decide repair or fallback.
- Every mode uses the same 12 tasks and the same public tests.

HOW TO RUN THE STANDALONE PACKAGE
1. Extract the final ZIP and open PowerShell in hybrid-dard-workspace.
2. If this is a new installation, prepare the environment as described in
   README.md. No earlier patch ZIP is needed.
3. Verify that there are now 12 public test cases:
   .\run_windows_5060ti_12x5.cmd --dry-run
   Look for: [12x5] Public functional tests: 12 / 12
4. Actual evaluation (DANGER: executes generated code without OS sandbox):
   .\run_windows_5060ti_12x5.cmd --allow-local-code-execution
5. To repeat the original syntax-only 12x5 control condition, optionally:
   .\run_windows_5060ti_12x5.cmd --no-public-tests --no-uncertainty-routing --dry-run
   .\run_windows_5060ti_12x5.cmd --no-public-tests --no-uncertainty-routing --allow-local-code-execution

DO NOT RUN STEP 4 OR STEP 5 ON AN ORDINARY PERSONAL WINDOWS PC CONTAINING
SECRETS, PRIVATE FILES OR CREDENTIALS. Use a disposable isolated VM with the
necessary GPU access; the local evaluator is NOT an OS sandbox.

WHERE TO FIND RESULTS
- out/windows_5060ti_12x5_<timestamp>/grade_table.csv
- out/windows_5060ti_12x5_<timestamp>/case_comparison.csv
- out/windows_5060ti_12x5_<timestamp>/public_feedback_table.csv
- out/windows_5060ti_12x5_<timestamp>/RESULTS.txt
- out/windows_5060ti_12x5_<timestamp>/experiment_manifest.json
- out/windows_5060ti_12x5_<timestamp>/<mode>/case_results.jsonl

DATA INTEGRITY / SCIENTIFIC CAUTIONS
- The 12 tasks were already examined in a prior run. Adding new tests to
  these tasks creates a DEVELOPMENT experiment, not an independent holdout.
- Some task descriptions are ambiguous. MBPP/178 and MBPP/228 use weaker
  metamorphic tests because the public prompts do not fully specify output
  type (178) or even agree on bit-test polarity (228).
- MBPP/209 checks heap mutation and heap property but leaves return format
  unconstrained. MBPP/236/314 cover unambiguous basic cases only.
- Passing public tests does NOT guarantee correctness. More repair calls and
  fallback activity do NOT guarantee better sealed test pass rates.
- Existing H100 4-language tests and validation/holdout splits are not changed.
- A valid, final performance claim requires fixing policies before an
  untouched evaluation split and a properly isolated code execution runner.

UNCERTAINTY ROUTING (INTRODUCED IN V2, RETAINED IN V3)
- Public tests are now combined with DARD incomplete/low verified-token confidence
  signals; see README_UNCERTAINTY_ROUTING_KO.txt.
- Passes are never guaranteed by decoder confidence; sealed verdicts stay hidden.
