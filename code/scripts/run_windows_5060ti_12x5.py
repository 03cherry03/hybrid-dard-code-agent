#!/usr/bin/env python3
"""Windows 5060 Ti: 12 frozen MBPP Python development cases x five modes (V3).

This is an opt-in UNSANDBOXED local execution smoke study. The exact 3x4
language H100 study is NOT replicated because native Windows evaluator only
supports Python legacy_assert tasks. Hand-authored, prompt-only public tests
are loaded from a separate fixture. Ambiguous prompt contracts are flagged;
no sealed assertion is used to construct, tune or decide public feedback.
Original sealed tests remain unchanged and inaccessible to the orchestrator.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

WORKSPACE = Path(__file__).resolve().parents[2]
FROZEN = WORKSPACE / 'data' / 'frozen' / 'ce-only-r32-1200-v1' / 'validation_tasks.jsonl'
CHILD = WORKSPACE / 'code' / 'scripts' / 'run_windows_5060ti.py'
MODES = ('ar_only', 'ar_repair', 'dard_only', 'dard_repair', 'hybrid')
N_TASKS = 12
PUBLIC_TESTS_PATH = WORKSPACE / 'data' / 'public_tests' / 'windows_mbpp12_public_v2.json'


def _load_public_tests() -> tuple[dict, str]:
    if not PUBLIC_TESTS_PATH.is_file():
        raise FileNotFoundError(f'Missing public tests fixture: {PUBLIC_TESTS_PATH}')
    raw = PUBLIC_TESTS_PATH.read_bytes()
    bundle = json.loads(raw.decode('utf-8'))
    if bundle.get('version') != 'windows_mbpp12_public_v2':
        raise ValueError('Unexpected public test bundle version')
    tests = bundle.get('tests', {})
    if len(tests) != N_TASKS:
        raise ValueError(f'Expected {N_TASKS} public test records, got {len(tests)}')
    for task_id, test in tests.items():
        source = test.get('tests', '')
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f'Empty public test source for {task_id}')
        if test.get('contract_status') not in ('explicit', 'underspecified'):
            raise ValueError(f'Unreviewed public-test contract status for {task_id}')
        if not isinstance(test.get('note'), str):
            raise ValueError(f'Missing test-method explanation for {task_id}')
        ast.parse(source, filename=task_id + '_public.py')
    return tests, hashlib.sha256(raw).hexdigest()


def get_tasks(*, use_public_tests: bool = True):
    if not FROZEN.is_file():
        raise FileNotFoundError(f'Missing bundled frozen Validation data: {FROZEN}')
    source = FROZEN.read_bytes()
    rows = [json.loads(line) for line in source.decode('utf-8').splitlines() if line.strip()]
    matching = [row for row in rows if row.get('language') == 'py'
                and row.get('dataset') == 'mbpp'
                and row.get('final_evaluator') == 'legacy_assert'
                and row.get('test_source', '').strip()]
    if len(matching) < N_TASKS:
        raise ValueError(f'Expected >= {N_TASKS} Python MBPP legacy_assert validation tasks, got {len(matching)}')
    # Copy the task dicts; NEVER modify the frozen dataset on disk.
    selected = [dict(t) for t in matching[:N_TASKS]]
    keys = [f"{t['dataset']}/{t['language']}/{t['task_id']}" for t in selected]
    if len(set(keys)) != N_TASKS:
        raise ValueError('Selected benchmark task keys must be unique')
    sealed_hashes = {t['task_id']: hashlib.sha256(t['test_source'].encode('utf-8')).hexdigest()
                     for t in selected}
    fixture_hash = None
    test_methods = {}
    if use_public_tests:
        tests, fixture_hash = _load_public_tests()
        if set(tests) != {t['task_id'] for t in selected}:
            raise ValueError('Public fixture task set differs from the selected frozen tasks')
        for task in selected:
            if task.get('feedback_test_source', '').strip():
                raise ValueError(f"Refusing to overwrite existing public tests for {task['task_id']}")
            config = tests[task['task_id']]
            task['feedback_test_source'] = config['tests']
            test_methods[task['task_id']] = {
                'method': config['method'], 'note': config['note'],
                'contract_status': config['contract_status']}
    assert all(hashlib.sha256(t['test_source'].encode('utf-8')).hexdigest()
               == sealed_hashes[t['task_id']] for t in selected), 'Sealed tests must remain untouched'
    return selected, {
        'source_path': str(FROZEN),
        'source_sha256': hashlib.sha256(source).hexdigest(),
        'task_keys': keys,
        'public_functional_test_cases': sum(bool(t.get('feedback_test_source', '').strip()) for t in selected),
        'sealed_test_cases': sum(bool(t.get('test_source', '').strip()) for t in selected),
        'public_test_fixture': str(PUBLIC_TESTS_PATH) if use_public_tests else None,
        'public_test_fixture_sha256': fixture_hash,
        'public_test_methods': test_methods,
        'public_contract_underspecified_cases': sum(
            row['contract_status'] == 'underspecified' for row in test_methods.values()),
        'public_test_provenance': ('Prompt-based independent tests; underspecified return semantics, '
                                   'bit-index conventions, or domain behavior are NOT inferred from sealed tests.'),
        'sealed_test_sha256_by_task': sealed_hashes,
        'note': ('12 native-Windows-compatible Python MBPP Validation problems, NOT the original '
                 'H100 3-per-language 4-language shard. Public feedback contains only new '
                 'prompt-authored tests, NEVER sealed assertions. This is an exploratory local '
                 'development study, not a clean holdout score.'),
    }


def call_mode(python, selected_path: Path, output: Path, mode: str, args, dry_run: bool) -> int:
    max_dard = 0 if mode in ('dard_only', 'ar_only', 'ar_repair') else args.max_dard_repairs
    max_ar = args.max_ar_repairs if mode == 'ar_repair' else 0
    cmd = [str(python), '-u', str(CHILD), '--tasks-file', str(selected_path),
           '--output', str(output), '--language', 'py', '--limit', str(N_TASKS),
           '--mode', mode, '--quant', '4bit', '--base-diffusion', '--device', 'cuda:0',
           '--tokens', str(args.tokens), '--block-size', str(args.block_size),
           '--ar-tokens', str(args.ar_tokens),
           '--ar-length-retry-tokens', str(args.ar_length_retry_tokens),
           '--ar-length-retry', '--stop-duplicate-repairs',
           '--dard-steps', str(args.dard_steps), '--standard-steps', str(args.standard_steps),
           '--max-dard-repairs', str(max_dard), '--max-ar-repairs', str(max_ar),
           '--test-timeout', str(args.test_timeout), '--grading-timeout', str(args.grading_timeout),
           '--diagnostics', 'summary']
    if not args.no_uncertainty_routing and mode in ('dard_repair', 'hybrid'):
        cmd += ['--uncertainty-routing', '--dard-confidence-threshold',
                str(args.dard_confidence_threshold)]
    if dry_run:
        cmd.append('--dry-run')
    else:
        cmd.append('--allow-local-code-execution')
    if args.no_download:
        # The current Windows runner enables downloads by default. This flag is
        # intentionally not exposed until there is an audited offline mode.
        raise ValueError('--no-download is not supported by the current Windows runner')

    print('\n' + '=' * 70, flush=True)
    print(f'[12x5] mode={mode} | cases={N_TASKS} | GPU=RTX 5060 Ti 16GB | dry={int(dry_run)}', flush=True)
    print('[12x5] Command:', subprocess.list2cmdline(cmd), flush=True)
    print('=' * 70, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.parent / (mode + '.log')
    env = dict(os.environ)
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    with log.open('w', encoding='utf-8') as writer:
        proc = subprocess.Popen(cmd, cwd=str(WORKSPACE), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            writer.write(line)
            writer.flush()
            try:
                sys.stdout.write(line)
                sys.stdout.flush()
            except UnicodeEncodeError:
                print(line.encode('ascii', errors='replace').decode('ascii'), end='', flush=True)
        return proc.wait()


def read_mode_results(folder: Path, mode: str) -> tuple[dict, dict[str, dict]]:
    summary_path = folder / mode / 'summary.json'
    rows_path = folder / mode / 'case_results.jsonl'
    if not summary_path.is_file() or not rows_path.is_file():
        raise RuntimeError(f'Finished mode missing summary/grades: {mode}')
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in rows_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows) != N_TASKS or summary.get('cases') != N_TASKS:
        raise RuntimeError(f'Expected 12 final grade records for mode {mode}, got {len(rows)}')
    by_key = {row.get('task_key', row.get('key')): row for row in rows}
    if len(by_key) != N_TASKS:
        raise RuntimeError(f'Duplicate/missing case keys in {mode}')
    return summary, by_key


def save_tables(folder: Path, task_keys: list[str], *, manifest: dict | None = None) -> None:
    summaries: dict[str, dict] = {}
    case_rows: dict[str, dict[str, dict]] = {}
    for mode in MODES:
        summary, by_key = read_mode_results(folder, mode)
        summaries[mode] = summary
        case_rows[mode] = by_key
        if set(task_keys) != set(by_key):
            raise RuntimeError(f'Case selection mismatched in {mode}')

    grade_fields = ('mode', 'cases', 'graded', 'passed', 'failed', 'unknown_infrastructure',
                    'final_solve_rate_graded', 'fallback_cases', 'dard_calls', 'ar_calls',
                    'summed_active_wall_s_excludes_model_loading', 'backend_model_load_wall_s',
                    'backend_phase_wall_s')
    with (folder / 'grade_table.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=grade_fields)
        writer.writeheader()
        for mode, summary in summaries.items():
            writer.writerow({'mode': mode, **{key: summary.get(key) for key in grade_fields[1:]}})
    with (folder / 'case_comparison.csv').open('w', newline='', encoding='utf-8-sig') as f:
        names = ['task_key'] + [f'{mode}_passed' for mode in MODES] + [f'{mode}_status' for mode in MODES]
        names += ['hybrid_fallback_triggers', 'hybrid_selected_decoder',
                  'hybrid_restored_public_candidate', 'hybrid_dard_calls', 'hybrid_ar_calls',
                  'hybrid_first_dard_mean_confidence']
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for key in task_keys:
            row = {'task_key': key}
            for mode in MODES:
                item = case_rows[mode][key]
                row[f'{mode}_passed'] = item.get('final_passed')
                row[f'{mode}_status'] = item.get('final_status')
            hybrid = case_rows['hybrid'][key]
            row['hybrid_fallback_triggers'] = '|'.join(hybrid.get('fallback_triggers') or [])
            row['hybrid_selected_decoder'] = hybrid.get('last_backend')
            row['hybrid_restored_public_candidate'] = hybrid.get('restored_public_candidate', False)
            row['hybrid_dard_calls'] = hybrid.get('num_dard_calls', 0)
            row['hybrid_ar_calls'] = hybrid.get('num_ar_calls', 0)
            initial_dard = next((a for a in hybrid.get('attempts', []) if a.get('decoder') == 'dard'), {})
            row['hybrid_first_dard_mean_confidence'] = initial_dard.get('uncertainty', {}).get('mean_confidence')
            writer.writerow(row)
    # New audit table: verify the public tests actually caused retries/fallback.
    public_fields = ('mode', 'cases', 'first_public_failures', 'final_public_failures',
                     'public_failed_attempts', 'extra_generation_calls', 'ar_fallback_cases',
                     'first_dard_uncertain_cases', 'first_dard_low_confidence_cases',
                     'first_dard_incomplete_cases', 'uncertainty_fallback_cases',
                     'restored_public_candidates', 'ar_length_exhausted_cases',
                     'ar_length_retry_cases', 'ar_length_retry_calls',
                     'duplicate_repair_stopped_cases')
    public_rows = []
    for mode in MODES:
        rows = list(case_rows[mode].values())
        first_fail = sum(bool(r.get('attempts')) and
                         r['attempts'][0].get('public_test', {}).get('passed') is False for r in rows)
        final_fail = sum(r.get('feedback_passed') is False for r in rows)
        failed_attempts = sum(a.get('public_test', {}).get('passed') is False
                              for r in rows for a in r.get('attempts', []))
        total_calls = sum(int(r.get('num_dard_calls', 0)) + int(r.get('num_ar_calls', 0)) for r in rows)
        first_dard = [next((a for a in r.get('attempts', []) if a.get('decoder') == 'dard'), {})
                      for r in rows]
        def flagged(first, reason):
            return reason in first.get('uncertainty', {}).get('reasons', [])
        public_rows.append({'mode': mode, 'cases': len(rows),
                            'first_public_failures': first_fail,
                            'final_public_failures': final_fail,
                            'public_failed_attempts': failed_attempts,
                            'extra_generation_calls': total_calls - len(rows),
                            'ar_fallback_cases': sum(bool(r.get('used_ar_fallback')) for r in rows),
                            'first_dard_uncertain_cases': sum(bool(a.get('uncertainty', {}).get('flagged')) for a in first_dard),
                            'first_dard_low_confidence_cases': sum(flagged(a, 'low_dard_confidence') for a in first_dard),
                            'first_dard_incomplete_cases': sum(flagged(a, 'dard_incomplete') for a in first_dard),
                            'uncertainty_fallback_cases': sum(r.get('used_ar_fallback') and
                                any(t in ('dard_incomplete', 'low_dard_confidence')
                                    for t in (r.get('fallback_triggers') or [])) for r in rows),
                            'restored_public_candidates': sum(bool(r.get('restored_public_candidate')) for r in rows),
                            'ar_length_exhausted_cases': sum(any(
                                a.get('ar_length_exhausted') for a in r.get('attempts', [])) for r in rows),
                            'ar_length_retry_cases': sum(bool(r.get('length_retry_attempted')) for r in rows),
                            'ar_length_retry_calls': sum(sum(bool(a.get('ar_length_retry'))
                                for a in r.get('attempts', [])) for r in rows),
                            'duplicate_repair_stopped_cases': sum(bool(r.get('duplicate_repair_stopped'))
                                for r in rows)})
    with (folder / 'public_feedback_table.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=public_fields)
        writer.writeheader()
        writer.writerows(public_rows)
    # Sealed verdicts are read only AFTER all model choices have been frozen.
    # Explicit vs under-specified prompt contracts are therefore reported
    # separately; they must never steer generation/repair during a campaign.
    methods = (manifest or {}).get('public_test_methods', {})
    if methods:
        fields = ('mode', 'contract_status', 'cases', 'graded', 'passed', 'pass_rate')
        with (folder / 'contract_group_table.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for mode in MODES:
                for group in ('explicit', 'underspecified'):
                    subset = [case_rows[mode][key] for key in task_keys
                              if methods[key.split('/')[-2] + '/' + key.split('/')[-1]]['contract_status'] == group]
                    graded = sum(r.get('final_passed') in (True, False) for r in subset)
                    passed = sum(r.get('final_passed') is True for r in subset)
                    writer.writerow({'mode': mode, 'contract_status': group,
                                     'cases': len(subset), 'graded': graded,
                                     'passed': passed,
                                     'pass_rate': passed / graded if graded else None})
    (folder / 'aggregate_summary.json').write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding='utf-8')
    with (folder / 'RESULTS.txt').open('w', encoding='utf-8') as f:
        f.write('Windows RTX 5060 Ti, native Python MBPP validation 12x5\n')
        f.write('NOT the original 4-language H100 validation study.\n')
        public_count = (manifest or {}).get('public_functional_test_cases', 0)
        f.write(f'Public test cases: {public_count}/{N_TASKS} (new prompt-authored tests, not sealed)\n')
        f.write('Public test coverage is incomplete for ambiguous MBPP prompts; tests are not a proof of correctness.\n')
        f.write('This is an exploratory development study, not an untouched validation/holdout comparison.\n\n')
        f.write('V3 public test contract status: '
                f'{(manifest or {}).get("public_contract_underspecified_cases", "N/A")}/{N_TASKS} '
                'prompts under-specify part of the behavior; no hidden tests used as feedback.\n')
        dec = (manifest or {}).get('decoder_settings', {})
        f.write(f'Budgets: DARD={dec.get("tokens", "?")}, AR={dec.get("ar_tokens", "?")}, '
                f'AR length-retry={dec.get("ar_length_retry_tokens", "?")} tokens.\n\n')
        policy = (manifest or {}).get('uncertainty_routing', {})
        f.write(f'Uncertainty routing (DARD repair + Hybrid): {policy.get("enabled", False)}, '
                f'mean verified-token probability threshold={policy.get("threshold", "N/A")}\n')
        f.write('DARD token probability is not calibrated to correctness; compare routing cost and results.\n\n')
        for record in public_rows:
            mode = record['mode']
            summary = summaries[mode]
            f.write(f"{mode:12s} {summary.get('passed', '?')}/{summary.get('graded', '?')} "
                    f"first_public_fail={record['first_public_failures']} "
                    f"extra_calls={record['extra_generation_calls']} "
                    f"fallback={record['ar_fallback_cases']} "
                    f"ar_length_retry={record['ar_length_retry_cases']} "
                    f"duplicate_repairs_stopped={record['duplicate_repair_stopped_cases']} "
                    f"uncertainty_fallback={record['uncertainty_fallback_cases']} "
                    f"restored={record['restored_public_candidates']}\n")
    print('\n[12x5] COMPLETE: all 60 case-mode final grades produced.', flush=True)
    print('[12x5] Summary:', folder / 'grade_table.csv', flush=True)
    print('[12x5] Per-case:', folder / 'case_comparison.csv', flush=True)
    print('[12x5] Public feedback:', folder / 'public_feedback_table.csv', flush=True)
    if methods:
        print('[12x5] Prompt contract breakdown:', folder / 'contract_group_table.csv', flush=True)
    print('[12x5] Text report:', folder / 'RESULTS.txt', flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--no-public-tests', action='store_true', help='Restore original syntax-only feedback for A/B')
    p.add_argument('--no-uncertainty-routing', action='store_true',
                   help='Ablation: disable incomplete/low-confidence repair & fallback triggers')
    p.add_argument('--dard-confidence-threshold', type=float, default=0.85,
                   help='Mean probability threshold, uncalibrated; default 0.85 is exploratory')
    p.add_argument('--allow-local-code-execution', action='store_true')
    p.add_argument('--tokens', type=int, default=128,
                   help='DARD output token budget (AR has its own budget in V3)')
    p.add_argument('--ar-tokens', type=int, default=384)
    p.add_argument('--ar-length-retry-tokens', type=int, default=768)
    p.add_argument('--block-size', type=int, default=64)
    p.add_argument('--dard-steps', type=int, default=16)
    p.add_argument('--standard-steps', type=int, default=16)
    p.add_argument('--max-dard-repairs', type=int, default=1)
    p.add_argument('--max-ar-repairs', type=int, default=2)
    p.add_argument('--test-timeout', type=int, default=15)
    p.add_argument('--grading-timeout', type=int, default=30)
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--no-download', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if (not 16 <= args.tokens <= 1024 or not 16 <= args.ar_tokens <= 1024
            or not args.ar_tokens < args.ar_length_retry_tokens <= 1024):
        p.error('V3 requires DARD tokens in [16,1024] and 16 <= AR < AR retry <= 1024')
    if not 0 <= args.dard_confidence_threshold <= 1 or not math.isfinite(args.dard_confidence_threshold):
        p.error('--dard-confidence-threshold must be finite and within [0,1]')
    if not args.dry_run and not args.allow_local_code_execution:
        p.error('STOP: 60 generated code evaluations are NOT sandboxed. Run only in an isolated '
                'environment and explicitly add --allow-local-code-execution.')
    selected, manifest = get_tasks(use_public_tests=not args.no_public_tests)
    if args.output:
        folder = args.output.resolve()
    else:
        folder = WORKSPACE / 'out' / ('windows_5060ti_12x5_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    if folder.exists() and any(folder.iterdir()):
        p.error(f'Output folder is nonempty; choose a new --output: {folder}')
    folder.mkdir(parents=True, exist_ok=True)
    selected_path = folder / 'selected_tasks.jsonl'
    with selected_path.open('w', encoding='utf-8') as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    manifest.update({'orchestrator_protocol': 'windows_mbpp12_public_contract_v3',
                     'modes': list(MODES), 'case_mode_evaluations': N_TASKS * len(MODES),
                     'precision': '4bit', 'base_diffusion': True,
                     'decoder_settings': {'tokens': args.tokens, 'block_size': args.block_size,
                                          'dard_steps': args.dard_steps, 'standard_steps': args.standard_steps,
                                          'ar_tokens': args.ar_tokens,
                                          'ar_length_retry_tokens': args.ar_length_retry_tokens,
                                          'ar_length_retry_enabled': True,
                                          'stop_duplicate_repairs': True,
                                          'max_dard_repairs': args.max_dard_repairs,
                                          'max_ar_repairs': args.max_ar_repairs},
                     'uncertainty_routing': {'enabled': not args.no_uncertainty_routing,
                                             'enabled_modes': ['dard_repair', 'hybrid']
                                                if not args.no_uncertainty_routing else [],
                                             'threshold': args.dard_confidence_threshold,
                                             'confidence_measure': 'mean probability of final DARD-verified tokens; uncalibrated'},
                     'output': str(folder), 'dry_run': args.dry_run})
    (folder / 'experiment_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                                      encoding='utf-8')
    spec_path = folder / 'public_spec_contracts.csv'
    with spec_path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=('task_id', 'contract_status', 'method', 'note'))
        writer.writeheader()
        for key in manifest['task_keys']:
            task_id = '/'.join(key.split('/')[-2:])
            info = manifest['public_test_methods'].get(task_id, {})
            writer.writerow({'task_id': task_id, 'contract_status': info.get('contract_status', 'not_tested'),
                             'method': info.get('method', 'not_tested'),
                             'note': info.get('note', '')})
    print('[12x5] Frozen Validation Python MBPP tasks:', len(selected), flush=True)
    print('[12x5] Five modes:', ', '.join(MODES), flush=True)
    print('[12x5] Case-mode final evaluations planned:', N_TASKS * len(MODES), flush=True)
    print('[12x5] Public functional tests:', manifest['public_functional_test_cases'], '/ 12', flush=True)
    print('[12x5] Underspecified public contracts:', manifest['public_contract_underspecified_cases'], '/ 12', flush=True)
    print(f'[12x5] V3: DARD tokens={args.tokens}, AR tokens={args.ar_tokens}, '
          f'AR length retry={args.ar_length_retry_tokens}, duplicate repair stop=ON', flush=True)
    print('[12x5] Uncertainty routing:', 'ON' if not args.no_uncertainty_routing else 'OFF',
          '| DARD confidence threshold:', args.dard_confidence_threshold, flush=True)
    print('[12x5] Public test fixture SHA256:', manifest['public_test_fixture_sha256'], flush=True)
    print('[12x5] Warning: These are NOT the same four-language 12 tasks as the H100 sbatch.', flush=True)
    print('[12x5] Warning: Generated code execution is NOT sandboxed.', flush=True)
    for mode in MODES:
        rc = call_mode(sys.executable, selected_path, folder / mode, mode, args, args.dry_run)
        if rc != 0:
            print(f'[12x5] FAILED in mode={mode}, exit={rc}. Inspect: {folder / (mode + ".log")}', flush=True)
            return rc
    if not args.dry_run:
        save_tables(folder, manifest['task_keys'], manifest=manifest)
    else:
        print('[12x5] DRY-RUN only; no models or tests were run.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
