#!/usr/bin/env python3
"""Exploratory 50/80 new MBPP tasks, type-stratified AR-only vs DARD-only.

Uses bundled V3 models/parameters. Prompts do NOT contain sealed test asserts.
No public functional feedback tests for this new cohort: baseline modes only.
WARNING: Model-produced Python executes without OS-level sandboxing.
"""
from __future__ import annotations

import argparse
import collections
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / 'data' / 'mbpp80' / 'catalog.json'
FROZEN = ROOT / 'data' / 'frozen' / 'ce-only-r32-1200-v1'
CHILD = ROOT / 'code' / 'scripts' / 'run_windows_5060ti.py'
MODES = ('ar_only', 'dard_only')
PROTOCOL = 'windows_mbpp80_type_comparison_v1'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def load_study(size: int) -> tuple[list[dict], list[dict], dict]:
    """Load exact, SHA-pinned task records, without altering sealed tests."""
    if size not in (50, 80):
        raise ValueError('Frozen task counts supported: 50 or 80')
    catalog = json.loads(CATALOG.read_text(encoding='utf-8'))
    if catalog.get('schema_version') != 1 or catalog.get('task_count') != 80:
        raise ValueError('Unexpected catalog version')
    source = {}
    for split in ('validation', 'holdout'):
        src = FROZEN / f'{split}_tasks.jsonl'
        if sha(src) != catalog['source_sha256_by_split'][split]:
            raise RuntimeError('Bundled frozen task source changed: ' + str(src))
        for row in jsonl(src):
            if row.get('dataset') == 'mbpp' and row.get('language') == 'py':
                key = (split, row['task_id'])
                if key in source:
                    raise ValueError('Repeated source task '+str(key))
                source[key] = row
    tasks, labels = [], []
    excluded = set(catalog['excluded_prior_12'])
    for label in catalog['tasks'][:size]:
        tid, split = label['task_id'], label['source_split']
        if tid in excluded:
            raise ValueError('Prior 12-task problem incorrectly selected: ' + tid)
        row = dict(source[(split, tid)])
        digest = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
        if digest != label['task_record_sha256']:
            raise RuntimeError('Frozen task record changed: ' + tid)
        if hashlib.sha256(row['test_source'].encode('utf-8')).hexdigest() != label['sealed_test_sha256']:
            raise RuntimeError('Sealed test modified: ' + tid)
        if row.get('final_evaluator') != 'legacy_assert' or not row['test_source'].strip():
            raise ValueError('Unsupported Windows evaluator or absent sealed tests: ' + tid)
        if row.get('feedback_test_source', '').strip():
            raise ValueError('Unexpected public tests in new baseline: ' + tid)
        tasks.append(row)
        labels.append(label)
    if len(set(t['task_id'] for t in tasks)) != size:
        raise ValueError('Task catalog must have distinct problem IDs')
    categories = collections.Counter(r['primary_category'] for r in labels)
    if len(categories) != 7 or min(categories.values()) < 7:
        raise ValueError('Stratified categories missing or too small')
    return tasks, labels, catalog


def write_csv(path: Path, rows: list[dict], headers: list[str] | None = None) -> None:
    headers = headers or (list(rows[0]) if rows else [])
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def selected_bytes(tasks: list[dict]) -> bytes:
    return ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in tasks).encode('utf-8')


def build_command(python: Path, tasksfile: Path, dest: Path, mode: str, args, partial: bool) -> list[str]:
    cmd = [str(python), '-u', str(CHILD),
           '--tasks-file', str(tasksfile), '--output', str(dest),
           '--language', 'py', '--limit', str(args.size), '--mode', mode,
           '--quant', '4bit', '--base-diffusion', '--device', 'cuda:0',
           '--tokens', str(args.tokens), '--ar-tokens', str(args.ar_tokens),
           '--ar-length-retry-tokens', str(args.ar_length_retry_tokens),
           '--ar-length-retry', '--stop-duplicate-repairs',
           '--block-size', str(args.block_size), '--dard-steps', str(args.dard_steps),
           '--standard-steps', str(args.standard_steps),
           '--max-dard-repairs', '0', '--max-ar-repairs', '0',
           '--test-timeout', str(args.test_timeout),
           '--grading-timeout', str(args.grading_timeout), '--diagnostics', 'summary',
           '--allow-holdout']
    if args.dry_run:
        cmd += ['--dry-run']
    else:
        cmd += ['--allow-local-code-execution']
    if partial:
        cmd += ['--resume']
    return cmd


def run_mode(cmd: list[str], mode: str, folder: Path) -> int:
    env = dict(os.environ)
    env['PYTHONIOENCODING'], env['PYTHONUTF8'] = 'utf-8', '1'
    print('\n'+'='*68)
    print(f'[MBPP80] mode={mode}  command={subprocess.list2cmdline(cmd)}')
    print('='*68, flush=True)
    log = folder / (mode + '.log')
    with log.open('a' if '--resume' in cmd else 'w', encoding='utf-8') as stream:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding='utf-8', errors='replace', text=True, env=env, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            stream.write(line)
            stream.flush()
            try:
                print(line, end='', flush=True)
            except UnicodeEncodeError:
                print(line.encode('ascii','replace').decode('ascii'),end='',flush=True)
        return proc.wait()


def completed_mode(folder: Path, mode: str, keys: set[str]) -> tuple[dict, dict[str, dict]]:
    sm = folder / mode / 'summary.json'
    cases = folder / mode / 'case_results.jsonl'
    if not sm.is_file() or not cases.is_file():
        raise FileNotFoundError('Missing completed '+mode+' results')
    summary = json.loads(sm.read_text(encoding='utf-8'))
    rows = jsonl(cases)
    indexed = {r['task_key']:r for r in rows}
    if len(rows) != len(keys) or len(indexed) != len(keys) or set(indexed) != keys:
        raise ValueError('Incomplete case cohort for '+mode)
    if summary.get('cases') != len(keys):
        raise ValueError('Case count mismatch in '+mode+' summary')
    return summary, indexed


def mode_metrics(row: dict) -> dict:
    first = next(iter(row.get('attempts') or []), {})
    gen = first.get('generation') or {}
    return {
        'passed':row.get('final_passed'), 'status':row.get('final_status'),
        'active_wall_s':row.get('active_wall_s'),
        'generation_wall_s':row.get('generation_wall_s'),
        'generated_tokens':gen.get('generated_tokens'),
        'stop_reason':gen.get('stop_reason'),
        'length_retry_used':bool(row.get('length_retry_attempted')),
        'total_calls':int(row.get('num_dard_calls') or 0)+int(row.get('num_ar_calls') or 0),
    }


def report(folder: Path) -> dict:
    """Read sealed grades only AFTER BOTH modes are finished."""
    manifest = json.loads((folder/'experiment_manifest.json').read_text(encoding='utf-8'))
    metadata = manifest['task_metadata']
    keys = [f"mbpp/py/{r['task_id']}" for r in metadata]
    results,summary = {},{}
    for mode in MODES:
        summary[mode],results[mode] = completed_mode(folder, mode, set(keys))
    cases=[]
    for label, key in zip(metadata, keys):
        a, d = mode_metrics(results['ar_only'][key]), mode_metrics(results['dard_only'][key])
        ap,dp = a['passed'], d['passed']
        if ap not in (True,False) or dp not in (True,False):
            overlap = 'unknown'
        elif ap and dp: overlap='both'
        elif ap: overlap='ar_only'
        elif dp: overlap='dard_only'
        else: overlap='neither'
        row = {'task_id':label['task_id'],'category':label['primary_category'],
               'skill_tags':'|'.join(label['skills']),'difficulty_proxy':label['difficulty_proxy'],
               'source_split':label['source_split'],'prompt_summary':label['prompt_summary'],
               'outcome':overlap}
        row.update({'ar_'+k:v for k,v in a.items()})
        row.update({'dard_'+k:v for k,v in d.items()})
        cases.append(row)
    write_csv(folder/'case_comparison.csv', cases)
    group_results = {}
    for field, csv_name, grouper in (
        ('category','topic_comparison.csv',lambda x:[x['category']]),
        ('skill_tag','skill_comparison.csv',lambda x:x['skill_tags'].split('|')),
        ('difficulty_proxy','difficulty_comparison.csv',lambda x:[x['difficulty_proxy']]),
        ('source_split','source_split_comparison.csv',lambda x:[x['source_split']]),
    ):
        groups=collections.defaultdict(list)
        for item in cases:
            for label in grouper(item):groups[label].append(item)
        aggregates=[]
        for name, rows in sorted(groups.items(),key=lambda x:(-len(x[1]),x[0])):
            ag=[r for r in rows if r['ar_passed'] in (True,False)]
            dg=[r for r in rows if r['dard_passed'] in (True,False)]
            jointly=[r for r in rows if r['outcome']!='unknown']
            ap=sum(r['ar_passed'] is True for r in ag)
            dp=sum(r['dard_passed'] is True for r in dg)
            ar_rate=ap/len(ag) if ag else None
            dard_rate=dp/len(dg) if dg else None
            def tot(column):return round(sum(float(r[column]) for r in rows if r[column] is not None),3)
            aggregates.append({
                field:name,'cases':len(rows), 'ar_graded':len(ag), 'dard_graded':len(dg),
                'ar_pass':ap,'dard_pass':dp,
                'ar_pass_rate':round(ar_rate,4) if ar_rate is not None else '',
                'dard_pass_rate':round(dard_rate,4) if dard_rate is not None else '',
                'delta_dard_minus_ar_pp':round(100*(dard_rate-ar_rate),2) if ar_rate is not None and dard_rate is not None else '',
                'ar_only_wins':sum(r['outcome']=='ar_only' for r in jointly),
                'dard_only_wins':sum(r['outcome']=='dard_only' for r in jointly),
                'both_pass':sum(r['outcome']=='both' for r in jointly),
                'both_fail':sum(r['outcome']=='neither' for r in jointly),
                'jointly_graded':len(jointly),
                'oracle_pass_existing_candidates':sum(r['outcome'] in ('both','ar_only','dard_only') for r in jointly),
                'ar_active_s_total':tot('ar_active_wall_s'),
                'dard_active_s_total':tot('dard_active_wall_s'),
            })
        group_results[field]=aggregates
        write_csv(folder/csv_name, aggregates)
    grade_fields=('mode','cases','graded','passed','failed','unknown_infrastructure','final_solve_rate_graded',
                  'fallback_cases','dard_calls','ar_calls','summed_active_wall_s_excludes_model_loading',
                  'backend_model_load_wall_s','backend_phase_wall_s')
    write_csv(folder/'grade_table.csv', [{'mode':m,**{k:summary[m].get(k) for k in grade_fields[1:]}} for m in MODES], list(grade_fields))
    counts=collections.Counter(r['outcome'] for r in cases)
    oracle=sum(r['outcome'] in ('both','ar_only','dard_only') for r in cases)
    jointly=sum(r['outcome']!='unknown' for r in cases)
    aggregate={'protocol':PROTOCOL,'cases':len(cases),'mode_summaries':summary,
               'overlap_counts':dict(counts),'oracle_existing_candidates_pass':oracle,
               'jointly_graded':jointly, 'category_results':group_results['category'],
               'warnings':['Not official MBPP pass@1: custom mix of historical canonical train/validation/test IDs.',
                           '33 bundled holdout tasks used for EXPLORATORY analysis; 26 untouched remain.',
                           'No prompt-only public functional tests: syntax-only feedback, no repair/fallback study.',
                           'Problem-type / difficulty labels are heuristic, not verified ground truth.',
                           'Original MBPP problems are public and might occur in pretraining.',
                           'Code executed without OS sandbox; run only in isolated environment.']}
    (folder/'aggregate_summary.json').write_text(json.dumps(aggregate,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['HybridDARD MBPP80 (AR vs DARD), custom exploratory cohort',
           f"N={len(cases)}  AR={summary['ar_only'].get('passed')}/{summary['ar_only'].get('graded')} "
           f"DARD={summary['dard_only'].get('passed')}/{summary['dard_only'].get('graded')}",
           f"Overlap: {dict(counts)}; oracle choose-existing-candidate: {oracle}/{jointly}",
           'No public functional tests in this baseline; sealed tests are used ONLY for final grading.',
           'Scores not comparable to official MBPP pass@1. Labels are provisional.',
           '', 'Category                         N    AR      DARD   AR-only  DARD-only  Delta DARD-AR (pp)']
    for group in sorted(group_results['category'],key=lambda x:x['category']):
        lines.append(f"{group['category']:27s} {group['cases']:2d}  {group['ar_pass']:2d}/{group['ar_graded']:2d}  "
                     f"{group['dard_pass']:2d}/{group['dard_graded']:2d}     "
                     f"{group['ar_only_wins']:2d}        {group['dard_only_wins']:2d}       "
                     f"{group['delta_dard_minus_ar_pp']}")
    lines += ['', 'DARD-only wins (potential complementarity):']
    lines += ['  '+r['task_id']+'  '+r['category']+'  '+r['prompt_summary'] for r in cases if r['outcome']=='dard_only'] or ['  (none)']
    lines += ['', 'AR-only wins:']
    lines += ['  '+r['task_id']+'  '+r['category']+'  '+r['prompt_summary'] for r in cases if r['outcome']=='ar_only'] or ['  (none)']
    lines += ['', 'Important: category sizes are 9-14, so differences are descriptive, not statistical proof.']
    (folder/'RESULTS_KO.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return aggregate


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true',help='No GPU / generated-code execution')
    parser.add_argument('--allow-local-code-execution',action='store_true',help='UNSANDBOXED opt-in')
    parser.add_argument('--size',type=int,choices=(50,80),default=80)
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--resume',action='store_true',help='Resume interrupted output; requires --output')
    parser.add_argument('--report-only',type=Path,default=None,help='Regenerate report from two completed modes (CPU only)')
    parser.add_argument('--tokens',type=int,default=128)
    parser.add_argument('--ar-tokens',type=int,default=384)
    parser.add_argument('--ar-length-retry-tokens',type=int,default=768)
    parser.add_argument('--block-size',type=int,default=64)
    parser.add_argument('--dard-steps',type=int,default=16)
    parser.add_argument('--standard-steps',type=int,default=16)
    parser.add_argument('--test-timeout',type=int,default=15)
    parser.add_argument('--grading-timeout',type=int,default=30)
    args=parser.parse_args(argv)
    if args.report_only:
        outcome=report(args.report_only.resolve())
        print('[MBPP80] Reports refreshed:',outcome['cases'],'cases')
        return 0
    if not args.dry_run and not args.allow_local_code_execution:
        parser.error('STOP: generated Python will execute WITHOUT an OS sandbox. Use an isolated VM or GPU host. '
                     'Opt in explicitly with --allow-local-code-execution.')
    if not (16<=args.tokens<=1024 and 16<=args.ar_tokens<args.ar_length_retry_tokens<=1024):
        parser.error('Invalid token budgets: require 16<=DARD<=1024 and 16<=AR<AR-retry<=1024')
    if args.resume and not args.output:
        parser.error('--resume requires --output <folder>')
    tasks,labels,catalog=load_study(args.size)
    folder=args.output.resolve() if args.output else ROOT/'out'/('windows_5060ti_mbpp80_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    params={k:getattr(args,k) for k in ('size','tokens','ar_tokens','ar_length_retry_tokens','block_size',
                                       'dard_steps','standard_steps','test_timeout','grading_timeout')}
    manifest={'protocol':PROTOCOL,'catalog_sha256':sha(CATALOG),
              'source_sha256_by_split':catalog['source_sha256_by_split'],
              'parameters':params,'modes':list(MODES),'task_metadata':labels,
              'task_keys':[f"mbpp/py/{t['task_id']}" for t in tasks],
              'source_split_counts':dict(collections.Counter(x['source_split'] for x in labels)),
              'category_counts':dict(collections.Counter(x['primary_category'] for x in labels)),
              'excluded_old12':catalog['excluded_prior_12'],
              'public_functional_test_cases':0, 'feedback_scope':'syntax_only',
              'not_official_MBPP_pass_at_1':True, 'sealed_tests_never_used_as_public_feedback':True,
              'unsandboxed_execution':True}
    mpath=folder/'experiment_manifest.json'
    selected=folder/'selected_tasks.jsonl'
    if args.resume:
        if not mpath.is_file() or not selected.is_file():
            parser.error('Cannot resume without existing manifest and selected_tasks.jsonl')
        if json.loads(mpath.read_text(encoding='utf-8')) != manifest:
            parser.error('Cannot resume because catalog/settings/selection changed')
        if selected.read_bytes() != selected_bytes(tasks):
            parser.error('Cannot resume because selected task bytes changed')
    else:
        if folder.exists() and any(folder.iterdir()):
            parser.error('Output directory already has contents; choose new --output or --resume')
        folder.mkdir(parents=True,exist_ok=True)
        selected.write_bytes(selected_bytes(tasks))
        mpath.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        write_csv(folder/'problem_list.csv', [
            {**label,'skills':'|'.join(label['skills'])} for label in labels],
            ['index','task_id','primary_category','skills','difficulty_proxy','source_split','required_name','prompt_summary','prompt_full'])
    print(f'[MBPP80] {args.size} DIFFERENT MBPP cases; old 12 excluded; {args.size*2} final evaluations',flush=True)
    print('[MBPP80] Modes: AR only + DARD only, V3 4-bit budgets (AR=384, DARD=128)',flush=True)
    print('[MBPP80] Category counts:',manifest['category_counts'],flush=True)
    print('[MBPP80] Bundled source splits:',manifest['source_split_counts'],flush=True)
    print('[MBPP80] Public functional tests: 0; syntax-only precheck is intentional for two baseline modes.',flush=True)
    print('[MBPP80] Output folder:',folder,flush=True)
    if not args.dry_run:
        print('[SECURITY] Executing generated code locally WITHOUT a true sandbox.',flush=True)
    for mode in MODES:
        done=False
        if args.resume:
            try:
                completed_mode(folder,mode,set(manifest['task_keys']))
                done=True
            except (FileNotFoundError,ValueError,KeyError,TypeError):
                pass
        if done:
            print('[MBPP80] Resume: completed mode skipped:',mode,flush=True)
            continue
        target=folder/mode
        partial=args.resume and target.is_dir() and any(target.iterdir())
        cmd=build_command(Path(sys.executable),selected,target,mode,args,partial)
        result=run_mode(cmd,mode,folder)
        if result:
            print(f'[MBPP80] Failed in {mode} (exit {result}); remaining data kept in {folder}',file=sys.stderr)
            return result
        if not args.dry_run:
            completed_mode(folder,mode,set(manifest['task_keys']))
    if args.dry_run:
        print(f'[MBPP80] DRY RUN COMPLETE: {args.size} tasks; no model inference.',flush=True)
    else:
        outcome=report(folder)
        print(f"[MBPP80] COMPLETE: {args.size*2} final grades; oracle upper bound "
              f"{outcome['oracle_existing_candidates_pass']}/{outcome['jointly_graded']}",flush=True)
        for f in ('grade_table.csv','topic_comparison.csv','skill_comparison.csv','case_comparison.csv','RESULTS_KO.txt'):
            print('[MBPP80] RESULT:',folder/f,flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
