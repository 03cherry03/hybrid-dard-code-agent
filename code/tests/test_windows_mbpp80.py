"""CPU-only tests for the Windows MBPP80 type-study patch; never execute generated code."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'run_windows_5060ti_mbpp80.py'
spec = importlib.util.spec_from_file_location('mbpp80_runner_under_test', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class MBPP80Test(unittest.TestCase):
    def test_full_80_unique_and_excludes_old(self):
        tasks, labels, catalog = runner.load_study(80)
        self.assertEqual(len(tasks), 80)
        self.assertEqual(len(labels), 80)
        self.assertEqual(len({x['task_id'] for x in tasks}), 80)
        self.assertFalse(set(t['task_id'] for t in tasks) & set(catalog['excluded_prior_12']))
        self.assertEqual(sum(x['source_split'] == 'validation' for x in labels), 47)
        self.assertEqual(sum(x['source_split'] == 'holdout' for x in labels), 33)
        self.assertTrue(all(t['test_source'].strip() for t in tasks))
        self.assertTrue(all(not t.get('feedback_test_source', '').strip() for t in tasks))

    def test_balanced_first_50(self):
        tasks, labels, _ = runner.load_study(50)
        self.assertEqual(len(tasks), 50)
        from collections import Counter
        cats = Counter(r['primary_category'] for r in labels)
        self.assertEqual(len(cats), 7)
        self.assertGreaterEqual(min(cats.values()), 7)

    def test_report_with_synthetic_verdicts(self):
        _, labels, _ = runner.load_study(80)
        with tempfile.TemporaryDirectory(prefix='mbpp80_cpu_test_') as p:
            folder = Path(p)
            (folder/'experiment_manifest.json').write_text(json.dumps({'task_metadata':labels}),encoding='utf-8')
            for mode in ('ar_only','dard_only'):
                target=folder/mode
                target.mkdir()
                (target/'summary.json').write_text(json.dumps({'cases':80, 'graded':80, 'passed':40 if mode=='ar_only' else 27}),encoding='utf-8')
                with (target/'case_results.jsonl').open('w',encoding='utf-8') as w:
                    for n,item in enumerate(labels):
                        passed = n%2==0 if mode=='ar_only' else n%3==0
                        row={'task_key':f"mbpp/py/{item['task_id']}", 'final_passed':passed,
                             'final_status':'passed' if passed else 'test_failed',
                             'active_wall_s':1.5,'generation_wall_s':1.25,
                             'attempts':[{'generation':{'generated_tokens':50,'stop_reason':'eos'}}]}
                        w.write(json.dumps(row)+'\n')
            analysis=runner.report(folder)
            self.assertEqual(analysis['cases'],80)
            self.assertEqual(analysis['overlap_counts'].get('dard_only'),13)
            self.assertEqual(analysis['oracle_existing_candidates_pass'],53)
            self.assertEqual(len(runner.jsonl(folder/'ar_only'/'case_results.jsonl')),80)
            for filename in ('grade_table.csv','topic_comparison.csv','skill_comparison.csv',
                             'case_comparison.csv','RESULTS_KO.txt'):
                self.assertTrue((folder/filename).is_file(),filename)


if __name__ == '__main__':
    unittest.main()
