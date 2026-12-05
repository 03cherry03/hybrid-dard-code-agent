"""CPU-only public-test fixture QA; never reads sealed assertion text as public feedback."""
from __future__ import annotations

import hashlib
import csv
import tempfile
import json
from pathlib import Path
import sys
import unittest

CODE = Path(__file__).resolve().parents[1]
WORKSPACE = CODE.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from datasets_code import Task
from evaluation import _program
from scripts.run_windows_5060ti_12x5 import get_tasks, _load_public_tests, save_tables, MODES
from scripts.run_windows_5060ti import _test_code
from dard_decoder import DARDConfig
from orchestration.hybrid_orchestrator import HybridOrchestrator, HybridPolicy, CaseState

REFERENCE = {
    'MBPP/151': '''
import math
def is_coprime(x,y): return math.gcd(x,y) == 1
''',
    'MBPP/176': '''
def perimeter_triangle(a,b,c): return a+b+c
''',
    'MBPP/178': '''
def string_literals(patterns,text): return [p for p in patterns if p in text]
''',
    'MBPP/200': '''
def position_max(list1):
    mx = max(list1)
    return [i for i,x in enumerate(list1) if x == mx]
''',
    'MBPP/209': '''
import heapq
def heap_replace(heap,a): return heapq.heapreplace(heap,a)
''',
    'MBPP/212': '''
def fourth_Power_Sum(n): return sum(i**4 for i in range(1,n+1))
''',
    'MBPP/228': '''
def all_Bits_Set_In_The_Given_Range(n,l,r):
    mask = ((1 << (r-l+1))-1) << (l-1)
    return (n & mask) == mask
''',
    'MBPP/236': '''
def No_of_Triangle(N,K): return (N//K)**2
''',
    'MBPP/249': '''
def intersection_array(array_nums1,array_nums2):
    return [x for x in array_nums1 if x in array_nums2]
''',
    'MBPP/258': '''
def count_odd(array_nums): return sum(1 for x in array_nums if x%2)
''',
    'MBPP/314': '''
def max_sum_rectangular_grid(grid,n):
    cols = [max(grid[0][i],grid[1][i]) for i in range(n)]
    incl = excl = 0
    for v in cols:
        incl, excl = excl + v, max(incl,excl)
    return max(incl,excl)
''',
    'MBPP/320': '''
def sum_difference(n): return sum(range(1,n+1))**2 - sum(i*i for i in range(1,n+1))
''',
}

class PublicTestsCheck(unittest.TestCase):
    def test_exactly_twelve_public_tests_and_original_sealed_hashes(self):
        selected, manifest = get_tasks()
        no_public, base_manifest = get_tasks(use_public_tests=False)
        self.assertEqual(len(selected), 12)
        self.assertEqual(manifest['public_functional_test_cases'], 12)
        self.assertEqual(base_manifest['public_functional_test_cases'], 0)
        self.assertEqual([t['task_id'] for t in selected], list(REFERENCE))
        self.assertEqual([t['task_id'] for t in selected], [t['task_id'] for t in no_public])
        for before, after in zip(no_public, selected):
            self.assertEqual(hashlib.sha256(before['test_source'].encode()).hexdigest(),
                             hashlib.sha256(after['test_source'].encode()).hexdigest())
            self.assertEqual(before['prompt'], after['prompt'])
            self.assertEqual(before['context_source'], after['context_source'])
            self.assertEqual(before['feedback_test_source'], '')
            self.assertTrue(after['feedback_test_source'])

    def test_reference_implementations_satisfy_all_independent_public_tests(self):
        tests, _ = _load_public_tests()
        for task_id, info in tests.items():
            with self.subTest(task_id=task_id):
                ns = {}
                exec(REFERENCE[task_id],ns,ns)
                exec(info['tests'],ns,ns)

    def test_obviously_broken_solutions_fail_public_tests(self):
        for row in get_tasks()[0]:
            with self.subTest(task_id=row['task_id']):
                name = row['required_name']
                code = f'def {name}(*args, **kwargs):\n    return None\n'
                # Return None must not pass meaningful functionality tests.
                ns = {}
                exec(code, ns, ns)
                with self.assertRaises((AssertionError, TypeError, ValueError, AttributeError)):
                    exec(row['feedback_test_source'], ns, ns)

    def test_feedback_program_uses_public_tests_only_not_sealed(self):
        from dataclasses import replace
        t = Task(dataset='demo', language='py', task_id='demo', number=0,
                 prompt='def f(x): pass', required_name='f',
                 feedback_test_source='assert f(2) == 3\n',
                 test_source="raise RuntimeError('NEVER_EXPOSE_SEALED')\n")
        generated, _ = _program(t, 'def f(x): return x+1', stage='feedback')
        self.assertIn('assert f(2) == 3', generated)
        self.assertNotIn('NEVER_EXPOSE_SEALED', generated)
        sealed, _ = _program(t, 'def f(x): return x+1', stage='final')
        self.assertIn('NEVER_EXPOSE_SEALED', sealed)
        self.assertNotIn('assert f(2) == 3', sealed)

    def test_real_windows_tester_exposes_public_failures_without_sealed_grade(self):
        source = next(t for t in get_tasks()[0] if t['task_id'] == 'MBPP/151')
        task = Task(**source)
        wrong = 'def is_coprime(x,y): return True'
        expected = REFERENCE['MBPP/151']
        fail = _test_code(task, wrong, 'local', 5, stage='feedback')
        good = _test_code(task, expected, 'local', 5, stage='feedback')
        self.assertEqual(fail['passed'], False)
        self.assertEqual(fail['feedback_scope'], 'public_tests')
        self.assertEqual(good['passed'], True)
        self.assertFalse(fail['sealed'])
        self.assertFalse(good['sealed'])

    def test_reporting_includes_public_feedback_aggregates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            keys = [f'mbpp/py/MBPP/{i}' for i in range(12)]
            for mode in MODES:
                sub = root / mode
                sub.mkdir()
                (sub / 'summary.json').write_text(json.dumps({'cases': 12, 'graded': 12,
                    'passed': 7, 'failed': 5, 'fallback_cases': 0, 'dard_calls': 12,
                    'ar_calls': 0}), encoding='utf-8')
                with (sub / 'case_results.jsonl').open('w', encoding='utf-8') as f:
                    for i, key in enumerate(keys):
                        first_pass = i % 2 == 0
                        row = {'task_key': key, 'final_passed': first_pass,
                               'final_status': 'passed' if first_pass else 'test_failed',
                               'feedback_passed': first_pass, 'num_dard_calls': 1, 'num_ar_calls': 0,
                               'used_ar_fallback': False,
                               'attempts': [{'public_test': {'passed': first_pass}}]}
                        f.write(json.dumps(row) + '\n')
            save_tables(root, keys, manifest={'public_functional_test_cases':12})
            self.assertTrue((root / 'grade_table.csv').is_file())
            self.assertTrue((root / 'public_feedback_table.csv').is_file())
            with (root / 'public_feedback_table.csv').open(encoding='utf-8-sig', newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 5)
            self.assertEqual(int(rows[0]['first_public_failures']), 6)
            self.assertEqual(int(rows[0]['extra_generation_calls']), 0)
            self.assertIn('Public test cases: 12/12', (root / 'RESULTS.txt').read_text(encoding='utf-8'))

    def test_controller_reaches_ar_fallback_on_public_failure(self):
        task = Task(**next(t for t in get_tasks()[0] if t['task_id'] == 'MBPP/151'))
        cfg = DARDConfig(temperature=0.0, top_p=1.0)
        def tester(task, code, runner, timeout, *, stage):
            return _test_code(task, code, runner, timeout, stage=stage)
        def grader(task, code, runner, timeout):
            # This is a synthetic terminal grade; never drives feedback.
            return {'passed': True, 'status': 'passed', 'sealed': True, 'stage': 'final', 'grading_wall_s': 0.0}
        ctrl = HybridOrchestrator(HybridPolicy(mode='hybrid', max_dard_repairs=0,
                  max_ar_repairs=0), cfg, public_tester=tester, final_grader=grader)
        class FakeBackend:
            def __init__(self, result): self.result = result
            def generate(self, *args, **kwargs): return {'text': self.result, 'wall_s': 0.01}
        state = ctrl.dard_phase(task, CaseState.from_task(task, 12), FakeBackend('def is_coprime(x,y): return True'))
        self.assertEqual(state.status, 'needs_ar')
        self.assertEqual(len(state.attempts), 1)
        state = ctrl.ar_phase(task, state, FakeBackend(REFERENCE['MBPP/151']))
        self.assertEqual(state.status, 'public_pass')
        end = ctrl.finish(task, state)
        self.assertTrue(end['used_ar_fallback'])
        self.assertEqual((end['num_dard_calls'],end['num_ar_calls']), (1,1))

if __name__ == '__main__':
    unittest.main()
