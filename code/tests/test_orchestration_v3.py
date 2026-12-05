"""V3 CPU-only tests: budget-aware AR, repeated repairs, no sealed leakage."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from dard_decoder import DARDConfig
from orchestration.hybrid_orchestrator import (
    HybridOrchestrator, HybridPolicy, CaseState, _extract_source
)
from scripts.run_windows_5060ti_12x5 import (
    get_tasks, _load_public_tests, save_tables, MODES
)
from tests.test_hybrid_orchestrator import fixture_task, final_verdict, public_verdict

GOOD = 'def f(x):\n    return x + 1\n'
BAD = 'def f(x):\n    return x\n'
TRUNC = 'def f(x):\n    return x +'


class Backend:
    def __init__(self, records):
        self.records = list(records)
        self.calls = []

    def generate(self, language, prompt, decoder, **kwargs):
        self.calls.append({'decoder': decoder, **kwargs})
        if not self.records:
            raise AssertionError('Unexpected additional model generation')
        return self.records.pop(0)


def answer(code, reason='eos'):
    return {'text': code, 'stop_reason': reason,
            'generated_tokens': 384 if reason == 'length' else 30,
            'budget_exhausted': reason == 'length', 'wall_s': 0.01}


def controller(mode, *, ar_repairs=0, dard_repairs=1):
    policy = HybridPolicy(mode=mode, max_new_tokens=128, max_dard_repairs=dard_repairs,
                          max_ar_repairs=ar_repairs,
                          ar_max_new_tokens=384, ar_length_retry_max_tokens=768,
                          ar_length_retry_enabled=True, stop_duplicate_repairs=True,
                          uncertainty_routing=False)
    return HybridOrchestrator(policy, DARDConfig(temperature=0, top_p=1),
                              public_tester=public_verdict, final_grader=final_verdict)


class V3RoutingTests(unittest.TestCase):
    def setUp(self):
        self.task = fixture_task()
        self.state = CaseState.from_task(self.task, seed=912)

    def test_ar_only_length_retry_gets_bigger_budget_and_fresh_prompt(self):
        c = controller('ar_only')
        model = Backend([answer(TRUNC, 'length'), answer(GOOD)])
        state = c.ar_phase(self.task, self.state, model)
        self.assertEqual([a['num_new_tokens'] for a in model.calls], [384, 768])
        self.assertEqual(model.calls[1]['old_code'], '')
        self.assertEqual(model.calls[1]['error'], '')
        self.assertTrue(state.length_retry_attempted)
        self.assertTrue(state.attempts[0]['ar_length_exhausted'])
        self.assertTrue(state.attempts[1]['ar_length_retry'])
        self.assertEqual(state.status, 'public_pass')
        self.assertTrue(c.finish(self.task, state)['final_passed'])

    def test_correct_short_ar_generation_does_not_retry(self):
        c = controller('ar_only')
        model = Backend([answer(GOOD)])
        state = c.ar_phase(self.task, self.state, model)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(model.calls[0]['num_new_tokens'], 384)
        self.assertFalse(state.length_retry_attempted)

    def test_ar_repair_stops_when_same_bad_code_repeats(self):
        c = controller('ar_repair', ar_repairs=3)
        model = Backend([answer(BAD), answer(BAD)])
        state = c.ar_phase(self.task, self.state, model)
        self.assertEqual(len(model.calls), 2)
        self.assertTrue(state.duplicate_repair_stopped)
        self.assertTrue(state.attempts[1]['duplicate_of_previous_decoder_attempt'])
        self.assertEqual(state.status, 'public_fail')
        self.assertFalse(c.finish(self.task, state)['final_passed'])

    def test_dard_duplicate_repair_stops_then_fallback(self):
        c = controller('hybrid', dard_repairs=3)
        dard = Backend([answer(BAD), answer(BAD)])
        state = c.dard_phase(self.task, self.state, dard)
        self.assertTrue(state.duplicate_repair_stopped)
        self.assertEqual(len(dard.calls), 2)
        self.assertEqual([a['num_new_tokens'] for a in dard.calls], [128, 128])
        self.assertEqual(state.status, 'needs_ar')
        ar = Backend([answer(GOOD)])
        state = c.ar_phase(self.task, state, ar)
        self.assertEqual(ar.calls[0]['num_new_tokens'], 384)
        self.assertTrue(c.finish(self.task, state)['final_passed'])

    def test_hybrid_ar_fallback_length_retry_works_without_sealed_lookahead(self):
        grader = Mock(side_effect=final_verdict)
        c = controller('hybrid', dard_repairs=0)
        c.final_grader = grader
        state = c.dard_phase(self.task, self.state, Backend([answer(BAD)]))
        grader.assert_not_called()
        ar = Backend([answer(TRUNC, 'length'), answer(GOOD)])
        state = c.ar_phase(self.task, state, ar)
        grader.assert_not_called()
        self.assertEqual([a['num_new_tokens'] for a in ar.calls], [384, 768])
        out = c.finish(self.task, state)
        self.assertTrue(out['used_ar_fallback'])
        self.assertTrue(out['length_retry_attempted'])
        self.assertTrue(out['final_passed'])
        self.assertEqual((out['num_dard_calls'], out['num_ar_calls']), (1, 2))
        grader.assert_called_once()

    def test_public_pass_at_length_kept_if_longer_retry_fails(self):
        c = controller('ar_only')
        ar = Backend([answer(GOOD, 'length'), answer(BAD)])
        state = c.ar_phase(self.task, self.state, ar)
        self.assertTrue(state.length_retry_attempted)
        self.assertTrue(state.restored_public_candidate)
        self.assertEqual(state.code, GOOD)
        self.assertTrue(c.finish(self.task, state)['final_passed'])

    def test_repair_after_length_retry_keeps_expanded_budget(self):
        c = controller('ar_repair', ar_repairs=1)
        ar = Backend([answer(TRUNC, 'length'), answer(BAD), answer(GOOD)])
        state = c.ar_phase(self.task, self.state, ar)
        self.assertEqual([a['num_new_tokens'] for a in ar.calls], [384, 768, 768])
        self.assertTrue(c.finish(self.task, state)['final_passed'])

    def test_unclosed_leading_code_fence_extraction(self):
        self.assertEqual(_extract_source('```python\ndef f(x):\n  return x+1')[0],
                         'def f(x):\n  return x+1\n')
        self.assertEqual(_extract_source('```python\ndef f(x): pass\n```')[0],
                         'def f(x): pass\n')
        self.assertFalse(_extract_source(GOOD)[1])

    def test_bad_length_retry_configuration_rejected(self):
        with self.assertRaisesRegex(ValueError, 'larger'):
            HybridPolicy(max_new_tokens=128, ar_max_new_tokens=384,
                         ar_length_retry_max_tokens=384,
                         ar_length_retry_enabled=True).validate()


class PublicSpecTests(unittest.TestCase):
    def test_prompt_contract_metadata_is_explicit(self):
        tests, _ = _load_public_tests()
        self.assertEqual(len(tests), 12)
        self.assertEqual(sum(t['contract_status']=='underspecified' for t in tests.values()), 6)
        selected, manifest = get_tasks()
        self.assertEqual(manifest['public_contract_underspecified_cases'], 6)
        self.assertEqual(manifest['public_functional_test_cases'], 12)
        self.assertTrue(all(r['feedback_test_source'].strip() for r in selected))

    def test_ambiguous_209_does_not_invent_return_contract(self):
        tests,_ = _load_public_tests()
        ns={}
        exec('import heapq\ndef heap_replace(heap,a): return heapq.heapreplace(heap,a)',ns,ns)
        exec(tests['MBPP/209']['tests'],ns,ns)
        ns={}
        exec('import heapq\ndef heap_replace(heap,a):\n    heapq.heapreplace(heap,a)\n    return heap',ns,ns)
        exec(tests['MBPP/209']['tests'],ns,ns)

    def test_ambiguous_236_does_not_assume_impossible_case_sentinel(self):
        tests,_ = _load_public_tests()
        for impossible_value in (-1,0):
            ns={}
            exec('def No_of_Triangle(N,K):\n    return (N//K)**2 if N>=K else '+str(impossible_value),ns,ns)
            exec(tests['MBPP/236']['tests'],ns,ns)

    def test_reporting_records_v3_telemetry(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            keys=[f'mbpp/py/MBPP/{i}' for i in range(12)]
            for mode in MODES:
                sub=root/mode
                sub.mkdir()
                (sub/'summary.json').write_text(json.dumps({'cases':12,'graded':12,'passed':12}),encoding='utf-8')
                with (sub/'case_results.jsonl').open('w',encoding='utf-8') as f:
                    for idx,key in enumerate(keys):
                        r={'task_key':key,'final_passed':True,'final_status':'passed',
                           'feedback_passed':True,'num_dard_calls':0,'num_ar_calls':1,
                           'used_ar_fallback':False,
                           'attempts':[{'public_test':{'passed':True},
                             'ar_length_exhausted': idx==0,'ar_length_retry':idx==0}],
                           'length_retry_attempted':idx==0,
                           'duplicate_repair_stopped':idx==1}
                        f.write(json.dumps(r)+'\n')
            manifest={'public_functional_test_cases':12,
                      'public_contract_underspecified_cases':6,
                      'decoder_settings':{'tokens':128,'ar_tokens':384,'ar_length_retry_tokens':768}}
            save_tables(root,keys,manifest=manifest)
            report=(root/'public_feedback_table.csv').read_text(encoding='utf-8-sig')
            self.assertIn('ar_length_retry_calls',report)
            self.assertIn('duplicate_repair_stopped_cases',report)
            self.assertIn('6/12', (root/'RESULTS.txt').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
