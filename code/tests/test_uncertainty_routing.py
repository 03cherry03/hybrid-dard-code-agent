"""CPU-only regression tests of public-test/decoder-uncertainty orchestration.

No GPU/model downloads are used, and sealed tests never influence routing.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from dard_decoder import DARDConfig
from orchestration.hybrid_orchestrator import CaseState, HybridOrchestrator, HybridPolicy
from scripts.run_hybrid_orchestrator import cli, run_campaign
from tests.test_hybrid_orchestrator import fixture_task, final_verdict, public_verdict
from models import build_messages


GOOD = 'def f(x):\n    return x + 1\n'
BAD = 'def f(x):\n    return x\n'


class SequenceBackend:
    def __init__(self, responses, tracker=None, name='dard'):
        self.responses = list(responses)
        self.calls = []
        self.tracker = tracker
        self.name = name
        if tracker is not None:
            tracker['loads'].append(name)
            tracker['active'] += 1
            tracker['max_active'] = max(tracker['active'], tracker['max_active'])

    def generate(self, language, prompt, decoder, **kwargs):
        self.calls.append({'decoder': decoder, **kwargs})
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return dict(item)

    def close(self):
        if self.tracker:
            self.tracker['active'] -= 1


def sample(code=GOOD, confidence=.94, stop='verified', count=30):
    return {'text': code, 'wall_s': 0.01, 'decoder_stop_reason': stop,
            'incomplete': stop == 'incomplete', 'dard_mean_confidence': confidence,
            'dard_confidence_token_count': count,
            'dard_confidence_measure': 'uncalibrated_mean_probability'}


def controller(*, mode='hybrid', repairs=2, threshold=.85, uncertainty=True, grader=None, tester=None):
    return HybridOrchestrator(HybridPolicy(mode=mode, max_dard_repairs=repairs,
                               uncertainty_routing=uncertainty,
                               dard_confidence_threshold=threshold),
                              DARDConfig(temperature=0, top_p=1),
                              public_tester=tester or public_verdict,
                              final_grader=grader or final_verdict)


class UncertaintyRoutingTests(unittest.TestCase):
    def setUp(self):
        self.task = fixture_task()

    def test_public_pass_low_confidence_is_repaired_and_then_accepted(self):
        c = controller(repairs=2)
        dard = SequenceBackend([sample(confidence=.78), sample(confidence=.93)])
        state = c.dard_phase(self.task, CaseState.from_task(self.task, 111), dard)
        self.assertEqual(state.status, 'public_pass')
        self.assertEqual(len(state.attempts), 2)
        self.assertEqual(state.attempts[0]['public_test']['passed'], True)
        self.assertEqual(state.attempts[0]['uncertainty']['reasons'], ['low_dard_confidence'])
        self.assertIn('[UNCERTAINTY_DIAGNOSTIC]', dard.calls[1]['error'])
        self.assertIn('PASSED', build_messages('py', 'make f', GOOD, dard.calls[1]['error'])[1]['content'])
        self.assertEqual(state.fallback_triggers, [])
        self.assertEqual(c.finish(self.task, state)['num_dard_calls'], 2)

    def test_public_pass_incomplete_triggers_independent_ar_fallback(self):
        grader = Mock(side_effect=final_verdict)
        c = controller(repairs=1, grader=grader)
        dard = SequenceBackend([sample(stop='incomplete'), sample(stop='incomplete')])
        ar = SequenceBackend([{'text': GOOD, 'wall_s': .01}], name='ar')
        state = c.dard_phase(self.task, CaseState.from_task(self.task, 111), dard)
        self.assertEqual(state.status, 'needs_ar')
        self.assertEqual(state.fallback_triggers, ['dard_incomplete'])
        grader.assert_not_called()
        state = c.ar_phase(self.task, state, ar)
        self.assertTrue(state.feedback_passed)
        self.assertEqual(ar.calls[0]['old_code'], '')
        self.assertEqual(ar.calls[0]['error'], '')
        row = c.finish(self.task, state)
        self.assertTrue(row['used_ar_fallback'])
        self.assertEqual((row['num_dard_calls'], row['num_ar_calls']), (2, 1))
        self.assertEqual(row['last_backend'], 'ar')
        grader.assert_called_once()

    def test_complete_high_confidence_pass_does_not_trigger_extra_calls(self):
        c = controller()
        backend = SequenceBackend([sample(confidence=.94)])
        state = c.dard_phase(self.task, CaseState.from_task(self.task, 111), backend)
        self.assertEqual(state.status, 'public_pass')
        self.assertEqual(len(backend.calls), 1)

    def test_missing_confidence_is_unknown_not_low_confidence(self):
        c = controller()
        backend = SequenceBackend([{'text': GOOD, 'decoder_stop_reason': 'verified'}])
        state = c.dard_phase(self.task, CaseState.from_task(self.task, 111), backend)
        self.assertEqual(state.status, 'public_pass')
        self.assertFalse(state.attempts[0]['uncertainty']['confidence_available'])
        self.assertEqual(state.attempts[0]['uncertainty']['reasons'], [])

    def test_failed_ar_fallback_restores_publicly_passing_dard_code(self):
        c = controller(repairs=0)
        state = c.dard_phase(self.task, CaseState.from_task(self.task, 111),
                             SequenceBackend([sample(GOOD, confidence=.79)]))
        self.assertEqual(state.status, 'needs_ar')
        ar = SequenceBackend([{'text': BAD, 'wall_s': .01}], name='ar')
        state = c.ar_phase(self.task, state, ar)
        self.assertEqual(state.code, GOOD)
        self.assertEqual(state.selected_decoder, 'dard')
        self.assertTrue(state.restored_public_candidate)
        row = c.finish(self.task, state)
        self.assertEqual(row['last_backend'], 'dard')
        self.assertTrue(row['used_ar_fallback'])
        self.assertTrue(row['final_passed'])
        self.assertEqual(row['fallback_triggers'], ['low_dard_confidence'])

    def test_failed_dard_repair_restores_previous_passing_code(self):
        c = controller(mode='dard_repair', repairs=1)
        backend = SequenceBackend([sample(GOOD, confidence=.79), sample(BAD, confidence=.94)])
        state = c.dard_phase(self.task, CaseState.from_task(self.task, 111), backend)
        self.assertEqual(len(state.attempts), 2)
        self.assertEqual(state.code, GOOD)
        self.assertTrue(state.feedback_passed)
        self.assertTrue(c.finish(self.task, state)['final_passed'])

    def test_public_failure_still_triggers_repair_and_anchored_ar_feedback(self):
        c = controller(repairs=0)
        state = c.dard_phase(self.task, CaseState.from_task(self.task, 111),
                             SequenceBackend([sample(BAD, confidence=.95)]))
        self.assertEqual(state.fallback_triggers, ['public_test_failed'])
        ar = SequenceBackend([{'text': GOOD}], name='ar')
        state = c.ar_phase(self.task, state, ar)
        self.assertIn('return x', ar.calls[0]['old_code'])
        self.assertIn('AssertionError', ar.calls[0]['error'])
        self.assertTrue(c.finish(self.task, state)['final_passed'])

    def test_legacy_or_disabled_uncertainty_keeps_original_behavior(self):
        c = controller(uncertainty=False)
        backend = SequenceBackend([sample(GOOD, confidence=.01, stop='incomplete')])
        state = c.dard_phase(self.task, CaseState.from_task(self.task, 111), backend)
        self.assertEqual(state.status, 'public_pass')
        self.assertEqual(len(backend.calls), 1)

    def test_infrastructure_error_never_triggers_fallback(self):
        grader = Mock()
        def infra(*a, **kw):
            return {'passed': None, 'status': 'timeout', 'stage': 'feedback'}
        c = controller(grader=grader, tester=infra)
        state = c.dard_phase(self.task, CaseState.from_task(self.task, 111),
                             SequenceBackend([sample(GOOD, stop='incomplete')]))
        self.assertEqual(state.status, 'infrastructure_error')
        self.assertIsNone(c.finish(self.task, state)['final_passed'])
        grader.assert_not_called()

    def test_threshold_validation(self):
        for invalid in (-.1, 1.1, float('nan'), float('inf')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                HybridPolicy(uncertainty_routing=True, dard_confidence_threshold=invalid).validate()


class CampaignRoutingTests(unittest.TestCase):
    def test_phased_one_gpu_sealed_after_ar_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'validation_tasks.jsonl'
            task = fixture_task(1)
            path.write_text(json.dumps(asdict(task)) + '\n', encoding='utf-8')
            calls = {'dard': None, 'ar': None}
            tracker = {'loads': [], 'active': 0, 'max_active': 0}
            grader = Mock(side_effect=final_verdict)

            def factory(decoder, **kwargs):
                backend = SequenceBackend([sample(stop='incomplete')]
                          if decoder == 'dard' else [{'text': GOOD}], tracker, decoder)
                calls[decoder] = backend
                return backend

            def args(*extra):
                return cli(['--tasks-file', str(path), '--limit', '0', '--output', str(root/'out'),
                            '--base-diffusion', '--uncertainty-routing', '--max-dard-repairs', '0',
                            '--mode', 'hybrid', *extra])

            report = run_campaign(args(), factory=factory, final_grader=grader,
                                  public_tester=public_verdict, preflight=lambda *a, **kw: None)
            self.assertEqual(report['passed'], 1)
            self.assertEqual(report['fallback_cases'], 1)
            self.assertEqual(tracker['loads'], ['dard', 'ar'])
            self.assertEqual(tracker['max_active'], 1)
            self.assertEqual(tracker['active'], 0)
            self.assertEqual(grader.call_count, 1)
            again = run_campaign(args('--resume'), factory=factory, final_grader=grader,
                                 public_tester=public_verdict, preflight=lambda *a, **kw: None)
            self.assertEqual(again, report)
            self.assertEqual(tracker['loads'], ['dard', 'ar'])
            self.assertEqual(grader.call_count, 1)


if __name__ == '__main__':
    unittest.main()