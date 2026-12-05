"""CPU-only hybrid orchestration tests; no 7B weights, network or CUDA required."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from dard_decoder import DARDConfig
from datasets_code import Task
from orchestration.hybrid_orchestrator import (CaseState, HybridOrchestrator, HybridPolicy,
                                 summarize_cases)
from scripts.run_hybrid_orchestrator import cli, run_campaign


def fixture_task(number: int = 1, language: str = "py") -> Task:
    return Task(dataset="humaneval", language=language, task_id=f"Case/{number}", number=number,
                prompt="Implement f(x) to return x + 1", test_source="assert f(1) == 2\n",
                required_name="f", family="humaneval", source_id=f"Case/{number}",
                feedback_test_source="assert f(0) == 1\n")


def public_verdict(task, code, runner, timeout, *, stage):
    assert stage == "feedback"
    assert runner == "local"
    passed = "return x + 1" in code
    return {"passed": passed, "status": "feedback_passed" if passed else "test_failed",
            "feedback": "" if passed else "AssertionError: f(0) != 1",
            "test_wall_s": 0.001, "sealed": False, "stage": "feedback",
            "feedback_scope": "public_tests"}


def final_verdict(task, code, runner, timeout):
    passed = "return x + 1" in code
    return {"passed": passed, "status": "passed" if passed else "test_failed",
            "feedback": "", "sealed": True, "stage": "final", "test_wall_s": .002}


class FakeBackend:
    def __init__(self, decoder, outputs, tracker=None):
        self.decoder = decoder
        self.outputs = list(outputs)
        self.calls = []
        self.tracker = tracker
        self.closed = False
        if tracker is not None:
            tracker["loads"].append(decoder)
            tracker["active"] += 1
            tracker["max_active"] = max(tracker["max_active"], tracker["active"])

    def generate(self, language, instruction, decoder, *, seed, num_new_tokens, steps,
                 dard_config, temperature, top_p, old_code, error, max_time):
        assert decoder == self.decoder
        self.calls.append({"language": language, "instruction": instruction,
                           "seed": seed, "old_code": old_code, "error": error,
                           "max_new_tokens": num_new_tokens})
        next_value = self.outputs.pop(0)
        if isinstance(next_value, Exception):
            raise next_value
        return {"text": next_value, "wall_s": .01, "model_forward_passes": 4,
                "decoder_stop_reason": "incomplete"}

    def close(self):
        if not self.closed and self.tracker is not None:
            self.tracker["active"] -= 1
        self.closed = True


class HybridAgentTests(unittest.TestCase):
    def setUp(self):
        self.task = fixture_task()
        self.cfg = DARDConfig(temperature=0, top_p=1)

    def controller(self, mode="hybrid", dard_repairs=2, ar_repairs=0, tester=None, grader=None):
        return HybridOrchestrator(
            HybridPolicy(mode=mode, max_dard_repairs=dard_repairs, max_ar_repairs=ar_repairs),
            self.cfg, public_tester=tester or public_verdict, final_grader=grader or final_verdict)

    def test_dard_repairs_from_public_feedback_then_no_ar(self):
        controller = self.controller()
        backend = FakeBackend("dard", ["def f(x):\n  return x\n", "def f(x):\n  return x + 1\n"])
        state = controller.dard_phase(self.task, CaseState.from_task(self.task, 12), backend)
        self.assertEqual(state.status, "public_pass")
        self.assertEqual(len(backend.calls), 2)
        self.assertIn("AssertionError", backend.calls[1]["error"])
        self.assertIn("return x", backend.calls[1]["old_code"])
        self.assertIsNone(state.failure_kind)
        result = controller.finish(self.task, state)
        self.assertTrue(result["final_passed"])
        self.assertEqual(result["num_dard_calls"], 2)
        self.assertFalse(result["used_ar_fallback"])

    def test_fallback_receives_last_source_and_only_public_feedback(self):
        grader = Mock(side_effect=final_verdict)
        controller = self.controller(dard_repairs=1, grader=grader)
        dard = FakeBackend("dard", ["def f(x):\n return x\n", "def f(x):\n return x * 2\n"])
        ar = FakeBackend("ar", ["def f(x):\n return x + 1\n"])
        state = controller.dard_phase(self.task, CaseState.from_task(self.task, 12), dard)
        self.assertEqual(state.status, "needs_ar")
        grader.assert_not_called()  # no hidden tests during the model's decision window
        state = controller.ar_phase(self.task, state, ar)
        self.assertEqual(state.status, "public_pass")
        self.assertIn("x * 2", ar.calls[0]["old_code"])
        self.assertIn("AssertionError", ar.calls[0]["error"])
        self.assertNotIn("assert f(1)", ar.calls[0]["instruction"])
        row = controller.finish(self.task, state)
        self.assertTrue(row["final_passed"])
        self.assertTrue(row["used_ar_fallback"])
        self.assertEqual((row["num_dard_calls"], row["num_ar_calls"]), (2, 1))
        grader.assert_called_once()

    def test_sealed_fail_is_not_used_to_trigger_fallback(self):
        grader = Mock(return_value={"passed": False, "status": "test_failed", "sealed": True,
                                           "feedback": "", "sealed_diagnostics": "HIDDEN_ANSWER", "test_wall_s": .01})
        controller = self.controller(grader=grader)
        backend = FakeBackend("dard", ["def f(x):\n return x + 1\n"])
        state = controller.dard_phase(self.task, CaseState.from_task(self.task, 12), backend)
        self.assertEqual(state.status, "public_pass")
        row = controller.finish(self.task, state)
        self.assertFalse(row["final_passed"])
        self.assertFalse(row["used_ar_fallback"])
        self.assertEqual(len(backend.calls), 1)
        grader.assert_called_once()

    def test_infrastructure_error_is_not_graded_or_fallbacked(self):
        def infra(*args, **kwargs):
            return {"passed": None, "status": "infra_error", "feedback": "worker crashed",
                    "stage": "feedback", "sealed": False, "test_wall_s": .1}
        grader = Mock()
        controller = self.controller(tester=infra, grader=grader)
        state = controller.dard_phase(self.task, CaseState.from_task(self.task, 12),
                                      FakeBackend("dard", ["def f(x): return x\n"]))
        self.assertEqual(state.status, "infrastructure_error")
        row = controller.finish(self.task, state)
        self.assertIsNone(row["final_passed"])
        self.assertEqual(row["failure_kind"], "public_evaluator")
        grader.assert_not_called()

    def test_generation_exception_is_infrastructure_not_wrong_code(self):
        controller = self.controller()
        state = controller.dard_phase(self.task, CaseState.from_task(self.task, 12),
                                      FakeBackend("dard", [RuntimeError("CUDA OOM")]))
        self.assertEqual(state.status, "infrastructure_error")
        self.assertIn("CUDA OOM", state.error)
        self.assertIsNone(controller.finish(self.task, state)["final_passed"])

    def test_dard_incomplete_not_a_reason_to_bypass_a_public_pass(self):
        controller = self.controller()
        state = controller.dard_phase(self.task, CaseState.from_task(self.task, 12),
                                      FakeBackend("dard", ["def f(x):\n return x + 1\n"]))
        self.assertEqual(state.status, "public_pass")
        self.assertEqual(state.attempts[0]["generation"]["decoder_stop_reason"], "incomplete")

    def test_ar_only_skips_dard_entirely(self):
        controller = self.controller(mode="ar_only")
        state = controller.ar_phase(self.task, CaseState.from_task(self.task, 12),
                                    FakeBackend("ar", ["def f(x):\n return x + 1\n"]))
        self.assertEqual(state.status, "public_pass")
        self.assertEqual(controller.finish(self.task, state)["num_dard_calls"], 0)

    def test_summary_does_not_score_infrastructure_as_failure(self):
        rows = [self.controller().finish(self.task, self.controller().dard_phase(
            self.task, CaseState.from_task(self.task, 12), FakeBackend("dard", ["def f(x):\n return x + 1\n"]))) ]
        rows += [{**rows[0], "task_key": "other", "final_passed": None}]
        report = summarize_cases(rows)
        self.assertEqual(report["graded"], 1)
        self.assertEqual(report["unknown_infrastructure"], 1)
        self.assertEqual(report["final_solve_rate_graded"], 1.0)
        self.assertEqual(report["evaluation_coverage"], 0.5)


class HybridCampaignTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.taskfile = self.root / "validation_tasks.jsonl"
        tasks = [fixture_task(i) for i in range(2)]
        self.taskfile.write_text("\n".join(json.dumps(asdict(task)) for task in tasks) + "\n", encoding="utf-8")
        self.output = self.root / "output"
        self.tracker = {"loads": [], "active": 0, "max_active": 0}
        self.generated = 0

    def arguments(self, *extra):
        return cli(["--tasks-file", str(self.taskfile), "--limit", "0",
                    "--output", str(self.output), "--mode", "hybrid", "--max-dard-repairs", "0",
                    "--base-diffusion", *extra])

    def factory(self, decoder, **kwargs):
        self.generated += 1
        if decoder == "dard":
            return FakeBackend("dard", ["def f(x):\n return x\n"] * 2, self.tracker)
        return FakeBackend("ar", ["def f(x):\n return x + 1\n"] * 2, self.tracker)

    def test_two_phases_only_one_backend_loaded_and_resume_no_extra_work(self):
        args = self.arguments()
        summary = run_campaign(args, factory=self.factory, public_tester=public_verdict,
                               final_grader=final_verdict, preflight=lambda *a, **kw: None)
        self.assertEqual(summary["cases"], 2)
        self.assertEqual(summary["passed"], 2)
        self.assertEqual(summary["fallback_cases"], 2)
        self.assertEqual(self.tracker["loads"], ["dard", "ar"])
        self.assertEqual(self.tracker["max_active"], 1)
        self.assertEqual(self.tracker["active"], 0)
        self.assertEqual(len((self.output / "dard_progress.jsonl").read_text().splitlines()), 2)
        self.assertEqual(len((self.output / "case_results.jsonl").read_text().splitlines()), 2)
        again = run_campaign(self.arguments("--resume"), factory=self.factory, public_tester=public_verdict,
                             final_grader=final_verdict, preflight=lambda *a, **kw: None)
        self.assertEqual(again, summary)
        self.assertEqual(self.tracker["loads"], ["dard", "ar"])

    def test_resume_refuses_mutated_task_file(self):
        run_campaign(self.arguments(), factory=self.factory, public_tester=public_verdict,
                     final_grader=final_verdict, preflight=lambda *a, **kw: None)
        with self.taskfile.open("a", encoding="utf-8") as out:
            out.write(json.dumps(asdict(fixture_task(3))) + "\n")
        with self.assertRaisesRegex(RuntimeError, "Cannot resume"):
            run_campaign(self.arguments("--resume"), factory=self.factory,
                         preflight=lambda *a, **kw: None)

    def test_dry_run_does_not_load_models_or_require_lfs(self):
        plan = run_campaign(self.arguments("--dry-run"), factory=self.factory)
        self.assertEqual(plan["tasks"], 2)
        self.assertEqual(self.tracker["loads"], [])
        self.assertFalse(self.output.exists())

    def test_holdout_requires_explicit_opt_in(self):
        renamed = self.root / "holdout_tasks.jsonl"
        self.taskfile.rename(renamed)
        args = cli(["--tasks-file", str(renamed), "--output", str(self.output),
                    "--base-diffusion", "--dry-run"])
        with self.assertRaisesRegex(ValueError, "Holdout is reserved"):
            run_campaign(args)

    def test_language_filter_applies_before_limit_on_frozen_tasks(self):
        from scripts.run_hybrid_orchestrator import load_selected_tasks
        extra = fixture_task(3, language="rs")
        with self.taskfile.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(extra)) + "\n")
        args = self.arguments("--language", "rs", "--limit", "1", "--dry-run")
        tasks, source = load_selected_tasks(args)
        self.assertEqual([task.language for task in tasks], ["rs"])
        self.assertEqual(source["language_filter"], "rs")
        self.assertEqual(source["selected_count"], 1)

    def test_profile_diagnostics_are_saved_with_attempt(self):
        class ProfileBackend(FakeBackend):
            def generate(self, *args, **kwargs):
                obj = super().generate(*args, **kwargs)
                obj["diagnostics_mode"] = "profile"
                obj["diagnostics"] = {"decoder": {"component_wall_s": {"model_forward": 0.23}}}
                return obj
        state = self.arguments("--diagnostics", "profile").dard_config
        self.assertEqual(state.diagnostics, "profile")
        controller = HybridOrchestrator(HybridPolicy(mode="dard_only"), state,
                                       public_tester=public_verdict, final_grader=final_verdict)
        task = fixture_task(42)
        case = controller.dard_phase(task, CaseState.from_task(task, 6),
                                     ProfileBackend("dard", ["def f(x):\n return x + 1\n"]))
        saved = controller.finish(task, case)
        self.assertEqual(saved["attempts"][0]["generation"]["diagnostics_mode"], "profile")
        self.assertEqual(saved["attempts"][0]["generation"]["diagnostics"]["decoder"]["component_wall_s"]["model_forward"], 0.23)

    def test_bundled_adapter_lfs_pointer_rejected_with_helpful_error(self):
        from scripts.run_hybrid_orchestrator import validate_adapter
        args = cli(["--output", str(self.output)])
        with self.assertRaisesRegex(RuntimeError, "Git LFS pointer"):
            validate_adapter(args)


class ActualPythonEvaluatorIntegrationTest(unittest.TestCase):
    def test_public_pass_but_hidden_failure_cannot_trigger_ar_fallback(self):
        """Exercise evaluation.py's real local Python runner, not a mocked judge."""
        import sys
        import evaluation
        task = Task(dataset="humaneval", language="py", task_id="real_public_hidden",
                    number=1, prompt="Implement f(x) = x + 1",
                    test_source="assert f(1) == 2\n",
                    feedback_test_source="assert f(0) == 1\n", required_name="f")
        old = evaluation._EXECUTABLES.get("py")
        evaluation._EXECUTABLES["py"] = sys.executable
        try:
            controller = HybridOrchestrator(HybridPolicy(mode="hybrid"),
                                             DARDConfig(temperature=0, top_p=1))
            # This candidate passes the PUBLIC f(0) check but not hidden f(1).
            state = controller.dard_phase(task, CaseState.from_task(task, 4),
                                          FakeBackend("dard", ["def f(x):\n    return 1\n"]))
            self.assertEqual(state.status, "public_pass")
            result = controller.finish(task, state)
            self.assertFalse(result["final_passed"])
            self.assertFalse(result["used_ar_fallback"])
            self.assertEqual(result["num_dard_calls"], 1)
        finally:
            if old is None:
                evaluation._EXECUTABLES.pop("py", None)
            else:
                evaluation._EXECUTABLES["py"] = old


if __name__ == "__main__":
    unittest.main()
