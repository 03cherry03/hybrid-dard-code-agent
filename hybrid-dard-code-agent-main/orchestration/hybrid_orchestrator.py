"""Function-level DARD -> public repair -> AR fallback orchestration.

This module reuses the repository's existing model and public/sealed evaluator
contracts.  It is deliberately *not* an autonomous repository-editing agent:
inputs are function benchmark Tasks, and the only model-visible feedback is
from ``evaluation.test_task(..., stage='feedback')``.

The two generation phases are separate so a single GPU never needs to hold
both 7B backends simultaneously.  Sealed grading runs only after the source
submission is frozen; it cannot affect repair or fallback decisions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import time
from typing import Any, Callable

from dard_decoder import DARDConfig
from datasets_code import Task
from evaluation import grade_final, strip_code, test_task

MODES = ("hybrid", "dard_only", "dard_repair", "ar_only", "ar_repair")


def _digest(obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def task_key(task: Task) -> str:
    return f"{task.dataset}/{task.language}/{task.task_id}"


@dataclass(frozen=True)
class HybridPolicy:
    """Predeclared repair policy shared across all selected benchmark tasks."""

    mode: str = "hybrid"
    max_dard_repairs: int = 2
    max_ar_repairs: int = 0
    max_new_tokens: int = 512
    standard_steps: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    public_test_timeout: int = 45
    sealed_grading_timeout: int = 300
    seed: int = 20261108
    generation_max_time: float | None = None  # cooperative model-side limit, not a hard GPU kill

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        for name in ("max_dard_repairs", "max_ar_repairs"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 8:
                raise ValueError(f"{name} must be an integer in [0,8]")
        if (not 16 <= self.max_new_tokens <= 1024 or self.standard_steps < 1
                or self.public_test_timeout < 1 or self.sealed_grading_timeout < 1):
            raise ValueError("Invalid token, decoding-step or evaluator-time budget")
        if not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0,2**32)")
        if not (math.isfinite(self.temperature) and self.temperature >= 0
                and math.isfinite(self.top_p) and 0 < self.top_p <= 1):
            raise ValueError("Invalid temperature / top-p")
        if self.generation_max_time is not None and (not math.isfinite(self.generation_max_time)
                                                      or self.generation_max_time <= 0):
            raise ValueError("generation_max_time must be positive, finite, or None")

    @property
    def uses_dard(self) -> bool:
        return self.mode in ("hybrid", "dard_only", "dard_repair")

    @property
    def uses_ar(self) -> bool:
        return self.mode in ("hybrid", "ar_only", "ar_repair")


@dataclass
class CaseState:
    """The public decision state; never stores or reads sealed test outcomes."""

    key: str
    task_sha256: str
    seed: int
    status: str = "pending"
    code: str = ""
    feedback: str = ""
    feedback_passed: bool | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    failure_kind: str | None = None
    error: str | None = None

    @classmethod
    def from_task(cls, task: Task, seed: int) -> "CaseState":
        return cls(key=task_key(task), task_sha256=_digest(asdict(task)), seed=seed)

    @classmethod
    def restore(cls, task: Task, data: dict[str, Any], seed: int) -> "CaseState":
        if (data.get("key") != task_key(task) or data.get("task_sha256") != _digest(asdict(task))
                or data.get("seed") != seed):
            raise ValueError("Saved case does not match the frozen task/seed: " + task_key(task))
        return cls(**{name: data[name] for name in cls.__dataclass_fields__})

    def dump(self) -> dict[str, Any]:
        return asdict(self)


class HybridOrchestrator:
    """Dependency-injectable, testable function-agent controller.

    ``dard_phase`` runs once per task; only tasks with public failures can
    enter ``ar_phase`` in hybrid mode. This makes the decision fully
    independent of the sealed final grader.
    """

    _GENERATION_FIELDS = (
        "wall_s", "model_wall_s", "model_forward_passes", "prompt_tokens",
        "generated_tokens", "output_tokens", "visible_output_tokens", "output_slots",
        "decoder_stop_reason", "stop_reason", "unfilled_mask_tokens", "gpu_peak_gib",
        "attention_fallback_steps", "forced_tokens", "measurement_complete",
        "instrumentation_affects_timing", "trained_adapter",
    )

    def __init__(self, policy: HybridPolicy, dard_config: DARDConfig, *,
                 public_tester: Callable[..., dict] | None = None,
                 final_grader: Callable[..., dict] | None = None):
        policy.validate()
        dard_config.validate()
        if (dard_config.temperature != policy.temperature
                or dard_config.top_p != policy.top_p):
            raise ValueError("DARD and shared sampling settings must agree")
        self.policy = policy
        self.dard_config = dard_config
        self.public_tester = public_tester or test_task
        self.final_grader = final_grader or grade_final

    @staticmethod
    def _attempt_seed(state: CaseState, decoder: str, attempt: int) -> int:
        offset = int(_digest({"key": state.key, "decoder": decoder})[:8], 16)
        return (state.seed + offset + attempt * 100003) % 2**32

    def _attempt(self, task: Task, state: CaseState, backend: Any, decoder: str) -> None:
        prior = state.code
        feedback = state.feedback if state.attempts else ""
        # Each decoder receives all of the preceding *public* feedback when
        # AR takes over. All calls reuse models.build_messages via generate().
        current_stage_number = sum(a["decoder"] == decoder for a in state.attempts)
        seed = self._attempt_seed(state, decoder, current_stage_number)
        start = time.perf_counter()
        try:
            response = backend.generate(
                task.language, task.prompt, decoder, seed=seed,
                num_new_tokens=self.policy.max_new_tokens,
                steps=self.policy.standard_steps, dard_config=self.dard_config,
                temperature=self.policy.temperature, top_p=self.policy.top_p,
                old_code=prior, error=feedback,
                max_time=self.policy.generation_max_time,
            )
            if not isinstance(response, dict) or not isinstance(response.get("text"), str):
                raise TypeError("Model backend returned no text response")
            code = strip_code(response["text"])
            generation = {k: response[k] for k in self._GENERATION_FIELDS if k in response}
            public = self.public_tester(
                task, code, "local", self.policy.public_test_timeout, stage="feedback")
            if public.get("passed") not in (True, False, None):
                raise TypeError("Public evaluator returned an invalid passed value")
            if public.get("stage") not in (None, "feedback") or public.get("sealed") is True:
                raise RuntimeError("Public evaluator unexpectedly returned a sealed verdict")
            state.code = code
            state.feedback_passed = public["passed"]
            # Only public feedback can be used by a subsequent generation.
            state.feedback = public.get("feedback", "") or public.get("status", "")
            state.attempts.append({
                "decoder": decoder, "attempt": current_stage_number + 1,
                "seed": seed, "code": code, "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "changed_from_previous": code != prior if prior else None,
                "generation": generation,
                "public_test": {k: public.get(k) for k in
                                ("passed", "status", "feedback", "test_wall_s", "feedback_scope")},
                "attempt_wall_s": round(time.perf_counter() - start, 6),
            })
            if public["passed"] is None:
                state.status = "infrastructure_error"
                state.failure_kind = "public_evaluator"
                state.error = str(public.get("status", "unknown"))
            elif public["passed"] is True:
                state.status = "public_pass"
            else:
                state.status = "public_fail"
        except Exception as exc:
            state.status = "infrastructure_error"
            state.failure_kind = "inference_or_evaluator_exception"
            state.error = f"{type(exc).__name__}: {exc}"
            state.attempts.append({
                "decoder": decoder, "attempt": current_stage_number + 1,
                "seed": seed, "attempt_wall_s": round(time.perf_counter() - start, 6),
                "exception": state.error,
            })
            # No fallback on infrastructure failures: they are not bad code.

    def dard_phase(self, task: Task, state: CaseState, backend: Any) -> CaseState:
        if not self.policy.uses_dard or state.status != "pending":
            raise ValueError("DARD phase requires a pending DARD-mode case")
        repairs = 0 if self.policy.mode == "dard_only" else self.policy.max_dard_repairs
        for _ in range(repairs + 1):
            self._attempt(task, state, backend, "dard")
            if state.status != "public_fail":
                break
        if self.policy.mode == "hybrid" and state.status == "public_fail":
            state.status = "needs_ar"
        return state

    def ar_phase(self, task: Task, state: CaseState, backend: Any) -> CaseState:
        if self.policy.mode == "hybrid":
            if state.status != "needs_ar":
                raise ValueError("AR fallback only runs after public DARD failures")
            repairs = self.policy.max_ar_repairs
        elif self.policy.mode in ("ar_only", "ar_repair"):
            if state.status != "pending":
                raise ValueError("AR-only phase requires a pending case")
            repairs = self.policy.max_ar_repairs if self.policy.mode == "ar_repair" else 0
        else:
            raise ValueError("AR phase is not available in this mode")
        for _ in range(repairs + 1):
            self._attempt(task, state, backend, "ar")
            if state.status != "public_fail":
                break
        return state

    def finish(self, task: Task, state: CaseState) -> dict[str, Any]:
        """Freeze the last code before sealed scoring; no model calls after this."""
        if state.status in ("pending", "needs_ar"):
            raise ValueError("Cannot grade a case before its selected model phase completes")
        verdict = None
        if state.status != "infrastructure_error":
            try:
                verdict = self.final_grader(task, state.code, "local", self.policy.sealed_grading_timeout)
            except Exception as exc:
                state.failure_kind = "sealed_grader_exception"
                state.error = f"{type(exc).__name__}: {exc}"
                verdict = {"passed": None, "status": "grading_exception", "sealed": True,
                           "grading_wall_s": 0, "sealed_diagnostics": state.error}
            if verdict.get("passed") is None:
                state.failure_kind = state.failure_kind or "sealed_grading_infrastructure"
        attempts = state.attempts
        dard = sum(a.get("decoder") == "dard" for a in attempts)
        ar = sum(a.get("decoder") == "ar" for a in attempts)
        selected = "ar" if ar else "dard" if dard else None
        final = verdict or {"passed": None, "status": "not_graded_infrastructure", "sealed": True}
        # Persist sealed diagnostics separately. No 'feedback' field is made
        # available to models after finish(), even in a resumed campaign.
        return {
            "task_key": state.key, "task_sha256": state.task_sha256,
            "language": task.language, "dataset": task.dataset,
            "mode": self.policy.mode, "seed": state.seed,
            "status": "graded" if final["passed"] is not None else "unknown_infrastructure",
            "feedback_passed": state.feedback_passed,
            "final_passed": final["passed"], "final_status": final.get("status"),
            "sealed_grading": final,
            "attempts": attempts, "num_dard_calls": dard, "num_ar_calls": ar,
            "used_ar_fallback": dard > 0 and ar > 0,
            "last_backend": selected, "final_code": state.code,
            "failure_kind": state.failure_kind, "error": state.error,
            "active_wall_s": round(sum(a.get("attempt_wall_s", 0) for a in attempts)
                                   + final.get("test_wall_s", final.get("grading_wall_s", 0)), 6),
            "generation_wall_s": round(sum(a.get("generation", {}).get("wall_s", 0)
                                           for a in attempts), 6),
        }


def summarize_cases(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Report unknown infrastructure outcomes separately, never as wrong code."""
    total = len(results)
    true = sum(r["final_passed"] is True for r in results)
    false = sum(r["final_passed"] is False for r in results)
    unknown = total - true - false
    fallback = [r for r in results if r.get("used_ar_fallback")]
    out = {
        "cases": total, "graded": true + false, "passed": true, "failed": false,
        "unknown_infrastructure": unknown,
        "final_solve_rate_graded": (true / (true + false) if true + false else None),
        "evaluation_coverage": (true + false) / total if total else None,
        "fallback_cases": len(fallback),
        "fallback_rate": len(fallback) / total if total else None,
        "fallback_final_passed": sum(r["final_passed"] is True for r in fallback),
        "dard_calls": sum(r.get("num_dard_calls", 0) for r in results),
        "ar_calls": sum(r.get("num_ar_calls", 0) for r in results),
        "summed_active_wall_s_excludes_model_loading": round(sum(r.get("active_wall_s", 0)
                                                                for r in results), 6),
    }
    by_language = {}
    for language in sorted({r["language"] for r in results}):
        selected = [r for r in results if r["language"] == language]
        by_language[language] = {"cases": len(selected),
                                 "passed": sum(r["final_passed"] is True for r in selected),
                                 "failed": sum(r["final_passed"] is False for r in selected),
                                 "unknown": sum(r["final_passed"] is None for r in selected)}
    out["languages"] = by_language
    return out
