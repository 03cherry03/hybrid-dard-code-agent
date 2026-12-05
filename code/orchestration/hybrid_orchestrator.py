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
import re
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


def _extract_source(text: str) -> tuple[str, bool]:
    """Extract a leading Markdown code fence, including an unclosed one.

    Incomplete fences are frequent when an AR generation hits its token cap.
    Do not alter the shared general-purpose strip_code/audit semantics.
    """
    if not isinstance(text, str):
        raise TypeError("Generated source must be a string")
    result = strip_code(text)
    raw = text.strip()
    opening = re.match(r"^```(?:[A-Za-z][\w.+#-]*)?[ \t]*\r?\n", raw)
    if opening and "```" not in raw[opening.end():]:
        return raw[opening.end():].strip() + "\n", True
    return result, False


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
    # Opt-in uncertainty routing. The original protocol remains the default
    # for historical comparisons; Windows MBPP12 runner explicitly enables it.
    uncertainty_routing: bool = False
    dard_confidence_threshold: float = 0.85
    # V3: optional decoder-specific length budget and a SINGLE larger AR retry.
    # Defaults preserve existing non-Windows/H100 experiments.
    ar_max_new_tokens: int | None = None
    ar_length_retry_max_tokens: int | None = None
    ar_length_retry_enabled: bool = False
    stop_duplicate_repairs: bool = False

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
        if not isinstance(self.uncertainty_routing, bool):
            raise ValueError("uncertainty_routing must be bool")
        if (isinstance(self.dard_confidence_threshold, bool)
                or not isinstance(self.dard_confidence_threshold, (float, int))
                or not math.isfinite(self.dard_confidence_threshold)
                or not 0.0 <= self.dard_confidence_threshold <= 1.0):
            raise ValueError("dard_confidence_threshold must be finite in [0,1]")
        for name in ("ar_max_new_tokens", "ar_length_retry_max_tokens"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)
                                      or not 16 <= value <= 1024):
                raise ValueError(f"{name} must be None or an integer in [16,1024]")
        if not isinstance(self.ar_length_retry_enabled, bool):
            raise ValueError("ar_length_retry_enabled must be bool")
        if not isinstance(self.stop_duplicate_repairs, bool):
            raise ValueError("stop_duplicate_repairs must be bool")
        if self.ar_length_retry_enabled:
            if (self.ar_length_retry_max_tokens is None or
                    self.ar_length_retry_max_tokens <= (self.ar_max_new_tokens or self.max_new_tokens)):
                raise ValueError("AR length retry requires a larger --ar-length-retry-tokens budget")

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
    # Keep a publicly passing DARD candidate if subsequent uncertainty
    # repairs or independent AR fallback regress. Sealed scores are NEVER used.
    best_public_code: str = ""
    best_public_decoder: str | None = None
    best_public_uncertainty: list[str] = field(default_factory=list)
    best_public_confidence: float | None = None
    selected_decoder: str | None = None
    fallback_triggers: list[str] = field(default_factory=list)
    restored_public_candidate: bool = False
    length_retry_attempted: bool = False
    duplicate_repair_stopped: bool = False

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
        "diagnostics_mode", "diagnostics",
        "incomplete", "verification_certified", "dard_mean_confidence",
        "dard_confidence_token_count", "dard_confidence_measure",
        "budget_exhausted", "generation_budget_tokens",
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

    def _dard_uncertainty(self, generation: dict[str, Any]) -> dict[str, Any]:
        """Decoder telemetry only, never sealed feedback or guessed confidence.

        Mean confidence is the uncalibrated probability of final verified
        tokens. Missing telemetry is explicitly unavailable, not 'low'.
        """
        confidence = generation.get("dard_mean_confidence")
        count = generation.get("dard_confidence_token_count")
        valid = (isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
                 and math.isfinite(confidence) and 0 <= confidence <= 1
                 and isinstance(count, int) and not isinstance(count, bool) and count > 0)
        mean = float(confidence) if valid else None
        reasons = []
        if (generation.get("incomplete") is True
                or generation.get("decoder_stop_reason") == "incomplete"
                or (isinstance(generation.get("unfilled_mask_tokens"), int)
                    and generation["unfilled_mask_tokens"] > 0)):
            reasons.append("dard_incomplete")
        if valid and mean < self.policy.dard_confidence_threshold:
            reasons.append("low_dard_confidence")
        return {"flagged": bool(reasons), "reasons": reasons,
                "mean_confidence": mean, "confidence_available": valid,
                "threshold": self.policy.dard_confidence_threshold,
                "measure": "uncalibrated_mean_verified_token_probability"}

    @staticmethod
    def _candidate_priority(decoder: str, uncertainty: dict[str, Any]) -> tuple:
        """Rank only PUBLIC-pass candidates; a passing AR fallback is preferred.

        This heuristic is not a correctness oracle and never sees sealed tests.
        """
        return (decoder == "ar", not uncertainty.get("flagged", False),
                uncertainty.get("mean_confidence") if uncertainty.get("mean_confidence") is not None else -1)

    def _remember_passing_code(self, state: CaseState, decoder: str, code: str,
                               uncertainty: dict[str, Any]) -> None:
        previous = {"flagged": bool(state.best_public_uncertainty),
                    "mean_confidence": state.best_public_confidence}
        if (not state.best_public_code or
                self._candidate_priority(decoder, uncertainty) >
                self._candidate_priority(state.best_public_decoder or "dard", previous)):
            state.best_public_code = code
            state.best_public_decoder = decoder
            state.best_public_uncertainty = list(uncertainty.get("reasons", []))
            state.best_public_confidence = uncertainty.get("mean_confidence")

    @staticmethod
    def _restore_passing_code(state: CaseState) -> bool:
        if not state.best_public_code:
            return False
        state.code = state.best_public_code
        state.feedback_passed = True
        state.feedback = ""  # Never turn sealed feedback into a repair prompt.
        state.selected_decoder = state.best_public_decoder
        state.status = "public_pass" if not state.best_public_uncertainty else "public_uncertain"
        state.restored_public_candidate = True
        return True

    @staticmethod
    def _attempt_seed(state: CaseState, decoder: str, attempt: int) -> int:
        offset = int(_digest({"key": state.key, "decoder": decoder})[:8], 16)
        return (state.seed + offset + attempt * 100003) % 2**32

    def _attempt(self, task: Task, state: CaseState, backend: Any, decoder: str,
                 *, token_limit: int | None = None, length_retry: bool = False) -> None:
        prior = state.code
        feedback = state.feedback if state.attempts else ""
        # A passing-but-uncertain DARD candidate is available: ask AR for an
        # independent solution rather than anchor it to the DARD source.
        independent_ar = (decoder == "ar" and state.status == "needs_ar"
                          and bool(state.best_public_code)
                          and state.best_public_decoder == "dard")
        if independent_ar or length_retry:
            # A length-truncated AR output is *not* a reliable source for
            # ordinary edit repair. Re-generate from the original specification
            # with a larger token limit, independently of the partial output.
            prior, feedback = "", ""
        # Each decoder receives all of the preceding *public* feedback when
        # AR takes over. All calls reuse models.build_messages via generate().
        current_stage_number = sum(a["decoder"] == decoder for a in state.attempts)
        requested_tokens = token_limit or (self.policy.ar_max_new_tokens or self.policy.max_new_tokens
                                           if decoder == "ar" else self.policy.max_new_tokens)
        seed = self._attempt_seed(state, decoder, current_stage_number)
        start = time.perf_counter()
        try:
            response = backend.generate(
                task.language, task.prompt, decoder, seed=seed,
                num_new_tokens=requested_tokens,
                steps=self.policy.standard_steps, dard_config=self.dard_config,
                temperature=self.policy.temperature, top_p=self.policy.top_p,
                old_code=prior, error=feedback,
                max_time=self.policy.generation_max_time,
            )
            if not isinstance(response, dict) or not isinstance(response.get("text"), str):
                raise TypeError("Model backend returned no text response")
            code, incomplete_markdown_fence = _extract_source(response["text"])
            generation = {k: response[k] for k in self._GENERATION_FIELDS if k in response}
            length_exhausted = decoder == "ar" and (generation.get("stop_reason") == "length"
                                                or generation.get("budget_exhausted") is True)
            uncertainty = (self._dard_uncertainty(generation) if decoder == "dard"
                           else {"flagged": bool(length_exhausted and self.policy.ar_length_retry_enabled),
                                 "reasons": (["ar_length_exhausted"] if length_exhausted
                                             and self.policy.ar_length_retry_enabled else []),
                                 "mean_confidence": None, "confidence_available": False})
            public = self.public_tester(
                task, code, "local", self.policy.public_test_timeout, stage="feedback")
            if public.get("passed") not in (True, False, None):
                raise TypeError("Public evaluator returned an invalid passed value")
            if public.get("stage") not in (None, "feedback") or public.get("sealed") is True:
                raise RuntimeError("Public evaluator unexpectedly returned a sealed verdict")
            state.code = code
            state.selected_decoder = decoder
            state.feedback_passed = public["passed"]
            # Only public feedback can be used by a subsequent generation.
            state.feedback = public.get("feedback", "") or public.get("status", "")
            previous_for_decoder = next((a for a in reversed(state.attempts)
                                         if a.get("decoder") == decoder and "code" in a), None)
            duplicate = bool(previous_for_decoder and previous_for_decoder["code"] == code)
            state.attempts.append({
                "decoder": decoder, "attempt": current_stage_number + 1,
                "seed": seed, "code": code, "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "changed_from_previous": code != prior if prior else None,
                "generation": generation,
                "requested_new_tokens": requested_tokens,
                "ar_length_exhausted": length_exhausted,
                "ar_length_retry": length_retry,
                "unclosed_markdown_fence": incomplete_markdown_fence,
                "duplicate_of_previous_decoder_attempt": duplicate,
                "uncertainty": uncertainty,
                "independent_ar_fallback": independent_ar,
                "public_test": {k: public.get(k) for k in
                                ("passed", "status", "feedback", "test_wall_s", "feedback_scope")},
                "attempt_wall_s": round(time.perf_counter() - start, 6),
            })
            if public["passed"] is None:
                state.status = "infrastructure_error"
                state.failure_kind = "public_evaluator"
                state.error = str(public.get("status", "unknown"))
            elif public["passed"] is True:
                self._remember_passing_code(state, decoder, code, uncertainty)
                if (decoder == "dard" and self.policy.uncertainty_routing
                        and self.policy.mode in ("hybrid", "dard_repair")
                        and uncertainty["flagged"]):
                    state.status = "public_uncertain"
                    notes = ", ".join(uncertainty["reasons"])
                    if uncertainty["mean_confidence"] is not None:
                        notes += f"; mean verified-token probability={uncertainty['mean_confidence']:.4f}"
                    public_scope = public.get("feedback_scope")
                    scope_text = ("Syntax-only checks PASSED (no public functional tests), but "
                                  if public_scope == "syntax_compile_only" else
                                  "Available public functional tests PASSED, but ")
                    state.feedback = ("[UNCERTAINTY_DIAGNOSTIC] " + scope_text +
                                      f"decoder telemetry flagged: {notes}. "
                                      "Recheck the original requirements and return complete source. "
                                      "Decoder confidence is not a correctness probability.")
                elif decoder == "ar" and length_exhausted and self.policy.ar_length_retry_enabled:
                    state.status = "public_length_exhausted"
                else:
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
                "partial_generation_diagnostics": getattr(exc, "generation_diagnostics", None),
            })
            # No fallback on infrastructure failures: they are not bad code.

    def dard_phase(self, task: Task, state: CaseState, backend: Any) -> CaseState:
        if not self.policy.uses_dard or state.status != "pending":
            raise ValueError("DARD phase requires a pending DARD-mode case")
        repairs = 0 if self.policy.mode == "dard_only" else self.policy.max_dard_repairs
        for _ in range(repairs + 1):
            self._attempt(task, state, backend, "dard")
            if state.status not in ("public_fail", "public_uncertain"):
                break
            if (self.policy.stop_duplicate_repairs and state.attempts[-1].get(
                    "duplicate_of_previous_decoder_attempt")):
                state.duplicate_repair_stopped = True
                break
        if state.status in ("public_fail", "public_uncertain"):
            if self.policy.mode == "hybrid":
                last_reasons = (state.attempts[-1].get("uncertainty", {}).get("reasons", [])
                                if state.attempts else [])
                state.fallback_triggers = (["public_test_failed"] if state.status == "public_fail"
                                           else list(last_reasons))
                if state.best_public_code and state.best_public_decoder == "dard":
                    # After a later unsuccessful repair, retain a public-pass
                    # candidate for potential restoration after AR.
                    state.fallback_triggers = sorted(set(
                        state.fallback_triggers + state.best_public_uncertainty))
                state.status = "needs_ar"
            elif state.best_public_code:
                self._restore_passing_code(state)
        return state

    def ar_phase(self, task: Task, state: CaseState, backend: Any) -> CaseState:
        if self.policy.mode == "hybrid":
            if state.status != "needs_ar":
                raise ValueError("AR fallback requires public failure or decoder uncertainty")
            repairs = self.policy.max_ar_repairs
        elif self.policy.mode in ("ar_only", "ar_repair"):
            if state.status != "pending":
                raise ValueError("AR-only phase requires a pending case")
            repairs = self.policy.max_ar_repairs if self.policy.mode == "ar_repair" else 0
        else:
            raise ValueError("AR phase is not available in this mode")
        repairs_used = 0
        next_length_retry = False
        while True:
            requested = (self.policy.ar_length_retry_max_tokens if next_length_retry
                         else (self.policy.ar_length_retry_max_tokens
                               if state.length_retry_attempted else
                               self.policy.ar_max_new_tokens or self.policy.max_new_tokens))
            self._attempt(task, state, backend, "ar", token_limit=requested,
                          length_retry=next_length_retry)
            if state.status == "infrastructure_error":
                break
            last = state.attempts[-1]
            if (self.policy.ar_length_retry_enabled and not state.length_retry_attempted
                    and last.get("ar_length_exhausted")
                    and self.policy.ar_length_retry_max_tokens > requested):
                state.length_retry_attempted = True
                next_length_retry = True
                continue
            next_length_retry = False
            if state.status not in ("public_fail", "public_length_exhausted"):
                break
            if (self.policy.stop_duplicate_repairs and
                    last.get("duplicate_of_previous_decoder_attempt")):
                state.duplicate_repair_stopped = True
                break
            if state.status == "public_fail" and repairs_used < repairs:
                repairs_used += 1
                continue
            break
        if state.status in ("public_fail", "public_length_exhausted") and state.best_public_code:
            self._restore_passing_code(state)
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
        selected = state.selected_decoder or ("ar" if ar else "dard" if dard else None)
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
            "routing_status": state.status,
            "fallback_triggers": state.fallback_triggers,
            "restored_public_candidate": state.restored_public_candidate,
            "length_retry_attempted": state.length_retry_attempted,
            "duplicate_repair_stopped": state.duplicate_repair_stopped,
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
