#!/usr/bin/env python3
"""Run a single-GPU, phased HybridDARD function-agent evaluation.

DARD handles its entire selected task cohort, is closed, then AR handles
public-feedback failures or opt-in decoding-uncertainty cases. This prevents both 7B backends from
residing on one GPU simultaneously and avoids per-task model reloads.

The resulting latency is *cohort-scheduled active work*, not an interactive
request's end-to-end wall latency; model load/switch costs are reported separately.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dard_decoder import DARDConfig
from datasets_code import CODE_GENERATION_SUITES, Task, load_tasks
from evaluation import preflight_local
from orchestration.hybrid_orchestrator import (CaseState, HybridOrchestrator, HybridPolicy,
                                 _digest, summarize_cases, task_key)
from storage import data_root

DEFAULT_TASKS = ROOT / "artifacts/ce-only-r32-1200-v1/data/validation_tasks.jsonl"
DEFAULT_ADAPTER = ROOT / "artifacts/ce-only-r32-1200-v1/adapter"
DEFAULT_DIFF_REVISION = "98bc42bfd871eeec92fd0a8439ab34f75b405204"


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as src:
        return [json.loads(line) for line in src if line.strip()]


def _append(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
        out.flush()
        os.fsync(out.fileno())


def _atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        json.dump(value, out, indent=2, ensure_ascii=False, default=str)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def load_selected_tasks(args) -> tuple[list[Task], dict]:
    if args.suites:
        suites = [name.strip() for name in args.suites.split(",") if name.strip()]
        if not suites or any(name not in CODE_GENERATION_SUITES for name in suites):
            raise ValueError(f"Only supported code-generation suites are allowed: {CODE_GENERATION_SUITES}")
        root = data_root(args.data_root)
        tasks = load_tasks(suites, root / "datasets/function-cache", 0, 0,
                           data_root=root, allow_download=False)
        source = {"kind": "prepared_suites", "suites": suites, "data_root": str(root)}
    else:
        path = args.tasks_file.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Task file missing: {path}")
        tasks = [Task(**row) for row in _load_jsonl(path)]
        source = {"kind": "tasks_jsonl", "path": str(path), "sha256": _sha_file(path)}
        if "holdout" in path.name.lower() and not args.allow_holdout:
            raise ValueError("Holdout is reserved for final scoring; rerun with --allow-holdout only after freezing policy")
    # Filter languages BEFORE applying --start/--limit. This lets four
    # independent GPUs select disjoint shards of the exact same frozen
    # validation cohort, instead of silently switching to other benchmarks.
    if args.language is not None:
        tasks = [task for task in tasks if task.language == args.language]
    source["language_filter"] = args.language
    if args.limit < 0 or args.start < 0:
        raise ValueError("--limit and --start must be nonnegative")
    tasks = tasks[args.start: args.start + args.limit if args.limit else None]
    if not tasks:
        raise ValueError("No tasks selected")
    keys = [task_key(task) for task in tasks]
    if len(set(keys)) != len(keys):
        raise ValueError("Selected task keys are not unique")
    source["selected_count"] = len(tasks)
    source["selected_task_sha256"] = _digest([asdict(task) for task in tasks])
    return tasks, source


def validate_adapter(args) -> Path | None:
    if args.mode in ("ar_only", "ar_repair"):
        return None
    if args.base_diffusion:
        return None
    path = args.adapter_path.resolve()
    config, weights = path / "adapter_config.json", path / "adapter_model.safetensors"
    if not config.is_file() or not weights.is_file():
        raise FileNotFoundError(f"LoRA adapter not prepared at {path}. Run 'git lfs pull' or supply --adapter-path; use --base-diffusion only intentionally.")
    with weights.open("rb") as file:
        prefix = file.read(80)
    if prefix.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise RuntimeError(f"The adapter at {weights} is a Git LFS pointer, not learned weights. Run 'git lfs pull' in an environment with Git LFS access.")
    return path


def cli(argv=None):
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                description="Function-agent DARD repair + AR fallback; final tests are sealed")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--tasks-file", type=Path, default=DEFAULT_TASKS,
                        help="Frozen Task JSONL (default: bundled validation cohort)")
    source.add_argument("--suites", default=None, help="Prepared suite names, comma-separated")
    p.add_argument("--allow-holdout", action="store_true", help="Only after policy is frozen")
    p.add_argument("--data-root", type=Path, default=data_root())
    p.add_argument("--language", choices=("py", "rs", "js", "cpp"), default=None,
                   help="Filter frozen tasks BEFORE --start/--limit (for 4-GPU shards)")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=3, help="0 means the full selected cohort")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="Only if exactly the same frozen configuration remains")
    p.add_argument("--dry-run", action="store_true", help="Validate task selection and print plan, without models/tools")
    p.add_argument("--mode", choices=("hybrid", "dard_only", "dard_repair", "ar_only", "ar_repair"),
                   default="hybrid")
    p.add_argument("--max-dard-repairs", type=int, default=2)
    p.add_argument("--max-ar-repairs", type=int, default=0)
    p.add_argument("--uncertainty-routing", action="store_true",
                   help="Also repair/fallback on DARD incomplete or measured low token confidence")
    p.add_argument("--dard-confidence-threshold", type=float, default=0.85,
                   help="Low-confidence gate on uncalibrated mean verified-token probability")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--ar-tokens", type=int, default=None,
                   help="AR primary output budget; defaults to --tokens (DARD budget is unchanged)")
    p.add_argument("--ar-length-retry-tokens", type=int, default=None,
                   help="AR output budget for a single fresh regeneration after length cutoff")
    p.add_argument("--ar-length-retry", action="store_true",
                   help="Enable one longer AR regeneration when stop_reason=length")
    p.add_argument("--stop-duplicate-repairs", action="store_true",
                   help="Stop repair loop when its code is identical to the preceding same-decoder code")
    p.add_argument("--standard-steps", type=int, default=64)
    p.add_argument("--seed", type=int, default=20261108)
    p.add_argument("--test-timeout", type=int, default=45)
    p.add_argument("--grading-timeout", type=int, default=300)
    p.add_argument("--generation-max-time", type=float, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--dard-model", default="apple/DiffuCoder-7B-cpGRPO")
    p.add_argument("--dard-revision", default=DEFAULT_DIFF_REVISION)
    p.add_argument("--ar-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    p.add_argument("--ar-revision", default=None)
    p.add_argument("--adapter-path", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--base-diffusion", action="store_true", help="Explicitly disable trained CE LoRA")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--quant", choices=("bf16", "4bit"), default="bf16")
    p.add_argument("--allow-download", action="store_true", help="Allow model downloads (task data still offline)")
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--dard-steps", type=int, default=64)
    p.add_argument("--tau-c", type=float, default=0.4)
    p.add_argument("--tau-u", type=float, default=0.75)
    p.add_argument("--transfer-limit", type=int, default=8)
    p.add_argument("--completion-policy", choices=("legacy_force", "verified_only",
                       "force_then_verify", "resample_then_verify"), default="resample_then_verify")
    p.add_argument("--completion-verification-steps", type=int, default=2)
    p.add_argument("--diagnostics", choices=("summary", "steps", "profile"), default="summary",
                   help="profile records synchronized DARD component times and perturbs latency")
    p.add_argument("--max-step-records", type=int, default=256,
                   help="Upper bound on per-generation detailed diagnostic records")
    args = p.parse_args(argv)
    if args.mode not in ("ar_only", "ar_repair") and not args.base_diffusion and args.quant != "bf16":
        p.error("The bundled LoRA adapter requires --quant bf16")
    if not args.device.startswith("cuda:") or not args.device[5:].isdigit():
        p.error("--device must be an explicit CUDA device like cuda:0")
    args.policy = HybridPolicy(
        mode=args.mode, max_dard_repairs=args.max_dard_repairs,
        max_ar_repairs=args.max_ar_repairs, max_new_tokens=args.tokens,
        standard_steps=args.standard_steps, temperature=args.temperature,
        top_p=args.top_p, public_test_timeout=args.test_timeout,
        sealed_grading_timeout=args.grading_timeout, seed=args.seed,
        generation_max_time=args.generation_max_time,
        uncertainty_routing=args.uncertainty_routing,
        dard_confidence_threshold=args.dard_confidence_threshold,
        ar_max_new_tokens=args.ar_tokens,
        ar_length_retry_max_tokens=args.ar_length_retry_tokens,
        ar_length_retry_enabled=args.ar_length_retry,
        stop_duplicate_repairs=args.stop_duplicate_repairs)
    args.dard_config = DARDConfig(
        block_size=args.block_size, steps_per_block=args.dard_steps,
        tau_c=args.tau_c, tau_u=args.tau_u, transfer_limit=args.transfer_limit,
        temperature=args.temperature, top_p=args.top_p, completion_policy=args.completion_policy,
        completion_verification_steps=args.completion_verification_steps,
        diagnostics=args.diagnostics, max_step_records=args.max_step_records)
    args.policy.validate()
    args.dard_config.validate()
    return args


def _frozen_settings(args, source: dict, adapter: Path | None) -> dict:
    sources = (ROOT / "orchestration/hybrid_orchestrator.py", ROOT / "scripts/run_hybrid_orchestrator.py",
               ROOT / "models.py", ROOT / "evaluation.py", ROOT / "dard_decoder.py")
    return {
        "protocol": ("hybrid_public_contract_length_retry_duplicate_guard_v3"
                     if args.ar_length_retry or args.stop_duplicate_repairs
                     else "hybrid_public_uncertainty_repair_sealed_final_v2"),
        "policy": asdict(args.policy), "dard_config": asdict(args.dard_config),
        "selected_tasks": source, "dard_model": args.dard_model,
        "dard_revision": args.dard_revision, "ar_model": args.ar_model,
        "ar_revision": args.ar_revision, "adapter_path": str(adapter) if adapter else None,
        "adapter_config_sha256": _sha_file(adapter / "adapter_config.json") if adapter else None,
        "adapter_weights_sha256": _sha_file(adapter / "adapter_model.safetensors") if adapter else None,
        # Freeze the exact learned bytes to prevent silent adapter changes on resume.
        "device": args.device, "quant": args.quant, "allow_download": args.allow_download,
        "source_sha256": {str(p.relative_to(ROOT)): _sha_file(p) for p in sources},
        "scheduling": "all_DARD_cases_then_close_then_AR_fallback_cases_then_sealed_grading",
    }


def _last_progress(path: Path) -> dict[str, dict]:
    rows = {}
    if path.is_file():
        for value in _load_jsonl(path):
            key = value.get("key", value.get("task_key"))
            if key in rows:
                raise RuntimeError(f"Duplicate persisted case in {path}: {key}")
            rows[key] = value
    return rows


def run_campaign(args, *, factory=None, public_tester=None, final_grader=None, preflight=None) -> dict:
    """Execute a resumable two-phase campaign (mockable without GPU)."""
    tasks, source = load_selected_tasks(args)
    if args.dry_run:
        schedule = ("DARD cohort -> release GPU -> AR fallback cohort -> sealed grades"
                    if args.mode == "hybrid" else
                    ("DARD cohort -> sealed grades" if args.policy.uses_dard
                     else "AR cohort -> sealed grades"))
        plan = {"mode": args.mode, "tasks": len(tasks), "languages": sorted({t.language for t in tasks}),
                "source": source, "dard_repair_budget": args.max_dard_repairs,
                "ar_repair_budget": args.max_ar_repairs, "model_scheduling": schedule,
                "uncertainty_routing": args.uncertainty_routing,
                "dard_confidence_threshold": args.dard_confidence_threshold,
                "ar_max_new_tokens": args.policy.ar_max_new_tokens or args.tokens,
                "ar_length_retry_max_tokens": args.policy.ar_length_retry_max_tokens,
                "ar_length_retry_enabled": args.policy.ar_length_retry_enabled,
                "stop_duplicate_repairs": args.policy.stop_duplicate_repairs,
                "ce_lora_adapter_required": args.policy.uses_dard and not args.base_diffusion}
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return plan
    adapter = validate_adapter(args)
    settings = _frozen_settings(args, source, adapter)
    output = args.output.resolve()
    if output.exists() and not args.resume and any(output.iterdir()):
        raise FileExistsError(f"Output directory exists and is not empty: {output}; choose a new --output or --resume")
    output.mkdir(parents=True, exist_ok=True)
    config = output / "config.json"
    if args.resume:
        if not config.is_file() or json.loads(config.read_text(encoding="utf-8")) != settings:
            raise RuntimeError("Cannot resume: configuration/source/task selection differs")
    else:
        _atomic_json(config, settings)
    preflight_fn = preflight or preflight_local
    preflight_fn({t.language for t in tasks}, tasks=tasks, data_root=args.data_root)
    controller = HybridOrchestrator(args.policy, args.dard_config,
                                    public_tester=public_tester, final_grader=final_grader)
    done = _last_progress(output / "case_results.jsonl")
    if any(key not in {task_key(t) for t in tasks} for key in done):
        raise ValueError("Output contains results from tasks outside the frozen selection")
    dard_log = output / "dard_progress.jsonl"
    ar_log = output / "ar_progress.jsonl"
    saved_dard, saved_ar = _last_progress(dard_log), _last_progress(ar_log)
    for state_map in (saved_dard, saved_ar):
        if any(key not in {task_key(t) for t in tasks} for key in state_map):
            raise ValueError("Output contains progress outside the frozen selection")
    states = {}
    for task in tasks:
        key = task_key(task)
        if key in done:
            continue
        saved = saved_ar.get(key) or saved_dard.get(key)
        states[key] = (CaseState.restore(task, saved, args.seed) if saved
                       else CaseState.from_task(task, args.seed))
    phase_events = output / "phase_events.jsonl"
    if factory is None:
        from models import create_backend
        factory = create_backend

    def phase(decoder: str, eligible: list[Task], logfile: Path) -> None:
        if not eligible:
            return
        kwargs = {"model_name": args.dard_model if decoder == "dard" else args.ar_model,
                  "quant": args.quant, "device": args.device,
                  "revision": args.dard_revision if decoder == "dard" else args.ar_revision,
                  "local_files_only": not args.allow_download}
        if decoder == "dard":
            kwargs["adapter_path"] = adapter
        start = time.perf_counter()
        _append(phase_events, {"stage": decoder, "event": "load_begin", "cases": len(eligible),
                               "utc": datetime.now(timezone.utc).isoformat()})
        backend = factory(decoder, **kwargs)
        model_loaded = time.perf_counter()
        try:
            if callable(getattr(backend, "metadata", None)):
                meta = backend.metadata()
                _append(phase_events, {"stage": decoder, "event": "backend_identity",
                                       "model_name": meta.get("model_name"),
                                       "resolved_revision": meta.get("resolved_revision"),
                                       "tokenizer_vocab_sha256": meta.get("tokenizer_vocab_sha256"),
                                       "trained_adapter": meta.get("trained_adapter")})
            for index, task in enumerate(eligible, 1):
                key = task_key(task)
                state = states[key]
                if decoder == "dard":
                    controller.dard_phase(task, state, backend)
                else:
                    controller.ar_phase(task, state, backend)
                _append(logfile, state.dump())
                print(f"[{decoder} {index}/{len(eligible)}] {key}: {state.status} "
                      f"({len(state.attempts)} total calls; "
                      f"fallback_triggers={','.join(state.fallback_triggers) or 'none'})", flush=True)
        finally:
            backend.close()
            _append(phase_events, {"stage": decoder, "event": "released",
                                   "model_load_wall_s": round(model_loaded - start, 6),
                                   "phase_wall_s": round(time.perf_counter() - start, 6),
                                   "utc": datetime.now(timezone.utc).isoformat()})

    if args.policy.uses_dard:
        phase("dard", [t for t in tasks if task_key(t) in states and
                        states[task_key(t)].status == "pending"], dard_log)
    if args.policy.uses_ar:
        required = "needs_ar" if args.mode == "hybrid" else "pending"
        phase("ar", [t for t in tasks if task_key(t) in states and
                      states[task_key(t)].status == required], ar_log)
    for index, task in enumerate(tasks, 1):
        key = task_key(task)
        if key in done:
            continue
        row = controller.finish(task, states[key])
        _append(output / "case_results.jsonl", row)
        done[key] = row
        print(f"[sealed {index}/{len(tasks)}] {key}: {row['final_status']}", flush=True)
    result = summarize_cases([done[task_key(t)] for t in tasks])
    with_tests = sum(bool(task.feedback_test_source.strip()) for task in tasks)
    result["public_feedback_coverage"] = {
        "tasks_with_public_functional_tests": with_tests,
        "syntax_compile_only_tasks": len(tasks) - with_tests,
        "caution": "Syntax/compile-only feedback cannot detect logical test failures until sealed grading; sealed failures never trigger fallback.",
    }
    events = _load_jsonl(phase_events) if phase_events.exists() else []
    result["backend_model_load_wall_s"] = round(sum(e.get("model_load_wall_s", 0)
                                                     for e in events if e.get("event") == "released"), 6)
    result["backend_phase_wall_s"] = round(sum(e.get("phase_wall_s", 0)
                                                for e in events if e.get("event") == "released"), 6)
    result["model_scheduling"] = "phased_single_gpu"
    result["diagnostics_mode"] = args.diagnostics
    result["latency_caveat"] = ("Summed active stage time excludes queued tasks and model loading. "
                                 "Phase events include load/switch overhead; not interactive per-request latency.")
    _atomic_json(output / "summary.json", result)
    return result


def main(argv=None):
    args = cli(argv)
    result = run_campaign(args)
    if not args.dry_run:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
