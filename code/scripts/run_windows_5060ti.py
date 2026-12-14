#!/usr/bin/env python3
"""Native Windows RTX 5060 Ti, single GPU, Python-only HybridDARD smoke pilot.

Reuses the project Orchestrator/controller and GPU backends while injecting a
Windows-specific, opt-in Python test runner instead of Linux /bin/sh evaluators.
Bundled demo cases are NOT the frozen validation/holdout benchmark.

Warning: running model-generated code is not a sandbox. Use a disposable VM or
Windows Sandbox; do not execute on a personal host containing secrets/data.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation import _program
from scripts.run_hybrid_orchestrator import cli, run_campaign

DEMO_TASKS = WORKSPACE / "data" / "demo" / "windows_5060ti_demo_tasks.jsonl"


def _preflight(languages, *, tasks=(), data_root=None):
    if languages != {"py"}:
        raise ValueError("Windows 5060 Ti pilot supports Python-only demo tasks")
    for task in tasks:
        if task.final_evaluator != "legacy_assert" or not task.test_source.strip():
            raise ValueError("This pilot requires embedded sealed Python asserts; official EvalPlus is not supported")
        if task.language != "py":
            raise ValueError("Only Python is supported in the native-Windows smoke pilot")
    return {"python": sys.version, "runner": "native_windows_opt_in_unisolated"}


def _test_code(task, code, runner, timeout, *, stage="feedback"):
    if runner != "local" or stage not in {"feedback", "final"}:
        raise ValueError("Invalid runner or test stage")
    begin = time.perf_counter()
    final = stage == "final"
    public_exists = bool(task.feedback_test_source.strip())
    payload = {
        "stage": stage,
        "sealed": final,
        "feedback_scope": None if final else ("public_tests" if public_exists else "syntax_compile_only"),
    }
    try:
        if not code.strip():
            raise SyntaxError("The model returned empty code")
        ast.parse(code)
        if not final and not public_exists:
            verdict, status, details = True, "feedback_passed", ""
        else:
            with tempfile.TemporaryDirectory(prefix="hybrid_dard_win_") as temp:
                work = Path(temp)
                source, _ = _program(task, code, stage=stage, work=work, executable=sys.executable)
                source_file = work / "solution.py"
                source_file.write_text(source, encoding="utf-8")
                env = dict(os.environ)
                env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
                # IMPORTANT: -I isolates Python imports, not Windows filesystem/network.
                # A timeout and temporary directory are NOT a secure sandbox.
                try:
                    completed = subprocess.run(
                        [sys.executable, "-I", "-B", "-X", "utf8", str(source_file)],
                        cwd=str(work), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        timeout=timeout, check=False,
                    )
                    details = completed.stdout[:5000].decode("utf-8", errors="replace")
                    verdict = completed.returncode == 0
                    status = ("passed" if final else "feedback_passed") if verdict else "test_failed"
                except subprocess.TimeoutExpired:
                    verdict, status, details = False, "timeout", f"Python test timeout ({timeout}s)"
    except SyntaxError as exc:
        verdict, status, details = False, "syntax_error", str(exc)
    except (OSError, ValueError, UnicodeError) as exc:
        verdict, status, details = None, "infra_error", f"{type(exc).__name__}: {exc}"
    payload.update(passed=verdict, status=status, feedback="" if final else details[:5000],
                   test_wall_s=round(time.perf_counter() - begin, 6))
    if final:
        payload.update(grading_wall_s=payload["test_wall_s"], sealed_diagnostics=details[:5000])
    return payload


def main(argv=None):
    wrapper = argparse.ArgumentParser(add_help=False)
    wrapper.add_argument("--allow-local-code-execution", action="store_true",
                         help="Explicitly accept running generated Python on this host (NOT sandboxed)")
    gate, passthrough = wrapper.parse_known_args(argv)
    is_dry = "--dry-run" in passthrough
    is_help = any(flag in passthrough for flag in ("-h", "--help"))
    if not gate.allow_local_code_execution and not is_dry and not is_help:
        raise SystemExit(
            "STOP: Generated code may read/change your files or access the network.\n"
            "Use a disposable VM/Windows Sandbox for evaluation. To opt in despite this risk, "
            "add --allow-local-code-execution (or run --dry-run for a safe plan)."
        )

    output = WORKSPACE / "out" / ("windows_5060ti_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    defaults = [
        "--data-root", str(WORKSPACE / "data"),
        "--tasks-file", str(DEMO_TASKS),
        "--output", str(output),
        "--language", "py", "--mode", "hybrid", "--limit", "1",
        "--quant", "4bit", "--base-diffusion", "--device", "cuda:0",
        "--tokens", "128", "--block-size", "64", "--dard-steps", "16",
        "--standard-steps", "16", "--max-dard-repairs", "1",
        "--max-ar-repairs", "0", "--allow-download",
        "--test-timeout", "15", "--grading-timeout", "30",
        "--diagnostics", "summary",
    ]
    args = cli(defaults + passthrough)
    if not args.base_diffusion or args.quant != "4bit":
        raise SystemExit("5060 Ti pilot requires --base-diffusion and --quant 4bit")
    if args.suites is not None:
        raise SystemExit("Only local demo JSONL supported. Official suites require Linux evaluator")
    print("[5060ti] Windows-native Python-only pilot; NOT official benchmark Pass@1", flush=True)
    print("[5060ti] Mode:", args.mode, "tasks:", args.limit, "output:", args.output, flush=True)
    if not is_dry:
        print("[SECURITY] Executing model-produced Python code without an OS sandbox.", flush=True)
    result = run_campaign(
        args, preflight=_preflight, public_tester=_test_code,
        final_grader=lambda task, code, runner, timeout: _test_code(
            task, code, runner, timeout, stage="final")
    )
    if not is_dry:
        print("[RESULT]", json.dumps({k: result.get(k) for k in
              ("cases", "passed", "failed", "fallback_cases", "final_solve_rate_graded")},
              ensure_ascii=False), flush=True)
        print("[FILES]", args.output / "summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
