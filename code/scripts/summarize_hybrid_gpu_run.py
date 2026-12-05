#!/usr/bin/env python3
"""Merge four-language HybridDARD grading and optional DARD profiling outputs.

Reads already-frozen results; NEVER executes code, accesses hidden tests, or
changes generation decisions. Missing shards/modes fail explicitly unless
--allow-partial was requested for diagnosing an interrupted batch job.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

SUPPORTED = {"py", "rs", "js", "cpp"}
MODES = {"ar_only", "ar_repair", "dard_only", "dard_repair", "hybrid"}


def load_jsonl(path: Path):
    output = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid {path}:{n}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object in {path}:{n}")
            output.append(obj)
    return output


def metric(rows: list[dict]) -> dict:
    total = len(rows)
    passed = sum(row.get("final_passed") is True for row in rows)
    failed = sum(row.get("final_passed") is False for row in rows)
    unknown = total - passed - failed
    calls_d = sum(row.get("num_dard_calls", 0) for row in rows)
    calls_a = sum(row.get("num_ar_calls", 0) for row in rows)
    return {
        "cases": total,
        "passed": passed,
        "failed": failed,
        "unknown_infrastructure": unknown,
        "pass_rate_all_selected": round(passed / total, 6) if total else None,
        "pass_rate_graded_only": round(passed / (passed + failed), 6) if passed + failed else None,
        "evaluation_coverage": round((passed + failed) / total, 6) if total else None,
        "fallback_cases": sum(bool(r.get("used_ar_fallback")) for r in rows),
        "dard_calls": calls_d,
        "ar_calls": calls_a,
        # These values are per-case ACTIVE time, not true interactive E2E.
        "mean_active_wall_s_excl_model_loading": round(mean(r.get("active_wall_s", 0) for r in rows), 6) if rows else None,
        "mean_generation_wall_s_excl_loading": round(mean(r.get("generation_wall_s", 0) for r in rows), 6) if rows else None,
        "mean_forward_passes_per_case": (
            round(sum(float(a.get("generation", {}).get("model_forward_passes", 0))
                      for row in rows for a in row.get("attempts", [])
                      if isinstance(a.get("generation", {}).get("model_forward_passes"), (int, float))) / total, 3)
            if total else None),
    }


def profiles(rows: list[dict]) -> dict:
    component = defaultdict(float)
    decoder_calls = 0
    measured_calls = 0
    output = {"cases": len(rows), "dard_generations": 0,
              "generations_with_profile_components": 0,
              "component_wall_s": {}}
    for row in rows:
        for attempt in row.get("attempts", []):
            if attempt.get("decoder") != "dard":
                continue
            decoder_calls += 1
            gen = attempt.get("generation") or {}
            diag = (gen.get("diagnostics") or {}).get("decoder") or {}
            times = diag.get("component_wall_s") or {}
            if times:
                measured_calls += 1
            for key, value in times.items():
                if isinstance(value, (int, float)) and math.isfinite(value):
                    component[key] += float(value)
    output["dard_generations"] = decoder_calls
    output["generations_with_profile_components"] = measured_calls
    output["component_wall_s"] = {k: round(v, 6) for k, v in sorted(component.items())}
    if measured_calls:
        output["component_wall_s_per_measured_call"] = {
            k: round(v / measured_calls, 6) for k, v in sorted(component.items())}
    output["timing_notice"] = "CUDA-synchronized component wall time; profiling changes generation latency."
    return output


def summarize(root: Path, languages: list[str], modes: list[str], profile_enabled: bool, *, allow_partial=False) -> dict:
    missing = []
    seen_in_language: dict[str, dict[str, set[str]]] = defaultdict(dict)
    by_mode = {}
    by_language = {}
    raw = {}
    profile_data = {}
    for lang in languages:
        for mode in modes:
            folder = root / lang / mode
            path = folder / "case_results.jsonl"
            if not path.is_file() or not (folder / "summary.json").is_file():
                missing.append(f"{lang}/{mode}")
                continue
            rows = load_jsonl(path)
            if not rows:
                raise ValueError(f"No cases in {path}")
            if any(r.get("language") != lang or r.get("mode") != mode for r in rows):
                raise ValueError(f"Shard with mismatched mode or language: {path}")
            keys = [r["task_key"] for r in rows]
            if len(set(keys)) != len(keys):
                raise ValueError(f"Duplicate task keys in {path}")
            seen_in_language[lang][mode] = set(keys)
            raw[(lang, mode)] = rows
            by_language.setdefault(lang, {})[mode] = metric(rows)
        if profile_enabled:
            path = root / lang / "profile_dard_only" / "case_results.jsonl"
            if path.is_file():
                prs = load_jsonl(path)
                if any(r.get("language") != lang or r.get("mode") != "dard_only" for r in prs):
                    raise ValueError(f"Profile case mismatch: {path}")
                profile_data[lang] = profiles(prs)
            else:
                missing.append(f"{lang}/profile_dard_only")
    if missing and not allow_partial:
        raise ValueError("Missing required results: " + ", ".join(missing))
    for lang, mode_keys in seen_in_language.items():
        keys_list = list(mode_keys.items())
        if len(keys_list) > 1:
            baseline = keys_list[0][1]
            for mode, keys in keys_list[1:]:
                if keys != baseline:
                    raise ValueError(f"Unequal problem cohorts in {lang}: {keys_list[0][0]} vs {mode}")
    for mode in modes:
        group = [r for lang in languages for r in raw.get((lang, mode), [])]
        if group:
            by_mode[mode] = metric(group)
    cohort_comparison = None
    if "hybrid" in by_mode and "ar_only" in by_mode:
        a, h = by_mode["ar_only"], by_mode["hybrid"]
        if a["cases"] == h["cases"]:
            cohort_comparison = {
                "hybrid_minus_ar_pass_rate_percentage_points": round(
                    100 * (h["pass_rate_all_selected"] - a["pass_rate_all_selected"]), 3),
                "hybrid_minus_ar_mean_generation_wall_s": round(
                    h["mean_generation_wall_s_excl_loading"] - a["mean_generation_wall_s_excl_loading"], 6),
                "caveat": "Means exclude phase model loading/switching, grading in generation time, and interactive queueing."
            }
    return {
        "status": "partial" if missing else "complete",
        "languages": languages,
        "modes": modes,
        "by_mode": by_mode,
        "by_language": by_language,
        "dard_profile_separate_from_main_scores": profile_data,
        "hybrid_vs_ar_only": cohort_comparison,
        "missing": missing,
        "measurement_notes": [
            "pass_rate_all_selected denominator includes unknown infrastructure cases; always inspect unknown separately.",
            "All scores derive from sealed final tests after generation, public repair and fallback decisions are frozen.",
            "The orchestrator uses public tests for repair; cases without public functional tests only provide syntax/compile feedback.",
            "Per-case active/generation time excludes per-phase model loading and switching, GPU queuing, and portions of setup.",
            "Four concurrent GPU workers share CPU/RAM/I/O; avoid claiming isolated latency improvements.",
            "DARD profile run is separate and instrumented; DO NOT substitute its latency for the main summary-mode run.",
            "These are function benchmarks, NOT repository-editing SWE-bench agent success rates.",
        ],
    }


def write_artifacts(path: Path, result: dict) -> None:
    (path / "aggregate_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = ["mode", "cases", "passed", "failed", "unknown_infrastructure", "pass_rate_all_selected",
              "pass_rate_graded_only", "evaluation_coverage", "fallback_cases", "dard_calls", "ar_calls",
              "mean_generation_wall_s_excl_loading", "mean_active_wall_s_excl_model_loading",
              "mean_forward_passes_per_case"]
    with (path / "grade_table.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for mode, values in result["by_mode"].items():
            writer.writerow({"mode": mode, **values})
    lines = ["# HybridDARD: final-test pass rate + DARD profiling", "",
             f"**Job status:** {result['status']}", "",
             "| Mode | Cases | Pass | Fail | Infra unknown | Pass rate (all) | Graded only | Avg gen s* | Avg active s* | AR fallback |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode, row in result["by_mode"].items():
        fmt = lambda k: "-" if row.get(k) is None else f"{row[k]:.2%}" if "rate" in k else f"{row[k]:.3f}"
        lines.append(f"| {mode} | {row['cases']} | {row['passed']} | {row['failed']} | {row['unknown_infrastructure']} | "
                     f"{fmt('pass_rate_all_selected')} | {fmt('pass_rate_graded_only')} | "
                     f"{fmt('mean_generation_wall_s_excl_loading')} | "
                     f"{fmt('mean_active_wall_s_excl_model_loading')} | {row['fallback_cases']} |")
    lines += ["", "* Times are sums of per-attempt active time, averaged over cases. Model loads and switch times are NOT included.", "",
              "## Separate DARD profiling (do not mix into comparison latency)", ""]
    if result["dard_profile_separate_from_main_scores"]:
        for lang, profile in result["dard_profile_separate_from_main_scores"].items():
            lines.append(f"### {lang}: {profile['dard_generations']} DARD calls")
            for component, secs in profile["component_wall_s"].items():
                lines.append(f"- {component}: {secs:.3f} s (total)")
    else:
        lines.append("Not collected in this job.")
    lines += ["", "## Interpretation / limitations", ""]
    lines += [f"- {note}" for note in result["measurement_notes"]]
    if result["missing"]:
        lines += ["", "**Missing:** " + ", ".join(result["missing"])]
    (path / "RESULTS_KO.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--languages", default="py,rs,js,cpp")
    ap.add_argument("--modes", default="ar_only,dard_only,dard_repair,hybrid")
    ap.add_argument("--profile-enabled", action="store_true")
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args(argv)
    langs = [x.strip() for x in args.languages.split(",") if x.strip()]
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    if (not langs or len(set(langs)) != len(langs) or not set(langs) <= SUPPORTED
            or not modes or len(set(modes)) != len(modes) or not set(modes) <= MODES):
        ap.error("Invalid/duplicate languages or modes")
    if not args.run.is_dir():
        ap.error(f"Run directory missing: {args.run}")
    report = summarize(args.run, langs, modes, args.profile_enabled, allow_partial=args.allow_partial)
    write_artifacts(args.run, report)
    print(json.dumps({"status": report["status"], "by_mode": report["by_mode"],
                      "missing": report["missing"]}, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
