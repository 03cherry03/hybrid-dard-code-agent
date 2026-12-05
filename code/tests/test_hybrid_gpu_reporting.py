"""CPU-only tests for the four-GPU result aggregator."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.summarize_hybrid_gpu_run import summarize, write_artifacts


class ReportingTests(unittest.TestCase):
    def test_merges_graded_pass_rates_and_keeps_profile_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for lang in ("py", "rs"):
                for mode in ("ar_only", "hybrid"):
                    path = root / lang / mode
                    path.mkdir(parents=True)
                    data = [dict(task_key=f"test/{lang}/1", language=lang, mode=mode,
                                 final_passed=True, num_dard_calls=1, num_ar_calls=1,
                                 used_ar_fallback=True, active_wall_s=1.8,
                                 generation_wall_s=1.3, attempts=[]),
                            dict(task_key=f"test/{lang}/2", language=lang, mode=mode,
                                 final_passed=None if lang == "rs" else False,
                                 num_dard_calls=0, num_ar_calls=1,
                                 used_ar_fallback=False, active_wall_s=1.2,
                                 generation_wall_s=1.0, attempts=[])]
                    if mode == "ar_only":
                        data[0]["num_dard_calls"] = 0
                        data[0]["used_ar_fallback"] = False
                    (path / "case_results.jsonl").write_text("\n".join(json.dumps(r) for r in data) + "\n")
                    (path / "summary.json").write_text("{}")
                p = root / lang / "profile_dard_only"
                p.mkdir()
                (p / "case_results.jsonl").write_text(json.dumps({
                    "task_key": f"test/{lang}/1", "language": lang, "mode": "dard_only",
                    "attempts": [{"decoder": "dard", "generation": {
                        "diagnostics": {"decoder": {"component_wall_s": {"model_forward": 0.1}}}}}],
                    "final_passed": True}) + "\n")
            report = summarize(root, ["py", "rs"], ["ar_only", "hybrid"], True)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["by_mode"]["hybrid"]["cases"], 4)
            self.assertEqual(report["by_mode"]["hybrid"]["passed"], 2)
            self.assertEqual(report["by_mode"]["hybrid"]["unknown_infrastructure"], 1)
            self.assertEqual(report["by_mode"]["hybrid"]["pass_rate_all_selected"], 0.5)
            self.assertEqual(report["dard_profile_separate_from_main_scores"]["py"]["component_wall_s"]["model_forward"], .1)
            write_artifacts(root, report)
            self.assertTrue((root / "grade_table.csv").exists())
            self.assertIn("hybrid", (root / "RESULTS_KO.md").read_text())

    def test_missing_shards_fail_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Missing required results"):
                summarize(Path(tmp), ["py"], ["ar_only"], False)


if __name__ == "__main__":
    unittest.main()
