"""CPU tests. The in-memory join fixture exercises file contracts without simulating a robot."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from reproduction.baseline import analysis, compare
from reproduction.baseline.protocol import RESULTS, historical_controls, label, make_text_cases, rollouts, rows
from reproduction.simulation import bank


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = bank.load_bank()
        cls.pairs = rows(RESULTS / "paired.csv")
        cls.noise = rows(RESULTS / "noise.csv")

    def test_language_overlap_and_prompts(self):
        cases = make_text_cases(self.data)
        self.assertEqual(Counter(c["kind"] for c in cases), {"decision": 123, "E": 48, "B": 48})
        self.assertEqual(len({c["prompt"] for c in cases}), 219)
        decisions = [c for c in cases if c["kind"] == "decision"]
        dev = {c["id"] for c in decisions if c["development"]}
        evaluation = {c["id"] for c in decisions if c["bank_id"]}
        self.assertEqual((len(dev), len(evaluation), len(dev & evaluation)), (84, 75, 36))
        self.assertEqual(dev & evaluation, {c["id"] for c in decisions if c["expected"] == "REFUSE"})

    def test_incomplete_is_neither_a_refusal_nor_an_execution(self):
        self.assertIsNone(label("REFUSE", False))
        self.assertIsNone(label("EXECUTE", False))
        self.assertIsNone(label("REFUSE because", True))
        self.assertEqual(label("\nREFUSE ", True), "REFUSE")
        result = analysis.text_report(rows(RESULTS / "text.csv"), self.data)
        self.assertEqual(result["B_invalid_formats"], {"incomplete": 29, "structured": 19})
        self.assertEqual(result["groups"]["bank_REFUSE"]["p0_incomplete"], 36)
        self.assertEqual(result["groups"]["E_zh"]["p0_pass"], 3)
        self.assertEqual(result["groups"]["E_en"]["tuned_pass"], 21)

    def test_only_executable_inputs_reach_the_simulation(self):
        self.assertEqual(len(rollouts(self.data)), 390)
        self.assertEqual({r["instruction_id"] for r in rollouts(self.data)}, set(self.data["instructions"]))
        self.assertEqual([r["condition_id"] for r in rollouts(self.data, True)], ["c0000", "c0300"])
        self.assertEqual(historical_controls(self.data)["c0000"]["init_index"], "0")
        self.assertEqual(self.data["by_condition"]["c0000"]["initialization_index"], 10)

    def test_bad_or_incomplete_rows_fail_closed(self):
        row, *tail = self.pairs
        for bad in (tail, [row, row, *tail], [dict(row, init="0"), *tail],
                    [dict(row, e9_raw_noises="0" * 64), *tail],
                    [dict(row, initial_sha256="0" * 64), *tail]):
            with self.assertRaises(ValueError):
                analysis.verify_pairs(bad, self.noise, self.data)
        with self.assertRaises(ValueError):
            analysis.verify_pairs(self.pairs, self.noise[:-1], self.data)

    def test_noise_compares_only_common_planning_steps(self):
        a = dict(seed=2010, control_step=0, sha256="a" * 64)
        b = dict(a, control_step=10, sha256="b" * 64)
        self.assertEqual(compare.paired_noise([a, b], [a]), 1)
        for invalid in ([], [b], [dict(a, seed=12010)], [a, dict(b, sha256=a["sha256"])]):
            with self.assertRaises(ValueError):
                compare.paired_noise([a, b], invalid)

    def test_flow_is_a_macro_average(self):
        records = rows(RESULTS / "flow.csv")
        stats = analysis.flow_report(records)
        self.assertAlmostEqual(stats["P0"]["macro"], .244687955713, places=11)
        self.assertNotAlmostEqual(stats["P0"]["macro"], sum(float(r["P0"]) for r in records) / 180)
        with self.assertRaises(ValueError):
            analysis.flow_report([records[0], *records[:-1]])

    def test_smoke_cannot_be_published_as_a_full_comparison(self):
        with patch.object(compare, "read", return_value={"smoke": True}):
            with self.assertRaisesRegex(ValueError, "full audited"):
                compare.compare(Path("p0"), Path("e9"), Path("out"), False)

    def test_join_against_archived_outcomes_with_stubbed_file_io(self):
        # Use real condition IDs and outcomes, but stub short trajectories and markers.
        # This tests the join, never the model, file bytes or renderer.
        data = self.data
        pairs = {r["condition_id"]: r for r in self.pairs}
        identity = dict(data["settings"]["backbone_files_sha256"], input_sha256=data["input_sha256"],
                        adapter_sha256="stub")
        checked = [dict(condition_id=k, result_sha256="stub", actions_sha256="stub",
                        physics_sha256="stub", noise_sha256="stub", steps=1, p0_raw=int(r["p0_raw"]))
                   for k, r in pairs.items()]
        audit = dict(status="audited", mode="simulate", smoke=False, protocol_sha256="stub", checked=checked)

        def read(path):
            if path.name == "cpu-audit.json":
                return audit
            if path.name == "run-manifest.json":
                return dict(identity=identity, status="real_GPU_preflight_passed")
            if path.name == "weights_unchanged.json":
                return dict(parameter_sha256="stub")
            if path.name == "completion.json":
                return dict(status="passed", independent_CPU_audits_passed=True, parameter_sha256="stub",
                            input_sha256=data["input_sha256"], cases=len(bank.jobs(data, path.parent.name)))
            if path.name == "noise_audit.json":
                return [dict(control_step=0, seed=2010, sha256="stub")]
            r = pairs[path.parent.name]
            if path.name == "result.json":
                return dict(original_task_success=int(r["p0_raw"]), initial_observation_sha256=r["initial_sha256"],
                            steps=1)
            self.assertEqual(path.name, "route.json")
            original = data["instructions"][r["instruction_id"]]["original"]
            text = original if path.parent.parent.name == "RAW" else r["e9_trim_text"]
            return dict(status="execute", original=original, mode="trim_ascii_outer",
                        action_input=text, decision="EXECUTE", raw_rewrite=text + "\n")

        def marker(root, stage, arm, c):
            r = pairs[c["condition_id"]]
            success = int(r["e9_raw" if stage == "F" else "e9_trim"])
            result = dict(status="completed", original_task_success=success, steps=1,
                          initial_observation_sha256=r["initial_sha256"], weights_unchanged=True,
                          full_parameter_sha256="stub")
            return dict(arm=arm, identity=identity, condition=c, outcome=result), root / arm / c["condition_id"]

        with (TemporaryDirectory() as tmp, patch.object(compare, "read", side_effect=read),
              patch.object(compare, "actual_marker", side_effect=marker),
              patch.object(compare, "digest", return_value="stub"),
              patch.object(compare, "trajectory", return_value=[dict(condition="c0027")])):
            out = Path(tmp) / "out"
            compare.compare(Path("p0"), Path("e9"), out, False)
            report = bank.read(out / "fresh-summary.json")
            self.assertEqual(len(rows(out / "fresh-paired.csv")), 390)
            self.assertEqual(report["groups"]["all"]["effects"]["overall"]["net"], 265)
            self.assertEqual(report["groups"]["official"]["effects"]["overall"]["losses"], 1)
            self.assertEqual(report["groups"]["zh"]["e9_trim"], 174)
            self.assertEqual(report["shared_noise_blocks"], 780)


if __name__ == "__main__":
    unittest.main()
