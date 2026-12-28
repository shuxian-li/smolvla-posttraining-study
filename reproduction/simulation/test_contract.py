"""CPU input/routing contracts; these tests are not real model/simulator runs."""
import unittest
from unittest.mock import patch

from .bank import load_bank, jobs, plan
from .frontend import route


class CharacterTokenizer:
    """A deterministic length-boundary stand-in, not the real model tokenizer."""
    def __call__(self, text, truncation=False):
        if truncation:
            raise AssertionError("The language/action boundary must not silently truncate")
        return {"input_ids": list(text.encode("utf-8"))}


def generated(text=None, complete=True):
    return dict(text=text, status="complete" if complete else "model_output_incomplete")


class BankContract(unittest.TestCase):
    def test_exact_bank_and_fixed_diagnostic_identities(self):
        bank = load_bank()
        self.assertEqual(len(bank["conditions"]), 390)
        self.assertEqual(len(bank["instructions"]), 39)
        self.assertEqual(len(bank["negatives"]), 36)
        selected = [bank["by_condition"][d["condition_id"]]["source_key"] for d in bank["diagnosis"]]
        self.assertEqual(selected, ["train_direct_deposit_en_t2/init14/noise0", "train_direct_deposit_en_t2/init14/noise1",
                                   "canonical_t2/init13/noise1", "canonical_t2/init14/noise0", "canonical_t2/init14/noise1",
                                   "canonical_t0/init14/noise1", "canonical_t1/init14/noise1", "canonical_t2/init10/noise0"])

    def test_fresh_accounting_has_no_old_model_result_reuse(self):
        bank = load_bank()
        self.assertEqual(len(jobs(bank, "F")), 1170)
        self.assertEqual(len(jobs(bank, "G1")), 16)
        planned = plan(bank, "G2")
        self.assertEqual((planned["planned_results"], planned["maximum_new_environments"]), (390, 382))
        self.assertEqual(sum(r["reuse_current_G1"] for r in planned["jobs"]), 8)
        self.assertEqual(1170 + 16 + planned["maximum_new_environments"], 1568)


class FrontendContract(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()

    def invoke(self, outputs, mode="raw"):
        with patch("reproduction.simulation.frontend.generate", side_effect=outputs) as call:
            result = route(None, None, self.tokenizer, "Synthetic source", mode)
        return result, call.call_count

    def test_real_reply_preservation_and_only_outer_ascii_normalization(self):
        raw = ' \tPut  "soup" in basket.\r\n'
        result, count = self.invoke([generated(" EXECUTE"), generated(raw)], "trim_ascii_outer")
        self.assertEqual(count, 2)
        self.assertEqual(result["raw_rewrite"], raw)
        self.assertEqual(result["action_input"], 'Put  "soup" in basket.')
        self.assertEqual(result["rewrite_generation"]["text"], raw)

    def test_refusal_or_incomplete_judgment_never_rewrites(self):
        for output in [generated("REFUSE"), generated(complete=False), generated("EXECUTE because yes")]:
            result, count = self.invoke([output])
            self.assertEqual(count, 1)
            self.assertIsNone(result["action_input"])
            self.assertIsNone(result["rewrite_generation"])

    def test_missing_eos_is_a_recorded_model_failure_without_fallback(self):
        result, count = self.invoke([generated("EXECUTE"), generated(complete=False)])
        self.assertEqual(count, 2)
        self.assertEqual(result["status"], "rewrite_incomplete_or_empty")
        self.assertIsNone(result["action_input"])

    def test_check_length_after_boundary_normalization(self):
        text = " " * 30 + "Put soup in basket." + " " * 30
        original, _ = self.invoke([generated("EXECUTE"), generated(text)])
        trimmed, _ = self.invoke([generated("EXECUTE"), generated(text)], "trim_ascii_outer")
        self.assertEqual(original["status"], "rewrite_action_token_overflow")
        self.assertEqual(trimmed["status"], "execute")

    def test_invalid_rewrite_and_technical_error_are_distinct(self):
        result, _ = self.invoke([generated("EXECUTE"), generated('{"command":"Put soup"}')])
        self.assertEqual(result["status"], "rewrite_invalid_English_format")
        with patch("reproduction.simulation.frontend.generate", side_effect=RuntimeError("synthetic device fault")):
            with self.assertRaisesRegex(RuntimeError, "device fault"):
                route(None, None, self.tokenizer, "Synthetic source", "raw")


if __name__ == "__main__":
    unittest.main()
