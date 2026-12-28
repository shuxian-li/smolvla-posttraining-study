"""Exercise the copied preference objective with synthetic CPU tensors."""

import importlib.util
import math
from pathlib import Path
import sys
import unittest


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    import torch
    from preference_loss import completion_logps, dpo_loss


@unittest.skipUnless(HAS_TORCH, "Optional PyTorch installation is required")
class PreferenceLossTests(unittest.TestCase):
    def test_completion_excludes_prompt_and_padding_and_includes_eos(self):
        # Logits at time 1 predict the answer at time 2. Time 2 predicts EOS.
        logits = torch.tensor([[[8.0, 0.0, 0.0], [0.0, 2.0, 0.0],
                                [0.0, 0.0, 3.0], [0.0, 0.0, 0.0],
                                [0.0, 0.0, 0.0]]])
        labels = torch.tensor([[-100, -100, 1, 2, -100]])
        score, count = completion_logps(logits, labels)
        expected = 2 - math.log(math.exp(2) + 2) + 3 - math.log(math.exp(3) + 2)
        self.assertEqual(count.item(), 2)
        self.assertAlmostEqual(score.item(), expected, places=6)

    def test_relative_margin_drives_the_update(self):
        reference = torch.tensor([[-6.0, -7.0]])
        tied_policy = reference.clone()
        stronger_policy = torch.tensor([[-5.0, -8.0]], requires_grad=True)
        self.assertAlmostEqual(dpo_loss(tied_policy, reference).item(), math.log(2), places=6)
        loss = dpo_loss(stronger_policy, reference)
        self.assertLess(loss.item(), math.log(2))
        loss.backward()
        self.assertLess(stronger_policy.grad[0, 0].item(), 0)
        self.assertGreater(stronger_policy.grad[0, 1].item(), 0)

    def test_reference_scores_must_be_frozen(self):
        policy = torch.tensor([[-4.0, -7.0]], requires_grad=True)
        with self.assertRaises(ValueError):
            dpo_loss(policy, policy.clone())


if __name__ == "__main__":
    unittest.main()
