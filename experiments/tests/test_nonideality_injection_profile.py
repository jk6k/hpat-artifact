from __future__ import annotations

import importlib.util
import pathlib
import random
import sys
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "experiments" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

SPEC = importlib.util.spec_from_file_location(
    "run_nonideality_accuracy_sweep",
    SCRIPTS / "run_nonideality_accuracy_sweep.py",
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class NonidealityInjectionProfileTests(unittest.TestCase):
    def test_severity_points_share_one_trial_seed(self) -> None:
        first = MODULE._trial_torch_seed(17, "MobileViT-XXS", "mrr_variation")
        second = MODULE._trial_torch_seed(17, "MobileViT-XXS", "mrr_variation")
        other_effect = MODULE._trial_torch_seed(17, "MobileViT-XXS", "thermal_drift")
        self.assertEqual(first, second)
        self.assertNotEqual(first, other_effect)

    def test_effect_filter_keeps_requested_panels_only(self) -> None:
        plan = MODULE._selected_sweep_plan({}, {"mrr_variation", "thermal_drift"})
        self.assertEqual({entry[0] for entry in plan}, {"mrr_variation", "thermal_drift"})

    def test_nested_sites_are_collapsed_to_outermost_module(self) -> None:
        names = {
            "block.attn",
            "block.attn.qkv",
            "block.attn.proj",
            "block.mlp.fc1",
            "block.mlp.fc2",
        }
        self.assertEqual(
            MODULE._collapse_nested_module_names(names),
            {"block.attn", "block.mlp.fc1", "block.mlp.fc2"},
        )

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch required")
    def test_wdm_crosstalk_uses_conv_channel_axis(self) -> None:
        import torch

        output = torch.tensor([[[[1.0]], [[2.0]], [[4.0]]]])
        perturb = MODULE._make_perturb_fn(
            "wdm_adjacent_crosstalk", 0.1, torch, random.Random(1), {"_injection_site_count": 1}
        )
        actual = perturb(output, "conv")
        expected = 0.8 * output + 0.1 * torch.roll(output, 1, 1) + 0.1 * torch.roll(output, -1, 1)
        self.assertTrue(torch.allclose(actual, expected))

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch required")
    def test_mrr_variation_is_static_per_site(self) -> None:
        import torch

        torch.manual_seed(7)
        output = torch.ones(2, 8)
        perturb = MODULE._make_perturb_fn("mrr_variation", 3.0, torch, random.Random(1), {})
        first = perturb(output, "linear")
        second = perturb(output, "linear")
        self.assertTrue(torch.equal(first, second))

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch required")
    def test_compensated_thermal_proxy_avoids_global_collapse(self) -> None:
        import torch

        torch.manual_seed(11)
        output = torch.ones(2, 64)
        cfg = {
            "thermal_compensation_efficiency": 0.98,
            "thermal_residual_gain_sigma_per_c": 0.02,
            "thermal_common_loss_per_residual_c": 0.002,
        }
        perturb = MODULE._make_perturb_fn("thermal_drift", 10.0, torch, random.Random(1), cfg)
        actual = perturb(output, "linear")
        self.assertLess(float(torch.mean(torch.abs(actual - output))), 0.02)


if __name__ == "__main__":
    unittest.main()
