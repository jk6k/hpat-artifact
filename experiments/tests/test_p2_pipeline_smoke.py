from __future__ import annotations

import csv
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def run_script(args: list[str], expected: int = 0) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.setdefault("HPAT_WRITE_PROJECT_TABLES", "0")
    proc = subprocess.run([sys.executable, *args], cwd=REPO_ROOT, text=True, capture_output=True, env=env)
    if proc.returncode != expected:
        raise AssertionError(
            f"command returned {proc.returncode}, expected {expected}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def minimal_p2_config(path: pathlib.Path) -> pathlib.Path:
    config = json.loads((REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json").read_text(encoding="utf-8"))
    config["p2"]["additional_model_families"] = [
        {
            "family": "EfficientFormer",
            "name": "EfficientFormer-L1",
            "timm_model": "efficientformer_l1",
            "parameter_count_m": 12.3,
            "d": 448,
            "input_resolution": 224,
            "token_count_sweep": [196],
        }
    ]
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return path


class P2PipelineSmokeTests(unittest.TestCase):
    def test_layout_area_proxy_outputs_p2_boundary_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "layout"
            run_script(["experiments/scripts/run_layout_area_feasibility_proxy.py", "--output-dir", str(out)])
            manifest = json.loads((out / "layout_area_feasibility_proxy_manifest.json").read_text(encoding="utf-8"))
            rows = read_csv(out / "tables" / "layout_area_feasibility_proxy.csv")
            self.assertEqual(manifest["status"], "proxy")
            self.assertGreater(len(rows), 0)
            required = {
                "mrr_count_proxy",
                "mrr_area_proxy_mm2",
                "converter_area_proxy_mm2",
                "interconnect_area_proxy_mm2",
                "total_area_proxy_mm2",
                "area_budget_status",
                "proxy_status",
                "evidence_label",
                "claim_boundary",
            }
            self.assertTrue(required.issubset(rows[0].keys()))
            self.assertIn("P2 proxy", rows[0]["evidence_label"])
            self.assertIn("Does not support fabricated-silicon", rows[0]["claim_boundary"])

    def test_thermal_tuning_stress_outputs_proxy_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "thermal"
            run_script(["experiments/scripts/run_thermal_tuning_stress.py", "--output-dir", str(out)])
            manifest = json.loads((out / "thermal_tuning_stress_manifest.json").read_text(encoding="utf-8"))
            rows = read_csv(out / "tables" / "thermal_tuning_stress.csv")
            self.assertEqual(manifest["status"], "proxy")
            self.assertGreater(len(rows), 0)
            required = {
                "thermal_drift_c",
                "thermal_calibration_multiplier",
                "retune_interval_inferences",
                "latency_overhead_ns_proxy",
                "energy_overhead_mj_proxy",
                "stress_status",
                "proxy_status",
                "claim_boundary",
            }
            self.assertTrue(required.issubset(rows[0].keys()))
            self.assertEqual(rows[0]["proxy_status"], "thermal_tuning_proxy_not_packaged_device_validation")

    def test_public_edge_context_refresh_is_context_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "public"
            run_script(["experiments/scripts/run_public_edge_context_refresh.py", "--output-dir", str(out)])
            manifest = json.loads((out / "public_edge_context_refresh_manifest.json").read_text(encoding="utf-8"))
            source_rows = read_csv(out / "tables" / "public_edge_context_sources.csv")
            text = (out / "tables" / "public_edge_context.md").read_text(encoding="utf-8")
            self.assertEqual(manifest["status"], "context")
            self.assertGreaterEqual(len(source_rows), 6)
            self.assertIn("mlperf_mobile", {row["source_id"] for row in source_rows})
            self.assertIn("must not be used to compute HPAT speedup", text)

    def test_additional_model_family_check_traces_or_blocks_visibly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            config = minimal_p2_config(tmp_path / "config.json")
            out = tmp_path / "family"
            run_script(
                [
                    "experiments/scripts/run_additional_model_family_check.py",
                    "--output-dir",
                    str(out),
                    "--config",
                    str(config),
                ]
            )
            manifest = json.loads((out / "additional_model_family_check_manifest.json").read_text(encoding="utf-8"))
            rows = read_csv(out / "tables" / "additional_model_family_operator_summary.csv")
            self.assertEqual(len(rows), 1)
            self.assertIn(manifest["status"], {"ok", "partial", "blocked"})
            if manifest["status"] == "ok":
                self.assertGreater(int(rows[0]["row_count"]), 0)
                self.assertEqual(rows[0]["trace_source"], "torch_hooks")
                self.assertIn("P2 proxy", rows[0]["evidence_label"])
            else:
                self.assertTrue(manifest.get("blocked_reason") or rows[0]["blocked_reason"])

    def test_p2_readiness_summary_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            config = minimal_p2_config(tmp_path / "config.json")
            out = tmp_path / "run"
            run_script(["experiments/scripts/run_layout_area_feasibility_proxy.py", "--output-dir", str(out), "--config", str(config)])
            run_script(["experiments/scripts/run_thermal_tuning_stress.py", "--output-dir", str(out), "--config", str(config)])
            run_script(["experiments/scripts/run_public_edge_context_refresh.py", "--output-dir", str(out), "--config", str(config)])
            run_script(["experiments/scripts/run_additional_model_family_check.py", "--output-dir", str(out), "--config", str(config)])
            run_script(["experiments/scripts/run_p2_readiness_summary.py", "--output-dir", str(out)])
            summary = json.loads((out / "tables" / "p2_readiness_summary.json").read_text(encoding="utf-8"))
            statuses = {row["experiment"]: row for row in summary["experiments"]}
            self.assertEqual(summary["schema_version"], "p2-readiness-v1")
            self.assertIn("P2-layout-area", statuses)
            self.assertIn("P2-thermal-tuning", statuses)
            self.assertIn("P2-public-edge-context", statuses)
            self.assertIn("P2-additional-model-family", statuses)
            self.assertIn("physical-design closure", summary["claim_boundary"])

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "PIL is required for experiment figure sidecar smoke")
    def test_p2_figure_sidecars_include_readiness_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            config = minimal_p2_config(tmp_path / "config.json")
            out = tmp_path / "figures"
            run_script(["experiments/scripts/run_layout_area_feasibility_proxy.py", "--output-dir", str(out), "--config", str(config)])
            run_script(["experiments/scripts/run_thermal_tuning_stress.py", "--output-dir", str(out), "--config", str(config)])
            run_script(["experiments/scripts/run_public_edge_context_refresh.py", "--output-dir", str(out), "--config", str(config)])
            run_script(["experiments/scripts/run_additional_model_family_check.py", "--output-dir", str(out), "--config", str(config)])
            run_script(["experiments/scripts/run_p2_readiness_summary.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/render_experiment_figures.py", "--output-dir", str(out)])
            sidecar = json.loads(
                (out / "figures" / "fig_layout_area_feasibility_proxy.png.meta.json").read_text(
                    encoding="utf-8"
                )
            )
            source_paths = {source["path"] for source in sidecar["sources"]}
            self.assertIn("tables/p2_readiness_summary.json", source_paths)
            self.assertIn("not physical-design closure", sidecar["caption"])


if __name__ == "__main__":
    unittest.main()
