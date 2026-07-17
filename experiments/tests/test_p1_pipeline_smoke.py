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
FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"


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


class P1PipelineSmokeTests(unittest.TestCase):
    def test_qkv_traffic_calibration_outputs_p1_proxy_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "qkv"
            run_script(
                [
                    "experiments/scripts/run_qkv_traffic_calibration.py",
                    "--output-dir",
                    str(out),
                    "--trace-mode",
                    "config",
                ]
            )
            manifest = json.loads((out / "qkv_traffic_calibration_manifest.json").read_text(encoding="utf-8"))
            rows = read_csv(out / "qkv_traffic_calibrated.csv")
            self.assertEqual(manifest["status"], "proxy")
            self.assertGreater(len(rows), 0)
            required = {
                "variant",
                "n_tokens",
                "embedding_dim",
                "bit_width",
                "weight_mode",
                "activation_input_bytes",
                "qkv_projection_output_bytes",
                "attention_score_bytes",
                "value_product_bytes",
                "electronic_remainder_bytes",
                "programming_bytes",
                "bus_bytes",
                "total_bytes",
                "traceability_source",
                "evidence_label",
                "claim_boundary",
            }
            self.assertTrue(required.issubset(rows[0].keys()))
            self.assertIn("modelled P1 proxy", rows[0]["evidence_label"])
            self.assertIn("Does not support measured HPAT speedup", rows[0]["claim_boundary"])

    def test_qkv_traffic_calibration_can_use_trace_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "qkv_trace"
            run_script(
                [
                    "experiments/scripts/run_qkv_traffic_calibration.py",
                    "--output-dir",
                    str(out),
                    "--operator-activity-csv",
                    str(FIXTURES / "trace_operator_activity.csv"),
                    "--trace-mode",
                    "trace",
                ]
            )
            manifest = json.loads((out / "qkv_traffic_calibration_manifest.json").read_text(encoding="utf-8"))
            rows = read_csv(out / "qkv_traffic_calibrated.csv")
            trace_rows = [row for row in rows if row["variant"] == "MobileViT-XXS" and row["trace_source"] == "torch_hooks"]
            self.assertEqual(manifest["status"], "trace-backed")
            self.assertGreater(len(trace_rows), 0)
            self.assertEqual(trace_rows[0]["activity_source_status"], "trace-backed local")
            self.assertGreater(int(trace_rows[0]["trace_row_count"]), 0)
            self.assertTrue(trace_rows[0]["source_rows_sha256"])
            self.assertIn("blocks.0.attn.qkv", trace_rows[0]["source_layer_names"])

    def test_energy_unit_cost_calibration_outputs_explicit_ranges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "unit_costs"
            run_script(["experiments/scripts/run_energy_unit_cost_calibration.py", "--output-dir", str(out)])
            manifest = json.loads((out / "energy_unit_cost_calibration_manifest.json").read_text(encoding="utf-8"))
            rows = read_csv(out / "tables" / "energy_unit_costs.csv")
            self.assertEqual(manifest["status"], "proxy")
            self.assertGreater(len(rows), 0)
            required = {
                "cost_key",
                "value",
                "low",
                "high",
                "unit",
                "source",
                "technology_assumption",
                "precision",
                "scope_note",
                "evidence_status",
                "low_multiplier",
                "high_multiplier",
                "claim_boundary",
            }
            self.assertTrue(required.issubset(rows[0].keys()))
            self.assertEqual(rows[0]["evidence_status"], "modelled_proxy")
            self.assertIn("source_id", rows[0])
            self.assertIn("numeric_basis", rows[0])
            self.assertIn("Does not support measured HPAT speedup", rows[0]["claim_boundary"])
            ledger = read_csv(out / "tables" / "energy_unit_cost_source_ledger.csv")
            roles = {row["source_role"] for row in ledger}
            self.assertIn("literature_context", roles)
            self.assertIn("internal_model_assumption", roles)

    def test_architecture_ablation_covers_required_design_axes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "ablation"
            run_script(["experiments/scripts/run_architecture_ablation_sweep.py", "--output-dir", str(out)])
            manifest = json.loads((out / "architecture_ablation_manifest.json").read_text(encoding="utf-8"))
            rows = read_csv(out / "tables" / "hpat_architecture_ablation.csv")
            ablations = {row["ablation"] for row in rows}
            self.assertEqual(manifest["status"], "proxy")
            for required in [
                "baseline",
                "no_broadcast",
                "reprogrammed_weights",
                "wdm_channels_8",
                "pdpu_banks_1",
                "precision_4bit",
                "optimistic_optical_only",
                "calibration_interval_100",
            ]:
                self.assertIn(required, ablations)
            baseline = [row for row in rows if row["variant"] == "MobileViT-XXS" and row["ablation"] == "baseline"][0]
            self.assertEqual(baseline["weight_mode"], "resident")
            self.assertEqual(baseline["broadcast_enabled"], "true")
            self.assertEqual(baseline["wavelengths"], "16")
            self.assertIn("modelled P1 proxy", baseline["evidence_label"])

    def test_scalability_physical_proxy_exposes_resource_proxy_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "scale"
            run_script(["experiments/scripts/run_scalability_physical_proxy.py", "--output-dir", str(out)])
            manifest = json.loads((out / "scalability_physical_proxy_manifest.json").read_text(encoding="utf-8"))
            rows = read_csv(out / "tables" / "scalability_physical_proxy.csv")
            self.assertEqual(manifest["status"], "proxy")
            self.assertGreater(len(rows), 0)
            required = {
                "mrr_count_proxy",
                "wavelength_budget",
                "wavelength_budget_status",
                "adc_count_proxy",
                "dac_count_proxy",
                "memory_bandwidth_demand_gbps",
                "memory_bandwidth_budget_gbps",
                "thermal_tuning_proxy",
                "mrr_area_proxy_mm2",
                "converter_area_proxy_mm2",
                "path_loss_db_proxy",
                "laser_power_proxy_mw",
                "thermal_density_proxy",
                "resource_limit_status",
                "latency_estimate_ns",
                "energy_estimate_mj",
                "proxy_status",
                "evidence_label",
                "claim_boundary",
            }
            self.assertTrue(required.issubset(rows[0].keys()))
            self.assertEqual(rows[0]["proxy_status"], "physical_proxy_not_layout_closure")
            self.assertIn("not physical layout closure", rows[0]["evidence_label"])

    def test_p1_readiness_summary_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "readiness"
            run_script(
                [
                    "experiments/scripts/run_qkv_traffic_calibration.py",
                    "--output-dir",
                    str(out),
                    "--operator-activity-csv",
                    str(FIXTURES / "trace_operator_activity.csv"),
                    "--trace-mode",
                    "trace",
                ]
            )
            run_script(["experiments/scripts/run_energy_unit_cost_calibration.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/run_architecture_ablation_sweep.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/run_scalability_physical_proxy.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/run_p1_readiness_summary.py", "--output-dir", str(out)])
            summary = json.loads((out / "tables" / "p1_readiness_summary.json").read_text(encoding="utf-8"))
            statuses = {row["experiment"]: row for row in summary["experiments"]}
            self.assertEqual(summary["schema_version"], "p1-readiness-v1")
            self.assertTrue(summary["overall_ready_with_limitations"])
            self.assertEqual(statuses["P1-E5"]["evidence_tier"], "trace-backed local")
            self.assertEqual(statuses["P1-E6"]["evidence_tier"], "literature-context/modelled")
            self.assertEqual(statuses["P1-E8"]["layout_readiness"], "proxy only; no layout closure")

    def test_proxy_activity_trace_does_not_clobber_project_trace_table(self) -> None:
        project_csv = REPO_ROOT / "tables" / "mobilevit_operator_activity.csv"
        original = project_csv.read_text(encoding="utf-8") if project_csv.exists() else None
        try:
            project_csv.write_text((FIXTURES / "trace_operator_activity.csv").read_text(encoding="utf-8"), encoding="utf-8")
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = pathlib.Path(tmp)
                config = tmp_path / "bad_config.json"
                config.write_text(
                    json.dumps(
                        {
                            "mobilevit_variants": [
                                {
                                    "name": "MobileViT-XXS",
                                    "timm_model": "definitely_not_a_real_timm_model",
                                    "d": 128,
                                    "input_resolution": 192,
                                    "token_count_sweep": [196],
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                run_script(
                    [
                        "experiments/scripts/run_mobilevit_activity_trace.py",
                        "--output-dir",
                        str(tmp_path / "trace"),
                        "--config",
                        str(config),
                    ]
                )
                after = project_csv.read_text(encoding="utf-8")
                self.assertIn("torch_hooks", after)
                self.assertIn("blocks.0.attn.qkv", after)
        finally:
            if original is None:
                project_csv.unlink(missing_ok=True)
            else:
                project_csv.write_text(original, encoding="utf-8")

    def test_qkv_auto_prefers_project_trace_over_run_local_proxy(self) -> None:
        project_csv = REPO_ROOT / "tables" / "mobilevit_operator_activity.csv"
        original = project_csv.read_text(encoding="utf-8") if project_csv.exists() else None
        try:
            fixture_text = (FIXTURES / "trace_operator_activity.csv").read_text(encoding="utf-8")
            project_csv.write_text(fixture_text, encoding="utf-8")
            with tempfile.TemporaryDirectory() as tmp:
                out = pathlib.Path(tmp) / "qkv_auto"
                run_tables = out / "tables"
                run_tables.mkdir(parents=True)
                (run_tables / "mobilevit_operator_activity.csv").write_text(
                    fixture_text.replace(",torch_hooks,", ",config_proxy,"),
                    encoding="utf-8",
                )
                run_script(["experiments/scripts/run_qkv_traffic_calibration.py", "--output-dir", str(out)])
                manifest = json.loads((out / "qkv_traffic_calibration_manifest.json").read_text(encoding="utf-8"))
                rows = read_csv(out / "qkv_traffic_calibrated.csv")
                self.assertEqual(manifest["status"], "trace-backed")
                self.assertEqual(manifest["operator_activity_csv"], "tables/mobilevit_operator_activity.csv")
                self.assertIn("torch_hooks", {row["trace_source"] for row in rows})
        finally:
            if original is None:
                project_csv.unlink(missing_ok=True)
            else:
                project_csv.write_text(original, encoding="utf-8")

    @unittest.skipUnless(importlib.util.find_spec("PIL") is not None, "PIL is required for experiment figure sidecar smoke")
    def test_p1_figure_sidecars_include_readiness_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "figures"
            run_script(["experiments/scripts/run_qkv_traffic_calibration.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/run_energy_unit_cost_calibration.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/run_architecture_ablation_sweep.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/run_scalability_physical_proxy.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/run_p1_readiness_summary.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/render_experiment_figures.py", "--output-dir", str(out)])
            sidecar = json.loads(
                (out / "figures" / "fig_architecture_ablation.png.meta.json").read_text(encoding="utf-8")
            )
            source_paths = [source["path"] for source in sidecar["sources"]]
            self.assertIn("tables/p1_readiness_summary.json", source_paths)
            self.assertIn("not measured hardware evidence", sidecar["caption"])


if __name__ == "__main__":
    unittest.main()
