from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import hashlib
import csv


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"
EXPERIMENT_SRC = REPO_ROOT / "experiments" / "src"
if str(EXPERIMENT_SRC) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_SRC))


def run_script(args: list[str], expected: int = 0) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.setdefault("HPAT_WRITE_PROJECT_TABLES", "0")
    proc = subprocess.run([sys.executable, *args], cwd=REPO_ROOT, text=True, capture_output=True, env=env)
    if proc.returncode != expected:
        raise AssertionError(
            f"command returned {proc.returncode}, expected {expected}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


class P0PipelineSmokeTests(unittest.TestCase):
    def tearDown(self) -> None:
        calibrated = REPO_ROOT / "tables" / "hpat_energy_by_component_calibrated.csv"
        if calibrated.exists():
            calibrated.unlink()

    def test_hpat_activity_export_requires_complete_unit_cost_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proxy_out = pathlib.Path(tmp) / "proxy"
            run_script(["experiments/scripts/run_hpat_activity_export.py", "--output-dir", str(proxy_out)])
            proxy_manifest = json.loads((proxy_out / "hpat_energy_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(proxy_manifest["schema_version"], "hpat-manifest-v2")
            self.assertEqual(proxy_manifest["gate_version"], "p0-gate-v2")
            self.assertEqual(proxy_manifest["status"], "proxy")
            self.assertFalse(any("hpat_energy_by_component_calibrated.csv" in path for path in proxy_manifest["outputs"]))

            valid_out = pathlib.Path(tmp) / "valid"
            run_script(
                [
                    "experiments/scripts/run_hpat_activity_export.py",
                    "--output-dir",
                    str(valid_out),
                    "--activity-csv",
                    str(FIXTURES / "valid_hpat_activity.csv"),
                    "--unit-costs-json",
                    str(FIXTURES / "unit_costs_complete.json"),
                ]
            )
            valid_manifest = json.loads((valid_out / "hpat_energy_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(valid_manifest["status"], "ok")
            self.assertEqual(valid_manifest["activity_source"], "simulator_export")
            self.assertFalse(valid_manifest["normalize_to_energy_envelope"])
            self.assertTrue(any("hpat_energy_by_component_calibrated.csv" in path for path in valid_manifest["outputs"]))

            missing_source_out = pathlib.Path(tmp) / "missing_source"
            run_script(
                [
                    "experiments/scripts/run_hpat_activity_export.py",
                    "--output-dir",
                    str(missing_source_out),
                    "--activity-csv",
                    str(FIXTURES / "valid_hpat_activity.csv"),
                    "--unit-costs-json",
                    str(FIXTURES / "unit_costs_missing_source.json"),
                ],
                expected=1,
            )
            missing_manifest = json.loads((missing_source_out / "hpat_energy_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(missing_manifest["status"], "blocked")
            self.assertIn("missing unit-cost metadata", missing_manifest["blocked_reason"])

            invalid_out = pathlib.Path(tmp) / "invalid"
            run_script(
                [
                    "experiments/scripts/run_hpat_activity_export.py",
                    "--output-dir",
                    str(invalid_out),
                    "--activity-csv",
                    str(FIXTURES / "invalid_hpat_activity.csv"),
                ],
                expected=1,
            )
            invalid_manifest = json.loads((invalid_out / "hpat_energy_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(invalid_manifest["status"], "blocked")
            self.assertIn("missing required columns", invalid_manifest["blocked_reason"])

    def test_edge_latency_only_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "edge"
            run_script(
                [
                    "experiments/scripts/run_edge_baseline_import.py",
                    "--output-dir",
                    str(out),
                    "--latency-csv",
                    str(FIXTURES / "edge_latency_samples_full.csv"),
                    "--device-config",
                    str(FIXTURES / "edge_device.yaml"),
                ]
            )
            manifest = json.loads((out / "edge_baseline_import_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["power_collection_status"], "latency-only")
            self.assertEqual(manifest["latency_sample_count"], 4)
            self.assertTrue(manifest["coverage"]["claim_eligible"])

    def test_edge_missing_variant_is_partial_and_invalid_power_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            partial_out = pathlib.Path(tmp) / "edge_partial"
            run_script(
                [
                    "experiments/scripts/run_edge_baseline_import.py",
                    "--output-dir",
                    str(partial_out),
                    "--latency-csv",
                    str(FIXTURES / "edge_latency_samples.csv"),
                    "--device-config",
                    str(FIXTURES / "edge_device.yaml"),
                ]
            )
            partial_manifest = json.loads((partial_out / "edge_baseline_import_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(partial_manifest["status"], "partial")
            self.assertIn("MobileViT-S", partial_manifest["coverage"]["missing_variants"])

            blocked_out = pathlib.Path(tmp) / "edge_power_blocked"
            run_script(
                [
                    "experiments/scripts/run_edge_baseline_import.py",
                    "--output-dir",
                    str(blocked_out),
                    "--latency-csv",
                    str(FIXTURES / "edge_latency_samples_full.csv"),
                    "--power-csv",
                    str(FIXTURES / "edge_power_invalid.csv"),
                    "--device-config",
                    str(FIXTURES / "edge_device.yaml"),
                ],
                expected=1,
            )
            blocked_manifest = json.loads((blocked_out / "edge_baseline_import_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(blocked_manifest["status"], "blocked")
            self.assertIn("missing required values", blocked_manifest["blocked_reason"])

    def test_edge_import_without_input_is_blocked_but_nonfatal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "edge_blocked"
            run_script(["experiments/scripts/run_edge_baseline_import.py", "--output-dir", str(out)])
            manifest = json.loads((out / "edge_baseline_import_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "blocked")
            self.assertIn("No external edge latency CSV", manifest["blocked_reason"])

    def test_nonideality_proxy_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "nonideality_proxy"
            run_script(["experiments/scripts/run_nonideality_accuracy_sweep.py", "--output-dir", str(out)])
            manifest = json.loads((out / "nonideality_accuracy_sweep_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "proxy")
            self.assertGreater(manifest["row_count"], 0)

    def test_evidence_summary_writes_machine_readable_p0_readiness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "run"
            run_script(["experiments/scripts/run_hpat_activity_export.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/run_edge_baseline_import.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/run_nonideality_accuracy_sweep.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/run_baseline_provenance_check.py", "--output-dir", str(out)])
            run_script(["experiments/scripts/run_evidence_strength_summary.py", "--output-dir", str(out)])
            readiness = json.loads((out / "tables" / "p0_readiness_summary.json").read_text(encoding="utf-8"))
            statuses = {row["experiment"]: row["status"] for row in readiness["experiments"]}
            self.assertEqual(readiness["schema_version"], "p0-readiness-v1")
            self.assertEqual(readiness["gate_version"], "p0-gate-v2")
            self.assertFalse(readiness["overall_g1_ready"])
            self.assertEqual(statuses["P0-E1"], "proxy")
            self.assertEqual(statuses["P0-E2"], "blocked")
            self.assertEqual(statuses["P0-E3"], "proxy")
            self.assertEqual(statuses["P0-E4"], "blocked")
            manifest = json.loads((out / "evidence_strength_summary_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["p0_readiness_json"].endswith("tables/p0_readiness_summary.json"))
            self.assertFalse(manifest["overall_g1_ready"])

    def test_p0_evidence_input_validator_blocks_incomplete_package_and_accepts_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            incomplete = tmp_path / "incomplete.json"
            incomplete.write_text(json.dumps({"package_kind": "edge-baseline"}), encoding="utf-8")
            blocked_out = tmp_path / "blocked"
            run_script(
                [
                    "experiments/scripts/validate_p0_evidence_inputs.py",
                    "--kind",
                    "edge-baseline",
                    "--input-manifest",
                    str(incomplete),
                    "--output-dir",
                    str(blocked_out),
                ]
            )
            blocked = json.loads((blocked_out / "p0_evidence_input_validation_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(blocked["status"], "blocked")
            self.assertFalse(blocked["claim_eligible"])
            self.assertIn("missing required field", blocked["blocked_reason"])

            data_file = tmp_path / "edge_latency_samples.csv"
            data_file.write_text("model_variant,latency_ms\nMobileViT-XXS,1.0\n", encoding="utf-8")
            digest = hashlib.sha256(data_file.read_bytes()).hexdigest()
            complete = tmp_path / "complete.json"
            complete.write_text(
                json.dumps(
                    {
                        "package_kind": "edge-baseline",
                        "schema_version": "p0-evidence-package-v1",
                        "files": ["edge_latency_samples.csv"],
                        "source_description": "unit-test edge package",
                        "collection_command_or_method": "unit-test",
                        "hashes": {"edge_latency_samples.csv": digest},
                        "claim_scope": "MobileViT edge baseline context only",
                        "known_limitations": ["not HPAT deployment"],
                    }
                ),
                encoding="utf-8",
            )
            ok_out = tmp_path / "ok"
            run_script(
                [
                    "experiments/scripts/validate_p0_evidence_inputs.py",
                    "--kind",
                    "edge-baseline",
                    "--input-manifest",
                    str(complete),
                    "--output-dir",
                    str(ok_out),
                ]
            )
            ok = json.loads((ok_out / "p0_evidence_input_validation_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(ok["status"], "ok")
            self.assertTrue(ok["claim_eligible"])

    def test_hpat_mapping_boundary_parser_records_coverage_and_exclusions(self) -> None:
        from hpat_eval.injection_boundary import boundary_from_operator_rows

        rows = [
            {
                "model": "MobileViT-XXS",
                "pdpu_candidate": "yes",
                "op_group": "qkv_projection",
                "layer_name": "blocks.0.attn.qkv",
                "execution_domain": "optical candidate",
            },
            {
                "model": "MobileViT-XXS",
                "pdpu_candidate": "partial",
                "op_group": "ffn_linear",
                "layer_name": "blocks.0.mlp.fc1",
                "execution_domain": "optical candidate",
            },
            {
                "model": "MobileViT-XXS",
                "pdpu_candidate": "no",
                "op_group": "normalization_softmax_activation",
                "layer_name": "blocks.0.norm",
                "execution_domain": "electronic remainder",
            },
        ]
        boundary = boundary_from_operator_rows(
            rows,
            model_variant="MobileViT-XXS",
            available_module_names={"blocks.0.attn.qkv", "blocks.0.norm"},
        )
        self.assertEqual(boundary["mode"], "hpat-mapping")
        self.assertEqual(boundary["matched_layers"], ["blocks.0.attn.qkv"])
        self.assertEqual(boundary["missing_layers"], ["blocks.0.mlp.fc1"])
        self.assertAlmostEqual(boundary["coverage"], 0.5)
        self.assertIn("normalization_softmax_activation", boundary["excluded_electronic_groups"])

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) is not None for name in ["torch", "timm", "PIL", "numpy"]),
        "dataset-mode smoke requires torch, timm, Pillow, and numpy in the active Python",
    )
    def test_nonideality_dataset_mode_smoke(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            dataset_root = tmp_path / "dataset"
            dataset_root.mkdir()
            Image.new("RGB", (32, 32), (80, 120, 160)).save(dataset_root / "sample.png")
            subset = tmp_path / "subset.txt"
            subset.write_text("sample.png 0\n", encoding="utf-8")
            config = json.loads((REPO_ROOT / "experiments/config/hpat_experiment_config.json").read_text(encoding="utf-8"))
            config["mobilevit_variants"] = [config["mobilevit_variants"][0]]
            config["nonideality"] = {
                "noise_lsb": [0.0],
                "crosstalk_alpha": [0.0],
                "quant_bits": [8],
                "insertion_loss_db": [0.0],
                "detuning_pm": [0.0],
                "mrr_variation_percent": [0.0],
                "thermal_drift_c": [0.0],
            }
            config_path = tmp_path / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            out = tmp_path / "dataset_run"
            run_script(
                [
                    "experiments/scripts/run_nonideality_accuracy_sweep.py",
                    "--output-dir",
                    str(out),
                    "--config",
                    str(config_path),
                    "--dataset-root",
                    str(dataset_root),
                    "--subset-file",
                    str(subset),
                    "--max-samples",
                    "1",
                    "--device",
                    "cpu",
                    "--model-variant",
                    "MobileViT-XXS",
                    "--injection-boundary",
                    "all-linear-smoke",
                ]
            )
            manifest = json.loads((out / "nonideality_accuracy_sweep_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "smoke")
            self.assertEqual(manifest["dataset"]["sample_count"], 1)
            self.assertTrue((out / "raw" / "nonideality_logits_clean.npz").exists())
            self.assertTrue((out / "nonideality_injection_boundary_manifest.json").exists())

            import timm  # type: ignore
            import torch  # type: ignore

            model = timm.create_model(config["mobilevit_variants"][0]["timm_model"], pretrained=False)
            mapped_layer = next(name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear))
            operator_activity = tmp_path / "operator_activity.csv"
            operator_activity.write_text(
                "\n".join(
                    [
                        "model,pdpu_candidate,op_group,layer_name,execution_domain",
                        f"MobileViT-XXS,yes,qkv_projection,{mapped_layer},optical candidate",
                        "MobileViT-XXS,no,normalization_softmax_activation,stem.bn.act,electronic remainder",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            mapped_out = tmp_path / "dataset_mapped_run"
            run_script(
                [
                    "experiments/scripts/run_nonideality_accuracy_sweep.py",
                    "--output-dir",
                    str(mapped_out),
                    "--config",
                    str(config_path),
                    "--dataset-root",
                    str(dataset_root),
                    "--subset-file",
                    str(subset),
                    "--max-samples",
                    "1",
                    "--device",
                    "cpu",
                    "--model-variant",
                    "MobileViT-XXS",
                    "--operator-activity-csv",
                    str(operator_activity),
                    "--min-boundary-coverage",
                    "1.0",
                ]
            )
            mapped_manifest = json.loads(
                (mapped_out / "nonideality_accuracy_sweep_manifest.json").read_text(encoding="utf-8")
            )
            mapped_boundary = json.loads(
                (mapped_out / "nonideality_injection_boundary_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(mapped_manifest["status"], "ok")
            self.assertTrue(mapped_boundary["claim_eligible"])
            self.assertEqual(mapped_boundary["records"][0]["matched_layers"], [mapped_layer])
            self.assertIn("normalization_softmax_activation", mapped_boundary["records"][0]["excluded_electronic_groups"])

    def test_baseline_provenance_repair_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "provenance"
            run_script(["experiments/scripts/run_baseline_provenance_check.py", "--output-dir", str(out)])
            manifest = json.loads((out / "baseline_provenance_manifest.json").read_text(encoding="utf-8"))
            self.assertIn(manifest["status"], {"ok", "blocked"})
            self.assertTrue((out / "tables" / "mobilevit_desktop_baseline_measured.csv").exists())

    def test_fig6_energy_power_rows_remain_desktop_measured_references(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            fig6 = tmp_path / "fig6.csv"
            fig6.write_text(
                "\n".join(
                    [
                        "model_variant,metric,platform_label,value,unit,evidence_tier,source,safe_interpretation,must_not_imply",
                        "MobileViT-XXS,energy,GPU measured desktop reference,1.0,mJ,measured desktop reference,Extracted from current HPAT draft Fig. 6 text in tmp/hpat_text.txt,unsafe,unsafe",
                        "MobileViT-XXS,power,CPU desktop reference,1.0,W,measured desktop reference,Extracted from current HPAT draft Fig. 6 text in tmp/hpat_text.txt,unsafe,unsafe",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            out = tmp_path / "provenance"
            run_script(
                [
                    "experiments/scripts/run_baseline_provenance_check.py",
                    "--output-dir",
                    str(out),
                    "--fig6-csv",
                    str(fig6),
                ]
            )
            with (out / "tables" / "fig6_evidence_repaired.csv").open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            guarded = [
                row
                for row in rows
                if row["metric"] in {"energy", "power"} and ("CPU" in row["platform_label"] or "GPU" in row["platform_label"])
            ]
            self.assertEqual(len(guarded), 2)
            self.assertTrue(all(row["evidence_tier"] == "measured desktop reference" for row in guarded))
            self.assertTrue(all("Desktop measured-reference context" in row["safe_interpretation"] for row in guarded))
            self.assertTrue(all("mobile/edge" in row["must_not_imply"] for row in guarded))


if __name__ == "__main__":
    unittest.main()
