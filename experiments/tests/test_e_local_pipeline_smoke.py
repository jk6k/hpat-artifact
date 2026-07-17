from __future__ import annotations

import csv
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"
EXPERIMENT_SRC = REPO_ROOT / "experiments" / "src"
if str(EXPERIMENT_SRC) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_SRC))
EXPERIMENT_SCRIPTS = REPO_ROOT / "experiments" / "scripts"
if str(EXPERIMENT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_SCRIPTS))


def run_script(args: list[str], expected: int = 0) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.setdefault("HPAT_WRITE_PROJECT_TABLES", "0")
    proc = subprocess.run([sys.executable, *args], cwd=REPO_ROOT, text=True, capture_output=True, env=env)
    if proc.returncode != expected:
        raise AssertionError(
            f"command returned {proc.returncode}, expected {expected}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


class ELocalPipelineSmokeTests(unittest.TestCase):
    def test_project_table_write_guard_prevents_smoke_overwrite(self) -> None:
        project_json = REPO_ROOT / "tables" / "e_local_readiness_summary.json"
        before = project_json.read_text(encoding="utf-8") if project_json.exists() else None
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "readiness"
            run_script(["experiments/scripts/run_e_local_readiness_summary.py", "--output-dir", str(out)])
            self.assertTrue((out / "tables" / "e_local_readiness_summary.json").exists())
        after = project_json.read_text(encoding="utf-8") if project_json.exists() else None
        self.assertEqual(before, after)

    def test_trace_driven_activity_uses_bottom_up_energy_without_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "trace"
            run_script(
                [
                    "experiments/scripts/run_e_local_trace_driven_activity.py",
                    "--output-dir",
                    str(out),
                    "--operator-activity-csv",
                    str(FIXTURES / "trace_operator_activity.csv"),
                    "--unit-costs",
                    str(FIXTURES / "unit_costs_complete.json"),
                ]
            )
            manifest = json.loads((out / "e_local_trace_driven_activity_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "ready_with_limitations")
            self.assertFalse(manifest["normalize_to_energy_envelope"])
            self.assertEqual(manifest["activity_source"], "trace_driven_operator_activity")
            with (out / "tables" / "hpat_energy_by_component_trace_driven.csv").open(
                "r", encoding="utf-8", newline=""
            ) as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), 0)
            self.assertTrue(all(float(row["normalization_factor"]) == 1.0 for row in rows))
            self.assertTrue(all(row["normalization_target_mj"] == "" for row in rows))

    def test_energy_break_even_and_external_context_are_context_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            trace_out = tmp_path / "trace"
            run_script(
                [
                    "experiments/scripts/run_e_local_trace_driven_activity.py",
                    "--output-dir",
                    str(trace_out),
                    "--operator-activity-csv",
                    str(FIXTURES / "trace_operator_activity.csv"),
                    "--unit-costs",
                    str(FIXTURES / "unit_costs_complete.json"),
                ]
            )
            break_out = tmp_path / "break_even"
            run_script(
                [
                    "experiments/scripts/run_energy_break_even.py",
                    "--output-dir",
                    str(break_out),
                    "--component-csv",
                    str(trace_out / "tables" / "hpat_energy_by_component_trace_driven.csv"),
                ]
            )
            break_manifest = json.loads((break_out / "energy_break_even_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(break_manifest["status"], "ready_with_limitations")
            with (break_out / "tables" / "energy_break_even_sweep.csv").open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), 0)
            self.assertIn("not measured HPAT deployment energy", rows[0]["evidence_label"])

            context_out = tmp_path / "context"
            run_script(["experiments/scripts/refresh_external_edge_context.py", "--output-dir", str(context_out)])
            context_manifest = json.loads((context_out / "external_edge_context_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(context_manifest["status"], "context_ready")
            text = (context_out / "tables" / "external_edge_context_claim_boundary.md").read_text(encoding="utf-8")
            self.assertIn("must not be used to compute HPAT speedup", text)
            with (context_out / "tables" / "edge_mobile_baseline_status.csv").open(
                "r", encoding="utf-8", newline=""
            ) as f:
                status_rows = list(csv.DictReader(f))
            statuses = {row["lane"]: row for row in status_rows}
            self.assertEqual(
                statuses["author_measured_edge_mobile_baseline"]["status"],
                "blocked_no_author_device_logs",
            )
            self.assertEqual(
                statuses["external_public_edge_mobile_context"]["external_data_label"].split(";")[0],
                "external_public_context",
            )
            self.assertEqual(statuses["external_public_edge_mobile_context"]["claim_eligible_for_speedup"], "false")
            self.assertTrue((context_out / "tables" / "external_edge_context_verified.csv").exists())

    def test_fixed_subset_missing_data_is_blocked_but_nonfatal_and_readiness_summarizes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            fixed_out = tmp_path / "fixed"
            run_script(["experiments/scripts/run_e_local_fixed_subset.py", "--output-dir", str(fixed_out)])
            fixed_manifest = json.loads((fixed_out / "e_local_fixed_subset_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(fixed_manifest["status"], "blocked")
            self.assertTrue((fixed_out / "tables" / "nonideality_accuracy_fixed_subset_status.csv").exists())

            readiness_out = tmp_path / "readiness"
            run_script(["experiments/scripts/run_e_local_readiness_summary.py", "--output-dir", str(readiness_out)])
            readiness = json.loads((readiness_out / "tables" / "e_local_readiness_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(readiness["schema_version"], "e-local-readiness-v1")
            statuses = {row["lane"]: row["status"] for row in readiness["lanes"]}
            self.assertIn("fixed_subset_robustness", statuses)

    def test_imagenette_fixed_subset_parser_uses_archive_and_label_ledger_without_network(self) -> None:
        try:
            from PIL import Image
        except Exception as exc:  # pragma: no cover - dependency diagnostic
            self.skipTest(f"PIL unavailable: {exc}")
        synsets = [
            "n01440764",
            "n02102040",
            "n02979186",
            "n03000684",
            "n03028079",
            "n03394916",
            "n03417042",
            "n03425413",
            "n03445777",
            "n03888257",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            source_root = tmp_path / "src" / "imagenette2-160" / "val"
            for synset in synsets:
                (source_root / synset).mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (12, 12), (10, 20, 30)).save(source_root / "n01440764" / "tench_fixture.JPEG")
            Image.new("RGB", (12, 12), (40, 50, 60)).save(source_root / "n02102040" / "springer_fixture.JPEG")
            archive = tmp_path / "tiny_imagenette2-160.tgz"
            with tarfile.open(archive, "w:gz") as tar:
                tar.add(tmp_path / "src" / "imagenette2-160", arcname="imagenette2-160")
            out = tmp_path / "prepare"
            dataset = tmp_path / "dataset"
            run_script(
                [
                    "experiments/scripts/prepare_public_fixed_subset.py",
                    "--output-dir",
                    str(out),
                    "--dataset-dir",
                    str(dataset),
                    "--source",
                    "imagenette160-valid",
                    "--archive-url",
                    archive.resolve().as_uri(),
                ]
            )
            manifest = json.loads((out / "public_fixed_subset_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "ok")
            self.assertEqual(manifest["source"], "imagenette160-valid")
            self.assertEqual(manifest["image_count"], 2)
            with (dataset / "fixed_subset.csv").open("r", encoding="utf-8", newline="") as f:
                subset_rows = list(csv.DictReader(f))
            labels = {row["synset"]: int(row["label"]) for row in subset_rows}
            self.assertEqual(labels["n01440764"], 0)
            self.assertEqual(labels["n02102040"], 217)
            self.assertTrue(all(row["archive_sha256"] for row in subset_rows))
            self.assertTrue(all("not full ImageNet validation" in row["external_data_label"] for row in subset_rows))
            with (dataset / "fixed_subset_source_ledger.csv").open("r", encoding="utf-8", newline="") as f:
                ledger_rows = list(csv.DictReader(f))
            self.assertEqual(len(ledger_rows), 2)
            self.assertTrue(all(row["sha256"] for row in ledger_rows))

    def test_robustness_statistics_from_topk_margin_fixture(self) -> None:
        from run_nonideality_accuracy_sweep import PREDICTION_TOPK_MARGIN_FIELDS

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = pathlib.Path(tmp)
            run_dir = tmp_path / "run_fixture"
            raw = run_dir / "raw"
            raw.mkdir(parents=True)
            rows = []
            for sample_index, label, class_name, perturbed_correct, changed, margin_delta in [
                (0, 0, "tench", 1, 0, -0.01),
                (1, 217, "English springer", 0, 1, -0.08),
            ]:
                rows.append(
                    {
                        "variant": "MobileViT-XXS",
                        "trial_index": 0,
                        "trial_seed": 20260706,
                        "sample_index": sample_index,
                        "image_path": f"val/example_{sample_index}.JPEG",
                        "label": label,
                        "class_name": class_name,
                        "synset": "n01440764" if label == 0 else "n02102040",
                        "source_id": f"sample_{sample_index}",
                        "effect": "gaussian_pd_tia_noise",
                        "sweep_variable": "noise_lsb",
                        "sweep_value": "0.5",
                        "clean_top1": label,
                        "perturbed_top1": label if perturbed_correct else 999,
                        "changed": changed,
                        "clean_top5": f"{label};1;2;3;4",
                        "perturbed_top5": f"{label};1;2;3;4" if perturbed_correct else "999;1;2;3;4",
                        "clean_label_in_top5": 1,
                        "perturbed_label_in_top5": perturbed_correct,
                        "clean_correct_top1": 1,
                        "perturbed_correct_top1": perturbed_correct,
                        "clean_correct_top5": 1,
                        "perturbed_correct_top5": perturbed_correct,
                        "clean_top1_confidence": "0.70000000",
                        "perturbed_top1_confidence": "0.60000000",
                        "clean_top1_margin": "0.20000000",
                        "perturbed_top1_margin": f"{0.2 + margin_delta:.8f}",
                        "margin_delta": f"{margin_delta:.8f}",
                        "top5_jaccard": "1.00000000" if perturbed_correct else "0.66666667",
                        "injection_boundary": "hpat-mapping",
                        "evidence_label": "fixture fixed subset",
                        "claim_boundary": "fixture boundary",
                    }
                )
            with (raw / "nonideality_prediction_topk_margin.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=PREDICTION_TOPK_MARGIN_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            out = tmp_path / "stats"
            run_script(
                [
                    "experiments/scripts/run_e_local_robustness_statistics.py",
                    "--output-dir",
                    str(out),
                    "--run-dir",
                    str(run_dir),
                    "--bootstrap-repeats",
                    "8",
                    "--bootstrap-sample-cap",
                    "2",
                ]
            )
            for name in [
                "imagenette_clean_accuracy_by_model.csv",
                "nonideality_accuracy_classwise.csv",
                "nonideality_accuracy_bootstrap_ci.csv",
                "nonideality_accuracy_worst_class.csv",
                "nonideality_margin_drift_by_severity.csv",
            ]:
                self.assertTrue((out / "tables" / name).exists(), name)
            with (out / "tables" / "nonideality_accuracy_worst_class.csv").open("r", encoding="utf-8", newline="") as f:
                worst_rows = list(csv.DictReader(f))
            self.assertEqual(worst_rows[0]["worst_class_name"], "English springer")

if __name__ == "__main__":
    unittest.main()
