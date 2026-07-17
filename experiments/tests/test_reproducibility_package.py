from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPERIMENT_SRC = REPO_ROOT / "experiments" / "src"
if str(EXPERIMENT_SRC) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_SRC))
EXPERIMENT_SCRIPTS = REPO_ROOT / "experiments" / "scripts"
if str(EXPERIMENT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_SCRIPTS))

from _common import project_writes_enabled  # noqa: E402

from hpat_eval.reproducibility import (  # noqa: E402
    CLAIM_BOUNDARY,
    PAPER_ARTIFACT_STATUS,
    PAPER_CONFIG,
    PAPER_EVIDENCE_TIER,
    PAPER_REPEAT_SEEDS,
    REPRO_MANIFEST_SCHEMA_VERSION,
    REFERENCE_COMPARISON_SCHEMA_VERSION,
    ReproducibilityError,
    _output_records,
    compare_run_to_reference,
    freeze_run,
    load_paper_config,
    prepare_data,
    resolve_device,
    run_pipeline,
    sha256_file,
    stratified_sample,
    verify_run,
    write_json,
    write_subset_csv,
)


class _FakeMPS:
    def __init__(self, built: bool, available: bool) -> None:
        self._built = built
        self._available = available

    def is_built(self) -> bool:
        return self._built

    def is_available(self) -> bool:
        return self._available


class _FakeCuda:
    def __init__(self, available: bool) -> None:
        self._available = available

    def is_available(self) -> bool:
        return self._available


class _FakeTorch:
    def __init__(self, *, mps_built: bool, mps_available: bool, cuda_available: bool) -> None:
        self.backends = type("Backends", (), {"mps": _FakeMPS(mps_built, mps_available)})()
        self.cuda = _FakeCuda(cuda_available)


class ReproducibilityPackageTests(unittest.TestCase):
    def test_canonical_digest_excludes_only_declared_float_diagnostic(self) -> None:
        from hpat_eval.reproducibility import _canonical_output_record

        with tempfile.TemporaryDirectory() as temporary:
            run_dir = pathlib.Path(temporary)
            raw = run_dir / "raw"
            raw.mkdir()
            (raw / "nonideality_prediction_changes.csv").write_text(
                "changed\n0\n", encoding="utf-8", newline="\n"
            )
            (raw / "nonideality_prediction_topk_margin.csv").write_text(
                "perturbed_top1_confidence\n0.12345678\n", encoding="utf-8", newline="\n"
            )
            record = _canonical_output_record(run_dir, _output_records(run_dir))
            canonical_paths = {row["path"] for row in record["files"]}
            excluded_paths = {row["path"] for row in record["excluded_diagnostics"]}
            self.assertIn("raw/nonideality_prediction_changes.csv", canonical_paths)
            self.assertNotIn("raw/nonideality_prediction_topk_margin.csv", canonical_paths)
            self.assertEqual(excluded_paths, {"raw/nonideality_prediction_topk_margin.csv"})

    def test_project_table_promotion_requires_exact_explicit_opt_in(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(project_writes_enabled())
        for value in ["0", "false", "true", "yes"]:
            with self.subTest(value=value), mock.patch.dict(
                os.environ, {"HPAT_WRITE_PROJECT_TABLES": value}, clear=True
            ):
                self.assertFalse(project_writes_enabled())
        with mock.patch.dict(os.environ, {"HPAT_WRITE_PROJECT_TABLES": "1"}, clear=True):
            self.assertTrue(project_writes_enabled())

    def test_paired_summary_rejects_project_table_target_without_opt_in(self) -> None:
        import _common
        import summarize_paired_prediction_transitions

        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            project_tables = root / "tables"
            project_tables.mkdir()
            target = project_tables / "summary.csv"
            with mock.patch.object(_common, "PROJECT_TABLES_DIR", project_tables), mock.patch.dict(
                os.environ, {}, clear=True
            ), mock.patch.object(
                sys,
                "argv",
                [
                    "summarize_paired_prediction_transitions.py",
                    "--input",
                    str(root / "unused.csv"),
                    "--output",
                    str(target),
                ],
            ), self.assertRaises(SystemExit) as raised:
                summarize_paired_prediction_transitions.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertFalse(target.exists())

    def test_evidence_report_respects_current_p0_boundaries(self) -> None:
        from run_evidence_strength_summary import _md_report

        with tempfile.TemporaryDirectory() as temporary:
            run_dir = pathlib.Path(temporary)
            (run_dir / "nonideality_accuracy_sweep_manifest.json").write_text(
                json.dumps(
                    {
                        "status": "paper_eligible_with_limitations",
                        "injection_boundary": "reasonable-max",
                        "dataset": {"label_count": 1024},
                    }
                ),
                encoding="utf-8",
            )
            report = _md_report(run_dir, [], [], [])
            self.assertIn("| P0-E1 | blocked | false |", report)
            self.assertIn("| P0-E3 | paper_eligible_with_limitations | true |", report)
            self.assertIn("| P0-E4 | blocked | false |", report)
            self.assertIn("unnormalized explicit-unit-cost local model", report)
            self.assertNotIn("timing is measured on Apple Silicon MPS", report)

    def test_canonical_profile_locks_experiment_protocol(self) -> None:
        config = load_paper_config()
        repro = config["reproducibility"]
        self.assertEqual(config["seed"], 20260706)
        self.assertEqual(config["repeat_seeds"], PAPER_REPEAT_SEEDS)
        self.assertEqual(config["precision"], "fp32")
        self.assertEqual(config["precision_scope"]["energy_unit_cost_proxy"], "8-bit nominal")
        self.assertEqual(
            config["precision_scope"]["cross_precision_accuracy_energy_coupling"],
            "not modelled",
        )
        self.assertNotIn("energy_envelope_mj", config)
        self.assertFalse(
            {"trials", "dimensions", "quant_bits", "insertion_loss_db", "detuning_pm"}
            & set(config["nonideality"])
        )
        self.assertEqual(repro["canonical_backend"], "mps")
        self.assertEqual(repro["mapping"]["scenario"], "reasonable_max")
        self.assertEqual(repro["mapping"]["injection_boundary"], "reasonable-max")
        self.assertEqual(repro["dataset"]["sample_count"], 1024)
        self.assertEqual(len(repro["dataset"]["classes"]), 10)
        self.assertEqual(len(repro["weights"]), 3)
        self.assertTrue(all(len(row["revision"]) == 40 for row in repro["weights"]))
        self.assertTrue(all(len(row["sha256"]) == 64 for row in repro["weights"]))
        self.assertEqual(
            set(repro["nonideality_run"]["effects"]),
            {
                "gaussian_pd_tia_noise",
                "wdm_adjacent_crosstalk",
                "mrr_variation",
                "thermal_drift",
            },
        )

    def test_stratified_1024_is_deterministic_and_uses_first_four_remainder(self) -> None:
        rows = []
        synsets = [f"n{index:08d}" for index in range(10)]
        for class_index, synset in enumerate(synsets):
            for sample_index in range(120):
                rows.append(
                    {
                        "path": f"val/{synset}/image_{sample_index:03d}.JPEG",
                        "label": class_index,
                        "synset": synset,
                        "class_name": synset,
                        "image_sha256": f"{class_index:02d}{sample_index:04d}".ljust(64, "0"),
                    }
                )
        first = stratified_sample(rows, expected_synsets=synsets)
        second = stratified_sample(list(reversed(rows)), expected_synsets=list(reversed(synsets)))
        self.assertEqual(first, second)
        self.assertEqual(len(first), 1024)
        counts = {synset: sum(row["synset"] == synset for row in first) for synset in synsets}
        self.assertEqual([counts[synset] for synset in synsets], [103] * 4 + [102] * 6)
        self.assertEqual(len({row["path"] for row in first}), 1024)

    def test_subset_csv_is_lf_only_and_byte_stable(self) -> None:
        rows = [
            {
                "path": "val/n00000001/image.JPEG",
                "label": 1,
                "synset": "n00000001",
                "class_name": "fixture",
                "image_sha256": "a" * 64,
            }
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            first = root / "first.csv"
            second = root / "second.csv"
            write_subset_csv(first, rows)
            write_subset_csv(second, rows)
            self.assertNotIn(b"\r\n", first.read_bytes())
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(sha256_file(first), sha256_file(second))

    def test_explicit_mps_never_silently_falls_back(self) -> None:
        unavailable = _FakeTorch(mps_built=True, mps_available=False, cuda_available=False)
        with self.assertRaisesRegex(ReproducibilityError, "Requested MPS"):
            resolve_device("mps", profile="paper", torch_module=unavailable)
        with self.assertRaisesRegex(ReproducibilityError, "will not silently fall back"):
            resolve_device("auto", profile="paper", torch_module=unavailable)
        comparison = resolve_device("cpu", profile="paper", torch_module=unavailable)
        self.assertEqual(comparison.selected, "cpu")
        self.assertFalse(comparison.fallback_used)
        self.assertFalse(comparison.canonical_backend)
        available = _FakeTorch(mps_built=True, mps_available=True, cuda_available=False)
        canonical = resolve_device("auto", profile="paper", torch_module=available)
        self.assertEqual(canonical.selected, "mps")
        self.assertTrue(canonical.canonical_backend)

    def test_smoke_prepare_data_is_isolated_and_hashes_each_image(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = pathlib.Path(temporary) / "prepared"
            manifest = prepare_data(profile="smoke", output_dir=output, download_weights=False)
            self.assertEqual(manifest["profile"], "smoke")
            self.assertEqual(manifest["dataset"]["sample_count"], 3)
            self.assertEqual(manifest["dataset"]["class_count"], 3)
            self.assertTrue(manifest["dataset"]["images_redistributable"])
            subset = (output / "subset.csv").read_text(encoding="utf-8")
            self.assertIn("image_sha256", subset.splitlines()[0])
            self.assertTrue((output / "data" / "synthetic" / "class_0" / "sample_0.ppm").is_file())
            self.assertNotIn("public_fixed_imagenet_subset", subset)
            self.assertFalse((output / "hf_home").exists())

    def test_smoke_pipeline_uses_existing_scripts_without_project_writes(self) -> None:
        watched = [
            REPO_ROOT / "tables" / "operator_mapping_closure.csv",
            REPO_ROOT / "tables" / "hpat_energy_by_component_reasonable_max_mapping.csv",
            REPO_ROOT / "tables" / "nonideality_accuracy_sweep.csv",
        ]
        before = {path: path.read_bytes() if path.exists() else None for path in watched}
        with tempfile.TemporaryDirectory() as temporary:
            output = pathlib.Path(temporary) / "run"
            # The unified run command is always isolated; promotion happens via
            # the separate freeze/promote boundary, even if the parent shell is
            # permissive.
            with mock.patch.dict(os.environ, {"HPAT_WRITE_PROJECT_TABLES": "1"}):
                manifest = run_pipeline(
                    profile="smoke",
                    device_request="cpu",
                    output_dir=output,
                    use_caffeinate=False,
                )
            self.assertEqual(manifest["schema_version"], REPRO_MANIFEST_SCHEMA_VERSION)
            self.assertEqual(manifest["run_status"], "completed")
            self.assertEqual(manifest["backend"]["selected"], "cpu")
            self.assertEqual(len(manifest["commands"]), 3)
            self.assertTrue((output / "tables" / "operator_mapping_closure.csv").is_file())
            for manifest_name in [
                "operator_mapping_closure_manifest.json",
                "e_local_trace_driven_activity_manifest.json",
                "nonideality_accuracy_sweep_manifest.json",
            ]:
                stage_manifest = json.loads((output / manifest_name).read_text(encoding="utf-8"))
                self.assertFalse(stage_manifest["project_write_performed"])
                self.assertTrue(
                    all(not str(path).startswith("tables/") for path in stage_manifest["outputs"]),
                    stage_manifest["outputs"],
                )
            report = verify_run(output)
            self.assertTrue(report["valid"], report["errors"])
            self.assertFalse(report["release_ready"])
        after = {path: path.read_bytes() if path.exists() else None for path in watched}
        self.assertEqual(before, after)

    def test_verify_detects_output_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = pathlib.Path(temporary) / "run"
            run_pipeline(
                profile="smoke",
                device_request="cpu",
                output_dir=output,
                use_caffeinate=False,
            )
            target = output / "tables" / "operator_mapping_closure.csv"
            target.write_text(target.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
            report = verify_run(output)
            self.assertFalse(report["valid"])
            self.assertTrue(any("SHA-256 mismatch" in error for error in report["errors"]))

    def test_canonical_verify_and_freeze_archive_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            run_dir = root / "run"
            (run_dir / "tables").mkdir(parents=True)
            (run_dir / "raw").mkdir()
            shutil.copyfile(PAPER_CONFIG, run_dir / "config_snapshot.json")
            (run_dir / "tables" / "diagnostic.csv").write_text("metric,value\nfixture,1\n", encoding="utf-8")
            (run_dir / "raw" / "diagnostic_logits.npz").write_bytes(b"excluded")
            write_json(
                run_dir / "nonideality_accuracy_sweep_manifest.json",
                {
                    "status": PAPER_ARTIFACT_STATUS,
                    "evidence_tier": PAPER_EVIDENCE_TIER,
                    "claim_boundary": CLAIM_BOUNDARY,
                },
            )
            distribution = {
                f"n{index:08d}": 103 if index < 4 else 102 for index in range(10)
            }
            manifest = {
                "schema_version": REPRO_MANIFEST_SCHEMA_VERSION,
                "created_utc": "2026-07-17T00:00:00+00:00",
                "profile": "paper",
                "run_status": "completed",
                "error": "",
                "artifact_status": PAPER_ARTIFACT_STATUS,
                "git": {"commit": "0" * 40},
                "config": {
                    "path": "config_snapshot.json",
                    "sha256": sha256_file(run_dir / "config_snapshot.json"),
                    "source_path": "experiments/config/paper_v1.json",
                    "source_sha256": sha256_file(PAPER_CONFIG),
                    "schema_version": "hpat-paper-config-v1",
                },
                "data": {
                    "sample_count": 1024,
                    "class_count": 10,
                    "class_distribution": distribution,
                },
                "weights": [],
                "backend": {
                    "requested": "mps",
                    "selected": "mps",
                    "reason": "fixture",
                    "fallback_used": False,
                    "canonical_backend": True,
                },
                "runtime": {"python": "3.12.13", "packages": {}},
                "randomness": {"repeat_seeds": PAPER_REPEAT_SEEDS},
                "numeric": {"precision": "fp32", "synchronization": "torch.mps.synchronize"},
                "mapping": {"scenario": "reasonable_max", "injection_boundary": "reasonable-max"},
                "commands": [{"script": "fixture", "returncode": 0}],
                "outputs": _output_records(run_dir),
                "canonical_outputs": {},
                "evidence": {"tier": PAPER_EVIDENCE_TIER, "claim_boundary": CLAIM_BOUNDARY},
            }
            from hpat_eval.reproducibility import _canonical_output_record

            manifest["canonical_outputs"] = _canonical_output_record(run_dir, manifest["outputs"])
            write_json(run_dir / "repro_manifest.json", manifest)
            report = verify_run(run_dir)
            self.assertTrue(report["valid"], report["errors"])
            self.assertTrue(report["release_ready"], report["errors"])

            reference_manifest = json.loads(json.dumps(manifest))
            reference_manifest["reference_comparison"] = {
                "schema_version": REFERENCE_COMPARISON_SCHEMA_VERSION,
                "canonical_outputs": manifest["canonical_outputs"],
            }
            reference_path = root / "reference_manifest.json"
            write_json(reference_path, reference_manifest)
            comparison = compare_run_to_reference(run_dir, reference_path)
            self.assertTrue(comparison["match"], comparison["errors"])

            reference_manifest["reference_comparison"]["canonical_outputs"]["sha256"] = "0" * 64
            write_json(reference_path, reference_manifest)
            mismatch = compare_run_to_reference(run_dir, reference_path)
            self.assertFalse(mismatch["match"])
            self.assertEqual(mismatch["status"], "Red")

            first = root / "freeze-first"
            second = root / "freeze-second"
            first_manifest = freeze_run(run_dir=run_dir, output_dir=first)
            second_manifest = freeze_run(run_dir=run_dir, output_dir=second)
            self.assertEqual(
                first_manifest["release_archive"]["sha256"],
                second_manifest["release_archive"]["sha256"],
            )
            self.assertTrue((first / "SHA256SUMS").is_file())
            self.assertEqual(first_manifest["release_archive"]["path"], "hpat-artifact-v1.0.1.tar.gz")
            self.assertFalse(
                any(
                    path.lower().endswith((".jpg", ".jpeg", ".png", ".safetensors", ".npz", ".pdf", ".tex"))
                    for path in first_manifest["release_archive"]["members"]
                )
            )


if __name__ == "__main__":
    unittest.main()
