from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import sys
import tarfile
import tempfile
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "experiments" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from audit_public_release import audit_file_set, audit_public_release  # noqa: E402
from freeze_repro_release import REPORT_NAMES, freeze_release  # noqa: E402
from hpat_eval.reproducibility import (  # noqa: E402
    REPRO_MANIFEST_SCHEMA_VERSION,
    canonical_output_record,
    sha256_file,
    verify_reference_archive,
)


def _write_json(path: pathlib.Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: pathlib.Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class ReleaseFreezeTests(unittest.TestCase):
    def _fixture(self, root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
        run_dir = root / "runs" / "paper_v1"
        run_dir.mkdir(parents=True)
        table = root / "tables" / "mapping.csv"
        _write_csv(
            table,
            ["model", "claim_boundary"],
            [{"model": "MobileViT-XXS", "claim_boundary": "Modelled bound; not measured hardware speedup."}],
        )

        sample_rows: list[dict[str, object]] = []
        synsets = [f"n{index:08d}" for index in range(10)]
        for class_index, synset in enumerate(synsets):
            count = 103 if class_index < 4 else 102
            for index in range(count):
                sample_rows.append(
                    {
                        "path": f"val/{synset}/{index:04d}.jpg",
                        "label": class_index,
                        "synset": synset,
                        "class_name": f"class-{class_index}",
                        "image_sha256": hashlib.sha256(f"{synset}-{index}".encode()).hexdigest(),
                    }
                )
        _write_csv(
            run_dir / "inputs" / "subset.csv",
            ["path", "label", "synset", "class_name", "image_sha256"],
            sample_rows,
        )

        effects = ["noise", "crosstalk", "mrr", "thermal"]
        _write_json(
            run_dir / "config_snapshot.json",
            {"reproducibility": {"nonideality": {"effects": effects}}},
        )
        _write_json(
            run_dir / "tables" / "p0_readiness_summary.json",
            {
                "schema_version": "p0-readiness-v1",
                "overall_g1_ready": False,
                "experiments": [
                    {"experiment": "P0-E1", "status": "blocked"},
                    {"experiment": "P0-E2", "status": "blocked"},
                    {"experiment": "P0-E3", "status": "paper_eligible_with_limitations"},
                    {"experiment": "P0-E4", "status": "blocked"},
                ],
            },
        )
        _write_json(
            root / "experiments" / "config" / "paper_v1.json",
            {"schema_version": "fixture-experiment-v1"},
        )

        spec = root / "experiments" / "config" / "release_spec_v1.json"
        _write_json(
            spec,
            {
                "release_version": "v1.0.0",
                "require_git_commit": False,
                "canonical_profile": "paper_v1",
                "canonical_manifest_names": ["repro_manifest.json"],
                "canonical": {
                    "device": "mps",
                    "allow_device_fallback": False,
                    "sample_count": 1024,
                    "repeat_seeds": [1, 2, 3, 4, 5],
                    "effects": effects,
                    "evidence_tier": "paper_eligible_with_limitations",
                },
                "required_artifact_groups": {
                    "mapping": ["mapping.csv"],
                    "sample_manifest": ["subset.csv"],
                    "p0_gate": ["p0_readiness_summary.json"],
                },
                "required_group_modes": {
                    "mapping": "all",
                    "sample_manifest": "any",
                    "p0_gate": "all",
                },
                "table_schemas": {
                    "mapping.csv": ["model", "claim_boundary"],
                    "subset.csv": ["path", "label", "synset", "class_name", "image_sha256"],
                },
                "claim_boundary": "Local/modelled diagnostic only; not measured silicon or deployment evidence.",
                "blocked_evidence_lanes": ["P0-E1", "P0-E2"],
            },
        )

        raw = run_dir / "raw"
        raw.mkdir()
        (raw / "nonideality_logits_clean.npz").write_bytes(b"excluded-logits")
        (raw / "nonideality_prediction_changes.csv").write_text(
            "changed\n0\n", encoding="utf-8", newline="\n"
        )
        outputs = [
            {
                "path": path.relative_to(run_dir).as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(run_dir.rglob("*"))
            if path.is_file() and path.name != "repro_manifest.json"
        ]
        _write_json(
            run_dir / "repro_manifest.json",
            {
                "schema_version": REPRO_MANIFEST_SCHEMA_VERSION,
                "profile": "paper_v1",
                "run_status": "completed",
                "artifact_status": "paper_eligible_with_limitations",
                "git": {"commit": "0" * 40},
                "config": {
                    "path": "config_snapshot.json",
                    "sha256": sha256_file(run_dir / "config_snapshot.json"),
                },
                "data": {"sample_count": 1024},
                "weights": [],
                "backend": {
                    "requested": "mps",
                    "selected": "mps",
                    "reason": "fixture",
                    "fallback_used": False,
                },
                "runtime": {"python": "3.12.13"},
                "randomness": {"repeat_seeds": [1, 2, 3, 4, 5]},
                "numeric": {"precision": "fp32"},
                "mapping": {"scenario": "reasonable_max"},
                "commands": [{"script": "fixture", "returncode": 0}],
                "outputs": outputs,
                "canonical_outputs": canonical_output_record(outputs),
                "evidence": {"tier": "local-modelled diagnostic"},
            },
        )
        return run_dir, spec

    def test_green_freeze_emits_experiment_only_release(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            run_dir, spec = self._fixture(root)
            output = root / "artifacts" / "reference" / "v1.0.0"
            result = freeze_release(run_dir, output, spec_path=spec, repo_root=root)
            self.assertEqual(result["status"], "Green")
            for name in REPORT_NAMES.values():
                self.assertTrue((output / name).is_file(), name)

            archive = output / "release_assets" / "hpat-artifact-v1.0.0.tar.gz"
            self.assertTrue(archive.is_file())
            self.assertEqual(verify_reference_archive(archive)["status"], "Green")
            self.assertFalse(any(path.suffix in {".pdf", ".tex", ".npz", ".png"} for path in output.rglob("*")))
            self.assertFalse(any("logits" in path.name for path in output.rglob("*")))

            with tarfile.open(archive, "r:gz") as handle:
                packaged_manifest = json.load(handle.extractfile("hpat-artifact-v1.0.0/repro_manifest.json"))
            packaged_paths = {record["path"] for record in packaged_manifest["outputs"]}
            self.assertNotIn("raw/nonideality_logits_clean.npz", packaged_paths)
            excluded_paths = {
                record["path"]
                for record in packaged_manifest["reference_comparison"]["excluded_outputs"]
            }
            self.assertIn("raw/nonideality_logits_clean.npz", excluded_paths)

            manifest = json.loads((output / REPORT_NAMES["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "Green")
            self.assertEqual(manifest["canonical_profile"], "paper_v1")
            self.assertEqual(manifest["blocked_evidence_lanes"], ["P0-E1", "P0-E2"])
            self.assertEqual(
                set(result["gate_summary"]["gates"]),
                {
                    "canonical_run",
                    "reference_package",
                    "table_schema",
                    "claim_lint",
                    "anonymity_and_size",
                    "repository_binding",
                },
            )
            checksums = (output / REPORT_NAMES["checksums"]).read_bytes()
            self.assertNotIn(b"\r\n", checksums)
            self.assertIn(b"release_manifest.json", checksums)

    def test_freeze_is_byte_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            run_dir, spec = self._fixture(root)
            first = root / "first"
            second = root / "second"
            freeze_release(run_dir, first, spec_path=spec, repo_root=root)
            freeze_release(run_dir, second, spec_path=spec, repo_root=root)
            first_files = {
                path.relative_to(first).as_posix(): path.read_bytes()
                for path in first.rglob("*")
                if path.is_file()
            }
            second_files = {
                path.relative_to(second).as_posix(): path.read_bytes()
                for path in second.rglob("*")
                if path.is_file()
            }
            self.assertEqual(first_files, second_files)

    def test_p0_json_requires_current_canonical_lane_statuses(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            run_dir, spec = self._fixture(root)
            p0_path = run_dir / "tables" / "p0_readiness_summary.json"
            payload = json.loads(p0_path.read_text(encoding="utf-8"))
            payload["experiments"][2]["status"] = "smoke"
            _write_json(p0_path, payload)

            output = root / "freeze"
            result = freeze_release(run_dir, output, spec_path=spec, repo_root=root)
            self.assertEqual(result["status"], "Red")
            audit = json.loads((output / REPORT_NAMES["tables"]).read_text(encoding="utf-8"))
            p0_row = next(row for row in audit["tables"] if row["table"] == p0_path.name)
            self.assertIn("p0_status_mismatch", p0_row["issues"])

    def test_invalid_p0_json_keeps_table_gate_red(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            run_dir, spec = self._fixture(root)
            p0_path = run_dir / "tables" / "p0_readiness_summary.json"
            p0_path.write_text("not-json\n", encoding="utf-8")

            output = root / "freeze"
            result = freeze_release(run_dir, output, spec_path=spec, repo_root=root)
            self.assertEqual(result["status"], "Red")
            audit = json.loads((output / REPORT_NAMES["tables"]).read_text(encoding="utf-8"))
            p0_row = next(row for row in audit["tables"] if row["table"] == p0_path.name)
            self.assertIn("invalid_p0_readiness_json", p0_row["issues"])

    def test_missing_required_schema_keeps_gate_red(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            run_dir, spec = self._fixture(root)
            payload = json.loads(spec.read_text(encoding="utf-8"))
            payload["table_schemas"]["mapping.csv"].append("missing_column")
            _write_json(spec, payload)
            output = root / "freeze"
            result = freeze_release(run_dir, output, spec_path=spec, repo_root=root)
            self.assertEqual(result["status"], "Red")

    def test_public_allowlist_size_and_identity_are_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            (root / "README.md").write_text("anonymous artifact\n", encoding="utf-8")
            fixture_home = "/" + "home" + "/alice/private\n"
            (root / "secret.txt").write_text(fixture_home, encoding="utf-8")
            report = audit_public_release(root, max_file_bytes=8, allowed_patterns=["README.md"])
            codes = {row["code"] for row in report["blockers"]}
            self.assertEqual(report["status"], "Red")
            self.assertIn("not_in_public_allowlist", codes)
            self.assertIn("file_exceeds_limit", codes)
            self.assertIn("identity_leak:absolute_user_path", codes)

    def test_public_audit_rejects_publication_material_independently_of_allowlist(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            tex = root / "paper_src" / "submission.tex"
            pdf = root / "artifact.pdf"
            figure = root / "figures" / "final" / "figure.png"
            tex.parent.mkdir(parents=True)
            figure.parent.mkdir(parents=True)
            tex.write_text("fixture\n", encoding="utf-8")
            pdf.write_bytes(b"%PDF-fixture")
            figure.write_bytes(b"fixture")
            report = audit_public_release(
                root,
                allowed_patterns=["paper_src/*", "*.pdf", "figures/final/*"],
            )
            codes = {row["code"] for row in report["blockers"]}
            self.assertIn("forbidden_directory", codes)
            self.assertIn("forbidden_publication_file", codes)
            self.assertIn("forbidden_publication_path", codes)

    def test_public_audit_requires_declared_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            (root / "README.md").write_text("anonymous artifact\n", encoding="utf-8")
            report = audit_public_release(
                root,
                allowed_patterns=["README.md", "gate_summary.json"],
                required_files=["README.md", "gate_summary.json"],
            )
            codes = {row["code"] for row in report["blockers"]}
            self.assertIn("missing_required_public_file", codes)

    def test_public_audit_rejects_binary_provenance_and_email_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            image = root / "figure.png"
            image.write_bytes(
                b"\x89PNG\r\n\x1a\nurn:c2pa:fixture signer" + b"@" + b"example.org"
            )
            report = audit_public_release(root, allowed_patterns=["figure.png"])
            codes = {row["code"] for row in report["blockers"]}
            self.assertIn("embedded_provenance_metadata", codes)
            self.assertIn("identity_leak:email_address", codes)

    def test_public_auditor_source_does_not_flag_redaction_literals(self) -> None:
        source = SCRIPTS / "audit_public_release.py"
        report = audit_file_set(
            [(source, "experiments/scripts/audit_public_release.py")],
            allowed_patterns=["experiments/scripts/*.py"],
        )
        identity_codes = [
            row["code"] for row in report["blockers"] if row["code"].startswith("identity_leak:")
        ]
        self.assertEqual(identity_codes, [])


if __name__ == "__main__":
    unittest.main()
