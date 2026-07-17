"""Command-line interface for the HPAT reproducibility package."""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
from typing import Sequence

from .reproducibility import (
    DEFAULT_PREPARED_DIR,
    PAPER_CONFIG,
    ReproducibilityError,
    prepare_data,
    run_pipeline,
    sha256_file,
    write_verification_report,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]

PROMOTED_TABLES = (
    "mapping_scenario_speedup_bound.csv",
    "mobilevit_mapping_scenarios.csv",
    "mobilevit_operator_activity.csv",
    "hpat_energy_by_component_reasonable_max_mapping.csv",
    "energy_uncertainty_summary.csv",
    "nonideality_accuracy_by_severity.csv",
    "nonideality_paired_transition_summary.csv",
    "p0_readiness_summary.json",
    "no_silicon_evidence_gate.md",
)


def _path(value: str) -> pathlib.Path:
    return pathlib.Path(value)


def _freeze_release(run_dir: pathlib.Path, output_dir: pathlib.Path, version: str) -> dict:
    if version != "v1.0.0":
        raise ReproducibilityError("The anonymous release specification is locked to v1.0.0")
    verification = write_verification_report(run_dir)
    if not verification.get("release_ready"):
        raise ReproducibilityError(
            "Run is not release-ready: " + "; ".join(verification.get("errors", []))
        )
    command = [
        sys.executable,
        str(REPO_ROOT / "experiments" / "scripts" / "freeze_repro_release.py"),
        "--run-dir",
        str(run_dir),
        "--output-dir",
        str(output_dir),
        "--spec",
        str(REPO_ROOT / "experiments" / "config" / "release_spec_v1.json"),
    ]
    process = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if process.returncode != 0:
        detail = process.stderr.strip() or process.stdout.strip() or "release freeze failed"
        raise ReproducibilityError(detail)
    try:
        payload = json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        raise ReproducibilityError("Release freezer returned invalid JSON") from exc
    if payload.get("status") != "Green":
        raise ReproducibilityError("Release freeze gate did not reach Green")
    return payload


def _promote_reference_tables(run_dir: pathlib.Path) -> dict:
    """Explicitly update repository canonical experiment tables."""

    verification = write_verification_report(run_dir)
    if not verification.get("release_ready"):
        raise ReproducibilityError(
            "Run is not release-ready: " + "; ".join(verification.get("errors", []))
        )
    source_tables = run_dir / "tables"
    missing = [name for name in PROMOTED_TABLES if not (source_tables / name).is_file()]
    subset = run_dir / "inputs" / "subset.csv"
    if not subset.is_file():
        missing.append("inputs/subset.csv")
    if missing:
        raise ReproducibilityError("Promotion inputs are missing: " + ", ".join(missing))

    table_dir = REPO_ROOT / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    promoted: list[pathlib.Path] = []
    for name in PROMOTED_TABLES:
        destination = table_dir / name
        shutil.copyfile(source_tables / name, destination)
        promoted.append(destination)
    sample_destination = table_dir / "canonical_v1_samples.csv"
    shutil.copyfile(subset, sample_destination)
    promoted.append(sample_destination)

    return {
        "schema_version": "hpat-reference-table-promotion-v1",
        "status": "Green",
        "source_run": run_dir.as_posix(),
        "verification_manifest_sha256": verification["run_manifest_sha256"],
        "artifacts": [
            {
                "path": path.relative_to(REPO_ROOT).as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(promoted)
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hpat-repro",
        description="Prepare, run, verify, and freeze the HPAT experiment artifact.",
    )
    parser.add_argument(
        "--config",
        type=_path,
        default=PAPER_CONFIG,
        help="canonical JSON config (compatibility filename: experiments/config/paper_v1.json)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser(
        "prepare-data", help="prepare the fixed subset and pinned pretrained-weight cache"
    )
    prepare_parser.add_argument("--config", type=_path, default=argparse.SUPPRESS)
    prepare_parser.add_argument("--profile", choices=["paper", "smoke"], default="paper")
    prepare_parser.add_argument(
        "--output-dir",
        type=_path,
        default=None,
        help="isolated prepared-data directory (paper default: runs/prepared/paper_v1)",
    )
    prepare_parser.add_argument(
        "--dataset-root",
        type=_path,
        default=None,
        help="optional existing Imagenette root; selected images are copied into the prepared directory",
    )
    prepare_parser.add_argument(
        "--archive-url",
        default=None,
        help="override the download URL; the canonical profile still enforces the pinned archive SHA-256",
    )
    prepare_parser.add_argument(
        "--skip-weights",
        action="store_true",
        help="skip weight preparation (useful for data-only diagnostics; canonical release remains blocked)",
    )

    run_parser = subparsers.add_parser("run", help="run an isolated smoke or canonical experiment chain")
    run_parser.add_argument("--config", type=_path, default=argparse.SUPPRESS)
    run_parser.add_argument("--profile", choices=["paper", "smoke"], default="paper")
    run_parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    run_parser.add_argument("--output-dir", type=_path, required=True)
    run_parser.add_argument(
        "--prepared-dir",
        type=_path,
        default=DEFAULT_PREPARED_DIR,
        help="prepared canonical inputs (ignored by smoke)",
    )
    run_parser.add_argument(
        "--no-caffeinate",
        action="store_true",
        help="do not wrap long canonical subprocesses in caffeinate (the manifest records this)",
    )

    verify_parser = subparsers.add_parser("verify", help="verify run schema, hashes, and release gates")
    verify_parser.add_argument("--run-dir", type=_path, required=True)

    promote_parser = subparsers.add_parser(
        "promote", help="explicitly update canonical reference tables from a verified run"
    )
    promote_parser.add_argument("--run-dir", type=_path, required=True)

    freeze_parser = subparsers.add_parser(
        "freeze", help="freeze a verified canonical run into experiment release artifacts"
    )
    freeze_parser.add_argument("--run-dir", type=_path, required=True)
    freeze_parser.add_argument("--output-dir", type=_path, required=True)
    freeze_parser.add_argument("--version", default="v1.0.0")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare-data":
            output_dir = args.output_dir
            if output_dir is None:
                output_dir = DEFAULT_PREPARED_DIR if args.profile == "paper" else pathlib.Path("runs/prepared/smoke")
            payload = prepare_data(
                profile=args.profile,
                output_dir=output_dir,
                config_path=args.config,
                dataset_root=args.dataset_root,
                archive_url=args.archive_url,
                download_weights=False if args.skip_weights else None,
            )
        elif args.command == "run":
            payload = run_pipeline(
                profile=args.profile,
                device_request=args.device,
                output_dir=args.output_dir,
                config_path=args.config,
                prepared_dir=args.prepared_dir,
                use_caffeinate=False if args.no_caffeinate else None,
            )
        elif args.command == "verify":
            payload = write_verification_report(args.run_dir)
        elif args.command == "promote":
            payload = _promote_reference_tables(args.run_dir)
        elif args.command == "freeze":
            payload = _freeze_release(args.run_dir, args.output_dir, args.version)
        else:  # pragma: no cover - argparse enforces the command set
            parser.error(f"Unsupported command: {args.command}")
            return 2
    except ReproducibilityError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
