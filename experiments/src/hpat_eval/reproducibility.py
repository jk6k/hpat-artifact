"""Reproducibility package primitives for the HPAT experiment artifact.

This module deliberately uses only the Python standard library.  The expensive
experiment implementations remain in ``experiments/scripts`` and are invoked
as subprocesses by :func:`run_pipeline`.  Keeping the orchestration boundary
here gives the public CLI one deterministic data contract without duplicating
the scientific kernels.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
SCRIPTS_DIR = EXPERIMENTS_DIR / "scripts"
TEST_FIXTURES_DIR = EXPERIMENTS_DIR / "tests" / "fixtures"
PAPER_CONFIG = EXPERIMENTS_DIR / "config" / "paper_v1.json"
DEFAULT_PREPARED_DIR = REPO_ROOT / "runs" / "prepared" / "paper_v1"

PREPARED_SCHEMA_VERSION = "hpat-prepared-data-v1"
REPRO_MANIFEST_SCHEMA_VERSION = "hpat-repro-manifest-v1"
VERIFICATION_SCHEMA_VERSION = "hpat-repro-verification-v1"
REFERENCE_VERIFICATION_SCHEMA_VERSION = "hpat-reference-verification-v1"
REFERENCE_COMPARISON_SCHEMA_VERSION = "hpat-reference-comparison-v1"
FREEZE_SCHEMA_VERSION = "hpat-repro-freeze-v1"

PAPER_SAMPLE_COUNT = 1024
PAPER_CLASS_COUNT = 10
PAPER_SAMPLING_SEED = 20260706
PAPER_REPEAT_SEEDS = [20260706, 20260707, 20260708, 20260709, 20260710]
PAPER_ARTIFACT_STATUS = "paper_eligible_with_limitations"
PAPER_EVIDENCE_TIER = "local-modelled diagnostic"

SUBSET_FIELDS = ["path", "label", "synset", "class_name", "image_sha256"]
CLAIM_BOUNDARY = (
    "Fixed-subset local/modelled diagnostic evidence only; not full ImageNet "
    "validation, not fabricated silicon, not calibrated silicon energy, not "
    "author-measured HPAT edge/mobile deployment, and not cross-platform superiority."
)


class ReproducibilityError(RuntimeError):
    """Raised when an artifact contract or a pipeline prerequisite is invalid."""


class PipelineExecutionError(ReproducibilityError):
    """Raised after a wrapped experiment script exits unsuccessfully."""


@dataclass(frozen=True)
class DeviceSelection:
    requested: str
    selected: str
    reason: str
    fallback_used: bool
    canonical_backend: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "selected": self.selected,
            "reason": self.reason,
            "fallback_used": self.fallback_used,
            "canonical_backend": self.canonical_backend,
        }


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def write_json(path: pathlib.Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(payload))


def load_json(path: pathlib.Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ReproducibilityError(f"Expected a JSON object: {path}")
    return payload


def write_subset_csv(path: pathlib.Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUBSET_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in SUBSET_FIELDS})


def read_csv_rows(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _is_relative_to(path: pathlib.Path, root: pathlib.Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _safe_join(root: pathlib.Path, relative_path: str) -> pathlib.Path:
    candidate = (root / pathlib.PurePosixPath(relative_path)).resolve()
    root_resolved = root.resolve()
    if candidate != root_resolved and not _is_relative_to(candidate, root_resolved):
        raise ReproducibilityError(f"Path escapes the dataset root: {relative_path}")
    return candidate


def _command_path(path: pathlib.Path) -> str:
    """Return a usable cwd-relative path without embedding a local account path."""

    return pathlib.Path(os.path.relpath(path.resolve(), REPO_ROOT.resolve())).as_posix()


def _run_relative(path: pathlib.Path, run_dir: pathlib.Path) -> str:
    resolved = path.resolve()
    root = run_dir.resolve()
    if not _is_relative_to(resolved, root):
        raise ReproducibilityError(f"Output escaped the run directory: {path}")
    return resolved.relative_to(root).as_posix()


def _require_empty_output(path: pathlib.Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise ReproducibilityError(
            f"Output directory must be absent or empty to avoid mixing runs: {path}"
        )
    path.mkdir(parents=True, exist_ok=True)


def load_paper_config(config_path: pathlib.Path = PAPER_CONFIG) -> dict[str, Any]:
    config = load_json(config_path)
    if config.get("schema_version") != "hpat-paper-config-v1":
        raise ReproducibilityError("paper_v1 config has an unsupported schema_version")
    repro = config.get("reproducibility")
    if not isinstance(repro, dict):
        raise ReproducibilityError("paper_v1 config is missing reproducibility settings")
    return config


def _canonical_source_row(
    row: Mapping[str, Any], dataset_root: pathlib.Path, *, verify_declared_hash: bool = True
) -> dict[str, Any]:
    relative_path = str(row.get("path") or row.get("image_path") or row.get("filename") or "")
    if not relative_path or pathlib.PurePath(relative_path).is_absolute():
        raise ReproducibilityError("Each dataset row must contain a relative image path")
    image_path = _safe_join(dataset_root, relative_path)
    if not image_path.is_file():
        raise ReproducibilityError(f"Dataset image is missing: {relative_path}")
    actual_hash = sha256_file(image_path)
    declared_hash = str(row.get("image_sha256") or row.get("sha256") or "")
    if verify_declared_hash and declared_hash and declared_hash.lower() != actual_hash:
        raise ReproducibilityError(f"Image SHA-256 mismatch: {relative_path}")
    synset = str(row.get("synset") or image_path.parent.name)
    label = row.get("label", "")
    if label in (None, ""):
        raise ReproducibilityError(f"Dataset row has no label: {relative_path}")
    return {
        "path": pathlib.PurePosixPath(relative_path).as_posix(),
        "label": int(label),
        "synset": synset,
        "class_name": str(row.get("class_name") or row.get("class") or ""),
        "image_sha256": actual_hash,
        "archive_sha256": str(row.get("archive_sha256") or ""),
    }


def source_rows_from_csv(dataset_root: pathlib.Path, source_csv: pathlib.Path) -> list[dict[str, Any]]:
    rows = read_csv_rows(source_csv)
    if not rows:
        raise ReproducibilityError(f"Dataset ledger is empty: {source_csv}")
    return [_canonical_source_row(row, dataset_root) for row in rows]


def _prepare_synthetic_smoke_rows(data_root: pathlib.Path) -> list[dict[str, Any]]:
    """Create tiny deterministic images without redistributing third-party data."""

    rows: list[dict[str, Any]] = []
    colors = [(220, 40, 40), (40, 180, 80), (40, 80, 220)]
    for index, color in enumerate(colors):
        relative_path = pathlib.PurePosixPath(f"synthetic/class_{index}/sample_{index}.ppm")
        image_path = _safe_join(data_root, relative_path.as_posix())
        image_path.parent.mkdir(parents=True, exist_ok=True)
        # Portable pixmap keeps the smoke fixture standard-library-only while
        # remaining readable by Pillow/timm when a caller elects to load it.
        pixels = bytes(color) * (8 * 8)
        image_path.write_bytes(b"P6\n8 8\n255\n" + pixels)
        rows.append(
            {
                "path": relative_path.as_posix(),
                "label": index,
                "synset": f"smoke{index}",
                "class_name": f"synthetic-smoke-{index}",
                "image_sha256": sha256_file(image_path),
                "archive_sha256": "",
            }
        )
    return rows


def scan_imagenette_rows(dataset_root: pathlib.Path, config: Mapping[str, Any]) -> list[dict[str, Any]]:
    class_rows = config["reproducibility"]["dataset"]["classes"]
    class_by_synset = {str(row["synset"]): row for row in class_rows}
    candidates = [
        dataset_root / "imagenette2-160" / "val",
        dataset_root / "val",
        dataset_root,
    ]
    val_dir = next((path for path in candidates if all((path / synset).is_dir() for synset in class_by_synset)), None)
    if val_dir is None:
        raise ReproducibilityError("Could not locate all ten Imagenette validation class directories")
    rows: list[dict[str, Any]] = []
    for synset in sorted(class_by_synset):
        info = class_by_synset[synset]
        for image_path in sorted((val_dir / synset).iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            relative_path = image_path.relative_to(dataset_root).as_posix()
            rows.append(
                {
                    "path": relative_path,
                    "label": int(info["label"]),
                    "synset": synset,
                    "class_name": str(info["class_name"]),
                    "image_sha256": sha256_file(image_path),
                    "archive_sha256": "",
                }
            )
    return rows


def stratified_sample(
    rows: Sequence[Mapping[str, Any]],
    *,
    total: int = PAPER_SAMPLE_COUNT,
    seed: int = PAPER_SAMPLING_SEED,
    expected_synsets: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Select the canonical fixed subset with one independently seeded draw per class.

    For ten classes and 1024 samples this yields 102 samples per class plus one
    additional sample for the first four lexicographically sorted synsets.
    Sampling is without replacement; output rows are sorted for byte stability.
    """

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for raw in rows:
        row = dict(raw)
        synset = str(row.get("synset") or "")
        if not synset:
            raise ReproducibilityError("Every sampling row must include a synset")
        grouped[synset].append(row)
    synsets = sorted(expected_synsets if expected_synsets is not None else grouped)
    if not synsets:
        raise ReproducibilityError("Cannot sample from an empty dataset")
    if set(grouped) != set(synsets):
        missing = sorted(set(synsets) - set(grouped))
        extra = sorted(set(grouped) - set(synsets))
        raise ReproducibilityError(f"Dataset class mismatch; missing={missing}, extra={extra}")
    base, remainder = divmod(total, len(synsets))
    selected: list[dict[str, Any]] = []
    for class_index, synset in enumerate(synsets):
        required = base + (1 if class_index < remainder else 0)
        candidates = sorted(grouped[synset], key=lambda row: str(row.get("path", "")))
        unique_paths = {str(row.get("path", "")) for row in candidates}
        if len(unique_paths) != len(candidates):
            raise ReproducibilityError(f"Duplicate image paths in class {synset}")
        if len(candidates) < required:
            raise ReproducibilityError(
                f"Class {synset} has {len(candidates)} samples but {required} are required"
            )
        # The protocol intentionally resets the same seed for every class.
        draw = random.Random(seed).sample(candidates, required)
        selected.extend(sorted(draw, key=lambda row: str(row.get("path", ""))))
    selected.sort(key=lambda row: (str(row.get("synset", "")), str(row.get("path", ""))))
    return selected


def subset_distribution(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(row["synset"]) for row in rows).items()))


def subset_content_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    payload = "".join(
        f"{row['path']}\0{row['label']}\0{row['synset']}\0{row['image_sha256']}\n"
        for row in rows
    ).encode("utf-8")
    return sha256_bytes(payload)


def _download(url: str, destination: pathlib.Path) -> pathlib.Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme in {"", "file"}:
        source = pathlib.Path(urllib.request.url2pathname(parsed.path) if parsed.scheme == "file" else url)
        if not source.is_file():
            raise ReproducibilityError(f"Download source does not exist: {url}")
        shutil.copyfile(source, destination)
        return destination
    request = urllib.request.Request(url, headers={"User-Agent": "hpat-artifact/1.0"})
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def _safe_extract_tar(archive_path: pathlib.Path, destination: pathlib.Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if target != destination_resolved and not _is_relative_to(target, destination_resolved):
                raise ReproducibilityError(f"Unsafe archive member: {member.name}")
            if member.issym() or member.islnk():
                raise ReproducibilityError(f"Links are not accepted in the dataset archive: {member.name}")
        archive.extractall(destination)


def _materialize_selected_images(
    rows: Sequence[Mapping[str, Any]], source_root: pathlib.Path, target_root: pathlib.Path
) -> list[dict[str, Any]]:
    materialized: list[dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        relative_path = str(row["path"])
        source = _safe_join(source_root, relative_path)
        target = _safe_join(target_root, relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha256_file(target) != row["image_sha256"]:
            raise ReproducibilityError(f"Copied image hash changed: {relative_path}")
        materialized.append(row)
    return materialized


def _weight_cache_repo_name(repo_id: str) -> str:
    return "models--" + repo_id.replace("/", "--")


def _weight_download_url(record: Mapping[str, Any]) -> str:
    repo_id = urllib.parse.quote(str(record["repo_id"]), safe="/")
    revision = urllib.parse.quote(str(record["revision"]), safe="")
    filename = urllib.parse.quote(str(record["filename"]), safe="/")
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"


def _prepare_weight_cache(output_dir: pathlib.Path, record: Mapping[str, Any]) -> dict[str, Any]:
    expected_hash = str(record["sha256"])
    repo_name = _weight_cache_repo_name(str(record["repo_id"]))
    cache_repo = output_dir / "hf_home" / "hub" / repo_name
    blob = cache_repo / "blobs" / expected_hash
    global_blob = pathlib.Path.home() / ".cache" / "huggingface" / "hub" / repo_name / "blobs" / expected_hash
    if not blob.exists():
        blob.parent.mkdir(parents=True, exist_ok=True)
        if global_blob.is_file() and sha256_file(global_blob) == expected_hash:
            shutil.copyfile(global_blob, blob)
        else:
            _download(_weight_download_url(record), blob)
    actual_hash = sha256_file(blob)
    if actual_hash != expected_hash:
        raise ReproducibilityError(f"Weight SHA-256 mismatch for {record['model']}")
    snapshot_file = cache_repo / "snapshots" / str(record["revision"]) / str(record["filename"])
    snapshot_file.parent.mkdir(parents=True, exist_ok=True)
    if not snapshot_file.exists():
        relative_blob = os.path.relpath(blob, snapshot_file.parent)
        try:
            snapshot_file.symlink_to(relative_blob)
        except OSError:
            shutil.copyfile(blob, snapshot_file)
    refs_main = cache_repo / "refs" / "main"
    refs_main.parent.mkdir(parents=True, exist_ok=True)
    # huggingface_hub treats the ref file as an exact commit identifier; a
    # trailing newline is interpreted as part of the revision and corrupts
    # offline cache lookup.
    refs_main.write_text(str(record["revision"]), encoding="utf-8", newline="\n")
    return {
        "model": record["model"],
        "repo_id": record["repo_id"],
        "revision": record["revision"],
        "filename": record["filename"],
        "sha256": expected_hash,
        "license": record.get("license", ""),
        "cache_path": snapshot_file.relative_to(output_dir).as_posix(),
        "verified": True,
    }


def _archive_hash_from_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    hashes = {str(row.get("archive_sha256") or "") for row in rows}
    hashes.discard("")
    if len(hashes) > 1:
        raise ReproducibilityError("Dataset rows disagree on the source archive SHA-256")
    return next(iter(hashes), "")


def prepare_data(
    *,
    profile: str,
    output_dir: pathlib.Path,
    config_path: pathlib.Path = PAPER_CONFIG,
    dataset_root: pathlib.Path | None = None,
    archive_url: str | None = None,
    download_weights: bool | None = None,
) -> dict[str, Any]:
    """Prepare a hash-locked dataset subset and pinned timm weight cache."""

    if profile not in {"paper", "smoke"}:
        raise ReproducibilityError(f"Unsupported profile: {profile}")
    output_dir = output_dir.resolve()
    _require_empty_output(output_dir)
    config = load_paper_config(config_path)
    config_hash = sha256_file(config_path)
    data_root = output_dir / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    if profile == "smoke":
        selected = _prepare_synthetic_smoke_rows(data_root)
        archive_hash = ""
    else:
        dataset_cfg = config["reproducibility"]["dataset"]
        expected_archive_hash = str(dataset_cfg["archive_sha256"])
        if dataset_root is None:
            archive_url = archive_url or str(dataset_cfg["archive_url"])
            archive_path = output_dir / "downloads" / "imagenette2-160.tgz"
            _download(archive_url, archive_path)
            actual_archive_hash = sha256_file(archive_path)
            if actual_archive_hash != expected_archive_hash:
                raise ReproducibilityError(
                    f"Imagenette archive SHA-256 mismatch: expected {expected_archive_hash}, got {actual_archive_hash}"
                )
            _safe_extract_tar(archive_path, data_root)
            source_root = data_root
            source_rows = scan_imagenette_rows(source_root, config)
            archive_hash = actual_archive_hash
        else:
            source_root = dataset_root.resolve()
            source_csv = source_root / "fixed_subset.csv"
            source_rows = (
                source_rows_from_csv(source_root, source_csv)
                if source_csv.is_file()
                else scan_imagenette_rows(source_root, config)
            )
            archive_hash = _archive_hash_from_rows(source_rows)
        expected_synsets = [str(row["synset"]) for row in dataset_cfg["classes"]]
        selected = stratified_sample(
            source_rows,
            total=int(dataset_cfg["sample_count"]),
            seed=int(dataset_cfg["sampling_seed"]),
            expected_synsets=expected_synsets,
        )
        if source_root.resolve() != data_root.resolve():
            selected = _materialize_selected_images(selected, source_root, data_root)
        if archive_hash and archive_hash != expected_archive_hash:
            raise ReproducibilityError(
                f"Dataset ledger archive SHA-256 mismatch: expected {expected_archive_hash}, got {archive_hash}"
            )

    subset_path = output_dir / "subset.csv"
    write_subset_csv(subset_path, selected)
    selected_rows = read_csv_rows(subset_path)
    weights: list[dict[str, Any]] = []
    should_download_weights = profile == "paper" if download_weights is None else download_weights
    if should_download_weights:
        for record in config["reproducibility"]["weights"]:
            weights.append(_prepare_weight_cache(output_dir, record))

    distribution = subset_distribution(selected_rows)
    manifest = {
        "schema_version": PREPARED_SCHEMA_VERSION,
        "created_utc": utc_now(),
        "profile": profile,
        "status": "ready" if profile == "paper" else "smoke_ready",
        "config": {"path": "experiments/config/paper_v1.json", "sha256": config_hash},
        "dataset": {
            "name": (
                config["reproducibility"]["dataset"]["name"]
                if profile == "paper"
                else "three generated synthetic smoke fixtures"
            ),
            "dataset_root": "data",
            "subset_file": "subset.csv",
            "subset_sha256": sha256_file(subset_path),
            "content_sha256": subset_content_sha256(selected_rows),
            "sample_count": len(selected_rows),
            "class_count": len(distribution),
            "class_distribution": distribution,
            "sampling_seed": PAPER_SAMPLING_SEED if profile == "paper" else None,
            "archive_url": (
                config["reproducibility"]["dataset"]["archive_url"] if profile == "paper" else ""
            ),
            "archive_sha256": archive_hash,
            "archive_sha256_verified": bool(
                profile == "paper"
                and archive_hash == config["reproducibility"]["dataset"]["archive_sha256"]
            ),
            "images_redistributable": profile == "smoke",
        },
        "weights": weights,
        "weights_redistributable": False,
        "claim_boundary": CLAIM_BOUNDARY,
    }
    write_json(output_dir / "prepared_manifest.json", manifest)
    return manifest


def validate_prepared_data(
    prepared_dir: pathlib.Path,
    *,
    expected_profile: str = "paper",
    config_path: pathlib.Path = PAPER_CONFIG,
) -> dict[str, Any]:
    """Validate prepared inputs and return resolved, non-serialized runtime paths."""

    prepared_dir = prepared_dir.resolve()
    manifest_path = prepared_dir / "prepared_manifest.json"
    if not manifest_path.is_file():
        raise ReproducibilityError(f"Prepared-data manifest is missing: {manifest_path}")
    manifest = load_json(manifest_path)
    if manifest.get("schema_version") != PREPARED_SCHEMA_VERSION:
        raise ReproducibilityError("Prepared-data manifest has an unsupported schema")
    if manifest.get("profile") != expected_profile:
        raise ReproducibilityError(
            f"Prepared-data profile is {manifest.get('profile')!r}, expected {expected_profile!r}"
        )
    config = load_paper_config(config_path)
    if manifest.get("config", {}).get("sha256") != sha256_file(config_path):
        raise ReproducibilityError("Prepared data was generated from a different paper_v1 config")
    dataset = manifest.get("dataset")
    if not isinstance(dataset, dict):
        raise ReproducibilityError("Prepared-data manifest is missing dataset metadata")
    dataset_root = _safe_join(prepared_dir, str(dataset.get("dataset_root", "")))
    subset_path = _safe_join(prepared_dir, str(dataset.get("subset_file", "")))
    if not subset_path.is_file() or sha256_file(subset_path) != dataset.get("subset_sha256"):
        raise ReproducibilityError("Prepared subset CSV is missing or has a SHA-256 mismatch")
    rows = read_csv_rows(subset_path)
    for row in rows:
        _canonical_source_row(row, dataset_root)
    distribution = subset_distribution(rows)
    if len(rows) != int(dataset.get("sample_count", -1)):
        raise ReproducibilityError("Prepared subset sample count does not match its manifest")
    if distribution != {str(k): int(v) for k, v in dataset.get("class_distribution", {}).items()}:
        raise ReproducibilityError("Prepared subset class distribution does not match its manifest")
    if subset_content_sha256(rows) != dataset.get("content_sha256"):
        raise ReproducibilityError("Prepared subset content digest does not match its manifest")

    if expected_profile == "paper":
        dataset_cfg = config["reproducibility"]["dataset"]
        synsets = sorted(str(row["synset"]) for row in dataset_cfg["classes"])
        expected_distribution = {
            synset: 102 + (1 if index < 4 else 0) for index, synset in enumerate(synsets)
        }
        if len(rows) != PAPER_SAMPLE_COUNT or distribution != expected_distribution:
            raise ReproducibilityError("Prepared paper subset is not the canonical 10-class/1024 protocol")
        if dataset.get("sampling_seed") != PAPER_SAMPLING_SEED:
            raise ReproducibilityError("Prepared paper subset uses the wrong sampling seed")
        if dataset.get("archive_sha256") != dataset_cfg["archive_sha256"]:
            raise ReproducibilityError("Prepared paper subset does not record the pinned archive hash")
        expected_weights = {record["model"]: record for record in config["reproducibility"]["weights"]}
        actual_weights = {record.get("model"): record for record in manifest.get("weights", [])}
        if set(actual_weights) != set(expected_weights):
            raise ReproducibilityError("Prepared paper inputs do not contain every pinned model weight")
        for model, expected in expected_weights.items():
            actual = actual_weights[model]
            if any(actual.get(key) != expected.get(key) for key in ["repo_id", "revision", "filename", "sha256"]):
                raise ReproducibilityError(f"Pinned weight metadata mismatch for {model}")
            weight_path = _safe_join(prepared_dir, str(actual.get("cache_path", "")))
            if not weight_path.is_file() or sha256_file(weight_path) != expected["sha256"]:
                raise ReproducibilityError(f"Pinned weight file is missing or invalid for {model}")

    runtime = dict(manifest)
    runtime["_prepared_dir"] = prepared_dir
    runtime["_dataset_root"] = dataset_root
    runtime["_subset_path"] = subset_path
    return runtime


def _mps_available(torch_module: Any) -> tuple[bool, str]:
    try:
        built = bool(torch_module.backends.mps.is_built())
        available = bool(torch_module.backends.mps.is_available())
    except (AttributeError, RuntimeError) as exc:
        return False, f"MPS probe failed: {exc}"
    if not built:
        return False, "torch was not built with MPS support"
    if not available:
        return False, "torch MPS is built but unavailable at runtime"
    return True, "MPS is built and available"


def _cuda_available(torch_module: Any) -> tuple[bool, str]:
    try:
        available = bool(torch_module.cuda.is_available())
    except (AttributeError, RuntimeError) as exc:
        return False, f"CUDA probe failed: {exc}"
    return (True, "CUDA is available") if available else (False, "CUDA is unavailable")


def resolve_device(
    requested: str,
    *,
    profile: str,
    torch_module: Any | None = None,
) -> DeviceSelection:
    """Resolve a backend without ever converting an explicit accelerator request to CPU."""

    if requested not in {"auto", "cpu", "mps", "cuda"}:
        raise ReproducibilityError(f"Unsupported device: {requested}")
    if profile not in {"paper", "smoke"}:
        raise ReproducibilityError(f"Unsupported profile: {profile}")
    if profile == "smoke":
        if requested not in {"auto", "cpu"}:
            raise ReproducibilityError("The smoke profile is intentionally CPU-only")
        return DeviceSelection(
            requested=requested,
            selected="cpu",
            reason="smoke profile requires explicit CPU execution",
            fallback_used=False,
            canonical_backend=False,
        )
    if torch_module is None:
        try:
            import torch as torch_module  # type: ignore[no-redef]
        except ImportError as exc:
            raise ReproducibilityError("Paper runs require the torch ML dependency") from exc
    mps_ok, mps_reason = _mps_available(torch_module)
    cuda_ok, cuda_reason = _cuda_available(torch_module)
    if requested == "mps":
        if not mps_ok:
            raise ReproducibilityError(f"Requested MPS but it is unavailable: {mps_reason}")
        return DeviceSelection("mps", "mps", "MPS explicitly requested and verified", False, True)
    if requested == "cuda":
        if not cuda_ok:
            raise ReproducibilityError(f"Requested CUDA but it is unavailable: {cuda_reason}")
        return DeviceSelection("cuda", "cuda", "CUDA explicitly requested and verified", False, False)
    if requested == "cpu":
        return DeviceSelection(
            "cpu",
            "cpu",
            "CPU explicitly requested; paper output is comparison-only",
            False,
            False,
        )
    if mps_ok:
        return DeviceSelection("auto", "mps", "auto selected verified MPS", False, True)
    if cuda_ok:
        return DeviceSelection(
            "auto",
            "cuda",
            f"auto selected CUDA because MPS was unavailable ({mps_reason})",
            False,
            False,
        )
    raise ReproducibilityError(
        "Paper auto-device found no accelerator and will not silently fall back to CPU; "
        f"MPS: {mps_reason}; CUDA: {cuda_reason}. Use --device cpu explicitly for a comparison-only run."
    )


def _git_commit() -> str:
    process = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    commit = process.stdout.strip()
    return commit if process.returncode == 0 and re.fullmatch(r"[0-9a-fA-F]{40}", commit) else "unavailable"


def _package_versions(names: Iterable[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _output_records(run_dir: pathlib.Path) -> list[dict[str, Any]]:
    excluded_names = {
        "repro_manifest.json",
        "verification_report.json",
        "reference_comparison_report.json",
    }
    records: list[dict[str, Any]] = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.name in excluded_names:
            continue
        relative = path.relative_to(run_dir).as_posix()
        if relative.startswith("logs/"):
            continue
        records.append({"path": relative, "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return records


def canonical_output_record(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build the stable digest used to compare scientific run outputs.

    Only canonical CSV and NPZ outputs participate. Per-sample floating-point
    confidence details remain integrity-checked, but are intentionally excluded
    from the cross-run digest because sub-decision MPS values may vary slightly.
    """
    noncanonical_paths = {"raw/nonideality_prediction_topk_margin.csv"}
    excluded = [
        {
            **dict(record),
            "reason": (
                "Non-paper-facing per-sample confidence/margin float detail; MPS perturbed-forward values "
                "can vary below the categorical decision granularity. Integrity remains covered by outputs[]."
            ),
        }
        for record in records
        if str(record.get("path")) in noncanonical_paths
    ]
    scientific = [
        dict(record)
        for record in records
        if pathlib.PurePosixPath(str(record["path"])).suffix.lower() in {".csv", ".npz"}
        and str(record["path"]) not in noncanonical_paths
    ]
    payload = "".join(
        f"{record['path']}\0{record['sha256']}\0{record['bytes']}\n" for record in scientific
    ).encode("utf-8")
    return {
        "algorithm": (
            "sha256(path\\0sha256\\0bytes\\n for sorted canonical CSV/NPZ outputs; explicitly excludes "
            "non-paper-facing MPS confidence/margin float detail while full output integrity remains hashed)"
        ),
        "sha256": sha256_bytes(payload),
        "files": scientific,
        "excluded_diagnostics": excluded,
    }


def _canonical_output_record(
    _run_dir: pathlib.Path, records: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Backward-compatible wrapper for the original private helper."""

    return canonical_output_record(records)


def _script_command(
    script_name: str,
    arguments: Sequence[str],
    *,
    use_caffeinate: bool,
) -> tuple[list[str], list[str]]:
    executable = pathlib.Path(sys.executable)
    actual = [str(executable), str(SCRIPTS_DIR / script_name), *arguments]
    recorded = [executable.name, f"experiments/scripts/{script_name}", *arguments]
    if use_caffeinate:
        actual = ["caffeinate", "-dimsu", *actual]
        recorded = ["caffeinate", "-dimsu", *recorded]
    return actual, recorded


def _run_experiment_script(
    *,
    script_name: str,
    arguments: Sequence[str],
    run_dir: pathlib.Path,
    environment: Mapping[str, str],
    use_caffeinate: bool,
    caffeinate_recorded: bool | None = None,
    caffeinate_mode: str = "none",
) -> dict[str, Any]:
    actual, recorded = _script_command(script_name, arguments, use_caffeinate=use_caffeinate)
    process = subprocess.run(
        actual,
        cwd=REPO_ROOT,
        env=dict(environment),
        text=True,
        capture_output=True,
        check=False,
    )
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stem = pathlib.Path(script_name).stem
    stdout_log = logs_dir / f"{stem}.stdout.log"
    stderr_log = logs_dir / f"{stem}.stderr.log"
    stdout_log.write_text(process.stdout, encoding="utf-8", newline="\n")
    stderr_log.write_text(process.stderr, encoding="utf-8", newline="\n")
    record = {
        "script": f"experiments/scripts/{script_name}",
        "command": recorded,
        "returncode": process.returncode,
        "stdout_log": stdout_log.relative_to(run_dir).as_posix(),
        "stderr_log": stderr_log.relative_to(run_dir).as_posix(),
        "caffeinate_used": use_caffeinate if caffeinate_recorded is None else caffeinate_recorded,
        "caffeinate_mode": caffeinate_mode,
    }
    if process.returncode != 0:
        tail = process.stderr.strip().splitlines()[-1] if process.stderr.strip() else "no stderr"
        raise PipelineExecutionError(f"{script_name} failed with exit code {process.returncode}: {tail}")
    return record


def _paper_promotion_checks(manifest: Mapping[str, Any], selected_device: str) -> dict[str, bool]:
    dataset = manifest.get("dataset") if isinstance(manifest.get("dataset"), dict) else {}
    return {
        "sample_count_1024": dataset.get("sample_count") == PAPER_SAMPLE_COUNT,
        "label_count_1024": dataset.get("label_count") == PAPER_SAMPLE_COUNT,
        "five_repeat_seeds": manifest.get("repeat_seeds") == PAPER_REPEAT_SEEDS,
        "four_required_effects": set(manifest.get("selected_effects", []))
        == {
            "gaussian_pd_tia_noise",
            "wdm_adjacent_crosstalk",
            "mrr_variation",
            "thermal_drift",
        },
        "reasonable_max_boundary": manifest.get("injection_boundary") == "reasonable-max",
        "pretrained_weights": manifest.get("pretrained") is True,
        "selected_device_recorded": dataset.get("device") == selected_device,
    }


def _promote_nonideality_manifest(path: pathlib.Path, selected_device: str) -> dict[str, Any]:
    manifest = load_json(path)
    checks = _paper_promotion_checks(manifest, selected_device)
    if not all(checks.values()):
        failed = ", ".join(key for key, passed in checks.items() if not passed)
        raise ReproducibilityError(f"Paper non-ideality promotion checks failed: {failed}")
    manifest["runner_status_before_promotion"] = manifest.get("status")
    manifest["status"] = PAPER_ARTIFACT_STATUS
    manifest["evidence_tier"] = PAPER_EVIDENCE_TIER
    manifest["claim_eligible_for_local_modelled_diagnostic"] = True
    manifest["claim_eligible_for_silicon_or_edge_claims"] = False
    manifest["paper_promotion_checks"] = checks
    manifest["claim_boundary"] = CLAIM_BOUNDARY
    manifest["promotion_note"] = (
        "Eligible with limitations for the fixed 1024-sample, five-seed local/modelled diagnostic only. "
        "The reasonable-max boundary remains a mapping scenario, not measured HPAT execution, silicon "
        "validation, calibrated energy, or edge/mobile deployment evidence."
    )
    write_json(path, manifest)
    return manifest


def _base_repro_manifest(
    *,
    profile: str,
    run_dir: pathlib.Path,
    config_path: pathlib.Path,
    device: DeviceSelection,
    commands: Sequence[Mapping[str, Any]],
    status: str,
    error: str = "",
    prepared: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    config = load_paper_config(config_path)
    repro = config["reproducibility"]
    artifact_status = (
        PAPER_ARTIFACT_STATUS
        if profile == "paper" and device.canonical_backend and status == "completed"
        else ("comparison_only" if profile == "paper" and status == "completed" else "smoke")
    )
    data_record: dict[str, Any]
    weight_records: list[dict[str, Any]]
    if prepared is not None:
        dataset = prepared["dataset"]
        data_record = {
            "name": dataset["name"],
            "subset_file": "inputs/subset.csv",
            "subset_sha256": dataset["subset_sha256"],
            "content_sha256": dataset["content_sha256"],
            "archive_url": dataset.get("archive_url", ""),
            "archive_sha256": dataset.get("archive_sha256", ""),
            "sample_count": dataset["sample_count"],
            "class_count": dataset["class_count"],
            "class_distribution": dataset["class_distribution"],
            "sampling_seed": dataset.get("sampling_seed"),
            "data_and_weights_not_redistributed": True,
        }
        weight_records = [
            {
                key: record.get(key)
                for key in ["model", "repo_id", "revision", "filename", "sha256", "license", "verified"]
            }
            for record in prepared.get("weights", [])
        ]
    else:
        fixture = TEST_FIXTURES_DIR / "trace_operator_activity.csv"
        data_record = {
            "name": "repository smoke fixtures",
            "sample_count": 0,
            "fixture": "experiments/tests/fixtures/trace_operator_activity.csv",
            "fixture_sha256": sha256_file(fixture),
        }
        weight_records = []

    output_records = _output_records(run_dir)
    return {
        "schema_version": REPRO_MANIFEST_SCHEMA_VERSION,
        "created_utc": utc_now(),
        "profile": profile,
        "run_status": status,
        "error": error,
        "artifact_status": artifact_status,
        "git": {"commit": _git_commit()},
        "config": {
            "path": "config_snapshot.json",
            "sha256": sha256_file(run_dir / "config_snapshot.json"),
            "source_path": "experiments/config/paper_v1.json",
            "source_sha256": sha256_file(config_path),
            "schema_version": config["schema_version"],
        },
        "data": data_record,
        "weights": weight_records,
        "backend": device.as_dict(),
        "runtime": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "os": platform.system(),
            "os_release": platform.release(),
            "machine": platform.machine(),
            "packages": _package_versions(["torch", "timm", "numpy", "Pillow"]),
        },
        "randomness": {
            "sampling_seed": PAPER_SAMPLING_SEED if profile == "paper" else None,
            "experiment_seed": int(config["seed"]),
            "repeat_seeds": list(config["repeat_seeds"]) if profile == "paper" else [int(config["seed"])],
        },
        "numeric": {
            "precision": config["precision"],
            "dtype": repro["dtype"],
            "warmup": repro["warmup"],
            "synchronization": repro["synchronization"].get(device.selected, "not required"),
            "broad_cpu_fallback_enabled": False,
        },
        "power_lease": {
            "caffeinate_used": any(bool(command.get("caffeinate_used")) for command in commands),
            "modes": sorted(
                {
                    str(command.get("caffeinate_mode", "none"))
                    for command in commands
                    if command.get("caffeinate_used")
                }
            ),
        },
        "mapping": repro["mapping"],
        "effects": list(repro["nonideality_run"]["effects"]) if profile == "paper" else [],
        "commands": list(commands),
        "outputs": output_records,
        "canonical_outputs": _canonical_output_record(run_dir, output_records),
        "evidence": {
            "tier": PAPER_EVIDENCE_TIER if profile == "paper" else "smoke",
            "claim_boundary": CLAIM_BOUNDARY,
            "local_apple_silicon_only": profile == "paper" and device.selected == "mps",
            "blocked_external_lanes": [
                {
                    "lane": "P0-E1",
                    "status": "blocked",
                    "reason": "No fabricated-silicon validation or calibrated silicon activity/energy package.",
                },
                {
                    "lane": "P0-E2",
                    "status": "blocked",
                    "reason": "No comparable author-measured HPAT edge/mobile deployment evidence.",
                },
            ],
        },
    }


def run_pipeline(
    *,
    profile: str,
    device_request: str,
    output_dir: pathlib.Path,
    config_path: pathlib.Path = PAPER_CONFIG,
    prepared_dir: pathlib.Path | None = None,
    use_caffeinate: bool | None = None,
) -> dict[str, Any]:
    """Run the smoke or canonical paper chain through existing experiment scripts."""

    if profile not in {"paper", "smoke"}:
        raise ReproducibilityError(f"Unsupported profile: {profile}")
    output_dir = output_dir.resolve()
    _require_empty_output(output_dir)
    config = load_paper_config(config_path)
    if profile == "paper" and platform.python_version() != config["reproducibility"]["python"]:
        raise ReproducibilityError(
            "Canonical runs require Python "
            f"{config['reproducibility']['python']}; current runtime is {platform.python_version()}"
        )
    shutil.copyfile(config_path, output_dir / "config_snapshot.json")
    (output_dir / "inputs").mkdir(parents=True, exist_ok=True)

    prepared: dict[str, Any] | None = None
    if profile == "paper":
        prepared = validate_prepared_data(
            (prepared_dir or DEFAULT_PREPARED_DIR), expected_profile="paper", config_path=config_path
        )
        shutil.copyfile(prepared["_subset_path"], output_dir / "inputs" / "subset.csv")
    device = resolve_device(device_request, profile=profile)

    outer_caffeinate = os.environ.get("HPAT_CAFFEINATE_USED", "").strip().lower() in {"1", "true", "yes"}
    if use_caffeinate is None:
        use_caffeinate = (
            profile == "paper"
            and sys.platform == "darwin"
            and shutil.which("caffeinate") is not None
            and not outer_caffeinate
        )
    if use_caffeinate and shutil.which("caffeinate") is None:
        raise ReproducibilityError("caffeinate was requested but is unavailable")
    caffeinate_protected = outer_caffeinate or bool(use_caffeinate)
    caffeinate_mode = "outer-wrapper" if outer_caffeinate else ("per-command" if use_caffeinate else "none")

    environment = dict(os.environ)
    environment["HPAT_WRITE_PROJECT_TABLES"] = "0"
    environment["PYTHONHASHSEED"] = str(config["seed"])
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(EXPERIMENTS_DIR / "src"), environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    environment.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
    if caffeinate_protected:
        environment["HPAT_CAFFEINATE_USED"] = "1"
    else:
        environment.pop("HPAT_CAFFEINATE_USED", None)
    if prepared is not None:
        environment["HF_HOME"] = str(prepared["_prepared_dir"] / "hf_home")
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"

    run_arg = _command_path(output_dir)
    config_arg = _command_path(output_dir / "config_snapshot.json")
    commands: list[dict[str, Any]] = []
    caught_error = ""
    try:
        if profile == "smoke":
            fixture_activity = _command_path(TEST_FIXTURES_DIR / "trace_operator_activity.csv")
            fixture_costs = _command_path(TEST_FIXTURES_DIR / "unit_costs_complete.json")
            commands.append(
                _run_experiment_script(
                    script_name="run_operator_mapping_closure.py",
                    arguments=["--output-dir", run_arg, "--config", config_arg, "--operator-activity-csv", fixture_activity],
                    run_dir=output_dir,
                    environment=environment,
                    use_caffeinate=False,
                    caffeinate_recorded=outer_caffeinate,
                    caffeinate_mode=caffeinate_mode,
                )
            )
            commands.append(
                _run_experiment_script(
                    script_name="run_e_local_trace_driven_activity.py",
                    arguments=[
                        "--output-dir",
                        run_arg,
                        "--config",
                        config_arg,
                        "--operator-activity-csv",
                        fixture_activity,
                        "--unit-costs",
                        fixture_costs,
                        "--mapping-scenario",
                        "reasonable_max",
                    ],
                    run_dir=output_dir,
                    environment=environment,
                    use_caffeinate=False,
                    caffeinate_recorded=outer_caffeinate,
                    caffeinate_mode=caffeinate_mode,
                )
            )
            commands.append(
                _run_experiment_script(
                    script_name="run_nonideality_accuracy_sweep.py",
                    arguments=["--output-dir", run_arg, "--config", config_arg, "--device", "cpu"],
                    run_dir=output_dir,
                    environment=environment,
                    use_caffeinate=False,
                    caffeinate_recorded=outer_caffeinate,
                    caffeinate_mode=caffeinate_mode,
                )
            )
        else:
            assert prepared is not None
            activity_csv = output_dir / "tables" / "mobilevit_operator_activity.csv"
            activity_arg = _command_path(activity_csv)
            commands.append(
                _run_experiment_script(
                    script_name="run_mobilevit_activity_trace.py",
                    arguments=[
                        "--output-dir",
                        run_arg,
                        "--config",
                        config_arg,
                        "--device",
                        device.selected,
                        "--precision",
                        str(config["precision"]),
                        "--project-write-policy",
                        "never",
                    ],
                    run_dir=output_dir,
                    environment=environment,
                    use_caffeinate=bool(use_caffeinate),
                    caffeinate_recorded=caffeinate_protected,
                    caffeinate_mode=caffeinate_mode,
                )
            )
            activity_manifest = load_json(output_dir / "mobilevit_activity_manifest.json")
            trace_meta = activity_manifest.get("trace_meta", {})
            if activity_manifest.get("status") != "ok" or trace_meta.get("backend") != device.selected:
                raise ReproducibilityError(
                    "Operator trace did not complete on the selected backend; proxy/fallback output is not accepted"
                )
            commands.append(
                _run_experiment_script(
                    script_name="run_operator_mapping_closure.py",
                    arguments=["--output-dir", run_arg, "--config", config_arg, "--operator-activity-csv", activity_arg],
                    run_dir=output_dir,
                    environment=environment,
                    use_caffeinate=False,
                    caffeinate_recorded=outer_caffeinate,
                    caffeinate_mode=caffeinate_mode,
                )
            )
            commands.append(
                _run_experiment_script(
                    script_name="run_e_local_trace_driven_activity.py",
                    arguments=[
                        "--output-dir",
                        run_arg,
                        "--config",
                        config_arg,
                        "--operator-activity-csv",
                        activity_arg,
                        "--unit-costs",
                        _command_path(EXPERIMENTS_DIR / "config" / "energy_unit_costs.yaml"),
                        "--mapping-scenario",
                        str(config["reproducibility"]["mapping"]["scenario"]),
                    ],
                    run_dir=output_dir,
                    environment=environment,
                    use_caffeinate=False,
                    caffeinate_recorded=outer_caffeinate,
                    caffeinate_mode=caffeinate_mode,
                )
            )
            nonideality = config["reproducibility"]["nonideality_run"]
            mapping = config["reproducibility"]["mapping"]
            commands.append(
                _run_experiment_script(
                    script_name="run_nonideality_accuracy_sweep.py",
                    arguments=[
                        "--output-dir",
                        run_arg,
                        "--config",
                        config_arg,
                        "--dataset-root",
                        _command_path(prepared["_dataset_root"]),
                        "--subset-file",
                        _command_path(prepared["_subset_path"]),
                        "--seed",
                        str(config["seed"]),
                        "--device",
                        device.selected,
                        "--pretrained",
                        "--model-variant",
                        str(nonideality["model_variant"]),
                        "--operator-activity-csv",
                        activity_arg,
                        "--injection-boundary",
                        str(mapping["injection_boundary"]),
                        "--min-boundary-coverage",
                        str(mapping["min_boundary_coverage"]),
                        "--batch-size",
                        str(nonideality["batch_size"]),
                        "--save-logits",
                        str(nonideality["save_logits"]),
                        "--save-prediction-detail",
                        str(nonideality["save_prediction_detail"]),
                        "--repeat-seeds",
                        ",".join(str(seed) for seed in config["repeat_seeds"]),
                        "--effects",
                        ",".join(str(effect) for effect in nonideality["effects"]),
                    ],
                    run_dir=output_dir,
                    environment=environment,
                    use_caffeinate=bool(use_caffeinate),
                    caffeinate_recorded=caffeinate_protected,
                    caffeinate_mode=caffeinate_mode,
                )
            )
            _promote_nonideality_manifest(
                output_dir / "nonideality_accuracy_sweep_manifest.json", device.selected
            )
            commands.append(
                _run_experiment_script(
                    script_name="summarize_paired_prediction_transitions.py",
                    arguments=[
                        "--input",
                        _command_path(output_dir / "raw" / "nonideality_prediction_topk_margin.csv"),
                        "--output",
                        _command_path(output_dir / "tables" / "nonideality_paired_transition_summary.csv"),
                    ],
                    run_dir=output_dir,
                    environment=environment,
                    use_caffeinate=False,
                    caffeinate_recorded=outer_caffeinate,
                    caffeinate_mode=caffeinate_mode,
                )
            )
            commands.append(
                _run_experiment_script(
                    script_name="run_evidence_strength_summary.py",
                    arguments=[
                        "--output-dir",
                        run_arg,
                        "--config",
                        config_arg,
                        "--energy-csv",
                        _command_path(
                            output_dir
                            / "tables"
                            / "hpat_energy_by_component_reasonable_max_mapping.csv"
                        ),
                    ],
                    run_dir=output_dir,
                    environment=environment,
                    use_caffeinate=False,
                    caffeinate_recorded=outer_caffeinate,
                    caffeinate_mode=caffeinate_mode,
                )
            )
    except (ReproducibilityError, OSError) as exc:
        caught_error = str(exc)

    status = "failed" if caught_error else "completed"
    manifest = _base_repro_manifest(
        profile=profile,
        run_dir=output_dir,
        config_path=config_path,
        device=device,
        commands=commands,
        status=status,
        error=caught_error,
        prepared=prepared,
    )
    write_json(output_dir / "repro_manifest.json", manifest)
    if caught_error:
        raise PipelineExecutionError(caught_error)
    return manifest


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


_ABSOLUTE_PATH_PATTERNS = [
    re.compile(b"/" + b"Users" + rb"/[A-Za-z0-9._-]+/"),
    re.compile(b"/" + b"home" + rb"/[A-Za-z0-9._-]+/"),
    re.compile(rb"[A-Za-z]:\\" + b"Users" + rb"\\[A-Za-z0-9._-]+\\"),
]
_FORBIDDEN_RELEASE_TOKENS = [
    b".research-resource.json",
    b"review_packets/",
    b"experiments/results/",
]


def _anonymous_scan(run_dir: pathlib.Path) -> list[str]:
    findings: list[str] = []
    for record in _output_records(run_dir):
        path = run_dir / record["path"]
        if path.suffix.lower() not in {".json", ".csv", ".md", ".txt", ".yaml", ".yml"}:
            continue
        payload = path.read_bytes()
        for pattern in _ABSOLUTE_PATH_PATTERNS:
            if pattern.search(payload):
                findings.append(f"{record['path']}: absolute local account path")
        for token in _FORBIDDEN_RELEASE_TOKENS:
            if token in payload:
                findings.append(f"{record['path']}: forbidden release reference {token.decode('ascii')}")
    return sorted(set(findings))


def _validate_repro_manifest_shape(manifest: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    required_top_level = {
        "schema_version",
        "profile",
        "run_status",
        "artifact_status",
        "git",
        "config",
        "data",
        "weights",
        "backend",
        "runtime",
        "randomness",
        "numeric",
        "mapping",
        "commands",
        "outputs",
        "canonical_outputs",
        "evidence",
    }
    missing = sorted(required_top_level - set(manifest))
    if missing:
        errors.append("missing manifest keys: " + ", ".join(missing))
    if manifest.get("schema_version") != REPRO_MANIFEST_SCHEMA_VERSION:
        errors.append("unsupported repro manifest schema_version")
    backend = manifest.get("backend")
    if not isinstance(backend, dict) or not {"requested", "selected", "reason", "fallback_used"}.issubset(backend):
        errors.append("backend record is incomplete")
    output_records = manifest.get("outputs")
    if not isinstance(output_records, list) or any(
        not isinstance(record, dict) or not {"path", "sha256", "bytes"}.issubset(record)
        for record in output_records
    ):
        errors.append("outputs must be a list of path/SHA-256/size records")
    return errors


def verify_run(run_dir: pathlib.Path) -> dict[str, Any]:
    """Verify hashes, isolation, schema, and canonical paper eligibility."""

    run_dir = run_dir.resolve()
    manifest_path = run_dir / "repro_manifest.json"
    if not manifest_path.is_file():
        raise ReproducibilityError(f"Run manifest is missing: {manifest_path}")
    manifest = load_json(manifest_path)
    checks: list[dict[str, Any]] = []
    shape_errors = _validate_repro_manifest_shape(manifest)
    checks.append(_check("manifest_schema", not shape_errors, "; ".join(shape_errors) or "schema complete"))

    config_path = run_dir / str(manifest.get("config", {}).get("path", ""))
    config_ok = config_path.is_file() and sha256_file(config_path) == manifest.get("config", {}).get("sha256")
    checks.append(_check("config_snapshot_sha256", config_ok, "config snapshot hash matches" if config_ok else "config snapshot missing or changed"))

    output_errors: list[str] = []
    recorded_paths: set[str] = set()
    for record in manifest.get("outputs", []):
        if not isinstance(record, dict):
            continue
        relative = str(record.get("path", ""))
        try:
            path = _safe_join(run_dir, relative)
        except ReproducibilityError as exc:
            output_errors.append(str(exc))
            continue
        recorded_paths.add(relative)
        if not path.is_file():
            output_errors.append(f"missing output: {relative}")
            continue
        if path.stat().st_size != record.get("bytes"):
            output_errors.append(f"size mismatch: {relative}")
        if sha256_file(path) != record.get("sha256"):
            output_errors.append(f"SHA-256 mismatch: {relative}")
    actual_paths = {record["path"] for record in _output_records(run_dir)}
    unrecorded = sorted(actual_paths - recorded_paths)
    if unrecorded:
        output_errors.append("unrecorded outputs: " + ", ".join(unrecorded))
    checks.append(_check("output_hashes", not output_errors, "; ".join(output_errors) or "all output hashes match"))
    expected_canonical = _canonical_output_record(run_dir, manifest.get("outputs", []))
    canonical_digest_ok = (
        manifest.get("canonical_outputs", {}).get("sha256") == expected_canonical["sha256"]
        and manifest.get("canonical_outputs", {}).get("files") == expected_canonical["files"]
        and manifest.get("canonical_outputs", {}).get("excluded_diagnostics")
        == expected_canonical["excluded_diagnostics"]
        and manifest.get("canonical_outputs", {}).get("algorithm") == expected_canonical["algorithm"]
    )
    checks.append(
        _check(
            "canonical_output_digest",
            canonical_digest_ok,
            "canonical scientific-output digest matches"
            if canonical_digest_ok
            else "canonical scientific-output digest is missing or changed",
        )
    )

    commands = manifest.get("commands", [])
    command_ok = bool(commands) and all(
        isinstance(command, dict) and command.get("returncode") == 0 for command in commands
    )
    checks.append(_check("subprocesses_succeeded", command_ok, "all wrapped scripts returned zero" if command_ok else "one or more wrapped scripts are missing or failed"))
    run_status_ok = manifest.get("run_status") == "completed" and not manifest.get("error")
    checks.append(_check("run_completed", run_status_ok, "run completed" if run_status_ok else str(manifest.get("error") or "run incomplete")))

    anonymity_findings = _anonymous_scan(run_dir)
    checks.append(_check("anonymous_paths", not anonymity_findings, "; ".join(anonymity_findings) or "no absolute identity paths or excluded-tree references"))

    profile = manifest.get("profile")
    canonical_checks: list[dict[str, Any]] = []
    if profile == "paper":
        backend = manifest.get("backend", {})
        locked_python = (
            load_json(config_path).get("reproducibility", {}).get("python") if config_ok else None
        )
        canonical_checks.extend(
            [
                _check(
                    "canonical_mps_backend",
                    backend.get("selected") == "mps" and backend.get("canonical_backend") is True,
                    f"selected backend: {backend.get('selected')}",
                ),
                _check(
                    "no_device_fallback",
                    backend.get("fallback_used") is False,
                    "no fallback recorded" if backend.get("fallback_used") is False else "fallback was recorded",
                ),
                _check(
                    "fixed_1024_samples",
                    manifest.get("data", {}).get("sample_count") == PAPER_SAMPLE_COUNT,
                    f"sample count: {manifest.get('data', {}).get('sample_count')}",
                ),
                _check(
                    "ten_classes",
                    manifest.get("data", {}).get("class_count") == PAPER_CLASS_COUNT,
                    f"class count: {manifest.get('data', {}).get('class_count')}",
                ),
                _check(
                    "five_repeat_seeds",
                    manifest.get("randomness", {}).get("repeat_seeds") == PAPER_REPEAT_SEEDS,
                    f"repeat seeds: {manifest.get('randomness', {}).get('repeat_seeds')}",
                ),
                _check(
                    "paper_artifact_status",
                    manifest.get("artifact_status") == PAPER_ARTIFACT_STATUS,
                    f"artifact status: {manifest.get('artifact_status')}",
                ),
                _check(
                    "locked_python_version",
                    manifest.get("runtime", {}).get("python") == locked_python,
                    f"runtime Python: {manifest.get('runtime', {}).get('python')}",
                ),
                _check(
                    "reasonable_max_mapping",
                    manifest.get("mapping", {}).get("scenario") == "reasonable_max"
                    and manifest.get("mapping", {}).get("injection_boundary") == "reasonable-max",
                    f"mapping: {manifest.get('mapping')}",
                ),
            ]
        )
        distribution = manifest.get("data", {}).get("class_distribution", {})
        ordered_counts = [int(distribution[key]) for key in sorted(distribution)] if isinstance(distribution, dict) else []
        canonical_checks.append(
            _check(
                "stratified_distribution",
                ordered_counts == [103, 103, 103, 103, 102, 102, 102, 102, 102, 102],
                f"class counts: {ordered_counts}",
            )
        )
        source_nonideality = run_dir / "nonideality_accuracy_sweep_manifest.json"
        promoted = load_json(source_nonideality) if source_nonideality.is_file() else {}
        canonical_checks.append(
            _check(
                "nonideality_promoted_with_limitations",
                promoted.get("status") == PAPER_ARTIFACT_STATUS
                and promoted.get("evidence_tier") == PAPER_EVIDENCE_TIER,
                f"nonideality status/tier: {promoted.get('status')}/{promoted.get('evidence_tier')}",
            )
        )
    checks.extend(canonical_checks)
    base_valid = all(check["passed"] for check in checks if check not in canonical_checks)
    release_ready = profile == "paper" and base_valid and all(check["passed"] for check in canonical_checks)
    report = {
        "schema_version": VERIFICATION_SCHEMA_VERSION,
        "run_manifest_sha256": sha256_file(manifest_path),
        "profile": profile,
        "valid": base_valid,
        "release_ready": release_ready,
        "checks": checks,
        "errors": [check["detail"] for check in checks if not check["passed"]],
    }
    return report


def write_verification_report(run_dir: pathlib.Path) -> dict[str, Any]:
    report = verify_run(run_dir)
    write_json(run_dir / "verification_report.json", report)
    return report


def _safe_archive_name(name: str) -> pathlib.PurePosixPath:
    """Validate an archive member name before using it as a logical path."""

    path = pathlib.PurePosixPath(name)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ReproducibilityError(f"Unsafe reference archive member: {name}")
    return path


def _reference_archive_payloads(
    reference: pathlib.Path,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Read a sanitized reference archive without extracting it to disk."""

    payloads: dict[str, bytes] = {}
    manifest_names: list[str] = []
    try:
        archive = tarfile.open(reference, mode="r:*")
    except (tarfile.TarError, OSError) as exc:
        raise ReproducibilityError(f"Could not read reference archive: {reference.name}") from exc
    with archive:
        regular_members = [member for member in archive.getmembers() if member.isfile()]
        unsafe = [member.name for member in archive.getmembers() if member.issym() or member.islnk()]
        if unsafe:
            raise ReproducibilityError("Reference archive contains links: " + ", ".join(unsafe))
        for member in regular_members:
            logical = _safe_archive_name(member.name)
            if logical.name == "repro_manifest.json":
                manifest_names.append(logical.as_posix())
        if len(manifest_names) != 1:
            raise ReproducibilityError(
                "Reference archive must contain exactly one repro_manifest.json"
            )
        manifest_name = manifest_names[0]
        root = pathlib.PurePosixPath(manifest_name).parent
        for member in regular_members:
            logical = _safe_archive_name(member.name)
            try:
                relative = logical.relative_to(root).as_posix()
            except ValueError as exc:
                raise ReproducibilityError(
                    f"Reference archive member is outside the package root: {member.name}"
                ) from exc
            if relative in payloads:
                raise ReproducibilityError(f"Duplicate reference archive member: {relative}")
            extracted = archive.extractfile(member)
            if extracted is None:
                raise ReproducibilityError(f"Could not read reference archive member: {relative}")
            payloads[relative] = extracted.read()
    try:
        manifest = json.loads(payloads["repro_manifest.json"].decode("utf-8"))
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReproducibilityError("Reference archive manifest is not valid UTF-8 JSON") from exc
    if not isinstance(manifest, dict):
        raise ReproducibilityError("Reference archive manifest must be a JSON object")
    return manifest, payloads


def _reference_directory_payloads(
    reference: pathlib.Path,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Read an extracted reference package using its manifest as the root."""

    candidates = sorted(reference.rglob("repro_manifest.json"))
    if len(candidates) != 1:
        raise ReproducibilityError(
            "Reference directory must contain exactly one repro_manifest.json"
        )
    root = candidates[0].parent
    payloads = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }
    manifest = load_json(candidates[0])
    return manifest, payloads


def _load_reference_manifest(reference: pathlib.Path) -> dict[str, Any]:
    """Load a reference manifest from JSON, a tar archive, or an extracted package."""

    reference = reference.resolve()
    if reference.is_dir():
        manifest, _ = _reference_directory_payloads(reference)
        return manifest
    if reference.suffix.lower() == ".json":
        return load_json(reference)
    manifest, _ = _reference_archive_payloads(reference)
    return manifest


def verify_reference_archive(reference: pathlib.Path) -> dict[str, Any]:
    """Verify that a sanitized Release archive is complete and self-consistent."""

    reference = reference.resolve()
    if reference.is_dir():
        manifest, payloads = _reference_directory_payloads(reference)
    elif reference.is_file() and reference.suffix.lower() != ".json":
        manifest, payloads = _reference_archive_payloads(reference)
    else:
        raise ReproducibilityError(
            "Reference verification requires a Release archive or its extracted directory"
        )

    checks: list[dict[str, Any]] = []
    shape_errors = _validate_repro_manifest_shape(manifest)
    checks.append(
        _check("manifest_schema", not shape_errors, "; ".join(shape_errors) or "schema complete")
    )

    output_errors: list[str] = []
    recorded_paths: set[str] = set()
    for record in manifest.get("outputs", []):
        if not isinstance(record, dict):
            continue
        relative = str(record.get("path", ""))
        try:
            logical = _safe_archive_name(relative).as_posix()
        except ReproducibilityError as exc:
            output_errors.append(str(exc))
            continue
        recorded_paths.add(logical)
        payload = payloads.get(logical)
        if payload is None:
            output_errors.append(f"missing output: {logical}")
            continue
        if len(payload) != record.get("bytes"):
            output_errors.append(f"size mismatch: {logical}")
        if sha256_bytes(payload) != record.get("sha256"):
            output_errors.append(f"SHA-256 mismatch: {logical}")
    actual_paths = set(payloads) - {"repro_manifest.json"}
    unrecorded = sorted(actual_paths - recorded_paths)
    missing_records = sorted(recorded_paths - actual_paths)
    if unrecorded:
        output_errors.append("unrecorded package files: " + ", ".join(unrecorded))
    if missing_records:
        output_errors.append("manifest-only package files: " + ", ".join(missing_records))
    checks.append(
        _check(
            "packaged_output_hashes",
            not output_errors,
            "; ".join(output_errors) or "all packaged output hashes match",
        )
    )

    expected_canonical = canonical_output_record(manifest.get("outputs", []))
    canonical_ok = manifest.get("canonical_outputs") == expected_canonical
    checks.append(
        _check(
            "packaged_canonical_digest",
            canonical_ok,
            "sanitized package digest matches"
            if canonical_ok
            else "sanitized package digest is missing or changed",
        )
    )
    comparison = manifest.get("reference_comparison")
    comparison_ok = (
        isinstance(comparison, dict)
        and comparison.get("schema_version") == REFERENCE_COMPARISON_SCHEMA_VERSION
        and isinstance(comparison.get("canonical_outputs"), dict)
        and bool(comparison["canonical_outputs"].get("sha256"))
    )
    checks.append(
        _check(
            "full_reference_digest",
            comparison_ok,
            "full canonical reference digest is present"
            if comparison_ok
            else "full canonical reference digest is missing",
        )
    )
    status = "Green" if all(check["passed"] for check in checks) else "Red"
    return {
        "schema_version": REFERENCE_VERIFICATION_SCHEMA_VERSION,
        "status": status,
        "reference": reference.name,
        "manifest_sha256": sha256_bytes(canonical_json_bytes(manifest)),
        "packaged_file_count": len(payloads),
        "checks": checks,
        "errors": [check["detail"] for check in checks if not check["passed"]],
    }


def compare_run_to_reference(run_dir: pathlib.Path, reference: pathlib.Path) -> dict[str, Any]:
    """Compare a verified full paper run with the immutable reference digest."""

    run_dir = run_dir.resolve()
    reference = reference.resolve()
    run_report = verify_run(run_dir)
    run_manifest = load_json(run_dir / "repro_manifest.json")
    reference_manifest = _load_reference_manifest(reference)
    comparison_record = reference_manifest.get("reference_comparison", {})
    expected_canonical = (
        comparison_record.get("canonical_outputs")
        if isinstance(comparison_record, dict)
        else None
    ) or reference_manifest.get("canonical_outputs", {})
    observed_canonical = run_manifest.get("canonical_outputs", {})

    expected_files = {
        str(record.get("path")): record
        for record in expected_canonical.get("files", [])
        if isinstance(record, dict)
    }
    observed_files = {
        str(record.get("path")): record
        for record in observed_canonical.get("files", [])
        if isinstance(record, dict)
    }
    file_differences: list[dict[str, Any]] = []
    for path in sorted(set(expected_files) | set(observed_files)):
        expected = expected_files.get(path)
        observed = observed_files.get(path)
        if expected != observed:
            file_differences.append(
                {
                    "path": path,
                    "expected": expected,
                    "observed": observed,
                }
            )

    reference_package_ok = True
    reference_package_detail = "reference manifest loaded"
    if not reference.is_file() or reference.suffix.lower() != ".json":
        package_report = verify_reference_archive(reference)
        reference_package_ok = package_report["status"] == "Green"
        reference_package_detail = (
            "reference package self-verifies"
            if reference_package_ok
            else "; ".join(package_report["errors"])
        )

    config_match = (
        run_manifest.get("config", {}).get("sha256")
        == reference_manifest.get("config", {}).get("sha256")
    )
    subset_match = (
        run_manifest.get("data", {}).get("subset_sha256")
        == reference_manifest.get("data", {}).get("subset_sha256")
    )
    canonical_match = (
        bool(expected_canonical.get("sha256"))
        and observed_canonical.get("sha256") == expected_canonical.get("sha256")
        and not file_differences
    )

    checks = [
        _check(
            "run_release_ready",
            bool(run_report.get("release_ready")),
            "full paper run passes all release gates"
            if run_report.get("release_ready")
            else "; ".join(run_report.get("errors", [])),
        ),
        _check("reference_package", reference_package_ok, reference_package_detail),
        _check(
            "profile",
            run_manifest.get("profile") == reference_manifest.get("profile") == "paper",
            f"run/reference profiles: {run_manifest.get('profile')}/{reference_manifest.get('profile')}",
        ),
        _check(
            "config_sha256",
            config_match,
            "config snapshots match" if config_match else "config snapshot hashes differ",
        ),
        _check(
            "subset_sha256",
            subset_match,
            "fixed sample subsets match" if subset_match else "fixed sample subset hashes differ",
        ),
        _check(
            "canonical_backend",
            run_manifest.get("backend", {}).get("selected") == "mps"
            and run_manifest.get("backend", {}).get("fallback_used") is False,
            "MPS selected with no fallback",
        ),
        _check(
            "canonical_output_digest",
            canonical_match,
            "canonical output digest and file inventory match"
            if canonical_match
            else (
                "canonical output digest differs; "
                f"{len(file_differences)} file inventory difference(s)"
            ),
        ),
    ]
    match = all(check["passed"] for check in checks)
    return {
        "schema_version": REFERENCE_COMPARISON_SCHEMA_VERSION,
        "status": "Green" if match else "Red",
        "match": match,
        "reference": reference.name,
        "reference_manifest_sha256": sha256_bytes(canonical_json_bytes(reference_manifest)),
        "expected_canonical_sha256": expected_canonical.get("sha256", ""),
        "observed_canonical_sha256": observed_canonical.get("sha256", ""),
        "checks": checks,
        "file_differences": file_differences,
        "errors": [check["detail"] for check in checks if not check["passed"]],
    }


def write_reference_comparison_report(
    run_dir: pathlib.Path, reference: pathlib.Path, output: pathlib.Path | None = None
) -> dict[str, Any]:
    """Compare a run and write the reviewer-facing machine-readable report."""

    report = compare_run_to_reference(run_dir, reference)
    write_json(output or (run_dir / "reference_comparison_report.json"), report)
    return report


def _reference_member(relative: str) -> bool:
    if relative in {"config_snapshot.json", "repro_manifest.json", "inputs/subset.csv"}:
        return True
    if relative.startswith("tables/"):
        return True
    if "/" not in relative and relative.endswith("_manifest.json"):
        return True
    return False


def _archive_member(relative: str) -> bool:
    if _reference_member(relative):
        return True
    if relative.startswith("raw/") and pathlib.PurePosixPath(relative).suffix.lower() in {
        ".csv",
        ".json",
    }:
        return True
    return False


def _deterministic_tar_gz(
    source_root: pathlib.Path,
    members: Sequence[str],
    destination: pathlib.Path,
    *,
    archive_root: str,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as raw_handle:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_handle, mtime=0) as gzip_handle:
            with tarfile.open(fileobj=gzip_handle, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for relative in sorted(members):
                    path = _safe_join(source_root, relative)
                    info = archive.gettarinfo(str(path), arcname=f"{archive_root}/{relative}")
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mtime = 0
                    info.mode = 0o644
                    with path.open("rb") as handle:
                        archive.addfile(info, handle)


def _write_sha256sums(output_dir: pathlib.Path, paths: Sequence[pathlib.Path]) -> pathlib.Path:
    sums_path = output_dir / "SHA256SUMS"
    lines = [f"{sha256_file(path)}  {path.relative_to(output_dir).as_posix()}" for path in sorted(paths)]
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return sums_path


def freeze_run(
    *,
    run_dir: pathlib.Path,
    output_dir: pathlib.Path,
    version: str = "v1.0.1",
) -> dict[str, Any]:
    """Freeze a verified canonical run into a small reference tree and release archive."""

    run_dir = run_dir.resolve()
    output_dir = output_dir.resolve()
    verification = verify_run(run_dir)
    if not verification["release_ready"]:
        raise ReproducibilityError(
            "Run is not release-ready: " + "; ".join(verification.get("errors", []))
        )
    _require_empty_output(output_dir)
    all_members = [record["path"] for record in _output_records(run_dir)]
    reference_members = sorted(relative for relative in all_members if _reference_member(relative))
    archive_members = sorted(relative for relative in all_members if _archive_member(relative))
    if not reference_members or not archive_members:
        raise ReproducibilityError("Freeze allowlist selected no artifact files")

    reference_dir = output_dir / "reference"
    copied: list[pathlib.Path] = []
    for relative in reference_members:
        source = _safe_join(run_dir, relative)
        target = _safe_join(reference_dir, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        copied.append(target)
    archive_path = output_dir / f"hpat-artifact-{version}.tar.gz"
    _deterministic_tar_gz(
        run_dir,
        archive_members,
        archive_path,
        archive_root=f"hpat-artifact-{version}",
    )
    manifest = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "created_utc": utc_now(),
        "version": version,
        "status": "release_ready_with_limitations",
        "run_manifest_sha256": sha256_file(run_dir / "repro_manifest.json"),
        "verification": verification,
        "reference_files": [
            {
                "path": path.relative_to(output_dir).as_posix(),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(copied)
        ],
        "release_archive": {
            "path": archive_path.name,
            "sha256": sha256_file(archive_path),
            "bytes": archive_path.stat().st_size,
            "members": archive_members,
            "excludes_dataset_and_weights": True,
        },
        "claim_boundary": CLAIM_BOUNDARY,
    }
    freeze_manifest_path = output_dir / "freeze_manifest.json"
    write_json(freeze_manifest_path, manifest)
    checksum_inputs = [*copied, archive_path, freeze_manifest_path]
    _write_sha256sums(output_dir, checksum_inputs)
    return manifest
