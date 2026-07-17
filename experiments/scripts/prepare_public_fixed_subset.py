from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import tarfile
import urllib.request
from typing import Any

from _common import (
    REPO_ROOT,
    base_manifest,
    ensure_dir,
    project_writes_enabled,
    relative,
    sha256_file,
    write_csv,
    write_json,
)
from hpat_eval.e_local import E_LOCAL_CLAIM_BOUNDARY


IMAGENETTE160_ARCHIVE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"

PUBLIC_FIXED_SUBSET_FIELDS = [
    "path",
    "label",
    "synset",
    "class_name",
    "source_id",
    "source_url",
    "source_type",
    "source_split",
    "archive_url",
    "archive_sha256",
    "image_sha256",
    "label_basis",
    "external_data_label",
    "claim_boundary",
]

PUBLIC_FIXED_SUBSET_SOURCE_FIELDS = [
    "source_id",
    "filename",
    "sha256",
    "label",
    "synset",
    "class_name",
    "source_url",
    "source_type",
    "source_split",
    "download_status",
    "content_type",
    "byte_count",
    "archive_url",
    "archive_sha256",
    "label_basis",
    "external_data_label",
    "claim_boundary",
]

PUBLIC_IMAGES = [
    {
        "source_id": "pytorch_hub_dog_samoyed",
        "filename": "pytorch_hub_dog_samoyed.jpg",
        "url": "https://github.com/pytorch/hub/raw/master/images/dog.jpg",
        "label": 258,
        "synset": "",
        "class_name": "Samoyed",
        "label_basis": "PyTorch hub example dog image; visually identifiable Samoyed; ImageNet-1K class index from torchvision category order.",
    },
    {
        "source_id": "torchvision_gallery_dog_pembroke",
        "filename": "torchvision_gallery_dog_pembroke.jpg",
        "url": "https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog1.jpg",
        "label": 263,
        "synset": "",
        "class_name": "Pembroke",
        "label_basis": "Torchvision gallery dog1 image; visually a corgi/Pembroke-like dog; breed ambiguity is retained in the source ledger.",
    },
    {
        "source_id": "torchvision_gallery_dog_german_shepherd",
        "filename": "torchvision_gallery_dog_german_shepherd.jpg",
        "url": "https://raw.githubusercontent.com/pytorch/vision/main/gallery/assets/dog2.jpg",
        "label": 235,
        "synset": "",
        "class_name": "German shepherd",
        "label_basis": "Torchvision gallery dog2 image; visually identifiable German shepherd; ImageNet-1K class index from torchvision category order.",
    },
]

IMAGENETTE_LABELS = {
    "n01440764": {"label": 0, "class_name": "tench"},
    "n02102040": {"label": 217, "class_name": "English springer"},
    "n02979186": {"label": 482, "class_name": "cassette player"},
    "n03000684": {"label": 491, "class_name": "chain saw"},
    "n03028079": {"label": 497, "class_name": "church"},
    "n03394916": {"label": 566, "class_name": "French horn"},
    "n03417042": {"label": 569, "class_name": "garbage truck"},
    "n03425413": {"label": 571, "class_name": "gas pump"},
    "n03445777": {"label": 574, "class_name": "golf ball"},
    "n03888257": {"label": 701, "class_name": "parachute"},
}


def _download(url: str, path: pathlib.Path) -> tuple[str, str, int]:
    request = urllib.request.Request(url, headers={"User-Agent": "hpat-e-local-fixed-subset/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        content = response.read()
        content_type = response.headers.get("content-type", "")
    path.write_bytes(content)
    return "ok", content_type, len(content)


def _download_archive(url: str, path: pathlib.Path) -> tuple[str, str, int]:
    if path.exists() and path.stat().st_size > 0:
        return "cached", "application/gzip", path.stat().st_size
    request = urllib.request.Request(url, headers={"User-Agent": "hpat-e-local-imagenette/1.0"})
    byte_count = 0
    content_type = ""
    with urllib.request.urlopen(request, timeout=120) as response:
        content_type = response.headers.get("content-type", "")
        with path.open("wb") as f:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                byte_count += len(chunk)
    return "ok", content_type, byte_count


def _safe_extract_tgz(archive_path: pathlib.Path, destination: pathlib.Path) -> None:
    destination_resolved = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if destination_resolved not in target.parents and target != destination_resolved:
                raise ValueError(f"Unsafe tar member path: {member.name}")
        archive.extractall(destination)


def _public_example_rows(output_dir: pathlib.Path, dataset_dir: pathlib.Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[pathlib.Path], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    for item in PUBLIC_IMAGES:
        image_path = dataset_dir / item["filename"]
        status, content_type, byte_count = _download(item["url"], image_path)
        image_sha256 = sha256_file(image_path)
        external_label = "external_public_fixed_subset_image; not ImageNet validation-set evidence"
        common = {
            "label": item["label"],
            "synset": item.get("synset", ""),
            "class_name": item["class_name"],
            "source_url": item["url"],
            "source_type": "public example image",
            "source_split": "not_applicable",
            "archive_url": "",
            "archive_sha256": "",
            "label_basis": item["label_basis"],
            "external_data_label": external_label,
            "claim_boundary": E_LOCAL_CLAIM_BOUNDARY,
        }
        rows.append(
            {
                "path": item["filename"],
                "source_id": item["source_id"],
                "image_sha256": image_sha256,
                **common,
            }
        )
        source_rows.append(
            {
                "source_id": item["source_id"],
                "filename": item["filename"],
                "sha256": image_sha256,
                "download_status": status,
                "content_type": content_type,
                "byte_count": byte_count,
                **common,
            }
        )
    tables_dir = ensure_dir(output_dir / "tables")
    outputs = [
        dataset_dir / "fixed_subset.csv",
        dataset_dir / "fixed_subset_source_ledger.csv",
        REPO_ROOT / "tables" / "fixed_subset_public_imagenet_examples.csv",
        REPO_ROOT / "tables" / "fixed_subset_public_imagenet_source_ledger.csv",
        tables_dir / "fixed_subset_public_imagenet_examples.csv",
        tables_dir / "fixed_subset_public_imagenet_source_ledger.csv",
    ]
    extra = {
        "source": "public-examples",
        "image_count": len(rows),
        "label_count": len(rows),
        "class_count": len({row["label"] for row in rows}),
        "external_data_label": "external_public_fixed_subset_image",
        "promotion_note": (
            "This tiny public ImageNet-class subset supports only fixed-subset perturbation checks. "
            "It is not the ImageNet validation set and cannot support broad robustness claims."
        ),
    }
    return rows, source_rows, outputs, extra


def _imagenette_rows(
    output_dir: pathlib.Path,
    dataset_dir: pathlib.Path,
    archive_url: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[pathlib.Path], dict[str, Any]]:
    cache_dir = ensure_dir(output_dir / "downloads")
    archive_name = "imagenette2-160.tgz"
    if archive_url != IMAGENETTE160_ARCHIVE_URL:
        archive_name = f"imagenette2-160_{hashlib.sha256(archive_url.encode('utf-8')).hexdigest()[:12]}.tgz"
    archive_path = cache_dir / archive_name
    status, content_type, byte_count = _download_archive(archive_url, archive_path)
    archive_sha256 = sha256_file(archive_path)
    dataset_root = dataset_dir / "imagenette2-160"
    if not (dataset_root / "val").exists():
        _safe_extract_tgz(archive_path, dataset_dir)
    val_dir = dataset_root / "val"
    if not val_dir.exists():
        raise ValueError(f"Imagenette archive did not produce a validation split at {val_dir}")

    rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    external_label = "external_public_imagenette160_validation; not full ImageNet validation; not silicon/device robustness"
    for synset in sorted(IMAGENETTE_LABELS):
        class_dir = val_dir / synset
        if not class_dir.exists():
            raise ValueError(f"Imagenette validation class directory is missing: {class_dir}")
        label_info = IMAGENETTE_LABELS[synset]
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            rel_path = image_path.relative_to(dataset_dir).as_posix()
            image_sha256 = sha256_file(image_path)
            source_id = f"imagenette160_valid_{synset}_{image_path.stem}"
            label_basis = (
                f"Official Imagenette-160 validation split synset {synset}; "
                f"mapped to ImageNet-1K label {label_info['label']} ({label_info['class_name']}) "
                "using torchvision category order."
            )
            common = {
                "label": label_info["label"],
                "synset": synset,
                "class_name": label_info["class_name"],
                "source_url": archive_url,
                "source_type": "fastai Imagenette-160 validation image",
                "source_split": "val",
                "archive_url": archive_url,
                "archive_sha256": archive_sha256,
                "label_basis": label_basis,
                "external_data_label": external_label,
                "claim_boundary": E_LOCAL_CLAIM_BOUNDARY,
            }
            rows.append(
                {
                    "path": rel_path,
                    "source_id": source_id,
                    "image_sha256": image_sha256,
                    **common,
                }
            )
            source_rows.append(
                {
                    "source_id": source_id,
                    "filename": rel_path,
                    "sha256": image_sha256,
                    "download_status": status,
                    "content_type": content_type,
                    "byte_count": byte_count,
                    **common,
                }
            )
    if not rows:
        raise ValueError(f"Imagenette validation split produced no supported image files: {val_dir}")

    tables_dir = ensure_dir(output_dir / "tables")
    outputs = [
        dataset_dir / "fixed_subset.csv",
        dataset_dir / "fixed_subset_source_ledger.csv",
        REPO_ROOT / "tables" / "fixed_subset_imagenette160_valid.csv",
        REPO_ROOT / "tables" / "fixed_subset_imagenette160_valid_source_ledger.csv",
        tables_dir / "fixed_subset_imagenette160_valid.csv",
        tables_dir / "fixed_subset_imagenette160_valid_source_ledger.csv",
    ]
    extra = {
        "source": "imagenette160-valid",
        "archive_url": archive_url,
        "archive_sha256": archive_sha256,
        "archive_path": archive_path.relative_to(output_dir).as_posix(),
        "archive_download_status": status,
        "archive_content_type": content_type,
        "archive_byte_count": byte_count,
        "image_count": len(rows),
        "label_count": len(rows),
        "class_count": len({row["synset"] for row in rows}),
        "external_data_label": "external_public_imagenette160_validation",
        "promotion_note": (
            "This external-public Imagenette-160 validation subset supports fixed-subset robustness "
            "and sensitivity evidence only. It is not the full ImageNet validation set, not a silicon "
            "measurement, and not a measured edge/mobile deployment baseline."
        ),
    }
    return rows, source_rows, outputs, extra


def run(
    output_dir: pathlib.Path,
    dataset_dir: pathlib.Path,
    source: str = "public-examples",
    archive_url: str = IMAGENETTE160_ARCHIVE_URL,
) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    ensure_dir(dataset_dir)
    if source == "imagenette160-valid":
        rows, source_rows, outputs, manifest_extra = _imagenette_rows(output_dir, dataset_dir, archive_url)
    else:
        rows, source_rows, outputs, manifest_extra = _public_example_rows(output_dir, dataset_dir)

    subset_csv = dataset_dir / "fixed_subset.csv"
    source_ledger = dataset_dir / "fixed_subset_source_ledger.csv"
    project_subset_csv = outputs[2]
    project_source_ledger = outputs[3]
    run_subset_csv = outputs[4]
    run_source_ledger = outputs[5]

    write_csv(subset_csv, rows, PUBLIC_FIXED_SUBSET_FIELDS)
    write_csv(source_ledger, source_rows, PUBLIC_FIXED_SUBSET_SOURCE_FIELDS)
    write_csv(project_subset_csv, rows, PUBLIC_FIXED_SUBSET_FIELDS)
    write_csv(project_source_ledger, source_rows, PUBLIC_FIXED_SUBSET_SOURCE_FIELDS)
    write_csv(run_subset_csv, rows, PUBLIC_FIXED_SUBSET_FIELDS)
    write_csv(run_source_ledger, source_rows, PUBLIC_FIXED_SUBSET_SOURCE_FIELDS)

    manifest_path = output_dir / "public_fixed_subset_manifest.json"
    write_project = project_writes_enabled()
    manifest = base_manifest("public_fixed_subset", "external public fixed ImageNet-class subset")
    manifest.update(
        {
            "status": "ok",
            "dataset_dir": relative(dataset_dir),
            "outputs": [
                relative(path)
                for index, path in enumerate(outputs)
                if write_project or index not in {2, 3}
            ],
            "project_write_performed": write_project,
            "claim_boundary": E_LOCAL_CLAIM_BOUNDARY,
            "caffeinate_used": False,
            "caffeinate_reason": "Not used by this preparer; full E-local runs should wrap the caller in caffeinate -dimsu.",
            **manifest_extra,
        }
    )
    write_json(manifest_path, manifest)
    return {
        "subset_csv": subset_csv,
        "source_ledger": source_ledger,
        "project_subset_csv": project_subset_csv,
        "project_source_ledger": project_source_ledger,
        "run_subset_csv": run_subset_csv,
        "run_source_ledger": run_source_ledger,
        "manifest": manifest_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--dataset-dir",
        default="",
    )
    parser.add_argument("--source", default="imagenette160-valid", choices=["public-examples", "imagenette160-valid"])
    parser.add_argument("--archive-url", default=IMAGENETTE160_ARCHIVE_URL)
    args = parser.parse_args()
    output_dir = pathlib.Path(args.output_dir)
    outputs = run(
        output_dir,
        pathlib.Path(args.dataset_dir) if args.dataset_dir else output_dir / "data",
        source=args.source,
        archive_url=args.archive_url,
    )
    print(json.dumps({key: relative(value) for key, value in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
