from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import types
from typing import Any

from _common import base_manifest, ensure_dir, load_json, relative, sha256_file, write_csv, write_json
from hpat_eval.mobilevit_loader import variants_from_config


SUMMARY_FIELDS = [
    "variant",
    "timm_model",
    "input_shape",
    "batch_size",
    "precision",
    "minimum_deployment_target",
    "output_path",
    "sha256",
    "status",
    "blocked_reason",
    "static_shape_patch",
    "pretrained",
    "torch_version",
    "timm_version",
    "coremltools_version",
    "evidence_label",
]


def _slug(value: str) -> str:
    return value.lower().replace("-", "_").replace("/", "_")


def _sha256_artifact(path: pathlib.Path) -> str | None:
    if path.is_file():
        return sha256_file(path)
    if not path.is_dir():
        return None
    digest = hashlib.sha256()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        rel = child.relative_to(path).as_posix().encode("utf-8")
        digest.update(rel)
        digest.update(b"\0")
        with child.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _missing_packages() -> list[str]:
    missing: list[str] = []
    for name in ["torch", "timm", "coremltools"]:
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    return missing


def _record_mobilevit_block_shapes(model: Any, x: Any, mobilevit_module: Any, torch: Any) -> dict[int, tuple[int, int, int, int]]:
    records: dict[int, tuple[int, int, int, int]] = {}
    hooks = []
    for _name, block in model.named_modules():
        if isinstance(block, mobilevit_module.MobileVitBlock):
            block_id = id(block)

            def hook(_mod: Any, _inp: Any, out: Any, block_id: int = block_id) -> None:
                records[block_id] = tuple(int(dim) for dim in out.shape)

            hooks.append(block.conv_1x1.register_forward_hook(hook))
    with torch.no_grad():
        model(x)
    for handle in hooks:
        handle.remove()
    return records


def _patch_mobilevit_blocks_static(model: Any, records: dict[int, tuple[int, int, int, int]], mobilevit_module: Any) -> list[dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    patch_rows: list[dict[str, Any]] = []
    for name, block in model.named_modules():
        if not isinstance(block, mobilevit_module.MobileVitBlock):
            continue
        batch, channels, height, width = records[id(block)]
        patch_h, patch_w = block.patch_size
        new_h = math.ceil(height / patch_h) * patch_h
        new_w = math.ceil(width / patch_w) * patch_w
        num_patch_h = new_h // patch_h
        num_patch_w = new_w // patch_w
        num_patches = num_patch_h * num_patch_w
        interpolate_in = bool(new_h != height or new_w != width)
        patch_area = block.patch_area

        def forward_static(
            self: Any,
            x: Any,
            *,
            batch: int = batch,
            channels: int = channels,
            height: int = height,
            width: int = width,
            patch_h: int = patch_h,
            patch_w: int = patch_w,
            new_h: int = new_h,
            new_w: int = new_w,
            num_patch_h: int = num_patch_h,
            num_patch_w: int = num_patch_w,
            num_patches: int = num_patches,
            interpolate_in: bool = interpolate_in,
            patch_area: int = patch_area,
        ) -> Any:
            shortcut = x
            x = self.conv_kxk(x)
            x = self.conv_1x1(x)
            if interpolate_in:
                x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
            x = x.reshape(batch * channels * num_patch_h, patch_h, num_patch_w, patch_w).transpose(1, 2)
            x = x.reshape(batch, channels, num_patches, patch_area).transpose(1, 3).reshape(
                batch * patch_area, num_patches, -1
            )
            x = self.transformer(x)
            x = self.norm(x)
            x = x.contiguous().view(batch, patch_area, num_patches, -1)
            x = x.transpose(1, 3).reshape(batch * channels * num_patch_h, num_patch_w, patch_h, patch_w)
            x = x.transpose(1, 2).reshape(batch, channels, num_patch_h * patch_h, num_patch_w * patch_w)
            if interpolate_in:
                x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
            x = self.conv_proj(x)
            if self.conv_fusion is not None:
                x = self.conv_fusion(torch.cat((shortcut, x), dim=1))
            return x

        block.forward = types.MethodType(forward_static, block)
        patch_rows.append(
            {
                "module": name,
                "conv_1x1_shape": [batch, channels, height, width],
                "patch_size": [patch_h, patch_w],
                "interpolate": interpolate_in,
                "num_patches": num_patches,
            }
        )
    return patch_rows


def run(output_dir: pathlib.Path, config: dict[str, Any], pretrained: bool, minimum_deployment_target: str) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    model_dir = ensure_dir(output_dir / "models")
    missing = _missing_packages()
    manifest_path = output_dir / "mobilevit_coreml_export_manifest.json"
    summary_csv = output_dir / "mobilevit_coreml_export_summary.csv"
    manifest = base_manifest("mobilevit_coreml_export", "Core ML MobileViT baseline assets; latency-only edge context")
    manifest.update(
        {
            "pretrained": pretrained,
            "minimum_deployment_target": minimum_deployment_target,
            "claim_boundary": (
                "Core ML packages are for author-measured MobileViT latency baseline collection only; "
                "they are not HPAT deployment, not HPAT silicon evidence, and not accuracy evidence unless "
                "a separate labeled validation run is supplied."
            ),
        }
    )

    if missing:
        rows = [
            {
                "variant": spec["variant"],
                "timm_model": spec.get("timm_model", ""),
                "input_shape": "",
                "batch_size": 1,
                "precision": "fp16",
                "minimum_deployment_target": minimum_deployment_target,
                "output_path": "",
                "sha256": "",
                "status": "blocked",
                "blocked_reason": f"Missing Python packages: {', '.join(missing)}",
                "static_shape_patch": "yes",
                "pretrained": pretrained,
                "torch_version": "",
                "timm_version": "",
                "coremltools_version": "",
                "evidence_label": "blocked Core ML export",
            }
            for spec in variants_from_config(config)
        ]
        write_csv(summary_csv, rows, SUMMARY_FIELDS)
        manifest.update({"status": "blocked", "blocked_reason": rows[0]["blocked_reason"], "outputs": [relative(summary_csv)]})
        write_json(manifest_path, manifest)
        return {"summary_csv": summary_csv, "manifest": manifest_path}

    import coremltools as ct
    import timm
    import timm.models.mobilevit as mobilevit_module
    import torch

    target_map = {
        "iOS16": ct.target.iOS16,
        "iOS17": ct.target.iOS17,
        "iOS18": ct.target.iOS18,
    }
    target = target_map.get(minimum_deployment_target)
    if target is None:
        raise ValueError(f"Unsupported minimum deployment target: {minimum_deployment_target}")

    torch.manual_seed(int(config.get("seed", 20260706)))
    rows: list[dict[str, Any]] = []
    variants_meta: list[dict[str, Any]] = []
    for spec in variants_from_config(config):
        variant = spec["variant"]
        model_name = spec.get("timm_model", "")
        resolution = int(spec["input_resolution"])
        input_shape = (1, 3, resolution, resolution)
        out_path = model_dir / f"{_slug(variant)}_coreml_fp16_{resolution}.mlpackage"
        try:
            model = timm.create_model(model_name, pretrained=pretrained).eval()
            example = torch.randn(*input_shape)
            records = _record_mobilevit_block_shapes(model, example, mobilevit_module, torch)
            patch_rows = _patch_mobilevit_blocks_static(model, records, mobilevit_module)
            with torch.no_grad():
                torch_output = model(example)
            traced = torch.jit.trace(model, example)
            mlmodel = ct.convert(
                traced,
                inputs=[ct.TensorType(name="input", shape=input_shape)],
                minimum_deployment_target=target,
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
            )
            mlmodel.short_description = (
                f"{variant} exported from timm for fixed-shape iPhone latency benchmarking; not HPAT deployment."
            )
            mlmodel.user_defined_metadata["hpat_evidence_label"] = (
                "author-measured MobileViT mobile baseline asset; not HPAT deployment"
            )
            mlmodel.user_defined_metadata["hpat_input_shape"] = "x".join(str(v) for v in input_shape)
            mlmodel.user_defined_metadata["hpat_pretrained"] = str(pretrained)
            mlmodel.save(str(out_path))
            file_hash = _sha256_artifact(out_path)
            rows.append(
                {
                    "variant": variant,
                    "timm_model": model_name,
                    "input_shape": "x".join(str(v) for v in input_shape),
                    "batch_size": 1,
                    "precision": "fp16",
                    "minimum_deployment_target": minimum_deployment_target,
                    "output_path": relative(out_path),
                    "sha256": file_hash or "",
                    "status": "ok",
                    "blocked_reason": "",
                    "static_shape_patch": "yes",
                    "pretrained": pretrained,
                    "torch_version": torch.__version__,
                    "timm_version": timm.__version__,
                    "coremltools_version": ct.__version__,
                    "evidence_label": "Core ML MobileViT latency baseline asset; not HPAT deployment",
                }
            )
            variants_meta.append(
                {
                    "variant": variant,
                    "timm_model": model_name,
                    "input_shape": list(input_shape),
                    "torch_output_shape": list(torch_output.shape),
                    "output_path": relative(out_path),
                    "sha256": file_hash,
                    "static_shape_patch": patch_rows,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "variant": variant,
                    "timm_model": model_name,
                    "input_shape": "x".join(str(v) for v in input_shape),
                    "batch_size": 1,
                    "precision": "fp16",
                    "minimum_deployment_target": minimum_deployment_target,
                    "output_path": "",
                    "sha256": "",
                    "status": "blocked",
                    "blocked_reason": str(exc),
                    "static_shape_patch": "yes",
                    "pretrained": pretrained,
                    "torch_version": torch.__version__,
                    "timm_version": timm.__version__,
                    "coremltools_version": ct.__version__,
                    "evidence_label": "blocked Core ML export",
                }
            )

    write_csv(summary_csv, rows, SUMMARY_FIELDS)
    manifest.update(
        {
            "status": "ok" if all(row["status"] == "ok" for row in rows) else "partial",
            "torch_version": torch.__version__,
            "timm_version": timm.__version__,
            "coremltools_version": ct.__version__,
            "outputs": [relative(summary_csv)] + [row["output_path"] for row in rows if row["output_path"]],
            "variants": variants_meta,
            "promotion_note": (
                "These assets enable iPhone Core ML latency collection only. Import raw iPhone latency samples "
                "through run_edge_baseline_import.py before making author-measured mobile baseline claims."
            ),
        }
    )
    write_json(manifest_path, manifest)
    return {"summary_csv": summary_csv, "manifest": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--minimum-deployment-target", default="iOS16", choices=["iOS16", "iOS17", "iOS18"])
    args = parser.parse_args()
    config = load_json(pathlib.Path(args.config)) if args.config else load_json()
    outputs = run(pathlib.Path(args.output_dir), config, args.pretrained, args.minimum_deployment_target)
    print(json.dumps({key: relative(path) for key, path in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
