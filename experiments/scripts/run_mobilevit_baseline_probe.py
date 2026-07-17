from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import time
from typing import Any

from _common import REPO_ROOT, base_manifest, ensure_dir, relative, write_csv, write_json
from hpat_eval.mobilevit_loader import latency_stats, variants_from_config


DEFAULT_MODELS = [
    ("MobileViT-XXS", "mobilevit_xxs", 192),
    ("MobileViT-XS", "mobilevit_xs", 224),
    ("MobileViT-S", "mobilevit_s", 256),
]


BASELINE_FIELDS = [
    "variant",
    "model_name",
    "input_shape",
    "backend",
    "device",
    "precision",
    "status",
    "blocked_reason",
    "latency_ms_mean",
    "latency_ms_median",
    "latency_ms_p05",
    "latency_ms_p95",
    "latency_ms_min",
    "latency_ms_max",
    "warmup",
    "iterations",
    "synchronized_before_timing",
    "evidence_label",
]

RAW_LATENCY_FIELDS = [
    "variant",
    "model_name",
    "input_shape",
    "backend",
    "device",
    "precision",
    "repeat_index",
    "sample_index",
    "latency_ms",
    "warmup",
    "iterations",
    "synchronized_before_timing",
    "evidence_label",
]


def _available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _select_device(torch, requested: str):
    if requested == "auto":
        if torch.backends.mps.is_built() and torch.backends.mps.is_available():
            return torch.device("mps"), "mps available and selected by auto policy"
        return torch.device("cpu"), "mps unavailable; selected cpu"
    if requested == "mps":
        if not (torch.backends.mps.is_built() and torch.backends.mps.is_available()):
            raise RuntimeError("Requested mps but torch.backends.mps is unavailable")
        return torch.device("mps"), "mps explicitly requested"
    return torch.device(requested), f"{requested} explicitly requested"


def _sync(torch, device) -> None:
    if getattr(device, "type", "") == "mps":
        torch.mps.synchronize()
    elif getattr(device, "type", "") == "cuda":
        torch.cuda.synchronize()


def run(
    output_dir: pathlib.Path,
    device_request: str,
    warmup: int | None,
    iterations: int | None,
    repeats: int | None,
    config: dict[str, Any] | None = None,
) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    raw_dir = ensure_dir(output_dir / "raw")
    tables_dir = ensure_dir(output_dir / "tables")
    config = config or {"mobilevit_variants": []}
    baseline_cfg = config.get("baseline", {})
    warmup = int(warmup if warmup is not None else baseline_cfg.get("warmup", 5))
    iterations = int(iterations if iterations is not None else baseline_cfg.get("iterations", 50))
    repeats = int(repeats if repeats is not None else baseline_cfg.get("repeats", 3))
    manifest_path = output_dir / "mobilevit_baseline_probe_manifest.json"
    manifest = base_manifest("mobilevit_baseline_probe", "blocked or local baseline")
    manifest.update(
        {
            "requested_device": device_request,
            "warmup": warmup,
            "iterations": iterations,
            "repeats": repeats,
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this profiler probe is short by default.",
        }
    )

    missing = [name for name in ["torch", "timm"] if not _available(name)]
    if missing:
        rows = []
        for spec in variants_from_config(config):
            resolution = int(spec["input_resolution"])
            rows.append(
                {
                    "variant": spec["variant"],
                    "model_name": spec.get("timm_model", ""),
                    "input_shape": f"1x3x{resolution}x{resolution}",
                    "backend": "blocked",
                    "device": "",
                    "precision": "fp32",
                    "status": "blocked",
                    "blocked_reason": f"Missing Python packages: {', '.join(missing)}",
                    "latency_ms_mean": "",
                    "latency_ms_median": "",
                    "latency_ms_p05": "",
                    "latency_ms_p95": "",
                    "latency_ms_min": "",
                    "latency_ms_max": "",
                    "warmup": warmup,
                    "iterations": 0,
                    "synchronized_before_timing": "no",
                    "evidence_label": "blocked",
                }
            )
        out_csv = output_dir / "mobilevit_baseline_measured.csv"
        tables_csv = tables_dir / "mobilevit_baseline_measured.csv"
        write_csv(out_csv, rows, BASELINE_FIELDS)
        write_csv(tables_csv, rows, BASELINE_FIELDS)
        manifest.update(
            {
                "status": "blocked",
                "evidence_label": "blocked",
                "blocked_reason": f"Missing Python packages: {', '.join(missing)}",
                "outputs": [relative(out_csv), relative(tables_csv)],
                "promotion_note": "Install torch and timm, then rerun before citing any author-measured MobileViT baseline.",
            }
        )
        write_json(manifest_path, manifest)
        return {"csv": out_csv, "manifest": manifest_path}

    import torch  # type: ignore
    import timm  # type: ignore

    device, device_reason = _select_device(torch, device_request)
    rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    for spec in variants_from_config(config):
        variant = spec["variant"]
        model_name = spec.get("timm_model", "")
        resolution = int(spec["input_resolution"])
        try:
            model = timm.create_model(model_name, pretrained=False).eval().to(device)
        except Exception as exc:
            rows.append(
                {
                    "variant": variant,
                    "model_name": model_name,
                    "input_shape": f"1x3x{resolution}x{resolution}",
                    "backend": getattr(device, "type", str(device)),
                    "device": str(device),
                    "precision": "fp32",
                    "status": "blocked",
                    "blocked_reason": str(exc),
                    "latency_ms_mean": "",
                    "latency_ms_median": "",
                    "latency_ms_p05": "",
                    "latency_ms_p95": "",
                    "latency_ms_min": "",
                    "latency_ms_max": "",
                    "warmup": warmup,
                    "iterations": 0,
                    "synchronized_before_timing": "yes" if getattr(device, "type", "") in {"mps", "cuda"} else "not required",
                    "evidence_label": "blocked",
                }
            )
            continue
        x = torch.randn(1, 3, resolution, resolution, device=device)
        with torch.no_grad():
            samples = []
            for repeat_index in range(repeats):
                for _ in range(warmup):
                    _ = model(x)
                _sync(torch, device)
                for sample_index in range(iterations):
                    _sync(torch, device)
                    t0 = time.perf_counter()
                    _ = model(x)
                    _sync(torch, device)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    samples.append(latency_ms)
                    raw_rows.append(
                        {
                            "variant": variant,
                            "model_name": model_name,
                            "input_shape": f"1x3x{resolution}x{resolution}",
                            "backend": getattr(device, "type", str(device)),
                            "device": str(device),
                            "precision": "fp32",
                            "repeat_index": repeat_index,
                            "sample_index": sample_index,
                            "latency_ms": f"{latency_ms:.6f}",
                            "warmup": warmup,
                            "iterations": iterations,
                            "synchronized_before_timing": "yes" if getattr(device, "type", "") in {"mps", "cuda"} else "not required",
                            "evidence_label": "raw local desktop baseline sample; not edge evidence",
                        }
                    )
        rows.append(
            {
                "variant": variant,
                "model_name": model_name,
                "input_shape": f"1x3x{resolution}x{resolution}",
                "backend": getattr(device, "type", str(device)),
                "device": str(device),
                "precision": "fp32",
                "status": "ok",
                "blocked_reason": "",
                "latency_ms_mean": f"{latency_stats(samples)['mean']:.6f}",
                "latency_ms_median": f"{latency_stats(samples)['median']:.6f}",
                "latency_ms_p05": f"{latency_stats(samples)['p05']:.6f}",
                "latency_ms_p95": f"{latency_stats(samples)['p95']:.6f}",
                "latency_ms_min": f"{latency_stats(samples)['min']:.6f}",
                "latency_ms_max": f"{latency_stats(samples)['max']:.6f}",
                "warmup": warmup,
                "iterations": iterations,
                "synchronized_before_timing": "yes" if getattr(device, "type", "") in {"mps", "cuda"} else "not required",
                "evidence_label": "local desktop baseline; not edge evidence",
            }
        )

    out_csv = output_dir / "mobilevit_baseline_measured.csv"
    raw_csv = raw_dir / "mobilevit_baseline_latency_samples.csv"
    tables_csv = tables_dir / "mobilevit_baseline_measured.csv"
    project_csv = REPO_ROOT / "tables" / "mobilevit_baseline_measured.csv"
    write_csv(out_csv, rows, BASELINE_FIELDS)
    write_csv(raw_csv, raw_rows, RAW_LATENCY_FIELDS)
    write_csv(tables_csv, rows, BASELINE_FIELDS)
    write_csv(project_csv, rows, BASELINE_FIELDS)
    manifest.update(
        {
            "status": "ok",
            "evidence_label": "local desktop baseline; not edge evidence",
            "device": str(device),
            "device_reason": device_reason,
            "torch_version": getattr(torch, "__version__", "unknown"),
            "timm_version": getattr(timm, "__version__", "unknown"),
            "raw_sample_count": len(raw_rows),
            "outputs": [relative(out_csv), relative(raw_csv), relative(tables_csv), relative(project_csv)],
            "promotion_note": "Local desktop/MPS timing only. Do not use as edge evidence.",
        }
    )
    write_json(manifest_path, manifest)
    return {"csv": out_csv, "raw_csv": raw_csv, "project_csv": project_csv, "manifest": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--config", default=None, help="Accepted for run_all compatibility; currently unused.")
    args = parser.parse_args()
    cfg = None
    if args.config:
        from _common import load_json

        cfg = load_json(pathlib.Path(args.config))
    outputs = run(pathlib.Path(args.output_dir), args.device, args.warmup, args.iterations, args.repeats, cfg)
    print(json.dumps({k: relative(v) for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
