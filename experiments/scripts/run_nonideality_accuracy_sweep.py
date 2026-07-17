from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import os
import pathlib
import random
from collections import defaultdict
from typing import Any

from _common import (
    REPO_ROOT,
    base_manifest,
    ensure_dir,
    load_json,
    project_writes_enabled,
    read_csv,
    relative,
    sha256_file,
    write_csv,
    write_json,
)
from hpat_eval.injection_boundary import all_linear_smoke_boundary, boundary_from_operator_rows, maximal_all_mac_boundary, reasonable_max_boundary
from hpat_eval.mobilevit_loader import select_device, sync_device, variants_from_config
from hpat_eval.nonidealities import NONIDEALITY_FIELDS, nonideality_rows


DATASET_CLAIM_BOUNDARY = (
    "Fixed-subset robustness/sensitivity only; not full ImageNet validation, "
    "not silicon validation, and not measured HPAT edge/mobile deployment."
)

STOCHASTIC_EFFECTS = {"gaussian_pd_tia_noise", "mrr_variation", "thermal_drift"}

MEASURED_NONIDEALITY_FIELDS = NONIDEALITY_FIELDS + [
    "sample_count",
    "label_count",
    "clean_top1",
    "perturbed_top1",
    "top1_delta",
    "clean_top5",
    "perturbed_top5",
    "top5_delta",
    "prediction_change_rate",
    "seed",
    "device",
    "injection_location",
    "injection_boundary",
]

TRIAL_NONIDEALITY_FIELDS = MEASURED_NONIDEALITY_FIELDS + [
    "trial_index",
    "trial_seed",
    "top1_drop",
    "top5_drop",
    "claim_boundary",
]

BY_SEVERITY_FIELDS = [
    "variant",
    "effect",
    "sweep_variable",
    "sweep_value",
    "trial_count",
    "sample_count",
    "label_count",
    "clean_top1_mean",
    "perturbed_top1_mean",
    "top1_delta_mean",
    "top1_drop_mean",
    "top1_drop_p05",
    "top1_drop_p50",
    "top1_drop_p95",
    "clean_top5_mean",
    "perturbed_top5_mean",
    "top5_delta_mean",
    "top5_drop_mean",
    "top5_drop_p05",
    "top5_drop_p50",
    "top5_drop_p95",
    "prediction_change_rate_mean",
    "prediction_change_rate_p05",
    "prediction_change_rate_p50",
    "prediction_change_rate_p95",
    "mean_relative_error_mean",
    "p95_relative_error",
    "seeds",
    "device",
    "metric_kind",
    "evidence_label",
    "claim_boundary",
]

SAFE_REGION_FIELDS = [
    "variant",
    "effect",
    "safe_top1_drop_threshold",
    "safe_top5_drop_threshold",
    "safe_prediction_change_threshold",
    "safe_sweep_variable",
    "safe_sweep_value",
    "safe_direction",
    "safe_status",
    "sample_count",
    "label_count",
    "trial_count",
    "evidence_label",
    "claim_boundary",
]

FAILURE_THRESHOLD_FIELDS = [
    "variant",
    "effect",
    "first_failure_sweep_variable",
    "first_failure_sweep_value",
    "failure_reason",
    "previous_safe_sweep_value",
    "safe_direction",
    "sample_count",
    "label_count",
    "trial_count",
    "evidence_label",
    "claim_boundary",
]

PRECISION_ACCURACY_FIELDS = [
    "variant",
    "adc_dac_bits",
    "sample_count",
    "label_count",
    "clean_top1",
    "perturbed_top1",
    "top1_delta",
    "clean_top5",
    "perturbed_top5",
    "top5_delta",
    "prediction_change_rate",
    "seed",
    "device",
    "injection_location",
    "injection_boundary",
    "evidence_label",
]

PREDICTION_CHANGE_FIELDS = [
    "variant",
    "trial_index",
    "trial_seed",
    "sample_index",
    "image_path",
    "label",
    "effect",
    "sweep_variable",
    "sweep_value",
    "clean_top1",
    "perturbed_top1",
    "changed",
    "clean_correct_top1",
    "perturbed_correct_top1",
]

PREDICTION_TOPK_MARGIN_FIELDS = [
    "variant",
    "trial_index",
    "trial_seed",
    "sample_index",
    "image_path",
    "label",
    "class_name",
    "synset",
    "source_id",
    "effect",
    "sweep_variable",
    "sweep_value",
    "clean_top1",
    "perturbed_top1",
    "changed",
    "clean_top5",
    "perturbed_top5",
    "clean_label_in_top5",
    "perturbed_label_in_top5",
    "clean_correct_top1",
    "perturbed_correct_top1",
    "clean_correct_top5",
    "perturbed_correct_top5",
    "clean_top1_confidence",
    "perturbed_top1_confidence",
    "clean_top1_margin",
    "perturbed_top1_margin",
    "margin_delta",
    "top5_jaccard",
    "injection_boundary",
    "evidence_label",
    "claim_boundary",
]


def _available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _subset_rows(dataset_root: pathlib.Path, subset_file: pathlib.Path, max_samples: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if subset_file.suffix.lower() == ".csv":
        with subset_file.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rel = row.get("path") or row.get("image_path") or row.get("file") or row.get("filename")
                if not rel:
                    raise ValueError("subset CSV must include path, image_path, file, or filename")
                label = row.get("label") or row.get("target") or row.get("class_id") or ""
                sample = dict(row)
                sample.update(
                    {
                        "path": dataset_root / rel,
                        "relative_path": rel,
                        "label": label,
                        "class_name": row.get("class_name", row.get("class", "")),
                        "synset": row.get("synset", ""),
                        "source_id": row.get("source_id", row.get("sha256", "")),
                        "external_data_label": row.get("external_data_label", ""),
                    }
                )
                rows.append(sample)
    else:
        for line in subset_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            rel = parts[0]
            label = parts[1] if len(parts) > 1 else ""
            rows.append(
                {
                    "path": dataset_root / rel,
                    "relative_path": rel,
                    "label": label,
                    "class_name": "",
                    "synset": "",
                    "source_id": "",
                    "external_data_label": "",
                }
            )
    if max_samples is not None:
        rows = rows[:max_samples]
    if not rows:
        raise ValueError("subset file produced no samples")
    for index, row in enumerate(rows):
        if not pathlib.Path(row["path"]).exists():
            raise ValueError(f"subset sample {index + 1} does not exist: {row['path']}")
    return rows


def _sweep_plan(config: dict[str, Any]) -> list[tuple[str, str, list[Any]]]:
    cfg = config.get("nonideality", {})
    return [
        ("gaussian_pd_tia_noise", "noise_lsb", cfg.get("noise_lsb", [0.0, 0.25, 0.5, 1.0])),
        ("wdm_adjacent_crosstalk", "crosstalk_alpha", cfg.get("crosstalk_alpha", [0.0, 0.01, 0.03, 0.05])),
        ("uniform_converter_quantization", "quant_bits", cfg.get("quant_bits", [4, 6, 8, 10])),
        ("insertion_loss", "path_db", cfg.get("insertion_loss_db", [0.0, 1.0, 2.0, 3.0])),
        ("wavelength_detuning", "delta_lambda_pm", cfg.get("detuning_pm", [0.0, 5.0, 10.0, 20.0])),
        ("mrr_variation", "sigma_percent", cfg.get("mrr_variation_percent", [0.0, 1.0, 3.0, 5.0])),
        ("thermal_drift", "delta_c", cfg.get("thermal_drift_c", [0.0, 2.0, 5.0, 10.0])),
    ]


def _selected_sweep_plan(config: dict[str, Any], selected_effects: set[str] | None) -> list[tuple[str, str, list[Any]]]:
    plan = _sweep_plan(config)
    if not selected_effects:
        return plan
    known = {effect for effect, _variable, _values in plan}
    unknown = selected_effects - known
    if unknown:
        raise ValueError(f"Unknown non-ideality effects requested: {', '.join(sorted(unknown))}")
    return [entry for entry in plan if entry[0] in selected_effects]


def _sanitize_key(value: Any) -> str:
    return str(value).replace("-", "m").replace(".", "p").replace("/", "_").replace(" ", "_")


def _stable_offset(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16) % 100000


def _trial_torch_seed(trial_seed: int, variant: str, effect: str) -> int:
    """Return one seed per trial/effect so severity points share a perturbation direction."""
    return int(trial_seed) + _stable_offset(variant, effect)


def _configure_torch_determinism(torch: Any) -> None:
    """Require deterministic kernels instead of silently accepting a nondeterministic path."""
    torch.use_deterministic_algorithms(True)


def _seed_torch_rng(torch: Any, seed: int, device: Any) -> None:
    """Synchronize and seed both the global and selected-device RNG streams."""
    sync_device(torch, device)
    torch.manual_seed(int(seed))
    if str(device).startswith("mps"):
        torch.mps.manual_seed(int(seed))


def _jsonable_config(config: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in config.items():
        out[key] = list(value) if isinstance(value, tuple) else value
    return out


def _prepare_image(path: pathlib.Path, resolution: int, torch: Any, transform: Any | None = None):
    from PIL import Image

    image = Image.open(path).convert("RGB")
    if transform is not None:
        return transform(image)
    image = image.resize((resolution, resolution))
    data = list(image.getdata())
    tensor = torch.tensor(data, dtype=torch.float32).view(resolution, resolution, 3).permute(2, 0, 1) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def _labels(samples: list[dict[str, Any]]) -> list[int | None]:
    labels: list[int | None] = []
    for row in samples:
        value = str(row.get("label", "")).strip()
        labels.append(int(value) if value else None)
    return labels


def _topk(logits: Any, k: int) -> list[list[int]]:
    values = logits.topk(k=min(k, logits.shape[-1]), dim=-1).indices.detach().cpu().tolist()
    return [[int(v) for v in row] for row in values]


def _topk_detail(logits: Any, torch: Any, k: int = 5) -> tuple[list[list[int]], list[list[float]], list[float], list[float]]:
    probs = torch.softmax(logits, dim=-1)
    top = probs.topk(k=min(k, logits.shape[-1]), dim=-1)
    indices = [[int(v) for v in row] for row in top.indices.detach().cpu().tolist()]
    values = [[float(v) for v in row] for row in top.values.detach().cpu().tolist()]
    top1_conf = [row[0] if row else 0.0 for row in values]
    margins = [(row[0] - row[1]) if len(row) > 1 else (row[0] if row else 0.0) for row in values]
    return indices, values, top1_conf, margins


def _accuracy(topk: list[list[int]], labels: list[int | None]) -> tuple[float, int]:
    labelled = [(preds, label) for preds, label in zip(topk, labels) if label is not None]
    if not labelled:
        return 0.0, 0
    correct = sum(1 for preds, label in labelled if int(label) in preds)
    return 100.0 * correct / len(labelled), len(labelled)


def _collapse_nested_module_names(names: set[str]) -> set[str]:
    """Keep one outermost injection site when both a module and its descendants are selected."""
    kept: list[str] = []
    for name in sorted(names, key=lambda item: (item.count("."), len(item), item)):
        if any(name.startswith(parent + ".") for parent in kept):
            continue
        kept.append(name)
    return set(kept)


def _feature_axis(output: Any) -> int:
    # Conv2d uses NCHW; Linear/attention outputs keep features in the last dimension.
    return 1 if getattr(output, "ndim", 0) == 4 else -1


def _make_perturb_fn(
    effect: str,
    value: Any,
    torch: Any,
    rng: random.Random,
    profile_config: dict[str, Any] | None = None,
):
    _ = rng
    numeric = float(value)
    cfg = profile_config or {}
    profile = str(cfg.get("injection_profile", "calibrated_proxy_v2"))
    site_count = max(int(cfg.get("_injection_site_count", 1)), 1)
    pattern_cache: dict[tuple[str, tuple[int, ...], str, str], Any] = {}
    def channel_pattern(output: Any, module_name: str) -> Any:
        axis = _feature_axis(output)
        axis = axis if axis >= 0 else output.ndim + axis
        shape = [1] * output.ndim
        shape[axis] = output.shape[axis]
        key = (module_name, tuple(shape), str(output.device), str(output.dtype))
        if key not in pattern_cache:
            pattern_cache[key] = torch.randn(shape, device=output.device, dtype=output.dtype)
        return pattern_cache[key]

    def perturb(output: Any, module_name: str = ""):
        if effect == "gaussian_pd_tia_noise":
            # LSB-referenced noise follows each tensor's RMS rather than a hard unit floor.
            rms = torch.sqrt(torch.clamp(output.detach().float().pow(2).mean(), min=1e-12)).to(output.dtype)
            scale = rms * numeric / 255.0
            return output + torch.randn_like(output) * scale
        if effect == "wdm_adjacent_crosstalk":
            # Symmetric nearest-neighbour leakage on the feature/channel axis, with DC gain preserved.
            # The sweep value is a mapped-subgraph-equivalent budget, distributed across sites to
            # avoid applying the same end-to-end crosstalk allowance at every optical conversion.
            axis = _feature_axis(output)
            if output.shape[axis] <= 1:
                return output
            alpha = min(max(numeric / site_count, 0.0), 0.49)
            return (
                (1.0 - 2.0 * alpha) * output
                + alpha * torch.roll(output, shifts=1, dims=axis)
                + alpha * torch.roll(output, shifts=-1, dims=axis)
            )
        if effect == "uniform_converter_quantization":
            bits = max(int(numeric), 1)
            levels = (1 << bits) - 1
            clipped = torch.clamp(output, -1.0, 1.0)
            return (torch.round((clipped + 1.0) * levels / 2.0) * 2.0 / levels) - 1.0
        if effect == "insertion_loss":
            return output * (10.0 ** (-numeric / 20.0))
        if effect == "wavelength_detuning":
            transfer_error = min(0.5, (numeric / 40.0) ** 2)
            return output * (1.0 - transfer_error)
        if effect == "mrr_variation":
            # Process variation is static per mapped site/channel, not fresh activation noise per batch.
            # Independent site variation is apportioned by sqrt(N), so the x-axis remains an
            # equivalent mapped-subgraph RMS budget rather than N repeated copies of that budget.
            sigma = numeric / (100.0 * (site_count ** 0.5))
            return output * (1.0 + channel_pattern(output, module_name) * sigma)
        if effect == "thermal_drift":
            # Closed-loop proxy: ambient change is reduced to a residual error, then expressed as
            # static channel gain mismatch plus a small common-mode loss. Assumptions remain explicit
            # and uncalibrated until a layout/controller transfer matrix is available.
            compensation = min(max(float(cfg.get("thermal_compensation_efficiency", 0.98)), 0.0), 1.0)
            residual_c = numeric * (1.0 - compensation)
            sigma_per_c = max(float(cfg.get("thermal_residual_gain_sigma_per_c", 0.02)), 0.0)
            loss_per_c = max(float(cfg.get("thermal_common_loss_per_residual_c", 0.002)), 0.0)
            gain = 1.0 + channel_pattern(output, module_name) * (sigma_per_c * residual_c)
            common = max(0.0, 1.0 - loss_per_c * residual_c)
            return output * gain * common
        return output

    setattr(perturb, "_injection_profile", profile)

    return perturb


def _forward_logits(model: Any, inputs: Any, torch: Any, device: Any, perturb_fn: Any | None = None) -> Any:
    hooks = []
    if perturb_fn is not None:
        allowed = getattr(perturb_fn, "_allowed_module_names", None)
        for name, module in model.named_modules():
            if (allowed is not None and name in allowed) or (allowed is None and isinstance(module, torch.nn.Linear)):
                hooks.append(
                    module.register_forward_hook(
                        lambda _module, _inputs, output, module_name=name: perturb_fn(output, module_name)
                    )
                )
    with torch.no_grad():
        logits = model(inputs)
        sync_device(torch, device)
    for hook in hooks:
        hook.remove()
    return logits.detach().cpu()


def _prepare_input_batches(
    samples: list[dict[str, Any]],
    resolution: int,
    torch: Any,
    transform: Any,
    batch_size: int,
) -> list[tuple[int, Any]]:
    batches: list[tuple[int, Any]] = []
    for start in range(0, len(samples), batch_size):
        batch_rows = samples[start : start + batch_size]
        batch = torch.stack(
            [_prepare_image(pathlib.Path(row["path"]), resolution, torch, transform=transform) for row in batch_rows]
        )
        batches.append((start, batch))
    return batches


def _parse_repeat_seeds(value: str | list[int] | None, seed: int) -> list[int]:
    if value is None or value == "":
        return [seed]
    if isinstance(value, list):
        seeds = [int(v) for v in value]
    else:
        seeds = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    return seeds or [seed]


def _trial_seeds(effect: str, repeat_seeds: list[int], seed: int) -> list[int]:
    if effect in STOCHASTIC_EFFECTS:
        return repeat_seeds
    return [seed]


def _float(value: Any, default: float = 0.0) -> float:
    if value in ("", None):
        return default
    return float(value)


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def _mean(values: list[float]) -> float:
    return sum(values) / max(len(values), 1)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _sample_relpath(sample_path: pathlib.Path, dataset_root: pathlib.Path) -> str:
    try:
        return str(sample_path.relative_to(dataset_root))
    except ValueError:
        return str(sample_path)


def _model_state_sha256(model: Any) -> str:
    """Hash model parameters without depending on torch serialization details."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _topk_string(values: list[int]) -> str:
    return ";".join(str(int(value)) for value in values)


def _jaccard(a: list[int], b: list[int]) -> float:
    left = set(int(v) for v in a)
    right = set(int(v) for v in b)
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def _measured_row(
    *,
    variant: str,
    effect: str,
    variable: str,
    value: Any,
    trials: int,
    mean_relative_error: float | None,
    p95_relative_error: float | None,
    metric_kind: str,
    evidence_label: str,
    sample_count: int,
    label_count: int,
    clean_top1: float | None,
    perturbed_top1: float | None,
    clean_top5: float | None,
    perturbed_top5: float | None,
    prediction_change_rate: float,
    seed: str | int,
    device: str,
    injection_location: str,
    injection_boundary: str,
) -> dict[str, Any]:
    return {
        "variant": variant,
        "effect": effect,
        "sweep_variable": variable,
        "sweep_value": value,
        "trials": trials,
        "mean_relative_error": f"{mean_relative_error:.8f}" if mean_relative_error is not None else "",
        "p95_relative_error": f"{p95_relative_error:.8f}" if p95_relative_error is not None else "",
        "proxy_score_percent": "",
        "laser_energy_multiplier": "",
        "retuning_overhead_percent": "",
        "metric_kind": metric_kind,
        "evidence_label": evidence_label,
        "sample_count": sample_count,
        "label_count": label_count,
        "clean_top1": _fmt(clean_top1) if clean_top1 is not None and label_count else "",
        "perturbed_top1": _fmt(perturbed_top1) if perturbed_top1 is not None and label_count else "",
        "top1_delta": _fmt((perturbed_top1 or 0.0) - (clean_top1 or 0.0)) if clean_top1 is not None and perturbed_top1 is not None and label_count else "",
        "clean_top5": _fmt(clean_top5) if clean_top5 is not None and label_count else "",
        "perturbed_top5": _fmt(perturbed_top5) if perturbed_top5 is not None and label_count else "",
        "top5_delta": _fmt((perturbed_top5 or 0.0) - (clean_top5 or 0.0)) if clean_top5 is not None and perturbed_top5 is not None and label_count else "",
        "prediction_change_rate": _fmt(prediction_change_rate),
        "seed": seed,
        "device": device,
        "injection_location": injection_location,
        "injection_boundary": injection_boundary,
    }


def derive_nonideality_summary_tables(
    trial_rows: list[dict[str, Any]],
    safe_top1_drop_threshold: float = 5.0,
    safe_top5_drop_threshold: float = 5.0,
    safe_prediction_change_threshold: float = 10.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in trial_rows:
        grouped[(str(row["variant"]), str(row["effect"]), str(row["sweep_variable"]), str(row["sweep_value"]))].append(row)

    by_severity: list[dict[str, Any]] = []
    measured_rows: list[dict[str, Any]] = []
    precision_rows: list[dict[str, Any]] = []
    for (variant, effect, variable, value), rows in sorted(grouped.items()):
        clean_top1 = [_float(row.get("clean_top1")) for row in rows if row.get("clean_top1") not in ("", None)]
        pert_top1 = [_float(row.get("perturbed_top1")) for row in rows if row.get("perturbed_top1") not in ("", None)]
        top1_delta = [_float(row.get("top1_delta")) for row in rows if row.get("top1_delta") not in ("", None)]
        top1_drop = [_float(row.get("top1_drop")) for row in rows if row.get("top1_drop") not in ("", None)]
        clean_top5 = [_float(row.get("clean_top5")) for row in rows if row.get("clean_top5") not in ("", None)]
        pert_top5 = [_float(row.get("perturbed_top5")) for row in rows if row.get("perturbed_top5") not in ("", None)]
        top5_delta = [_float(row.get("top5_delta")) for row in rows if row.get("top5_delta") not in ("", None)]
        top5_drop = [_float(row.get("top5_drop")) for row in rows if row.get("top5_drop") not in ("", None)]
        change = [_float(row.get("prediction_change_rate")) for row in rows]
        relative = [
            _float(row.get("mean_relative_error"))
            for row in rows
            if row.get("mean_relative_error") not in ("", None)
        ]
        p95_relative = [
            _float(row.get("p95_relative_error"))
            for row in rows
            if row.get("p95_relative_error") not in ("", None)
        ]
        seeds = sorted({str(row.get("trial_seed") or row.get("seed")) for row in rows if row.get("trial_seed") or row.get("seed")})
        sample_count = int(_float(rows[0].get("sample_count"), 0.0))
        label_count = int(_float(rows[0].get("label_count"), 0.0))
        evidence_label = str(rows[0].get("evidence_label", ""))
        if len(rows) > 1:
            evidence_label += "; repeated stochastic seed envelope" if effect in STOCHASTIC_EFFECTS else "; repeated trials"
        severity_row = {
            "variant": variant,
            "effect": effect,
            "sweep_variable": variable,
            "sweep_value": value,
            "trial_count": len(rows),
            "sample_count": sample_count,
            "label_count": label_count,
            "clean_top1_mean": _fmt(_mean(clean_top1)) if clean_top1 else "",
            "perturbed_top1_mean": _fmt(_mean(pert_top1)) if pert_top1 else "",
            "top1_delta_mean": _fmt(_mean(top1_delta)) if top1_delta else "",
            "top1_drop_mean": _fmt(_mean(top1_drop)) if top1_drop else "",
            "top1_drop_p05": _fmt(_percentile(top1_drop, 5)) if top1_drop else "",
            "top1_drop_p50": _fmt(_percentile(top1_drop, 50)) if top1_drop else "",
            "top1_drop_p95": _fmt(_percentile(top1_drop, 95)) if top1_drop else "",
            "clean_top5_mean": _fmt(_mean(clean_top5)) if clean_top5 else "",
            "perturbed_top5_mean": _fmt(_mean(pert_top5)) if pert_top5 else "",
            "top5_delta_mean": _fmt(_mean(top5_delta)) if top5_delta else "",
            "top5_drop_mean": _fmt(_mean(top5_drop)) if top5_drop else "",
            "top5_drop_p05": _fmt(_percentile(top5_drop, 5)) if top5_drop else "",
            "top5_drop_p50": _fmt(_percentile(top5_drop, 50)) if top5_drop else "",
            "top5_drop_p95": _fmt(_percentile(top5_drop, 95)) if top5_drop else "",
            "prediction_change_rate_mean": _fmt(_mean(change)),
            "prediction_change_rate_p05": _fmt(_percentile(change, 5)),
            "prediction_change_rate_p50": _fmt(_percentile(change, 50)),
            "prediction_change_rate_p95": _fmt(_percentile(change, 95)),
            "mean_relative_error_mean": f"{_mean(relative):.8f}" if relative else "",
            "p95_relative_error": f"{_percentile(p95_relative, 95):.8f}" if p95_relative else "",
            "seeds": ",".join(seeds),
            "device": str(rows[0].get("device", "")),
            "metric_kind": str(rows[0].get("metric_kind", "")),
            "evidence_label": evidence_label,
            "claim_boundary": DATASET_CLAIM_BOUNDARY,
        }
        by_severity.append(severity_row)
        measured = _measured_row(
            variant=variant,
            effect=effect,
            variable=variable,
            value=value,
            trials=sample_count,
            mean_relative_error=(
                _float(severity_row["mean_relative_error_mean"])
                if severity_row["mean_relative_error_mean"]
                else None
            ),
            p95_relative_error=(
                _float(severity_row["p95_relative_error"])
                if severity_row["p95_relative_error"]
                else None
            ),
            metric_kind=severity_row["metric_kind"],
            evidence_label=evidence_label,
            sample_count=sample_count,
            label_count=label_count,
            clean_top1=_float(severity_row["clean_top1_mean"]) if severity_row["clean_top1_mean"] else None,
            perturbed_top1=_float(severity_row["perturbed_top1_mean"]) if severity_row["perturbed_top1_mean"] else None,
            clean_top5=_float(severity_row["clean_top5_mean"]) if severity_row["clean_top5_mean"] else None,
            perturbed_top5=_float(severity_row["perturbed_top5_mean"]) if severity_row["perturbed_top5_mean"] else None,
            prediction_change_rate=_float(severity_row["prediction_change_rate_mean"]),
            seed=severity_row["seeds"],
            device=severity_row["device"],
            injection_location=str(rows[0].get("injection_location", "")),
            injection_boundary=str(rows[0].get("injection_boundary", "")),
        )
        measured_rows.append(measured)
        if effect == "uniform_converter_quantization":
            precision_rows.append(
                {
                    "variant": variant,
                    "adc_dac_bits": value,
                    "sample_count": sample_count,
                    "label_count": label_count,
                    "clean_top1": measured["clean_top1"],
                    "perturbed_top1": measured["perturbed_top1"],
                    "top1_delta": measured["top1_delta"],
                    "clean_top5": measured["clean_top5"],
                    "perturbed_top5": measured["perturbed_top5"],
                    "top5_delta": measured["top5_delta"],
                    "prediction_change_rate": measured["prediction_change_rate"],
                    "seed": measured["seed"],
                    "device": measured["device"],
                    "injection_location": measured["injection_location"],
                    "injection_boundary": measured["injection_boundary"],
                    "evidence_label": measured["evidence_label"],
                }
            )

    safe_rows, failure_rows = _derive_safe_regions(
        by_severity,
        safe_top1_drop_threshold=safe_top1_drop_threshold,
        safe_top5_drop_threshold=safe_top5_drop_threshold,
        safe_prediction_change_threshold=safe_prediction_change_threshold,
    )
    return measured_rows, precision_rows, by_severity, safe_rows, failure_rows


def _derive_safe_regions(
    by_severity: list[dict[str, Any]],
    safe_top1_drop_threshold: float,
    safe_top5_drop_threshold: float,
    safe_prediction_change_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in by_severity:
        grouped[(str(row["variant"]), str(row["effect"]))].append(row)
    safe_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    for (variant, effect), rows in sorted(grouped.items()):
        higher_value_safer = effect == "uniform_converter_quantization"
        sorted_rows = sorted(rows, key=lambda row: _float(row["sweep_value"]), reverse=higher_value_safer)
        direction = "higher_value_safer_minimum_safe_value_reported" if higher_value_safer else "higher_value_more_severe_maximum_safe_value_reported"
        safe_candidates: list[dict[str, Any]] = []
        first_failure: dict[str, Any] | None = None
        previous_safe_value = ""
        for row in sorted_rows:
            top1_drop = _float(row.get("top1_drop_mean"))
            top5_drop = _float(row.get("top5_drop_mean"))
            change = _float(row.get("prediction_change_rate_mean"))
            failures: list[str] = []
            if top1_drop > safe_top1_drop_threshold:
                failures.append("top1_drop")
            if top5_drop > safe_top5_drop_threshold:
                failures.append("top5_drop")
            if change > safe_prediction_change_threshold:
                failures.append("prediction_change_rate")
            if failures:
                if first_failure is None:
                    first_failure = {**row, "failure_reason": ";".join(failures), "previous_safe_sweep_value": previous_safe_value}
            else:
                safe_candidates.append(row)
                previous_safe_value = str(row["sweep_value"])
        if safe_candidates:
            safe_value = safe_candidates[-1]["sweep_value"]
            safe_status = "safe_region_observed_within_sweep"
        else:
            safe_value = ""
            safe_status = "no_sweep_value_safe_within_threshold"
        if first_failure is None:
            failure_reason = ""
            first_failure_value = ""
            previous_value = previous_safe_value
        else:
            failure_reason = str(first_failure["failure_reason"])
            first_failure_value = str(first_failure["sweep_value"])
            previous_value = str(first_failure.get("previous_safe_sweep_value", ""))
        template = rows[0]
        safe_rows.append(
            {
                "variant": variant,
                "effect": effect,
                "safe_top1_drop_threshold": safe_top1_drop_threshold,
                "safe_top5_drop_threshold": safe_top5_drop_threshold,
                "safe_prediction_change_threshold": safe_prediction_change_threshold,
                "safe_sweep_variable": template["sweep_variable"],
                "safe_sweep_value": safe_value,
                "safe_direction": direction,
                "safe_status": safe_status if first_failure is not None else "all_sweep_values_safe_within_threshold",
                "sample_count": template["sample_count"],
                "label_count": template["label_count"],
                "trial_count": max(int(_float(row.get("trial_count"), 1)) for row in rows),
                "evidence_label": template["evidence_label"],
                "claim_boundary": DATASET_CLAIM_BOUNDARY,
            }
        )
        failure_rows.append(
            {
                "variant": variant,
                "effect": effect,
                "first_failure_sweep_variable": template["sweep_variable"],
                "first_failure_sweep_value": first_failure_value,
                "failure_reason": failure_reason,
                "previous_safe_sweep_value": previous_value,
                "safe_direction": direction,
                "sample_count": template["sample_count"],
                "label_count": template["label_count"],
                "trial_count": max(int(_float(row.get("trial_count"), 1)) for row in rows),
                "evidence_label": template["evidence_label"],
                "claim_boundary": DATASET_CLAIM_BOUNDARY,
            }
        )
    return safe_rows, failure_rows


def _run_dataset_mode(
    output_dir: pathlib.Path,
    config: dict[str, Any],
    dataset_root: pathlib.Path,
    subset_file: pathlib.Path,
    max_samples: int | None,
    seed: int,
    device_request: str,
    pretrained: bool,
    model_variant: str,
    operator_activity_csv: pathlib.Path | None,
    injection_boundary: str,
    min_boundary_coverage: float,
    batch_size: int,
    save_logits: str,
    save_prediction_detail: str,
    repeat_seeds: list[int],
    safe_top1_drop_threshold: float,
    safe_top5_drop_threshold: float,
    safe_prediction_change_threshold: float,
    selected_effects: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    missing = [name for name in ["torch", "timm", "PIL", "numpy"] if not _available(name)]
    if missing:
        raise RuntimeError(f"Missing Python packages for dataset mode: {', '.join(missing)}")

    import numpy as np  # type: ignore
    import timm  # type: ignore
    import torch  # type: ignore
    from timm.data import create_transform, resolve_data_config  # type: ignore

    rng = random.Random(seed)
    device, backend, device_reason = select_device(torch, device_request)
    _configure_torch_determinism(torch)
    _seed_torch_rng(torch, seed, device)
    samples = _subset_rows(dataset_root, subset_file, max_samples)
    labels = _labels(samples)
    raw_dir = ensure_dir(output_dir / "raw")
    prediction_csv = raw_dir / "nonideality_prediction_changes.csv"
    topk_margin_csv = raw_dir / "nonideality_prediction_topk_margin.csv"
    trial_rows: list[dict[str, Any]] = []
    clean_npz: dict[str, Any] = {}
    perturbed_npz: dict[str, Any] = {}
    variants = [v for v in variants_from_config(config) if model_variant == "all" or v["variant"] == model_variant]
    if not variants:
        raise ValueError(f"Unknown model variant requested: {model_variant}")

    boundary_records: list[dict[str, Any]] = []
    preprocess_records: list[dict[str, Any]] = []
    batch_size = max(1, int(batch_size))

    topk_margin_context = (
        topk_margin_csv.open("w", encoding="utf-8", newline="")
        if save_prediction_detail == "topk-margin"
        else contextlib.nullcontext(None)
    )
    with prediction_csv.open("w", encoding="utf-8", newline="") as f_prediction, topk_margin_context as f_topk_margin:
        prediction_writer = csv.DictWriter(
            f_prediction, fieldnames=PREDICTION_CHANGE_FIELDS, lineterminator="\n"
        )
        prediction_writer.writeheader()
        topk_margin_writer = None
        if f_topk_margin is not None:
            topk_margin_writer = csv.DictWriter(
                f_topk_margin, fieldnames=PREDICTION_TOPK_MARGIN_FIELDS, lineterminator="\n"
            )
            topk_margin_writer.writeheader()
        for variant in variants:
            resolution = int(variant["input_resolution"])
            model = timm.create_model(variant["timm_model"], pretrained=pretrained).eval()
            checkpoint_sha256 = _model_state_sha256(model)
            pretrained_cfg = _jsonable_config(getattr(model, "pretrained_cfg", {}) or {})
            model = model.to(device)
            data_config = resolve_data_config({}, model=model)
            transform = create_transform(**data_config, is_training=False)
            preprocess_records.append(
                {
                    "model_variant": variant["variant"],
                    "timm_model": variant["timm_model"],
                    "preprocess_source": "timm.data.resolve_data_config/create_transform",
                    "data_config": _jsonable_config(data_config),
                    "batch_size": batch_size,
                    "pretrained": pretrained,
                    "pretrained_cfg": pretrained_cfg,
                    "checkpoint_state_sha256": checkpoint_sha256,
                }
            )
            module_names = {name for name, _module in model.named_modules() if name}
            linear_names = {name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}
            if injection_boundary in {"hpat-mapping", "reasonable-max", "maximal-all-mac"}:
                op_csv = operator_activity_csv or REPO_ROOT / "tables" / "mobilevit_operator_activity.csv"
                if not op_csv.exists():
                    raise ValueError(f"HPAT mapping boundary requires operator activity CSV: {op_csv}")
                boundary_builder = (
                    boundary_from_operator_rows
                    if injection_boundary == "hpat-mapping"
                    else (reasonable_max_boundary if injection_boundary == "reasonable-max" else maximal_all_mac_boundary)
                )
                boundary = boundary_builder(read_csv(op_csv), model_variant=variant["variant"], available_module_names=module_names)
                boundary["operator_activity_csv"] = relative(op_csv)
                boundary["operator_activity_csv_sha256"] = sha256_file(op_csv)
                if boundary["matched_layer_count"] <= 0 or float(boundary["coverage"]) < min_boundary_coverage:
                    raise ValueError(
                        "HPAT mapping injection boundary coverage is insufficient for "
                        f"{variant['variant']}: coverage={boundary['coverage']:.4f}, "
                        f"matched={boundary['matched_layer_count']}, required>={min_boundary_coverage:.4f}"
                    )
                raw_allowed_module_names = set(boundary["matched_layers"])
                allowed_module_names = (
                    _collapse_nested_module_names(raw_allowed_module_names)
                    if injection_boundary in {"reasonable-max", "maximal-all-mac"}
                    else raw_allowed_module_names
                )
                boundary["raw_matched_layer_count"] = len(raw_allowed_module_names)
                boundary["injection_site_count"] = len(allowed_module_names)
                boundary["injection_site_policy"] = (
                    "outermost-selected-module; descendants suppressed to avoid nested duplicate injection"
                    if injection_boundary in {"reasonable-max", "maximal-all-mac"}
                    else "matched module outputs"
                )
                boundary["injection_sites"] = sorted(allowed_module_names)
                evidence_kind = (
                    "dataset-coupled MobileViT accuracy fixed subset"
                    if injection_boundary == "hpat-mapping"
                    else "calibrated-proxy-v2 non-overlapping module-output diagnostic; not internal optical-operator accuracy evidence"
                )
            else:
                boundary = all_linear_smoke_boundary(variant["variant"], module_names, linear_names)
                allowed_module_names = set(boundary["matched_layers"])
                evidence_kind = "all-linear smoke perturbation; not HPAT-mapping accuracy evidence"
            boundary_records.append(boundary)

            input_batches = _prepare_input_batches(samples, resolution, torch, transform, batch_size)
            clean_logits_batches = []
            clean_top1: list[list[int]] = []
            clean_top5: list[list[int]] = []
            clean_top1_confidence: list[float] = []
            clean_top1_margin: list[float] = []
            for _start, cpu_inputs in input_batches:
                logits = _forward_logits(model, cpu_inputs.to(device), torch, device)
                clean_logits_batches.append(logits)
                batch_top5, _batch_probs, batch_confidence, batch_margin = _topk_detail(logits, torch, 5)
                clean_top5.extend(batch_top5)
                clean_top1.extend([[row[0]] for row in batch_top5])
                clean_top1_confidence.extend(batch_confidence)
                clean_top1_margin.extend(batch_margin)
            clean_logits = torch.cat(clean_logits_batches, dim=0)
            variant_key = _sanitize_key(variant["variant"])
            if save_logits in {"summary", "full"}:
                clean_npz[f"{variant_key}_clean_logits"] = clean_logits.numpy()
            clean_top1_acc, label_count = _accuracy(clean_top1, labels)
            clean_top5_acc, _ = _accuracy(clean_top5, labels)
            metric_kind = "top-1/top-5 accuracy delta on fixed labeled subset" if label_count else "logit drift on fixed unlabeled subset"
            evidence_label = evidence_kind if label_count else evidence_kind + "; unlabeled logit-drift only"
            injection_location = (
                "HPAT mapped module outputs"
                if injection_boundary in {"hpat-mapping", "reasonable-max", "maximal-all-mac"}
                else "all torch.nn.Linear outputs; smoke only"
            )

            for effect, variable, values in _selected_sweep_plan(config, selected_effects):
                for value in values:
                    seeds_for_effect = _trial_seeds(effect, repeat_seeds, seed)
                    for trial_index, trial_seed in enumerate(seeds_for_effect):
                        # Common random numbers: a seed follows one perturbation direction across
                        # the severity sweep. Including `value` here made adjacent dose points use
                        # unrelated noise/device patterns and produced visually erratic curves.
                        perturbation_seed = _trial_torch_seed(trial_seed, variant["variant"], effect)
                        _seed_torch_rng(torch, perturbation_seed, device)
                        perturb_config = dict(config.get("nonideality", {}))
                        perturb_config["_injection_site_count"] = len(allowed_module_names)
                        perturb_fn = _make_perturb_fn(effect, value, torch, rng, perturb_config)
                        setattr(perturb_fn, "_allowed_module_names", allowed_module_names)
                        pert_top1: list[list[int]] = []
                        pert_top5: list[list[int]] = []
                        numerator = 0.0
                        denominator = 0.0
                        perturbed_batches = []
                        for start, cpu_inputs in input_batches:
                            perturbed_logits = _forward_logits(model, cpu_inputs.to(device), torch, device, perturb_fn)
                            clean_slice = clean_logits[start : start + perturbed_logits.shape[0]]
                            numerator += torch.sum(torch.abs(perturbed_logits - clean_slice)).item()
                            denominator += torch.sum(torch.abs(clean_slice)).item()
                            batch_top5, _batch_probs, batch_confidence, batch_margin = _topk_detail(perturbed_logits, torch, 5)
                            batch_top1 = [[row[0]] for row in batch_top5]
                            pert_top1.extend(batch_top1)
                            pert_top5.extend(batch_top5)
                            if save_logits == "full":
                                perturbed_batches.append(perturbed_logits.numpy())
                            for offset, preds in enumerate(batch_top1):
                                sample_index = start + offset
                                label = labels[sample_index]
                                sample = samples[sample_index]
                                clean_top5_for_sample = clean_top5[sample_index]
                                pert_top5_for_sample = batch_top5[offset]
                                clean_label_in_top5 = "" if label is None else int(label in clean_top5_for_sample)
                                pert_label_in_top5 = "" if label is None else int(label in pert_top5_for_sample)
                                prediction_writer.writerow(
                                    {
                                        "variant": variant["variant"],
                                        "trial_index": trial_index,
                                        "trial_seed": trial_seed,
                                        "sample_index": sample_index,
                                        "image_path": _sample_relpath(pathlib.Path(sample["path"]), dataset_root),
                                        "label": "" if label is None else label,
                                        "effect": effect,
                                        "sweep_variable": variable,
                                        "sweep_value": value,
                                        "clean_top1": clean_top1[sample_index][0],
                                        "perturbed_top1": preds[0],
                                        "changed": int(clean_top1[sample_index][0] != preds[0]),
                                        "clean_correct_top1": "" if label is None else int(clean_top1[sample_index][0] == label),
                                        "perturbed_correct_top1": "" if label is None else int(preds[0] == label),
                                    }
                                )
                                if topk_margin_writer is not None:
                                    topk_margin_writer.writerow(
                                        {
                                            "variant": variant["variant"],
                                            "trial_index": trial_index,
                                            "trial_seed": trial_seed,
                                            "sample_index": sample_index,
                                            "image_path": _sample_relpath(pathlib.Path(sample["path"]), dataset_root),
                                            "label": "" if label is None else label,
                                            "class_name": sample.get("class_name", ""),
                                            "synset": sample.get("synset", ""),
                                            "source_id": sample.get("source_id", ""),
                                            "effect": effect,
                                            "sweep_variable": variable,
                                            "sweep_value": value,
                                            "clean_top1": clean_top1[sample_index][0],
                                            "perturbed_top1": preds[0],
                                            "changed": int(clean_top1[sample_index][0] != preds[0]),
                                            "clean_top5": _topk_string(clean_top5_for_sample),
                                            "perturbed_top5": _topk_string(pert_top5_for_sample),
                                            "clean_label_in_top5": clean_label_in_top5,
                                            "perturbed_label_in_top5": pert_label_in_top5,
                                            "clean_correct_top1": "" if label is None else int(clean_top1[sample_index][0] == label),
                                            "perturbed_correct_top1": "" if label is None else int(preds[0] == label),
                                            "clean_correct_top5": clean_label_in_top5,
                                            "perturbed_correct_top5": pert_label_in_top5,
                                            "clean_top1_confidence": f"{clean_top1_confidence[sample_index]:.8f}",
                                            "perturbed_top1_confidence": f"{batch_confidence[offset]:.8f}",
                                            "clean_top1_margin": f"{clean_top1_margin[sample_index]:.8f}",
                                            "perturbed_top1_margin": f"{batch_margin[offset]:.8f}",
                                            "margin_delta": f"{batch_margin[offset] - clean_top1_margin[sample_index]:.8f}",
                                            "top5_jaccard": f"{_jaccard(clean_top5_for_sample, pert_top5_for_sample):.8f}",
                                            "injection_boundary": injection_boundary,
                                            "evidence_label": evidence_label,
                                            "claim_boundary": DATASET_CLAIM_BOUNDARY,
                                        }
                                    )
                        if save_logits == "full":
                            perturbed_key = f"{variant_key}_{_sanitize_key(effect)}_{_sanitize_key(value)}_seed_{trial_seed}"
                            perturbed_npz[perturbed_key] = np.concatenate(perturbed_batches, axis=0)
                        pert_top1_acc, _ = _accuracy(pert_top1, labels)
                        pert_top5_acc, _ = _accuracy(pert_top5, labels)
                        changed = [int(a[0] != b[0]) for a, b in zip(clean_top1, pert_top1)]
                        change_rate = 100.0 * sum(changed) / max(len(changed), 1)
                        mean_delta = float(numerator / max(denominator, 1e-12))
                        trial_row = _measured_row(
                            variant=variant["variant"],
                            effect=effect,
                            variable=variable,
                            value=value,
                            trials=len(samples),
                            mean_relative_error=mean_delta if not label_count else None,
                            p95_relative_error=mean_delta if not label_count else None,
                            metric_kind=metric_kind,
                            evidence_label=evidence_label,
                            sample_count=len(samples),
                            label_count=label_count,
                            clean_top1=clean_top1_acc if label_count else None,
                            perturbed_top1=pert_top1_acc if label_count else None,
                            clean_top5=clean_top5_acc if label_count else None,
                            perturbed_top5=pert_top5_acc if label_count else None,
                            prediction_change_rate=change_rate,
                            seed=trial_seed,
                            device=backend,
                            injection_location=injection_location,
                            injection_boundary=injection_boundary,
                        )
                        trial_row.update(
                            {
                                "trial_index": trial_index,
                                "trial_seed": trial_seed,
                                "top1_drop": _fmt(max(0.0, clean_top1_acc - pert_top1_acc)) if label_count else "",
                                "top5_drop": _fmt(max(0.0, clean_top5_acc - pert_top5_acc)) if label_count else "",
                                "claim_boundary": DATASET_CLAIM_BOUNDARY,
                            }
                        )
                        trial_rows.append(trial_row)

            del model
            del input_batches
            del clean_logits_batches
            del clean_logits
    measured_rows, precision_rows, by_severity_rows, safe_rows, failure_rows = derive_nonideality_summary_tables(
        trial_rows,
        safe_top1_drop_threshold=safe_top1_drop_threshold,
        safe_top5_drop_threshold=safe_top5_drop_threshold,
        safe_prediction_change_threshold=safe_prediction_change_threshold,
    )

    raw_outputs = [relative(prediction_csv)]
    if save_prediction_detail == "topk-margin":
        raw_outputs.append(relative(topk_margin_csv))
    if save_logits in {"summary", "full"}:
        import numpy as np  # type: ignore

        clean_npz_path = raw_dir / "nonideality_logits_clean.npz"
        np.savez_compressed(clean_npz_path, **clean_npz)
        raw_outputs.append(relative(clean_npz_path))
    if save_logits == "full":
        import numpy as np  # type: ignore

        perturbed_npz_path = raw_dir / "nonideality_logits_perturbed.npz"
        np.savez_compressed(perturbed_npz_path, **perturbed_npz)
        raw_outputs.append(relative(perturbed_npz_path))
    boundary_manifest = output_dir / "nonideality_injection_boundary_manifest.json"
    write_json(
        boundary_manifest,
        {
            "injection_boundary": injection_boundary,
            "min_boundary_coverage": min_boundary_coverage,
            "records": boundary_records,
            "claim_eligible": injection_boundary == "hpat-mapping",
            "claim_boundary": DATASET_CLAIM_BOUNDARY,
        },
    )
    raw_outputs.append(relative(boundary_manifest))
    meta = {
        "device": backend,
        "device_reason": device_reason,
        "torch_version": getattr(torch, "__version__", "unknown"),
        "timm_version": getattr(timm, "__version__", "unknown"),
        "numpy_version": getattr(np, "__version__", "unknown"),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "rng_policy": (
            "synchronize selected device, then explicitly seed torch global and MPS RNG streams "
            "once before model construction and before every variant/effect/trial perturbation"
        ),
        "floating_diagnostic_policy": (
            "For labelled paper runs, accuracy/transition metrics are canonical. Logit-relative-error summary "
            "fields are omitted, and per-sample confidence/margin detail is retained only as a noncanonical "
            "local diagnostic because long MPS perturbed forwards are not byte-stable at that float granularity."
        ),
        "sample_count": len(samples),
        "label_count": sum(label is not None for label in labels),
        "batch_size": batch_size,
        "save_logits": save_logits,
        "save_prediction_detail": save_prediction_detail,
        "repeat_seeds": repeat_seeds,
        "safe_thresholds": {
            "top1_drop": safe_top1_drop_threshold,
            "top5_drop": safe_top5_drop_threshold,
            "prediction_change_rate": safe_prediction_change_threshold,
        },
        "raw_outputs": raw_outputs,
        "injection_boundary": injection_boundary,
        "boundary_records": boundary_records,
        "preprocess_records": preprocess_records,
        "claim_boundary": DATASET_CLAIM_BOUNDARY,
    }
    return measured_rows, precision_rows, trial_rows, by_severity_rows, safe_rows, failure_rows, meta


def run(
    output_dir: pathlib.Path,
    config_path: pathlib.Path,
    dataset_root: pathlib.Path | None = None,
    subset_file: pathlib.Path | None = None,
    max_samples: int | None = None,
    seed: int | None = None,
    device: str = "auto",
    pretrained: bool = False,
    model_variant: str = "all",
    operator_activity_csv: pathlib.Path | None = None,
    injection_boundary: str = "hpat-mapping",
    min_boundary_coverage: float = 0.5,
    batch_size: int = 32,
    save_logits: str = "full",
    save_prediction_detail: str = "basic",
    repeat_seeds: str | list[int] | None = None,
    safe_top1_drop_threshold: float = 5.0,
    safe_top5_drop_threshold: float = 5.0,
    safe_prediction_change_threshold: float = 10.0,
    selected_effects: str | list[str] | set[str] | None = None,
) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    config = load_json(config_path)
    seed = int(seed if seed is not None else config.get("seed", 1))
    repeat_seed_values = _parse_repeat_seeds(repeat_seeds, seed)
    if isinstance(selected_effects, str):
        selected_effect_values = {item.strip() for item in selected_effects.split(",") if item.strip()}
    else:
        selected_effect_values = set(selected_effects or [])
    save_logits = save_logits.lower()
    if save_logits not in {"summary", "none", "full"}:
        raise ValueError("--save-logits must be one of summary, none, or full")
    save_prediction_detail = save_prediction_detail.lower()
    if save_prediction_detail not in {"basic", "topk-margin"}:
        raise ValueError("--save-prediction-detail must be one of basic or topk-margin")
    dataset_mode = dataset_root is not None or subset_file is not None
    out_csv = tables_dir / "nonideality_accuracy_sweep.csv"
    project_csv = REPO_ROOT / "tables" / "nonideality_accuracy_sweep.csv"
    write_project = project_writes_enabled()
    manifest_path = output_dir / "nonideality_accuracy_sweep_manifest.json"
    manifest = base_manifest(
        "nonideality_accuracy_sweep",
        "dataset-coupled accuracy sweep" if dataset_mode else "modelled/analytical non-ideality sensitivity",
    )
    manifest.update(
        {
            "config": relative(config_path),
            "config_sha256": sha256_file(config_path),
            "dataset_root": relative(dataset_root) if dataset_root else "",
            "subset_file": relative(subset_file) if subset_file else "",
            "subset_file_sha256": sha256_file(subset_file) if subset_file else None,
            "max_samples": max_samples,
            "seed": seed,
            "repeat_seeds": repeat_seed_values,
            "selected_effects": sorted(selected_effect_values),
            "requested_device": device,
            "pretrained": pretrained,
            "model_variant": model_variant,
            "operator_activity_csv": relative(operator_activity_csv) if operator_activity_csv else "",
            "operator_activity_csv_sha256": sha256_file(operator_activity_csv) if operator_activity_csv else None,
            "injection_boundary": injection_boundary,
            "min_boundary_coverage": min_boundary_coverage,
            "batch_size": batch_size,
            "save_logits": save_logits,
            "save_prediction_detail": save_prediction_detail,
            "safe_thresholds": {
                "top1_drop": safe_top1_drop_threshold,
                "top5_drop": safe_top5_drop_threshold,
                "prediction_change_rate": safe_prediction_change_threshold,
            },
            "claim_boundary": DATASET_CLAIM_BOUNDARY if dataset_mode else manifest["claim_boundary"],
        }
    )
    if dataset_mode:
        if not dataset_root or not subset_file:
            manifest.update(
                {
                    "status": "blocked",
                    "blocked_reason": "Dataset mode requires both --dataset-root and --subset-file.",
                    "promotion_note": "Provide a fixed subset before collecting accuracy-coupled non-ideality evidence.",
                }
            )
            write_json(manifest_path, manifest)
            raise ValueError(manifest["blocked_reason"])
        try:
            rows, precision_rows, trial_rows, by_severity_rows, safe_rows, failure_rows, dataset_meta = _run_dataset_mode(
                output_dir,
                config,
                dataset_root,
                subset_file,
                max_samples,
                seed,
                device,
                pretrained,
                model_variant,
                operator_activity_csv,
                injection_boundary,
                min_boundary_coverage,
                batch_size,
                save_logits,
                save_prediction_detail,
                repeat_seed_values,
                safe_top1_drop_threshold,
                safe_top5_drop_threshold,
                safe_prediction_change_threshold,
                selected_effect_values,
            )
        except ValueError as exc:
            manifest.update(
                {
                    "status": "blocked",
                    "blocked_reason": str(exc),
                    "promotion_note": "Dataset mode is blocked until the injection boundary is aligned with HPAT mapping coverage requirements.",
                    "caffeinate_used": False,
                    "caffeinate_reason": "Not used; blocked before a long dataset run.",
                }
            )
            write_json(manifest_path, manifest)
            raise
        measured_csv = tables_dir / "nonideality_accuracy_measured.csv"
        project_measured_csv = REPO_ROOT / "tables" / "nonideality_accuracy_measured.csv"
        precision_csv = tables_dir / "precision_accuracy_sweep.csv"
        project_precision_csv = REPO_ROOT / "tables" / "precision_accuracy_sweep.csv"
        trials_csv = tables_dir / "nonideality_accuracy_trials.csv"
        project_trials_csv = REPO_ROOT / "tables" / "nonideality_accuracy_trials.csv"
        by_severity_csv = tables_dir / "nonideality_accuracy_by_severity.csv"
        project_by_severity_csv = REPO_ROOT / "tables" / "nonideality_accuracy_by_severity.csv"
        safe_csv = tables_dir / "nonideality_accuracy_safe_region.csv"
        project_safe_csv = REPO_ROOT / "tables" / "nonideality_accuracy_safe_region.csv"
        failure_csv = tables_dir / "nonideality_accuracy_failure_thresholds.csv"
        project_failure_csv = REPO_ROOT / "tables" / "nonideality_accuracy_failure_thresholds.csv"
        write_csv(out_csv, rows, MEASURED_NONIDEALITY_FIELDS)
        write_csv(measured_csv, rows, MEASURED_NONIDEALITY_FIELDS)
        write_csv(precision_csv, precision_rows, PRECISION_ACCURACY_FIELDS)
        write_csv(trials_csv, trial_rows, TRIAL_NONIDEALITY_FIELDS)
        write_csv(by_severity_csv, by_severity_rows, BY_SEVERITY_FIELDS)
        write_csv(safe_csv, safe_rows, SAFE_REGION_FIELDS)
        write_csv(failure_csv, failure_rows, FAILURE_THRESHOLD_FIELDS)
        project_outputs: list[pathlib.Path] = []
        if write_project:
            project_rows = [
                (project_csv, rows, MEASURED_NONIDEALITY_FIELDS),
                (project_measured_csv, rows, MEASURED_NONIDEALITY_FIELDS),
                (project_precision_csv, precision_rows, PRECISION_ACCURACY_FIELDS),
                (project_trials_csv, trial_rows, TRIAL_NONIDEALITY_FIELDS),
                (project_by_severity_csv, by_severity_rows, BY_SEVERITY_FIELDS),
                (project_safe_csv, safe_rows, SAFE_REGION_FIELDS),
                (project_failure_csv, failure_rows, FAILURE_THRESHOLD_FIELDS),
            ]
            for project_path, project_rows_to_write, project_fields in project_rows:
                write_csv(project_path, project_rows_to_write, project_fields)
                project_outputs.append(project_path)
        if injection_boundary == "hpat-mapping":
            run_status = "ok"
            evidence_tier = "fixed-subset local accuracy"
            claim_eligible = True
            promotion_note = (
                "Supports fixed-subset accuracy-coupled claims only within the fixed subset, model, "
                "pretrained/checkpoint state, device, and hook-based injection boundary recorded here. "
                "This is not full ImageNet robustness, silicon validation, or edge/mobile deployment evidence."
            )
        elif injection_boundary == "reasonable-max":
            run_status = "paper_eligible_with_limitations"
            evidence_tier = "local/modelled module-output diagnostic"
            claim_eligible = True
            promotion_note = (
                "Supports only the paper's bounded reasonable-high module-output sensitivity diagnostic. "
                "It is not physical optical-operator injection, full ImageNet robustness, silicon validation, "
                "or measured edge/mobile deployment evidence."
            )
        else:
            run_status = "smoke"
            evidence_tier = "engineering diagnostic"
            claim_eligible = False
            promotion_note = (
                "The selected injection boundary is engineering-only and cannot support HPAT-mapped claims."
            )

        manifest.update(
            {
                "status": run_status,
                "evidence_tier": evidence_tier,
                "claim_eligible": claim_eligible,
                "outputs": [
                    relative(path)
                    for path in [
                        out_csv,
                        measured_csv,
                        precision_csv,
                        trials_csv,
                        by_severity_csv,
                        safe_csv,
                        failure_csv,
                    ]
                ]
                + [relative(path) for path in project_outputs]
                + dataset_meta["raw_outputs"],
                "project_write_performed": write_project,
                "row_count": len(rows),
                "trial_row_count": len(trial_rows),
                "by_severity_row_count": len(by_severity_rows),
                "safe_region_row_count": len(safe_rows),
                "failure_threshold_row_count": len(failure_rows),
                "precision_row_count": len(precision_rows),
                "dataset": dataset_meta,
                "promotion_note": promotion_note,
                "caffeinate_used": os.environ.get("HPAT_CAFFEINATE_USED") == "1",
                "caffeinate_reason": (
                    "Caller set HPAT_CAFFEINATE_USED=1; command was expected to be wrapped in caffeinate."
                    if os.environ.get("HPAT_CAFFEINATE_USED") == "1"
                    else "Not used by this script directly; wrap long dataset runs in caffeinate."
                ),
            }
        )
        write_json(manifest_path, manifest)
        result = {
            "csv": out_csv,
            "measured_csv": measured_csv,
            "precision_csv": precision_csv,
            "trials_csv": trials_csv,
            "by_severity_csv": by_severity_csv,
            "safe_region_csv": safe_csv,
            "failure_thresholds_csv": failure_csv,
            "manifest": manifest_path,
        }
        if write_project:
            result["project_csv"] = project_csv
        return result

    rows = nonideality_rows(config)
    write_csv(out_csv, rows, NONIDEALITY_FIELDS)
    project_outputs = []
    if write_project:
        write_csv(project_csv, rows, NONIDEALITY_FIELDS)
        project_outputs.append(project_csv)
    manifest.update(
        {
            "status": "proxy",
            "outputs": [relative(out_csv)] + [relative(path) for path in project_outputs],
            "project_write_performed": write_project,
            "row_count": len(rows),
            "promotion_note": "Proxy transfer sensitivity only unless connected to real MobileViT logits or simulator transfer matrices.",
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short analytical/modelled sweep.",
        }
    )
    write_json(manifest_path, manifest)
    result = {"csv": out_csv, "manifest": manifest_path}
    if write_project:
        result["project_csv"] = project_csv
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"))
    parser.add_argument("--dataset-root", default="")
    parser.add_argument("--subset-file", default="")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--model-variant", default="all")
    parser.add_argument("--operator-activity-csv", default="")
    parser.add_argument("--injection-boundary", default="hpat-mapping", choices=["hpat-mapping", "reasonable-max", "maximal-all-mac", "all-linear-smoke"])
    parser.add_argument("--min-boundary-coverage", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-logits", default="full", choices=["summary", "none", "full"])
    parser.add_argument("--save-prediction-detail", default="basic", choices=["basic", "topk-margin"])
    parser.add_argument("--repeat-seeds", default="")
    parser.add_argument("--safe-top1-drop-threshold", type=float, default=5.0)
    parser.add_argument("--safe-top5-drop-threshold", type=float, default=5.0)
    parser.add_argument("--safe-prediction-change-threshold", type=float, default=10.0)
    parser.add_argument("--effects", default="", help="Comma-separated effect names; default runs the full configured sweep")
    args = parser.parse_args()
    outputs = run(
        pathlib.Path(args.output_dir),
        pathlib.Path(args.config),
        pathlib.Path(args.dataset_root) if args.dataset_root else None,
        pathlib.Path(args.subset_file) if args.subset_file else None,
        args.max_samples,
        args.seed,
        args.device,
        args.pretrained,
        args.model_variant,
        pathlib.Path(args.operator_activity_csv) if args.operator_activity_csv else None,
        args.injection_boundary,
        args.min_boundary_coverage,
        args.batch_size,
        args.save_logits,
        args.save_prediction_detail,
        args.repeat_seeds,
        args.safe_top1_drop_threshold,
        args.safe_top5_drop_threshold,
        args.safe_prediction_change_threshold,
        args.effects,
    )
    print(json.dumps({k: relative(v) for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
