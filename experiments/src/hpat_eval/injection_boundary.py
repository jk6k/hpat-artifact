from __future__ import annotations

from typing import Any


BOUNDARY_VERSION = "hpat-mapping-v1"
MAXIMAL_BOUNDARY_VERSION = "maximal-all-mac-v1"

PDPU_CANDIDATE_GROUPS = {
    "pointwise_projection",
    "qkv_projection",
    "attention_score",
    "attention_value",
    "attention_output_projection",
    "ffn_linear",
    "classifier_linear",
}


def boundary_from_operator_rows(
    rows: list[dict[str, Any]],
    *,
    model_variant: str,
    available_module_names: set[str],
) -> dict[str, Any]:
    candidate_rows = [
        row
        for row in rows
        if row.get("model") == model_variant
        and row.get("pdpu_candidate") in {"yes", "partial"}
        and row.get("op_group") in PDPU_CANDIDATE_GROUPS
        and row.get("layer_name")
    ]
    electronic_rows = [
        row
        for row in rows
        if row.get("model") == model_variant
        and row.get("execution_domain") == "electronic remainder"
        and row.get("layer_name")
    ]
    allowlist = sorted({str(row["layer_name"]) for row in candidate_rows})
    matched = sorted(name for name in allowlist if name in available_module_names)
    missing = sorted(name for name in allowlist if name not in available_module_names)
    candidate_groups = sorted({str(row.get("op_group", "")) for row in candidate_rows if row.get("op_group")})
    missing_groups = sorted(PDPU_CANDIDATE_GROUPS - set(candidate_groups))
    coverage = len(matched) / max(len(allowlist), 1)
    return {
        "boundary_version": BOUNDARY_VERSION,
        "model_variant": model_variant,
        "mode": "hpat-mapping",
        "candidate_layer_count": len(allowlist),
        "matched_layer_count": len(matched),
        "missing_layer_count": len(missing),
        "coverage": coverage,
        "matched_layers": matched,
        "missing_layers": missing,
        "candidate_groups": candidate_groups,
        "missing_mapped_groups": missing_groups,
        "excluded_electronic_groups": sorted({str(row.get("op_group", "")) for row in electronic_rows if row.get("op_group")}),
    }


def all_linear_smoke_boundary(model_variant: str, available_module_names: set[str], linear_module_names: set[str]) -> dict[str, Any]:
    matched = sorted(name for name in linear_module_names if name in available_module_names)
    return {
        "boundary_version": "all-linear-smoke-v1",
        "model_variant": model_variant,
        "mode": "all-linear-smoke",
        "candidate_layer_count": len(matched),
        "matched_layer_count": len(matched),
        "missing_layer_count": 0,
        "coverage": 1.0 if matched else 0.0,
        "matched_layers": matched,
        "missing_layers": [],
        "candidate_groups": ["all torch.nn.Linear modules"],
        "missing_mapped_groups": [],
        "excluded_electronic_groups": [],
    }


def maximal_all_mac_boundary(
    rows: list[dict[str, Any]],
    *,
    model_variant: str,
    available_module_names: set[str],
) -> dict[str, Any]:
    """Diagnostic output-perturbation boundary for the maximal mapped-MAC design.

    Leaf Linear/Conv2d modules are included directly. Function-level attention
    score/value rows are represented by one hook on their enclosing Attention
    module because QK^T and Attention-by-V are not standalone torch modules.
    """
    maximal_groups = PDPU_CANDIDATE_GROUPS | {"pointwise_conv", "spatial_conv", "depthwise_conv"}
    candidates: set[str] = set()
    candidate_groups: set[str] = set()
    for row in rows:
        if row.get("model") != model_variant or row.get("op_group") not in maximal_groups:
            continue
        name = str(row.get("layer_name") or "")
        if not name:
            continue
        candidate_groups.add(str(row.get("op_group")))
        if row.get("op_group") in {"attention_score", "attention_value"}:
            name = name.rsplit(".", 1)[0]
        candidates.add(name)
    matched = sorted(candidates & available_module_names)
    missing = sorted(candidates - available_module_names)
    return {
        "boundary_version": MAXIMAL_BOUNDARY_VERSION,
        "model_variant": model_variant,
        "mode": "maximal-all-mac",
        "candidate_layer_count": len(candidates),
        "matched_layer_count": len(matched),
        "missing_layer_count": len(missing),
        "coverage": len(matched) / max(len(candidates), 1),
        "matched_layers": matched,
        "missing_layers": missing,
        "candidate_groups": sorted(candidate_groups),
        "missing_mapped_groups": sorted(maximal_groups - candidate_groups),
        "excluded_electronic_groups": ["normalization_softmax_activation", "control_residual", "unfold_fold_buffer"],
        "claim_boundary": "Diagnostic module-output proxy for maximal mapping; not internal optical-operator or hardware accuracy evidence.",
    }


def reasonable_max_boundary(
    rows: list[dict[str, Any]],
    *,
    model_variant: str,
    available_module_names: set[str],
) -> dict[str, Any]:
    """Architecture-compatible high boundary: Linear, 1x1 Conv, and attention matmuls."""
    groups = PDPU_CANDIDATE_GROUPS | {"pointwise_conv"}
    candidates: set[str] = set()
    candidate_groups: set[str] = set()
    for row in rows:
        if row.get("model") != model_variant or row.get("op_group") not in groups:
            continue
        name = str(row.get("layer_name") or "")
        if not name:
            continue
        candidate_groups.add(str(row.get("op_group")))
        if row.get("op_group") in {"attention_score", "attention_value"}:
            name = name.rsplit(".", 1)[0]
        candidates.add(name)
    matched = sorted(candidates & available_module_names)
    missing = sorted(candidates - available_module_names)
    return {
        "boundary_version": "reasonable-max-v1",
        "model_variant": model_variant,
        "mode": "reasonable-max",
        "candidate_layer_count": len(candidates),
        "matched_layer_count": len(matched),
        "missing_layer_count": len(missing),
        "coverage": len(matched) / max(len(candidates), 1),
        "matched_layers": matched,
        "missing_layers": missing,
        "candidate_groups": sorted(candidate_groups),
        "missing_mapped_groups": sorted(groups - candidate_groups),
        "excluded_electronic_groups": ["spatial_conv", "depthwise_conv", "normalization_softmax_activation", "control_residual", "unfold_fold_buffer"],
        "claim_boundary": "Architecture-compatible high-boundary module-output diagnostic; not hardware accuracy evidence.",
    }
