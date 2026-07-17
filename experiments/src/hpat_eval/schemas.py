from __future__ import annotations

from typing import Any


P0_ACTIVITY_STRING_FIELDS = ["model_variant", "layer_id", "op_type"]

P0_ACTIVITY_INTEGER_FIELDS = [
    "n_dac_samples",
    "n_adc_samples",
    "n_pd_samples",
    "n_tia_samples",
    "n_mrr_active",
    "n_mrr_program",
    "buffer_read_bytes",
    "buffer_write_bytes",
    "bus_bytes",
    "nonlinear_ops",
    "calibration_events",
]

P0_ACTIVITY_FLOAT_FIELDS = [
    "active_optical_time_ns",
    "thermal_tracking_time_ns",
]

P0_ACTIVITY_REQUIRED_FIELDS = P0_ACTIVITY_STRING_FIELDS + P0_ACTIVITY_INTEGER_FIELDS + P0_ACTIVITY_FLOAT_FIELDS


def _row_label(index: int) -> str:
    return f"row {index + 1}"


def _as_nonnegative_int(value: Any, *, field: str, label: str) -> int:
    if value in ("", None):
        raise ValueError(f"{label}: {field} is required")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: {field} must be numeric, got {value!r}") from exc
    if numeric < 0:
        raise ValueError(f"{label}: {field} must be nonnegative, got {value!r}")
    if not numeric.is_integer():
        raise ValueError(f"{label}: {field} must be an integer count/byte value, got {value!r}")
    return int(numeric)


def _as_nonnegative_float(value: Any, *, field: str, label: str) -> float:
    if value in ("", None):
        raise ValueError(f"{label}: {field} is required")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: {field} must be numeric, got {value!r}") from exc
    if numeric < 0:
        raise ValueError(f"{label}: {field} must be nonnegative, got {value!r}")
    return numeric


def normalize_hpat_activity_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate the P0 simulator-export schema and return normalized rows."""
    if not rows:
        raise ValueError("activity CSV contains no data rows")

    missing = [field for field in P0_ACTIVITY_REQUIRED_FIELDS if field not in rows[0]]
    if missing:
        raise ValueError(f"activity CSV missing required columns: {', '.join(missing)}")

    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        label = _row_label(index)
        out: dict[str, Any] = {}
        for field in P0_ACTIVITY_STRING_FIELDS:
            value = str(row.get(field, "")).strip()
            if not value:
                raise ValueError(f"{label}: {field} must be non-empty")
            out[field] = value
        for field in P0_ACTIVITY_INTEGER_FIELDS:
            out[field] = _as_nonnegative_int(row.get(field), field=field, label=label)
        for field in P0_ACTIVITY_FLOAT_FIELDS:
            out[field] = f"{_as_nonnegative_float(row.get(field), field=field, label=label):.6f}"
        out["source_operator_group"] = str(row.get("source_operator_group") or "simulator_export")
        out["evidence_label"] = str(
            row.get("evidence_label")
            or "modelled from simulator activity counts and explicit unit costs"
        )
        normalized.append(out)
    return normalized
