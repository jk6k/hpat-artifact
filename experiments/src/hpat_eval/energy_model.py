from __future__ import annotations

import math
from typing import Any


COMPONENTS = [
    "Optical source and passive loss budget",
    "DAC and input modulation",
    "MRR programming/hold tuning",
    "Thermal tuning/tracking",
    "O/E readout",
    "SRAM/eDRAM local buffers",
    "Electrical bus/data movement",
    "Digital accumulation/control",
    "LayerNorm/softmax/nonlinear electronics",
    "Amortized calibration",
]


DEFAULT_UNIT_COSTS = {
    "optical_source_pj_per_ns": 1500.0,
    "dac_sample_pj": 1.5,
    "input_mod_sample_pj": 0.8,
    "mrr_program_pj": 4.0,
    "mrr_hold_pj_per_ring_ns": 0.00003,
    "thermal_pj_per_ring_ns": 0.00007,
    "pd_sample_pj": 0.35,
    "tia_sample_pj": 0.65,
    "sample_hold_pj": 0.20,
    "adc_sample_pj": 3.2,
    "memory_read_pj_per_byte": 0.05,
    "memory_write_pj_per_byte": 0.07,
    "bus_pj_per_byte": 0.10,
    "control_pj_per_event": 8.0,
    "nonlinear_pj_per_op": 0.25,
    "calibration_pj_per_event": 15000.0,
}

UNIT_COST_REQUIRED_KEYS = list(DEFAULT_UNIT_COSTS.keys())
UNIT_COST_METADATA_FIELDS = ["value", "unit", "source", "technology_assumption", "precision", "scope_note"]


def _f(row: dict[str, Any], key: str) -> float:
    value = row.get(key, 0)
    if value in ("", None):
        return 0.0
    return float(value)


def _flat_unit_cost_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {}
    if isinstance(payload.get("costs"), dict):
        return {
            key: (value.get("value") if isinstance(value, dict) else value)
            for key, value in payload["costs"].items()
            if key in UNIT_COST_REQUIRED_KEYS
        }
    return {key: value for key, value in payload.items() if key in UNIT_COST_REQUIRED_KEYS}


def _rich_cost_records(config: dict[str, Any], payload: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    config_records = config.get("energy_unit_cost_records", {})
    if isinstance(config_records, dict):
        records.update({key: dict(value) for key, value in config_records.items() if isinstance(value, dict)})
    if isinstance(payload, dict):
        raw = payload.get("costs", payload)
        if isinstance(raw, dict):
            for key, value in raw.items():
                if key in UNIT_COST_REQUIRED_KEYS and isinstance(value, dict):
                    records[key] = dict(value)
    return records


def resolve_unit_costs(
    config: dict[str, Any], unit_cost_payload: dict[str, Any] | None = None
) -> tuple[dict[str, float], dict[str, Any]]:
    costs = dict(DEFAULT_UNIT_COSTS)
    config_costs = dict(config.get("energy_unit_costs", {}))
    payload_costs = _flat_unit_cost_payload(unit_cost_payload)
    rich_records = _rich_cost_records(config, unit_cost_payload)
    explicit_keys = set(config_costs) | set(payload_costs)
    explicit_keys |= {key for key, value in rich_records.items() if "value" in value}
    costs.update({k: float(v) for k, v in config_costs.items() if k in UNIT_COST_REQUIRED_KEYS})
    costs.update({k: float(v) for k, v in payload_costs.items() if k in UNIT_COST_REQUIRED_KEYS})
    costs.update(
        {
            key: float(record["value"])
            for key, record in rich_records.items()
            if key in UNIT_COST_REQUIRED_KEYS and "value" in record
        }
    )
    missing = [key for key in UNIT_COST_REQUIRED_KEYS if key not in explicit_keys]

    config_sources = config.get("energy_unit_cost_sources", {})
    payload_sources = unit_cost_payload.get("sources", {}) if isinstance(unit_cost_payload, dict) else {}
    source_keys = set(config_sources) | set(payload_sources)
    source_keys |= {
        key
        for key, record in rich_records.items()
        if key in UNIT_COST_REQUIRED_KEYS and str(record.get("source", "")).strip()
    }
    missing_sources = [key for key in UNIT_COST_REQUIRED_KEYS if key not in source_keys]
    missing_metadata: dict[str, list[str]] = {}
    for key in UNIT_COST_REQUIRED_KEYS:
        record = rich_records.get(key, {})
        missing_fields = [field for field in UNIT_COST_METADATA_FIELDS if not str(record.get(field, "")).strip()]
        if missing_fields:
            missing_metadata[key] = missing_fields

    meta = {
        "required_keys": UNIT_COST_REQUIRED_KEYS,
        "required_metadata_fields": UNIT_COST_METADATA_FIELDS,
        "explicit_keys": sorted(explicit_keys),
        "missing_explicit_keys": missing,
        "values_complete": not missing,
        "sources_complete": not missing_sources,
        "missing_source_keys": missing_sources,
        "metadata_complete": not missing_metadata,
        "missing_metadata": missing_metadata,
        "technology_assumption": (
            unit_cost_payload.get("technology_assumption")
            if isinstance(unit_cost_payload, dict)
            else config.get("energy_unit_cost_technology_assumption", "")
        )
        or config.get("energy_unit_cost_technology_assumption", ""),
        "precision": (
            unit_cost_payload.get("precision")
            if isinstance(unit_cost_payload, dict)
            else config.get("energy_unit_cost_precision", "")
        )
        or config.get("energy_unit_cost_precision", ""),
    }
    return costs, meta


def component_energy_rows(
    activity_rows: list[dict[str, Any]],
    config: dict[str, Any],
    normalize_to_envelope: bool = True,
    source_label: str = "model/config-derived activity proxy",
    unit_costs: dict[str, float] | None = None,
    activity_source: str = "proxy_hook_trace",
    unit_cost_status: str = "config_explicit_values",
    evidence_tier: str = "local/modelled",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    costs = unit_costs or resolve_unit_costs(config)[0]
    by_variant: dict[str, dict[str, float]] = {}
    per_layer_rows: list[dict[str, Any]] = []
    for row in activity_rows:
        variant = str(row["model_variant"])
        bucket = by_variant.setdefault(variant, {component: 0.0 for component in COMPONENTS})
        optical_ns = _f(row, "active_optical_time_ns")
        thermal_ns = _f(row, "thermal_tracking_time_ns")
        dac = _f(row, "n_dac_samples")
        adc = _f(row, "n_adc_samples")
        pd = _f(row, "n_pd_samples")
        tia = _f(row, "n_tia_samples")
        mrr_active = _f(row, "n_mrr_active")
        mrr_program = _f(row, "n_mrr_program")
        read_bytes = _f(row, "buffer_read_bytes")
        write_bytes = _f(row, "buffer_write_bytes")
        bus_bytes = _f(row, "bus_bytes")
        nonlinear = _f(row, "nonlinear_ops")
        calibration = _f(row, "calibration_events")
        control_events = calibration + math.ceil((dac + adc) / 4096.0) if (dac + adc) else calibration
        layer_components = {
            "Optical source and passive loss budget": optical_ns * costs["optical_source_pj_per_ns"],
            "DAC and input modulation": dac * (costs["dac_sample_pj"] + costs["input_mod_sample_pj"]),
            "MRR programming/hold tuning": (
                mrr_program * costs["mrr_program_pj"] + mrr_active * optical_ns * costs["mrr_hold_pj_per_ring_ns"]
            ),
            "Thermal tuning/tracking": mrr_active * max(thermal_ns, optical_ns) * costs["thermal_pj_per_ring_ns"],
            "O/E readout": adc * costs["adc_sample_pj"]
            + pd * costs["pd_sample_pj"]
            + tia * costs["tia_sample_pj"]
            + adc * costs["sample_hold_pj"],
            "SRAM/eDRAM local buffers": read_bytes * costs["memory_read_pj_per_byte"]
            + write_bytes * costs["memory_write_pj_per_byte"],
            "Electrical bus/data movement": bus_bytes * costs["bus_pj_per_byte"],
            "Digital accumulation/control": control_events * costs["control_pj_per_event"],
            "LayerNorm/softmax/nonlinear electronics": nonlinear * costs["nonlinear_pj_per_op"],
            "Amortized calibration": calibration * costs["calibration_pj_per_event"],
        }
        for component, value_pj in layer_components.items():
            bucket[component] += value_pj
        per_layer_rows.append(
            {
                "model_variant": variant,
                "layer_id": row["layer_id"],
                "op_type": row["op_type"],
                "optical_path_mj_raw": f"{(layer_components['Optical source and passive loss budget'] + layer_components['DAC and input modulation'] + layer_components['MRR programming/hold tuning'] + layer_components['O/E readout']) * 1e-9:.9f}",
                "memory_control_electronic_mj_raw": f"{(layer_components['SRAM/eDRAM local buffers'] + layer_components['Electrical bus/data movement'] + layer_components['Digital accumulation/control'] + layer_components['LayerNorm/softmax/nonlinear electronics'] + layer_components['Amortized calibration']) * 1e-9:.9f}",
                "evidence_label": source_label,
                "activity_source": activity_source,
                "unit_cost_status": unit_cost_status,
                "evidence_tier": evidence_tier,
            }
        )

    envelope = config.get("energy_envelope_mj", {})
    component_rows: list[dict[str, Any]] = []
    for variant, component_pj in by_variant.items():
        raw_total_mj = sum(component_pj.values()) * 1e-9
        target = float(envelope.get(variant, raw_total_mj)) if normalize_to_envelope else None
        factor = (
            target / raw_total_mj
            if target is not None and raw_total_mj > 0 and target > 0
            else 1.0
        )
        final_total_mj = raw_total_mj * factor
        for component in COMPONENTS:
            raw_mj = component_pj[component] * 1e-9
            energy_mj = raw_mj * factor
            component_rows.append(
                {
                    "model_variant": variant,
                    "component_group": component,
                    "energy_mj": f"{energy_mj:.6f}",
                    "share_percent": f"{100.0 * energy_mj / final_total_mj if final_total_mj else 0.0:.4f}",
                    "raw_energy_mj": f"{raw_mj:.9f}",
                    "normalization_factor": f"{factor:.6f}",
                    "normalization_target_mj": f"{target:.6f}" if target is not None else "",
                    "evidence_label": (
                        source_label
                        + "; normalized to draft HPAT energy envelope"
                        if normalize_to_envelope
                        else source_label
                    ),
                    "activity_source": activity_source,
                    "unit_cost_status": unit_cost_status,
                    "evidence_tier": evidence_tier,
                }
            )
    return component_rows, per_layer_rows


ENERGY_COMPONENT_FIELDS = [
    "model_variant",
    "component_group",
    "energy_mj",
    "share_percent",
    "raw_energy_mj",
    "normalization_factor",
    "normalization_target_mj",
    "evidence_label",
    "activity_source",
    "unit_cost_status",
    "evidence_tier",
]


PER_LAYER_ENERGY_FIELDS = [
    "model_variant",
    "layer_id",
    "op_type",
    "optical_path_mj_raw",
    "memory_control_electronic_mj_raw",
    "evidence_label",
    "activity_source",
    "unit_cost_status",
    "evidence_tier",
]
