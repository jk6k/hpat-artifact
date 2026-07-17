from __future__ import annotations

import json
import pathlib
import hashlib
from typing import Any

from .energy_model import UNIT_COST_REQUIRED_KEYS
from .mobilevit_loader import primary_token_count, variants_from_config


P1_EVIDENCE_LABEL = "local/modelled P1 proxy; not silicon, not edge deployment, not physical layout closure"
P1_CLAIM_BOUNDARY = (
    "Supports bounded architecture-level overhead discussion only. "
    "Does not support measured HPAT speedup, fabricated-silicon robustness, "
    "edge deployment, or final calibrated physical-design energy claims."
)


QKV_CALIBRATED_FIELDS = [
    "variant",
    "timm_model",
    "input_resolution",
    "token_source",
    "n_tokens",
    "embedding_dim",
    "bit_width",
    "weight_mode",
    "bus_width_bits",
    "memory_hierarchy",
    "reuse_interval",
    "activation_input_bytes",
    "qkv_projection_output_bytes",
    "attention_score_bytes",
    "value_product_bytes",
    "electronic_remainder_bytes",
    "weight_stream_bytes",
    "programming_bytes",
    "bus_bytes",
    "total_bytes",
    "total_kib",
    "programming_share_percent",
    "traceability_source",
    "activity_source_status",
    "trace_source",
    "trace_row_count",
    "source_layer_names",
    "source_rows_sha256",
    "evidence_label",
    "claim_boundary",
]


UNIT_COST_FIELDS = [
    "cost_key",
    "value",
    "low",
    "high",
    "unit",
    "source",
    "technology_assumption",
    "precision",
    "scope_note",
    "evidence_status",
    "source_id",
    "source_url_or_doi",
    "source_role",
    "numeric_basis",
    "low_multiplier",
    "high_multiplier",
    "claim_boundary",
]

UNIT_COST_SOURCE_LEDGER_FIELDS = [
    "source_id",
    "title",
    "source_url_or_doi",
    "source_role",
    "applies_to_cost_keys",
    "numeric_basis",
    "claim_boundary",
]


ARCHITECTURE_ABLATION_FIELDS = [
    "variant",
    "ablation",
    "broadcast_enabled",
    "weight_mode",
    "wavelengths",
    "pdpu_banks",
    "tiles",
    "bit_width",
    "electronic_remainder_included",
    "calibration_interval_inferences",
    "qkv_total_kib",
    "mrr_count_proxy",
    "latency_proxy_ns",
    "energy_proxy_mj",
    "delta_latency_vs_baseline_percent",
    "delta_energy_vs_baseline_percent",
    "bottleneck",
    "evidence_label",
    "claim_boundary",
]


SCALABILITY_PHYSICAL_PROXY_FIELDS = [
    "variant",
    "n_tokens",
    "embedding_dim",
    "wavelengths",
    "pdpu_banks",
    "tiles",
    "wavelength_budget",
    "wavelength_budget_status",
    "mrr_count_proxy",
    "adc_count_proxy",
    "dac_count_proxy",
    "memory_bandwidth_demand_gbps",
    "memory_bandwidth_budget_gbps",
    "thermal_calibration_multiplier",
    "thermal_tuning_proxy",
    "mrr_area_proxy_mm2",
    "converter_area_proxy_mm2",
    "path_loss_db_proxy",
    "laser_power_proxy_mw",
    "thermal_density_proxy",
    "resource_limit_status",
    "latency_estimate_ns",
    "energy_estimate_mj",
    "bottleneck",
    "proxy_status",
    "evidence_label",
    "claim_boundary",
]


UNIT_COST_FAMILIES = {
    "optical": ["optical_source_pj_per_ns"],
    "converters": [
        "dac_sample_pj",
        "input_mod_sample_pj",
        "pd_sample_pj",
        "tia_sample_pj",
        "sample_hold_pj",
        "adc_sample_pj",
    ],
    "memory_bus": ["memory_read_pj_per_byte", "memory_write_pj_per_byte", "bus_pj_per_byte"],
    "thermal_calibration": [
        "mrr_program_pj",
        "mrr_hold_pj_per_ring_ns",
        "thermal_pj_per_ring_ns",
        "calibration_pj_per_event",
    ],
    "digital_remainder": ["control_pj_per_event", "nonlinear_pj_per_op"],
}


def load_json_compatible_yaml(path: pathlib.Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def unit_cost_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    costs = payload.get("costs", {})
    if not isinstance(costs, dict):
        raise ValueError("unit cost payload must contain a 'costs' object")

    rows: list[dict[str, Any]] = []
    missing = [key for key in UNIT_COST_REQUIRED_KEYS if key not in costs]
    if missing:
        raise ValueError("missing required unit-cost keys: " + ", ".join(missing))

    required_meta = [
        "value",
        "low",
        "high",
        "unit",
        "source",
        "technology_assumption",
        "precision",
        "scope_note",
        "evidence_status",
        "source_id",
        "source_url_or_doi",
        "source_role",
        "numeric_basis",
    ]
    for key in UNIT_COST_REQUIRED_KEYS:
        record = costs[key]
        if not isinstance(record, dict):
            raise ValueError(f"{key}: unit-cost record must be an object")
        missing_meta = [field for field in required_meta if record.get(field) in ("", None)]
        if missing_meta:
            raise ValueError(f"{key}: missing metadata fields: {', '.join(missing_meta)}")
        value = float(record["value"])
        low = float(record["low"])
        high = float(record["high"])
        if value <= 0 or low <= 0 or high <= 0:
            raise ValueError(f"{key}: value, low, and high must be positive")
        if low > high:
            raise ValueError(f"{key}: low must be <= high")
        rows.append(
            {
                "cost_key": key,
                "value": f"{value:.10g}",
                "low": f"{low:.10g}",
                "high": f"{high:.10g}",
                "unit": str(record["unit"]),
                "source": str(record["source"]),
                "technology_assumption": str(record["technology_assumption"]),
                "precision": str(record["precision"]),
                "scope_note": str(record["scope_note"]),
                "evidence_status": str(record["evidence_status"]),
                "source_id": str(record["source_id"]),
                "source_url_or_doi": str(record["source_url_or_doi"]),
                "source_role": str(record["source_role"]),
                "numeric_basis": str(record["numeric_basis"]),
                "low_multiplier": f"{low / value:.6f}",
                "high_multiplier": f"{high / value:.6f}",
                "claim_boundary": P1_CLAIM_BOUNDARY,
            }
        )
    return rows


def unit_cost_source_ledger_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    sources = payload.get("source_ledger", [])
    if not isinstance(sources, list):
        raise ValueError("unit cost payload source_ledger must be a list")
    rows: list[dict[str, Any]] = []
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("source_ledger entries must be objects")
        applies = source.get("applies_to_cost_keys", [])
        if isinstance(applies, list):
            applies_text = ";".join(str(item) for item in applies)
        else:
            applies_text = str(applies)
        rows.append(
            {
                "source_id": str(source.get("source_id", "")),
                "title": str(source.get("title", "")),
                "source_url_or_doi": str(source.get("source_url_or_doi", "")),
                "source_role": str(source.get("source_role", "")),
                "applies_to_cost_keys": applies_text,
                "numeric_basis": str(source.get("numeric_basis", "")),
                "claim_boundary": P1_CLAIM_BOUNDARY,
            }
        )
    return rows


def uncertainty_grid_from_unit_cost_rows(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, list[float]]:
    by_key = {row["cost_key"]: row for row in rows}
    fallback = config.get("energy_uncertainty", {})
    grid: dict[str, list[float]] = {}
    for family, keys in UNIT_COST_FAMILIES.items():
        low_ratios = [float(by_key[key]["low"]) / float(by_key[key]["value"]) for key in keys if key in by_key]
        high_ratios = [float(by_key[key]["high"]) / float(by_key[key]["value"]) for key in keys if key in by_key]
        if not low_ratios or not high_ratios:
            grid[family] = [float(v) for v in fallback.get(family, [1.0])]
            continue
        low = min(low_ratios)
        high = max(high_ratios)
        values = sorted({round(low, 6), 1.0, round(high, 6)})
        grid[family] = values
    return grid


def _qkv_bits(
    *,
    n_tokens: int,
    embedding_dim: int,
    bit_width: int,
    mode: dict[str, Any],
    bus_multiplier: float,
    broadcast_enabled: bool = True,
    electronic_remainder_multiplier: float = 1.0,
) -> dict[str, int]:
    activation_multiplier = 1 if broadcast_enabled else 3
    activation_bits = activation_multiplier * n_tokens * embedding_dim * bit_width
    qkv_output_bits = 3 * n_tokens * embedding_dim * bit_width
    attention_score_bits = n_tokens * n_tokens * bit_width
    value_product_bits = n_tokens * embedding_dim * bit_width
    electronic_remainder_bits = int(electronic_remainder_multiplier * 2 * n_tokens * embedding_dim * bit_width)
    weight_bits = 3 * embedding_dim * embedding_dim * bit_width
    programming_bits = int(mode.get("programming_events", 0)) * weight_bits
    weight_stream_bits = weight_bits if mode.get("stream_weights", False) else 0
    bus_bits = int(
        (
            activation_bits
            + qkv_output_bits
            + attention_score_bits
            + value_product_bits
            + electronic_remainder_bits
            + weight_stream_bits
        )
        * bus_multiplier
    )
    total_bits = (
        activation_bits
        + qkv_output_bits
        + attention_score_bits
        + value_product_bits
        + electronic_remainder_bits
        + weight_stream_bits
        + programming_bits
        + bus_bits
    )
    return {
        "activation_bits": activation_bits,
        "qkv_output_bits": qkv_output_bits,
        "attention_score_bits": attention_score_bits,
        "value_product_bits": value_product_bits,
        "electronic_remainder_bits": electronic_remainder_bits,
        "weight_stream_bits": weight_stream_bits,
        "programming_bits": programming_bits,
        "bus_bits": bus_bits,
        "total_bits": total_bits,
    }


def _precision_bits(row: dict[str, Any]) -> int:
    precision = str(row.get("precision") or "fp32").lower()
    if precision in {"fp16", "float16", "bf16"}:
        return 16
    if precision in {"int8", "uint8"}:
        return 8
    return 32


def _scaled_bytes(row: dict[str, Any], key: str, bit_width: int) -> int:
    value = float(row.get(key) or 0.0)
    source_bits = max(_precision_bits(row), 1)
    return int(round(value * bit_width / source_bits))


def _source_hash(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _trace_activity_by_variant(operator_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_variant: dict[str, dict[str, Any]] = {}
    for row in operator_rows:
        if row.get("trace_source") != "torch_hooks":
            continue
        model = str(row.get("model", ""))
        if not model:
            continue
        bucket = by_variant.setdefault(
            model,
            {
                "rows": [],
                "qkv": [],
                "attention_score": [],
                "attention_value": [],
                "electronic": [],
                "tokens": 0,
                "embedding_dim": 0,
                "input_resolution": "",
                "timm_model": "",
            },
        )
        bucket["rows"].append(row)
        bucket["tokens"] = max(int(float(row.get("tokens") or 0)), int(bucket["tokens"]))
        bucket["embedding_dim"] = max(int(float(row.get("embedding_dim") or 0)), int(bucket["embedding_dim"]))
        bucket["timm_model"] = row.get("model_name") or bucket["timm_model"]
        shape = str(row.get("input_shape") or "")
        if shape and not bucket["input_resolution"]:
            bucket["input_resolution"] = shape.split("x")[-1]
        op_group = row.get("op_group")
        if op_group == "qkv_projection":
            bucket["qkv"].append(row)
        elif op_group == "attention_score":
            bucket["attention_score"].append(row)
        elif op_group == "attention_value":
            bucket["attention_value"].append(row)
        elif row.get("execution_domain") == "electronic remainder":
            bucket["electronic"].append(row)
    return by_variant


def qkv_calibrated_rows(
    config: dict[str, Any],
    operator_rows: list[dict[str, Any]] | None = None,
    trace_mode: str = "auto",
) -> list[dict[str, Any]]:
    qcfg = config.get("qkv", {})
    modes = qcfg.get("weight_modes") or [
        {"name": "resident", "programming_events": 0, "stream_weights": False, "reuse_interval": "layer"},
        {"name": "reprogrammed", "programming_events": 1, "stream_weights": False, "reuse_interval": "layer"},
    ]
    bus_multiplier = float(qcfg.get("bus_multiplier", 1.0))
    bus_width_bits = int(qcfg.get("bus_width_bits", 128))
    memory_hierarchy = str(qcfg.get("memory_hierarchy", "local buffer plus electrical bus proxy"))
    electronic_remainder_multiplier = float(qcfg.get("electronic_remainder_multiplier", 1.0))
    trace_by_variant = _trace_activity_by_variant(operator_rows or [])
    rows: list[dict[str, Any]] = []
    for variant in variants_from_config(config):
        d = int(variant["embedding_dim"])
        token_sweep = variant.get("token_count_sweep") or [primary_token_count(variant, config)]
        trace_bucket = trace_by_variant.get(variant["variant"], {})
        use_trace = trace_mode in {"auto", "trace"} and bool(trace_bucket.get("rows"))
        if use_trace:
            token_sweep = [int(trace_bucket.get("tokens") or primary_token_count(variant, config))]
        if trace_mode == "trace" and not use_trace:
            token_sweep = [primary_token_count(variant, config)]
        for n_tokens in token_sweep:
            for bit_width in config.get("bit_width_sweep", [8, 10, 12]):
                for mode in modes:
                    if use_trace:
                        source_rows = list(trace_bucket.get("rows", []))
                        qkv_rows = list(trace_bucket.get("qkv", []))
                        attention_rows = list(trace_bucket.get("attention_score", []))
                        value_rows = list(trace_bucket.get("attention_value", []))
                        electronic_rows = list(trace_bucket.get("electronic", []))
                        activation_bits = sum(_scaled_bytes(row, "input_bytes", int(bit_width)) for row in qkv_rows) * 8
                        qkv_output_bits = sum(_scaled_bytes(row, "output_bytes", int(bit_width)) for row in qkv_rows) * 8
                        attention_score_bits = sum(_scaled_bytes(row, "output_bytes", int(bit_width)) for row in attention_rows) * 8
                        value_product_bits = sum(_scaled_bytes(row, "output_bytes", int(bit_width)) for row in value_rows) * 8
                        electronic_remainder_bits = int(
                            electronic_remainder_multiplier
                            * sum(
                                _scaled_bytes(row, "input_bytes", int(bit_width))
                                + _scaled_bytes(row, "output_bytes", int(bit_width))
                                for row in electronic_rows
                            )
                            * 8
                        )
                        weight_bits = 3 * d * d * int(bit_width)
                        programming_bits = int(mode.get("programming_events", 0)) * weight_bits
                        weight_stream_bits = weight_bits if mode.get("stream_weights", False) else 0
                        bus_bits = sum(
                            _scaled_bytes(row, "input_bytes", int(bit_width))
                            + _scaled_bytes(row, "output_bytes", int(bit_width))
                            + _scaled_bytes(row, "weight_bytes", int(bit_width))
                            for row in source_rows
                        ) * 8
                        bits = {
                            "activation_bits": activation_bits,
                            "qkv_output_bits": qkv_output_bits,
                            "attention_score_bits": attention_score_bits,
                            "value_product_bits": value_product_bits,
                            "electronic_remainder_bits": electronic_remainder_bits,
                            "weight_stream_bits": weight_stream_bits,
                            "programming_bits": programming_bits,
                            "bus_bits": bus_bits,
                            "total_bits": activation_bits
                            + qkv_output_bits
                            + attention_score_bits
                            + value_product_bits
                            + electronic_remainder_bits
                            + weight_stream_bits
                            + programming_bits
                            + bus_bits,
                        }
                        row_tokens = int(trace_bucket.get("tokens") or n_tokens)
                        row_d = int(trace_bucket.get("embedding_dim") or d)
                        trace_status = "trace-backed local"
                        trace_source = "torch_hooks"
                        trace_row_count = len(source_rows)
                        source_layer_names = ";".join(
                            sorted({str(row.get("layer_name", "")) for row in source_rows if row.get("layer_name")})[:24]
                        )
                        source_rows_sha256 = _source_hash(source_rows)
                        traceability_source = "torch/timm operator activity trace; simulator export still required for physical-design promotion"
                    else:
                        bits = _qkv_bits(
                            n_tokens=int(n_tokens),
                            embedding_dim=d,
                            bit_width=int(bit_width),
                            mode=mode,
                            bus_multiplier=bus_multiplier,
                            electronic_remainder_multiplier=electronic_remainder_multiplier,
                        )
                        row_tokens = int(n_tokens)
                        row_d = d
                        trace_status = (
                            "trace-required-missing; config proxy emitted"
                            if trace_mode == "trace"
                            else "config-derived proxy"
                        )
                        trace_source = "config_proxy"
                        trace_row_count = 0
                        source_layer_names = ""
                        source_rows_sha256 = ""
                        traceability_source = "experiments/config/hpat_experiment_config.json mobilevit_variants + qkv"
                    total_bytes = bits["total_bits"] / 8.0
                    rows.append(
                        {
                            "variant": variant["variant"],
                            "timm_model": trace_bucket.get("timm_model") or variant.get("timm_model", ""),
                            "input_resolution": trace_bucket.get("input_resolution") or int(variant.get("input_resolution", 0)),
                            "token_source": "torch/timm operator trace" if use_trace else "configured token_count_sweep / qkv primary token count",
                            "n_tokens": row_tokens,
                            "embedding_dim": row_d,
                            "bit_width": int(bit_width),
                            "weight_mode": mode["name"],
                            "bus_width_bits": bus_width_bits,
                            "memory_hierarchy": memory_hierarchy,
                            "reuse_interval": mode.get("reuse_interval", ""),
                            "activation_input_bytes": int(bits["activation_bits"] / 8),
                            "qkv_projection_output_bytes": int(bits["qkv_output_bits"] / 8),
                            "attention_score_bytes": int(bits["attention_score_bits"] / 8),
                            "value_product_bytes": int(bits["value_product_bits"] / 8),
                            "electronic_remainder_bytes": int(bits["electronic_remainder_bits"] / 8),
                            "weight_stream_bytes": int(bits["weight_stream_bits"] / 8),
                            "programming_bytes": int(bits["programming_bits"] / 8),
                            "bus_bytes": int(bits["bus_bits"] / 8),
                            "total_bytes": int(total_bytes),
                            "total_kib": f"{total_bytes / 1024.0:.4f}",
                            "programming_share_percent": f"{100.0 * bits['programming_bits'] / bits['total_bits'] if bits['total_bits'] else 0.0:.4f}",
                            "traceability_source": traceability_source,
                            "activity_source_status": trace_status,
                            "trace_source": trace_source,
                            "trace_row_count": trace_row_count,
                            "source_layer_names": source_layer_names,
                            "source_rows_sha256": source_rows_sha256,
                            "evidence_label": "trace-backed local P1 Q/K/V traffic; not silicon, not edge deployment, not physical layout closure"
                            if use_trace
                            else P1_EVIDENCE_LABEL,
                            "claim_boundary": P1_CLAIM_BOUNDARY,
                        }
                    )
    return rows


def _scenario_metrics(
    config: dict[str, Any],
    variant: dict[str, Any],
    scenario: dict[str, Any],
) -> dict[str, Any]:
    d = int(variant["embedding_dim"])
    n = primary_token_count(variant, config)
    bit_width = int(scenario["bit_width"])
    wavelengths = int(scenario["wavelengths"])
    pdpu_banks = int(scenario["pdpu_banks"])
    tiles = int(scenario["tiles"])
    calibration_interval = max(int(scenario["calibration_interval_inferences"]), 1)
    mode = scenario["mode"]
    electronic_multiplier = 1.0 if scenario["electronic_remainder_included"] else 0.0
    qcfg = config.get("qkv", {})
    qkv = _qkv_bits(
        n_tokens=n,
        embedding_dim=d,
        bit_width=bit_width,
        mode=mode,
        bus_multiplier=float(qcfg.get("bus_multiplier", 1.0)),
        broadcast_enabled=bool(scenario["broadcast_enabled"]),
        electronic_remainder_multiplier=electronic_multiplier,
    )

    base_ops = 3 * n * d * d + 2 * n * n * d + 2 * n * d * (2 * d)
    optical_parallel = max(wavelengths * pdpu_banks * tiles, 1)
    compute_ns = base_ops / (optical_parallel * float(config.get("activity_proxy", {}).get("ops_per_ns", 250000)))
    converter_ns = (4 * n * d) / max(int(scenario.get("adc_parallelism", 16)), 1) * 0.25
    memory_bandwidth_gbps = float(scenario.get("memory_bandwidth_gbps", 128.0))
    memory_ns = qkv["total_bits"] / memory_bandwidth_gbps
    thermal_ns = 40.0 * float(scenario.get("thermal_multiplier", 1.0)) * max(1.0, pdpu_banks / 2.0)
    calibration_ns = 60000.0 / calibration_interval
    if not scenario["broadcast_enabled"]:
        compute_ns *= 1.08
    latency_ns = compute_ns + converter_ns + memory_ns + thermal_ns + calibration_ns
    bottleneck = max(
        [
            ("optical_compute", compute_ns),
            ("adc_dac_parallelism", converter_ns),
            ("memory_bandwidth", memory_ns),
            ("thermal_calibration", thermal_ns + calibration_ns),
        ],
        key=lambda item: item[1],
    )[0]

    base_energy = float(config.get("energy_envelope_mj", {}).get(variant["variant"], 1.0))
    energy_multiplier = 1.0
    energy_multiplier += 0.012 * wavelengths + 0.055 * pdpu_banks + 0.035 * tiles
    energy_multiplier += 0.02 * max(bit_width - 8, 0) - 0.015 * max(8 - bit_width, 0)
    energy_multiplier += (1000.0 / calibration_interval) * 0.03
    if mode.get("name") == "reprogrammed":
        energy_multiplier += 0.18
    elif mode.get("name") == "streamed":
        energy_multiplier += 0.08
    if not scenario["broadcast_enabled"]:
        energy_multiplier += 0.12
    if not scenario["electronic_remainder_included"]:
        energy_multiplier -= 0.22
    energy_mj = max(base_energy * energy_multiplier, base_energy * 0.25)

    return {
        "qkv_total_kib": qkv["total_bits"] / 8.0 / 1024.0,
        "mrr_count_proxy": wavelengths * d * pdpu_banks * tiles,
        "latency_proxy_ns": latency_ns,
        "energy_proxy_mj": energy_mj,
        "bottleneck": bottleneck,
    }


def architecture_ablation_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    resident = {"name": "resident", "programming_events": 0, "stream_weights": False}
    reprogrammed = {"name": "reprogrammed", "programming_events": 1, "stream_weights": False}
    streamed = {"name": "streamed", "programming_events": 0, "stream_weights": True}
    baseline = {
        "ablation": "baseline",
        "broadcast_enabled": True,
        "mode": resident,
        "wavelengths": 16,
        "pdpu_banks": 2,
        "tiles": 2,
        "bit_width": 8,
        "electronic_remainder_included": True,
        "calibration_interval_inferences": 1000,
        "adc_parallelism": 16,
        "memory_bandwidth_gbps": 128.0,
        "thermal_multiplier": 1.0,
    }
    cases = [
        baseline,
        {**baseline, "ablation": "no_broadcast", "broadcast_enabled": False},
        {**baseline, "ablation": "streamed_weights", "mode": streamed},
        {**baseline, "ablation": "reprogrammed_weights", "mode": reprogrammed},
        {**baseline, "ablation": "wdm_channels_8", "wavelengths": 8},
        {**baseline, "ablation": "wdm_channels_32", "wavelengths": 32},
        {**baseline, "ablation": "pdpu_banks_1", "pdpu_banks": 1},
        {**baseline, "ablation": "pdpu_banks_4", "pdpu_banks": 4},
        {**baseline, "ablation": "precision_4bit", "bit_width": 4},
        {**baseline, "ablation": "precision_12bit", "bit_width": 12},
        {**baseline, "ablation": "optimistic_optical_only", "electronic_remainder_included": False},
        {**baseline, "ablation": "calibration_interval_100", "calibration_interval_inferences": 100},
        {**baseline, "ablation": "calibration_interval_10000", "calibration_interval_inferences": 10000},
    ]

    rows: list[dict[str, Any]] = []
    for variant in variants_from_config(config):
        base_metrics = _scenario_metrics(config, variant, baseline)
        for case in cases:
            metrics = _scenario_metrics(config, variant, case)
            rows.append(
                {
                    "variant": variant["variant"],
                    "ablation": case["ablation"],
                    "broadcast_enabled": str(bool(case["broadcast_enabled"])).lower(),
                    "weight_mode": case["mode"]["name"],
                    "wavelengths": int(case["wavelengths"]),
                    "pdpu_banks": int(case["pdpu_banks"]),
                    "tiles": int(case["tiles"]),
                    "bit_width": int(case["bit_width"]),
                    "electronic_remainder_included": str(bool(case["electronic_remainder_included"])).lower(),
                    "calibration_interval_inferences": int(case["calibration_interval_inferences"]),
                    "qkv_total_kib": f"{metrics['qkv_total_kib']:.6f}",
                    "mrr_count_proxy": int(metrics["mrr_count_proxy"]),
                    "latency_proxy_ns": f"{metrics['latency_proxy_ns']:.6f}",
                    "energy_proxy_mj": f"{metrics['energy_proxy_mj']:.6f}",
                    "delta_latency_vs_baseline_percent": f"{100.0 * (metrics['latency_proxy_ns'] - base_metrics['latency_proxy_ns']) / base_metrics['latency_proxy_ns']:.4f}",
                    "delta_energy_vs_baseline_percent": f"{100.0 * (metrics['energy_proxy_mj'] - base_metrics['energy_proxy_mj']) / base_metrics['energy_proxy_mj']:.4f}",
                    "bottleneck": metrics["bottleneck"],
                    "evidence_label": P1_EVIDENCE_LABEL,
                    "claim_boundary": P1_CLAIM_BOUNDARY,
                }
            )
    return rows


def scalability_physical_proxy_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    scfg = config.get("scalability", {})
    pcfg = scfg.get("physical_proxy", {})
    wavelengths = scfg.get("wavelengths", [8, 16, 32])
    pdpu_banks = scfg.get("pdpu_banks", [1, 2, 4])
    tiles = scfg.get("tiles", [1, 2])
    adc_parallelism = scfg.get("adc_parallelism", [8, 16, 32])
    memory_bandwidth = scfg.get("memory_bandwidth_gbps", [64, 128])
    thermal_multipliers = scfg.get("thermal_calibration_multipliers", [1.0, 1.5])
    wavelength_budget = int(scfg.get("wavelength_budget", max(wavelengths)))
    mrr_area_um2 = float(pcfg.get("mrr_area_um2", 100.0))
    converter_area_um2 = float(pcfg.get("converter_area_um2", 4000.0))
    base_path_loss_db = float(pcfg.get("base_path_loss_db", 2.0))
    loss_per_tile_db = float(pcfg.get("loss_per_tile_db", 0.25))
    loss_per_wavelength_db = float(pcfg.get("loss_per_wavelength_db", 0.01))
    laser_mw_per_db = float(pcfg.get("laser_mw_per_db", 0.8))
    thermal_density_limit = float(pcfg.get("thermal_density_limit", 200000.0))
    rows: list[dict[str, Any]] = []
    for variant in variants_from_config(config):
        d = int(variant["embedding_dim"])
        n = primary_token_count(variant, config)
        base_energy = float(config.get("energy_envelope_mj", {}).get(variant["variant"], 1.0))
        base_ops = 3 * n * d * d + 2 * n * n * d + 2 * n * d * (2 * d)
        traffic_bits = (4 * n * d + n * n + 3 * d * d) * int(config.get("qkv", {}).get("default_bit_width", 8))
        for w in wavelengths:
            for bank in pdpu_banks:
                for tile in tiles:
                    for adc in adc_parallelism:
                        for bw in memory_bandwidth:
                            for thermal in thermal_multipliers:
                                optical_parallel = max(int(w) * int(bank) * int(tile), 1)
                                compute_ns = base_ops / (optical_parallel * 250000.0)
                                converter_ns = (4 * n * d) / max(int(adc), 1) * 0.25
                                memory_ns = traffic_bits / float(bw)
                                mrr_count = int(w) * d * int(bank) * int(tile)
                                thermal_ns = 40.0 * float(thermal) * max(1.0, int(bank) / 2.0)
                                latency_ns = compute_ns + converter_ns + memory_ns + thermal_ns
                                demand_gbps = traffic_bits / max(latency_ns, 1e-9)
                                bottleneck = max(
                                    [
                                        ("optical_compute", compute_ns),
                                        ("adc_dac_parallelism", converter_ns),
                                        ("memory_bandwidth", memory_ns),
                                        ("thermal_calibration", thermal_ns),
                                    ],
                                    key=lambda item: item[1],
                                )[0]
                                energy_multiplier = 1.0 + 0.015 * int(w) + 0.06 * int(bank) + 0.04 * int(tile)
                                energy_multiplier += 0.08 * (float(thermal) - 1.0)
                                converter_count = int(adc) + int(w) * int(bank) * int(tile)
                                mrr_area_mm2 = mrr_count * mrr_area_um2 / 1_000_000.0
                                converter_area_mm2 = converter_count * converter_area_um2 / 1_000_000.0
                                path_loss_db = base_path_loss_db + loss_per_tile_db * int(tile) + loss_per_wavelength_db * int(w)
                                laser_power_proxy_mw = path_loss_db * laser_mw_per_db * max(1, int(bank))
                                thermal_density = (mrr_count * float(thermal)) / max(mrr_area_mm2 + converter_area_mm2, 1e-9)
                                resource_status = (
                                    "proxy_limit_exceeded"
                                    if int(w) > wavelength_budget or thermal_density > thermal_density_limit
                                    else "within_declared_proxy_limits"
                                )
                                rows.append(
                                    {
                                        "variant": variant["variant"],
                                        "n_tokens": n,
                                        "embedding_dim": d,
                                        "wavelengths": int(w),
                                        "pdpu_banks": int(bank),
                                        "tiles": int(tile),
                                        "wavelength_budget": wavelength_budget,
                                        "wavelength_budget_status": "within_proxy_budget"
                                        if int(w) <= wavelength_budget
                                        else "exceeds_proxy_budget",
                                        "mrr_count_proxy": mrr_count,
                                        "adc_count_proxy": int(adc),
                                        "dac_count_proxy": int(w) * int(bank) * int(tile),
                                        "memory_bandwidth_demand_gbps": f"{demand_gbps:.6f}",
                                        "memory_bandwidth_budget_gbps": f"{float(bw):.6f}",
                                        "thermal_calibration_multiplier": f"{float(thermal):.6f}",
                                        "thermal_tuning_proxy": f"{mrr_count * float(thermal):.6f}",
                                        "mrr_area_proxy_mm2": f"{mrr_area_mm2:.6f}",
                                        "converter_area_proxy_mm2": f"{converter_area_mm2:.6f}",
                                        "path_loss_db_proxy": f"{path_loss_db:.6f}",
                                        "laser_power_proxy_mw": f"{laser_power_proxy_mw:.6f}",
                                        "thermal_density_proxy": f"{thermal_density:.6f}",
                                        "resource_limit_status": resource_status,
                                        "latency_estimate_ns": f"{latency_ns:.6f}",
                                        "energy_estimate_mj": f"{base_energy * energy_multiplier:.6f}",
                                        "bottleneck": bottleneck,
                                        "proxy_status": "physical_proxy_not_layout_closure",
                                        "evidence_label": P1_EVIDENCE_LABEL,
                                        "claim_boundary": P1_CLAIM_BOUNDARY,
                                    }
                                )
    return rows
