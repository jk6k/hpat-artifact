from __future__ import annotations

from typing import Any

from .mobilevit_loader import primary_token_count, variants_from_config


def qkv_traffic_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    qcfg = config.get("qkv", {})
    modes = qcfg.get("weight_modes") or [
        {"name": "resident", "programming_events": 0, "stream_weights": False, "reuse_interval": "layer"},
        {"name": "reprogrammed", "programming_events": 1, "stream_weights": False, "reuse_interval": "layer"},
    ]
    bus_multiplier = float(qcfg.get("bus_multiplier", 1.0))
    for variant in variants_from_config(config):
        d = int(variant["embedding_dim"])
        token_sweep = variant.get("token_count_sweep") or [primary_token_count(variant, config)]
        for n_tokens in token_sweep:
            for bit_width in config.get("bit_width_sweep", [8, 10, 12]):
                for mode in modes:
                    b_a = b_o = b_w = int(bit_width)
                    input_bits = int(n_tokens) * d * b_a
                    qkv_output_bits = 3 * int(n_tokens) * d * b_o
                    weight_bits = 3 * d * d * b_w
                    programming_bits = int(mode.get("programming_events", 0)) * weight_bits
                    weight_stream_bits = weight_bits if mode.get("stream_weights", False) else 0
                    bus_bits = int((input_bits + qkv_output_bits + weight_stream_bits) * bus_multiplier)
                    total_bits = input_bits + qkv_output_bits + programming_bits + weight_stream_bits + bus_bits
                    rows.append(
                        {
                            "variant": variant["variant"],
                            "d": d,
                            "n_tokens": int(n_tokens),
                            "bit_width": bit_width,
                            "weight_mode": mode["name"],
                            "reuse_interval": mode.get("reuse_interval", ""),
                            "input_bits": input_bits,
                            "qkv_output_bits": qkv_output_bits,
                            "weight_stream_bits": weight_stream_bits,
                            "programming_bits": programming_bits,
                            "bus_bits": bus_bits,
                            "total_bits": total_bits,
                            "total_kib": f"{total_bits / 8.0 / 1024.0:.4f}",
                            "programming_share_percent": f"{100.0 * programming_bits / total_bits if total_bits else 0.0:.4f}",
                            "evidence_label": "analytical/modelled Q/K/V traffic sensitivity",
                        }
                    )
    return rows


QKV_TRAFFIC_FIELDS = [
    "variant",
    "d",
    "n_tokens",
    "bit_width",
    "weight_mode",
    "reuse_interval",
    "input_bits",
    "qkv_output_bits",
    "weight_stream_bits",
    "programming_bits",
    "bus_bits",
    "total_bits",
    "total_kib",
    "programming_share_percent",
    "evidence_label",
]
