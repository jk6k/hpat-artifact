from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from typing import Any

from _common import REPO_ROOT, base_manifest, ensure_dir, project_write_skipped, read_csv, relative, write_csv, write_json
from hpat_eval.mobilevit_loader import select_device, sync_device, variants_from_config


SUMMARY_FIELDS = [
    "variant",
    "model_name",
    "input_shape",
    "backend",
    "device",
    "precision",
    "status",
    "blocked_reason",
    "power_method",
    "power_scope",
    "idle_power_w_mean",
    "active_power_w_mean",
    "idle_subtracted_power_w_mean",
    "active_gpu_power_w_mean",
    "latency_ms_mean",
    "latency_ms_median",
    "inference_count",
    "energy_mj_per_inference_mean",
    "idle_sample_count",
    "active_sample_count",
    "powermetrics_interval_ms",
    "powermetrics_samples",
    "raw_power_source",
    "raw_latency_source",
    "evidence_label",
    "claim_boundary",
]

RAW_POWER_FIELDS = [
    "variant",
    "phase",
    "sample_index",
    "cpu_power_w",
    "gpu_power_w",
    "ane_power_w",
    "combined_power_w",
    "selected_power_w",
    "raw_excerpt",
]

RAW_LATENCY_FIELDS = [
    "variant",
    "model_name",
    "input_shape",
    "backend",
    "device",
    "precision",
    "sample_index",
    "latency_ms",
    "measurement_phase",
    "evidence_label",
]

CLAIM_BOUNDARY = (
    "Apple M5 Pro MPS desktop power is local powermetrics evidence only; "
    "not mobile/edge deployment, not HPAT speedup, and not HPAT silicon power."
)


def _available(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _powermetrics_cmd(interval_ms: int, samples: int) -> list[str]:
    executable = shutil.which("powermetrics") or "/usr/bin/powermetrics"
    cmd = [executable, "--samplers", "cpu_power,gpu_power", "-i", str(interval_ms), "-n", str(samples)]
    if os.geteuid() == 0:
        return cmd
    return ["sudo", "-n", *cmd]


def _run_powermetrics(interval_ms: int, samples: int, timeout_s: float | None = None) -> subprocess.CompletedProcess[str]:
    timeout_s = timeout_s or max(10.0, samples * interval_ms / 1000.0 + 10.0)
    return subprocess.run(
        _powermetrics_cmd(interval_ms, samples),
        text=True,
        capture_output=True,
        timeout=timeout_s,
    )


def _preflight_powermetrics(interval_ms: int) -> tuple[bool, str]:
    executable = shutil.which("powermetrics")
    if not executable:
        return False, "powermetrics executable not found"
    try:
        proc = _run_powermetrics(interval_ms, 1)
    except Exception as exc:
        return False, f"powermetrics preflight failed: {exc}"
    if proc.returncode != 0:
        text = (proc.stderr or proc.stdout or "").strip()
        return False, text or f"powermetrics returned {proc.returncode}"
    return True, "powermetrics preflight ok"


def _split_samples(text: str) -> list[str]:
    chunks = re.split(r"(?=^\*\*\* Sampled)", text, flags=re.MULTILINE)
    chunks = [chunk.strip() for chunk in chunks if chunk.strip()]
    return chunks or ([text.strip()] if text.strip() else [])


def _parse_power_line(line: str) -> tuple[str, float] | None:
    lower = line.lower()
    key = ""
    if "cpu power" in lower:
        key = "cpu_power_w"
    elif "gpu power" in lower:
        key = "gpu_power_w"
    elif "ane power" in lower:
        key = "ane_power_w"
    elif "combined power" in lower:
        key = "combined_power_w"
    if not key:
        return None
    match = re.search(r"([-+]?\d+(?:\.\d+)?)\s*(mW|W)\b", line)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    if unit == "mW":
        value /= 1000.0
    return key, value


def _parse_powermetrics(text: str, variant: str, phase: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample_index, chunk in enumerate(_split_samples(text)):
        row: dict[str, Any] = {
            "variant": variant,
            "phase": phase,
            "sample_index": sample_index,
            "cpu_power_w": "",
            "gpu_power_w": "",
            "ane_power_w": "",
            "combined_power_w": "",
            "selected_power_w": "",
            "raw_excerpt": " | ".join(chunk.splitlines()[:8])[:700],
        }
        for line in chunk.splitlines():
            parsed = _parse_power_line(line)
            if parsed:
                key, value = parsed
                row[key] = f"{value:.6f}"
        selected = _selected_power_w(row)
        if selected is not None:
            row["selected_power_w"] = f"{selected:.6f}"
        if any(row[key] != "" for key in ["cpu_power_w", "gpu_power_w", "ane_power_w", "combined_power_w"]):
            rows.append(row)
    return rows


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return statistics.fmean(finite) if finite else 0.0


def _float_or_none(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def _selected_power_w(row: dict[str, Any]) -> float | None:
    combined = _float_or_none(row.get("combined_power_w"))
    if combined is not None:
        return combined
    cpu = _float_or_none(row.get("cpu_power_w")) or 0.0
    gpu = _float_or_none(row.get("gpu_power_w")) or 0.0
    ane = _float_or_none(row.get("ane_power_w")) or 0.0
    total = cpu + gpu + ane
    return total if total > 0 else None


def _phase_mean(rows: list[dict[str, Any]], phase: str, field: str) -> float:
    return _mean([value for value in (_float_or_none(row.get(field)) for row in rows if row.get("phase") == phase) if value is not None])


def _existing_project_power_ok(path: pathlib.Path) -> bool:
    if not path.exists():
        return False
    try:
        return any(row.get("status") == "ok" for row in read_csv(path))
    except Exception:
        return False


def _write_project_summary(path: pathlib.Path, rows: list[dict[str, Any]]) -> bool:
    if project_write_skipped(path):
        return False
    has_new_ok = any(row.get("status") == "ok" for row in rows)
    if not has_new_ok and _existing_project_power_ok(path):
        return False
    write_csv(path, rows, SUMMARY_FIELDS)
    return True


def _measure_idle(variant: str, interval_ms: int, samples: int) -> list[dict[str, Any]]:
    proc = _run_powermetrics(interval_ms, samples)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "").strip() or f"powermetrics returned {proc.returncode}")
    return _parse_powermetrics(proc.stdout, variant, "idle")


def _measure_active(
    variant: str,
    model_name: str,
    input_shape: str,
    torch: Any,
    model: Any,
    x: Any,
    device: Any,
    interval_ms: int,
    samples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    latency_rows: list[dict[str, Any]] = []
    sample_index = 0
    timeout_s = max(20.0, samples * interval_ms / 1000.0 + 15.0)
    deadline = time.monotonic() + timeout_s
    with tempfile.NamedTemporaryFile("w+", encoding="utf-8") as stdout_file, tempfile.NamedTemporaryFile(
        "w+", encoding="utf-8"
    ) as stderr_file:
        proc = subprocess.Popen(
            _powermetrics_cmd(interval_ms, samples),
            text=True,
            stdout=stdout_file,
            stderr=stderr_file,
        )
        timed_out = False
        with torch.no_grad():
            while proc.poll() is None:
                if time.monotonic() > deadline:
                    timed_out = True
                    proc.terminate()
                    break
                sync_device(torch, device)
                t0 = time.perf_counter()
                _ = model(x)
                sync_device(torch, device)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                latency_rows.append(
                    {
                        "variant": variant,
                        "model_name": model_name,
                        "input_shape": input_shape,
                        "backend": getattr(device, "type", str(device)),
                        "device": str(device),
                        "precision": "fp32",
                        "sample_index": sample_index,
                        "latency_ms": f"{latency_ms:.6f}",
                        "measurement_phase": "active_power_window",
                        "evidence_label": "raw Apple M5 Pro MPS desktop latency sample during powermetrics window",
                    }
                )
                sample_index += 1
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read()
        stderr = stderr_file.read()
    if timed_out:
        raise RuntimeError(f"powermetrics active window exceeded {timeout_s:.1f}s timeout")
    if proc.returncode != 0:
        raise RuntimeError((stderr or stdout or "").strip() or f"powermetrics returned {proc.returncode}")
    return _parse_powermetrics(stdout, variant, "active"), latency_rows


def _blocked_rows(config: dict[str, Any], reason: str, interval_ms: int, samples: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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
                "blocked_reason": reason,
                "power_method": "powermetrics cpu_power,gpu_power",
                "power_scope": "Apple M5 Pro MPS desktop local",
                "idle_power_w_mean": "",
                "active_power_w_mean": "",
                "idle_subtracted_power_w_mean": "",
                "active_gpu_power_w_mean": "",
                "latency_ms_mean": "",
                "latency_ms_median": "",
                "inference_count": "",
                "energy_mj_per_inference_mean": "",
                "idle_sample_count": 0,
                "active_sample_count": 0,
                "powermetrics_interval_ms": interval_ms,
                "powermetrics_samples": samples,
                "raw_power_source": "",
                "raw_latency_source": "",
                "evidence_label": "blocked Apple M5 Pro MPS power measurement",
                "claim_boundary": CLAIM_BOUNDARY,
            }
        )
    return rows


def run(
    output_dir: pathlib.Path,
    config: dict[str, Any],
    device_request: str,
    warmup: int,
    interval_ms: int,
    samples: int,
) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    raw_dir = ensure_dir(output_dir / "raw")
    manifest_path = output_dir / "mps_power_probe_manifest.json"
    summary_csv = tables_dir / "mobilevit_mps_power_measured.csv"
    project_summary_csv = REPO_ROOT / "tables" / "mobilevit_mps_power_measured.csv"
    raw_power_csv = raw_dir / "mobilevit_mps_powermetrics_samples.csv"
    raw_latency_csv = raw_dir / "mobilevit_mps_power_window_latency_samples.csv"
    manifest = base_manifest("mps_power_probe", "Apple M5 Pro MPS desktop power probe")
    manifest.update(
        {
            "requested_device": device_request,
            "warmup": warmup,
            "powermetrics_interval_ms": interval_ms,
            "powermetrics_samples": samples,
            "power_method": "powermetrics cpu_power,gpu_power",
            "claim_boundary": CLAIM_BOUNDARY,
            "caffeinate_used": os.environ.get("HPAT_CAFFEINATE_USED", "").strip() == "1",
            "caffeinate_reason": "Use caffeinate for power probes so the active window is not interrupted by sleep.",
        }
    )

    ok, reason = _preflight_powermetrics(interval_ms)
    if not ok:
        rows = _blocked_rows(config, reason, interval_ms, samples)
        write_csv(summary_csv, rows, SUMMARY_FIELDS)
        project_written = _write_project_summary(project_summary_csv, rows)
        manifest.update(
            {
                "status": "blocked",
                "blocked_reason": reason,
                "outputs": [relative(summary_csv)] + ([relative(project_summary_csv)] if project_written else []),
                "project_write_performed": project_written,
                "project_write_note": "Blocked probe rows do not overwrite an existing project table with status=ok.",
                "promotion_note": "Run `sudo -v` in a local terminal, then rerun the mps-power-probe target to collect powermetrics samples.",
            }
        )
        write_json(manifest_path, manifest)
        return {"summary_csv": summary_csv, "project_summary_csv": project_summary_csv, "manifest": manifest_path}

    missing = [name for name in ["torch", "timm"] if not _available(name)]
    if missing:
        reason = f"Missing Python packages: {', '.join(missing)}"
        rows = _blocked_rows(config, reason, interval_ms, samples)
        write_csv(summary_csv, rows, SUMMARY_FIELDS)
        project_written = _write_project_summary(project_summary_csv, rows)
        manifest.update(
            {
                "status": "blocked",
                "blocked_reason": reason,
                "outputs": [relative(summary_csv)] + ([relative(project_summary_csv)] if project_written else []),
                "project_write_performed": project_written,
                "project_write_note": "Blocked probe rows do not overwrite an existing project table with status=ok.",
            }
        )
        write_json(manifest_path, manifest)
        return {"summary_csv": summary_csv, "project_summary_csv": project_summary_csv, "manifest": manifest_path}

    import torch  # type: ignore
    import timm  # type: ignore

    device, device_type, device_reason = select_device(torch, device_request)
    summary_rows: list[dict[str, Any]] = []
    raw_power_rows: list[dict[str, Any]] = []
    raw_latency_rows: list[dict[str, Any]] = []
    for spec in variants_from_config(config):
        variant = spec["variant"]
        model_name = spec.get("timm_model", "")
        resolution = int(spec["input_resolution"])
        input_shape = f"1x3x{resolution}x{resolution}"
        try:
            model = timm.create_model(model_name, pretrained=False).eval().to(device)
            x = torch.randn(1, 3, resolution, resolution, device=device)
            with torch.no_grad():
                for _ in range(warmup):
                    _ = model(x)
                sync_device(torch, device)
            idle_rows = _measure_idle(variant, interval_ms, samples)
            active_rows, latency_rows = _measure_active(variant, model_name, input_shape, torch, model, x, device, interval_ms, samples)
            raw_power_rows.extend(idle_rows)
            raw_power_rows.extend(active_rows)
            raw_latency_rows.extend(latency_rows)
            idle_power = _phase_mean(idle_rows, "idle", "selected_power_w")
            active_power = _phase_mean(active_rows, "active", "selected_power_w")
            active_gpu_power = _phase_mean(active_rows, "active", "gpu_power_w")
            net_power = max(0.0, active_power - idle_power)
            latency_values = [
                value
                for value in (_float_or_none(row.get("latency_ms")) for row in latency_rows)
                if value is not None
            ]
            latency_mean = _mean(latency_values)
            latency_median = statistics.median(latency_values) if latency_values else 0.0
            summary_rows.append(
                {
                    "variant": variant,
                    "model_name": model_name,
                    "input_shape": input_shape,
                    "backend": device_type,
                    "device": str(device),
                    "precision": "fp32",
                    "status": "ok",
                    "blocked_reason": "",
                    "power_method": "powermetrics cpu_power,gpu_power",
                    "power_scope": "idle-subtracted CPU+GPU+ANE when combined power is unavailable",
                    "idle_power_w_mean": f"{idle_power:.6f}",
                    "active_power_w_mean": f"{active_power:.6f}",
                    "idle_subtracted_power_w_mean": f"{net_power:.6f}",
                    "active_gpu_power_w_mean": f"{active_gpu_power:.6f}",
                    "latency_ms_mean": f"{latency_mean:.6f}",
                    "latency_ms_median": f"{latency_median:.6f}",
                    "inference_count": len(latency_values),
                    "energy_mj_per_inference_mean": f"{net_power * latency_mean:.6f}",
                    "idle_sample_count": len(idle_rows),
                    "active_sample_count": len(active_rows),
                    "powermetrics_interval_ms": interval_ms,
                    "powermetrics_samples": samples,
                    "raw_power_source": relative(raw_power_csv),
                    "raw_latency_source": relative(raw_latency_csv),
                    "evidence_label": "measured Apple M5 Pro MPS desktop power with idle baseline; not edge evidence",
                    "claim_boundary": CLAIM_BOUNDARY,
                }
            )
        except Exception as exc:
            summary_rows.append(_blocked_rows({"mobilevit_variants": [{"name": variant, "timm_model": model_name, "input_resolution": resolution}]}, str(exc), interval_ms, samples)[0])

    write_csv(raw_power_csv, raw_power_rows, RAW_POWER_FIELDS)
    write_csv(raw_latency_csv, raw_latency_rows, RAW_LATENCY_FIELDS)
    write_csv(summary_csv, summary_rows, SUMMARY_FIELDS)
    project_written = _write_project_summary(project_summary_csv, summary_rows)
    manifest.update(
        {
            "status": "ok" if summary_rows and all(row["status"] == "ok" for row in summary_rows) else "partial",
            "device": str(device),
            "device_type": device_type,
            "device_reason": device_reason,
            "torch_version": getattr(torch, "__version__", "unknown"),
            "timm_version": getattr(timm, "__version__", "unknown"),
            "outputs": [relative(raw_power_csv), relative(raw_latency_csv), relative(summary_csv)]
            + ([relative(project_summary_csv)] if project_written else []),
            "project_write_performed": project_written,
            "project_write_note": "Project table is updated only for new ok rows or when no prior ok project power rows exist.",
            "promotion_note": "Use only as local Apple M5 Pro MPS desktop power/energy reference. Do not use as mobile/edge or HPAT silicon evidence.",
        }
    )
    write_json(manifest_path, manifest)
    return {
        "raw_power_csv": raw_power_csv,
        "raw_latency_csv": raw_latency_csv,
        "summary_csv": summary_csv,
        "project_summary_csv": project_summary_csv,
        "manifest": manifest_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"))
    parser.add_argument("--device", default="mps", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--interval-ms", type=int, default=500)
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    from _common import load_json

    outputs = run(
        pathlib.Path(args.output_dir),
        load_json(pathlib.Path(args.config)),
        args.device,
        args.warmup,
        args.interval_ms,
        args.samples,
    )
    print(json.dumps({key: relative(value) for key, value in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
