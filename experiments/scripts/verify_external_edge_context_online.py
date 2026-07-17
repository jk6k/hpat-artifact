from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import urllib.error
import urllib.request
from typing import Any

from _common import REPO_ROOT, base_manifest, ensure_dir, read_csv, relative, sha256_file, utc_now, write_csv, write_json


CLAIM_BOUNDARY = (
    "External edge/mobile context is verified public context only. It is not an author-measured "
    "HPAT edge/mobile baseline, not measured HPAT speedup, and not silicon validation."
)

FIELDS = [
    "source_id",
    "source_url",
    "http_status",
    "final_url",
    "retrieved_utc",
    "content_type",
    "content_length_header",
    "hash_scope",
    "content_sha256",
    "verification_status",
    "error",
    "source_type",
    "metric_scope",
    "safe_use",
    "must_not_imply",
    "external_data_label",
    "claim_boundary",
]


def _fetch(url: str, timeout: int, max_bytes: int) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "HPAT evidence-context-verifier/1.0 (public-source metadata only)",
            "Accept": "*/*",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = int(getattr(response, "status", 0) or response.getcode())
            final_url = response.geturl()
            headers = response.headers
            data = response.read(max_bytes)
            return {
                "http_status": status,
                "final_url": final_url,
                "content_type": headers.get("content-type", ""),
                "content_length_header": headers.get("content-length", ""),
                "hash_scope": f"first_{len(data)}_bytes_max_{max_bytes}",
                "content_sha256": hashlib.sha256(data).hexdigest(),
                "verification_status": "online_verified" if 200 <= status < 400 and data else "online_retrieved_non_ok_or_empty",
                "error": "",
            }
    except urllib.error.HTTPError as exc:
        payload = exc.read(max_bytes) if exc.fp else b""
        return {
            "http_status": int(exc.code),
            "final_url": exc.geturl(),
            "content_type": exc.headers.get("content-type", "") if exc.headers else "",
            "content_length_header": exc.headers.get("content-length", "") if exc.headers else "",
            "hash_scope": f"first_{len(payload)}_bytes_max_{max_bytes}",
            "content_sha256": hashlib.sha256(payload).hexdigest() if payload else "",
            "verification_status": "http_error",
            "error": str(exc),
        }
    except Exception as exc:  # pragma: no cover - network dependent
        return {
            "http_status": "",
            "final_url": "",
            "content_type": "",
            "content_length_header": "",
            "hash_scope": f"first_0_bytes_max_{max_bytes}",
            "content_sha256": "",
            "verification_status": "retrieval_failed",
            "error": repr(exc),
        }


def run(output_dir: pathlib.Path, source_csv: pathlib.Path, timeout: int, max_bytes: int) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    rows = read_csv(source_csv)
    out_rows: list[dict[str, Any]] = []
    for row in rows:
        result = _fetch(row["source_url"], timeout=timeout, max_bytes=max_bytes)
        out_rows.append(
            {
                "source_id": row.get("source_id", ""),
                "source_url": row.get("source_url", ""),
                "http_status": result["http_status"],
                "final_url": result["final_url"],
                "retrieved_utc": utc_now(),
                "content_type": result["content_type"],
                "content_length_header": result["content_length_header"],
                "hash_scope": result["hash_scope"],
                "content_sha256": result["content_sha256"],
                "verification_status": result["verification_status"],
                "error": result["error"],
                "source_type": row.get("source_type", ""),
                "metric_scope": row.get("metric_scope", ""),
                "safe_use": row.get("safe_use", ""),
                "must_not_imply": row.get("must_not_imply", ""),
                "external_data_label": row.get("external_data_label", "external_public_context; not author-measured HPAT baseline"),
                "claim_boundary": CLAIM_BOUNDARY,
            }
        )

    csv_path = tables_dir / "external_edge_context_online_verification.csv"
    project_csv = REPO_ROOT / "tables" / "external_edge_context_online_verification.csv"
    write_csv(csv_path, out_rows, FIELDS)
    write_csv(project_csv, out_rows, FIELDS)
    failures = [row for row in out_rows if row["verification_status"] != "online_verified"]
    manifest_path = output_dir / "external_edge_context_online_verification_manifest.json"
    manifest = base_manifest("external_edge_context_online_verification", "online verification for external edge/mobile context")
    manifest.update(
        {
            "status": "context_verified_with_warnings" if failures else "context_verified",
            "source_csv": relative(source_csv),
            "source_csv_sha256": sha256_file(source_csv),
            "outputs": [relative(csv_path), relative(project_csv)],
            "row_count": len(out_rows),
            "warning_count": len(failures),
            "timeout_seconds": timeout,
            "max_bytes_per_source": max_bytes,
            "claim_boundary": CLAIM_BOUNDARY,
            "promotion_note": "Use only as external motivation/related context. Do not compute HPAT speedup from these rows.",
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; online context verification is short and metadata-only.",
        }
    )
    write_json(manifest_path, manifest)
    return {"csv": csv_path, "project_csv": project_csv, "manifest": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-csv", default=str(REPO_ROOT / "tables" / "external_edge_context_verified.csv"))
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--max-bytes", type=int, default=262144)
    parser.add_argument("--config", default=None, help="Accepted for run_all compatibility; unused.")
    args = parser.parse_args()
    outputs = run(pathlib.Path(args.output_dir), pathlib.Path(args.source_csv), args.timeout, args.max_bytes)
    print(json.dumps({key: relative(value) for key, value in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
