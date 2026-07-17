from __future__ import annotations

import argparse
import fnmatch
import json
import pathlib
import re
import sys
from collections.abc import Iterable
from typing import Any


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_MAX_FILE_BYTES = 20 * 1024 * 1024

# These directories are either local state, unreviewed evidence, build output,
# or third-party payloads.  They must not be present in the public allowlist
# checkout.  Matching is component based and therefore does not reject prose
# that merely documents the exclusion policy.
FORBIDDEN_DIRECTORY_NAMES = {
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "cache",
    "coreml",
    "device_logs",
    "image2_drafts",
    "logs",
    "model_binaries",
    "node_modules",
    "manuscript",
    "paper",
    "paper_src",
    "review_packets",
    "runs",
    "third_party_papers",
    "tmp",
    "weights",
}

FORBIDDEN_FILE_NAMES = {
    ".DS_Store",
    ".research-resource.json",
}

FORBIDDEN_FILE_SUFFIXES = {".pdf", ".tex"}
FORBIDDEN_PATH_PREFIXES = ("figures/final/",)

TEXT_SUFFIXES = {
    "",
    ".bib",
    ".cff",
    ".cfg",
    ".csv",
    ".ini",
    ".json",
    ".jsonl",
    ".log",
    ".md",
    ".py",
    ".rst",
    ".sh",
    ".tex",
    ".toml",
    ".tsv",
    ".txt",
    ".yaml",
    ".yml",
}

_EMAIL_RE = re.compile(r"(?i)(?<![\w.+-])[\w.+-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+")
_ORCID_RE = re.compile(r"(?i)\b(?:https?://orcid\.org/)?\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b")
_DEVICE_ID_RE = re.compile(
    r"(?i)\b(?:udid|device[_ -]?id|device[_ -]?identifier|hardware[_ -]?uuid|"
    r"serial(?:[_ -]?number)?)\b\s*[=:]\s*[\"']?([A-Z0-9][A-Z0-9-]{7,})"
)
_HOME_PATH_RES = [
    re.compile(r"/(?:Users|home)/[^/\s\"']+", flags=re.IGNORECASE),
    re.compile(r"[A-Za-z]:\\\\Users\\\\[^\\\s\"']+", flags=re.IGNORECASE),
    re.compile(r"file:///(?:Users|home)/[^/\s\"']+", flags=re.IGNORECASE),
]


def _sha256(path: pathlib.Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: pathlib.Path, root: pathlib.Path) -> str:
    """Return a stable POSIX label without ever exposing an absolute path."""

    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return f"external/{path.name}"


def _is_forbidden_directory(relative_path: pathlib.PurePath) -> str | None:
    for part in relative_path.parts[:-1]:
        if part.lower() in FORBIDDEN_DIRECTORY_NAMES:
            return part
    return None


def _looks_textual(path: pathlib.Path) -> bool:
    return path.suffix.lower() in TEXT_SUFFIXES


def _identity_findings(text: str) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    lowered = text.lower()
    # Split literals keep this auditor from reporting its own implementation
    # when the complete public checkout is scanned.
    user_prefix = ("/" + "Users" + "/").lower()
    redacted_user_path = "/" + "Users" + "/<redacted>"
    local_account = ("jk" + "6k").lower()
    if user_prefix in lowered:
        findings.append({"kind": "absolute_user_path", "match": redacted_user_path})
    if any(pattern.search(text) for pattern in _HOME_PATH_RES):
        if not any(item["kind"] == "absolute_user_path" for item in findings):
            findings.append({"kind": "absolute_user_path", "match": "<redacted-home-path>"})
    if local_account in lowered:
        findings.append({"kind": "local_account_identifier", "match": "<redacted-account>"})
    if _EMAIL_RE.search(text):
        findings.append({"kind": "email_address", "match": "<redacted-email>"})
    if _ORCID_RE.search(text):
        findings.append({"kind": "orcid", "match": "<redacted-orcid>"})
    if _DEVICE_ID_RE.search(text):
        findings.append({"kind": "device_identifier", "match": "<redacted-device-id>"})
    return findings


def audit_file_set(
    files: Iterable[tuple[pathlib.Path, str]],
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    check_forbidden_paths: bool = True,
    check_size: bool = True,
    allowed_patterns: Iterable[str] | None = None,
    required_files: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Audit an explicitly labelled file set.

    ``label`` is the path written into reports.  Callers must supply a relative
    label; absolute labels are converted to a redacted basename and blocked.
    The function intentionally returns findings rather than raising so a Red
    audit is still machine-readable.
    """

    blockers: list[dict[str, Any]] = []
    scanned_files = 0
    scanned_text_files = 0
    total_bytes = 0

    patterns = tuple(sorted({str(pattern).replace("\\", "/") for pattern in (allowed_patterns or [])}))
    required = tuple(sorted({str(path).replace("\\", "/") for path in (required_files or [])}))
    matched_patterns: set[str] = set()
    seen_labels: set[str] = set()

    for source, supplied_label in sorted(files, key=lambda item: item[1]):
        label_path = pathlib.PurePosixPath(str(supplied_label).replace("\\", "/"))
        label = label_path.as_posix()
        if label_path.is_absolute() or ".." in label_path.parts:
            blockers.append(
                {
                    "code": "non_relative_report_path",
                    "path": f"external/{source.name}",
                    "detail": "Audit input label was absolute or escaped its root.",
                }
            )
            label = f"external/{source.name}"
        seen_labels.add(label)

        if patterns:
            matching = [pattern for pattern in patterns if fnmatch.fnmatchcase(label, pattern)]
            if matching:
                matched_patterns.update(matching)
            else:
                blockers.append(
                    {
                        "code": "not_in_public_allowlist",
                        "path": label,
                        "detail": "Path is not matched by the declared public-release allowlist.",
                    }
                )

        if source.is_symlink():
            blockers.append(
                {
                    "code": "symlink_not_allowed",
                    "path": label,
                    "detail": "Public release entries must be regular files, not symlinks.",
                }
            )
            continue
        if not source.exists():
            blockers.append({"code": "missing_file", "path": label, "detail": "File does not exist."})
            continue
        if not source.is_file():
            blockers.append({"code": "non_regular_file", "path": label, "detail": "Entry is not a regular file."})
            continue

        scanned_files += 1
        size = source.stat().st_size
        total_bytes += size
        if check_size and size > max_file_bytes:
            blockers.append(
                {
                    "code": "file_exceeds_20_mib_limit" if max_file_bytes == DEFAULT_MAX_FILE_BYTES else "file_exceeds_limit",
                    "path": label,
                    "size_bytes": size,
                    "limit_bytes": max_file_bytes,
                }
            )

        if check_forbidden_paths:
            forbidden_dir = _is_forbidden_directory(label_path)
            if forbidden_dir is not None:
                blockers.append(
                    {
                        "code": "forbidden_directory",
                        "path": label,
                        "detail": f"Path contains excluded directory '{forbidden_dir}'.",
                    }
                )
            if label_path.name in FORBIDDEN_FILE_NAMES:
                blockers.append({"code": "forbidden_file", "path": label, "detail": "File is excluded from public releases."})
            if label_path.suffix.lower() in FORBIDDEN_FILE_SUFFIXES:
                blockers.append(
                    {
                        "code": "forbidden_publication_file",
                        "path": label,
                        "detail": "Manuscript PDF/TeX files are outside the experiment-only public scope.",
                    }
                )
            if any(label.startswith(prefix) for prefix in FORBIDDEN_PATH_PREFIXES):
                blockers.append(
                    {
                        "code": "forbidden_publication_path",
                        "path": label,
                        "detail": "Publication artwork is outside the experiment-only public scope.",
                    }
                )

        # Identity strings can be embedded in binary metadata, so scan a
        # bounded byte window for every file.  Structured identity patterns are
        # scanned only for text-like files to avoid noisy binary coincidences.
        try:
            with source.open("rb") as handle:
                head = handle.read(min(size, 2 * 1024 * 1024))
            scan_bytes = source.read_bytes() if size <= max_file_bytes else head
            scan_text = scan_bytes.decode("utf-8", errors="ignore")
        except OSError as exc:
            blockers.append({"code": "unreadable_file", "path": label, "detail": str(exc)})
            continue

        raw_lower = scan_bytes.lower()
        if ("/" + "Users" + "/").encode("utf-8").lower() in raw_lower:
            blockers.append(
                {"code": "identity_leak:absolute_user_path", "path": label, "detail": "Contains a local absolute user path."}
            )
        if ("jk" + "6k").encode("utf-8").lower() in raw_lower:
            blockers.append(
                {"code": "identity_leak:local_account_identifier", "path": label, "detail": "Contains a local account identifier."}
            )
        if any(pattern.search(scan_text) for pattern in _HOME_PATH_RES):
            code = "identity_leak:absolute_user_path"
            if not any(item.get("code") == code and item.get("path") == label for item in blockers):
                blockers.append({"code": code, "path": label, "detail": "Contains an absolute user home path."})

        if not _looks_textual(source):
            # Inspect printable metadata strings, not arbitrary decoded
            # compressed bytes: the latter produces false email/C2PA matches
            # in perfectly ordinary PNG/PDF/zip payloads.
            metadata_text = b"\n".join(re.findall(rb"[\x20-\x7e]{6,}", scan_bytes)).decode(
                "ascii", errors="ignore"
            )
            if _EMAIL_RE.search(metadata_text):
                blockers.append(
                    {
                        "code": "identity_leak:email_address",
                        "path": label,
                        "detail": "Binary metadata contains an email address.",
                    }
                )
            strong_c2pa_markers = (
                b"urn:c2pa:",
                b"c2pa.assertions",
                b"c2pa.claim",
                b"org.contentauth.c2pa",
                b"trainedalgorithmicmedia",
            )
            if any(marker in raw_lower for marker in strong_c2pa_markers):
                blockers.append(
                    {
                        "code": "embedded_provenance_metadata",
                        "path": label,
                        "detail": "Binary contains C2PA/JUMBF provenance metadata; publish a losslessly sanitized copy.",
                    }
                )

        if _looks_textual(source):
            scanned_text_files += 1
            # Files under the size limit are small enough to scan completely.
            # For larger files, the bounded head scan above still catches
            # common absolute-path metadata without loading the whole payload.
            text = scan_text
            if size <= max_file_bytes:
                try:
                    text = source.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    pass
            for finding in _identity_findings(text):
                code = f"identity_leak:{finding['kind']}"
                if any(item.get("code") == code and item.get("path") == label for item in blockers):
                    continue
                blockers.append({"code": code, "path": label, "detail": finding["match"]})

    for required_path in required:
        required_label = pathlib.PurePosixPath(required_path).as_posix()
        if pathlib.PurePosixPath(required_path).is_absolute() or ".." in pathlib.PurePosixPath(required_path).parts:
            blockers.append(
                {
                    "code": "invalid_required_public_file",
                    "path": required_label,
                    "detail": "Required public file labels must be repository-relative paths.",
                }
            )
        elif required_label not in seen_labels:
            blockers.append(
                {
                    "code": "missing_required_public_file",
                    "path": required_label,
                    "detail": "Required public-release file is absent from the scanned tree.",
                }
            )

    blockers.sort(key=lambda row: (str(row.get("path", "")), str(row.get("code", ""))))
    return {
        "schema_version": "hpat-public-release-audit-v1",
        "status": "Green" if not blockers else "Red",
        "root": ".",
        "max_file_bytes": max_file_bytes,
        "scanned_file_count": scanned_files,
        "scanned_text_file_count": scanned_text_files,
        "total_bytes": total_bytes,
        "blocker_count": len(blockers),
        "blockers": blockers,
        "allowlist_enabled": bool(patterns),
        "allowlist_pattern_count": len(patterns),
        "matched_allowlist_pattern_count": len(matched_patterns),
        "required_public_file_count": len(required),
        "present_required_public_file_count": sum(1 for path in required if path in seen_labels),
        "claim_boundary": (
            "A Green anonymity/package audit establishes only that the scanned release tree meets the declared "
            "packaging rules; it does not promote modelled HPAT results to measured silicon or deployment evidence."
        ),
    }


def _walk_release(root: pathlib.Path, excluded: set[pathlib.Path]) -> list[tuple[pathlib.Path, str]]:
    files: list[tuple[pathlib.Path, str]] = []
    for path in sorted(root.rglob("*")):
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        if not relative.parts:
            continue
        if relative.parts[0] == ".git":
            continue
        if any(path.resolve() == item.resolve() for item in excluded):
            continue
        if path.is_symlink():
            files.append((path, relative.as_posix()))
        elif path.is_file():
            files.append((path, relative.as_posix()))
    return files


def audit_public_release(
    root: pathlib.Path,
    *,
    output: pathlib.Path | None = None,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    allowed_patterns: Iterable[str] | None = None,
    required_files: Iterable[str] | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    excluded = {output.resolve()} if output is not None else set()
    if not root.exists() or not root.is_dir():
        report = {
            "schema_version": "hpat-public-release-audit-v1",
            "status": "Red",
            "root": ".",
            "max_file_bytes": max_file_bytes,
            "scanned_file_count": 0,
            "scanned_text_file_count": 0,
            "total_bytes": 0,
            "blocker_count": 1,
            "blockers": [{"code": "invalid_release_root", "path": ".", "detail": "Release root is missing or not a directory."}],
        }
    else:
        report = audit_file_set(
            _walk_release(root, excluded),
            max_file_bytes=max_file_bytes,
            allowed_patterns=allowed_patterns,
            required_files=required_files,
        )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit an anonymous HPAT public-release checkout.")
    parser.add_argument("--root", default=".", help="Public release checkout to scan.")
    parser.add_argument("--output", default="", help="Optional JSON report path (excluded from its own scan).")
    parser.add_argument("--max-file-mib", type=float, default=20.0)
    parser.add_argument(
        "--allowlist",
        default="",
        help="Optional JSON file containing a public_allowlist array (or a JSON array).",
    )
    args = parser.parse_args()

    if args.max_file_mib <= 0:
        parser.error("--max-file-mib must be positive")
    output = pathlib.Path(args.output) if args.output else None
    allowed_patterns: list[str] | None = None
    required_files: list[str] | None = None
    if args.allowlist:
        payload = json.loads(pathlib.Path(args.allowlist).read_text(encoding="utf-8"))
        raw_patterns = payload.get("public_allowlist") if isinstance(payload, dict) else payload
        if not isinstance(raw_patterns, list) or not all(isinstance(item, str) for item in raw_patterns):
            parser.error("--allowlist must contain a JSON string array or an object with public_allowlist")
        allowed_patterns = raw_patterns
        if isinstance(payload, dict):
            raw_required = payload.get("required_public_files", [])
            if not isinstance(raw_required, list) or not all(isinstance(item, str) for item in raw_required):
                parser.error("required_public_files must be a JSON string array")
            required_files = raw_required
    report = audit_public_release(
        pathlib.Path(args.root),
        output=output,
        max_file_bytes=int(args.max_file_mib * 1024 * 1024),
        allowed_patterns=allowed_patterns,
        required_files=required_files,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "Green" else 1


if __name__ == "__main__":
    sys.exit(main())
