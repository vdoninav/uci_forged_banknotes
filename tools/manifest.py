#!/usr/bin/env python3
"""Checksums of the deterministic outputs, to verify that a rerun reproduces them.

    python tools/manifest.py write    # record SHA-256 of every deterministic output
    python tools/manifest.py check    # compare the files on disk with the record

Covered: ``data/processed/*.csv`` and every ``.csv``, ``.md`` and ``.json``
file under ``results/`` except ``results/runtime/`` (wall-clock measurements)
and ``results/logs/`` (console output). Figures are not covered because PNG
bytes depend on the font rasteriser of the platform.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MANIFEST = RESULTS / "MANIFEST.sha256"
EXCLUDED_DIRS = {"runtime", "logs"}
SUFFIXES = {".csv", ".md", ".json"}


def covered_files() -> list[Path]:
    files = sorted((ROOT / "data" / "processed").glob("*.csv"))
    for path in sorted(RESULTS.rglob("*")):
        relative = path.relative_to(RESULTS)
        if path.is_file() and path.suffix in SUFFIXES and relative.parts[0] not in EXCLUDED_DIRS:
            files.append(path)
    return files


def digests() -> dict[str, str]:
    return {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in covered_files()
    }


def write() -> int:
    current = digests()
    MANIFEST.write_text("".join(f"{digest}  {name}\n" for name, digest in current.items()))
    print(f"wrote {MANIFEST.relative_to(ROOT)} with {len(current)} files")
    return 0


def check() -> int:
    if not MANIFEST.exists():
        print(f"{MANIFEST.relative_to(ROOT)} not found; run `python tools/manifest.py write` first")
        return 1
    recorded = dict(reversed(line.split("  ", 1)) for line in MANIFEST.read_text().splitlines() if line.strip())
    current = digests()
    changed = sorted(name for name in recorded if name in current and current[name] != recorded[name])
    missing = sorted(name for name in recorded if name not in current)
    extra = sorted(name for name in current if name not in recorded)
    for label, names in (("CHANGED", changed), ("MISSING", missing), ("NOT RECORDED", extra)):
        for name in names:
            print(f"{label}: {name}")
    if changed or missing or extra:
        print(f"manifest check FAILED: {len(changed)} changed, {len(missing)} missing, {len(extra)} not recorded")
        return 1
    print(f"manifest check ok: {len(current)} files are byte-identical to the record")
    return 0


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) == 2 else ""
    if command not in ("write", "check"):
        print(__doc__)
        sys.exit(2)
    sys.exit(write() if command == "write" else check())
