"""Shared helper for the golden fixture generators: write the fixture, or with
``--check`` fail when the committed file no longer matches what the Python code
produces now."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def write_or_check(out: Path, data: dict, script: str, description: str) -> int:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--check", action="store_true", help="fail if the committed fixtures are stale")
    args = parser.parse_args()
    text = json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=False) + "\n"
    if args.check:
        current = out.read_text(encoding="utf-8") if out.exists() else ""
        if current != text:
            print(f"{out.relative_to(REPO)} is stale: run python rust/scripts/{script}", file=sys.stderr)
            return 1
        print(f"{out.relative_to(REPO)} is up to date")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out.relative_to(REPO)} ({len(text) / 1024:.0f} KiB)")
    return 0
