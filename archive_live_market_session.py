#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.live_market_archive import DEFAULT_ARCHIVE_ROOT, build_session_archive


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a sealed session Parquet archive from live market rows.")
    parser.add_argument("--date", required=True, help="Session date YYYY-MM-DD")
    parser.add_argument("--input", default="", help="Optional explicit JSONL/Parquet source path.")
    parser.add_argument("--output-root", default=str(DEFAULT_ARCHIVE_ROOT), help="Archive root directory.")
    parser.add_argument("--compression", default="zstd", help="Parquet compression codec.")
    parser.add_argument("--force", action="store_true", help="Rebuild even if COMPLETE manifest already exists.")
    parser.add_argument("--json-out", default="", help="Optional JSON output path.")
    args = parser.parse_args()

    result = build_session_archive(
        str(args.date),
        explicit_input=(Path(args.input).expanduser().resolve() if str(args.input or "").strip() else None),
        output_root=Path(str(args.output_root)).expanduser().resolve(),
        compression=str(args.compression),
        force=bool(args.force),
    )
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if str(args.json_out or "").strip():
        out = Path(str(args.json_out)).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
