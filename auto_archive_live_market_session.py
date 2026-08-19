#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.live_market_archive import (
    DEFAULT_ARCHIVE_ROOT,
    DEFAULT_DUMP_SUMMARY_PATH,
    maybe_archive_from_dump_summary,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build or reuse a sealed live-market archive from the latest finished dump summary.")
    parser.add_argument("--summary", default=str(DEFAULT_DUMP_SUMMARY_PATH), help="Latest dump summary JSON path.")
    parser.add_argument("--output-root", default=str(DEFAULT_ARCHIVE_ROOT), help="Archive root directory.")
    parser.add_argument("--force", action="store_true", help="Rebuild even if COMPLETE manifest already exists.")
    parser.add_argument("--quiet-skip", action="store_true", help="Print nothing for skip/no-op outcomes.")
    args = parser.parse_args()

    result = maybe_archive_from_dump_summary(
        summary_path=Path(str(args.summary)).expanduser().resolve(),
        output_root=Path(str(args.output_root)).expanduser().resolve(),
        force=bool(args.force),
    )
    if bool(args.quiet_skip) and str(result.get("action") or "") == "skip":
        return 0
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
