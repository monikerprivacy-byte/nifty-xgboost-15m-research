#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from operator_clean.compact_replay import build_and_export_compact_replay


def _json_default(value: Any) -> Any:
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build compact operator-clean replay events and baseline lane A metrics.")
    ap.add_argument("--db-path", default="data/nifty_options_master.duckdb")
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument("--embargo-bars", type=int, default=0)
    ap.add_argument("--output-dir", default="artifacts/research/compact_replay")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--shard-by", default="auto", choices=["auto", "none", "session_date"])
    ap.add_argument("--stop-on-error", action="store_true")
    args = ap.parse_args()

    summary = build_and_export_compact_replay(
        db_path=Path(str(args.db_path)).expanduser(),
        start_date=args.start_date,
        end_date=args.end_date,
        symbols=args.symbols,
        horizon_bars=int(args.horizon_bars),
        embargo_bars=int(args.embargo_bars),
        output_dir=args.output_dir,
        tag=args.tag,
        shard_by=args.shard_by,
        continue_on_error=not bool(args.stop_on_error),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=True, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
