#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from utils.operator_materializer import materialize_operator_state_tables


def main() -> int:
    ap = argparse.ArgumentParser(description="Materialize operator-first state tables into DuckDB.")
    ap.add_argument("--db-path", default=None, help="DuckDB path. Defaults to settings.DB_PATH")
    ap.add_argument("--start-date", default=None, help="Inclusive YYYY-MM-DD")
    ap.add_argument("--end-date", default=None, help="Inclusive YYYY-MM-DD")
    ap.add_argument("--symbols", default="", help="Comma-separated symbols")
    args = ap.parse_args()

    summary = materialize_operator_state_tables(
        db_path=args.db_path,
        start_date=args.start_date,
        end_date=args.end_date,
        symbols=args.symbols,
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0 if bool(summary.get("ok", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
