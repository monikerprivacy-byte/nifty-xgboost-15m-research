#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime

from low_conf_manipulated_move_label_pack import (
    DEFAULT_SNAPSHOT_PATH,
    DEFAULT_SNAPSHOT_PATHS,
    build_low_conf_label_pack,
    write_low_conf_label_pack_outputs,
)


def main() -> None:
    labeled, summary, schema_rows = build_low_conf_label_pack(DEFAULT_SNAPSHOT_PATHS)
    paths = write_low_conf_label_pack_outputs(
        labeled=labeled,
        summary=summary,
        schema_rows=schema_rows,
    )
    payload = {
        "generated_at": datetime.now().isoformat(),
        "snapshot_paths": summary.get("snapshot_paths", [str(DEFAULT_SNAPSHOT_PATH)]),
        "rows_total": int(summary.get("rows_total", 0) or 0),
        "low_conf_rows": int(summary.get("low_conf_rows", 0) or 0),
        "label_counts": summary.get("label_counts", {}),
        "overall_hit_rates": summary.get("overall_hit_rates", {}),
        "outputs": {key: str(path) for key, path in paths.items()},
    }
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
