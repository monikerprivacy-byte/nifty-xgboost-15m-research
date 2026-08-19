#!/usr/bin/env python3
from __future__ import annotations

import json

from low_conf_manipulated_move_regime_trainer import run_low_conf_regime_research, write_research_outputs


def main() -> None:
    summary = run_low_conf_regime_research()
    write_research_outputs(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
