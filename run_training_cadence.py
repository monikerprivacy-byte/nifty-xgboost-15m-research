"""
run_training_cadence.py
=======================

Automation-friendly training runner:
- Daily run: warm-start profile (faster)
- Weekly run: deep-scan profile (fresh retrain)

Usage examples:
  python run_training_cadence.py
  python run_training_cadence.py --mode daily
  python run_training_cadence.py --mode weekly --data-source AUTO
  python run_training_cadence.py --mode auto --weekly-day SAT --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict

from trainer import XGBTrainer, resolve_retrain_profile
from settings import (
    NSE_HOLIDAYS,
    RETRAIN_PROFILES,
    XGB_MODEL_PATHS,
    XGB_MODEL_PATHS_EOD,
    XGB_STACK_MODEL_PATHS,
)


def _first_existing(*names: str) -> str:
    for name in names:
        if name in RETRAIN_PROFILES:
            return name
    return next(iter(RETRAIN_PROFILES.keys()))


def _normalize_day(value: str) -> str:
    raw = str(value or "").strip().upper()
    aliases = {
        "MON": "MON",
        "MONDAY": "MON",
        "TUE": "TUE",
        "TUES": "TUE",
        "TUESDAY": "TUE",
        "WED": "WED",
        "WEDNESDAY": "WED",
        "THU": "THU",
        "THUR": "THU",
        "THURS": "THU",
        "THURSDAY": "THU",
        "FRI": "FRI",
        "FRIDAY": "FRI",
        "SAT": "SAT",
        "SATURDAY": "SAT",
        "SUN": "SUN",
        "SUNDAY": "SUN",
    }
    return aliases.get(raw, "SUN")


def _profile_min_date(profile_name: str) -> str | None:
    cfg = RETRAIN_PROFILES.get(resolve_retrain_profile(profile_name), {}) or {}
    rolling_days = cfg.get("rolling_days")
    if rolling_days is None:
        return None
    try:
        days = int(rolling_days)
    except Exception:
        return None
    return (datetime.now().date() - timedelta(days=max(1, days))).strftime("%Y-%m-%d")


def _remove_model_files() -> int:
    removed = 0
    all_paths = list(XGB_MODEL_PATHS.values()) + list(XGB_MODEL_PATHS_EOD.values()) + list(XGB_STACK_MODEL_PATHS.values())
    seen: set[str] = set()
    for p in all_paths:
        fp = Path(str(p))
        key = str(fp.resolve()) if fp.exists() else str(fp)
        if key in seen:
            continue
        seen.add(key)
        if fp.exists() and fp.is_file():
            fp.unlink(missing_ok=True)
            removed += 1
    return removed


def _decide_run_mode(mode: str, weekly_day: str) -> str:
    selected = str(mode or "auto").strip().lower()
    if selected in {"daily", "weekly"}:
        return selected
    if selected != "auto":
        return "daily"
    today = datetime.now().strftime("%a").upper()[:3]
    return "weekly" if today == _normalize_day(weekly_day) else "daily"


def _is_market_hours_now(now_dt: datetime | None = None) -> bool:
    now = now_dt or datetime.now()
    if now.weekday() >= 5:
        return False
    if now.date().isoformat() in {str(d).strip() for d in (NSE_HOLIDAYS or []) if str(d).strip()}:
        return False
    start = now.replace(hour=9, minute=15, second=0, microsecond=0)
    end = now.replace(hour=15, minute=35, second=0, microsecond=0)
    return start <= now <= end


def main() -> None:
    default_daily = _first_existing("LAST_120D", "LAST_180D (Recommended)")
    default_weekly = _first_existing("LAST_180D_DEEP_SCAN (Best)", "LAST_180D (Recommended)", "FULL_HISTORY")

    parser = argparse.ArgumentParser(description="Run scheduled XGBoost training cadence.")
    parser.add_argument("--mode", choices=["auto", "daily", "weekly"], default="auto")
    parser.add_argument("--weekly-day", type=str, default="SUN", help="Weekly deep-scan day (MON..SUN).")
    parser.add_argument("--daily-profile", type=str, default=default_daily)
    parser.add_argument("--weekly-profile", type=str, default=default_weekly)
    parser.add_argument("--data-source", choices=["AUTO", "INTRADAY", "EOD"], default="AUTO")
    parser.add_argument(
        "--allow-market-hours",
        action="store_true",
        help="Allow training during market hours. When used with --weekly-profile, forces weekly mode.",
    )
    parser.add_argument("--delete-old-models", action="store_true", help="Remove old model files before training.")
    parser.add_argument("--dry-run", action="store_true", help="Print selected plan only, do not train.")
    args = parser.parse_args()

    # When --allow-market-hours is used with an explicit --weekly-profile (not default),
    # force weekly mode so the user gets their intended profile.
    if bool(args.allow_market_hours) and str(args.weekly_profile) != default_weekly:
        args.mode = "weekly"
    mode_selected = _decide_run_mode(args.mode, args.weekly_day)
    profile = str(args.daily_profile if mode_selected == "daily" else args.weekly_profile)
    profile = resolve_retrain_profile(profile)
    if profile not in RETRAIN_PROFILES:
        raise RuntimeError(f"Unknown retrain profile: {profile}")

    continue_from_existing = bool(mode_selected == "daily")
    delete_old_models = bool(args.delete_old_models)
    min_date = _profile_min_date(profile)
    plan: Dict[str, Any] = {
        "requested_mode": str(args.mode),
        "resolved_mode": mode_selected,
        "profile": profile,
        "data_source": str(args.data_source).upper(),
        "weekly_day": _normalize_day(args.weekly_day),
        "train_min_date": min_date,
        "delete_old_models": bool(delete_old_models),
        "continue_from_existing": bool(continue_from_existing),
        "at": datetime.now().isoformat(),
        "market_hours_guard_enabled": True,
        "market_hours_now": bool(_is_market_hours_now()),
    }

    if bool(args.dry_run):
        print(json.dumps({"ok": True, "dry_run": True, "plan": plan}, indent=2))
        return

    if bool(plan["market_hours_now"]) and not bool(args.allow_market_hours):
        print(
            json.dumps(
                {
                    "ok": False,
                    "skipped": True,
                    "reason": "market_hours_guard",
                    "message": "Training blocked during market hours (09:15-15:35, non-holiday weekday).",
                    "plan": plan,
                },
                indent=2,
            )
        )
        return

    removed = 0
    if delete_old_models:
        removed = _remove_model_files()

    trainer = XGBTrainer()
    metrics = trainer.train(
        min_date=min_date,
        max_date=None,
        retrain_profile=profile,
        data_source=str(args.data_source).upper(),
        continue_from_existing=bool(continue_from_existing),
    )

    out = {
        "ok": True,
        "plan": plan,
        "removed_model_files": int(removed),
        "metrics": metrics,
    }
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        sys.exit(1)
