from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable


ROOT = Path(__file__).resolve().parent
BRAIN_DIR = ROOT / "brain_details"
LOGS_DIR = ROOT / "logs"
DATA_DIR = ROOT / "data"
DOWNLOADS_DIR = ROOT / "downloads"
ARTIFACTS_DIR = ROOT / "artifacts"
LIVE_MARKET_DUMP_RE = re.compile(r"live_market_dump_(\d{8})_\d{6}\.jsonl$")


@dataclass(frozen=True)
class CleanupCategory:
    key: str
    description: str
    risk: str
    collector: Callable[[argparse.Namespace], list[Path]]
    default_enabled: bool = False


def _human_bytes(size: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)}{unit}"
            return f"{value:.1f}{unit}"
        value /= 1024.0
    return f"{size}B"


def _is_within_root(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return False
    return True


def _existing_paths(paths: Iterable[Path]) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if not path.exists():
            continue
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        out.append(path)
    return out


def _file_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total


def _load_brain_referenced_basenames() -> set[str]:
    referenced: set[str] = set()
    pattern = re.compile(r"(live_market_dump_\d{8}_\d{6}\.jsonl)")
    if not BRAIN_DIR.exists():
        return referenced
    for path in BRAIN_DIR.rglob("*.md"):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        referenced.update(pattern.findall(text))
    return referenced


def _dump_session_date(path: Path) -> str:
    match = LIVE_MARKET_DUMP_RE.fullmatch(str(path.name or "").strip())
    if not match:
        return ""
    stamp = str(match.group(1) or "")
    return f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"


def _archive_manifest_path_for_session(session_date: str) -> Path:
    return DATA_DIR / "live_market_archive" / f"date={session_date}" / "session=market" / "manifest.json"


def _has_complete_archive_for_session(session_date: str) -> bool:
    if not str(session_date or "").strip():
        return False
    manifest_path = _archive_manifest_path_for_session(session_date)
    if not manifest_path.exists():
        return False
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    return str(payload.get("archive_status") or "").strip().upper() == "COMPLETE"


def collect_shadow_tmp(args: argparse.Namespace) -> list[Path]:
    shadow_dir = DATA_DIR / "shadow_db_runtime"
    return _existing_paths(sorted(shadow_dir.glob("nifty_options_master.shadow.duckdb.tmp.*")))


def collect_unref_live_dumps(args: argparse.Namespace) -> list[Path]:
    keep_last = max(0, int(args.dump_keep_last))
    require_complete_archive = bool(getattr(args, "dump_require_complete_archive", True))
    dump_paths = sorted(LOGS_DIR.glob("live_market_dump_*.jsonl"))
    if not dump_paths:
        return []
    referenced = _load_brain_referenced_basenames()
    keep_names = {path.name for path in dump_paths[-keep_last:]} if keep_last else set()
    out: list[Path] = []
    for path in dump_paths:
        if path.name in referenced:
            continue
        if path.name in keep_names:
            continue
        if require_complete_archive:
            session_date = _dump_session_date(path)
            if not _has_complete_archive_for_session(session_date):
                continue
        out.append(path)
    return _existing_paths(out)


def collect_data_db_backups(args: argparse.Namespace) -> list[Path]:
    patterns = [
        "nifty_options_master.duckdb.bak_*",
        "nifty_options_master.duckdb.bak_before_*",
        "nifty_options_master.duckdb.wal.bak_*",
    ]
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(DATA_DIR.glob(pattern))
    return _existing_paths(sorted(paths))


def collect_recovery_artifacts(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    for rel in ("recovery_archives", "recovery_test"):
        path = DATA_DIR / rel
        if path.exists():
            paths.append(path)
    return _existing_paths(paths)


def collect_root_archives(args: argparse.Namespace) -> list[Path]:
    root_archives = ARTIFACTS_DIR / "root_archives"
    if not root_archives.exists():
        return []
    return _existing_paths(sorted(root_archives.glob("*")))


def collect_bhavcopy(args: argparse.Namespace) -> list[Path]:
    keep_last = max(0, int(args.bhavcopy_keep_last))
    bhavcopy_dir = DOWNLOADS_DIR / "bhavcopy"
    files = sorted(p for p in bhavcopy_dir.glob("*") if p.is_file())
    if not files:
        return []
    if keep_last:
        files = files[:-keep_last]
    return _existing_paths(files)


def collect_data2(args: argparse.Namespace) -> list[Path]:
    path = ROOT / "data 2"
    return _existing_paths([path]) if path.exists() else []


CATEGORIES: dict[str, CleanupCategory] = {
    "shadow_tmp": CleanupCategory(
        key="shadow_tmp",
        description="Remove stale shadow snapshot temp DB files.",
        risk="low",
        collector=collect_shadow_tmp,
        default_enabled=True,
    ),
    "dump_logs": CleanupCategory(
        key="dump_logs",
        description="Remove unreferenced live market dump JSONL files while keeping brain-referenced and latest dumps.",
        risk="medium",
        collector=collect_unref_live_dumps,
    ),
    "db_backups": CleanupCategory(
        key="db_backups",
        description="Remove old primary DuckDB backup files under data/.",
        risk="medium",
        collector=collect_data_db_backups,
    ),
    "recovery": CleanupCategory(
        key="recovery",
        description="Remove recovery archive/test folders under data/.",
        risk="medium",
        collector=collect_recovery_artifacts,
    ),
    "root_archives": CleanupCategory(
        key="root_archives",
        description="Remove archived zip bundles under artifacts/root_archives/.",
        risk="medium",
        collector=collect_root_archives,
    ),
    "bhavcopy": CleanupCategory(
        key="bhavcopy",
        description="Remove older bhavcopy CSV downloads while keeping the latest files.",
        risk="medium",
        collector=collect_bhavcopy,
    ),
    "data2": CleanupCategory(
        key="data2",
        description="Remove the unreferenced duplicate 'data 2' folder.",
        risk="high",
        collector=collect_data2,
    ),
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Conservative workspace cleanup. Default mode is dry-run and only low-risk categories are enabled."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete files. Without this flag the script only reports candidates.",
    )
    parser.add_argument(
        "--categories",
        default="",
        help=(
            "Comma-separated category keys to inspect. Default is low-risk defaults only. "
            f"Available: {', '.join(sorted(CATEGORIES))}"
        ),
    )
    parser.add_argument(
        "--dump-keep-last",
        type=int,
        default=12,
        help="When pruning dump_logs, keep at least this many newest live market dump JSONL files.",
    )
    parser.add_argument(
        "--no-dump-require-complete-archive",
        action="store_true",
        help="Allow dump-log candidates even when a COMPLETE sealed archive manifest for that session is missing.",
    )
    parser.add_argument(
        "--allow-dump-log-delete",
        action="store_true",
        help="Required with --apply when deleting dump_logs candidates.",
    )
    parser.add_argument(
        "--bhavcopy-keep-last",
        type=int,
        default=120,
        help="When pruning bhavcopy, keep at least this many newest files.",
    )
    return parser.parse_args()


def _enforce_apply_guards(args: argparse.Namespace, categories: list[CleanupCategory]) -> None:
    if not bool(args.apply):
        return
    category_keys = {category.key for category in categories}
    if "dump_logs" in category_keys and not bool(getattr(args, "allow_dump_log_delete", False)):
        raise SystemExit(
            "Refusing dump_logs deletion without --allow-dump-log-delete. "
            "Retention cleanup should only run after archive proof and explicit operator intent."
        )


def _selected_categories(args: argparse.Namespace) -> list[CleanupCategory]:
    if args.categories.strip():
        keys = [part.strip() for part in args.categories.split(",") if part.strip()]
    else:
        keys = [cat.key for cat in CATEGORIES.values() if cat.default_enabled]
    unknown = [key for key in keys if key not in CATEGORIES]
    if unknown:
        raise SystemExit(f"Unknown categories: {', '.join(sorted(unknown))}")
    return [CATEGORIES[key] for key in keys]


def _delete_path(path: Path) -> None:
    if not _is_within_root(path):
        raise RuntimeError(f"Refusing to delete path outside workspace root: {path}")
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def main() -> int:
    args = _parse_args()
    args.dump_require_complete_archive = not bool(args.no_dump_require_complete_archive)
    categories = _selected_categories(args)
    _enforce_apply_guards(args, categories)
    grand_total = 0
    print(f"workspace={ROOT}")
    print(f"mode={'APPLY' if args.apply else 'DRY-RUN'}")
    print()
    for category in categories:
        paths = category.collector(args)
        total = sum(_file_size(path) for path in paths)
        grand_total += total
        print(f"[{category.key}] risk={category.risk} reclaim={_human_bytes(total)} count={len(paths)}")
        print(f"  {category.description}")
        for path in paths[:20]:
            print(f"  - {path.relative_to(ROOT)} ({_human_bytes(_file_size(path))})")
        if len(paths) > 20:
            print(f"  - ... {len(paths) - 20} more")
        print()
        if args.apply:
            for path in paths:
                _delete_path(path)
    print(f"total_reclaim={_human_bytes(grand_total)}")
    if not args.apply:
        print("No files deleted. Re-run with --apply to execute.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
