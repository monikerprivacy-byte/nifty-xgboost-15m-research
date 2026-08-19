#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
BRAIN_DIR = PROJECT_ROOT / "brain_details"
OUTPUT_DIR = PROJECT_ROOT / "research_output"
SHKTI_BUNDLE = Path.home() / ".hermes" / "skill-bundles" / "shakti.yaml"
SKILLS_ROOT = Path.home() / ".hermes" / "skills"


def _bundle_skills() -> List[str]:
    skills: List[str] = []
    try:
        in_skills = False
        for raw in SHKTI_BUNDLE.read_text().splitlines():
            line = raw.rstrip()
            if line.startswith("skills:"):
                in_skills = True
                continue
            if in_skills and line.startswith("instruction:"):
                break
            if in_skills and line.strip().startswith("- "):
                skills.append(line.strip()[2:].strip())
    except Exception:
        return []
    return skills


def _available_skill_dirs() -> List[str]:
    skills: List[str] = []
    try:
        for path in sorted(SKILLS_ROOT.iterdir()):
            if not path.is_dir():
                continue
            if not path.name.startswith("shakti"):
                continue
            if (path / "SKILL.md").exists():
                skills.append(path.name)
    except Exception:
        return []
    return skills


def _path_if_exists(name: str) -> str:
    path = BRAIN_DIR / name
    return str(path) if path.exists() else ""


def _skill_status(skill: str, bundle_enabled: set[str], available: set[str]) -> str:
    if skill in bundle_enabled:
        return "enabled"
    if skill in available:
        return "available_not_enabled"
    return "recommended"


def build_brain_skill_map() -> Dict[str, Any]:
    all_files = sorted(p for p in BRAIN_DIR.rglob("*") if p.is_file())
    markdown_files = [p for p in all_files if p.suffix.lower() == ".md"]
    canonical = {
        "current_truth": [
            _path_if_exists("07_ACTIVE_CONTEXT.md"),
            _path_if_exists("05_PROJECT_DNA_QUICKMAP.md"),
            _path_if_exists("06_OPTION_BUYER_AI_GUARDRAILS.md"),
            _path_if_exists("03_AI_INSTRUCTION_INDEX.md"),
            _path_if_exists("00_BRAIN_START.md"),
            _path_if_exists("01_BRAIN_STATE.md"),
        ],
        "stable_doctrine": [
            _path_if_exists("MECHANICS_MASTER_PLAN_DNA.md"),
            _path_if_exists("MECHANICS_NEW_DNA.md"),
            _path_if_exists("UNDERLYING_LABEL_DESIGN.md"),
            _path_if_exists("FEATURE_CONTRACT_UNDERLYING.md"),
            _path_if_exists("CONTRACT_SCANNER_DESIGN.md"),
            _path_if_exists("RESEARCH_OBJECTIVE_LOCK.json"),
        ],
        "findings": [
            _path_if_exists("IMPORTANT_FINDINGS.md"),
            _path_if_exists("IMPORTANT_FINDINGS_INDEX.json"),
            _path_if_exists("FILTER_FINDINGS.md"),
            _path_if_exists("FILTER_FINDINGS_latest.md"),
            _path_if_exists("FILTER_FINDINGS_latest.json"),
        ],
        "archives": [
            str(BRAIN_DIR / "archive_2026-03-03"),
            str(BRAIN_DIR / "archive_2026-04-18"),
            str(BRAIN_DIR / "best_models"),
            _path_if_exists("archive_2026-03-03.zip"),
        ],
    }
    for key, values in canonical.items():
        canonical[key] = [v for v in values if v]

    bundle_enabled = set(_bundle_skills())
    available = set(_available_skill_dirs())
    suggested = [
        {
            "skill": "shakti_brain_retrieve",
            "status": _skill_status("shakti_brain_retrieve", bundle_enabled, available),
            "role": "topic_router",
            "update_safe": True,
            "source_paths": canonical["current_truth"] + canonical["findings"][:2],
        },
        {
            "skill": "shakti-market-mechanics",
            "status": _skill_status("shakti-market-mechanics", bundle_enabled, available),
            "role": "market_mechanics_doctrine",
            "update_safe": True,
            "source_paths": canonical["stable_doctrine"][:2] + canonical["current_truth"][:2],
        },
        {
            "skill": "shakti_xgb_analysis",
            "status": _skill_status("shakti_xgb_analysis", bundle_enabled, available),
            "role": "model_truth",
            "update_safe": True,
            "source_paths": canonical["stable_doctrine"][2:5] + [str(BRAIN_DIR / "best_models")],
        },
        {
            "skill": "shakti-offmarket-backtest-loop",
            "status": _skill_status("shakti-offmarket-backtest-loop", bundle_enabled, available),
            "role": "pattern_validation",
            "update_safe": True,
            "source_paths": [canonical["stable_doctrine"][-1]] + canonical["findings"][2:],
        },
        {
            "skill": "shakti-brain-archives",
            "status": _skill_status("shakti-brain-archives", bundle_enabled, available),
            "role": "historical_decision_retrieval",
            "update_safe": True,
            "source_paths": canonical["archives"],
        },
        {
            "skill": "shakti-label-contract-doctrine",
            "status": _skill_status("shakti-label-contract-doctrine", bundle_enabled, available),
            "role": "underlying_label_and_contract_rules",
            "update_safe": True,
            "source_paths": canonical["stable_doctrine"][2:5],
        },
    ]

    guidance = {
        "safe_for_direct_skill_updates": canonical["current_truth"] + canonical["stable_doctrine"] + canonical["findings"][:2],
        "use_as_reference_only": canonical["findings"][2:] + canonical["archives"],
        "avoid_as_primary_truth": [
            "date-stamped experimental notes unless their conclusion is repeated in 07_ACTIVE_CONTEXT or a canonical doctrine file",
            "zip archives when an extracted folder copy exists",
        ],
        "rule": "Use canonical docs to update skill bodies. Use dated research and archives as evidence or examples, not as direct current truth.",
    }
    bundle_activation_gaps = sorted(available - bundle_enabled)

    payload = {
        "generated_at": datetime.now().isoformat(),
        "brain_file_count": len(all_files),
        "markdown_file_count": len(markdown_files),
        "canonical_sources": canonical,
        "bundle_enabled_skills": sorted(bundle_enabled),
        "available_local_skills": sorted(available),
        "bundle_activation_gaps": bundle_activation_gaps,
        "suggested_skills": suggested,
        "guidance": guidance,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "brain_skill_map_latest.json").write_text(json.dumps(payload, indent=2) + "\n")
    _write_markdown(payload)
    return payload


def _write_markdown(payload: Dict[str, Any]) -> None:
    lines = [
        "# Brain Skill Map",
        "",
        f"Generated: `{payload.get('generated_at')}`",
        f"Files: `{payload.get('brain_file_count')}` total, `{payload.get('markdown_file_count')}` markdown",
        "",
        "## Update Rule",
        f"- {payload.get('guidance', {}).get('rule', '')}",
        "",
        "## Bundle Activation Gaps",
    ]
    gaps = payload.get("bundle_activation_gaps", []) or []
    if gaps:
        for skill in gaps:
            lines.append(f"- `{skill}`")
    else:
        lines.append("- none")
    lines.extend([
        "",
        "## Safe For Skill Updates",
    ])
    for path in payload.get("guidance", {}).get("safe_for_direct_skill_updates", []) or []:
        lines.append(f"- `{path}`")
    lines.extend(["", "## Reference Only"])
    for path in payload.get("guidance", {}).get("use_as_reference_only", []) or []:
        lines.append(f"- `{path}`")
    lines.extend(["", "## Suggested Skills"])
    for item in payload.get("suggested_skills", []) or []:
        lines.append(
            f"- `{item.get('skill')}`: `{item.get('status')}` / `{item.get('role')}`"
        )
    (OUTPUT_DIR / "brain_skill_map_latest.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    print(json.dumps(build_brain_skill_map(), indent=2))
