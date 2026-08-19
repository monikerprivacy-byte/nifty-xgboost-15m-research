from __future__ import annotations

from typing import Any

from tune_operator_clean_hybrid_policy_optuna import policy_config_from_params, suggest_policy_config


class _FakeTrial:
    def __init__(self, values: dict[str, Any]) -> None:
        self.values = dict(values)

    def suggest_categorical(self, name: str, choices: list[Any]) -> Any:
        return self.values.get(name, choices[0])

    def suggest_float(self, name: str, low: float, high: float, step: float | None = None) -> float:
        return float(self.values.get(name, low))


def test_suggest_policy_config_zeroes_margin_and_alignment_for_veto() -> None:
    policy = suggest_policy_config(
        _FakeTrial(
            {
                "kind": "veto",
                "conflict_mode": "margin_override",
                "min_alignment": 0.75,
                "min_score_margin": 8.0,
                "conflict_margin_override": 9.0,
            }
        )
    )

    assert policy.kind == "veto"
    assert policy.min_alignment == 0.0
    assert policy.min_score_margin == 0.0
    assert policy.conflict_margin_override == 9.0


def test_policy_config_from_params_preserves_margin_override_and_bool() -> None:
    policy = policy_config_from_params(
        {
            "kind": "margin_or_confirm",
            "min_side_net_power": 0.05,
            "min_side_net_over_trap": -0.10,
            "max_trap": 0.65,
            "min_alignment": 0.55,
            "min_score_margin": 6.0,
            "conflict_mode": "margin_override",
            "conflict_margin_override": 7.0,
            "min_confirmed_share": 0.50,
            "veto_high_power_high_trap": False,
        }
    )

    assert policy.kind == "margin_or_confirm"
    assert policy.conflict_mode == "margin_override"
    assert policy.conflict_margin_override == 7.0
    assert policy.veto_high_power_high_trap is False
