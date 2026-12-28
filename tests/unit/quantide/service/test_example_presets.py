"""Built-in example presets: generic ML selection and momentum/reversal.

Both reuse the same machine-learning engine; the user-facing wording must avoid
implementation terms and nothing is persisted until a preset is saved.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quantide.service import factor_presets
from quantide.service.factor_presets import (
    DEFAULT_STRATEGY_ID,
    example_presets,
    load_preset,
    save_example_preset,
)


@pytest.fixture
def preset_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(factor_presets, "ensure_app_config_dir", lambda: tmp_path)
    return tmp_path


def test_examples_share_the_same_daily_engine() -> None:
    examples = {item.name: item for item in example_presets()}

    assert set(examples) == {"机器学习选股", "动量与趋势反转"}
    for example in examples.values():
        config = example.to_config()
        assert config["strategy_id"] == DEFAULT_STRATEGY_ID
        assert config["bar_interval"] == "1d"


def test_example_wording_hides_implementation_terms() -> None:
    for example in example_presets():
        text = f"{example.name}{example.description}"
        assert "截面" not in text
        assert "LightGBM" not in text


def test_examples_are_not_written_until_saved(preset_home: Path) -> None:
    assert example_presets()
    assert not list((preset_home / "presets").glob("*.json"))


def test_saving_an_example_produces_a_valid_reloadable_preset(preset_home: Path) -> None:
    saved = save_example_preset("momentum_trend_reversal")

    assert saved.name == "动量与趋势反转"
    assert saved.strategy_id == DEFAULT_STRATEGY_ID
    assert saved.bar_interval == "1d"
    assert saved.features
    reloaded = load_preset("momentum_trend_reversal")
    assert reloaded.preset_hash == saved.preset_hash


def test_saving_the_generic_example_keeps_its_display_name(preset_home: Path) -> None:
    saved = save_example_preset("ml_stock_selection_daily")

    assert saved.name == "机器学习选股"
    assert load_preset("ml_stock_selection_daily").preset_hash == saved.preset_hash


def test_generic_example_uses_all_daily_builtins_in_catalog_order(preset_home):
    from quantide.factors.alpha import FEATURE_GROUPS

    daily = tuple(name for group in FEATURE_GROUPS.values() for name in group)
    assert len(daily) == len(set(daily)) > 6
    selected = factor_presets.resolve_preset_selection("example:ml_stock_selection_daily")
    assert selected.features == daily
    assert selected.to_config()["features"] == list(daily)
    saved = factor_presets.copy_example_preset("ml_stock_selection_daily")
    assert load_preset(saved.preset_id).features == daily
    assert factor_presets.load_example_preset("momentum_trend_reversal").features == (
        "sharpe_mom_20d",
        "ma20_slope",
        "bias_5",
        "rev_5d_shrink_vol",
    )


def test_daily_example_reaches_lightgbm_and_selects_stocks(monkeypatch):
    from quantide.factors.alpha import FEATURE_COLS
    from quantide.service.strategy_engine import build_bundle
    from quantide.service.strategy_parity import parity_report, shadow_report
    from quantide.strategies.example import _ml_support
    from quantide.strategies.example.lightgbm_1d import LightGBM1DStrategy

    original = _ml_support._fit_lightgbm
    fitted = []

    def observe_fit(x_train, y_train, *, seed=42):
        model = original(x_train, y_train, seed=seed)
        fitted.append((len(y_train), model.n_features_in_))
        return model

    monkeypatch.setattr(_ml_support, "_fit_lightgbm", observe_fit)
    selected = factor_presets.resolve_preset_selection("example:ml_stock_selection_daily")
    request = build_bundle(LightGBM1DStrategy, config=selected.to_config()).request
    parity = parity_report(LightGBM1DStrategy, request)
    shadow = shadow_report(LightGBM1DStrategy, request)
    assert fitted and all(n >= 30 and width == len(FEATURE_COLS) for n, width in fitted), fitted
    assert parity.backtest and parity.identical, parity.as_dict()
    assert shadow.ran and shadow.decisions and shadow.fills, shadow.as_dict()
    assert len(shadow.fills) == len(parity.paper)
