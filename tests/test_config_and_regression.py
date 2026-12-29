"""
参数边界校验与魔法数字重构回归测试。
离线运行 python -m pytest，联网运行 python -m pytest -m network。
"""

from __future__ import annotations

import copy
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_dashboard import pack_report_for_ui
from config.stock_pool import STRATEGY_CONFIG, validate_strategy_config
from engine.tax_and_position import compute_fifo_tax_impact, dividend_tax_rate_by_days
from pipeline import run_full_pipeline


def test_config_validation_boundaries() -> None:
    # 默认配置必须通过
    validate_strategy_config(STRATEGY_CONFIG)

    # 权重之和不为 1.0 必须报错
    bad_w = copy.deepcopy(STRATEGY_CONFIG)
    bad_w["weights"]["dividend_bond_spread"] = 0.60
    try:
        validate_strategy_config(bad_w)
        raise AssertionError("Expected ValueError for weights != 1.0")
    except ValueError:
        pass

    # RSI 阈值倒挂必须报错
    bad_rsi = copy.deepcopy(STRATEGY_CONFIG)
    bad_rsi["rsi_oversold"] = 5.0
    try:
        validate_strategy_config(bad_rsi)
        raise AssertionError("Expected ValueError for inverted RSI thresholds")
    except ValueError:
        pass

    # 利差阈值倒挂必须报错
    bad_sp = copy.deepcopy(STRATEGY_CONFIG)
    bad_sp["spread_good"] = 3.2
    try:
        validate_strategy_config(bad_sp)
        raise AssertionError("Expected ValueError for inverted spread thresholds")
    except ValueError:
        pass

    # 特别分红封顶倍数 > 触发倍数必须报错
    bad_cap = copy.deepcopy(STRATEGY_CONFIG)
    bad_cap["special_dividend_cap_mult"] = 2.0
    try:
        validate_strategy_config(bad_cap)
        raise AssertionError("Expected ValueError for cap_mult > spike_mult")
    except ValueError:
        pass


def test_fifo_tax_boundaries() -> None:
    assert dividend_tax_rate_by_days(30, is_etf=False) == 0.20
    assert dividend_tax_rate_by_days(31, is_etf=False) == 0.10
    assert dividend_tax_rate_by_days(365, is_etf=False) == 0.10
    assert dividend_tax_rate_by_days(366, is_etf=False) == 0.00
    assert dividend_tax_rate_by_days(5, is_etf=True) == 0.00

    # 验证前后端双边交易摩擦口径完全一致（万2.5×2 = 0.05%；个股含万5印花税 = 0.10%）
    stock_impact = compute_fifo_tax_impact(5.0, holding_days=400, annual_turnover=1.0, is_etf=False)
    etf_impact = compute_fifo_tax_impact(5.0, holding_days=400, annual_turnover=1.0, is_etf=True)
    assert abs(stock_impact["annual_trading_friction_pct"] - 0.10) < 1e-6
    assert abs(etf_impact["annual_trading_friction_pct"] - 0.05) < 1e-6


@pytest.mark.network
def test_pipeline_and_ui_config_sync() -> None:
    _run_isolated_pipeline()


def test_cached_pipeline(monkeypatch) -> None:
    source = os.environ.get("DIVIDEND_TEST_CACHE")
    if not source:
        pytest.skip("设置 DIVIDEND_TEST_CACHE 指向完整行情缓存后可离线回放")

    def reject_request(*args, **kwargs):
        pytest.fail("回放期间发生 HTTP 请求，请检查行情缓存是否完整")

    monkeypatch.setattr("requests.Session.request", reject_request)
    _run_isolated_pipeline(Path(source))


def _run_isolated_pipeline(source: Path | None = None) -> None:
    # 生产管线会覆盖日报、快照与 Pages。测试使用独立缓存及输出目录。
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        output = root / "output"
        cache = root / "data_cache"
        if source is not None:
            assert (source / "realtime_quotes.json").is_file(), "请选择完整的 data_cache 目录"
            shutil.copytree(source, cache, ignore=shutil.ignore_patterns("snapshots"))
        with (
            patch("pipeline.OUTPUT_DIR", output),
            patch("build_dashboard.OUTPUT_DIR", output),
            patch("build_dashboard.ROOT", root),
            patch("data.fetcher.CACHE_DIR", cache),
            patch("engine.commentary.SNAPSHOT_DIR", cache / "snapshots"),
        ):
            _check_pipeline_and_ui_config_sync()
            dashboard = (output / "dashboard.html").read_bytes()
            assert dashboard and dashboard == (root / "docs/index.html").read_bytes()
            assert b"__EMBEDDED_DATA_PLACEHOLDER__" not in dashboard


def _check_pipeline_and_ui_config_sync() -> None:
    report = run_full_pipeline(force_refresh=False, run_backtest=True)
    packed = pack_report_for_ui(report)
    cfg = packed["config"]
    assert cfg["etf_round_trip_cost_pct"] == 0.05
    assert cfg["stock_round_trip_cost_pct"] == 0.10
    assert cfg["dividend_tax_short_days"] == 30
    assert cfg["dividend_tax_mid_days"] == 365
    assert cfg["special_dividend_cap_mult"] == STRATEGY_CONFIG["special_dividend_cap_mult"]
    assert len(packed["assets"]) == 23
    equity = {a["asset"]["code"]: a["fundamental"] for a in packed["assets"]
              if not a["fundamental"]["is_bond_cash"]}
    assert len(equity) == 19
    assert packed["summary"]["avg_pool_spread"] == pytest.approx(
        sum(f["effective_spread"] for f in equity.values()) / len(equity), abs=.00501)
    for row in packed["daily_viewpoint"]["realtime_comparison"]:
        f = equity[row["code"]]
        assert row["live_div_yield"] == f["effective_div_yield"]
        assert row["raw_spread"] == f["current_spread"]
        if f["effective_dps"] > 0:
            price = f["effective_dps"] * 100 / (packed["treasury"]["latest_10y"] + cfg["spread_excellent"])
            assert row["target_price_spread_30"] == pytest.approx(price, abs=.00501)
        if row["review_flags"]:
            assert row["action_code"] not in ("STRONG_BUY", "LEFT_ACCUMULATE")
    for plan in packed["allocation_plans"].values():
        for h in plan["holdings"]:
            if h["code"] in equity:
                assert h["div_yield"] == equity[h["code"]]["effective_div_yield"]
        assert plan["expected_portfolio_yield_pct"] == pytest.approx(
            sum(h["weight_pct"] * h["div_yield"] / 100 for h in plan["holdings"]), abs=.02)

    # [用户确认 2026-12-29] 回测防飞刀 ADX 与实盘同源；夏普 rf 取真实10Y国债均值（合理区间 0.5%–6%）
    assert "knife_adx_threshold" not in STRATEGY_CONFIG["backtest"]
    bt = report.get("backtest") or {}
    assert bt.get("available"), bt.get("reason", "回测不可用")
    assert {"core_only", "static_cash", "matched_cash"} <= bt["metrics"].keys()
    assert all(t["date"] > t["signal_date"] for t in bt["recent_trades"])
    assert bt["metrics"]["strategy"]["final_equity"] == pytest.approx(
        bt["equity_curve"][-1]["strategy"] * bt["initial_capital"], abs=6)
    rf_pct = bt.get("sharpe_rf_annual_pct")
    assert rf_pct is not None and 0.5 <= rf_pct <= 6.0, rf_pct


if __name__ == "__main__":
    test_config_validation_boundaries()
    test_fifo_tax_boundaries()
    test_pipeline_and_ui_config_sync()
    print("ALL CONFIG, BOUNDARY & SYNC TESTS PASSED.")
