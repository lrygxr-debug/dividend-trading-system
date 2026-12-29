"""
参数边界校验与魔法数字重构回归测试。
运行：python3 tests/test_config_and_regression.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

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


def test_pipeline_and_ui_config_sync() -> None:
    report = run_full_pipeline(force_refresh=False, run_backtest=True)
    packed = pack_report_for_ui(report)
    cfg = packed["config"]
    assert cfg["etf_round_trip_cost_pct"] == 0.05
    assert cfg["stock_round_trip_cost_pct"] == 0.10
    assert cfg["dividend_tax_short_days"] == 30
    assert cfg["dividend_tax_mid_days"] == 365
    assert cfg["special_dividend_cap_mult"] == STRATEGY_CONFIG["special_dividend_cap_mult"]
    assert len(packed["assets"]) == 23

    # [用户确认 2026-12-29] 回测防飞刀 ADX 与实盘同源；夏普 rf 取真实10Y国债均值（合理区间 0.5%–6%）
    assert "knife_adx_threshold" not in STRATEGY_CONFIG["backtest"]
    bt = report.get("backtest") or {}
    if bt.get("available"):
        rf_pct = bt.get("sharpe_rf_annual_pct")
        assert rf_pct is not None and 0.5 <= rf_pct <= 6.0, rf_pct


if __name__ == "__main__":
    test_config_validation_boundaries()
    test_fifo_tax_boundaries()
    test_pipeline_and_ui_config_sync()
    print("ALL CONFIG, BOUNDARY & SYNC TESTS PASSED.")
