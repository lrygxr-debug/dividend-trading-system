"""
V2.0.2 参数边界校验、税费口径与全管线离线/联网回放回归测试。
离线运行：python -X utf8 -m pytest -q
缓存回放：$env:DIVIDEND_TEST_CACHE="data_cache"; python -X utf8 -m pytest -q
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
from config.stock_pool import STOCK_POOL, STRATEGY_CONFIG, validate_strategy_config
from engine.tax_and_position import compute_fifo_tax_impact, dividend_tax_rate_by_days, simulate_dividend_freedom
from pipeline import run_full_pipeline


def test_config_validation_boundaries() -> None:
    validate_strategy_config(STRATEGY_CONFIG)

    bad_sp = copy.deepcopy(STRATEGY_CONFIG)
    bad_sp["spread_good"] = 3.0
    with pytest.raises(ValueError):
        validate_strategy_config(bad_sp)

    bad_cut = copy.deepcopy(STRATEGY_CONFIG)
    bad_cut["dps_cut_review_pct"] = 30.0
    with pytest.raises(ValueError):
        validate_strategy_config(bad_cut)

    bad_vol = copy.deepcopy(STRATEGY_CONFIG)
    bad_vol["vol_floor_annual"] = 0.50
    with pytest.raises(ValueError):
        validate_strategy_config(bad_vol)

    bad_cap = copy.deepcopy(STRATEGY_CONFIG)
    bad_cap["max_single_stock_weight"] = 0.40
    with pytest.raises(ValueError):
        validate_strategy_config(bad_cap)

    bad_buf = copy.deepcopy(STRATEGY_CONFIG)
    bad_buf["trap_exit_confirm_days"] = 0
    with pytest.raises(ValueError):
        validate_strategy_config(bad_buf)


def test_fifo_tax_boundaries_and_no_ex_div() -> None:
    assert dividend_tax_rate_by_days(30, is_etf=False) == 0.20
    assert dividend_tax_rate_by_days(31, is_etf=False) == 0.10
    assert dividend_tax_rate_by_days(365, is_etf=False) == 0.10
    assert dividend_tax_rate_by_days(366, is_etf=False) == 0.00
    assert dividend_tax_rate_by_days(5, is_etf=True) == 0.00

    no_ex = compute_fifo_tax_impact(5.0, holding_days=10, annual_turnover=1.0, is_etf=False, crossed_ex_div=False)
    assert no_ex["tax_rate_pct"] == 0.0
    assert abs(no_ex["after_tax_yield_pct"] - 5.0) < 1e-6

    stock_impact = compute_fifo_tax_impact(5.0, holding_days=400, annual_turnover=1.0, is_etf=False, crossed_ex_div=True)
    etf_impact = compute_fifo_tax_impact(5.0, holding_days=400, annual_turnover=1.0, is_etf=True, crossed_ex_div=True)
    assert abs(stock_impact["annual_trading_friction_pct"] - 0.10) < 1e-6
    assert abs(etf_impact["annual_trading_friction_pct"] - 0.05) < 1e-6


def test_monte_carlo_freedom_sim_invariants() -> None:
    res = simulate_dividend_freedom(
        initial_capital=120_000, annual_contribution=50_000, target_annual_expense=60_000,
        dividend_yield_pct=4.0, dividend_growth_pct=2.0, annual_volatility_pct=16.0,
        inflation_pct=2.0, years=18, n_paths=500,
    )
    assert res["model"] == "stochastic_monte_carlo_v2"
    assert 0.0 <= res["prob_freedom_pct"] <= 100.0
    assert len(res["timeline"]) == 18
    for row in res["timeline"]:
        assert row["real_div_p10"] <= row["real_div_p50"] <= row["real_div_p90"]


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
            assert b"gstatic.com" not in dashboard
            assert b"tailwindcss" not in dashboard


def _check_pipeline_and_ui_config_sync() -> None:
    report = run_full_pipeline(force_refresh=False, run_backtest=True)
    packed = pack_report_for_ui(report)
    assert packed["version"] == STRATEGY_CONFIG["version"]
    assert len(packed["assets"]) == len(STOCK_POOL)
    assert "freedom_simulation" not in packed  # 清除前端不读取的冗余序列化

    # 1. 验证所有等比前复权 K 线严格为正
    for a in packed["assets"]:
        for bar in a["dc"]:
            assert bar[3] > 0 and bar[4] > 0, f"{a['asset']['code']} 出现非正 K 线价格: {bar}"

    # 2. 验证所有非 ELIGIBLE 权益标的（含 ETF）权重严格归零，且实买穿透行业不超 35% 红线、整手资金守恒
    flagged_codes = {
        a["asset"]["code"] for a in packed["assets"]
        if not a["fundamental"]["is_bond_cash"] and a["signal"]["status"] != "ELIGIBLE"
    }
    for pid, plan in packed["allocation_plans"].items():
        holding_codes = {h["code"] for h in plan["holdings"]}
        assert not (holding_codes & flagged_codes), f"方案 {pid} 错误纳入了非 ELIGIBLE 标的: {holding_codes & flagged_codes}"
        assert plan["risk"]["max_equity_sector_pct"] <= STRATEGY_CONFIG["max_lookthrough_sector_weight"] * 100.0 + 0.5
        assert abs(plan["actual_invested_rmb"] + plan["idle_cash_rmb"] - plan["base_capital_rmb"]) <= 5.0

    # 3. 验证 V2.0.2 严格因果回测：真现金安全垫守恒、免税批减仓零红利税、12万方案A防僵尸膨胀
    bt = report["backtest"]
    assert bt["available"] and bt["version"] == STRATEGY_CONFIG["version"]
    assert {
        "strategy", "v2_100", "retail_plan_a", "annual_rebal_85", "buy_hold_85",
        "buy_hold", "annual_rebal", "matched_cash",
    } <= bt["metrics"].keys()
    assert all(t["date"] > t["signal_date"] for t in bt["recent_trades"])
    assert 0.5 <= bt["sharpe_rf_annual_pct"] <= 6.0
    assert bt["trading_stats"]["avg_cash_pct"] >= 12.0
    assert bt["trading_stats"]["trim_div_tax_paid_rmb"] == 0.0
    assert bt["retail_plan_a_stats"]["avg_cash_pct"] >= 12.0
    assert bt["retail_plan_a_stats"]["max_stocks_held"] <= 6
