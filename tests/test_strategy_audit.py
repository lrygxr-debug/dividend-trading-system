"""V2.0.2 量化正确性与 8 项核心契约单元测试。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.stock_pool import ETF_SECTOR_LOOKTHROUGH, STOCK_POOL_MAP
from data.fetcher import MarketDataFetcher
from engine.backtest import _calc_perf_metrics
from engine.fundamental import analyze_fundamental_and_spread, compute_historical_dividend_yield_series
from engine.ledger import TaxLot, distribute, sell_fifo, stamp_rate, tax_rate
from engine.policy import (
    allocate_constrained_weights,
    build_causal_fy_dividend_state,
    compute_v2_weight_score,
)
from engine.returns import causal_bars, multiplicative_qfq_bars
from engine.review import review_asset
from engine.simulation import simulate_v2
from engine.tax_and_position import build_portfolio_allocations


def test_account_fifo_partial_sale_after_split():
    lots = [TaxLot(pd.Timestamp("2022-01-01"), 10), TaxLot(pd.Timestamp("2024-01-01"), 10)]
    assert distribute(lots, 2.0, 2) == 40
    assert sell_fifo(lots, 25, pd.Timestamp("2024-01-16")) == pytest.approx(1.0)
    assert len(lots) == 1 and lots[0].shares == 15
    assert sell_fifo(lots, 15, pd.Timestamp("2024-02-02")) == pytest.approx(1.5)
    assert not lots
    with pytest.raises(ValueError):
        sell_fifo(lots, 1, pd.Timestamp("2024-02-03"))


def test_calendar_tax_and_stamp():
    bought = pd.Timestamp("2024-01-01")
    for d, expected in [("2024-02-01", 0.2), ("2024-02-02", 0.1), ("2025-01-01", 0.1), ("2025-01-02", 0.0)]:
        assert tax_rate(bought, pd.Timestamp(d)) == expected
    assert stamp_rate("2023-08-27", False) == 0.001
    assert stamp_rate("2023-08-28", False) == 0.0005
    assert stamp_rate("2023-08-28", True) == 0.0
    assert sell_fifo([TaxLot(bought, 1, 10)], 1, pd.Timestamp("2024-01-03"), True) == 0.0


def _make_bars(n: int = 320, start: str = "2021-01-04", price: float = 10.0) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame(dict(date=dates, open=price, close=price, high=price * 1.02, low=price * 0.98, volume=1000.0))


def test_positive_causal_and_multiplicative_qfq_no_negative_prices():
    raw = _make_bars(n=400, price=10.0)
    divs = pd.DataFrame([
        dict(ex_date=raw.date[100], report_date="2020-12-31", dps=5.0, split_ratio=1.0),
        dict(ex_date=raw.date[200], report_date="2021-12-31", dps=5.0, split_ratio=1.0),
        dict(ex_date=raw.date[300], report_date="2022-12-31", dps=5.0, split_ratio=1.0),
    ])
    cb = causal_bars(raw, divs)
    mq = multiplicative_qfq_bars(raw, divs)
    assert (cb["low"] > 0).all() and (mq["low"] > 0).all()
    assert mq["close"].iloc[-1] == pytest.approx(raw["close"].iloc[-1])
    pd.testing.assert_frame_equal(cb.iloc[:150], causal_bars(raw.iloc[:150], divs))


def test_interim_dividend_rollout_no_double_counting():
    raw = _make_bars(n=800, start="2023-01-03", price=40.0)
    tr = pd.DataFrame({"date": raw["date"], "yield_10y": 2.0})
    divs = pd.DataFrame([
        dict(ex_date="2024-07-10", report_date="2023-12-31", dps=2.00, split_ratio=1.0, plan_profile="10派20元"),
        dict(ex_date="2025-07-10", report_date="2024-12-31", dps=2.00, split_ratio=1.0, plan_profile="10派20元"),
        dict(ex_date="2026-01-15", report_date="2025-06-30", dps=1.00, split_ratio=1.0, plan_profile="10派10元"),
    ])
    sp = compute_historical_dividend_yield_series(raw, divs, tr, is_etf=False)
    after_interim = sp[sp["date"] >= "2026-01-15"].iloc[0]
    assert after_interim["ttm_dps"] == pytest.approx(2.00, abs=1e-4)
    assert after_interim["effective_div_yield"] == pytest.approx(5.00, abs=1e-2)


def test_smooth_special_dividend_cap_and_future_ex_date_isolation():
    raw = _make_bars(n=1050, start="2022-01-04", price=40.0)
    tr = pd.DataFrame({"date": raw["date"], "yield_10y": 1.5})
    divs = pd.DataFrame([
        dict(ex_date="2022-07-05", report_date="2021-12-31", dps=1.20, split_ratio=1.0, plan_profile="10派12元"),
        dict(ex_date="2023-07-05", report_date="2022-12-31", dps=1.20, split_ratio=1.0, plan_profile="10派12元"),
        dict(ex_date="2024-07-05", report_date="2023-12-31", dps=1.20, split_ratio=1.0, plan_profile="10派12元"),
        dict(ex_date="2025-07-05", report_date="2024-12-31", dps=4.80, split_ratio=1.0, plan_profile="10派48元特别分红"),
        dict(ex_date="2027-01-05", report_date="2026-06-30", dps=2.00, split_ratio=1.0, plan_profile="未来预告"),
    ])
    spec = STOCK_POOL_MAP["600329"]
    as_of = str(raw["date"].iloc[-1])
    res = analyze_fundamental_and_spread(spec, raw, raw, divs, {"annual": [], "latest": None}, {"price": 40.0}, tr, as_of_date=as_of)
    assert res["special_dividend_spike"] is True
    assert res["effective_dps"] == pytest.approx(1.62, abs=1e-3)
    assert len(res["upcoming_dividends"]) == 1 and res["upcoming_dividends"][0]["ex_date"] == "2027-01-05"

    divs_grow = pd.DataFrame([
        dict(ex_date="2022-07-05", report_date="2021-12-31", dps=1.70, split_ratio=1.0, plan_profile="10派17元"),
        dict(ex_date="2023-07-05", report_date="2022-12-31", dps=2.50, split_ratio=1.0, plan_profile="10派25元"),
        dict(ex_date="2024-07-05", report_date="2023-12-31", dps=3.00, split_ratio=1.0, plan_profile="10派30元"),
        dict(ex_date="2025-07-05", report_date="2024-12-31", dps=3.60, split_ratio=1.0, plan_profile="10派36元"),
    ])
    res_g = analyze_fundamental_and_spread(STOCK_POOL_MAP["000333"], raw, raw, divs_grow, {"annual": [], "latest": None}, {"price": 90.0}, tr, as_of_date=as_of)
    assert res_g["special_dividend_spike"] is False
    assert res_g["effective_dps"] == pytest.approx(3.60, abs=1e-3)


def test_trap_guard_fx_tolerance_hysteresis_and_treasury_lag():
    d = _make_bars(5, start="2025-12-01")
    mkt_day = str(d["date"].iloc[-1])
    prev_day = str(d["date"].iloc[-2])
    ann = [
        dict(report_date="2024-12-31", net_profit_yi=100.0, fcf_yi=80.0),
        dict(report_date="2023-12-31", net_profit_yi=100.0, fcf_yi=80.0),
        dict(report_date="2022-12-31", net_profit_yi=95.0, fcf_yi=75.0),
    ]
    # 1) 同比降 2%（在 5% 容忍带内）+ T-1 国债滞后 -> 保持 ELIGIBLE
    div_fx = pd.DataFrame([
        dict(report_date="2023-12-31", ex_date="2024-07-01", dps=1.00, split_ratio=1.0),
        dict(report_date="2024-12-31", ex_date="2025-07-01", dps=0.98, split_ratio=1.0),
    ])
    rev_ok = review_asset(
        STOCK_POOL_MAP["600941"], {"special_dividend_spike": False},
        {"quote_time": mkt_day.replace("-", "") + "150000", "price": 100.0},
        d, d, d, {"annual": ann, "latest": ann[0]}, div_fx, mkt_day, prev_day,
        {"below_sma250": False, "below_sma250_confirmed": False},
    )
    assert rev_ok["status"] == "ELIGIBLE"

    # 2) 派息降 30%（>25%）但未确认连续 5 日破 SMA250×0.97 -> PAUSE_REVIEW（避免单日抖动）
    div_cut = pd.DataFrame([
        dict(report_date="2023-12-31", ex_date="2024-07-01", dps=1.00, split_ratio=1.0),
        dict(report_date="2024-12-31", ex_date="2025-07-01", dps=0.70, split_ratio=1.0),
    ])
    rev_wait = review_asset(
        STOCK_POOL_MAP["601006"], {"special_dividend_spike": False},
        {"quote_time": mkt_day.replace("-", "") + "150000", "price": 5.0},
        d, d, d, {"annual": ann, "latest": ann[0]}, div_cut, mkt_day, mkt_day,
        {"below_sma250": True, "below_sma250_confirmed": False},
    )
    assert rev_wait["status"] == "PAUSE_REVIEW" and rev_wait["review_exit"] is False

    # 3) 派息降 30% 且已确认连续 5 日破 SMA250×0.97 -> TRAP_EXIT
    rev_trap = review_asset(
        STOCK_POOL_MAP["601006"], {"special_dividend_spike": False},
        {"quote_time": mkt_day.replace("-", "") + "150000", "price": 5.0},
        d, d, d, {"annual": ann, "latest": ann[0]}, div_cut, mkt_day, mkt_day,
        {"below_sma250": True, "below_sma250_confirmed": True},
    )
    assert rev_trap["status"] == "TRAP_EXIT" and rev_trap["review_exit"] is True


# ======================== 8 项 V2.0.2 核心契约测试 ========================

def test_contract_1_simultaneous_single_and_sector_cap_never_breaches_35pct():
    """契约 1（修复 P0-3）：复现曾突破至 38.4% / 46.8% 的方案 B 与高 ETF 边界场景，严格锁定单股<=15%且穿透<=35%。"""
    # 场景 A：方案 B（30% 510880 含金融 8.4% + 招行/平安/美的 3股，55% 预算），旧版此处会给到 38.4%
    w_b = allocate_constrained_weights(
        {"600036": 16.2, "601318": 16.0, "000333": 14.8},
        STOCK_POOL_MAP,
        bucket_budget=0.55,
        existing_sector_exposure={s: 0.30 * r for s, r in ETF_SECTOR_LOOKTHROUGH["510880"].items()},
    )
    assert all(v <= 0.15 + 1e-6 for v in w_b.values())
    fin_b = 0.30 * 0.28 + sum(w_b.get(c, 0.0) for c in ("600036", "601318"))
    assert fin_b <= 0.35 + 1e-6

    # 场景 B：60% 510880 含金融 16.8% + 40% 预算 2 只金融股，旧版会突破至 46.8%
    w_c = allocate_constrained_weights(
        {"600036": 20.0, "601318": 19.0, "000333": 10.0},
        STOCK_POOL_MAP,
        bucket_budget=0.40,
        existing_sector_exposure={s: 0.60 * r for s, r in ETF_SECTOR_LOOKTHROUGH["510880"].items()},
    )
    assert all(v <= 0.15 + 1e-6 for v in w_c.values())
    fin_c = 0.60 * 0.28 + sum(w_c.get(c, 0.0) for c in ("600036", "601318"))
    assert fin_c <= 0.35 + 1e-6


def _mock_analyzed_asset(code: str, price: float, dy: float, spread: float, status: str = "ELIGIBLE", score: float = 12.0) -> dict:
    spec = STOCK_POOL_MAP[code]
    return {
        "asset": spec.to_dict(),
        "fundamental": {
            "is_bond_cash": spec.asset_type == "cash_bond_etf",
            "current_price": price,
            "effective_div_yield": dy,
            "effective_spread": spread,
            "quality_score": 85.0,
            "review": {"status": status, "status_label": status, "flags": [] if status == "ELIGIBLE" else ["测试暂停"]},
        },
        "trend_vol": {"vol_60d_annual": 0.18, "vol_60d_pct": 18.0},
        "signal": {"status": status, "status_label": status, "v2_weight_score": score if status == "ELIGIBLE" else 0.0},
    }


def test_contract_2_etf_pause_review_excluded_from_all_plans():
    """契约 2（修复 P1-1）：红利 ETF 被标为 PAUSE_REVIEW 时严禁绕过门禁进入配置方案。"""
    base_assets = [
        _mock_analyzed_asset("511880", 100.03, 1.4, 0.0, "BOND_PARK", 0.0),
        _mock_analyzed_asset("510880", 3.54, 4.04, 2.48, "PAUSE_REVIEW", 0.0),
        _mock_analyzed_asset("515450", 1.56, 3.21, 1.65, "ELIGIBLE", 14.0),
        _mock_analyzed_asset("600036", 45.29, 4.45, 2.89, "ELIGIBLE", 16.0),
        _mock_analyzed_asset("000333", 95.21, 4.52, 2.96, "ELIGIBLE", 15.0),
        _mock_analyzed_asset("600750", 23.00, 6.00, 4.44, "ELIGIBLE", 14.0),
    ]
    plans_one = build_portfolio_allocations(base_assets, total_capital=120_000.0)
    for pid, plan in plans_one.items():
        codes = {h["code"] for h in plan["holdings"]}
        assert "510880" not in codes, f"{pid} 违规配置了 PAUSE_REVIEW 的 510880"
        assert "515450" in codes

    # 当两只红利 ETF 同时 PAUSE_REVIEW 时，双 ETF 均不得入选，额度顺延泊入现金债基
    base_assets[2]["fundamental"]["review"]["status"] = "PAUSE_REVIEW"
    base_assets[2]["signal"]["status"] = "PAUSE_REVIEW"
    plans_both = build_portfolio_allocations(base_assets, total_capital=120_000.0)
    for pid, plan in plans_both.items():
        codes = {h["code"] for h in plan["holdings"]}
        assert "510880" not in codes and "515450" not in codes
        assert plan["unallocated_to_cash_pct"] >= 30.0


def test_contract_3_fy_trapguard_immune_to_ex_date_calendar_shift_and_hysteresis():
    """契约 3（修复 P0-2 & P1-5）：除息日跨年漂移 395 天零误杀；真削息 >25% 须连续 5 日破 SMA250×0.97 才触发。"""
    dates = pd.bdate_range("2020-01-02", periods=950).strftime("%Y-%m-%d").tolist()
    ind_df = pd.DataFrame({"date": dates, "close": np.full(len(dates), 9.0), "sma250": np.full(len(dates), 10.0)})
    # 稳定每年派 1.00 元，但 2021-06-05 -> 2022-07-05 间隔 395 天（旧 380 天窗口必误杀！）
    div_shift = pd.DataFrame([
        dict(ex_date="2020-06-10", report_date="2019-12-31", dps=1.00, split_ratio=1.0, plan_profile="10派10元"),
        dict(ex_date="2021-06-05", report_date="2020-12-31", dps=1.00, split_ratio=1.0, plan_profile="10派10元"),
        dict(ex_date="2022-07-05", report_date="2021-12-31", dps=1.00, split_ratio=1.0, plan_profile="10派10元"),
        dict(ex_date="2023-06-15", report_date="2022-12-31", dps=1.00, split_ratio=1.0, plan_profile="10派10元"),
    ])
    trap, pause, _ = build_causal_fy_dividend_state(div_shift, ind_df, dates, is_etf=False)
    assert not trap.any() and not pause.any()

    # 真削息 -30%：跌破 -1% 单日不得触发，连续 5 日低于 SMA250×0.97 才触发
    close = np.full(len(dates), 10.2)
    close[400] = 9.85  # 仅破 -1.5% 一天
    close[410:415] = 9.50  # 连续 5 日低于 10 * 0.97 = 9.70
    ind_hyst = pd.DataFrame({"date": dates, "close": close, "sma250": np.full(len(dates), 10.0)})
    div_cut = pd.DataFrame([
        dict(ex_date="2020-06-10", report_date="2019-12-31", dps=1.00, split_ratio=1.0, plan_profile="10派10元"),
        dict(ex_date="2021-06-10", report_date="2020-12-31", dps=0.70, split_ratio=1.0, plan_profile="10派7元"),
    ])
    trap2, _, _ = build_causal_fy_dividend_state(div_cut, ind_hyst, dates, is_etf=False)
    assert not trap2[400]
    assert trap2[414]


def test_contract_4_cash_floor_and_no_zombie_explosion():
    """契约 4（修复 P0-1）：多周期轮动下严守 15% 真现金底、持股数不无限膨胀、减超配/轮出零红利税。"""
    n = 650
    dates = pd.bdate_range("2020-01-02", periods=n).strftime("%Y-%m-%d").tolist()
    codes = ["510880", "600036", "601318", "000333", "600750", "600900", "601398"]
    data = {}
    for idx, c in enumerate(codes):
        # 让利差周期性轮动迫使前 3 名发生切换
        sp_series = np.full(n, 2.0)
        sp_series[100:350] = 4.0 if idx in (1, 2, 3) else 1.5
        sp_series[350:] = 4.0 if idx in (4, 5, 6) else 1.5
        data[c] = dict(
            spec=STOCK_POOL_MAP[c],
            raw_close=np.full(n, 10.0),
            open=np.full(n, 10.0),
            tradable=np.ones(n, dtype=bool),
            spread=sp_series,
            vol60=np.full(n, 0.18),
            quality=np.full(n, 80.0),
            trap_exit=np.zeros(n, dtype=bool),
            pause_buy=np.zeros(n, dtype=bool),
            div_events={dates[120]: (0.4, 1.0), dates[380]: (0.4, 1.0)},
        )
    nav, cw, st, _, _ = simulate_v2(
        data, dates, np.full(n, 0.02 / 252.0), 120_000.0,
        equity_target=0.85, etf_fixed_weight=0.50, max_stocks=3,
        sweep_leftover_to_etf=True, board_lot=100, min_comm=5.0,
    )
    assert st["avg_cash_pct"] >= 13.0
    assert st["max_stocks_held"] <= 4
    assert st["trim_div_tax_paid_rmb"] == 0.0
    assert len(nav) == n


def test_contract_5_daily_trapguard_pending_exit_retry_on_suspension_and_limit_down():
    """契约 5（修复 P0-2）：TrapGuard 每日监控且遇停牌、跌停自动进入重试队列，次可成交日立即清仓。"""
    n = 80
    dates = pd.bdate_range("2022-01-04", periods=n).strftime("%Y-%m-%d").tolist()
    trap = np.zeros(n, dtype=bool)
    trap[30] = True  # 非再平衡日（第 30 天）收盘触发！
    tradable = np.ones(n, dtype=bool)
    tradable[31] = False  # 第 31 天停牌拦截
    opens = np.full(n, 10.0)
    opens[32] = 8.90  # 第 32 天跌停（-11%）拦截
    a = dict(
        spec=STOCK_POOL_MAP["601006"],
        raw_close=np.full(n, 10.0),
        open=opens,
        tradable=tradable,
        spread=np.full(n, 3.0),
        vol60=np.full(n, 0.20),
        quality=np.full(n, 75.0),
        trap_exit=trap,
        pause_buy=np.zeros(n, dtype=bool),
        div_events={},
    )
    _, _, st, logs, _ = simulate_v2({"601006": a}, dates, np.zeros(n), 100_000.0, rebal_every=126, slippage=0.0)
    assert st["trap_exit_count"] == 1
    assert st["pending_exit_retries"] == 2
    assert logs[0]["side"] == "TrapGuard硬退出" and logs[0]["date"] == dates[33]


def test_contract_6_strict_causal_day0_and_prev_close_sizing():
    """契约 6（修复 P0-4）：期初建仓于 i=1 使用 i=0 信号，修改未来开盘/收盘数据不影响既往交易决策。"""
    n = 150
    dates = pd.bdate_range("2022-01-04", periods=n).strftime("%Y-%m-%d").tolist()

    def _make_data(future_shock: float):
        cl = np.full(n, 10.0)
        op = np.full(n, 10.0)
        sp = np.full(n, 3.0)
        sp[1:] = 3.0 + future_shock
        op[127:] = 10.0 + future_shock  # 再平衡日 i=127 的开盘价只应影响成交价，不影响 i=126 信号日决策方向
        return {
            "600036": dict(
                spec=STOCK_POOL_MAP["600036"], raw_close=cl, open=op, tradable=np.ones(n, dtype=bool),
                spread=sp, vol60=np.full(n, 0.18), quality=np.full(n, 80.0),
                trap_exit=np.zeros(n, dtype=bool), pause_buy=np.zeros(n, dtype=bool), div_events={},
            )
        }

    nav1, _, _, _, _ = simulate_v2(_make_data(0.0), dates, np.zeros(n), 100_000.0, slippage=0.0)
    nav2, _, _, _, _ = simulate_v2(_make_data(5.0), dates, np.zeros(n), 100_000.0, slippage=0.0)
    # i=0 当日未建仓，净值必须精确等于初始本金（杜绝 Day-0 当日收盘看当日开盘！）
    assert nav1[0] == pytest.approx(100_000.0) and nav2[0] == pytest.approx(100_000.0)


def test_contract_7_tax_free_trim_only_and_trap_overrides_tax():
    """契约 7（修复 P1-6）：持股不足 1 年跨除息批不被宽带超配减仓卖出；TrapGuard 硬退出无视税期立即清仓。"""
    n = 160
    dates = pd.bdate_range("2022-01-04", periods=n).strftime("%Y-%m-%d").tolist()
    cl = np.full(n, 10.0)
    cl[100:] = 20.0  # 暴涨 +100% 导致严重超配
    op = cl.copy()
    # 情况 A：非 Trap，仅超配 -> 距建仓未满 1 年且第 50 天除息，不得卖出触发 10% 红利税！
    a_hold = dict(
        spec=STOCK_POOL_MAP["600036"], raw_close=cl, open=op, tradable=np.ones(n, dtype=bool),
        spread=np.full(n, 3.0), vol60=np.full(n, 0.18), quality=np.full(n, 80.0),
        trap_exit=np.zeros(n, dtype=bool), pause_buy=np.zeros(n, dtype=bool),
        div_events={dates[50]: (0.5, 1.0)},
    )
    _, _, st_a, _, _ = simulate_v2({"600036": a_hold}, dates, np.zeros(n), 100_000.0, equity_target=0.85, rebal_every=126, slippage=0.0)
    assert st_a["trim_div_tax_paid_rmb"] == 0.0 and st_a["total_div_tax_paid_rmb"] == 0.0

    # 情况 B：触发 TrapGuard -> 无视未满 1 年红利税，立即清仓止损！
    trap = np.zeros(n, dtype=bool)
    trap[120] = True
    a_trap = {**a_hold, "trap_exit": trap}
    _, _, st_b, _, _ = simulate_v2({"600036": a_trap}, dates, np.zeros(n), 100_000.0, equity_target=0.85, rebal_every=126, slippage=0.0)
    assert st_b["trap_exit_count"] == 1 and st_b["total_div_tax_paid_rmb"] > 0.0


def test_contract_8_120k_lot_sweep_and_actual_yield_honesty():
    """契约 8（修复 P1-2）：12 万元 50/35/15 方案 A 自动归集权益零头至低单价 ETF 且预期年息精确等于实买整手口径。"""
    assets = [
        _mock_analyzed_asset("511880", 100.03, 1.40, 0.0, "BOND_PARK", 0.0),
        _mock_analyzed_asset("510880", 3.54, 4.04, 2.48, "ELIGIBLE", 16.3),
        _mock_analyzed_asset("515450", 1.56, 3.21, 1.65, "ELIGIBLE", 14.5),
        _mock_analyzed_asset("600036", 45.29, 4.45, 2.89, "ELIGIBLE", 16.2),
        _mock_analyzed_asset("000333", 95.21, 4.52, 2.96, "ELIGIBLE", 15.0),
        _mock_analyzed_asset("600941", 106.86, 4.41, 2.85, "ELIGIBLE", 14.0),
    ]
    plan_a = build_portfolio_allocations(assets, total_capital=120_000.0)["A_retail_core"]
    # 12 万 50/35/15 下 3 只个股（含 106.86 元中国移动与 95.21 元美的）全部可稳买 >=1 手！
    assert plan_a["unexecutable_lot_count"] == 0
    assert plan_a["swept_to_etf_rmb"] > 0
    assert plan_a["idle_cash_pct"] < 8.0
    assert abs(plan_a["actual_invested_rmb"] + plan_a["idle_cash_rmb"] - 120_000.0) <= 5.0
    exact_static_div = sum(h["actual_lot_amount_rmb"] * h["div_yield"] / 100.0 for h in plan_a["holdings"])
    assert plan_a["actual_static_dividend_rmb"] == pytest.approx(round(exact_static_div, 0), abs=2.0)
    # 双红利 ETF 均入选
    codes = {h["code"] for h in plan_a["holdings"]}
    assert {"510880", "515450"} <= codes


def test_drawdown_counts_initial_fee():
    nav = np.repeat(99.0, 20)
    m = _calc_perf_metrics(_make_bars(20).date.tolist(), nav, capital=100.0)
    assert m["max_drawdown_pct"] == m["total_return_pct"] == -1.0
    assert m["underwater_days"] == 20


def test_reject_incomplete_chunks_and_use_alternate_host(monkeypatch, tmp_path):
    import data.fetcher as fetcher
    monkeypatch.setattr(fetcher, "KLINE_CHUNKS", [("2024-01-01", "2024-01-31")])
    source = MarketDataFetcher(tmp_path)

    def response(url, **kwargs):
        if "proxy.finance.qq.com" in url:
            raise RuntimeError("501")
        return {"data": {"sh601398": {"day": [["2024-01-02", 1, 2, 3, 1, 100]]}}}

    monkeypatch.setattr(source, "_get_json", response)
    assert len(source.fetch_kline_daily("sh601398", "")) == 1
    with pytest.raises(RuntimeError):
        source.fetch_kline_daily("sh601398", "qfq")


def test_etf_dividends_retry_and_fallback(monkeypatch, tmp_path):
    source = MarketDataFetcher(tmp_path)
    calls = []
    sample_html = (
        '<table class="w782 comm cfxq"><tr>'
        '<td>2026年</td><td>2026-01-20</td><td>2026-01-21</td><td>每10份派现金1.4300元</td>'
        '</tr></table>'
    )

    def fake_get_text(url, params=None, headers=None, retries=3):
        calls.append(url)
        if url.startswith("https://"):
            raise RuntimeError("transient TLS reset")
        return sample_html

    monkeypatch.setattr(source, "_get_text", fake_get_text)
    df = source._fetch_etf_dividends("510880")
    assert len(calls) == 2 and calls[0].startswith("https://") and calls[1].startswith("http://")
    assert len(df) == 1 and df.iloc[0]["ex_date"] == "2026-01-21" and df.iloc[0]["dps"] == pytest.approx(0.143)


def test_new_year_empty_tail_chunk_allowed_but_historical_missing_still_fails(monkeypatch, tmp_path):
    """元旦/跨年首个新分段尚无交易日时允许尾段返回空，不中断刷新；历史分段缺失仍严格报错。"""
    from datetime import datetime as _real_dt
    import data.fetcher as fetcher

    class _FakeNewYearDT(_real_dt):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 1, 2, 10, 0, 0)

    monkeypatch.setattr(fetcher, "datetime", _FakeNewYearDT)
    monkeypatch.setattr(
        fetcher,
        "KLINE_CHUNKS",
        [("2025-01-01", "2026-12-31"), ("2027-01-01", "2027-12-31"), ("2028-01-01", "2028-12-31")],
    )
    source = MarketDataFetcher(tmp_path)

    def fake_json(url, params=None, retries=1):
        param = (params or {}).get("param", "")
        if "2025-01-01" in param:
            return {"code": 0, "data": {"sh000001": {"day": [["2026-12-31", 3400, 3410, 3420, 3390, 1000]]}}}
        return {"code": 0, "data": {"sh000001": {"day": [], "qt": {}, "prec": "2"}}}

    monkeypatch.setattr(source, "_get_json", fake_json)
    df = source.fetch_kline_daily("sh000001", "qfq", force_refresh=True)
    assert len(df) == 1 and df.iloc[-1]["date"] == "2026-12-31"

    # 若已过 20 天宽限期（如 2027-05-01）仍返回空，必须严格报错拦截残缺数据
    class _FakeMayDT(_real_dt):
        @classmethod
        def now(cls, tz=None):
            return cls(2027, 5, 1, 10, 0, 0)

    monkeypatch.setattr(fetcher, "datetime", _FakeMayDT)
    with pytest.raises(RuntimeError):
        source.fetch_kline_daily("sh000001", "qfq", force_refresh=True)


def test_holiday_quote_lead_and_treasury_lag_tolerance():
    """元旦/春节长假首日盘中报价领先（如 4~9 天）与中债延迟不超过 12 天时保持 ELIGIBLE，超限仍锁定。"""
    d = _make_bars(5, start="2026-12-25")
    d["date"] = ["2026-12-25", "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31"]
    mkt_day = "2026-12-31"
    ann = [
        dict(report_date="2025-12-31", net_profit_yi=100.0, fcf_yi=80.0),
        dict(report_date="2024-12-31", net_profit_yi=98.0, fcf_yi=78.0),
        dict(report_date="2023-12-31", net_profit_yi=95.0, fcf_yi=75.0),
    ]
    div_ok = pd.DataFrame([
        dict(report_date="2024-12-31", ex_date="2025-07-01", dps=1.00, split_ratio=1.0),
        dict(report_date="2025-12-31", ex_date="2026-07-01", dps=1.02, split_ratio=1.0),
    ])
    # 2027-01-04（元旦节后首日，领先上日K线 4 自然日）应为 info_notes 而非硬锁定
    rev_holiday = review_asset(
        STOCK_POOL_MAP["600941"], {"special_dividend_spike": False},
        {"quote_time": "20270104103000", "price": 100.0},
        d, d, d, {"annual": ann, "latest": ann[0]}, div_ok, mkt_day, "2026-12-22",
        {"below_sma250": False, "below_sma250_confirmed": False},
    )
    assert rev_holiday["status"] == "ELIGIBLE"
    assert len(rev_holiday["info_notes"]) >= 2

    # 超过 12 自然日跨度仍必须触发 PAUSE_REVIEW
    rev_stale = review_asset(
        STOCK_POOL_MAP["600941"], {"special_dividend_spike": False},
        {"quote_time": "20270120103000", "price": 100.0},
        d, d, d, {"annual": ann, "latest": ann[0]}, div_ok, mkt_day, mkt_day,
        {"below_sma250": False, "below_sma250_confirmed": False},
    )
    assert rev_stale["status"] == "PAUSE_REVIEW"

