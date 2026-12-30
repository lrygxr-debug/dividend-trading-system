"""V2.0 量化正确性单元测试：FIFO 税务账、正值因果复权、去双算分红、平滑封顶、TrapGuard 与行业穿透。"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from config.stock_pool import AssetSpec, STOCK_POOL_MAP
from data.fetcher import MarketDataFetcher
from engine.backtest import _calc_perf_metrics
from engine.fundamental import analyze_fundamental_and_spread, compute_historical_dividend_yield_series
from engine.ledger import TaxLot, distribute, sell_fifo, stamp_rate, tax_rate
from engine.policy import allocate_constrained_weights, build_causal_trap_exit_series, compute_v2_weight_score
from engine.returns import causal_bars, multiplicative_qfq_bars
from engine.review import review_asset
from engine.simulation import simulate_v2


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
    """高息股多年派息总和超过期初股价时，等比复权与因果序列仍严格为正且零未来函数。"""
    raw = _make_bars(n=400, price=10.0)
    # 派息总额 15 元 > 股价 10 元（算术前复权必然变负，等比复权必须严格 > 0）
    divs = pd.DataFrame([
        dict(ex_date=raw.date[100], report_date="2020-12-31", dps=5.0, split_ratio=1.0),
        dict(ex_date=raw.date[200], report_date="2021-12-31", dps=5.0, split_ratio=1.0),
        dict(ex_date=raw.date[300], report_date="2022-12-31", dps=5.0, split_ratio=1.0),
    ])
    cb = causal_bars(raw, divs)
    mq = multiplicative_qfq_bars(raw, divs)
    assert (cb["low"] > 0).all() and (mq["low"] > 0).all()
    assert mq["close"].iloc[-1] == pytest.approx(raw["close"].iloc[-1])
    # 因果性验证：截断未来价格与未来事件，历史结果逐日一致
    pd.testing.assert_frame_equal(cb.iloc[:150], causal_bars(raw.iloc[:150], divs))


def test_interim_dividend_rollout_no_double_counting():
    """模拟 2024–2026 招商银行/工商银行首次新增中期分红：严禁把 100% 旧年报 + 50% 新中报相加虚增 50%！"""
    raw = _make_bars(n=800, start="2023-01-03", price=40.0)
    tr = pd.DataFrame({"date": raw["date"], "yield_10y": 2.0})
    divs = pd.DataFrame([
        # 2023 仅年报 2.00
        dict(ex_date="2024-07-10", report_date="2023-12-31", dps=2.00, split_ratio=1.0, plan_profile="10派20元"),
        # 2024 仅年报 2.00
        dict(ex_date="2025-07-10", report_date="2024-12-31", dps=2.00, split_ratio=1.0, plan_profile="10派20元"),
        # 2025 首次新增中报 1.00（2026-01-15 除息）
        dict(ex_date="2026-01-15", report_date="2025-06-30", dps=1.00, split_ratio=1.0, plan_profile="10派10元"),
    ])
    sp = compute_historical_dividend_yield_series(raw, divs, tr, is_etf=False)
    after_interim = sp[sp["date"] >= "2026-01-15"].iloc[0]
    # 必须保持 2.00（5.0% 息率），绝不可变成 3.00（7.5% 幽灵双算！）
    assert after_interim["ttm_dps"] == pytest.approx(2.00, abs=1e-4)
    assert after_interim["effective_div_yield"] == pytest.approx(5.00, abs=1e-2)


def test_smooth_special_dividend_cap_and_future_ex_date_isolation():
    """验证特别分红平滑封顶无悬崖跳变，且未来除息日（如 2027-01-05）不污染当期估值。"""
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
    # 1.20 * 1.35 = 1.62 连续平滑封顶，不会虚高到 4.80
    assert res["effective_dps"] == pytest.approx(1.62, abs=1e-3)
    assert len(res["upcoming_dividends"]) == 1 and res["upcoming_dividends"][0]["ex_date"] == "2027-01-05"

    # 稳健成长股（如美的每年 +20% 增长）绝不可误伤为特别分红异动
    divs_grow = pd.DataFrame([
        dict(ex_date="2022-07-05", report_date="2021-12-31", dps=1.70, split_ratio=1.0, plan_profile="10派17元"),
        dict(ex_date="2023-07-05", report_date="2022-12-31", dps=2.50, split_ratio=1.0, plan_profile="10派25元"),
        dict(ex_date="2024-07-05", report_date="2023-12-31", dps=3.00, split_ratio=1.0, plan_profile="10派30元"),
        dict(ex_date="2025-07-05", report_date="2024-12-31", dps=3.60, split_ratio=1.0, plan_profile="10派36元"),
    ])
    res_g = analyze_fundamental_and_spread(STOCK_POOL_MAP["000333"], raw, raw, divs_grow, {"annual": [], "latest": None}, {"price": 90.0}, tr, as_of_date=as_of)
    assert res_g["special_dividend_spike"] is False
    assert res_g["effective_dps"] == pytest.approx(3.60, abs=1e-3)


def test_trap_guard_fx_tolerance_and_treasury_lag():
    """验证：1) T-1 国债滞后不锁池；2) 3% 港币汇率派息波动不误报；3) >20% 削息+破250日年线触发 TRAP_EXIT。"""
    d = _make_bars(5, start="2025-12-01")
    mkt_day = str(d["date"].iloc[-1])
    prev_day = str(d["date"].iloc[-2])  # T-1 国债日
    ann = [
        dict(report_date="2024-12-31", net_profit_yi=100.0, fcf_yi=80.0),
        dict(report_date="2023-12-31", net_profit_yi=100.0, fcf_yi=80.0),
        dict(report_date="2022-12-31", net_profit_yi=95.0, fcf_yi=75.0),
    ]
    # 情况 A：同比仅降 2%（在 5% 容忍带内）+ 国债滞后 1 天 -> 必须保持 ELIGIBLE！
    div_fx = pd.DataFrame([
        dict(report_date="2023-12-31", ex_date="2024-07-01", dps=1.00, split_ratio=1.0),
        dict(report_date="2024-12-31", ex_date="2025-07-01", dps=0.98, split_ratio=1.0),
    ])
    rev_ok = review_asset(
        STOCK_POOL_MAP["600941"], {"special_dividend_spike": False},
        {"quote_time": mkt_day.replace("-", "") + "150000", "price": 100.0},
        d, d, d, {"annual": ann, "latest": ann[0]}, div_fx, mkt_day, prev_day, {"below_sma250": False},
    )
    assert rev_ok["status"] == "ELIGIBLE"

    # 情况 B：派息大降 30% + 跌破 250 日年线 -> 必须触发 TRAP_EXIT！
    div_cut = pd.DataFrame([
        dict(report_date="2023-12-31", ex_date="2024-07-01", dps=1.00, split_ratio=1.0),
        dict(report_date="2024-12-31", ex_date="2025-07-01", dps=0.70, split_ratio=1.0),
    ])
    rev_trap = review_asset(
        STOCK_POOL_MAP["601006"], {"special_dividend_spike": False},
        {"quote_time": mkt_day.replace("-", "") + "150000", "price": 5.0},
        d, d, d, {"annual": ann, "latest": ann[0]}, div_cut, mkt_day, mkt_day, {"below_sma250": True},
    )
    assert rev_trap["status"] == "TRAP_EXIT" and rev_trap["review_exit"] is True


def test_constrained_weights_and_etf_lookthrough_cap():
    """验证单股 <= 15% 与叠加 510880 穿透敞口后的单大类行业 <= 35% 约束。"""
    # 假设 510880 占 60%，已带来金融 60%*28% = 16.8% 穿透暴露；剩余个股预算 25% 全是金融+消费
    scores = {
        "601398": compute_v2_weight_score(3.5, 85.0, 0.14),
        "600036": compute_v2_weight_score(3.5, 85.0, 0.15),
        "601318": compute_v2_weight_score(3.5, 85.0, 0.16),
        "000333": compute_v2_weight_score(2.5, 90.0, 0.22),
    }
    w = allocate_constrained_weights(
        scores, STOCK_POOL_MAP, bucket_budget=0.25,
        existing_sector_exposure={"金融": 0.168, "消费": 0.048},
    )
    assert all(val <= 0.15 + 1e-6 for val in w.values())
    fin_total = 0.168 + sum(w.get(c, 0.0) for c in ("601398", "600036", "601318"))
    assert fin_total <= 0.35 + 1e-6


def test_v2_simulation_causal_next_open_and_trap_exit():
    """验证 V2.0 回测严格在次日开盘成交且 TrapGuard 触发时清空仓位。"""
    dates = _make_bars(200).date.tolist()
    trap = np.zeros(200, dtype=bool)
    trap[125] = True  # 第 125 日收盘触发 TrapGuard -> 第 126 日（半年度再平衡日）开盘硬退出
    a = dict(
        spec=STOCK_POOL_MAP["601006"],
        raw_close=np.full(200, 10.0),
        open=np.full(200, 10.0),
        tradable=np.ones(200, dtype=bool),
        spread=np.full(200, 3.0),
        vol60=np.full(200, 0.20),
        trap_exit=trap,
        pause_buy=np.zeros(200, dtype=bool),
        div_events={},
    )
    nav, _, st, logs, _ = simulate_v2({"601006": a}, dates, np.zeros(200), 100_000.0, equity_target=0.85, rebal_every=126, slippage=0.0)
    assert st["trap_exit_count"] == 1
    assert any(t["side"] == "TrapGuard硬退出" and t["date"] == dates[126] and t["signal_date"] == dates[125] for t in logs)
    assert len(nav) == 200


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
    """验证 ETF 分红抓取具备失败重试与备用协议回退能力（防止 510880 单次超时中断 CI）。"""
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
