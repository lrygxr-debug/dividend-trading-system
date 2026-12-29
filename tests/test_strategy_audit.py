from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from config.stock_pool import STRATEGY_CONFIG as CFG
from data.fetcher import MarketDataFetcher
from engine.backtest import causal_bars, historical_spread, weekly_anchor, _calc_perf_metrics
from engine.ledger import TaxLot, distribute, sell_fifo, stamp_rate, tax_rate
from engine.review import review_asset
from engine.simulation import simulate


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
    for d, expected in [("2024-02-01", .2), ("2024-02-02", .1), ("2025-01-01", .1), ("2025-01-02", 0)]:
        assert tax_rate(bought, pd.Timestamp(d)) == expected
    assert stamp_rate("2023-08-27", False) == .001
    assert stamp_rate("2023-08-28", False) == .0005
    assert stamp_rate("2023-08-28", True) == 0
    assert sell_fifo([TaxLot(bought, 1, 10)], 1, pd.Timestamp("2024-01-03"), True) == 0


def bars(n=320):
    dates = pd.bdate_range("2021-01-04", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame(dict(date=dates, open=100., close=100., high=102., low=98., volume=10.))


def test_no_future_dividend_or_friday_leakage():
    raw = bars()
    raw.loc[319, "close"] = 500
    events = pd.DataFrame([dict(ex_date=raw.date[318], dps=10., split_ratio=2.)])
    raw.loc[318, "close"] = 45.
    adjusted = causal_bars(raw, events)
    assert adjusted.close[318] == 100
    pd.testing.assert_frame_equal(adjusted.iloc[:317], causal_bars(raw.iloc[:317], events))
    assert weekly_anchor(adjusted).iloc[318] == pytest.approx(100)
    week = MarketDataFetcher.aggregate_weekly(raw.iloc[:318]).iloc[-1]
    assert week.date == raw.date[317] and week.volume == 30 and week.close == 100


def test_asof_cap_has_no_lookahead():
    d = pd.DataFrame(dict(date=bars(5).date, div_yield=[3., 3., 3., 15., 60.], cgb_10y=2.))
    full = historical_spread(d)
    assert full[3] == pytest.approx(6 * CFG["special_dividend_cap_mult"] - 2)
    pd.testing.assert_series_equal(full.iloc[:4], historical_spread(d.iloc[:4]))


def test_signal_executes_at_following_open_and_marks_open_loss():
    cfg = dict(CFG["backtest"], reinvest_cash_trigger_ratio=.99)
    dates = bars(4).date.tolist()
    a = dict(spec=SimpleNamespace(name="样本", asset_type="stock", swing_threshold_pct=20),
             raw_close=np.array([100., 100., 90., 90.]), open=np.array([100., 100., 120., 90.]),
             div_events={}, tradable=np.ones(4, dtype=bool))
    orders = {2: [("A", True, False, 1, 1)]}
    def run():
        return simulate({"A": a}, dates, np.zeros(4), 10000, cfg, orders)
    nav, _, st, logs, _ = run()
    assert logs[0]["date"] == dates[2] and logs[0]["signal_date"] == dates[1]
    assert logs[0]["price"] == 120 and nav[2] < nav[1]
    assert st["swing_win_rate_pct"] is None and st["open_loss_count"] == 1
    a["tradable"][2] = False
    assert not run()[3] and run()[2]["blocked_orders"] == 1


def test_drawdown_counts_initial_fee():
    nav = np.repeat(99., 20)
    m = _calc_perf_metrics(bars(20).date.tolist(), nav, capital=100)
    assert m["max_drawdown_pct"] == m["total_return_pct"] == -1
    assert m["underwater_days"] == 20


def test_cut_and_decline_require_review_banks_skip_industrial_cashflow():
    asset = SimpleNamespace(is_financial=True, is_bank=True, asset_type="stock")
    d = bars(1)
    d["date"] = "2025-12-01"
    ann = [dict(report_date=f"{y}-12-31", net_profit_yi=2026-y, fcf_yi=-1) for y in (2024, 2023, 2022)]
    div = pd.DataFrame([dict(report_date=f"{y}-12-31", ex_date=f"{y+1}-07-01", dps=2026-y,
                             split_ratio=1) for y in (2023, 2024)])
    review = review_asset(asset, {}, dict(quote_time="20251201150000", price=50), d, d, d,
                          dict(annual=ann), div, d.date[0], d.date[0], dict(corr_60d_cyb=.1, corr_120d_cyb=-.1))
    assert review["review_exit"]
    assert any("负相关" in f for f in review["flags"])
    assert not any("现金流" in f for f in review["flags"])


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
