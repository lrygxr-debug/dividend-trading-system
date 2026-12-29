"""固定样本历史模拟。非当前页面信号的逐日重放。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.stock_pool import STOCK_POOL_MAP, STRATEGY_CONFIG
from engine.fundamental import compute_historical_dividend_yield_series
from engine.simulation import order_signals, simulate
from engine.technical import compute_indicators


def _calc_perf_metrics(dates: List[str], equity: np.ndarray, rf_annual: Optional[float] = None, capital=None) -> Dict[str, Any]:
    """rf_annual：夏普无风险利率（小数）。[用户确认 2026-12-29] 默认传入回测区间真实中国10Y国债均值；
    仅当国债数据缺失时回退到 STRATEGY_CONFIG['backtest']['sharpe_rf_fallback_annual']。"""
    if len(equity) < 20:
        return {}
    bt_cfg = STRATEGY_CONFIG["backtest"]
    if rf_annual is None:
        rf_annual = bt_cfg["sharpe_rf_fallback_annual"]
    td_yr = STRATEGY_CONFIG["trading_days_per_year"]
    cal_yr = STRATEGY_CONFIG["calendar_days_per_year"]
    eq = np.asarray(equity, dtype=float)
    if capital is not None:
        eq = np.r_[capital, eq]
    total_ret = (eq[-1] / eq[0] - 1.0) * 100.0
    n_years = max(0.5, (pd.to_datetime(dates[-1]) - pd.to_datetime(dates[0])).days / cal_yr)
    cagr = ((eq[-1] / eq[0]) ** (1.0 / n_years) - 1.0) * 100.0

    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1.0) * 100.0
    max_dd = float(dd.min())

    daily_ret = np.diff(eq) / eq[:-1]
    ann_vol = float(np.std(daily_ret) * np.sqrt(td_yr) * 100.0)
    rf_daily = rf_annual / float(td_yr)
    excess = daily_ret - rf_daily
    sharpe = float((np.mean(excess) / (np.std(excess) + 1e-12)) * np.sqrt(td_yr))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 0.01 else 0.0

    return {
        "worst_day_pct": round(float(daily_ret.min()) * 100, 2),
        "underwater_days": int(np.diff(np.r_[np.flatnonzero(dd == 0), len(dd)]).max() - 1),
        "total_return_pct": round(total_ret, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "ann_volatility_pct": round(ann_vol, 2),
        "sharpe_ratio": round(sharpe, 2),
        "calmar_ratio": round(calmar, 2),
        "final_equity": round(float(eq[-1]), 2),
    }


def causal_bars(raw, dividends):
    """仅用当日及以前事件构造含息指数，除息日收盘将股息折入下一日份额。"""
    bars = raw.sort_values("date").reset_index(drop=True).copy()
    if bars.empty or dividends is None or dividends.empty:
        return bars
    events = dividends.sort_values("ex_date")
    dates = bars.date.to_numpy()
    cash = np.zeros(len(bars))
    split = np.ones(len(bars))
    for event in events.itertuples():
        ex = str(event.ex_date)[:10]
        if not dates[0] < ex <= dates[-1]:
            continue
        idx = np.searchsorted(dates, ex)
        if pd.notna(event.dps):
            cash[idx] += event.dps * split[idx]
        if pd.notna(event.split_ratio) and event.split_ratio > 0:
            split[idx] *= event.split_ratio
    units = np.cumprod(split + cash / bars.close.to_numpy())
    prior = np.r_[1.0, units[:-1]]
    for col in ("open", "close", "high", "low"):
        bars[col] = prior * (bars[col] * split + cash)
    return bars


def weekly_anchor(bars):
    week = pd.to_datetime(bars.date).dt.to_period("W-FRI")
    closes = bars.groupby(week).close.last()
    # 周内用当日收盘替代本周未完结周线，禁止取本周未来收盘。
    n = STRATEGY_CONFIG["weekly_ma_buy_anchor"]
    previous = closes.shift().rolling(n-1).sum()
    return (week.map(previous) + bars.close) / n


def historical_spread(sp):
    dy = sp.set_index(pd.to_datetime(sp.date)).div_yield
    mean = dy.where(dy > STRATEGY_CONFIG["min_valid_div_yield_pct"]).rolling("3652D").mean()
    spike = dy > mean * STRATEGY_CONFIG["special_dividend_spike_mult"]
    adjusted = dy.mask(spike, np.minimum(dy, mean * STRATEGY_CONFIG["special_dividend_cap_mult"]))
    return adjusted.to_numpy() - sp.cgb_10y


def compute_signal_hit_rate_stats(
    code: str,
    qfq_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    div_df: pd.DataFrame,
    treasury_df: pd.DataFrame,
    weekly_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    统计单只标的过去10年历史中，触发「120日线或60周线以下 + 近期RSI(6)<20超卖 + MACD金叉/绿柱转升」买点后的
    次日开盘至第60/120个交易日的含息指数涨幅。事件可重叠，非组合胜率。
    """
    if raw_df is None or len(raw_df) < 260:
        return {"signal_count": 0, "win_rate_60d": None, "avg_ret_60d": None, "win_rate_120d": None, "avg_ret_120d": None}

    bt_cfg = STRATEGY_CONFIG["backtest"]
    ind = compute_indicators(causal_bars(raw_df, div_df))
    spread_df = compute_historical_dividend_yield_series(raw_df, div_df, treasury_df)
    spread_df["spread"] = historical_spread(spread_df)
    m = pd.merge(ind, spread_df[["date", "spread"]], on="date", how="left")
    m["wma60"] = weekly_anchor(m)

    rsi6_min12 = m["rsi6"].rolling(bt_cfg["rsi_lookback_days"]).min()
    macd_turn = m["macd_golden_cross"] | (
        (m["macd_hist"] > m["macd_hist"].shift(1))
        & (m["macd_hist"].shift(1) <= m["macd_hist"].shift(2))
        & (m["macd_dif"] < 0)
    )
    below_anchor = (m["close"] < m["sma120"]) | (m["close"] < m["wma60"])
    cond = below_anchor & (rsi6_min12 < STRATEGY_CONFIG["rsi_oversold"]) & macd_turn & (m["spread"] >= STRATEGY_CONFIG["spread_min_pass"])

    idxs = np.where(cond.values)[0]
    # 去重：相邻冷却期内的重复信号只计一次首次触发
    dedup_days = bt_cfg["hit_rate_dedup_days"]
    filtered: List[int] = []
    for ix in idxs:
        if ix < 130 or ix >= len(m) - 61:
            continue
        if not filtered or (ix - filtered[-1]) >= dedup_days:
            filtered.append(int(ix))

    if not filtered:
        return {"signal_count": 0, "win_rate_60d": None, "avg_ret_60d": None, "win_rate_120d": None, "avg_ret_120d": None}

    closes = m["close"].values
    opens = m["open"].values
    r60, r120 = [], []
    for ix in filtered:
        if not np.isfinite(opens[ix + 1]) or opens[ix + 1] <= 0:
            continue
        r60.append((closes[ix + 60] / opens[ix + 1] - 1.0) * 100.0)
        if ix + 120 < len(closes):
            r120.append((closes[ix + 120] / opens[ix + 1] - 1.0) * 100.0)

    return {
        "signal_count": len(r60),
        "signal_count_120d": len(r120),
        "win_rate_60d": round(float(np.mean([x > 0 for x in r60]) * 100.0), 1) if r60 else None,
        "avg_ret_60d": round(float(np.mean(r60)), 2) if r60 else None,
        "win_rate_120d": round(float(np.mean([x > 0 for x in r120]) * 100.0), 1) if r120 else None,
        "avg_ret_120d": round(float(np.mean(r120)), 2) if r120 else None,
    }


def run_portfolio_backtest(
    klines_qfq: Dict[str, pd.DataFrame],
    klines_raw: Dict[str, pd.DataFrame],
    dividends: Dict[str, pd.DataFrame],
    treasury_df: pd.DataFrame,
    selected_codes: Optional[List[str]] = None,
    start_date: str = STRATEGY_CONFIG["backtest"]["default_start_date"],
    initial_capital: float = STRATEGY_CONFIG["backtest"]["initial_capital_rmb"],
    klines_week: Optional[Dict[str, pd.DataFrame]] = None,
    sensitivity: bool = False,
) -> Dict[str, Any]:
    """默认固定十标的，未按历史时点重建成分股。"""
    bt_cfg = STRATEGY_CONFIG["backtest"]
    td_yr = STRATEGY_CONFIG["trading_days_per_year"]
    if selected_codes is None:
        selected_codes = [
            "510880",  # 红利ETF
            "601398",  # 工商银行（央企大行·银行跷跷板核心）
            "600036",  # 招商银行（央企零售银行跷跷板）
            "600900",  # 长江电力（央企水电永续现金流）
            "601088",  # 中国神华（央企高股息煤炭）
            "601857",  # 中国石油（央企能源）
            "600028",  # 中国石化（央企能源·10年高均息）
            "601318",  # 中国平安（国资大金融保险）
            "601006",  # 大秦铁路（央企高息交运）
            "000333",  # 美的集团（唯一特例保留民企巨头）
        ]

    # 以沪深300交易日历为主轴（start_date 至今）
    if len(selected_codes) != len(set(selected_codes)) or initial_capital <= 0:
        raise ValueError("重复的标的或非正本金")
    hs300 = klines_qfq.get("000300")
    if hs300 is None or hs300.empty:
        return {"available": False, "error": "缺少沪深300基准数据"}

    cal_df = hs300[hs300["date"] >= start_date][["date", "close"]].reset_index(drop=True)
    dates = cal_df["date"].tolist()
    if len(dates) < 250:
        return {"available": False, "error": "回测区间数据不足"}

    # 准备国债10Y日频映射（闲置现金按 10Y国债 × cash_park_cgb_ratio 估算货币/政金债ETF日息）
    tdf = treasury_df[["date", "yield_10y"]].copy()
    tdf["date_dt"] = pd.to_datetime(tdf["date"])
    cal_dt = pd.DataFrame({"date": dates, "date_dt": pd.to_datetime(dates)})
    cgb_aligned = pd.merge_asof(cal_dt, tdf[["date_dt", "yield_10y"]], on="date_dt", direction="backward")
    rf_fallback_pct = STRATEGY_CONFIG["backtest"]["sharpe_rf_fallback_annual"] * 100.0  # 仅在国债序列完全缺失时生效
    cgb_arr = cgb_aligned["yield_10y"].fillna(rf_fallback_pct).values
    # [用户确认 2026-12-29] 夏普无风险利率 = 回测区间真实中国10Y国债收益率均值（替代固定 2.0%）
    observed_rf = cgb_aligned["yield_10y"].dropna()
    sharpe_rf_annual = (observed_rf.mean() if len(observed_rf) else rf_fallback_pct) / 100.0

    # 研究信号用当日可得含息序列。保留旧接口参数以兼容外部调用。
    asset_data: Dict[str, Dict[str, Any]] = {}
    valid_codes: List[str] = []

    rsi_lb = bt_cfg["rsi_lookback_days"]

    for code in selected_codes:
        qfq = klines_qfq.get(code)
        raw = klines_raw.get(code)
        div = dividends.get(code)
        if qfq is None or raw is None or qfq.empty or raw.empty:
            continue
        if raw["date"].iloc[0] > dates[0]:
            continue

        ind = compute_indicators(causal_bars(raw, div))
        ind["wma60"] = weekly_anchor(ind)
        sp = compute_historical_dividend_yield_series(raw, div, treasury_df)
        ind["rsi6_min12"] = ind["rsi6"].rolling(rsi_lb).min()
        ind["rsi6_max12"] = ind["rsi6"].rolling(rsi_lb).max()

        merged = pd.merge(
            cal_dt[["date", "date_dt"]],
            ind[["date", "wma60", "close", "sma120", "sma250", "ema5", "ema20", "rsi6", "rsi6_min12", "rsi6_max12", "macd_dif", "macd_dea", "macd_hist", "macd_golden_cross", "macd_death_cross", "adx14", "plus_di", "minus_di", "bb_pct_b"]],
            on="date",
            how="left",
        ).ffill()

        bars = raw.set_index("date").reindex(dates)
        tradable = (bars.open.gt(0) & bars.close.gt(0) & bars.volume.gt(0)).to_numpy()
        if not tradable[0]:
            continue
        # 当时可见的滚动分红均值。历史不足十年时仅使用已有数据。
        sp["effective"] = historical_spread(sp)
        spread = sp.set_index("date").effective.reindex(dates).to_numpy()

        # 除息事件映射 date -> (dps, split_ratio)
        div_events: Dict[str, Tuple[float, float]] = {}
        if div is not None and not div.empty:
            for _, r in div.iterrows():
                ed = str(r["ex_date"])[:10]
                dps = float(r["dps"] or 0.0)
                sr = float(r["split_ratio"] or 1.0)
                if ed in div_events:
                    old_d, old_s = div_events[ed]
                    div_events[ed] = (old_d + dps, old_s * sr)
                else:
                    div_events[ed] = (dps, sr)

        asset_data[code] = {
            "spec": STOCK_POOL_MAP[code],
            "ind": merged,
            "raw_close": bars.close.where(bars.close > 0).ffill().to_numpy(),
            "tradable": tradable,
            "open": bars.open.to_numpy(),
            "spread": spread,
            "div_events": div_events,
        }
        valid_codes.append(code)

    if not valid_codes or set(valid_codes) != set(selected_codes):
        missing = sorted(set(selected_codes) - set(valid_codes))
        return {"available": False, "error": f"缺少期初行情或无法开盘建仓 {missing}"}

    rates = np.maximum(bt_cfg["cash_park_floor_annual"],
                       cgb_arr * bt_cfg["cash_park_cgb_ratio"] / 100) / td_yr
    decisions = order_signals(asset_data, dates, bt_cfg)

    def run(mode, data=asset_data, cfg=bt_cfg, slip=0.0, interest=rates):
        orders = decisions if cfg is bt_cfg else order_signals(data, dates, cfg)
        return simulate(data, dates, interest, initial_capital, cfg, orders, mode=mode, slippage=slip)

    strat_eq, weights, stats, trade_log, annual_dividends = run("strategy")
    bh_eq = run("passive")[0]
    core_eq = run("core")[0]
    etf_eq = run("passive", {"510880": asset_data["510880"]})[0] if "510880" in asset_data else None
    hs300_eq = initial_capital * cal_df.close.to_numpy() / cal_df.close.iloc[0]
    # 用前日收盘现金占比混合持有组合及现金收益，纯归因用，不计匹配调仓摩擦。
    def matched(w):
        returns = np.diff(np.r_[initial_capital, bh_eq]) / np.r_[initial_capital, bh_eq[:-1]]
        return initial_capital * np.cumprod(1 + (1 - w) * returns + w * np.r_[0, rates[:-1]])

    exposure_eq = matched(np.r_[1 - bt_cfg["initial_core_ratio"], weights[:-1]])
    static_eq = matched(weights.mean())

    def metrics(eq):
        return _calc_perf_metrics(dates, eq, sharpe_rf_annual, initial_capital)

    curves = dict(strategy=strat_eq, buy_hold=bh_eq, core_only=core_eq,
                  static_cash=static_eq, matched_cash=exposure_eq, hs300=hs300_eq)
    if etf_eq is not None:
        curves["dividend_etf"] = etf_eq
    results = {key: metrics(eq) for key, eq in curves.items()}
    stress = {}
    if sensitivity:
        # 配对循环区块重采样，保持同日收益与区块内序列相关性。仅作样本不确定性诊断。
        rng = np.random.default_rng(20261229)
        logs = np.diff(np.log(np.vstack([np.r_[initial_capital, eq]
                                         for eq in (strat_eq, bh_eq, exposure_eq)])), axis=1)
        n = len(dates)
        years = (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / STRATEGY_CONFIG["calendar_days_per_year"]
        for block in (20, 60):
            samples = []
            for _ in range(1000):
                starts = rng.integers(n, size=(n + block - 1) // block)
                idx = (starts[:, None] + np.arange(block)).ravel()[:n] % n
                growth = np.exp(logs[:, idx].sum(axis=1) / years)
                samples.append((growth[0] - growth[1:]) * 100)
            stress[f"block_{block}_excess_pp"] = np.round(
                np.percentile(samples, [2.5, 50, 97.5], axis=0), 3).tolist()
        for key, values in {"initial_core_ratio": (0.65, 0.85), "entry_spread_min": (1.7, 2.7),
                            "rebalance_interval_days": (4, 6)}.items():
            for value in values:
                stress[f"{key}={value}"] = metrics(run("strategy", cfg={**bt_cfg, key: value})[0])
        for key, values in {"adx": (20, 30), "rsi": (15, 25)}.items():
            for value in values:
                orders = order_signals(asset_data, dates, bt_cfg, **{key: value})
                stress[f"{key}={value}"] = metrics(simulate(
                    asset_data, dates, rates, initial_capital, bt_cfg, orders)[0])
        stress["zero_cash_interest"] = metrics(run("strategy", interest=np.zeros_like(rates))[0])
        for mode in ("strategy", "passive"):
            stress[mode + "_10bp"] = metrics(run(mode, slip=0.001)[0])
    yearly = []
    for year in sorted(set(d[:4] for d in dates)):
        indexes = [i for i, d in enumerate(dates) if d.startswith(year)]
        first, last = indexes[0], indexes[-1]
        yearly.append({"year": year, **{
            key: round(100 * (eq[last] / (eq[first-1] if first else initial_capital) - 1), 2)
            for key, eq in curves.items()}})
    curve = [{"date": dates[i], **{key: round(float(eq[i] / initial_capital), 5)
                                   for key, eq in curves.items()}}
             for i in sorted(set(range(0, len(dates), 5)) | {len(dates)-1})]
    annual_div_list = [
        {"year": yr, "net_dividend_rmb": round(val, 0)}
        for yr, val in sorted(annual_dividends.items())
    ]

    return {
        "available": True,
        "period": f"{dates[0]} ~ {dates[-1]}",
        "initial_capital": initial_capital,
        "universe": [{"code": c, "name": STOCK_POOL_MAP[c].name, "sector": STOCK_POOL_MAP[c].sector} for c in valid_codes],
        "sharpe_rf_annual_pct": round(sharpe_rf_annual * 100.0, 2) if sharpe_rf_annual is not None else None,
        "metrics": results,
        "sensitivity": stress,
        "annual_returns": yearly,
        "trading_stats": stats,
        "method": "固定样本代理策略，次日开盘，分红按除息日近似，未还原历史入池、涨跌停、整手与最低佣金。",
        "annual_dividends": annual_div_list,
        "equity_curve": curve,
        "recent_trades": trade_log[-25:],
    }
