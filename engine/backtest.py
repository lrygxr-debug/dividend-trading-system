"""
V2.0.2 严格因果回测编排器（engine/backtest.py）

核心升级（修复 P0-1 / P0-2 / P0-4 / P1-3 / P1-4）：
  1. 使用 engine.policy.build_causal_fy_dividend_state()：按完整财年常规派息与非对称滞后确认带构造 TrapGuard 与因果质量分；
  2. 12 万元中小资金方案 A 同步升级为 50% 红利 ETF + 35% 精选 3 只核心股 + 15% 真现金 + 零头归集整手模拟；
  3. 公平同风险敞口对照：全部基准均按严格因果、T+1 分红、涨跌停、10bp 滑点与 FIFO 运行，
     同时输出 85% 真现金基准（buy_hold_85 / annual_rebal_85 / dividend_etf_85）与 100% 权益基准；
  4. 配对循环区块重采样直接对比 V2.0.2 (85%) vs 同现金口径年度等权再平衡 (85%) 与买入持有 (85%)，并如实报告置信区间与胜率。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.stock_pool import BENCHMARK_TR_ETF, STOCK_POOL, STOCK_POOL_MAP, STRATEGY_CONFIG
from engine.fundamental import compute_historical_dividend_yield_series
from engine.policy import build_causal_fy_dividend_state
from engine.returns import causal_bars
from engine.simulation import simulate_equal_weight_rebal, simulate_passive_bh, simulate_v2
from engine.technical import compute_indicators


def _calc_perf_metrics(dates: List[str], equity: np.ndarray, rf_annual: Optional[float] = None, capital: Optional[float] = None) -> Dict[str, Any]:
    if len(equity) < 20:
        return {}
    bt_cfg = STRATEGY_CONFIG["backtest"]
    if rf_annual is None:
        rf_annual = bt_cfg["sharpe_rf_fallback_annual"]
    td_yr = STRATEGY_CONFIG["trading_days_per_year"]
    cal_yr = STRATEGY_CONFIG["calendar_days_per_year"]
    eq = np.asarray(equity, dtype=float)
    if capital is not None:
        eq = np.r_[float(capital), eq]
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
        "worst_day_pct": round(float(daily_ret.min()) * 100.0, 2),
        "underwater_days": int(np.diff(np.r_[np.flatnonzero(dd == 0), len(dd)]).max() - 1),
        "total_return_pct": round(total_ret, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "ann_volatility_pct": round(ann_vol, 2),
        "sharpe_ratio": round(sharpe, 2),
        "calmar_ratio": round(calmar, 2),
        "final_equity": round(float(eq[-1]), 2),
    }


def _prepare_single_asset(code: str, spec: Any, raw: pd.DataFrame, div: Optional[pd.DataFrame], treasury_df: pd.DataFrame, dates: List[str], cal_dt: pd.DataFrame) -> Optional[Dict[str, Any]]:
    if raw is None or raw.empty or str(raw["date"].iloc[0])[:10] > dates[0]:
        return None
    is_etf = spec.asset_type != "stock"
    cb = causal_bars(raw, div)
    ind = compute_indicators(cb)
    sp = compute_historical_dividend_yield_series(raw, div, treasury_df, is_etf=is_etf)

    merged_ind = pd.merge(cal_dt[["date"]], ind[["date", "close", "sma250", "vol_60d"]], on="date", how="left").ffill()
    bars = raw.drop_duplicates("date", keep="last").set_index("date").reindex(dates)
    tradable = (bars["open"].gt(0) & bars["close"].gt(0) & bars["volume"].gt(0)).to_numpy()
    if not (tradable[0] and (len(tradable) < 2 or tradable[1])):
        return None

    spread_arr = sp.drop_duplicates("date", keep="last").set_index("date")["effective_spread"].reindex(dates).ffill().to_numpy()
    trap_mask, pause_mask, dps_qual = build_causal_fy_dividend_state(div, merged_ind, dates, is_etf=is_etf)

    div_events: Dict[str, Tuple[float, float]] = {}
    if div is not None and not div.empty:
        for _, r in div.iterrows():
            ed = str(r["ex_date"])[:10]
            dps = float(r["dps"] or 0.0)
            sr = float(r["split_ratio"] or 1.0)
            if ed in div_events:
                od, osr = div_events[ed]
                div_events[ed] = (od + dps, osr * sr)
            else:
                div_events[ed] = (dps, sr)

    return {
        "spec": spec,
        "raw_close": bars["close"].where(bars["close"] > 0).ffill().to_numpy(dtype=float),
        "open": bars["open"].to_numpy(dtype=float),
        "tradable": tradable,
        "spread": spread_arr,
        "vol60": merged_ind["vol_60d"].to_numpy(dtype=float),
        "quality": dps_qual,
        "trap_exit": trap_mask,
        "pause_buy": pause_mask,
        "div_events": div_events,
    }


def run_portfolio_backtest(
    klines_qfq: Dict[str, pd.DataFrame],
    klines_raw: Dict[str, pd.DataFrame],
    dividends: Dict[str, pd.DataFrame],
    treasury_df: pd.DataFrame,
    selected_codes: Optional[List[str]] = None,
    start_date: str = STRATEGY_CONFIG["backtest"]["default_start_date"],
    initial_capital: float = STRATEGY_CONFIG["backtest"]["initial_capital_rmb"],
    sensitivity: bool = False,
) -> Dict[str, Any]:
    """执行 V2.0.2 严格因果历史回测与公平同口径多基准对照。"""
    bt_cfg = STRATEGY_CONFIG["backtest"]
    td_yr = STRATEGY_CONFIG["trading_days_per_year"]
    slip = bt_cfg["default_slippage"]
    eq_tgt = bt_cfg["equity_target_ratio"]

    hs300 = klines_qfq.get("000300")
    if hs300 is None or hs300.empty:
        return {"available": False, "error": "缺少沪深300交易日历"}

    cal_df = hs300[hs300["date"] >= start_date][["date", "close"]].reset_index(drop=True)
    dates = cal_df["date"].astype(str).str[:10].tolist()
    if len(dates) < 250:
        return {"available": False, "error": "回测区间交易日不足"}

    cal_dt = pd.DataFrame({"date": dates, "date_dt": pd.to_datetime(dates)})
    tdf = treasury_df[["date", "yield_10y"]].copy()
    tdf["date_dt"] = pd.to_datetime(tdf["date"])
    cgb_aligned = pd.merge_asof(cal_dt, tdf[["date_dt", "yield_10y"]], on="date_dt", direction="backward")
    rf_fallback_pct = bt_cfg["sharpe_rf_fallback_annual"] * 100.0
    cgb_arr = cgb_aligned["yield_10y"].fillna(rf_fallback_pct).to_numpy(dtype=float)
    observed_rf = cgb_aligned["yield_10y"].dropna()
    sharpe_rf_annual = (float(observed_rf.mean()) if len(observed_rf) else rf_fallback_pct) / 100.0
    rates = np.maximum(bt_cfg["cash_park_floor_annual"], cgb_arr * bt_cfg["cash_park_cgb_ratio"] / 100.0) / float(td_yr)

    if selected_codes is None:
        candidate_codes = [a.code for a in STOCK_POOL if a.asset_type != "cash_bond_etf"]
    else:
        if len(selected_codes) != len(set(selected_codes)) or initial_capital <= 0:
            raise ValueError("重复标的或非正初始本金")
        candidate_codes = list(selected_codes)

    asset_data: Dict[str, Dict[str, Any]] = {}
    excluded_late_ipo: List[str] = []
    for code in candidate_codes:
        item = _prepare_single_asset(code, STOCK_POOL_MAP[code], klines_raw.get(code), dividends.get(code), treasury_df, dates, cal_dt)
        if item is None:
            excluded_late_ipo.append(code)
        else:
            asset_data[code] = item

    valid_codes = list(asset_data.keys())
    if len(valid_codes) < 3:
        return {"available": False, "error": f"期初可交易标的过少: {valid_codes}"}

    # 1. 核心 V2.0.2 策略（85%真现金 + 财年因果 TrapGuard 日频监控 + 免税优先轮出）
    v2_85_eq, v2_cash_w, v2_stats, v2_trades, annual_div = simulate_v2(
        asset_data, dates, rates, initial_capital,
        equity_target=eq_tgt, use_trap_guard=True, slippage=slip,
    )
    # 2. V2.0.2 全权益版（100% 权益）
    v2_100_eq, _, v2_100_stats, _, _ = simulate_v2(
        asset_data, dates, rates, initial_capital,
        equity_target=1.0, use_trap_guard=True, slippage=slip,
    )
    # 3. 12万元中小资金方案 A 整手模拟（50% 510880 + 35% 精选3股 + 15% 真现金 + 零头归集 + 100股整手 + 5元最低佣金）
    retail_cap = bt_cfg["retail_capital_rmb"]
    retail_eq, _, retail_stats, _, _ = simulate_v2(
        asset_data, dates, rates, retail_cap,
        equity_target=eq_tgt,
        etf_fixed_weight=bt_cfg["retail_etf_weight"] if "510880" in asset_data else None,
        max_stocks=bt_cfg["retail_max_stocks"],
        sweep_leftover_to_etf=True,
        use_trap_guard=True, slippage=slip,
        board_lot=STRATEGY_CONFIG["board_lot_shares"],
        min_comm=STRATEGY_CONFIG["min_commission_rmb"],
        limit_check=True, div_delay_days=1,
    )
    # 4. 公平同口径多基准（同时提供 85% 真现金对照与 100% 权益对照）
    bh_85_eq = simulate_passive_bh(asset_data, dates, rates, initial_capital, equity_target=eq_tgt, slippage=slip)
    ann_reb_85_eq = simulate_equal_weight_rebal(asset_data, dates, rates, initial_capital, rebal_every=252, equity_target=eq_tgt, slippage=slip)
    bh_100_eq = simulate_passive_bh(asset_data, dates, rates, initial_capital, equity_target=1.0, slippage=slip)
    ann_reb_100_eq = simulate_equal_weight_rebal(asset_data, dates, rates, initial_capital, rebal_every=252, equity_target=1.0, slippage=slip)

    bh_rets = np.diff(np.r_[initial_capital, bh_100_eq]) / np.r_[initial_capital, bh_100_eq[:-1]]
    w_prev = np.r_[1.0 - eq_tgt, v2_cash_w[:-1]]
    matched_cash_eq = initial_capital * np.cumprod(1.0 + (1.0 - w_prev) * bh_rets + w_prev * np.r_[0.0, rates[:-1]])

    etf_100_eq = simulate_passive_bh({"510880": asset_data["510880"]}, dates, rates, initial_capital, equity_target=1.0, slippage=slip) if "510880" in asset_data else None
    etf_85_eq = simulate_equal_weight_rebal({"510880": asset_data["510880"]}, dates, rates, initial_capital, rebal_every=252, equity_target=eq_tgt, slippage=slip) if "510880" in asset_data else None
    hs300_price_eq = initial_capital * cal_df["close"].to_numpy(dtype=float) / float(cal_df["close"].iloc[0])

    hs300_tr_eq = None
    if "510300" in klines_raw and not klines_raw["510300"].empty:
        b300 = _prepare_single_asset("510300", BENCHMARK_TR_ETF, klines_raw["510300"], dividends.get("510300"), treasury_df, dates, cal_dt)
        if b300 is not None:
            hs300_tr_eq = simulate_passive_bh({"510300": b300}, dates, rates, initial_capital, equity_target=1.0, slippage=slip)

    curves: Dict[str, Tuple[np.ndarray, float]] = {
        "strategy": (v2_85_eq, initial_capital),
        "v2_100": (v2_100_eq, initial_capital),
        "retail_plan_a": (retail_eq, retail_cap),
        "annual_rebal_85": (ann_reb_85_eq, initial_capital),
        "buy_hold_85": (bh_85_eq, initial_capital),
        "annual_rebal": (ann_reb_100_eq, initial_capital),
        "buy_hold": (bh_100_eq, initial_capital),
        "matched_cash": (matched_cash_eq, initial_capital),
        "hs300_price": (hs300_price_eq, initial_capital),
    }
    if etf_100_eq is not None:
        curves["dividend_etf"] = (etf_100_eq, initial_capital)
    if etf_85_eq is not None:
        curves["dividend_etf_85"] = (etf_85_eq, initial_capital)
    if hs300_tr_eq is not None:
        curves["hs300_tr"] = (hs300_tr_eq, initial_capital)

    metrics = {k: _calc_perf_metrics(dates, eq, sharpe_rf_annual, cap0) for k, (eq, cap0) in curves.items()}

    # 配对循环区块重采样诊断：严格同现金口径对比 V2.0.2 (85%) vs 年度等权再平衡 (85%) 与买入持有 (85%)
    bootstrap: Dict[str, Any] = {}
    rng = np.random.default_rng(20261230)
    logs = np.diff(np.log(np.vstack([np.r_[initial_capital, eq] for eq in (v2_85_eq, ann_reb_85_eq, bh_85_eq)])), axis=1)
    n_d = len(dates)
    n_yrs = max(0.5, (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / STRATEGY_CONFIG["calendar_days_per_year"])
    for blk in (20, 60):
        samples = []
        for _ in range(1000):
            starts = rng.integers(n_d, size=(n_d + blk - 1) // blk)
            idx = (starts[:, None] + np.arange(blk)).ravel()[:n_d] % n_d
            growth = np.exp(logs[:, idx].sum(axis=1) / n_yrs)
            samples.append((growth[0] - growth[1:]) * 100.0)
        arr = np.array(samples)
        bootstrap[f"block_{blk}_excess_pp"] = np.round(np.percentile(arr, [2.5, 50, 97.5], axis=0), 2).tolist()
        bootstrap[f"block_{blk}_p_beat_pct"] = [round(float((arr[:, 0] > 0).mean() * 100.0), 1), round(float((arr[:, 1] > 0).mean() * 100.0), 1)]

    yearly = []
    for yr in sorted(set(d[:4] for d in dates)):
        idxs = [i for i, d in enumerate(dates) if d.startswith(yr)]
        i0, i1 = idxs[0], idxs[-1]
        row: Dict[str, Any] = {"year": yr}
        for k, (eq, cap0) in curves.items():
            base = eq[i0 - 1] if i0 > 0 else cap0
            row[k] = round(100.0 * (eq[i1] / base - 1.0), 2)
        yearly.append(row)

    sample_idx = sorted(set(range(0, len(dates), 5)) | {len(dates) - 1})
    equity_curve = []
    for i in sample_idx:
        pt: Dict[str, Any] = {"date": dates[i]}
        for k, (eq, cap0) in curves.items():
            pt[k] = round(float(eq[i] / cap0), 5)
        equity_curve.append(pt)

    annual_div_list = [{"year": yr, "net_dividend_rmb": round(val, 0)} for yr, val in sorted(annual_div.items())]

    return {
        "available": True,
        "version": STRATEGY_CONFIG["version"],
        "period": f"{dates[0]} ~ {dates[-1]}",
        "initial_capital": initial_capital,
        "retail_capital": retail_cap,
        "universe": [{"code": c, "name": STOCK_POOL_MAP[c].name, "broad_sector": STOCK_POOL_MAP[c].broad_sector} for c in valid_codes],
        "excluded_late_ipo": [{"code": c, "name": STOCK_POOL_MAP[c].name} for c in excluded_late_ipo],
        "sharpe_rf_annual_pct": round(sharpe_rf_annual * 100.0, 2),
        "metrics": metrics,
        "bootstrap": bootstrap,
        "annual_returns": yearly,
        "trading_stats": v2_stats,
        "v2_100_stats": v2_100_stats,
        "retail_plan_a_stats": retail_stats,
        "method": (
            f"V2.0.2 严格因果回测（覆盖期初可交易 {len(valid_codes)} 只标的，i=1 起建仓、t-1 收盘估单、次日开盘±10bp滑点、"
            "严守 15% 真现金安全垫、非陷阱落选与超配仅卖满 1 年免税批、财年常规派息 -25% + 连续5日破SMA250×0.97 日频 TrapGuard + 失败重试）。"
            "注：估值/低波/派息门禁与实盘完全同口径，实盘财报扣非利润/负FCF叠加层因缺乏历史公告日 PIT 库未回填；"
            "且当前池仍存在事后入选的幸存者偏差，须结合同现金口径基准与 510880 审慎解读。"
        ),
        "annual_dividends": annual_div_list,
        "equity_curve": equity_curve,
        "recent_trades": v2_trades[-30:],
    }
