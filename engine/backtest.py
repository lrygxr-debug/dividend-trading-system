"""
真实历史多标的回测引擎（2018-01-01 至最新交易日，含真实分红、A股FIFO红利税、交易摩擦与国债泊车）
回测严格遵循零未来函数原则：
  - 指标计算基于前复权历史序列（严格截断至当日 t）
  - 持仓结算与现金分红基于真实不复权价格 + 真实历次除息日现金派息 + 送转股因子
  - A股 FIFO 差别化红利税按实际买入批次持有天数精准扣税（≤30天 20%，31–365天 10%，>365天 0%）
  - 核心底仓（65%）坚持长期持有吃免税股息并股息复投；机动波段仓（35%）严格按：
      * 买入：股价 < MA120 且 (近期RSI6 < 20 或 股债利差高分位 + 银行跷跷板回调) 且 MACD金叉/动量修复/5EMA上穿20EMA
      * 止盈：机动仓浮盈 ≥ 20%（ETF ≥ 10%）且 近期RSI6 > 80 且 MACD死叉/动量拐头（保留底仓不动！）
      * 闲置现金泊入国债/货币底仓享受当日真实无风险利息（中国10Y国债近似货币/短债收益）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.stock_pool import STOCK_POOL_MAP, STRATEGY_CONFIG
from engine.fundamental import compute_historical_dividend_yield_series
from engine.tax_and_position import dividend_tax_rate_by_days
from engine.technical import compute_indicators


@dataclass
class Lot:
    buy_date: pd.Timestamp
    shares: float
    cost_price: float
    bucket: str  # "core" or "swing"


def _calc_perf_metrics(dates: List[str], equity: np.ndarray, rf_annual: Optional[float] = None) -> Dict[str, Any]:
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
        "total_return_pct": round(total_ret, 2),
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "ann_volatility_pct": round(ann_vol, 2),
        "sharpe_ratio": round(sharpe, 2),
        "calmar_ratio": round(calmar, 2),
        "final_equity": round(float(eq[-1]), 2),
    }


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
    未来 60日 与 120日 真实前复权胜率与平均收益率（用于界面呈现可验证的策略历史有效性）。
    """
    if qfq_df is None or len(qfq_df) < 260:
        return {"signal_count": 0, "win_rate_60d": None, "avg_ret_60d": None, "win_rate_120d": None, "avg_ret_120d": None}

    bt_cfg = STRATEGY_CONFIG["backtest"]
    ind = compute_indicators(qfq_df)
    spread_df = compute_historical_dividend_yield_series(raw_df, div_df, treasury_df)
    m = pd.merge(ind, spread_df[["date", "spread"]], on="date", how="left")
    m["spread"] = m["spread"].ffill().fillna(0.0)

    # 严格向后对齐真实周K 60周线（零未来函数）
    w_anchor = STRATEGY_CONFIG["weekly_ma_buy_anchor"]
    if weekly_df is not None and len(weekly_df) >= w_anchor:
        w_ind = compute_indicators(weekly_df)[["date", "sma60"]].rename(columns={"sma60": "wma60"})
        w_ind["date_dt"] = pd.to_datetime(w_ind["date"])
        m["date_dt"] = pd.to_datetime(m["date"])
        m = pd.merge_asof(m.sort_values("date_dt"), w_ind[["date_dt", "wma60"]].sort_values("date_dt"), on="date_dt", direction="backward")
    else:
        m["wma60"] = m["close"].rolling(w_anchor * 5, min_periods=STRATEGY_CONFIG["ma_buy_anchor"]).mean()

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
    r60, r120 = [], []
    for ix in filtered:
        r60.append((closes[ix + 60] / closes[ix] - 1.0) * 100.0)
        if ix + 120 < len(closes):
            r120.append((closes[ix + 120] / closes[ix] - 1.0) * 100.0)

    return {
        "signal_count": len(filtered),
        "win_rate_60d": round(float(np.mean([x > 0 for x in r60]) * 100.0), 1),
        "avg_ret_60d": round(float(np.mean(r60)), 2),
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
) -> Dict[str, Any]:
    """
    2018–2026 多标的组合真实回测：
    对比：
      1. 本红利交易系统（核心底仓免税吃息 + MA120/60周线/RSI/MACD/洪灏共振低频波段 + 闲置国债泊车）
      2. 纯红利等权买入持有（Buy & Hold + 股息复投）
      3. 红利ETF (510880) 买入持有（含分红复投）
      4. 沪深300基准 (000300)
    """
    bt_cfg = STRATEGY_CONFIG["backtest"]
    td_yr = STRATEGY_CONFIG["trading_days_per_year"]
    rsi_os = STRATEGY_CONFIG["rsi_oversold"]
    rsi_sos = STRATEGY_CONFIG["rsi_severe_oversold"]
    rsi_ob = STRATEGY_CONFIG["rsi_overbought"]
    short_tax_days = STRATEGY_CONFIG["dividend_tax_short_days"]
    short_tax_rate = STRATEGY_CONFIG["dividend_tax_lt_30d"]

    # 默认选取跨行业覆盖完整10年历史（2016前上市）的10只央国企大企业 + 特例民企美的 + 红利ETF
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
    cgb_arr = cgb_aligned["yield_10y"].bfill().fillna(rf_fallback_pct).values
    # [用户确认 2026-12-29] 夏普无风险利率 = 回测区间真实中国10Y国债收益率均值（替代固定 2.0%）
    sharpe_rf_annual = float(np.nanmean(cgb_arr)) / 100.0 if len(cgb_arr) else None

    # 为每只标的预计算全量指标、股债利差、不复权价及除息日字典
    asset_data: Dict[str, Dict[str, Any]] = {}
    valid_codes: List[str] = []

    rsi_lb = bt_cfg["rsi_lookback_days"]
    w_anchor = STRATEGY_CONFIG["weekly_ma_buy_anchor"]

    for code in selected_codes:
        qfq = klines_qfq.get(code)
        raw = klines_raw.get(code)
        div = dividends.get(code)
        if qfq is None or raw is None or qfq.empty or raw.empty:
            continue
        if qfq["date"].iloc[0] > "2018-06-01":
            continue

        ind = compute_indicators(qfq)
        sp = compute_historical_dividend_yield_series(raw, div, treasury_df)
        ind["rsi6_min12"] = ind["rsi6"].rolling(rsi_lb).min()
        ind["rsi6_max12"] = ind["rsi6"].rolling(rsi_lb).max()

        merged = pd.merge(
            cal_dt[["date", "date_dt"]],
            ind[["date", "close", "sma120", "sma250", "ema5", "ema20", "rsi6", "rsi6_min12", "rsi6_max12", "macd_dif", "macd_dea", "macd_hist", "macd_golden_cross", "macd_death_cross", "adx14", "plus_di", "minus_di", "bb_pct_b"]],
            on="date",
            how="left",
        ).ffill()

        # 向后对齐真实 60 周线 (wma60)
        wk_df = (klines_week or {}).get(code)
        if wk_df is not None and len(wk_df) >= w_anchor:
            w_ind = compute_indicators(wk_df)[["date", "sma60"]].rename(columns={"sma60": "wma60"})
            w_ind["date_dt"] = pd.to_datetime(w_ind["date"])
            merged = pd.merge_asof(merged, w_ind[["date_dt", "wma60"]].sort_values("date_dt"), on="date_dt", direction="backward")
        else:
            merged["wma60"] = merged["close"].rolling(w_anchor * 5, min_periods=STRATEGY_CONFIG["ma_buy_anchor"]).mean()

        raw_m = pd.merge(cal_dt[["date"]], raw[["date", "close"]].rename(columns={"close": "raw_close"}), on="date", how="left").ffill().bfill()
        sp_m = pd.merge(cal_dt[["date"]], sp[["date", "spread", "div_yield"]], on="date", how="left").ffill().fillna(0.0)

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
            "raw_close": raw_m["raw_close"].values.astype(float),
            "qfq_close": merged["close"].ffill().bfill().values.astype(float),
            "spread": sp_m["spread"].values.astype(float),
            "div_events": div_events,
        }
        valid_codes.append(code)

    n_assets = len(valid_codes)
    if n_assets == 0:
        return {"available": False, "error": "无有效标的进入回测"}

    # ==================================================================
    # 策略1：本红利交易系统（初始建仓 initial_core_ratio 底仓免税吃息 + 机动波段仓择时差价 + 国债泊车）
    # ==================================================================
    cash = float(initial_capital)
    lots: Dict[str, List[Lot]] = {c: [] for c in valid_codes}
    total_div_received = 0.0
    total_div_tax_paid = 0.0
    total_div_tax_saved_vs_short = 0.0
    total_trades = 0
    swing_wins = 0
    swing_closed = 0
    annual_dividends: Dict[str, float] = {}
    trade_log: List[Dict[str, Any]] = []

    comm = STRATEGY_CONFIG["commission_rate"]
    stamp = STRATEGY_CONFIG["stamp_duty_sell"]

    # 策略2：等权纯红利买入持有（含股息复投）
    bh_cash = float(initial_capital)
    bh_shares: Dict[str, float] = {}
    for code in valid_codes:
        p0 = asset_data[code]["raw_close"][0]
        alloc = (initial_capital / n_assets) / (1.0 + comm)
        bh_shares[code] = alloc / p0
        bh_cash -= alloc * (1.0 + comm)

    # 策略3：红利ETF 510880 买入持有（含分红复投）
    etf_qfq = asset_data["510880"]["qfq_close"] if "510880" in asset_data else None

    # 初始建仓（先建 initial_core_ratio 核心免税底仓，其余泊入国债等待 MA120/60周线 波段买点）
    d0_ts = pd.to_datetime(dates[0])
    init_core_ratio = bt_cfg["initial_core_ratio"]
    for code in valid_codes:
        p0 = asset_data[code]["raw_close"][0]
        target_core = (initial_capital / n_assets) * init_core_ratio
        buy_amt = target_core / (1.0 + comm)
        sh = buy_amt / p0
        lots[code].append(Lot(buy_date=d0_ts, shares=sh, cost_price=p0, bucket="core"))
        cash -= buy_amt * (1.0 + comm)

    strat_eq = np.zeros(len(dates), dtype=float)
    bh_eq = np.zeros(len(dates), dtype=float)
    etf_eq = np.zeros(len(dates), dtype=float)
    hs300_eq = initial_capital * (cal_df["close"].values / cal_df["close"].values[0])

    rebal_step = bt_cfg["rebalance_interval_days"]
    park_ratio = bt_cfg["cash_park_cgb_ratio"]
    park_floor = bt_cfg["cash_park_floor_annual"]
    rsi_hot_max12 = bt_cfg["rsi_hot_max12"]
    entry_sp_min = bt_cfg["entry_spread_min"]
    knife_adx_th = STRATEGY_CONFIG["adx_strong_min"]  # [用户确认 2026-12-29] 与实盘洪灏 ADX>25 同源
    max_swing_ratio = bt_cfg["max_swing_slot_ratio"]
    min_cash_res = bt_cfg["min_cash_reserve_ratio"]
    min_cash_after = bt_cfg["min_cash_after_buy_ratio"]
    min_order_ratio = bt_cfg["min_order_equity_ratio"]
    reinv_trigger = bt_cfg["reinvest_cash_trigger_ratio"]
    reinv_keep = bt_cfg["reinvest_keep_cash_ratio"]
    reinv_top_n = bt_cfg["reinvest_top_n"]

    # 逐日回测循环
    for i, dt_str in enumerate(dates):
        dt_ts = pd.to_datetime(dt_str)
        yr = dt_str[:4]

        # 1) 闲置现金享受国债/货币ETF泊车收益（年化 = max(park_floor, 10Y国债 * park_ratio) / td_yr）
        if cash > 0:
            daily_rf = max(park_floor, (cgb_arr[i] / 100.0) * park_ratio) / float(td_yr)
            cash *= (1.0 + daily_rf)

        # 2) 处理当日除息与送转股（策略1与策略2同步处理真实分红！）
        for code in valid_codes:
            ad = asset_data[code]
            spec = ad["spec"]
            is_etf = spec.asset_type != "stock"
            if dt_str in ad["div_events"]:
                dps, split_r = ad["div_events"][dt_str]
                # 策略1：按批次计算股息与 FIFO 免税优势
                if dps > 0 and lots[code]:
                    gross_div = 0.0
                    tax_actual = 0.0
                    for lot in lots[code]:
                        g = lot.shares * dps
                        gross_div += g
                        hold_d = (dt_ts - lot.buy_date).days
                        tr = dividend_tax_rate_by_days(hold_d, is_etf=is_etf)
                        tax_actual += g * tr
                    net_div = gross_div - tax_actual
                    cash += net_div
                    total_div_received += net_div
                    total_div_tax_paid += tax_actual
                    total_div_tax_saved_vs_short += (gross_div * (0.0 if is_etf else short_tax_rate) - tax_actual)
                    annual_dividends[yr] = annual_dividends.get(yr, 0.0) + net_div

                if split_r > 1.0001:
                    for lot in lots[code]:
                        lot.shares *= split_r
                        lot.cost_price /= split_r

                # 策略2（Buy & Hold + 股息复投）
                if dps > 0 and bh_shares[code] > 0:
                    p_now = ad["raw_close"][i]
                    reinv = (bh_shares[code] * dps) / (1.0 + comm)
                    bh_shares[code] += reinv / p_now
                if split_r > 1.0001:
                    bh_shares[code] *= split_r

        # 3) 计算当日组合总市值
        holdings_val = {}
        total_stock_val = 0.0
        for code in valid_codes:
            p_now = asset_data[code]["raw_close"][i]
            val = sum(l.shares for l in lots[code]) * p_now
            holdings_val[code] = val
            total_stock_val += val
        cur_equity = cash + total_stock_val

        # 4) 每周执行一次周K级别波段与再平衡信号（图2：至少按周K级别考虑，不频繁折腾！）
        is_rebalance_day = (i >= rebal_step) and (i % rebal_step == 0)
        if is_rebalance_day:
            target_slot_val = cur_equity / n_assets

            # 4a) 波段止盈信号（只减持 swing 机动仓，保留 core 底仓！）
            for code in valid_codes:
                ad = asset_data[code]
                spec = ad["spec"]
                row = ad["ind"].iloc[i]
                p_now = ad["raw_close"][i]
                swing_lots = [l for l in lots[code] if l.bucket == "swing"]
                if not swing_lots:
                    continue

                avg_swing_cost = sum(l.shares * l.cost_price for l in swing_lots) / sum(l.shares for l in swing_lots)
                swing_gain_pct = (p_now / avg_swing_cost - 1.0) * 100.0
                min_hold_days = min((dt_ts - l.buy_date).days for l in swing_lots)

                # 止盈条件：波段浮盈 >= 20% (ETF 10%) + 近期RSI超买 + MACD死叉/柱体走弱 + 避开30天内20%惩罚税
                rsi_hot = (row["rsi6"] > rsi_ob) or (row["rsi6_max12"] > rsi_hot_max12)
                macd_weak = bool(row["macd_death_cross"]) or (row["macd_dif"] < row["macd_dea"]) or (row["macd_hist"] < ad["ind"].iloc[i - 1]["macd_hist"])
                if swing_gain_pct >= spec.swing_threshold_pct and rsi_hot and macd_weak and min_hold_days >= (short_tax_days + 1):
                    sell_shares = sum(l.shares for l in swing_lots)
                    sell_fee = comm + (0.0 if spec.asset_type != "stock" else stamp)
                    proceeds = sell_shares * p_now * (1.0 - sell_fee)
                    cash += proceeds
                    lots[code] = [l for l in lots[code] if l.bucket == "core"]
                    total_trades += 1
                    swing_closed += 1
                    if swing_gain_pct > 0:
                        swing_wins += 1
                    if len(trade_log) < 80:
                        trade_log.append(
                            {
                                "date": dt_str,
                                "code": code,
                                "name": spec.name,
                                "side": "波段止盈(留底仓)",
                                "price": round(p_now, 2),
                                "gain_pct": round(swing_gain_pct, 1),
                                "reason": f"波段浮盈+{swing_gain_pct:.1f}%≥{spec.swing_threshold_pct:.0f}%，RSI6曾超买且MACD转弱",
                            }
                        )

            # 4b) MA120 或 60周线以下 + 股债利差 + RSI超卖 + MACD/均线共振 买入机动波段仓（按利差+双破加成排序）
            buy_candidates = []
            for code in valid_codes:
                ad = asset_data[code]
                row = ad["ind"].iloc[i]
                prev_row = ad["ind"].iloc[i - 1]
                if pd.isna(row["sma120"]):
                    continue
                below_120 = row["close"] < row["sma120"]
                below_w60 = (not pd.isna(row["wma60"])) and (row["close"] < row["wma60"])
                if not (below_120 or below_w60):
                    continue
                rsi_oversold = (row["rsi6"] < rsi_os) or (row["rsi6_min12"] < rsi_os)
                rsi_severe = row["rsi6"] < rsi_sos
                macd_ok = (
                    bool(row["macd_golden_cross"])
                    or (row["macd_hist"] > prev_row["macd_hist"])
                    or (row["ema5"] > row["ema20"])
                )
                strong_fall = (row["adx14"] > knife_adx_th) and (row["minus_di"] > row["plus_di"]) and not macd_ok
                spread_now = float(ad["spread"][i])

                if (rsi_oversold or (spread_now >= entry_sp_min and macd_ok)) and (macd_ok or rsi_severe) and not strong_fall:
                    tag = "120日线+60周线双破" if (below_120 and below_w60) else ("跌破60周线" if below_w60 else "跌破120日线")
                    buy_candidates.append((spread_now + (0.6 if below_w60 else 0.0), code, tag, spread_now))

            buy_candidates.sort(reverse=True)
            for _, code, anchor_tag, spread_now in buy_candidates:
                if cash < cur_equity * min_cash_res:
                    break
                ad = asset_data[code]
                spec = ad["spec"]
                p_now = ad["raw_close"][i]
                cur_swing_val = sum(l.shares for l in lots[code] if l.bucket == "swing") * p_now
                max_swing_val = target_slot_val * max_swing_ratio
                room = max_swing_val - cur_swing_val
                if room < cur_equity * min_order_ratio:
                    continue
                spend = min(cash - cur_equity * min_cash_after, room)
                if spend <= 0:
                    continue
                buy_shares = (spend / (1.0 + comm)) / p_now
                lots[code].append(Lot(buy_date=dt_ts, shares=buy_shares, cost_price=p_now, bucket="swing"))
                cash -= spend
                total_trades += 1
                if len(trade_log) < 80:
                    trade_log.append(
                        {
                            "date": dt_str,
                            "code": code,
                            "name": spec.name,
                            "side": "波段低吸建仓",
                            "price": round(p_now, 2),
                            "gain_pct": None,
                            "reason": f"{anchor_tag} + 股债利差+{spread_now:.2f}% + RSI超卖/MACD共振",
                        }
                    )

            # 4c) 图2核心主线「赚差价与吃股息复投，买更多高股息资产」：保留约 reinv_keep 国债防御仓，超出部分复投至当前最便宜且高利差标的！
            if cash > cur_equity * reinv_trigger:
                def _reinv_score(c: str) -> float:
                    ad = asset_data[c]
                    row = ad["ind"].iloc[i]
                    sp_v = float(ad["spread"][i])
                    dist = ((row["close"] / row["sma120"]) - 1.0) * 100.0 if not pd.isna(row["sma120"]) else 0.0
                    w60_bonus = 1.2 if (not pd.isna(row["wma60"]) and row["close"] < row["wma60"]) else 0.0
                    pen = -10.0 if row["rsi6"] > rsi_ob else 0.0
                    return sp_v - dist * 0.15 + w60_bonus + pen

                ranked_reinv = sorted(valid_codes, key=_reinv_score, reverse=True)[:reinv_top_n]
                reinv_total = cash - cur_equity * reinv_keep
                for target_c in ranked_reinv:
                    p_now = asset_data[target_c]["raw_close"][i]
                    part = reinv_total / len(ranked_reinv)
                    sh = (part / (1.0 + comm)) / p_now
                    lots[target_c].append(Lot(buy_date=dt_ts, shares=sh, cost_price=p_now, bucket="core"))
                    cash -= part
                    total_trades += 1

        # 5) 记录每日净值
        strat_val = cash + sum(sum(l.shares for l in lots[c]) * asset_data[c]["raw_close"][i] for c in valid_codes)
        bh_val = bh_cash + sum(bh_shares[c] * asset_data[c]["raw_close"][i] for c in valid_codes)
        strat_eq[i] = strat_val
        bh_eq[i] = bh_val
        if etf_qfq is not None:
            etf_eq[i] = initial_capital * (etf_qfq[i] / etf_qfq[0])
        else:
            etf_eq[i] = bh_val

    # 采样每周净值曲线（供前端轻量渲染高清净值对比图）
    curve = []
    step = rebal_step
    for idx in range(0, len(dates), step):
        curve.append(
            {
                "date": dates[idx],
                "strategy": round(float(strat_eq[idx] / initial_capital), 4),
                "buy_hold": round(float(bh_eq[idx] / initial_capital), 4),
                "dividend_etf": round(float(etf_eq[idx] / initial_capital), 4),
                "hs300": round(float(hs300_eq[idx] / initial_capital), 4),
            }
        )
    if curve[-1]["date"] != dates[-1]:
        curve.append(
            {
                "date": dates[-1],
                "strategy": round(float(strat_eq[-1] / initial_capital), 4),
                "buy_hold": round(float(bh_eq[-1] / initial_capital), 4),
                "dividend_etf": round(float(etf_eq[-1] / initial_capital), 4),
                "hs300": round(float(hs300_eq[-1] / initial_capital), 4),
            }
        )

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
        "metrics": {
            "strategy": _calc_perf_metrics(dates, strat_eq, sharpe_rf_annual),
            "buy_hold": _calc_perf_metrics(dates, bh_eq, sharpe_rf_annual),
            "dividend_etf": _calc_perf_metrics(dates, etf_eq, sharpe_rf_annual),
            "hs300": _calc_perf_metrics(dates, hs300_eq, sharpe_rf_annual),
        },
        "trading_stats": {
            "total_trades": total_trades,
            "swing_closed_trades": swing_closed,
            "swing_win_rate_pct": round((swing_wins / swing_closed * 100.0), 1) if swing_closed > 0 else 100.0,
            "total_net_dividend_rmb": round(total_div_received, 0),
            "total_div_tax_paid_rmb": round(total_div_tax_paid, 0),
            "tax_saved_vs_short_term_rmb": round(total_div_tax_saved_vs_short, 0),
        },
        "annual_dividends": annual_div_list,
        "equity_curve": curve,
        "recent_trades": trade_log[-25:],
    }
