"""
大盘宏观环境与「银行/红利 vs 大盘跷跷板」逆向关系分析引擎
严格落实用户补充逻辑：
  - 结合大盘（上证指数、沪深300、创业板指）趋势与风险偏好
  - 重点量化监测银行股（工商银行、招商银行）及红利板块与大盘/成长风格的负相关跷跷板效应：
      * 当大盘/成长强势（Risk-On）虹吸资金导致银行/红利回调至 MA120 以下 -> 逆向黄金潜伏机会
      * 当大盘走弱（Risk-Off）避险资金涌入导致银行/红利逆势大涨且超买 -> 波段止盈做差价窗口（保留底仓）
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from config.stock_pool import BENCHMARKS, STRATEGY_CONFIG, AssetSpec


def _calc_rsi_simple(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def analyze_broad_market(klines_qfq: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """评估上证指数、沪深300、创业板指当前趋势与市场风格（Risk-On / Risk-Off / 震荡）。"""
    indices_info: Dict[str, Any] = {}
    for code, meta in BENCHMARKS.items():
        df = klines_qfq.get(code)
        if df is None or len(df) < 130:
            continue
        c = df["close"].astype(float)
        cur = float(c.iloc[-1])
        ma_anchor = STRATEGY_CONFIG["ma_buy_anchor"]
        ma20 = float(c.rolling(20).mean().iloc[-1])
        ma50 = float(c.rolling(50).mean().iloc[-1])
        ma120 = float(c.rolling(ma_anchor).mean().iloc[-1])
        ma200 = float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else ma120
        ret_5d = (cur / float(c.iloc[-6]) - 1.0) * 100.0 if len(c) >= 6 else 0.0
        ret_20d = (cur / float(c.iloc[-21]) - 1.0) * 100.0 if len(c) >= 21 else 0.0
        ret_60d = (cur / float(c.iloc[-61]) - 1.0) * 100.0 if len(c) >= 61 else 0.0
        rsi6 = float(_calc_rsi_simple(c, STRATEGY_CONFIG["rsi_fast_period"]).iloc[-1])
        rsi14 = float(_calc_rsi_simple(c, STRATEGY_CONFIG["rsi_std_period"]).iloc[-1])

        if cur > ma20 and cur > ma120 and ret_20d > 2.0:
            trend = "强势多头"
        elif cur < ma20 and cur < ma120 and ret_20d < -2.0:
            trend = "弱势空头"
        elif cur > ma120:
            trend = "半年线上震荡偏强"
        else:
            trend = "半年线下震荡筑底"

        indices_info[code] = {
            "code": code,
            "name": meta["name"],
            "date": str(df["date"].iloc[-1]),
            "close": round(cur, 2),
            "ma20": round(ma20, 2),
            "ma50": round(ma50, 2),
            "ma120": round(ma120, 2),
            "ma200": round(ma200, 2),
            "above_ma120": cur >= ma120,
            "dist_ma120_pct": round((cur / ma120 - 1.0) * 100.0, 2),
            "ret_5d": round(ret_5d, 2),
            "ret_20d": round(ret_20d, 2),
            "ret_60d": round(ret_60d, 2),
            "rsi6": round(rsi6, 1),
            "rsi14": round(rsi14, 1),
            "trend": trend,
        }

    # 综合大盘风格判断（结合创业板成长风险偏好 vs 沪深300/上证）[经验值·待验证]
    cyb = indices_info.get("399006", {})
    hs300 = indices_info.get("000300", {})
    sh = indices_info.get("000001", {})

    cyb_r20 = cyb.get("ret_20d", 0.0)
    hs_r20 = hs300.get("ret_20d", 0.0)
    cyb_above120 = cyb.get("above_ma120", False)
    hs_above120 = hs300.get("above_ma120", False)

    if (cyb_r20 >= 3.0 and cyb_above120) or (hs_r20 >= 3.0 and cyb_r20 > 1.5):
        regime = "RISK_ON_GROWTH"
        regime_label = "进攻/成长主导（Risk-On）"
        regime_note = (
            "大盘与成长风格风险偏好较高，市场资金容易虹吸离开防御性红利/银行板块。"
            "银行回调时需先确认盈利、资产质量与估值。"
        )
    elif (hs_r20 <= -2.5 and not hs_above120) or (cyb_r20 <= -4.0):
        regime = "RISK_OFF_DEFENSIVE"
        regime_label = "避险/防御主导（Risk-Off）"
        regime_note = (
            "大盘与成长风格承压。"
            "银行与红利资产也可能同步下跌，需复核相关性及实际持仓成本。"
        )
    else:
        regime = "OSCILLATION_NEUTRAL"
        regime_label = "存量震荡轮动（Neutral）"
        regime_note = (
            "大盘处于结构性震荡区间，红利与成长交替轮动。"
            "同步检查分红覆盖与持仓成本，避免把短期波动视作确定机会。"
        )

    return {
        "as_of": sh.get("date") or hs300.get("date") or "",
        "regime": regime,
        "regime_label": regime_label,
        "regime_note": regime_note,
        "indices": indices_info,
    }


def analyze_stock_seesaw(
    asset: AssetSpec,
    stock_df: pd.DataFrame,
    klines_qfq: Dict[str, pd.DataFrame],
    market_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    计算单只标的（重点关注银行股与红利ETF）与上证指数/沪深300/创业板指的：
      - 60日/120日/250日滚动日收益率相关性
      - 大盘显著波动日（|日涨跌| >= seesaw_sig_move_pct）中的「逆向走势比例」与「大盘下跌日跑赢胜率」
      - 近60日相对强弱变化（RS_20d / RS_60d）
      - 银行/防御跷跷板择时加成信号
    """
    if stock_df is None or len(stock_df) < 80:
        return {
            "corr_60d_cyb": None,
            "corr_120d_cyb": None,
            "corr_60d_hs300": None,
            "corr_60d_sh": None,
            "inverse_move_rate_cyb": None,
            "down_market_outperform_rate": None,
            "excess_ret_20d_vs_hs300": None,
            "seesaw_character": "数据不足",
            "seesaw_signal": "中性",
            "seesaw_bonus": 0.0,
            "rolling_corr_history": [],
        }

    s = stock_df[["date", "close"]].copy()
    s["ret_s"] = s["close"].pct_change()

    w_short = STRATEGY_CONFIG["seesaw_corr_window"]
    w_mid = STRATEGY_CONFIG["seesaw_corr_mid_window"]
    w_long = STRATEGY_CONFIG["seesaw_corr_long_window"]
    sig_move_th = STRATEGY_CONFIG["seesaw_sig_move_pct"]
    down_day_th = STRATEGY_CONFIG["seesaw_down_day_pct"]

    def _pair_stats(bench_code: str) -> Dict[str, Any]:
        bdf = klines_qfq.get(bench_code)
        if bdf is None or bdf.empty:
            return {"c60": None, "c120": None, "c250": None, "inv_rate": None, "down_win": None, "ex20": None, "hist": []}
        b = bdf[["date", "close"]].copy()
        b["ret_b"] = b["close"].pct_change()
        m = pd.merge(s, b, on="date", suffixes=("_s", "_b")).dropna().reset_index(drop=True)
        if len(m) < w_short + 5:
            return {"c60": None, "c120": None, "c250": None, "inv_rate": None, "down_win": None, "ex20": None, "hist": []}

        c60 = float(m["ret_s"].tail(w_short).corr(m["ret_b"].tail(w_short)))
        c120 = float(m["ret_s"].tail(w_mid).corr(m["ret_b"].tail(w_mid))) if len(m) >= w_mid else c60
        c250 = float(m["ret_s"].tail(w_long).corr(m["ret_b"].tail(w_long))) if len(m) >= w_long else c120

        # 最近一年交易日中，大盘波动 >= sig_move_th 的交易日里的逆向走势占比
        recent = m.tail(w_long)
        sig_days = recent[recent["ret_b"].abs() >= sig_move_th]
        if len(sig_days) >= 10:
            inv_rate = float(((sig_days["ret_s"] * sig_days["ret_b"]) < 0).mean() * 100.0)
        else:
            inv_rate = float(((recent["ret_s"] * recent["ret_b"]) < 0).mean() * 100.0)

        # 大盘下跌日（ret_b <= down_day_th）时，个股跑赢大盘（甚至逆势上涨）的概率
        down_days = recent[recent["ret_b"] <= down_day_th]
        if len(down_days) >= 5:
            down_win = float((down_days["ret_s"] > down_days["ret_b"]).mean() * 100.0)
            down_pos = float((down_days["ret_s"] > 0).mean() * 100.0)
        else:
            down_win, down_pos = 50.0, 40.0

        # 20日超额收益
        ex20 = (
            (float(m["close_s"].iloc[-1]) / float(m["close_s"].iloc[-21]) - 1.0)
            - (float(m["close_b"].iloc[-1]) / float(m["close_b"].iloc[-21]) - 1.0)
        ) * 100.0

        # 滚动60日相关性历史（按月采样，保留最近4年=48个月用于展示银行与大盘跷跷板曲线）
        m["roll_corr_60"] = m["ret_s"].rolling(w_short).corr(m["ret_b"])
        m["ym"] = m["date"].str[:7]
        hist_df = m.dropna(subset=["roll_corr_60"]).groupby("ym", as_index=False).last().tail(48)
        hist = [{"date": str(r["date"]), "corr": round(float(r["roll_corr_60"]), 3)} for _, r in hist_df.iterrows()]

        return {
            "c60": round(c60, 3),
            "c120": round(c120, 3),
            "c250": round(c250, 3),
            "inv_rate": round(inv_rate, 1),
            "down_win": round(down_win, 1),
            "down_pos": round(down_pos, 1),
            "ex20": round(ex20, 2),
            "hist": hist,
        }

    cyb_st = _pair_stats("399006")   # 创业板指最能代表高风险偏好/成长风格，与银行跷跷板最明显
    hs_st = _pair_stats("000300")    # 沪深300
    sh_st = _pair_stats("000001")    # 上证指数

    c60_cyb = cyb_st["c60"] if cyb_st["c60"] is not None else 0.0
    c120_cyb = cyb_st["c120"] if cyb_st["c120"] is not None else 0.0
    c60_hs = hs_st["c60"] if hs_st["c60"] is not None else 0.0
    inv_cyb = cyb_st["inv_rate"] if cyb_st["inv_rate"] is not None else 45.0
    down_win_cyb = cyb_st["down_win"] if cyb_st["down_win"] is not None else 50.0
    down_pos_cyb = cyb_st.get("down_pos", 40.0)
    ex20_hs = hs_st["ex20"] if hs_st["ex20"] is not None else 0.0

    # 判定跷跷板属性
    neg_th = STRATEGY_CONFIG["seesaw_neg_threshold"]
    if asset.is_bank or (c60_cyb <= neg_th or c120_cyb <= neg_th or inv_cyb >= 52.0):
        if c60_cyb <= neg_th or inv_cyb >= 55.0:
            character = "强逆向跷跷板（大盘涨我跌/大盘跌我抗）"
        elif c60_cyb <= abs(neg_th) or asset.is_bank:
            character = "经典防御跷跷板（低相关/逆周期对冲）"
        else:
            character = "弱防御跷跷板（风格轮动特征）"
    elif c60_hs >= 0.55:
        character = "顺大盘蓝筹联动"
    else:
        character = "独立基本面低相关"

    # 计算当前股票相对 MA120 位置，结合大盘风格给出跷跷板加成信号
    c_series = stock_df["close"].astype(float)
    cur_p = float(c_series.iloc[-1])
    ma_anchor = STRATEGY_CONFIG["ma_buy_anchor"]
    ma120 = float(c_series.rolling(ma_anchor).mean().iloc[-1]) if len(c_series) >= ma_anchor else cur_p
    below_ma120 = cur_p < ma120
    ret_20d_stock = (cur_p / float(c_series.iloc[-21]) - 1.0) * 100.0 if len(c_series) >= 21 else 0.0

    regime = market_summary.get("regime", "OSCILLATION_NEUTRAL")
    seesaw_bonus = 0.0
    seesaw_signal = "中性观察"

    if asset.asset_type == "cash_bond_etf":
        seesaw_signal = "避险底仓/流动性泊车"
    elif asset.is_bank and (c60_cyb >= 0 or c120_cyb >= 0):
        seesaw_signal = "负相关未获双窗口支持，暂停银行防御加分"
    elif (asset.is_bank or c60_cyb <= 0.10 or inv_cyb >= 50.0):
        if regime == "RISK_ON_GROWTH" and (below_ma120 or ret_20d_stock < -2.0):
            seesaw_bonus = 14.0 if asset.is_bank else 10.0
            seesaw_signal = "成长走强，防御标的回调，原因待核查"
        elif regime == "RISK_OFF_DEFENSIVE" and ret_20d_stock > 6.0:
            seesaw_bonus = -10.0 if asset.is_bank else -7.0
            seesaw_signal = "避险抱团冲高（大盘弱势推升防御溢价，警惕追高/关注波段止盈）"
        elif regime == "RISK_OFF_DEFENSIVE" and below_ma120:
            seesaw_bonus = 6.0
            seesaw_signal = "弱市防御安全垫（大盘偏弱但股价仍在半年线下，抗跌配置价值高）"
        elif ex20_hs < -4.0 and below_ma120:
            seesaw_bonus = 8.0
            seesaw_signal = "风格落后补涨/低吸观察（跑输大盘且跌破半年线）"
        elif ex20_hs > 8.0:
            seesaw_bonus = -6.0
            seesaw_signal = "短期显著跑赢大盘（持有底仓吃息，不追高）"
        else:
            seesaw_signal = "历史相关观察（与大盘维持低/负相关）"
    else:
        if ex20_hs < -5.0 and below_ma120:
            seesaw_bonus = 5.0
            seesaw_signal = "相对大盘超跌（关注半年线下基本面错杀）"
        elif ex20_hs > 10.0:
            seesaw_bonus = -5.0
            seesaw_signal = "阶段涨幅领先大盘（注意控制追高节奏）"

    return {
        "corr_60d_cyb": c60_cyb,
        "corr_120d_cyb": c120_cyb,
        "corr_250d_cyb": cyb_st["c250"],
        "corr_60d_hs300": c60_hs,
        "corr_60d_sh": sh_st["c60"],
        "inverse_move_rate_cyb": inv_cyb,
        "down_market_outperform_rate": down_win_cyb,
        "down_market_positive_rate": down_pos_cyb,
        "excess_ret_20d_vs_hs300": ex20_hs,
        "seesaw_character": character,
        "seesaw_signal": seesaw_signal,
        "seesaw_bonus": seesaw_bonus,
        "rolling_corr_history": cyb_st["hist"],
    }
