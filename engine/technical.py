"""
多周期技术分析与信号共振决策引擎
完整融合：
  1. 用户自定义核心规则：
     - 买点锚定：120日均线（半年线）以下
     - RSI 极值分区：<10 严重超卖 / <20 超卖 / >80 超买 / >90 严重超买（同时提供同花顺默认RSI(6)捕捉极值与洪灏标准RSI(14)验证动量偏向）
     - MACD (12, 26, 9)：金叉买入、死叉卖出 + 柱体斜率提前预警（化解MACD滞后性）
  2. 洪灏《技术指标速查表》（图3）：
     - 哲学：价格是源头，不堆叠同质冗余指标，建立四类独立维度共振：
       ① 趋势 (Trend)：均线结构 + ADX(14) (<20无趋势/震荡, 20-25发展中, >25强趋势)
       ② 动量 (Momentum)：RSI(6 & 14) + MACD（严守警示：超买≠自动卖出，超卖≠自动买进）
       ③ 波幅 (Volatility)：ATR(14)（止损/分批步长/波动率头寸）+ 布林带(20,2) + 肯特纳通道(20,2ATR)（TTM挤压）
       ④ 价格基准与价格行为 (Price Action)：20日滚动VWAP + 阶段高低点结构（Higher Lows 止跌 vs Lower Lows 接飞刀）
  3. 洪灏《关键移动平均趋势信号》（图4）：
     - 7级均线阶梯：5EMA / 10EMA / 20EMA / 50SMA / 100SMA / (120SMA) / 200SMA / 250SMA（回归真实价值区）
     - 三大干净交叉：5EMA/20EMA（短期摆动）、10EMA/50SMA（中期趋势）、50SMA/200SMA（长期趋势金叉/死叉）
     - 跟随更高时间框架方向（同步计算周K全套指标，响应图2“至少按周K级别考虑”）
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.stock_pool import STRATEGY_CONFIG, AssetSpec


# ==============================================================================
# 核心指标计算（纯 pandas / numpy 向量化实现，零外部 TA 库依赖）
# ==============================================================================
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """为任意周期 OHLCV DataFrame（日K或周K）计算全套用户+洪灏四维技术指标。"""
    out = df.copy().reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["close"]).reset_index(drop=True)

    c = out["close"]
    h = out["high"]
    l = out["low"]
    v = out["volume"].fillna(0.0)

    # --- 洪灏 7 级均线阶梯 + 用户 120 日半年线 + 60 周线 ---
    out["ema5"] = c.ewm(span=5, adjust=False).mean()
    out["ema10"] = c.ewm(span=10, adjust=False).mean()
    out["ema20"] = c.ewm(span=20, adjust=False).mean()
    out["sma20"] = c.rolling(20, min_periods=10).mean()
    out["sma50"] = c.rolling(50, min_periods=20).mean()
    out["sma60"] = c.rolling(60, min_periods=25).mean()
    out["sma100"] = c.rolling(100, min_periods=40).mean()
    out["sma120"] = c.rolling(120, min_periods=50).mean()
    out["sma200"] = c.rolling(200, min_periods=80).mean()
    out["sma250"] = c.rolling(250, min_periods=100).mean()

    # --- 动量指标 1：RSI(6) [同花顺默认短周期] & RSI(14) [洪灏标准周期] ---
    def _wilder_rsi(series: pd.Series, period: int) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        # 处理连续全涨(avg_loss==0)或全跌(avg_gain==0)边界
        rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, rsi)
        rsi = np.where((avg_gain == 0) & (avg_loss > 0), 0.0, rsi)
        return pd.Series(rsi, index=series.index).fillna(50.0)

    out["rsi6"] = _wilder_rsi(c, STRATEGY_CONFIG["rsi_fast_period"])
    out["rsi14"] = _wilder_rsi(c, STRATEGY_CONFIG["rsi_std_period"])

    # --- 动量+趋势指标 2：MACD(12, 26, 9)（A股标准：柱状图 = 2*(DIF-DEA)） ---
    ema12 = c.ewm(span=STRATEGY_CONFIG["macd_fast"], adjust=False).mean()
    ema26 = c.ewm(span=STRATEGY_CONFIG["macd_slow"], adjust=False).mean()
    out["macd_dif"] = ema12 - ema26
    out["macd_dea"] = out["macd_dif"].ewm(span=STRATEGY_CONFIG["macd_signal"], adjust=False).mean()
    out["macd_hist"] = 2.0 * (out["macd_dif"] - out["macd_dea"])

    # 金叉/死叉逐根标记
    dif_prev = out["macd_dif"].shift(1)
    dea_prev = out["macd_dea"].shift(1)
    out["macd_golden_cross"] = (dif_prev <= dea_prev) & (out["macd_dif"] > out["macd_dea"])
    out["macd_death_cross"] = (dif_prev >= dea_prev) & (out["macd_dif"] < out["macd_dea"])

    # --- 波幅指标 1：ATR(14) ---
    prev_c = c.shift(1)
    tr = pd.concat(
        [
            (h - l).abs(),
            (h - prev_c).abs(),
            (l - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["tr"] = tr
    out["atr14"] = tr.ewm(alpha=1.0 / STRATEGY_CONFIG["atr_period"], adjust=False).mean()
    out["atr_pct"] = (out["atr14"] / c.replace(0, np.nan)) * 100.0

    # --- 趋势强度指标：ADX(14) + +DI / -DI ---
    up_move = h.diff()
    down_move = -l.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    period_adx = STRATEGY_CONFIG["adx_period"]
    atr_s = out["atr14"].replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=1.0 / period_adx, adjust=False).mean() / atr_s
    minus_di = 100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=1.0 / period_adx, adjust=False).mean() / atr_s
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    out["plus_di"] = plus_di.fillna(0.0)
    out["minus_di"] = minus_di.fillna(0.0)
    out["adx14"] = dx.ewm(alpha=1.0 / period_adx, adjust=False).mean().fillna(0.0)

    # --- 波幅与延展指标 2：布林带 (20, 2) ---
    bb_mid = out["sma20"]
    bb_std = c.rolling(STRATEGY_CONFIG["bb_period"], min_periods=10).std()
    out["bb_upper"] = bb_mid + STRATEGY_CONFIG["bb_std"] * bb_std
    out["bb_mid"] = bb_mid
    out["bb_lower"] = bb_mid - STRATEGY_CONFIG["bb_std"] * bb_std
    out["bb_bandwidth_pct"] = ((out["bb_upper"] - out["bb_lower"]) / bb_mid.replace(0, np.nan)) * 100.0
    out["bb_pct_b"] = (c - out["bb_lower"]) / (out["bb_upper"] - out["bb_lower"]).replace(0, np.nan)

    # --- 波幅与延展指标 3：肯特纳通道 (20 EMA, 2×ATR) & TTM Squeeze ---
    out["kc_upper"] = out["ema20"] + STRATEGY_CONFIG["kc_atr_mult"] * out["atr14"]
    out["kc_mid"] = out["ema20"]
    out["kc_lower"] = out["ema20"] - STRATEGY_CONFIG["kc_atr_mult"] * out["atr14"]
    out["ttm_squeeze"] = (out["bb_upper"] < out["kc_upper"]) & (out["bb_lower"] > out["kc_lower"])

    # --- 价格基准：20周期滚动 VWAP ---
    typical_price = (h + l + c) / 3.0
    pv = typical_price * v
    vwap_win = STRATEGY_CONFIG["vwap_window"]
    vol_sum = v.rolling(vwap_win, min_periods=5).sum().replace(0, np.nan)
    out["vwap20"] = pv.rolling(vwap_win, min_periods=5).sum() / vol_sum
    out["vwap20"] = out["vwap20"].fillna(out["ema20"])

    return out


def _classify_rsi_zone(rsi_val: float) -> Tuple[str, str]:
    """严格按用户自定义阈值分类 RSI 分区：10 / 20 / 80 / 90。"""
    if rsi_val < STRATEGY_CONFIG["rsi_severe_oversold"]:
        return "SEVERE_OVERSOLD", "严重超卖 (<10)"
    if rsi_val < STRATEGY_CONFIG["rsi_oversold"]:
        return "OVERSOLD", "超卖 (<20)"
    if rsi_val > STRATEGY_CONFIG["rsi_severe_overbought"]:
        return "SEVERE_OVERBOUGHT", "严重超买 (>90)"
    if rsi_val > STRATEGY_CONFIG["rsi_overbought"]:
        return "OVERBOUGHT", "超买 (>80)"
    if rsi_val >= 50.0:
        return "NEUTRAL_BULL", "中性偏强 (50-80)"
    return "NEUTRAL_BEAR", "中性偏弱 (20-50)"


def _analyze_price_action(df: pd.DataFrame) -> Dict[str, Any]:
    """洪灏图3第四维：价格行为结构（高低点抬升/止跌双底/空头下行/箱体震荡）。"""
    if len(df) < 40:
        return {"structure": "INSUFFICIENT", "label": "数据不足", "is_stabilizing": False, "is_uptrend": False}

    recent = df.tail(60).reset_index(drop=True)
    # 划分为前中后三段（每段20根K线）对比阶段高点与低点
    seg1 = recent.iloc[:20]
    seg2 = recent.iloc[20:40]
    seg3 = recent.iloc[40:]

    l1, l2, l3 = float(seg1["low"].min()), float(seg2["low"].min()), float(seg3["low"].min())
    h1, h2, h3 = float(seg1["high"].max()), float(seg2["high"].max()), float(seg3["high"].max())
    cur_c = float(recent["close"].iloc[-1])

    higher_lows = l3 > l2 * 0.995
    higher_highs = h3 > h2 * 1.005
    lower_lows = l3 < l2 * 0.99
    lower_highs = h3 < h2 * 0.995

    # 近60日最大波段涨幅（相对60日低点）与回撤（相对60日高点）
    low_60 = float(recent["low"].min())
    high_60 = float(recent["high"].max())
    gain_from_60d_low = ((cur_c / low_60) - 1.0) * 100.0 if low_60 > 0 else 0.0
    drawdown_from_60d_high = ((cur_c / high_60) - 1.0) * 100.0 if high_60 > 0 else 0.0

    # 120日波段空间（检验图2：个股20% / ETF 10% 波段阈值）
    r120 = df.tail(120)
    low_120 = float(r120["low"].min())
    high_120 = float(r120["high"].max())
    gain_from_120d_low = ((cur_c / low_120) - 1.0) * 100.0 if low_120 > 0 else 0.0
    drawdown_from_120d_high = ((cur_c / high_120) - 1.0) * 100.0 if high_120 > 0 else 0.0

    if higher_highs and higher_lows:
        struct, label = "HH_HL", "高点与低点不断推高（健康多头结构）"
        is_stab, is_up = True, True
    elif higher_lows and not lower_lows:
        struct, label = "STABILIZING_HL", "低点抬高止跌企稳（右侧修复结构）"
        is_stab, is_up = True, False
    elif lower_lows and lower_highs:
        struct, label = "LH_LL", "高点与低点同步下移（空头未止跌·警惕接飞刀）"
        is_stab, is_up = False, False
    elif abs(l3 - l2) / max(l2, 1e-6) <= 0.025 and cur_c > l3 * 1.02:
        struct, label = "DOUBLE_BOTTOM", "双底测试支撑有效（筑底结构）"
        is_stab, is_up = True, False
    else:
        struct, label = "RANGE_CONSOLIDATION", "区间箱体震荡整固"
        is_stab, is_up = True, False

    return {
        "structure": struct,
        "label": label,
        "is_stabilizing": is_stab,
        "is_uptrend": is_up,
        "gain_from_60d_low_pct": round(gain_from_60d_low, 2),
        "drawdown_from_60d_high_pct": round(drawdown_from_60d_high, 2),
        "gain_from_120d_low_pct": round(gain_from_120d_low, 2),
        "drawdown_from_120d_high_pct": round(drawdown_from_120d_high, 2),
        "low_120d": round(low_120, 3),
        "high_120d": round(high_120, 3),
    }


def _detect_cross_state(fast: pd.Series, slow: pd.Series, lookback: int = 5) -> Dict[str, Any]:
    """检测均线或MACD两条线的当前多空排列以及近期是否刚发生干净金叉/死叉。"""
    if len(fast) < lookback + 2 or pd.isna(fast.iloc[-1]) or pd.isna(slow.iloc[-1]):
        return {"bullish": False, "recent_golden": False, "recent_death": False, "label": "数据不足"}
    bullish = bool(fast.iloc[-1] > slow.iloc[-1])
    recent_golden = False
    recent_death = False
    for k in range(1, lookback + 1):
        idx = -k
        prev = idx - 1
        if pd.isna(fast.iloc[idx]) or pd.isna(slow.iloc[idx]) or pd.isna(fast.iloc[prev]) or pd.isna(slow.iloc[prev]):
            continue
        if fast.iloc[prev] <= slow.iloc[prev] and fast.iloc[idx] > slow.iloc[idx]:
            recent_golden = True
        if fast.iloc[prev] >= slow.iloc[prev] and fast.iloc[idx] < slow.iloc[idx]:
            recent_death = True

    if recent_golden:
        label = "近期金叉（看涨转折）"
    elif recent_death:
        label = "近期死叉（转弱警惕）"
    elif bullish:
        label = "多头排列"
    else:
        label = "空头排列"
    return {
        "bullish": bullish,
        "recent_golden": recent_golden,
        "recent_death": recent_death,
        "label": label,
    }


def _summarize_timeframe(ind_df: pd.DataFrame, tf_name: str) -> Dict[str, Any]:
    """提炼单一周期（日K或周K）的全部技术特征。"""
    if ind_df is None or len(ind_df) < 35:
        return {"available": False, "tf": tf_name}

    last = ind_df.iloc[-1]
    prev = ind_df.iloc[-2]
    c = float(last["close"])

    def _r(col: str, digits: int = 3) -> Optional[float]:
        val = last.get(col)
        return round(float(val), digits) if val is not None and not pd.isna(val) else None

    ma60 = _r("sma60")
    ma120 = _r("sma120")
    ma200 = _r("sma200")
    ma250 = _r("sma250")
    ma50 = _r("sma50")
    ma100 = _r("sma100")

    below_ma60 = bool(ma60 is not None and c < ma60)
    dist_ma60 = round((c / ma60 - 1.0) * 100.0, 2) if ma60 else None
    below_ma120 = bool(ma120 is not None and c < ma120)
    dist_ma120 = round((c / ma120 - 1.0) * 100.0, 2) if ma120 else None
    dist_ma250 = round((c / ma250 - 1.0) * 100.0, 2) if ma250 else None
    below_ma250 = bool(ma250 is not None and c < ma250)

    # 7级均线阶梯位置文案（洪灏图4 + 用户日120/周60买点锚）
    if tf_name == "weekly":
        if ma60 and c < ma60:
            ma_zone = "60周线之下 · 周K长线黄金买点区"
        elif ma50 and c < ma50:
            ma_zone = "50周线~60周线 · 逼近周K买点锚"
        elif _r("ema20") and c < _r("ema20"):
            ma_zone = "20周EMA~50周SMA · 周K中期回踩区"
        else:
            ma_zone = "60周线与20周线上方 · 周K多头格局"
    elif ma250 and c < ma250:
        ma_zone = "年线(250SMA)之下 · 回归真实价值深折区"
    elif ma200 and c < ma200:
        ma_zone = "200SMA~250SMA · 长期牛熊分界观察区"
    elif ma120 and c < ma120:
        ma_zone = "120日半年线之下 · 黄金安全垫潜伏区"
    elif ma100 and c < ma100:
        ma_zone = "100SMA~120SMA · 深度回调靠近买点"
    elif ma50 and c < ma50:
        ma_zone = "50SMA~100SMA · 中期回调观察区"
    elif _r("ema20") and c < _r("ema20"):
        ma_zone = "20EMA~50SMA · 长期上升趋势回档位"
    elif _r("ema5") and c >= _r("ema5"):
        ma_zone = "5EMA之上 · 极短期强动能多头区"
    else:
        ma_zone = "5EMA~20EMA · 短期趋势运行区"

    # RSI(6) 极值区 & 近15根K线超卖/超买记忆（衔接滞后的MACD金叉/死叉！）
    rsi6_val = float(last["rsi6"])
    rsi14_val = float(last["rsi14"])
    rsi6_code, rsi6_label = _classify_rsi_zone(rsi6_val)
    rsi14_code, rsi14_label = _classify_rsi_zone(rsi14_val)

    win_mem = 15 if tf_name == "daily" else 6
    rsi6_recent_min = float(ind_df["rsi6"].tail(win_mem).min())
    rsi6_recent_max = float(ind_df["rsi6"].tail(win_mem).max())
    rsi14_recent_min = float(ind_df["rsi14"].tail(win_mem).min())
    rsi14_recent_max = float(ind_df["rsi14"].tail(win_mem).max())

    # MACD 状态 + 柱体斜率
    dif = float(last["macd_dif"])
    dea = float(last["macd_dea"])
    hist = float(last["macd_hist"])
    hist_prev = float(prev["macd_hist"])
    hist_rising = hist > hist_prev
    macd_cross = _detect_cross_state(ind_df["macd_dif"], ind_df["macd_dea"], lookback=5 if tf_name == "daily" else 2)

    if macd_cross["recent_golden"]:
        macd_state = "GOLDEN_CROSS"
        macd_label = f"MACD金叉（{'零轴下修复' if dif < 0 else '零轴上加速'}）"
    elif macd_cross["recent_death"]:
        macd_state = "DEATH_CROSS"
        macd_label = f"MACD死叉（{'零轴上高位转弱' if dif > 0 else '零轴下走弱'}）"
    elif dif > dea:
        macd_state = "BULL_HOLD"
        macd_label = f"MACD多头（{'红柱放大' if hist_rising else '红柱缩短'}）"
    else:
        macd_state = "BEAR_HOLD"
        macd_label = f"MACD空头（{'绿柱缩短·底背离酝酿' if hist_rising else '绿柱放大'}）"

    # 洪灏三大均线交叉信号（图4）
    cross_5_20 = _detect_cross_state(ind_df["ema5"], ind_df["ema20"], lookback=5)
    cross_10_50 = _detect_cross_state(ind_df["ema10"], ind_df["sma50"], lookback=5)
    cross_50_200 = _detect_cross_state(ind_df["sma50"], ind_df["sma200"], lookback=10)

    # ADX(14) 趋势强度（图3标准：<20 无/弱趋势，20-25 发展中，>25 强趋势）
    adx_val = float(last["adx14"])
    plus_di = float(last["plus_di"])
    minus_di = float(last["minus_di"])
    adx_weak = STRATEGY_CONFIG["adx_weak_max"]
    adx_strong = STRATEGY_CONFIG["adx_strong_min"]
    if adx_val < adx_weak:
        adx_regime = "WEAK_RANGE"
        adx_label = f"ADX={adx_val:.1f} (<{adx_weak:.0f} 弱/无趋势 · 适合高抛低吸与超卖均值回归)"
    elif adx_val <= adx_strong:
        adx_regime = "DEVELOPING"
        adx_label = f"ADX={adx_val:.1f} ({adx_weak:.0f}-{adx_strong:.0f} 趋势发展中 · {'多头占优' if plus_di > minus_di else '空头占优'})"
    else:
        adx_regime = "STRONG_TREND"
        adx_label = f"ADX={adx_val:.1f} (>{adx_strong:.0f} 强趋势 · {'上升主升浪' if plus_di > minus_di else '强下跌趋势·防接飞刀'})"

    # 布林带 + 肯特纳通道 + ATR + VWAP
    bb_bw = _r("bb_bandwidth_pct", 2) or 0.0
    bb_pct_b = _r("bb_pct_b", 3) or 0.5
    ttm_sq = bool(last.get("ttm_squeeze", False))
    atr14 = _r("atr14", 3) or 0.0
    atr_pct = _r("atr_pct", 2) or 0.0
    vwap20 = _r("vwap20", 3) or c
    above_vwap = c >= vwap20

    price_action = _analyze_price_action(ind_df) if tf_name == "daily" else {}

    return {
        "available": True,
        "tf": tf_name,
        "date": str(last["date"]),
        "close": round(c, 3),
        "ma": {
            "ema5": _r("ema5"),
            "ema10": _r("ema10"),
            "ema20": _r("ema20"),
            "sma50": ma50,
            "sma60": ma60,
            "sma100": ma100,
            "sma120": ma120,
            "sma200": ma200,
            "sma250": ma250,
            "below_ma60": below_ma60,
            "dist_ma60_pct": dist_ma60,
            "below_ma120": below_ma120,
            "dist_ma120_pct": dist_ma120,
            "below_ma250": below_ma250,
            "dist_ma250_pct": dist_ma250,
            "ma_zone": ma_zone,
        },
        "ma_crosses": {
            "ema5_ema20": cross_5_20,
            "ema10_sma50": cross_10_50,
            "sma50_sma200": cross_50_200,
        },
        "rsi": {
            "rsi6": round(rsi6_val, 1),
            "rsi6_zone": rsi6_code,
            "rsi6_label": rsi6_label,
            "rsi6_recent_min": round(rsi6_recent_min, 1),
            "rsi6_recent_max": round(rsi6_recent_max, 1),
            "rsi14": round(rsi14_val, 1),
            "rsi14_zone": rsi14_code,
            "rsi14_label": rsi14_label,
            "rsi14_recent_min": round(rsi14_recent_min, 1),
            "rsi14_recent_max": round(rsi14_recent_max, 1),
            "honghao_bull_bias": rsi14_val >= STRATEGY_CONFIG["rsi_neutral"],
        },
        "macd": {
            "dif": round(dif, 4),
            "dea": round(dea, 4),
            "hist": round(hist, 4),
            "hist_rising": hist_rising,
            "state": macd_state,
            "label": macd_label,
            "recent_golden": macd_cross["recent_golden"],
            "recent_death": macd_cross["recent_death"],
            "above_zero": dif > 0,
        },
        "adx": {
            "adx14": round(adx_val, 1),
            "plus_di": round(plus_di, 1),
            "minus_di": round(minus_di, 1),
            "regime": adx_regime,
            "label": adx_label,
        },
        "volatility": {
            "atr14": atr14,
            "atr_pct": atr_pct,
            "bb_upper": _r("bb_upper"),
            "bb_mid": _r("bb_mid"),
            "bb_lower": _r("bb_lower"),
            "bb_bandwidth_pct": bb_bw,
            "bb_pct_b": bb_pct_b,
            "kc_upper": _r("kc_upper"),
            "kc_lower": _r("kc_lower"),
            "ttm_squeeze": ttm_sq,
        },
        "vwap": {
            "vwap20": vwap20,
            "above_vwap": above_vwap,
            "dist_vwap_pct": round((c / vwap20 - 1.0) * 100.0, 2) if vwap20 else 0.0,
        },
        "price_action": price_action,
    }


def synthesize_signal(
    asset: AssetSpec,
    daily_ind_df: pd.DataFrame,
    weekly_ind_df: pd.DataFrame,
    fundamental: Dict[str, Any],
    seesaw: Dict[str, Any],
) -> Dict[str, Any]:
    """
    综合四大引擎，输出最终可执行交易决策、洪灏四维共振审计与ATR仓位计划：
      1) 基本面与十年股债利差安全垫
      2) 大盘环境与银行跷跷板加成
      3) 日K + 周K 用户核心技术规则（MA120 / RSI 10-20-80-90 / MACD金叉死叉）
      4) 洪灏四维非重叠共振（趋势/动量/波幅/价格行为）+ 7级均线阶梯 + 图2波段空间纪律（20%/10%）
    """
    daily = _summarize_timeframe(daily_ind_df, "daily")
    weekly = _summarize_timeframe(weekly_ind_df, "weekly")

    # 债基 / 货币 ETF 单独处理
    if asset.asset_type == "cash_bond_etf":
        return {
            "daily": daily,
            "weekly": weekly,
            "honghao_resonance": {
                "buy_dims_aligned": 0,
                "sell_dims_aligned": 0,
                "dimensions": [],
                "summary": "低风险债券/货币ETF，用作防御底仓与红利波段止盈资金泊车池，不参与权益技术择时。",
            },
            "action_code": "BOND_PARK",
            "action_label": "资金泊车 / 防御底仓",
            "action_priority": 40,
            "composite_score": 82.0,
            "technical_score": 80.0,
            "buy_reasons": ["红利股达到≥20%波段止盈后，机动仓资金可暂时泊入本标的吃稳健票息，等待下次跌破120日线买点。"],
            "risk_warnings": [],
            "execution_plan": {
                "core_ratio_pct": 100,
                "swing_ratio_pct": 0,
                "swing_threshold_pct": asset.swing_threshold_pct,
                "staggered_buy_levels": [],
                "swing_trim_reference": None,
                "stop_reference": None,
            },
        }

    if not daily.get("available"):
        return {
            "daily": daily,
            "weekly": weekly,
            "honghao_resonance": {"buy_dims_aligned": 0, "sell_dims_aligned": 0, "dimensions": [], "summary": "K线数据不足"},
            "action_code": "HOLD_DIVIDEND",
            "action_label": "数据不足·观望",
            "action_priority": 10,
            "composite_score": 50.0,
            "technical_score": 50.0,
            "buy_reasons": [],
            "risk_warnings": ["历史K线不足"],
            "execution_plan": {},
        }

    c = daily["close"]
    ma = daily["ma"]
    rsi = daily["rsi"]
    macd = daily["macd"]
    adx = daily["adx"]
    vol = daily["volatility"]
    vwap = daily["vwap"]
    pa = daily["price_action"]
    crosses = daily["ma_crosses"]

    w_avail = weekly.get("available", False)
    w_ma = weekly.get("ma", {}) if w_avail else {}
    w_macd = weekly.get("macd", {}) if w_avail else {}
    w_rsi = weekly.get("rsi", {}) if w_avail else {}
    w_crosses = weekly.get("ma_crosses", {}) if w_avail else {}

    wma60 = w_ma.get("sma60") if w_avail else None
    below_wma60 = bool(w_avail and w_ma.get("below_ma60"))
    dist_wma60 = w_ma.get("dist_ma60_pct") if w_avail else None

    near_tol = STRATEGY_CONFIG["near_ma_tolerance_pct"]
    ob_ma120_dist = STRATEGY_CONFIG["overbought_ma120_dist_pct"]
    fund_min = STRATEGY_CONFIG["action_fund_score_min"]

    # ------------------------------------------------------------------
    # 洪灏四维非重叠共振评估（买入视角 & 卖出波段视角）
    # ------------------------------------------------------------------
    # 维度1：趋势与均线位置 (Trend — 融合用户120日线 + 60周线 + 洪灏250年线与ADX)
    below_ma120 = ma["below_ma120"]
    near_ma120 = (ma["dist_ma120_pct"] is not None and ma["dist_ma120_pct"] <= near_tol)
    near_wma60 = (dist_wma60 is not None and dist_wma60 <= near_tol)
    in_value_ma_zone = below_ma120 or below_wma60 or ma["below_ma250"]
    strong_downtrend_knife = (adx["regime"] == "STRONG_TREND" and adx["minus_di"] > adx["plus_di"] and not pa.get("is_stabilizing"))
    trend_buy_ok = (
        in_value_ma_zone
        and (not strong_downtrend_knife or crosses["ema5_ema20"]["bullish"])
    ) or ((near_ma120 or near_wma60) and crosses["ema5_ema20"]["recent_golden"])
    trend_sell_ok = (
        (not below_ma120 and not below_wma60 and (ma["dist_ma120_pct"] or 0) >= ob_ma120_dist)
        and (crosses["ema5_ema20"]["recent_death"] or (w_avail and not w_crosses.get("ema5_ema20", {}).get("bullish", True)))
    )

    # 维度2：动量 (Momentum — 用户 RSI 10/20/80/90 + MACD金叉/死叉 + 周K佐证)
    is_oversold_now = rsi["rsi6"] < STRATEGY_CONFIG["rsi_oversold"]
    is_severe_oversold_now = rsi["rsi6"] < STRATEGY_CONFIG["rsi_severe_oversold"]
    was_oversold_recently = rsi["rsi6_recent_min"] < STRATEGY_CONFIG["rsi_oversold"]
    is_overbought_now = rsi["rsi6"] > STRATEGY_CONFIG["rsi_overbought"]
    is_severe_overbought_now = rsi["rsi6"] > STRATEGY_CONFIG["rsi_severe_overbought"]
    was_overbought_recently = rsi["rsi6_recent_max"] > STRATEGY_CONFIG["rsi_overbought"]

    macd_buy_trigger = macd["recent_golden"] or (macd["state"] == "BEAR_HOLD" and macd["hist_rising"] and was_oversold_recently)
    macd_weekly_buy = bool(w_avail and (w_macd.get("recent_golden") or (w_macd.get("hist_rising") and w_macd.get("state") in ("BULL_HOLD", "GOLDEN_CROSS"))))
    macd_sell_trigger = macd["recent_death"] or (w_avail and w_macd.get("recent_death"))

    momentum_buy_ok = (
        (is_oversold_now or was_oversold_recently)
        and (macd["recent_golden"] or macd["hist_rising"] or macd_weekly_buy)
    ) or (macd["recent_golden"] and (below_ma120 or below_wma60))

    momentum_sell_ok = (
        (is_overbought_now or was_overbought_recently)
        and (macd_sell_trigger or (not macd["hist_rising"] and macd["above_zero"]))
    )

    # 维度3：波幅与通道位置 (Volatility — 布林带/肯特纳挤压/ATR延展)
    vol_buy_ok = (vol["bb_pct_b"] <= STRATEGY_CONFIG["bb_buy_pct_b"]) or vol["ttm_squeeze"]
    vol_sell_ok = (vol["bb_pct_b"] >= STRATEGY_CONFIG["bb_sell_pct_b"])

    # 维度4：价格基准与价格行为 (Price Benchmark & Action — VWAP + 高低点结构)
    price_buy_ok = (not vwap["above_vwap"] or abs(vwap["dist_vwap_pct"]) <= STRATEGY_CONFIG["vwap_buy_dist_pct"]) and pa.get("is_stabilizing", False)
    price_sell_ok = vwap["dist_vwap_pct"] >= STRATEGY_CONFIG["vwap_sell_dist_pct"] and pa.get("gain_from_120d_low_pct", 0.0) >= asset.swing_threshold_pct

    w60_str = f"；60周线({wma60}) {dist_wma60:+.1f}%{' [周K买点区]' if below_wma60 else ''}" if wma60 and dist_wma60 is not None else ""
    buy_dims = [
        {"dim": "趋势结构", "tool": "7级均线 + MA120 + 60周线 + ADX(14)", "buy_ok": trend_buy_ok, "sell_ok": trend_sell_ok,
         "detail": f"{ma['ma_zone']}{w60_str}；{adx['label']}"},
        {"dim": "动量拐点", "tool": "RSI(6/14) + 日周MACD", "buy_ok": momentum_buy_ok, "sell_ok": momentum_sell_ok,
         "detail": f"日RSI6={rsi['rsi6']}({rsi['rsi6_label']}) / RSI14={rsi['rsi14']}；{macd['label']}；周MACD={w_macd.get('label', 'N/A')}"},
        {"dim": "波幅通道", "tool": "ATR(14) + 布林带 + 肯特纳", "buy_ok": vol_buy_ok, "sell_ok": vol_sell_ok,
         "detail": f"ATR={vol['atr14']}({vol['atr_pct']}%)；布林%B={vol['bb_pct_b']:.2f}{' · TTM挤压蓄势' if vol['ttm_squeeze'] else ''}"},
        {"dim": "价格行为", "tool": "20日VWAP + 高低点结构", "buy_ok": price_buy_ok, "sell_ok": price_sell_ok,
         "detail": f"相对VWAP {vwap['dist_vwap_pct']:+.2f}%；{pa.get('label', '')}"},
    ]

    buy_resonance_cnt = sum(1 for d in buy_dims if d["buy_ok"])
    sell_resonance_cnt = sum(1 for d in buy_dims if d["sell_ok"])

    # ------------------------------------------------------------------
    # 技术面综合分（0–100，[经验值·待验证] 加减分细则，高分=买点吸引力强）
    # ------------------------------------------------------------------
    tech_score = 50.0
    # 日K 120日线买点加权
    if below_ma120:
        tech_score += min(16.0, 9.0 + abs(ma["dist_ma120_pct"] or 0.0) * 0.75)
    elif ma["dist_ma120_pct"] is not None:
        if ma["dist_ma120_pct"] <= near_tol:
            tech_score += 3.5
        elif ma["dist_ma120_pct"] >= 15.0:
            tech_score -= 12.0
        elif ma["dist_ma120_pct"] >= ob_ma120_dist:
            tech_score -= 6.0

    # 周K 60周线买点加权（用户核心补充规则 + 图2/图4周K高周期共振）
    if below_wma60:
        tech_score += min(14.0, 9.0 + abs(dist_wma60 or 0.0) * 0.5)
        if below_ma120:
            tech_score += 4.0  # 日120 + 周60 双周期破线共振奖励
    elif dist_wma60 is not None and dist_wma60 <= near_tol:
        tech_score += 3.0

    # 250年线真实价值区加权（洪灏图4）
    if ma["below_ma250"]:
        tech_score += 5.0

    # RSI 极值区加权（用户 10/20/80/90 规则）
    if is_severe_oversold_now:
        tech_score += 14.0
    elif is_oversold_now:
        tech_score += 10.0
    elif was_oversold_recently:
        tech_score += 5.0
    elif is_severe_overbought_now:
        tech_score -= 18.0
    elif is_overbought_now:
        tech_score -= 12.0

    # MACD 日K + 周K 信号加权
    if macd["recent_golden"]:
        tech_score += 10.0
    elif macd["state"] == "BULL_HOLD" and macd["hist_rising"]:
        tech_score += 4.0
    elif macd["recent_death"]:
        tech_score -= 10.0
    elif macd["state"] == "BEAR_HOLD" and not macd["hist_rising"]:
        tech_score -= 5.0

    if w_avail:
        if w_macd.get("recent_golden"):
            tech_score += 8.0
        elif w_macd.get("recent_death"):
            tech_score -= 8.0

    # 洪灏反接飞刀保护：ADX>25 强空头且高低点持续下移时，扣分提示别盲目重仓抄底
    if strong_downtrend_knife:
        tech_score -= 10.0

    # 洪灏四维共振奖励
    tech_score += (buy_resonance_cnt - 1.5) * 3.0
    tech_score = round(float(np.clip(tech_score, 5.0, 98.0)), 1)

    # 综合决策总分（严格执行用户权重：股债利差 45% + 央国企质量 22% [合计67%] > 技术面 23% + 跷跷板 10%）
    weights = STRATEGY_CONFIG["weights"]
    spread_score = float(fundamental.get("spread_score", fundamental.get("fundamental_score", 60.0)))
    quality_score = float(fundamental.get("quality_score", fundamental.get("fundamental_score", 60.0)))
    fund_score = float(fundamental.get("fundamental_score", 60.0))
    seesaw_bonus = float(seesaw.get("seesaw_bonus", 0.0))
    seesaw_score = round(float(np.clip(50.0 + seesaw_bonus * 2.5, 10.0, 95.0)), 1)

    composite_score = round(
        float(
            np.clip(
                spread_score * weights["dividend_bond_spread"]
                + quality_score * weights["enterprise_quality"]
                + tech_score * weights["technical_resonance"]
                + seesaw_score * weights["market_seesaw"],
                5.0,
                99.0,
            )
        ),
        1,
    )

    # ------------------------------------------------------------------
    # 可执行交易动作分类（股债利差门槛一票否决 + 图2波段门槛 + 保留底仓）
    # ------------------------------------------------------------------
    cur_spread = float(fundamental.get("effective_spread", fundamental.get("current_spread", 0.0)))
    raw_spread = float(fundamental.get("current_spread", 0.0))
    gain_120d = float(pa.get("gain_from_120d_low_pct", 0.0))
    swing_th = float(asset.swing_threshold_pct)  # ETF 10%, 个股 20%

    buy_reasons: List[str] = []
    risk_warnings: List[str] = []

    if cur_spread >= STRATEGY_CONFIG["spread_excellent"]:
        buy_reasons.append(f"十年股债利差安全垫极厚（核心权重45%）：当前股息率 {fundamental['current_div_yield']:.2f}% − 10Y国债 {fundamental['current_cgb_10y']:.2f}% = +{raw_spread:.2f}%（10年均息 {fundamental['div_yield_10y_avg']:.2f}%，利差分位 {fundamental['spread_10y_percentile']:.0f}%）。")
    elif cur_spread >= STRATEGY_CONFIG["spread_good"]:
        buy_reasons.append(f"股债利差安全垫扎实（核心权重45%）：当前利差 +{raw_spread:.2f}%，10年均息 {fundamental['div_yield_10y_avg']:.2f}%（有效安全垫 +{cur_spread:.2f}%）。")
    else:
        risk_warnings.append(f"股债利差偏薄（有效利差仅 +{cur_spread:.2f}%），红利股第一性原理不达标，即使技术回调也不急于出手。")

    if below_wma60 and below_ma120:
        buy_reasons.append(
            f"日周双周期价值共振：股价同时位于周K 60周线（{wma60}）下方 {abs(dist_wma60):.1f}% 与日K 120日线（{ma['sma120']}）下方 {abs(ma['dist_ma120_pct']):.1f}%，长线买点极具吸引力！"
        )
    elif below_wma60:
        buy_reasons.append(f"股价位于周K 60周线（{wma60}）下方 {abs(dist_wma60):.1f}%，属于中长线周K级别优质买点区。")
    elif below_ma120:
        buy_reasons.append(f"股价位于 120日半年线（{ma['sma120']}）下方 {abs(ma['dist_ma120_pct']):.1f}%，满足日K核心买点位置要求。")

    if ma["below_ma250"]:
        buy_reasons.append(f"股价跌入洪灏250日年线（{ma['sma250']}）真实价值区，长线赔率极佳。")
    if is_severe_oversold_now:
        buy_reasons.append(f"日K RSI(6)={rsi['rsi6']} 触发「严重超卖 (<10)」极值！")
    elif is_oversold_now:
        buy_reasons.append(f"日K RSI(6)={rsi['rsi6']} 触发「超卖 (<20)」区域。")
    elif was_oversold_recently:
        buy_reasons.append(f"近15日 RSI(6) 曾探底至 {rsi['rsi6_recent_min']}（超卖洗盘后企稳）。")

    if macd["recent_golden"]:
        buy_reasons.append(f"日K 触发 {macd['label']}，右侧动量确认。")
    if w_avail and w_macd.get("recent_golden"):
        buy_reasons.append("周K 同步出现 MACD 金叉，符合「按周K级别决策」高胜率共振！")
    if seesaw_bonus >= 8.0:
        buy_reasons.append(f"大盘跷跷板加成：{seesaw['seesaw_signal']}（近60日与创业板相关性 {seesaw['corr_60d_cyb']}）。")

    # 风险提示（融合洪灏与图2纪律）
    if strong_downtrend_knife:
        risk_warnings.append(f"洪灏警示：ADX={adx['adx14']} (>{STRATEGY_CONFIG['adx_strong_min']:.0f} 强下跌趋势) 且高低点下移，严防左侧盲目接飞刀，必须分批或等MACD金叉确认！")
    if is_severe_overbought_now:
        risk_warnings.append(f"日K RSI(6)={rsi['rsi6']} 触发「严重超买 (>90)」，严禁追高！")
    elif is_overbought_now:
        risk_warnings.append(f"日K RSI(6)={rsi['rsi6']} 触发「超买 (>80)」，注意短期回撤风险。")
    if macd["recent_death"]:
        risk_warnings.append(f"日K 触发 {macd['label']}，短线动量衰减。")
    if w_avail and w_macd.get("recent_death"):
        risk_warnings.append("周K 触发 MACD 死叉，更高时间框架转弱，若波段空间达标可做差价减持机动仓。")
    if asset.policy_grade == "C":
        risk_warnings.append(f"分红政策提示：{asset.policy_note}（无硬性三年比例承诺，需重点跟踪年报分红变动）。")
    if fundamental.get("special_dividend_spike"):
        risk_warnings.append(
            f"多年股息率校验（图2第8节）：当前TTM股息率 {fundamental['current_div_yield']:.2f}% 显著高于近10年均息 "
            f"{fundamental['div_yield_10y_avg']:.2f}%（含阶段性高额/特别分红），切勿仅凭单年股息率决策！"
        )

    # 决策树（兼顾右侧共振买点、左侧极度超卖、60周线/250年线价值安全垫、波段差价止盈、禁追高、核心持有吃息）
    if (
        cur_spread >= STRATEGY_CONFIG["spread_min_pass"]
        and fund_score >= fund_min
        and (below_ma120 or near_ma120 or below_wma60)
        and (macd["recent_golden"] or (w_avail and w_macd.get("recent_golden")) or (crosses["ema5_ema20"]["recent_golden"] and macd["hist_rising"]))
        and buy_resonance_cnt >= 3
        and not is_overbought_now
    ):
        action_code = "STRONG_BUY"
        action_label = "黄金共振买点（建议建仓/加仓）"
        action_priority = 95
    elif (
        cur_spread >= STRATEGY_CONFIG["spread_good"]
        and fund_score >= fund_min
        and (below_ma120 or below_wma60)
        and (is_severe_oversold_now or is_oversold_now)
    ):
        action_code = "LEFT_ACCUMULATE"
        action_label = "左侧超卖安全垫（RSI超卖·按ATR分批低吸）"
        action_priority = 88
    elif (
        cur_spread >= STRATEGY_CONFIG["spread_good"]
        and fund_score >= fund_min
        and below_wma60
        and below_ma120
    ):
        action_code = "LEFT_ACCUMULATE"
        action_label = "60周线+半年线双破价值区（按ATR分批低吸）"
        action_priority = 86
    elif (
        cur_spread >= STRATEGY_CONFIG["spread_good"]
        and fund_score >= fund_min
        and below_wma60
    ):
        action_code = "LEFT_ACCUMULATE"
        action_label = "60周线下方优质买点（按ATR分批低吸）"
        action_priority = 84
    elif (
        cur_spread >= STRATEGY_CONFIG["spread_good"]
        and fund_score >= fund_min
        and below_ma120
        and ma["below_ma250"]
        and buy_resonance_cnt >= 2
    ):
        action_code = "LEFT_ACCUMULATE"
        action_label = "年线真实价值区（跌破MA250·按ATR分批低吸）"
        action_priority = 82
    elif (
        gain_120d >= swing_th
        and (is_overbought_now or was_overbought_recently)
        and (macd_sell_trigger or is_severe_overbought_now or sell_resonance_cnt >= 3)
    ):
        action_code = "SWING_TRIM"
        action_label = f"波段止盈做差价（保留{int(asset.core_ratio*100)}%底仓）"
        action_priority = 80
        risk_warnings.append(
            f"近120日低点以来波段空间已达 +{gain_120d:.1f}%（≥图2实操阈值 {swing_th:.0f}%），"
            f"可仅减持机动波段仓（{int((1-asset.core_ratio)*100)}%），切记核查FIFO持有期避免20%短期红利税！"
        )
    elif is_severe_overbought_now or (is_overbought_now and not below_ma120 and not below_wma60 and (ma["dist_ma120_pct"] or 0) > ob_ma120_dist):
        action_code = "AVOID_OVERBOUGHT"
        action_label = "超买禁追区（持底仓观望）"
        action_priority = 30
        if gain_120d < swing_th:
            risk_warnings.append(
                f"当前虽超买，但120日波段空间 +{gain_120d:.1f}% 未达图2阈值（{swing_th:.0f}%），通常不必折腾，管住手不追高即可。"
            )
    elif (below_ma120 or below_wma60) and cur_spread >= STRATEGY_CONFIG["spread_min_pass"] and fund_score >= fund_min:
        action_code = "WATCH_PULLBACK"
        action_label = "60周线/半年线下潜伏观察（等RSI<20或MACD金叉）"
        action_priority = 70
    else:
        action_code = "HOLD_DIVIDEND"
        action_label = "核心持有吃息（波段不足不折腾）"
        action_priority = 50

    # ATR 动态执行价格带（洪灏图3：ATR 用于设定止损、分批加仓网格与波段目标；倍数读取 STRATEGY_CONFIG）
    atr = vol["atr14"] if vol["atr14"] > 0 else c * STRATEGY_CONFIG["atr_fallback_pct"]
    anchors = [c]
    if ma["sma120"]:
        anchors.append(ma["sma120"])
    if wma60:
        anchors.append(wma60)
    buy_anchor = min(anchors)
    step2 = STRATEGY_CONFIG["atr_stagger_step2_mult"]
    step3 = STRATEGY_CONFIG["atr_stagger_step3_mult"]
    staggered_buys = [
        {"tier": "第1批（建底仓40%）", "price": round(buy_anchor, 2), "note": "贴近或低于120日线 / 60周线"},
        {"tier": "第2批（超卖加仓30%）", "price": round(max(0.01, buy_anchor - step2 * atr), 2), "note": f"回撤 {step2:.1f}×ATR 区间"},
        {"tier": "第3批（极端加仓30%）", "price": round(max(0.01, buy_anchor - step3 * atr), 2), "note": f"回撤 {step3:.1f}×ATR / 靠近年线价值区"},
    ]
    swing_target = round(c * (1.0 + max(swing_th / 100.0, (STRATEGY_CONFIG["atr_target_mult"] * atr / c))), 2)
    stop_ref = round(max(0.01, c - STRATEGY_CONFIG["atr_stop_mult"] * atr), 2)

    return {
        "daily": daily,
        "weekly": weekly,
        "honghao_resonance": {
            "buy_dims_aligned": buy_resonance_cnt,
            "sell_dims_aligned": sell_resonance_cnt,
            "dimensions": buy_dims,
            "summary": (
                f"买点共振 {buy_resonance_cnt}/4 维，止盈共振 {sell_resonance_cnt}/4 维；"
                f"价格行为：{pa.get('label', '')}；"
                f"更高时间框架(周K) MACD：{w_macd.get('label', 'N/A')}。"
            ),
        },
        "action_code": action_code,
        "action_label": action_label,
        "action_priority": action_priority,
        "composite_score": composite_score,
        "technical_score": tech_score,
        "score_components": {
            "spread_score": spread_score,
            "quality_score": quality_score,
            "tech_score": tech_score,
            "seesaw_score": seesaw_score,
            "weights": weights,
        },
        "buy_reasons": buy_reasons,
        "risk_warnings": risk_warnings,
        "execution_plan": {
            "core_ratio_pct": int(round(asset.core_ratio * 100)),
            "swing_ratio_pct": int(round((1.0 - asset.core_ratio) * 100)),
            "swing_threshold_pct": swing_th,
            "gain_from_120d_low_pct": round(gain_120d, 1),
            "staggered_buy_levels": staggered_buys,
            "swing_trim_reference": swing_target,
            "stop_reference": stop_ref,
        },
    }
