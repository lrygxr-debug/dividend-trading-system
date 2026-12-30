"""
V2.0 极简趋势与波动率引擎

经独立消融实验与跨 33 股截面 IC 实证确认：
  - RSI(6/14)、MACD、布林带、肯特纳、VWAP、ADX 及「跌破120日/60周线买入」均无正期望超额收益；
  - 60 日年化低波动率（vol_60d）是全库最稳健的 1 年期前瞻因子（IC = -0.122）；
  - 250 日年线（sma250）用于 TrapGuard 价值陷阱退出时的趋势破坏确认。

因此本模块彻底清除噪音择时评分，仅保留：
  1. vol_60d（60日年化波动率）— 参与 V2.0 波动率倒数定权；
  2. sma250（250日年线）— 参与 TrapGuard 硬退出阀确认；
  3. sma120 / wma60 / atr14 / drawdown_250d — 仅作客观图表与风险观察，不参与买卖打分。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from config.stock_pool import STRATEGY_CONFIG


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """计算 V2.0 所需的极简趋势与波动率特征（要求输入为正值因果或等比复权序列）。"""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy().reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["close"]).reset_index(drop=True)

    c = out["close"]
    h = out["high"]
    l = out["low"]
    td_yr = STRATEGY_CONFIG["trading_days_per_year"]
    vol_win = STRATEGY_CONFIG["vol_window_days"]

    out["sma60"] = c.rolling(60, min_periods=25).mean()
    out["sma120"] = c.rolling(120, min_periods=50).mean()
    out["sma250"] = c.rolling(250, min_periods=100).mean()

    ret = c.pct_change()
    out["vol_60d"] = ret.rolling(vol_win, min_periods=20).std() * np.sqrt(float(td_yr))

    prev_c = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    out["atr_pct"] = (out["atr14"] / c.replace(0, np.nan)) * 100.0

    roll_hi_250 = h.rolling(250, min_periods=40).max()
    out["drawdown_250d_pct"] = (c / roll_hi_250.replace(0, np.nan) - 1.0) * 100.0
    return out


def summarize_trend_vol(daily_ind: pd.DataFrame, weekly_ind: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """提取最新交易日的 250 日年线状态、60 日年化波动率及纯观察参考指标。"""
    if daily_ind is None or len(daily_ind) < 30:
        return {
            "available": False,
            "close": None,
            "sma250": None,
            "below_sma250": False,
            "dist_sma250_pct": None,
            "sma120_obs": None,
            "dist_sma120_obs_pct": None,
            "wma60_obs": None,
            "dist_wma60_obs_pct": None,
            "vol_60d_annual": STRATEGY_CONFIG["vol_fallback_annual"],
            "vol_60d_pct": round(STRATEGY_CONFIG["vol_fallback_annual"] * 100.0, 2),
            "atr_pct": None,
            "drawdown_250d_pct": None,
        }

    last = daily_ind.iloc[-1]
    c = float(last["close"])

    def _f(val: Any, digits: int = 3) -> Optional[float]:
        if val is None or pd.isna(val) or not np.isfinite(float(val)):
            return None
        return round(float(val), digits)

    sma250 = _f(last.get("sma250"), 3)
    sma120 = _f(last.get("sma120"), 3)
    below_250 = bool(sma250 is not None and c < sma250)
    dist_250 = round((c / sma250 - 1.0) * 100.0, 2) if sma250 else None
    dist_120 = round((c / sma120 - 1.0) * 100.0, 2) if sma120 else None

    wma60 = None
    dist_w60 = None
    if weekly_ind is not None and len(weekly_ind) >= 30:
        wlast = weekly_ind.iloc[-1]
        wma60 = _f(wlast.get("sma60"), 3)
        if wma60:
            dist_w60 = round((float(wlast["close"]) / wma60 - 1.0) * 100.0, 2)

    raw_vol = last.get("vol_60d")
    vol_ann = float(raw_vol) if raw_vol is not None and not pd.isna(raw_vol) and float(raw_vol) > 0 else STRATEGY_CONFIG["vol_fallback_annual"]

    return {
        "available": True,
        "date": str(last["date"]),
        "close": round(c, 3),
        "sma250": sma250,
        "below_sma250": below_250,
        "dist_sma250_pct": dist_250,
        "sma120_obs": sma120,
        "dist_sma120_obs_pct": dist_120,
        "wma60_obs": wma60,
        "dist_wma60_obs_pct": dist_w60,
        "vol_60d_annual": round(vol_ann, 4),
        "vol_60d_pct": round(vol_ann * 100.0, 2),
        "atr_pct": _f(last.get("atr_pct"), 2),
        "drawdown_250d_pct": _f(last.get("drawdown_250d_pct"), 2),
    }
