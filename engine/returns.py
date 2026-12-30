"""
正值因果含息全收益与等比前复权价格构造模块（单一事实来源）

彻底取代易出现负价格的供应商算术前复权（如腾讯 qfq 在中国神华出现 474 天负收盘价、
美的集团 195 天负收盘价、招商银行 17 天负收盘价）：
  1. causal_bars(raw, div)：严格因果含息全收益指数序列（仅使用当日及以前事件，零未来函数），
     用于全部回测、波动率、年线趋势及收益率计算。
  2. multiplicative_qfq_bars(raw, div)：严格为正的等比前复权 K 线（末端锚定当前不复权现价），
     用于前端 K 线图表展示，绝不出现负价格，且任意日收益率与 causal_bars 数学等价。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _prepare_event_arrays(dates: np.ndarray, dividends: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
    cash = np.zeros(len(dates), dtype=float)
    split = np.ones(len(dates), dtype=float)
    if len(dates) == 0 or dividends is None or dividends.empty:
        return cash, split
    events = dividends.sort_values("ex_date")
    d0, d1 = str(dates[0])[:10], str(dates[-1])[:10]
    for event in events.itertuples():
        ex = str(event.ex_date)[:10]
        if not (d0 < ex <= d1):
            continue
        idx = int(np.searchsorted(dates, ex))
        if idx >= len(dates):
            continue
        dps = getattr(event, "dps", 0.0)
        sr = getattr(event, "split_ratio", 1.0)
        if pd.notna(dps) and float(dps) > 0:
            cash[idx] += float(dps) * split[idx]
        if pd.notna(sr) and float(sr) > 0:
            split[idx] *= float(sr)
    return cash, split


def causal_bars(raw: pd.DataFrame, dividends: pd.DataFrame | None) -> pd.DataFrame:
    """仅用当日及以前除权除息事件构造严格因果含息全收益序列（严格 > 0，零未来函数）。"""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])
    bars = raw.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True).copy()
    for col in ("open", "close", "high", "low", "volume"):
        bars[col] = pd.to_numeric(bars[col], errors="coerce")
    bars = bars.dropna(subset=["close"]).reset_index(drop=True)
    if bars.empty or dividends is None or dividends.empty:
        return bars

    dates = bars["date"].astype(str).str[:10].to_numpy()
    cash, split = _prepare_event_arrays(dates, dividends)
    closes = bars["close"].to_numpy(dtype=float)
    safe_close = np.where(closes > 0, closes, np.nan)
    step_mult = np.where(np.isfinite(safe_close), split + cash / safe_close, split)
    step_mult = np.where(step_mult > 0, step_mult, 1.0)
    units = np.cumprod(step_mult)
    prior = np.r_[1.0, units[:-1]]
    for col in ("open", "close", "high", "low"):
        bars[col] = prior * (bars[col].to_numpy(dtype=float) * split + cash)
    bars["tr_units"] = units
    return bars


def multiplicative_qfq_bars(raw: pd.DataFrame, dividends: pd.DataFrame | None) -> pd.DataFrame:
    """严格为正的等比前复权 K 线（末端收盘价精确等于最新真实不复权价，供图表展示）。"""
    cb = causal_bars(raw, dividends)
    if cb.empty:
        return cb
    out = cb.copy()
    raw_last = float(pd.to_numeric(raw.sort_values("date")["close"], errors="coerce").dropna().iloc[-1])
    cb_last = float(out["close"].iloc[-1])
    if cb_last > 0 and raw_last > 0:
        scale = raw_last / cb_last
        for col in ("open", "close", "high", "low"):
            out[col] = out[col] * scale
    return out.drop(columns=["tr_units"], errors="ignore")
