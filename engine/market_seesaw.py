"""
V2.0 宏观大盘与相关性纯观察模块（0% 评分权重，不参与买卖决策）

实证已证明「银行/红利与创业板负相关跷跷板」具有强区制依赖性（2018–2024 招商银行连续
7 年与创业板指正相关 +0.18~+0.46），故本模块仅提供客观市场坐标与风险观察，严禁将其用作加分项。
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from config.stock_pool import BENCHMARKS, AssetSpec


def analyze_broad_market(klines_qfq: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """提取上证指数、沪深300、创业板指的客观位置与中期涨跌幅（纯宏观背景展示）。"""
    indices_info: Dict[str, Any] = {}
    for code, meta in BENCHMARKS.items():
        df = klines_qfq.get(code)
        if df is None or len(df) < 130:
            continue
        c = df["close"].astype(float)
        cur = float(c.iloc[-1])
        ma120 = float(c.rolling(120).mean().iloc[-1])
        ma250 = float(c.rolling(250).mean().iloc[-1]) if len(c) >= 250 else ma120
        ret_20d = (cur / float(c.iloc[-21]) - 1.0) * 100.0 if len(c) >= 21 else 0.0
        ret_60d = (cur / float(c.iloc[-61]) - 1.0) * 100.0 if len(c) >= 61 else 0.0
        indices_info[code] = {
            "code": code,
            "name": meta["name"],
            "date": str(df["date"].iloc[-1])[:10],
            "close": round(cur, 2),
            "ma120": round(ma120, 2),
            "ma250": round(ma250, 2),
            "above_ma250": cur >= ma250,
            "dist_ma250_pct": round((cur / ma250 - 1.0) * 100.0, 2),
            "ret_20d": round(ret_20d, 2),
            "ret_60d": round(ret_60d, 2),
        }

    sh = indices_info.get("000001", {})
    hs300 = indices_info.get("000300", {})
    cyb = indices_info.get("399006", {})
    as_of = sh.get("date") or hs300.get("date") or ""

    if hs300.get("ret_60d", 0.0) <= -5.0:
        label = "大盘中期承压（注意流动性冲击下相关性抬升）"
    elif cyb.get("ret_60d", 0.0) >= 8.0:
        label = "成长风格偏强（红利仓保持定力，勿追高切仓）"
    else:
        label = "结构性震荡（按既定再平衡纪律执行）"

    return {
        "as_of": as_of,
        "regime_label": label,
        "note": "仅作宏观与风格背景观察，0% 权重，不干扰红利防御仓的估值与门禁决策。",
        "indices": indices_info,
    }


def analyze_stock_correlation(
    asset: AssetSpec,
    pos_qfq_df: pd.DataFrame,
    klines_qfq: Dict[str, pd.DataFrame],
) -> Dict[str, Any]:
    """计算单只标的与沪深300/创业板指的 60 日/250 日滚动相关性（纯风险观察）。"""
    if pos_qfq_df is None or len(pos_qfq_df) < 80:
        return {"corr_60d_hs300": None, "corr_250d_hs300": None, "corr_60d_cyb": None}

    s = pos_qfq_df[["date", "close"]].copy()
    s["ret_s"] = s["close"].pct_change()

    def _corr(bench_code: str, win: int):
        bdf = klines_qfq.get(bench_code)
        if bdf is None or bdf.empty:
            return None
        b = bdf[["date", "close"]].copy()
        b["ret_b"] = b["close"].pct_change()
        m = pd.merge(s, b, on="date").dropna()
        if len(m) < win:
            return None
        val = float(m["ret_s"].tail(win).corr(m["ret_b"].tail(win)))
        return round(val, 3) if pd.notna(val) else None

    return {
        "corr_60d_hs300": _corr("000300", 60),
        "corr_250d_hs300": _corr("000300", 250),
        "corr_60d_cyb": _corr("399006", 60),
    }
