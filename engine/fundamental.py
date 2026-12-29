"""
基本面选股与「十年股息率 − 十年国债收益率」安全垫估值引擎
融合：
  - 用户核心补充逻辑：十年股息率 vs 中国10年期国债收益率差值对比、历史分位安全垫
  - 图片2第8节《建立自选池：看什么？》四维框架：
      ① 多年股息率（不看单一年度）
      ② ROE 与自由现金流（盈利质量与分红底气）
      ③ 主营业务与分红政策（章程底线、三年规划与承诺）
      ④ 历史走势安全垫与合理估值区间
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.stock_pool import STRATEGY_CONFIG, AssetSpec


def _parse_report_slot(report_date: str, ex_date: str) -> str:
    """区分年报/中报/季报分红槽位，避免相邻年度除息日偏移导致TTM重复计算或漏算。"""
    rd = str(report_date or "")
    if len(rd) >= 10 and rd[4] == "-":
        mmdd = rd[5:10]
        if mmdd in ("12-31", "06-30", "09-30", "03-31"):
            return mmdd
    # ETF 或无标准报告期时，按年度单一槽位处理
    return "ANNUAL"


def compute_historical_dividend_yield_series(
    raw_df: pd.DataFrame,
    div_df: pd.DataFrame,
    treasury_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    计算过去10年每个交易日的：
      - split-adjusted TTM 每股现金分红 (ttm_dps)
      - 真实历史股息率 (div_yield, %)
      - 当日中国10年期国债收益率 (cgb_10y, %)
      - 股债利差 (spread = div_yield - cgb_10y, 百分点)
    严格处理送转股复权因子（BONUS_IT_RATIO），确保历史不复权价与历史分红口径一致。
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["date", "close", "ttm_dps", "div_yield", "cgb_10y", "spread"])

    df = raw_df[["date", "close"]].copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.sort_values("date_dt").reset_index(drop=True)

    # 合并中国10年期国债收益率（向前填充周末/节假日微差）
    tdf = treasury_df[["date", "yield_10y"]].copy()
    tdf["date_dt"] = pd.to_datetime(tdf["date"])
    tdf = tdf.sort_values("date_dt")
    merged = pd.merge_asof(df, tdf[["date_dt", "yield_10y"]], on="date_dt", direction="backward")
    # 首个国债观测日前保持缺失，严禁用未来收益率倒填。

    if div_df is None or div_df.empty:
        merged["ttm_dps"] = 0.0
        merged["div_yield"] = 0.0
        merged["cgb_10y"] = merged["yield_10y"]
        merged["spread"] = -merged["cgb_10y"]
        return merged[["date", "close", "ttm_dps", "div_yield", "cgb_10y", "spread"]]

    events = div_df.copy()
    events["ex_dt"] = pd.to_datetime(events["ex_date"], errors="coerce")
    events = events.dropna(subset=["ex_dt"]).sort_values("ex_dt").reset_index(drop=True)
    events["dps"] = pd.to_numeric(events["dps"], errors="coerce").fillna(0.0)
    events["split_ratio"] = pd.to_numeric(events["split_ratio"], errors="coerce").fillna(1.0)
    events["slot"] = [
        _parse_report_slot(r, e) for r, e in zip(events["report_date"], events["ex_date"])
    ]

    # 预提取数组以加速每日计算
    ex_dates = events["ex_dt"].values
    dps_arr = events["dps"].values
    split_arr = events["split_ratio"].values
    slot_arr = events["slot"].values

    # 所有送转股事件（split_ratio > 1）
    split_mask = split_arr > 1.0001
    split_dates = ex_dates[split_mask]
    split_vals = split_arr[split_mask]

    dates_np = merged["date_dt"].values
    closes_np = merged["close"].values
    ttm_dps_out = np.zeros(len(merged), dtype=float)

    lookback_days = STRATEGY_CONFIG["ttm_dividend_lookback_days"]
    window_ns = np.timedelta64(lookback_days, "D")  # 兼容中报预披露跨期（保留上一完整财年中报+年报槽位，严格按slot去重防双算）

    for i, cur_dt in enumerate(dates_np):
        # 找出 cur_dt 之前 lookback_days 天内的分红事件
        idx_end = np.searchsorted(ex_dates, cur_dt, side="right")
        if idx_end == 0:
            continue
        cutoff = cur_dt - window_ns
        idx_start = np.searchsorted(ex_dates, cutoff, side="left")
        if idx_start >= idx_end:
            continue

        # 每个报告期槽位只保留最新一次（从后向前扫）
        seen_slots = set()
        total_dps = 0.0
        for j in range(idx_end - 1, idx_start - 1, -1):
            if dps_arr[j] <= 0:
                continue
            sl = slot_arr[j]
            if sl in seen_slots:
                continue
            seen_slots.add(sl)

            ev_dt = ex_dates[j]
            adj_dps = float(dps_arr[j])
            # 若在 ev_dt（含当日）至 cur_dt 之间发生过送转股，将每股分红折算到 cur_dt 的股本口径
            if len(split_dates) > 0:
                s_start = np.searchsorted(split_dates, ev_dt, side="left")
                s_end = np.searchsorted(split_dates, cur_dt, side="right")
                if s_end > s_start:
                    factor = float(np.prod(split_vals[s_start:s_end]))
                    if factor > 0:
                        adj_dps /= factor
            total_dps += adj_dps
        ttm_dps_out[i] = total_dps

    merged["ttm_dps"] = ttm_dps_out
    merged["div_yield"] = np.where(closes_np > 0, (ttm_dps_out / closes_np) * 100.0, 0.0)
    # 极端异常单次特别分红封顶显示保护（保留原始值在 annual_yields 中体现，避免极端噪点破坏分位）
    merged["cgb_10y"] = merged["yield_10y"]
    merged["spread"] = merged["div_yield"] - merged["cgb_10y"]
    return merged[["date", "close", "ttm_dps", "div_yield", "cgb_10y", "spread"]]


def compute_annual_yield_breakdown(
    spread_df: pd.DataFrame,
    div_df: pd.DataFrame,
) -> List[Dict[str, Any]]:
    """按自然年（近10年）统计每年平均股息率、当年10Y国债均值、股债利差及当年现金分红总额。"""
    if spread_df.empty:
        return []
    tmp = spread_df.copy()
    tmp["year"] = tmp["date"].str[:4].astype(int)
    current_year = int(tmp["year"].max())
    min_year = current_year - 9  # 近10年窗口

    div_by_year: Dict[int, float] = {}
    if div_df is not None and not div_df.empty:
        ddf = div_df.copy()
        ddf["yr"] = ddf["ex_date"].astype(str).str[:4].astype(int)
        for yr, grp in ddf.groupby("yr"):
            div_by_year[int(yr)] = round(float(grp["dps"].sum()), 4)

    rows = []
    for yr in range(min_year, current_year + 1):
        sub = tmp[tmp["year"] == yr]
        if sub.empty:
            continue
        dy = float(sub["div_yield"].mean())
        cgb = float(sub["cgb_10y"].mean())
        rows.append(
            {
                "year": yr,
                "avg_div_yield": round(dy, 2),
                "avg_cgb_10y": round(cgb, 2),
                "avg_spread": round(dy - cgb, 2),
                "dps_sum": div_by_year.get(yr, 0.0),
                "avg_price": round(float(sub["close"].mean()), 2),
            }
        )
    return rows


def analyze_fundamental_and_spread(
    asset: AssetSpec,
    raw_df: pd.DataFrame,
    qfq_df: pd.DataFrame,
    div_df: pd.DataFrame,
    fin_data: Dict[str, Any],
    quote: Dict[str, Any],
    treasury_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    对单只标的执行完整的：
      1) 十年股息率 vs 十年国债收益率差值与历史分位分析
      2) 图2四维基本面选股评分（0-100分）与选股分级（核心优选/观察备选/防御债基/谨慎跟踪）
    """
    latest_cgb_10y = float(treasury_df["yield_10y"].iloc[-1])
    # 近10年国债10Y均值
    cutoff_10y = (pd.to_datetime(treasury_df["date"].iloc[-1]) - pd.DateOffset(years=10)).strftime("%Y-%m-%d")
    cgb_10y_window = treasury_df[treasury_df["date"] >= cutoff_10y]["yield_10y"]
    cgb_10y_avg = float(cgb_10y_window.mean()) if not cgb_10y_window.empty else latest_cgb_10y

    # 现金/低风险债券 ETF 单独返回防御型属性
    if asset.asset_type == "cash_bond_etf":
        cur_price = quote.get("price") or (float(raw_df["close"].iloc[-1]) if not raw_df.empty else 100.0)
        ann_ret_1y = None
        if qfq_df is not None and len(qfq_df) >= 240:
            ann_ret_1y = round((float(qfq_df["close"].iloc[-1]) / float(qfq_df["close"].iloc[-240]) - 1.0) * 100.0, 2)
        return {
            "code": asset.code,
            "is_bond_cash": True,
            "current_price": round(float(cur_price), 3),
            "current_div_yield": round(latest_cgb_10y if "国债" in asset.name else (ann_ret_1y or 1.6), 2),
            "div_yield_10y_avg": None,
            "div_yield_5y_avg": None,
            "current_cgb_10y": round(latest_cgb_10y, 4),
            "cgb_10y_avg": round(cgb_10y_avg, 4),
            "current_spread": 0.0,
            "effective_spread": 0.0,
            "effective_div_yield": round(latest_cgb_10y if "国债" in asset.name else (ann_ret_1y or 1.6), 2),
            "spread_10y_avg_vs_now_cgb": None,
            "spread_10y_hist_avg": None,
            "spread_10y_percentile": None,
            "consecutive_div_years": 0,
            "annual_breakdown": [],
            "spread_history_monthly": [],
            "roe_5y_avg": None,
            "roe_latest": None,
            "fcf_to_np_5y_avg": None,
            "fcf_latest_yi": None,
            "pe_ttm": None,
            "pb": None,
            "market_cap_yi": quote.get("market_cap_yi"),
            "fundamental_score": 82.0,
            "spread_score": 78.0,
            "quality_score": 90.0,
            "score_breakdown": {
                "dividend_spread_55": 42.0,
                "roe_fcf_20": 16.0,
                "soe_scale_policy_15": 15.0,
                "valuation_cushion_10": 9.0,
            },
            "selection_grade": "防御泊车池",
            "safety_cushion_label": "低风险压舱石",
            "ann_ret_1y": ann_ret_1y,
        }

    spread_df = compute_historical_dividend_yield_series(raw_df, div_df, treasury_df)
    # 截取近10年窗口计算10年统计量
    s10 = spread_df[spread_df["date"] >= cutoff_10y].copy()
    if s10.empty:
        s10 = spread_df.copy()

    # 有效股息率（剔除上市首年尚无除息记录的0值期）
    valid_s10 = s10[s10["div_yield"] > STRATEGY_CONFIG["min_valid_div_yield_pct"]]
    if valid_s10.empty:
        valid_s10 = s10

    cur_ttm_dps = float(s10["ttm_dps"].iloc[-1]) if not s10.empty else 0.0
    live_p = float(quote.get("price")) if quote.get("price") not in (None, 0) else (float(s10["close"].iloc[-1]) if not s10.empty else 0.0)
    if cur_ttm_dps > 0 and live_p > 0:
        cur_div_yield = (cur_ttm_dps / live_p) * 100.0
    else:
        cur_div_yield = float(s10["div_yield"].iloc[-1]) if not s10.empty else 0.0
    cur_spread = cur_div_yield - latest_cgb_10y

    div_yield_10y_avg = float(valid_s10["div_yield"].mean()) if not valid_s10.empty else cur_div_yield
    div_yield_10y_std = float(valid_s10["div_yield"].std()) if len(valid_s10) > 20 else 0.0

    cutoff_5y = (pd.to_datetime(treasury_df["date"].iloc[-1]) - pd.DateOffset(years=5)).strftime("%Y-%m-%d")
    s5 = valid_s10[valid_s10["date"] >= cutoff_5y]
    div_yield_5y_avg = float(s5["div_yield"].mean()) if not s5.empty else div_yield_10y_avg

    spread_10y_hist_avg = float(valid_s10["spread"].mean()) if not valid_s10.empty else cur_spread
    spread_10y_avg_vs_now_cgb = div_yield_10y_avg - latest_cgb_10y

    # 当前股债利差在过去10年中的历史分位（越高代表安全垫越厚）
    if len(valid_s10) > 10:
        spread_pct = float((valid_s10["spread"] <= cur_spread).mean() * 100.0)
        yield_pct = float((valid_s10["div_yield"] <= cur_div_yield).mean() * 100.0)
    else:
        spread_pct = 50.0
        yield_pct = 50.0

    # 连续现金分红年数（截至最新完整年度或当年）
    annual_breakdown = compute_annual_yield_breakdown(s10, div_df)
    consecutive_years = 0
    if div_df is not None and not div_df.empty:
        div_years = sorted(
            {int(str(d)[:4]) for d, v in zip(div_df["ex_date"], div_df["dps"]) if float(v or 0) > 0},
            reverse=True,
        )
        if div_years:
            cur_yr = int(s10["date"].iloc[-1][:4])
            start_yr = cur_yr if cur_yr in div_years else cur_yr - 1
            y = start_yr
            while y in div_years:
                consecutive_years += 1
                y -= 1

    # 导出按月采样的10年股息率与国债收益率历史序列（供前端绘制10年股债利差图）
    s10_m = s10.copy()
    s10_m["ym"] = s10_m["date"].str[:7]
    monthly = s10_m.groupby("ym", as_index=False).last()
    spread_history_monthly = [
        {
            "date": str(r["date"]),
            "div_yield": round(float(r["div_yield"]), 2),
            "cgb_10y": round(float(r["cgb_10y"]), 2),
            "spread": round(float(r["spread"]), 2),
        }
        for _, r in monthly.iterrows()
    ]

    # 财务质量：ROE 与 自由现金流 FCF（取近5年年报）
    annual_fins = (fin_data or {}).get("annual") or []
    latest_fin = (fin_data or {}).get("latest") or {}
    recent_5y_fins = annual_fins[:5]

    roes = [f["roe"] for f in recent_5y_fins if f.get("roe") is not None]
    roe_5y_avg = round(float(np.mean(roes)), 2) if roes else None
    roe_latest = latest_fin.get("roe")

    fcf_ratios = [
        f["fcf_to_net_profit"]
        for f in recent_5y_fins
        if f.get("fcf_to_net_profit") is not None and -5.0 < f["fcf_to_net_profit"] < 10.0
    ]
    fcf_to_np_5y_avg = round(float(np.mean(fcf_ratios)), 2) if fcf_ratios else None
    fcf_latest_yi = (recent_5y_fins[0].get("fcf_yi") if recent_5y_fins else latest_fin.get("fcf_yi"))
    ocf_latest_yi = (recent_5y_fins[0].get("ocf_yi") if recent_5y_fins else latest_fin.get("ocf_yi"))

    # ==================================================================
    # 权重重构：股息率 − 十年国债收益率差值为第一核心（搭配大企业央国企优先级）
    # ==================================================================
    spike_mult = STRATEGY_CONFIG["special_dividend_spike_mult"]
    cap_mult = STRATEGY_CONFIG["special_dividend_cap_mult"]
    special_dividend_spike = bool(div_yield_10y_avg > 0 and cur_div_yield > div_yield_10y_avg * spike_mult)
    # [经验值·待验证] 若含一次性高额特别分红，按 cap_mult × 十年均息封顶，防单年异常值干扰排位
    eff_div_yield = min(cur_div_yield, div_yield_10y_avg * cap_mult) if special_dividend_spike else cur_div_yield
    eff_cur_spread = eff_div_yield - latest_cgb_10y
    # 用修正值定位历史原始分布，避免异常股息重复抬升当前分与分位分。
    if len(valid_s10) > 10:
        spread_pct = float((valid_s10["spread"] <= eff_cur_spread).mean() * 100.0)

    # 1) 股债利差核心分 spread_score（0–100，[经验值·待验证] 线性映射区间 [0.5%, 4.5%]，子权重 38/32/18/7/5）
    sp_cur = float(np.clip((eff_cur_spread - 0.5) / 4.0 * 38.0, 0.0, 38.0))          # 当前股债利差（38分）
    sp_10y = float(np.clip((spread_10y_avg_vs_now_cgb - 0.5) / 4.0 * 32.0, 0.0, 32.0))  # 10年均息减现国债（32分）
    sp_pct = float(np.clip(spread_pct / 100.0 * 18.0, 0.0, 18.0))                    # 10年历史利差分位（18分）
    sp_con = float(np.clip(consecutive_years / 10.0 * 7.0, 0.0, 7.0))                # 连续现金分红年数（7分）
    cv = (div_yield_10y_std / div_yield_10y_avg) if div_yield_10y_avg > 0 else 1.0
    sp_stb = float(np.clip((1.0 - min(cv, 0.8)) / 0.8 * 5.0, 1.0, 5.0))              # 股息稳定性（5分）
    spread_score = round(sp_cur + sp_10y + sp_pct + sp_con + sp_stb, 1)

    # 2) 企业质量与大企业央国企护城河分 quality_score（0–100，[经验值·待验证] ROE/FCF 40 + 央企市值 30 + 政策估值 30）
    # - ROE 与自由现金流底气（40分）
    if asset.asset_type == "dividend_etf":
        q_roe_fcf = 34.0
    elif asset.is_financial:
        r_s = float(np.clip(((roe_5y_avg if roe_5y_avg is not None else 9.0) - 5.0) / 10.0 * 28.0, 8.0, 28.0))
        pb_val = quote.get("pb") or 0.9
        pb_b = 12.0 if pb_val <= 1.0 else (9.0 if pb_val <= 1.4 else 6.0)
        q_roe_fcf = round(r_s + pb_b, 1)
    else:
        r_s = float(np.clip(((roe_5y_avg if roe_5y_avg is not None else 8.0) - 4.0) / 14.0 * 23.0, 4.0, 23.0))
        if fcf_to_np_5y_avg is None:
            fcf_s = 10.0
        elif fcf_to_np_5y_avg >= 1.0:
            fcf_s = 17.0
        elif fcf_to_np_5y_avg >= 0.7:
            fcf_s = 14.0
        elif fcf_to_np_5y_avg >= 0.4:
            fcf_s = 10.0
        elif fcf_to_np_5y_avg >= 0.0:
            fcf_s = 6.0
        else:
            fcf_s = 2.0
        q_roe_fcf = round(r_s + fcf_s, 1)

    # - 央国企信用与大企业市值护城河（30分：化繁为简，优先千亿级央国企大企业）
    owner_pts = {
        "央企": 15.0,
        "ETF": 15.0,
        "国资大金融": 14.0,
        "国企": 13.0,
        "国资蓝筹": 13.0,
        "优质民企特例": 12.0,
    }.get(asset.ownership, 10.0)
    mcap = quote.get("market_cap_yi") or 0.0
    if asset.asset_type == "dividend_etf":
        scale_pts = 14.0
    elif mcap >= 5000:
        scale_pts = 15.0   # 五千亿~三万亿级超大央国企/美的巨头
    elif mcap >= 900:
        scale_pts = 12.5   # 千亿级行业龙头大企业
    elif mcap >= 300:
        scale_pts = 8.0    # 中型国企
    else:
        scale_pts = 5.0    # 偏小市值国企（保留但优先级低于千亿大企业）
    q_soe_scale = round(owner_pts + scale_pts, 1)

    # - 分红章程承诺与估值合理度（30分）
    pol_pts = {"A": 22.0, "B": 16.0, "C": 10.0}.get(asset.policy_grade, 14.0)
    pe_val = quote.get("pe_ttm")
    if asset.asset_type == "dividend_etf":
        pe_pts = 6.5
    elif pe_val is not None and pe_val > 0:
        if pe_val <= 10:
            pe_pts = 8.0
        elif pe_val <= 15:
            pe_pts = 7.0
        elif pe_val <= 20:
            pe_pts = 5.5
        elif pe_val <= 25:
            pe_pts = 3.5
        else:
            pe_pts = 1.5
    else:
        pe_pts = 4.5
    q_policy_val = round(pol_pts + pe_pts, 1)

    quality_score = round(min(100.0, q_roe_fcf + q_soe_scale + q_policy_val), 1)

    # 基本面总分（股债利差占 67% 主导 + 大企业质量占 33%）
    total_score = round(spread_score * 0.67 + quality_score * 0.33, 1)

    # 便于前端体检条展示的 4 项拆解（合计 100 分，股债利差独占 55 分）
    bd_spread_55 = round(spread_score * 0.55, 1)
    bd_roe_20 = round((q_roe_fcf / 40.0) * 20.0, 1)
    bd_soe_15 = round((q_soe_scale / 30.0) * 15.0, 1)
    bd_pol_10 = round((q_policy_val / 30.0) * 10.0, 1)

    if total_score >= 72 and eff_cur_spread >= STRATEGY_CONFIG["spread_good"]:
        grade = "A级·核心优选池"
    elif total_score >= 60 and eff_cur_spread >= STRATEGY_CONFIG["spread_min_pass"]:
        grade = "B级·稳健备选池"
    else:
        grade = "C级·谨慎观察池"

    if eff_cur_spread >= STRATEGY_CONFIG["spread_excellent"] and spread_pct >= 60:
        cushion_label = "极厚安全垫"
    elif eff_cur_spread >= STRATEGY_CONFIG["spread_good"] and spread_pct >= 40:
        cushion_label = "较厚安全垫"
    elif eff_cur_spread >= STRATEGY_CONFIG["spread_min_pass"]:
        cushion_label = "合理安全垫"
    else:
        cushion_label = "安全垫偏薄"

    return {
        "code": asset.code,
        "is_bond_cash": False,
        "current_price": round(float(quote.get("price") or s10["close"].iloc[-1]), 3),
        "ttm_dps": round(cur_ttm_dps, 4),
        "current_div_yield": round(cur_div_yield, 2),
        "effective_div_yield": round(eff_div_yield, 2),
        "effective_dps": round(eff_div_yield * live_p / 100, 8),
        "screen_spread": round(eff_cur_spread, 8),
        "div_yield_5y_avg": round(div_yield_5y_avg, 2),
        "div_yield_10y_avg": round(div_yield_10y_avg, 2),
        "div_yield_10y_std": round(div_yield_10y_std, 2),
        "div_yield_10y_percentile": round(yield_pct, 1),
        "current_cgb_10y": round(latest_cgb_10y, 4),
        "cgb_10y_avg": round(cgb_10y_avg, 4),
        "current_spread": round(cur_spread, 2),
        "effective_spread": round(eff_cur_spread, 2),
        "spread_10y_avg_vs_now_cgb": round(spread_10y_avg_vs_now_cgb, 2),
        "spread_10y_hist_avg": round(spread_10y_hist_avg, 2),
        "spread_10y_percentile": round(spread_pct, 1),
        "consecutive_div_years": consecutive_years,
        "special_dividend_spike": special_dividend_spike,
        "annual_breakdown": annual_breakdown,
        "spread_history_monthly": spread_history_monthly,
        "roe_5y_avg": roe_5y_avg,
        "roe_latest": roe_latest,
        "fcf_to_np_5y_avg": fcf_to_np_5y_avg,
        "fcf_latest_yi": fcf_latest_yi,
        "ocf_latest_yi": ocf_latest_yi,
        "pe_ttm": quote.get("pe_ttm"),
        "pb": quote.get("pb"),
        "market_cap_yi": quote.get("market_cap_yi"),
        "spread_score": spread_score,
        "quality_score": quality_score,
        "fundamental_score": total_score,
        "score_breakdown": {
            "dividend_spread_55": bd_spread_55,
            "roe_fcf_20": bd_roe_20,
            "soe_scale_policy_15": bd_soe_15,
            "valuation_cushion_10": bd_pol_10,
        },
        "selection_grade": grade,
        "safety_cushion_label": cushion_label,
        "annual_financials": recent_5y_fins,
    }
