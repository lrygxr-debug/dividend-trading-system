"""
V2.0 可持续股息估值与基本面质量引擎

彻底修复原版三大核心缺陷：
  1. 根治 540 天报告期槽位去重在 2024–2026 中期分红推广期造成的 +21%~+49% 幽灵股息双算：
     个股按财年归集完整年度常规分红（首次新增中报时不叠加旧年全额年报，连续有中报时按同口径滚动替换）；
     ETF 按严格 370 天实际除息现金求和。
  2. 过滤未来除息日（ex_date > as_of_date 仅作预告展示，不污染历史与当期估值）。
  3. 废除高噪音且奖赏衰退股的 sp_10y（10年均息减现国债）与惩罚牛股的股息率变异系数，
     改用平滑无跳变特别分红封顶 + 复权 DPS 稳定成长 + ROE/现金流质量评分。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.stock_pool import STRATEGY_CONFIG, AssetSpec


def _parse_slot(report_date: str) -> str:
    rd = str(report_date or "")
    if len(rd) >= 10 and rd[4] == "-":
        mmdd = rd[5:10]
        if mmdd in ("12-31", "06-30", "09-30", "03-31"):
            return mmdd
    return "OTHER"


def _is_special_profile(profile: str) -> bool:
    txt = str(profile or "")
    return ("特别" in txt) or ("特殊" in txt)


def _split_factor_between(split_dates: np.ndarray, split_vals: np.ndarray, ev_dt: np.datetime64, cur_dt: np.datetime64) -> float:
    if len(split_dates) == 0:
        return 1.0
    s0 = int(np.searchsorted(split_dates, ev_dt, side="left"))
    s1 = int(np.searchsorted(split_dates, cur_dt, side="right"))
    if s1 > s0:
        f = float(np.prod(split_vals[s0:s1]))
        return f if f > 0 else 1.0
    return 1.0


def compute_historical_dividend_yield_series(
    raw_df: pd.DataFrame,
    div_df: pd.DataFrame,
    treasury_df: pd.DataFrame,
    *,
    is_etf: bool = False,
) -> pd.DataFrame:
    """
    严格因果计算每日：
      - raw_dps：规范化去双算后的年化每股现金分红（折算至当日股本）
      - eff_dps：平滑特别分红封顶后的可持续年化每股现金分红
      - div_yield / effective_div_yield (%)
      - cgb_10y (%)
      - spread / effective_spread (百分点)
      - special_flag (bool)
    """
    cols = [
        "date", "close", "ttm_dps", "eff_dps",
        "div_yield", "effective_div_yield",
        "cgb_10y", "spread", "effective_spread", "special_flag",
    ]
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=cols)

    df = raw_df[["date", "close"]].copy()
    df["date"] = df["date"].astype(str).str[:10]
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["date_dt"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["close"]).sort_values("date_dt").reset_index(drop=True)

    tdf = treasury_df[["date", "yield_10y"]].copy()
    tdf["date_dt"] = pd.to_datetime(tdf["date"])
    tdf = tdf.sort_values("date_dt")
    merged = pd.merge_asof(df, tdf[["date_dt", "yield_10y"]], on="date_dt", direction="backward")

    if div_df is None or div_df.empty:
        merged["ttm_dps"] = 0.0
        merged["eff_dps"] = 0.0
        merged["div_yield"] = 0.0
        merged["effective_div_yield"] = 0.0
        merged["cgb_10y"] = merged["yield_10y"]
        merged["spread"] = -merged["cgb_10y"]
        merged["effective_spread"] = -merged["cgb_10y"]
        merged["special_flag"] = False
        return merged[cols]

    events = div_df.copy()
    events["ex_dt"] = pd.to_datetime(events["ex_date"], errors="coerce")
    events = events.dropna(subset=["ex_dt"]).sort_values("ex_dt").reset_index(drop=True)
    events["dps"] = pd.to_numeric(events["dps"], errors="coerce").fillna(0.0)
    events["split_ratio"] = pd.to_numeric(events["split_ratio"], errors="coerce").fillna(1.0)
    events["fy"] = events["report_date"].astype(str).str[:4]
    events["slot"] = [_parse_slot(r) for r in events["report_date"]]
    events["is_special"] = [_is_special_profile(p) for p in events.get("plan_profile", [""] * len(events))]

    ex_dates = events["ex_dt"].values
    dps_arr = events["dps"].values
    split_arr = events["split_ratio"].values
    fy_arr = events["fy"].values
    slot_arr = events["slot"].values
    special_arr = events["is_special"].values

    split_mask = split_arr > 1.0001
    split_dates = ex_dates[split_mask]
    split_vals = split_arr[split_mask]

    dates_np = merged["date_dt"].values
    closes_np = merged["close"].to_numpy(dtype=float)
    n = len(merged)
    raw_dps_out = np.zeros(n, dtype=float)
    eff_dps_out = np.zeros(n, dtype=float)
    special_out = np.zeros(n, dtype=bool)

    stale_ns = np.timedelta64(STRATEGY_CONFIG["dividend_stale_days"], "D")
    etf_win_ns = np.timedelta64(STRATEGY_CONFIG["etf_dividend_window_days"], "D")
    med_mult = STRATEGY_CONFIG["special_dividend_median_mult"]

    for i, cur_dt in enumerate(dates_np):
        idx_end = int(np.searchsorted(ex_dates, cur_dt, side="right"))
        if idx_end == 0:
            continue
        # 超过 stale_days 无任何新派息视为暂停分红
        if (cur_dt - ex_dates[idx_end - 1]) > stale_ns:
            continue

        if is_etf:
            idx_start = int(np.searchsorted(ex_dates, cur_dt - etf_win_ns, side="left"))
            tot = 0.0
            for j in range(idx_start, idx_end):
                if dps_arr[j] <= 0:
                    continue
                f = _split_factor_between(split_dates, split_vals, ex_dates[j], cur_dt)
                tot += float(dps_arr[j]) / f
            raw_dps_out[i] = tot
            eff_dps_out[i] = tot
            continue

        # 个股：按财年归集所有已除息事件（严格折算至当日股本）
        fy_total: Dict[int, float] = defaultdict(float)
        fy_slots: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        fy_has_annual: set[int] = set()
        fy_has_special_tag: Dict[int, bool] = defaultdict(bool)

        for j in range(idx_end):
            if dps_arr[j] <= 0:
                continue
            fy_s = str(fy_arr[j])
            if not fy_s.isdigit():
                continue
            fy = int(fy_s)
            f = _split_factor_between(split_dates, split_vals, ex_dates[j], cur_dt)
            adj = float(dps_arr[j]) / f
            sl = str(slot_arr[j])
            fy_total[fy] += adj
            fy_slots[fy][sl] += adj
            if sl == "12-31":
                fy_has_annual.add(fy)
            if special_arr[j]:
                fy_has_special_tag[fy] = True

        if not fy_total:
            continue

        if fy_has_annual:
            y_star = max(fy_has_annual)
            base = fy_total[y_star]
            next_y = y_star + 1
            if next_y in fy_total:
                # 仅当上一完整财年也存在同报告期中报/季报时，才按同口径滚动替换全部重合槽位；
                # 首次新增中期/季度分红绝不叠加到上一年 100% 年报之上，根治 +49% 幽灵双算！
                next_slots = fy_slots[next_y]
                overlap_slots = [sl for sl in ("03-31", "06-30", "09-30") if sl in next_slots and sl in fy_slots[y_star]]
                if overlap_slots:
                    cand = base + sum(next_slots[sl] - fy_slots[y_star][sl] for sl in overlap_slots)
                else:
                    cand = max(base, fy_total[next_y])
            else:
                cand = base
        else:
            y_star = max(fy_total)
            cand = fy_total[y_star]

        # 平滑特别分红封顶：区分「正常稳健分红增长(如美的+20%/年)」与「一次性特别分红异动(如达仁堂+274%同比)」
        # 仅当显式标注"特别"（含 y_star 或 next_y）或单年跳涨超前一年 >80%（或超近3-5年最大值 1.65 倍）时，才触发连续平滑封顶！
        hist_years = sorted(y for y in fy_has_annual if y < y_star)[-5:]
        hist_vals = [fy_total[y] for y in hist_years if fy_total[y] > 0]
        raw_dps_out[i] = cand
        has_spec_tag = fy_has_special_tag.get(y_star, False) or fy_has_special_tag.get(y_star + 1, False)
        if len(hist_vals) >= 2:
            prev_val = hist_vals[-1]
            med = float(np.median(hist_vals))
            recent_max = float(max(hist_vals[-3:]))
            is_jump = (prev_val > 0 and cand > prev_val * 1.80) or (recent_max > 0 and cand > recent_max * 1.65)
            cap = max(med * med_mult, prev_val * 1.25)
            if is_jump or has_spec_tag:
                eff_dps_out[i] = min(cand, cap)
                special_out[i] = cand > cap * 1.001
            else:
                eff_dps_out[i] = cand
        else:
            eff_dps_out[i] = cand

    merged["ttm_dps"] = raw_dps_out
    merged["eff_dps"] = eff_dps_out
    merged["div_yield"] = np.where(closes_np > 0, (raw_dps_out / closes_np) * 100.0, 0.0)
    merged["effective_div_yield"] = np.where(closes_np > 0, (eff_dps_out / closes_np) * 100.0, 0.0)
    merged["cgb_10y"] = merged["yield_10y"]
    merged["spread"] = merged["div_yield"] - merged["cgb_10y"]
    merged["effective_spread"] = merged["effective_div_yield"] - merged["cgb_10y"]
    merged["special_flag"] = special_out
    return merged[cols]


def compute_annual_yield_breakdown(
    spread_df: pd.DataFrame,
    div_df: pd.DataFrame,
    as_of_date: str,
) -> List[Dict[str, Any]]:
    """按自然年统计近 10 年平均有效股息率、10Y 国债均值与已除息每股分红总额（严格过滤未来除息日）。"""
    if spread_df.empty:
        return []
    tmp = spread_df[spread_df["date"] <= as_of_date].copy()
    if tmp.empty:
        return []
    tmp["year"] = tmp["date"].str[:4].astype(int)
    current_year = int(tmp["year"].max())
    min_year = current_year - 9

    div_by_year: Dict[int, float] = {}
    if div_df is not None and not div_df.empty:
        ddf = div_df[div_df["ex_date"].astype(str).str[:10] <= as_of_date].copy()
        if not ddf.empty:
            ddf["yr"] = ddf["ex_date"].astype(str).str[:4].astype(int)
            for yr, grp in ddf.groupby("yr"):
                div_by_year[int(yr)] = round(float(grp["dps"].sum()), 4)

    rows = []
    for yr in range(min_year, current_year + 1):
        sub = tmp[tmp["year"] == yr]
        if sub.empty:
            continue
        dy = float(sub["effective_div_yield"].mean())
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


def _extract_completed_fy_dps(div_df: pd.DataFrame, as_of_date: str) -> Dict[int, float]:
    """返回截至 as_of_date 已除息的各完整财年（按最新股本折算）每股现金分红。"""
    if div_df is None or div_df.empty:
        return {}
    ddf = div_df[div_df["ex_date"].astype(str).str[:10] <= as_of_date].sort_values("ex_date", ascending=False)
    payouts: Dict[int, float] = defaultdict(float)
    has_annual: set[int] = set()
    split = 1.0
    for r in ddf.itertuples():
        sr = getattr(r, "split_ratio", 1.0)
        if pd.notna(sr) and float(sr) > 1.0:
            split *= float(sr)
        rd = str(getattr(r, "report_date", "") or "")
        dps = float(getattr(r, "dps", 0.0) or 0.0)
        if len(rd) >= 4 and rd[:4].isdigit() and dps > 0:
            fy = int(rd[:4])
            payouts[fy] += dps / split
            if _parse_slot(rd) == "12-31":
                has_annual.add(fy)
    return {y: round(v, 6) for y, v in payouts.items() if y in has_annual}


def analyze_fundamental_and_spread(
    asset: AssetSpec,
    raw_df: pd.DataFrame,
    pos_qfq_df: pd.DataFrame,
    div_df: pd.DataFrame,
    fin_data: Dict[str, Any],
    quote: Dict[str, Any],
    treasury_df: pd.DataFrame,
    as_of_date: Optional[str] = None,
) -> Dict[str, Any]:
    """
    V2.0 标的估值与质量分析：
      - 可持续有效股息率（无双算 + 平滑特别分红封顶）与有效股债利差
      - 企业盈利质量与复权 DPS 稳定成长评分（0–100，无静态央国企身份分、无 sp_10y）
      - 单独剥离未来已公告但尚未除息的分红预告（upcoming_dividends）
    """
    latest_cgb_10y = float(treasury_df["yield_10y"].iloc[-1])
    cutoff_10y = (pd.to_datetime(treasury_df["date"].iloc[-1]) - pd.DateOffset(years=10)).strftime("%Y-%m-%d")
    cgb_10y_window = treasury_df[treasury_df["date"] >= cutoff_10y]["yield_10y"]
    cgb_10y_avg = float(cgb_10y_window.mean()) if not cgb_10y_window.empty else latest_cgb_10y

    ref_date = as_of_date or (str(raw_df["date"].iloc[-1])[:10] if raw_df is not None and not raw_df.empty else str(treasury_df["date"].iloc[-1])[:10])

    # 现金 / 低风险债券 ETF 泊车池（货币 ETF 按中债 10Y × 0.85 与下限估算，不以 100 元面值价格涨跌误算负息率）
    if asset.asset_type == "cash_bond_etf":
        cur_price = quote.get("price") or (float(raw_df["close"].iloc[-1]) if raw_df is not None and not raw_df.empty else 100.0)
        ann_ret_1y = None
        if pos_qfq_df is not None and len(pos_qfq_df) >= 240:
            ann_ret_1y = round((float(pos_qfq_df["close"].iloc[-1]) / float(pos_qfq_df["close"].iloc[-240]) - 1.0) * 100.0, 2)
        if asset.sector == "货币基金":
            est_y = round(max(STRATEGY_CONFIG["backtest"]["cash_park_floor_annual"] * 100.0, latest_cgb_10y * 0.85), 2)
        elif "国债" in asset.name:
            est_y = round(latest_cgb_10y, 2)
        else:
            est_y = round(max(latest_cgb_10y, ann_ret_1y or latest_cgb_10y), 2)
        return {
            "code": asset.code,
            "is_bond_cash": True,
            "current_price": round(float(cur_price), 3),
            "ttm_dps": 0.0,
            "effective_dps": 0.0,
            "current_div_yield": est_y,
            "effective_div_yield": est_y,
            "current_cgb_10y": round(latest_cgb_10y, 4),
            "cgb_10y_avg": round(cgb_10y_avg, 4),
            "current_spread": 0.0,
            "effective_spread": 0.0,
            "screen_spread": 0.0,
            "div_yield_10y_avg": None,
            "div_yield_5y_avg": None,
            "spread_10y_percentile": None,
            "consecutive_div_years": 0,
            "dps_3y_cagr_pct": None,
            "payout_ratio_pct": None,
            "special_dividend_spike": False,
            "upcoming_dividends": [],
            "annual_breakdown": [],
            "spread_history_monthly": [],
            "roe_5y_avg": None,
            "roe_latest": None,
            "fcf_to_np_5y_avg": None,
            "fcf_latest_yi": None,
            "debt_ratio_pct": None,
            "pe_ttm": None,
            "pb": None,
            "market_cap_yi": quote.get("market_cap_yi"),
            "spread_score": 0.0,
            "quality_score": 90.0,
            "fundamental_score": 90.0,
            "ann_ret_1y": ann_ret_1y,
        }

    is_etf = asset.asset_type != "stock"
    # 剥离未来除息预告
    upcoming_divs: List[Dict[str, Any]] = []
    past_div_df = div_df
    if div_df is not None and not div_df.empty:
        ex_str = div_df["ex_date"].astype(str).str[:10]
        fut = div_df[ex_str > ref_date]
        for r in fut.itertuples():
            upcoming_divs.append({
                "ex_date": str(r.ex_date)[:10],
                "report_date": str(r.report_date)[:10],
                "dps": round(float(r.dps), 4),
                "plan_profile": str(getattr(r, "plan_profile", "") or ""),
            })
        past_div_df = div_df[ex_str <= ref_date].copy()

    spread_df = compute_historical_dividend_yield_series(raw_df, past_div_df, treasury_df, is_etf=is_etf)
    s10 = spread_df[spread_df["date"] >= cutoff_10y].copy()
    if s10.empty:
        s10 = spread_df.copy()

    valid_s10 = s10[s10["effective_div_yield"] > STRATEGY_CONFIG["min_valid_div_yield_pct"]]
    if valid_s10.empty:
        valid_s10 = s10

    cur_raw_dps = float(s10["ttm_dps"].iloc[-1]) if not s10.empty else 0.0
    cur_eff_dps = float(s10["eff_dps"].iloc[-1]) if not s10.empty else 0.0
    special_spike = bool(s10["special_flag"].iloc[-1]) if not s10.empty else False

    # 财务质量数据（近 5 年年报 + 最新季报）
    annual_fins = (fin_data or {}).get("annual") or []
    latest_fin = (fin_data or {}).get("latest") or {}
    recent_5y_fins = annual_fins[:5]

    # 复权完整财年 DPS（提前提取，确保派息率严格同财年、同送转股本口径匹配！）
    fy_dps_map = _extract_completed_fy_dps(past_div_df, ref_date)
    latest_ann = recent_5y_fins[0] if recent_5y_fins else {}
    fin_by_yr = {
        int(str(r["report_date"])[:4]): r
        for r in recent_5y_fins
        if str(r.get("report_date", ""))[:4].isdigit()
    }
    payout_ratio_pct = None
    over_payout_flag = False
    if not is_etf:
        common_py = sorted(set(fin_by_yr.keys()) & set(fy_dps_map.keys()), reverse=True)
        matched_yr = common_py[0] if common_py else None
        matched_eps = fin_by_yr[matched_yr].get("eps") if matched_yr is not None else latest_ann.get("eps")
        if matched_eps is not None and float(matched_eps) > 0:
            # 将该财年 EPS 按该财年报告日之后的送转折算至最新股本口径
            adj_factor = 1.0
            if matched_yr is not None and past_div_df is not None and not past_div_df.empty:
                after_fy = past_div_df[past_div_df["ex_date"].astype(str).str[:10] > f"{matched_yr}-12-31"]
                for sr_v in pd.to_numeric(after_fy.get("split_ratio", 1.0), errors="coerce").fillna(1.0):
                    if float(sr_v) > 1.0001:
                        adj_factor *= float(sr_v)
            adj_eps = float(matched_eps) / adj_factor
            ref_dps = fy_dps_map[matched_yr] if matched_yr is not None else cur_raw_dps
            if adj_eps > 0 and ref_dps > 0:
                payout_ratio_pct = round((ref_dps / adj_eps) * 100.0, 1)
                if payout_ratio_pct > STRATEGY_CONFIG["over_payout_review_pct"]:
                    over_payout_flag = True
                if special_spike or over_payout_flag:
                    eps_cap = adj_eps * STRATEGY_CONFIG["special_dividend_payout_cap"]
                    if eps_cap > 0 and cur_eff_dps > eps_cap:
                        cur_eff_dps = eps_cap

    live_p = float(quote.get("price")) if quote.get("price") not in (None, 0) else (float(s10["close"].iloc[-1]) if not s10.empty else 0.0)
    cur_raw_dy = (cur_raw_dps / live_p) * 100.0 if live_p > 0 else 0.0
    cur_eff_dy = (cur_eff_dps / live_p) * 100.0 if live_p > 0 else 0.0
    cur_raw_spread = cur_raw_dy - latest_cgb_10y
    cur_eff_spread = cur_eff_dy - latest_cgb_10y

    div_yield_10y_avg = float(valid_s10["effective_div_yield"].mean()) if not valid_s10.empty else cur_eff_dy
    cutoff_5y = (pd.to_datetime(treasury_df["date"].iloc[-1]) - pd.DateOffset(years=5)).strftime("%Y-%m-%d")
    s5 = valid_s10[valid_s10["date"] >= cutoff_5y]
    div_yield_5y_avg = float(s5["effective_div_yield"].mean()) if not s5.empty else div_yield_10y_avg

    spread_pct = float((valid_s10["effective_spread"] <= cur_eff_spread).mean() * 100.0) if len(valid_s10) > 10 else 50.0

    # 连续现金分红年数（严格截止 ref_date）
    annual_breakdown = compute_annual_yield_breakdown(s10, past_div_df, ref_date)
    consecutive_years = 0
    if past_div_df is not None and not past_div_df.empty:
        div_years = sorted(
            {int(str(d)[:4]) for d, v in zip(past_div_df["ex_date"], past_div_df["dps"]) if float(v or 0) > 0},
            reverse=True,
        )
        if div_years:
            cur_yr = int(ref_date[:4])
            start_yr = cur_yr if cur_yr in div_years else cur_yr - 1
            y = start_yr
            while y in div_years:
                consecutive_years += 1
                y -= 1

    # 复权完整财年 DPS 3 年复合增长率（衡量真实派息成长，而非股价波动！）
    dps_3y_cagr_pct = None
    dps_cut_count_5y = 0
    if len(fy_dps_map) >= 2:
        yrs_sorted = sorted(fy_dps_map.keys())
        recent_yrs = yrs_sorted[-5:]
        for k in range(1, len(recent_yrs)):
            if fy_dps_map[recent_yrs[k]] < fy_dps_map[recent_yrs[k - 1]] * 0.95:
                dps_cut_count_5y += 1
        if len(yrs_sorted) >= 4:
            y_end, y_start = yrs_sorted[-1], yrs_sorted[-4]
            v_end, v_start = fy_dps_map[y_end], fy_dps_map[y_start]
            if v_start > 0 and v_end > 0 and (y_end - y_start) > 0:
                dps_3y_cagr_pct = round(((v_end / v_start) ** (1.0 / (y_end - y_start)) - 1.0) * 100.0, 2)

    # 按月采样 10 年有效股息率与 10Y 国债序列
    s10_m = s10.copy()
    s10_m["ym"] = s10_m["date"].str[:7]
    monthly = s10_m.groupby("ym", as_index=False).last()
    spread_history_monthly = [
        {
            "date": str(r["date"]),
            "div_yield": round(float(r["effective_div_yield"]), 2),
            "cgb_10y": round(float(r["cgb_10y"]), 2),
            "spread": round(float(r["effective_spread"]), 2),
        }
        for _, r in monthly.iterrows()
    ]

    roes = [f["roe"] for f in recent_5y_fins if f.get("roe") is not None]
    roe_5y_avg = round(float(np.mean(roes)), 2) if roes else None
    roe_latest = latest_fin.get("roe")

    fcf_ratios = [
        f["fcf_to_net_profit"]
        for f in recent_5y_fins
        if f.get("fcf_to_net_profit") is not None and -5.0 < f["fcf_to_net_profit"] < 10.0
    ]
    fcf_to_np_5y_avg = round(float(np.mean(fcf_ratios)), 2) if fcf_ratios else None
    fcf_latest_yi = recent_5y_fins[0].get("fcf_yi") if recent_5y_fins else latest_fin.get("fcf_yi")
    ocf_latest_yi = recent_5y_fins[0].get("ocf_yi") if recent_5y_fins else latest_fin.get("ocf_yi")
    debt_ratio_pct = latest_fin.get("debt_ratio_pct") if latest_fin.get("debt_ratio_pct") is not None else latest_ann.get("debt_ratio_pct")

    # ==================================================================
    # V2.0 极简评分：1) 可持续股债利差分 (0–100)  2) 盈利与分红质量分 (0–100)
    # 彻底删除 sp_10y（奖赏衰退股）、静态央企分与噪音技术分！
    # ==================================================================
    sp_abs = float(np.clip((cur_eff_spread - 0.5) / 3.5 * 70.0, 0.0, 70.0))
    sp_pct_pts = float(np.clip(spread_pct / 100.0 * 30.0, 0.0, 30.0))
    spread_score = round(sp_abs + sp_pct_pts, 1)

    if is_etf:
        quality_score = 88.0  # 50只分散篮子免除个股财报踩雷与期限红利税
    else:
        # 1) 5年 ROE 水平与稳定性 (35分)
        roe_base = float(np.clip(((roe_5y_avg if roe_5y_avg is not None else 9.0) - 5.0) / 13.0 * 35.0, 5.0, 35.0))
        # 2) 现金流/金融安全垫 (30分：金融禁用工业FCF)
        if asset.is_financial:
            pb_val = quote.get("pb")
            pb_pts = 18.0 if (pb_val is not None and pb_val <= 1.0) else (13.0 if (pb_val is not None and pb_val <= 1.4) else 8.0)
            roe_std = float(np.std(roes)) if len(roes) >= 3 else 2.0
            stab_pts = float(np.clip(12.0 - roe_std * 2.0, 4.0, 12.0))
            cash_pts = pb_pts + stab_pts
        else:
            if fcf_to_np_5y_avg is None:
                fcf_p = 12.0
            elif fcf_to_np_5y_avg >= 1.0:
                fcf_p = 22.0
            elif fcf_to_np_5y_avg >= 0.7:
                fcf_p = 18.0
            elif fcf_to_np_5y_avg >= 0.4:
                fcf_p = 13.0
            elif fcf_to_np_5y_avg >= 0.0:
                fcf_p = 8.0
            else:
                fcf_p = 3.0
            # 负债率温和约束（公用/交运略放宽）
            if debt_ratio_pct is None:
                debt_p = 5.0
            elif debt_ratio_pct <= 50.0:
                debt_p = 8.0
            elif debt_ratio_pct <= 68.0:
                debt_p = 6.0
            else:
                debt_p = 3.0
            cash_pts = fcf_p + debt_p
        # 3) 真实复权 DPS 持续性与成长 (20分)
        cagr_pts = 10.0 if dps_3y_cagr_pct is None else float(np.clip((dps_3y_cagr_pct + 5.0) / 15.0 * 12.0, 0.0, 12.0))
        cont_pts = max(0.0, 8.0 - dps_cut_count_5y * 3.0)
        dps_pts = cagr_pts + cont_pts
        # 4) 分红章程承诺 (15分)
        pol_pts = {"A": 15.0, "B": 11.0, "C": 7.0}.get(asset.policy_grade, 10.0)
        quality_score = round(float(np.clip(roe_base + cash_pts + dps_pts + pol_pts, 10.0, 100.0)), 1)

    fundamental_score = round(spread_score * 0.55 + quality_score * 0.45, 1)

    return {
        "code": asset.code,
        "is_bond_cash": False,
        "current_price": round(live_p, 3),
        "ttm_dps": round(cur_raw_dps, 4),
        "effective_dps": round(cur_eff_dps, 6),
        "current_div_yield": round(cur_raw_dy, 2),
        "effective_div_yield": round(cur_eff_dy, 2),
        "current_cgb_10y": round(latest_cgb_10y, 4),
        "cgb_10y_avg": round(cgb_10y_avg, 4),
        "current_spread": round(cur_raw_spread, 2),
        "effective_spread": round(cur_eff_spread, 2),
        "screen_spread": round(cur_eff_spread, 6),
        "div_yield_5y_avg": round(div_yield_5y_avg, 2),
        "div_yield_10y_avg": round(div_yield_10y_avg, 2),
        "spread_10y_percentile": round(spread_pct, 1),
        "consecutive_div_years": consecutive_years,
        "dps_3y_cagr_pct": dps_3y_cagr_pct,
        "dps_cut_count_5y": dps_cut_count_5y,
        "payout_ratio_pct": payout_ratio_pct,
        "over_payout_flag": over_payout_flag,
        "special_dividend_spike": special_spike,
        "upcoming_dividends": upcoming_divs,
        "annual_breakdown": annual_breakdown,
        "spread_history_monthly": spread_history_monthly,
        "roe_5y_avg": roe_5y_avg,
        "roe_latest": roe_latest,
        "fcf_to_np_5y_avg": fcf_to_np_5y_avg,
        "fcf_latest_yi": fcf_latest_yi,
        "ocf_latest_yi": ocf_latest_yi,
        "debt_ratio_pct": debt_ratio_pct,
        "pe_ttm": quote.get("pe_ttm"),
        "pb": quote.get("pb"),
        "market_cap_yi": quote.get("market_cap_yi"),
        "spread_score": spread_score,
        "quality_score": quality_score,
        "fundamental_score": fundamental_score,
        "annual_financials": recent_5y_fins,
    }
