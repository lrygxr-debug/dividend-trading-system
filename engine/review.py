"""
V2.0.2 三级分红安全门禁、财年因果 TrapGuard 退出阀与双 ETF 穿透风险监控

状态定义（页面、配置器与回测共享财年常规派息与滞后年线逻辑）：
  - ELIGIBLE     ：通过全部安全体检，进入目标权重与宽带再平衡池；
  - PAUSE_REVIEW ：触发单项风险警报，暂停新增买入，目标配置权重归零（已有持仓仅满 1 年免税批优先轮出）；
  - TRAP_EXIT    ：触发因果价值陷阱硬退出阀（完整财年常规派息同比大降 >25%、超过 540 天停派，
                   或实盘财报利润连降深跌 >25%/亏损 且 连续 5 个交易日收盘低于 SMA250 × 0.97），
                   无视红利税硬性退出。

透明区分两层校验边界：
  1. dividend_trend_gate（财年常规派息 + 停派 + 滞后 250 日年线）：实盘与历史回测 100% 一致；
  2. financial_overlay（最新财报扣非利润连降、连续负 FCF、同财年 >100% 透支派息）：实盘前瞻安全叠加层。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.stock_pool import ETF_SECTOR_LOOKTHROUGH, STOCK_POOL_MAP, STRATEGY_CONFIG, AssetSpec


def _extract_fy_regular_dps(div_df: Optional[pd.DataFrame], market_day: str) -> Dict[int, float]:
    """按最新股本折算截至 market_day 已除息的各完整财年（含 12-31 年报、剔除特别分红）每股常规现金分红。"""
    if div_df is None or div_df.empty:
        return {}
    ddf = div_df[div_df["ex_date"].astype(str).str[:10] <= market_day].sort_values("ex_date", ascending=False)
    payouts: Dict[int, float] = defaultdict(float)
    has_annual: set[int] = set()
    split = 1.0
    for r in ddf.itertuples():
        sr = getattr(r, "split_ratio", 1.0)
        if pd.notna(sr) and float(sr) > 1.0:
            split *= float(sr)
        prof = str(getattr(r, "plan_profile", "") or "")
        if ("特别" in prof) or ("特殊" in prof):
            continue
        rd = str(getattr(r, "report_date", "") or "")
        dps = float(getattr(r, "dps", 0.0) or 0.0)
        if len(rd) >= 4 and rd[:4].isdigit() and dps > 0:
            fy = int(rd[:4])
            payouts[fy] += dps / split
            if len(rd) >= 10 and rd[5:10] == "12-31":
                has_annual.add(fy)
    return {y: round(v, 6) for y, v in payouts.items() if y in has_annual}


def review_asset(
    asset: AssetSpec,
    fund: Dict[str, Any],
    quotes: Dict[str, Any],
    pos_qfq: pd.DataFrame,
    raw: pd.DataFrame,
    weekly: pd.DataFrame,
    financials: Dict[str, Any],
    div: pd.DataFrame,
    market_day: str,
    bond_day: str,
    trend_vol: Dict[str, Any],
) -> Dict[str, Any]:
    """对单只权益标的执行 V2.0.2 分红安全门禁与滞后确认带 TrapGuard 判定。"""
    def _last(frame: Optional[pd.DataFrame]) -> Optional[str]:
        return str(frame["date"].iloc[-1])[:10] if frame is not None and len(frame) else None

    ts = str(quotes.get("quote_time") or "")
    quote_day = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}" if ts[:8].isdigit() else None
    dates = {
        "quote": quote_day,
        "daily": _last(pos_qfq),
        "raw": _last(raw),
        "weekly": _last(weekly),
        "treasury": bond_day,
        "financial": (financials.get("latest") or {}).get("report_date"),
        "financial_notice": (financials.get("latest") or {}).get("notice_date"),
    }

    flags: List[str] = []
    info_notes: List[str] = []
    trap_reasons: List[str] = []
    financial_overlay_flags: List[str] = []

    # 1. 数据完整性、盘中实时报价领先容错与温和国债时差容错
    if any(dates[k] != market_day for k in ("daily", "raw", "weekly")):
        flags.append("日K或周K日期未与大盘基准对齐（可能停牌或缓存残缺）")
    if quote_day and market_day:
        q_diff = (pd.Timestamp(quote_day) - pd.Timestamp(market_day)).days
        max_lead = STRATEGY_CONFIG["quote_max_lead_calendar_days"]
        if q_diff < 0:
            flags.append(f"实时报价日期({quote_day})落后于日线({market_day})")
        elif q_diff > max_lead:
            flags.append(f"实时报价({quote_day})与日线({market_day})跨度过大，请刷新日线")
        elif q_diff > 0:
            info_notes.append(f"盘中实时报价({quote_day})领先最近完整日线({market_day})，属正常盘中状态")
    elif not quote_day:
        flags.append("缺少实时报价时间")
    if bond_day and market_day:
        lag_days = (pd.Timestamp(market_day) - pd.Timestamp(bond_day)).days
        if lag_days > STRATEGY_CONFIG["treasury_max_lag_calendar_days"]:
            flags.append(f"国债收益率滞后 {lag_days} 天，请刷新数据源")
        elif lag_days > 0:
            info_notes.append(f"国债曲线沿用前值（{bond_day}，滞后 {lag_days} 自然日，正常容错）")
    if not quotes.get("price"):
        flags.append("缺少实时报价")

    if fund.get("special_dividend_spike"):
        flags.append("分红显著高于近3–5年中位数（已连续平滑封顶），请核对特别分红公告")

    below_sma250 = bool(trend_vol.get("below_sma250"))
    # 使用非对称滞后确认带（连续 5 日低于 SMA250×0.97），消除 1% 临界日抖动
    below_confirmed = bool(
        trend_vol["below_sma250_confirmed"]
        if "below_sma250_confirmed" in trend_vol
        else below_sma250
    )

    if asset.asset_type != "stock":
        status = "PAUSE_REVIEW" if flags else "ELIGIBLE"
        return {
            "status": status,
            "status_label": "暂停新增，待复核" if status == "PAUSE_REVIEW" else "可配置·核心底仓",
            "dividend_trend_status": status,
            "financial_overlay_flags": [],
            "dates": dates,
            "flags": flags,
            "info_notes": info_notes,
            "trap_reasons": [],
            "below_sma250": below_sma250,
            "below_sma250_confirmed": below_confirmed,
            "review_exit": False,
        }

    # 2. 个股完整财年常规派息与停派体检（与回测 policy.py 100% 同口径）
    fy_dps = _extract_fy_regular_dps(div, market_day)
    stale_div = False
    if div is not None and not div.empty and market_day:
        past_ex = div[div["ex_date"].astype(str).str[:10] <= market_day]
        if not past_ex.empty:
            last_ex = str(past_ex["ex_date"].max())[:10]
            if (pd.Timestamp(market_day) - pd.Timestamp(last_ex)).days > STRATEGY_CONFIG["dividend_stale_days"]:
                stale_div = True

    years = sorted((financials.get("annual") or []), key=lambda r: r["report_date"], reverse=True)
    if not fy_dps:
        flags.append("缺少历史完整财年除息记录")
        return {
            "status": "PAUSE_REVIEW",
            "status_label": "暂停新增，待复核",
            "dividend_trend_status": "PAUSE_REVIEW",
            "financial_overlay_flags": [],
            "dates": dates,
            "flags": flags,
            "info_notes": info_notes,
            "trap_reasons": [],
            "below_sma250": below_sma250,
            "below_sma250_confirmed": below_confirmed,
            "review_exit": False,
        }

    fy_sorted = sorted(fy_dps.keys(), reverse=True)
    year = fy_sorted[0]
    dps_now = fy_dps.get(year)
    dps_prev = fy_dps.get(year - 1) if (year - 1) in fy_dps else (fy_dps.get(fy_sorted[1]) if len(fy_sorted) >= 2 else None)
    dps_yoy_pct = round(((dps_now / dps_prev) - 1.0) * 100.0, 2) if (dps_now is not None and dps_prev and dps_prev > 0) else None

    cut_tol = STRATEGY_CONFIG["dps_cut_review_pct"]
    trap_cut = STRATEGY_CONFIG["trap_exit_dps_cut_pct"]
    trap_prof = STRATEGY_CONFIG["trap_exit_profit_drop_pct"]

    div_severe = False
    div_mild = False
    if stale_div:
        flags.append(f"超过 {STRATEGY_CONFIG['dividend_stale_days']} 天未现金分红（疑似停派）")
        trap_reasons.append("长期停派(>540天)")
        div_severe = True
        div_mild = True
    elif dps_yoy_pct is not None:
        if dps_yoy_pct < -trap_cut:
            flags.append(f"FY{year} 每股常规分红同比大降 {dps_yoy_pct:.1f}%（超 {trap_cut:.0f}% 警戒线）")
            trap_reasons.append(f"常规派息同比大降 {dps_yoy_pct:.1f}%")
            div_severe = True
            div_mild = True
        elif dps_yoy_pct < -cut_tol:
            flags.append(f"FY{year} 每股常规分红同比下降 {dps_yoy_pct:.1f}%（超 {cut_tol:.0f}% 容忍带）")
            div_mild = True

    div_trend_status = "TRAP_EXIT" if (div_severe and below_confirmed) else ("PAUSE_REVIEW" if div_mild else "ELIGIBLE")

    # 3. 实盘财报前瞻安全叠加层（扣非净利润、连续负FCF、透支派息）
    rows_by_year = {int(r["report_date"][:4]): r for r in years if str(r.get("report_date", ""))[:4].isdigit()}
    profit_2y_drop_pct = None
    if not rows_by_year:
        msg = "缺少年度财务质量数据"
        flags.append(msg)
        financial_overlay_flags.append(msg)
    else:
        fin_yr = year if year in rows_by_year else max(rows_by_year.keys())

        def _profit(y: int) -> Optional[float]:
            rec = rows_by_year.get(y) or {}
            val = rec.get("deduct_net_profit_yi")
            return val if val is not None else rec.get("net_profit_yi")

        p0, p1, p2 = _profit(fin_yr), _profit(fin_yr - 1), _profit(fin_yr - 2)
        profit_decline_2y = all(x is not None for x in (p0, p1, p2)) and (p0 < p1 < p2)
        profit_2y_drop_pct = round(((p0 / p2) - 1.0) * 100.0, 2) if (p0 is not None and p2 is not None and p2 > 0) else None

        if p0 is not None and p0 <= 0:
            msg = f"FY{fin_yr} 净利润为负或零（{p0} 亿）"
            flags.append(msg)
            financial_overlay_flags.append(msg)
            trap_reasons.append("年度净利润非正")
        elif profit_decline_2y:
            drop_txt = f"（两年累计 {profit_2y_drop_pct:.1f}%）" if profit_2y_drop_pct is not None else ""
            msg = f"净利润连续两年下滑{drop_txt}，核查周期拐点与护城河"
            flags.append(msg)
            financial_overlay_flags.append(msg)
            if profit_2y_drop_pct is not None and profit_2y_drop_pct < -trap_prof:
                trap_reasons.append(f"利润连续两年深跌 {profit_2y_drop_pct:.1f}%")

        if not asset.is_financial:
            flows = [(rows_by_year.get(y) or {}).get("fcf_yi") for y in (fin_yr, fin_yr - 1)]
            if all(x is not None and x < 0 for x in flows):
                msg = f"FY{fin_yr-1}–FY{fin_yr} 连续两年自由现金流为负，核查资本开支与有息负债"
                flags.append(msg)
                financial_overlay_flags.append(msg)

    capital_note = None
    if asset.is_financial:
        capital_note = "金融股禁用工业FCF；请每半年核查核心一级资本充足率(CET1)、不良率、拨备覆盖率或险企综合偿付能力。"
    elif fund.get("over_payout_flag"):
        pr = fund.get("payout_ratio_pct")
        msg = f"同财年常规派息率达 {pr:.1f}%（>100% 透支派息，已按 EPS×90% 封顶有效股息），需核查净现金覆盖"
        flags.append(msg)
        financial_overlay_flags.append(msg)
    else:
        pr = fund.get("payout_ratio_pct")
        if pr is not None and pr > 90.0:
            info_notes.append(f"同财年派息率约 {pr:.1f}%（偏高，需核对账面净现金是否支撑）")

    # V2.0.2 滞后确认带 TrapGuard 硬退出阀：严重基本面/派息恶化 + 连续 5 日收盘低于 SMA250×0.97
    trigger_trap_exit = bool(trap_reasons and below_confirmed)
    if trigger_trap_exit:
        status = "TRAP_EXIT"
        status_label = "退出阀触发（TrapGuard）"
    elif flags:
        status = "PAUSE_REVIEW"
        status_label = "暂停新增，待复核"
    else:
        status = "ELIGIBLE"
        status_label = "可配置·通过体检"

    return {
        "status": status,
        "status_label": status_label,
        "dividend_trend_status": div_trend_status,
        "financial_overlay_flags": financial_overlay_flags,
        "dates": dates,
        "fiscal_year": year,
        "dps": dps_now,
        "prior_dps": dps_prev,
        "dps_yoy_pct": dps_yoy_pct,
        "profit_2y_drop_pct": profit_2y_drop_pct,
        "below_sma250": below_sma250,
        "below_sma250_confirmed": below_confirmed,
        "flags": flags,
        "info_notes": info_notes,
        "trap_reasons": trap_reasons,
        "capital_note": capital_note,
        "review_exit": trigger_trap_exit,
    }


def compute_lookthrough_sectors(holdings: List[Dict[str, Any]], weight_key: str = "weight_pct") -> Dict[str, float]:
    """将双底仓红利 ETF（510880 / 515450）穿透至大类行业，与个股直接暴露相加，输出真实大类行业权重(%)。"""
    sectors: Dict[str, float] = defaultdict(float)
    for h in holdings:
        code = h["code"]
        w = float(h.get(weight_key) or 0.0)
        if w <= 0:
            continue
        if code in ETF_SECTOR_LOOKTHROUGH:
            for sec, ratio in ETF_SECTOR_LOOKTHROUGH[code].items():
                sectors[sec] += w * ratio
        else:
            spec = STOCK_POOL_MAP.get(code)
            bsec = spec.broad_sector if spec else h.get("broad_sector", h.get("sector", "其他"))
            sectors[bsec] += w
    return {k: round(v, 2) for k, v in sorted(sectors.items(), key=lambda kv: -kv[1]) if v >= 0.05}


def portfolio_risk(
    plans: Dict[str, Any],
    assets: List[Dict[str, Any]],
    klines_pos: Dict[str, pd.DataFrame],
    backtest_universe: Optional[List[str]] = None,
) -> None:
    """计算组合直接/穿透大类行业分布（含目标权重与真实整手权重）、有效集中度与危机日相关性压力诊断。"""
    eq_codes = [a["asset"]["code"] for a in assets if not a["fundamental"].get("is_bond_cash")]
    ret_map = {}
    for c in eq_codes:
        df = klines_pos.get(c)
        if df is not None and not df.empty:
            ret_map[c] = df.set_index("date")["close"].pct_change(fill_method=None)
    returns = pd.DataFrame(ret_map).sort_index()
    hs300_df = klines_pos.get("000300")
    hs300_ret = hs300_df.set_index("date")["close"].pct_change(fill_method=None) if hs300_df is not None else None

    for plan in plans.values():
        holdings = plan["holdings"]
        weights = {h["code"]: float(h.get("actual_weight_pct", h["weight_pct"])) for h in holdings}
        direct_groups: Dict[str, float] = defaultdict(float)
        for h in holdings:
            spec = STOCK_POOL_MAP.get(h["code"])
            bsec = spec.broad_sector if spec else h.get("sector", "其他")
            direct_groups[bsec] += float(h.get("actual_weight_pct", h["weight_pct"]))

        target_lookthrough = compute_lookthrough_sectors(holdings, weight_key="weight_pct")
        actual_lookthrough = compute_lookthrough_sectors(holdings, weight_key="actual_weight_pct")
        idle_pct = float(plan.get("idle_cash_pct") or 0.0)
        if idle_pct >= 0.05:
            actual_lookthrough["现金债基"] = round(actual_lookthrough.get("现金债基", 0.0) + idle_pct, 2)
            actual_lookthrough = {k: v for k, v in sorted(actual_lookthrough.items(), key=lambda kv: -kv[1])}

        eq_only_lt = {k: v for k, v in actual_lookthrough.items() if k != "现金债基"}
        max_eq_sec, max_eq_pct = (max(eq_only_lt.items(), key=lambda kv: kv[1]) if eq_only_lt else ("--", 0.0))

        w_sq = sum(w * w for w in weights.values()) + (idle_pct * idle_pct)
        risk: Dict[str, Any] = {
            "direct_groups": {k: round(v, 2) for k, v in sorted(direct_groups.items(), key=lambda kv: -kv[1])},
            "target_lookthrough_groups": target_lookthrough,
            "lookthrough_groups": actual_lookthrough,
            "max_equity_sector": max_eq_sec,
            "max_equity_sector_pct": round(max_eq_pct, 2),
            "sector_cap_breached": bool(max_eq_pct > STRATEGY_CONFIG["max_lookthrough_sector_weight"] * 100.0 + 0.5),
            "effective_names": round(10000.0 / w_sq, 2) if w_sq > 0 else None,
            "backtest_overlap_pct": (
                round(sum(weights.get(c, 0.0) for c in backtest_universe), 2) if backtest_universe else None
            ),
        }

        selected = [c for c in eq_codes if c in weights and weights[c] > 0 and c in returns.columns]
        coverage = sum(weights[c] for c in selected)
        risk["covered_pct"] = round(coverage, 2)

        for window in (60, 250):
            r = returns[selected].tail(window).dropna() if len(selected) >= 2 else pd.DataFrame()
            if len(r) < int(window * 0.8) or coverage <= 0:
                continue
            w = np.array([weights[c] / coverage for c in selected])
            corr = r.corr().to_numpy()
            risk[f"mean_corr_{window}"] = round(float(np.nanmean(corr[np.triu_indices(len(w), 1)])), 3)
            if window == 250:
                pnl = r.to_numpy() @ w
                risk["worst_day_pct"] = round(float(pnl.min() * 100.0), 2)
                risk["es95_pct"] = round(float(pnl[pnl <= np.quantile(pnl, 0.05)].mean() * 100.0), 2)

        if hs300_ret is not None and len(selected) >= 2:
            sub = returns[selected].join(hs300_ret.rename("hs300"), how="inner").tail(750).dropna()
            if len(sub) >= 120:
                q05 = sub["hs300"].quantile(0.05)
                stress_r = sub[sub["hs300"] <= q05][selected]
                if len(stress_r) >= 15:
                    sc = stress_r.corr().to_numpy()
                    risk["stress_mean_corr"] = round(float(np.nanmean(sc[np.triu_indices(len(selected), 1)])), 3)

        plan["risk"] = risk
