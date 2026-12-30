"""
V2.0 三级分红安全门禁、因果 TrapGuard 退出阀与 ETF 穿透风险监控

状态定义（页面、配置器与回测 100% 统一）：
  - ELIGIBLE     ：通过全部安全体检，进入目标权重与宽带再平衡池；
  - PAUSE_REVIEW ：触发单项风险警报，暂停新增买入，目标配置权重归零（已有持仓复核公告）；
  - TRAP_EXIT    ：触发因果价值陷阱硬退出阀（大幅削减派息或利润连续深跌/亏损 且 跌破 250 日年线），
                   触发硬性退出信号，杜绝「卖赢家补陷阱」造成永久本金损失。

修复旧版三大工程缺陷：
  1. 中债收益率允许 T-1 / 跨周末滞后（<= 4 个自然日），根治 15:30 抓取锁死全池的炸弹；
  2. 动态按最新已完整派息财年对比，消除 09-01 硬切点带来的半年盲区；
  3. 对常规 DPS 同比变化引入 5% 汇率/小数容忍带，避免港币分红央企（中海油/中移动）被误杀；
  4. 组合风险分析同时输出直接行业分布与穿透 510880 后的真实大类行业分布，以及危机日相关性压力诊断。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.stock_pool import ETF_SECTOR_LOOKTHROUGH, STOCK_POOL_MAP, STRATEGY_CONFIG, AssetSpec


def _extract_fy_regular_dps(div_df: Optional[pd.DataFrame], market_day: str) -> Dict[int, float]:
    """按最新股本折算截至 market_day 已除息的各完整财年（含 12-31 年报）每股现金分红。"""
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
    """对单只权益标的执行 V2.0 分红安全门禁与 TrapGuard 判定。"""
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

    # 1. 数据完整性、盘中实时报价领先容错与温和国债时差容错
    if any(dates[k] != market_day for k in ("daily", "raw", "weekly")):
        flags.append("日K或周K日期未与大盘基准对齐（可能停牌或缓存残缺）")
    if quote_day and market_day:
        q_diff = (pd.Timestamp(quote_day) - pd.Timestamp(market_day)).days
        if q_diff < 0:
            flags.append(f"实时报价日期({quote_day})落后于日线({market_day})")
        elif q_diff > 3:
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

    if asset.asset_type != "stock":
        status = "PAUSE_REVIEW" if flags else "ELIGIBLE"
        return {
            "status": status,
            "status_label": "暂停新增，待复核" if status == "PAUSE_REVIEW" else "可配置·核心底仓",
            "dates": dates,
            "flags": flags,
            "info_notes": info_notes,
            "trap_reasons": [],
            "below_sma250": below_sma250,
            "review_exit": False,
        }

    # 2. 个股基本面与完整财年派息体检
    years = sorted((financials.get("annual") or []), key=lambda r: r["report_date"], reverse=True)
    fy_dps = _extract_fy_regular_dps(div, market_day)
    if not years or not fy_dps:
        flags.append("缺少完整年报或历史除息记录")
        return {
            "status": "PAUSE_REVIEW",
            "status_label": "暂停新增，待复核",
            "dates": dates,
            "flags": flags,
            "info_notes": info_notes,
            "trap_reasons": [],
            "below_sma250": below_sma250,
            "review_exit": False,
        }

    rows_by_year = {int(r["report_date"][:4]): r for r in years if str(r.get("report_date", ""))[:4].isdigit()}
    common_years = sorted(set(rows_by_year.keys()) & set(fy_dps.keys()), reverse=True)
    if not common_years:
        year = max(fy_dps.keys())
        flags.append(f"财年 {year} 年报与分红尚未完整匹配")
        return {
            "status": "PAUSE_REVIEW",
            "status_label": "暂停新增，待复核",
            "dates": dates,
            "flags": flags,
            "info_notes": info_notes,
            "trap_reasons": [],
            "below_sma250": below_sma250,
            "review_exit": False,
        }

    year = common_years[0]
    dps_now = fy_dps.get(year)
    dps_prev = fy_dps.get(year - 1)
    dps_yoy_pct = round(((dps_now / dps_prev) - 1.0) * 100.0, 2) if (dps_now is not None and dps_prev and dps_prev > 0) else None

    cut_tol = STRATEGY_CONFIG["dps_cut_review_pct"]
    trap_cut = STRATEGY_CONFIG["trap_exit_dps_cut_pct"]
    trap_prof = STRATEGY_CONFIG["trap_exit_profit_drop_pct"]

    if dps_yoy_pct is not None:
        if dps_yoy_pct < -trap_cut:
            flags.append(f"FY{year} 每股常规分红同比大降 {dps_yoy_pct:.1f}%（超 {trap_cut:.0f}% 警戒线）")
            trap_reasons.append(f"常规派息同比大降 {dps_yoy_pct:.1f}%")
        elif dps_yoy_pct < -cut_tol:
            flags.append(f"FY{year} 每股分红同比下降 {dps_yoy_pct:.1f}%（超 {cut_tol:.0f}% 容忍带）")

    # 盈利体检：优先使用扣非归母净利润（存在时），否则回退归母净利润
    def _profit(y: int) -> Optional[float]:
        rec = rows_by_year.get(y) or {}
        val = rec.get("deduct_net_profit_yi")
        return val if val is not None else rec.get("net_profit_yi")

    p0, p1, p2 = _profit(year), _profit(year - 1), _profit(year - 2)
    profit_decline_2y = all(x is not None for x in (p0, p1, p2)) and (p0 < p1 < p2)
    profit_2y_drop_pct = round(((p0 / p2) - 1.0) * 100.0, 2) if (p0 is not None and p2 is not None and p2 > 0) else None

    if p0 is not None and p0 <= 0:
        flags.append(f"FY{year} 净利润为负或零（{p0} 亿）")
        trap_reasons.append("年度净利润非正")
    elif profit_decline_2y:
        drop_txt = f"（两年累计 {profit_2y_drop_pct:.1f}%）" if profit_2y_drop_pct is not None else ""
        flags.append(f"净利润连续两年下滑{drop_txt}，核查周期拐点与护城河")
        if profit_2y_drop_pct is not None and profit_2y_drop_pct < -trap_prof:
            trap_reasons.append(f"利润连续两年深跌 {profit_2y_drop_pct:.1f}%")

    # 行业差异化现金流/资本安全提示
    capital_note = None
    if asset.is_financial:
        capital_note = "金融股禁用工业FCF；请每半年核查核心一级资本充足率(CET1)、不良率、拨备覆盖率或险企综合偿付能力。"
    else:
        flows = [(rows_by_year.get(y) or {}).get("fcf_yi") for y in (year, year - 1)]
        if all(x is not None and x < 0 for x in flows):
            flags.append(f"FY{year-1}–FY{year} 连续两年自由现金流为负，核查资本开支与有息负债")
        pr = fund.get("payout_ratio_pct")
        if pr is not None and pr > 98.0:
            info_notes.append(f"当前派息率约 {pr:.1f}%（偏高，需核对账面净现金是否支撑）")

    # V2.0 因果 TrapGuard 硬退出阀：严重基本面/派息恶化 + 收盘价跌破 250 日年线
    trigger_trap_exit = bool(trap_reasons and below_sma250)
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
        "dates": dates,
        "fiscal_year": year,
        "dps": dps_now,
        "prior_dps": dps_prev,
        "dps_yoy_pct": dps_yoy_pct,
        "profit_2y_drop_pct": profit_2y_drop_pct,
        "below_sma250": below_sma250,
        "flags": flags,
        "info_notes": info_notes,
        "trap_reasons": trap_reasons,
        "capital_note": capital_note,
        "review_exit": trigger_trap_exit,
    }


def compute_lookthrough_sectors(holdings: List[Dict[str, Any]]) -> Dict[str, float]:
    """将红利 ETF（510880）穿透至大类行业，与个股直接暴露相加，输出真实大类行业权重(%)。"""
    sectors: Dict[str, float] = defaultdict(float)
    for h in holdings:
        code = h["code"]
        w = float(h["weight_pct"])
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
    """计算组合直接/穿透大类行业分布、有效集中度、常态与危机日（沪深300最差5%）尾部风险。"""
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
        weights = {h["code"]: float(h["weight_pct"]) for h in holdings}
        direct_groups: Dict[str, float] = defaultdict(float)
        for h in holdings:
            spec = STOCK_POOL_MAP.get(h["code"])
            bsec = spec.broad_sector if spec else h.get("sector", "其他")
            direct_groups[bsec] += float(h["weight_pct"])

        lookthrough = compute_lookthrough_sectors(holdings)
        max_lt_sec, max_lt_pct = (max(lookthrough.items(), key=lambda kv: kv[1]) if lookthrough else ("--", 0.0))
        eq_only_lt = {k: v for k, v in lookthrough.items() if k != "现金债基"}
        max_eq_sec, max_eq_pct = (max(eq_only_lt.items(), key=lambda kv: kv[1]) if eq_only_lt else ("--", 0.0))

        risk: Dict[str, Any] = {
            "direct_groups": {k: round(v, 2) for k, v in sorted(direct_groups.items(), key=lambda kv: -kv[1])},
            "lookthrough_groups": lookthrough,
            "max_equity_sector": max_eq_sec,
            "max_equity_sector_pct": round(max_eq_pct, 2),
            "sector_cap_breached": bool(max_eq_pct > STRATEGY_CONFIG["max_lookthrough_sector_weight"] * 100.0 + 0.5),
            "effective_names": round(10000.0 / sum(w * w for w in weights.values()), 2) if weights else None,
            "backtest_overlap_pct": (
                round(sum(weights.get(c, 0.0) for c in backtest_universe), 2) if backtest_universe else None
            ),
        }

        selected = [c for c in eq_codes if c in weights and c in returns.columns]
        coverage = sum(weights[c] for c in selected)
        risk["covered_pct"] = round(coverage, 2)

        for window in (60, 250):
            r = returns[selected].tail(window).dropna() if len(selected) >= 2 else pd.DataFrame()
            if len(r) < int(window * 0.8):
                continue
            w = np.array([weights[c] / coverage for c in selected])
            corr = r.corr().to_numpy()
            risk[f"mean_corr_{window}"] = round(float(np.nanmean(corr[np.triu_indices(len(w), 1)])), 3)
            if window == 250:
                pnl = r.to_numpy() @ w
                risk["worst_day_pct"] = round(float(pnl.min() * 100.0), 2)
                risk["es95_pct"] = round(float(pnl[pnl <= np.quantile(pnl, 0.05)].mean() * 100.0), 2)

        # 危机相关性压力诊断（近 3 年沪深300最差5%暴跌日）
        if hs300_ret is not None and len(selected) >= 2:
            sub = returns[selected].join(hs300_ret.rename("hs300"), how="inner").tail(750).dropna()
            if len(sub) >= 120:
                q05 = sub["hs300"].quantile(0.05)
                stress_r = sub[sub["hs300"] <= q05][selected]
                if len(stress_r) >= 15:
                    sc = stress_r.corr().to_numpy()
                    risk["stress_mean_corr"] = round(float(np.nanmean(sc[np.triu_indices(len(selected), 1)])), 3)

        plan["risk"] = risk
