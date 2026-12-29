"""可复核的风险提示。阈值仅用于复核，不用历史调参决定强制卖出。"""
from collections import defaultdict
import numpy as np
import pandas as pd


def review_asset(asset, fund, quotes, daily, raw, weekly, financials, div, market_day, bond_day, seesaw):
    def last(frame):
        return str(frame.date.iloc[-1])[:10] if frame is not None and len(frame) else None

    ts = str(quotes.get("quote_time") or "")
    quote_day = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}" if ts[:8].isdigit() else None
    dates = dict(quote=quote_day, daily=last(daily), raw=last(raw), weekly=last(weekly),
                 treasury=bond_day, financial=(financials.get("latest") or {}).get("report_date"))
    flags = []
    if any(dates[k] != market_day for k in ("quote", "daily", "raw", "treasury", "weekly")):
        flags.append("行情、K线或国债日期未对齐")
    if not quotes.get("price"):
        flags.append("缺少报价")
    if fund.get("special_dividend_spike"):
        flags.append("高息异常，核对特别分红与价格下跌")
    if asset.is_bank:
        corrs = [seesaw.get(k) for k in ("corr_60d_cyb", "corr_120d_cyb")]
        if any(x is None or x >= 0 for x in corrs):
            flags.append("银行与创业板的负相关未获双窗口支持")
    result = dict(dates=dates, flags=flags, review_exit=False)
    if asset.asset_type != "stock":
        return result

    # 使用最近已结束派息季的完整财年，按报告所属年度聚合，并折算送转。
    years = sorted((financials.get("annual") or []), key=lambda r: r["report_date"], reverse=True)
    if not years or div is None or div.empty:
        flags.append("缺年报或分红数据")
        return result
    year = int(market_day[:4]) - (1 if market_day[5:] >= "09-01" else 2)
    rows = {int(r["report_date"][:4]): r for r in years}
    payouts = defaultdict(float)
    split = 1.0
    for r in div.sort_values("ex_date", ascending=False).itertuples():
        if str(r.ex_date)[:10] > market_day:
            continue
        if pd.notna(r.split_ratio) and r.split_ratio > 1:
            split *= r.split_ratio
        if str(r.report_date)[:4].isdigit() and r.dps > 0:
            payouts[int(str(r.report_date)[:4])] += r.dps / split
    result.update(fiscal_year=year, dps=payouts.get(year), prior_dps=payouts.get(year-1))
    if year not in rows or year not in payouts:
        flags.append("最近可比财年年报或派息待确认")
    cut = year in payouts and payouts[year] < payouts.get(year-1, 0)
    if cut:
        flags.append("可比财年每股分红下降")
    profits = [rows.get(y, {}).get("net_profit_yi") for y in range(year, year-3, -1)]
    decline = all(x is not None for x in profits) and profits[0] < profits[1] < profits[2]
    if decline:
        flags.append("归母利润连续两年下降，核查周期与竞争力")
    if profits[0] is not None and profits[0] <= 0:
        flags.append("年度净利润非正")
    if not asset.is_financial:
        flows = [rows.get(y, {}).get("fcf_yi") for y in (year, year-1)]
        if all(x is not None and x < 0 for x in flows):
            flags.append("连续两年自由现金流为负，核查资本开支与负债")
    else:
        result["capital_note"] = "需另查资本充足率、资产质量或偿付能力，未用工业现金流判定"
    result["review_exit"] = bool(cut and decline)
    return result


def portfolio_risk(plans, assets, klines, universe):
    """只看已覆盖的权益，ETF 不穿透。同步性是共振风险代理，无法识别资金拥挤。"""
    codes = [a["asset"]["code"] for a in assets if not a["fundamental"]["is_bond_cash"]]
    returns = pd.DataFrame({c: klines[c].set_index("date").close for c in codes}).sort_index().pct_change(fill_method=None)
    for plan in plans.values():
        holdings = plan["holdings"]
        weights = {h["code"]: h["weight_pct"] for h in holdings}
        grouped = defaultdict(float)
        for h in holdings:
            sector = h["sector"]
            group = "能源" if sector.startswith("能源") else "金融" if sector in ("保险", "银行") else sector
            grouped[group] += h["weight_pct"]
        risk = dict(groups={k: round(v, 2) for k, v in grouped.items()},
                    backtest_overlap_pct=round(sum(weights.get(c, 0) for c in universe), 2) if universe else None,
                    effective_names=round(10000 / sum(w*w for w in weights.values()), 2) if weights else None)
        selected = [c for c in codes if c in weights]
        coverage = sum(weights[c] for c in selected)
        risk["covered_pct"] = round(coverage, 2)
        for window in (60, 250):
            r = returns[selected].tail(window).dropna()
            if len(r) < window * 0.8 or len(selected) < 2:
                continue
            w = np.array([weights[c] / coverage for c in selected])
            corr = r.corr().to_numpy()
            risk[f"mean_corr_{window}"] = round(float(np.nanmean(corr[np.triu_indices(len(w), 1)])), 3)
            if window == 250:
                pnl = r.to_numpy() @ w
                risk["worst_day_pct"] = round(float(pnl.min() * 100), 2)
                risk["es95_pct"] = round(float(pnl[pnl <= np.quantile(pnl, .05)].mean() * 100), 2)
        plan["risk"] = risk
