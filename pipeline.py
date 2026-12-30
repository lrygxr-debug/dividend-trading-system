"""
红利防御仓 V2.0 — 端到端分析编排器 (Pipeline)
串联：数据拉取(含正值等比复权) -> 可持续股息与质量 -> 极简250日年线/60日波动 -> 三级分红安全门禁(TrapGuard)
     -> 同源 V2.0 权重与 50% 防御仓配置(含 ETF 穿透与整手) -> 同源历史回测 -> 随机蒙特卡洛推演 -> 落盘报告与离线看板
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from config.stock_pool import DATA_FETCH_CONFIG, STOCK_POOL, STRATEGY_CONFIG
from data.fetcher import MarketDataFetcher
from engine.backtest import run_portfolio_backtest
from engine.commentary import build_daily_briefing, write_daily_viewpoint_markdown
from engine.fundamental import analyze_fundamental_and_spread
from engine.market_seesaw import analyze_broad_market, analyze_stock_correlation
from engine.policy import compute_v2_weight_score
from engine.review import portfolio_risk, review_asset
from engine.tax_and_position import (
    build_portfolio_allocations,
    compute_fifo_tax_impact,
    simulate_dividend_freedom,
)
from engine.technical import compute_indicators, summarize_trend_vol

logger = logging.getLogger(__name__)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

STATUS_PRIORITY = {
    "ELIGIBLE": 80,
    "BOND_PARK": 50,
    "PAUSE_REVIEW": 20,
    "TRAP_EXIT": 10,
}


def _clean_num(v: Any, digits: int = 3) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v) or np.isinf(v):
            return None
        return round(float(v), digits)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return v


def _export_kline_series(ind_df: pd.DataFrame, max_bars: int = 260) -> List[Dict[str, Any]]:
    """导出极简正值等比前复权 K 线 + 250 日年线（TrapGuard）+ 120日/60周纯观察线。"""
    if ind_df is None or ind_df.empty:
        return []
    sub = ind_df.tail(max_bars)
    out = []
    for _, r in sub.iterrows():
        out.append({
            "d": str(r["date"])[:10],
            "o": _clean_num(r["open"], 3),
            "h": _clean_num(r["high"], 3),
            "l": _clean_num(r["low"], 3),
            "c": _clean_num(r["close"], 3),
            "s250": _clean_num(r.get("sma250"), 3),
            "s120": _clean_num(r.get("sma120"), 3),
            "s60": _clean_num(r.get("sma60"), 3),
        })
    return out


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(x) for x in obj]
    if isinstance(obj, (np.floating, float)):
        return None if (np.isnan(obj) or np.isinf(obj)) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def run_full_pipeline(
    force_refresh: bool = False,
    total_capital: float = STRATEGY_CONFIG["default_portfolio_capital_rmb"],
    run_backtest: bool = True,
) -> Dict[str, Any]:
    """执行完整 V2.0 分析流程并落盘 JSON、Markdown 与单文件离线 HTML 看板。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fetcher = MarketDataFetcher()
    bundle = fetcher.fetch_all(force_refresh=force_refresh)

    treasury_df = bundle["treasury"]
    quotes = bundle["quotes"]
    klines_qfq = bundle["klines_qfq"]
    klines_raw = bundle["klines_raw"]
    klines_week = bundle["klines_week"]
    dividends = bundle["dividends"]
    financials = bundle["financials"]

    # 1. 客观大盘背景（0% 权重）
    market_summary = analyze_broad_market(klines_qfq)
    as_of_date = market_summary["as_of"]

    # 2. 中国 10 年期国债收益率锚
    t_cut = (pd.to_datetime(treasury_df["date"].iloc[-1]) - pd.DateOffset(years=10)).strftime("%Y-%m-%d")
    t10 = treasury_df[treasury_df["date"] >= t_cut].copy()
    t10["ym"] = t10["date"].str[:7]
    t10_monthly = t10.groupby("ym", as_index=False).last()
    treasury_summary = {
        "as_of": str(treasury_df["date"].iloc[-1])[:10],
        "latest_2y": _clean_num(treasury_df["yield_2y"].iloc[-1], 4),
        "latest_5y": _clean_num(treasury_df["yield_5y"].iloc[-1], 4),
        "latest_10y": _clean_num(treasury_df["yield_10y"].iloc[-1], 4),
        "latest_30y": _clean_num(treasury_df["yield_30y"].iloc[-1], 4),
        "avg_10y_over_10yr": _clean_num(float(t10["yield_10y"].mean()), 4),
        "min_10y_over_10yr": _clean_num(float(t10["yield_10y"].min()), 4),
        "max_10y_over_10yr": _clean_num(float(t10["yield_10y"].max()), 4),
        "monthly_history": [
            {"date": str(r["date"]), "y10": _clean_num(r["yield_10y"], 3), "y2": _clean_num(r["yield_2y"], 3)}
            for _, r in t10_monthly.iterrows()
        ],
    }

    # 3. 逐一执行估值、波动/年线、相关性观察与三级安全门禁
    analyzed_assets: List[Dict[str, Any]] = []
    for asset in STOCK_POOL:
        pos_qfq = klines_qfq.get(asset.code)
        raw = klines_raw.get(asset.code)
        wk = klines_week.get(asset.code)
        div = dividends.get(asset.code)
        fin = financials.get(asset.code, {})
        qt = quotes.get(asset.code, {})

        fund = analyze_fundamental_and_spread(asset, raw, pos_qfq, div, fin, qt, treasury_df, as_of_date=as_of_date)
        daily_ind = compute_indicators(pos_qfq) if pos_qfq is not None and not pos_qfq.empty else pd.DataFrame()
        weekly_ind = compute_indicators(wk) if wk is not None and not wk.empty else pd.DataFrame()
        trend_vol = summarize_trend_vol(daily_ind, weekly_ind)
        corr_obs = analyze_stock_correlation(asset, pos_qfq, klines_qfq)

        if asset.asset_type == "cash_bond_etf":
            review = {
                "status": "BOND_PARK",
                "status_label": "泊车/防御底仓",
                "dates": {"treasury": treasury_summary["as_of"]},
                "flags": [],
                "info_notes": [],
                "trap_reasons": [],
                "below_sma250": False,
                "review_exit": False,
            }
            v2_score = 0.0
        else:
            review = review_asset(
                asset, fund, qt, pos_qfq, raw, wk, fin, div,
                as_of_date, treasury_summary["as_of"], trend_vol,
            )
            v2_score = (
                compute_v2_weight_score(fund["effective_spread"], fund["quality_score"], trend_vol["vol_60d_annual"])
                if review["status"] == "ELIGIBLE"
                else 0.0
            )
        fund["review"] = review

        sig = {
            "status": review["status"],
            "status_label": review["status_label"],
            "priority": STATUS_PRIORITY.get(review["status"], 0),
            "v2_weight_score": v2_score,
            "flags": review["flags"],
            "info_notes": review.get("info_notes", []),
            "trap_reasons": review.get("trap_reasons", []),
        }

        is_etf = asset.asset_type != "stock"
        cur_dy = float(fund.get("effective_div_yield") or 0.0)
        tax_scenarios = {
            "no_ex_div": compute_fifo_tax_impact(cur_dy, 20, annual_turnover=0.2, is_etf=is_etf, crossed_ex_div=False),
            "lt_30d": compute_fifo_tax_impact(cur_dy, 15, annual_turnover=0.5, is_etf=is_etf, crossed_ex_div=True),
            "1_12m": compute_fifo_tax_impact(cur_dy, 180, annual_turnover=0.2, is_etf=is_etf, crossed_ex_div=True),
            "gt_1y": compute_fifo_tax_impact(cur_dy, 400, annual_turnover=0.1, is_etf=is_etf, crossed_ex_div=True),
        }

        analyzed_assets.append({
            "asset": asset.to_dict(),
            "quote": qt,
            "fundamental": fund,
            "trend_vol": trend_vol,
            "correlation": corr_obs,
            "signal": sig,
            "tax_scenarios": tax_scenarios,
            "charts": {
                "daily": _export_kline_series(daily_ind, max_bars=DATA_FETCH_CONFIG["kline_export_daily_bars"]),
                "weekly": _export_kline_series(weekly_ind, max_bars=DATA_FETCH_CONFIG["kline_export_weekly_bars"]),
            },
        })

    # 4. 生成 50% 红利防御仓三大配置方案（硬排除待复核/退出标的 + ETF 穿透风控）
    allocation_plans = build_portfolio_allocations(analyzed_assets, total_capital=total_capital)

    # 5. 同源 V2.0 历史回测
    backtest_result = (
        run_portfolio_backtest(klines_qfq, klines_raw, dividends, treasury_df)
        if run_backtest
        else {"available": False}
    )

    bt_universe = [u["code"] for u in backtest_result.get("universe", [])] if backtest_result.get("available") else None
    portfolio_risk(allocation_plans, analyzed_assets, klines_qfq, bt_universe)

    # 6. 随机蒙特卡洛股息覆盖推演
    equity_assets = [a for a in analyzed_assets if not a["fundamental"].get("is_bond_cash")]
    eligible_assets = [a for a in equity_assets if a["signal"]["status"] == "ELIGIBLE"]
    avg_pool_yield = float(np.mean([a["fundamental"]["effective_div_yield"] for a in equity_assets])) if equity_assets else 4.2
    avg_pool_spread = float(np.mean([a["fundamental"]["effective_spread"] for a in equity_assets])) if equity_assets else 0.0
    avg_elig_spread = float(np.mean([a["fundamental"]["effective_spread"] for a in eligible_assets])) if eligible_assets else 0.0

    freedom_sim = simulate_dividend_freedom(
        initial_capital=total_capital,
        annual_contribution=STRATEGY_CONFIG["default_annual_contribution_rmb"],
        target_annual_expense=STRATEGY_CONFIG["default_annual_expense_rmb"],
        dividend_yield_pct=round(avg_pool_yield, 2),
    )

    status_counts: Dict[str, int] = {}
    for a in equity_assets:
        st = a["signal"]["status"]
        status_counts[st] = status_counts.get(st, 0) + 1

    summary_dict = {
        "version": STRATEGY_CONFIG["version"],
        "sleeve_role": STRATEGY_CONFIG["sleeve_role"],
        "total_pool_count": len(analyzed_assets),
        "equity_count": len(equity_assets),
        "bond_cash_count": len(analyzed_assets) - len(equity_assets),
        "eligible_count": status_counts.get("ELIGIBLE", 0),
        "pause_review_count": status_counts.get("PAUSE_REVIEW", 0),
        "trap_exit_count": status_counts.get("TRAP_EXIT", 0),
        "below_sma250_count": sum(1 for a in equity_assets if a["trend_vol"].get("below_sma250")),
        "latest_cgb_10y": treasury_summary["latest_10y"],
        "raw_avg_pool_div_yield": round(float(np.mean([a["fundamental"]["current_div_yield"] for a in equity_assets])), 2),
        "raw_avg_pool_spread": round(float(np.mean([a["fundamental"]["current_spread"] for a in equity_assets])), 2),
        "avg_pool_div_yield": round(avg_pool_yield, 2),
        "avg_pool_spread": round(avg_pool_spread, 2),
        "avg_eligible_spread": round(avg_elig_spread, 2),
        "status_counts": status_counts,
    }

    daily_viewpoint = build_daily_briefing(
        as_of_date=as_of_date,
        summary=summary_dict,
        treasury=treasury_summary,
        market=market_summary,
        assets=analyzed_assets,
        allocation_plans=allocation_plans,
    )

    report = _sanitize_for_json({
        "version": STRATEGY_CONFIG["version"],
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "as_of_date": as_of_date,
        "strategy_config": STRATEGY_CONFIG,
        "summary": summary_dict,
        "treasury": treasury_summary,
        "market": market_summary,
        "daily_viewpoint": daily_viewpoint,
        "assets": analyzed_assets,
        "allocation_plans": allocation_plans,
        "freedom_simulation": freedom_sim,
        "backtest": backtest_result,
    })

    json_path = OUTPUT_DIR / "system_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    _write_markdown_report(report, OUTPUT_DIR / "daily_trading_plan.md")
    write_daily_viewpoint_markdown(report, OUTPUT_DIR / "daily_viewpoint.md")

    from build_dashboard import TEMPLATE_PATH, build_dashboard
    if TEMPLATE_PATH.exists():
        build_dashboard(report=report)
    else:
        logger.warning("Dashboard template missing at %s, skipping HTML build.", TEMPLATE_PATH)

    return report


def _write_markdown_report(report: Dict[str, Any], path: Path) -> None:
    s = report["summary"]
    bt = report.get("backtest") or {}
    plan_a = (report.get("allocation_plans") or {}).get("A_retail_core") or {}
    risk_a = plan_a.get("risk") or {}

    eqs = [a for a in report["assets"] if not a["fundamental"].get("is_bond_cash")]
    eqs.sort(key=lambda x: (x["signal"]["priority"], x["signal"]["v2_weight_score"]), reverse=True)
    lines = [
        f"# 红利防御仓 V{report.get('version', '2.0.2')} · 体检与再平衡报告（{report['as_of_date']}）",
        "",
        "## 一、核心概览（50% 红利防御仓 · 零技术择时噪音）",
        f"- **中国 10 年期国债收益率**：`{s['latest_cgb_10y']:.4f}%`（近10年均值 `{report['treasury']['avg_10y_over_10yr']:.2f}%`）",
        f"- **安全门禁体检**：可配置 `{s['eligible_count']}` 只 ｜ 暂停新增 `{s['pause_review_count']}` 只 ｜ **TrapGuard 硬退出 `{s['trap_exit_count']}` 只** ｜ 低于 250 日年线 `{s['below_sma250_count']}` 只",
        f"- **池均有效股息率 / 有效利差**：`{s['avg_pool_div_yield']:.2f}%` / **`+{s['avg_pool_spread']:.2f}%`**（通过门禁均值 **`+{s['avg_eligible_spread']:.2f}%`**）",
        f"- **宏观背景观察（0%权重）**：{report['market']['regime_label']}",
        "",
        f"## 二、精选 {len(eqs)} 只红利权益安全体检与 V{report.get('version', '2.0.2')} 排序",
        "| 代码 | 名称 | 大类行业 | 现价 | 有效息率 | 有效利差 | 3年DPS增 | 5年ROE | 60日波动 | 距250日年线 | V2权重分 | 门禁状态 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in eqs:
        a, f, tv, sig = item["asset"], item["fundamental"], item["trend_vol"], item["signal"]
        cagr_s = f"{f['dps_3y_cagr_pct']:+.1f}%" if f.get("dps_3y_cagr_pct") is not None else "-"
        roe_s = f"{f['roe_5y_avg']:.1f}%" if f.get("roe_5y_avg") is not None else "-"
        vol_s = f"{tv['vol_60d_pct']:.1f}%" if tv.get("vol_60d_pct") is not None else "-"
        d250_s = f"{tv['dist_sma250_pct']:+.1f}%" if tv.get("dist_sma250_pct") is not None else "-"
        lines.append(
            f"| {a['code']} | {a['name']} | {a['broad_sector']} | ¥{f['current_price']:.2f} | "
            f"{f['effective_div_yield']:.2f}% | +{f['effective_spread']:.2f}% | {cagr_s} | {roe_s} | "
            f"{vol_s} | {d250_s} | {sig['v2_weight_score']:.2f} | **{sig['status_label']}** |"
        )

    if plan_a:
        lines.extend([
            "",
            f"## 三、方案 A 12万级双底仓实操清单（本金 ¥{plan_a['base_capital_rmb']:,.0f}，实际投入 ¥{plan_a['actual_invested_rmb']:,.0f}，闲置零头 ¥{plan_a['idle_cash_rmb']:,.0f}）",
            f"- **真实可执行息率（含零头现金 {plan_a['idle_cash_rate_pct']:.2f}%）**：`{plan_a['expected_portfolio_yield_pct']:.2f}%`（年息 ¥{plan_a['est_annual_dividend_rmb']:,.0f}；纯实买整手静态息率 `{plan_a['actual_static_yield_pct']:.2f}%` / ¥{plan_a['actual_static_dividend_rmb']:,.0f}；理想目标息率 `{plan_a['target_portfolio_yield_pct']:.2f}%`）",
            f"- **权益零头归集至红利 ETF**：`¥{plan_a['swept_to_etf_rmb']:,.0f}` ｜ **ETF 穿透大类行业（实买整手口径）**：{risk_a.get('lookthrough_groups', {})}（上限 ≤35%）",
            f"- **硬排除待复核/退出标的**：{', '.join(x['name'] for x in plan_a.get('excluded_review_stocks', [])) or '无'}",
            "| 代码 | 名称 | 大类行业 | 目标权重 | 实买占比 | 建议整手(100股) | 实买金额 | 有效股息率 |",
            "| --- | --- | --- | ---: | ---: | --- | ---: | ---: |",
        ])
        for h in plan_a.get("holdings", []):
            sw = f"（含归集+{h['swept_lots']}手）" if h.get("swept_lots", 0) > 0 else ""
            lot_txt = f"{h['suggested_lots']}手({h['suggested_shares']}股){sw}" if h["lot_executable"] else "不足1手(已归集至ETF)"
            lines.append(
                f"| {h['code']} | {h['name']} | {h['broad_sector']} | {h['weight_pct']:.2f}% | {h['actual_weight_pct']:.2f}% | "
                f"{lot_txt} | ¥{h['actual_lot_amount_rmb']:,.0f} | {h['div_yield']:.2f}% |"
            )

    if bt.get("available"):
        ms = bt["metrics"]["strategy"]
        m100 = bt["metrics"]["v2_100"]
        mret = bt["metrics"]["retail_plan_a"]
        mar85 = bt["metrics"]["annual_rebal_85"]
        mbh85 = bt["metrics"]["buy_hold_85"]
        mbh = bt["metrics"]["buy_hold"]
        mar = bt["metrics"]["annual_rebal"]
        metf85 = bt["metrics"].get("dividend_etf_85") or {}
        metf = bt["metrics"].get("dividend_etf") or {}
        m300 = bt["metrics"].get("hs300_tr") or bt["metrics"]["hs300_price"]
        b300_label = "沪深300ETF(510300 含息)" if "hs300_tr" in bt["metrics"] else "沪深300指数(不含息)"
        ts = bt["trading_stats"]
        rs = bt["retail_plan_a_stats"]
        lines.extend([
            "",
            f"## 四、V2.0.2 严格因果回测与公平基准对照（{bt['period']}，覆盖 {len(bt['universe'])} 只期初可交易标的，含 10bp 滑点与税费）",
            "| 策略 / 公平对照基准 | 累计收益 | 年化 CAGR | 最大回撤 | 夏普比率 | 卡玛比率 | 最长未创新高(日) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| **V2.0.2 稳健版（85%真现金 + 财年TrapGuard）** | **{ms['total_return_pct']:+.2f}%** | **{ms['cagr_pct']:.2f}%** | **{ms['max_drawdown_pct']:.2f}%** | **{ms['sharpe_ratio']:.2f}** | **{ms['calmar_ratio']:.2f}** | {ms['underwater_days']} |",
            f"| 同池年度等权再平衡（85%真现金公平对照） | {mar85['total_return_pct']:+.2f}% | {mar85['cagr_pct']:.2f}% | {mar85['max_drawdown_pct']:.2f}% | {mar85['sharpe_ratio']:.2f} | {mar85['calmar_ratio']:.2f} | {mar85['underwater_days']} |",
            f"| 同池等权买入持有（85%真现金公平对照） | {mbh85['total_return_pct']:+.2f}% | {mbh85['cagr_pct']:.2f}% | {mbh85['max_drawdown_pct']:.2f}% | {mbh85['sharpe_ratio']:.2f} | {mbh85['calmar_ratio']:.2f} | {mbh85['underwater_days']} |",
            f"| **12万方案A（50%ETF+35%3股+15%真现金+整手归集）** | **{mret['total_return_pct']:+.2f}%** | **{mret['cagr_pct']:.2f}%** | **{mret['max_drawdown_pct']:.2f}%** | **{mret['sharpe_ratio']:.2f}** | **{mret['calmar_ratio']:.2f}** | {mret['underwater_days']} |",
            f"| V2.0.2 全权益版（100%权益） | {m100['total_return_pct']:+.2f}% | {m100['cagr_pct']:.2f}% | {m100['max_drawdown_pct']:.2f}% | {m100['sharpe_ratio']:.2f} | {m100['calmar_ratio']:.2f} | {m100['underwater_days']} |",
            f"| 同池年度等权再平衡（100%权益） | {mar['total_return_pct']:+.2f}% | {mar['cagr_pct']:.2f}% | {mar['max_drawdown_pct']:.2f}% | {mar['sharpe_ratio']:.2f} | {mar['calmar_ratio']:.2f} | {mar['underwater_days']} |",
            f"| 同池等权买入持有（100%权益） | {mbh['total_return_pct']:+.2f}% | {mbh['cagr_pct']:.2f}% | {mbh['max_drawdown_pct']:.2f}% | {mbh['sharpe_ratio']:.2f} | {mbh['calmar_ratio']:.2f} | {mbh['underwater_days']} |",
            f"| 红利ETF 510880（85%真现金 / 100%含息） | {metf85.get('total_return_pct', 0):+.2f}% | {metf85.get('cagr_pct', 0):.2f}% / {metf.get('cagr_pct', 0):.2f}% | {metf85.get('max_drawdown_pct', 0):.2f}% | {metf85.get('sharpe_ratio', 0):.2f} | {metf85.get('calmar_ratio', 0):.2f} | {metf85.get('underwater_days', 0)} |",
            f"| {b300_label} | {m300['total_return_pct']:+.2f}% | {m300['cagr_pct']:.2f}% | {m300['max_drawdown_pct']:.2f}% | {m300['sharpe_ratio']:.2f} | {m300['calmar_ratio']:.2f} | {m300['underwater_days']} |",
            "",
            f"- 稳健版审计指标：实测平均现金 `{ts['avg_cash_pct']}%` ｜ 最高穿透行业 `{ts['max_lt_sector_pct']}%` ｜ TrapGuard 硬退出 `{ts['trap_exit_count']}` 次 ｜ 年化换手 `{ts['annual_turnover_x']}x` ｜ 减超配/轮出红利税 `¥{ts['trim_div_tax_paid_rmb']:,.0f}`（总红利税 `¥{ts['total_div_tax_paid_rmb']:,.0f}`，总佣金印花税 `¥{ts['total_fees_paid_rmb']:,.0f}`）。",
            f"- 12万方案A审计指标：实测平均现金 `{rs['avg_cash_pct']}%` ｜ 最大/期末持股数 `{rs['max_stocks_held']}/{rs['final_stocks_held']}` 只 ｜ 9年总佣金印花税 `¥{rs['total_fees_paid_rmb']:,.0f}` ｜ 9年红利税 `¥{rs['total_div_tax_paid_rmb']:,.0f}`。",
            f"- {bt['method']}",
        ])

    path.write_text("\n".join(lines), encoding="utf-8")
