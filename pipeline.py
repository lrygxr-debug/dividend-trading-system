"""
红利股交易系统 — 端到端分析编排器 (Pipeline)
串联：数据拉取 -> 基本面与十年股债利差 -> 大盘与银行跷跷板 -> 洪灏四维技术共振(日/周双周期)
     -> 仓位/FIFO分红税/复利推演 -> 固定池模拟 -> 导出结构化JSON与每日交易计划报告
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from config.stock_pool import DATA_FETCH_CONFIG, STOCK_POOL, STRATEGY_CONFIG
from engine.review import review_asset, portfolio_risk
from data.fetcher import MarketDataFetcher
from engine.backtest import compute_signal_hit_rate_stats, run_portfolio_backtest
from engine.commentary import (
    build_realtime_comparison_and_viewpoints,
    write_daily_viewpoint_markdown,
)
from engine.fundamental import analyze_fundamental_and_spread
from engine.market_seesaw import analyze_broad_market, analyze_stock_seesaw
from engine.tax_and_position import (
    build_portfolio_allocations,
    compute_fifo_tax_impact,
    simulate_dividend_freedom,
)
from engine.technical import compute_indicators, synthesize_signal

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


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


def _export_kline_series(ind_df: pd.DataFrame, max_bars: int = 160) -> List[Dict[str, Any]]:
    """导出用于交互式 K 线 + 7级均线 + MA120 + 布林/肯特纳 + RSI(6/14) + MACD + ADX 的轻量序列。"""
    if ind_df is None or ind_df.empty:
        return []
    sub = ind_df.tail(max_bars)
    out = []
    for _, r in sub.iterrows():
        out.append(
            {
                "d": str(r["date"]),
                "o": _clean_num(r["open"], 3),
                "h": _clean_num(r["high"], 3),
                "l": _clean_num(r["low"], 3),
                "c": _clean_num(r["close"], 3),
                "v": _clean_num(r["volume"], 0),
                "e5": _clean_num(r["ema5"], 3),
                "e10": _clean_num(r["ema10"], 3),
                "e20": _clean_num(r["ema20"], 3),
                "s50": _clean_num(r["sma50"], 3),
                "s60": _clean_num(r["sma60"], 3),
                "s100": _clean_num(r["sma100"], 3),
                "s120": _clean_num(r["sma120"], 3),
                "s200": _clean_num(r["sma200"], 3),
                "s250": _clean_num(r["sma250"], 3),
                "bbu": _clean_num(r["bb_upper"], 3),
                "bbl": _clean_num(r["bb_lower"], 3),
                "kcu": _clean_num(r["kc_upper"], 3),
                "kcl": _clean_num(r["kc_lower"], 3),
                "vwap": _clean_num(r["vwap20"], 3),
                "r6": _clean_num(r["rsi6"], 1),
                "r14": _clean_num(r["rsi14"], 1),
                "dif": _clean_num(r["macd_dif"], 4),
                "dea": _clean_num(r["macd_dea"], 4),
                "hist": _clean_num(r["macd_hist"], 4),
                "adx": _clean_num(r["adx14"], 1),
                "atr": _clean_num(r["atr14"], 3),
                "gc": bool(r.get("macd_golden_cross", False)),
                "dc": bool(r.get("macd_death_cross", False)),
            }
        )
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
    """执行完整分析流程并落盘 JSON + Markdown 报告。"""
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

    # 1. 大盘宏观与风格判断
    market_summary = analyze_broad_market(klines_qfq)

    # 2. 中国10年期国债收益率十年月度历史曲线
    t_cut = (pd.to_datetime(treasury_df["date"].iloc[-1]) - pd.DateOffset(years=10)).strftime("%Y-%m-%d")
    t10 = treasury_df[treasury_df["date"] >= t_cut].copy()
    t10["ym"] = t10["date"].str[:7]
    t10_monthly = t10.groupby("ym", as_index=False).last()
    treasury_summary = {
        "as_of": str(treasury_df["date"].iloc[-1]),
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

    # 3. 逐一分析精选池全部标的
    analyzed_assets: List[Dict[str, Any]] = []
    for asset in STOCK_POOL:
        qfq = klines_qfq.get(asset.code)
        raw = klines_raw.get(asset.code)
        wk = klines_week.get(asset.code)
        div = dividends.get(asset.code)
        fin = financials.get(asset.code, {})
        qt = quotes.get(asset.code, {})

        fund = analyze_fundamental_and_spread(asset, raw, qfq, div, fin, qt, treasury_df)
        seesaw = analyze_stock_seesaw(asset, qfq, klines_qfq, market_summary)

        daily_ind = compute_indicators(qfq) if qfq is not None and not qfq.empty else pd.DataFrame()
        weekly_ind = compute_indicators(wk) if wk is not None and not wk.empty else pd.DataFrame()
        sig = synthesize_signal(asset, daily_ind, weekly_ind, fund, seesaw)

        if asset.asset_type != "cash_bond_etf":
            review = review_asset(asset, fund, qt, qfq, raw, wk, fin, div,
                                  market_summary["as_of"], treasury_summary["as_of"], seesaw)
            fund["review"] = review
            sig["risk_warnings"] = review["flags"] + sig.get("risk_warnings", [])
            if review["flags"] and sig["action_code"] != "SWING_TRIM":
                sig["prior_signal"] = sig["action_code"]
                sig["action_code"] = "REVIEW"
                sig["action_label"] = "减仓复核" if review["review_exit"] else "暂停新增，待复核"
                sig["action_priority"] = 0
                sig["execution_plan"] = {}

        hit_stats = (
            compute_signal_hit_rate_stats(asset.code, qfq, raw, div, treasury_df, weekly_df=wk)
            if asset.asset_type != "cash_bond_etf"
            else {"signal_count": 0, "win_rate_60d": None, "avg_ret_60d": None, "win_rate_120d": None, "avg_ret_120d": None}
        )

        # FIFO 分红税情景对比（<30天 / 1–12个月 / >12个月）
        is_etf = asset.asset_type != "stock"
        cur_dy = float(fund.get("effective_div_yield") or 0.0)
        tax_scenarios = {
            "lt_30d": compute_fifo_tax_impact(cur_dy, 15, annual_turnover=2.0, is_etf=is_etf),
            "1_12m": compute_fifo_tax_impact(cur_dy, 180, annual_turnover=0.6, is_etf=is_etf),
            "gt_1y": compute_fifo_tax_impact(cur_dy, 400, annual_turnover=0.15, is_etf=is_etf),
        }

        analyzed_assets.append(
            {
                "asset": asset.to_dict(),
                "quote": qt,
                "fundamental": fund,
                "seesaw": seesaw,
                "signal": sig,
                "historical_hit_rate": hit_stats,
                "tax_scenarios": tax_scenarios,
                "charts": {
                    "daily": _export_kline_series(daily_ind, max_bars=DATA_FETCH_CONFIG["kline_export_daily_bars"]),
                    "weekly": _export_kline_series(weekly_ind, max_bars=DATA_FETCH_CONFIG["kline_export_weekly_bars"]),
                },
            }
        )

    # 4. 生成三大资金分配方案 & 股息覆盖生活费默认推演
    allocation_plans = build_portfolio_allocations(analyzed_assets, total_capital=total_capital)
    equity_assets = [a for a in analyzed_assets if not a["fundamental"].get("is_bond_cash")]
    avg_pool_yield = float(np.mean([a["fundamental"]["effective_div_yield"] for a in equity_assets])) if equity_assets else 4.8
    freedom_sim = simulate_dividend_freedom(
        initial_capital=total_capital,
        annual_contribution=STRATEGY_CONFIG["default_annual_contribution_rmb"],
        target_annual_expense=STRATEGY_CONFIG["default_annual_expense_rmb"],
        dividend_yield_pct=round(avg_pool_yield, 2),
        dividend_growth_pct=3.0,
        swing_alpha_pct=2.0,
    )

    # 5. 银行板块跷跷板专题汇总
    bank_assets = [a for a in analyzed_assets if a["asset"]["is_bank"]]
    bank_seesaw_summary = {
        "banks": [
            {
                "code": b["asset"]["code"],
                "name": b["asset"]["name"],
                "price": b["fundamental"]["current_price"],
                "div_yield": b["fundamental"]["effective_div_yield"],
                "spread": b["fundamental"]["effective_spread"],
                "dist_ma120_pct": b["signal"]["daily"]["ma"]["dist_ma120_pct"],
                "dist_wma60_pct": b["signal"]["weekly"]["ma"]["dist_ma60_pct"] if b["signal"]["weekly"].get("available") else None,
                "rsi6": b["signal"]["daily"]["rsi"]["rsi6"],
                "corr_60d_cyb": b["seesaw"]["corr_60d_cyb"],
                "corr_120d_cyb": b["seesaw"]["corr_120d_cyb"],
                "corr_60d_hs300": b["seesaw"]["corr_60d_hs300"],
                "inverse_move_rate_cyb": b["seesaw"]["inverse_move_rate_cyb"],
                "down_market_outperform_rate": b["seesaw"]["down_market_outperform_rate"],
                "seesaw_signal": b["seesaw"]["seesaw_signal"],
                "action_label": b["signal"]["action_label"],
                "rolling_corr_history": b["seesaw"]["rolling_corr_history"],
            }
            for b in bank_assets
        ]
    }

    # 6. 固定样本代理组合
    backtest_result = (
        run_portfolio_backtest(klines_qfq, klines_raw, dividends, treasury_df, klines_week=klines_week)
        if run_backtest
        else {"available": False}
    )

    portfolio_risk(allocation_plans, analyzed_assets, klines_qfq,
                   [a["code"] for a in backtest_result.get("universe", [])] or None)
    # 7. 全局统计看板指标
    action_counts: Dict[str, int] = {}
    below_ma120_list = []
    below_wma60_list = []
    oversold_list = []
    overbought_list = []
    rsi_os = STRATEGY_CONFIG["rsi_oversold"]
    rsi_ob = STRATEGY_CONFIG["rsi_overbought"]
    for a in equity_assets:
        ac = a["signal"]["action_code"]
        action_counts[ac] = action_counts.get(ac, 0) + 1
        d = a["signal"]["daily"]
        w = a["signal"]["weekly"]
        if d.get("available"):
            if d["ma"]["below_ma120"]:
                below_ma120_list.append(a["asset"]["code"])
            if d["rsi"]["rsi6"] < rsi_os:
                oversold_list.append(a["asset"]["code"])
            if d["rsi"]["rsi6"] > rsi_ob:
                overbought_list.append(a["asset"]["code"])
        if w.get("available") and w["ma"].get("below_ma60"):
            below_wma60_list.append(a["asset"]["code"])

    avg_spread = float(np.mean([a["fundamental"]["effective_spread"] for a in equity_assets])) if equity_assets else 0.0
    max_spread_item = max(equity_assets, key=lambda x: x["fundamental"]["effective_spread"]) if equity_assets else None

    summary_dict = {
        "total_pool_count": len(analyzed_assets),
        "equity_count": len(equity_assets),
        "bond_cash_count": len(analyzed_assets) - len(equity_assets),
        "latest_cgb_10y": treasury_summary["latest_10y"],
        "raw_avg_pool_div_yield": round(float(np.mean([a["fundamental"]["current_div_yield"] for a in equity_assets])), 2),
        "raw_avg_pool_spread": round(float(np.mean([a["fundamental"]["current_spread"] for a in equity_assets])), 2),
        "review_count": sum(bool(a["fundamental"]["review"]["flags"]) for a in equity_assets),
        "avg_pool_div_yield": round(avg_pool_yield, 2),
        "avg_pool_spread": round(avg_spread, 2),
        "top_spread_stock": (
            f"{max_spread_item['asset']['name']} (+{max_spread_item['fundamental']['effective_spread']:.2f}%)"
            if max_spread_item
            else ""
        ),
        "below_ma120_count": len(below_ma120_list),
        "below_wma60_count": len(below_wma60_list),
        "oversold_count": len(oversold_list),
        "overbought_count": len(overbought_list),
        "action_counts": action_counts,
    }

    # 8. 构建实时股息对比矩阵、较前日异动与每日五大维度观点分析
    daily_viewpoint = build_realtime_comparison_and_viewpoints(
        as_of_date=market_summary["as_of"],
        summary=summary_dict,
        treasury=treasury_summary,
        market=market_summary,
        bank_seesaw=bank_seesaw_summary,
        assets=analyzed_assets,
    )

    report = _sanitize_for_json(
        {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "as_of_date": market_summary["as_of"],
            "strategy_config": STRATEGY_CONFIG,
            "summary": summary_dict,
            "treasury": treasury_summary,
            "market": market_summary,
            "bank_seesaw": bank_seesaw_summary,
            "daily_viewpoint": daily_viewpoint,
            "assets": analyzed_assets,
            "allocation_plans": allocation_plans,
            "freedom_simulation": freedom_sim,
            "backtest": backtest_result,
        }
    )

    json_path = OUTPUT_DIR / "system_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    md_path = OUTPUT_DIR / "daily_trading_plan.md"
    _write_markdown_report(report, md_path)

    vp_path = OUTPUT_DIR / "daily_viewpoint.md"
    write_daily_viewpoint_markdown(report, vp_path)

    try:
        from build_dashboard import TEMPLATE_PATH, build_dashboard
        if TEMPLATE_PATH.exists():
            build_dashboard(report=report)
    except Exception:
        pass

    return report


def _write_markdown_report(report: Dict[str, Any], path: Path) -> None:
    s = report["summary"]
    m = report["market"]
    bt = report.get("backtest") or {}

    lines = [
        f"# 红利股交易系统 · 候选与复核报告（{report['as_of_date']}）",
        "",
        "## 一、宏观大盘、无风险利率锚与权重配置",
        f"- **中国 10 年期国债收益率**：`{s['latest_cgb_10y']:.4f}%`（近10年均值 `{report['treasury']['avg_10y_over_10yr']:.2f}%`）",
        f"- **精选池规模（化繁为简）**：`{s['total_pool_count']}` 只（`{s['equity_count']}` 只央国企/大金融+美的+红利ETF + `{s['bond_cash_count']}` 只防御债/货基）",
        f"- **核心评分权重**：**股债利差 `45%`** + 央国企大企业质量 `22%`（红利价值合计 **67%**） > 技术择时共振 `23%` + 大盘跷跷板 `10%`",
        f"- **红利池平均有效股息率 / 平均有效股债利差**：`{s['avg_pool_div_yield']:.2f}%` / **`+{s['avg_pool_spread']:.2f}%`**",
        f"- **当前大盘环境**：`{m['regime_label']}` — {m['regime_note']}",
        f"- **全池技术扫描**：120日半年线以下 `{s['below_ma120_count']}` 只 ｜ 60周线以下 `{s['below_wma60_count']}` 只 ｜ RSI(6)<20 超卖 `{s['oversold_count']}` 只 ｜ RSI(6)>80 超买 `{s['overbought_count']}` 只",
        "",
        "## 二、银行板块与大盘跷跷板监测",
        "| 银行标的 | 现价 | 股息率 | 股债利差 | 距120日线 | 距60周线 | 日RSI(6) | 与创业板60日相关 | 逆向天数占比 | 大盘跌时跑赢率 | 当前跷跷板信号 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for b in report["bank_seesaw"]["banks"]:
        dw60 = f"{b['dist_wma60_pct']:+.2f}%" if b.get("dist_wma60_pct") is not None else "-"
        lines.append(
            f"| {b['code']} {b['name']} | {b['price']} | {b['div_yield']:.2f}% | +{b['spread']:.2f}% | "
            f"{b['dist_ma120_pct']:+.2f}% | {dw60} | {b['rsi6']} | {b['corr_60d_cyb']:+.3f} | "
            f"{b['inverse_move_rate_cyb']:.1f}% | {b['down_market_outperform_rate']:.1f}% | {b['seesaw_signal']} |"
        )

    lines.extend(
        [
            "",
            f"## 三、精选 {s['equity_count']} 只红利权益标的综合排名与信号（股债利差 45% 主导）",
            "| 代码 | 名称 | 分层 | 市值(亿) | 现价 | 现股息率 | 10年均息 | 股债利差(10Y分位) | 利差分(45%) | 综合分 | 距120日线 | 距60周线 | 日RSI6 | 操作建议 |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    eqs = [a for a in report["assets"] if not a["fundamental"].get("is_bond_cash")]
    eqs.sort(key=lambda x: (x["signal"]["action_priority"], x["signal"]["composite_score"]), reverse=True)
    for item in eqs:
        a = item["asset"]
        f = item["fundamental"]
        sig = item["signal"]
        d = sig["daily"]
        w = sig["weekly"]
        mcap_s = f"{f['market_cap_yi']:.0f}" if f.get("market_cap_yi") is not None else "-"
        dist120 = f"{d['ma']['dist_ma120_pct']:+.1f}%" if d.get("available") and d["ma"]["dist_ma120_pct"] is not None else "-"
        distw60 = f"{w['ma']['dist_ma60_pct']:+.1f}%" if w.get("available") and w["ma"].get("dist_ma60_pct") is not None else "-"
        r6_s = f"{d['rsi']['rsi6']}" if d.get("available") else "-"
        lines.append(
            f"| {a['code']} | {a['name']} | {a['tier_label']} | {mcap_s} | {f['current_price']} | {f['effective_div_yield']:.2f}% | "
            f"{f['div_yield_10y_avg']:.2f}% | +{f['effective_spread']:.2f}% ({f['spread_10y_percentile']:.0f}%) | "
            f"{f.get('spread_score', '-')} | **{sig['composite_score']}** | {dist120} | {distw60} | {r6_s} | **{sig['action_label']}** |"
        )

    if bt.get("available"):
        ms = bt["metrics"]["strategy"]
        mbh = bt["metrics"]["buy_hold"]
        metf = bt["metrics"]["dividend_etf"]
        mhs = bt["metrics"]["hs300"]
        ts = bt["trading_stats"]
        lines.extend(
            [
                "",
                f"## 四、固定样本代理回测（{bt['period']}，初始本金 ¥{bt['initial_capital']:,.0f}）",
                "| 策略组合 | 总收益率 | 年化收益(CAGR) | 最大回撤 | 夏普比率 | 卡玛比率 | 期末净值 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| **代理组合（次日开盘）** | **{ms['total_return_pct']:+.2f}%** | **{ms['cagr_pct']:.2f}%** | **{ms['max_drawdown_pct']:.2f}%** | **{ms['sharpe_ratio']:.2f}** | **{ms['calmar_ratio']:.2f}** | ¥{ms['final_equity']:,.0f} |",
                f"| 纯红利等权买入持有（含股息复投） | {mbh['total_return_pct']:+.2f}% | {mbh['cagr_pct']:.2f}% | {mbh['max_drawdown_pct']:.2f}% | {mbh['sharpe_ratio']:.2f} | {mbh['calmar_ratio']:.2f} | ¥{mbh['final_equity']:,.0f} |",
                f"| 红利ETF (510880) 买入持有 | {metf['total_return_pct']:+.2f}% | {metf['cagr_pct']:.2f}% | {metf['max_drawdown_pct']:.2f}% | {metf['sharpe_ratio']:.2f} | {metf['calmar_ratio']:.2f} | ¥{metf['final_equity']:,.0f} |",
                f"| 沪深300基准指数 (000300) | {mhs['total_return_pct']:+.2f}% | {mhs['cagr_pct']:.2f}% | {mhs['max_drawdown_pct']:.2f}% | {mhs['sharpe_ratio']:.2f} | {mhs['calmar_ratio']:.2f} | ¥{mhs['final_equity']:,.0f} |",
                "",
                f"- 现金匹配对照年化 {bt['metrics']['matched_cash']['cagr_pct']}%，最大回撤 {bt['metrics']['matched_cash']['max_drawdown_pct']}%。",
                f"- 净股息 ¥{ts['total_net_dividend_rmb']:,.0f}，已扣税 ¥{ts['total_div_tax_paid_rmb']:,.0f}。机动平仓 {ts['swing_closed_trades']} 次，条件胜率 {str(ts['swing_win_rate_pct'])+'%' if ts['swing_closed_trades'] else '无样本'}。仅止盈退出，存在选择偏差。",
                f"- 机动未平仓 {len(ts['open_positions'])} 只，含息亏损 {ts['open_loss_count']} 只，合计负盈亏 ¥{ts['open_loss_rmb']:,.0f}，最长 {ts['max_open_days']} 天。",
                "- " + bt["method"] + " 不能据此推断页面评分或配置方案的超额收益。",
            ]
        )

    path.write_text("\n".join(lines), encoding="utf-8")
