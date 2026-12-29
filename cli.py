#!/usr/bin/env python3
"""
红利股交易系统 — 命令行工具 (CLI)
用法：
  python3 cli.py                  # 使用本地缓存快速运行全池分析与回测
  python3 cli.py --refresh        # 强制拉取最新实时行情、国债收益率与财务分红数据
  python3 cli.py --stock 601398   # 打印单只标的深度诊断报告
  python3 cli.py --capital 800000 # 按指定资金规模生成三种资金分配方案
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.stock_pool import STRATEGY_CONFIG
from pipeline import run_full_pipeline


def print_stock_detail(item: dict) -> None:
    a = item["asset"]
    f = item["fundamental"]
    s = item["seesaw"]
    sig = item["signal"]
    d = sig["daily"]
    w = sig["weekly"]

    print("=" * 76)
    print(f"【{a['code']} {a['name']}】 {a['tier_label']} | {a['sector']} ({a['ownership']})")
    print(f"操作结论：{sig['action_label']}   综合评分：{sig['composite_score']} (基本面 {f['fundamental_score']} / 技术 {sig['technical_score']})")
    print("-" * 76)
    if not f.get("is_bond_cash"):
        print(
            f"[十年股债利差] 现价 {f['current_price']} | 当前TTM股息率 {f['current_div_yield']:.2f}% | "
            f"10年均息 {f['div_yield_10y_avg']:.2f}% | 10Y国债 {f['current_cgb_10y']:.4f}%"
        )
        print(
            f"               当前利差 +{f['current_spread']:.2f}% (10年分位 {f['spread_10y_percentile']:.1f}%) | "
            f"10年均息-现国债 +{f['spread_10y_avg_vs_now_cgb']:.2f}% | 连续分红 {f['consecutive_div_years']} 年"
        )
        print(
            f"[基本面底气]   ROE(5Y均值)={f.get('roe_5y_avg')}% | FCF/净利润(5Y)={f.get('fcf_to_np_5y_avg')} | "
            f"PE(TTM)={f.get('pe_ttm')} | PB={f.get('pb')} | 分红政策等级={a['policy_grade']}"
        )
        print(f"               政策备注：{a['policy_note']}")
    print(
        f"[大盘跷跷板]   {s['seesaw_character']} | 与创业板60日相关={s['corr_60d_cyb']} | "
        f"逆向天数占比={s['inverse_move_rate_cyb']}% | 大盘跌时跑赢率={s['down_market_outperform_rate']}%"
    )
    print(f"               跷跷板信号：{s['seesaw_signal']}")
    if d.get("available"):
        w60_txt = f" | 距60周线 {w['ma']['dist_ma60_pct']:+.2f}%" if w.get("available") and w["ma"].get("dist_ma60_pct") is not None else ""
        print(
            f"[日/周技术面]  {d['ma']['ma_zone']} | 距120日线 {d['ma']['dist_ma120_pct']:+.2f}%{w60_txt} | "
            f"RSI(6)={d['rsi']['rsi6']} ({d['rsi']['rsi6_label']}) | RSI(14)={d['rsi']['rsi14']}"
        )
        print(
            f"               日MACD：{d['macd']['label']} | 周MACD：{w['macd']['label'] if w.get('available') else 'N/A'}"
        )
        print(
            f"[洪灏四维共振] {sig['honghao_resonance']['summary']}"
        )
        for dim in sig["honghao_resonance"]["dimensions"]:
            mark = "✓买点共振" if dim["buy_ok"] else ("!止盈共振" if dim["sell_ok"] else "·中性")
            print(f"               - {dim['dim']} ({dim['tool']}): [{mark}] {dim['detail']}")
    if sig.get("buy_reasons"):
        print("[核心看多依据]")
        for r in sig["buy_reasons"]:
            print(f"  + {r}")
    if sig.get("risk_warnings"):
        print("[纪律与风险提示]")
        for r in sig["risk_warnings"]:
            print(f"  ! {r}")
    print("=" * 76)


def main() -> None:
    parser = argparse.ArgumentParser(description="红利股交易系统命令行扫描与回测工具")
    parser.add_argument("--refresh", action="store_true", help="强制从实时接口重新拉取全量行情与财务数据")
    parser.add_argument(
        "--capital",
        type=float,
        default=STRATEGY_CONFIG["default_portfolio_capital_rmb"],
        help="组合总资金（人民币，默认读取配置 500000）",
    )
    parser.add_argument("--no-backtest", action="store_true", help="跳过2018-2026历史回测以加快单次扫描")
    parser.add_argument("--stock", type=str, default="", help="输出指定6位代码的深度诊断详情（如 601398）")
    parser.add_argument("--viewpoint", action="store_true", help="打印当日实时股息对比与五大维度观点分析")
    args = parser.parse_args()

    report = run_full_pipeline(
        force_refresh=args.refresh,
        total_capital=args.capital,
        run_backtest=(not args.no_backtest) and (not bool(args.stock)),
    )

    if args.viewpoint:
        vp_file = ROOT / "output" / "daily_viewpoint.md"
        if vp_file.exists():
            print(vp_file.read_text(encoding="utf-8"))
        return

    if args.stock:
        matches = [x for x in report["assets"] if x["asset"]["code"] == args.stock.strip()]
        if not matches:
            print(f"未在选股池中找到代码 {args.stock}")
            sys.exit(1)
        print_stock_detail(matches[0])
        return

    s = report["summary"]
    print("\n" + "=" * 96)
    print(f"红利股交易系统运行完成 | 交易日：{report['as_of_date']} | 中国10Y国债：{s['latest_cgb_10y']:.4f}%")
    print(
        f"精选池 {s['total_pool_count']} 只（{s['equity_count']} 央国企+美的+ETF / {s['bond_cash_count']} 防御债）| "
        f"均息 {s['avg_pool_div_yield']:.2f}% | 均利差 +{s['avg_pool_spread']:.2f}% | "
        f"120日线下 {s['below_ma120_count']} 只 | 60周线下 {s['below_wma60_count']} 只"
    )
    print(f"权重模型：股债利差 45% + 央国企大企质量 22% > 技术择时 23% + 跷跷板 10% | 大盘：{report['market']['regime_label']}")
    print("-" * 96)
    eqs = [x for x in report["assets"] if not x["fundamental"].get("is_bond_cash")]
    eqs.sort(key=lambda x: (x["signal"]["action_priority"], x["signal"]["composite_score"]), reverse=True)
    print(f"{'代码':<8}{'名称':<10}{'现价':>7}{'股息率':>7}{'股债利差':>8}{'利差分':>6}{'综合分':>6}{'距MA120':>8}{'距60周':>8}{'RSI6':>6}  {'交易信号'}")
    for x in eqs:
        a, f, sig = x["asset"], x["fundamental"], x["signal"]
        d = sig["daily"]
        w = sig["weekly"]
        dist = d["ma"]["dist_ma120_pct"] if d.get("available") else 0.0
        dist_w60 = w["ma"].get("dist_ma60_pct") if w.get("available") else None
        dw60_s = f"{dist_w60:>+7.1f}%" if dist_w60 is not None else "      -"
        r6 = d["rsi"]["rsi6"] if d.get("available") else 50.0
        sp_sc = f.get("spread_score", 0.0)
        print(
            f"{a['code']:<8}{a['name']:<10}{f['current_price']:>7.2f}{f['current_div_yield']:>6.2f}%"
            f"{f['current_spread']:>+7.2f}%{sp_sc:>6.1f}{sig['composite_score']:>6.1f}{dist:>+7.1f}%{dw60_s}{r6:>6.1f}  {sig['action_label']}"
        )
    bt = report.get("backtest") or {}
    if bt.get("available"):
        ms = bt["metrics"]["strategy"]
        mhs = bt["metrics"]["hs300"]
        print("-" * 96)
        print(
            f"[2018-2026实盘回测] 本系统总收益 {ms['total_return_pct']:+.2f}% (年化 {ms['cagr_pct']:.2f}%, "
            f"最大回撤 {ms['max_drawdown_pct']:.2f}%, 夏普 {ms['sharpe_ratio']:.2f}) "
            f"vs 沪深300 {mhs['total_return_pct']:+.2f}% (年化 {mhs['cagr_pct']:.2f}%, 最大回撤 {mhs['max_drawdown_pct']:.2f}%)"
        )
    print("=" * 96)
    print(f"每日观点简报：{ROOT / 'output' / 'daily_viewpoint.md'}")
    print(f"结构化数据：{ROOT / 'output' / 'system_report.json'}")
    print(f"Markdown计划：{ROOT / 'output' / 'daily_trading_plan.md'}")


if __name__ == "__main__":
    main()
