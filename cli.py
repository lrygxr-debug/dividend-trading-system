#!/usr/bin/env python3
"""
红利防御仓 V2.0 — 命令行工具 (CLI)
用法：
  python -X utf8 cli.py                  # 使用本地缓存运行 V2.0 全池体检与同源回测
  python -X utf8 cli.py --refresh        # 强制拉取最新实时行情、国债与财务分红数据
  python -X utf8 cli.py --stock 601398   # 打印单只标的 V2.0 安全门禁与估值详情
  python -X utf8 cli.py --capital 120000 # 按指定防御仓资金规模生成整手配置方案
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.stock_pool import STRATEGY_CONFIG
from pipeline import run_full_pipeline


def print_stock_detail(item: dict) -> None:
    a = item["asset"]
    f = item["fundamental"]
    tv = item["trend_vol"]
    sig = item["signal"]
    rev = f.get("review") or {}

    print("=" * 78)
    print(f"【{a['code']} {a['name']}】 {a['tier_label']} | 大类行业：{a['broad_sector']} ({a['sector']})")
    print(f"门禁状态：{sig['status_label']} ({sig['status']})   V2权重分：{sig['v2_weight_score']:.2f}")
    print("-" * 78)
    if not f.get("is_bond_cash"):
        print(
            f"[可持续估值] 现价 ¥{f['current_price']:.2f} | 有效股息率 {f['effective_div_yield']:.2f}% "
            f"(原始 {f['current_div_yield']:.2f}%) | 10Y国债 {f['current_cgb_10y']:.4f}%"
        )
        print(
            f"             有效股债利差 +{f['effective_spread']:.2f}% (10Y分位 {f['spread_10y_percentile']:.1f}%) | "
            f"3年DPS增 {f.get('dps_3y_cagr_pct')}% | 连续分红 {f['consecutive_div_years']} 年"
        )
        print(
            f"[盈利与质量] 质量分 {f['quality_score']} | 5年ROE={f.get('roe_5y_avg')}% | "
            f"5年FCF/净利润={f.get('fcf_to_np_5y_avg')} | 负债率={f.get('debt_ratio_pct')}% | "
            f"PE={f.get('pe_ttm')} | PB={f.get('pb')}"
        )
        print(
            f"[年线与波动] 250日年线 ¥{tv.get('sma250')} (偏离 {tv.get('dist_sma250_pct')}%) | "
            f"60日年化波动率 {tv.get('vol_60d_pct')}% | 近250日回撤 {tv.get('drawdown_250d_pct')}%"
        )
    if rev.get("flags"):
        print("[安全门禁触发项]")
        for fl in rev["flags"]:
            print(f"  ! {fl}")
    if rev.get("capital_note"):
        print(f"[行业提示] {rev['capital_note']}")
    if f.get("upcoming_dividends"):
        print("[未来除息预告]")
        for u in f["upcoming_dividends"]:
            print(f"  * {u['ex_date']} 每股 ¥{u['dps']} ({u['plan_profile']})")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="红利防御仓 V2.0 体检与同源回测工具")
    parser.add_argument("--refresh", action="store_true", help="强制从实时接口重新拉取全量行情与财务数据")
    parser.add_argument("--capital", type=float, default=STRATEGY_CONFIG["default_portfolio_capital_rmb"], help="50%%红利防御仓资金规模(元)")
    parser.add_argument("--no-backtest", action="store_true", help="跳过同源历史回测")
    parser.add_argument("--stock", type=str, default="", help="输出指定 6 位代码详情（如 601398）")
    parser.add_argument("--viewpoint", action="store_true", help="打印当日体检与观点简报")
    args = parser.parse_args()

    import json
    report_path = ROOT / "output" / "system_report.json"
    if args.stock and not args.refresh and report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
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
            print(f"未在红利防御池中找到代码 {args.stock}")
            sys.exit(1)
        print_stock_detail(matches[0])
        return

    s = report["summary"]
    print("\n" + "=" * 98)
    print(f"红利防御仓 V2.0 运行完成 | 交易日：{report['as_of_date']} | 10Y国债：{s['latest_cgb_10y']:.4f}%")
    print(
        f"安全门禁：可配置 {s['eligible_count']} 只 | 暂停新增 {s['pause_review_count']} 只 | "
        f"TrapGuard硬退出 {s['trap_exit_count']} 只 | 池均有效利差 +{s['avg_pool_spread']:.2f}%"
    )
    print("-" * 98)
    eqs = [x for x in report["assets"] if not x["fundamental"].get("is_bond_cash")]
    eqs.sort(key=lambda x: (x["signal"]["priority"], x["signal"]["v2_weight_score"]), reverse=True)
    print(f"{'代码':<8}{'名称':<10}{'行业':<8}{'现价':>7}{'有效息':>7}{'利差':>7}{'质量':>6}{'60D波':>7}{'距250D':>8}{'V2分':>7}  {'门禁状态'}")
    for x in eqs:
        a, f, tv, sig = x["asset"], x["fundamental"], x["trend_vol"], x["signal"]
        vol_s = f"{tv['vol_60d_pct']:>6.1f}%" if tv.get("vol_60d_pct") is not None else "      -"
        d250_s = f"{tv['dist_sma250_pct']:>+7.1f}%" if tv.get("dist_sma250_pct") is not None else "       -"
        print(
            f"{a['code']:<8}{a['name']:<10}{a['broad_sector']:<8}{f['current_price']:>7.2f}"
            f"{f['effective_div_yield']:>6.2f}%{f['effective_spread']:>+6.2f}%{f['quality_score']:>6.1f}"
            f"{vol_s}{d250_s}{sig['v2_weight_score']:>7.2f}  {sig['status_label']}"
        )
    bt = report.get("backtest") or {}
    if bt.get("available"):
        ms = bt["metrics"]["strategy"]
        mar85 = bt["metrics"]["annual_rebal_85"]
        mret = bt["metrics"]["retail_plan_a"]
        m300 = bt["metrics"].get("hs300_tr") or bt["metrics"]["hs300_price"]
        ts = bt["trading_stats"]
        rs = bt["retail_plan_a_stats"]
        print("-" * 98)
        print(
            f"[V2.0.2 因果回测 {len(bt['universe'])}股 10bp滑点] "
            f"稳健版(85%真现金,均现{ts['avg_cash_pct']}%) CAGR {ms['cagr_pct']:.2f}% (MDD {ms['max_drawdown_pct']:.2f}%, Sharpe {ms['sharpe_ratio']:.2f}) | "
            f"同池85%年度再平衡 {mar85['cagr_pct']:.2f}% (MDD {mar85['max_drawdown_pct']:.2f}%) | "
            f"12万50/35/15方案A(均现{rs['avg_cash_pct']}%) {mret['cagr_pct']:.2f}% | 沪深300含息 {m300['cagr_pct']:.2f}%"
        )
    print("=" * 98)


if __name__ == "__main__":
    main()
