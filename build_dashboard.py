"""
V2.0.2 极简单文件离线 HTML 仪表盘打包器
彻底去除所有外部 CDN（包括 gstatic.com Tailwind），产出 100% 离线可用、国内秒开的
output/dashboard.html 与 docs/index.html。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.stock_pool import ALLOCATION_PLANS, DATA_FETCH_CONFIG, ETF_SECTOR_LOOKTHROUGH, STRATEGY_CONFIG

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
TEMPLATE_PATH = ROOT / "dashboard_template.html"


def _pack_bars(bars: List[Dict[str, Any]], max_n: int) -> List[List[Any]]:
    """紧凑数组格式：0:d, 1:o, 2:h, 3:l, 4:c, 5:sma250, 6:sma120(观察), 7:sma60(观察)"""
    return [
        [b["d"], b["o"], b["h"], b["l"], b["c"], b.get("s250"), b.get("s120"), b.get("s60")]
        for b in (bars or [])[-max_n:]
    ]


def pack_report_for_ui(report: Dict[str, Any]) -> Dict[str, Any]:
    bt = report.get("backtest") or {}
    bt_packed = dict(bt)
    if bt.get("available") and bt.get("equity_curve"):
        ec = bt["equity_curve"]
        sampled = ec[::2]
        if sampled[-1]["date"] != ec[-1]["date"]:
            sampled.append(ec[-1])
        has_tr = "hs300_tr" in sampled[0]
        # 统一按 85% 真现金口径绘制同风险敞口对照曲线（含 12万 50/35/15 方案A 与沪深300含息）
        bt_packed["equity_curve"] = [
            [
                r["date"][:7],
                round(r["strategy"], 3),
                round(r.get("buy_hold_85", r["buy_hold"]), 3),
                round(r.get("annual_rebal_85", r["annual_rebal"]), 3),
                round(r.get("dividend_etf_85", r.get("dividend_etf", 1.0)), 3),
                round(r["hs300_tr"] if has_tr else r["hs300_price"], 3),
                round(r["retail_plan_a"], 3),
            ]
            for r in sampled
        ]
        bt_packed["hs300_is_tr"] = has_tr

    assets_packed = []
    daily_n = DATA_FETCH_CONFIG["ui_pack_daily_bars"]
    weekly_n = DATA_FETCH_CONFIG["ui_pack_weekly_bars"]
    for a in report.get("assets", []):
        f = dict(a["fundamental"])
        if "spread_history_monthly" in f:
            shm = f.pop("spread_history_monthly") or []
            f["sh"] = [[r["date"][:7], r["div_yield"], r["cgb_10y"], r["spread"]] for r in shm[::2]]
            if shm and (not f["sh"] or f["sh"][-1][0] != shm[-1]["date"][:7]):
                last = shm[-1]
                f["sh"].append([last["date"][:7], last["div_yield"], last["cgb_10y"], last["spread"]])
        f.pop("annual_financials", None)

        assets_packed.append({
            "asset": a["asset"],
            "quote": {
                "change_pct": (a.get("quote") or {}).get("change_pct"),
                "pe_ttm": (a.get("quote") or {}).get("pe_ttm"),
                "pb": (a.get("quote") or {}).get("pb"),
            },
            "fundamental": f,
            "trend_vol": a.get("trend_vol", {}),
            "correlation": a.get("correlation", {}),
            "signal": a["signal"],
            "dc": _pack_bars((a.get("charts") or {}).get("daily", []), daily_n),
            "wc": _pack_bars((a.get("charts") or {}).get("weekly", []), weekly_n),
        })

    cfg = report.get("strategy_config") or STRATEGY_CONFIG
    ui_config = {
        "version": cfg.get("version", STRATEGY_CONFIG["version"]),
        "sleeve_role": cfg.get("sleeve_role", STRATEGY_CONFIG["sleeve_role"]),
        "spread_excellent": cfg["spread_excellent"],
        "spread_good": cfg["spread_good"],
        "spread_min_pass": cfg["spread_min_pass"],
        "trap_exit_dps_cut_pct": cfg["trap_exit_dps_cut_pct"],
        "trap_exit_ma_buffer_pct": cfg["trap_exit_ma_buffer_pct"],
        "trap_exit_confirm_days": cfg["trap_exit_confirm_days"],
        "board_lot_shares": cfg["board_lot_shares"],
        "min_commission_rmb": cfg["min_commission_rmb"],
        "commission_rate": cfg["commission_rate"],
        "stamp_duty_sell": cfg["stamp_duty_sell"],
        "max_single_stock_weight_pct": round(cfg["max_single_stock_weight"] * 100.0, 1),
        "max_lookthrough_sector_weight_pct": round(cfg["max_lookthrough_sector_weight"] * 100.0, 1),
        "dividend_tax_short_days": cfg["dividend_tax_short_days"],
        "dividend_tax_mid_days": cfg["dividend_tax_mid_days"],
        "dividend_tax_lt_30d_pct": round(cfg["dividend_tax_lt_30d"] * 100.0, 2),
        "dividend_tax_30d_1y_pct": round(cfg["dividend_tax_30d_1y"] * 100.0, 2),
        "dividend_tax_gt_1y_pct": round(cfg["dividend_tax_gt_1y"] * 100.0, 2),
        "etf_round_trip_cost_pct": round(cfg["commission_rate"] * 2.0 * 100.0, 4),
        "stock_round_trip_cost_pct": round((cfg["commission_rate"] * 2.0 + cfg["stamp_duty_sell"]) * 100.0, 4),
        "default_portfolio_capital_rmb": cfg["default_portfolio_capital_rmb"],
        "default_annual_contribution_rmb": cfg["default_annual_contribution_rmb"],
        "default_annual_expense_rmb": cfg["default_annual_expense_rmb"],
        "default_sim_yield_pct": cfg["default_sim_yield_pct"],
        "default_sim_div_growth_pct": cfg["default_sim_div_growth_pct"],
        "default_sim_volatility_pct": cfg["default_sim_volatility_pct"],
        "default_sim_inflation_pct": cfg["default_sim_inflation_pct"],
        "default_sim_after_tax_ratio": cfg["default_sim_after_tax_ratio"],
        "etf_lookthrough": ETF_SECTOR_LOOKTHROUGH,
        "plan_defs": ALLOCATION_PLANS,
    }

    return {
        "version": STRATEGY_CONFIG["version"],
        "as_of": report["as_of_date"],
        "generated_at": report.get("generated_at", ""),
        "config": ui_config,
        "summary": report["summary"],
        "treasury": {k: v for k, v in report["treasury"].items() if k != "monthly_history"},
        "market": report["market"],
        "daily_viewpoint": report.get("daily_viewpoint", {}),
        "allocation_plans": report["allocation_plans"],
        "backtest": bt_packed,
        "assets": assets_packed,
    }


def build_dashboard(
    report: Optional[Dict[str, Any]] = None,
    extra_targets: Optional[List[Path]] = None,
    standalone_targets: Optional[List[Path]] = None,
) -> Path:
    if report is None:
        with open(OUTPUT_DIR / "system_report.json", "r", encoding="utf-8") as f:
            report = json.load(f)

    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Dashboard template missing at {TEMPLATE_PATH}")

    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    packed = pack_report_for_ui(report)
    payload_str = json.dumps(packed, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = template.replace("__EMBEDDED_DATA_PLACEHOLDER__", payload_str)

    out_path = OUTPUT_DIR / "dashboard.html"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")

    docs_index = ROOT / "docs" / "index.html"
    docs_index.parent.mkdir(parents=True, exist_ok=True)
    docs_index.write_text(html, encoding="utf-8")

    for target_list in (standalone_targets, extra_targets):
        if target_list:
            for tgt in target_list:
                tgt.parent.mkdir(parents=True, exist_ok=True)
                tgt.write_text(html, encoding="utf-8")

    print(f"V{STRATEGY_CONFIG['version']} Dashboard built (zero external CDN): {out_path} ({len(html) / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    extras = [Path(p) for p in sys.argv[1:]]
    build_dashboard(extra_targets=extras)
