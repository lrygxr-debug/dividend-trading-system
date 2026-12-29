"""
将 system_report.json 打包压缩并注入交互式单文件 HTML 仪表盘
同时输出：
  - output/dashboard.html（供本地 FastAPI server.py 直接访问）
  - 可选目标路径（如 Artifact HTML 文件）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.stock_pool import DATA_FETCH_CONFIG, STRATEGY_CONFIG

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
TEMPLATE_PATH = ROOT / "dashboard_template.html"


def _pack_bars(bars: List[Dict[str, Any]], max_n: int) -> List[List[Any]]:
    """
    与前端 Canvas 渲染完全一致的紧凑数组格式：
    0:d, 1:o, 2:h, 3:l, 4:c, 5:e5, 6:e20, 7:s50, 8:s100, 9:s120, 10:s200, 11:s250,
    12:bbu, 13:bbl, 14:kcu, 15:kcl, 16:vwap, 17:r6, 18:r14, 19:dif, 20:dea, 21:hist,
    22:adx, 23:gc, 24:dc, 25:s60
    """
    out = []
    for b in (bars or [])[-max_n:]:
        out.append(
            [
                b["d"], b["o"], b["h"], b["l"], b["c"],
                b["e5"], b["e20"], b["s50"], b["s100"], b["s120"], b["s200"], b["s250"],
                b["bbu"], b["bbl"], b["kcu"], b["kcl"], b["vwap"],
                b["r6"], b["r14"], b["dif"], b["dea"], b["hist"],
                b["adx"], 1 if b.get("gc") else 0, 1 if b.get("dc") else 0,
                b.get("s60"),
            ]
        )
    return out


def pack_report_for_ui(report: Dict[str, Any]) -> Dict[str, Any]:
    bt = report.get("backtest") or {}
    bt_packed = dict(bt)
    if bt.get("available") and bt.get("equity_curve"):
        ec = bt["equity_curve"]
        # 约每两周采样一点 + 保证包含首尾点，确保净值曲线丝滑且体积轻巧
        sampled = ec[::2]
        if sampled[-1]["date"] != ec[-1]["date"]:
            sampled.append(ec[-1])
        bt_packed["equity_curve"] = [
            [r["date"][:7], round(r["strategy"], 3), round(r["buy_hold"], 3), round(r["dividend_etf"], 3), round(r["hs300"], 3)]
            for r in sampled
        ]

    assets_packed = []
    daily_bars_n = DATA_FETCH_CONFIG["ui_pack_daily_bars"]
    weekly_bars_n = DATA_FETCH_CONFIG["ui_pack_weekly_bars"]
    for a in report.get("assets", []):
        f = dict(a["fundamental"])
        if "spread_history_monthly" in f:
            shm = f.pop("spread_history_monthly") or []
            f["sh"] = [[r["date"][:7], r["div_yield"], r["cgb_10y"], r["spread"]] for r in shm[::2]]
            if shm and (not f["sh"] or f["sh"][-1][0] != shm[-1]["date"][:7]):
                last = shm[-1]
                f["sh"].append([last["date"][:7], last["div_yield"], last["cgb_10y"], last["spread"]])
        f.pop("annual_financials", None)

        s = dict(a["seesaw"])
        s.pop("rolling_corr_history", None)

        assets_packed.append(
            {
                "asset": a["asset"],
                "quote": {
                    "change_pct": (a.get("quote") or {}).get("change_pct"),
                    "pe_ttm": (a.get("quote") or {}).get("pe_ttm"),
                    "pb": (a.get("quote") or {}).get("pb"),
                },
                "fundamental": f,
                "seesaw": s,
                "signal": a["signal"],
                "hit": a.get("historical_hit_rate", {}),
                "dc": _pack_bars((a.get("charts") or {}).get("daily", []), daily_bars_n),
                "wc": _pack_bars((a.get("charts") or {}).get("weekly", []), weekly_bars_n),
            }
        )

    cfg = report.get("strategy_config") or STRATEGY_CONFIG
    ui_config = {
        "weights": cfg["weights"],
        "spread_excellent": cfg["spread_excellent"],
        "spread_good": cfg["spread_good"],
        "spread_min_pass": cfg["spread_min_pass"],
        "special_dividend_cap_mult": cfg["special_dividend_cap_mult"],
        "rsi_oversold": cfg["rsi_oversold"],
        "rsi_overbought": cfg["rsi_overbought"],
        "etf_swing_min_pct": cfg["etf_swing_min_pct"],
        "stock_swing_min_pct": cfg["stock_swing_min_pct"],
        "dividend_tax_short_days": cfg["dividend_tax_short_days"],
        "dividend_tax_mid_days": cfg["dividend_tax_mid_days"],
        "dividend_tax_lt_30d_pct": round(cfg["dividend_tax_lt_30d"] * 100.0, 2),
        "dividend_tax_30d_1y_pct": round(cfg["dividend_tax_30d_1y"] * 100.0, 2),
        "dividend_tax_gt_1y_pct": round(cfg["dividend_tax_gt_1y"] * 100.0, 2),
        "etf_round_trip_cost_pct": round(cfg["commission_rate"] * 2.0 * 100.0, 4),
        "stock_round_trip_cost_pct": round((cfg["commission_rate"] * 2.0 + cfg["stamp_duty_sell"]) * 100.0, 4),
        "default_portfolio_capital_rmb": cfg["default_portfolio_capital_rmb"],
    }

    return {
        "as_of": report["as_of_date"],
        "generated_at": report.get("generated_at", ""),
        "config": ui_config,
        "summary": report["summary"],
        "treasury": {
            k: v for k, v in report["treasury"].items() if k != "monthly_history"
        },
        "market": report["market"],
        "bank_seesaw": report["bank_seesaw"],
        "daily_viewpoint": report.get("daily_viewpoint", {}),
        "allocation_plans": report["allocation_plans"],
        "backtest": bt_packed,
        "assets": assets_packed,
    }


STANDALONE_THEME_STYLE = """  <style id="standalone-theme">
    :root, [data-theme="light"] {
      --background: #f7f8fa;
      --foreground: #0f172a;
      --card: #ffffff;
      --card-foreground: #0f172a;
      --content: #f1f5f9;
      --secondary: #e2e8f0;
      --secondary-foreground: #1e293b;
      --muted: #f1f5f9;
      --muted-foreground: #64748b;
      --border: rgba(15, 23, 42, 0.085);
      --primary: #2563eb;
      --primary-foreground: #ffffff;
      --success: #059669;
      --warning: #d97706;
      --error: #e11d48;
      --chart-1: #2563eb;
      --chart-2: #059669;
      --chart-3: #d97706;
      --chart-4: #e11d48;
      --chart-5: #0891b2;
      --chart-6: #65a30d;
      color-scheme: light;
    }
    [data-theme="dark"] {
      --background: #0b0e14;
      --foreground: #f1f5f9;
      --card: #131720;
      --card-foreground: #f1f5f9;
      --content: #1a202c;
      --secondary: #1e2532;
      --secondary-foreground: #e2e8f0;
      --muted: #1a202c;
      --muted-foreground: #8b98ad;
      --border: rgba(255, 255, 255, 0.08);
      --primary: #3b82f6;
      --primary-foreground: #ffffff;
      --success: #10b981;
      --warning: #f59e0b;
      --error: #f43f5e;
      --chart-1: #3b82f6;
      --chart-2: #10b981;
      --chart-3: #f59e0b;
      --chart-4: #f43f5e;
      --chart-5: #06b6d4;
      --chart-6: #84cc16;
      color-scheme: dark;
    }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    }
    .surface {
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 8px 24px -16px rgba(15, 23, 42, 0.08);
    }
    [data-theme="dark"] .surface {
      box-shadow: 0 1px 2px rgba(0, 0, 0, 0.25), 0 12px 28px -18px rgba(0, 0, 0, 0.45);
    }
  </style>
"""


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
    # 防止 JSON 内意外包含 </script> 破坏 HTML 标签
    payload_str = json.dumps(packed, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    artifact_html = template.replace("__EMBEDDED_DATA_PLACEHOLDER__", payload_str)
    web_html = artifact_html.replace("  <style>\n", STANDALONE_THEME_STYLE + "  <style>\n", 1)

    out_path = OUTPUT_DIR / "dashboard.html"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(web_html, encoding="utf-8")

    # 同步生成 docs/index.html 供 GitHub Pages 一键托管
    docs_index = ROOT / "docs" / "index.html"
    docs_index.parent.mkdir(parents=True, exist_ok=True)
    docs_index.write_text(web_html, encoding="utf-8")

    if standalone_targets:
        for tgt in standalone_targets:
            tgt.parent.mkdir(parents=True, exist_ok=True)
            tgt.write_text(web_html, encoding="utf-8")

    if extra_targets:
        for tgt in extra_targets:
            tgt.write_text(artifact_html, encoding="utf-8")

    print(f"Dashboard built: {out_path} ({len(web_html) / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    extras = [Path(p) for p in sys.argv[1:]]
    build_dashboard(extra_targets=extras)

