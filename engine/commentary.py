"""
V2.0 每日红利防御仓体检与极简观点报告引擎

彻底清除噪音技术择时与波段口号，聚焦四个真正影响长期本金安全与复利的维度：
  1. 宏观无风险利率锚与防御仓可持续股债利差；
  2. 安全门禁与 TrapGuard 退出警报（列明暂停新增/硬退出标的及未来除息预告）；
  3. 50% 红利防御仓建议配置与 ETF 穿透行业集中度；
  4. 较前一快照的实质状态变化（门禁切换、年线突破/跌破、股息率异动）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from config.stock_pool import STRATEGY_CONFIG

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "data_cache" / "snapshots"


def _load_previous_snapshot(current_date: str) -> Optional[Dict[str, Any]]:
    if not SNAPSHOT_DIR.exists():
        return None
    files = sorted(SNAPSHOT_DIR.glob("snapshot_*.json"), reverse=True)
    for fp in files:
        dt_part = fp.stem.replace("snapshot_", "")
        if dt_part < current_date:
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                continue
    return None


def save_daily_snapshot(as_of_date: str, summary: Dict[str, Any], assets: List[Dict[str, Any]]) -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    compact = {
        "schema_version": "2.0",
        "as_of_date": as_of_date,
        "latest_cgb_10y": summary.get("latest_cgb_10y"),
        "avg_pool_div_yield": summary.get("avg_pool_div_yield"),
        "avg_pool_spread": summary.get("avg_pool_spread"),
        "assets": {},
    }
    for item in assets:
        code = item["asset"]["code"]
        f = item["fundamental"]
        sig = item["signal"]
        tv = item.get("trend_vol") or {}
        compact["assets"][code] = {
            "name": item["asset"]["name"],
            "price": f.get("current_price"),
            "div_yield": f.get("effective_div_yield"),
            "raw_div_yield": f.get("current_div_yield"),
            "spread": f.get("effective_spread"),
            "status": sig.get("status"),
            "status_label": sig.get("status_label"),
            "below_sma250": bool(tv.get("below_sma250")),
            "vol_60d_pct": tv.get("vol_60d_pct"),
        }
    out_path = SNAPSHOT_DIR / f"snapshot_{as_of_date}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(compact, f, ensure_ascii=False, indent=2)


def build_daily_briefing(
    as_of_date: str,
    summary: Dict[str, Any],
    treasury: Dict[str, Any],
    market: Dict[str, Any],
    assets: List[Dict[str, Any]],
    allocation_plans: Dict[str, Any],
) -> Dict[str, Any]:
    """构建 V2.0 每日实时对比表、大类行业汇总、较前日实质异动及四大观点卡片。"""
    prev_snap = _load_previous_snapshot(as_of_date)
    prev_date = prev_snap.get("as_of_date") if prev_snap else None
    prev_is_v2 = bool(prev_snap and prev_snap.get("schema_version") == "2.0")
    prev_assets = (prev_snap or {}).get("assets", {})

    cgb_10y = float(summary["latest_cgb_10y"])
    avg_pool_dy = float(summary["avg_pool_div_yield"])
    avg_pool_sp = float(summary["avg_pool_spread"])
    sp_ex = STRATEGY_CONFIG["spread_excellent"]
    sp_good = STRATEGY_CONFIG["spread_good"]

    eq_assets = [a for a in assets if not a["fundamental"].get("is_bond_cash")]

    comparison_rows: List[Dict[str, Any]] = []
    daily_changes: List[Dict[str, Any]] = []
    upcoming_alerts: List[Dict[str, Any]] = []

    for item in eq_assets:
        a = item["asset"]
        f = item["fundamental"]
        qt = item.get("quote") or {}
        sig = item["signal"]
        tv = item.get("trend_vol") or {}
        rev = f.get("review") or {}

        live_price = float(qt.get("price") or f["current_price"])
        live_dy = float(f["effective_div_yield"])
        live_sp = float(f["effective_spread"])
        eff_dps = float(f["effective_dps"])
        target_p = round(eff_dps / ((cgb_10y + sp_ex) / 100.0), 2) if eff_dps > 0 else None

        for up in f.get("upcoming_dividends") or []:
            upcoming_alerts.append({
                "code": a["code"], "name": a["name"],
                "ex_date": up["ex_date"], "dps": up["dps"], "plan_profile": up["plan_profile"],
            })

        pa = prev_assets.get(a["code"])
        change_notes: List[str] = []
        if pa and prev_is_v2:
            if pa.get("status") and pa["status"] != sig["status"]:
                change_notes.append(f"安全门禁变化：{pa.get('status_label')} → {sig['status_label']}")
            if bool(tv.get("below_sma250")) != bool(pa.get("below_sma250")):
                change_notes.append("跌破 250 日年线" if tv.get("below_sma250") else "重回 250 日年线上方")
        if change_notes:
            daily_changes.append({
                "code": a["code"], "name": a["name"], "price": live_price,
                "live_div_yield": live_dy, "live_spread": live_sp, "notes": change_notes,
            })

        comparison_rows.append({
            "code": a["code"],
            "name": a["name"],
            "ownership": a["ownership"],
            "sector": a["sector"],
            "broad_sector": a["broad_sector"],
            "market_cap_yi": f.get("market_cap_yi"),
            "live_price": round(live_price, 3),
            "change_pct": qt.get("change_pct"),
            "ttm_dps": f.get("ttm_dps"),
            "effective_dps": eff_dps,
            "raw_div_yield": f["current_div_yield"],
            "live_div_yield": live_dy,
            "raw_spread": f["current_spread"],
            "effective_spread": live_sp,
            "screen_spread": f["screen_spread"],
            "div_yield_10y_avg": f.get("div_yield_10y_avg"),
            "spread_10y_percentile": f.get("spread_10y_percentile"),
            "dps_3y_cagr_pct": f.get("dps_3y_cagr_pct"),
            "roe_5y_avg": f.get("roe_5y_avg"),
            "fcf_to_np_5y_avg": f.get("fcf_to_np_5y_avg"),
            "payout_ratio_pct": f.get("payout_ratio_pct"),
            "quality_score": f.get("quality_score"),
            "spread_score": f.get("spread_score"),
            "vol_60d_pct": tv.get("vol_60d_pct"),
            "sma250": tv.get("sma250"),
            "below_sma250": bool(tv.get("below_sma250")),
            "dist_sma250_pct": tv.get("dist_sma250_pct"),
            "target_price_default": target_p,
            "special_dividend_spike": bool(f.get("special_dividend_spike")),
            "status": sig["status"],
            "status_label": sig["status_label"],
            "priority": sig["priority"],
            "v2_weight_score": sig["v2_weight_score"],
            "review_flags": rev.get("flags", []),
            "trap_reasons": rev.get("trap_reasons", []),
            "upcoming_dividends": f.get("upcoming_dividends", []),
            "change_notes": change_notes,
        })

    # 排序：通过门禁者优先，按 V2.0 权重分（利差×质量/波动率）降序；复核/退出标的列后
    comparison_rows.sort(key=lambda r: (r["priority"], r["v2_weight_score"]), reverse=True)

    # 合并大类行业对比
    sec_buckets: Dict[str, List[Dict[str, Any]]] = {}
    for row in comparison_rows:
        sec_buckets.setdefault(row["broad_sector"], []).append(row)
    sector_comparison = []
    for sec, rows in sec_buckets.items():
        elig = [r for r in rows if r["status"] == "ELIGIBLE"]
        sector_comparison.append({
            "sector": sec,
            "count": len(rows),
            "eligible_count": len(elig),
            "avg_live_div_yield": round(float(np.mean([r["live_div_yield"] for r in rows])), 2),
            "avg_effective_spread": round(float(np.mean([r["effective_spread"] for r in rows])), 2),
            "avg_vol_60d_pct": round(float(np.mean([r["vol_60d_pct"] or 22.0 for r in rows])), 1),
            "members": [r["name"] for r in rows],
        })
    sector_comparison.sort(key=lambda s: s["avg_effective_spread"], reverse=True)

    # 四大极简核心观点
    eligible_rows = [r for r in comparison_rows if r["status"] == "ELIGIBLE"]
    pause_rows = [r for r in comparison_rows if r["status"] == "PAUSE_REVIEW"]
    trap_rows = [r for r in comparison_rows if r["status"] == "TRAP_EXIT"]
    plan_a = allocation_plans.get("A_retail_core", {})
    risk_a = plan_a.get("risk") or {}

    vp_macro = {
        "id": "macro",
        "title": "宏观利率锚与防御仓性价比",
        "stance": f"10Y国债 {cgb_10y:.2f}% · 通过体检 {len(eligible_rows)}/{len(comparison_rows)} 只",
        "points": [
            f"中国 10 年期国债收益率报 {cgb_10y:.4f}%（近10年均值 {treasury.get('avg_10y_over_10yr', 2.76):.2f}%）。",
            f"全池有效平均股息率 {avg_pool_dy:.2f}%，有效股债利差 +{avg_pool_sp:.2f}%（已修复中期分红双算并平滑封顶特别分红）。",
            f"通过安全门禁的 {len(eligible_rows)} 只标的平均有效利差 +{np.mean([r['effective_spread'] for r in eligible_rows]) if eligible_rows else 0:.2f}%；不追高、不做 20% 短线技术波段，按半年度宽带再平衡执行。",
        ],
    }

    gate_pts = []
    if trap_rows:
        for r in trap_rows:
            gate_pts.append(f"【TrapGuard 硬退出】{r['name']}({r['code']})：{'；'.join(r['trap_reasons'])}，且连续 5 日收盘低于 SMA250×0.97（{r['dist_sma250_pct']:+.1f}%）。目标权重已归零，应无视持股期限执行退出。")
    else:
        gate_pts.append("当前全池无标的触发 TrapGuard 硬退出阀（完整财年常规派息大降>25%/停派/利润深跌 + 连续5日破 SMA250×0.97）。")
    for r in pause_rows:
        gate_pts.append(f"【暂停新增】{r['name']}({r['code']})：{'；'.join(r['review_flags'])}。目标新增权重强制归零。")
    for u in upcoming_alerts:
        gate_pts.append(f"【未来除息预告】{u['name']}({u['code']}) 将于 {u['ex_date']} 除息（每股 ¥{u['dps']:.4f}，{u['plan_profile']}），未计入历史估值。")
    vp_gate = {
        "id": "safety_gate",
        "title": "分红安全门禁与 TrapGuard 警报",
        "stance": f"硬退出 {len(trap_rows)} 只 · 暂停新增 {len(pause_rows)} 只",
        "points": gate_pts,
    }

    lt_str = "、".join(f"{k} {v:.1f}%" for k, v in list((risk_a.get("lookthrough_groups") or {}).items())[:4])
    vp_alloc = {
        "id": "allocation",
        "title": "50% 红利防御仓配置与穿透风控",
        "stance": f"方案 A 实操息率 {plan_a.get('expected_portfolio_yield_pct', 0):.2f}% · 最高行业穿透 {risk_a.get('max_equity_sector_pct', 0):.1f}%",
        "points": [
            f"本系统仅承接总资产的 50% 红利防御仓；12万级优先使用方案 A（50% 双红利ETF 510880+515450 + 35% 精选3只跨行业核心股 + 15% 现金债基），实际投入 ¥{plan_a.get('actual_invested_rmb', 0):,.0f}（零头现金 ¥{plan_a.get('idle_cash_rmb', 0):,.0f}，纯整手年息 ¥{plan_a.get('actual_static_dividend_rmb', 0):,.0f}）。",
            f"穿透 510880 与 515450 后的真实整手大类行业暴露：{lt_str or '--'}（同步水填充硬控上限 ≤35%）。",
            "非陷阱落选股与超配宽带减仓均优先仅卖满 1 年免税批次（未满 1 年批次保留并占用权益/行业额度）；新增储蓄与股息直接补低配。",
        ],
    }

    chg_pts = (
        [f"{c['name']}({c['code']})：{'；'.join(c['notes'])}" for c in daily_changes[:6]]
        if daily_changes
        else [f"较 {prev_date} 全池安全门禁与 250 日年线状态无实质切换，保持平静持有。" if (prev_date and prev_is_v2) else "已建立 V2.0 基线快照，后续每日自动追踪门禁状态与年线实质变化。"]
    )
    vp_diff = {
        "id": "changes",
        "title": "较前日实质状态变动与纪律",
        "stance": f"实质变动 {len(daily_changes)} 项 · 每半年再平衡一次",
        "points": chg_pts,
    }

    save_daily_snapshot(as_of_date, summary, assets)

    return {
        "as_of_date": as_of_date,
        "prev_snapshot_date": prev_date if prev_is_v2 else None,
        "cgb_10y": cgb_10y,
        "avg_pool_div_yield": avg_pool_dy,
        "avg_pool_spread": avg_pool_sp,
        "realtime_comparison": comparison_rows,
        "sector_comparison": sector_comparison,
        "daily_changes": daily_changes,
        "upcoming_dividends": upcoming_alerts,
        "viewpoints": [vp_macro, vp_gate, vp_alloc, vp_diff],
    }


def write_daily_viewpoint_markdown(report: Dict[str, Any], path: Path) -> None:
    dv = report.get("daily_viewpoint") or {}
    if not dv:
        return
    lines = [
        f"# 红利防御仓 V{report.get('version', '2.0.2')} · 每日体检与配置观点（{dv['as_of_date']}）",
        "",
        f"> **定位**：50% 红利防御仓 ｜ **10Y 国债**：`{dv['cgb_10y']:.4f}%` ｜ **全池有效均息**：`{dv['avg_pool_div_yield']:.2f}%` ｜ **有效利差**：**`+{dv['avg_pool_spread']:.2f}%`**",
        "",
        "## 一、核心体检与观点",
    ]
    for vp in dv.get("viewpoints", []):
        lines.append(f"### {vp['title']} — *{vp['stance']}*")
        for pt in vp.get("points", []):
            lines.append(f"- {pt}")
        lines.append("")

    lines.extend([
        "## 二、红利防御池安全体检与 V2.0 排序（零技术择时噪音）",
        "| 标的 | 大类行业 | 现价 | 有效股息率 | 有效利差 (10Y分位) | 3年DPS增 | 5年ROE | 60日波动 | 距250日年线 | 门禁状态 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for r in dv.get("realtime_comparison", []):
        cagr_s = f"{r['dps_3y_cagr_pct']:+.1f}%" if r.get("dps_3y_cagr_pct") is not None else "-"
        roe_s = f"{r['roe_5y_avg']:.1f}%" if r.get("roe_5y_avg") is not None else "-"
        vol_s = f"{r['vol_60d_pct']:.1f}%" if r.get("vol_60d_pct") is not None else "-"
        d250_s = f"{r['dist_sma250_pct']:+.1f}%" if r.get("dist_sma250_pct") is not None else "-"
        star = "★" if r.get("special_dividend_spike") else ""
        lines.append(
            f"| **{r['name']}** `{r['code']}` | {r['broad_sector']} | ¥{r['live_price']:.2f} | "
            f"**{r['live_div_yield']:.2f}%**{star} | +{r['effective_spread']:.2f}% ({r['spread_10y_percentile']:.0f}%) | "
            f"{cagr_s} | {roe_s} | {vol_s} | {d250_s} | **{r['status_label']}** |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")
