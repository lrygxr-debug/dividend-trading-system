"""
每日实时股息对比与动态观点分析引擎 (Real-Time Dividend Comparison & Daily Viewpoint Engine)
功能：
  1. 实时股息对比矩阵：基于实时盘中/收盘价与当日中国10年期国债收益率，实时重算每只标的的
     即时股息率、即时股债利差、较10年均息偏离、行业横向对比，以及按目标利差(+3.0% / +3.5%)反推的目标买入价。
  2. 较前一日动态快照对比 (Day-over-Day Diff)：自动识别今日新增信号切换、新跌破120日线/60周线、
     新触发超卖/超买及股息率变动最大的标的。
  3. 每日深度观点分析：围绕宏观股债性价比、大盘与银行跷跷板、重点买点与临界潜伏名单、
     行业股息横向对比、风险警示与纪律，自动生成结构化实战观点与 Markdown 每日简报。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from config.stock_pool import STRATEGY_CONFIG

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / "data_cache" / "snapshots"


def _load_previous_snapshot(current_date: str) -> Optional[Dict[str, Any]]:
    """读取最近一个早于 current_date（或最新历史缓存）的快照用于对比动态变化。"""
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
    # 若当天首次重复刷新，则退而取最早的前一次快照（同日盘中对比）
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            continue
    return None


def save_daily_snapshot(as_of_date: str, summary: Dict[str, Any], assets: List[Dict[str, Any]]) -> None:
    """将当日关键状态保存为轻量快照，供下一交易日做动态变化追踪。"""
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    compact = {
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
        d = sig["daily"]
        w = sig["weekly"]
        compact["assets"][code] = {
            "name": item["asset"]["name"],
            "price": f.get("current_price"),
            "div_yield": f.get("current_div_yield"),
            "spread": f.get("current_spread"),
            "composite_score": sig.get("composite_score"),
            "action_code": sig.get("action_code"),
            "action_label": sig.get("action_label"),
            "below_ma120": bool(d.get("available") and d["ma"].get("below_ma120")),
            "below_wma60": bool(w.get("available") and w["ma"].get("below_ma60")),
            "rsi6": d["rsi"]["rsi6"] if d.get("available") else None,
        }
    out_path = SNAPSHOT_DIR / f"snapshot_{as_of_date}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(compact, f, ensure_ascii=False, indent=2)


def build_realtime_comparison_and_viewpoints(
    as_of_date: str,
    summary: Dict[str, Any],
    treasury: Dict[str, Any],
    market: Dict[str, Any],
    bank_seesaw: Dict[str, Any],
    assets: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """构建实时股息对比矩阵、行业对比、较前日异动及每日五大维度观点分析。"""
    prev_snap = _load_previous_snapshot(as_of_date)
    prev_date = prev_snap.get("as_of_date") if prev_snap else None
    prev_assets = (prev_snap or {}).get("assets", {})

    cgb_10y = float(summary["latest_cgb_10y"])
    avg_pool_dy = float(summary["avg_pool_div_yield"])
    avg_pool_sp = float(summary["avg_pool_spread"])

    sp_excellent = STRATEGY_CONFIG["spread_excellent"]
    sp_deep = STRATEGY_CONFIG["spread_target_deep"]
    sp_good = STRATEGY_CONFIG["spread_good"]
    rsi_os = STRATEGY_CONFIG["rsi_oversold"]
    rsi_ob = STRATEGY_CONFIG["rsi_overbought"]
    near_120_th = STRATEGY_CONFIG["watch_near_ma120_pct"]
    near_w60_th = STRATEGY_CONFIG["watch_near_wma60_pct"]
    cap_mult = STRATEGY_CONFIG["special_dividend_cap_mult"]

    eq_assets = [a for a in assets if not a["fundamental"].get("is_bond_cash")]

    # ------------------------------------------------------------------
    # 1. 实时股息率动态对比表 + 目标利差反推买入价 + 较前日异动
    # ------------------------------------------------------------------
    comparison_rows: List[Dict[str, Any]] = []
    daily_changes: List[Dict[str, Any]] = []

    for item in eq_assets:
        a = item["asset"]
        f = item["fundamental"]
        qt = item.get("quote") or {}
        sig = item["signal"]
        d = sig["daily"]
        w = sig["weekly"]

        # 优先使用实时行情快照价格重新即时核算动态股息率与动态股债利差
        live_price = float(qt.get("price") or f["current_price"])
        ttm_dps = float(f.get("ttm_dps") or 0.0)
        if ttm_dps > 0 and live_price > 0:
            live_dy = round((ttm_dps / live_price) * 100.0, 2)
        else:
            live_dy = float(f["current_div_yield"])

        live_spread = round(live_dy - cgb_10y, 2)
        dy_10y = float(f.get("div_yield_10y_avg") or live_dy)
        dy_vs_10y = round(live_dy - dy_10y, 2)
        sp_vs_pool = round(live_spread - avg_pool_sp, 2)

        # 反推目标股债利差买入价（读取 STRATEGY_CONFIG 统一口径）
        eff_dy = float(f.get("effective_div_yield") or live_dy)
        steady_dps = (eff_dy / 100.0) * live_price if f.get("special_dividend_spike") else ttm_dps
        if steady_dps <= 0:
            steady_dps = (live_dy / 100.0) * live_price

        target_p_30 = round(steady_dps / ((cgb_10y + sp_excellent) / 100.0), 2) if steady_dps > 0 else None
        target_p_35 = round(steady_dps / ((cgb_10y + sp_deep) / 100.0), 2) if steady_dps > 0 else None
        gap_to_30_pct = round(((target_p_30 / live_price) - 1.0) * 100.0, 1) if target_p_30 and live_price > 0 else None

        ma120 = d["ma"]["sma120"] if d.get("available") else None
        wma60 = w["ma"]["sma60"] if w.get("available") else None
        dist120 = d["ma"]["dist_ma120_pct"] if d.get("available") else None
        distw60 = w["ma"]["dist_ma60_pct"] if w.get("available") else None
        below120 = bool(d.get("available") and d["ma"]["below_ma120"])
        beloww60 = bool(w.get("available") and w["ma"]["below_ma60"])
        rsi6 = d["rsi"]["rsi6"] if d.get("available") else None

        # 对比上一快照的动态异动
        pa = prev_assets.get(a["code"])
        dy_delta_bp = None
        price_delta_pct = qt.get("change_pct")
        signal_changed = False
        change_notes: List[str] = []

        if pa:
            if pa.get("div_yield") is not None:
                dy_delta_bp = round((live_dy - float(pa["div_yield"])) * 100.0, 1)  # 基点 bp
            if pa.get("action_code") and pa["action_code"] != sig["action_code"]:
                signal_changed = True
                change_notes.append(f"信号切换：{pa.get('action_label')} → {sig['action_label']}")
            if below120 and not pa.get("below_ma120"):
                change_notes.append("今日新跌破120日半年线！")
            if beloww60 and not pa.get("below_wma60"):
                change_notes.append("今日新跌破60周线！")
            if rsi6 is not None and rsi6 < rsi_os and (pa.get("rsi6") is None or pa["rsi6"] >= rsi_os):
                change_notes.append(f"今日新触发RSI超卖({rsi6})！")
            if rsi6 is not None and rsi6 > rsi_ob and (pa.get("rsi6") is None or pa["rsi6"] <= rsi_ob):
                change_notes.append(f"今日新进入RSI超买区({rsi6})！")

        if change_notes:
            daily_changes.append(
                {
                    "code": a["code"],
                    "name": a["name"],
                    "price": live_price,
                    "change_pct": price_delta_pct,
                    "live_div_yield": live_dy,
                    "live_spread": live_spread,
                    "notes": change_notes,
                }
            )

        # 实时估值性价比标签
        if f.get("special_dividend_spike"):
            val_tag = "特别分红失真·按10Y均息看"
        elif live_spread >= sp_excellent and dy_vs_10y >= 0:
            val_tag = "高利差 + 高于10年均息（极佳）"
        elif live_spread >= sp_excellent:
            val_tag = f"厚股债利差（≥{sp_excellent:.0f}%）"
        elif live_spread >= sp_good and dy_vs_10y >= 0:
            val_tag = "稳健利差 + 历史偏便宜"
        elif live_spread >= sp_good:
            val_tag = "合理收息区间"
        else:
            val_tag = "利差偏薄·等待回调"

        comparison_rows.append(
            {
                "code": a["code"],
                "name": a["name"],
                "ownership": a["ownership"],
                "sector": a["sector"],
                "is_bank": a["is_bank"],
                "market_cap_yi": f.get("market_cap_yi"),
                "live_price": round(live_price, 3),
                "change_pct": price_delta_pct,
                "quote_time": qt.get("quote_time") or as_of_date,
                "ttm_dps": round(ttm_dps, 4),
                "live_div_yield": live_dy,
                "div_yield_10y_avg": dy_10y,
                "dy_vs_10y_avg": dy_vs_10y,
                "live_spread": live_spread,
                "effective_spread": float(f.get("effective_spread", live_spread)),
                "spread_vs_pool_avg": sp_vs_pool,
                "spread_10y_percentile": f.get("spread_10y_percentile"),
                "spread_score": f.get("spread_score"),
                "composite_score": sig.get("composite_score"),
                "target_price_spread_30": target_p_30,
                "target_price_spread_35": target_p_35,
                "gap_to_30_pct": gap_to_30_pct,
                "ma120": ma120,
                "wma60": wma60,
                "dist_ma120_pct": dist120,
                "dist_wma60_pct": distw60,
                "below_ma120": below120,
                "below_wma60": beloww60,
                "rsi6": rsi6,
                "dy_delta_bp": dy_delta_bp,
                "signal_changed": signal_changed,
                "change_notes": change_notes,
                "special_dividend_spike": bool(f.get("special_dividend_spike")),
                "valuation_tag": val_tag,
                "action_code": sig["action_code"],
                "action_label": sig["action_label"],
            }
        )

    # 默认按「股债利差核心分 (45%主权重)」降序排列，一眼看出实时股息性价比排位
    comparison_rows.sort(key=lambda r: (r["spread_score"] or 0.0, r["effective_spread"]), reverse=True)

    # ------------------------------------------------------------------
    # 2. 行业横向实时股息对比
    # ------------------------------------------------------------------
    sec_buckets: Dict[str, List[Dict[str, Any]]] = {}
    for row in comparison_rows:
        sec_key = row["sector"]
        if sec_key in ("能源石油", "能源煤炭"):
            sec_key = "能源石油煤炭"
        elif sec_key in ("交运铁路", "高速公路"):
            sec_key = "交运高速"
        elif sec_key in ("消费乳品", "家电消费"):
            sec_key = "消费家电"
        sec_buckets.setdefault(sec_key, []).append(row)

    sector_comparison: List[Dict[str, Any]] = []
    for sec_name, rows in sec_buckets.items():
        avg_dy = float(np.mean([r["live_div_yield"] for r in rows]))
        avg_eff_sp = float(np.mean([r["effective_spread"] for r in rows]))
        avg_10y = float(np.mean([r["div_yield_10y_avg"] for r in rows]))
        best = max(rows, key=lambda r: (r["spread_score"] or 0.0))
        sector_comparison.append(
            {
                "sector": sec_name,
                "count": len(rows),
                "avg_live_div_yield": round(avg_dy, 2),
                "avg_10y_div_yield": round(avg_10y, 2),
                "avg_effective_spread": round(avg_eff_sp, 2),
                "vs_10y_avg": round(avg_dy - avg_10y, 2),
                "top_pick": f"{best['name']} ({best['live_div_yield']:.2f}% / 利差+{best['live_spread']:.2f}%)",
                "members": [r["name"] for r in rows],
            }
        )
    sector_comparison.sort(key=lambda s: s["avg_effective_spread"], reverse=True)

    # ------------------------------------------------------------------
    # 3. 每日五大维度深度观点分析生成
    # ------------------------------------------------------------------
    # 3a) 宏观与股债性价比总观点
    above_10y_cnt = sum(1 for r in comparison_rows if r["dy_vs_10y_avg"] > 0 and not r["special_dividend_spike"])
    thick_spread_cnt = sum(1 for r in comparison_rows if r["effective_spread"] >= sp_excellent)
    cgb_avg10 = float(treasury.get("avg_10y_over_10yr") or 2.76)

    if avg_pool_sp >= sp_excellent:
        macro_stance = "红利资产战略配置性价比极高，坚持底仓吃息 + 逢回调分批吸纳"
    elif avg_pool_sp >= sp_good + 0.2:
        macro_stance = "红利资产具备扎实安全垫，精选高利差央国企并在120日/60周线下方低吸"
    else:
        macro_stance = "整体股债利差收窄，严控追高节奏，耐心等待回调"

    macro_view = {
        "id": "macro_spread",
        "title": "宏观利率与股债性价比总观点",
        "stance": macro_stance,
        "points": [
            f"今日中国10年期国债收益率报 {cgb_10y:.4f}%（显著低于近10年均值 {cgb_avg10:.2f}%），低利率环境持续强化高股息央国企的「类永续债」替代价值。",
            f"精选{len(comparison_rows)}只红利权益实时平均股息率 {avg_pool_dy:.2f}%，实时平均股债利差 +{avg_pool_sp:.2f}%；其中 {thick_spread_cnt} 只有效股债利差 ≥ +{sp_excellent:.1f}%，{above_10y_cnt} 只当前股息率高于自身近10年均值（历史上仍属偏便宜区间）。",
            "核心逻辑提醒：红利投资以「股息率 − 十年国债收益率（权重45%）」为第一性原理，只要股债利差厚实、央国企分红承诺稳定，短期价格波动反而是以更高股息率攒股本的机会。",
        ],
    }

    # 3b) 大盘环境与银行跷跷板复盘观点
    idx = market.get("indices", {})
    sh = idx.get("000001", {})
    hs = idx.get("000300", {})
    cyb = idx.get("399006", {})
    banks = bank_seesaw.get("banks", [])
    bank_lines = []
    for b in banks:
        q_row = next((r for r in comparison_rows if r["code"] == b["code"]), None)
        chg_s = f"{q_row['change_pct']:+.2f}%" if q_row and q_row["change_pct"] is not None else "--"
        bank_lines.append(
            f"{b['name']}（今日 {chg_s}，现息 {q_row['live_div_yield'] if q_row else b['div_yield']:.2f}% / 利差+{q_row['live_spread'] if q_row else b['spread']:.2f}%，"
            f"与创业板60日相关 {b['corr_60d_cyb']:+.3f}，大盘跌时跑赢率 {b['down_market_outperform_rate']:.1f}%）"
        )

    regime = market.get("regime", "OSCILLATION_NEUTRAL")
    if regime == "RISK_OFF_DEFENSIVE":
        seesaw_stance = "大盘避险（Risk-Off）：银行与防御红利正享跷跷板溢价，持有底仓切忌追高"
        seesaw_action = "当前创业板指距120日线深跌，避险资金持续抱团国有大行与公用事业；银行双雄目前均高于120日线与60周线，手里有底仓的安心吃息，新资金务必等大盘反弹风格切换（Risk-On）导致银行回踩120日线时再低吸！"
    elif regime == "RISK_ON_GROWTH":
        seesaw_stance = "大盘进攻（Risk-On）：资金虹吸成长股，密切捕捉银行跷跷板错杀买点"
        seesaw_action = "风险偏好抬升时银行板块常被资金虹吸回调，一旦工商银行或招商银行跌回120日线/60周线下方，就是典型的「跷跷板黄金潜伏窗口」。"
    else:
        seesaw_stance = "存量震荡轮动：严格按120日线与60周线低吸高抛，不做日内折腾"
        seesaw_action = "震荡市里银行与红利保持低相关防御特征，适合用双轨仓位慢慢攒股本。"

    seesaw_view = {
        "id": "market_seesaw",
        "title": "大盘环境与银行跷跷板复盘",
        "stance": seesaw_stance,
        "points": [
            f"大盘实时坐标：上证指数 {sh.get('close', '--')}（20日 {sh.get('ret_20d', 0):+.2f}%），沪深300 {hs.get('close', '--')}（距MA120 {hs.get('dist_ma120_pct', 0):+.1f}%），创业板指 {cyb.get('close', '--')}（距MA120 {cyb.get('dist_ma120_pct', 0):+.1f}%），风格判定：{market.get('regime_label')}。",
            "银行双雄实时跷跷板监控：" + "；".join(bank_lines) + "。",
            seesaw_action,
        ],
    }

    # 3c) 今日核心买点与临界潜伏名单观点
    buy_now = [r for r in comparison_rows if r["action_code"] in ("STRONG_BUY", "LEFT_ACCUMULATE")]
    buy_now.sort(key=lambda r: (r["composite_score"] or 0), reverse=True)
    # 距离跌破 120日线 或 60周线仅差 watch_near_* 的临界盯盘标的
    near_trigger = [
        r for r in comparison_rows
        if r["action_code"] not in ("STRONG_BUY", "LEFT_ACCUMULATE", "AVOID_OVERBOUGHT")
        and (
            (r["dist_ma120_pct"] is not None and 0 <= r["dist_ma120_pct"] <= near_120_th)
            or (r["dist_wma60_pct"] is not None and 0 <= r["dist_wma60_pct"] <= near_w60_th)
        )
        and r["effective_spread"] >= sp_good
    ]
    near_trigger.sort(key=lambda r: min(r["dist_ma120_pct"] if r["dist_ma120_pct"] is not None else 99, r["dist_wma60_pct"] if r["dist_wma60_pct"] is not None else 99))

    opp_points = []
    if buy_now:
        for b in buy_now[:5]:
            caution = "（短线RSI偏高，宜小步分批勿追急涨）" if (b["rsi6"] or 0) >= (rsi_ob - 5.0) else ""
            opp_points.append(
                f"【{b['action_label']}】{b['name']}({b['code']})：现价 ¥{b['live_price']}，即时股息率 {b['live_div_yield']:.2f}%（利差 +{b['live_spread']:.2f}%，利差分 {b['spread_score']}），"
                f"距MA120 {b['dist_ma120_pct']:+.1f}% / 距60周线 {b['dist_wma60_pct']:+.1f}%{caution}。"
            )
    else:
        opp_points.append("今日全池暂无同时满足高利差与破线共振的急买标的，继续执行「持底仓吃息 + 闲置资金泊入国债/货币ETF」策略。")

    if near_trigger:
        nt_str = "、".join(
            f"{r['name']}(距MA120 {r['dist_ma120_pct']:+.1f}%，MA120参考价¥{r['ma120']})"
            for r in near_trigger[:4]
        )
        opp_points.append(f"【明日临界潜伏盯盘名单】（距跌破买点线不足 {near_120_th:.0f}% 且利差 ≥ +{sp_good:.0f}%）：{nt_str}。")

    opportunity_view = {
        "id": "opportunities",
        "title": "今日买点精选与临界潜伏名单",
        "stance": f"当前触发买点/价值区 {len(buy_now)} 只 · 临界潜伏盯盘 {len(near_trigger)} 只",
        "points": opp_points,
    }

    # 3d) 行业实时股息横向对比观点
    top_sec = sector_comparison[0] if sector_comparison else None
    bot_sec = sector_comparison[-1] if sector_comparison else None
    sec_points = []
    if top_sec:
        sec_points.append(
            f"当前有效股债利差最高的板块为「{top_sec['sector']}」：板块平均即时股息率 {top_sec['avg_live_div_yield']:.2f}%（有效利差 +{top_sec['avg_effective_spread']:.2f}%），龙头代表 {top_sec['top_pick']}。"
        )
    for sc in sector_comparison[1:4]:
        rel = "高于10年均息" if sc["vs_10y_avg"] >= 0 else "略低于10年均息"
        sec_points.append(
            f"「{sc['sector']}」板块均息 {sc['avg_live_div_yield']:.2f}%（有效利差 +{sc['avg_effective_spread']:.2f}%，{rel} {sc['vs_10y_avg']:+.2f}%），代表：{sc['top_pick']}。"
        )
    if bot_sec and len(sector_comparison) > 4:
        sec_points.append(
            f"性价比偏窄板块为「{bot_sec['sector']}」（均息 {bot_sec['avg_live_div_yield']:.2f}%，有效利差 +{bot_sec['avg_effective_spread']:.2f}%），因前期避险抱团涨幅较大，建议仅留核心底仓吃息，不盲目加仓。"
        )

    sector_view = {
        "id": "sector_compare",
        "title": "核心行业实时股息横向对比观点",
        "stance": f"性价比领跑：{top_sec['sector'] if top_sec else '--'}（有效利差 +{top_sec['avg_effective_spread'] if top_sec else 0:.2f}%）",
        "points": sec_points,
    }

    # 3e) 风险警示、今日异动与高股息纪律
    overbought_rows = [r for r in comparison_rows if (r["rsi6"] or 0) > rsi_ob]
    spike_rows = [r for r in comparison_rows if r["special_dividend_spike"]]
    risk_points = []
    if daily_changes:
        for ch in daily_changes[:5]:
            risk_points.append(f"【较 {prev_date} 动态异动】{ch['name']}({ch['code']})：{'；'.join(ch['notes'])}")
    else:
        risk_points.append(f"【动态异动监测】{'较 ' + prev_date + ' 全池无重大趋势破位或信号切换，格局保持稳定。' if prev_date else '已建立首日基线快照，明日起每日自动高亮较前一日的股息率与信号异动。'}")

    if overbought_rows:
        ob_txt = "、".join(f"{r['name']}(RSI6={r['rsi6']})" for r in overbought_rows)
        risk_points.append(f"【超买禁追区】{ob_txt} 已进入 RSI > {rsi_ob:.0f} 超买区，严禁追高；若持有波段机动仓且浮盈 ≥ {STRATEGY_CONFIG['stock_swing_min_pct']:.0f}% 配合 MACD 死叉可考虑做差价减仓。")
    if spike_rows:
        sp_txt = "、".join(f"{r['name']}(现息{r['live_div_yield']}% vs 10Y均{r['div_yield_10y_avg']}%)" for r in spike_rows)
        risk_points.append(f"【防单年高息陷阱】{sp_txt} 含阶段性特别分红，系统已按 {cap_mult:.1f}×10年均息封顶测算真实安全垫。")
    risk_points.append(f"【铁律复核】高股息主线是「攒股本吃免税息」：红利ETF波段空间 <{STRATEGY_CONFIG['etf_swing_min_pct']:.0f}%、个股 <{STRATEGY_CONFIG['stock_swing_min_pct']:.0f}% 一律不动；卖出遵循 FIFO 先入先出，务必守护 >12 个月 0% 免税底仓。")

    risk_view = {
        "id": "risk_discipline",
        "title": "今日异动、风险警示与交易纪律",
        "stance": f"较前日异动 {len(daily_changes)} 项 · 超买禁追 {len(overbought_rows)} 只",
        "points": risk_points,
    }

    # 保存当日快照供明日动态追踪
    save_daily_snapshot(as_of_date, summary, assets)

    return {
        "as_of_date": as_of_date,
        "prev_snapshot_date": prev_date,
        "cgb_10y": cgb_10y,
        "avg_pool_div_yield": avg_pool_dy,
        "avg_pool_spread": avg_pool_sp,
        "realtime_comparison": comparison_rows,
        "sector_comparison": sector_comparison,
        "daily_changes": daily_changes,
        "near_trigger_watchlist": near_trigger[:6],
        "viewpoints": [macro_view, seesaw_view, opportunity_view, sector_view, risk_view],
    }


def write_daily_viewpoint_markdown(report: Dict[str, Any], path: Path) -> None:
    """生成精炼易读的《每日实时股息对比与观点分析》Markdown 报告（供每日定时任务直出）。"""
    dv = report.get("daily_viewpoint") or {}
    if not dv:
        return

    lines = [
        f"# 红利股交易系统 · 每日实时股息对比与观点分析（{dv['as_of_date']}）",
        "",
        f"> **中国 10 年期国债收益率**：`{dv['cgb_10y']:.4f}%` ｜ **精选池实时平均股息率**：`{dv['avg_pool_div_yield']:.2f}%` ｜ **实时平均股债利差**：**`+{dv['avg_pool_spread']:.2f}%`** ｜ **大盘风格**：`{report['market']['regime_label']}`",
        "",
        "## 一、今日核心观点分析",
    ]
    for vp in dv.get("viewpoints", []):
        lines.append(f"### {vp['title']} — *{vp['stance']}*")
        for pt in vp.get("points", []):
            lines.append(f"- {pt}")
        lines.append("")

    lines.extend(
        [
            "## 二、实时股息率与股债利差对比表（按 45% 利差主权重排序）",
            "| 标的 | 行业 | 实时价 (涨跌) | 即时股息率 | 10年均息 (偏离) | 实时股债利差 (10Y分位) | +3%利差目标价 | 距120日 / 60周线 | 综合分 | 操作建议 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in dv.get("realtime_comparison", []):
        chg_s = f"{r['change_pct']:+.2f}%" if r["change_pct"] is not None else "--"
        t30 = f"¥{r['target_price_spread_30']:.2f}" if r["target_price_spread_30"] else "-"
        d120 = f"{r['dist_ma120_pct']:+.1f}%" if r["dist_ma120_pct"] is not None else "-"
        dw60 = f"{r['dist_wma60_pct']:+.1f}%" if r["dist_wma60_pct"] is not None else "-"
        star = "★" if r["special_dividend_spike"] else ""
        lines.append(
            f"| **{r['name']}** `{r['code']}` | {r['sector']} | ¥{r['live_price']:.2f} ({chg_s}) | **{r['live_div_yield']:.2f}%**{star} | "
            f"{r['div_yield_10y_avg']:.2f}% ({r['dy_vs_10y_avg']:+.2f}%) | **+{r['live_spread']:.2f}%** ({r['spread_10y_percentile']:.0f}%) | "
            f"{t30} | {d120} / {dw60} | **{r['composite_score']}** | {r['action_label']} |"
        )

    lines.extend(
        [
            "",
            "## 三、核心行业实时股息横向对比",
            "| 行业板块 | 标的数量 | 板块均实时股息率 | 10年均息 | 板块有效股债利差 | 龙头代表 |",
            "| --- | :---: | ---: | ---: | ---: | --- |",
        ]
    )
    for sc in dv.get("sector_comparison", []):
        lines.append(
            f"| **{sc['sector']}** | {sc['count']} | {sc['avg_live_div_yield']:.2f}% | {sc['avg_10y_div_yield']:.2f}% | "
            f"**+{sc['avg_effective_spread']:.2f}%** | {sc['top_pick']} |"
        )

    path.write_text("\n".join(lines), encoding="utf-8")
