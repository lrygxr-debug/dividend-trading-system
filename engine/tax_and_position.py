"""
仓位管理、A股 FIFO 分红税优化、三种资金分配方案与 9–15 年股息覆盖生活费复利推演引擎
严格对应图片2：
  - 第1节：终极目标（每年股息收入逐步覆盖生活支出，常见周期 9–15 年）
  - 第4节：实操阈值（红利ETF 10% / 高股息个股 20%）
  - 第5节：税务与交易提醒（A股 <30天 20% / 1–12个月 10% / >12个月 0% + FIFO先入先出）
  - 第6节：三种经典资金分配思路（A专注高股息 / B红利为主+宽基 / C均衡配置）
  - 第7节：品种选择路径（①入门红利ETF -> ②进阶央国企 -> ③熟练高股息民企）
  - 图3 ATR 波动率头寸规模管理
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from config.stock_pool import ALLOCATION_PLANS, STRATEGY_CONFIG


def dividend_tax_rate_by_days(holding_days: int, is_etf: bool = False) -> float:
    """
    A股股息红利差别化个人所得税政策：
      - 场内红利ETF：基金层面已代扣，个人买卖ETF无持股期限补税差异（按0%额外补税处理）
      - A股个股（按FIFO先入先出）：
          * <= 30 天：20%
          * 31 天 ~ 365 天（1年含）：10%
          * > 365 天（超过1年）：0%（免征）
    """
    if is_etf:
        return 0.0
    if holding_days <= STRATEGY_CONFIG["dividend_tax_short_days"]:
        return STRATEGY_CONFIG["dividend_tax_lt_30d"]
    if holding_days <= STRATEGY_CONFIG["dividend_tax_mid_days"]:
        return STRATEGY_CONFIG["dividend_tax_30d_1y"]
    return STRATEGY_CONFIG["dividend_tax_gt_1y"]


def compute_fifo_tax_impact(
    pretax_dividend_yield: float,
    holding_days: int,
    annual_turnover: float = 0.3,
    is_etf: bool = False,
) -> Dict[str, Any]:
    """计算给定持有时长与换手频率下的实际税后股息率与交易成本损耗。"""
    tax_rate = dividend_tax_rate_by_days(holding_days, is_etf=is_etf)
    after_tax_yield = pretax_dividend_yield * (1.0 - tax_rate)
    # 估算双边交易成本（买入佣金 + 卖出佣金 + 个股卖出印花税）
    round_trip_cost_pct = (
        (STRATEGY_CONFIG["commission_rate"] * 2.0 + (0.0 if is_etf else STRATEGY_CONFIG["stamp_duty_sell"]))
        * 100.0
    )
    annual_friction_pct = round_trip_cost_pct * annual_turnover
    net_yield = max(0.0, after_tax_yield - annual_friction_pct)

    short_days = STRATEGY_CONFIG["dividend_tax_short_days"]
    mid_days = STRATEGY_CONFIG["dividend_tax_mid_days"]
    if is_etf:
        tip = f"红利ETF不受个人持股期限补税影响，更适合偏低频（≥{STRATEGY_CONFIG['etf_swing_min_pct']:.0f}%空间）周K波段。"
    elif holding_days <= short_days:
        tip = f"高税警告：持股≤{short_days}天卖出将按FIFO补缴20%红利税，强烈建议保留底仓跨过12个月免税期！"
    elif holding_days <= mid_days:
        tip = f"中税提示：持股1–12个月卖出需按FIFO补缴10%红利税；波段空间不足{STRATEGY_CONFIG['stock_swing_min_pct']:.0f}%时切勿折腾。"
    else:
        tip = "最优免税状态：持股已满1年，享受0%红利税！做波段时仅动用额外机动仓，保护老底仓。"

    return {
        "pretax_yield_pct": round(pretax_dividend_yield, 2),
        "tax_rate_pct": round(tax_rate * 100.0, 1),
        "after_tax_yield_pct": round(after_tax_yield, 2),
        "annual_trading_friction_pct": round(annual_friction_pct, 3),
        "net_effective_yield_pct": round(net_yield, 2),
        "advice": tip,
    }


def build_portfolio_allocations(
    analyzed_assets: List[Dict[str, Any]],
    total_capital: float = STRATEGY_CONFIG["default_portfolio_capital_rmb"],
) -> Dict[str, Any]:
    """
    结合图2第六节三种资金分配思路 + 图3 ATR波动率倒数头寸规模管理，
    为当前市场状态生成具体到每只标的的建议仓位与金额（元）。
    """
    by_tier: Dict[str, List[Dict[str, Any]]] = {
        "cash_bond": [],
        "entry_etf": [],
        "advanced_soe": [],
        "expert_private": [],
    }
    latest_cgb_10y = None
    for item in analyzed_assets:
        if latest_cgb_10y is None and item["fundamental"].get("current_cgb_10y") is not None:
            latest_cgb_10y = float(item["fundamental"]["current_cgb_10y"])
        tier = item["asset"]["tier"]
        if tier in by_tier:
            by_tier[tier].append(item)

    max_per_sector = STRATEGY_CONFIG["portfolio_max_per_sector"]
    atr_min = STRATEGY_CONFIG["portfolio_atr_min_pct"]
    atr_max = STRATEGY_CONFIG["portfolio_atr_max_pct"]
    atr_fallback = STRATEGY_CONFIG["portfolio_atr_fallback_pct"]

    # 每个权益分层内部按「股债利差核心分(55%) + 大企业央国企质量(30%) + 综合分(15%)」[经验值]选优，并按质量/ATR% 波动率倒数定权
    def _pick_and_weight(candidates: List[Dict[str, Any]], max_n: int) -> List[Dict[str, Any]]:
        if not candidates:
            return []
        ranked = sorted(
            candidates,
            key=lambda x: (
                float(x["fundamental"].get("spread_score", x["fundamental"]["fundamental_score"])) * 0.55
                + float(x["fundamental"].get("quality_score", x["fundamental"]["fundamental_score"])) * 0.30
                + float(x["signal"]["composite_score"]) * 0.15
            ),
            reverse=True,
        )
        # 优先保证同行业最多选 max_per_sector 只以分散行业风险
        picked: List[Dict[str, Any]] = []
        sector_cnt: Dict[str, int] = {}
        for x in ranked:
            sec = x["asset"]["sector"]
            if sector_cnt.get(sec, 0) >= max_per_sector:
                continue
            picked.append(x)
            sector_cnt[sec] = sector_cnt.get(sec, 0) + 1
            if len(picked) >= max_n:
                break

        raw_w = []
        for x in picked:
            atr_pct = (x["signal"]["daily"].get("volatility") or {}).get("atr_pct") or atr_fallback
            atr_pct = max(atr_min, min(float(atr_pct), atr_max))
            q = (
                float(x["fundamental"].get("spread_score", 60.0)) * 0.65
                + float(x["fundamental"].get("quality_score", 60.0)) * 0.35
            )
            raw_w.append(max(40.0, q) / atr_pct)
        s = sum(raw_w) or 1.0
        result = []
        for x, w in zip(picked, raw_w):
            result.append(
                {
                    "code": x["asset"]["code"],
                    "name": x["asset"]["name"],
                    "sector": x["asset"]["sector"],
                    "tier_label": x["asset"]["tier_label"],
                    "weight_in_bucket": w / s,
                    "div_yield": x["fundamental"]["current_div_yield"],
                    "spread": x["fundamental"]["current_spread"],
                    "action_label": x["signal"]["action_label"],
                    "core_ratio": x["asset"]["core_ratio"],
                }
            )
        return result

    top_bond = _pick_and_weight(by_tier["cash_bond"], STRATEGY_CONFIG["portfolio_top_bond_count"])
    top_etf = _pick_and_weight(by_tier["entry_etf"], 1)
    top_soe = _pick_and_weight(by_tier["advanced_soe"], STRATEGY_CONFIG["portfolio_top_soe_count"])
    top_priv = _pick_and_weight(by_tier["expert_private"], 1)

    broad_idx_dy = STRATEGY_CONFIG["broad_index_est_div_yield_pct"]
    broad_idx_spread = round(broad_idx_dy - latest_cgb_10y, 2) if latest_cgb_10y is not None else 0.85

    plans_out: Dict[str, Any] = {}
    for plan_id, plan in ALLOCATION_PLANS.items():
        buckets = plan["buckets"]
        holdings = []
        weighted_yield = 0.0

        for b_key, items in [
            ("cash_bond", top_bond),
            ("entry_etf", top_etf),
            ("advanced_soe", top_soe),
            ("expert_private", top_priv),
        ]:
            b_weight = buckets.get(b_key, 0.0)
            if b_weight <= 0 or not items:
                continue
            for it in items:
                w_total = b_weight * it["weight_in_bucket"]
                amt = total_capital * w_total
                y = float(it["div_yield"] or 0.0)
                weighted_yield += w_total * y
                holdings.append(
                    {
                        "code": it["code"],
                        "name": it["name"],
                        "sector": it["sector"],
                        "tier_label": it["tier_label"],
                        "weight_pct": round(w_total * 100.0, 2),
                        "amount_rmb": round(amt, 0),
                        "core_amount_rmb": round(amt * it["core_ratio"], 0),
                        "swing_amount_rmb": round(amt * (1.0 - it["core_ratio"]), 0),
                        "div_yield": y,
                        "spread": it["spread"],
                        "action_label": it["action_label"],
                    }
                )

        if buckets.get("broad_index", 0.0) > 0:
            bw = buckets["broad_index"]
            amt = total_capital * bw
            weighted_yield += bw * broad_idx_dy
            holdings.append(
                {
                    "code": "510300",
                    "name": "沪深300ETF（宽基对冲）",
                    "sector": "宽基指数",
                    "tier_label": "风格平衡·宽基指数",
                    "weight_pct": round(bw * 100.0, 2),
                    "amount_rmb": round(amt, 0),
                    "core_amount_rmb": round(amt * 0.7, 0),
                    "swing_amount_rmb": round(amt * 0.3, 0),
                    "div_yield": broad_idx_dy,
                    "spread": broad_idx_spread,
                    "action_label": "与银行红利跷跷板对冲",
                }
            )

        holdings.sort(key=lambda r: r["weight_pct"], reverse=True)
        est_annual_div = total_capital * (weighted_yield / 100.0)
        plans_out[plan_id] = {
            "id": plan_id,
            "name": plan["name"],
            "description": plan["description"],
            "base_capital_rmb": float(total_capital),
            "buckets": {k: round(v * 100.0, 1) for k, v in buckets.items()},
            "expected_portfolio_yield_pct": round(weighted_yield, 2),
            "est_annual_dividend_rmb": round(est_annual_div, 0),
            "holdings": holdings,
        }

    return plans_out


def simulate_dividend_freedom(
    initial_capital: float = STRATEGY_CONFIG["default_portfolio_capital_rmb"],
    annual_contribution: float = STRATEGY_CONFIG["default_annual_contribution_rmb"],
    target_annual_expense: float = STRATEGY_CONFIG["default_annual_expense_rmb"],
    dividend_yield_pct: float = 4.8,
    dividend_growth_pct: float = 3.0,
    swing_alpha_pct: float = 2.0,
    years: int = 18,
) -> Dict[str, Any]:
    """
    图2第1节终极目标推演：
    「攒股本 -> 吃股息 -> 复投/低频做差价 -> 增加股本 -> 股息覆盖生活支出（常见9–15年）」
    """
    capital = float(initial_capital)
    y_rate = dividend_yield_pct / 100.0
    g_rate = dividend_growth_pct / 100.0
    alpha_rate = swing_alpha_pct / 100.0

    timeline = []
    freedom_year = None
    for yr in range(1, years + 1):
        div_income = capital * y_rate
        swing_gain = capital * alpha_rate
        price_growth = capital * g_rate
        coverage_pct = (div_income / target_annual_expense) * 100.0 if target_annual_expense > 0 else 100.0
        if freedom_year is None and div_income >= target_annual_expense:
            freedom_year = yr
        timeline.append(
            {
                "year": yr,
                "start_capital": round(capital, 0),
                "annual_dividend": round(div_income, 0),
                "swing_reinvest": round(swing_gain, 0),
                "end_capital": round(capital + div_income + swing_gain + price_growth + annual_contribution, 0),
                "coverage_pct": round(coverage_pct, 1),
            }
        )
        # 股息全额复投 + 低频差价利润充实本金 + 每年新增储蓄
        capital = capital + div_income + swing_gain + price_growth + annual_contribution

    return {
        "params": {
            "initial_capital": initial_capital,
            "annual_contribution": annual_contribution,
            "target_annual_expense": target_annual_expense,
            "dividend_yield_pct": dividend_yield_pct,
            "dividend_growth_pct": dividend_growth_pct,
            "swing_alpha_pct": swing_alpha_pct,
        },
        "freedom_year": freedom_year,
        "timeline": timeline,
    }
