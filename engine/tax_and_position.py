"""
V2.0 50% 红利防御仓配置引擎、A股 FIFO 税务校验与随机蒙特卡洛规划器

核心升级：
  1. 实盘配置 100% 调用 engine/policy.py（与历史回测完全同源）：
     - 硬性排除 TRAP_EXIT 与 PAUSE_REVIEW 标的（目标权重 = 0%）；
     - 合并大类行业（金融/能源/交运/公用/消费/医药）并穿透 510880 底层权重，单大类穿透上限 <= 35%；
     - 按用户资金精确折算 100 股整手数与可执行提示（解决 8万–24万中小资金实盘落地）。
  2. 修正 FIFO 税务计算：显式区分「本持仓周期是否跨过除息日」（未跨除息日无红利税）。
  3. 废弃 9.8% 无波动确定性自由幻觉，改用含通胀、波动率、税后系数、0% 幻想波段 Alpha 的
     随机蒙特卡洛现金流推演（返回 18 年达标概率与 P10 / P50 / P90 实际购买力年股息）。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

from config.stock_pool import ALLOCATION_PLANS, ETF_SECTOR_LOOKTHROUGH, STOCK_POOL_MAP, STRATEGY_CONFIG
from engine.policy import allocate_constrained_weights, compute_v2_weight_score


def dividend_tax_rate_by_days(holding_days: int, is_etf: bool = False) -> float:
    """天数近似税率（实盘与回测严格按自然月/年对日 FIFO，见 engine/ledger.py）。"""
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
    annual_turnover: float = 0.15,
    is_etf: bool = False,
    crossed_ex_div: bool = True,
) -> Dict[str, Any]:
    """计算给定持有天数、换手与是否经历除息日下的真实税负与双边摩擦成本。"""
    raw_tax_rate = dividend_tax_rate_by_days(holding_days, is_etf=is_etf)
    eff_tax_rate = raw_tax_rate if crossed_ex_div else 0.0
    after_tax_yield = pretax_dividend_yield * (1.0 - eff_tax_rate)

    round_trip_cost_pct = (
        (STRATEGY_CONFIG["commission_rate"] * 2.0 + (0.0 if is_etf else STRATEGY_CONFIG["stamp_duty_sell"]))
        * 100.0
    )
    annual_friction_pct = round_trip_cost_pct * annual_turnover
    net_yield = after_tax_yield - annual_friction_pct

    short_days = STRATEGY_CONFIG["dividend_tax_short_days"]
    mid_days = STRATEGY_CONFIG["dividend_tax_mid_days"]
    if is_etf:
        tip = "红利ETF在基金层面完税，个人卖出无持股期限补税差异，最适合作为中小资金底仓与再平衡工具。"
    elif not crossed_ex_div:
        tip = "本持有周期未跨过除息日，卖出不触发红利税补缴（仅付双边佣金与万5印花税）。"
    elif holding_days <= short_days:
        tip = f"高税警告：跨除息日且持股≤{short_days}天卖出将按同账户 FIFO 补缴 20% 红利税；除非触发 TrapGuard 基本面硬退出，否则勿短期卖出。"
    elif holding_days <= mid_days:
        tip = "中税提示：跨除息日且持股 1–12 个月卖出按 FIFO 补缴 10% 红利税；半年度再平衡优先使用满 1 年免税批次或新增资金补低配。"
    else:
        tip = "持股满 1 年以上按自然年对日免征个人红利税；注意同账户老批次卖出后，后续剩余份额按各自买入日继续计期。"

    return {
        "pretax_yield_pct": round(pretax_dividend_yield, 2),
        "crossed_ex_div": bool(crossed_ex_div),
        "tax_rate_pct": round(eff_tax_rate * 100.0, 1),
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
    专为「50% 红利防御仓」生成 A/B/C 三套 V2.0 配置方案：
      - 硬性剔除 TRAP_EXIT 与 PAUSE_REVIEW 标的（目标权重 = 0%）；
      - 先计算 510880 底层行业穿透敞口，再用 engine.policy.allocate_constrained_weights
        在单股<=15% 与 穿透大类行业<=35% 约束下对个股定权；
      - 精确计算每只标的 100 股整手数与中小资金可执行状态。
    """
    by_tier: Dict[str, List[Dict[str, Any]]] = {"cash_bond": [], "entry_etf": [], "core_stock": []}
    excluded_review: List[Dict[str, Any]] = []

    for item in analyzed_assets:
        tier = item["asset"]["tier"]
        rev = item["fundamental"].get("review") or {}
        status = rev.get("status", "ELIGIBLE")
        if tier == "core_stock" and status != "ELIGIBLE":
            excluded_review.append({
                "code": item["asset"]["code"],
                "name": item["asset"]["name"],
                "status": status,
                "status_label": rev.get("status_label", "暂停新增"),
                "flags": rev.get("flags", []),
            })
            continue
        if tier in by_tier:
            by_tier[tier].append(item)

    # 对通过安全门禁的核心个股按 V2.0 同源得分（可持续利差 × 质量 / 波动率）降序排列
    eligible_stocks = sorted(
        by_tier["core_stock"],
        key=lambda x: float(x["signal"].get("v2_weight_score", 0.0)),
        reverse=True,
    )
    bond_candidates = by_tier["cash_bond"]
    etf_candidates = by_tier["entry_etf"]

    lot_size = STRATEGY_CONFIG["board_lot_shares"]
    max_per_broad = STRATEGY_CONFIG["max_per_broad_sector"]

    plans_out: Dict[str, Any] = {}
    for plan_id, plan in ALLOCATION_PLANS.items():
        buckets = plan["buckets"]
        w_bond_bucket = float(buckets["cash_bond"])
        w_etf_bucket = float(buckets["entry_etf"])
        w_stock_bucket = float(buckets["core_stock"])
        max_stocks = int(plan["max_stocks"])
        max_bonds = int(plan["max_bond_etfs"])

        holdings: List[Dict[str, Any]] = []
        existing_sec: Dict[str, float] = defaultdict(float)

        # 1. 红利 ETF 桶（先计入穿透大类行业敞口，确保后续个股不会叠加超 35%）
        if w_etf_bucket > 0 and etf_candidates:
            etf_item = etf_candidates[0]
            etf_code = etf_item["asset"]["code"]
            if etf_code in ETF_SECTOR_LOOKTHROUGH:
                for sec, ratio in ETF_SECTOR_LOOKTHROUGH[etf_code].items():
                    existing_sec[sec] += w_etf_bucket * ratio
            holdings.append(_format_holding(etf_item, w_etf_bucket, total_capital, lot_size))

        # 2. 核心精选个股桶（硬排除待复核标的 + 大类行业合并限额 + 穿透投影定权）
        unallocated_stock_budget = 0.0
        if w_stock_bucket > 0 and max_stocks > 0 and eligible_stocks:
            picked: List[Dict[str, Any]] = []
            broad_cnt: Dict[str, int] = defaultdict(int)
            for x in eligible_stocks:
                bsec = x["asset"]["broad_sector"]
                if broad_cnt[bsec] >= max_per_broad:
                    continue
                picked.append(x)
                broad_cnt[bsec] += 1
                if len(picked) >= max_stocks:
                    break

            raw_scores = {
                x["asset"]["code"]: compute_v2_weight_score(
                    x["fundamental"]["effective_spread"],
                    x["fundamental"]["quality_score"],
                    x["trend_vol"]["vol_60d_annual"],
                )
                for x in picked
            }
            w_map = allocate_constrained_weights(
                raw_scores,
                STOCK_POOL_MAP,
                bucket_budget=w_stock_bucket,
                existing_sector_exposure=existing_sec,
            )
            allocated_sum = sum(w_map.values())
            unallocated_stock_budget = max(0.0, w_stock_bucket - allocated_sum)
            item_by_code = {x["asset"]["code"]: x for x in picked}
            for code, w_val in w_map.items():
                holdings.append(_format_holding(item_by_code[code], w_val, total_capital, lot_size))
        elif w_stock_bucket > 0:
            unallocated_stock_budget = w_stock_bucket

        # 若因多数个股进入复核/行业触顶导致个股桶有剩余额度，自动顺延泊入现金债基（绝不硬买风险股！）
        # 债基单手通常约 10,000–11,000 元，中小资金若预算 < 25,000 元自动集中为 1 只利率债/货基 ETF 以确保整手可执行
        actual_bond_budget = w_bond_bucket + unallocated_stock_budget
        if actual_bond_budget > 0 and bond_candidates:
            bond_rmb = total_capital * actual_bond_budget
            eff_max_bonds = 1 if bond_rmb < 25_000.0 else max_bonds
            sel_bonds = bond_candidates[:eff_max_bonds]
            each_w = actual_bond_budget / len(sel_bonds)
            for b_item in sel_bonds:
                holdings.append(_format_holding(b_item, each_w, total_capital, lot_size))

        holdings.sort(key=lambda r: r["weight_pct"], reverse=True)
        weighted_yield = sum((h["weight_pct"] / 100.0) * float(h["div_yield"] or 0.0) for h in holdings)
        est_annual_div = total_capital * (weighted_yield / 100.0)
        unexec_count = sum(1 for h in holdings if not h["lot_executable"])

        plans_out[plan_id] = {
            "id": plan_id,
            "name": plan["name"],
            "description": plan["description"],
            "base_capital_rmb": float(total_capital),
            "buckets": {k: round(v * 100.0, 1) for k, v in buckets.items()},
            "unallocated_to_cash_pct": round(unallocated_stock_budget * 100.0, 2),
            "expected_portfolio_yield_pct": round(weighted_yield, 2),
            "est_annual_dividend_rmb": round(est_annual_div, 0),
            "unexecutable_lot_count": unexec_count,
            "excluded_review_stocks": excluded_review,
            "holdings": holdings,
        }

    return plans_out


def _format_holding(item: Dict[str, Any], weight: float, total_capital: float, lot_size: int) -> Dict[str, Any]:
    a = item["asset"]
    f = item["fundamental"]
    tv = item.get("trend_vol") or {}
    price = float(f.get("current_price") or 0.0)
    amt = total_capital * weight
    lots = int(amt // (price * lot_size)) if price > 0 else 0
    shares = lots * lot_size
    lot_amt = round(shares * price, 0)
    return {
        "code": a["code"],
        "name": a["name"],
        "sector": a["sector"],
        "broad_sector": a["broad_sector"],
        "tier_label": a["tier_label"],
        "price": round(price, 3),
        "weight_pct": round(weight * 100.0, 2),
        "amount_rmb": round(amt, 0),
        "suggested_lots": lots,
        "suggested_shares": shares,
        "actual_lot_amount_rmb": lot_amt,
        "lot_executable": bool(lots >= 1),
        "div_yield": float(f.get("effective_div_yield") or 0.0),
        "spread": float(f.get("effective_spread") or 0.0),
        "vol_60d_pct": tv.get("vol_60d_pct"),
        "status": (f.get("review") or {}).get("status", "ELIGIBLE"),
        "status_label": (f.get("review") or {}).get("status_label", "可配置"),
    }


def simulate_dividend_freedom(
    initial_capital: float = STRATEGY_CONFIG["default_portfolio_capital_rmb"],
    annual_contribution: float = STRATEGY_CONFIG["default_annual_contribution_rmb"],
    target_annual_expense: float = STRATEGY_CONFIG["default_annual_expense_rmb"],
    dividend_yield_pct: float = STRATEGY_CONFIG["default_sim_yield_pct"],
    dividend_growth_pct: float = STRATEGY_CONFIG["default_sim_div_growth_pct"],
    annual_volatility_pct: float = STRATEGY_CONFIG["default_sim_volatility_pct"],
    inflation_pct: float = STRATEGY_CONFIG["default_sim_inflation_pct"],
    after_tax_ratio: float = STRATEGY_CONFIG["default_sim_after_tax_ratio"],
    years: int = 18,
    n_paths: int = 2000,
    seed: int = 20261230,
) -> Dict[str, Any]:
    """
    V2.0 随机蒙特卡洛股息覆盖推演（含通胀、波动率、税后系数，默认 0% 幻想波段 Alpha）。
    输出按实际购买力折算的 P10 / P50 / P90 年度股息路径与 18 年达标概率。
    """
    rng = np.random.default_rng(seed)
    dy = float(dividend_yield_pct) / 100.0
    g_div = float(dividend_growth_pct) / 100.0
    vol = max(0.0, float(annual_volatility_pct) / 100.0)
    infl = max(0.0, float(inflation_pct) / 100.0)
    tax_k = float(np.clip(after_tax_ratio, 0.70, 1.0))

    cap = np.full(n_paths, float(initial_capital), dtype=float)
    hit_year = np.full(n_paths, 999, dtype=int)
    timeline: List[Dict[str, Any]] = []

    for yr in range(1, years + 1):
        infl_factor = (1.0 + infl) ** (yr - 1)
        exp_nominal = float(target_annual_expense) * infl_factor
        add_nominal = float(annual_contribution) * infl_factor

        div_nominal = cap * dy * tax_k
        div_real = div_nominal / infl_factor
        cap_real = cap / infl_factor
        hit_year = np.where((hit_year == 999) & (div_nominal >= exp_nominal), yr, hit_year)

        p10, p50, p90 = np.percentile(div_real, [10, 50, 90])
        c50 = float(np.median(cap_real))
        cov50 = (float(p50) / float(target_annual_expense) * 100.0) if target_annual_expense > 0 else 100.0
        timeline.append({
            "year": yr,
            "real_div_p10": round(float(p10), 0),
            "real_div_p50": round(float(p50), 0),
            "real_div_p90": round(float(p90), 0),
            "real_capital_p50": round(c50, 0),
            "coverage_p50_pct": round(cov50, 1),
        })

        if vol > 0:
            z = rng.standard_normal(n_paths)
            price_mult = np.exp((g_div - 0.5 * vol * vol) + vol * z)
        else:
            price_mult = 1.0 + g_div
        cap = cap * price_mult + div_nominal + add_nominal

    reached = hit_year < 999
    prob_pct = round(float(reached.mean() * 100.0), 1)
    median_yr = int(np.median(hit_year[reached])) if reached.any() else None
    p90_yr = int(np.percentile(hit_year[reached], 90)) if reached.any() else None

    return {
        "model": "stochastic_monte_carlo_v2",
        "n_paths": n_paths,
        "params": {
            "initial_capital": initial_capital,
            "annual_contribution": annual_contribution,
            "target_annual_expense": target_annual_expense,
            "dividend_yield_pct": dividend_yield_pct,
            "dividend_growth_pct": dividend_growth_pct,
            "annual_volatility_pct": annual_volatility_pct,
            "inflation_pct": inflation_pct,
            "after_tax_ratio": after_tax_ratio,
        },
        "prob_freedom_pct": prob_pct,
        "median_hit_year": median_yr,
        "p90_hit_year": p90_yr,
        "timeline": timeline,
    }
