"""
V2.0.2 50% 红利防御仓配置引擎、两阶段整手零头归集器、FIFO 税务校验与随机蒙特卡洛规划器

核心升级（修复 P1-1 / P1-2 / P0-3）：
  1. 门禁硬过滤覆盖全部权益层（含双底仓红利 ETF 510880 与 515450），非 ELIGIBLE 的 ETF 同样冻结新增配额；
  2. 双红利 ETF 底仓（510880 + 515450）对半分摊并完整登记穿透行业敞口，再用同步水填充保证单股 <=15%、穿透行业 <=35%；
  3. 两阶段整手实操下单引擎：
       - 先按目标权重计算 100 股整手；
       - 将权益层因 <1 手或取整产生的残余预算自动归集至低单价可配红利 ETF（优先 515450 ¥156/手、其次 510880 ¥354/手），
         归集时同步复核 35% 行业上限；
       - 债基桶取整残余单独显式披露为「场内逆回购/货币零头现金」；
       - 严格区分目标息率与真实整手可执行息率，彻底根治 12 万元下虚报 +17.9% 预期年分红的问题。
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
        tip = "红利ETF在基金层面完税，个人卖出无持股期限补税差异，最适合作为中小资金底仓与零头资金归集池。"
    elif not crossed_ex_div:
        tip = "本持有周期未跨过除息日，卖出不触发红利税补缴（仅付双边佣金与万5印花税）。"
    elif holding_days <= short_days:
        tip = f"高税警告：跨除息日且持股≤{short_days}天卖出将按同账户 FIFO 补缴 20% 红利税；除非触发 TrapGuard 基本面硬退出，否则勿短期卖出。"
    elif holding_days <= mid_days:
        tip = "中税提示：跨除息日且持股 1–12 个月卖出按 FIFO 补缴 10% 红利税；非陷阱落选与超配减仓均优先等待满 1 年免税批次。"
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


def _lookthrough_exposure_rmb(holdings: List[Dict[str, Any]]) -> Dict[str, float]:
    sec_rmb: Dict[str, float] = defaultdict(float)
    for h in holdings:
        amt = float(h["actual_lot_amount_rmb"])
        if amt <= 0:
            continue
        c = h["code"]
        if c in ETF_SECTOR_LOOKTHROUGH:
            for sec, r in ETF_SECTOR_LOOKTHROUGH[c].items():
                sec_rmb[sec] += amt * r
        else:
            spec = STOCK_POOL_MAP.get(c)
            bsec = spec.broad_sector if spec else h.get("broad_sector", "其他")
            if bsec != "现金债基":
                sec_rmb[bsec] += amt
    return sec_rmb


def build_portfolio_allocations(
    analyzed_assets: List[Dict[str, Any]],
    total_capital: float = STRATEGY_CONFIG["default_portfolio_capital_rmb"],
) -> Dict[str, Any]:
    """
    专为「50% 红利防御仓」生成 A/B/C 三套 V2.0.2 配置方案与真实可执行整手清单：
      - 硬性剔除所有非 ELIGIBLE 权益标的（包括 core_stock 与 entry_etf！）；
      - 510880 + 515450 双红利 ETF 对半分摊并完整登记穿透行业敞口；
      - 同步水填充保证单股 <=15% 且 穿透大类行业 <=35%；
      - 两阶段整手下单 + 权益零头自动归集至低单价红利 ETF + 真实可执行静态股息率如实披露。
    """
    by_tier: Dict[str, List[Dict[str, Any]]] = {"cash_bond": [], "entry_etf": [], "core_stock": []}
    excluded_review: List[Dict[str, Any]] = []

    for item in analyzed_assets:
        tier = item["asset"]["tier"]
        rev = item["fundamental"].get("review") or {}
        status = rev.get("status", "ELIGIBLE")
        if tier in ("core_stock", "entry_etf") and status != "ELIGIBLE":
            excluded_review.append({
                "code": item["asset"]["code"],
                "name": item["asset"]["name"],
                "tier": tier,
                "status": status,
                "status_label": rev.get("status_label", "暂停新增"),
                "flags": rev.get("flags", []),
            })
            continue
        if tier in by_tier:
            by_tier[tier].append(item)

    eligible_stocks = sorted(
        by_tier["core_stock"],
        key=lambda x: float(x["signal"].get("v2_weight_score", 0.0)),
        reverse=True,
    )
    eligible_etfs = by_tier["entry_etf"]
    bond_candidates = by_tier["cash_bond"]

    lot_size = STRATEGY_CONFIG["board_lot_shares"]
    max_per_broad = STRATEGY_CONFIG["max_per_broad_sector"]
    max_sec_cap = STRATEGY_CONFIG["max_lookthrough_sector_weight"]
    cash_park_rate_pct = round(
        max(
            STRATEGY_CONFIG["backtest"]["cash_park_floor_annual"] * 100.0,
            float(bond_candidates[0]["fundamental"].get("effective_div_yield") or 1.4) if bond_candidates else 1.4,
        ),
        2,
    )

    plans_out: Dict[str, Any] = {}
    for plan_id, plan in ALLOCATION_PLANS.items():
        buckets = plan["buckets"]
        w_bond_bucket = float(buckets["cash_bond"])
        w_etf_bucket = float(buckets["entry_etf"])
        w_stock_bucket = float(buckets["core_stock"])
        max_stocks = int(plan["max_stocks"])
        max_etfs = int(plan.get("max_etfs", 2))
        max_bonds = int(plan["max_bond_etfs"])

        holdings: List[Dict[str, Any]] = []
        existing_sec: Dict[str, float] = defaultdict(float)
        unallocated_equity_budget = 0.0

        # 1. 双底仓红利 ETF 桶（仅纳入通过门禁的 ETF；全灭时顺延泊入现金债基）
        sel_etfs = eligible_etfs[:max_etfs] if (w_etf_bucket > 0 and eligible_etfs) else []
        if w_etf_bucket > 0:
            if sel_etfs:
                each_etf_w = w_etf_bucket / len(sel_etfs)
                for etf_item in sel_etfs:
                    etf_code = etf_item["asset"]["code"]
                    if etf_code in ETF_SECTOR_LOOKTHROUGH:
                        for sec, ratio in ETF_SECTOR_LOOKTHROUGH[etf_code].items():
                            existing_sec[sec] += each_etf_w * ratio
                    holdings.append(_format_holding(etf_item, each_etf_w, total_capital, lot_size))
            else:
                unallocated_equity_budget += w_etf_bucket

        # 2. 核心精选个股桶（同步水填充硬控单股<=15% & 穿透大类行业<=35%）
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
            unallocated_equity_budget += max(0.0, w_stock_bucket - allocated_sum)
            item_by_code = {x["asset"]["code"]: x for x in picked}
            for code, w_val in w_map.items():
                holdings.append(_format_holding(item_by_code[code], w_val, total_capital, lot_size))
        elif w_stock_bucket > 0:
            unallocated_equity_budget += w_stock_bucket

        # 3. 权益零头整手归集：把个股不足 1 手及整手截断残余自动追加买入低单价可配红利 ETF（复核 35% 行业上限）
        target_equity_rmb = total_capital * max(0.0, (w_etf_bucket + w_stock_bucket) - unallocated_equity_budget)
        actual_equity_rmb = sum(h["actual_lot_amount_rmb"] for h in holdings)
        equity_leftover = max(0.0, target_equity_rmb - actual_equity_rmb)
        swept_to_etf_rmb = 0.0

        etf_holdings = [h for h in holdings if STOCK_POOL_MAP[h["code"]].tier == "entry_etf"]
        etf_holdings.sort(key=lambda h: h["price"])  # 优先 515450 (~¥156/手) 再 510880 (~¥354/手)
        if equity_leftover > 0 and etf_holdings:
            for eh in etf_holdings:
                lot_cost = eh["price"] * lot_size
                if lot_cost <= 0 or equity_leftover < lot_cost:
                    continue
                sec_rmb = _lookthrough_exposure_rmb(holdings)
                max_add_lots = int(equity_leftover // lot_cost)
                # 逐大类行业核算不突破 35% 上限的最大可追加手数
                lt_map = ETF_SECTOR_LOOKTHROUGH.get(eh["code"], {})
                for sec, ratio in lt_map.items():
                    if ratio <= 0:
                        continue
                    sec_room_rmb = max(0.0, total_capital * max_sec_cap - sec_rmb.get(sec, 0.0))
                    max_add_lots = min(max_add_lots, int(sec_room_rmb // (lot_cost * ratio)))
                if max_add_lots >= 1:
                    add_amt = round(max_add_lots * lot_cost, 0)
                    eh["swept_lots"] += max_add_lots
                    eh["suggested_lots"] += max_add_lots
                    eh["suggested_shares"] += max_add_lots * lot_size
                    eh["actual_lot_amount_rmb"] = round(eh["suggested_shares"] * eh["price"], 0)
                    eh["lot_executable"] = True
                    equity_leftover = max(0.0, equity_leftover - add_amt)
                    swept_to_etf_rmb += add_amt

        # 4. 现金/债基安全垫桶（中小资金预算 <25,000 自动集中为 1 只确保整手可执行）
        actual_bond_budget = w_bond_bucket + unallocated_equity_budget
        if actual_bond_budget > 0 and bond_candidates:
            bond_rmb = total_capital * actual_bond_budget
            eff_max_bonds = 1 if bond_rmb < 25_000.0 else max_bonds
            sel_bonds = bond_candidates[:eff_max_bonds]
            each_w = actual_bond_budget / len(sel_bonds)
            for b_item in sel_bonds:
                holdings.append(_format_holding(b_item, each_w, total_capital, lot_size))

        # 5. 统一核算真实整手占比与诚实静态收益率（彻底杜绝虚报预期年息！）
        for h in holdings:
            h["actual_weight_pct"] = round((h["actual_lot_amount_rmb"] / total_capital) * 100.0, 2) if total_capital > 0 else 0.0

        holdings.sort(key=lambda r: (r["actual_weight_pct"], r["weight_pct"]), reverse=True)

        actual_invested = round(sum(h["actual_lot_amount_rmb"] for h in holdings), 0)
        idle_cash = round(max(0.0, total_capital - actual_invested), 0)
        idle_cash_pct = round((idle_cash / total_capital) * 100.0, 2) if total_capital > 0 else 0.0

        target_yield = sum((h["weight_pct"] / 100.0) * float(h["div_yield"] or 0.0) for h in holdings)
        target_div_rmb = total_capital * (target_yield / 100.0)

        actual_static_div_rmb = sum(h["actual_lot_amount_rmb"] * (float(h["div_yield"] or 0.0) / 100.0) for h in holdings)
        idle_interest_rmb = idle_cash * (cash_park_rate_pct / 100.0)
        actual_total_income_rmb = actual_static_div_rmb + idle_interest_rmb

        actual_static_yield = (actual_static_div_rmb / total_capital) * 100.0 if total_capital > 0 else 0.0
        actual_with_idle_yield = (actual_total_income_rmb / total_capital) * 100.0 if total_capital > 0 else 0.0
        unexec_count = sum(1 for h in holdings if not h["lot_executable"])

        plans_out[plan_id] = {
            "id": plan_id,
            "name": plan["name"],
            "description": plan["description"],
            "base_capital_rmb": float(total_capital),
            "buckets": {k: round(v * 100.0, 1) for k, v in buckets.items()},
            "unallocated_to_cash_pct": round(unallocated_equity_budget * 100.0, 2),
            "actual_invested_rmb": actual_invested,
            "idle_cash_rmb": idle_cash,
            "idle_cash_pct": idle_cash_pct,
            "idle_cash_rate_pct": cash_park_rate_pct,
            "swept_to_etf_rmb": round(swept_to_etf_rmb, 0),
            "target_portfolio_yield_pct": round(target_yield, 2),
            "target_annual_dividend_rmb": round(target_div_rmb, 0),
            "actual_static_yield_pct": round(actual_static_yield, 2),
            "actual_static_dividend_rmb": round(actual_static_div_rmb, 0),
            "expected_portfolio_yield_pct": round(actual_with_idle_yield, 2),
            "est_annual_dividend_rmb": round(actual_total_income_rmb, 0),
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
        "tier": a["tier"],
        "sector": a["sector"],
        "broad_sector": a["broad_sector"],
        "tier_label": a["tier_label"],
        "price": round(price, 3),
        "weight_pct": round(weight * 100.0, 2),
        "actual_weight_pct": round((lot_amt / total_capital) * 100.0, 2) if total_capital > 0 else 0.0,
        "amount_rmb": round(amt, 0),
        "suggested_lots": lots,
        "swept_lots": 0,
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
    V2.0.2 随机蒙特卡洛股息覆盖推演（含通胀、波动率、税后系数，默认 0% 幻想波段 Alpha）。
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
