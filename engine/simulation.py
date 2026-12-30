"""
V2.0 同源回测模拟执行器（engine/simulation.py）

与实盘 100% 共用 engine/policy.py 与 engine/ledger.py：
  - 次日开盘执行（t-1 收盘状态决定 t 日开盘下单，零未来函数）；
  - 每 126 个交易日（半年）执行一次宽带再平衡（超配 >+15% 且优先满 1 年免税批止盈，低配 >-8% 补仓）；
  - 触发因果 TrapGuard（同比常规派息大降 >20% 且破 250 日年线）时硬性清仓退出；
  - 触发 PAUSE（同比派息降 >5%）时暂停加仓；
  - 完整支持整手（100 股）、最低 5 元佣金、涨跌停拦截、10bp 滑点、T+1 派息到账与自然月/年 FIFO 红利税。
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.stock_pool import ETF_SECTOR_LOOKTHROUGH, STRATEGY_CONFIG as CFG
from engine.ledger import TaxLot, distribute, sell_fifo, stamp_rate
from engine.policy import allocate_constrained_weights, compute_v2_weight_score


def _is_limit_blocked(asset: Dict[str, Any], dates: List[str], i: int, side: str) -> bool:
    if i == 0:
        return False
    prev_c = float(asset["raw_close"][i - 1])
    if prev_c <= 0:
        return False
    op = float(asset["open"][i])
    dps, sp = asset["div_events"].get(dates[i], (0.0, 1.0))
    ref_prev = (prev_c - dps) / sp if sp > 0 else prev_c
    if ref_prev <= 0:
        return False
    chg = op / ref_prev - 1.0
    if side == "buy" and chg >= 0.095:
        return True
    if side == "sell" and chg <= -0.095:
        return True
    return False


def simulate_v2(
    data: Dict[str, Dict[str, Any]],
    dates: List[str],
    rates: np.ndarray,
    capital: float,
    *,
    equity_target: float = CFG["backtest"]["equity_target_ratio"],
    rebal_every: int = CFG["backtest"]["rebalance_interval_days"],
    sell_drift: float = CFG["backtest"]["rebalance_sell_drift_ratio"],
    buy_drift: float = CFG["backtest"]["rebalance_buy_drift_ratio"],
    use_trap_guard: bool = True,
    etf_fixed_weight: Optional[float] = None,
    etf_code: str = "510880",
    slippage: float = CFG["backtest"]["default_slippage"],
    board_lot: int = 0,
    min_comm: float = 0.0,
    limit_check: bool = True,
    div_delay_days: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], List[Dict[str, Any]], Dict[str, float]]:
    """
    运行 V2.0 同源策略历史模拟。
    当 etf_fixed_weight 设定（如方案 A 的 0.60）时，固定红利 ETF 底仓权重并按剩余权益预算配置精选个股，
    可直接模拟 12 万元中小资金方案 A 的真实整手表现！
    """
    codes = list(data.keys())
    spec_map = {c: data[c]["spec"] for c in codes}
    comm = CFG["commission_rate"]

    cash = float(capital)
    shares = dict.fromkeys(codes, 0.0)
    tax_lots: Dict[str, List[TaxLot]] = {c: [] for c in codes}
    pending_cash: Dict[int, float] = defaultdict(float)
    annual_div: Dict[str, float] = defaultdict(float)

    trades: List[Dict[str, Any]] = []
    equity: List[float] = []
    cash_weights: List[float] = []

    gross_div = tax_paid = fees_paid = turnover = 0.0
    trap_exits = blocked_lot = blocked_limit = blocked_untradable = 0

    def _compute_targets(idx: int) -> Dict[str, float]:
        targets = {c: 0.0 for c in codes}
        existing_sec: Dict[str, float] = defaultdict(float)
        stock_budget = equity_target

        # 若为方案 A 分层模式，先锁定红利 ETF 权重并登记穿透行业敞口
        if etf_fixed_weight is not None and etf_code in data:
            targets[etf_code] = etf_fixed_weight
            stock_budget = max(0.0, equity_target - etf_fixed_weight)
            if etf_code in ETF_SECTOR_LOOKTHROUGH:
                for sec, ratio in ETF_SECTOR_LOOKTHROUGH[etf_code].items():
                    existing_sec[sec] += etf_fixed_weight * ratio

        # 个股（或全池）通过因果安全门禁者按 V2.0 得分投影定权
        raw_scores: Dict[str, float] = {}
        for c in codes:
            if etf_fixed_weight is not None and c == etf_code:
                continue
            a = data[c]
            if use_trap_guard and (a["trap_exit"][idx] or a["pause_buy"][idx]):
                continue
            sp = float(a["spread"][idx]) if np.isfinite(a["spread"][idx]) else 0.0
            vol = float(a["vol60"][idx]) if np.isfinite(a["vol60"][idx]) else CFG["vol_fallback_annual"]
            # 回测期仅使用无未来函数的静态中性质量基线（75分，防使用今天财报污染历史！）
            raw_scores[c] = compute_v2_weight_score(sp, 75.0, vol)

        # 限制单大类行业最多入选 2 只（与实盘一致）
        ranked_codes = sorted(raw_scores.keys(), key=lambda x: raw_scores[x], reverse=True)
        picked_scores: Dict[str, float] = {}
        sec_cnt: Dict[str, int] = defaultdict(int)
        max_n = 4 if etf_fixed_weight is not None else len(ranked_codes)
        for c in ranked_codes:
            bsec = spec_map[c].broad_sector
            if spec_map[c].asset_type == "stock" and sec_cnt[bsec] >= CFG["max_per_broad_sector"]:
                continue
            picked_scores[c] = raw_scores[c]
            if spec_map[c].asset_type == "stock":
                sec_cnt[bsec] += 1
            if len(picked_scores) >= max_n:
                break

        if picked_scores and stock_budget > 0:
            w_sub = allocate_constrained_weights(
                picked_scores,
                spec_map,
                bucket_budget=stock_budget,
                existing_sector_exposure=existing_sec,
            )
            for c, w in w_sub.items():
                targets[c] = w
        return targets

    def _buy(c: str, budget: float, i: int, day: pd.Timestamp, reason: str) -> None:
        nonlocal cash, fees_paid, turnover, blocked_lot, blocked_limit, blocked_untradable
        a = data[c]
        if budget <= 1e-6:
            return
        if not a["tradable"][i]:
            blocked_untradable += 1
            return
        if limit_check and _is_limit_blocked(a, dates, i, "buy"):
            blocked_limit += 1
            return
        price = float(a["open"][i]) * (1.0 + slippage)
        if price <= 0:
            return
        if board_lot > 0:
            max_q = (min(budget, cash) - min_comm) / price
            qty = float(int(max_q // board_lot) * board_lot)
            if qty <= 0:
                blocked_lot += 1
                return
            gross_amt = qty * price
            fee = max(min_comm, gross_amt * comm)
            total_out = gross_amt + fee
            while total_out > cash + 1e-8 and qty >= board_lot:
                qty -= board_lot
                gross_amt = qty * price
                fee = max(min_comm, gross_amt * comm)
                total_out = gross_amt + fee
            if qty <= 0:
                blocked_lot += 1
                return
        else:
            amt = min(budget, cash)
            qty = amt / ((1.0 + comm) * price)
            gross_amt = qty * price
            fee = gross_amt * comm
            total_out = gross_amt + fee
        cash -= total_out
        fees_paid += fee
        turnover += gross_amt
        shares[c] += qty
        tax_lots[c].append(TaxLot(day, qty))
        if i > 0:
            trades.append({
                "date": dates[i],
                "signal_date": dates[i - 1],
                "code": c,
                "name": spec_map[c].name,
                "side": "买入/补低配",
                "price": round(price, 4),
                "shares": round(qty, 1),
                "reason": reason,
            })

    def _sell(c: str, qty: float, i: int, day: pd.Timestamp, reason: str, is_trap: bool = False) -> None:
        nonlocal cash, tax_paid, fees_paid, turnover, trap_exits, blocked_limit, blocked_untradable
        a = data[c]
        if qty <= 1e-8:
            return
        if not a["tradable"][i]:
            blocked_untradable += 1
            return
        if limit_check and _is_limit_blocked(a, dates, i, "sell"):
            blocked_limit += 1
            return
        if board_lot > 0 and not is_trap:
            qty = float(int(qty // board_lot) * board_lot)
            if qty <= 0:
                return
        qty = min(qty, shares[c])
        price = float(a["open"][i]) * (1.0 - slippage)
        etf = spec_map[c].asset_type != "stock"
        withheld = sell_fifo(tax_lots[c], qty, day, etf)
        gross_in = qty * price
        fee = (max(min_comm, gross_in * comm) if min_comm > 0 else gross_in * comm) + gross_in * stamp_rate(dates[i], etf)
        net = gross_in - fee - withheld
        cash += net
        tax_paid += withheld
        fees_paid += fee
        turnover += gross_in
        annual_div[dates[i][:4]] -= withheld
        shares[c] -= qty
        if shares[c] < 1e-7:
            shares[c] = 0.0
        if is_trap:
            trap_exits += 1
        trades.append({
            "date": dates[i],
            "signal_date": dates[i - 1],
            "code": c,
            "name": spec_map[c].name,
            "side": "TrapGuard硬退出" if is_trap else "宽带减超配",
            "price": round(price, 4),
            "shares": round(qty, 1),
            "reason": reason,
        })

    for i, date in enumerate(dates):
        day = pd.Timestamp(date)
        if i > 0:
            cash *= 1.0 + rates[i - 1]
        if i in pending_cash:
            cash += pending_cash.pop(i)

        # 除息前持仓享有分红送转
        payouts = 0.0
        for c, a in data.items():
            if date in a["div_events"]:
                dps, split = a["div_events"][date]
                payouts += distribute(tax_lots[c], dps, split)
                shares[c] *= split

        if i == 0:
            w_t = _compute_targets(0)
            for c in codes:
                if w_t[c] > 0:
                    _buy(c, capital * w_t[c], i, day, "期初建仓")
        elif i % rebal_every == 0:
            w_t = _compute_targets(i - 1)  # 严格因果：仅使用 t-1 收盘信息
            nav_open = cash + sum(pending_cash.values()) + sum(
                shares[c] * (float(data[c]["open"][i]) if data[c]["tradable"][i] else float(data[c]["raw_close"][i - 1]))
                for c in codes
            )
            # 1) 优先执行 TrapGuard 硬退出与超配宽带减仓
            for c in codes:
                if shares[c] <= 1e-8 or not data[c]["tradable"][i]:
                    continue
                cur_val = shares[c] * float(data[c]["open"][i])
                is_trap = bool(use_trap_guard and data[c]["trap_exit"][i - 1])
                if is_trap:
                    _sell(c, shares[c], i, day, "派息同比大降>20%且破250日年线", is_trap=True)
                    continue
                # 处于 PAUSE_REVIEW 但未触及 TrapGuard：保留底仓不新增、仅在显著超配时减仓
                tgt_val = nav_open * w_t[c]
                if tgt_val > 0 and cur_val > tgt_val * (1.0 + sell_drift):
                    sell_val = cur_val - tgt_val
                    _sell(c, sell_val / float(data[c]["open"][i]), i, day, f"超配>{int(sell_drift*100)}%半年度宽带再平衡")

            # 2) 用闲置现金（含前日到账分红及超配卖出款）优先补齐低配且通过门禁的标的
            underweight_order = sorted(
                [c for c in codes if w_t[c] > 0 and data[c]["tradable"][i]],
                key=lambda c: (nav_open * w_t[c] - shares[c] * float(data[c]["open"][i])),
                reverse=True,
            )
            for c in underweight_order:
                cur_val = shares[c] * float(data[c]["open"][i])
                tgt_val = nav_open * w_t[c]
                if cur_val < tgt_val * (1.0 - buy_drift):
                    need = min(cash, tgt_val - cur_val)
                    if need > max(500.0, min_comm * 10):
                        _buy(c, need, i, day, "半年度宽带补低配/股息复投")

        if payouts > 0:
            gross_div += payouts
            annual_div[date[:4]] += payouts
            if div_delay_days <= 0:
                cash += payouts
            else:
                pending_cash[i + div_delay_days] += payouts

        nav = cash + sum(pending_cash.values()) + sum(shares[c] * float(data[c]["raw_close"][i]) for c in codes)
        equity.append(nav)
        cash_weights.append((cash + sum(pending_cash.values())) / nav if nav > 0 else 0.0)

    stats = {
        "total_trades": len(trades),
        "trap_exit_count": trap_exits,
        "avg_cash_pct": round(float(np.mean(cash_weights) * 100.0), 2),
        "total_net_dividend_rmb": round(gross_div - tax_paid, 2),
        "total_div_tax_paid_rmb": round(tax_paid, 2),
        "total_fees_paid_rmb": round(fees_paid, 2),
        "traded_rmb": round(turnover, 2),
        "annual_turnover_x": round(turnover / max(1.0, float(np.mean(equity))) / max(0.5, len(dates) / 252.0), 2),
        "blocked_lot": blocked_lot,
        "blocked_limit": blocked_limit,
        "blocked_untradable": blocked_untradable,
    }
    return np.array(equity), np.array(cash_weights), stats, trades, dict(annual_div)


def simulate_passive_bh(
    data: Dict[str, Dict[str, Any]],
    dates: List[str],
    rates: np.ndarray,
    capital: float,
    slippage: float = CFG["backtest"]["default_slippage"],
) -> np.ndarray:
    """同池等权买入持有 + 分红次日复投原标的对照。"""
    codes = list(data.keys())
    comm = CFG["commission_rate"]
    cash = float(capital)
    shares = dict.fromkeys(codes, 0.0)
    tax_lots = {c: [] for c in codes}
    pending = defaultdict(float)
    equity = []

    for i, date in enumerate(dates):
        day = pd.Timestamp(date)
        if i > 0:
            cash *= 1.0 + rates[i - 1]
        payouts = {}
        for c, a in data.items():
            if date in a["div_events"]:
                dps, split = a["div_events"][date]
                payouts[c] = distribute(tax_lots[c], dps, split)
                shares[c] *= split

        if i == 0:
            per = capital / len(codes)
            for c in codes:
                p = float(data[c]["open"][i]) * (1.0 + slippage)
                q = per / ((1.0 + comm) * p)
                cash -= per
                shares[c] += q
                tax_lots[c].append(TaxLot(day, q))
        else:
            for c in codes:
                if pending[c] > 1e-6 and data[c]["tradable"][i]:
                    amt = min(pending[c], cash)
                    p = float(data[c]["open"][i]) * (1.0 + slippage)
                    q = amt / ((1.0 + comm) * p)
                    cash -= amt
                    shares[c] += q
                    tax_lots[c].append(TaxLot(day, q))
                    pending[c] = 0.0

        for c, amt in payouts.items():
            cash += amt
            pending[c] += amt
        nav = cash + sum(shares[c] * float(data[c]["raw_close"][i]) for c in codes)
        equity.append(nav)
    return np.array(equity)


def simulate_equal_weight_rebal(
    data: Dict[str, Dict[str, Any]],
    dates: List[str],
    rates: np.ndarray,
    capital: float,
    rebal_every: int = 252,
    equity_target: float = 1.0,
    slippage: float = CFG["backtest"]["default_slippage"],
) -> np.ndarray:
    """年度等权再平衡简单对照基准（验证复杂规则是否真能战胜最朴素的年度再平衡）。"""
    codes = list(data.keys())
    comm = CFG["commission_rate"]
    cash = float(capital)
    shares = dict.fromkeys(codes, 0.0)
    tax_lots = {c: [] for c in codes}
    equity = []

    for i, date in enumerate(dates):
        day = pd.Timestamp(date)
        if i > 0:
            cash *= 1.0 + rates[i - 1]
        payouts = 0.0
        for c, a in data.items():
            if date in a["div_events"]:
                dps, split = a["div_events"][date]
                payouts += distribute(tax_lots[c], dps, split)
                shares[c] *= split

        if i == 0:
            per = capital * equity_target / len(codes)
            for c in codes:
                p = float(data[c]["open"][i]) * (1.0 + slippage)
                q = per / ((1.0 + comm) * p)
                cash -= per
                shares[c] += q
                tax_lots[c].append(TaxLot(day, q))
        elif i % rebal_every == 0:
            nav_open = cash + sum(
                shares[c] * (float(data[c]["open"][i]) if data[c]["tradable"][i] else float(data[c]["raw_close"][i - 1]))
                for c in codes
            )
            tgt = nav_open * equity_target / len(codes)
            for c in codes:
                if not data[c]["tradable"][i] or shares[c] <= 0:
                    continue
                cur = shares[c] * float(data[c]["open"][i])
                if cur > tgt * 1.02:
                    qty = min(shares[c], (cur - tgt) / float(data[c]["open"][i]))
                    etf = data[c]["spec"].asset_type != "stock"
                    tax = sell_fifo(tax_lots[c], qty, day, etf)
                    p_sell = float(data[c]["open"][i]) * (1.0 - slippage)
                    cash += qty * p_sell * (1.0 - comm - stamp_rate(date, etf)) - tax
                    shares[c] -= qty
            for c in codes:
                if not data[c]["tradable"][i]:
                    continue
                cur = shares[c] * float(data[c]["open"][i])
                if cur < tgt * 0.98:
                    need = min(cash, tgt - cur)
                    if need > 100.0:
                        p_buy = float(data[c]["open"][i]) * (1.0 + slippage)
                        q = need / ((1.0 + comm) * p_buy)
                        cash -= need
                        shares[c] += q
                        tax_lots[c].append(TaxLot(day, q))

        cash += payouts
        nav = cash + sum(shares[c] * float(data[c]["raw_close"][i]) for c in codes)
        equity.append(nav)
    return np.array(equity)
