"""
V2.0.2 严格因果回测模拟执行器（engine/simulation.py）

彻底修复 V2.0 回测四大核心缺陷（P0-1 / P0-2 / P0-4 / P1-4 / P1-6）：
  1. 严格因果建仓与估单：i=1 使用 i=0 收盘信号起建仓，调仓日以 raw_close[i-1] 估单、open[i]±滑点成交（零首日前视、零同根开盘价定单）；
  2. 真现金安全垫守恒：买入严格封顶于 max(0, cash - nav_ref*(1 - equity_target))，权益超配 >+3% 同步减仓回补现金垫；
  3. 每日 TrapGuard 监控 + 持久化 pending_exit 重试队列：停牌/跌停未成交时次日持续重试直至清仓，不再被 126 日调仓间隔吞没；
  4. 非陷阱落选股与超配宽带减仓遵循「满 1 年免税批优先轮出」：未满 1 年批次保留至满 1 年后再轮出，且期间严格扣减总权益预算与行业额度，
     杜绝僵尸股扩张与行业超限；所有对照基准（买入持有、年度再平衡）采用完全一致的 T+1 派息、涨跌停、滑点与 FIFO 撮合规则。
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


def _tax_free_shares(lots: List[TaxLot], total_shares: float, day: pd.Timestamp, is_etf: bool) -> float:
    """计算在当前日期卖出无需补缴个人红利税的可售份额（ETF 全部免税；个股含未跨除息批及满 1 年批）。"""
    if is_etf:
        return float(total_shares)
    avail = 0.0
    for lot in lots:
        if lot.dividends_per_share <= 1e-12 or day > lot.acquired + pd.DateOffset(years=1):
            avail += lot.shares
    return min(float(total_shares), avail)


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
    cash_floor_tol: float = CFG["backtest"]["cash_floor_tolerance"],
    use_trap_guard: bool = True,
    etf_fixed_weight: Optional[float] = None,
    etf_code: str = "510880",
    max_stocks: Optional[int] = None,
    sweep_leftover_to_etf: bool = False,
    slippage: float = CFG["backtest"]["default_slippage"],
    board_lot: int = 0,
    min_comm: float = 0.0,
    limit_check: bool = True,
    div_delay_days: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], List[Dict[str, Any]], Dict[str, float]]:
    """运行 V2.0.2 严格因果策略模拟（支持全池 85%/100% 及 12 万元整手方案 A 模拟）。"""
    codes = list(data.keys())
    spec_map = {c: data[c]["spec"] for c in codes}
    comm = CFG["commission_rate"]

    cash = float(capital)
    shares = dict.fromkeys(codes, 0.0)
    tax_lots: Dict[str, List[TaxLot]] = {c: [] for c in codes}
    pending_cash: Dict[int, float] = defaultdict(float)
    pending_exit: set[str] = set()
    annual_div: Dict[str, float] = defaultdict(float)

    trades: List[Dict[str, Any]] = []
    equity: List[float] = []
    cash_weights: List[float] = []
    stock_held_counts: List[int] = []
    zombie_weights: List[float] = []

    gross_div = tax_paid = trim_tax_paid = fees_paid = turnover = 0.0
    trap_exits = pending_exit_retries = blocked_lot = blocked_limit = blocked_untradable = 0
    max_single_stock_w = 0.0
    max_lt_sector_w = 0.0

    def _compute_targets(
        idx: int,
        retained_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        targets = {c: 0.0 for c in codes}
        existing_sec: Dict[str, float] = defaultdict(float)
        retained_map = retained_weights or {}

        # 先登记未满 1 年免税而暂留的非陷阱落选底仓（严格计入已占用的权益额度与行业敞口！）
        retained_total_w = 0.0
        retained_sec_cnt: Dict[str, int] = defaultdict(int)
        for rc, rw in retained_map.items():
            if rw <= 1e-6:
                continue
            retained_total_w += rw
            if rc in ETF_SECTOR_LOOKTHROUGH:
                for sec, r in ETF_SECTOR_LOOKTHROUGH[rc].items():
                    existing_sec[sec] += rw * r
            elif rc in spec_map:
                existing_sec[spec_map[rc].broad_sector] += rw
                if spec_map[rc].asset_type == "stock":
                    retained_sec_cnt[spec_map[rc].broad_sector] += 1

        avail_equity_budget = max(0.0, equity_target - retained_total_w)
        stock_budget = avail_equity_budget

        # 若为方案 A 分层模式，先锁定红利 ETF 底仓权重并登记穿透行业敞口
        if etf_fixed_weight is not None and etf_code in data:
            etf_w = min(etf_fixed_weight, avail_equity_budget)
            targets[etf_code] = etf_w
            stock_budget = max(0.0, avail_equity_budget - etf_w)
            for sec, ratio in ETF_SECTOR_LOOKTHROUGH.get(etf_code, {}).items():
                existing_sec[sec] += etf_w * ratio

        # 通过因果安全门禁者按 V2.0.2 得分投影定权
        raw_scores: Dict[str, float] = {}
        for c in codes:
            if etf_fixed_weight is not None and c == etf_code:
                continue
            if c in retained_map and retained_map[c] > 1e-6:
                continue
            a = data[c]
            if use_trap_guard and (a["trap_exit"][idx] or a["pause_buy"][idx]):
                continue
            sp = float(a["spread"][idx]) if np.isfinite(a["spread"][idx]) else 0.0
            vol = float(a["vol60"][idx]) if np.isfinite(a["vol60"][idx]) else CFG["vol_fallback_annual"]
            q_arr = a.get("quality")
            q_val = float(q_arr[idx]) if (q_arr is not None and np.isfinite(q_arr[idx])) else 75.0
            raw_scores[c] = compute_v2_weight_score(sp, q_val, vol)

        ranked_codes = sorted(raw_scores.keys(), key=lambda x: raw_scores[x], reverse=True)
        picked_scores: Dict[str, float] = {}
        sec_cnt: Dict[str, int] = defaultdict(int, retained_sec_cnt)
        lim_n = max_stocks if max_stocks is not None else (
            CFG["backtest"]["retail_max_stocks"] if etf_fixed_weight is not None else len(ranked_codes)
        )
        # 扣减仍在免税过渡期的暂留个股名额（防止方案 A 名额无限膨胀）
        retained_stock_cnt = sum(1 for rc, rw in retained_map.items() if rw > 1e-6 and spec_map[rc].asset_type == "stock")
        open_slots = max(0, lim_n - retained_stock_cnt)

        for c in ranked_codes:
            if len(picked_scores) >= open_slots:
                break
            bsec = spec_map[c].broad_sector
            if spec_map[c].asset_type == "stock" and sec_cnt[bsec] >= CFG["max_per_broad_sector"]:
                continue
            picked_scores[c] = raw_scores[c]
            if spec_map[c].asset_type == "stock":
                sec_cnt[bsec] += 1

        if picked_scores and stock_budget > 1e-6:
            w_sub = allocate_constrained_weights(
                picked_scores,
                spec_map,
                bucket_budget=stock_budget,
                existing_sector_exposure=existing_sec,
            )
            for c, w in w_sub.items():
                targets[c] = w
        return targets

    def _buy(c: str, budget: float, i: int, day: pd.Timestamp, reason: str, record: bool = True) -> float:
        nonlocal cash, fees_paid, turnover, blocked_lot, blocked_limit, blocked_untradable
        a = data[c]
        if budget <= 1e-6:
            return 0.0
        if not a["tradable"][i]:
            blocked_untradable += 1
            return 0.0
        if limit_check and _is_limit_blocked(a, dates, i, "buy"):
            blocked_limit += 1
            return 0.0
        price = float(a["open"][i]) * (1.0 + slippage)
        if price <= 0:
            return 0.0
        avail_cash = min(budget, cash)
        if avail_cash <= 1e-6:
            return 0.0
        if board_lot > 0:
            max_q = (avail_cash - min_comm) / price
            qty = float(int(max_q // board_lot) * board_lot)
            if qty <= 0:
                blocked_lot += 1
                return 0.0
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
                return 0.0
        else:
            qty = avail_cash / ((1.0 + comm) * price)
            gross_amt = qty * price
            fee = gross_amt * comm
            total_out = gross_amt + fee
            if total_out > cash:
                scale = cash / total_out
                qty *= scale
                gross_amt *= scale
                fee *= scale
                total_out = cash
        cash -= total_out
        fees_paid += fee
        turnover += gross_amt
        shares[c] += qty
        tax_lots[c].append(TaxLot(day, qty))
        if record:
            trades.append({
                "date": dates[i],
                "signal_date": dates[max(0, i - 1)],
                "code": c,
                "name": spec_map[c].name,
                "side": "买入/补低配",
                "price": round(price, 4),
                "shares": round(qty, 1),
                "reason": reason,
            })
        return total_out

    def _sell(c: str, qty: float, i: int, day: pd.Timestamp, reason: str, is_trap: bool = False, side_label: Optional[str] = None) -> bool:
        nonlocal cash, tax_paid, trim_tax_paid, fees_paid, turnover, trap_exits, blocked_limit, blocked_untradable
        a = data[c]
        if qty <= 1e-8 or shares[c] <= 1e-8:
            return False
        if not a["tradable"][i]:
            blocked_untradable += 1
            return False
        if limit_check and _is_limit_blocked(a, dates, i, "sell"):
            blocked_limit += 1
            return False
        qty = min(qty, shares[c])
        # 非清仓卖出受整手限制；清仓全部持仓允许碎股全清
        if board_lot > 0 and not is_trap and qty < shares[c] - 1e-6:
            qty = float(int(qty // board_lot) * board_lot)
            if qty <= 0:
                return False
        price = float(a["open"][i]) * (1.0 - slippage)
        etf = spec_map[c].asset_type != "stock"
        withheld = sell_fifo(tax_lots[c], qty, day, etf)
        gross_in = qty * price
        fee = (max(min_comm, gross_in * comm) if min_comm > 0 else gross_in * comm) + gross_in * stamp_rate(dates[i], etf)
        net = gross_in - fee - withheld
        cash += net
        tax_paid += withheld
        if not is_trap:
            trim_tax_paid += withheld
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
            "signal_date": dates[max(0, i - 1)],
            "code": c,
            "name": spec_map[c].name,
            "side": side_label or ("TrapGuard硬退出" if is_trap else "宽带减超配"),
            "price": round(price, 4),
            "shares": round(qty, 1),
            "reason": reason,
        })
        return True

    start_i = 1 if len(dates) > 1 else 0
    last_w_t: Dict[str, float] = {c: 0.0 for c in codes}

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

        # 1) 每日收盘后 TrapGuard 硬退出监控 + 停牌/跌停重试队列（无视持股期限立即清仓）
        if i > start_i and use_trap_guard:
            for c in codes:
                if shares[c] > 1e-8 and data[c]["trap_exit"][i - 1]:
                    pending_exit.add(c)
            for c in list(pending_exit):
                if shares[c] <= 1e-8:
                    pending_exit.discard(c)
                    continue
                if _sell(c, shares[c], i, day, "财年派息大降>25%/停派且连续破250日年线滞后带", is_trap=True):
                    pending_exit.discard(c)
                else:
                    pending_exit_retries += 1

        # 2) 严格因果建仓（i=1 使用 i=0 收盘信号，绝不使用当日收盘看当日开盘）
        if i == start_i:
            sig_idx = max(0, i - 1)
            last_w_t = _compute_targets(sig_idx)
            for c in codes:
                if last_w_t[c] > 0:
                    _buy(c, capital * last_w_t[c], i, day, "期初建仓", record=False)
            if sweep_leftover_to_etf and etf_code in data:
                cash_floor = capital * (1.0 - equity_target)
                excess = cash - cash_floor
                if excess > max(500.0, min_comm * 10):
                    _buy(etf_code, excess, i, day, "期初整手零头归集至ETF", record=False)

        # 3) 半年度宽带再平衡（严格按 t-1 收盘估单、t 日开盘成交、严守 15% 现金底与免税优先轮出）
        elif i > start_i and (i - start_i) % rebal_every == 0:
            ref_px = {c: float(data[c]["raw_close"][i - 1]) for c in codes}
            nav_ref = cash + sum(pending_cash.values()) + sum(shares[c] * ref_px[c] for c in codes)

            # 先计算理想新目标（尚未扣留存批），识别哪些持仓已落选或进入 PAUSE_REVIEW
            ideal_w = _compute_targets(i - 1)
            retained_weights: Dict[str, float] = {}

            # 3a) 处理非陷阱落选股：仅卖出满 1 年免税批，未满 1 年批次保留并登记占用额度！
            for c in codes:
                if shares[c] <= 1e-8 or ideal_w.get(c, 0.0) > 1e-9:
                    continue
                etf = spec_map[c].asset_type != "stock"
                tf_qty = _tax_free_shares(tax_lots[c], shares[c], day, etf)
                if tf_qty > 1e-6:
                    _sell(c, tf_qty, i, day, "落选/待复核标的满1年免税批次轮出", is_trap=False, side_label="免税轮出")
                if shares[c] > 1e-8 and nav_ref > 0:
                    retained_weights[c] = (shares[c] * ref_px[c]) / nav_ref

            # 3b) 扣除未满 1 年留存底仓占用的权益预算与行业额度后，重新投影最终目标权重！
            last_w_t = _compute_targets(i - 1, retained_weights=retained_weights)

            # 3c) 对目标池内显著超配标的（>+sell_drift），仅卖满 1 年免税批次减仓
            for c in codes:
                if shares[c] <= 1e-8 or last_w_t.get(c, 0.0) <= 1e-9:
                    continue
                cur_val = shares[c] * ref_px[c]
                tgt_val = nav_ref * last_w_t[c]
                if cur_val > tgt_val * (1.0 + sell_drift):
                    want_qty = (cur_val - tgt_val) / max(1e-6, ref_px[c])
                    etf = spec_map[c].asset_type != "stock"
                    tf_qty = _tax_free_shares(tax_lots[c], shares[c], day, etf)
                    sell_qty = min(want_qty, tf_qty)
                    if sell_qty > 1e-6:
                        _sell(c, sell_qty, i, day, f"超配>{int(sell_drift*100)}%满1年免税批宽带减仓")

            # 3d) 现金安全垫护栏：若牛市上涨导致总权益超过 equity_target + 3%，优先减免税批回补 15% 现金底
            cur_eq_val = sum(shares[c] * ref_px[c] for c in codes)
            if equity_target < 0.999 and cur_eq_val > nav_ref * (equity_target + cash_floor_tol):
                excess_eq = cur_eq_val - nav_ref * equity_target
                for c in sorted(codes, key=lambda x: shares[x] * ref_px[x], reverse=True):
                    if excess_eq <= max(500.0, min_comm * 10):
                        break
                    c_val = shares[c] * ref_px[c]
                    if c_val <= 1e-6:
                        continue
                    etf = spec_map[c].asset_type != "stock"
                    tf_qty = _tax_free_shares(tax_lots[c], shares[c], day, etf)
                    if tf_qty <= 1e-6:
                        continue
                    over = max(0.0, c_val - nav_ref * last_w_t.get(c, 0.0))
                    want_val = min(excess_eq, over if over > 500.0 else c_val * (excess_eq / cur_eq_val))
                    sell_qty = min(tf_qty, want_val / max(1e-6, ref_px[c]))
                    if sell_qty * ref_px[c] > max(500.0, min_comm * 10):
                        if _sell(c, sell_qty, i, day, "权益超配回补15%现金安全垫"):
                            excess_eq -= sell_qty * ref_px[c]

            # 3e) 仅使用超出真实 15% 现金安全垫的闲置现金补齐低配标的（绝不掏空现金垫！）
            cash_floor = nav_ref * (1.0 - equity_target)
            underweight_order = sorted(
                [c for c in codes if last_w_t.get(c, 0.0) > 0 and data[c]["tradable"][i]],
                key=lambda c: (nav_ref * last_w_t[c] - shares[c] * ref_px[c]),
                reverse=True,
            )
            for c in underweight_order:
                avail = max(0.0, cash - cash_floor)
                if avail <= max(500.0, min_comm * 10):
                    break
                cur_val = shares[c] * ref_px[c]
                tgt_val = nav_ref * last_w_t[c]
                if cur_val < tgt_val * (1.0 - buy_drift):
                    need = min(avail, tgt_val - cur_val)
                    if need > max(500.0, min_comm * 10):
                        _buy(c, need, i, day, "半年度宽带补低配/股息复投")

            # 3f) 小资金整手残余归集：超出 15% 现金垫的零头资金归集至低单价红利 ETF
            if sweep_leftover_to_etf and etf_code in data:
                avail = max(0.0, cash - cash_floor)
                if avail > max(500.0, min_comm * 10):
                    _buy(etf_code, avail, i, day, "整手零头归集至红利ETF")

        if payouts > 0:
            gross_div += payouts
            annual_div[date[:4]] += payouts
            if div_delay_days <= 0:
                cash += payouts
            else:
                pending_cash[i + div_delay_days] += payouts

        tot_cash = cash + sum(pending_cash.values())
        pos_vals = {c: shares[c] * float(data[c]["raw_close"][i]) for c in codes}
        nav = tot_cash + sum(pos_vals.values())
        equity.append(nav)
        cash_weights.append(tot_cash / nav if nav > 0 else 0.0)
        stock_held_counts.append(sum(1 for c in codes if shares[c] > 1e-6 and spec_map[c].asset_type == "stock"))

        if nav > 0 and i >= start_i:
            zw = sum(pos_vals[c] for c in codes if shares[c] > 1e-6 and last_w_t.get(c, 0.0) <= 1e-9) / nav
            zombie_weights.append(zw)
            lt_sec: Dict[str, float] = defaultdict(float)
            for c, val in pos_vals.items():
                if val <= 0:
                    continue
                w = val / nav
                if spec_map[c].asset_type == "stock":
                    max_single_stock_w = max(max_single_stock_w, w)
                if c in ETF_SECTOR_LOOKTHROUGH:
                    for sec, r in ETF_SECTOR_LOOKTHROUGH[c].items():
                        lt_sec[sec] += w * r
                else:
                    lt_sec[spec_map[c].broad_sector] += w
            if lt_sec:
                max_lt_sector_w = max(max_lt_sector_w, max(lt_sec.values()))

    eq_arr = np.array(equity)
    stats = {
        "total_trades": len(trades),
        "trap_exit_count": trap_exits,
        "pending_exit_retries": pending_exit_retries,
        "avg_cash_pct": round(float(np.mean(cash_weights) * 100.0), 2),
        "max_stocks_held": int(max(stock_held_counts)) if stock_held_counts else 0,
        "final_stocks_held": int(stock_held_counts[-1]) if stock_held_counts else 0,
        "zombie_weight_mean_pct": round(float(np.mean(zombie_weights) * 100.0), 2) if zombie_weights else 0.0,
        "max_single_stock_pct": round(max_single_stock_w * 100.0, 2),
        "max_lt_sector_pct": round(max_lt_sector_w * 100.0, 2),
        "total_net_dividend_rmb": round(gross_div - tax_paid, 2),
        "total_div_tax_paid_rmb": round(tax_paid, 2),
        "trim_div_tax_paid_rmb": round(trim_tax_paid, 2),
        "total_fees_paid_rmb": round(fees_paid, 2),
        "traded_rmb": round(turnover, 2),
        "annual_turnover_x": round(turnover / max(1.0, float(np.mean(eq_arr))) / max(0.5, len(dates) / 252.0), 2),
        "blocked_lot": blocked_lot,
        "blocked_limit": blocked_limit,
        "blocked_untradable": blocked_untradable,
    }
    return eq_arr, np.array(cash_weights), stats, trades, dict(annual_div)


def simulate_passive_bh(
    data: Dict[str, Dict[str, Any]],
    dates: List[str],
    rates: np.ndarray,
    capital: float,
    *,
    equity_target: float = 1.0,
    slippage: float = CFG["backtest"]["default_slippage"],
    limit_check: bool = True,
    div_delay_days: int = 1,
) -> np.ndarray:
    """公平对照：同池等权买入持有 + T+1 分红复投原标的（与 simulate_v2 采用完全一致的因果起建、涨跌停与滑点规则）。"""
    codes = list(data.keys())
    comm = CFG["commission_rate"]
    cash = float(capital)
    shares = dict.fromkeys(codes, 0.0)
    tax_lots: Dict[str, List[TaxLot]] = {c: [] for c in codes}
    pending_cash: Dict[int, float] = defaultdict(float)
    pending_reinv: Dict[str, float] = defaultdict(float)
    equity: List[float] = []
    start_i = 1 if len(dates) > 1 else 0

    for i, date in enumerate(dates):
        day = pd.Timestamp(date)
        if i > 0:
            cash *= 1.0 + rates[i - 1]
        if i in pending_cash:
            cash += pending_cash.pop(i)

        payouts_by_c: Dict[str, float] = {}
        for c, a in data.items():
            if date in a["div_events"]:
                dps, split = a["div_events"][date]
                payouts_by_c[c] = distribute(tax_lots[c], dps, split)
                shares[c] *= split

        if i == start_i:
            per = capital * equity_target / len(codes)
            for c in codes:
                if not data[c]["tradable"][i] or (limit_check and _is_limit_blocked(data[c], dates, i, "buy")):
                    continue
                p = float(data[c]["open"][i]) * (1.0 + slippage)
                amt = min(per, cash)
                q = amt / ((1.0 + comm) * p)
                cash -= amt
                shares[c] += q
                tax_lots[c].append(TaxLot(day, q))
        elif i > start_i:
            ref_nav = cash + sum(pending_cash.values()) + sum(shares[c] * float(data[c]["raw_close"][i - 1]) for c in codes)
            cash_floor = ref_nav * (1.0 - equity_target)
            for c in codes:
                if pending_reinv[c] > 1e-6 and data[c]["tradable"][i]:
                    if limit_check and _is_limit_blocked(data[c], dates, i, "buy"):
                        continue
                    avail = max(0.0, cash - cash_floor)
                    amt = min(pending_reinv[c], avail)
                    if amt > 1.0:
                        p = float(data[c]["open"][i]) * (1.0 + slippage)
                        q = amt / ((1.0 + comm) * p)
                        cash -= amt
                        shares[c] += q
                        tax_lots[c].append(TaxLot(day, q))
                        pending_reinv[c] = max(0.0, pending_reinv[c] - amt)

        tot_p = sum(payouts_by_c.values())
        if tot_p > 0:
            if div_delay_days <= 0:
                cash += tot_p
            else:
                pending_cash[i + div_delay_days] += tot_p
            for c, amt in payouts_by_c.items():
                if amt > 0:
                    pending_reinv[c] += amt

        nav = cash + sum(pending_cash.values()) + sum(shares[c] * float(data[c]["raw_close"][i]) for c in codes)
        equity.append(nav)
    return np.array(equity)


def simulate_equal_weight_rebal(
    data: Dict[str, Dict[str, Any]],
    dates: List[str],
    rates: np.ndarray,
    capital: float,
    *,
    rebal_every: int = 252,
    equity_target: float = 0.85,
    slippage: float = CFG["backtest"]["default_slippage"],
    limit_check: bool = True,
    div_delay_days: int = 1,
) -> np.ndarray:
    """公平对照：同池年度等权再平衡（与 simulate_v2 统一 i=1 起建、t-1 收盘估单、T+1 派息、涨跌停、滑点与 FIFO）。"""
    codes = list(data.keys())
    comm = CFG["commission_rate"]
    cash = float(capital)
    shares = dict.fromkeys(codes, 0.0)
    tax_lots: Dict[str, List[TaxLot]] = {c: [] for c in codes}
    pending_cash: Dict[int, float] = defaultdict(float)
    equity: List[float] = []
    start_i = 1 if len(dates) > 1 else 0

    for i, date in enumerate(dates):
        day = pd.Timestamp(date)
        if i > 0:
            cash *= 1.0 + rates[i - 1]
        if i in pending_cash:
            cash += pending_cash.pop(i)

        payouts = 0.0
        for c, a in data.items():
            if date in a["div_events"]:
                dps, split = a["div_events"][date]
                payouts += distribute(tax_lots[c], dps, split)
                shares[c] *= split

        if i == start_i:
            per = capital * equity_target / len(codes)
            for c in codes:
                if not data[c]["tradable"][i] or (limit_check and _is_limit_blocked(data[c], dates, i, "buy")):
                    continue
                p = float(data[c]["open"][i]) * (1.0 + slippage)
                amt = min(per, cash)
                q = amt / ((1.0 + comm) * p)
                cash -= amt
                shares[c] += q
                tax_lots[c].append(TaxLot(day, q))
        elif i > start_i and (i - start_i) % rebal_every == 0:
            ref_px = {c: float(data[c]["raw_close"][i - 1]) for c in codes}
            nav_ref = cash + sum(pending_cash.values()) + sum(shares[c] * ref_px[c] for c in codes)
            tgt = nav_ref * equity_target / len(codes)
            for c in codes:
                if not data[c]["tradable"][i] or shares[c] <= 0:
                    continue
                if limit_check and _is_limit_blocked(data[c], dates, i, "sell"):
                    continue
                cur = shares[c] * ref_px[c]
                if cur > tgt * 1.02:
                    qty = min(shares[c], (cur - tgt) / max(1e-6, ref_px[c]))
                    etf = data[c]["spec"].asset_type != "stock"
                    tax = sell_fifo(tax_lots[c], qty, day, etf)
                    p_sell = float(data[c]["open"][i]) * (1.0 - slippage)
                    cash += qty * p_sell * (1.0 - comm - stamp_rate(date, etf)) - tax
                    shares[c] -= qty
            cash_floor = nav_ref * (1.0 - equity_target)
            for c in codes:
                if not data[c]["tradable"][i]:
                    continue
                if limit_check and _is_limit_blocked(data[c], dates, i, "buy"):
                    continue
                avail = max(0.0, cash - cash_floor)
                cur = shares[c] * ref_px[c]
                if cur < tgt * 0.98:
                    need = min(avail, tgt - cur)
                    if need > 100.0:
                        p_buy = float(data[c]["open"][i]) * (1.0 + slippage)
                        q = need / ((1.0 + comm) * p_buy)
                        cash -= need
                        shares[c] += q
                        tax_lots[c].append(TaxLot(day, q))

        if payouts > 0:
            if div_delay_days <= 0:
                cash += payouts
            else:
                pending_cash[i + div_delay_days] += payouts

        nav = cash + sum(pending_cash.values()) + sum(shares[c] * float(data[c]["raw_close"][i]) for c in codes)
        equity.append(nav)
    return np.array(equity)
