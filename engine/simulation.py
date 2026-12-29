"""固定名单的研究组合。收盘生成指令，下个市场交易日的可交易开盘执行。"""
from collections import defaultdict

import numpy as np
import pandas as pd

from config.stock_pool import STRATEGY_CONFIG as CFG
from engine.ledger import TaxLot, distribute, sell_fifo, stamp_rate


def order_signals(data, dates, cfg, *, adx=None, rsi=None):
    """只使用信号日及以前的字段。无真实成交量的日子不能生成信号。"""
    adx = CFG["adx_strong_min"] if adx is None else adx
    rsi = CFG["rsi_oversold"] if rsi is None else rsi
    decisions = defaultdict(list)
    for code, a in data.items():
        m = a["ind"]
        turn = m.macd_golden_cross.eq(True) | (m.macd_hist.diff() > 0) | (m.ema5 > m.ema20)
        falling = (m.adx14 > adx) & (m.minus_di > m.plus_di) & ~turn
        below_week = m.close < m.wma60
        below = (m.close < m.sma120) | below_week
        oversold = m.rsi6_min12 < rsi
        spread = pd.Series(a["spread"])
        buy = (below & m.sma120.notna() & ~falling & spread.notna()
               & (oversold | ((spread >= cfg["entry_spread_min"]) & turn))
               & (turn | (m.rsi6 < CFG["rsi_severe_oversold"])))
        hot = (m.rsi6 > CFG["rsi_overbought"]) | (m.rsi6_max12 > cfg["rsi_hot_max12"])
        sell = hot & (m.macd_death_cross.eq(True) | (m.macd_dif < m.macd_dea) | (m.macd_hist.diff() < 0))
        rank = spread + 0.6 * below_week
        reinvest = (spread - (m.close / m.sma120 - 1).fillna(0) * 15
                    + 1.2 * below_week - 10 * (m.rsi6 > CFG["rsi_overbought"]))
        step = cfg["rebalance_interval_days"]
        for t in range(step, len(dates) - 1, step):
            if a["tradable"][t] and np.isfinite(spread[t]):
                decisions[t+1].append((code, buy[t], sell[t], rank[t], reinvest[t]))
    return decisions


def simulate(data, dates, rates, capital, cfg, decisions, *, mode="strategy", slippage=0.0):
    """passive 逐标的分红复投；core 沿用核心复投规则，关闭机动交易。"""
    codes = list(data)
    comm = CFG["commission_rate"]
    passive = mode == "passive"
    ratio = 1.0 if passive else cfg["initial_core_ratio"]
    cash = capital
    shares = dict.fromkeys(codes, 0.0)
    tax_lots = {c: [] for c in codes}
    # 每个标的一次完整的机动仓周期，可分批加仓。
    swing = defaultdict(float)
    cost = defaultdict(float)
    income = defaultdict(float)
    oldest, newest = {}, {}
    pending = defaultdict(float)
    annual = defaultdict(float)
    trades, closed = [], []
    tax = gross = turnover = 0.0
    equity, cash_weights, swing_weights = [], [], []
    blocked = 0

    def purchase(c, budget, tactical=False):
        nonlocal cash, turnover
        if budget <= 1e-8:
            return
        price = data[c]["open"][i] * (1 + slippage)
        qty = budget / ((1 + comm) * price)
        cash -= budget
        turnover += qty * price
        tax_lots[c].append(TaxLot(day, qty))
        shares[c] += qty
        if tactical:
            if not swing[c]:
                oldest[c] = day
            newest[c] = day
            swing[c] += qty
            cost[c] += budget
        if i and not passive:
            trades.append(dict(date=date, signal_date=dates[i-1], code=c, name=data[c]["spec"].name,
                               side="机动买入" if tactical else "核心复投",
                               price=round(price, 4), gain_pct=None, reason="前一交易日收盘筛选"))

    for i, date in enumerate(dates):
        day = pd.Timestamp(date)
        if i:
            cash *= 1 + rates[i-1]
        # 除息前持仓享有分配。新分红在当天交易完成后才记入现金。
        payouts = {}
        for c, a in data.items():
            if date in a["div_events"]:
                dps, split = a["div_events"][date]
                payouts[c] = distribute(tax_lots[c], dps, split)
                shares[c] *= split
                income[c] += swing[c] * dps
                swing[c] *= split
        if i == 0:
            for c in codes:
                purchase(c, capital * ratio / len(codes))
        elif passive:
            for c in codes:
                if pending[c] and data[c]["tradable"][i]:
                    purchase(c, min(pending[c], cash))
                    pending[c] = 0
        elif i in decisions:
            orders = decisions[i]
            prev = equity[-1]
            # 仅用昨收现金安排买单，不预支当天卖出款。
            available = cash
            sold = set()
            if mode == "strategy":
                for c, _, sell, _, _ in orders:
                    if not sell or not swing[c]:
                        continue
                    a = data[c]
                    spec = a["spec"]
                    split = a["div_events"].get(date, (0, 1))[1]
                    gain = a["raw_close"][i-1] * swing[c] / split * (1 + comm) / cost[c] - 1
                    if gain * 100 < spec.swing_threshold_pct or (pd.Timestamp(dates[i-1]) - newest[c]).days <= CFG["dividend_tax_short_days"]:
                        continue
                    if not a["tradable"][i]:
                        blocked += 1
                        continue
                    price = a["open"][i] * (1 - slippage)
                    etf = spec.asset_type != "stock"
                    withheld = sell_fifo(tax_lots[c], swing[c], day, etf)
                    tax += withheld
                    annual[date[:4]] -= withheld
                    turnover += swing[c] * price
                    net = swing[c] * price * (1 - comm - stamp_rate(date, etf)) - withheld
                    cash += net
                    pnl = net + income[c] - cost[c]
                    closed.append(pnl)
                    trades.append(dict(date=date, signal_date=dates[i-1], code=c, name=spec.name,
                                       side="机动卖出", price=round(price, 4),
                                       gain_pct=round(100 * pnl / cost[c], 2), reason="前收达到止盈条件"))
                    sold.add(c)
                    shares[c] -= swing[c]
                    swing[c] = cost[c] = income[c] = 0.0
                for c, buy, _, _, _ in sorted(orders, key=lambda x: -x[3]):
                    if not buy or c in sold or available < prev * cfg["min_cash_reserve_ratio"]:
                        continue
                    split = data[c]["div_events"].get(date, (0, 1))[1]
                    room = prev / len(codes) * cfg["max_swing_slot_ratio"] - swing[c] * data[c]["raw_close"][i-1] / split
                    amount = min(available - prev * cfg["min_cash_after_buy_ratio"], room)
                    if amount < prev * cfg["min_order_equity_ratio"]:
                        continue
                    if not data[c]["tradable"][i]:
                        blocked += 1
                        continue
                    purchase(c, amount, True)
                    available -= amount
            if available > prev * cfg["reinvest_cash_trigger_ratio"]:
                targets = [r[0] for r in sorted(orders, key=lambda x: -x[4]) if r[0] not in sold][:cfg["reinvest_top_n"]]
                for c in targets:
                    if data[c]["tradable"][i]:
                        purchase(c, (available - prev * cfg["reinvest_keep_cash_ratio"]) / len(targets))
                    else:
                        blocked += 1
        for c, amount in payouts.items():
            cash += amount
            gross += amount
            annual[date[:4]] += amount
            if passive:
                pending[c] += amount
        nav = cash + sum(shares[c] * data[c]["raw_close"][i] for c in codes)
        equity.append(nav)
        cash_weights.append(cash / nav)
        swing_weights.append(sum(swing[c] * data[c]["raw_close"][i] for c in codes) / nav)

    opened = []
    for c in codes:
        if swing[c]:
            value = swing[c] * data[c]["raw_close"][-1]
            opened.append(dict(code=c, days=int((day-oldest[c]).days), value=round(value, 2),
                               pnl=round(value + income[c] - cost[c], 2)))
    stats = dict(total_trades=len(trades), swing_closed_trades=len(closed),
                 swing_win_rate_pct=round(100 * sum(1 for x in closed if x > 0) / len(closed), 1) if closed else None,
                 closed_pnl_rmb=round(sum(closed), 2), open_positions=opened,
                 open_loss_count=sum(1 for r in opened if r["pnl"] < 0),
                 open_pnl_rmb=round(sum(r["pnl"] for r in opened), 2),
                 open_loss_rmb=round(sum(min(r["pnl"], 0) for r in opened), 2),
                 max_open_days=max((r["days"] for r in opened), default=0),
                 avg_cash_pct=round(100 * np.mean(cash_weights), 2),
                 avg_swing_pct=round(100 * np.mean(swing_weights), 2),
                 total_net_dividend_rmb=round(gross - tax, 2), total_div_tax_paid_rmb=round(tax, 2),
                 blocked_orders=blocked, traded_rmb=round(turnover, 2))
    return np.array(equity), np.array(cash_weights), stats, trades, annual
