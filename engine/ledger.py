"""独立税务账与策略账。适用普通流通股，按除息日近似现金到账日。"""
from dataclasses import dataclass

import pandas as pd

from config.stock_pool import STRATEGY_CONFIG as CFG


@dataclass
class TaxLot:
    acquired: pd.Timestamp
    shares: float
    dividends_per_share: float = 0.0


def tax_rate(acquired, sale):
    """买入至转让前一日，按月和年对日近似，月末按 pandas 截断。"""
    if sale <= acquired + pd.DateOffset(months=1):
        return CFG["dividend_tax_lt_30d"]
    if sale <= acquired + pd.DateOffset(years=1):
        return CFG["dividend_tax_30d_1y"]
    return 0.0


def distribute(lots, dps, ratio):
    gross = 0.0
    for lot in lots:
        gross += lot.shares * dps
        lot.dividends_per_share = (lot.dividends_per_share + dps) / ratio
        lot.shares *= ratio
    return gross


def sell_fifo(lots, shares, sale, is_etf=False):
    """从同一证券最早的税务批次扣股，与机动仓的经济成本分开。"""
    if shares < 0 or shares > sum(l.shares for l in lots) + 1e-7:
        raise ValueError("卖出数量超出持仓")
    tax = 0.0
    while shares > 1e-8 and lots:
        lot = lots[0]
        filled = min(shares, lot.shares)
        if not is_etf and lot.dividends_per_share:
            tax += filled * lot.dividends_per_share * tax_rate(lot.acquired, sale)
        lot.shares -= filled
        shares -= filled
        if lot.shares < 1e-8:
            lots.pop(0)
    return tax


def stamp_rate(day, is_etf):
    if is_etf:
        return 0.0
    return CFG["stamp_duty_sell"] * (2 if day < "2023-08-28" else 1)
