"""
V2.0 单一事实来源策略核心引擎（engine/policy.py）

严格保证「实盘每日配置 == 历史同源回测」：
  1. compute_v2_weight_score()       ：可持续股债利差 × 盈利质量乘数 / 60日年化波动率
  2. allocate_constrained_weights()  ：在单股上限（<=15%）与大类行业穿透上限（<=35%）约束下迭代定权
  3. build_causal_trap_exit_series() ：严格因果 TrapGuard 价值陷阱退出序列（供回测调用）
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config.stock_pool import ETF_SECTOR_LOOKTHROUGH, STRATEGY_CONFIG, AssetSpec


def compute_v2_weight_score(
    effective_spread_pct: float,
    quality_score: float,
    vol_60d_annual: float,
    cfg: Dict = STRATEGY_CONFIG,
) -> float:
    """
    V2.0 极简权重得分（零技术择时噪音）：
        Score = max(0.5%, effective_spread) * (floor + (1 - floor) * quality/100) / clip(vol_60d, 12%, 45%)
    当有效利差 <= 0 时给予极小基础权重底（0.5%）而非负权。
    """
    sp = max(0.5, float(effective_spread_pct or 0.0))
    qf_floor = float(cfg["quality_weight_floor"])
    q_norm = float(np.clip((quality_score if quality_score is not None else 70.0) / 100.0, 0.0, 1.0))
    quality_mult = qf_floor + (1.0 - qf_floor) * q_norm
    v = float(vol_60d_annual) if (vol_60d_annual is not None and np.isfinite(vol_60d_annual) and vol_60d_annual > 0) else cfg["vol_fallback_annual"]
    vol_clamped = float(np.clip(v, cfg["vol_floor_annual"], cfg["vol_cap_annual"]))
    return round((sp * quality_mult) / vol_clamped, 4)


def allocate_constrained_weights(
    raw_scores: Dict[str, float],
    spec_map: Dict[str, AssetSpec],
    *,
    bucket_budget: float,
    max_single_weight: Optional[float] = None,
    max_lookthrough_sector_weight: Optional[float] = None,
    existing_sector_exposure: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    在预算 bucket_budget 内，将 raw_scores 归一化并严格投影到：
      - 单只股票总权重 <= max_single_weight（默认 15%，ETF 不受个股上限束缚）
      - 叠加已有穿透敞口（如 510880 底层行业）后的单一大类行业总权重 <= max_lookthrough_sector_weight（默认 35%）
    """
    if bucket_budget <= 0 or not raw_scores:
        return {}
    max_single = STRATEGY_CONFIG["max_single_stock_weight"] if max_single_weight is None else max_single_weight
    max_sec = STRATEGY_CONFIG["max_lookthrough_sector_weight"] if max_lookthrough_sector_weight is None else max_lookthrough_sector_weight
    base_sec = defaultdict(float, existing_sector_exposure or {})

    active = {c: max(1e-6, float(v)) for c, v in raw_scores.items() if float(v) > 0}
    if not active:
        return {}

    weights = {c: 0.0 for c in active}
    remaining = float(bucket_budget)

    # 迭代水填充投影：将超限部分按剩余额度重分配给未触顶标的
    for _ in range(15):
        if remaining <= 1e-7 or not active:
            break
        s_sum = sum(active.values())
        if s_sum <= 0:
            break
        # 当前每大类行业还可容纳的剩余空间
        sec_cur = defaultdict(float, base_sec)
        for c, w in weights.items():
            spec = spec_map.get(c)
            if c in ETF_SECTOR_LOOKTHROUGH:
                for sec, r in ETF_SECTOR_LOOKTHROUGH[c].items():
                    sec_cur[sec] += w * r
            elif spec:
                sec_cur[spec.broad_sector] += w

        proposed = {c: remaining * (val / s_sum) for c, val in active.items()}
        capped_any = False

        # 先按单股上限裁剪
        for c in list(active.keys()):
            spec = spec_map.get(c)
            is_stock = spec is not None and spec.asset_type == "stock"
            cap = max_single if is_stock else bucket_budget
            if weights[c] + proposed[c] > cap + 1e-9:
                add = max(0.0, cap - weights[c])
                weights[c] += add
                remaining -= add
                del active[c]
                capped_any = True

        if capped_any:
            continue

        # 再按大类行业穿透上限裁剪（针对个股）
        sec_proposed = defaultdict(list)
        for c in active:
            spec = spec_map.get(c)
            if spec and spec.asset_type == "stock":
                sec_proposed[spec.broad_sector].append(c)

        for sec, members in sec_proposed.items():
            sec_add = sum(proposed[c] for c in members)
            sec_room = max(0.0, max_sec - sec_cur[sec])
            if sec_add > sec_room + 1e-9:
                scale = sec_room / sec_add if sec_add > 0 else 0.0
                for c in members:
                    add = proposed[c] * scale
                    weights[c] += add
                    remaining -= add
                    del active[c]
                capped_any = True

        if not capped_any:
            for c, add in proposed.items():
                weights[c] += add
            remaining = 0.0
            break

    return {c: w for c, w in weights.items() if w > 1e-6}


def build_causal_trap_exit_series(
    div_df: Optional[pd.DataFrame],
    causal_ind_df: pd.DataFrame,
    dates: List[str],
    *,
    is_etf: bool = False,
    dps_cut_threshold_pct: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    严格因果构造回测每日：
      - trap_exit_mask (bool array): 同比近380日复权派息较前380日下降 >20% 且 收盘价 < 250日年线
      - pause_mask     (bool array): 同比派息下降 >5%（用于严格暂停新增低配）
    ETF 无基本面踩雷风险，始终返回全 False。
    """
    n = len(dates)
    if is_etf or div_df is None or div_df.empty:
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)

    cut_exit = (STRATEGY_CONFIG["trap_exit_dps_cut_pct"] if dps_cut_threshold_pct is None else dps_cut_threshold_pct) / 100.0
    cut_pause = STRATEGY_CONFIG["dps_cut_review_pct"] / 100.0

    ev = div_df.copy()
    ev["ex_dt"] = pd.to_datetime(ev["ex_date"], errors="coerce")
    ev = ev.dropna(subset=["ex_dt"]).sort_values("ex_dt").reset_index(drop=True)
    ev["dps"] = pd.to_numeric(ev["dps"], errors="coerce").fillna(0.0)
    ev["split_ratio"] = pd.to_numeric(ev["split_ratio"], errors="coerce").fillna(1.0)
    ex_arr = ev["ex_dt"].values
    dps_arr = ev["dps"].values
    sp_arr = ev["split_ratio"].values
    sp_mask = sp_arr > 1.0001
    sp_dates = ex_arr[sp_mask]
    sp_vals = sp_arr[sp_mask]

    dts = pd.to_datetime(dates).values
    d380 = np.timedelta64(380, "D")
    d760 = np.timedelta64(760, "D")

    def _sum_win(cur_dt: np.datetime64, s_dt: np.datetime64, e_dt: np.datetime64) -> float:
        i0 = int(np.searchsorted(ex_arr, s_dt, side="left"))
        i1 = int(np.searchsorted(ex_arr, e_dt, side="right"))
        tot = 0.0
        for j in range(i0, i1):
            if dps_arr[j] <= 0:
                continue
            adj = float(dps_arr[j])
            if len(sp_dates) > 0:
                s0 = int(np.searchsorted(sp_dates, ex_arr[j], side="left"))
                s1 = int(np.searchsorted(sp_dates, cur_dt, side="right"))
                if s1 > s0:
                    adj /= float(np.prod(sp_vals[s0:s1]))
            tot += adj
        return tot

    severe_cut = np.zeros(n, dtype=bool)
    mild_cut = np.zeros(n, dtype=bool)
    for i, cur_dt in enumerate(dts):
        if i < 250:
            continue
        now_d = _sum_win(cur_dt, cur_dt - d380, cur_dt)
        prev_d = _sum_win(cur_dt, cur_dt - d760, cur_dt - d380)
        if prev_d > 0:
            if now_d < prev_d * (1.0 - cut_exit):
                severe_cut[i] = True
                mild_cut[i] = True
            elif now_d < prev_d * (1.0 - cut_pause):
                mild_cut[i] = True

    cl = causal_ind_df["close"].astype(float)
    sma250 = causal_ind_df["sma250"].astype(float)
    below250 = (cl < sma250).fillna(False).to_numpy()
    return (severe_cut & below250), mild_cut
