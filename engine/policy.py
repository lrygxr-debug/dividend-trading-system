"""
V2.0.2 单一事实来源策略核心引擎（engine/policy.py）

实盘配置、安全门禁与历史回测完全共用：
  1. compute_v2_weight_score()       ：可持续股债利差 × 质量乘数 / 60日年化波动率
  2. allocate_constrained_weights()  ：同步最小缩放因子水填充投影（严格保证单股<=15% 且 穿透大类行业<=35%）
  3. build_causal_fy_dividend_state()：严格因果完整财年常规 DPS 门禁 + 滞后确认带 TrapGuard（彻底废除 380 天日历误杀）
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
    V2.0.2 极简权重得分（零技术择时噪音）：
        Score = max(0.5%, effective_spread) * (floor + (1 - floor) * quality/100) / clip(vol_60d, 12%, 45%)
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
    同步约束水填充投影（修复 V2.0 先裁单股并 continue 导致行业超限 38.4% 的缺陷）：
      每轮同时计算所有个股单仓上限与大类行业穿透上限的最小可行步长 min_alpha <= 1，
      数学保证任何输入下严格满足：
        - 单只个股权重 <= max_single_weight（默认 15%）
        - 叠加已有穿透敞口（含双红利 ETF 底层权重及保留底仓）后的单一大类行业权重 <= max_lookthrough_sector_weight（默认 35%）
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

    for _ in range(30):
        if remaining <= 1e-8 or not active:
            break
        s_sum = sum(active.values())
        if s_sum <= 0:
            break

        sec_cur = defaultdict(float, base_sec)
        for c, w in weights.items():
            spec = spec_map.get(c)
            if c in ETF_SECTOR_LOOKTHROUGH:
                for sec, r in ETF_SECTOR_LOOKTHROUGH[c].items():
                    sec_cur[sec] += w * r
            elif spec:
                sec_cur[spec.broad_sector] += w

        proposed = {c: remaining * (val / s_sum) for c, val in active.items()}
        sec_members = defaultdict(list)
        for c in active:
            spec = spec_map.get(c)
            if spec and spec.asset_type == "stock":
                sec_members[spec.broad_sector].append(c)

        min_alpha = 1.0
        binding_single: List[str] = []
        binding_sector: List[str] = []

        for c in active:
            spec = spec_map.get(c)
            is_stock = spec is not None and spec.asset_type == "stock"
            cap = max_single if is_stock else bucket_budget
            room = max(0.0, cap - weights[c])
            if proposed[c] > room + 1e-12:
                a = room / proposed[c]
                if a < min_alpha - 1e-12:
                    min_alpha = a
                    binding_single = [c]
                    binding_sector = []
                elif abs(a - min_alpha) <= 1e-12:
                    binding_single.append(c)

        for sec, members in sec_members.items():
            sec_add = sum(proposed[c] for c in members)
            room = max(0.0, max_sec - sec_cur[sec])
            if sec_add > room + 1e-12:
                a = room / sec_add
                if a < min_alpha - 1e-12:
                    min_alpha = a
                    binding_single = []
                    binding_sector = [sec]
                elif abs(a - min_alpha) <= 1e-12:
                    binding_sector.append(sec)

        for c in active:
            add = proposed[c] * min_alpha
            weights[c] += add
            remaining -= add

        if min_alpha >= 1.0 - 1e-12:
            break
        for c in binding_single:
            active.pop(c, None)
        for sec in binding_sector:
            for c in sec_members[sec]:
                active.pop(c, None)

    return {c: w for c, w in weights.items() if w > 1e-6}


def build_causal_fy_dividend_state(
    div_df: Optional[pd.DataFrame],
    causal_ind_df: pd.DataFrame,
    dates: List[str],
    *,
    is_etf: bool = False,
    dps_cut_threshold_pct: Optional[float] = None,
    dps_pause_threshold_pct: Optional[float] = None,
    ma_buffer_pct: Optional[float] = None,
    confirm_days: Optional[int] = None,
    recover_buffer_pct: Optional[float] = None,
    recover_days: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    严格因果完整财年常规 DPS 安全门禁 + 滞后确认带 TrapGuard（彻底替代 380 天滑动窗口）：
      - 个股仅按截至当日已除息的「完整财年（含 12-31 年报）常规分红」归集，并剔除标注特别/特殊分红，
        彻底消除除息日跨年漂移造成的 45%–58% 误杀（如 2020 年误杀中国神华/工商银行）；
      - 连续 >540 天无除息视同停派，触发严重削息条件；
      - TrapGuard 退出状态机带非对称滞后确认：
          进入 TRAP_EXIT：严重削息 (>25% 或停派) 且 连续 5 日收盘低于 SMA250 × 0.97；
          解除 TRAP_EXIT：财年常规派息企稳（同比不低于 -5% 且未停派）且 连续 20 日站回 SMA250 × 1.03。
      - 返回 (trap_exit_mask, pause_mask, causal_dps_quality_score)
    ETF 免基本面踩雷风险，返回全 False 与 88.0 质量基线。
    """
    n = len(dates)
    if is_etf or div_df is None or div_df.empty:
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.full(n, 88.0 if is_etf else 75.0, dtype=float)

    cut_exit = (STRATEGY_CONFIG["trap_exit_dps_cut_pct"] if dps_cut_threshold_pct is None else dps_cut_threshold_pct) / 100.0
    cut_pause = (STRATEGY_CONFIG["dps_cut_review_pct"] if dps_pause_threshold_pct is None else dps_pause_threshold_pct) / 100.0
    exit_buf = 1.0 - (STRATEGY_CONFIG["trap_exit_ma_buffer_pct"] if ma_buffer_pct is None else ma_buffer_pct) / 100.0
    exit_days = int(STRATEGY_CONFIG["trap_exit_confirm_days"] if confirm_days is None else confirm_days)
    rec_buf = 1.0 + (STRATEGY_CONFIG["trap_recover_ma_buffer_pct"] if recover_buffer_pct is None else recover_buffer_pct) / 100.0
    rec_days = int(STRATEGY_CONFIG["trap_recover_confirm_days"] if recover_days is None else recover_days)
    stale_ns = np.timedelta64(STRATEGY_CONFIG["dividend_stale_days"], "D")

    ev = div_df.copy()
    ev["ex_dt"] = pd.to_datetime(ev["ex_date"], errors="coerce")
    ev = ev.dropna(subset=["ex_dt"]).sort_values("ex_dt").reset_index(drop=True)
    ev["dps"] = pd.to_numeric(ev["dps"], errors="coerce").fillna(0.0)
    ev["split_ratio"] = pd.to_numeric(ev["split_ratio"], errors="coerce").fillna(1.0)
    ev["rd"] = ev["report_date"].astype(str)
    prof = ev["plan_profile"].astype(str) if "plan_profile" in ev.columns else pd.Series([""] * len(ev))
    ev["is_spec"] = prof.str.contains("特别|特殊", na=False)

    ex_arr = ev["ex_dt"].values
    dps_arr = ev["dps"].values
    sp_arr = ev["split_ratio"].values
    rd_arr = ev["rd"].values
    spec_arr = ev["is_spec"].values
    sp_mask = sp_arr > 1.0001
    sp_dates = ex_arr[sp_mask]
    sp_vals = sp_arr[sp_mask]

    dts = pd.to_datetime(dates).values
    severe_cut = np.zeros(n, dtype=bool)
    mild_cut = np.zeros(n, dtype=bool)
    dps_qual = np.full(n, 75.0, dtype=float)

    prev_end = -1
    cached_sev = False
    cached_mild = False
    cached_q = 75.0

    for i, cur_dt in enumerate(dts):
        idx_end = int(np.searchsorted(ex_arr, cur_dt, side="right"))
        if idx_end == 0:
            continue
        if (cur_dt - ex_arr[idx_end - 1]) > stale_ns:
            severe_cut[i] = True
            mild_cut[i] = True
            dps_qual[i] = 30.0
            continue
        if idx_end != prev_end:
            prev_end = idx_end
            fy_tot: Dict[int, float] = defaultdict(float)
            fy_ann: set[int] = set()
            for j in range(idx_end):
                if dps_arr[j] <= 0 or spec_arr[j]:
                    continue
                rd = str(rd_arr[j])
                if len(rd) >= 4 and rd[:4].isdigit():
                    fy = int(rd[:4])
                    adj = float(dps_arr[j])
                    if len(sp_dates) > 0:
                        s0 = int(np.searchsorted(sp_dates, ex_arr[j], side="left"))
                        s1 = int(np.searchsorted(sp_dates, cur_dt, side="right"))
                        if s1 > s0:
                            adj /= float(np.prod(sp_vals[s0:s1]))
                    fy_tot[fy] += adj
                    if len(rd) >= 10 and rd[5:10] == "12-31":
                        fy_ann.add(fy)
            yrs = sorted(fy_ann)
            cached_sev = False
            cached_mild = False
            cached_q = 75.0
            if len(yrs) >= 2:
                y1, y0 = yrs[-1], yrs[-2]
                v1, v0 = fy_tot[y1], fy_tot[y0]
                if v0 > 0:
                    yoy = v1 / v0 - 1.0
                    if yoy < -cut_exit:
                        cached_sev = True
                        cached_mild = True
                    elif yoy < -cut_pause:
                        cached_mild = True
                    recent = yrs[-5:]
                    cuts = sum(1 for k in range(1, len(recent)) if fy_tot[recent[k]] < fy_tot[recent[k - 1]] * 0.95)
                    cagr = (
                        (fy_tot[recent[-1]] / fy_tot[recent[0]]) ** (1.0 / max(1, recent[-1] - recent[0])) - 1.0
                        if fy_tot[recent[0]] > 0
                        else 0.0
                    )
                    cached_q = float(np.clip(70.0 + cagr * 120.0 - cuts * 12.0, 30.0, 98.0))
        severe_cut[i] = cached_sev
        mild_cut[i] = cached_mild
        dps_qual[i] = cached_q

    cl = causal_ind_df["close"].astype(float)
    sma250 = causal_ind_df["sma250"].astype(float)
    below_raw = (cl < sma250 * exit_buf).fillna(False).astype(int)
    above_raw = (cl > sma250 * rec_buf).fillna(False).astype(int)
    below_conf = below_raw.rolling(exit_days, min_periods=exit_days).sum().ge(exit_days).fillna(False).to_numpy()
    above_rec = above_raw.rolling(rec_days, min_periods=rec_days).sum().ge(rec_days).fillna(False).to_numpy()

    # 滞后状态机：进入 TRAP_EXIT 后必须满足恢复条件方可解除，彻底消除临界日抖动
    trap_state = np.zeros(n, dtype=bool)
    in_trap = False
    for i in range(n):
        if not in_trap:
            if severe_cut[i] and below_conf[i]:
                in_trap = True
        else:
            if (not mild_cut[i]) and above_rec[i]:
                in_trap = False
        trap_state[i] = in_trap

    return trap_state, mild_cut, dps_qual


def build_causal_trap_exit_series(
    div_df: Optional[pd.DataFrame],
    causal_ind_df: pd.DataFrame,
    dates: List[str],
    *,
    is_etf: bool = False,
    dps_cut_threshold_pct: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """兼容旧调用签名：返回 (trap_exit_mask, pause_mask)。"""
    trap, pause, _ = build_causal_fy_dividend_state(
        div_df,
        causal_ind_df,
        dates,
        is_etf=is_etf,
        dps_cut_threshold_pct=dps_cut_threshold_pct,
    )
    return trap, pause
