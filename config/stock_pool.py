"""
红利股交易系统 V2.0 — 50% 红利防御仓精选池与极简策略配置（单一事实来源）

V2.0 架构核心原则（经 2018–2026 跨池实证与价值陷阱压力测试确立）：
  1. 明确系统定位：服务整体投资组合中的「50% 红利防御仓」，放弃 20% 个股短线技术波段与
     RSI / MACD / 60周线 / ADX / 银行跷跷板等无正期望噪音择时。
  2. 估值与安全分离：先执行硬性分红安全门禁（PASS / PAUSE_REVIEW / TRAP_EXIT），
     未通过门禁的标的强制停止新增并在目标配置中归零；不以历史高息掩盖盈利衰退。
  3. 因果价值陷阱硬退出阀（TrapGuard）：同比常规派息下降 >20%（或连续两年利润大幅下滑/亏损）
     且收盘价跌破 250 日年线时硬性退出，杜绝「卖赢家补陷阱」的永久本金损失。
  4. 同源策略引擎：实盘配置、每日体检与历史回测 100% 共用 engine/policy.py，
     采用「可持续股债利差 × 盈利质量 / 60日年化波动率」低频宽带再平衡 + ETF 行业穿透风控。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class AssetSpec:
    rank: int
    code: str                   # 6位代码，如 601398
    market: str                 # sh / sz
    name: str                   # 中文名称
    asset_type: str             # cash_bond_etf / dividend_etf / stock
    tier: str                   # cash_bond / entry_etf / core_stock
    tier_label: str             # 中文分层标签
    sector: str                 # 细分子行业
    broad_sector: str           # 合并大类行业（用于集中度与 ETF 穿透上限控制）
    ownership: str              # 央企 / 国企 / 国资大金融 / 优质民企特例 / ETF
    is_bank: bool               # 是否银行板块
    is_financial: bool          # 是否金融行业（银行/保险，禁用工业 FCF 判定）
    policy_grade: str           # A(强承诺/章程底线/三年规划) / B(明确规划/持续高派息) / C(无硬性比例承诺) / N/A
    policy_note: str            # 分红政策要点

    @property
    def tencent_symbol(self) -> str:
        return f"{self.market}{self.code}"

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["tencent_symbol"] = self.tencent_symbol
        return d


# ==============================================================================
# 精选 23 只红利防御池（4只现金/利率债ETF + 1只红利ETF + 18只高股息蓝筹）
# ==============================================================================
STOCK_POOL: List[AssetSpec] = [
    # --- 1~4: 现金管理与低风险债券泊车垫 ---
    AssetSpec(1, "511880", "sh", "银华日利ETF", "cash_bond_etf", "cash_bond", "防御泊车·货币ETF",
              "货币基金", "现金债基", "ETF", False, True, "N/A", "场内货币ETF，再平衡资金泊车池"),
    AssetSpec(2, "511580", "sh", "国债政金债ETF", "cash_bond_etf", "cash_bond", "防御泊车·利率债",
              "利率债", "现金债基", "ETF", False, True, "N/A", "国债与政金债ETF，防御压舱石"),
    AssetSpec(3, "551510", "sh", "科创债ETF华泰柏瑞", "cash_bond_etf", "cash_bond", "防御泊车·信用债",
              "信用债", "现金债基", "ETF", False, True, "N/A", "高等级科创债ETF，稳健票息"),
    AssetSpec(4, "511070", "sh", "公司债ETF南方", "cash_bond_etf", "cash_bond", "防御泊车·信用债",
              "信用债", "现金债基", "ETF", False, True, "N/A", "高等级公司债ETF，低波动现金流"),

    # --- 5: 核心红利指数底仓 ETF（中小资金主力，无持股期限补税与单股黑天鹅风险） ---
    AssetSpec(5, "510880", "sh", "红利ETF华泰柏瑞", "dividend_etf", "entry_etf", "核心底仓·红利ETF",
              "红利指数", "红利指数", "ETF", False, False, "A", "上证红利指数50只核心篮子，免个人红利税期限差异"),

    # --- 6~23: 核心精选个股池（18只，覆盖公用/金融/通信/能源/交运/消费/医药） ---
    AssetSpec(6, "600900", "sh", "长江电力", "stock", "core_stock", "核心个股·公用事业",
              "电力公用事业", "公用事业", "央企", False, False, "A", "2026-2030年分红规划明确，水电类永续稳定现金流"),
    AssetSpec(7, "601318", "sh", "中国平安", "stock", "core_stock", "核心个股·大金融",
              "保险", "金融", "国资大金融", False, True, "A", "章程底线明确，长期稳健现金分红，综合金融龙头"),
    AssetSpec(8, "600941", "sh", "中国移动", "stock", "core_stock", "核心个股·通信运营",
              "通信运营商", "通信", "央企", False, False, "A", "公开承诺高派息比例（提升至75%以上），两万亿央企现金牛"),
    AssetSpec(9, "601728", "sh", "中国电信", "stock", "core_stock", "核心个股·通信运营",
              "通信运营商", "通信", "央企", False, False, "A", "承诺自2024年起三年内现金分红比例逐步提升至75%以上"),
    AssetSpec(10, "601857", "sh", "中国石油", "stock", "core_stock", "核心个股·能源石油",
              "能源石油", "能源", "央企", False, False, "A", "章程底线≥30%（近年实际分红率约45%-50%），周期型能源央企"),
    AssetSpec(11, "600028", "sh", "中国石化", "stock", "core_stock", "核心个股·能源石油",
              "能源石油", "能源", "央企", False, False, "A", "三年股东回报规划明确现金分红底线与回购，注意炼化周期"),
    AssetSpec(12, "600938", "sh", "中国海油", "stock", "core_stock", "核心个股·能源石油",
              "能源石油", "能源", "央企", False, False, "A", "2025-2027明确派息率不低于45%，低桶油成本海上油气龙头"),
    AssetSpec(13, "601088", "sh", "中国神华", "stock", "core_stock", "核心个股·能源煤炭",
              "能源煤炭", "能源", "央企", False, False, "A", "2025-2027承诺现金分红比例≥65%，煤电一体化龙头，注意煤价周期"),
    AssetSpec(14, "601398", "sh", "工商银行", "stock", "core_stock", "核心个股·国有大行",
              "银行", "金融", "央企", True, True, "A", "规划周期2026-2028，约30%稳定分红率+中期分红"),
    AssetSpec(15, "600036", "sh", "招商银行", "stock", "core_stock", "核心个股·零售银行",
              "银行", "金融", "央企", True, True, "A", "章程锁定现金分红不低于净利润30%，优质零售银行"),
    AssetSpec(16, "601006", "sh", "大秦铁路", "stock", "core_stock", "核心个股·交运铁路",
              "交运铁路", "交运", "央企", False, False, "A", "煤炭货运干线央企，需重点跟踪运量与盈利周期"),
    AssetSpec(17, "600795", "sh", "国电电力", "stock", "core_stock", "核心个股·公用事业",
              "电力公用事业", "公用事业", "央企", False, False, "A", "2025-2027全年现金分红规划明确，综合火水风光电龙头"),
    AssetSpec(18, "600887", "sh", "伊利股份", "stock", "core_stock", "核心个股·消费蓝筹",
              "消费乳品", "消费", "国资蓝筹", False, False, "A", "2025-2027每年现金分红率不低于70%，乳品龙头"),
    AssetSpec(19, "000538", "sz", "云南白药", "stock", "core_stock", "核心个股·医药消费",
              "医药消费", "医药", "国企", False, False, "B", "近年主动高比例现金分红，国资中药消费龙头"),
    AssetSpec(20, "600329", "sh", "达仁堂", "stock", "core_stock", "核心个股·医药消费",
              "医药消费", "医药", "国企", False, False, "A", "2026-2028分红规划明确，必须剔除非经常性股权转让特别分红"),
    AssetSpec(21, "600750", "sh", "华润江中", "stock", "core_stock", "核心个股·医药消费",
              "医药消费", "医药", "央企", False, False, "C", "无硬性比例承诺但历史高派息，央企华润系OTC现金牛"),
    AssetSpec(22, "601107", "sh", "四川成渝", "stock", "core_stock", "核心个股·高速公路",
              "高速公路", "交运", "国企", False, False, "A", "2026-2028每年现金分红比例规划明确，类债高速资产"),
    AssetSpec(23, "000333", "sz", "美的集团", "stock", "core_stock", "核心个股·白电龙头",
              "家电消费", "消费", "优质民企特例", False, False, "A", "2025-2027每年两次分红规划明确，高ROE全球化白电龙头"),
]

STOCK_POOL_MAP: Dict[str, AssetSpec] = {a.code: a for a in STOCK_POOL}

# 510880 上证红利 ETF 大类行业穿透权重（依据上证红利指数定期成分行业分布估算，季度核查更新）
ETF_SECTOR_LOOKTHROUGH: Dict[str, Dict[str, float]] = {
    "510880": {
        "金融": 0.28,
        "能源": 0.22,
        "交运": 0.14,
        "公用事业": 0.10,
        "工业周期": 0.14,
        "消费": 0.08,
        "医药": 0.04,
    }
}

# 基准指数与含息基准 ETF（510300 作为真实含息沪深300总收益基准，取代不含息 000300）
BENCHMARKS = {
    "000001": {"code": "000001", "market": "sh", "tencent_symbol": "sh000001", "name": "上证指数"},
    "000300": {"code": "000300", "market": "sh", "tencent_symbol": "sh000300", "name": "沪深300(价格)"},
    "399006": {"code": "399006", "market": "sz", "tencent_symbol": "sz399006", "name": "创业板指"},
}

BENCHMARK_TR_ETF = AssetSpec(
    0, "510300", "sh", "沪深300ETF(含息基准)", "dividend_etf", "benchmark", "宽基含息基准",
    "宽基指数", "宽基指数", "ETF", False, False, "N/A", "含分红再投资的沪深300真实总收益基准",
)

# ==============================================================================
# 数据拉取与接口工程参数
# ==============================================================================
DATA_FETCH_CONFIG = {
    "http_timeout_sec": 15,
    "http_max_retries": 3,
    "http_retry_backoff_sec": 0.4,
    "default_max_workers": 8,
    "tencent_max_bars_per_request": 640,    # 腾讯接口单次上限 640 根；分段严格 ≤2 年（~485 根）防静默截断
    "treasury_start_date": "2015-01-01",
    "dividend_start_date": "2014-01-01",
    "eastmoney_treasury_page_size": 500,
    "eastmoney_treasury_max_pages": 8,
    "eastmoney_dividend_page_size": 60,
    "eastmoney_financial_page_size": 28,
    "annual_financial_years": 7,
    "dividend_per_10_shares_unit": 10.0,
    "rmb_per_yi": 1e8,
    "kline_export_daily_bars": 260,         # 覆盖完整 250 日年线视角
    "kline_export_weekly_bars": 120,
    "ui_pack_daily_bars": 180,
    "ui_pack_weekly_bars": 80,
}

# ==============================================================================
# V2.0 核心策略参数（极简、低频、可验证、实盘与回测 100% 同源）
# ==============================================================================
STRATEGY_CONFIG = {
    "version": "2.0",
    "sleeve_role": "50% 红利防御仓（放弃个股技术波段，聚焦估值×质量×低波与防陷阱退出）",

    # --- A. 可持续股息率与特别分红平滑封顶 ---
    "spread_excellent": 2.5,                # 有效股债利差 >= 2.5%：高安全边际区
    "spread_good": 1.8,                     # 有效股债利差 >= 1.8%：合理收息区
    "spread_min_pass": 1.0,                 # 有效股债利差 < 1.0%：性价比偏薄
    "special_dividend_median_mult": 1.35,   # [平滑封顶] 常规年化 DPS 超过近 3-5 年中位数 1.35 倍即平滑封顶（消除悬崖跳变）
    "special_dividend_payout_cap": 0.90,    # 常规派息不超过扣非/归母 EPS 的 90%（剔除一次性资产变卖分红）
    "dividend_stale_days": 540,             # 超过 540 天无任何新除息视为暂停分红（ttm_dps 归零）
    "etf_dividend_window_days": 370,        # ETF 严格按近 370 天实际派息求和（兼容年派1/2/4次）
    "min_valid_div_yield_pct": 0.05,

    # --- B. 分红安全门禁与因果价值陷阱硬退出阀（TrapGuard） ---
    "dps_cut_review_pct": 5.0,              # 可比财年常规 DPS 同比降幅 >5% -> PAUSE_REVIEW（留 5% 汇率/尾差容忍带）
    "trap_exit_dps_cut_pct": 20.0,          # [TrapGuard] 同比常规 DPS 降幅 >20%（且破250日年线）-> TRAP_EXIT 硬退出
    "trap_exit_profit_drop_pct": 25.0,      # [TrapGuard] 利润连续两年下滑且累计降幅 >25%（且破250日年线）-> TRAP_EXIT
    "trap_exit_ma_period": 250,             # [TrapGuard] 250日年线趋势破坏确认
    "treasury_max_lag_calendar_days": 4,    # 允许中债曲线 T-1/跨周末滞后，避免 15:30–17:00 误锁全池
    "ma_obs_daily": 120,                    # 仅作图表观察线，不参与买卖决策
    "ma_obs_weekly": 60,                    # 仅作图表观察线，不参与买卖决策

    # --- C. 定权与风险约束（实盘配置与回测完全同源） ---
    "vol_window_days": 60,                  # 60日年化波动率（实验六证实 1 年前瞻 IC=-0.122 为全库最强因子）
    "vol_floor_annual": 0.12,               # 波动率下限夹紧 12%，防单一极低波股过度集中
    "vol_cap_annual": 0.45,                 # 波动率上限夹紧 45%
    "vol_fallback_annual": 0.22,
    "quality_weight_floor": 0.50,           # 质量乘数范围 [0.50, 1.00]：score 0->0.5, 100->1.0
    "max_single_stock_weight": 0.15,        # 单只个股占红利防御仓上限 15%
    "max_lookthrough_sector_weight": 0.35,  # 含 510880 穿透后的单一大类行业总暴露上限 35%
    "max_per_broad_sector": 2,              # 同大类行业最多入选个股数（金融/能源/交运/公用/消费/医药合并计数）

    # --- D. 交易成本、A股法定税费与整手约束 ---
    "trading_days_per_year": 252,
    "calendar_days_per_year": 365.25,
    "board_lot_shares": 100,                # A 股 1 手 = 100 股
    "min_commission_rmb": 5.0,              # 券商单笔最低佣金 5 元
    "commission_rate": 0.00025,             # 万 2.5 单边佣金
    "stamp_duty_sell": 0.0005,              # 2023-08-28 起 A 股卖出印花税万 5（ETF 免征）
    "default_slippage": 0.001,              # 实盘默认 10bp 单边冲击与滑点
    "dividend_tax_short_days": 30,          # 情景近似滑块用；回测用 ledger 按自然月/年对日
    "dividend_tax_mid_days": 365,
    "dividend_tax_lt_30d": 0.20,
    "dividend_tax_30d_1y": 0.10,
    "dividend_tax_gt_1y": 0.00,

    # --- E. 默认资金与随机蒙特卡洛规划参数（贴近个人现实，零幻想波段Alpha） ---
    "default_portfolio_capital_rmb": 120_000.0,    # 默认 50% 红利防御仓资金示例（如 24 万总资产中的 12 万）
    "default_annual_contribution_rmb": 50_000.0,   # 年新增储蓄 5 万元
    "default_annual_expense_rmb": 60_000.0,        # 家庭阶段年生活支出参考 6 万元
    "default_sim_yield_pct": 4.2,
    "default_sim_div_growth_pct": 2.0,
    "default_sim_volatility_pct": 16.0,
    "default_sim_inflation_pct": 2.0,
    "default_sim_after_tax_ratio": 0.95,

    # --- F. 同源历史回测参数（驱动 engine/policy.py 与 engine/simulation.py） ---
    "backtest": {
        "default_start_date": "2018-01-02",
        "initial_capital_rmb": 1_000_000.0,
        "retail_capital_rmb": 120_000.0,           # 同步输出 12 万元中小资金整手可执行模拟
        "equity_target_ratio": 0.85,               # 85% 红利权益 + 15% 现金/利率债安全垫
        "rebalance_interval_days": 126,            # 每半年（126个交易日）检视并宽带再平衡一次
        "rebalance_sell_drift_ratio": 0.15,        # 单标的超配 > +15% 相对偏离时才减仓（低换手省税）
        "rebalance_buy_drift_ratio": 0.08,         # 单标的低配 > -8% 相对偏离时补齐
        "cash_park_cgb_ratio": 0.85,               # 泊车资金按 10Y国债 × 0.85 估算货币/短债收益
        "cash_park_floor_annual": 0.014,
        "sharpe_rf_fallback_annual": 0.02,
        "default_slippage": 0.001,                 # 默认计入 10bp 单边滑点
    },
}

# ==============================================================================
# 专为「50% 红利防御仓」设计的三种资金分层方案（不强塞沪深300宽基，由外部 50% 弹性仓承接）
# ==============================================================================
ALLOCATION_PLANS = {
    "A_retail_core": {
        "id": "A_retail_core",
        "name": "方案 A · 中小资金极简核心（<30万推荐）",
        "description": "60% 红利ETF (510880) 作免税分散底仓 + 25% 精选 3–4 只跨大类行业核心股（确保整手可执行）+ 15% 货币/利率债泊车垫。",
        "max_stocks": 4,
        "max_bond_etfs": 2,
        "buckets": {
            "cash_bond": 0.15,
            "entry_etf": 0.60,
            "core_stock": 0.25,
        },
    },
    "B_diversified_core": {
        "id": "B_diversified_core",
        "name": "方案 B · 进阶分散核心（≥30万适用）",
        "description": "30% 红利ETF (510880) + 55% 精选 6–8 只跨大类行业核心股（单大类穿透≤35%、硬剔除待复核标的）+ 15% 货币/利率债泊车垫。",
        "max_stocks": 7,
        "max_bond_etfs": 2,
        "buckets": {
            "cash_bond": 0.15,
            "entry_etf": 0.30,
            "core_stock": 0.55,
        },
    },
    "C_pure_passive": {
        "id": "C_pure_passive",
        "name": "方案 C · 极简全被动省心（零财报精力）",
        "description": "80% 红利ETF (510880) + 20% 货币/利率债泊车垫，彻底免除个股踩雷与年报跟踪，每半年再平衡一次。",
        "max_stocks": 0,
        "max_bond_etfs": 2,
        "buckets": {
            "cash_bond": 0.20,
            "entry_etf": 0.80,
            "core_stock": 0.00,
        },
    },
}


def validate_strategy_config(cfg: Dict = STRATEGY_CONFIG) -> None:
    """关键策略参数边界与一致性校验，避免阈值倒挂静默生效。"""
    if not (0 < cfg["spread_min_pass"] < cfg["spread_good"] < cfg["spread_excellent"]):
        raise ValueError("Spread thresholds must satisfy 0 < min_pass < good < excellent")
    if not (1.0 <= cfg["special_dividend_median_mult"] <= 3.0):
        raise ValueError("special_dividend_median_mult must be in [1.0, 3.0]")
    if not (0.5 <= cfg["special_dividend_payout_cap"] <= 1.2):
        raise ValueError("special_dividend_payout_cap out of reasonable bounds")
    if not (0 < cfg["dps_cut_review_pct"] < cfg["trap_exit_dps_cut_pct"] < 100):
        raise ValueError("DPS cut thresholds must satisfy 0 < review < trap_exit < 100")
    if not (0.05 <= cfg["vol_floor_annual"] < cfg["vol_cap_annual"] <= 1.0):
        raise ValueError("Volatility bounds must satisfy 0.05 <= floor < cap <= 1.0")
    if not (0 < cfg["max_single_stock_weight"] <= cfg["max_lookthrough_sector_weight"] <= 1.0):
        raise ValueError("Weight caps invalid")
    if not (0 < cfg["dividend_tax_short_days"] < cfg["dividend_tax_mid_days"]):
        raise ValueError("FIFO tax holding day brackets must satisfy 0 < short < mid")
    for k in ("dividend_tax_lt_30d", "dividend_tax_30d_1y", "dividend_tax_gt_1y", "commission_rate", "stamp_duty_sell"):
        if not (0.0 <= cfg[k] <= 1.0):
            raise ValueError(f"Rate {k} out of bounds [0, 1]: {cfg[k]}")
    bt = cfg["backtest"]
    if not (0.2 <= bt["equity_target_ratio"] <= 1.0):
        raise ValueError("backtest.equity_target_ratio must be in [0.2, 1.0]")
    if bt["rebalance_interval_days"] < 20:
        raise ValueError("V2.0 is low-frequency; rebalance_interval_days must be >= 20")
    for pid, plan in ALLOCATION_PLANS.items():
        bsum = sum(plan["buckets"].values())
        if abs(bsum - 1.0) > 1e-6:
            raise ValueError(f"Allocation plan {pid} buckets must sum to 1.0, got {bsum:.6f}")
    for etf_code, sec_map in ETF_SECTOR_LOOKTHROUGH.items():
        if abs(sum(sec_map.values()) - 1.0) > 1e-6:
            raise ValueError(f"ETF lookthrough {etf_code} must sum to 1.0")


validate_strategy_config(STRATEGY_CONFIG)
