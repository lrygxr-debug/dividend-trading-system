"""
红利股交易系统 V2.0.2 — 50% 红利防御仓精选池与极简策略配置（单一事实来源）

V2.0.2 核心升级（基于 V2.0 独立量化审查与跨池消融实证）：
  1. 双底仓红利 ETF 分散：在 510880（上证红利 50）基础上新增 515450（标普中国A股大盘红利低波50 ETF，
     有真实持续现金分红、单手仅约 ¥156、与 510880 相关性 0.838；不采用无现金分红且含折算断点的 512890）。
  2. 12 万元中小资金方案 A 升级为 50% 双红利 ETF + 35% 精选 3 只跨行业核心股 + 15% 现金债基，
     确保单股预算约 1.4 万元可稳买 1 手高价核心股，并将残余零头自动归集至低单价红利 ETF 整手。
  3. TrapGuard 硬退出阀升级为「完整财年常规 DPS 同比下降 >25%（或利润连降深跌/亏损/540天停派）
     且连续 5 个交易日收盘低于 SMA250 × 0.97」滞后确认带，日频监控+停牌跌停重试队列，消除 380 日日历误杀与临界抖动。
  4. 严守真现金安全垫与免税纪律：非陷阱落选股与超配宽带减仓均优先仅卖满 1 年免税批次，
     未满 1 年保留批严格计入总权益与行业占用额度；单股 ≤15% 与穿透大类行业 ≤35% 采用同步水填充数学封顶。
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
# 精选 24 只红利防御池（4只现金/利率债ETF + 2只双底仓红利ETF + 18只高股息蓝筹）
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

    # --- 5~6: 双核心红利指数底仓 ETF（上证红利 + 沪深大盘红利低波，免期限红利税与单股黑天鹅） ---
    AssetSpec(5, "510880", "sh", "红利ETF华泰柏瑞", "dividend_etf", "entry_etf", "双底仓·上证红利ETF",
              "红利指数", "红利指数", "ETF", False, False, "A", "上证红利指数50只核心篮子，每年1月现金派息，免个人红利税期限差"),
    AssetSpec(6, "515450", "sh", "红利低波50ETF南方", "dividend_etf", "entry_etf", "双底仓·红利低波ETF",
              "红利低波", "红利指数", "ETF", False, False, "A", "标普中国A股大盘红利低波50，沪深双市低波分散、持续现金派息、单手约156元"),

    # --- 7~24: 核心精选个股池（18只，覆盖公用/金融/通信/能源/交运/消费/医药） ---
    AssetSpec(7, "600900", "sh", "长江电力", "stock", "core_stock", "核心个股·公用事业",
              "电力公用事业", "公用事业", "央企", False, False, "A", "2026-2030年分红规划明确，水电类永续稳定现金流"),
    AssetSpec(8, "601318", "sh", "中国平安", "stock", "core_stock", "核心个股·大金融",
              "保险", "金融", "国资大金融", False, True, "A", "章程底线明确，长期稳健现金分红，综合金融龙头"),
    AssetSpec(9, "600941", "sh", "中国移动", "stock", "core_stock", "核心个股·通信运营",
              "通信运营商", "通信", "央企", False, False, "A", "公开承诺高派息比例（提升至75%以上），两万亿央企现金牛"),
    AssetSpec(10, "601728", "sh", "中国电信", "stock", "core_stock", "核心个股·通信运营",
              "通信运营商", "通信", "央企", False, False, "A", "承诺自2024年起三年内现金分红比例逐步提升至75%以上"),
    AssetSpec(11, "601857", "sh", "中国石油", "stock", "core_stock", "核心个股·能源石油",
              "能源石油", "能源", "央企", False, False, "A", "章程底线≥30%（近年实际分红率约45%-50%），周期型能源央企"),
    AssetSpec(12, "600028", "sh", "中国石化", "stock", "core_stock", "核心个股·能源石油",
              "能源石油", "能源", "央企", False, False, "A", "三年股东回报规划明确现金分红底线与回购，注意炼化周期"),
    AssetSpec(13, "600938", "sh", "中国海油", "stock", "core_stock", "核心个股·能源石油",
              "能源石油", "能源", "央企", False, False, "A", "2025-2027明确派息率不低于45%，低桶油成本海上油气龙头"),
    AssetSpec(14, "601088", "sh", "中国神华", "stock", "core_stock", "核心个股·能源煤炭",
              "能源煤炭", "能源", "央企", False, False, "A", "2025-2027承诺现金分红比例≥65%，煤电一体化龙头，注意煤价周期"),
    AssetSpec(15, "601398", "sh", "工商银行", "stock", "core_stock", "核心个股·国有大行",
              "银行", "金融", "央企", True, True, "A", "规划周期2026-2028，约30%稳定分红率+中期分红"),
    AssetSpec(16, "600036", "sh", "招商银行", "stock", "core_stock", "核心个股·零售银行",
              "银行", "金融", "央企", True, True, "A", "章程锁定现金分红不低于净利润30%，优质零售银行"),
    AssetSpec(17, "601006", "sh", "大秦铁路", "stock", "core_stock", "核心个股·交运铁路",
              "交运铁路", "交运", "央企", False, False, "A", "煤炭货运干线央企，需重点跟踪运量与盈利周期"),
    AssetSpec(18, "600795", "sh", "国电电力", "stock", "core_stock", "核心个股·公用事业",
              "电力公用事业", "公用事业", "央企", False, False, "A", "2025-2027全年现金分红规划明确，综合火水风光电龙头"),
    AssetSpec(19, "600887", "sh", "伊利股份", "stock", "core_stock", "核心个股·消费蓝筹",
              "消费乳品", "消费", "国资蓝筹", False, False, "A", "2025-2027每年现金分红率不低于70%，乳品龙头"),
    AssetSpec(20, "000538", "sz", "云南白药", "stock", "core_stock", "核心个股·医药消费",
              "医药消费", "医药", "国企", False, False, "B", "近年主动高比例现金分红，国资中药消费龙头"),
    AssetSpec(21, "600329", "sh", "达仁堂", "stock", "core_stock", "核心个股·医药消费",
              "医药消费", "医药", "国企", False, False, "A", "2026-2028分红规划明确，必须剔除非经常性股权转让特别分红"),
    AssetSpec(22, "600750", "sh", "华润江中", "stock", "core_stock", "核心个股·医药消费",
              "医药消费", "医药", "央企", False, False, "C", "无硬性比例承诺但历史高派息，央企华润系OTC现金牛"),
    AssetSpec(23, "601107", "sh", "四川成渝", "stock", "core_stock", "核心个股·高速公路",
              "高速公路", "交运", "国企", False, False, "A", "2026-2028每年现金分红比例规划明确，类债高速资产"),
    AssetSpec(24, "000333", "sz", "美的集团", "stock", "core_stock", "核心个股·白电龙头",
              "家电消费", "消费", "优质民企特例", False, False, "A", "2025-2027每年两次分红规划明确，高ROE全球化白电龙头"),
]

STOCK_POOL_MAP: Dict[str, AssetSpec] = {a.code: a for a in STOCK_POOL}

# 双底仓红利 ETF 大类行业穿透权重（季度核查更新，严格求和 = 1.00）
ETF_SECTOR_LOOKTHROUGH: Dict[str, Dict[str, float]] = {
    "510880": {
        "金融": 0.28,
        "能源": 0.22,
        "交运": 0.14,
        "公用事业": 0.10,
        "工业周期": 0.14,
        "消费": 0.08,
        "医药": 0.04,
    },
    "515450": {
        "金融": 0.24,
        "能源": 0.16,
        "消费": 0.16,
        "公用事业": 0.12,
        "交运": 0.12,
        "工业周期": 0.12,
        "医药": 0.08,
    },
}

# 基准指数与含息基准 ETF（510300 作为真实含息沪深300总收益基准）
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
    "new_year_empty_chunk_grace_days": 20,  # 跨年新分段起始后 20 自然日内（元旦/春节休市尚无交易日）允许尾段返回空，逾期仍严格报错
    "treasury_start_date": "2015-01-01",
    "dividend_start_date": "2014-01-01",
    "eastmoney_treasury_page_size": 500,
    "eastmoney_treasury_max_pages": 8,
    "eastmoney_dividend_page_size": 60,
    "eastmoney_financial_page_size": 28,
    "annual_financial_years": 7,
    "dividend_per_10_shares_unit": 10.0,
    "rmb_per_yi": 1e8,
    "kline_export_daily_bars": 260,
    "kline_export_weekly_bars": 120,
    "ui_pack_daily_bars": 180,
    "ui_pack_weekly_bars": 80,
}

# ==============================================================================
# V2.0.2 核心策略参数（极简、低频、因果、实盘与回测口径一致）
# ==============================================================================
STRATEGY_CONFIG = {
    "version": "2.0.2",
    "sleeve_role": "50% 红利防御仓（双红利ETF底仓 + 跨行业低波优选 + 财年因果 TrapGuard）",

    # --- A. 可持续股息率与特别分红平滑封顶 ---
    "spread_excellent": 2.5,                # 有效股债利差 >= 2.5%：高安全边际区
    "spread_good": 1.8,                     # 有效股债利差 >= 1.8%：合理收息区
    "spread_min_pass": 1.0,                 # 有效股债利差 < 1.0%：性价比偏薄
    "special_dividend_median_mult": 1.35,   # [平滑封顶] 异常跳涨/特别分红按近 3-5 年中位数 1.35 倍封顶
    "special_dividend_payout_cap": 0.90,    # 常规派息不超过同财年扣非/归母 EPS 的 90%
    "over_payout_review_pct": 100.0,        # 同财年常规派息率 >100% 视为透支派息，触发 PAUSE_REVIEW
    "dividend_stale_days": 540,             # 超过 540 天无任何新除息视为暂停分红（触发 TrapGuard 派息条件）
    "etf_dividend_window_days": 370,        # ETF 严格按近 370 天实际派息求和（兼容年派1/2/3/4次）
    "min_valid_div_yield_pct": 0.05,

    # --- B. 分红安全门禁与因果价值陷阱硬退出阀（TrapGuard） ---
    "dps_cut_review_pct": 5.0,              # 可比财年常规 DPS 同比降幅 >5% -> PAUSE_REVIEW（留 5% 汇率/尾差容忍带）
    "trap_exit_dps_cut_pct": 25.0,          # [TrapGuard] 完整财年常规 DPS 同比降幅 >25%（经消融验证误杀更少且省税 37%）
    "trap_exit_profit_drop_pct": 25.0,      # [TrapGuard] 利润连续两年下滑且累计降幅 >25%（实盘前瞻财报门禁）
    "trap_exit_ma_period": 250,             # [TrapGuard] 250日年线趋势破坏确认
    "trap_exit_ma_buffer_pct": 3.0,         # [滞后确认带] 跌破 SMA250 × (1 - 3%) 消除 1% 临界反复横跳
    "trap_exit_confirm_days": 5,            # [滞后确认带] 连续 5 个交易日确认跌破方触发 TRAP_EXIT
    "trap_recover_ma_buffer_pct": 3.0,      # [恢复冷静期] 站回 SMA250 × (1 + 3%)
    "trap_recover_confirm_days": 20,        # [恢复冷静期] 连续 20 个交易日确认站稳且财年派息企稳才解除退出状态
    "quote_max_lead_calendar_days": 12,     # 允许盘中实时报价领先上日K线（覆盖元旦/春节/国庆长假首日跨度）
    "treasury_max_lag_calendar_days": 12,   # 允许中债曲线 T-1/跨长假滞后，避免节后首日 15:30–17:30 误锁全池
    "ma_obs_daily": 120,                    # 仅作图表观察线，不参与买卖决策
    "ma_obs_weekly": 60,                    # 仅作图表观察线，不参与买卖决策

    # --- C. 定权与风险约束（实盘配置与回测完全共用 allocate_constrained_weights） ---
    "vol_window_days": 60,                  # 60日年化波动率
    "vol_floor_annual": 0.12,               # 波动率下限夹紧 12%
    "vol_cap_annual": 0.45,                 # 波动率上限夹紧 45%
    "vol_fallback_annual": 0.22,
    "quality_weight_floor": 0.50,           # 质量乘数范围 [0.50, 1.00]
    "max_single_stock_weight": 0.15,        # 单只个股占红利防御仓上限 15%
    "max_lookthrough_sector_weight": 0.35,  # 含双红利 ETF 穿透后的单一大类行业总暴露上限 35%（同步水填充硬约束）
    "max_per_broad_sector": 2,              # 同大类行业最多入选个股数

    # --- D. 交易成本、A股法定税费与整手约束 ---
    "trading_days_per_year": 252,
    "calendar_days_per_year": 365.25,
    "board_lot_shares": 100,                # A 股 1 手 = 100 股
    "min_commission_rmb": 5.0,              # 券商单笔最低佣金 5 元
    "commission_rate": 0.00025,             # 万 2.5 单边佣金
    "stamp_duty_sell": 0.0005,              # 2023-08-28 起 A 股卖出印花税万 5（ETF 免征）
    "default_slippage": 0.001,              # 默认 10bp 单边冲击与滑点
    "dividend_tax_short_days": 30,
    "dividend_tax_mid_days": 365,
    "dividend_tax_lt_30d": 0.20,
    "dividend_tax_30d_1y": 0.10,
    "dividend_tax_gt_1y": 0.00,

    # --- E. 默认资金与随机蒙特卡洛规划参数 ---
    "default_portfolio_capital_rmb": 120_000.0,    # 默认 50% 红利防御仓资金规模（对应约 24 万总资产中的 12 万）
    "default_annual_contribution_rmb": 50_000.0,   # 年新增储蓄 5 万元
    "default_annual_expense_rmb": 60_000.0,        # 家庭阶段年生活支出参考 6 万元
    "default_sim_yield_pct": 4.0,
    "default_sim_div_growth_pct": 2.0,
    "default_sim_volatility_pct": 16.0,
    "default_sim_inflation_pct": 2.0,
    "default_sim_after_tax_ratio": 0.95,

    # --- F. 同源历史回测参数（驱动 engine/policy.py 与 engine/simulation.py） ---
    "backtest": {
        "default_start_date": "2018-01-02",
        "initial_capital_rmb": 1_000_000.0,
        "retail_capital_rmb": 120_000.0,           # 12 万元中小资金方案 A 整手模拟
        "retail_etf_weight": 0.50,                 # 方案 A 升级为 50% 红利 ETF + 35% 3只核心股 + 15% 现金
        "retail_max_stocks": 3,
        "equity_target_ratio": 0.85,               # 85% 红利权益 + 15% 真实安全垫现金（严格守底，绝不掏空）
        "cash_floor_tolerance": 0.03,              # 权益超配 >+3% 时同步减仓回补 15% 现金垫
        "rebalance_interval_days": 126,            # 每半年（126交易日）检视并宽带再平衡；TrapGuard 每日监控
        "rebalance_sell_drift_ratio": 0.15,        # 超配 >+15% 仅卖满 1 年免税批次
        "rebalance_buy_drift_ratio": 0.08,         # 低配 >-8% 用超出 15% 现金底的可用现金补齐
        "cash_park_cgb_ratio": 0.85,
        "cash_park_floor_annual": 0.014,
        "sharpe_rf_fallback_annual": 0.02,
        "default_slippage": 0.001,
    },
}

# ==============================================================================
# 专为「50% 红利防御仓」设计的三种资金分层方案（双红利 ETF 底仓 + 零头整手归集）
# ==============================================================================
ALLOCATION_PLANS = {
    "A_retail_core": {
        "id": "A_retail_core",
        "name": "方案 A · 12万级双底仓核心（8–30万推荐）",
        "description": "50% 双红利ETF（510880 上证红利 + 515450 红利低波50，各25%）+ 35% 精选 3 只跨大类行业核心股（单股约1.4万，高价蓝筹稳买1手）+ 15% 现金债基；未满1手零头自动归集至低单价红利ETF。",
        "max_stocks": 3,
        "max_etfs": 2,
        "max_bond_etfs": 2,
        "buckets": {
            "cash_bond": 0.15,
            "entry_etf": 0.50,
            "core_stock": 0.35,
        },
    },
    "B_diversified_core": {
        "id": "B_diversified_core",
        "name": "方案 B · 进阶分散核心（≥30万适用）",
        "description": "30% 双红利ETF（510880 + 515450 各15%）+ 55% 精选 6–7 只跨大类行业核心股（同步水填充硬控单股≤15%、穿透行业≤35%）+ 15% 货币/利率债泊车垫。",
        "max_stocks": 7,
        "max_etfs": 2,
        "max_bond_etfs": 2,
        "buckets": {
            "cash_bond": 0.15,
            "entry_etf": 0.30,
            "core_stock": 0.55,
        },
    },
    "C_pure_passive": {
        "id": "C_pure_passive",
        "name": "方案 C · 极简纯被动双ETF（<8万或零财报精力首选）",
        "description": "85% 双红利ETF（510880 + 515450 对半分摊）+ 15% 货币/利率债泊车垫，彻底免除个股踩雷与期限红利税，单手仅约 156–354 元极易整手执行。",
        "max_stocks": 0,
        "max_etfs": 2,
        "max_bond_etfs": 2,
        "buckets": {
            "cash_bond": 0.15,
            "entry_etf": 0.85,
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
    if not (0.0 <= cfg["trap_exit_ma_buffer_pct"] <= 15.0):
        raise ValueError("trap_exit_ma_buffer_pct out of bounds [0, 15]")
    if not (1 <= cfg["trap_exit_confirm_days"] <= 30):
        raise ValueError("trap_exit_confirm_days out of bounds [1, 30]")
    if not (0.0 <= cfg["trap_recover_ma_buffer_pct"] <= 15.0):
        raise ValueError("trap_recover_ma_buffer_pct out of bounds [0, 15]")
    if not (1 <= cfg["trap_recover_confirm_days"] <= 60):
        raise ValueError("trap_recover_confirm_days out of bounds [1, 60]")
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
        raise ValueError("V2.0.2 is low-frequency; rebalance_interval_days must be >= 20")
    for pid, plan in ALLOCATION_PLANS.items():
        bsum = sum(plan["buckets"].values())
        if abs(bsum - 1.0) > 1e-6:
            raise ValueError(f"Allocation plan {pid} buckets must sum to 1.0, got {bsum:.6f}")
    for etf_code, sec_map in ETF_SECTOR_LOOKTHROUGH.items():
        if abs(sum(sec_map.values()) - 1.0) > 1e-6:
            raise ValueError(f"ETF lookthrough {etf_code} must sum to 1.0")


validate_strategy_config(STRATEGY_CONFIG)
