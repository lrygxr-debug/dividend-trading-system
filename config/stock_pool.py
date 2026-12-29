"""
红利股交易系统 — 精选大企业央国企选股池与策略规则配置（化繁为简版）
严格遵循用户要求：
  - 选股池源自第一张图自选股，化繁为简：优先选择大企业、央国企，剔除其他民企，仅特例保留特别优秀的「美的集团」
  - 共 23 只精选标的：4只防御债/货基ETF + 1只红利ETF (510880) + 17只央国企/大金融蓝筹 + 1只特例民企龙头（美的集团）
  - 权重原则：股息率 − 十年国债收益率差值（45%）> 企业质量与大企央国企护城河（22%）≈ 技术择时共振（23%）> 大盘跷跷板（10%）
"""

from dataclasses import dataclass, asdict
from typing import Dict, List


@dataclass(frozen=True)
class AssetSpec:
    rank: int
    code: str                   # 6位代码，如 601398
    market: str                 # sh / sz
    name: str                   # 中文名称
    asset_type: str             # cash_bond_etf / dividend_etf / stock
    tier: str                   # cash_bond / entry_etf / advanced_soe / expert_private
    tier_label: str             # 中文分层标签
    sector: str                 # 行业方向（映射图片2常见关注方向）
    ownership: str              # 央企 / 国企 / 国资大金融 / 优质民企特例 / ETF
    is_bank: bool               # 是否银行板块（重点追踪与大盘负相关跷跷板效应）
    is_financial: bool          # 是否金融行业（银行/保险，现金流评估口径特殊）
    swing_threshold_pct: float  # 图2实操波段阈值：红利ETF 10%，个股 20%，债基 3%
    policy_grade: str           # A(强承诺/章程底线/刚性规划) / B(明确规划/持续高派息) / C(无硬性书面比例承诺) / N/A
    policy_note: str            # 提取自图片1“备注”列的分红政策要点
    core_ratio: float           # 建议核心底仓比例（保留吃息、享>12月免税）

    @property
    def tencent_symbol(self) -> str:
        return f"{self.market}{self.code}"

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["tencent_symbol"] = self.tencent_symbol
        return d


# ==============================================================================
# 化繁为简精选 23 只核心池（央国企大企业为主 + 唯一保留民企标杆「美的集团」）
# 已剔除民企/非央国企（8只）：济川药业、格力电器、双汇发展、新奥股份、海澜之家、雅戈尔、罗莱生活、有友食品
# ==============================================================================
STOCK_POOL: List[AssetSpec] = [
    # --- 1~4: 防御底仓 · 现金管理与低风险债券ETF ---
    AssetSpec(1, "511880", "sh", "银华日利ETF", "cash_bond_etf", "cash_bond", "防御底仓·现金管理",
              "货币基金", "ETF", False, True, 0.5, "N/A", "场内货币ETF，波段减仓资金泊车池", 1.0),
    AssetSpec(2, "511580", "sh", "国债政金债ETF", "cash_bond_etf", "cash_bond", "防御底仓·低风险债",
              "利率债", "ETF", False, True, 3.0, "N/A", "国债与政策性金融债ETF，股债再平衡压舱石", 1.0),
    AssetSpec(3, "551510", "sh", "科创债ETF华泰柏瑞", "cash_bond_etf", "cash_bond", "防御底仓·低风险债",
              "信用债", "ETF", False, True, 3.0, "N/A", "高等级科创债ETF，稳健票息增强", 1.0),
    AssetSpec(4, "511070", "sh", "公司债ETF南方", "cash_bond_etf", "cash_bond", "防御底仓·低风险债",
              "信用债", "ETF", False, True, 3.0, "N/A", "高等级公司债ETF，低波动现金流搭配", 1.0),

    # --- 5: ① 入门级 · 红利ETF ---
    AssetSpec(5, "510880", "sh", "红利ETF华泰柏瑞", "dividend_etf", "entry_etf", "① 入门·红利ETF",
              "红利指数", "ETF", False, False, 10.0, "A", "上证红利指数ETF，央国企高股息核心篮子，免个人红利税期限差异", 0.65),

    # --- 6~22: ② 核心主力 · 央国企与大金融红利龙头（17只） ---
    AssetSpec(6, "600900", "sh", "长江电力", "stock", "advanced_soe", "② 核心·央国企大企业",
              "电力公用事业", "央企", False, False, 20.0, "A", "2026-2030年分红规划明确，水电类永续稳定现金流", 0.75),
    AssetSpec(7, "601318", "sh", "中国平安", "stock", "advanced_soe", "② 核心·大金融蓝筹",
              "保险", "国资大金融", False, True, 20.0, "A", "章程底线明确；连续多年稳健现金分红，万亿级综合金融龙头", 0.65),
    AssetSpec(8, "600941", "sh", "中国移动", "stock", "advanced_soe", "② 核心·央国企大企业",
              "通信运营商", "央企", False, False, 20.0, "A", "公开承诺高派息比例（三年派息率提升至75%以上），两万亿央企现金牛", 0.70),
    AssetSpec(9, "601728", "sh", "中国电信", "stock", "advanced_soe", "② 核心·央国企大企业",
              "通信运营商", "央企", False, False, 20.0, "A", "承诺：自2024年起三年内现金分红比例逐步提升至75%以上", 0.70),
    AssetSpec(10, "601857", "sh", "中国石油", "stock", "advanced_soe", "② 核心·央国企大企业",
              "能源石油", "央企", False, False, 20.0, "A", "章程底线：现金分红比例≥30%（近年实际分红率约45%-50%）", 0.65),
    AssetSpec(11, "600028", "sh", "中国石化", "stock", "advanced_soe", "② 核心·央国企大企业",
              "能源石油", "央企", False, False, 20.0, "A", "刚性三年股东回报规划（明确现金分红底线与回购），十年高均息央企", 0.65),
    AssetSpec(12, "600938", "sh", "中国海油", "stock", "advanced_soe", "② 核心·央国企大企业",
              "能源石油", "央企", False, False, 20.0, "A", "2025-2027明确分红政策（派息率不低于45%），高ROE海上油气龙头", 0.65),
    AssetSpec(13, "601088", "sh", "中国神华", "stock", "advanced_soe", "② 核心·央国企大企业",
              "能源煤炭", "央企", False, False, 20.0, "A", "2025-2027年承诺现金分红比例≥65%，煤电一体化高现金流万亿央企", 0.70),
    AssetSpec(14, "601398", "sh", "工商银行", "stock", "advanced_soe", "② 核心·央国企大企业",
              "银行", "央企", True, True, 20.0, "A", "规划周期2026-2028，稳定约30%分红率+中期分红，典型大盘跷跷板标的", 0.75),
    AssetSpec(15, "600036", "sh", "招商银行", "stock", "advanced_soe", "② 核心·央国企大企业",
              "银行", "央企", True, True, 20.0, "A", "章程锁定每年现金分红不低于净利润30%，万亿级优质零售银行", 0.70),
    AssetSpec(16, "601006", "sh", "大秦铁路", "stock", "advanced_soe", "② 核心·央国企大企业",
              "交运铁路", "央企", False, False, 20.0, "A", "现行三年规划每年现金分红底线明确，高股息煤炭货运干线央企", 0.70),
    AssetSpec(17, "600795", "sh", "国电电力", "stock", "advanced_soe", "② 核心·央国企大企业",
              "电力公用事业", "央企", False, False, 20.0, "A", "2025-2027全年现金分红规划明确（国家能源集团旗下综合电力）", 0.65),
    AssetSpec(18, "600887", "sh", "伊利股份", "stock", "advanced_soe", "② 核心·国资蓝筹消费",
              "消费乳品", "国资蓝筹", False, False, 20.0, "A", "2025-2027每年现金分红率不低于70%，国资第一大股东消费龙头", 0.65),
    AssetSpec(19, "000538", "sz", "云南白药", "stock", "advanced_soe", "② 核心·国资医药红利",
              "医药消费", "国企", False, False, 20.0, "B", "公司近年主动大比例现金分红，千亿国资医药现金牛", 0.65),
    AssetSpec(20, "600329", "sh", "达仁堂", "stock", "advanced_soe", "② 核心·国资医药红利",
              "医药消费", "国企", False, False, 20.0, "A", "2026-2028现金分红规划明确（注意剔除一次性特别分红波动）", 0.60),
    AssetSpec(21, "600750", "sh", "华润江中", "stock", "advanced_soe", "② 核心·央国企红利",
              "医药消费", "央企", False, False, 20.0, "C", "无硬性比例承诺但历史高派息，央企华润系OTC现金牛", 0.65),
    AssetSpec(22, "601107", "sh", "四川成渝", "stock", "advanced_soe", "② 核心·国资高速红利",
              "高速公路", "国企", False, False, 20.0, "A", "2026-2028每年现金分红比例规划明确，蜀道集团类债高速资产", 0.70),

    # --- 23: ③ 唯一特例保留 · 超大型优质民企标杆 ---
    AssetSpec(23, "000333", "sz", "美的集团", "stock", "expert_private", "③ 特例保留·民企龙头",
              "家电消费", "优质民企特例", False, False, 20.0, "A", "2025-2027每年两次分红规划明确，7000亿级高ROE全球化白电巨头", 0.65),
]

REMOVED_PRIVATE_STOCKS = [
    {"code": "600566", "name": "济川药业", "reason": "民企·中小市值，化繁为简剔除"},
    {"code": "000651", "name": "格力电器", "reason": "非央国企·白电板块仅保留特例龙头美的集团"},
    {"code": "000895", "name": "双汇发展", "reason": "外资/民企控股，化繁为简剔除"},
    {"code": "600803", "name": "新奥股份", "reason": "民企，化繁为简剔除"},
    {"code": "600398", "name": "海澜之家", "reason": "民企·无三年书面分红承诺，剔除"},
    {"code": "600177", "name": "雅戈尔", "reason": "民企·含投资业务波动且无固定规划，剔除"},
    {"code": "002293", "name": "罗莱生活", "reason": "民企·小市值地产链周期，剔除"},
    {"code": "603697", "name": "有友食品", "reason": "家族民企·小市值单品依赖，剔除"},
]

STOCK_POOL_MAP: Dict[str, AssetSpec] = {a.code: a for a in STOCK_POOL}

# 大盘基准指数（用于大盘环境判断 & 银行/红利跷跷板负相关分析）
BENCHMARKS = {
    "000001": {"code": "000001", "market": "sh", "tencent_symbol": "sh000001", "name": "上证指数"},
    "000300": {"code": "000300", "market": "sh", "tencent_symbol": "sh000300", "name": "沪深300"},
    "399006": {"code": "399006", "market": "sz", "tencent_symbol": "sz399006", "name": "创业板指"},
}

# ==============================================================================
# 核心策略参数与权重配置（股债利差为核心主权重 > 技术面辅助择时）
# ==============================================================================
STRATEGY_CONFIG = {
    # 综合评分显式权重（总计 100%，股债利差权重显著高于技术面！）
    "weights": {
        "dividend_bond_spread": 0.45,   # 45% 股息率 − 十年国债收益率差值（当前利差 + 10年均息利差 + 10年分位）
        "enterprise_quality": 0.22,     # 22% 央国企大企业护城河 + ROE/FCF + 分红政策承诺（红利基本面合计 67%）
        "technical_resonance": 0.23,    # 23% 技术择时共振（120日线 / 60周线 / RSI / MACD / 洪灏四维）
        "market_seesaw": 0.10,          # 10% 大盘环境与银行/红利跷跷板择时修正
    },

    # 用户技术规则
    "ma_buy_anchor": 120,               # 日K好买点：120日均线（半年线）以下
    "weekly_ma_buy_anchor": 60,         # 周K好买点：60周均线（Weekly SMA60）以下
    "rsi_fast_period": 6,               # 同花顺默认RSI(6)，用于精确捕捉 <10/<20/>80/>90 极值区
    "rsi_std_period": 14,               # 洪灏标准RSI(14)，用于 >50/>70/<30 动量偏向验证
    "rsi_oversold": 20.0,               # 超卖
    "rsi_severe_oversold": 10.0,        # 严重超卖
    "rsi_overbought": 80.0,             # 超买
    "rsi_severe_overbought": 90.0,      # 严重超买
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,

    # 洪灏 7 级均线阶梯 + 通道/波幅/趋势强度参数（图3 & 图4）
    "ema_periods": [5, 10, 20],
    "sma_periods": [50, 100, 120, 200, 250],
    "adx_period": 14,
    "atr_period": 14,
    "bb_period": 20,
    "bb_std": 2.0,
    "kc_period": 20,
    "kc_atr_mult": 2.0,
    "vwap_window": 20,

    # 十年股息率 - 十年国债收益率（股债利差安全垫阈值，单位：百分点 %）
    "spread_excellent": 3.0,            # 利差 >= 3.0%：极厚安全垫
    "spread_good": 2.0,                 # 利差 >= 2.0%：较厚安全垫
    "spread_min_pass": 1.5,             # 利差 < 1.5%：安全垫偏薄

    # 图2 实操差价与税负参数
    "etf_swing_min_pct": 10.0,          # 红利ETF波段空间阈值 10%
    "stock_swing_min_pct": 20.0,        # 高股息个股波段空间阈值 20%
    "dividend_tax_lt_30d": 0.20,        # 持股 < 30天：20%
    "dividend_tax_30d_1y": 0.10,        # 持股 1–12个月：10%
    "dividend_tax_gt_1y": 0.00,         # 持股 > 12个月：0%（免税）
    "commission_rate": 0.00025,         # 交易佣金 万2.5
    "stamp_duty_sell": 0.0005,          # A股卖出印花税 万5（ETF免印花税）

    # 银行/红利与大盘跷跷板参数
    "seesaw_corr_window": 60,           # 60日滚动相关系数
    "seesaw_neg_threshold": -0.15,      # 负相关显著阈值
}

# 图2 第6节：三种经典资金分配思路模板（聚焦央国企大企业 + 红利ETF + 唯一民企龙头美的）
ALLOCATION_PLANS = {
    "A_pure_dividend": {
        "id": "A_pure_dividend",
        "name": "方案 A · 专注央国企高股息（稳健收租型）",
        "description": "90% 央国企核心红利（红利ETF 25% + 千亿央国企主力 57% + 美的集团特例 8%）+ 10% 低风险国债/货基ETF作安全垫与抄底弹药。",
        "buckets": {
            "cash_bond": 0.10,
            "entry_etf": 0.25,
            "advanced_soe": 0.57,
            "expert_private": 0.08,
            "broad_index": 0.00,
        },
    },
    "B_dividend_plus_index": {
        "id": "B_dividend_plus_index",
        "name": "方案 B · 央国企红利为主 + 宽基增强（75/25 进取型）",
        "description": "75% 央国企核心红利 + 25% 宽基指数（沪深300对冲），与银行及公用事业形成天然跷跷板平衡。",
        "buckets": {
            "cash_bond": 0.05,
            "entry_etf": 0.20,
            "advanced_soe": 0.44,
            "expert_private": 0.06,
            "broad_index": 0.25,
        },
    },
    "C_balanced_dynamic": {
        "id": "C_balanced_dynamic",
        "name": "方案 C · 股债均衡动态再平衡（防御对冲型）",
        "description": "50% 央国企高股息组合 + 30% 低风险国债/公司债/货基ETF + 20% 宽基指数，随股债利差分位动态调仓。",
        "buckets": {
            "cash_bond": 0.30,
            "entry_etf": 0.15,
            "advanced_soe": 0.30,
            "expert_private": 0.05,
            "broad_index": 0.20,
        },
    },
}
