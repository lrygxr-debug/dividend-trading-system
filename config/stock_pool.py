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
# 数据拉取与接口工程参数（集中管理，避免散落硬编码）
# ==============================================================================
DATA_FETCH_CONFIG = {
    "http_timeout_sec": 15,                 # [工程经验值] 单次 HTTP 请求超时秒数
    "http_max_retries": 3,                  # [工程经验值] 瞬时网络波动最大重试次数
    "http_retry_backoff_sec": 0.4,          # [工程经验值] 线性退避基准间隔（秒）
    "default_max_workers": 8,               # [工程经验值] 并发抓取线程数（兼顾耗时与源站限流）
    "tencent_max_bars_per_request": 640,    # [数据源硬限制] 腾讯财经 fqkline 单次接口上限 640 根
    "treasury_start_date": "2015-01-01",    # [业务窗口] 覆盖完整 10 年+ 国债收益历史
    "dividend_start_date": "2014-01-01",    # [业务窗口] 早于行情 1 年，确保 2015 年起 TTM 股息无断档
    "eastmoney_treasury_page_size": 500,    # [数据源分页] 东财单页最大条数
    "eastmoney_treasury_max_pages": 8,      # [数据源分页] 最多翻页数（实际在 < start_date 时提前停止）
    "eastmoney_dividend_page_size": 60,     # [数据源分页] 足以覆盖单股 15 年+ 分红记录
    "eastmoney_financial_page_size": 28,    # [数据源分页] 7 年 × 4 季报 = 28 期
    "annual_financial_years": 7,            # [业务窗口] 缓存近 7 年年报（供 5 年均值与容错）
    "dividend_per_10_shares_unit": 10.0,    # [A股市场口径] 东财分红按「每10股派X元」披露，折算每股需 /10
    "rmb_per_yi": 1e8,                      # [单位换算] 1 亿元 = 10^8 元
    "kline_export_daily_bars": 180,         # [输出控制] JSON 导出最近日K根数
    "kline_export_weekly_bars": 120,        # [输出控制] JSON 导出最近周K根数
    "ui_pack_daily_bars": 120,              # [UI控制] 前端嵌入最近日K根数（覆盖半年线视角）
    "ui_pack_weekly_bars": 80,              # [UI控制] 前端嵌入最近周K根数（覆盖60周线视角）
}

# ==============================================================================
# 核心策略参数与权重配置（统一单一事实来源 + 显式标注参数来源与依据）
# 来源分类说明：
#   [法定/市场规则] — 国家税法/交易所规则/金融数学通用口径
#   [用户明确指定]  — 用户对话要求或图片2/3/4明确给出的规则与指标参数
#   [经验值·待验证] — 缺乏严格理论唯一解，由实现阶段结合经验设定，建议后续结合历史敏感性持续复核
# ==============================================================================
STRATEGY_CONFIG = {
    # --- A. 综合评分显式权重（总计 100%） ---
    # 方向依据：[用户明确指定] 股债利差重要性 > 技术面、优先央国企大企业
    # 具体切分：[经验值·用户确认保留 2026-12-29] 敏感性实测：改为 55/20/18/7 时买点信号不变，仅 Top5 排序微调
    "weights": {
        "dividend_bond_spread": 0.45,   # [经验值·用户确认保留] 45% 股息率 − 十年国债收益率差值
        "enterprise_quality": 0.22,     # [经验值·用户确认保留] 22% 央国企大企业护城河 + ROE/FCF + 分红承诺
        "technical_resonance": 0.23,    # [经验值·用户确认保留] 23% 技术择时共振
        "market_seesaw": 0.10,          # [经验值·用户确认保留] 10% 大盘环境与银行跷跷板修正
    },

    # --- B. 用户技术规则与洪灏技术分析参数（[用户明确指定] + 图3/图4标准） ---
    "ma_buy_anchor": 120,               # [用户明确指定] 日K好买点：120日均线（半年线）以下
    "weekly_ma_buy_anchor": 60,         # [用户明确指定] 周K好买点：60周均线（Weekly SMA60）以下
    "rsi_fast_period": 6,               # [市场软件标准] 同花顺默认 RSI(6)，匹配 <10/<20/>80/>90 极值区
    "rsi_std_period": 14,               # [理论/图3标准] Wilder / 洪灏标准 RSI(14)
    "rsi_severe_oversold": 10.0,        # [用户明确指定] 严重超卖
    "rsi_oversold": 20.0,               # [用户明确指定] 超卖
    "rsi_neutral": 50.0,                # [理论/图3标准] RSI 多空分水岭
    "rsi_overbought": 80.0,             # [用户明确指定] 超买
    "rsi_severe_overbought": 90.0,      # [用户明确指定] 严重超买
    "macd_fast": 12,                    # [经典标准] MACD(12, 26, 9)
    "macd_slow": 26,
    "macd_signal": 9,

    # 洪灏 7 级均线阶梯 + 通道/波幅/趋势强度参数（图3 & 图4）
    "ema_periods": [5, 10, 20],
    "sma_periods": [50, 60, 100, 120, 200, 250],
    "adx_period": 14,                   # [图3标准] Wilder ADX(14)
    "adx_weak_max": 20.0,               # [图3标准] ADX < 20：无/弱趋势，适合震荡高抛低吸
    "adx_strong_min": 25.0,             # [图3标准] ADX > 25：强趋势（下跌时严防接飞刀）
    "atr_period": 14,                   # [图3标准] Wilder ATR(14)
    "bb_period": 20,                    # [图3标准] 布林带 (20, 2σ)
    "bb_std": 2.0,
    "kc_period": 20,                    # [图3标准] 肯特纳通道 (20 EMA, 2×ATR)
    "kc_atr_mult": 2.0,
    "vwap_window": 20,                  # [图3标准] 20日滚动 VWAP

    # --- C. 十年股债利差安全垫阈值与特别分红保护（单位：百分点 %） ---
    "spread_excellent": 3.0,            # [经验值·待验证] 利差 >= 3.0%：极厚安全垫 / 默认目标买价利差
    "spread_target_deep": 3.5,          # [经验值·待验证] 利差 >= 3.5%：深度安全垫参考档
    "spread_good": 2.0,                 # [经验值·待验证] 利差 >= 2.0%：较厚安全垫
    "spread_min_pass": 1.5,             # [经验值·待验证] 利差 < 1.5%：安全垫偏薄
    "ttm_dividend_lookback_days": 540,  # [A股实务经验] 兼容中报预披露跨期，严格按报告期槽位去重防双算
    "special_dividend_spike_mult": 1.75,# [经验值·用户确认保留 2026-12-29] 当前股息率 > 1.75×10年均息 判定含特别分红异动
    "special_dividend_cap_mult": 1.50,  # [经验值·用户确认保留 2026-12-29] 含特别分红时有效股息率封顶倍数（保守防单年高息陷阱）
    "min_valid_div_yield_pct": 0.05,    # [数据清洗阈值] 剔除上市首年未除息的近零股息噪音

    # --- D. 法定税费、交易摩擦与图2波段纪律 ---
    "trading_days_per_year": 252,       # [金融通用口径] 年化交易日数
    "calendar_days_per_year": 365.25,   # [历法常数] 含闰年平均年天数
    "etf_swing_min_pct": 10.0,          # [图2第4节指定] 红利ETF波段空间阈值 10%
    "stock_swing_min_pct": 20.0,        # [图2第4节指定] 高股息个股波段空间阈值 20%
    "dividend_tax_short_days": 30,      # [法定规则] 财税[2015]101号：持股 ≤ 1个月（30天）
    "dividend_tax_mid_days": 365,       # [法定规则] 财税[2015]101号：持股 1个月以上至1年（365天）
    "dividend_tax_lt_30d": 0.20,        # [法定规则] 20% 股息红利个人所得税
    "dividend_tax_30d_1y": 0.10,        # [法定规则] 10% 股息红利个人所得税
    "dividend_tax_gt_1y": 0.00,         # [法定规则] 0% 免征个人所得税
    "commission_rate": 0.00025,         # [市场常见费率] 券商单边佣金 万2.5（可按实际账户调整）
    "stamp_duty_sell": 0.0005,          # [法定规则] 财政部税务总局2023年第39号：A股卖出印花税 万5（ETF免征）

    # --- E. 决策树、共振判定与 ATR 执行网格参数（[经验值·待验证]） ---
    "action_fund_score_min": 62.0,      # [经验值·用户确认保留 2026-12-29] 触发买点/潜伏信号的最低基本面总分门槛
    "near_ma_tolerance_pct": 3.0,       # [经验值·待验证] 距 MA120/60周线 <= 3% 视为临近买点锚
    "watch_near_ma120_pct": 5.0,        # [经验值·待验证] 每日观点「临界潜伏盯盘」距 MA120 上限
    "watch_near_wma60_pct": 6.0,        # [经验值·待验证] 每日观点「临界潜伏盯盘」距 60周线 上限
    "overbought_ma120_dist_pct": 8.0,   # [经验值·待验证] 偏离 MA120 > 8% 且超买时触发禁追/转弱
    "bb_buy_pct_b": 0.30,               # [经验值·待验证] 布林带 %B <= 0.30 视为波幅下沿买点
    "bb_sell_pct_b": 0.85,              # [经验值·待验证] 布林带 %B >= 0.85 视为波幅上沿过热
    "vwap_buy_dist_pct": 1.5,           # [经验值·待验证] 距 20日 VWAP <= 1.5% 视为贴近机构成本区
    "vwap_sell_dist_pct": 3.0,          # [经验值·待验证] 高于 20日 VWAP >= 3.0% 视为短线正偏离
    "atr_stagger_step2_mult": 1.5,      # [经验值·待验证] 第2批低吸步长 = 1.5×ATR
    "atr_stagger_step3_mult": 3.0,      # [经验值·待验证] 第3批极端低吸步长 = 3.0×ATR
    "atr_stop_mult": 2.0,               # [经验值·待验证] 风控参考止损距 = 2.0×ATR
    "atr_target_mult": 4.0,             # [经验值·待验证] ATR 最小波段目标 = 4.0×ATR
    "atr_fallback_pct": 0.02,           # [工程兜底] ATR 缺失时按 2% 日波幅兜底

    # --- F. 银行/红利与大盘跷跷板参数 ---
    "seesaw_corr_window": 60,           # [经验值·待验证] 60日（约一季度）滚动相关系数主窗口
    "seesaw_corr_mid_window": 120,      # [经验值·待验证] 120日（半年）滚动相关系数
    "seesaw_corr_long_window": 250,     # [经验值·待验证] 250日（一年）滚动相关系数
    "seesaw_neg_threshold": -0.15,      # [经验值·待验证] 负相关显著阈值
    "seesaw_sig_move_pct": 0.006,       # [经验值·待验证] 大盘显著波动日门槛 |涨跌| >= 0.6%
    "seesaw_down_day_pct": -0.005,      # [经验值·待验证] 大盘显著下跌日门槛 <= -0.5%

    # --- G. 组合定权与默认演示本金参数 ---
    "default_portfolio_capital_rmb": 500_000.0,  # [默认演示值] 默认组合总本金 50 万元
    "default_annual_contribution_rmb": 100_000.0,# [默认演示值] 复利推演默认年新增投入 10 万元
    "default_annual_expense_rmb": 120_000.0,     # [默认演示值] 复利推演默认年生活支出 12 万元
    "broad_index_est_div_yield_pct": 2.4,        # [经验值·待验证] 方案B/C 沪深300ETF 估算股息率 (%)
    "portfolio_max_per_sector": 2,               # [经验值·待验证] 单行业最多入选标的数量（分散风险）
    "portfolio_top_soe_count": 7,                # [经验值·待验证] 核心央国企桶最多入选只数
    "portfolio_top_bond_count": 2,               # [经验值·待验证] 防御债基桶最多入选只数
    "portfolio_atr_min_pct": 0.8,                # [经验值·待验证] ATR 倒数定权下限夹紧，防低波单一标的过度集中
    "portfolio_atr_max_pct": 4.5,                # [经验值·待验证] ATR 倒数定权上限夹紧
    "portfolio_atr_fallback_pct": 1.8,           # [工程兜底] 标的 ATR 缺失时默认值 (%)

    # --- H. 2018–2026 历史回测参数（集中暴露，不隐匿经验假设！） ---
    "backtest": {
        "default_start_date": "2018-01-02",       # [业务窗口] 完整覆盖 2018 熊市至 2026 的多轮周期
        "initial_capital_rmb": 1_000_000.0,       # [回测基准] 初始本金 100 万元
        "initial_core_ratio": 0.75,               # [经验值·保持现值 2026-12-29] 初始底仓 75%（预留 25% 现金泊入国债等低吸）；实测 0.65 时 CAGR/夏普略高，按需切换
        "max_swing_slot_ratio": 0.40,             # [经验值·待验证] 单只标的机动波段仓上限（占单槽位目标值）
        "cash_park_cgb_ratio": 0.85,              # [经验值·待验证] 闲置现金泊入货基/短债近似为 10Y国债 × 0.85
        "cash_park_floor_annual": 0.014,          # [经验值·待验证] 现金泊车年化收益下限 1.4%
        "sharpe_rf_fallback_annual": 0.02,        # [工程兜底] 夏普 rf 已改用回测区间真实10Y国债均值（用户确认 2026-12-29），仅国债数据缺失时回退 2.0%
        "rebalance_interval_days": 5,             # [图2周K纪律] 每 5 个交易日（每周一次）评估波段与再平衡
        "rsi_lookback_days": 12,                  # [经验值·待验证] 近期 RSI 极值记忆窗口（12交易日）
        "rsi_hot_max12": 82.0,                    # [经验值·待验证] 回测波段止盈近期 RSI 过热确认线
        "entry_spread_min": 2.2,                  # [经验值·待验证] 非超卖但 MACD 共振时回测入场最低利差 (%)
        # 防接飞刀 ADX 线：[用户确认 2026-12-29] 直接复用实盘 adx_strong_min (25.0)，不再单独维护回测专用 30.0
        "min_cash_reserve_ratio": 0.05,           # [经验值·待验证] 低于 5% 现金停止新增波段建仓
        "min_cash_after_buy_ratio": 0.04,         # [经验值·待验证] 买入后至少留 4% 流动性垫底
        "min_order_equity_ratio": 0.015,          # [经验值·待验证] 单笔波段最小下单额（总净值 1.5%）
        "reinvest_cash_trigger_ratio": 0.16,      # [经验值·待验证] 现金超过 16% 时触发股息/差价自动复投
        "reinvest_keep_cash_ratio": 0.10,         # [经验值·待验证] 复投后保留 10% 国债/货基安全垫
        "reinvest_top_n": 2,                      # [经验值·待验证] 每次复投平均分配给最便宜高利差前 2 只
        "hit_rate_dedup_days": 20,                # [经验值·待验证] 历史买点胜率统计去重冷却期（20交易日）
    },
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


def validate_strategy_config(cfg: Dict = STRATEGY_CONFIG) -> None:
    """关键策略参数边界与一致性校验，避免权重失衡或阈值倒挂静默生效。"""
    w_sum = sum(cfg["weights"].values())
    if abs(w_sum - 1.0) > 1e-6:
        raise ValueError(f"STRATEGY_CONFIG['weights'] must sum to 1.0, got {w_sum:.6f}")
    if not (0 < cfg["rsi_severe_oversold"] < cfg["rsi_oversold"] < cfg["rsi_neutral"] < cfg["rsi_overbought"] < cfg["rsi_severe_overbought"] < 100):
        raise ValueError("RSI thresholds must be strictly ordered inside (0, 100)")
    if not (0 < cfg["spread_min_pass"] < cfg["spread_good"] < cfg["spread_excellent"] < cfg["spread_target_deep"]):
        raise ValueError("Dividend-bond spread thresholds must be strictly ordered")
    if not (0 < cfg["dividend_tax_short_days"] < cfg["dividend_tax_mid_days"]):
        raise ValueError("FIFO tax holding day brackets must satisfy 0 < short < mid")
    for k in ("dividend_tax_lt_30d", "dividend_tax_30d_1y", "dividend_tax_gt_1y", "commission_rate", "stamp_duty_sell"):
        if not (0.0 <= cfg[k] <= 1.0):
            raise ValueError(f"Rate {k} out of bounds [0, 1]: {cfg[k]}")
    if not (1.0 <= cfg["special_dividend_cap_mult"] <= cfg["special_dividend_spike_mult"]):
        raise ValueError("special_dividend_cap_mult must be in [1.0, special_dividend_spike_mult]")
    for pid, plan in ALLOCATION_PLANS.items():
        bsum = sum(plan["buckets"].values())
        if abs(bsum - 1.0) > 1e-6:
            raise ValueError(f"Allocation plan {pid} buckets must sum to 1.0, got {bsum:.6f}")


validate_strategy_config(STRATEGY_CONFIG)

