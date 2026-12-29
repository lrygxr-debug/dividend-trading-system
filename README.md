# 红利股量化交易系统 (High-Dividend Stock Trading System)

🌐 **在线网站**：https://lrygxr-debug.github.io/dividend-trading-system/ （GitHub Actions 计划于北京时间周一至周五 15:30 刷新，不判断交易所节假日。请核对看板数据日期。）

一套融合**高股息收租复利纪律**、**十年股债利差估值安全垫**、**银行/红利与大盘跷跷板对冲**，以及**用户自定义技术规则 + 洪灏四维非重叠共振技术框架**的 A 股红利交易系统。

[开发与测试](DEVELOPMENT.md) · [变更记录](CHANGELOG.md) · [AI 接手指南](AGENTS.md) · [仓库看板快照](docs/index.html)

**开发完成后自动上传（B 模式）** 在 main 上按文件暂存修改，运行 `git finish "中文变更说明"`。助手按 [交付约定](AGENTS.md) 自动执行。手动编辑时由你运行一次命令标记完成。新电脑需先[配置本地别名](DEVELOPMENT.md#5-git-与交付)。

## 快速开始

仅查看历史结果时，用浏览器打开本地 `docs/index.html`。运行以下命令可启动本地 API 和看板。先在仓库根目录打开 PowerShell。

```powershell
python -m venv .venv-dev
.\.venv-dev\Scripts\python.exe -m pip install -r requirements-dev.txt -c constraints-win-py315.txt
.\.venv-dev\Scripts\python.exe -m pytest -q
.\.venv-dev\Scripts\python.exe -X utf8 -m uvicorn server:app --host 127.0.0.1 --port 8000
```

打开 [服务状态](http://127.0.0.1:8000/api/health) 或 [本地首页](http://127.0.0.1:8000/)。首次运行如果没有本地看板，首页只显示 API 说明。按 Ctrl+C 停止服务。已有环境可以跳过创建步骤。

**刷新会改写 Git 跟踪的文件。** 需要新行情时再执行以下命令，然后重新打开本地首页。只想验证全流程时，运行 `python -m pytest -m network`（使用虚拟环境解释器），测试结果写入临时目录。

```powershell
.\.venv-dev\Scripts\python.exe -X utf8 cli.py --refresh
.\.venv-dev\Scripts\python.exe -X utf8 build_dashboard.py
git status --short
```

更多命令、macOS/Linux 安装、定时更新与发布请看 [DEVELOPMENT.md](DEVELOPMENT.md)。本项目用于研究和模拟，历史回测无法保证未来收益。

## 系统核心逻辑

1. **化繁为简精选池（23 只标的）**：**18 只股票、1 只红利 ETF 和 4 只现金或债券 ETF**，以 [股票池配置](config/stock_pool.py) 为准。
2. **股债利差主导权重（股息率 − 十年国债收益率 > 技术面）**：
   - 综合评分显式权重：**股债利差核心分 `45%`** + **央国企大企业质量 `22%`**（红利价值合计 **67%**） > **技术择时共振 `23%`** + **大盘/银行跷跷板 `10%`**。
   - 实时拉取中国 10 年期国债收益率曲线及过去 10 年历史分红/送转股明细，自动对一次性高额特别分红做 1.5 倍 10 年均息封顶保护。
3. **大盘宏观与银行跷跷板引擎**：
   - 实时监测上证指数、沪深300、创业板指风格（Risk-On / Risk-Off / 震荡）。
   - 量化每只标的（重点监测工商银行、招商银行）与大盘/创业板的 60 日/120 日滚动相关性、逆向走势天数占比与大盘下跌日跑赢率。
4. **融合技术分析引擎（日K + 周K 双时间框架）**：
   - **用户核心规则**：120 日半年线以下 & 60 周线（Weekly SMA60）以下寻找优质买点；RSI(6) 极值分区（`<10` 严重超卖 / `<20` 超卖 / `>80` 超买 / `>90` 严重超买，同步提供洪灏标准 RSI(14)）；MACD 金叉买入、死叉卖出 + 柱体斜率前瞻。
   - **洪灏技术分析框架**：7 级均线阶梯（`5EMA/10EMA/20EMA/50SMA/100SMA/200SMA/250SMA真实价值区`）+ 三大干净交叉（`5/20`, `10/50`, `50/200`）+ 四类非重叠独立维度共振（趋势 ADX / 动量 RSI+MACD / 波幅 ATR+布林带+肯特纳 / 价格行为 VWAP+高低点结构），严守“超卖≠盲目买进、防强下跌趋势接飞刀”。
5. **高股息交易纪律与 FIFO 红利税保护**：
   - 双轨仓位管理（核心底仓 60–75% 长期吃免税股息 + 机动波段仓 25–40% 按周 K 级别做差价）。
   - 严格落实实操波段空间门槛（红利 ETF `<10%`、个股 `<20%` 不折腾）与 模型中的个股 FIFO 红利税假设（`≤30天 20%` / `31–365天 10%` / `>365天 0%`）。
6. **真实历史回测（2018–2026）**：基于真实不复权价、真实历次除息日现金分红、FIFO 税率、交易佣金印花税与闲置资金国债泊车。
