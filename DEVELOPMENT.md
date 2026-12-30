# 开发手册

[项目首页](README.md) · [变更记录](CHANGELOG.md) · [AI 协作约定](AGENTS.md)

## 1. 从干净副本开始

```sh
git clone https://github.com/lrygxr-debug/dividend-trading-system.git
cd dividend-trading-system
git status -sb
git remote -v
git log -5 --oneline
```

已有仓库直接检查状态即可。若有未提交修改，先确认归属并保留。不要用 reset、clean 或覆盖文件来消除差异。

开发环境使用 Python 3.15。运行依赖在 `requirements.txt`，开发依赖在 `requirements-dev.txt`。安装前确认解释器版本。以下命令无需修改 PowerShell 执行策略。

**Windows PowerShell**

```powershell
python --version
python -m venv .venv-dev
$py = ".\.venv-dev\Scripts\python.exe"
& $py -m pip install -r requirements-dev.txt -c constraints-win-py315.txt
& $py -m pip check
& $py -m pytest -q
```

Windows 版 [依赖版本快照](constraints-win-py315.txt) 来自 Python 3.15 独立环境。升级时在新的干净环境中不带 `-c` 安装，跑测试并核对差异后用 `& $py -m pip freeze | Set-Content -Encoding ascii constraints-win-py315.txt` 更新。

**macOS / Linux**

```sh
python3 --version
python3 -m venv .venv-dev
. .venv-dev/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
```

下文的 `python` 均指虚拟环境解释器。PowerShell 中可用 `& $py` 替换，例如 `& $py -m pytest -q`。重新打开终端后重新设置变量。编辑器选择同一解释器。

## 2. 按任务定位代码

| 要改什么 | 从哪里开始 | 一起检查 |
|---|---|---|
| 股票池、穿透权重、阈值 | [config/stock_pool.py](config/stock_pool.py) 的 STOCK_POOL、ETF_SECTOR_LOOKTHROUGH、STRATEGY_CONFIG、validate_strategy_config | 组合方案、整手可执行性、看板文案 |
| 行情、分红、国债、缓存 | [data/fetcher.py](data/fetcher.py) 的 MarketDataFetcher、[returns](engine/returns.py) | 2年分段、510300含息基准、扣非/公告日字段 |
| 估值、门禁、同源策略 | [fundamental](engine/fundamental.py)、[review](engine/review.py)、[policy](engine/policy.py)、[technical](engine/technical.py) | 去双算DPS、TrapGuard退出阀、实盘与回测一致性 |
| FIFO、税费、配置与回测 | [tax_and_position](engine/tax_and_position.py)、[ledger](engine/ledger.py)、[simulation](engine/simulation.py)、[backtest](engine/backtest.py) | 整手与5元最低佣金、行业穿透≤35%、蒙特卡洛 |
| 日报与昨日对比 | [pipeline.py](pipeline.py)、[commentary.py](engine/commentary.py) | as_of_date、快照和两份 Markdown |
| 离线界面和数据字段 | [build_dashboard.py](build_dashboard.py) 的 pack_report_for_ui、[模板](dashboard_template.html) | 零外部CDN、内嵌JSON、抽屉、蒙特卡洛 |
| 命令行与 API | [cli.py](cli.py)、[server.py](server.py) | 参数默认值、接口返回、前端刷新 |

`run_full_pipeline()` 负责串联取数、计算、回测和报告。界面读取打包后的数据。更改字段时沿调用链检查消费者，包括 JS 中的计算和提示文本。

## 3. 验证改动

```sh
python -m pytest -q
python -X utf8 -m pytest -m network -q
python -X utf8 -m pytest -o addopts= -q
```

依次为离线、仅联网和全部测试。默认由 [pytest.ini](pytest.ini) 排除 network。测试用例是函数，unittest discover 会漏掉它们。

- 离线覆盖配置合法性、FIFO 边界与双边交易费用。新增规则同时增加正常值、边界和异常值测试。
- 联网测试在临时目录拉取公开数据、计算 23 个标的、检查回测和看板一致性。它不读取现有历史快照，昨日对比需要另测。若行情接口超时，记录失败的来源，检查网络或代理后重试。离线通过不能证明联网成功。
- 定时任务和直接执行 CLI 会写入真实工作区。调整策略时尽量用相同的数据区间对比修改前后，记录参数、数据日期和结果差异。界面改动另用浏览器检查交互。

### 用已有缓存回放

普通离线测试在未指定缓存时跳过回放。若有完整的 data_cache（包含 realtime_quotes.json、国债、日周线、分红和财务数据），可在 PowerShell 中执行以下命令。仓库自带的 snapshots 不能单独回放。

```powershell
$env:DIVIDEND_TEST_CACHE = "data_cache"
& $py -X utf8 -m pytest -q
Remove-Item Env:DIVIDEND_TEST_CACHE
```

macOS / Linux 使用 `DIVIDEND_TEST_CACHE=data_cache python -m pytest -q`。回放复制缓存，排除历史快照，阻止 requests 发出 HTTP 请求，并运行与联网测试相同的断言。它验证计算与渲染，无法判断实时接口可用性。

## 4. 本地运行和文件影响

```sh
python -X utf8 cli.py --help
python -X utf8 cli.py --refresh
python -X utf8 cli.py --viewpoint
python -X utf8 cli.py --stock 601398
python -X utf8 build_dashboard.py
python -X utf8 -m uvicorn server:app --host 127.0.0.1 --port 8000
```

按需选择命令。除帮助外，上述 CLI 查询也会运行管线。单股模式或 `--no-backtest` 会跳过回测，之后若需完整报告请重新运行全量流程。单独构建看板依赖已有的 `output/system_report.json`。管线会捕获看板构建异常，单独构建可看到错误。

| 文件 | Git | 用途 |
|---|---|---|
| output/system_report.json、output/dashboard.html | 忽略 | 本地报告、服务首页 |
| output/daily_trading_plan.md、output/daily_viewpoint.md | 跟踪 | 发布用交易计划和观点 |
| data_cache/snapshots/*.json | 跟踪 | 历史对比快照，其他行情缓存忽略 |
| docs/index.html | 跟踪 | GitHub Pages 生成页，修改源模板后重建 |

检查 [健康接口](http://127.0.0.1:8000/api/health) 不触发行情抓取。访问 [交互式 API 文档](http://127.0.0.1:8000/docs) 可查看接口。缺少报告时，读取报告可能启动管线。`POST /api/refresh` 强制刷新。

## 5. Git 与交付

本项目默认使用 B 模式。每次任务完成后，代码助手按 [AGENTS.md](AGENTS.md) 执行交付。自己编辑时运行一次 `git finish` 标记完成。普通保存和普通 `git commit` 不会触发推送。

### 新克隆一次性设置

确保 Git 已登录有写权限的 GitHub 账号，并使用 README 的虚拟环境。在 PowerShell 中设置本仓库的快捷命令。

```powershell
git config --local alias.finish '!./.venv-dev/Scripts/python.exe -X utf8 scripts/finish.py'
git finish -h
git config --get user.name
git config --get user.email
```

macOS / Linux 使用 `git config --local alias.finish '!./.venv-dev/bin/python -X utf8 scripts/finish.py'`。也可以直接用虚拟环境运行 `python -X utf8 scripts/finish.py`。若缺少提交身份，使用 `git config --local user.name "你的名字"` 和 `git config --local user.email "你的提交邮箱"`。脚本仅接受本仓库的 HTTPS origin 推送地址。

### 日常交付

```sh
git status -sb
git switch main
git pull --ff-only origin main
# 完成修改后，按实际文件替换示例
git add -- README.md
git diff --cached
git finish "补充看板操作说明"
git status -sb
```

- 先核对所有未推送提交和暂存内容，避免混入无关文件。脚本会将本地 main 上领先远端的提交一起上传。不传说明时按文件名生成中文摘要。若已暂存 CHANGELOG 则使用手写内容，否则自动在未发布区增加一条记录。
- 有未暂存、未跟踪文件、待处理 Git 操作、生成物变更或远端领先时停止。处理后重新检查，禁止强制推送。需要单独审核时可另建分支走 PR。
- [脚本](scripts/finish.py) 检查依赖和离线测试。修改策略、数据、管线、模板、构建器或生产依赖时还要通过联网测试。测试失败会保留暂存内容，修正后重新暂存并执行 git finish。
- 已提交但推送失败时，核对 `git log origin/main..HEAD --oneline`。网络或登录恢复后运行 `git finish --retry`。如果远端有新提交，先 fetch 并核对差异，完成同步后再重试。不会重复提交。
- 上传成功后查看 [Actions](https://github.com/lrygxr-debug/dividend-trading-system/actions) 核实 CI 和部署。云端刷新会提交生成物，下次开发先拉取最新 main。

## 6. 自动化

- [离线 CI](.github/workflows/tests.yml) 在 PR、推送 main 或手动触发时安装开发依赖并运行默认测试，不发布看板。
- [每日刷新](.github/workflows/daily_update.yml) 计划于 UTC 周一至五 10:30（北京时间 18:30）运行，避开中债 10Y 收益率曲线日终发布窗口，也可手动触发。两者都会抓取数据、提交生成物并部署 docs。推送 main 时，影响看板的源码变化会先测试、刷新再部署，仅变更 docs/index.html 时直接部署。仓库需允许工作流写入，并启用 Actions 发布 Pages。
- Linux 可选用 [daily_cron.sh](scripts/daily_cron.sh)。在按北京时间运行的 cron 中设置 `30 15 * * 1-5 PATH=/绝对路径/.venv-dev/bin:/usr/bin:/bin bash /绝对路径/scripts/daily_cron.sh`。替换两处路径，日志见 `output/cron.log`。本地脚本不会推送 Git。

## 7. 策略审查与复现

在完整缓存上执行 `python -X utf8 scripts/audit_strategy.py data_cache`。它将缓存复制到临时目录、禁止 HTTP 请求并隔离输出，最终仅写入本地 `output/strategy_audit.json`。历史运行的摘要和口径见 [策略审查](research/strategy-review.md)。每日行情变化或供应商修订会改变结果，复现时先比较 cache_sha256。生产缓存没有随仓库分发。

- `data/fetcher.py` 从同源日线聚合周线，分段请求失败时切换腾讯备用域名。周内保留最新一根未完结周线。
- `engine/backtest.py` 构造时点含息序列、对照曲线及可选敏感性实验。`engine/simulation.py` 管理经济仓，`engine/ledger.py` 单独管理证券税务批次。
- `engine/review.py` 生成财务复核与组合风险摘要。`REVIEW` 暂停新增。单股字段 current_* 保留原始值，effective_* 用于估值。观点表 live_* 为有效值，raw_* 保留原始值，旧快照不跨口径计算股息变化。
- 改动筛选逻辑时，打开看板切换目标利差 2、3、3.5、4.5、5，核对首页数量、点击后的列表、抽屉和图表状态。检查无候选、无回测、缺失财务、异常高息场景。
