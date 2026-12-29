# 仓库接手指南

适用于整个仓库。面向后续开发者与代码助手。与用户沟通和维护文档时优先使用中文，沿用现有 Python 命名。

## 开始任务

1. 阅读 [README](README.md)、[开发手册](DEVELOPMENT.md) 和 [近期变化](CHANGELOG.md)。用 `git status -sb`、`git branch -vv`、`git log -5 --oneline` 核实当前分支、未提交改动和最近的自动更新。不要假定上次对话状态仍然有效。
2. 区分用户改动、自动生成文件和当前任务。保留已有工作。按用户指定分支工作，新任务的分支流程见开发手册。
3. 使用项目内 .venv-dev。在 Windows 运行 `.\.venv-dev\Scripts\python.exe -m pytest -q` 建立基线。缺少环境时按开发手册创建。终端中文乱码可加 `-X utf8`。

## 代码与数据边界

- 股票池与策略参数集中在 `config/stock_pool.py`。修改前检查参数来源注释及 validate_strategy_config。保留用户确认过的策略，除非本次任务要求改动。参数变更记录原值、新值、理由及验证依据。
- 数据流为 fetcher → pipeline 与 engine → report → pack_report_for_ui → dashboard_template.html。涉及评分、税费、ADX 或收益率时检查实盘分析、回测和前端的一致性，明确小数与百分点、前复权与不复权的区别。
- UI 改源模板和构建器。不要手改 docs/index.html。CLI 查询和 API 刷新可能改写跟踪文件。普通验证优先运行隔离测试，避免将行情更新混入代码提交。
- 保留历史快照和用户持仓相关数据的私密性。不要把密钥、本机个人路径、虚拟环境或临时缓存提交到 Git。推送、部署及触发云端刷新按用户授权执行。

## 交付前

- 跑离线测试。涉及取数、回测或看板数据时再跑 `python -X utf8 -m pytest -m network -q`。外部接口失败时写明接口和未验证范围，区分缓存回放和实时结果。界面变更检查实际渲染。
- 更新 [CHANGELOG](CHANGELOG.md) 的未发布条目。入口、依赖、工作流变化时同步 README 和 DEVELOPMENT。规则变更时同步本文件。
- 检查 `git diff --check`、`git status -sb` 和暂存差异，按文件选择提交。交接说明列出分支、提交或未提交文件、已验证内容、风险与下一步。不要把临时任务状态长期写进本指南。
