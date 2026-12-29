#!/usr/bin/env bash
# 红利股交易系统 · 每日收盘自动更新脚本
# 推荐 crontab 配置（北京时间每个交易日 15:30，即 A 股收盘后自动拉取最新行情、10Y国债收益率与观点分析）：
#   TZ=Asia/Shanghai
#   30 15 * * 1-5 /path/to/dividend_trading_system/scripts/daily_cron.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_FILE="${PROJECT_DIR}/output/cron.log"

mkdir -p "${PROJECT_DIR}/output"

{
  echo "============================================================"
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Starting daily dividend system refresh..."
  cd "${PROJECT_DIR}"
  python3 cli.py --refresh
  python3 build_dashboard.py
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Completed. Updated:"
  echo "  - ${PROJECT_DIR}/output/daily_viewpoint.md"
  echo "  - ${PROJECT_DIR}/output/daily_trading_plan.md"
  echo "  - ${PROJECT_DIR}/output/dashboard.html"
} >> "${LOG_FILE}" 2>&1
