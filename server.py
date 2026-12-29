"""
红利股交易系统 — 本地 FastAPI 后端服务
供用户在本地电脑通过 `uvicorn server:app --reload --port 8000` 启动并实时刷新数据。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_dashboard import build_dashboard, pack_report_for_ui
from config.stock_pool import STRATEGY_CONFIG
from engine.tax_and_position import compute_fifo_tax_impact, simulate_dividend_freedom
from pipeline import OUTPUT_DIR, run_full_pipeline

app = FastAPI(title="红利股交易系统 API", version="1.2.0")


def _load_or_run_report() -> dict:
    report_path = OUTPUT_DIR / "system_report.json"
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return run_full_pipeline(force_refresh=False)


@app.get("/api/health")
def health() -> JSONResponse:
    return JSONResponse(content={"status": "ok", "live_refresh": True})


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = OUTPUT_DIR / "dashboard.html"
    if html_path.exists():
        return HTMLResponse(
            content=html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )
    return HTMLResponse(content="<h1>红利股交易系统 API 运行中</h1><p>访问 /api/report 获取全池实时信号。</p>")


@app.get("/api/report")
def get_report() -> JSONResponse:
    return JSONResponse(content=_load_or_run_report())


@app.get("/api/viewpoint")
def get_viewpoint() -> JSONResponse:
    report = _load_or_run_report()
    return JSONResponse(content=report.get("daily_viewpoint", {}))


@app.post("/api/refresh")
def refresh_report(capital: float = Query(STRATEGY_CONFIG["default_portfolio_capital_rmb"], gt=0)) -> JSONResponse:
    report = run_full_pipeline(force_refresh=True, total_capital=capital, run_backtest=True)
    build_dashboard(report=report)
    return JSONResponse(content=pack_report_for_ui(report))


@app.get("/api/stock/{code}")
def get_stock(code: str) -> JSONResponse:
    report = _load_or_run_report()
    for item in report.get("assets", []):
        if item["asset"]["code"] == code:
            return JSONResponse(content=item)
    raise HTTPException(status_code=404, detail=f"标的 {code} 不在红利选股池中")


@app.get("/api/simulate-freedom")
def api_simulate_freedom(
    initial_capital: float = Query(STRATEGY_CONFIG["default_portfolio_capital_rmb"], gt=0),
    annual_contribution: float = Query(STRATEGY_CONFIG["default_annual_contribution_rmb"], ge=0),
    target_annual_expense: float = Query(STRATEGY_CONFIG["default_annual_expense_rmb"], gt=0),
    dividend_yield_pct: float = Query(4.8, gt=0, le=20),
    dividend_growth_pct: float = Query(3.0, ge=-5, le=15),
    swing_alpha_pct: float = Query(2.0, ge=0, le=15),
) -> JSONResponse:
    res = simulate_dividend_freedom(
        initial_capital=initial_capital,
        annual_contribution=annual_contribution,
        target_annual_expense=target_annual_expense,
        dividend_yield_pct=dividend_yield_pct,
        dividend_growth_pct=dividend_growth_pct,
        swing_alpha_pct=swing_alpha_pct,
    )
    return JSONResponse(content=res)


@app.get("/api/fifo-tax")
def api_fifo_tax(
    pretax_yield: float = Query(4.8, gt=0, le=20),
    holding_days: int = Query(400, ge=1, le=5000),
    annual_turnover: float = Query(0.3, ge=0, le=10),
    is_etf: bool = Query(False),
) -> JSONResponse:
    return JSONResponse(
        content=compute_fifo_tax_impact(
            pretax_dividend_yield=pretax_yield,
            holding_days=holding_days,
            annual_turnover=annual_turnover,
            is_etf=is_etf,
        )
    )
