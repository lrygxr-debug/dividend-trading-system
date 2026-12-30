"""仅回放已有行情缓存，生成 V2.0 同源审查证据，不修改生产报告与快照。"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.fetcher import MarketDataFetcher
from engine.backtest import run_portfolio_backtest
from pipeline import run_full_pipeline


def audit(cache: Path) -> dict:
    with TemporaryDirectory() as folder:
        root = Path(folder)
        local = root / "cache"
        shutil.copytree(cache, local, ignore=shutil.ignore_patterns("snapshots"))
        with (
            patch("requests.Session.request", side_effect=AssertionError("缓存不完整")),
            patch("data.fetcher.CACHE_DIR", local),
            patch("pipeline.OUTPUT_DIR", root / "output"),
            patch("build_dashboard.OUTPUT_DIR", root / "output"),
            patch("build_dashboard.ROOT", root),
            patch("engine.commentary.SNAPSHOT_DIR", root / "snapshots"),
        ):
            bundle = MarketDataFetcher().fetch_all()
            report = run_full_pipeline(force_refresh=False, run_backtest=True)
    bt = run_portfolio_backtest(
        bundle["klines_qfq"], bundle["klines_raw"], bundle["dividends"], bundle["treasury"]
    )
    assert bt["available"], bt.get("error")
    if bt["metrics"] != report["backtest"]["metrics"]:
        raise ValueError("研究脚本与生产回测不一致")

    digest = hashlib.sha256()
    for file in sorted(cache.rglob("*")):
        if file.is_file() and file.relative_to(cache).parts[0] not in ("snapshots", "klines_week"):
            digest.update(file.relative_to(cache).as_posix().encode())
            digest.update(file.read_bytes().replace(b"\r\n", b"\n"))

    return {
        "version": "2.0",
        "period": bt["period"],
        "cache_sha256": digest.hexdigest(),
        "summary": report["summary"],
        "metrics": bt["metrics"],
        "bootstrap": bt["bootstrap"],
        "annual": bt["annual_returns"],
        "trading_stats": bt["trading_stats"],
        "retail_plan_a_stats": bt["retail_plan_a_stats"],
        "plans": {k: v["risk"] for k, v in report["allocation_plans"].items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    result = audit(args.cache.resolve())
    target = Path(__file__).resolve().parents[1] / "output" / "strategy_audit_v2.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(target)
