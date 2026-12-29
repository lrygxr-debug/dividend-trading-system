"""仅回放已有行情缓存，生成审查证据，不修改生产报告与快照。"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.stock_pool import STRATEGY_CONFIG as CFG
from engine.backtest import causal_bars, run_portfolio_backtest
from engine.technical import compute_indicators
from data.fetcher import MarketDataFetcher
from pipeline import run_full_pipeline


def diagnostics(bundle, report):
    scores, momentum, banks = {}, [], {}
    frame = bundle["klines_qfq"]
    growth = frame["399006"].set_index("date").close.pct_change()
    for a in report["assets"]:
        if a["fundamental"]["is_bond_cash"]:
            continue
        c = a["asset"]["code"]
        comp = a["signal"]["score_components"]
        scores[c] = [comp[k] for k in ("spread_score", "quality_score", "tech_score", "seesaw_score")]
        ind = compute_indicators(causal_bars(bundle["klines_raw"][c], bundle["dividends"][c]))
        ind = ind.set_index("date").loc["2018-01-02":]
        ind["macd_relative"] = ind.macd_dif / ind.close
        if a["asset"]["is_bank"]:
            corr = ind.close.pct_change().rolling(60).corr(growth).dropna()
            banks[c] = {"negative_share_pct": round((corr < 0).mean() * 100, 2),
                        "range": [round(corr.min(), 3), round(corr.max(), 3)]}
        momentum.append(ind[["rsi6", "rsi14", "bb_pct_b", "macd_relative"]].corr(method="spearman"))
    x = pd.DataFrame.from_dict(scores, orient="index", columns=["spread", "quality", "tech", "seesaw"])
    w = np.array([CFG["weights"][k] for k in
                  ("dividend_bond_spread", "enterprise_quality", "technical_resonance", "market_seesaw")])
    base = x @ w
    tests = {}
    for i, name in enumerate(x.columns):
        for delta in (-0.05, 0.05):
            varied = w * (1 - delta / (1 - w[i]))
            varied[i] = w[i] + delta
            score = x @ varied
            tests[f"{name}{delta:+.2f}"] = dict(rank_corr=round(score.rank().corr(base.rank()), 4),
                                                top5_common=len(set(score.nlargest(5).index) & set(base.nlargest(5).index)))
    return dict(median_spearman=pd.DataFrame(np.nanmedian(momentum, axis=0),
                                            index=momentum[0].index, columns=momentum[0].columns).round(3).to_dict(),
                weights=tests, bank_corr=banks)


def audit(cache):
    # 不允许缺失缓存时发起网络请求，也不向真实缓存写入任何内容。
    import shutil
    with TemporaryDirectory() as folder:
        root = Path(folder)
        local = root / "cache"
        shutil.copytree(cache, local, ignore=shutil.ignore_patterns("snapshots"))
        with (patch("requests.Session.request", side_effect=AssertionError("缓存不完整")),
              patch("data.fetcher.CACHE_DIR", local),
              patch("pipeline.OUTPUT_DIR", root / "output"),
              patch("build_dashboard.OUTPUT_DIR", root / "output"),
              patch("build_dashboard.ROOT", root),
              patch("engine.commentary.SNAPSHOT_DIR", root / "snapshots")):
            bundle = MarketDataFetcher().fetch_all()
            report = run_full_pipeline(force_refresh=False, run_backtest=True)
    inputs = {k: bundle[k] for k in ("klines_qfq", "klines_raw", "dividends")}
    inputs["treasury_df"] = bundle["treasury"]
    bt = run_portfolio_backtest(**inputs, sensitivity=True)
    assert bt["available"], bt.get("error")
    if bt["metrics"] != report["backtest"]["metrics"]:
        raise ValueError("研究脚本与生产回测不一致")
    subsamples = {}
    for start in ("2021-01-01", "2023-01-01"):
        subsamples[start] = run_portfolio_backtest(**inputs, start_date=start)["metrics"]
    digest = hashlib.sha256()
    for file in sorted(cache.rglob("*")):
        if file.is_file() and file.relative_to(cache).parts[0] not in ("snapshots", "klines_week"):
            digest.update(file.relative_to(cache).as_posix().encode())
            digest.update(file.read_bytes().replace(b"\r\n", b"\n"))
    return dict(period=bt["period"], cache_sha256=digest.hexdigest(), summary=report["summary"],
                metrics=bt["metrics"], annual=bt["annual_returns"], positions=bt["trading_stats"],
                sensitivity=bt["sensitivity"], restarts=subsamples,
                diagnostics=diagnostics(bundle, report),
                plans={key: value["risk"] for key, value in report["allocation_plans"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    result = audit(args.cache.resolve())
    target = Path(__file__).resolve().parents[1] / "output" / "strategy_audit.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(target)
