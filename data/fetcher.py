"""
实时与十年历史行情、国债收益率、分红送转及财务质量数据拉取引擎（V2.0）
改进点：
  1. K 线按严格 <= 2 年分段（每段 <= 500 根），彻底规避腾讯单次 640 根静默截断。
  2. 同步拉取 510300（沪深300ETF）不复权行情与分红，提供真实含息宽基对照。
  3. 扩展东财财报字段：新增 NOTICE_DATE（公告日）、KCFJCXSYJLR（扣非归母净利润）、
     ZCFZL（资产负债率），兼容旧缓存回放无缺失报错。
  4. 实盘 K 线不再盲信含负值的腾讯 qfq，由 engine.returns.causal_bars / multiplicative_qfq_bars 统一构造。
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from config.stock_pool import BENCHMARKS, BENCHMARK_TR_ETF, DATA_FETCH_CONFIG, STOCK_POOL, AssetSpec
from engine.returns import multiplicative_qfq_bars

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

TENCENT_QUOTE_MIN_FIELDS = 47
QT_IDX_NAME = 1
QT_IDX_CODE = 2
QT_IDX_PRICE = 3
QT_IDX_PREV_CLOSE = 4
QT_IDX_OPEN = 5
QT_IDX_VOLUME = 6
QT_IDX_QUOTE_TIME = 30
QT_IDX_CHANGE = 31
QT_IDX_CHANGE_PCT = 32
QT_IDX_HIGH = 33
QT_IDX_LOW = 34
QT_IDX_TURNOVER_RATE = 38
QT_IDX_PE_TTM = 39
QT_IDX_MARKET_CAP_YI = 45
QT_IDX_PB = 46


def _build_kline_chunks() -> List[Tuple[str, str]]:
    """每段严格 <= 2 个自然年（约 485 根日K），且不生成起始日在未来的空分段。"""
    end_year = max(2026, datetime.now().year)
    chunks: List[Tuple[str, str]] = [("2015-06-01", "2016-12-31")]
    y = 2017
    while y <= end_year:
        y_end = min(y + 1, end_year)
        chunks.append((f"{y}-01-01", f"{y_end}-12-31"))
        y = y_end + 1
    return chunks


KLINE_CHUNKS = _build_kline_chunks()


class MarketDataFetcher:
    """并发拉取并本地缓存红利池全量行情、分红、国债与财务数据。"""

    def __init__(self, cache_dir: Optional[Path] = None, max_workers: int = DATA_FETCH_CONFIG["default_max_workers"]):
        self.cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "klines_qfq").mkdir(exist_ok=True)
        (self.cache_dir / "klines_raw").mkdir(exist_ok=True)
        (self.cache_dir / "klines_week").mkdir(exist_ok=True)
        (self.cache_dir / "dividends").mkdir(exist_ok=True)
        (self.cache_dir / "financials").mkdir(exist_ok=True)
        self.max_workers = max_workers
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        self.session.headers.update(HEADERS)

    def _get_json(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        retries: int = DATA_FETCH_CONFIG["http_max_retries"],
    ) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                resp = self.session.get(url, params=params, timeout=DATA_FETCH_CONFIG["http_timeout_sec"])
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = exc
                if attempt + 1 < retries:
                    time.sleep(DATA_FETCH_CONFIG["http_retry_backoff_sec"] * (attempt + 1))
        raise RuntimeError(f"HTTP GET JSON failed for {url}: {last_err}")

    def _get_text(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        retries: int = DATA_FETCH_CONFIG["http_max_retries"],
    ) -> str:
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                resp = self.session.get(
                    url,
                    params=params,
                    headers=headers,
                    timeout=DATA_FETCH_CONFIG["http_timeout_sec"],
                )
                resp.raise_for_status()
                return resp.text
            except Exception as exc:
                last_err = exc
                if attempt + 1 < retries:
                    time.sleep(DATA_FETCH_CONFIG["http_retry_backoff_sec"] * (attempt + 1))
        raise RuntimeError(f"HTTP GET text failed for {url}: {last_err}")

    # ------------------------------------------------------------------
    # 1. 中国 10 年期国债收益率曲线 (2015–至今)
    # ------------------------------------------------------------------
    def fetch_treasury_yields(self, force_refresh: bool = False) -> pd.DataFrame:
        cache_path = self.cache_dir / "china_treasury_yield.csv"
        if cache_path.exists() and not force_refresh:
            df = pd.read_csv(cache_path)
            if not df.empty:
                return df

        rows: List[Dict[str, Any]] = []
        url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
        start_dt = DATA_FETCH_CONFIG["treasury_start_date"]
        for page in range(1, DATA_FETCH_CONFIG["eastmoney_treasury_max_pages"] + 1):
            data = self._get_json(
                url,
                params={
                    "reportName": "RPTA_WEB_TREASURYYIELD",
                    "columns": "SOLAR_DATE,EMM00588704,EMM00166462,EMM00166466,EMM00166469,EMM01276014",
                    "pageNumber": page,
                    "pageSize": DATA_FETCH_CONFIG["eastmoney_treasury_page_size"],
                    "sortColumns": "SOLAR_DATE",
                    "sortTypes": -1,
                },
            )
            result = data.get("result") or {}
            batch = result.get("data") or []
            if not batch:
                break
            for item in batch:
                dt = str(item.get("SOLAR_DATE", ""))[:10]
                if dt < start_dt:
                    continue
                y10 = item.get("EMM00166466")
                if y10 is None:
                    continue
                rows.append(
                    {
                        "date": dt,
                        "yield_2y": item.get("EMM00588704"),
                        "yield_5y": item.get("EMM00166462"),
                        "yield_10y": float(y10),
                        "yield_30y": item.get("EMM00166469"),
                        "spread_10y_2y": item.get("EMM01276014"),
                    }
                )
            if batch and str(batch[-1].get("SOLAR_DATE", ""))[:10] < start_dt:
                break

        df = pd.DataFrame(rows).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        df.to_csv(cache_path, index=False)
        return df

    # ------------------------------------------------------------------
    # 2. 腾讯财经 K 线拉取（日K与同源周K聚合）
    # ------------------------------------------------------------------
    def _parse_tencent_bars(self, bars: List[List[Any]]) -> pd.DataFrame:
        cleaned = []
        for b in bars:
            if len(b) < 6:
                continue
            try:
                cleaned.append(
                    {
                        "date": str(b[0])[:10],
                        "open": float(b[1]),
                        "close": float(b[2]),
                        "high": float(b[3]),
                        "low": float(b[4]),
                        "volume": float(b[5]),
                    }
                )
            except (TypeError, ValueError):
                continue
        if not cleaned:
            return pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])
        return pd.DataFrame(cleaned).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)

    def fetch_kline_daily(
        self,
        tencent_symbol: str,
        adjust: str = "qfq",
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        sub = "klines_qfq" if adjust == "qfq" else "klines_raw"
        cache_path = self.cache_dir / sub / f"{tencent_symbol}.csv"
        if cache_path.exists() and not force_refresh:
            df = pd.read_csv(cache_path)
            if not df.empty:
                return df

        hosts = ("https://proxy.finance.qq.com/ifzqgtimg", "https://ifzq.gtimg.cn",
                 "https://web.ifzq.gtimg.cn")
        index = any(b["tencent_symbol"] == tencent_symbol for b in BENCHMARKS.values())
        max_bars = DATA_FETCH_CONFIG["tencent_max_bars_per_request"]
        grace_days = int(DATA_FETCH_CONFIG["new_year_empty_chunk_grace_days"])
        today_str = datetime.now().strftime("%Y-%m-%d")
        today_ts = pd.Timestamp(today_str)
        active_chunks = [(s, e) for s, e in KLINE_CHUNKS if s <= today_str]
        all_bars: List[List[Any]] = []
        for chunk_idx, (start, end) in enumerate(active_chunks):
            is_last_chunk = chunk_idx == len(active_chunks) - 1
            newly_opened = is_last_chunk and 0 <= (today_ts - pd.Timestamp(start)).days <= grace_days
            adj_flag = adjust if adjust else ""
            param = f"{tencent_symbol},day,{start},{end},{max_bars},{adj_flag}"
            errors = []
            fetched = False
            for round_idx in range(2):
                if round_idx > 0:
                    time.sleep(DATA_FETCH_CONFIG["http_retry_backoff_sec"] * round_idx)
                for host in hosts:
                    try:
                        resp = self._get_json(host + "/appstock/app/fqkline/get",
                                              params={"param": param}, retries=1)
                        sym_data = (resp.get("data") or {}).get(tencent_symbol) or {}
                        field = "day" if index or not adjust else f"{adjust}day"
                        bars = sym_data.get(field)
                        if not bars:
                            valid_empty = (
                                isinstance(sym_data, dict)
                                and bool(sym_data)
                                and not sym_data.get("day")
                                and resp.get("code") == 0
                            )
                            if valid_empty and (not all_bars or newly_opened):
                                fetched = True
                                break
                            raise ValueError(f"缺少 {field}")
                        all_bars.extend(bars)
                        fetched = True
                        break
                    except (RuntimeError, ValueError, AttributeError) as exc:
                        errors.append(str(exc))
                if fetched:
                    break
            if not fetched:
                raise RuntimeError(f"{param} 分段缺失，停止生成残缺指标: {errors}")
        df = self._parse_tencent_bars(all_bars)
        if df.empty:
            raise ValueError(f"{tencent_symbol} 无有效日线")
        df.to_csv(cache_path, index=False)
        return df

    @staticmethod
    def aggregate_weekly(daily: pd.DataFrame) -> pd.DataFrame:
        if daily is None or daily.empty:
            return pd.DataFrame(columns=["date", "open", "close", "high", "low", "volume"])
        frame = daily.sort_values("date").drop_duplicates("date", keep="last")
        week = pd.to_datetime(frame.date).dt.to_period("W-FRI")
        return frame.groupby(week).agg({
            "date": "last", "open": "first", "close": "last",
            "high": "max", "low": "min", "volume": "sum",
        }).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 3. 实时估值快照
    # ------------------------------------------------------------------
    def fetch_realtime_quotes(self, force_refresh: bool = False) -> Dict[str, Dict[str, Any]]:
        cache_path = self.cache_dir / "realtime_quotes.json"
        if cache_path.exists() and not force_refresh:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

        symbols = (
            [a.tencent_symbol for a in STOCK_POOL]
            + [b["tencent_symbol"] for b in BENCHMARKS.values()]
            + [BENCHMARK_TR_ETF.tencent_symbol]
        )
        raw_text = self._get_text("https://qt.gtimg.cn/q=" + ",".join(symbols))

        quotes: Dict[str, Dict[str, Any]] = {}
        for line in raw_text.strip().split("\n"):
            if "~" not in line:
                continue
            parts = line.split("~")
            if len(parts) < TENCENT_QUOTE_MIN_FIELDS:
                continue
            code = parts[QT_IDX_CODE]

            def _flt(idx: int) -> Optional[float]:
                try:
                    v = parts[idx].strip()
                    return float(v) if v not in ("", "-", "--") else None
                except Exception:
                    return None

            quotes[code] = {
                "code": code,
                "name": parts[QT_IDX_NAME],
                "price": _flt(QT_IDX_PRICE),
                "prev_close": _flt(QT_IDX_PREV_CLOSE),
                "open": _flt(QT_IDX_OPEN),
                "volume": _flt(QT_IDX_VOLUME),
                "change": _flt(QT_IDX_CHANGE),
                "change_pct": _flt(QT_IDX_CHANGE_PCT),
                "high": _flt(QT_IDX_HIGH),
                "low": _flt(QT_IDX_LOW),
                "turnover_rate": _flt(QT_IDX_TURNOVER_RATE),
                "pe_ttm": _flt(QT_IDX_PE_TTM),
                "market_cap_yi": _flt(QT_IDX_MARKET_CAP_YI),
                "pb": _flt(QT_IDX_PB),
                "quote_time": parts[QT_IDX_QUOTE_TIME] if len(parts) > QT_IDX_QUOTE_TIME else "",
            }

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(quotes, f, ensure_ascii=False, indent=2)
        return quotes

    # ------------------------------------------------------------------
    # 4. 历史现金分红与送转记录（支持个股 + ETF）
    # ------------------------------------------------------------------
    def fetch_dividends(self, asset: AssetSpec, force_refresh: bool = False) -> pd.DataFrame:
        cache_path = self.cache_dir / "dividends" / f"{asset.code}.csv"
        if cache_path.exists() and not force_refresh:
            if cache_path.stat().st_size > 10:
                return pd.read_csv(cache_path)
            return pd.DataFrame(columns=["ex_date", "report_date", "dps", "split_ratio", "plan_profile"])

        if asset.asset_type == "cash_bond_etf":
            empty = pd.DataFrame(columns=["ex_date", "report_date", "dps", "split_ratio", "plan_profile"])
            empty.to_csv(cache_path, index=False)
            return empty

        if asset.asset_type == "dividend_etf":
            df = self._fetch_etf_dividends(asset.code)
            df.to_csv(cache_path, index=False)
            return df

        url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
        div_unit = DATA_FETCH_CONFIG["dividend_per_10_shares_unit"]
        div_start_dt = DATA_FETCH_CONFIG["dividend_start_date"]
        data = self._get_json(
            url,
            params={
                "reportName": "RPT_SHAREBONUS_DET",
                "columns": "SECURITY_CODE,REPORT_DATE,EX_DIVIDEND_DATE,PRETAX_BONUS_RMB,BONUS_IT_RATIO,IMPL_PLAN_PROFILE,ASSIGN_PROGRESS",
                "filter": f'(SECURITY_CODE="{asset.code}")',
                "pageNumber": 1,
                "pageSize": DATA_FETCH_CONFIG["eastmoney_dividend_page_size"],
                "sortColumns": "REPORT_DATE",
                "sortTypes": -1,
            },
        )
        items = (data.get("result") or {}).get("data") or []
        rows = []
        for it in items:
            ex_dt = it.get("EX_DIVIDEND_DATE")
            if not ex_dt:
                continue
            ex_dt = str(ex_dt)[:10]
            if ex_dt < div_start_dt:
                continue
            pretax_10 = it.get("PRETAX_BONUS_RMB")
            dps = float(pretax_10) / div_unit if pretax_10 not in (None, "") else 0.0
            bonus_it = it.get("BONUS_IT_RATIO")
            split_ratio = 1.0 + (float(bonus_it) / div_unit if bonus_it not in (None, "") else 0.0)
            if dps <= 0 and split_ratio == 1.0:
                continue
            rows.append(
                {
                    "ex_date": ex_dt,
                    "report_date": str(it.get("REPORT_DATE", ""))[:10],
                    "dps": round(dps, 6),
                    "split_ratio": round(split_ratio, 6),
                    "plan_profile": str(it.get("IMPL_PLAN_PROFILE") or ""),
                }
            )

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.drop_duplicates(subset=["ex_date", "report_date"]).sort_values("ex_date").reset_index(drop=True)
        else:
            df = pd.DataFrame(columns=["ex_date", "report_date", "dps", "split_ratio", "plan_profile"])
        df.to_csv(cache_path, index=False)
        return df

    def _fetch_etf_dividends(self, code: str) -> pd.DataFrame:
        urls = (
            f"https://fundf10.eastmoney.com/fhsp_{code}.html",
            f"http://fundf10.eastmoney.com/fhsp_{code}.html",
        )
        html = ""
        last_err: Optional[Exception] = None
        for url in urls:
            try:
                html = self._get_text(
                    url,
                    headers={"Referer": f"https://fundf10.eastmoney.com/fhsp_{code}.html"},
                    retries=2,
                )
                if html:
                    break
            except Exception as exc:
                last_err = exc
        if not html:
            raise RuntimeError(f"ETF {code} 分红页拉取失败: {last_err}")
        div_unit = DATA_FETCH_CONFIG["dividend_per_10_shares_unit"]
        m = re.search(r"<table[^>]*cfxq[^>]*>(.*?)</table>", html, re.S)
        rows = []
        if m:
            for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(1), re.S):
                cols = [re.sub(r"<.*?>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
                if len(cols) < 4:
                    continue
                ex_dt = cols[2]
                desc = cols[3]
                if not re.match(r"^\d{4}-\d{2}-\d{2}$", ex_dt):
                    continue
                m10 = re.search(r"每10份派现金([0-9.]+)元", desc)
                m1 = re.search(r"每份派现金([0-9.]+)元", desc)
                if m10:
                    dps = float(m10.group(1)) / div_unit
                elif m1:
                    dps = float(m1.group(1))
                else:
                    continue
                rows.append(
                    {
                        "ex_date": ex_dt,
                        "report_date": cols[0],
                        "dps": round(dps, 6),
                        "split_ratio": 1.0,
                        "plan_profile": desc,
                    }
                )
        if not rows:
            return pd.DataFrame(columns=["ex_date", "report_date", "dps", "split_ratio", "plan_profile"])
        return pd.DataFrame(rows).drop_duplicates(subset=["ex_date"]).sort_values("ex_date").reset_index(drop=True)

    # ------------------------------------------------------------------
    # 5. 财务质量指标（含公告日、扣非归母净利润、资产负债率、FCF）
    # ------------------------------------------------------------------
    def fetch_financials(self, asset: AssetSpec, force_refresh: bool = False) -> Dict[str, Any]:
        cache_path = self.cache_dir / "financials" / f"{asset.code}.json"
        if cache_path.exists() and not force_refresh:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

        if asset.asset_type != "stock":
            payload = {"code": asset.code, "annual": [], "latest": None}
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            return payload

        url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
        fin_page_size = DATA_FETCH_CONFIG["eastmoney_financial_page_size"]
        rmb_per_yi = DATA_FETCH_CONFIG["rmb_per_yi"]
        fin_data = self._get_json(
            url,
            params={
                "reportName": "RPT_F10_FINANCE_MAINFINADATA",
                "columns": (
                    "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,ROEJQ,XSMLL,EPSJB,"
                    "MGJYXJJE,TOTALOPERATEREVE,PARENTNETPROFIT,KCFJCXSYJLR,ZCFZL"
                ),
                "filter": f'(SECURITY_CODE="{asset.code}")',
                "pageNumber": 1,
                "pageSize": fin_page_size,
                "sortColumns": "REPORT_DATE",
                "sortTypes": -1,
            },
        )
        cf_data = self._get_json(
            url,
            params={
                "reportName": "RPT_DMSK_FN_CASHFLOW",
                "columns": "SECURITY_CODE,REPORT_DATE,NETCASH_OPERATE,CONSTRUCT_LONG_ASSET",
                "filter": f'(SECURITY_CODE="{asset.code}")',
                "pageNumber": 1,
                "pageSize": fin_page_size,
                "sortColumns": "REPORT_DATE",
                "sortTypes": -1,
            },
        )

        cf_map: Dict[str, Dict[str, Any]] = {}
        for row in (cf_data.get("result") or {}).get("data") or []:
            dt = str(row.get("REPORT_DATE", ""))[:10]
            cf_map[dt] = row

        annual = []
        latest = None
        for row in (fin_data.get("result") or {}).get("data") or []:
            dt = str(row.get("REPORT_DATE", ""))[:10]
            notice = str(row.get("NOTICE_DATE") or "")[:10] or None
            cf = cf_map.get(dt, {})
            ocf = cf.get("NETCASH_OPERATE")
            capex = cf.get("CONSTRUCT_LONG_ASSET")
            fcf = (float(ocf) - (float(capex) if capex is not None else 0.0)) if ocf is not None else None
            net_profit = row.get("PARENTNETPROFIT")
            deduct_np = row.get("KCFJCXSYJLR")
            fcf_to_np = round(fcf / float(net_profit), 3) if (fcf is not None and net_profit not in (None, 0)) else None

            rec = {
                "report_date": dt,
                "notice_date": notice,
                "roe": round(float(row["ROEJQ"]), 2) if row.get("ROEJQ") is not None else None,
                "gross_margin": round(float(row["XSMLL"]), 2) if row.get("XSMLL") is not None else None,
                "eps": round(float(row["EPSJB"]), 4) if row.get("EPSJB") is not None else None,
                "ocf_per_share": round(float(row["MGJYXJJE"]), 4) if row.get("MGJYXJJE") is not None else None,
                "revenue_yi": round(float(row["TOTALOPERATEREVE"]) / rmb_per_yi, 2) if row.get("TOTALOPERATEREVE") is not None else None,
                "net_profit_yi": round(float(net_profit) / rmb_per_yi, 2) if net_profit is not None else None,
                "deduct_net_profit_yi": round(float(deduct_np) / rmb_per_yi, 2) if deduct_np is not None else None,
                "debt_ratio_pct": round(float(row["ZCFZL"]), 2) if row.get("ZCFZL") is not None else None,
                "ocf_yi": round(float(ocf) / rmb_per_yi, 2) if ocf is not None else None,
                "capex_yi": round(float(capex) / rmb_per_yi, 2) if capex is not None else None,
                "fcf_yi": round(fcf / rmb_per_yi, 2) if fcf is not None else None,
                "fcf_to_net_profit": fcf_to_np,
            }
            if latest is None:
                latest = rec
            if dt.endswith("-12-31"):
                annual.append(rec)

        payload = {
            "code": asset.code,
            "annual": annual[:DATA_FETCH_CONFIG["annual_financial_years"]],
            "latest": latest,
        }
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return payload

    # ------------------------------------------------------------------
    # 6. 一键并发拉取全池标的 + 基准指数 + 510300含息ETF + 国债收益率
    # ------------------------------------------------------------------
    def fetch_all(self, force_refresh: bool = False) -> Dict[str, Any]:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] 拉取中国10年期国债收益率曲线与实时行情快照...")
        treasury_df = self.fetch_treasury_yields(force_refresh=force_refresh)
        quotes = self.fetch_realtime_quotes(force_refresh=force_refresh)

        klines_qfq: Dict[str, pd.DataFrame] = {}
        klines_raw: Dict[str, pd.DataFrame] = {}
        klines_week: Dict[str, pd.DataFrame] = {}
        dividends: Dict[str, pd.DataFrame] = {}
        financials: Dict[str, Dict[str, Any]] = {}

        for code, b in BENCHMARKS.items():
            sym = b["tencent_symbol"]
            klines_qfq[code] = self.fetch_kline_daily(sym, adjust="qfq", force_refresh=force_refresh)
            klines_week[code] = self.aggregate_weekly(klines_qfq[code])

        # 尝试拉取含息沪深300 ETF (510300)；若旧缓存未包含则在离线回放中温和回退
        try:
            b_raw = self.fetch_kline_daily(BENCHMARK_TR_ETF.tencent_symbol, adjust="", force_refresh=force_refresh)
            b_div = self.fetch_dividends(BENCHMARK_TR_ETF, force_refresh=force_refresh)
            klines_raw[BENCHMARK_TR_ETF.code] = b_raw
            dividends[BENCHMARK_TR_ETF.code] = b_div
            klines_qfq[BENCHMARK_TR_ETF.code] = multiplicative_qfq_bars(b_raw, b_div)
            klines_week[BENCHMARK_TR_ETF.code] = self.aggregate_weekly(klines_qfq[BENCHMARK_TR_ETF.code])
        except Exception as exc:
            print(f"  [INFO] 510300 含息基准拉取跳过: {exc}")

        def _worker(asset: AssetSpec) -> Tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
            raw = self.fetch_kline_daily(asset.tencent_symbol, adjust="", force_refresh=force_refresh)
            div = self.fetch_dividends(asset, force_refresh=force_refresh)
            # V2.0 核心修复：以不复权日线 + 分红构造正值等比前复权序列，根治腾讯 qfq 负价格污染
            pos_qfq = multiplicative_qfq_bars(raw, div)
            wk = self.aggregate_weekly(pos_qfq)
            fin = self.fetch_financials(asset, force_refresh=force_refresh)
            return asset.code, pos_qfq, raw, wk, div, fin

        print(f"[{datetime.now().strftime('%H:%M:%S')}] 并发拉取 {len(STOCK_POOL)} 只红利防御池标的 10 年日K/周K/分红/财务数据...")
        failures: Dict[str, str] = {}
        failed_assets: List[AssetSpec] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = {pool.submit(_worker, asset): asset for asset in STOCK_POOL}
            for fut in as_completed(futs):
                asset = futs[fut]
                try:
                    code, pos_qfq, raw, wk, div, fin = fut.result()
                    klines_qfq[code] = pos_qfq
                    klines_raw[code] = raw
                    klines_week[code] = wk
                    dividends[code] = div
                    financials[code] = fin
                except Exception as exc:
                    failures[asset.code] = str(exc)
                    failed_assets.append(asset)
                    print(f"  [WARN] {asset.code} {asset.name} 首次拉取失败，稍后串行重试: {exc}")

        if failed_assets:
            time.sleep(1.5)
            for asset in failed_assets:
                try:
                    code, pos_qfq, raw, wk, div, fin = _worker(asset)
                    klines_qfq[code] = pos_qfq
                    klines_raw[code] = raw
                    klines_week[code] = wk
                    dividends[code] = div
                    financials[code] = fin
                    failures.pop(code, None)
                    print(f"  [INFO] {asset.code} {asset.name} 串行重试成功。")
                except Exception as exc:
                    failures[asset.code] = str(exc)
                    print(f"  [WARN] {asset.code} {asset.name} 串行重试仍失败: {exc}")

        missing = [a.code for a in STOCK_POOL if a.code not in klines_raw or klines_raw[a.code].empty
                   or klines_qfq[a.code].empty]
        if missing:
            detail = "; ".join(f"{c}: {failures.get(c, 'empty kline')}" for c in missing)
            raise RuntimeError(f"日线不完整，保留上次报告，失败标的 {missing} ({detail})")
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] 数据拉取完成："
            f"国债曲线 {len(treasury_df)} 天（最新 {treasury_df['date'].iloc[-1]}，"
            f"10Y={treasury_df['yield_10y'].iloc[-1]:.4f}%），"
            f"标的 {len(STOCK_POOL)}/{len(STOCK_POOL)} 只。"
        )
        return {
            "treasury": treasury_df,
            "quotes": quotes,
            "klines_qfq": klines_qfq,
            "klines_raw": klines_raw,
            "klines_week": klines_week,
            "dividends": dividends,
            "financials": financials,
        }
