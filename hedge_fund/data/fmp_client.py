"""Financial Modeling Prep (FMP) API client.

Implements the same DataClient protocol as FDClient (hedge_fund/data/client.py),
against FMP's ``stable`` REST API instead of financialdatasets.ai. Swap-in
replacement: everything downstream (CachedDataClient, agents, backtester)
only depends on the protocol, not on which provider produced the data.

FMP doesn't expose one endpoint that matches FD's `/financial-metrics`
shape directly, so get_financial_metrics merges three quarterly (or annual)
endpoints — key-metrics, ratios, financial-growth — keyed by report date,
and attaches the filing_date from income-statement to preserve point-in-time
filtering (only data filed by end_date is returned).
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from hedge_fund.data.models import (
    CompanyFacts,
    CompanyNews,
    Earnings,
    EarningsData,
    EarningsRecord,
    FinancialMetrics,
    InsiderTrade,
    Price,
)

logger = logging.getLogger(__name__)


class FMPClientError(Exception):
    """An API request failed for infrastructure reasons (auth, rate limit,
    server error, network). Distinct from "no data exists" — that returns
    empty. A backtest must crash on this, not treat it as no-data.
    """

    def __init__(self, message: str, *, status_code: int | None = None, path: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.path = path


class FMPClient:
    """Financial Modeling Prep API client.

    Usage::

        with FMPClient() as fmp:
            prices = fmp.get_prices("AAPL", "2024-01-01", "2024-12-31")
    """

    BASE_URL = "https://financialmodelingprep.com/stable"
    _RETRY_DELAYS = (5, 15, 30)

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._api_key = api_key or os.environ.get("FMP_API_KEY", "")
        self._timeout = timeout
        self._session = requests.Session()

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> FMPClient:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        """Close the HTTP session."""
        self._session.close()

    # ------------------------------------------------------------------
    # Prices
    # ------------------------------------------------------------------

    def get_prices(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        interval: str = "day",
        interval_multiplier: int = 1,
    ) -> list[Price]:
        """Fetch OHLC price bars. FMP's free/stable EOD endpoint is daily only."""
        rows = self._get("/historical-price-eod/full", {
            "symbol": ticker, "from": start_date, "to": end_date,
        })
        if not rows:
            return []
        return [
            Price(
                open=r["open"], close=r["close"], high=r["high"],
                low=r["low"], volume=int(r["volume"]), time=r["date"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Financial Metrics
    # ------------------------------------------------------------------

    def get_financial_metrics(
        self,
        ticker: str,
        end_date: str,
        period: str = "ttm",
        limit: int = 10,
    ) -> list[FinancialMetrics]:
        """Fetch financial metrics that were PUBLIC as of *end_date*.

        Point-in-time: filters on the income statement's filingDate (when
        the SEC filing was accepted) — rows filed after end_date are
        excluded, so nothing returned could leak the future into a backtest.
        """
        fmp_period = "annual" if period == "annual" else "quarter"
        fetch_limit = max(limit * 3, 12)  # pad: filing_date filtering drops rows
        params = {"symbol": ticker, "period": fmp_period, "limit": fetch_limit}

        # Four independent endpoints, same params — fire them concurrently
        # instead of paying 4x the round-trip latency serially.
        with ThreadPoolExecutor(max_workers=4) as pool:
            income_f = pool.submit(self._get, "/income-statement", params)
            key_metrics_f = pool.submit(self._get, "/key-metrics", params)
            ratios_f = pool.submit(self._get, "/ratios", params)
            growth_f = pool.submit(self._get, "/financial-growth", params)
            income = income_f.result() or []
            key_metrics = {row["date"]: row for row in (key_metrics_f.result() or [])}
            ratios = {row["date"]: row for row in (ratios_f.result() or [])}
            growth = {row["date"]: row for row in (growth_f.result() or [])}

        filing_dates = {row["date"]: row.get("filingDate") for row in income}

        results: list[FinancialMetrics] = []
        for date, filing_date in filing_dates.items():
            if not filing_date or filing_date > end_date:
                continue
            results.append(_merge_metrics_row(
                ticker=ticker,
                report_period=date,
                filing_date=filing_date,
                km=key_metrics.get(date, {}),
                rt=ratios.get(date, {}),
                gr=growth.get(date, {}),
            ))

        results.sort(key=lambda m: m.filing_date or "", reverse=True)
        return results[:limit]

    # ------------------------------------------------------------------
    # News
    # ------------------------------------------------------------------

    def get_news(
        self,
        ticker: str,
        end_date: str,
        start_date: str | None = None,
        limit: int = 1000,
    ) -> list[CompanyNews]:
        """Fetch company news, newest first, paginating until *limit* is hit."""
        params: dict = {"symbols": ticker, "to": end_date}
        if start_date is not None:
            params["from"] = start_date
        rows = self._paginate("/news/stock", params, limit)
        return [
            CompanyNews(
                ticker=r.get("symbol", ticker),
                title=r["title"],
                source=r.get("publisher") or r.get("site") or "",
                date=r.get("publishedDate"),
                url=r.get("url"),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Insider Trades
    # ------------------------------------------------------------------

    _INSIDER_TRADES_MAX_PAGES = 40  # safety cap: 40 * 250 = 10,000 rows scanned

    def get_insider_trades(
        self,
        ticker: str,
        end_date: str,
        start_date: str | None = None,
        limit: int = 1000,
    ) -> list[InsiderTrade]:
        """Fetch insider trades, filtered client-side to [start_date, end_date].

        FMP's /insider-trading/search has no date-range params and returns
        newest-first, so a fixed row-count cap (the generic _paginate helper)
        would silently return [] whenever end_date is far enough in the past
        that the cap is exhausted before reaching it. Instead this walks
        pages until a row older than start_date is seen — since the feed is
        newest-first, every later row is older still, so that's a safe stop
        — or the feed itself is exhausted (a short page), with a page-count
        safety cap so a ticker with no data in range can't page forever.
        """
        out: list[InsiderTrade] = []
        page_size = 250
        for page in range(self._INSIDER_TRADES_MAX_PAGES):
            rows = self._get("/insider-trading/search", {
                "symbol": ticker, "page": page, "limit": page_size,
            })
            if not rows:
                break
            exhausted = len(rows) < page_size
            for r in rows:
                filing_date = r.get("filingDate")
                if not filing_date:
                    continue
                if start_date is not None and filing_date < start_date:
                    exhausted = True
                    break
                if filing_date > end_date:
                    continue
                owner = (r.get("typeOfOwner") or "").lower()
                shares = r.get("securitiesTransacted")
                price = r.get("price")
                out.append(InsiderTrade(
                    ticker=r.get("symbol", ticker),
                    name=r.get("reportingName", ""),
                    filing_date=filing_date,
                    is_board_director="director" in owner,
                    title=r.get("typeOfOwner"),
                    transaction_date=r.get("transactionDate"),
                    transaction_type=r.get("transactionType"),
                    transaction_shares=shares,
                    transaction_price_per_share=price,
                    transaction_value=(
                        shares * price) if shares is not None and price is not None else None,
                    shares_owned_after_transaction=r.get("securitiesOwned"),
                    security_title=r.get("securityName"),
                ))
                if len(out) >= limit:
                    exhausted = True
                    break
            if exhausted:
                break
        return out

    # ------------------------------------------------------------------
    # Company Facts
    # ------------------------------------------------------------------

    def get_company_facts(self, ticker: str) -> CompanyFacts | None:
        """Fetch company metadata (single record)."""
        rows = self._get("/profile", {"symbol": ticker})
        if not rows:
            return None
        p = rows[0]
        location = ", ".join(x for x in (p.get("city"), p.get("state") or p.get("country")) if x)
        return CompanyFacts(
            ticker=p.get("symbol", ticker),
            is_active=bool(p.get("isActivelyTrading", True)),
            name=p.get("companyName"),
            cik=p.get("cik"),
            sector=p.get("sector"),
            industry=p.get("industry"),
            exchange=p.get("exchange"),
            location=location or None,
        )

    # ------------------------------------------------------------------
    # Earnings
    # ------------------------------------------------------------------

    def get_earnings(self, ticker: str) -> Earnings | None:
        """Fetch the latest reported (actual, not estimate-only) earnings."""
        rows = self._get("/earnings", {"ticker": ticker, "symbol": ticker, "limit": 8}) or []
        row = next((r for r in rows if r.get("epsActual") is not None), None)
        if row is None:
            return None
        return Earnings(
            ticker=ticker,
            report_period=row["date"],
            quarterly=_earnings_data(row),
        )

    def get_earnings_history(
        self,
        ticker: str,
        limit: int = 12,
    ) -> list[EarningsRecord]:
        """Fetch historical earnings releases as a flat list.

        FMP's /earnings endpoint doesn't distinguish SEC form types the way
        FD's deep archive does — every reported (actual) row is treated as
        the announcement ("8-K"), and the release date doubles as both
        report_period and filing_date (FMP release dates track SEC filing
        dates to within a day in practice, which is enough for PEAD's
        point-in-time drift window).
        """
        rows = self._get("/earnings", {"ticker": ticker, "symbol": ticker, "limit": limit * 2}) or []
        actual = [r for r in rows if r.get("epsActual") is not None][:limit]
        return [
            EarningsRecord(
                ticker=ticker,
                report_period=r["date"],
                source_type="8-K",
                filing_date=r["date"],
                quarterly=_earnings_data(r),
            )
            for r in actual
        ]

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def get_market_cap(self, ticker: str, end_date: str) -> float | None:
        """Market cap as of *end_date* (nearest trading day on/before it)."""
        rows = self._get("/historical-market-capitalization", {
            "symbol": ticker, "from": _shift_days(end_date, -10), "to": end_date,
        }) or []
        eligible = [r for r in rows if r.get("date", "") <= end_date and r.get("marketCap")]
        if eligible:
            return max(eligible, key=lambda r: r["date"])["marketCap"]
        # Fall back to the live snapshot (e.g. end_date is today, before the
        # historical row lands).
        current = self._get("/market-capitalization", {"symbol": ticker}) or []
        return current[0]["marketCap"] if current else None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _paginate(self, path: str, params: dict, limit: int) -> list[dict]:
        """GET *path*, walking ``page`` until a short page or *limit* is hit."""
        out: list[dict] = []
        page = 0
        page_size = 250
        while len(out) < limit:
            rows = self._get(path, {**params, "page": page, "limit": page_size})
            if not rows:
                break
            out.extend(rows)
            if len(rows) < page_size:
                break
            page += 1
        return out[:limit]

    def _get(self, path: str, params: dict) -> list[dict] | None:
        """GET *path* and return its JSON body (FMP list endpoints return a bare array)."""
        resp = self._request("GET", path, params=params)
        if resp is None:
            return None
        body = resp.json()
        if isinstance(body, dict) and "Error Message" in body:
            raise FMPClientError(f"GET {path}: {body['Error Message']}", path=path)
        return body if isinstance(body, list) else None

    def _request(
        self,
        method: str,
        path: str,
        **kwargs,
    ) -> requests.Response | None:
        """HTTP request with retry on 429.

        Fail-loud contract: raises FMPClientError on network errors, HTTP
        errors, and exhausted rate-limit retries. Returns None ONLY for
        404 — "this data doesn't exist" is a data fact, not a failure.
        """
        url = self.BASE_URL + path
        params = dict(kwargs.pop("params", {}) or {})
        params["apikey"] = self._api_key
        for attempt, delay in enumerate((*self._RETRY_DELAYS, None)):
            try:
                resp = self._session.request(
                    method, url, params=params, timeout=self._timeout, **kwargs,
                )
            except requests.RequestException as exc:
                raise FMPClientError(
                    f"{method} {path} failed: {exc}", path=path,
                ) from exc

            if resp.status_code == 429:
                if delay is None:  # last attempt — no retries left
                    raise FMPClientError(
                        f"{method} {path} rate limited (429) after "
                        f"{len(self._RETRY_DELAYS)} retries",
                        status_code=429, path=path,
                    )
                logger.info(
                    "Rate limited (429), retrying in %ds (attempt %d/%d)",
                    delay, attempt + 1, len(self._RETRY_DELAYS),
                )
                time.sleep(delay)
                continue

            if resp.status_code == 404:
                return None

            if resp.status_code >= 400:
                raise FMPClientError(
                    f"{method} {path} returned {resp.status_code}: {resp.text[:200]}",
                    status_code=resp.status_code, path=path,
                )

            return resp


def _merge_metrics_row(
    *,
    ticker: str,
    report_period: str,
    filing_date: str,
    km: dict,
    rt: dict,
    gr: dict,
) -> FinancialMetrics:
    """Build one FinancialMetrics from same-date rows of the three
    per-period endpoints (key-metrics, ratios, financial-growth)."""
    fiscal_period = km.get("period") or rt.get("period") or "unknown"
    return FinancialMetrics(
        ticker=ticker,
        report_period=report_period,
        period=fiscal_period,
        currency=km.get("reportedCurrency"),
        filing_date=filing_date,
        filing_datetime=filing_date,
        market_cap=km.get("marketCap"),
        enterprise_value=km.get("enterpriseValue"),
        price_to_earnings_ratio=rt.get("priceToEarningsRatio"),
        price_to_book_ratio=rt.get("priceToBookRatio"),
        price_to_sales_ratio=rt.get("priceToSalesRatio"),
        enterprise_value_to_ebitda_ratio=km.get("evToEBITDA"),
        enterprise_value_to_revenue_ratio=km.get("evToSales"),
        free_cash_flow_yield=km.get("freeCashFlowYield"),
        peg_ratio=rt.get("priceToEarningsGrowthRatio"),
        gross_margin=rt.get("grossProfitMargin"),
        operating_margin=rt.get("operatingProfitMargin"),
        net_margin=rt.get("netProfitMargin"),
        return_on_equity=km.get("returnOnEquity"),
        return_on_assets=km.get("returnOnAssets"),
        return_on_invested_capital=km.get("returnOnInvestedCapital"),
        asset_turnover=rt.get("assetTurnover"),
        inventory_turnover=rt.get("inventoryTurnover"),
        receivables_turnover=rt.get("receivablesTurnover"),
        days_sales_outstanding=km.get("daysOfSalesOutstanding"),
        operating_cycle=km.get("operatingCycle"),
        working_capital_turnover=rt.get("workingCapitalTurnoverRatio"),
        current_ratio=rt.get("currentRatio"),
        quick_ratio=rt.get("quickRatio"),
        cash_ratio=rt.get("cashRatio"),
        operating_cash_flow_ratio=rt.get("operatingCashFlowRatio"),
        debt_to_equity=rt.get("debtToEquityRatio"),
        debt_to_assets=rt.get("debtToAssetsRatio"),
        interest_coverage=rt.get("interestCoverageRatio"),
        revenue_growth=gr.get("revenueGrowth"),
        earnings_growth=gr.get("netIncomeGrowth"),
        earnings_per_share_growth=gr.get("epsgrowth"),
        free_cash_flow_growth=gr.get("freeCashFlowGrowth"),
        operating_income_growth=gr.get("operatingIncomeGrowth"),
        ebitda_growth=gr.get("ebitgrowth"),
        payout_ratio=rt.get("dividendPayoutRatio"),
        earnings_per_share=rt.get("netIncomePerShare"),
        book_value_per_share=rt.get("bookValuePerShare"),
        free_cash_flow_per_share=rt.get("freeCashFlowPerShare"),
    )


def _earnings_data(row: dict) -> EarningsData:
    eps_actual = row.get("epsActual")
    eps_est = row.get("epsEstimated")
    rev_actual = row.get("revenueActual")
    rev_est = row.get("revenueEstimated")
    return EarningsData(
        revenue=rev_actual,
        estimated_revenue=rev_est,
        revenue_surprise=_surprise(rev_actual, rev_est),
        earnings_per_share=eps_actual,
        estimated_earnings_per_share=eps_est,
        eps_surprise=_surprise(eps_actual, eps_est),
    )


def _surprise(actual: float | None, estimated: float | None) -> str | None:
    if actual is None or estimated is None:
        return None
    if actual > estimated:
        return "BEAT"
    if actual < estimated:
        return "MISS"
    return "MEET"


def _shift_days(date_str: str, days: int) -> str:
    from datetime import date, timedelta
    y, m, d = (int(x) for x in date_str[:10].split("-"))
    return (date(y, m, d) + timedelta(days=days)).isoformat()
