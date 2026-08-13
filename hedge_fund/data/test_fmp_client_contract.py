"""FMPClient contract tests — mocked HTTP, no API key required.

Mirrors test_client_contract.py (FDClient) and pins the same guarantees for
the FMP-backed client, which every production entry point now uses in place
of FDClient:

1. Fail-loud: infrastructure failures RAISE FMPClientError instead of
   silently returning empty (silent empties poison backtests — missing
   data reads as "no signal"). This includes FMP's own error convention: a
   200 response whose body is ``{"Error Message": ...}`` instead of a list.
2. Point-in-time: get_financial_metrics filters on the income statement's
   filingDate (when the data became public), not report date (which leaks
   the future into a backtest); get_insider_trades filters the same way.
3. Pagination: get_news/get_insider_trades walk FMP's ``page`` parameter
   until a short page or the caller's limit is hit.
"""

import pytest
import requests

from hedge_fund.data import FMPClient, FMPClientError


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else []
        self.text = text

    def json(self):
        return self._payload


@pytest.fixture
def client():
    c = FMPClient(api_key="test-key")
    yield c
    c.close()


def _stub(client, responses):
    """Replace the session's request method; each call pops one response.

    A response that is an Exception instance is raised instead.
    """
    calls = []

    def fake_request(method, url, **kwargs):
        calls.append({"method": method, "url": url, **kwargs})
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    client._session.request = fake_request
    return calls


# ---------------------------------------------------------------------------
# Fail-loud contract
# ---------------------------------------------------------------------------

def test_http_500_raises(client):
    _stub(client, [_FakeResponse(500, text="internal error")])
    with pytest.raises(FMPClientError) as exc_info:
        client.get_prices("AAPL", "2024-01-01", "2024-12-31")
    assert exc_info.value.status_code == 500


def test_http_401_raises(client):
    _stub(client, [_FakeResponse(401, text="bad key")])
    with pytest.raises(FMPClientError) as exc_info:
        client.get_company_facts("AAPL")
    assert exc_info.value.status_code == 401


def test_network_error_raises(client):
    _stub(client, [requests.ConnectionError("boom")])
    with pytest.raises(FMPClientError):
        client.get_prices("AAPL", "2024-01-01", "2024-12-31")


def test_404_means_no_data_not_failure(client):
    """404 is 'this data does not exist' — a data fact, not a failure."""
    _stub(client, [_FakeResponse(404)])
    assert client.get_prices("ZZZZ", "2024-01-01", "2024-12-31") == []


def test_429_retries_then_raises_when_exhausted(client, monkeypatch):
    monkeypatch.setattr("hedge_fund.data.fmp_client.time.sleep", lambda s: None)
    _stub(client, [_FakeResponse(429)] * (len(FMPClient._RETRY_DELAYS) + 1))
    with pytest.raises(FMPClientError) as exc_info:
        client.get_prices("AAPL", "2024-01-01", "2024-12-31")
    assert exc_info.value.status_code == 429


def test_429_then_success_recovers(client, monkeypatch):
    monkeypatch.setattr("hedge_fund.data.fmp_client.time.sleep", lambda s: None)
    _stub(client, [
        _FakeResponse(429),
        _FakeResponse(200, [{
            "open": 1.0, "close": 2.0, "high": 2.0, "low": 1.0,
            "volume": 100, "date": "2024-01-02",
        }]),
    ])
    prices = client.get_prices("AAPL", "2024-01-01", "2024-12-31")
    assert len(prices) == 1


def test_error_message_body_raises_even_on_200(client):
    """FMP signals failures (bad key, invalid symbol format, ...) with a
    200 status and a JSON body of ``{"Error Message": ...}`` instead of the
    usual bare list — that must not be mistaken for an empty result."""
    _stub(client, [_FakeResponse(200, {"Error Message": "Invalid API KEY."})])
    with pytest.raises(FMPClientError, match="Invalid API KEY"):
        client.get_prices("AAPL", "2024-01-01", "2024-12-31")


# ---------------------------------------------------------------------------
# Point-in-time contract
# ---------------------------------------------------------------------------

def test_financial_metrics_excludes_rows_filed_after_end_date(client):
    """get_financial_metrics must drop rows whose SEC filingDate is after
    end_date — including that period's data would leak the future."""
    income = [
        {"date": "2024-03-31", "filingDate": "2024-05-01"},
        {"date": "2024-06-30", "filingDate": "2024-08-01"},  # filed too late
    ]
    key_metrics = [
        {"date": "2024-03-31", "period": "Q1", "marketCap": 3.0e12},
        {"date": "2024-06-30", "period": "Q2", "marketCap": 3.1e12},
    ]
    ratios = [{"date": "2024-03-31"}, {"date": "2024-06-30"}]
    growth = [{"date": "2024-03-31"}, {"date": "2024-06-30"}]
    _stub(client, [
        _FakeResponse(200, income),
        _FakeResponse(200, key_metrics),
        _FakeResponse(200, ratios),
        _FakeResponse(200, growth),
    ])

    results = client.get_financial_metrics("AAPL", "2024-06-30")

    assert [m.report_period for m in results] == ["2024-03-31"]
    assert results[0].filing_date == "2024-05-01"


def test_financial_metrics_drops_rows_missing_a_filing_date(client):
    """A row with no filingDate is not yet known to be public — must not
    be treated as available data."""
    income = [{"date": "2024-03-31", "filingDate": None}]
    _stub(client, [
        _FakeResponse(200, income),
        _FakeResponse(200, []),
        _FakeResponse(200, []),
        _FakeResponse(200, []),
    ])

    assert client.get_financial_metrics("AAPL", "2024-06-30") == []


def test_financial_metrics_merges_the_three_endpoints_by_date(client):
    income = [{"date": "2024-03-31", "filingDate": "2024-05-01"}]
    key_metrics = [{"date": "2024-03-31", "period": "Q1", "marketCap": 3.0e12,
                     "returnOnEquity": 0.5}]
    ratios = [{"date": "2024-03-31", "priceToEarningsRatio": 30.0}]
    growth = [{"date": "2024-03-31", "revenueGrowth": 0.1}]
    _stub(client, [
        _FakeResponse(200, income),
        _FakeResponse(200, key_metrics),
        _FakeResponse(200, ratios),
        _FakeResponse(200, growth),
    ])

    m = client.get_financial_metrics("AAPL", "2024-06-30")[0]

    assert m.market_cap == 3.0e12
    assert m.return_on_equity == 0.5
    assert m.price_to_earnings_ratio == 30.0
    assert m.revenue_growth == 0.1


def test_insider_trades_excludes_rows_outside_the_date_window(client):
    # Newest-first, matching FMP's actual ordering.
    rows = [
        {"symbol": "AAPL", "filingDate": "2024-07-01", "reportingName": "Too Late"},
        {"symbol": "AAPL", "filingDate": None, "reportingName": "No Filing Date"},
        {"symbol": "AAPL", "filingDate": "2024-03-01", "reportingName": "In Window"},
        {"symbol": "AAPL", "filingDate": "2024-01-01", "reportingName": "Too Early"},
    ]
    _stub(client, [_FakeResponse(200, rows)])

    trades = client.get_insider_trades(
        "AAPL", end_date="2024-06-30", start_date="2024-02-01")

    assert [t.name for t in trades] == ["In Window"]


def test_insider_trades_walks_past_recent_pages_to_reach_an_old_window(client):
    """Regression: FMP's insider-trading endpoint has no date-range params
    and returns newest-first. A ticker with 250+ recent filings must not
    make old end_date/start_date windows return [] just because the first
    page is entirely newer than the window — the client should keep
    walking pages until it reaches (or runs past) the window."""
    recent_page = [
        {"symbol": "AAPL", "filingDate": "2024-01-01", "reportingName": f"Recent {i}"}
        for i in range(250)
    ]
    old_page = [
        {"symbol": "AAPL", "filingDate": "2014-06-01", "reportingName": "In Window"},
        {"symbol": "AAPL", "filingDate": "2013-01-01", "reportingName": "Too Old"},
    ]
    calls = _stub(client, [_FakeResponse(200, recent_page), _FakeResponse(200, old_page)])

    trades = client.get_insider_trades(
        "AAPL", end_date="2015-01-01", start_date="2014-01-01")

    assert [t.name for t in trades] == ["In Window"]
    assert len(calls) == 2
    assert calls[0]["params"]["page"] == 0
    assert calls[1]["params"]["page"] == 1


def test_insider_trades_stops_once_a_page_scans_past_start_date(client):
    """Once a row older than start_date is seen, every later row (feed is
    newest-first) is older still — the walk should stop there rather than
    keep paging for no reason."""
    rows = [
        {"symbol": "AAPL", "filingDate": "2024-03-01", "reportingName": "In Window"},
        {"symbol": "AAPL", "filingDate": "2024-01-01", "reportingName": "Too Old"},
    ]
    calls = _stub(client, [_FakeResponse(200, rows)])

    trades = client.get_insider_trades(
        "AAPL", end_date="2024-06-30", start_date="2024-02-01")

    assert [t.name for t in trades] == ["In Window"]
    assert len(calls) == 1


def test_insider_trades_keeps_a_zero_price_transaction_value(client):
    """A gift/award row can legitimately report price=0.0 — that must not
    be mistaken for a missing price and collapsed to None."""
    rows = [{
        "symbol": "AAPL", "filingDate": "2024-03-01", "reportingName": "Gift",
        "securitiesTransacted": 1000, "price": 0.0,
    }]
    _stub(client, [_FakeResponse(200, rows)])

    trades = client.get_insider_trades("AAPL", end_date="2024-06-30")

    assert trades[0].transaction_value == 0.0


# ---------------------------------------------------------------------------
# Pagination contract
# ---------------------------------------------------------------------------

def _news_row(i):
    return {
        "symbol": "AAPL", "title": f"headline {i}", "publisher": "Reuters",
        "publishedDate": f"2024-01-{(i % 28) + 1:02d}", "url": f"https://x/{i}",
    }


def test_news_single_short_page_means_one_request(client):
    calls = _stub(client, [_FakeResponse(200, [_news_row(0)])])
    news = client.get_news("AAPL", "2024-12-31")
    assert len(news) == 1
    assert len(calls) == 1


def test_news_walks_page_param_until_a_short_page(client):
    """A full (page-size) page means there may be more; the client must
    request page=1, page=2, ... until a short page ends the stream."""
    full_page = [_news_row(i) for i in range(250)]
    short_page = [_news_row(i) for i in range(250, 255)]
    calls = _stub(client, [_FakeResponse(200, full_page), _FakeResponse(200, short_page)])

    news = client.get_news("AAPL", "2024-12-31", limit=1000)

    assert len(news) == 255
    assert len(calls) == 2
    assert calls[0]["params"]["page"] == 0
    assert calls[1]["params"]["page"] == 1


def test_news_stops_once_limit_is_reached(client):
    full_page = [_news_row(i) for i in range(250)]
    calls = _stub(client, [_FakeResponse(200, full_page), _FakeResponse(200, full_page)])

    news = client.get_news("AAPL", "2024-12-31", limit=300)

    assert len(news) == 300
    assert len(calls) == 2


def test_mid_walk_500_still_fails_loud(client):
    """The fail-loud contract survives pagination: a real failure on any
    page raises instead of silently returning a partial series."""
    full_page = [_news_row(i) for i in range(250)]
    _stub(client, [_FakeResponse(200, full_page), _FakeResponse(500, text="boom")])
    with pytest.raises(FMPClientError):
        client.get_news("AAPL", "2024-12-31", limit=1000)


# ---------------------------------------------------------------------------
# Market cap as-of fallback
# ---------------------------------------------------------------------------

def test_market_cap_picks_latest_eligible_historical_row(client):
    rows = [
        {"date": "2024-06-25", "marketCap": 100.0},
        {"date": "2024-06-28", "marketCap": 110.0},
        {"date": "2024-07-02", "marketCap": 999.0},  # after end_date, excluded
    ]
    calls = _stub(client, [_FakeResponse(200, rows)])

    cap = client.get_market_cap("AAPL", "2024-06-30")

    assert cap == 110.0
    assert len(calls) == 1  # no fallback request needed


def test_market_cap_falls_back_to_live_snapshot_when_no_historical_row(client):
    calls = _stub(client, [
        _FakeResponse(200, []),
        _FakeResponse(200, [{"marketCap": 123.0}]),
    ])

    cap = client.get_market_cap("AAPL", "2024-06-30")

    assert cap == 123.0
    assert len(calls) == 2
