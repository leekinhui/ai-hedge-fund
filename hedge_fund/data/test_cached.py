"""CachedDataClient tests — counting fake, no network."""

from hedge_fund.data.cached import CachedDataClient
from hedge_fund.data.models import CompanyFacts, Price


class CountingClient:
    """Counts calls; returns canned data."""

    def __init__(self, facts=None):
        self.calls = 0
        self._facts = facts

    def get_prices(self, ticker, start_date, end_date, interval="day", interval_multiplier=1):
        self.calls += 1
        return [Price(open=1.0, close=2.0, high=2.0, low=1.0, volume=100,
                      time=f"{start_date}T00:00:00Z")]

    def get_company_facts(self, ticker):
        self.calls += 1
        return self._facts

    def get_market_cap(self, ticker, end_date):
        self.calls += 1
        return 3.0e12


class OtherCountingClient(CountingClient):
    """A second provider with the same interface, for cache-isolation tests."""


def test_cache_hit_skips_wrapped_client(tmp_path):
    inner = CountingClient()
    fd = CachedDataClient(inner, cache_dir=tmp_path)

    first = fd.get_prices("AAPL", "2024-01-01", "2024-12-31")
    second = fd.get_prices("AAPL", "2024-01-01", "2024-12-31")

    assert inner.calls == 1
    assert isinstance(second[0], Price)  # re-hydrated to the pydantic model
    assert second[0].close == first[0].close


def test_different_params_different_entries(tmp_path):
    inner = CountingClient()
    fd = CachedDataClient(inner, cache_dir=tmp_path)

    fd.get_prices("AAPL", "2024-01-01", "2024-12-31")
    fd.get_prices("AAPL", "2024-01-01", "2025-12-31")  # different end date

    assert inner.calls == 2


def test_refresh_busts_cache(tmp_path):
    inner = CountingClient()
    CachedDataClient(inner, cache_dir=tmp_path).get_prices("AAPL", "2024-01-01", "2024-12-31")
    CachedDataClient(inner, cache_dir=tmp_path, refresh=True).get_prices(
        "AAPL", "2024-01-01", "2024-12-31")

    assert inner.calls == 2


def test_none_item_is_cached(tmp_path):
    """A cached None (ticker without facts) must not re-hit the API."""
    inner = CountingClient(facts=None)
    fd = CachedDataClient(inner, cache_dir=tmp_path)

    assert fd.get_company_facts("ZZZZ") is None
    assert fd.get_company_facts("ZZZZ") is None
    assert inner.calls == 1


def test_item_rehydrates(tmp_path):
    inner = CountingClient(facts=CompanyFacts(ticker="AAPL", sector="Tech"))
    fd = CachedDataClient(inner, cache_dir=tmp_path)

    fd.get_company_facts("AAPL")
    facts = fd.get_company_facts("AAPL")

    assert inner.calls == 1
    assert isinstance(facts, CompanyFacts)
    assert facts.sector == "Tech"


def test_scalar_cached(tmp_path):
    inner = CountingClient()
    fd = CachedDataClient(inner, cache_dir=tmp_path)

    assert fd.get_market_cap("AAPL", "2024-12-31") == 3.0e12
    assert fd.get_market_cap("AAPL", "2024-12-31") == 3.0e12
    assert inner.calls == 1


def test_different_providers_dont_share_cache_entries(tmp_path):
    """Regression: switching the wrapped DataClient (e.g. FDClient ->
    FMPClient) must not silently serve the old provider's cached rows for
    the same (method, params) — the two providers can shape identical
    calls differently."""
    a = CountingClient()
    b = OtherCountingClient()

    CachedDataClient(a, cache_dir=tmp_path).get_market_cap("AAPL", "2024-12-31")
    CachedDataClient(b, cache_dir=tmp_path).get_market_cap("AAPL", "2024-12-31")

    assert a.calls == 1
    assert b.calls == 1  # not served from a's cache entry


def test_non_ascii_text_round_trips(tmp_path):
    """Curly quotes/em-dashes (common in LLM-authored text) must survive a
    cache write + read unmangled — regression for the cp1252-on-Windows
    default-encoding bug."""
    facts = CompanyFacts(ticker="AAPL", name="Eli Lilly’s — profile", sector="Tech")
    inner = CountingClient(facts=facts)
    fd = CachedDataClient(inner, cache_dir=tmp_path)

    fd.get_company_facts("AAPL")
    reread = fd.get_company_facts("AAPL")

    assert reread.name == "Eli Lilly’s — profile"
    assert inner.calls == 1


def test_non_utf8_entry_is_treated_as_a_cache_miss(tmp_path):
    """A cache file corrupted by the pre-fix cp1252 write path must not
    crash the client — it should be treated like any other corrupt/missing
    entry and refetched from the wrapped client."""
    inner = CountingClient()
    fd = CachedDataClient(inner, cache_dir=tmp_path)
    fd.get_market_cap("AAPL", "2024-12-31")

    [cache_file] = list(tmp_path.glob("*.json"))
    cache_file.write_bytes(b'{"data": 3.0e12, "junk": "\x92broken\x92"}')

    assert fd.get_market_cap("AAPL", "2024-12-31") == 3.0e12
    assert inner.calls == 2
