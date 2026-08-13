"""PromptCache tests — no network, no LLM key required."""

from hedge_fund.llm.cache import PromptCache, prompt_key


def test_put_then_get_round_trips(tmp_path):
    cache = PromptCache(tmp_path)
    key = prompt_key("buffett", "claude-opus-5", "system prompt", "user prompt")

    cache.put(key, {"agent": "buffett", "response": "bullish"})
    record = cache.get(key)

    assert record["agent"] == "buffett"
    assert record["response"] == "bullish"


def test_get_before_put_is_a_miss(tmp_path):
    cache = PromptCache(tmp_path)
    key = prompt_key("buffett", "claude-opus-5", "system", "user")

    assert cache.get(key) is None


def test_put_stamps_created_at(tmp_path):
    cache = PromptCache(tmp_path)
    key = prompt_key("buffett", "claude-opus-5", "system", "user")

    cache.put(key, {"response": "bullish"})

    assert "created_at" in cache.get(key)


def test_non_ascii_text_round_trips(tmp_path):
    """Curly quotes/em-dashes (common in LLM-authored text) must survive a
    cache write + read unmangled — regression for the cp1252-on-Windows
    default-encoding bug."""
    cache = PromptCache(tmp_path)
    key = prompt_key("buffett", "claude-opus-5", "system", "user")
    text = "Eli Lilly’s numbers reflect a wonderful business — durable margins."

    cache.put(key, {"reasoning": text})

    assert cache.get(key)["reasoning"] == text


def test_non_utf8_entry_is_treated_as_a_cache_miss(tmp_path):
    """A cache file corrupted by the pre-fix cp1252 write path must not
    crash the reader — it should be treated like any other corrupt entry."""
    cache = PromptCache(tmp_path)
    key = prompt_key("buffett", "claude-opus-5", "system", "user")
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / f"{key}.json").write_bytes(b'{"reasoning": "\x92broken\x92"}')

    assert cache.get(key) is None
