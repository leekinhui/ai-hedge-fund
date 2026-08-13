"""_summarize tests — no Textual app instantiation required."""

import json

from hedge_fund.tui.app import _summarize


def test_summarizes_a_run_receipt(tmp_path):
    path = tmp_path / "fund-run-x.json"
    path.write_text(json.dumps({
        "universe": ["AAPL"], "as_of": "2024-06-30", "nav": 7000.0, "orders": [],
    }), encoding="utf-8")

    summary = _summarize(path, 0.0)

    assert summary == {
        "kind": "run", "mtime": 0.0, "universe": ["AAPL"],
        "as_of": "2024-06-30", "nav": 7000.0, "n_orders": 0,
    }


def test_missing_file_is_none(tmp_path):
    assert _summarize(tmp_path / "nope.json", 0.0) is None


def test_malformed_json_is_none(tmp_path):
    path = tmp_path / "fund-run-x.json"
    path.write_text("{not json", encoding="utf-8")

    assert _summarize(path, 0.0) is None


def test_non_utf8_bytes_is_none_not_a_crash(tmp_path):
    """Regression: a receipt written before the read_text/write_text UTF-8
    fix (mangled non-ASCII bytes) must be skipped like any other unreadable
    file, not crash the TUI on startup via _last_universe."""
    path = tmp_path / "fund-run-x.json"
    path.write_bytes(b'{"universe": ["AAPL"], "as_of": "\x92broken\x92"}')

    assert _summarize(path, 0.0) is None
