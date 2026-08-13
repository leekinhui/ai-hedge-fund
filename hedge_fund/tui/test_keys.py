"""Tests for editing credentials in the user-level .env file."""

import os

from hedge_fund.tui import keys


def test_save_credential_replaces_and_revives_commented_assignment(tmp_path, monkeypatch):
    """Repeated saves must update one line, including a disabled assignment."""
    env_path = tmp_path / ".env"
    env_path.write_text(
        "# keep this comment\n# export FMP_API_KEY=old-key\nOTHER_KEY=unchanged\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(keys, "ENV_PATH", env_path)
    monkeypatch.delenv("FMP_API_KEY", raising=False)

    assert keys.save_credential("FMP_API_KEY", "first-key") == env_path
    keys.save_credential("FMP_API_KEY", "second-key")

    assert env_path.read_text(encoding="utf-8") == (
        "# keep this comment\nFMP_API_KEY=second-key\nOTHER_KEY=unchanged\n"
    )
    assert os.environ["FMP_API_KEY"] == "second-key"
