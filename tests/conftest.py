"""Shared pytest fixtures isolating all tests from live Postgres and Telegram credentials."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from aurelia.config import get_settings

OFFLINE_TEST_DATABASE_URL = "postgresql://offline:offline@127.0.0.1:1/aurelia_test"


@pytest.fixture(autouse=True)
def _isolate_tests_from_live_db_and_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Prevent pytest runs from reading live DATABASE_URL or Telegram secrets from .env/shell."""
    get_settings.cache_clear()
    monkeypatch.setenv("DATABASE_URL", OFFLINE_TEST_DATABASE_URL)
    monkeypatch.setenv("TELEGRAM_ENABLED", "false")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_FOUNDER_CHAT_ID", raising=False)
    yield
    get_settings.cache_clear()
