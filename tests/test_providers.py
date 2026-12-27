"""Which AI provider is asked first, and how long we wait for it."""
import pytest

from agent.agent import DEFAULT_TIMEOUTS, providers_from_env


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setattr("agent.agent.load_dotenv", lambda: None)  # ignore your real .env
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "PROVIDER_ORDER", "GROQ_TIMEOUT_SECONDS", "GEMINI_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")


def names():
    return [p.name for p in providers_from_env()]


def test_groq_is_tried_first_by_default():
    assert names() == ["groq", "gemini"]


def test_order_can_be_changed(monkeypatch):
    monkeypatch.setenv("PROVIDER_ORDER", "gemini, groq")
    assert names() == ["gemini", "groq"]


def test_unlisted_provider_goes_last(monkeypatch):
    monkeypatch.setenv("PROVIDER_ORDER", "gemini")
    assert names() == ["gemini", "groq"]


def test_unknown_provider_rejected(monkeypatch):
    monkeypatch.setenv("PROVIDER_ORDER", "groq,openai")
    with pytest.raises(RuntimeError, match="openai"):
        providers_from_env()


def test_provider_without_key_skipped(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    assert names() == ["gemini"]


def timeouts():
    return {p.name: p.client.timeout for p in providers_from_env()}


def test_groq_waits_briefly_gemini_longer():
    assert timeouts() == DEFAULT_TIMEOUTS
    assert DEFAULT_TIMEOUTS["groq"] <= 10
    assert DEFAULT_TIMEOUTS["gemini"] > DEFAULT_TIMEOUTS["groq"]


def test_each_timeout_can_be_changed(monkeypatch):
    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("GEMINI_TIMEOUT_SECONDS", "30")
    assert timeouts() == {"groq": 5, "gemini": 30}