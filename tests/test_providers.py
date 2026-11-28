import pytest

from src.agents.runtime import REWRITE_MAX_TOKENS, Runtime
from src.config import Settings


@pytest.mark.parametrize(
    "provider,chat,embedding,alias",
    [
        ("ollama", "qwen3.5:4b", "qwen3-embedding:0.6b", "runbook_ollama"),
        ("openai", "gpt-4o-mini", "text-embedding-3-small", "runbook"),
    ],
)
def test_provider_defaults(monkeypatch, tmp_path, provider, chat, embedding, alias):
    monkeypatch.chdir(tmp_path)
    for key in ("CHAT_MODEL", "EMBEDDING_MODEL", "COLLECTION", "OLLAMA_URL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MODEL_PROVIDER", provider)
    cfg = Settings.load()
    assert (cfg.chat_model, cfg.embedding_model, cfg.collection) == (chat, embedding, alias)
    if provider == "ollama":
        assert cfg.client_options == {"base_url": "http://localhost:11434/v1", "api_key": "ollama"}
        assert cfg.dense_name == "ollama-qwen3-embedding%3A0.6b"
    else:
        assert cfg.client_options == {}
        assert cfg.dense_name == f"dense-{embedding}"


@pytest.mark.parametrize(
    "provider,expected",
    [
        ("ollama", {"extra_body": {"max_tokens": 128}}),
        ("openai", {"max_completion_tokens": 128}),
    ],
)
def test_rewrite_token_cap_reaches_the_request(monkeypatch, tmp_path, provider, expected):
    # Ollama ignores max_completion_tokens, so the cap must travel as raw max_tokens there.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_PROVIDER", provider)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    cfg = Settings.load()
    model = Runtime.chat_model(cfg, 0, max_tokens=REWRITE_MAX_TOKENS)
    payload = model._get_request_payload([("human", "q")])
    fields = ("extra_body", "max_tokens", "max_completion_tokens")
    sent = {k: payload[k] for k in fields if k in payload}
    assert sent == expected
