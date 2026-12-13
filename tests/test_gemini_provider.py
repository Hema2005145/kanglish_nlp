from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest

from chatbot import llm_engine


def test_api_key_is_read_without_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-that-must-not-be-printed")
    assert llm_engine._get_secret("GEMINI_API_KEY") == "test-key-that-must-not-be-printed"


def test_dotenv_is_resolved_from_project_root_not_current_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        project_root = Path(temp_dir)
        (project_root / ".env").write_text("GEMINI_API_KEY=root-test-key\n", encoding="utf-8")
        monkeypatch.setattr(llm_engine, "BASE_DIR", project_root)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        llm_engine._load_dotenv_if_present()
        assert llm_engine._get_secret("GEMINI_API_KEY") == "root-test-key"


def test_missing_gemini_key_fails_without_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_engine, "_get_secret", lambda _name: "")
    with pytest.raises(RuntimeError, match="Missing `GEMINI_API_KEY`"):
        llm_engine.generate_chat_reply("system", [], "hello", provider="gemini")


def test_gemini_sdk_request_and_response_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    from google import genai

    fake_response = Mock(text="  Hello from Gemini.  ")
    fake_models = Mock()
    fake_models.generate_content.return_value = fake_response
    fake_client = Mock(models=fake_models)
    monkeypatch.setattr(genai, "Client", Mock(return_value=fake_client))

    result = llm_engine._call_gemini_api(
        "test-key", "gemini-2.5-flash", "Follow system instructions.",
        [
            {"role": "user", "content": "nale horgade hogona"},
            {"role": "assistant", "content": "Let's go out tomorrow."},
        ],
        0.4,
    )

    assert result == "Hello from Gemini."
    call = fake_models.generate_content.call_args.kwargs
    assert call["model"] == "gemini-2.5-flash"
    assert call["config"].system_instruction == "Follow system instructions."
    assert [turn.role for turn in call["contents"]] == ["user", "model"]


def test_gemini_sdk_errors_are_safe_and_specific(monkeypatch: pytest.MonkeyPatch) -> None:
    from google import genai

    fake_client = Mock()
    fake_client.models.generate_content.side_effect = ConnectionError("private detail")
    monkeypatch.setattr(genai, "Client", Mock(return_value=fake_client))
    with pytest.raises(RuntimeError, match="Could not reach Gemini") as caught:
        llm_engine._call_gemini_api("secret", "gemini-2.5-flash", "system", [], 0.4)
    assert "secret" not in str(caught.value)
    assert "private detail" not in str(caught.value)


def test_gemini_turn_passes_through_conversation_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    from chatbot import conversation

    monkeypatch.setattr(
        conversation, "generate_chat_reply",
        lambda **_kwargs: ("Let's go out tomorrow!", "gemini/gemini-3.5-flash-lite"),
    )
    turn = conversation.process_chat_turn(
        "nale horgade hogona",
        history=[],
        response_language="English",
        provider="gemini",
    )
    assert turn.error_message is None
    assert turn.model_used == "gemini/gemini-3.5-flash-lite"
    assert turn.analysis is not None


def test_post_json_retries_transient_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = {"count": 0}

    class _Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return b'{"ok": true}'

    def _urlopen(*_args, **_kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise llm_engine.urllib.error.HTTPError(
                "https://example.test", 503, "unavailable", {}, None
            )
        return _Response()

    monkeypatch.setattr(llm_engine.urllib.request, "urlopen", _urlopen)
    monkeypatch.setattr(llm_engine.time, "sleep", lambda _seconds: None)

    result = llm_engine._post_json(
        "https://example.test",
        {"test": True},
        {"Content-Type": "application/json"},
    )
    assert result == {"ok": True}
    assert attempts["count"] == 2
