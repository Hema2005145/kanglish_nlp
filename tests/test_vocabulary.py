from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from nlp import vocabulary


def _use_temp_database(monkeypatch: pytest.MonkeyPatch, root: Path) -> Path:
    database = root / "vocabulary.sqlite3"
    monkeypatch.setattr(vocabulary, "DB_PATH", database)
    monkeypatch.setenv("KANGLISHAI_VOCAB_DB", str(database))
    return database


def test_add_unique_normalized_word_and_confirmed_update(monkeypatch: pytest.MonkeyPatch) -> None:
    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        _use_temp_database(monkeypatch, Path(temp_dir))
        first = vocabulary.add_vocabulary_word("!!Baartha?", "a meeting or function")
        assert first["word"] == "baartha"
        assert first["meaning"] == "a meeting or function"
        assert first["added_at"]
        with pytest.raises(vocabulary.VocabularyWordExists):
            vocabulary.add_vocabulary_word("BAARTHA", "another meaning")
        updated = vocabulary.update_vocabulary_meaning("baartha", "a ceremony")
        assert updated["meaning"] == "a ceremony"
        assert updated["added_at"] == first["added_at"]


def test_spelling_variants_remain_distinct_and_lookup_is_exact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        _use_temp_database(monkeypatch, Path(temp_dir))
        vocabulary.add_vocabulary_word("bartha", "a function")
        vocabulary.add_vocabulary_word("barthaa", "a different user spelling")
        assert vocabulary.get_vocabulary_word("bartha")["meaning"] == "a function"
        assert vocabulary.get_vocabulary_word("barthaa")["meaning"] == "a different user spelling"
        assert vocabulary.vocabulary_in_text("Naanu bartha hogthini") == {"bartha": "a function"}
        assert vocabulary.vocabulary_in_text("barthaa") == {"barthaa": "a different user spelling"}


def test_search_matches_words_and_meanings(monkeypatch: pytest.MonkeyPatch) -> None:
    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        _use_temp_database(monkeypatch, Path(temp_dir))
        vocabulary.add_vocabulary_word("sakkath", "very impressive")
        assert [row["word"] for row in vocabulary.list_vocabulary("impress")] == ["sakkath"]
        assert [row["word"] for row in vocabulary.list_vocabulary("sakk")] == ["sakkath"]


def test_saved_vocabulary_is_available_in_a_fresh_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        database = _use_temp_database(monkeypatch, Path(temp_dir))
        vocabulary.add_vocabulary_word("sakkath", "very impressive")
        child_env = os.environ.copy()
        child_env["KANGLISHAI_VOCAB_DB"] = str(database)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from nlp.vocabulary import get_vocabulary_word; "
                "print(get_vocabulary_word('SAKKATH')['meaning'])",
            ],
            cwd=Path.cwd(),
            env=child_env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.strip() == "very impressive"


def test_word_validation_and_empty_meaning(monkeypatch: pytest.MonkeyPatch) -> None:
    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        _use_temp_database(monkeypatch, Path(temp_dir))
        with pytest.raises(ValueError):
            vocabulary.add_vocabulary_word("two words", "meaning")
        with pytest.raises(ValueError):
            vocabulary.add_vocabulary_word("word", "   ")


def test_unknown_word_requests_meaning_and_saved_definition_reaches_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chatbot import conversation

    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        _use_temp_database(monkeypatch, Path(temp_dir))
        called = []

        def fake_generate(**kwargs):
            called.append(kwargs)
            return "That sounds like a useful idea.", "gemini/test-model"

        monkeypatch.setattr(conversation, "generate_chat_reply", fake_generate)
        question = "what does blorptastic mean?"
        clarify = conversation.process_chat_turn(question, history=[], provider="gemini")
        assert clarify.clarification_word == "blorptastic"
        assert "What does it mean" in clarify.reply_text
        assert called == []

        vocabulary.add_vocabulary_word("blorptastic", "a small study break")
        answer = conversation.process_chat_turn(question, history=[], provider="gemini")
        assert answer.error_message is None
        assert called[0]["user_message"] == question
        assert "Original User Input: what does blorptastic mean?" in called[0]["system_prompt"]
        assert '"blorptastic": "a small study break"' in called[0]["system_prompt"]


def test_contextual_unknown_word_does_not_trigger_repeated_clarification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chatbot import conversation

    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        _use_temp_database(monkeypatch, Path(temp_dir))
        monkeypatch.setattr(
            conversation,
            "generate_chat_reply",
            lambda **_kwargs: ("That is a useful request.", "gemini/test-model"),
        )
        result = conversation.process_chat_turn(
            "nanage blorptastic beku", history=[], provider="gemini"
        )
        assert result.error_message is None
        assert result.clarification_word is None
        assert "blorptastic" not in result.reply_text.lower()


def test_history_dispute_restore_and_export_import(monkeypatch: pytest.MonkeyPatch) -> None:
    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        _use_temp_database(monkeypatch, Path(temp_dir))
        first = vocabulary.add_vocabulary_word(
            "sakkath", "very impressive", example_sentence="That is sakkath", usage_notes="positive emphasis"
        )
        edited = vocabulary.update_vocabulary_entry("sakkath", "excellent", review_status="verified")
        assert edited["review_status"] == "verified"
        history = vocabulary.list_vocabulary_history("sakkath")
        assert history[0]["action"] == "edited"
        restored = vocabulary.restore_vocabulary_history(history[0]["history_id"])
        assert restored["meaning"] == first["meaning"]
        disputed = vocabulary.report_incorrect_meaning("sakkath", "context differs")
        assert disputed["review_status"] == "disputed"
        exported = vocabulary.export_vocabulary("json")
        assert '"example_sentence": "That is sakkath"' in exported
        other_db = Path(temp_dir) / "imported.sqlite3"
        monkeypatch.setattr(vocabulary, "DB_PATH", other_db)
        assert vocabulary.import_vocabulary(exported, "json")["added"] == 1
        imported = vocabulary.get_vocabulary_word("sakkath")
        assert imported["review_status"] == "user_contributed"
        assert imported["meaning"] == "very impressive"


def test_disputed_vocabulary_requests_context_instead_of_being_trusted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from chatbot import conversation

    with TemporaryDirectory(dir=Path.cwd()) as temp_dir:
        _use_temp_database(monkeypatch, Path(temp_dir))
        vocabulary.add_vocabulary_word("blorptastic", "a random definition")
        vocabulary.report_incorrect_meaning("blorptastic", "uncertain")
        result = conversation.process_chat_turn(
            "nanage blorptastic beku", history=[], provider="gemini"
        )
        assert result.clarification_word is None
