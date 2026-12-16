"""
tests/test_kanglish_ai.py
-------------------------
Regression and verification suite for KanglishAI covering Kanglish
normalization, phrase-level interpretation, incomplete/ambiguous uncertainty,
real-time anti-hallucination guardrails, user corrections, NLP modules,
evaluation metrics, Ollama availability handling, and bilingual chat flow.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chatbot.conversation import (
    detect_realtime_query,
    detect_user_correction,
    process_chat_turn,
    validate_response_grounding,
    validate_response_language,
)
from chatbot.llm_engine import OllamaStatus, get_ollama_status
from evaluation.metrics import build_model_comparison_table, load_all_model_metrics
from nlp.analyzer import analyze_text
from nlp.normalization import normalize_kanglish
from nlp.phrase_interpreter import interpret_kanglish_phrase


def test_normalization_variations() -> None:
    res = normalize_kanglish("Nange Python thumbaaaa gothilla, aadre agide!")
    assert res.original_text == "Nange Python thumbaaaa gothilla, aadre agide!"
    assert "nanage" in res.normalized_text
    assert "tumba" in res.normalized_text
    assert "gottilla" in res.normalized_text
    assert res.was_modified is True


def test_phrase_interpretation_regression_cases() -> None:
    expected_cases = {
        "nale college is there": "Is there college tomorrow?",
        "nale college ideya?": "Is there college tomorrow?",
        "nale college ide": "There is college tomorrow.",
        "nale horgade hogona": "Let's go out tomorrow.",
        "nale weather hege irutte": "How will the weather be tomorrow?",
        "nange gothilla": "I don't know.",
        "en madthidiya": "What are you doing?",
        "oota aitha": "Have you eaten?",
        "nale barthiya": "Will you come tomorrow?",
        "chennagide": "It is good.",
    }
    for kanglish_input, expected_meaning in expected_cases.items():
        pi = interpret_kanglish_phrase(kanglish_input)
        assert pi.original_text == kanglish_input
        assert pi.contextual_meaning == expected_meaning, (
            f"For {kanglish_input!r}, expected {expected_meaning!r}, got {pi.contextual_meaning!r}"
        )
        assert pi.confidence == "high"


def test_requested_kanglish_examples_have_whole_sentence_meanings() -> None:
    cases = {
        "nale horgade hogona": "Let's go out tomorrow.",
        "nanage coffee beku": "I want coffee.",
        "oota aytha?": "Have you eaten?",
        "ivattu college ideya?": "Is there college today?",
        "neenu elli idiya?": "Where are you?",
        "Nanage machine learning explain madi": "Please explain machine learning to me.",
    }
    for sentence, expected in cases.items():
        result = interpret_kanglish_phrase(sentence)
        assert result.contextual_meaning == expected, (sentence, result)
        assert result.confidence == "high"


def test_fifty_compositional_kanglish_examples() -> None:
    """Manually checked sentence/meaning pairs exercise reusable sentence frames."""
    cases = []
    times = [("nale", "tomorrow"), ("ivattu", "today"), ("ninne", "yesterday")]
    destinations = [("horage", "out"), ("olage", "inside"), ("manege", "home")]
    for time_word, time_meaning in times:
        for destination, place_meaning in destinations:
            cases.append((
                f"{time_word} {destination} hogona",
                f"Let's go {place_meaning} {time_meaning}.",
            ))

    for time_word, time_meaning in times:
        for topic in ("college", "class", "office", "meeting", "exam"):
            cases.append((f"{time_word} {topic} ideya?", f"Is there {topic} {time_meaning}?"))

    for obj in ("coffee", "tea", "water", "food", "help", "Python", "book", "time"):
        cases.append((f"nanage {obj} beku", f"I want {obj.lower()}."))

    for topic in ("machine learning", "Python", "math", "Kannada", "this chapter", "the answer", "the process", "AI"):
        cases.append((f"nanage {topic} explain madi", f"Please explain {topic.lower()} to me."))

    for topic in ("weather", "class", "meeting", "exam", "college", "party", "work", "bus"):
        cases.append((f"{topic} ide", f"There is {topic}."))

    cases.extend([
        ("hegide", "How is it?"),
        ("hegiddiya", "How are you?"),
        ("nanage gottilla", "I don't know."),
        ("yaake", "Why?"),
    ])

    assert len(cases) == 52
    for sentence, expected in cases:
        actual = interpret_kanglish_phrase(sentence)
        assert actual.contextual_meaning == expected, (sentence, expected, actual)


def test_incomplete_and_ambiguous_inputs_do_not_invent_meanings() -> None:
    for ambiguous in ("nale", "horgade", "blorptastic xyzzy"):
        pi = interpret_kanglish_phrase(ambiguous)
        assert pi.confidence == "uncertain", f"Expected uncertain for {ambiguous!r}, got {pi.confidence}"
        assert pi.contextual_meaning is None, f"Should not invent meaning for {ambiguous!r}"
        assert pi.uncertainty_note is not None


def test_realtime_weather_guardrail() -> None:
    assert detect_realtime_query("nale weather hege irutte") is True
    assert detect_realtime_query("nale horgade hogona") is False


def test_nlp_pipeline_english_kanglish_unicode() -> None:
    a1 = analyze_text("Nange Python kalibeku")
    assert a1.language.sentence_label == "Kannada-English Code-Mixed"
    assert a1.phrase_interpretation.contextual_meaning == "I want to learn python."
    assert a1.sentiment.label in {"Positive", "Negative", "Neutral"}
    assert 0.0 <= a1.sentiment.confidence <= 1.0
    assert a1.emotion.label in {"Happiness", "Sadness", "Anger", "Fear", "Excitement", "Neutral"}
    assert a1.toxicity.label in {
        "Non-toxic language",
        "Offensive language",
        "Abusive language",
        "Toxic language",
    }

    a2 = analyze_text("ಈ ಸಿನಿಮಾ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ")
    assert "Kannada" in a2.language.sentence_label
    assert a2.language.kannada_script_count >= 4

    a3 = analyze_text("Machine learning is very interesting")
    assert a3.language.sentence_label == "English"


def test_model_evaluation_loading() -> None:
    all_m = load_all_model_metrics()
    assert "Sentiment Analysis" in all_m
    assert "Toxicity Detection" in all_m
    assert "Emotion Detection" in all_m
    df = build_model_comparison_table(all_m)
    assert len(df) == 3
    assert set(["Task", "Accuracy", "Macro F1"]).issubset(df.columns)


def test_accuracy_confidence_interval_is_reported() -> None:
    from evaluation.metrics import compute_evaluation_metrics

    metrics = compute_evaluation_metrics(
        ["Positive"] * 8 + ["Negative"] * 2,
        ["Positive"] * 7 + ["Negative"] * 3,
        labels=["Positive", "Negative"],
    )
    assert "accuracy_95ci" in metrics
    lower, upper = metrics["accuracy_95ci"]
    assert 0.0 <= lower <= upper <= 1.0


def test_native_speaker_review_update(tmp_path) -> None:
    from evaluation.native_review import update_review_row, validate_review_csv

    path = tmp_path / "human.csv"
    path.write_text(
        "original_message,expected_meaning,native_speaker_review_status,reviewer,review_notes\n"
        "Nange Python kalibeku,I want to learn Python,needs_native_speaker_review,,\n",
        encoding="utf-8",
    )

    result = update_review_row(
        path,
        0,
        reviewer="KS",
        status="reviewed",
        review_notes="Natural and clear",
        corrections={"expected_meaning": "I want to learn Python"},
    )

    assert result["reviewed"] == 1
    assert result["pending"] == 0
    assert validate_review_csv(path)["reviewed"] == 1


def test_missing_ollama_graceful_handling() -> None:
    status = get_ollama_status()
    assert isinstance(status, OllamaStatus)
    if not status.is_ready:
        turn = process_chat_turn("nale horgade hogona", history=[], response_language="English", provider="ollama")
        assert turn.error_message is not None
        assert "Ollama" in turn.error_message


def test_user_correction_weather_and_bilingual_modes() -> None:
    assert detect_user_correction(
        "No, it means let's go out tomorrow.",
        history=[{"role": "user", "content": "nale horgade hogona"}],
    ) is True

    ready_status = OllamaStatus(
        is_installed=True,
        is_running=True,
        available_models=["gemma3:4b"],
        active_model="gemma3:4b",
        is_ready=True,
        status_message="Ollama ready (gemma3:4b)",
        setup_instructions="",
    )

    class _FakeClient:
        def __init__(self, host: str):
            self.host = host

        def chat(self, model: str, messages: list, options: dict):
            user_msg = messages[-1]["content"]
            sys_msg = messages[0]["content"]
            assert "NEVER fabricate real-time facts" in sys_msg
            assert "NEVER invent word meanings" in sys_msg
            if "weather" in user_msg.lower():
                assert "REAL-TIME / LIVE DATA LIMITATION" in sys_msg
                return {"message": {"content": "I don't have access to live weather data or forecasts."}}
            if "No, it means" in user_msg:
                assert "USER CORRECTION DETECTED" in sys_msg
                return {"message": {"content": "Got it, thank you for the correction! Let's go out tomorrow."}}
            if "Kannada Unicode script (ಕನ್ನಡ)" in sys_msg:
                return {"message": {"content": "ಖಂಡಿತ! ನಾಳೆ ಹೊರಗೆ ಹೋಗೋಣ."}}
            return {"message": {"content": "Sure, let's plan to go out tomorrow!"}}

    with patch("chatbot.llm_engine.get_ollama_status", return_value=ready_status), patch(
        "ollama.Client", _FakeClient
    ):
        # Weather query triggers real-time guardrail
        tw = process_chat_turn("nale weather hege irutte", history=[], response_language="English", provider="ollama")
        assert tw.error_message is None
        assert tw.is_realtime_query is True
        assert "live weather" in tw.reply_text.lower()

        # English response mode
        t1 = process_chat_turn("nale horgade hogona", history=[], response_language="English", provider="ollama")
        assert t1.error_message is None
        assert "tomorrow" in t1.reply_text.lower()

        # Kannada response mode
        t2 = process_chat_turn("nale horgade hogona", history=[], response_language="Kannada", provider="ollama")
        assert t2.error_message is None
        assert any("\u0C80" <= ch <= "\u0CFF" for ch in t2.reply_text)

        # User correction turn
        hist = [
            {"role": "user", "content": "nale horgade hogona"},
            {"role": "assistant", "content": "Previous incorrect reply"},
        ]
        t3 = process_chat_turn(
            "No, it means let's go out tomorrow.",
            history=hist,
            response_language="English",
            provider="ollama",
        )
        assert t3.is_user_correction is True
        assert t3.error_message is None


def test_language_validation_and_retry_enforcement() -> None:
    ok_kn, _ = validate_response_language("ಹೌದು, ನಾಳೆ ಕಾಲೇಜು ಇದೆ.", "Kannada")
    assert ok_kn is True
    bad_kn, _ = validate_response_language("Yes, there is college tomorrow.", "Kannada")
    assert bad_kn is False
    ok_en, _ = validate_response_language("Yes, there is college tomorrow.", "English")
    assert ok_en is True
    bad_en, _ = validate_response_language("ಹೌದು, ನಾಳೆ ಕಾಲೇಜು ಇದೆ.", "English")
    assert bad_en is False

    ready_status = OllamaStatus(
        is_installed=True,
        is_running=True,
        available_models=["gemma3:4b"],
        active_model="gemma3:4b",
        is_ready=True,
        status_message="Ollama ready (gemma3:4b)",
        setup_instructions="",
    )

    class _RetryLanguageClient:
        calls = 0

        def __init__(self, host: str):
            self.host = host

        def chat(self, model: str, messages: list, options: dict):
            _RetryLanguageClient.calls += 1
            # First attempt in Kannada mode wrongly returns English; retry returns Kannada Unicode
            if _RetryLanguageClient.calls == 1:
                return {"message": {"content": "Yes, there is college tomorrow."}}
            assert any("NOT in Kannada Unicode script" in m.get("content", "") for m in messages)
            return {"message": {"content": "ನಾಳೆ ಕಾಲೇಜು ಇದೆಯಾ ಎಂದು ಕೇಳುತ್ತಿದ್ದೀರಾ? ದಯವಿಟ್ಟು ಖಚಿತಪಡಿಸಿ."}}

    with patch("chatbot.llm_engine.get_ollama_status", return_value=ready_status), patch(
        "ollama.Client", _RetryLanguageClient
    ):
        res = process_chat_turn("nale college is there", history=[], response_language="Kannada", provider="ollama")
        assert res.error_message is None
        assert res.language_validated is True
        assert res.retries_used == 1
        assert any("\u0C80" <= ch <= "\u0CFF" for ch in res.reply_text)


def test_anti_hallucination_college_and_unknown_terms() -> None:
    # 1. Grounding validator catches 'Nale College, Hassan'
    a_college = analyze_text("nale college is there")
    ok, _ = validate_response_grounding(
        "Nale College, Hassan is a well-known institution.",
        "nale college is there",
        [],
        a_college,
    )
    assert ok is False

    # 2. Grounding validator catches fabricated ML definition for unknown word
    a_unk = analyze_text("what is glorbix?")
    ok_unk, _ = validate_response_grounding(
        "Glorbix is a machine learning sentiment analysis technique used in NLP.",
        "what is glorbix?",
        [],
        a_unk,
    )
    assert ok_unk is False

    ready_status = OllamaStatus(
        is_installed=True,
        is_running=True,
        available_models=["gemma3:4b"],
        active_model="gemma3:4b",
        is_ready=True,
        status_message="Ollama ready (gemma3:4b)",
        setup_instructions="",
    )

    class _HallucinatingClient:
        def __init__(self, host: str):
            self.host = host

        def chat(self, model: str, messages: list, options: dict):
            user_msg = messages[-1]["content"]
            if "glorbix" in user_msg.lower() or "CRITICAL:" in user_msg:
                return {"message": {"content": "Glorbix is a machine learning sentiment analysis technique."}}
            return {"message": {"content": "Nale College, Hassan is open tomorrow."}}

    with patch("chatbot.llm_engine.get_ollama_status", return_value=ready_status), patch(
        "ollama.Client", _HallucinatingClient
    ):
        t_college = process_chat_turn("nale college is there", history=[], response_language="English", provider="ollama")
        assert "nale college" not in t_college.reply_text.lower()
        assert "hassan" not in t_college.reply_text.lower()

        t_unk = process_chat_turn("what is glorbix?", history=[], response_language="English", provider="ollama")
        assert "machine learning" not in t_unk.reply_text.lower()
        assert (
            "clarify" in t_unk.reply_text.lower()
            or "not familiar" in t_unk.reply_text.lower()
            or "what does it mean" in t_unk.reply_text.lower()
        )


def test_followup_conversation_history_context() -> None:
    history = [
        {"role": "user", "content": "nale college is there"},
        {"role": "assistant", "content": "Are you asking whether there is college tomorrow?"},
    ]
    pi = interpret_kanglish_phrase("yaake?", history=history)
    assert pi.matched_rule == "Conversation history follow-up"
    assert pi.contextual_meaning is not None
    assert "nale college is there" in pi.contextual_meaning


if __name__ == "__main__":
    test_normalization_variations()
    test_phrase_interpretation_regression_cases()
    test_incomplete_and_ambiguous_inputs_do_not_invent_meanings()
    test_realtime_weather_guardrail()
    test_nlp_pipeline_english_kanglish_unicode()
    test_model_evaluation_loading()
    test_missing_ollama_graceful_handling()
    test_user_correction_weather_and_bilingual_modes()
    test_language_validation_and_retry_enforcement()
    test_anti_hallucination_college_and_unknown_terms()
    test_followup_conversation_history_context()
    print("ALL REGRESSION TESTS PASSED!")
