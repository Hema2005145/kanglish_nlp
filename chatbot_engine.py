"""Compatibility facade for older imports of KanglishAI's chatbot engine.

The active Streamlit application uses ``chatbot.conversation`` directly. This
module keeps the original public dataclasses and entry points while delegating
to that same implementation, so it cannot choose stale models or return canned
answers after provider failures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from chatbot.conversation import process_chat_turn
from chatbot.llm_engine import DEFAULT_PROVIDER, get_provider_status
from nlp.analyzer import FullTextAnalysis, analyze_text


@dataclass
class MessageInsights:
    sentence_label: str
    kannada_pct: float
    english_pct: float
    unknown_pct: float
    token_details: List[Dict[str, str]]
    literal_gloss: str
    sentiment_label: str
    sentiment_conf: float
    emotion_label: str
    emotion_conf: float
    toxicity_label: str
    toxicity_conf: float
    normalized_text: str


@dataclass
class ChatbotReply:
    text: str
    backend_used: str
    is_llm_response: bool
    insights: MessageInsights


def _to_legacy_insights(analysis: FullTextAnalysis) -> MessageInsights:
    lang = analysis.language
    return MessageInsights(
        sentence_label=lang.sentence_label,
        kannada_pct=lang.kannada_pct,
        english_pct=lang.english_pct,
        unknown_pct=lang.unknown_pct,
        token_details=lang.token_details,
        literal_gloss=analysis.gloss.literal_gloss,
        sentiment_label=analysis.sentiment.label,
        sentiment_conf=analysis.sentiment.confidence,
        emotion_label=analysis.emotion.label,
        emotion_conf=analysis.emotion.confidence,
        toxicity_label=analysis.toxicity.label,
        toxicity_conf=analysis.toxicity.confidence,
        normalized_text=analysis.normalization.normalized_text,
    )


def analyze_user_message(user_text: str) -> MessageInsights:
    """Run the current local analysis pipeline and retain the legacy result type."""
    return _to_legacy_insights(analyze_text(user_text))


def detect_available_backend(session_keys: Optional[Dict[str, str]] = None) -> str:
    """Report the configured provider; this performs no model or service fallback."""
    if session_keys:
        raise ValueError("Configure provider credentials with .env or Streamlit secrets, not session_keys.")
    status = get_provider_status(DEFAULT_PROVIDER)
    if status.is_ready:
        return f"{status.display_name} ({status.active_model})"
    return f"{status.display_name} (not configured)"


def generate_chat_reply(
    user_text: str,
    history: List[Dict[str, str]],
    response_language: str = "English",
    session_keys: Optional[Dict[str, str]] = None,
) -> ChatbotReply:
    """Generate one response through the configured provider or raise its error."""
    if session_keys:
        raise ValueError("Configure provider credentials with .env or Streamlit secrets, not session_keys.")
    turn = process_chat_turn(
        user_message=user_text,
        history=history,
        response_language=response_language,
    )
    if turn.error_message:
        raise RuntimeError(turn.error_message)
    analysis = turn.analysis or analyze_text(user_text, history=history)
    return ChatbotReply(
        text=turn.reply_text,
        backend_used=turn.model_used,
        is_llm_response=True,
        insights=_to_legacy_insights(analysis),
    )
