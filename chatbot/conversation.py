"""
chatbot/conversation.py
-----------------------
Conversation orchestrator for KanglishAI.
Preserves the original user input for the conversational LLM while running
NLP analysis (normalization, phrase interpretation, language ID, sentiment,
emotion, toxicity) for Message Insights and LLM context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from chatbot.llm_engine import DEFAULT_PROVIDER, PRIMARY_MODEL, generate_chat_reply
from chatbot.prompts import build_kanglish_system_prompt
from nlp.analyzer import FullTextAnalysis, analyze_text
from nlp.vocabulary import vocabulary_entries_in_text

CORRECTION_CUE_RE = re.compile(
    r"\b(no[,\s]+it means|actually it means|that means|wrong|incorrect|not that|"
    r"correction|adara artha|alla[,\s]|i meant|meaning is)\b",
    re.IGNORECASE,
)

REALTIME_QUERY_RE = re.compile(
    r"\b(weather|forecast|temperature|rain|raining|climate|humidity|"
    r"male baruttha|male barutte|bisilu|news|samachara|stock price|gold price|"
    r"bitcoin|score|live score|cricket score|traffic now)\b",
    re.IGNORECASE,
)


@dataclass
class ChatTurnResult:
    reply_text: str
    model_used: str
    analysis: Optional[FullTextAnalysis]
    is_user_correction: bool = False
    is_realtime_query: bool = False
    language_validated: bool = True
    retries_used: int = 0
    error_message: Optional[str] = None
    clarification_word: Optional[str] = None


def detect_user_correction(user_message: str, history: List[Dict[str, str]]) -> bool:
    """Return True if the user appears to be correcting a prior interpretation."""
    if not history:
        return False
    return bool(CORRECTION_CUE_RE.search(user_message))


def detect_realtime_query(user_message: str) -> bool:
    """Return True if the user is asking for live weather, news, prices, or real-time data."""
    return bool(REALTIME_QUERY_RE.search(user_message))


_INVENTED_ENTITY_RE = re.compile(
    r"(?:\b(?:nale|nala|horgade|horage|ivattu|ninne|belagge|sanje|rathri|nanage|nange|yenu|en)\s+"
    r"(?:college|university|institute|school|academy|hospital|city|town|village)\b|"
    r"\b(?:college|university|institute|school)\s+(?:called|named)\s+['\"]?"
    r"(?:nale|nala|horgade|horage|ivattu|ninne|belagge|sanje|rathri)['\"]?)",
    re.IGNORECASE,
)

_UNPROMPTED_LOCATIONS = (
    "hassan", "mysore", "mysuru", "mangalore", "mangaluru", "tumkur", "tumakuru",
    "mandya", "shimoga", "shivamogga", "hubli", "hubballi", "dharwad", "belgaum",
    "belagavi", "udupi", "davangere", "chitradurga",
)

_DEFINITION_ASSERTION_RE = re.compile(
    r"\b(is a|is an|refers to|stands for|machine learning|sentiment analysis technique|"
    r"deep learning|neural network|algorithm|framework)\b",
    re.IGNORECASE,
)

_UNCERTAINTY_CUES = (
    "don't know", "do not know", "not sure", "not familiar", "unknown", "unclear",
    "clarify", "what you mean", "what it means", "explain what", "cannot define",
    "ಗೊತ್ತಿಲ್ಲ", "ತಿಳಿದಿಲ್ಲ", "ಸ್ಪಷ್ಟವಾಗಿಲ್ಲ", "ದಯವಿಟ್ಟು", "ಅರ್ಥವಾಗಲಿಲ್ಲ",
)


def validate_response_language(reply_text: str, response_language: str) -> tuple[bool, str]:
    """
    Verify that the generated reply matches the requested response_language
    ('Kannada' -> Kannada Unicode script, 'English' -> English/Latin script).
    """
    if not reply_text or not reply_text.strip():
        return False, "Empty response."

    kannada_chars = sum(1 for ch in reply_text if "\u0C80" <= ch <= "\u0CFF")
    latin_chars = sum(1 for ch in reply_text if "a" <= ch.lower() <= "z")

    if response_language == "Kannada":
        if kannada_chars < 4:
            return False, "Response lacks Kannada Unicode script."
        total_alpha = kannada_chars + latin_chars
        if total_alpha > 0 and (kannada_chars / total_alpha) < 0.35:
            return False, "Response contains too much English text for Kannada mode."
        return True, "OK"

    # English mode
    if latin_chars < 2:
        return False, "Response lacks English text."
    if kannada_chars > latin_chars:
        return False, "Response is predominantly in Kannada script instead of English."
    return True, "OK"


def validate_response_grounding(
    reply_text: str,
    user_message: str,
    history: List[Dict[str, str]],
    analysis: Optional[FullTextAnalysis],
    trusted_vocabulary: Optional[Dict[str, str]] = None,
) -> tuple[bool, str]:
    """
    Detect obvious entity/place inventions (e.g., 'Nale College, Hassan') or
    fabricated definitions for unrecognized tokens.
    """
    combined_input_context = " ".join(
        [user_message] + [m.get("content", "") for m in history if m.get("content")]
    ).lower()

    if _INVENTED_ENTITY_RE.search(reply_text):
        return False, "Reply appears to invent an institution or place from a Kanglish word."

    reply_low = reply_text.lower()
    if "college" in reply_low or "located in" in reply_low or "situated in" in reply_low:
        for loc in _UNPROMPTED_LOCATIONS:
            if loc in reply_low and loc not in combined_input_context:
                return False, f"Reply mentions unprompted location '{loc}' not present in input."

    if analysis is not None and analysis.phrase_interpretation.unrecognized_tokens:
        word_count = len(analysis.language.token_details)
        unknown_count = len({
            token.casefold()
            for token in analysis.phrase_interpretation.unrecognized_tokens
        })
        unknown_ratio = unknown_count / max(1, word_count)
        if (
            word_count > 2
            and unknown_ratio < 0.6
            and not CLARIFICATION_QUERY_RE.search(user_message)
        ):
            return True, "OK"
        trusted_words = trusted_vocabulary or {}
        novel_unknowns = [
            tok.lower()
            for tok in analysis.phrase_interpretation.unrecognized_tokens
            if tok.casefold() not in trusted_words
            if tok.lower() not in " ".join(m.get("content", "") for m in history).lower()
        ]
        if novel_unknowns:
            has_uncertainty = any(cue in reply_low for cue in _UNCERTAINTY_CUES)
            if not has_uncertainty and _DEFINITION_ASSERTION_RE.search(reply_text):
                return False, "Reply appears to fabricate a definition for an unrecognized term."

    return True, "OK"


def _build_uncertainty_fallback(
    response_language: str,
    unrecognized_tokens: List[str],
) -> str:
    tokens_str = ", ".join(unrecognized_tokens)
    if response_language == "Kannada":
        if tokens_str:
            return (
                f"ಕ್ಷಮಿಸಿ, \"{tokens_str}\" ಪದದ ಅರ್ಥ ನನಗೆ ಸ್ಪಷ್ಟವಾಗಿಲ್ಲ. "
                "ದಯವಿಟ್ಟು ಇದರ ಅರ್ಥವನ್ನು ಅಥವಾ ಸಂದರ್ಭವನ್ನು ಸ್ವಲ್ಪ ವಿವರಿಸಿ ಹೇಳಬಹುದೇ?"
            )
        return "ಕ್ಷಮಿಸಿ, ನಿಮ್ಮ ವಾಕ್ಯದ ಅರ್ಥ ನನಗೆ ಸಂಪೂರ್ಣವಾಗಿ ಸ್ಪಷ್ಟವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಸ್ವಲ್ಪ ವಿವರಿಸಿ ಹೇಳಬಹುದೇ?"
    if tokens_str:
        return (
            f"I'm not familiar with the term(s) \"{tokens_str}\", so I don't want to guess. "
            "Could you clarify what you mean?"
        )
    return "I'm not completely sure what you mean here. Could you clarify a bit more?"


CLARIFICATION_QUERY_RE = re.compile(
    r"\b(what(?:'s| is| does)|meaning of|what does .* mean|"
    r"(?:enna|entha|yenu).*(?:artha|meaning)|artha yenu)\b",
    re.IGNORECASE,
)


def should_request_unknown_clarification(
    user_message: str,
    analysis: Optional[FullTextAnalysis],
) -> Optional[str]:
    """Request vocabulary clarification only when the message itself is ambiguous."""
    if analysis is None:
        return None

    saved_words = {
        entry["word"].casefold()
        for entry in vocabulary_entries_in_text(user_message)
    }
    unresolved = [
        word
        for word in analysis.phrase_interpretation.unrecognized_tokens
        if word.casefold() not in saved_words
    ]
    unresolved_words = list(dict.fromkeys(word.casefold() for word in unresolved))
    if not unresolved_words:
        return None

    if CLARIFICATION_QUERY_RE.search(user_message):
        return unresolved_words[0]

    word_count = len(analysis.language.token_details)
    unknown_count = len(unresolved_words)
    unknown_ratio = unknown_count / max(1, word_count)

    if word_count <= 2 or (unknown_ratio >= 0.6 and word_count <= 5):
        return unresolved_words[0]
    return None


def process_chat_turn(
    user_message: str,
    history: List[Dict[str, str]],
    response_language: str = "English",
    preferred_model: Optional[str] = None,
    provider: Optional[str] = None,
) -> ChatTurnResult:
    """
    Process a single user message:
    1. Validate non-empty input.
    2. Run NLP analysis (keeping original_text intact and using history for follow-ups).
    3. Detect user corrections and real-time data queries.
    4. Generate conversational response from the configured provider using the ORIGINAL
       user message and recent conversation history.
    5. Enforce selected-language output and anti-hallucination grounding with retries.
    """
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("Message cannot be empty.")

    analysis: Optional[FullTextAnalysis] = None
    try:
        analysis = analyze_text(user_message, history=history)
    except Exception:
        analysis = None

    vocabulary_entries = vocabulary_entries_in_text(user_message)
    saved_vocabulary = {
        entry["word"]: entry["meaning"] for entry in vocabulary_entries
        if entry.get("review_status") != "disputed"
    }
    clarification_word = should_request_unknown_clarification(user_message, analysis)
    if clarification_word:
        return ChatTurnResult(
            reply_text=(
                f'I do not know what "{clarification_word}" means here. What does it mean in this sentence? '
                "Reply with its meaning and I will save it to the local vocabulary."
            ),
            model_used="Vocabulary clarification",
            analysis=analysis,
            clarification_word=clarification_word,
        )

    is_correction = detect_user_correction(user_message, history)
    is_realtime = detect_realtime_query(user_message)
    system_prompt = build_kanglish_system_prompt(
        response_language=response_language,
        analysis=analysis,
        is_user_correction=is_correction,
        is_realtime_query=is_realtime,
        user_vocabulary=saved_vocabulary,
        vocabulary_entries=vocabulary_entries,
    )

    active_provider = (provider or DEFAULT_PROVIDER).strip().lower()
    active_preferred_model = preferred_model or PRIMARY_MODEL
    extra_messages: List[Dict[str, str]] = []
    max_retries = 2
    retries_used = 0
    last_reply = ""
    model_used = active_preferred_model

    for attempt in range(max_retries + 1):
        try:
            reply_text, model_used = generate_chat_reply(
                system_prompt=system_prompt,
                history=history,
                user_message=user_message,  # Always preserve original input
                provider=active_provider,
                preferred_model=active_preferred_model,
                extra_messages=extra_messages if extra_messages else None,
                temperature=0.4 if attempt == 0 else 0.2,
            )
        except RuntimeError as exc:
            return ChatTurnResult(
                reply_text="",
                model_used=active_preferred_model,
                analysis=analysis,
                is_user_correction=is_correction,
                is_realtime_query=is_realtime,
                language_validated=False,
                retries_used=retries_used,
                error_message=str(exc),
            )

        last_reply = reply_text
        lang_ok, lang_reason = validate_response_language(reply_text, response_language)
        grounding_ok, grounding_reason = validate_response_grounding(
            reply_text, user_message, history, analysis, saved_vocabulary
        )

        if lang_ok and grounding_ok:
            return ChatTurnResult(
                reply_text=reply_text,
                model_used=model_used,
                analysis=analysis,
                is_user_correction=is_correction,
                is_realtime_query=is_realtime,
                language_validated=True,
                retries_used=retries_used,
                error_message=None,
            )

        if attempt < max_retries:
            retries_used += 1
            extra_messages.append({"role": "assistant", "content": reply_text})
            correction_parts: List[str] = []
            if not lang_ok:
                if response_language == "Kannada":
                    correction_parts.append(
                        "CRITICAL: Your previous reply was NOT in Kannada Unicode script. "
                        "Rewrite the entire response in natural, fluent Kannada using Kannada Unicode script (ಕನ್ನಡ). "
                        "Do NOT write English paragraphs."
                    )
                else:
                    correction_parts.append(
                        "CRITICAL: Rewrite your response in clear, natural English."
                    )
            if not grounding_ok:
                correction_parts.append(
                    f"CRITICAL: {grounding_reason} Do NOT invent colleges, places, facts, or definitions. "
                    "Use only the actual meaning or ask the user to clarify."
                )
            extra_messages.append({"role": "user", "content": " ".join(correction_parts)})

    # If grounding still failed after retries on unknown tokens, return safe uncertainty fallback
    grounding_ok, _ = validate_response_grounding(
        last_reply, user_message, history, analysis, saved_vocabulary
    )
    lang_ok, _ = validate_response_language(last_reply, response_language)
    if not grounding_ok:
        unk = analysis.phrase_interpretation.unrecognized_tokens if analysis else []
        fallback = _build_uncertainty_fallback(response_language, unk)
        return ChatTurnResult(
            reply_text=fallback,
            model_used=model_used,
            analysis=analysis,
            is_user_correction=is_correction,
            is_realtime_query=is_realtime,
            language_validated=True,
            retries_used=retries_used,
            error_message=None,
        )

    return ChatTurnResult(
        reply_text=last_reply,
        model_used=model_used,
        analysis=analysis,
        is_user_correction=is_correction,
        is_realtime_query=is_realtime,
        language_validated=lang_ok,
        retries_used=retries_used,
        error_message=None,
    )
