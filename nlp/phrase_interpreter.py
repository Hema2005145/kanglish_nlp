"""
nlp/phrase_interpreter.py
-------------------------
Phrase-level and sentence-structure Kanglish (Romanized Kannada + English)
interpretation module.

Design principles:
- Interprets complete phrases, expressions, and Kannada SOV clause patterns
  rather than translating individual words independently.
- Uses a configurable dictionary of common Romanized Kannada expressions and
  compositional structural patterns.
- Makes uncertainty explicit: reports confidence ('high', 'medium', 'uncertain')
  and lists any unrecognized words instead of inventing meanings.
- Never replaces the user's original input; provides structured context for
  the conversational LLM and Text Intelligence UI.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from language_detection import detect_languages
from nlp.normalization import NormalizationResult, normalize_kanglish

# Configurable dictionary of complete Kanglish conversational phrases & expressions
# Keys are normalized lowercase strings (punctuation stripped).
KANGLISH_PHRASE_DICT: Dict[str, str] = {
    "nale horage hogona": "Let's go out tomorrow.",
    "nale weather hege irutte": "How will the weather be tomorrow?",
    "nale barthiya": "Will you come tomorrow?",
    "nanage gottilla": "I don't know.",
    "yenu madthiddiya": "What are you doing?",
    "chennagide": "It is good.",
    "oota aaytha": "Have you eaten?",
    "hegide": "How is it?",
    "hegiddiya": "How are you?",
    "chennagiddini": "I am doing well.",
    "tumba chennagide": "It is very good.",
    "tumba khushi agide": "I am very happy.",
    "tumba bejar aaythu": "I felt very sad / upset.",
    "nanage gothilla": "I don't know.",
    "nanage gottide": "I know.",
    "yenu samachara": "What's the news? / How are things?",
    "ellaru hegiddare": "How is everyone?",
    "naanu barthini": "I will come.",
    "nanage artha aglilla": "I didn't understand.",
    "nanage artha aaythu": "I understood.",
    "illa": "No / not there.",
    "houdu": "Yes.",
    "yaake": "Why?",
    "matte": "And then? / What else?",
}

# Compositional sentence-structure patterns on normalized text:
# (regex_pattern, formatter_fn_or_template)
_TIME_WORDS: Dict[str, str] = {
    "nale": "tomorrow",
    "ivattu": "today",
    "ninne": "yesterday",
    "belagge": "in the morning",
    "sanje": "in the evening",
    "rathri": "tonight",
}

_PLACE_DIRECTION_WORDS: Dict[str, str] = {
    "horage": "out",
    "olage": "inside",
    "manege": "home",
    "college ge": "to college",
    "office ge": "to the office",
    "oorige": "to hometown",
}


@dataclass
class PhraseInterpretation:
    original_text: str
    normalized_text: str
    contextual_meaning: Optional[str]
    confidence: str  # "high", "medium", "uncertain"
    matched_rule: str
    unrecognized_tokens: List[str]
    uncertainty_note: Optional[str]


def _strip_punct(text: str) -> str:
    return re.sub(r"[!?.,;:]+", "", text).strip().lower()


def _try_structural_patterns(norm_clean: str) -> Optional[Tuple[str, str]]:
    """Match common Kannada SOV / conversational clause structures."""
    # Pattern 1: [time] [place/direction] hogona -> "Let's go [place] [time]."
    m = re.fullmatch(
        r"(?:(nale|ivattu|ninne|belagge|sanje|rathri)\s+)?"
        r"(horage|olage|manege|college ge|office ge|oorige)\s+hogona",
        norm_clean,
    )
    if m:
        time_part = _TIME_WORDS.get(m.group(1), "") if m.group(1) else ""
        place_part = _PLACE_DIRECTION_WORDS[m.group(2)]
        sentence = f"Let's go {place_part}" + (f" {time_part}" if time_part else "") + "."
        return sentence, "Compositional SOV suggestion pattern ([time] + [place] + hogona)"

    # Common existential, location, and desire clauses, composed around their
    # grammatical frame so unseen topics such as "coffee" are not memorized.
    m = re.fullmatch(r"nanage\s+([a-z][a-z\s]{0,40}?)\s+beku", norm_clean)
    if m:
        return f"I want {m.group(1).strip()}.", "Compositional desire pattern (nanage + [object] + beku)"

    m = re.fullmatch(r"(?:neenu|ninu)\s+(?:elli|yelli)\s+(?:idiya|idya|iddiya)", norm_clean)
    if m:
        return "Where are you?", "Compositional location question (you + where + are)"

    # Pattern 2: [time] [place]? barthiya -> "Will you come [place] [time]?"
    m = re.fullmatch(
        r"(?:(nale|ivattu|belagge|sanje|rathri)\s+)?"
        r"(?:(horage|manege|college ge|office ge|oorige|illi)\s+)?barthiya",
        norm_clean,
    )
    if m:
        time_part = _TIME_WORDS.get(m.group(1), "") if m.group(1) else ""
        place_part = _PLACE_DIRECTION_WORDS.get(m.group(2), "") if m.group(2) else ""
        parts = ["Will you come"]
        if place_part:
            parts.append(place_part)
        if time_part:
            parts.append(time_part)
        return " ".join(parts) + "?", "Compositional question pattern ([time] + barthiya)"

    # Pattern 3: [subject] [topic] kalibeku -> "[Subject] wants/needs to learn [topic]."
    m = re.fullmatch(r"(nanage|naanu)\s+(.+?)\s+kalibeku", norm_clean)
    if m:
        topic = m.group(2)
        return (
            f"I want to learn {topic}.",
            "Compositional desire pattern (nanage/naanu + [topic] + kalibeku)",
        )

    # Pattern 4: [subject] [topic] explain madi -> "Please explain [topic] to me."
    m = re.fullmatch(r"(?:(nanage)\s+)?(.+?)\s+explain madi", norm_clean)
    if m:
        topic = m.group(2)
        return (
            f"Please explain {topic} to me." if m.group(1) else f"Please explain {topic}.",
            "Code-mixed request pattern ([topic] + explain madi)",
        )

    # Pattern 5: [time]? [topic] hege irutte -> "How will the [topic] be [time]?"
    m = re.fullmatch(
        r"(?:(nale|ivattu|belagge|sanje|rathri)\s+)?([a-z]+)\s+hege irutte",
        norm_clean,
    )
    if m:
        time_part = _TIME_WORDS.get(m.group(1), "") if m.group(1) else ""
        topic = m.group(2)
        sentence = f"How will the {topic} be" + (f" {time_part}" if time_part else "") + "?"
        return sentence, "Compositional future-state question ([time] + [topic] + hege irutte)"

    # Pattern 6: [time]? [topic] (ideya|is there) -> "Is there [topic] [time]?"
    m = re.fullmatch(
        r"(?:(nale|ivattu|ninne|belagge|sanje|rathri)\s+)?([a-z][a-z\s]{1,40}?)\s+(?:ideya|is there)",
        norm_clean,
    )
    if m:
        time_part = _TIME_WORDS.get(m.group(1), "") if m.group(1) else ""
        topic = m.group(2).strip()
        sentence = f"Is there {topic}" + (f" {time_part}" if time_part else "") + "?"
        return sentence, "Compositional existential question ([time] + [topic] + ideya/is there)"

    # Pattern 7: [time]? [topic] ide -> "There is [topic] [time]."
    m = re.fullmatch(
        r"(?:(nale|ivattu|ninne|belagge|sanje|rathri)\s+)?([a-z][a-z\s]{1,40}?)\s+ide",
        norm_clean,
    )
    if m:
        time_part = _TIME_WORDS.get(m.group(1), "") if m.group(1) else ""
        topic = m.group(2).strip()
        sentence = f"There is {topic}" + (f" {time_part}" if time_part else "") + "."
        return sentence, "Compositional existential statement ([time] + [topic] + ide)"

    # Pattern 8: [time]? [topic] illa -> "There is no [topic] [time]."
    m = re.fullmatch(
        r"(?:(nale|ivattu|ninne|belagge|sanje|rathri)\s+)?([a-z][a-z\s]{1,40}?)\s+illa",
        norm_clean,
    )
    if m:
        time_part = _TIME_WORDS.get(m.group(1), "") if m.group(1) else ""
        topic = m.group(2).strip()
        sentence = f"There is no {topic}" + (f" {time_part}" if time_part else "") + "."
        return sentence, "Compositional negative existential ([time] + [topic] + illa)"

    # Pattern 9: [time]? [topic] hegide -> "How is [topic] [time]?"
    m = re.fullmatch(
        r"(?:(nale|ivattu|ninne|belagge|sanje|rathri)\s+)?([a-z][a-z\s]{1,40}?)\s+hegide",
        norm_clean,
    )
    if m:
        time_part = _TIME_WORDS.get(m.group(1), "") if m.group(1) else ""
        topic = m.group(2).strip()
        sentence = f"How is {topic}" + (f" {time_part}" if time_part else "") + "?"
        return sentence, "Compositional state question ([time] + [topic] + hegide)"

    return None


_FOLLOW_UP_CUES = {
    "yaake",
    "matte",
    "andre",
    "adara artha",
    "what about tomorrow",
    "what about today",
    "how about tomorrow",
    "and tomorrow",
    "why",
    "explain",
    "elaborate",
    "in kannada",
    "in english",
}


def interpret_kanglish_phrase(
    text: str,
    history: Optional[List[Dict[str, str]]] = None,
    normalization: Optional[NormalizationResult] = None,
) -> PhraseInterpretation:
    """
    Interpret complete Kanglish phrases and sentence structures while
    preserving the original input and making uncertainty explicit.
    """
    if not isinstance(text, str) or not text.strip():
        return PhraseInterpretation(
            original_text=text if isinstance(text, str) else "",
            normalized_text="",
            contextual_meaning=None,
            confidence="uncertain",
            matched_rule="Empty input",
            unrecognized_tokens=[],
            uncertainty_note="Input is empty.",
        )

    norm_res = normalization or normalize_kanglish(text)
    lang_res = detect_languages(text)
    unrecognized = [
        d["token"] for d in lang_res.token_details if d["language"] == "Unknown"
    ]

    norm_clean = _strip_punct(norm_res.normalized_text)

    # 0. Follow-up context check when conversation history is present
    if history and (norm_clean in _FOLLOW_UP_CUES or norm_clean in _TIME_WORDS):
        prev_users = [m.get("content", "").strip() for m in history if m.get("role") == "user" and m.get("content")]
        if prev_users and not unrecognized:
            last_topic = prev_users[-1]
            base_meaning = KANGLISH_PHRASE_DICT.get(norm_clean)
            meaning = (
                f"{base_meaning} (Follow-up referencing previous message: '{last_topic}')"
                if base_meaning
                else f"Follow-up referencing previous message: '{last_topic}'"
            )
            return PhraseInterpretation(
                original_text=text,
                normalized_text=norm_res.normalized_text,
                contextual_meaning=meaning,
                confidence="high" if base_meaning else "medium",
                matched_rule="Conversation history follow-up",
                unrecognized_tokens=unrecognized,
                uncertainty_note=None,
            )

    # 1. Exact phrase / expression match
    if norm_clean in KANGLISH_PHRASE_DICT:
        meaning = KANGLISH_PHRASE_DICT[norm_clean]
        return PhraseInterpretation(
            original_text=text,
            normalized_text=norm_res.normalized_text,
            contextual_meaning=meaning,
            confidence="high",
            matched_rule="Exact Kanglish expression match",
            unrecognized_tokens=unrecognized,
            uncertainty_note=None,
        )

    # 2. Compositional clause / structure match
    structural = _try_structural_patterns(norm_clean)
    if structural is not None:
        meaning, rule_desc = structural
        return PhraseInterpretation(
            original_text=text,
            normalized_text=norm_res.normalized_text,
            contextual_meaning=meaning,
            confidence="high" if not unrecognized else "medium",
            matched_rule=rule_desc,
            unrecognized_tokens=unrecognized,
            uncertainty_note=(
                f"Unrecognized word(s): {', '.join(unrecognized)}" if unrecognized else None
            ),
        )

    # 3. Partial phrase check inside longer mixed sentences
    matched_subphrases: List[str] = []
    for phrase, meaning in KANGLISH_PHRASE_DICT.items():
        if len(phrase.split()) >= 2 and phrase in norm_clean:
            matched_subphrases.append(f"'{phrase}' -> '{meaning}'")

    if matched_subphrases and not unrecognized:
        return PhraseInterpretation(
            original_text=text,
            normalized_text=norm_res.normalized_text,
            contextual_meaning="; ".join(matched_subphrases),
            confidence="medium",
            matched_rule="Embedded Kanglish phrase match",
            unrecognized_tokens=unrecognized,
            uncertainty_note="Sentence contains additional words outside the matched phrase.",
        )

    # 4. Follow-up context check using conversation history
    if history and (norm_clean in _FOLLOW_UP_CUES or len(norm_clean.split()) <= 2):
        prev_users = [m.get("content", "").strip() for m in history if m.get("role") == "user" and m.get("content")]
        if prev_users and not unrecognized:
            last_topic = prev_users[-1]
            if norm_clean in _FOLLOW_UP_CUES or norm_clean in _TIME_WORDS:
                return PhraseInterpretation(
                    original_text=text,
                    normalized_text=norm_res.normalized_text,
                    contextual_meaning=f"Follow-up referencing previous message: '{last_topic}'",
                    confidence="medium",
                    matched_rule="Conversation history follow-up",
                    unrecognized_tokens=unrecognized,
                    uncertainty_note=None,
                )

    # 5. Explicit uncertainty when no complete phrase pattern matches
    note = (
        f"Unrecognized word(s): {', '.join(unrecognized)}. Do not guess their meaning."
        if unrecognized
        else "No complete Kanglish phrase pattern matched; interpret from full sentence context without inventing word meanings."
    )
    return PhraseInterpretation(
        original_text=text,
        normalized_text=norm_res.normalized_text,
        contextual_meaning=None,
        confidence="uncertain",
        matched_rule="No exact phrase match",
        unrecognized_tokens=unrecognized,
        uncertainty_note=note,
    )
