"""
preprocessing.py
----------------
Text preprocessing utilities for Kannada-English code-mixed text
(supporting both Romanized Kannada and Kannada Unicode script).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List

# Kannada Unicode block: U+0C80 to U+0CFF
KANNADA_UNICODE_RE = re.compile(r"[\u0C80-\u0CFF]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
# Keep Kannada Unicode, ASCII letters, digits, basic punctuation, and whitespace
ALLOWED_CHARS_RE = re.compile(r"[^\u0C80-\u0CFFa-zA-Z0-9\s\.\,\!\?\;\:\'\-\(\)]")
# Tokenize into Kannada Unicode words, Latin/alphanumeric words, or punctuation
TOKEN_RE = re.compile(r"[\u0C80-\u0CFF]+|[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+|[!?.,;:]+")

# Common spelling variations in Romanized Kannada -> canonical transliteration
ROMANIZED_SPELLING_MAP: Dict[str, str] = {
    "thumba": "tumba",
    "tumbaa": "tumba",
    "thumbaa": "tumba",
    "chenagide": "chennagide",
    "chennaagide": "chennagide",
    "chennagidhe": "chennagide",
    "chenagittu": "chennagittu",
    "bartiya": "barthiya",
    "bartheeya": "barthiya",
    "bartya": "barthiya",
    "bartira": "barthira",
    "aythu": "aaythu",
    "aytu": "aaythu",
    "aaytu": "aaythu",
    "aagide": "agide",
    "aagidhe": "agide",
    "agidhe": "agide",
    "agidini": "agiddini",
    "aagiddini": "agiddini",
    "agtidini": "agthidini",
    "agthide": "agtide",
    "aagtide": "agtide",
    "nange": "nanage",
    "nanagu": "nanagu",
    "ninge": "ninage",
    "ivathu": "ivattu",
    "ivatthu": "ivattu",
    "naale": "nale",
    "naaley": "nale",
    "bejaaru": "bejar",
    "bejaru": "bejar",
    "bejaar": "bejar",
    "kushi": "khushi",
    "khushiyagi": "khushi",
    "madidini": "madiddini",
    "maadiddini": "madiddini",
    "madthidini": "madthidini",
    "madtidini": "madthidini",
    "maadi": "madi",
    "nodee": "nodi",
    "noodi": "nodi",
    "kelidre": "kelidre",
    "kelsa": "kelasa",
    "hogtidini": "hogthidini",
    "hogthiddini": "hogthidini",
    "hogona": "hogona",
    "hogbeku": "hogbeku",
    "barthini": "barthini",
    "bartini": "barthini",
    "barthide": "barthide",
    "bartide": "barthide",
    "barthilla": "barthilla",
    "bartilla": "barthilla",
    "madbeda": "madbeda",
    "maadbeda": "madbeda",
    "helbeda": "helbeda",
    "gottilla": "gotthilla",
    "gothilla": "gotthilla",
    "gottide": "gottide",
    "illa": "illa",
    "ilva": "ilva",
    "ilvo": "ilvo",
    "sakath": "sakkath",
    "sakkathh": "sakkath",
    "sakkat": "sakkath",
    "yako": "yaako",
    "yake": "yaake",
    "yenu": "yenu",
    "enu": "yenu",
    "yaru": "yaaru",
    "ellaru": "ellaru",
    "ellaa": "ella",
    "mathe": "matte",
    "mattu": "mattu",
    "jote": "jothe",
    "joteyalli": "jotheyalli",
    "maneyalli": "maneyalli",
    "maneli": "maneyalli",
    "oorge": "oorige",
    "ooriige": "oorige",
    "kasta": "kashta",
    "kashtaa": "kashta",
    "bhaya": "bhaya",
    "baya": "bhaya",
    "kopa": "kopa",
    "koopaa": "kopa",
    "duka": "dukha",
    "dukhaa": "dukha",
    "sullu": "sullu",
    "shullu": "sullu",
    "swalpa": "swalpa",
    "solpa": "swalpa",
    "thara": "thara",
    "tara": "thara",
    "antha": "antha",
    "anta": "antha",
    "anthe": "anthe",
    "ante": "anthe",
    "aadre": "aadre",
    "adre": "aadre",
    "aadhre": "aadre",
}


@dataclass
class PreprocessedText:
    """Container for raw, cleaned, normalized text and extracted tokens."""

    original: str
    cleaned: str
    normalized: str
    tokens: List[str]
    word_tokens: List[str]
    has_kannada_script: bool
    has_latin_script: bool


def contains_kannada_script(text: str) -> bool:
    """Return True if the text contains any Kannada Unicode characters."""
    return bool(KANNADA_UNICODE_RE.search(text))


def normalize_repeated_chars(text: str) -> str:
    """
    Reduce 3 or more consecutive identical Latin characters to 2
    (or 1 for vowels/consonants after spelling map), preserving emphasis
    without destroying valid double letters like 'tumba', 'illa', 'good', 'happy'.
    """
    return re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", text)


def normalize_spelling_variations(tokens: List[str]) -> List[str]:
    """Map common Romanized Kannada spelling variations to canonical forms."""
    normalized: List[str] = []
    for tok in tokens:
        low = tok.lower()
        # First collapse extreme repeats like 'tumbaaa' -> 'tumbaa' -> check map,
        # and also try single-char collapse for lookup if not found.
        mapped = ROMANIZED_SPELLING_MAP.get(low)
        if mapped is None:
            collapsed_one = re.sub(r"([a-z])\1+", r"\1", low)
            mapped = ROMANIZED_SPELLING_MAP.get(low)
            if mapped is None and low != collapsed_one:
                # Only use single-char collapse if it hits a known Kannada variant
                mapped = ROMANIZED_SPELLING_MAP.get(collapsed_one)
        normalized.append(mapped if mapped is not None else tok)
    return normalized


def clean_text(text: str) -> str:
    """
    Clean raw social media / user text while preserving Kannada Unicode,
    meaningful words, and sentence punctuation.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    # Remove '#' prefix from hashtags but keep the word itself
    text = re.sub(r"#(\w+)", r"\1", text)
    text = ALLOWED_CHARS_RE.sub(" ", text)
    text = normalize_repeated_chars(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_mixed_text(text: str) -> List[str]:
    """Tokenize cleaned mixed-language text into words and punctuation."""
    if not text:
        return []
    return TOKEN_RE.findall(text)


def preprocess_text(text: str) -> PreprocessedText:
    """
    Full preprocessing pipeline for Kannada-English code-mixed text.
    Does NOT remove meaningful words or negations.
    """
    if not isinstance(text, str) or not text.strip():
        return PreprocessedText(
            original=text if isinstance(text, str) else "",
            cleaned="",
            normalized="",
            tokens=[],
            word_tokens=[],
            has_kannada_script=False,
            has_latin_script=False,
        )

    cleaned = clean_text(text)
    tokens = tokenize_mixed_text(cleaned)
    word_tokens = [t for t in tokens if re.search(r"[\u0C80-\u0CFFa-zA-Z0-9]", t)]
    norm_tokens = normalize_spelling_variations(word_tokens)
    normalized = " ".join(norm_tokens).lower()

    has_kn = contains_kannada_script(cleaned)
    has_lat = bool(re.search(r"[a-zA-Z]", cleaned))

    return PreprocessedText(
        original=text,
        cleaned=cleaned,
        normalized=normalized,
        tokens=tokens,
        word_tokens=word_tokens,
        has_kannada_script=has_kn,
        has_latin_script=has_lat,
    )


def preprocess_for_model(text: str) -> str:
    """Convenience function returning normalized lowercase string for ML models."""
    return preprocess_text(text).normalized
