"""
nlp/normalization.py
--------------------
Transparent, explainable dictionary-based Kanglish (Romanized Kannada)
normalization baseline.

Design principles:
- Normalizes common Romanized Kannada spelling variations (e.g., nange -> nanage,
  thumba -> tumba, gothilla -> gottilla, agide -> aagide).
- Handles capitalization differences and unnecessary repeated characters.
- Preserves BOTH original user input and normalized output.
- Avoids blindly replacing words that may have different English/contextual meanings
  (e.g., 'fine', 'male', 'care', 'ide' in English contexts).
- Easy to expand via KANGLISH_NORMALIZATION_DICT.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from preprocessing import contains_kannada_script, tokenize_mixed_text

# Expandable dictionary of common Romanized Kannada spelling variations -> canonical form.
# Carefully curated to avoid colliding with common English words.
KANGLISH_NORMALIZATION_DICT: Dict[str, str] = {
    "nange": "nanage",
    "nanagu": "nanagu",
    "ninge": "ninage",
    "nimge": "nimage",
    "namge": "namage",
    "thumba": "tumba",
    "tumbaa": "tumba",
    "thumbaa": "tumba",
    "gothilla": "gottilla",
    "gotthilla": "gottilla",
    "gottila": "gottilla",
    "aagide": "agide",
    "agidhe": "agide",
    "aagidhe": "agide",
    "aagiddini": "agiddini",
    "agidini": "agiddini",
    "aagutte": "agutte",
    "aguthe": "agutte",
    "aagtide": "agtide",
    "agthide": "agtide",
    "aythu": "aaythu",
    "aytu": "aaythu",
    "aaytu": "aaythu",
    "chenagide": "chennagide",
    "chennaagide": "chennagide",
    "chennagidhe": "chennagide",
    "chenagittu": "chennagittu",
    "bartiya": "barthiya",
    "bartheeya": "barthiya",
    "bartya": "barthiya",
    "bartira": "barthira",
    "bartini": "barthini",
    "bartide": "barthide",
    "bartilla": "barthilla",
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
    "madtidini": "madthidini",
    "maadi": "madi",
    "madbeku": "madbeku",
    "maadbeku": "madbeku",
    "madbeda": "madbeda",
    "maadbeda": "madbeda",
    "nodee": "nodi",
    "noodi": "nodi",
    "kelsa": "kelasa",
    "hogtidini": "hogthidini",
    "hogthiddini": "hogthidini",
    "sakath": "sakkath",
    "sakkat": "sakkath",
    "sakkathh": "sakkath",
    "yako": "yaako",
    "yake": "yaake",
    "yaru": "yaaru",
    "yella": "ella",
    "ellaa": "ella",
    "mathe": "matte",
    "jote": "jothe",
    "maneli": "maneyalli",
    "oorge": "oorige",
    "kasta": "kashta",
    "solpa": "swalpa",
    "tara": "thara",
    "anta": "antha",
    "ante": "anthe",
    "adre": "aadre",
    "aadhre": "aadre",
    "hegide": "hegide",
    "hegidhe": "hegide",
    "heg": "hege",
    "iruthe": "irutte",
    "irutte": "irutte",
    "kalibeku": "kalibeku",
    "kalibek": "kalibeku",
    "kalitidini": "kalithidini",
    "horgade": "horage",
    "horagade": "horage",
    "horge": "horage",
    "oota": "oota",
    "uta": "oota",
    "aitha": "aaytha",
    "aytha": "aaytha",
    "aaytha": "aaytha",
    "en": "yenu",
    "yen": "yenu",
    "ideya": "ideya",
    "idya": "ideya",
    "idheya": "ideya",
    "idhe": "ide",
    "madthidiya": "madthiddiya",
    "madtidiya": "madthiddiya",
    "madthidya": "madthiddiya",
    "madtidya": "madthiddiya",
    "madthiddiya": "madthiddiya",
    "chennagidya": "chennagiddiya",
    "chenagidya": "chennagiddiya",
}


@dataclass
class NormalizationChange:
    original: str
    normalized: str
    reason: str


@dataclass
class NormalizationResult:
    original_text: str
    normalized_text: str
    changes: List[NormalizationChange]
    was_modified: bool


def _collapse_repeated_latin(token: str, dictionary: Dict[str, str]) -> str:
    """Reduce 3+ consecutive identical Latin letters to 2, or 1 if it matches a dictionary key."""
    collapsed_two = re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", token)
    low_two = collapsed_two.lower()
    if low_two in dictionary:
        return collapsed_two
    collapsed_one = re.sub(r"([a-zA-Z])\1{2,}", r"\1", token)
    if collapsed_one.lower() in dictionary:
        return collapsed_one
    return collapsed_two


NORMALIZATION_OVERRIDES_PATH = Path(
    os.environ.get(
        "KANGLISHAI_NORMALIZATION_DICTIONARY",
        Path(__file__).with_name("normalization_overrides.json"),
    )
)


def load_normalization_dictionary() -> Dict[str, str]:
    """Load optional user overrides without changing the built-in baseline."""
    dictionary = dict(KANGLISH_NORMALIZATION_DICT)
    if not NORMALIZATION_OVERRIDES_PATH.exists():
        return dictionary
    try:
        overrides = json.loads(NORMALIZATION_OVERRIDES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read normalization overrides: {exc}") from exc
    if not isinstance(overrides, dict):
        raise ValueError("Normalization override JSON must be an object of word-to-word mappings.")
    for source, target in overrides.items():
        if not isinstance(source, str) or not isinstance(target, str) or not source.strip() or not target.strip():
            raise ValueError("Normalization overrides must contain non-empty string pairs.")
        dictionary[source.strip().casefold()] = target.strip().casefold()
    return dictionary


def normalize_kanglish(
    text: str,
    language_predictions: List[Dict[str, str]] | None = None,
) -> NormalizationResult:
    """
    Normalize Romanized Kannada spelling variations while preserving
    original capitalization/punctuation structure where possible and
    returning both original and normalized text.
    """
    if not isinstance(text, str) or not text.strip():
        return NormalizationResult(
            original_text=text if isinstance(text, str) else "",
            normalized_text="",
            changes=[],
            was_modified=False,
        )

    tokens = tokenize_mixed_text(text)
    normalized_tokens: List[str] = []
    changes: List[NormalizationChange] = []

    prediction_iter = iter(language_predictions or [])
    dictionary = load_normalization_dictionary()
    for tok in tokens:
        if not re.search(r"[\u0C80-\u0CFFa-zA-Z0-9]", tok):
            normalized_tokens.append(tok)
            continue
        prediction = next(prediction_iter, None)
        # Consume aligned predictions but leave Kannada Unicode and numbers untouched.
        if contains_kannada_script(tok) or not re.search(r"[a-zA-Z]", tok):
            normalized_tokens.append(tok)
            continue
        if prediction and prediction.get("label") in {"English", "Name", "Location", "Other"}:
            normalized_tokens.append(tok)
            continue

        step1 = _collapse_repeated_latin(tok, dictionary)
        low = step1.lower()
        mapped = dictionary.get(low)

        if mapped is not None:
            final_tok = mapped
            if final_tok != tok:
                reason = (
                    "Spelling variant + repeated-char normalization"
                    if step1 != tok
                    else "Romanized Kannada spelling variant"
                )
                changes.append(NormalizationChange(original=tok, normalized=final_tok, reason=reason))
        else:
            final_tok = low if tok != tok.lower() and step1 == tok else step1.lower()
            if step1 != tok:
                changes.append(
                    NormalizationChange(
                        original=tok,
                        normalized=final_tok,
                        reason="Repeated character normalization",
                    )
                )
            elif tok != final_tok:
                changes.append(
                    NormalizationChange(
                        original=tok,
                        normalized=final_tok,
                        reason="Lowercase normalization",
                    )
                )

        normalized_tokens.append(final_tok)

    # Reconstruct text with clean spacing before punctuation
    out_parts: List[str] = []
    for tok in normalized_tokens:
        if re.fullmatch(r"[!?.,;:]+", tok) and out_parts:
            out_parts[-1] = out_parts[-1] + tok
        else:
            out_parts.append(tok)

    normalized_text = " ".join(out_parts)
    return NormalizationResult(
        original_text=text,
        normalized_text=normalized_text,
        changes=changes,
        was_modified=(normalized_text != text.strip()),
    )
