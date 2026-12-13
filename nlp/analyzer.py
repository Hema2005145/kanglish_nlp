"""
nlp/analyzer.py
---------------
Unified NLP analysis pipeline combining Kanglish normalization, language
identification, sentiment analysis, emotion detection, toxicity detection,
and lexicon-based word glossing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from emotion_detection import EmotionResult, predict_emotion
from language_detection import LanguageDetectionResult, detect_languages
from meaning_gloss import MeaningGlossResult, explain_meaning
from nlp.coli_language_id import predict_sentence_words
from nlp.normalization import NormalizationResult, normalize_kanglish
from nlp.phrase_interpreter import PhraseInterpretation, interpret_kanglish_phrase
from sentiment_analysis import SentimentResult, predict_sentiment
from toxicity_detection import ToxicityResult, predict_toxicity


@dataclass
class FullTextAnalysis:
    """Complete NLP intelligence output for a single input text."""

    original_text: str
    normalization: NormalizationResult
    phrase_interpretation: PhraseInterpretation
    language: LanguageDetectionResult
    sentiment: SentimentResult
    emotion: EmotionResult
    toxicity: ToxicityResult
    gloss: MeaningGlossResult
    coli_word_predictions: Optional[List[Dict[str, str]]] = None


def analyze_text(
    text: str,
    use_transformer_toxicity: bool = False,
    history: Optional[List[Dict[str, str]]] = None,
) -> FullTextAnalysis:
    """
    Run all NLP modules on the input text.
    Raises ValueError on empty or invalid input.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text cannot be empty.")

    coli_predictions = predict_sentence_words(text)
    norm_res = normalize_kanglish(
        text,
        language_predictions=coli_predictions if coli_predictions else None,
    )
    phrase_res = interpret_kanglish_phrase(
        text, history=history, normalization=norm_res
    )
    lang_res = detect_languages(text)
    sent_res = predict_sentiment(text)
    emo_res = predict_emotion(text)
    tox_res = predict_toxicity(text, use_transformer=use_transformer_toxicity)
    gloss_res = explain_meaning(text)

    return FullTextAnalysis(
        original_text=text,
        normalization=norm_res,
        phrase_interpretation=phrase_res,
        language=lang_res,
        sentiment=sent_res,
        emotion=emo_res,
        toxicity=tox_res,
        gloss=gloss_res,
        coli_word_predictions=coli_predictions,
    )
