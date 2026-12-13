"""
language_detection.py
---------------------
Word-level and sentence-level Language Identification for Kannada-English
code-mixed text (supporting both Romanized Kannada and Kannada Unicode script).

Design principle:
- Kannada Unicode characters (U+0C80..U+0CFF) are unambiguously Kannada (Script).
- English words are verified against NLTK's English lexicon (+ common inflections
  and everyday modern/social-media English words).
- Romanized Kannada words are identified via a curated Kannada transliteration
  lexicon (including spelling variants) and conservative Kannada suffix rules.
- Unfamiliar Latin-script tokens are labeled 'Unknown / Ambiguous' rather than
  blindly assuming they are Kannada.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Set

from preprocessing import (
    contains_kannada_script,
    normalize_spelling_variations,
    preprocess_text,
)


# Load NLTK English words if available; fall back to a built-in core set if missing.
def _load_english_lexicon() -> Set[str]:
    base_english: Set[str] = {
        "a", "an", "the", "i", "me", "my", "mine", "we", "us", "our", "you", "your",
        "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
        "this", "that", "these", "those", "is", "am", "are", "was", "were", "be",
        "been", "being", "have", "has", "had", "do", "does", "did", "will", "would",
        "shall", "should", "can", "could", "may", "might", "must", "not", "no", "yes",
        "ok", "okay", "pls", "plz", "please", "bro", "sis", "dude", "sir", "madam",
        "guys", "hi", "hello", "hey", "bye", "thanks", "thank", "sorry", "welcome",
        "good", "bad", "best", "worst", "better", "nice", "great", "awesome", "super",
        "cool", "happy", "sad", "angry", "scared", "excited", "tired", "bored", "busy",
        "full", "very", "too", "so", "really", "actually", "literally", "totally",
        "movie", "movies", "song", "songs", "video", "videos", "college", "school",
        "class", "exam", "exams", "result", "results", "marks", "subject", "subjects",
        "difficult", "easy", "hard", "simple", "project", "assignment", "notes",
        "teacher", "professor", "student", "students", "friend", "friends", "family",
        "home", "house", "room", "office", "job", "work", "working", "meeting",
        "salary", "money", "time", "day", "today", "tomorrow", "yesterday", "night",
        "morning", "evening", "afternoon", "weekend", "sunday", "monday", "tuesday",
        "wednesday", "thursday", "friday", "saturday", "phone", "laptop", "app",
        "internet", "wifi", "server", "traffic", "bus", "train", "metro", "flight",
        "bike", "car", "auto", "road", "ticket", "trip", "party", "birthday",
        "festival", "food", "coffee", "tea", "lunch", "dinner", "breakfast", "water",
        "rain", "weather", "watch", "book", "game", "match", "team", "win", "won",
        "lose", "lost", "score", "goal", "viva", "lab", "demo", "report", "email",
        "message", "whatsapp", "youtube", "instagram", "google", "online", "offline",
        "like", "love", "loved", "hate", "hated", "miss", "missed", "wait", "waiting",
        "call", "reply", "share", "comment", "comments", "subscribe", "channel",
        "trailer", "teaser", "bgm", "acting", "actor", "actress", "director", "hero",
        "climax", "story", "scene", "scenes", "review", "rating", "hit", "flop",
        "fan", "fans", "power", "cut", "charge", "charger", "battery", "update",
        "crash", "hanging", "hang", "slow", "fast", "speed", "problem", "issue",
        "solution", "help", "support", "service", "customer", "care", "delivery",
        "order", "product", "quality", "price", "waste", "fake", "news", "true",
        "false", "right", "wrong", "fine", "health", "hospital", "doctor", "feeling",
        "feels", "feel", "mood", "tension", "stress", "fear", "panic", "worried",
        "nervous", "eager", "pumped", "thrilling", "epic", "amazing", "wonderful",
        "horrible", "terrible", "pathetic", "ridiculous", "annoying", "irritating",
        "frustrating", "disappointed", "disappoint", "hopeless", "lonely", "empty",
        "hurt", "cry", "crying", "smile", "smiling", "laugh", "enjoy", "enjoyed",
        "relax", "peaceful", "glad", "proud", "moment", "memories", "memory",
        "pm", "am", "pdf", "fdfs", "ipl", "icu", "dsm", "ai", "ml", "nlp",
        "coding", "programming", "computer", "software", "website", "website",
        "technology", "tech", "developer", "development", "database", "data",
        "python", "javascript", "java", "html", "css", "github", "application",
        "install", "download", "upload", "network", "password", "account",
        "login", "logout", "camera", "screen", "keyboard", "mouse", "printer",
        "chat", "chatbot", "gpt", "prompt", "remote", "zoom", "search",
    }
    try:
        from nltk.corpus import words as nltk_words

        for w in nltk_words.words():
            base_english.add(w.lower())
    except Exception:
        pass
    return base_english


ENGLISH_LEXICON: Set[str] = _load_english_lexicon()

# Curated Romanized Kannada lexicon (canonical & common forms)
ROMANIZED_KANNADA_LEXICON: Set[str] = {
    # Pronouns & demonstratives
    "nanu", "naanu", "nanage", "nange", "nanagu", "nanna", "nannadu", "nannannu",
    "neenu", "ninu", "ninage", "ninge", "ninna", "ninnadu", "ninnannu",
    "neevu", "nivu", "nimage", "nimge", "nimma", "nimmadu",
    "navu", "naavu", "namage", "namge", "namma", "nammadu",
    "avanu", "avanige", "avana", "avalu", "avalige", "avala", "avaru", "avarige",
    "avara", "adu", "idhu", "idu", "ee", "aa", "illi", "alli", "elli", "yelli",
    "ellaru", "yellaru", "ellargu", "ella", "yella", "yaaru", "yaru", "yaaro",
    "yaroo", "yaarigu", "yarigu",
    # Question words & conjunctions
    "yenu", "enu", "yeke", "yaake", "yako", "yaako", "hege", "hegide", "hegiddiya",
    "yavaga", "yaavaga", "yavattu", "eshtu", "esthu", "yava", "yaava",
    "mattu", "matthu", "aadre", "adre", "athava", "antha", "anta", "anthe", "ante",
    "andre", "endare", "haage", "hage", "hange", "inge", "hinge", "thara", "tara",
    "ge", "alli", "inda", "annu", "na", "ne",
    "bagge", "jothe", "jote", "jotheyalli", "hathira", "hatthira", "munde", "hinde",
    "mele", "kelage", "olage", "horage", "madhya", "munche", "nantara", "thanaka",
    "tanaka", "varege",
    # Time & place
    "ivattu", "ivathu", "nale", "naale", "ninne", "monne", "dina", "dinavella",
    "rathri", "belagge", "madhyana", "sanje", "varsha", "tingalu", "ooru", "oorige",
    "oorge", "mane", "maneyalli", "maneli", "maneyavara", "kade", "jaaga",
    # Common verbs & auxiliaries
    "ide", "idhe", "ideya", "idya", "idiya", "iddiya", "idheya", "iddini", "idini", "iddivi", "iddare", "idare", "iddane", "idane",
    "iddale", "idale", "ittu", "itthu", "irutte", "iruthe", "irbeku", "irabeku",
    "illa", "ilva", "ilvo", "aglilla", "aaglilla", "agalla", "aagalla", "agutte",
    "aguthe", "agtide", "agthide", "agide", "aagide", "agiddini", "aagiddini",
    "agthiddini", "agthidini", "agthiddane", "aaythu", "aythu", "aytu", "aaytu",
    "agbahudu", "aguttho", "agthino",
    "banni", "baa", "baro", "barutte", "baruthe", "barthini", "bartini", "barthiya",
    "bartiya", "barthira", "bartira", "barthide", "bartide", "barthilla", "bartilla",
    "banthu", "bantu", "bandide", "bandidhe", "bandittu", "bandre", "bandaga",
    "bandu", "hogu", "hogi", "hogona", "hogbeku", "hoglilla", "hodre", "hode",
    "hogthidini", "hogtidini", "hogthidivi", "hogthiddare", "hogiddu", "hogoke",
    "hoythu", "hoytu", "hodvi",
    "madi", "maadi", "madu", "madona", "madbeku", "madbeda", "madthini", "madtini",
    "madthiya", "madthidini", "madtidini", "madthiddane", "madthiddare", "madthidivi",
    "madthilla", "madidini", "madiddini", "madidvi", "madidru", "madida", "madide",
    "madiddu", "madidre", "madoke", "madodu", "maduvaga", "kalibeku", "kalithidini",
    "horgade", "horagade", "oota", "uta", "aitha", "aytha", "aaytha",
    "madthidiya", "madtidiya", "madthidya", "madthiddiya", "yen", "en",
    "nodi", "nodee", "noodi", "nodu", "nodona", "nodbeku", "nodidini", "nodide",
    "nodidre", "nodiddu", "nodoke", "nodtare", "nodthare", "kelu", "keli", "kelidre",
    "kelisthu", "kelthiddane", "heli", "helu", "helodu", "helbeku", "helbeda",
    "helidru", "heltharo", "thago", "thagondu", "thagondvi", "thagondru", "kodi",
    "kodu", "kodthilla", "kalsi", "kalsidini", "kooda", "kuda", "beku", "beda",
    "saaku", "saakaythu", "gottu", "gottide", "gottilla", "gotthilla", "gothilla",
    "artha", "anisutte", "anisthu", "antha", "koodi", "koothiddini", "koothiddare",
    "ninthre", "odidvi", "odidde", "odoke", "adi", "adona", "adbeda", "thinno",
    "kudiyona", "kudiyodu", "mugiside", "kaleduhoythu", "kaleduhogide", "muridu",
    "kaddhu", "sikthu", "sigutte", "sothu", "geddu", "geddidare", "geltharo",
    "nadugutte", "sutthutte", "kirchidlu", "hedarike", "hedaridru", "ghabari",
    # Adjectives, adverbs, nouns & expressions
    "tumba", "thumba", "swalpa", "solpa", "jaasti", "jasti", "kadime", "chennagi",
    "chennagide", "chenagide", "chennagittu", "chanda", "sundara", "olle", "olleya",
    "ketta", "kettadu", "sakkath", "sakath", "sakkat", "maja", "khushi", "kushi",
    "santhosha", "santosha", "bejar", "bejaru", "bejaaru", "dukha", "duka",
    "kopa", "bhaya", "baya", "nemmadi", "kashta", "kasta", "kelasa", "kelsa",
    "habba", "haadu", "hadu", "aduge", "ruchi", "ruchiyagi", "bisi", "thandi",
    "bisilu", "male", "neeru", "gundi", "katthalu", "kattalu", "nidde", "thale",
    "kai", "kaalu", "kannalli", "manassu", "manassige", "nenapu", "sullu",
    "thappu", "buddi", "mosha", "mathu", "mathadidre", "mathadthilla", "mathadalla",
    "mathadoke", "namboke", "tarakari", "haalu", "chapati", "palya", "bajji",
    "dosa", "pustaka", "parikshe", "geleya", "amma", "appa", "anna", "akka",
    "tamma", "thamma", "thangi", "ajji", "chikkappana", "guru", "magane",
    "maraya", "bere", "hosa", "haleya", "sumne", "summne", "obba", "obbane",
    "ondu", "eradu", "mooru", "nalku", "aidu", "innu", "matte", "mathe",
    "joragi", "joragittu", "nidanavagi", "sari", "sariyagi", "huchha", "huchcha",
    "loosu", "bekoof", "nalayak", "daridra", "kachada", "thotha", "thika",
    "boli", "magne", "sule", "nin", "nim", "nan", "nam",
}

# Conservative Kannada morphological suffixes (only checked if NOT an English word)
KANNADA_SUFFIX_RE = re.compile(
    r"^[a-z]{3,}("
    r"iddini|thidini|thiddini|thiya|thira|thide|thilla|"
    r"bahudu|beku|beda|aaythu|agide|agutte|agtide|"
    r"idre|iddu|idru|idvi|idini|idare|idane|idale|"
    r"yalli|alli|inda|annu|avaru|avara|avarige|"
    r"onna|ona|oke|odu"
    r")$"
)


def _is_english_word(word_lower: str) -> bool:
    """Check if a lowercase Latin word belongs to the English lexicon or its simple inflections."""
    if word_lower in ENGLISH_LEXICON:
        return True
    # Strip possessive / contraction apostrophe
    if "'" in word_lower:
        base = word_lower.split("'")[0]
        if base in ENGLISH_LEXICON:
            return True
    # Simple English inflectional morphology
    for suffix in ("s", "es", "ed", "ing", "ly", "er", "est"):
        if word_lower.endswith(suffix) and len(word_lower) > len(suffix) + 2:
            stem = word_lower[: -len(suffix)]
            if stem in ENGLISH_LEXICON:
                return True
            if suffix in ("ed", "ing", "er", "est") and (stem + "e") in ENGLISH_LEXICON:
                return True
            if suffix == "s" and word_lower.endswith("ies") and (word_lower[:-3] + "y") in ENGLISH_LEXICON:
                return True
            if suffix == "ed" and word_lower.endswith("ied") and (word_lower[:-3] + "y") in ENGLISH_LEXICON:
                return True
    return False


@dataclass
class TokenLanguageInfo:
    token: str
    canonical: str
    language: str  # "Kannada", "English", "Unknown", "Number"
    script: str    # "Kannada Script", "Romanized", "Latin", "Numeric"
    reason: str


@dataclass
class LanguageDetectionResult:
    sentence_label: str
    is_code_mixed: bool
    total_word_tokens: int
    kannada_count: int
    kannada_script_count: int
    kannada_romanized_count: int
    english_count: int
    unknown_count: int
    number_count: int
    kannada_pct: float
    english_pct: float
    unknown_pct: float
    token_details: List[Dict[str, str]]


def detect_languages(text: str) -> LanguageDetectionResult:
    """
    Perform word-level and sentence-level language identification on
    Kannada-English code-mixed text (Romanized and/or Kannada script).
    """
    prep = preprocess_text(text)
    word_tokens = prep.word_tokens
    canonical_tokens = normalize_spelling_variations(word_tokens)

    details: List[TokenLanguageInfo] = []
    kn_script = 0
    kn_roman = 0
    en_count = 0
    unk_count = 0
    num_count = 0

    for raw_tok, canon_tok in zip(word_tokens, canonical_tokens):
        if contains_kannada_script(raw_tok):
            kn_script += 1
            details.append(
                TokenLanguageInfo(
                    token=raw_tok,
                    canonical=canon_tok,
                    language="Kannada",
                    script="Kannada Script",
                    reason="Kannada Unicode block (U+0C80-U+0CFF)",
                )
            )
            continue

        if raw_tok.isdigit():
            num_count += 1
            details.append(
                TokenLanguageInfo(
                    token=raw_tok,
                    canonical=canon_tok,
                    language="Number",
                    script="Numeric",
                    reason="Numeric token",
                )
            )
            continue

        low_raw = raw_tok.lower()
        low_canon = canon_tok.lower()

        # Check Romanized Kannada lexicon first for unambiguous Kannada words
        # (e.g., 'ide', 'male', 'nan' etc. - handle small overlap carefully:
        # if a word is in English AND not in Kannada, it's English;
        # if it's in Romanized Kannada lexicon and NOT common English like 'fine'/'care', it's Kannada).
        in_kn = (low_canon in ROMANIZED_KANNADA_LEXICON) or (low_raw in ROMANIZED_KANNADA_LEXICON)
        in_en = _is_english_word(low_raw)

        # Resolve rare cross-language homographs conservatively
        english_priority_homographs = {"fine", "care", "male", "bus", "car", "bar", "bag", "fan", "cut", "day", "man"}
        if in_en and low_raw in english_priority_homographs:
            in_kn = False

        if in_kn and not in_en:
            kn_roman += 1
            details.append(
                TokenLanguageInfo(
                    token=raw_tok,
                    canonical=low_canon,
                    language="Kannada",
                    script="Romanized",
                    reason="Romanized Kannada lexicon match",
                )
            )
        elif in_kn and in_en:
            # Words like 'ide' (rare English abbr) or 'aaythu' -> prefer Kannada if in core Kannada set
            kn_roman += 1
            details.append(
                TokenLanguageInfo(
                    token=raw_tok,
                    canonical=low_canon,
                    language="Kannada",
                    script="Romanized",
                    reason="Romanized Kannada lexicon match",
                )
            )
        elif in_en:
            en_count += 1
            details.append(
                TokenLanguageInfo(
                    token=raw_tok,
                    canonical=low_raw,
                    language="English",
                    script="Latin",
                    reason="English lexicon match",
                )
            )
        elif KANNADA_SUFFIX_RE.match(low_canon):
            kn_roman += 1
            details.append(
                TokenLanguageInfo(
                    token=raw_tok,
                    canonical=low_canon,
                    language="Kannada",
                    script="Romanized",
                    reason="Kannada morphological suffix pattern",
                )
            )
        else:
            # Do NOT assume unfamiliar Latin words are Kannada
            unk_count += 1
            details.append(
                TokenLanguageInfo(
                    token=raw_tok,
                    canonical=low_raw,
                    language="Unknown",
                    script="Latin",
                    reason="Unfamiliar Latin token (not assumed Kannada)",
                )
            )

    kn_total = kn_script + kn_roman
    linguistic_total = kn_total + en_count + unk_count

    if linguistic_total > 0:
        kn_pct = round(100.0 * kn_total / linguistic_total, 1)
        en_pct = round(100.0 * en_count / linguistic_total, 1)
        unk_pct = round(100.0 * unk_count / linguistic_total, 1)
    else:
        kn_pct = en_pct = unk_pct = 0.0

    is_code_mixed = kn_total > 0 and en_count > 0

    if is_code_mixed:
        sentence_label = "Kannada-English Code-Mixed"
    elif kn_total > 0 and en_count == 0:
        if kn_script > 0 and kn_roman > 0:
            sentence_label = "Kannada (Script + Romanized)"
        elif kn_script > 0:
            sentence_label = "Kannada (Script)"
        else:
            sentence_label = "Kannada (Romanized)"
    elif en_count > 0 and kn_total == 0:
        sentence_label = "English"
    else:
        sentence_label = "Undetermined"

    return LanguageDetectionResult(
        sentence_label=sentence_label,
        is_code_mixed=is_code_mixed,
        total_word_tokens=len(word_tokens),
        kannada_count=kn_total,
        kannada_script_count=kn_script,
        kannada_romanized_count=kn_roman,
        english_count=en_count,
        unknown_count=unk_count,
        number_count=num_count,
        kannada_pct=kn_pct,
        english_pct=en_pct,
        unknown_pct=unk_pct,
        token_details=[asdict(d) for d in details],
    )
