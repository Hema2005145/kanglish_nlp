"""Persistent, reviewed user vocabulary with SQLite edit history."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(
    os.environ.get("KANGLISHAI_VOCAB_DB", PROJECT_ROOT / "kanglish_vocabulary.sqlite3")
)
WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
REVIEW_STATUSES = {"user_contributed", "verified", "disputed"}
ENTRY_FIELDS = (
    "word", "meaning", "example_sentence", "usage_notes", "source",
    "review_status", "created_at", "updated_at", "added_at",
)


class VocabularyWordExists(Exception):
    """Raised when an exact normalized spelling already has a saved meaning."""

    def __init__(self, word: str, meaning: str):
        self.word = word
        self.meaning = meaning
        super().__init__(f"A meaning is already saved for {word!r}.")


def normalize_word(word: str) -> str:
    """Normalize case and surrounding punctuation only; do not merge variants."""
    if not isinstance(word, str):
        raise ValueError("Word must be text.")
    normalized = unicodedata.normalize("NFKC", word.strip()).casefold()
    while normalized and unicodedata.category(normalized[0]).startswith("P"):
        normalized = normalized[1:]
    while normalized and unicodedata.category(normalized[-1]).startswith("P"):
        normalized = normalized[:-1]
    if not normalized or not WORD_RE.fullmatch(normalized):
        raise ValueError("Enter one word using letters, numbers, or an internal apostrophe.")
    return normalized


def _migrate_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE IF NOT EXISTS vocabulary (
            word TEXT PRIMARY KEY NOT NULL,
            meaning TEXT NOT NULL CHECK (length(trim(meaning)) > 0),
            added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(vocabulary)")}
    additions = {
        "example_sentence": "TEXT NOT NULL DEFAULT ''",
        "usage_notes": "TEXT NOT NULL DEFAULT ''",
        "source": "TEXT NOT NULL DEFAULT 'user_contributed'",
        "review_status": "TEXT NOT NULL DEFAULT 'user_contributed'",
        "created_at": "TEXT",
        "updated_at": "TEXT",
    }
    for name, declaration in additions.items():
        if name not in columns:
            connection.execute(f"ALTER TABLE vocabulary ADD COLUMN {name} {declaration}")
    connection.execute(
        "UPDATE vocabulary SET created_at = COALESCE(created_at, added_at, CURRENT_TIMESTAMP), "
        "updated_at = COALESCE(updated_at, added_at, CURRENT_TIMESTAMP)"
    )
    connection.execute(
        """CREATE TABLE IF NOT EXISTS vocabulary_history (
            history_id INTEGER PRIMARY KEY AUTOINCREMENT,
            word TEXT NOT NULL,
            meaning TEXT NOT NULL,
            example_sentence TEXT NOT NULL DEFAULT '',
            usage_notes TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT 'user_contributed',
            review_status TEXT NOT NULL,
            action TEXT NOT NULL,
            changed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            note TEXT NOT NULL DEFAULT ''
        )"""
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_vocabulary_history_word "
        "ON vocabulary_history(word, history_id DESC)"
    )
    connection.execute(
        """INSERT INTO vocabulary_history
           (word, meaning, example_sentence, usage_notes, source, review_status, action, note)
           SELECT v.word, v.meaning, v.example_sentence, v.usage_notes, v.source,
                  v.review_status, 'migrated', 'Existing entry at history feature migration'
           FROM vocabulary v
           WHERE NOT EXISTS (
               SELECT 1 FROM vocabulary_history h WHERE h.word = v.word
           )"""
    )
    connection.commit()


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    _migrate_schema(connection)
    return connection


def _snapshot(connection: sqlite3.Connection, word: str) -> Optional[sqlite3.Row]:
    return connection.execute(
        "SELECT word, meaning, example_sentence, usage_notes, source, review_status "
        "FROM vocabulary WHERE word = ?",
        (word,),
    ).fetchone()


def _record_history(
    connection: sqlite3.Connection,
    entry: sqlite3.Row,
    action: str,
    note: str = "",
) -> None:
    connection.execute(
        """INSERT INTO vocabulary_history
           (word, meaning, example_sentence, usage_notes, source, review_status, action, note)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            entry["word"], entry["meaning"], entry["example_sentence"],
            entry["usage_notes"], entry["source"], entry["review_status"],
            action, note,
        ),
    )


def get_vocabulary_word(word: str) -> Optional[Dict[str, Any]]:
    normalized = normalize_word(word)
    connection = _connect()
    try:
        row = connection.execute(
            "SELECT * FROM vocabulary WHERE word = ?", (normalized,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        connection.close()


def add_vocabulary_word(
    word: str,
    meaning: str,
    example_sentence: str = "",
    usage_notes: str = "",
    source: str = "user_contributed",
    review_status: str = "user_contributed",
) -> Dict[str, Any]:
    normalized = normalize_word(word)
    definition = meaning.strip() if isinstance(meaning, str) else ""
    status = review_status.strip().casefold()
    if not definition:
        raise ValueError("Meaning cannot be empty.")
    if status not in REVIEW_STATUSES:
        raise ValueError(f"review_status must be one of {sorted(REVIEW_STATUSES)}")
    connection = _connect()
    try:
        with connection:
            existing = connection.execute(
                "SELECT meaning FROM vocabulary WHERE word = ?", (normalized,)
            ).fetchone()
            if existing:
                raise VocabularyWordExists(normalized, str(existing["meaning"]))
            connection.execute(
                """INSERT INTO vocabulary
                   (word, meaning, example_sentence, usage_notes, source, review_status)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    normalized, definition, example_sentence.strip(), usage_notes.strip(),
                    source.strip() or "user_contributed", status,
                ),
            )
            entry = _snapshot(connection, normalized)
            _record_history(connection, entry, "created")
        saved = connection.execute(
            "SELECT * FROM vocabulary WHERE word = ?", (normalized,)
        ).fetchone()
        return dict(saved)
    finally:
        connection.close()


def update_vocabulary_entry(
    word: str,
    meaning: str,
    example_sentence: Optional[str] = None,
    usage_notes: Optional[str] = None,
    source: Optional[str] = None,
    review_status: str = "user_contributed",
    note: str = "",
    action: str = "edited",
) -> Dict[str, Any]:
    normalized = normalize_word(word)
    definition = meaning.strip() if isinstance(meaning, str) else ""
    if not definition:
        raise ValueError("Meaning cannot be empty.")
    if review_status not in REVIEW_STATUSES:
        raise ValueError(f"review_status must be one of {sorted(REVIEW_STATUSES)}")
    connection = _connect()
    try:
        with connection:
            current = _snapshot(connection, normalized)
            if current is None:
                raise KeyError(f"No saved vocabulary entry for {normalized!r}.")
            _record_history(connection, current, action, note)
            connection.execute(
                """UPDATE vocabulary SET
                   meaning = ?,
                   example_sentence = ?,
                   usage_notes = ?,
                   source = ?,
                   review_status = ?,
                   updated_at = CURRENT_TIMESTAMP
                   WHERE word = ?""",
                (
                    definition,
                    current["example_sentence"] if example_sentence is None else example_sentence.strip(),
                    current["usage_notes"] if usage_notes is None else usage_notes.strip(),
                    current["source"] if source is None else source.strip(),
                    review_status,
                    normalized,
                ),
            )
        row = connection.execute(
            "SELECT * FROM vocabulary WHERE word = ?", (normalized,)
        ).fetchone()
        return dict(row)
    finally:
        connection.close()


def update_vocabulary_meaning(word: str, meaning: str) -> Dict[str, Any]:
    """Backward-compatible helper used by existing chat update flow."""
    return update_vocabulary_entry(word, meaning)


def set_review_status(word: str, status: str, note: str = "") -> Dict[str, Any]:
    entry = get_vocabulary_word(word)
    if entry is None:
        raise KeyError(f"No saved vocabulary entry for {normalize_word(word)!r}.")
    return update_vocabulary_entry(
        word,
        entry["meaning"],
        example_sentence=entry["example_sentence"],
        usage_notes=entry["usage_notes"],
        source=entry["source"],
        review_status=status,
        note=note,
        action="review_status_changed",
    )


def report_incorrect_meaning(word: str, report: str = "") -> Dict[str, Any]:
    entry = get_vocabulary_word(word)
    if entry is None:
        raise KeyError(f"No saved vocabulary entry for {normalize_word(word)!r}.")
    return update_vocabulary_entry(
        word,
        entry["meaning"],
        example_sentence=entry["example_sentence"],
        usage_notes=entry["usage_notes"],
        source=entry["source"],
        review_status="disputed",
        note=report.strip(),
        action="reported_incorrect",
    )


def list_vocabulary(search: str = "") -> List[Dict[str, Any]]:
    connection = _connect()
    try:
        term = search.strip()
        if term:
            pattern = _like_pattern(term)
            rows = connection.execute(
                """SELECT * FROM vocabulary
                   WHERE word LIKE ? ESCAPE '\\'
                      OR meaning LIKE ? ESCAPE '\\'
                      OR example_sentence LIKE ? ESCAPE '\\'
                      OR usage_notes LIKE ? ESCAPE '\\'
                   ORDER BY word""",
                (pattern, pattern, pattern, pattern),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM vocabulary ORDER BY word"
            ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def _like_pattern(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def list_vocabulary_history(word: str) -> List[Dict[str, Any]]:
    normalized = normalize_word(word)
    connection = _connect()
    try:
        rows = connection.execute(
            "SELECT * FROM vocabulary_history WHERE word = ? ORDER BY history_id DESC",
            (normalized,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def restore_vocabulary_history(history_id: int) -> Dict[str, Any]:
    connection = _connect()
    try:
        historical = connection.execute(
            "SELECT * FROM vocabulary_history WHERE history_id = ?", (history_id,)
        ).fetchone()
        if historical is None:
            raise KeyError(f"No vocabulary history record {history_id}.")
        word = historical["word"]
        with connection:
            current = _snapshot(connection, word)
            if current is None:
                raise KeyError(f"No current vocabulary entry for {word!r}.")
            _record_history(connection, current, "before_restore", f"Restoring history {history_id}")
            connection.execute(
                """UPDATE vocabulary SET meaning = ?, example_sentence = ?, usage_notes = ?,
                   source = ?, review_status = ?, updated_at = CURRENT_TIMESTAMP WHERE word = ?""",
                (
                    historical["meaning"], historical["example_sentence"],
                    historical["usage_notes"], historical["source"],
                    historical["review_status"], word,
                ),
            )
        row = connection.execute("SELECT * FROM vocabulary WHERE word = ?", (word,)).fetchone()
        return dict(row)
    finally:
        connection.close()


def vocabulary_entries_in_text(text: str, limit: int = 20) -> List[Dict[str, Any]]:
    """Fetch exact token matches with definitions, examples, notes, and review status."""
    words = list(dict.fromkeys(
        match.group(0).casefold() for match in WORD_RE.finditer(text or "")
    ))[: max(0, limit)]
    if not words:
        return []
    connection = _connect()
    try:
        placeholders = ",".join("?" for _ in words)
        rows = connection.execute(
            f"SELECT * FROM vocabulary WHERE word IN ({placeholders})", words
        ).fetchall()
        entries = {str(row["word"]): dict(row) for row in rows}
        return [entries[word] for word in words if word in entries]
    finally:
        connection.close()


def vocabulary_in_text(text: str, limit: int = 20) -> Dict[str, str]:
    """Backward-compatible view used by chat clarification and grounding logic."""
    return {
        entry["word"]: entry["meaning"]
        for entry in vocabulary_entries_in_text(text, limit=limit)
    }


def export_vocabulary(format_name: str = "json", search: str = "") -> str:
    rows = list_vocabulary(search)
    if format_name.casefold() == "json":
        return json.dumps(rows, ensure_ascii=False, indent=2)
    if format_name.casefold() == "csv":
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=ENTRY_FIELDS)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in ENTRY_FIELDS} for row in rows)
        return buffer.getvalue()
    raise ValueError("Export format must be 'json' or 'csv'.")


def import_vocabulary(data: str, format_name: str) -> Dict[str, int]:
    """Import unique words as unverified contributions; never overwrite entries."""
    if format_name.casefold() == "json":
        records = json.loads(data)
    elif format_name.casefold() == "csv":
        records = list(csv.DictReader(io.StringIO(data)))
    else:
        raise ValueError("Import format must be 'json' or 'csv'.")
    if not isinstance(records, list):
        raise ValueError("Vocabulary import must contain a list of records.")
    added = skipped = invalid = 0
    for record in records:
        try:
            add_vocabulary_word(
                record.get("word", ""),
                record.get("meaning", ""),
                example_sentence=record.get("example_sentence", "") or "",
                usage_notes=record.get("usage_notes", "") or "",
                source="imported",
                review_status="user_contributed",
            )
        except VocabularyWordExists:
            skipped += 1
        except (ValueError, AttributeError, TypeError):
            invalid += 1
        else:
            added += 1
    return {"added": added, "skipped_existing": skipped, "invalid": invalid}
