"""Embedded SQLite storage: the watchlist, and an optional audit log without personal data.

Uploads are never stored. On Render's free plan the disk is wiped at every restart, so entries
added by hand disappear then and the seed entries come back.
"""

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from forensics.ocr_mrz import mask_number, normalise_number

DB_PATH = os.environ.get("VERIBORDER_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "veriborder.db"))
AUDIT_ENABLED = os.environ.get("VERIBORDER_AUDIT_LOG", "0") == "1"
MAX_ENTRIES = 200

# Invented numbers. The first one belongs to test specimen 10.
SEED = (
    ("UX8800417", "Reported stolen (specimen 10)"),
    ("UT0000013", "Blank booklet reported lost"),
    ("UK4440092", "Number used in several forgeries"),
)

SCHEMA = """
CREATE TABLE watchlist (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    lookup   TEXT NOT NULL UNIQUE,
    masked   TEXT NOT NULL,
    reason   TEXT NOT NULL,
    added_at TEXT NOT NULL
);
CREATE TABLE audit_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    screened_at   TEXT NOT NULL,
    mode          TEXT NOT NULL,
    verdict       TEXT NOT NULL,
    trust_score   INTEGER NOT NULL,
    masked_number TEXT NOT NULL
);
"""


class WatchlistError(ValueError):
    """The request cannot be carried out. The message is shown to the user."""


def _connect():
    # One short connection per call is simple and safe with two web server threads.
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def lookup_key(number):
    """OCR cannot always tell O from 0 or I from 1, so both spellings must find the same entry."""
    return normalise_number(number).replace("O", "0").replace("I", "1")


def init_db():
    """Create the tables on first use and fill in the seed entries once."""
    with closing(_connect()) as connection, connection:
        exists = connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'watchlist'").fetchone()
        if not exists:
            connection.executescript(SCHEMA)
            connection.executemany(
                "INSERT INTO watchlist (lookup, masked, reason, added_at) VALUES (?, ?, ?, ?)",
                [(lookup_key(n), mask_number(n), reason, _now()) for n, reason in SEED])


def list_watchlist():
    """All entries, with masked numbers only."""
    with closing(_connect()) as connection:
        rows = connection.execute("SELECT id, masked, reason, added_at FROM watchlist ORDER BY id").fetchall()
    return [{"id": r["id"], "number_masked": r["masked"], "reason": r["reason"], "added_at": r["added_at"]}
            for r in rows]


def find_on_watchlist(number):
    """The matching entry, or None. The ? placeholder keeps OCR text from being run as SQL."""
    key = lookup_key(number)
    if not key:
        return None
    with closing(_connect()) as connection:
        row = connection.execute("SELECT id, masked, reason FROM watchlist WHERE lookup = ?", (key,)).fetchone()
    return dict(row) if row else None


def add_to_watchlist(number, reason):
    key = lookup_key(number)
    if not 5 <= len(key) <= 24:
        raise WatchlistError("The number must have 5 to 24 letters and digits.")
    reason = " ".join(str(reason or "").split())[:120] or "No reason given"
    with closing(_connect()) as connection, connection:
        if connection.execute("SELECT COUNT(*) FROM watchlist").fetchone()[0] >= MAX_ENTRIES:
            raise WatchlistError("The watchlist is full (%d entries)." % MAX_ENTRIES)
        try:
            cursor = connection.execute(
                "INSERT INTO watchlist (lookup, masked, reason, added_at) VALUES (?, ?, ?, ?)",
                (key, mask_number(number), reason, _now()))
        except sqlite3.IntegrityError:
            raise WatchlistError("This number is already on the watchlist.") from None
        return {"id": cursor.lastrowid, "number_masked": mask_number(number), "reason": reason}


def remove_from_watchlist(entry_id=None, number=None):
    """Remove by id or by full number. Returns True when something was removed."""
    with closing(_connect()) as connection, connection:
        if entry_id is not None:
            cursor = connection.execute("DELETE FROM watchlist WHERE id = ?", (entry_id,))
        else:
            cursor = connection.execute("DELETE FROM watchlist WHERE lookup = ?", (lookup_key(number),))
        return cursor.rowcount > 0


def log_screening(mode, verdict, trust_score, masked_number):
    """Optional audit row. Holds no name, date, image or full number."""
    if not AUDIT_ENABLED:
        return
    with closing(_connect()) as connection, connection:
        connection.execute(
            "INSERT INTO audit_log (screened_at, mode, verdict, trust_score, masked_number) VALUES (?, ?, ?, ?, ?)",
            (_now(), mode, verdict, trust_score, masked_number))
