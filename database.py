"""
VeriBorder AI - SQLite persistence layer
========================================

Tables
------
blacklisted_docs : watchlist of stolen / forged / wanted documents
scan_history     : every screening decision with its biometric face signature

Where the watchlist lives
-------------------------
The watchlist is the only data that has to survive a redeploy, so it can be kept
apart from the scan history:

* VERIBORDER_WATCHLIST_DB_URL = postgresql://...  -> a Postgres database (for example a
  free Neon or Supabase database). Use this on Render's free plan, whose disk is wiped
  on every deploy and restart.
* VERIBORDER_WATCHLIST_DB = /var/data/watchlist.db -> a SQLite file on a persistent disk
  (for example a Render disk mounted at /var/data, paid plans only).
* neither -> the watchlist sits in the main SQLite file (VERIBORDER_DB), as before.

The demo seed entries are inserted once per store, so an entry an officer removes
stays removed after a restart.

All watchlist records below are FICTIONAL demo data.
"""

from __future__ import annotations

import json
from difflib import SequenceMatcher
import os
import sqlite3
import threading
import hashlib
import secrets
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np

DB_PATH = os.environ.get(
    "VERIBORDER_DB",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "border_security.db"),
)

WATCHLIST_DB_URL = os.environ.get("VERIBORDER_WATCHLIST_DB_URL", "").strip()
WATCHLIST_DB_PATH = os.environ.get("VERIBORDER_WATCHLIST_DB", "").strip() or DB_PATH

_WRITE_LOCK = threading.Lock()
_WATCHLIST_BACKEND = "sqlite"   # set by init_db(): "postgres" or "sqlite"

SEED_BLACKLIST = [
    ("P89451203", "DMITRI ANTON VOLKOV", "UTO",
     "INTERPOL RED NOTICE - wanted for organised document fraud", "RED", "2024-11-03"),
    ("X00192834", "MARA ELISE KOVAC", "HRV",
     "STOLEN BLANK DOCUMENT - reported stolen from issuing office (SLTD)", "ORANGE", "2025-02-17"),
    ("Z77412098", "CONOR JAMES WALSH", "IRL",
     "FORGED DOCUMENT - counterfeit data page seized at port of entry", "RED", "2023-08-29"),
    ("M44109283", "JONAS PETER LINDQVIST", "SWE",
     "LOST/STOLEN PASSPORT - holder reported loss, document revoked", "YELLOW", "2025-06-05"),
    ("K90218374", "ANA LUCIA FERREIRA", "BRA",
     "BORDER WATCHLIST - prior immigration fraud, mandatory secondary", "ORANGE", "2024-04-22"),
    ("C19630417", "CONRAD JAMES HALE", "UTO",
     "REVOKED / FORGED CREDENTIAL - forged airline crew travel ID", "RED", "2025-09-10"),
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalise_doc_number(doc_number: Optional[str]) -> str:
    return (doc_number or "").upper().replace("<", "").replace(" ", "").strip()


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Short-lived connection per operation (safe across FastAPI worker threads)."""
    conn = sqlite3.connect(DB_PATH, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create tables/indexes and pre-seed the watchlist once (idempotent)."""
    os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
    with _WRITE_LOCK, get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_history (
                scan_id             TEXT PRIMARY KEY,
                doc_number          TEXT,
                holder_name         TEXT,
                nationality         TEXT,
                dob                 TEXT,
                expiry_date         TEXT,
                trust_score         INTEGER,
                verdict             TEXT,
                flags_json          TEXT,
                face_signature_json TEXT,
                timestamp           TEXT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scan_ts ON scan_history(timestamp)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_scan_doc ON scan_history(doc_number)")
    _init_watchlist()


# ---------------------------------------------------------------------------
# Watchlist store (Postgres when VERIBORDER_WATCHLIST_DB_URL is set, else SQLite)
# ---------------------------------------------------------------------------
_WATCHLIST_COLS = "doc_number, holder_name, nationality, reason, alert_level, flagged_date"
_WATCHLIST_ORDER = (
    " ORDER BY CASE alert_level WHEN 'RED' THEN 0 WHEN 'ORANGE' THEN 1 WHEN 'YELLOW' THEN 2 ELSE 3 END,"
    " flagged_date DESC"
)


@contextmanager
def _watchlist_connection() -> Iterator[Any]:
    """Yield a DB-API cursor-like connection for the watchlist store."""
    if _WATCHLIST_BACKEND == "postgres":
        import psycopg
        from psycopg.rows import dict_row

        with psycopg.connect(WATCHLIST_DB_URL, row_factory=dict_row, connect_timeout=10) as conn:
            yield conn           # commits on clean exit, rolls back on error
        return
    conn = sqlite3.connect(WATCHLIST_DB_PATH, timeout=10, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _wl_sql(sql: str) -> str:
    """Queries are written with '?' placeholders; Postgres (psycopg) wants '%s'."""
    return sql.replace("?", "%s") if _WATCHLIST_BACKEND == "postgres" else sql


def _wl_exec(conn: Any, sql: str, params: Sequence[Any] = ()) -> Any:
    return conn.execute(_wl_sql(sql), tuple(params))


def _init_watchlist() -> None:
    global _WATCHLIST_BACKEND
    _WATCHLIST_BACKEND = "sqlite"
    if WATCHLIST_DB_URL:
        try:
            import psycopg

            with psycopg.connect(WATCHLIST_DB_URL, connect_timeout=10):
                pass
            _WATCHLIST_BACKEND = "postgres"
        except Exception as exc:  # noqa: BLE001 - keep the scanner usable if the DB is down
            print(f"[VeriBorder] WARNING: watchlist database unreachable ({exc.__class__.__name__}: {exc}); "
                  f"using local SQLite at {WATCHLIST_DB_PATH}. Watchlist edits will NOT survive a redeploy.")
    if _WATCHLIST_BACKEND == "sqlite":
        os.makedirs(os.path.dirname(os.path.abspath(WATCHLIST_DB_PATH)), exist_ok=True)

    with _WRITE_LOCK, _watchlist_connection() as conn:
        _wl_exec(conn, """
            CREATE TABLE IF NOT EXISTS blacklisted_docs (
                doc_number   TEXT PRIMARY KEY,
                holder_name  TEXT,
                nationality  TEXT,
                reason       TEXT,
                alert_level  TEXT,
                flagged_date TEXT
            )""")
        _wl_exec(conn, "CREATE TABLE IF NOT EXISTS app_meta (key TEXT PRIMARY KEY, value TEXT)")
        seeded = _wl_exec(conn, "SELECT value FROM app_meta WHERE key = ?", ("watchlist_seeded",)).fetchone()
        if not seeded:
            for row in SEED_BLACKLIST:
                _wl_exec(conn, f"INSERT INTO blacklisted_docs ({_WATCHLIST_COLS}) VALUES (?, ?, ?, ?, ?, ?) "
                               "ON CONFLICT (doc_number) DO NOTHING", row)
            _wl_exec(conn, "INSERT INTO app_meta (key, value) VALUES (?, ?) ON CONFLICT (key) DO NOTHING",
                     ("watchlist_seeded", _now_iso()))
    where = "Postgres (VERIBORDER_WATCHLIST_DB_URL)" if _WATCHLIST_BACKEND == "postgres" else WATCHLIST_DB_PATH
    print(f"[VeriBorder] Watchlist store: {where}")


def watchlist_storage() -> str:
    """'postgres' or 'sqlite' - shown by GET /api/watchlist so a deploy can be checked."""
    return _WATCHLIST_BACKEND


def check_blacklist(doc_number: Optional[str]) -> Optional[Dict[str, Any]]:
    """Return the watchlist record for a stolen / forged / blacklisted document, else None."""
    doc = _normalise_doc_number(doc_number)
    if not doc:
        return None
    with _watchlist_connection() as conn:
        row = _wl_exec(conn, f"SELECT {_WATCHLIST_COLS} FROM blacklisted_docs WHERE UPPER(doc_number) = ?",
                       (doc,)).fetchone()
    return dict(row) if row else None


def get_blacklist() -> List[Dict[str, Any]]:
    with _watchlist_connection() as conn:
        rows = _wl_exec(conn, f"SELECT {_WATCHLIST_COLS} FROM blacklisted_docs" + _WATCHLIST_ORDER).fetchall()
    return [dict(r) for r in rows]


def add_blacklist_entry(doc_number: str, reason: str, alert_level: str = "RED",
                        holder_name: Optional[str] = None, nationality: Optional[str] = None) -> Dict[str, Any]:
    """Insert or replace a watchlist entry (officer action from the UI). Returns the stored row."""
    doc = _normalise_doc_number(doc_number)
    record = (doc, (holder_name or "").strip().upper() or None, (nationality or "").strip().upper() or None,
              reason.strip(), alert_level, datetime.now(timezone.utc).date().isoformat())
    with _WRITE_LOCK, _watchlist_connection() as conn:
        _wl_exec(conn,
                 f"INSERT INTO blacklisted_docs ({_WATCHLIST_COLS}) VALUES (?, ?, ?, ?, ?, ?) "
                 "ON CONFLICT (doc_number) DO UPDATE SET holder_name = excluded.holder_name, "
                 "nationality = excluded.nationality, reason = excluded.reason, "
                 "alert_level = excluded.alert_level, flagged_date = excluded.flagged_date",
                 record)
    return check_blacklist(doc) or {}


def remove_blacklist_entry(doc_number: str) -> bool:
    """Delete a watchlist entry. Returns True when a row was removed."""
    doc = _normalise_doc_number(doc_number)
    with _WRITE_LOCK, _watchlist_connection() as conn:
        cur = _wl_exec(conn, "DELETE FROM blacklisted_docs WHERE UPPER(doc_number) = ?", (doc,))
        return cur.rowcount > 0


def _letters(name: str) -> str:
    return "".join(ch for ch in name.upper() if ch.isalpha())


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9 or a.shape != b.shape:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def check_multiple_identities(
    doc_number: Optional[str],
    face_signature: Optional[Sequence[float]],
    threshold: float = 0.82,
    max_records: int = 5000,
    holder_name: Optional[str] = None,
    dob: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Detect the same face presented under a DIFFERENT document number.

    Compares the current biometric signature against stored signatures from
    earlier scans (cosine similarity). Returns one entry per other document
    number whose best similarity is >= threshold, strongest first.
    """
    if face_signature is None or len(face_signature) == 0:
        return []
    current_doc = _normalise_doc_number(doc_number)
    probe = np.asarray(face_signature, dtype=np.float32)

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT scan_id, doc_number, holder_name, nationality, dob, verdict,
                   face_signature_json, timestamp
            FROM scan_history
            WHERE face_signature_json IS NOT NULL AND face_signature_json != ''
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (max_records,),
        ).fetchall()

    best: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        other_doc = _normalise_doc_number(r["doc_number"])
        if not other_doc or other_doc == current_doc:
            continue
        # Same face under another document is only an alias when the biographic identity
        # differs too (a person's passport and visa share name + DOB but not the number).
        if dob and r["dob"] and holder_name and r["holder_name"]:
            same_dob = r["dob"] == dob
            same_name = SequenceMatcher(None, _letters(holder_name), _letters(r["holder_name"])).ratio() >= 0.85
            if same_dob and same_name:
                continue
        try:
            sig = np.asarray(json.loads(r["face_signature_json"]), dtype=np.float32)
        except (ValueError, TypeError):
            continue
        sim = _cosine(probe, sig)
        if sim >= threshold and (other_doc not in best or sim > best[other_doc]["similarity"]):
            best[other_doc] = {
                "scan_id": r["scan_id"],
                "doc_number": other_doc,
                "holder_name": r["holder_name"],
                "nationality": r["nationality"],
                "dob": r["dob"],
                "previous_verdict": r["verdict"],
                "similarity": round(sim, 4),
                "timestamp": r["timestamp"],
            }
    found = list(best.values()) + _volatile_matches(current_doc, probe, threshold, holder_name, dob)
    return sorted(found, key=lambda d: d["similarity"], reverse=True)


# --------------------------------------------------------------------------- #
# Privacy Shield: RAM-only identity index
# --------------------------------------------------------------------------- #
# Privacy Shield scans store nothing personal in SQLite. To keep duplicate-identity
# detection working between such scans, the face vector and a salted hash of the ID
# number live here, in process memory only: capped, expiring after an hour, never
# written to disk and gone on every restart / redeploy.
_VOLATILE_SALT = secrets.token_bytes(16)
_VOLATILE_TTL_S = 3600
_VOLATILE: "deque[Dict[str, Any]]" = deque(maxlen=200)
_VOLATILE_LOCK = threading.Lock()


def _volatile_key(value: str) -> str:
    return hashlib.sha256(_VOLATILE_SALT + value.encode("utf-8")).hexdigest()


def _masked(doc: str) -> str:
    return "X" * max(0, len(doc) - 4) + doc[-4:] if len(doc) > 4 else "X" * len(doc)


def remember_volatile_identity(doc_number: Optional[str], face_signature: Optional[Sequence[float]],
                               holder_name: Optional[str], dob: Optional[str], verdict: str,
                               timestamp: Optional[str] = None) -> None:
    doc = _normalise_doc_number(doc_number)
    if not doc or not face_signature:
        return
    entry = {"doc_key": _volatile_key(doc), "doc_masked": _masked(doc),
             "name_key": _volatile_key(_letters(holder_name)) if holder_name else None,
             "dob_key": _volatile_key(dob) if dob else None,
             "signature": np.asarray(face_signature, dtype=np.float32),
             "verdict": verdict, "timestamp": timestamp or _now_iso(), "t": time.time()}
    with _VOLATILE_LOCK:
        _VOLATILE.append(entry)


def _volatile_matches(current_doc: str, probe: np.ndarray, threshold: float, holder_name: Optional[str],
                      dob: Optional[str]) -> List[Dict[str, Any]]:
    now = time.time()
    cur_key = _volatile_key(current_doc) if current_doc else None
    name_key = _volatile_key(_letters(holder_name)) if holder_name else None
    dob_key = _volatile_key(dob) if dob else None
    out: Dict[str, Dict[str, Any]] = {}
    with _VOLATILE_LOCK:
        while _VOLATILE and now - _VOLATILE[0]["t"] > _VOLATILE_TTL_S:
            _VOLATILE.popleft()
        entries = list(_VOLATILE)
    for e in entries:
        if e["doc_key"] == cur_key:
            continue
        if name_key and dob_key and e["name_key"] == name_key and e["dob_key"] == dob_key:
            continue                                   # same person, another of their own documents
        sim = _cosine(probe, e["signature"])
        if sim >= threshold and (e["doc_key"] not in out or sim > out[e["doc_key"]]["similarity"]):
            out[e["doc_key"]] = {"scan_id": None, "doc_number": e["doc_masked"], "holder_name": None,
                                 "nationality": None, "dob": None, "previous_verdict": e["verdict"],
                                 "similarity": round(sim, 4), "timestamp": e["timestamp"],
                                 "source": "privacy-shield-ram"}
    return list(out.values())


def save_scan_record(
    scan_id: str,
    doc_number: Optional[str],
    holder_name: Optional[str],
    nationality: Optional[str],
    dob: Optional[str],
    expiry_date: Optional[str],
    trust_score: Optional[int],
    verdict: str,
    flags: List[Dict[str, Any]],
    face_signature: Optional[Sequence[float]],
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist one screening decision."""
    record = {
        "scan_id": scan_id,
        "doc_number": _normalise_doc_number(doc_number) or None,
        "holder_name": holder_name,
        "nationality": nationality,
        "dob": dob,
        "expiry_date": expiry_date,
        "trust_score": int(trust_score) if trust_score is not None else None,
        "verdict": verdict,
        "flags_json": json.dumps(flags, ensure_ascii=False),
        "face_signature_json": json.dumps([round(float(x), 6) for x in face_signature]) if face_signature else None,
        "timestamp": timestamp or _now_iso(),
    }
    with _WRITE_LOCK, get_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO scan_history
                (scan_id, doc_number, holder_name, nationality, dob, expiry_date,
                 trust_score, verdict, flags_json, face_signature_json, timestamp)
            VALUES (:scan_id, :doc_number, :holder_name, :nationality, :dob, :expiry_date,
                    :trust_score, :verdict, :flags_json, :face_signature_json, :timestamp)
            """,
            record,
        )
    return record


def get_recent_scans(limit: int = 15) -> List[Dict[str, Any]]:
    """Most recent scans, newest first (face vectors omitted to keep payloads small)."""
    limit = max(1, min(int(limit), 500))
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT scan_id, doc_number, holder_name, nationality, dob, expiry_date,
                   trust_score, verdict, flags_json, timestamp
            FROM scan_history
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        try:
            item["flags"] = json.loads(item.pop("flags_json") or "[]")
        except ValueError:
            item["flags"] = []
        out.append(item)
    return out


def get_scan_metrics() -> Dict[str, int]:
    """Live terminal counters: total scanned, cleared, flagged, rejected."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN verdict LIKE 'CLEAR%'  THEN 1 ELSE 0 END) AS cleared,
                SUM(CASE WHEN verdict LIKE 'FLAG%'   THEN 1 ELSE 0 END) AS flagged,
                SUM(CASE WHEN verdict LIKE 'REJECT%' THEN 1 ELSE 0 END) AS rejected,
                AVG(trust_score) AS avg_score
            FROM scan_history
            """
        ).fetchone()
    return {
        "total_scanned": int(row["total"] or 0),
        "cleared": int(row["cleared"] or 0),
        "flagged": int(row["flagged"] or 0),
        "rejected": int(row["rejected"] or 0),
        "average_trust_score": round(float(row["avg_score"]), 1) if row["avg_score"] is not None else None,
    }


def clear_scan_history() -> int:
    """Delete all scan records (demo reset). Returns number of rows removed."""
    with _WRITE_LOCK, get_connection() as conn:
        cur = conn.execute("DELETE FROM scan_history")
        removed = cur.rowcount
    with _VOLATILE_LOCK:
        _VOLATILE.clear()
    with get_connection() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return int(removed or 0)


if __name__ == "__main__":
    init_db()
    print(f"[VeriBorder] Database ready at {DB_PATH}")
    for entry in get_blacklist():
        print(f"  {entry['doc_number']}  {entry['alert_level']:6s}  {entry['holder_name']}  - {entry['reason']}")
