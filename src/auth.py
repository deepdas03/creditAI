"""SQLite-backed user authentication and persistent report history."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "credit_risk.db"
_FALLBACK_DB_PATH = Path(tempfile.gettempdir()) / "credit_risk_ai" / "credit_risk.db"


def _resolve_writable_db_path(db_path: Path) -> Path:
    if db_path != _DEFAULT_DB_PATH:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return db_path
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        probe = db_path.parent / ".write_probe"
        probe.touch(exist_ok=True)
        probe.unlink(missing_ok=True)
        return db_path
    except OSError:
        _FALLBACK_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        return _FALLBACK_DB_PATH


DB_PATH = _DEFAULT_DB_PATH


@contextmanager
def _get_conn(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    resolved = _resolve_writable_db_path(db_path)
    conn = sqlite3.connect(str(resolved), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create users and report_history tables if they do not exist."""
    with _get_conn(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('Analyst', 'CRO')),
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS report_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                role TEXT NOT NULL,
                source_name TEXT NOT NULL,
                summary_json TEXT NOT NULL,
                advice_markdown TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{salt.hex()}:{digest.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000).hex()
        return hmac.compare_digest(expected, digest_hex)
    except Exception:
        return False


def create_user(username: str, password: str, role: str, db_path: Path = DB_PATH) -> tuple[bool, str]:
    """Register a new persistent user account."""
    clean_user = username.strip()
    if len(clean_user) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."
    if role not in ("Analyst", "CRO"):
        return False, "Role must be Analyst or CRO."

    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pw_hash = _hash_password(password)
    try:
        with _get_conn(db_path) as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                (clean_user, pw_hash, role, now),
            )
            conn.commit()
        return True, f"Account '{clean_user}' ({role}) created."
    except sqlite3.IntegrityError:
        return False, f"Username '{clean_user}' already exists."


def authenticate_user(username: str, password: str, db_path: Path = DB_PATH) -> dict[str, str] | None:
    """Verify username and password, returning user metadata on success."""
    init_db(db_path)
    clean_user = username.strip()
    if not clean_user or not password:
        return None
    with _get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT username, password_hash, role FROM users WHERE username = ?",
            (clean_user,),
        ).fetchone()
    if row and _verify_password(password, row["password_hash"]):
        return {"username": row["username"], "role": row["role"]}
    return None


def save_report_snapshot(
    username: str,
    role: str,
    source_name: str,
    summary_dict: dict[str, Any],
    advice_markdown: str,
    db_path: Path = DB_PATH,
) -> int:
    """Persist a portfolio risk snapshot to SQLite."""
    init_db(db_path)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with _get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO report_history (username, role, source_name, summary_json, advice_markdown, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (username, role, source_name, json.dumps(summary_dict), advice_markdown, now),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def list_report_snapshots(username: str | None = None, limit: int = 25, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Fetch saved report snapshots ordered newest first."""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        if username:
            rows = conn.execute(
                """
                SELECT id, username, role, source_name, summary_json, advice_markdown, created_at
                FROM report_history
                WHERE username = ? OR username = 'Demo User'
                ORDER BY id DESC LIMIT ?
                """,
                (username, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, username, role, source_name, summary_json, advice_markdown, created_at
                FROM report_history
                ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()

    results: list[dict[str, Any]] = []
    for r in rows:
        results.append(
            {
                "id": r["id"],
                "username": r["username"],
                "role": r["role"],
                "source_name": r["source_name"],
                "summary": json.loads(r["summary_json"]),
                "advice_markdown": r["advice_markdown"],
                "created_at": r["created_at"],
            }
        )
    return results
