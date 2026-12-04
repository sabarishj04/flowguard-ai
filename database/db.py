"""
FlowGuard AI - SQLite Persistence
Lightweight audit logging for traffic recommendations and human decisions.
"""

import sqlite3
from pathlib import Path
import config


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open SQLite connection and ensure the decisions table exists."""
    target = Path(db_path) if db_path else config.DATA_DIR / "flowguard.db"
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            junction_id TEXT NOT NULL,
            proposed_action TEXT NOT NULL,
            reason TEXT NOT NULL,
            safety_status TEXT NOT NULL,
            operator_decision TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def log_decision(
    recommendation: dict,
    operator_decision: str,
    db_path: Path | str | None = None,
) -> int:
    """Persist a recommendation and operator decision; returns inserted row ID."""
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO decisions (
                junction_id, proposed_action, reason, safety_status, operator_decision, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                recommendation.get("junction_id", config.DEFAULT_JUNCTION_ID),
                recommendation.get("proposed_action", ""),
                recommendation.get("reason", ""),
                recommendation.get("safety_status", "HUMAN_REVIEW"),
                operator_decision,
                recommendation.get("timestamp", ""),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def fetch_decision_history(limit: int = 50, db_path: Path | str | None = None) -> list[dict]:
    """Return recent decisions ordered newest-first."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM decisions ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
