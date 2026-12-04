"""Unit tests for SQLite decision history persistence."""

from database.db import log_decision, fetch_decision_history


def test_log_and_fetch_decision(tmp_path):
    db_file = tmp_path / "test_flowguard.db"
    rec = {
        "junction_id": "JUNCTION_01",
        "proposed_action": "Increase North green by +10s",
        "reason": "High density",
        "safety_status": "APPROVED",
        "timestamp": "2026-12-04T14:15:00Z",
    }
    row_id = log_decision(rec, "APPROVED_BY_OPERATOR", db_path=db_file)
    assert row_id >= 1
    history = fetch_decision_history(limit=10, db_path=db_file)
    assert len(history) == 1
    assert history[0]["operator_decision"] == "APPROVED_BY_OPERATOR"
    assert history[0]["proposed_action"] == "Increase North green by +10s"
