"""Unit tests for 5-agent orchestrator and deterministic safety engine."""

from modules.agent_orchestrator import generate_final_decision
from modules.safety_engine import validate_recommendation


def test_orchestrator_returns_all_five_agents_and_recommendation():
    sample_traffic = {
        "junction_id": "JUNCTION_01",
        "total_vehicle_count": 28,
        "congestion_level": "HIGH",
        "lane_statistics": {
            "North": {"count": 14, "density": 0.65, "congestion": "HIGH"},
            "South": {"count": 6, "density": 0.25, "congestion": "MODERATE"},
        },
    }
    out = generate_final_decision(sample_traffic)
    names = {a["agent_name"] for a in out["agent_results"]}
    assert names == {
        "TrafficAgent",
        "IncidentAgent",
        "PredictionAgent",
        "CoordinationAgent",
        "SafetyAgent",
    }
    for ag in out["agent_results"]:
        for key in ("agent_name", "status", "findings", "recommendations", "evidence", "timestamp"):
            assert key in ag
    rec = out["final_recommendation"]
    assert rec["safety_status"] == "SAFETY_PASSED_PENDING_HUMAN"
    assert rec["requires_human_approval"] is True


def test_safety_engine_rejects_out_of_bounds_green_time():
    verdict = validate_recommendation({"proposed_green_sec": 120, "pedestrian_clearance_sec": 12})
    assert verdict["decision"] == "REJECTED"


def test_safety_engine_flags_missing_metrics_for_human_review():
    verdict = validate_recommendation({"missing_metrics": True})
    assert verdict["decision"] == "HUMAN_REVIEW"
