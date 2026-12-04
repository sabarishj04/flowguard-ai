"""
FlowGuard AI - Recommendation Engine
Generates simulated signal timing recommendations (no real-world signal actuation).
"""

from datetime import datetime, timezone
import config


def generate_signal_recommendation(traffic_data: dict, agent_results: dict) -> dict:
    """Build a standardised Final Recommendation dict from Coordination & Safety outputs."""
    coord = agent_results.get("CoordinationAgent", {})
    safety = agent_results.get("SafetyAgent", {})
    coord_ev = coord.get("evidence", {})
    safety_ev = safety.get("evidence", {})

    proposed_action = (
        coord.get("recommendations", ["Maintain current simulated signal timing."])[0]
    )
    return {
        "junction_id": traffic_data.get("junction_id", config.DEFAULT_JUNCTION_ID),
        "current_timing_sec": config.DEFAULT_SIGNAL_GREEN_SEC,
        "proposed_timing_sec": coord_ev.get("proposed_green_sec", config.DEFAULT_SIGNAL_GREEN_SEC),
        "proposed_action": proposed_action,
        "reason": coord_ev.get("reason", "Based on current traffic analytics."),
        "supporting_metrics": {
            "total_vehicles": traffic_data.get("total_vehicle_count", 0),
            "congestion_level": traffic_data.get("congestion_level", "LOW"),
        },
        "confidence_score": 0.72,
        "safety_status": safety_ev.get("decision", "HUMAN_REVIEW"),
        "requires_human_approval": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
