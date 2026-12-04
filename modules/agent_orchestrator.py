"""
FlowGuard AI - Central Agent Orchestrator
Runs all 5 agents in sequence with fault isolation.
"""

from datetime import datetime, timezone
from agents.traffic_agent import TrafficAgent
from agents.incident_agent import IncidentAgent
from agents.prediction_agent import PredictionAgent
from agents.coordination_agent import CoordinationAgent
from agents.safety_agent import SafetyAgent
from modules.recommendation_engine import generate_signal_recommendation


def _safe_run(agent, traffic_data: dict) -> dict:
    try:
        return agent.analyze(traffic_data)
    except Exception as exc:
        return {
            "agent_name": agent.name,
            "status": "UNAVAILABLE",
            "findings": [f"Agent failed: {exc}"],
            "recommendations": [],
            "evidence": {},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


def run_all_agents(traffic_data: dict) -> list[dict]:
    """Run Traffic, Incident, and Prediction agents with fault isolation."""
    return [
        _safe_run(TrafficAgent(), traffic_data),
        _safe_run(IncidentAgent(), traffic_data),
        _safe_run(PredictionAgent(), traffic_data),
    ]


def collect_agent_results(results: list[dict]) -> dict:
    """Index agent results by agent_name."""
    return {res["agent_name"]: res for res in results}


def send_to_coordination_agent(results: dict) -> dict:
    """Run CoordinationAgent on collected results."""
    return CoordinationAgent().coordinate(results)


def validate_final_recommendation(recommendation: dict) -> dict:
    """Run SafetyAgent on CoordinationAgent's proposal."""
    return SafetyAgent().validate(recommendation)


def generate_final_decision(traffic_data: dict) -> dict:
    """
    Execute the full 5-agent pipeline and return both per-agent outputs
    and the Final Recommendation.
    """
    raw_results = run_all_agents(traffic_data)
    collected = collect_agent_results(raw_results)

    coord_out = send_to_coordination_agent(collected)
    collected[coord_out["agent_name"]] = coord_out

    safety_out = validate_final_recommendation(coord_out.get("evidence", {}))
    collected[safety_out["agent_name"]] = safety_out

    final_rec = generate_signal_recommendation(traffic_data, collected)
    return {
        "agent_results": list(collected.values()),
        "final_recommendation": final_rec,
    }
