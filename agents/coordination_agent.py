"""FlowGuard AI - Agent 4: Coordination Agent."""

from agents.base_agent import BaseAgent


class CoordinationAgent(BaseAgent):
    def __init__(self):
        super().__init__("CoordinationAgent")

    def coordinate(self, agent_results: dict) -> dict:
        """
        Combine findings from Traffic, Incident, and Prediction agents
        to propose a simulated traffic management strategy.
        """
        traffic_res = agent_results.get("TrafficAgent", {})
        incident_res = agent_results.get("IncidentAgent", {})
        pred_res = agent_results.get("PredictionAgent", {})

        target_lane = traffic_res.get("evidence", {}).get("max_lane", "North")
        level = traffic_res.get("evidence", {}).get("congestion_level", "LOW")
        incident_status = incident_res.get("status", "OK")
        trend = pred_res.get("evidence", {}).get("trend", "STABLE")

        if incident_status == "ALERT":
            action = f"Hold automated timing changes; request human review for possible anomaly near {target_lane} lane."
            proposed_green = 40
            reason = "IncidentAgent flagged a possible anomaly requiring operator verification."
        elif level in ("HIGH", "CRITICAL") or trend == "RISING":
            proposed_green = 50
            action = f"Increase simulated green-light allocation for {target_lane} by +10s (40s -> 50s)."
            reason = f"Congestion is {level} with trend {trend} on {target_lane} approach."
        else:
            proposed_green = 35
            action = "Maintain current simulated signal timing allocation."
            reason = f"Traffic flow is {level} and {trend}."

        return self._build_output(
            "OK",
            [action],
            [action],
            {
                "target_lane": target_lane,
                "proposed_green_sec": proposed_green,
                "pedestrian_clearance_sec": 12,
                "conflicting_movements": False,
                "reason": reason,
            },
        )
