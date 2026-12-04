"""FlowGuard AI - Agent 2: Incident Agent."""

from agents.base_agent import BaseAgent


class IncidentAgent(BaseAgent):
    def __init__(self):
        super().__init__("IncidentAgent")

    def analyze(self, traffic_data: dict) -> dict:
        level = traffic_data.get("congestion_level", "LOW")
        total = traffic_data.get("total_vehicle_count", 0)
        findings = []
        recommendations = []

        if level == "CRITICAL" or total >= 40:
            findings.append(
                "Possible Anomaly – Requires Verification: Abnormally high vehicle concentration detected."
            )
            recommendations.append("Operator should visually inspect junction feed for possible incident.")
            status = "ALERT"
        else:
            findings.append("No abnormal traffic patterns detected.")
            status = "OK"

        return self._build_output(status, findings, recommendations, {"congestion_level": level, "total": total})
