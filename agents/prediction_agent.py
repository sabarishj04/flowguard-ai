"""FlowGuard AI - Agent 3: Prediction Agent."""

from agents.base_agent import BaseAgent
from modules.congestion_prediction import predict_congestion


class PredictionAgent(BaseAgent):
    def __init__(self):
        super().__init__("PredictionAgent")

    def analyze(self, traffic_data: dict) -> dict:
        history = traffic_data.get("history", [])
        pred = predict_congestion(traffic_data, history)
        findings = [
            f"Short-term trend: {pred['trend']}; predicted level: {pred['predicted_level']}.",
            pred["confidence_note"],
        ]
        recommendations = []
        if pred["trend"] == "RISING":
            recommendations.append("Prepare proactive green-time adjustment for congested approach.")
        return self._build_output("OK", findings, recommendations, pred)
