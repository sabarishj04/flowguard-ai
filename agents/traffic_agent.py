"""FlowGuard AI - Agent 1: Traffic Agent."""

from agents.base_agent import BaseAgent


class TrafficAgent(BaseAgent):
    def __init__(self):
        super().__init__("TrafficAgent")

    def analyze(self, traffic_data: dict) -> dict:
        total = traffic_data.get("total_vehicle_count", 0)
        level = traffic_data.get("congestion_level", "LOW")
        lane_stats = traffic_data.get("lane_statistics") or {}

        findings = [f"Total vehicles: {total}; overall congestion: {level}."]
        recommendations = []
        evidence = {"total_vehicle_count": total, "congestion_level": level}

        if lane_stats:
            max_lane = max(lane_stats, key=lambda l: lane_stats[l].get("density", 0))
            max_density = lane_stats[max_lane].get("density", 0)
            mean_density = sum(v.get("density", 0) for v in lane_stats.values()) / max(len(lane_stats), 1)
            imbalance = round(max_density / mean_density, 2) if mean_density > 0 else 1.0
            evidence["max_lane"] = max_lane
            evidence["imbalance_ratio"] = imbalance
            findings.append(f"Highest load on {max_lane} lane (density {max_density}, imbalance {imbalance}x).")
            if level in ("HIGH", "CRITICAL"):
                recommendations.append(f"Prioritise {max_lane}bound flow.")
        else:
            findings.append("Lane-wise breakdown unavailable (lane regions not configured).")

        return self._build_output("OK", findings, recommendations, evidence)
