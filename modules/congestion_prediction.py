"""
FlowGuard AI - Congestion Prediction Module
Transparent rule-based short-term trend analysis (not a trained ML model).
"""


def estimate_next_traffic_state(traffic_history: list[dict]) -> str:
    """Estimate next-window state from recent traffic snapshots."""
    if not traffic_history or len(traffic_history) < 2:
        return "INSUFFICIENT_DATA"
    counts = [snap.get("total_vehicle_count", 0) for snap in traffic_history[-5:]]
    delta = counts[-1] - counts[0]
    if delta > 3:
        return "RISING"
    if delta < -3:
        return "FALLING"
    return "STABLE"


def predict_congestion(current_traffic: dict, historical_data: list[dict]) -> dict:
    """
    Estimate short-term traffic build-up using rule-based trend analysis.
    Explicitly notes heuristic limitations.
    """
    history = list(historical_data) + [current_traffic]
    trend = estimate_next_traffic_state(history)
    current_level = current_traffic.get("congestion_level", "LOW")

    predicted_level = current_level
    if trend == "RISING" and current_level == "LOW":
        predicted_level = "MODERATE"
    elif trend == "RISING" and current_level == "MODERATE":
        predicted_level = "HIGH"
    elif trend == "RISING" and current_level == "HIGH":
        predicted_level = "CRITICAL"

    return {
        "trend": trend,
        "predicted_level": predicted_level,
        "confidence_note": "Rule-based heuristic over recent snapshots; not a trained ML model.",
    }
