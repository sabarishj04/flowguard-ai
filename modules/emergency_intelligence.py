"""
FlowGuard AI - Emergency Vehicle Intelligence Module
Detects emergency vehicles when supported by the model and proposes priority recommendations.
Note: Standard COCO YOLOv8n does not include dedicated 'ambulance' or 'fire truck' classes;
requires a custom-trained model for reliable emergency vehicle detection.
"""

from datetime import datetime, timezone

EMERGENCY_CLASSES = {"ambulance", "fire truck", "fire_truck"}


def detect_emergency_vehicles(detections: list[dict]) -> list[dict]:
    """Filter detections for emergency vehicle classes if present."""
    return [d for d in detections if str(d.get("class_name", "")).lower() in EMERGENCY_CLASSES]


def generate_emergency_priority_alert(
    emergency_detections: list[dict],
    junction_id: str = "JUNCTION_01",
) -> dict | None:
    """Generate an advisory emergency priority recommendation requiring human approval."""
    if not emergency_detections:
        return None
    first = emergency_detections[0]
    lane = first.get("lane") or "Unassigned"
    return {
        "junction_id": junction_id,
        "vehicle_type": first.get("class_name", "emergency_vehicle"),
        "lane": lane,
        "confidence": first.get("confidence", 0.0),
        "proposed_action": f"Advisory: Prioritise {lane} approach for emergency vehicle.",
        "requires_human_approval": True,
        "validation_note": "Requires custom-trained emergency model for reliable real-world use.",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
