"""Unit tests for Master Upgrade features: emergency intelligence, line-crossing, queue length, and MAE."""

from modules.emergency_intelligence import detect_emergency_vehicles, generate_emergency_priority_alert
from modules.vehicle_counting import count_line_crossings, estimate_queue_length
from modules.congestion_prediction import predict_congestion


def test_emergency_vehicle_detection_and_alert():
    dets = [{"class_name": "ambulance", "confidence": 0.88, "lane": "North", "bounding_box": [0, 0, 10, 10]}]
    emg = detect_emergency_vehicles(dets)
    assert len(emg) == 1
    alert = generate_emergency_priority_alert(emg)
    assert alert["requires_human_approval"] is True
    assert "North" in alert["proposed_action"]


def test_line_crossing_and_queue_length():
    crossed = set()
    tracks = [
        {"vehicle_id": 1, "bounding_box": [10, 200, 50, 260]},
        {"vehicle_id": 2, "bounding_box": [60, 50, 100, 90]},
    ]
    assert count_line_crossings(tracks, line_y=180, crossed_ids=crossed) == 1
    assert estimate_queue_length(4) == 24.0


def test_prediction_mae_when_history_sufficient():
    curr = {"total_vehicle_count": 20, "congestion_level": "MODERATE"}
    hist = [{"total_vehicle_count": 10}, {"total_vehicle_count": 14}, {"total_vehicle_count": 18}]
    pred = predict_congestion(curr, hist)
    assert pred["mae_vehicles"] is not None
