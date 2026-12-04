"""Unit tests for vehicle_counting and traffic_analytics modules."""

from modules.vehicle_counting import count_vehicles, count_by_category, count_by_lane
from modules.traffic_analytics import (
    calculate_traffic_density,
    calculate_congestion_level,
    generate_traffic_summary,
)


def test_counting_and_categories():
    detections = [
        {"class_name": "car", "bounding_box": [10, 10, 50, 50]},
        {"class_name": "car", "bounding_box": [60, 10, 100, 50]},
        {"class_name": "bus", "bounding_box": [120, 10, 180, 70]},
    ]
    assert count_vehicles(detections) == 3
    cats = count_by_category(detections)
    assert cats == {"car": 2, "bus": 1, "truck": 0, "motorcycle": 0, "auto-rickshaw": 0}


def test_lane_counting_empty_config_returns_empty():
    detections = [{"class_name": "car", "bounding_box": [10, 10, 50, 50]}]
    assert count_by_lane(detections, None) == {}
    assert count_by_lane(detections, {}) == {}


def test_congestion_classification_boundaries():
    assert calculate_congestion_level(0.10) == "LOW"
    assert calculate_congestion_level(0.30) == "MODERATE"
    assert calculate_congestion_level(0.60) == "HIGH"
    assert calculate_congestion_level(0.95) == "CRITICAL"


def test_generate_traffic_summary_schema():
    snap = generate_traffic_summary(5, {"car": 5, "motorcycle": 0, "bus": 0, "truck": 0})
    assert snap["junction_id"] == "JUNCTION_01"
    assert snap["total_vehicle_count"] == 5
    assert snap["congestion_level"] == "LOW"
    assert "timestamp" in snap
