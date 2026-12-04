"""Unit tests for accuracy upgrades: single count, majority vote, direction, ROI, min-3-frames."""

from modules.vehicle_tracking import TrackStateManager
from modules.vehicle_counting import count_directional_crossings
from modules.vehicle_detection import _inside_roi


def test_vehicle_counted_only_once_and_duplicate_prevented():
    crossed = set()
    prev = {1: (100.0, 170.0)}
    tracks = [{"vehicle_id": 1, "bounding_box": [90, 150, 110, 190], "eligible": True}]
    total, dups = count_directional_crossings(tracks, prev, line_y=180, crossed_ids=crossed, direction="down")
    assert total == 1 and dups == 0
    # Cross again -> duplicate prevented
    total2, dups2 = count_directional_crossings(tracks, prev, line_y=180, crossed_ids=crossed, direction="down")
    assert total2 == 1 and dups2 == 1


def test_class_majority_voting_confidence_weighted():
    mgr = TrackStateManager(processing_fps=10.0, min_frames=1)
    mgr.update([{"vehicle_id": 7, "class_name": "truck", "confidence": 0.46, "bounding_box": [0, 0, 50, 50]}])
    mgr.update([{"vehicle_id": 7, "class_name": "car", "confidence": 0.90, "bounding_box": [0, 0, 50, 50]}])
    out = mgr.update([{"vehicle_id": 7, "class_name": "car", "confidence": 0.85, "bounding_box": [0, 0, 50, 50]}])
    assert out[0]["class_name"] == "car"


def test_line_crossing_direction_up_vs_down():
    crossed = set()
    prev = {2: (100.0, 200.0)}
    tracks = [{"vehicle_id": 2, "bounding_box": [90, 130, 110, 160], "eligible": True}]
    # Moving up should NOT count for direction='down'
    total_down, _ = count_directional_crossings(tracks, prev, line_y=180, crossed_ids=crossed, direction="down")
    assert total_down == 0
    # Moving up SHOULD count for direction='up'
    total_up, _ = count_directional_crossings(tracks, prev, line_y=180, crossed_ids=crossed, direction="up")
    assert total_up == 1


def test_roi_polygon_filter():
    roi = [(0, 0), (200, 0), (200, 200), (0, 200)]
    assert _inside_roi((100.0, 100.0), roi) is True
    assert _inside_roi((250.0, 250.0), roi) is False


def test_min_3_frames_rule():
    mgr = TrackStateManager(processing_fps=10.0, min_frames=3)
    d = [{"vehicle_id": 9, "class_name": "car", "confidence": 0.8, "bounding_box": [10, 10, 40, 40]}]
    assert mgr.update(d)[0]["eligible"] is False
    assert mgr.update(d)[0]["eligible"] is False
    assert mgr.update(d)[0]["eligible"] is True
