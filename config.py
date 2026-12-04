"""
FlowGuard AI - Central Configuration
Contains junction settings, prototype thresholds, safety rules, and UI theme constants.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"

# Junction Configuration
DEFAULT_JUNCTION_ID = "JUNCTION_01"
SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")

# Computer Vision Configuration
YOLO_MODEL_PATH = "yolov8n.pt"
DEFAULT_CONF_THRESHOLD = 0.35
VEHICLE_CLASS_MAP = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
SUPPORTED_VEHICLE_CATEGORIES = ("car", "bus", "truck", "motorcycle", "auto-rickshaw")
DEFAULT_REGION_AREA = 50.0  # Prototype area unit for density calculation
DEFAULT_SIGNAL_GREEN_SEC = 40

# Prototype Junction Coordinates for Command Centre Map (Demo Layout)
JUNCTION_LOCATIONS = {
    "JUNCTION_01": {"name": "Junction 01 (Main)", "lat": 12.9716, "lon": 77.5946},
    "JUNCTION_02": {"name": "Junction 02 (North)", "lat": 12.9780, "lon": 77.5990},
    "JUNCTION_03": {"name": "Junction 03 (East)", "lat": 12.9700, "lon": 77.6050},
}

# Prototype Thresholds (Require calibration for real-world deployment)
CONGESTION_THRESHOLDS = {
    "LOW": 0.20,
    "MODERATE": 0.45,
    "HIGH": 0.70,
    "CRITICAL": 1.00,
}

# Safety Engine Constraints
SAFETY_RULES = {
    "MIN_GREEN_SEC": 15,
    "MAX_GREEN_SEC": 90,
    "MIN_PEDESTRIAN_SEC": 10,
    "REQUIRE_HUMAN_APPROVAL": True,
}

# UI Theme Colors (Matched to FlowGuard AI Command Centre)
THEME_COLORS = {
    "background": "#08111f",
    "card_bg": "#101d30",
    "panel_alt": "#14243a",
    "border_line": "#263a53",
    "accent_blue": "#3B82F6",
    "accent_cyan": "#45d6e8",
    "text_primary": "#eef5ff",
    "text_muted": "#a9bad0",
    "status_normal": "#73e0b0",
    "status_warning": "#F59E0B",
    "status_critical": "#EF4444",
}
