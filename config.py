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
# Note: yolov8n.pt is kept as default for Render 512MB RAM compatibility;
# set to "yolov8s.pt" or "yolov8m.pt" locally for higher recall.
YOLO_MODEL_PATH = "yolov8n.pt"
DEFAULT_CONF_THRESHOLD = 0.25
PER_CLASS_CONF_THRESHOLDS = {
    "car": 0.30,
    "motorcycle": 0.25,
    "bus": 0.45,
    "truck": 0.45,
}
VEHICLE_CLASS_MAP = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
SUPPORTED_VEHICLE_CATEGORIES = ("car", "bus", "truck", "motorcycle", "auto-rickshaw")
DEFAULT_REGION_AREA = 50.0  # Prototype area unit for density calculation
DEFAULT_SIGNAL_GREEN_SEC = 40

# Prototype Junction Coordinates for Command Centre Map
JUNCTION_LOCATIONS = {
    "JUNCTION_01": {"name": "Coimbatore (Gandhipuram)", "city": "Coimbatore", "lat": 11.0168, "lon": 76.9558},
    "JUNCTION_02": {"name": "Bengaluru (Electronic City)", "city": "Bengaluru", "lat": 12.8456, "lon": 77.6603},
    "JUNCTION_03": {"name": "Chennai (Kathipara)", "city": "Chennai", "lat": 13.0067, "lon": 80.2035},
    "JUNCTION_04": {"name": "Hyderabad (HITEC City)", "city": "Hyderabad", "lat": 17.4435, "lon": 78.3772},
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
