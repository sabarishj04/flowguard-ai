"""
FlowGuard AI - Vehicle Detection Module
Uses pretrained YOLOv8 to detect cars, motorcycles, buses, and trucks.
"""

from datetime import datetime, timezone
import cv2
import numpy as np
import config

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


def load_detection_model(model_path: str = config.YOLO_MODEL_PATH):
    """
    Load pretrained YOLO model. Returns None if ultralytics is unavailable or loading fails.
    Never claims success if the model failed to load.
    """
    if YOLO is None:
        return None
    try:
        return YOLO(model_path)
    except Exception:
        return None


def filter_vehicle_classes(
    results,
    conf_threshold: float = config.DEFAULT_CONF_THRESHOLD,
) -> list[dict]:
    """
    Filter raw YOLO results to supported vehicle classes (car, motorcycle, bus, truck)
    above conf_threshold and return standardised Vehicle Detection dicts.
    """
    detections: list[dict] = []
    if not results:
        return detections

    now_iso = datetime.now(timezone.utc).isoformat()
    for res in results:
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            if cls_id not in config.VEHICLE_CLASS_MAP or conf < conf_threshold:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            detections.append(
                {
                    "vehicle_id": None,
                    "class_name": config.VEHICLE_CLASS_MAP[cls_id],
                    "confidence": round(conf, 3),
                    "bounding_box": [x1, y1, x2, y2],
                    "lane": None,
                    "timestamp": now_iso,
                }
            )
    return detections


def detect_vehicles(
    frame: np.ndarray,
    model,
    conf_threshold: float = 0.20,
) -> list[dict]:
    """Run YOLO inference at higher resolution (imgsz=1280) to catch smaller/distant vehicles."""
    if model is None or frame is None:
        return []
    results = model.predict(frame, imgsz=1280, conf=conf_threshold, verbose=False)
    return filter_vehicle_classes(results, conf_threshold=conf_threshold)


def draw_detection_boxes(
    frame: np.ndarray,
    detections: list[dict],
    trajectories: dict[int, list[tuple[int, int]]] | None = None,
    counting_line_y: int | None = None,
    counted_ids: set[int] | None = None,
) -> np.ndarray:
    """Draw bounding boxes, IDs, trajectories, counting line, and counted status."""
    annotated = frame.copy()
    if counting_line_y is not None:
        h, w = annotated.shape[:2]
        cv2.line(annotated, (0, counting_line_y), (w, counting_line_y), (0, 215, 255), 2)

    for det in detections:
        x1, y1, x2, y2 = det["bounding_box"]
        vid = det.get("vehicle_id")
        is_counted = vid is not None and counted_ids is not None and vid in counted_ids
        label = f"{det['class_name']} {det['confidence']:.2f}"
        if vid is not None:
            label = f"#{vid} {label}" + (" [COUNTED]" if is_counted else "")
        color = (115, 224, 176) if is_counted else (232, 214, 69)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        if trajectories and vid in trajectories and len(trajectories[vid]) > 1:
            pts = np.array(trajectories[vid], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [pts], False, color, 2)
    return annotated
