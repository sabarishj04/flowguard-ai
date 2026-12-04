"""
FlowGuard AI - Intelligent Traffic Management Command Centre
"""

import os
import time
import cv2
import streamlit as st
import config
from modules.video_input import validate_video, load_uploaded_video, get_video_metadata
from modules.video_processor import open_video, read_frame, release_video
from modules.vehicle_detection import load_detection_model, detect_vehicles, draw_detection_boxes
from modules.vehicle_tracking import initialize_tracker, track_detections
from modules.vehicle_counting import count_vehicles, count_by_category
from modules.traffic_analytics import generate_traffic_summary, calculate_traffic_density
from modules.agent_orchestrator import generate_final_decision
from database.db import log_decision, fetch_decision_history
from utils.visualisation import (
    build_category_chart,
    build_lane_density_chart,
    build_traffic_map,
    build_trend_chart,
    build_congestion_heatmap,
)

st.set_page_config(
    page_title="FlowGuard AI | Traffic Command Centre",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def get_cached_yolo_model():
    """Cache YOLO model in memory across reruns for fast inference."""
    return load_detection_model()


st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {config.THEME_COLORS["background"]};
            color: {config.THEME_COLORS["text_primary"]};
        }}
        div[data-testid="stMetric"] {{
            background: linear-gradient(145deg, {config.THEME_COLORS["card_bg"]}, {config.THEME_COLORS["panel_alt"]});
            border: 1px solid {config.THEME_COLORS["border_line"]};
            border-radius: 12px;
            padding: 14px 16px;
        }}
        .demo-badge {{
            background-color: {config.THEME_COLORS["panel_alt"]};
            color: {config.THEME_COLORS["accent_cyan"]};
            border: 1px solid {config.THEME_COLORS["border_line"]};
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.5px;
        }}
        .status-online {{
            color: {config.THEME_COLORS["status_normal"]};
            font-weight: 700;
            font-size: 0.85rem;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

SIMULATED_DEMO_DATA = {
    "junction_id": config.DEFAULT_JUNCTION_ID,
    "total_vehicle_count": 24,
    "vehicle_categories": {
        "car": 14,
        "bus": 2,
        "truck": 1,
        "motorcycle": 5,
        "auto-rickshaw": 2,
    },
    "lane_statistics": {
        "North": {"count": 10, "density": 0.45, "congestion": "HIGH"},
        "South": {"count": 6, "density": 0.25, "congestion": "MODERATE"},
        "East": {"count": 4, "density": 0.15, "congestion": "LOW"},
        "West": {"count": 4, "density": 0.15, "congestion": "LOW"},
    },
    "congestion_level": "HIGH",
    "history": [
        {"total_vehicle_count": 16},
        {"total_vehicle_count": 19},
        {"total_vehicle_count": 22},
    ],
}

if "incidents" not in st.session_state:
    st.session_state["incidents"] = [
        {
            "id": "INC-001",
            "type": "Possible Queue Spike (Simulated)",
            "severity": "MODERATE",
            "junction": "JUNCTION_01",
            "timestamp": "2026-12-04 14:20:00",
            "confidence": 0.68,
            "status": "ACTIVE",
        }
    ]


def _get_active_data() -> tuple[dict, bool]:
    snapshot = st.session_state.get("latest_snapshot")
    if snapshot:
        return snapshot, True
    return SIMULATED_DEMO_DATA, False


def _get_active_decision() -> tuple[dict, bool]:
    data, is_real = _get_active_data()
    return generate_final_decision(data), is_real


def render_sidebar() -> str:
    st.sidebar.title("🚦 FlowGuard AI")
    st.sidebar.caption("Intelligent Traffic Command Centre")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Junction Monitoring",
            "Vehicle Analytics",
            "Congestion Prediction",
            "Incident Alerts",
            "Multi-Agent Activity",
            "Traffic Recommendations",
            "Decision History",
        ],
    )
    st.sidebar.divider()
    st.sidebar.caption("Advisory & Simulation Only — No real-world traffic signal control.")
    return page


def render_overview():
    st.header("Command Centre Overview")
    data, is_real = _get_active_data()
    badge = "UPLOADED VIDEO DATA" if is_real else "SIMULATED DEMO DATA"
    st.markdown(f'<span class="demo-badge">{badge}</span>', unsafe_allow_html=True)
    st.write("")

    avg_density = calculate_traffic_density(data["total_vehicle_count"])
    active_alerts = 1 if data["congestion_level"] in ("HIGH", "CRITICAL") else 0
    critical_inc = sum(1 for i in st.session_state["incidents"] if i["status"] == "ACTIVE" and i["severity"] == "CRITICAL")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Active Junctions", "1 (MVP)")
    c2.metric("Total Vehicles", data["total_vehicle_count"])
    c3.metric("Avg Density", f"{avg_density:.2f}")
    c4.metric("Congestion Alerts", active_alerts)
    c5.metric("Critical Incidents", critical_inc)
    c6.metric("System Health", "ONLINE")

    st.subheader("Junction Status Map (Prototype Layout)")
    junction_statuses = {
        "JUNCTION_01": data["congestion_level"],
        "JUNCTION_02": "MODERATE",
        "JUNCTION_03": "LOW",
    }
    st.plotly_chart(build_traffic_map(junction_statuses), use_container_width=True)
    st.plotly_chart(build_category_chart(data["vehicle_categories"]), use_container_width=True)


def render_junction_monitoring():
    st.header("Junction Monitoring & Video Input")
    col_a, col_b = st.columns(2)
    with col_a:
        rtsp_url = st.text_input("Authorised CCTV / RTSP Stream URL (Optional)", placeholder="rtsp://...")
        if rtsp_url and st.button("Connect & Count Live Stream"):
            model = get_cached_yolo_model()
            if model is None:
                st.error("YOLO model unavailable.")
            else:
                try:
                    cap = open_video(rtsp_url)
                    ret, frame = read_frame(cap)
                    release_video(cap)
                    if not ret or frame is None:
                        st.error("Unable to read frame from stream URL.")
                    else:
                        dets = detect_vehicles(frame, model)
                        annotated = draw_detection_boxes(frame, dets)
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Live Stream: {len(dets)} vehicles", use_container_width=True)
                        st.session_state["latest_snapshot"] = generate_traffic_summary(
                            count_vehicles(dets), count_by_category(dets), source_type="LIVE"
                        )
                        st.success(f"Live stream counted {len(dets)} vehicles.")
                except Exception as exc:
                    st.error(f"Stream connection failed safely: {exc}")

        cam_img = st.camera_input("Or Capture from Device Camera")
        if cam_img is not None:
            model = get_cached_yolo_model()
            if model is None:
                st.error("YOLO model unavailable.")
            else:
                import numpy as np
                file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
                frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if frame is not None:
                    dets = detect_vehicles(frame, model)
                    annotated = draw_detection_boxes(frame, dets)
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Camera: {len(dets)} vehicles", use_container_width=True)
                    st.session_state["latest_snapshot"] = generate_traffic_summary(
                        count_vehicles(dets), count_by_category(dets), source_type="LIVE"
                    )
                    st.success(f"Camera counted {len(dets)} vehicles.")

    with col_b:
        sample_path = config.ASSETS_DIR / "sample_traffic.mp4"
        if sample_path.exists() and st.button("Load Sample Traffic Video (1-Click Demo)"):
            st.video(str(sample_path))
            st.info("Sample video loaded. Upload an MP4/AVI/MOV below for custom YOLO detection.")

    uploaded = st.file_uploader("Upload Traffic Video (MP4, AVI, MOV)", type=["mp4", "avi", "mov"])
    if uploaded is not None:
        is_valid, msg = validate_video(uploaded)
        if not is_valid:
            st.error(msg)
            return
        st.success(msg)
        meta = get_video_metadata(uploaded)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Resolution", f"{meta['width']}x{meta['height']}")
        c2.metric("FPS", meta["fps"])
        c3.metric("Frames", meta["frame_count"])
        c4.metric("Duration (s)", meta["duration_sec"])
        st.video(uploaded)

        if st.button("Run Vehicle Detection (YOLO)"):
            model = get_cached_yolo_model()
            if model is None:
                st.error("YOLO model unavailable. Ensure `ultralytics` is installed.")
                return
            video_path = None
            try:
                video_path = load_uploaded_video(uploaded)
                cap = open_video(video_path)
                tracker = initialize_tracker()
                frame_placeholder = st.empty()
                progress = st.progress(0, text="Analysing video frames...")

                total_frames = max(1, meta.get("frame_count", 30))
                sample_step = max(1, min(5, total_frames // 15))
                seen_ids: set[int] = set()
                last_cats = {name: 0 for name in config.SUPPORTED_VEHICLE_CATEGORIES}
                last_count = 0
                idx = 0
                processed_count = 0

                while True:
                    ret, frame = read_frame(cap)
                    if not ret or frame is None or processed_count >= 45:
                        break
                    if idx % sample_step == 0:
                        detections = detect_vehicles(frame, model, conf_threshold=0.25)
                        detections, _ = track_detections(detections, frame, tracker)
                        for d in detections:
                            if d.get("vehicle_id") is not None:
                                seen_ids.add(d["vehicle_id"])
                        last_cats = count_by_category(detections)
                        last_count = count_vehicles(detections)
                        annotated = draw_detection_boxes(frame, detections)
                        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                        frame_placeholder.image(
                            annotated_rgb,
                            caption=f"Frame {idx} — {last_count} vehicles detected (Slow-Mo Accuracy Mode)",
                            use_container_width=True,
                        )
                        progress.progress(min(1.0, (idx + 1) / total_frames), text=f"Analysing frame {idx}/{total_frames}")
                        processed_count += 1
                        time.sleep(0.15)
                    idx += 1

                release_video(cap)
                progress.empty()
                final_count = len(seen_ids) if seen_ids else last_count
                st.session_state["latest_snapshot"] = generate_traffic_summary(
                    total_count=final_count,
                    categories=last_cats,
                    source_type="UPLOADED",
                )
                st.success(f"Running video analysis complete: {final_count} unique tracked vehicles. Dashboard updated.")

                snap = st.session_state["latest_snapshot"]
                dec = generate_final_decision(snap)["final_recommendation"]
                report_md = (
                    f"# FlowGuard AI - Traffic Analysis Report\n\n"
                    f"- **Junction:** {snap['junction_id']}\n"
                    f"- **Source:** {snap['source_type']}\n"
                    f"- **Timestamp:** {snap['timestamp']}\n"
                    f"- **Total Unique Vehicles:** {snap['total_vehicle_count']}\n"
                    f"- **Congestion Level:** {snap['congestion_level']}\n"
                    f"- **Vehicle Categories:** {snap['vehicle_categories']}\n"
                    f"- **Proposed Action:** {dec['proposed_action']}\n"
                    f"- **Safety Status:** {dec['safety_status']}\n"
                )
                with st.expander("View Generated Analysis Report", expanded=True):
                    st.markdown(report_md)
                st.download_button(
                    "Download Analysis Report (.md)",
                    data=report_md,
                    file_name="flowguard_traffic_report.md",
                    mime="text/markdown",
                )
            except Exception as exc:
                st.error(f"Video processing failed safely: {exc}")
            finally:
                if video_path and os.path.exists(video_path):
                    os.remove(video_path)


def render_vehicle_analytics():
    st.header("Vehicle Analytics")
    data, is_real = _get_active_data()
    badge = "UPLOADED VIDEO DATA" if is_real else "SIMULATED DEMO DATA"
    st.markdown(f'<span class="demo-badge">{badge}</span>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_category_chart(data["vehicle_categories"]), use_container_width=True)
    with c2:
        if data.get("lane_statistics"):
            st.plotly_chart(build_lane_density_chart(data["lane_statistics"]), use_container_width=True)
        else:
            st.info("Lane-wise counts are not shown because lane regions have not been configured.")


def render_congestion_prediction():
    st.header("Congestion Prediction")
    decision, is_real = _get_active_decision()
    data, _ = _get_active_data()
    badge = "UPLOADED VIDEO DATA" if is_real else "SIMULATED DEMO DATA"
    st.markdown(f'<span class="demo-badge">{badge}</span>', unsafe_allow_html=True)

    pred_agent = next((a for a in decision["agent_results"] if a["agent_name"] == "PredictionAgent"), None)
    ev = pred_agent["evidence"] if pred_agent else {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Level", data["congestion_level"])
    c2.metric("5-Min Prediction", ev.get("prediction_5min", data["congestion_level"]))
    c3.metric("10-Min Prediction", ev.get("prediction_10min", data["congestion_level"]))
    c4.metric("Heuristic Confidence", f"{int(ev.get('confidence', 0.4) * 100)}%")
    st.caption(ev.get("confidence_note", "Rule-based heuristic; not a trained ML model."))

    counts = [h["total_vehicle_count"] for h in data.get("history", [])] + [data["total_vehicle_count"]]
    st.plotly_chart(build_trend_chart(counts), use_container_width=True)
    if data.get("lane_statistics"):
        st.plotly_chart(build_congestion_heatmap(data["lane_statistics"]), use_container_width=True)


def render_incident_alerts():
    st.header("Incident Alerts")
    st.markdown('<span class="demo-badge">SIMULATED / ANOMALY LOG</span>', unsafe_allow_html=True)
    for idx, inc in enumerate(st.session_state["incidents"]):
        with st.expander(f"[{inc['severity']}] {inc['type']} — {inc['status']}", expanded=True):
            st.write(f"**Junction:** {inc['junction']} | **Timestamp:** {inc['timestamp']} | **Confidence:** {inc['confidence']}")
            col1, col2 = st.columns(2)
            if col1.button("Acknowledge", key=f"ack_{idx}"):
                st.session_state["incidents"][idx]["status"] = "ACKNOWLEDGED"
                st.rerun()
            if col2.button("Resolve", key=f"res_{idx}"):
                st.session_state["incidents"][idx]["status"] = "RESOLVED"
                st.rerun()


def render_agent_activity():
    st.header("Multi-Agent Activity")
    decision, is_real = _get_active_decision()
    badge = "UPLOADED VIDEO DATA" if is_real else "SIMULATED DEMO DATA"
    st.markdown(f'<span class="demo-badge">{badge}</span>', unsafe_allow_html=True)
    for ag in decision["agent_results"]:
        with st.expander(f"{ag['agent_name']} — {ag['status']}", expanded=True):
            for f in ag["findings"]:
                st.write(f"- {f}")
            st.json(ag["evidence"])


def render_recommendations():
    st.header("Traffic Recommendations")
    decision, is_real = _get_active_decision()
    badge = "UPLOADED VIDEO DATA" if is_real else "SIMULATED DEMO DATA"
    st.markdown(f'<span class="demo-badge">{badge}</span>', unsafe_allow_html=True)

    rec = decision["final_recommendation"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Current Green Timing", f"{rec.get('current_timing_sec', 40)}s")
    c2.metric("Proposed Green Timing", f"{rec.get('proposed_timing_sec', 40)}s")
    c3.metric("Confidence Score", f"{int(rec.get('confidence_score', 0.7) * 100)}%")

    st.info(f"**Proposed Action (Simulated Only):** {rec['proposed_action']}")
    st.write(f"**Explanation:** {rec['reason']}")
    st.write(f"**Safety Validation:** `{rec['safety_status']}` | **Requires Human Approval:** `{rec['requires_human_approval']}`")

    col1, col2 = st.columns(2)
    if col1.button("Approve Recommendation (Simulated)"):
        log_decision(rec, "APPROVED_BY_OPERATOR")
        st.success("Recommendation approved and logged to Decision History.")
    if col2.button("Reject Recommendation (Simulated)"):
        log_decision(rec, "REJECTED_BY_OPERATOR")
        st.error("Recommendation rejected and logged to Decision History.")


def render_decision_history():
    st.header("Decision History")
    rows = fetch_decision_history(limit=50)
    if not rows:
        st.info("No operator decisions logged yet. Approve or reject a recommendation to record it here.")
    else:
        st.dataframe(rows, use_container_width=True)


def main():
    page = render_sidebar()
    if page == "Overview":
        render_overview()
    elif page == "Junction Monitoring":
        render_junction_monitoring()
    elif page == "Vehicle Analytics":
        render_vehicle_analytics()
    elif page == "Congestion Prediction":
        render_congestion_prediction()
    elif page == "Incident Alerts":
        render_incident_alerts()
    elif page == "Multi-Agent Activity":
        render_agent_activity()
    elif page == "Traffic Recommendations":
        render_recommendations()
    elif page == "Decision History":
        render_decision_history()


if __name__ == "__main__":
    main()
