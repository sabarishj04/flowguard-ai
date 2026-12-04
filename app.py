"""
FlowGuard AI - Streamlit Command Centre Dashboard (Phase 3 Foundation)
"""

import os
import cv2
import streamlit as st
import config
from modules.video_input import validate_video, load_uploaded_video, get_video_metadata
from modules.video_processor import open_video, read_frame, release_video
from modules.vehicle_detection import load_detection_model, detect_vehicles, draw_detection_boxes
from modules.vehicle_tracking import initialize_tracker, track_detections
from modules.vehicle_counting import count_vehicles, count_by_category
from modules.traffic_analytics import generate_traffic_summary
from modules.agent_orchestrator import generate_final_decision
from database.db import log_decision, fetch_decision_history
from utils.visualisation import build_category_chart, build_lane_density_chart

st.set_page_config(
    page_title="FlowGuard AI | Traffic Command Centre",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark-navy command centre styling
st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {config.THEME_COLORS["background"]};
            color: {config.THEME_COLORS["text_primary"]};
        }}
        .metric-card {{
            background-color: {config.THEME_COLORS["card_bg"]};
            border: 1px solid {config.THEME_COLORS["border_line"]};
            border-radius: 13px;
            padding: 16px;
        }}
        .demo-badge {{
            background-color: {config.THEME_COLORS["panel_alt"]};
            color: {config.THEME_COLORS["accent_cyan"]};
            border: 1px solid {config.THEME_COLORS["border_line"]};
            padding: 3px 10px;
            border-radius: 6px;
            font-size: 0.75rem;
            font-weight: 700;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Simulated demo data (explicitly labelled in UI)
SIMULATED_DEMO_DATA = {
    "junction_id": config.DEFAULT_JUNCTION_ID,
    "total_vehicle_count": 24,
    "vehicle_categories": {"car": 16, "motorcycle": 5, "bus": 2, "truck": 1},
    "lane_statistics": {
        "North": {"count": 10, "density": 0.45, "congestion": "HIGH"},
        "South": {"count": 6, "density": 0.25, "congestion": "MODERATE"},
        "East": {"count": 4, "density": 0.15, "congestion": "LOW"},
        "West": {"count": 4, "density": 0.15, "congestion": "LOW"},
    },
    "congestion_level": "HIGH",
    "agents": [
        {"name": "Traffic Agent", "status": "STANDBY (DEMO)", "summary": "North lane load elevated (0.45)."},
        {"name": "Incident Agent", "status": "STANDBY (DEMO)", "summary": "No anomalies detected."},
        {"name": "Prediction Agent", "status": "STANDBY (DEMO)", "summary": "Short-term build-up expected on Northbound."},
        {"name": "Coordination Agent", "status": "STANDBY (DEMO)", "summary": "Proposes +10s simulated green for North."},
        {"name": "Safety Agent", "status": "APPROVED (DEMO)", "summary": "Within [15s, 90s] bounds; pedestrian phase safe."},
    ],
}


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
    st.sidebar.info("Mode: **MVP Foundation**\n\nYOLO detection & live agents will be enabled in the next phase.")
    return page


def render_overview():
    st.header("Overview")
    snapshot = st.session_state.get("latest_snapshot")
    if snapshot:
        st.markdown('<span class="demo-badge">UPLOADED VIDEO DATA</span>', unsafe_allow_html=True)
        data = snapshot
    else:
        st.markdown('<span class="demo-badge">SIMULATED DEMO DATA</span>', unsafe_allow_html=True)
        data = SIMULATED_DEMO_DATA
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Junction", data["junction_id"])
    c2.metric("Total Vehicles", data["total_vehicle_count"])
    c3.metric("Congestion Status", data["congestion_level"])
    c4.metric("Safety Validation", "PENDING" if snapshot else "APPROVED (DEMO)")


def render_junction_monitoring():
    st.header("Junction Monitoring & Video Input")
    sample_path = config.ASSETS_DIR / "sample_traffic.mp4"
    if sample_path.exists() and st.button("Load Sample Traffic Video (1-Click Demo)"):
        st.video(str(sample_path))
        st.info("Sample video loaded. Upload your own MP4/AVI/MOV below for custom YOLO detection.")

    uploaded = st.file_uploader(
        "Upload Traffic Video (MP4, AVI, MOV)",
        type=["mp4", "avi", "mov"],
    )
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
            model = load_detection_model()
            if model is None:
                st.error("YOLO model unavailable. Ensure `ultralytics` is installed (`pip install ultralytics`).")
                return
            video_path = load_uploaded_video(uploaded)
            try:
                cap = open_video(video_path)
                ret, frame = read_frame(cap)
                release_video(cap)
                if not ret or frame is None:
                    st.error("Could not read frame from video.")
                    return
                detections = detect_vehicles(frame, model)
                tracker = initialize_tracker()
                detections, _ = track_detections(detections, frame, tracker)
                annotated = draw_detection_boxes(frame, detections)
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                st.image(annotated_rgb, caption=f"Detected {len(detections)} vehicles (sample frame)", use_container_width=True)

                total = count_vehicles(detections)
                cats = count_by_category(detections)
                st.session_state["latest_snapshot"] = generate_traffic_summary(
                    total_count=total,
                    categories=cats,
                    source_type="UPLOADED",
                )
                st.success(f"Detection complete: {total} vehicles found. Overview & Analytics updated.")
            finally:
                if os.path.exists(video_path):
                    os.remove(video_path)


def render_vehicle_analytics():
    st.header("Vehicle Analytics")
    snapshot = st.session_state.get("latest_snapshot")
    if snapshot:
        st.markdown('<span class="demo-badge">UPLOADED VIDEO DATA</span>', unsafe_allow_html=True)
        data = snapshot
    else:
        st.markdown('<span class="demo-badge">SIMULATED DEMO DATA</span>', unsafe_allow_html=True)
        data = SIMULATED_DEMO_DATA
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_category_chart(data["vehicle_categories"]), use_container_width=True)
    with c2:
        if data.get("lane_statistics"):
            st.plotly_chart(build_lane_density_chart(data["lane_statistics"]), use_container_width=True)
        else:
            st.info("Lane-wise counts are not shown because lane regions have not been configured.")


def _get_active_decision() -> tuple[dict, bool]:
    snapshot = st.session_state.get("latest_snapshot")
    is_real = snapshot is not None
    data = snapshot if is_real else SIMULATED_DEMO_DATA
    return generate_final_decision(data), is_real


def render_congestion_prediction():
    st.header("Congestion Prediction")
    decision, is_real = _get_active_decision()
    badge = "UPLOADED VIDEO DATA" if is_real else "SIMULATED DEMO DATA"
    st.markdown(f'<span class="demo-badge">{badge}</span>', unsafe_allow_html=True)
    pred_agent = next((a for a in decision["agent_results"] if a["agent_name"] == "PredictionAgent"), None)
    if pred_agent:
        for finding in pred_agent["findings"]:
            st.info(finding)


def render_incident_alerts():
    st.header("Incident Alerts")
    decision, is_real = _get_active_decision()
    badge = "UPLOADED VIDEO DATA" if is_real else "SIMULATED DEMO DATA"
    st.markdown(f'<span class="demo-badge">{badge}</span>', unsafe_allow_html=True)
    inc_agent = next((a for a in decision["agent_results"] if a["agent_name"] == "IncidentAgent"), None)
    if inc_agent:
        if inc_agent["status"] == "ALERT":
            st.warning(inc_agent["findings"][0])
        else:
            st.success(inc_agent["findings"][0])


def render_agent_activity():
    st.header("Multi-Agent Activity")
    decision, is_real = _get_active_decision()
    badge = "UPLOADED VIDEO DATA" if is_real else "SIMULATED DEMO DATA"
    st.markdown(f'<span class="demo-badge">{badge}</span>', unsafe_allow_html=True)
    for ag in decision["agent_results"]:
        with st.expander(f"{ag['agent_name']} — {ag['status']}", expanded=True):
            for f in ag["findings"]:
                st.write(f"- {f}")


def render_recommendations():
    st.header("Traffic Recommendations")
    decision, is_real = _get_active_decision()
    badge = "UPLOADED VIDEO DATA" if is_real else "SIMULATED DEMO DATA"
    st.markdown(f'<span class="demo-badge">{badge}</span>', unsafe_allow_html=True)
    rec = decision["final_recommendation"]
    st.info(f"**Proposed Action:** {rec['proposed_action']}")
    st.write(f"**Reason:** {rec['reason']}")
    st.write(f"**Safety Status:** `{rec['safety_status']}` (Requires Human Approval: `{rec['requires_human_approval']}`)")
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
