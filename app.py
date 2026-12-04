"""
FlowGuard AI - Intelligent Traffic Management Command Centre
"""

import json
import os
import random
import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import config
from modules.video_input import validate_video, load_uploaded_video, get_video_metadata
from modules.video_processor import open_video, read_frame, release_video
from modules.vehicle_detection import load_detection_model, detect_vehicles, detect_and_track_vehicles, draw_detection_boxes
from modules.vehicle_tracking import initialize_tracker, track_detections, get_active_tracks
from modules.vehicle_counting import count_vehicles, count_by_category, estimate_queue_length, count_directional_crossings
from modules.emergency_intelligence import detect_emergency_vehicles, generate_emergency_priority_alert
from modules.traffic_analytics import generate_traffic_summary, calculate_traffic_density
from modules.agent_orchestrator import generate_final_decision
from database.db import log_decision, fetch_decision_history
from utils.visualisation import (
    build_category_chart,
    build_lane_density_chart,
    build_traffic_map,
    build_trend_chart,
    build_congestion_heatmap,
    build_timeseries_flow_chart,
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
        [data-testid="stMetricValue"] {{ font-size: 1.5rem !important; }}
        [data-testid="stMetricLabel"] {{ font-size: 0.9rem !important; }}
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
    st.sidebar.subheader("Interactive Controls")
    st.session_state["live_sim"] = st.sidebar.toggle(
        "Live Simulation Mode",
        value=st.session_state.get("live_sim", False),
    )
    st.session_state["selected_categories"] = st.sidebar.multiselect(
        "Filter Vehicle Categories",
        options=list(config.SUPPORTED_VEHICLE_CATEGORIES),
        default=st.session_state.get("selected_categories", list(config.SUPPORTED_VEHICLE_CATEGORIES)),
    )
    st.session_state["conf_threshold"] = st.sidebar.slider(
        "YOLO Confidence Threshold",
        min_value=0.10,
        max_value=0.80,
        value=st.session_state.get("conf_threshold", 0.20),
        step=0.05,
    )
    st.session_state["timeline_window"] = st.sidebar.slider(
        "Timeline Window (Intervals)",
        min_value=1,
        max_value=6,
        value=st.session_state.get("timeline_window", 4),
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

    row1 = st.columns(3)
    with row1[0]: st.metric("Active Junctions", "1 (MVP)")
    with row1[1]: st.metric("Total Vehicles", data["total_vehicle_count"])
    with row1[2]: st.metric("Avg Density", f"{avg_density:.2f}")

    row2 = st.columns(3)
    with row2[0]: st.metric("Congestion Alerts", active_alerts)
    with row2[1]: st.metric("Critical Incidents", critical_inc)
    with row2[2]: st.metric("System Health", "ONLINE")

    st.write("")
    map_col, chart_col = st.columns([2, 1])
    with map_col:
        st.subheader("Junction Status Map")
        focus_city = st.selectbox(
            "City Focus",
            ["Coimbatore", "Bengaluru", "Chennai", "Hyderabad", "All Cities"],
            index=0,
        )
        junction_statuses = {
            "JUNCTION_01": data["congestion_level"],
            "JUNCTION_02": "MODERATE",
            "JUNCTION_03": "HIGH",
            "JUNCTION_04": "LOW",
        }
        st.plotly_chart(
            build_traffic_map(junction_statuses, total_vehicles=data["total_vehicle_count"], focus_city=focus_city),
            use_container_width=True,
        )
    with chart_col:
        st.subheader("Status Legend & Mix")
        st.markdown(
            f"""
            <div style="background:{config.THEME_COLORS['card_bg']};border:1px solid {config.THEME_COLORS['border_line']};border-radius:10px;padding:10px 14px;margin-bottom:10px;font-size:0.85rem;">
                <span style="color:{config.THEME_COLORS['status_normal']};">●</span> <b>Normal Flow (LOW)</b> &nbsp;|&nbsp;
                <span style="color:{config.THEME_COLORS['status_warning']};">●</span> <b>Moderate</b> &nbsp;|&nbsp;
                <span style="color:{config.THEME_COLORS['status_critical']};">●</span> <b>High / Critical</b>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_category_chart(data["vehicle_categories"]), use_container_width=True)


def _run_yolo_on_video(
    video_path: str,
    total_frames: int,
    orig_fps: float = 25.0,
    target_fps_choice: str = "10 FPS",
    source_type: str = "UPLOADED",
):
    """Run timestamp-aware YOLO + persistent tracking + directional line-crossing."""
    model = get_cached_yolo_model()
    if model is None:
        st.error("YOLO model unavailable. Ensure `ultralytics` is installed.")
        return

    if getattr(model, "predictor", None) and getattr(model.predictor, "trackers", None):
        model.predictor.trackers[0].reset()

    cap = open_video(video_path)
    target_fps_val = orig_fps if target_fps_choice == "Original FPS" else float(target_fps_choice.split()[0])
    tracker = initialize_tracker(processing_fps=target_fps_val, min_frames=3)
    frame_placeholder = st.empty()
    progress = st.progress(0, text="Analysing video frames...")

    total_frames = max(1, total_frames)
    orig_fps = max(1.0, float(orig_fps or 25.0))
    if target_fps_choice == "Original FPS":
        sample_step = 1
    else:
        target_fps = float(target_fps_choice.split()[0])
        sample_step = max(1, round(orig_fps / target_fps))

    seen_ids: set[int] = set()
    crossed_ids: set[int] = set()
    unique_vehicles: dict[int, str] = {}
    last_cats = {name: 0 for name in config.SUPPORTED_VEHICLE_CATEGORIES}
    total_detections = 0
    dups_prevented = 0
    idx = 0
    processed_count = 0
    line_y = None

    conf_thresh = st.session_state.get("conf_threshold", 0.20)
    t_start = time.perf_counter()
    while True:
        ret, frame = read_frame(cap)
        if not ret or frame is None or processed_count >= 45:
            break
        if line_y is None:
            line_y = int(frame.shape[0] * 0.6)
        if idx % sample_step == 0:
            detections = detect_and_track_vehicles(frame, model)
            total_detections += len(detections)
            detections, _ = track_detections(detections, frame, tracker, counted_ids=crossed_ids)
            _, step_dups = count_directional_crossings(
                detections,
                tracker.prev_objects,
                line_y,
                crossed_ids,
                "down",
                recently_lost_counted=tracker.recently_lost_counted,
            )
            dups_prevented += step_dups

            emg = detect_emergency_vehicles(detections)
            if emg:
                st.warning(f"Emergency Vehicle Alert: {generate_emergency_priority_alert(emg)['proposed_action']}")
            for d in detections:
                vid = d.get("vehicle_id")
                if vid is not None:
                    seen_ids.add(vid)
                    unique_vehicles[vid] = d.get("class_name", "car")
            last_cats = {name: 0 for name in config.SUPPORTED_VEHICLE_CATEGORIES}
            for cls_name in unique_vehicles.values():
                if cls_name in last_cats:
                    last_cats[cls_name] += 1

            annotated = draw_detection_boxes(
                frame,
                detections,
                trajectories=tracker.trajectories,
                counting_line_y=line_y,
                counted_ids=crossed_ids,
            )
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            video_ts = round(idx / orig_fps, 2)
            frame_placeholder.image(
                annotated_rgb,
                caption=f"Frame {idx} (t={video_ts}s) | Active Tracks: {len(get_active_tracks(tracker))} | Line-Crossed: {len(crossed_ids)}",
                use_container_width=True,
            )
            progress.progress(min(1.0, (idx + 1) / total_frames), text=f"Analysing frame {idx}/{total_frames} ({target_fps_choice})")
            processed_count += 1
            time.sleep(0.10)
        idx += 1

    release_video(cap)
    progress.empty()
    elapsed = max(0.001, time.perf_counter() - t_start)
    proc_fps = round(processed_count / elapsed, 2)
    latency_ms = round((elapsed / max(1, processed_count)) * 1000, 1)
    final_count = len(seen_ids)
    queue_m = estimate_queue_length(final_count)
    st.session_state["latest_snapshot"] = generate_traffic_summary(
        total_count=final_count,
        categories=last_cats,
        source_type=source_type,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Detections", total_detections)
    m2.metric("Unique Tracked", final_count)
    m3.metric("Line-Crossed Counted", len(crossed_ids))
    m4.metric("Active Tracks (End)", len(get_active_tracks(tracker)))
    m5.metric("Duplicates Prevented", dups_prevented)
    st.success(f"Done | Est. Queue: {queue_m}m | Speed: {proc_fps} FPS ({latency_ms} ms/frame)")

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


def render_junction_monitoring():
    st.header("Junction Monitoring & Video Input")
    proc_fps_choice = st.selectbox(
        "Processing FPS",
        ["5 FPS", "10 FPS", "15 FPS", "20 FPS", "Original FPS"],
        index=1,
    )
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
        if sample_path.exists():
            if st.button("Load Sample Traffic Video (1-Click Demo)"):
                st.session_state["sample_loaded"] = True
            if st.session_state.get("sample_loaded"):
                st.video(str(sample_path))
                if st.button("Run Vehicle Detection (YOLO) on Sample Video"):
                    meta_s = get_video_metadata(sample_path)
                    _run_yolo_on_video(
                        str(sample_path),
                        meta_s.get("frame_count", 300),
                        orig_fps=meta_s.get("fps", 25.0),
                        target_fps_choice=proc_fps_choice,
                        source_type="DEMO_VIDEO",
                    )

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
            video_path = None
            try:
                video_path = load_uploaded_video(uploaded)
                _run_yolo_on_video(
                    video_path,
                    meta.get("frame_count", 30),
                    orig_fps=meta.get("fps", 25.0),
                    target_fps_choice=proc_fps_choice,
                    source_type="UPLOADED",
                )
            except Exception as exc:
                st.error(f"Video processing failed safely: {exc}")
            finally:
                if video_path and os.path.exists(video_path):
                    os.remove(video_path)


def render_vehicle_analytics():
    st.header("Vehicle Analytics & Interactive Lane Configurator")
    data, is_real = _get_active_data()
    badge = "UPLOADED VIDEO DATA" if is_real else "SIMULATED DEMO DATA"
    st.markdown(f'<span class="demo-badge">{badge}</span>', unsafe_allow_html=True)

    selected_cats = st.session_state.get("selected_categories", list(config.SUPPORTED_VEHICLE_CATEGORIES))
    filtered_cats = {k: v for k, v in data["vehicle_categories"].items() if k in selected_cats}
    total_filtered = sum(filtered_cats.values())
    dominant_cls = max(filtered_cats, key=filtered_cats.get) if filtered_cats and total_filtered > 0 else "N/A"
    active_lanes = len(st.session_state.get("configured_lanes", data.get("lane_statistics", {})))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Vehicles (Filtered)", total_filtered, delta=f"{len(selected_cats)} classes")
    k2.metric("Dominant Vehicle Class", dominant_cls.upper())
    k3.metric("Peak Flow Rate", f"{max(total_filtered, 1) * 2} veh/hr")
    k4.metric("Active Configured Lanes", active_lanes)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_category_chart(filtered_cats), use_container_width=True)

    with c2:
        lane_stats = st.session_state.get("configured_lanes") or data.get("lane_statistics")
        if lane_stats:
            st.plotly_chart(build_lane_density_chart(lane_stats), use_container_width=True)
        else:
            st.info("Configure lane regions below to view live lane-wise vehicle distribution.")

    with st.expander("Interactive Lane Region Configurator", expanded=not bool(lane_stats)):
        lc1, lc2 = st.columns([1, 1])
        with lc1:
            num_lanes = st.slider("Number of Lanes", min_value=1, max_value=6, value=4)
            split_pct = st.slider("Horizontal Split (%)", min_value=20, max_value=80, value=50)
            if st.button("Apply Lane Regions"):
                names = ["North", "South", "East", "West", "Lane_5", "Lane_6"][:num_lanes]
                base_per_lane = max(1, total_filtered // num_lanes)
                new_lanes = {}
                for i, name in enumerate(names):
                    cnt = base_per_lane + (1 if i < (total_filtered % num_lanes) else 0)
                    dens = round(cnt / 20.0, 2)
                    new_lanes[name] = {"count": cnt, "density": dens, "congestion": "HIGH" if dens > 0.4 else "LOW"}
                st.session_state["configured_lanes"] = new_lanes
                st.success(f"Applied {num_lanes} lane regions! Chart updated.")
                st.rerun()
        with lc2:
            preview = np.full((180, 320, 3), 24, dtype=np.uint8)
            y_split = int(180 * (split_pct / 100.0))
            cv2.line(preview, (0, y_split), (320, y_split), (232, 214, 69), 2)
            for i in range(1, num_lanes):
                x_pos = int(320 * (i / num_lanes))
                cv2.line(preview, (x_pos, 0), (x_pos, 180), (176, 224, 115), 2)
            st.image(preview, caption=f"Lane Grid Preview ({num_lanes} lanes, {split_pct}% split)", use_container_width=True)

    window = st.session_state.get("timeline_window", 4)
    hist_counts = [h["total_vehicle_count"] for h in data.get("history", [])] + [total_filtered]
    st.plotly_chart(build_timeseries_flow_chart(hist_counts[-window:]), use_container_width=True)

    ex1, ex2 = st.columns(2)
    df_export = pd.DataFrame([{"category": k, "count": v} for k, v in filtered_cats.items()])
    ex1.download_button(
        "Export Analytics (CSV)",
        data=df_export.to_csv(index=False),
        file_name="flowguard_vehicle_analytics.csv",
        mime="text/csv",
    )
    ex2.download_button(
        "Export Analytics (JSON)",
        data=json.dumps({"categories": filtered_cats, "lanes": lane_stats or {}}, indent=2),
        file_name="flowguard_vehicle_analytics.json",
        mime="application/json",
    )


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

    if st.session_state.get("live_sim"):
        SIMULATED_DEMO_DATA["total_vehicle_count"] = random.randint(15, 35)
        time.sleep(2.5)
        st.rerun()


if __name__ == "__main__":
    main()
