"""
FlowGuard AI - Visualisation Helpers
Plotly charts and interactive map styled for the dark-navy command centre.
"""

import plotly.graph_objects as go
import config


def build_category_chart(categories: dict[str, int]) -> go.Figure:
    """Create a dark-themed bar chart for vehicle category distribution."""
    labels = list(categories.keys())
    values = list(categories.values())
    colors = [
        config.THEME_COLORS["accent_blue"],
        config.THEME_COLORS["accent_cyan"],
        config.THEME_COLORS["status_warning"],
        config.THEME_COLORS["status_normal"],
        "#A78BFA",
    ]
    fig = go.Figure(data=[go.Bar(x=labels, y=values, marker_color=colors[: len(labels)])])
    fig.update_layout(
        title="Vehicle Category Distribution",
        paper_bgcolor=config.THEME_COLORS["card_bg"],
        plot_bgcolor=config.THEME_COLORS["card_bg"],
        font=dict(color=config.THEME_COLORS["text_primary"]),
        margin=dict(l=20, r=20, t=40, b=20),
        height=300,
    )
    return fig


def build_lane_density_chart(lane_stats: dict) -> go.Figure:
    """Create a dark-themed bar chart for lane-wise vehicle counts."""
    lanes = list(lane_stats.keys())
    counts = [lane_stats[l]["count"] for l in lanes]
    fig = go.Figure(data=[go.Bar(x=lanes, y=counts, marker_color=config.THEME_COLORS["accent_cyan"])])
    fig.update_layout(
        title="Lane-Wise Vehicle Count",
        paper_bgcolor=config.THEME_COLORS["card_bg"],
        plot_bgcolor=config.THEME_COLORS["card_bg"],
        font=dict(color=config.THEME_COLORS["text_primary"]),
        margin=dict(l=20, r=20, t=40, b=20),
        height=300,
    )
    return fig


def build_traffic_map(junction_statuses: dict[str, str], total_vehicles: int = 0) -> go.Figure:
    """Create an interactive dark-themed scatter map zoomed into Electronic City, Bengaluru."""
    color_map = {
        "LOW": config.THEME_COLORS["status_normal"],
        "MODERATE": config.THEME_COLORS["status_warning"],
        "HIGH": config.THEME_COLORS["status_critical"],
        "CRITICAL": config.THEME_COLORS["status_critical"],
    }
    lats, lons, texts, colors = [], [], [], []
    for jid, info in config.JUNCTION_LOCATIONS.items():
        status = junction_statuses.get(jid, "LOW")
        veh = total_vehicles if jid == "JUNCTION_01" else ("14 (Demo)" if jid == "JUNCTION_02" else "8 (Demo)")
        lats.append(info["lat"])
        lons.append(info["lon"])
        texts.append(f"<b>{info['name']}</b><br>Status: {status}<br>Vehicles: {veh}<br>Signal: Advisory Mode")
        colors.append(color_map.get(status, config.THEME_COLORS["accent_cyan"]))

    fig = go.Figure(
        go.Scattermap(
            lat=lats,
            lon=lons,
            mode="markers+text",
            marker=go.scattermap.Marker(size=18, color=colors),
            text=[info["name"] for info in config.JUNCTION_LOCATIONS.values()],
            hovertext=texts,
            hoverinfo="text",
            textposition="top center",
        )
    )
    fig.update_layout(
        map_style="carto-darkmatter",
        map=dict(center=dict(lat=12.8456, lon=77.6603), zoom=14.5),
        paper_bgcolor=config.THEME_COLORS["card_bg"],
        font=dict(color=config.THEME_COLORS["text_primary"]),
        margin=dict(l=0, r=0, t=10, b=0),
        height=350,
    )
    return fig


def build_trend_chart(counts: list[int]) -> go.Figure:
    """Create a short-term traffic count trend line chart."""
    x_vals = [f"T-{len(counts)-1-i}" if i < len(counts) - 1 else "Now" for i in range(len(counts))]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=x_vals,
                y=counts,
                mode="lines+markers",
                line=dict(color=config.THEME_COLORS["accent_cyan"], width=3),
            )
        ]
    )
    fig.update_layout(
        title="Short-Term Vehicle Count Trend",
        paper_bgcolor=config.THEME_COLORS["card_bg"],
        plot_bgcolor=config.THEME_COLORS["card_bg"],
        font=dict(color=config.THEME_COLORS["text_primary"]),
        margin=dict(l=20, r=20, t=40, b=20),
        height=280,
    )
    return fig


def build_congestion_heatmap(lane_stats: dict) -> go.Figure:
    """Create a lane-level congestion density heatmap."""
    lanes = list(lane_stats.keys())
    densities = [[lane_stats[l].get("density", 0.0) for l in lanes]]
    fig = go.Figure(
        data=go.Heatmap(
            z=densities,
            x=lanes,
            y=["Density"],
            colorscale=[[0, "#73e0b0"], [0.5, "#F59E0B"], [1, "#EF4444"]],
            zmin=0,
            zmax=1,
        )
    )
    fig.update_layout(
        title="Lane Congestion Heatmap",
        paper_bgcolor=config.THEME_COLORS["card_bg"],
        plot_bgcolor=config.THEME_COLORS["card_bg"],
        font=dict(color=config.THEME_COLORS["text_primary"]),
        margin=dict(l=20, r=20, t=40, b=20),
        height=220,
    )
    return fig


def build_timeseries_flow_chart(counts: list[int]) -> go.Figure:
    """Create an interactive area/line chart of vehicle flow over time."""
    x_vals = [f"T-{len(counts)-1-i}" if i < len(counts) - 1 else "Now" for i in range(len(counts))]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=x_vals,
                y=counts,
                mode="lines+markers",
                fill="tozeroy",
                line=dict(color=config.THEME_COLORS["accent_cyan"], width=3),
                fillcolor="rgba(69, 214, 232, 0.15)",
                name="Vehicles",
            )
        ]
    )
    fig.update_layout(
        title="Time-Series Traffic Flow",
        paper_bgcolor=config.THEME_COLORS["card_bg"],
        plot_bgcolor=config.THEME_COLORS["card_bg"],
        font=dict(color=config.THEME_COLORS["text_primary"]),
        margin=dict(l=20, r=20, t=40, b=20),
        height=300,
    )
    return fig
