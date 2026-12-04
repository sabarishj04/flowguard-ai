"""
FlowGuard AI - Visualisation Helpers
Plotly charts styled for the dark-navy command centre.
"""

import plotly.graph_objects as go
import config


def build_category_chart(categories: dict[str, int]) -> go.Figure:
    """Create a dark-themed bar chart for vehicle category distribution."""
    labels = list(categories.keys())
    values = list(categories.values())
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=[
                    config.THEME_COLORS["accent_blue"],
                    config.THEME_COLORS["accent_cyan"],
                    config.THEME_COLORS["status_warning"],
                    config.THEME_COLORS["status_normal"],
                ],
            )
        ]
    )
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
    fig = go.Figure(
        data=[
            go.Bar(
                x=lanes,
                y=counts,
                marker_color=config.THEME_COLORS["accent_cyan"],
            )
        ]
    )
    fig.update_layout(
        title="Lane-Wise Vehicle Count",
        paper_bgcolor=config.THEME_COLORS["card_bg"],
        plot_bgcolor=config.THEME_COLORS["card_bg"],
        font=dict(color=config.THEME_COLORS["text_primary"]),
        margin=dict(l=20, r=20, t=40, b=20),
        height=300,
    )
    return fig
