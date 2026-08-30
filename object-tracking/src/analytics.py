"""
analytics.py — Tracking performance metrics and analytical visualizations.
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def load_tracking_csv(csv_path: str) -> pd.DataFrame:
    """Load and parse the tracking results CSV into a typed DataFrame."""
    df = pd.read_csv(csv_path)
    numeric_cols = [
        "centroid_x",
        "centroid_y",
        "area",
        "perimeter",
        "aspect_ratio",
        "circularity",
        "extent",
        "convexity_ratio",
        "shape_score",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def compute_speed(df: pd.DataFrame) -> pd.DataFrame:
    """Compute frame-to-frame Euclidean centroid displacement (speed/velocity)."""
    df = df.copy()
    dx = df["centroid_x"].diff()
    dy = df["centroid_y"].diff()
    df["speed"] = np.sqrt(dx**2 + dy**2)
    return df


def summary_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute summary statistics for the tracking session."""
    total = len(df)
    tracked = int((df["status"] == "tracked").sum())
    lost = int((df["status"] == "lost").sum())

    df_speed = compute_speed(df)
    avg_speed = df_speed["speed"].mean()
    max_speed = df_speed["speed"].max()

    avg_area = df["area"].mean() if "area" in df.columns else np.nan
    avg_circ = df["circularity"].mean() if "circularity" in df.columns else np.nan

    return {
        "total_frames": total,
        "tracked_frames": tracked,
        "lost_frames": lost,
        "tracking_rate": (tracked / max(total, 1)) * 100,
        "avg_speed": float(avg_speed) if not np.isnan(avg_speed) else 0.0,
        "max_speed": float(max_speed) if not np.isnan(max_speed) else 0.0,
        "avg_area": float(avg_area) if not np.isnan(avg_area) else 0.0,
        "avg_circularity": float(avg_circ) if not np.isnan(avg_circ) else 0.0,
    }


def _apply_clean_layout(fig: go.Figure, title: str, x_title: str, y_title: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, family="sans-serif")),
        xaxis=dict(title=x_title, showgrid=True, gridcolor="#e2e8f0", zeroline=False),
        yaxis=dict(title=y_title, showgrid=True, gridcolor="#e2e8f0", zeroline=False),
        template="plotly_white",
        margin=dict(l=40, r=20, t=45, b=40),
        height=height,
        font=dict(family="sans-serif", size=11),
    )
    return fig


def plot_centroid_trajectory(df: pd.DataFrame) -> go.Figure:
    """2D spatial trajectory of the centroid across video frames."""
    tracked = df[df["status"] == "tracked"].dropna(subset=["centroid_x", "centroid_y"])
    fig = go.Figure()

    if not tracked.empty:
        fig.add_trace(
            go.Scatter(
                x=tracked["centroid_x"],
                y=tracked["centroid_y"],
                mode="lines+markers",
                marker=dict(
                    size=5,
                    color=tracked["frame"],
                    colorscale="Blues",
                    showscale=True,
                    colorbar=dict(title="Frame", thickness=12, len=0.8),
                ),
                line=dict(color="#2563eb", width=1.5),
                name="Centroid Path",
                hovertemplate="Frame %{marker.color}<br>X: %{x:.1f} px<br>Y: %{y:.1f} px<extra></extra>",
            )
        )
        # Mark start and end points
        start_pt = tracked.iloc[0]
        end_pt = tracked.iloc[-1]
        fig.add_trace(
            go.Scatter(
                x=[start_pt["centroid_x"]],
                y=[start_pt["centroid_y"]],
                mode="markers+text",
                marker=dict(size=10, color="#16a34a", symbol="circle"),
                name="Start",
                text=["Start"],
                textposition="top right",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[end_pt["centroid_x"]],
                y=[end_pt["centroid_y"]],
                mode="markers+text",
                marker=dict(size=10, color="#dc2626", symbol="square"),
                name="End",
                text=["End"],
                textposition="top right",
            )
        )

    _apply_clean_layout(fig, "Centroid Trajectory (2D Spatial Path)", "X Coordinate (px)", "Y Coordinate (px)", height=400)
    fig.update_yaxes(autorange="reversed")  # Invert Y to match image matrix coordinates
    return fig


def plot_speed_over_time(df: pd.DataFrame) -> go.Figure:
    """Frame-to-frame centroid velocity (displacement magnitude)."""
    df_s = compute_speed(df)
    tracked = df_s[df_s["status"] == "tracked"]
    fig = go.Figure()

    if not tracked.empty:
        fig.add_trace(
            go.Scatter(
                x=tracked["frame"],
                y=tracked["speed"],
                mode="lines",
                line=dict(color="#0284c7", width=1.5),
                name="Instantaneous Velocity",
                hovertemplate="Frame %{x}<br>Speed: %{y:.2f} px/frame<extra></extra>",
            )
        )
        # 5-frame moving average
        tracked_copy = tracked.copy()
        tracked_copy["speed_avg"] = tracked_copy["speed"].rolling(window=5, min_periods=1).mean()
        fig.add_trace(
            go.Scatter(
                x=tracked_copy["frame"],
                y=tracked_copy["speed_avg"],
                mode="lines",
                line=dict(color="#475569", width=1.5, dash="dot"),
                name="Moving Average (5 frames)",
            )
        )

    return _apply_clean_layout(fig, "Centroid Velocity (Displacement per Frame)", "Frame Index", "Velocity (px / frame)")


def plot_area_over_time(df: pd.DataFrame) -> go.Figure:
    """Contour boundary area variation over frames."""
    fig = go.Figure()
    tracked = df[df["status"] == "tracked"].dropna(subset=["area"])

    if not tracked.empty:
        fig.add_trace(
            go.Scatter(
                x=tracked["frame"],
                y=tracked["area"],
                mode="lines",
                line=dict(color="#059669", width=1.8),
                fill="tozeroy",
                fillcolor="rgba(5, 150, 105, 0.08)",
                name="Contour Area",
                hovertemplate="Frame %{x}<br>Area: %{y:.1f} px²<extra></extra>",
            )
        )

    return _apply_clean_layout(fig, "Boundary Area Over Time", "Frame Index", "Area (px²)")


def plot_circularity_over_time(df: pd.DataFrame) -> go.Figure:
    """Boundary circularity metric (4*pi*Area / Perimeter^2)."""
    fig = go.Figure()
    tracked = df[df["status"] == "tracked"].dropna(subset=["circularity"])

    if not tracked.empty:
        fig.add_trace(
            go.Scatter(
                x=tracked["frame"],
                y=tracked["circularity"],
                mode="lines",
                line=dict(color="#7c3aed", width=1.8),
                name="Circularity",
                hovertemplate="Frame %{x}<br>Circularity: %{y:.4f}<extra></extra>",
            )
        )
        fig.add_hline(
            y=1.0,
            line_dash="dash",
            line_color="#94a3b8",
            annotation_text="Perfect Circle (1.0)",
            annotation_position="top right",
        )

    _apply_clean_layout(fig, "Shape Circularity Metric", "Frame Index", "Circularity (4π·Area / P²)")
    fig.update_yaxes(range=[0, 1.15])
    return fig


def plot_shape_score_over_time(df: pd.DataFrame) -> go.Figure:
    """Hu moment shape similarity error against reference model."""
    fig = go.Figure()
    tracked = df[df["status"] == "tracked"].dropna(subset=["shape_score"])

    if not tracked.empty:
        fig.add_trace(
            go.Scatter(
                x=tracked["frame"],
                y=tracked["shape_score"],
                mode="lines",
                line=dict(color="#d97706", width=1.8),
                name="Shape Disparity",
                hovertemplate="Frame %{x}<br>Disparity: %{y:.6f}<extra></extra>",
            )
        )

    return _apply_clean_layout(fig, "Shape Matching Score (Hu Moment Disparity)", "Frame Index", "Score (Lower = Closer Match)")


def plot_tracking_status_timeline(df: pd.DataFrame) -> go.Figure:
    """Linear timeline visualizing continuous vs lost tracking segments."""
    color_map = {"tracked": "#16a34a", "lost": "#dc2626", "initializing": "#eab308"}
    colors = df["status"].map(color_map).fillna("#94a3b8")

    fig = go.Figure(
        go.Bar(
            x=df["frame"],
            y=[1] * len(df),
            marker_color=colors.tolist(),
            showlegend=False,
            hovertemplate="Frame %{x}: %{text}<extra></extra>",
            text=df["status"],
        )
    )

    for label, color in [("Tracked", "#16a34a"), ("Lost", "#dc2626"), ("Initializing", "#eab308")]:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=8, color=color, symbol="square"),
                name=label,
            )
        )

    fig.update_layout(
        title=dict(text="Frame Tracking State Timeline", font=dict(size=14, family="sans-serif")),
        xaxis=dict(title="Frame Index", showgrid=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        template="plotly_white",
        height=160,
        margin=dict(l=40, r=20, t=35, b=35),
        bargap=0,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_direction_distribution(df: pd.DataFrame) -> go.Figure:
    """Distribution of detected centroid movement vectors."""
    tracked = df[df["status"] == "tracked"]
    counts = tracked["direction"].value_counts()

    fig = px.pie(
        values=counts.values,
        names=counts.index,
        title="Movement Vector Distribution",
        template="plotly_white",
        color_discrete_sequence=["#3b82f6", "#10b981", "#f59e0b", "#6366f1", "#ec4899", "#8b5cf6", "#64748b"],
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        height=360,
        margin=dict(l=20, r=20, t=40, b=20),
        font=dict(family="sans-serif", size=11),
    )
    return fig
