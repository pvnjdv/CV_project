"""
app.py — Universal Object Tracking System via Boundary and Centroid Analysis.
A clean, interactive interface for tracking objects in arbitrary video sources.
"""

import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# Ensure src/ is on the Python path
SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from analytics import (
    load_tracking_csv,
    plot_area_over_time,
    plot_centroid_trajectory,
    plot_circularity_over_time,
    plot_direction_distribution,
    plot_shape_score_over_time,
    plot_speed_over_time,
    plot_tracking_status_timeline,
    summary_stats,
)
from main import process_video
from segmentation import COLOR_PRESETS, SegmentationConfig
from tracker import TrackerConfig


# ─────────────────────────────────────────────────────────────────────────────
# Streamlit Application Configuration
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Universal Object Tracker",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 2rem; padding-bottom: 2rem; }
        div[data-testid="stMetricValue"] > div { font-size: 1.5rem; font-weight: 600; }
        .stTabs [data-baseweb="tab-list"] { gap: 8px; }
        .stTabs [data-baseweb="tab"] {
            height: 42px;
            padding-left: 16px;
            padding-right: 16px;
            font-size: 0.95rem;
            border-radius: 4px;
        }
        .stage-caption {
            font-weight: 600;
            font-size: 0.85rem;
            color: #475569;
            margin-bottom: 4px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# Session State Initialization
# ─────────────────────────────────────────────────────────────────────────────
if "tracking_done" not in st.session_state:
    st.session_state.tracking_done = False
if "output_video_path" not in st.session_state:
    st.session_state.output_video_path = None
if "output_csv_path" not in st.session_state:
    st.session_state.output_csv_path = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "all_frames" not in st.session_state:
    st.session_state.all_frames = []
if "all_masks" not in st.session_state:
    st.session_state.all_masks = []
if "all_raw" not in st.session_state:
    st.session_state.all_raw = []
if "all_results" not in st.session_state:
    st.session_state.all_results = []

DEFAULT_SAMPLE_PATH = Path(__file__).parent / "data" / "input" / "input.mp4"


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — Input & Pipeline Configuration
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Control Panel")
    st.caption("Configure tracking mode and video source.")

    # 1. Video Source
    st.markdown("#### Video Source")
    video_source = st.radio(
        "Input Mode",
        options=["Bundled Sample (input.mp4)", "Upload Any Video"],
        label_visibility="collapsed",
    )

    input_file_path = None
    if video_source == "Bundled Sample (input.mp4)":
        if DEFAULT_SAMPLE_PATH.exists():
            input_file_path = str(DEFAULT_SAMPLE_PATH)
            st.caption(f"Using: `data/input/input.mp4` ({DEFAULT_SAMPLE_PATH.stat().st_size // 1024} KB)")
        else:
            st.warning("Default sample file not found. Please upload a video.")
    else:
        uploaded_file = st.file_uploader(
            "Upload Video",
            type=["mp4", "avi", "mov", "mkv", "webm"],
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            tmp_upload = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix)
            tmp_upload.write(uploaded_file.read())
            tmp_upload.flush()
            input_file_path = tmp_upload.name

    st.markdown("---")

    # 2. Segmentation Strategy
    st.markdown("#### Detection Method")
    seg_mode = st.radio(
        "Method",
        options=["Motion Detection (MOG2)", "Color Segmentation (HSV)"],
        help="Motion mode tracks any moving object regardless of color. Color mode tracks a specific hue.",
    )

    hsv_lower = (35, 60, 60)
    hsv_upper = (85, 255, 255)

    if seg_mode == "Color Segmentation (HSV)":
        preset_choice = st.selectbox(
            "Color Preset",
            options=list(COLOR_PRESETS.keys()) + ["Custom HSV"],
            index=0,
        )

        if preset_choice != "Custom HSV":
            default_low, default_high = COLOR_PRESETS[preset_choice]
            hsv_lower = default_low
            hsv_upper = default_high
            st.caption(f"Range: H({default_low[0]}..{default_high[0]}), S({default_low[1]}..{default_high[1]}), V({default_low[2]}..{default_high[2]})")
        else:
            c_h1, c_h2 = st.columns(2)
            with c_h1:
                h_low = st.slider("Hue Min", 0, 179, 35)
                h_high = st.slider("Hue Max", 0, 179, 85)
            with c_h2:
                s_low = st.slider("Sat Min", 0, 255, 60)
                v_low = st.slider("Val Min", 0, 255, 60)
            hsv_lower = (h_low, s_low, v_low)
            hsv_upper = (h_high, 255, 255)

        # Color indicator
        mid_h = (hsv_lower[0] + hsv_upper[0]) // 2
        rgb_preview = cv2.cvtColor(np.array([[[mid_h, 200, 220]]], dtype=np.uint8), cv2.COLOR_HSV2RGB)[0][0]
        hex_color = f"#{rgb_preview[0]:02x}{rgb_preview[1]:02x}{rgb_preview[2]:02x}"
        st.markdown(
            f"<div style='background-color:{hex_color}; height:6px; border-radius:3px; margin:2px 0 12px 0;'></div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### Contour & Spatial Bounds")
    min_area = st.slider("Min Area (px²)", 20, 2000, 100, step=20, help="Lower value detects smaller/distant objects.")
    max_area = st.slider("Max Area (px²)", 5000, 150000, 60000, step=2000)

    st.markdown("#### Tracking Constraints")
    max_shape_score = st.slider("Max Shape Disparity", 0.10, 1.50, 0.50, step=0.05, help="Higher tolerance allows tracking deformable or turning objects.")
    max_centroid_dist = st.slider("Max Displacement (px)", 20, 300, 120, step=10, help="Max distance the centroid can travel per frame.")

    with st.expander("Advanced Settings"):
        blur_kernel = st.slider("Gaussian Blur Size", 3, 15, 5, step=2)
        morph_kernel = st.slider("Morphology Kernel Size", 3, 15, 5, step=2)
        open_iters = st.slider("Opening Iterations", 0, 4, 1)
        close_iters = st.slider("Closing Iterations", 0, 4, 2)
        history_len = st.slider("MOG2 History Length", 100, 1000, 500, step=50)

    st.markdown("---")
    run_button = st.button(
        "Execute Tracking",
        type="primary",
        use_container_width=True,
        disabled=(input_file_path is None),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.title("Object Tracking via Boundary and Centroid Analysis")
st.caption("Universal Classical CV: MOG2 Motion Subtraction, HSV Segmentation, Contour Moments, and Kinematic Centroid Tracking")
st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline Execution Handler
# ─────────────────────────────────────────────────────────────────────────────
if run_button and input_file_path:
    tmp_dir = tempfile.mkdtemp()
    out_vid_path = Path(tmp_dir) / "tracked_output.mp4"
    out_csv_path = Path(tmp_dir) / "tracking_results.csv"

    mode_str = "motion" if "Motion" in seg_mode else "color"

    seg_cfg = SegmentationConfig(
        mode=mode_str,
        hsv_lower=hsv_lower,
        hsv_upper=hsv_upper,
        history=history_len,
        blur_kernel=max(3, blur_kernel | 1),
        morph_kernel=max(1, morph_kernel),
        open_iterations=max(0, open_iters),
        close_iterations=max(0, close_iters),
    )
    trk_cfg = TrackerConfig(
        max_shape_score=max(0.0, float(max_shape_score)),
        max_centroid_distance=max(1.0, float(max_centroid_dist)),
    )

    frames_buf = []
    masks_buf = []
    raw_buf = []
    results_buf = []

    progress_bar = st.progress(0, text="Initializing video tracking pipeline...")
    start_time = time.time()

    def frame_callback(idx, total, overlay, res):
        frames_buf.append(overlay.copy())
        if "mask" in res and res["mask"] is not None:
            masks_buf.append(res["mask"].copy())
        if "raw_frame" in res and res["raw_frame"] is not None:
            raw_buf.append(res["raw_frame"].copy())
        results_buf.append(res)

        pct = int(100 * (idx + 1) / max(total, 1))
        fps_rate = (idx + 1) / max(time.time() - start_time, 0.001)
        progress_bar.progress(min(pct, 100), text=f"Processing frame {idx+1}/{total} ({fps_rate:.1f} FPS)")

    try:
        summary = process_video(
            input_path=input_file_path,
            output_video_path=str(out_vid_path),
            output_csv_path=str(out_csv_path),
            reference_model_path=None,  # Auto-generate dynamically for this video
            seg_config=seg_cfg,
            tracker_config=trk_cfg,
            min_area=float(min_area),
            max_area=float(max_area),
            progress_callback=frame_callback,
        )
        progress_bar.progress(100, text="Processing complete.")

        st.session_state.tracking_done = True
        st.session_state.output_video_path = str(out_vid_path)
        st.session_state.output_csv_path = str(out_csv_path)
        st.session_state.summary = summary
        st.session_state.all_frames = frames_buf
        st.session_state.all_masks = masks_buf
        st.session_state.all_raw = raw_buf
        st.session_state.all_results = results_buf

    except Exception as err:
        st.error(f"Execution Error: {err}")
        st.session_state.tracking_done = False


# ─────────────────────────────────────────────────────────────────────────────
# Primary View Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab_results, tab_stages, tab_analytics, tab_dataset, tab_documentation = st.tabs(
    [
        "Tracking Results",
        "Pipeline Stages",
        "Analytics & Metrics",
        "Feature Dataset",
        "Methodology",
    ]
)


# ══════════════════════════════════════════════════════════════════════════════
# Tab 1: Tracking Results
# ══════════════════════════════════════════════════════════════════════════════
with tab_results:
    if not st.session_state.tracking_done:
        st.info("Select a video source or upload any video in the sidebar and click **Execute Tracking**.")
    else:
        df = load_tracking_csv(st.session_state.output_csv_path)
        stats = summary_stats(df)

        # High-level Metrics Row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Processed Frames", f"{stats['total_frames']}")
        m2.metric("Tracking Rate", f"{stats['tracking_rate']:.1f}%")
        m3.metric("Avg Velocity", f"{stats['avg_speed']:.2f} px/frame")
        m4.metric("Mean Contour Area", f"{stats['avg_area']:.1f} px²")

        st.markdown("---")

        frames = st.session_state.all_frames
        raw_frames = st.session_state.all_raw
        results = st.session_state.all_results

        if frames:
            st.markdown("#### Frame Inspector")
            frame_idx = st.slider(
                "Frame Index",
                0,
                len(frames) - 1,
                0,
                key="result_frame_slider",
                label_visibility="collapsed",
            )

            cur_res = results[frame_idx] if frame_idx < len(results) else {}
            cx, cy = cur_res.get("centroid") or ("—", "—")
            status = cur_res.get("status", "unknown").upper()
            direction = cur_res.get("direction", "stationary").capitalize()
            shape_score = f"{cur_res.get('shape_score'):.5f}" if cur_res.get("shape_score") is not None else "—"

            st.caption(
                f"**Frame {frame_idx + 1} of {len(frames)}** &nbsp;|&nbsp; "
                f"Status: **{status}** &nbsp;|&nbsp; "
                f"Centroid: **({cx}, {cy})** &nbsp;|&nbsp; "
                f"Vector: **{direction}** &nbsp;|&nbsp; "
                f"Shape Disparity: **{shape_score}**"
            )

            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown("<p class='stage-caption'>Input Source Frame</p>", unsafe_allow_html=True)
                if raw_frames:
                    st.image(cv2.cvtColor(raw_frames[frame_idx], cv2.COLOR_BGR2RGB), use_container_width=True)
            with col_right:
                st.markdown("<p class='stage-caption'>Tracked Output (Bounding Box + Centroid)</p>", unsafe_allow_html=True)
                st.image(cv2.cvtColor(frames[frame_idx], cv2.COLOR_BGR2RGB), use_container_width=True)

        st.markdown("---")
        st.markdown("#### Data Exports")
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            if st.session_state.output_video_path:
                video_data = Path(st.session_state.output_video_path).read_bytes()
                st.download_button(
                    "Download Output Video (MP4)",
                    data=video_data,
                    file_name="tracked_output.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                )
        with d_col2:
            if st.session_state.output_csv_path:
                csv_data = Path(st.session_state.output_csv_path).read_bytes()
                st.download_button(
                    "Download Results Table (CSV)",
                    data=csv_data,
                    file_name="tracking_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


# ══════════════════════════════════════════════════════════════════════════════
# Tab 2: Pipeline Stages
# ══════════════════════════════════════════════════════════════════════════════
with tab_stages:
    if not st.session_state.tracking_done:
        st.info("Execute tracking first to examine intermediate processing stages.")
    else:
        st.markdown("#### Algorithmic Step-by-Step Decomposition")
        st.caption("Inspect the visual representation of each pipeline transformation for any selected frame.")

        frames = st.session_state.all_frames
        masks = st.session_state.all_masks
        raw_frames = st.session_state.all_raw

        if frames:
            stage_frame_idx = st.slider(
                "Select Frame for Pipeline Inspection",
                0,
                len(frames) - 1,
                0,
                key="stage_scrubber",
            )

            raw = raw_frames[stage_frame_idx]
            mask = masks[stage_frame_idx]
            final_overlay = frames[stage_frame_idx]

            blurred = cv2.GaussianBlur(raw, (5, 5), 0)
            mask_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour_canvas = raw.copy()
            cv2.drawContours(contour_canvas, contours, -1, (0, 255, 0), 2)
            for cnt in contours:
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.circle(contour_canvas, (cx, cy), 4, (0, 0, 255), -1)

            p1, p2, p3, p4 = st.columns(4)
            with p1:
                st.markdown("<p class='stage-caption'>1. Gaussian Smoothing</p>", unsafe_allow_html=True)
                st.image(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.caption("Noise reduction.")
            with p2:
                st.markdown("<p class='stage-caption'>2. Segmentation Binary Mask</p>", unsafe_allow_html=True)
                st.image(mask_color, use_container_width=True)
                st.caption("MOG2 motion or HSV threshold.")
            with p3:
                st.markdown("<p class='stage-caption'>3. Contours & Centroids</p>", unsafe_allow_html=True)
                st.image(cv2.cvtColor(contour_canvas, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.caption("Moment-based centroids.")
            with p4:
                st.markdown("<p class='stage-caption'>4. Tracked HUD Output</p>", unsafe_allow_html=True)
                st.image(cv2.cvtColor(final_overlay, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.caption("Trajectory + HUD bounding.")


# ══════════════════════════════════════════════════════════════════════════════
# Tab 3: Analytics & Metrics
# ══════════════════════════════════════════════════════════════════════════════
with tab_analytics:
    if not st.session_state.tracking_done:
        st.info("Execute tracking first to generate analytical figures.")
    else:
        df = load_tracking_csv(st.session_state.output_csv_path)

        st.markdown("#### Tracking Continuity")
        st.plotly_chart(plot_tracking_status_timeline(df), use_container_width=True)

        st.markdown("#### Kinematics & Spatial Analysis")
        k_col1, k_col2 = st.columns(2)
        with k_col1:
            st.plotly_chart(plot_centroid_trajectory(df), use_container_width=True)
        with k_col2:
            st.plotly_chart(plot_speed_over_time(df), use_container_width=True)

        st.markdown("#### Boundary & Shape Invariance")
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            st.plotly_chart(plot_area_over_time(df), use_container_width=True)
            st.plotly_chart(plot_shape_score_over_time(df), use_container_width=True)
        with s_col2:
            st.plotly_chart(plot_circularity_over_time(df), use_container_width=True)
            st.plotly_chart(plot_direction_distribution(df), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# Tab 4: Feature Dataset
# ══════════════════════════════════════════════════════════════════════════════
with tab_dataset:
    if not st.session_state.tracking_done:
        st.info("Execute tracking first to inspect frame feature data.")
    else:
        df = load_tracking_csv(st.session_state.output_csv_path)

        st.markdown("#### Frame Feature Table")
        f_c1, f_c2 = st.columns([1, 2])
        with f_c1:
            status_filter = st.multiselect(
                "Filter Status",
                options=df["status"].unique().tolist(),
                default=df["status"].unique().tolist(),
            )
        with f_c2:
            max_f = int(df["frame"].max()) if not df.empty else 0
            f_range = st.slider("Frame Range", 0, max_f, (0, max_f))

        filtered_df = df[df["status"].isin(status_filter) & df["frame"].between(f_range[0], f_range[1])]

        st.dataframe(
            filtered_df,
            use_container_width=True,
            height=440,
            column_config={
                "frame": st.column_config.NumberColumn("Frame", format="%d"),
                "centroid_x": st.column_config.NumberColumn("Centroid X (px)", format="%.1f"),
                "centroid_y": st.column_config.NumberColumn("Centroid Y (px)", format="%.1f"),
                "area": st.column_config.NumberColumn("Area (px²)", format="%.1f"),
                "perimeter": st.column_config.NumberColumn("Perimeter (px)", format="%.1f"),
                "circularity": st.column_config.NumberColumn("Circularity", format="%.4f"),
                "extent": st.column_config.NumberColumn("Extent", format="%.4f"),
                "convexity_ratio": st.column_config.NumberColumn("Convexity", format="%.4f"),
                "shape_score": st.column_config.NumberColumn("Shape Disparity", format="%.6f"),
                "direction": st.column_config.TextColumn("Vector"),
                "status": st.column_config.TextColumn("State"),
            },
        )


# ══════════════════════════════════════════════════════════════════════════════
# Tab 5: Methodology & Formulations
# ══════════════════════════════════════════════════════════════════════════════
with tab_documentation:
    st.markdown("#### Mathematical & Algorithmic Formulations")

    col_math1, col_math2 = st.columns(2)

    with col_math1:
        st.markdown("##### 1. Centroid Localization via Spatial Moments")
        st.markdown(
            r"""
            For a binary boundary mask $I(x,y)$, the raw image moment of order $(p+q)$ is defined as:
            $$M_{pq} = \sum_{x} \sum_{y} x^p y^q I(x,y)$$
            The spatial centroid $(\bar{x}, \bar{y})$ is computed as the center of mass:
            $$\bar{x} = \frac{M_{10}}{M_{00}}, \quad \bar{y} = \frac{M_{01}}{M_{00}}$$
            where $M_{00}$ corresponds directly to the total contour area.
            """
        )

        st.markdown("##### 2. Boundary Morphology & Invariant Descriptors")
        st.markdown(
            r"""
            - **Circularity**: Evaluates boundary compactness ($1.0$ for ideal circle):
              $$C = \frac{4\pi \cdot \text{Area}}{\text{Perimeter}^2}$$
            - **Extent**: Proportion of bounding box occupied by contour:
              $$E = \frac{\text{Area}}{w \times h}$$
            - **Convexity Ratio**: Ratio of contour area to convex hull area:
              $$CR = \frac{\text{Area}}{\text{Area}_{\text{Hull}}}$$
            """
        )

    with col_math2:
        st.markdown("##### 3. Hu Moment Invariants for Shape Matching")
        st.markdown(
            r"""
            Central normalized moments $\eta_{pq}$ are invariant to translation and scale:
            $$\eta_{pq} = \frac{\mu_{pq}}{\mu_{00}^{(p+q)/2 + 1}}$$
            Hu's 7 invariant moments ($h_1 \dots h_7$) provide rotation, translation, and scale invariance.
            Shape disparity between candidate contour $A$ and reference model $B$ is measured via:
            $$I_1(A, B) = \sum_{i=1}^{7} \left| \frac{1}{\text{sign}(h_i^A)\log|h_i^A|} - \frac{1}{\text{sign}(h_i^B)\log|h_i^B|} \right|$$
            """
        )

        st.markdown("##### 4. Motion Modeling (MOG2 Gaussian Mixture)")
        st.markdown(
            r"""
            Each pixel is modeled as a mixture of $K$ Gaussian distributions ($K=3\dots5$):
            $$P(X_t) = \sum_{i=1}^K \omega_{i,t} \cdot \eta(X_t, \mu_{i,t}, \Sigma_{i,t})$$
            Pixels deviating from background distributions are classified as moving foreground.
            """
        )

    st.markdown("---")
    st.markdown("##### System Architecture & Pipeline Flow")
    st.code(
        """
Universal Video Input (Any Object / Any Color)
  │
  ├──► [Segmentation Engine]
  │       ├── Mode A: MOG2 Background Modeling (Motion-based, Color-agnostic)
  │       └── Mode B: HSV Thresholding (Color Presets & Auto-calibration)
  │
  ├──► [Morphological Filtering] cv2.morphologyEx (Open -> Close)
  │
  ├──► [Contour Tracing] cv2.findContours -> Area & Scale Filtering
  │
  ├──► [Dynamic Reference Generation] Extracts Moments & Hu Invariants from Target on Frame 1
  │
  ├──► [Kinematic Tracker] Velocity Extrapolation + Cost Minimization (Shape + Distance)
  │
  └──► [Telemetry & Visualization] 2D Trajectory, Speed Curves, Video HUD, CSV Export
        """,
        language="text",
    )
