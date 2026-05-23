"""
TeachableMachine — Streamlit Frontend

Three-phase workflow (mirrors Google Teachable Machine):
  1. COLLECT  — Upload or capture images per class
  2. TRAIN    — One-click model training
  3. PREDICT  — Live image classification

Architecture:
  This file is UI-only. All ML lives in the FastAPI backend.
  HTTP calls are made exclusively via services.api_client.TeachableAPIClient.
"""

from __future__ import annotations

import os
import sys
from io import BytesIO
from typing import Optional

import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Path setup — allow relative imports inside the frontend package
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))

from services.api_client import TeachableAPIClient, APIError
from utils.ui_helpers import (
    bytes_to_pil,
    pil_to_bytes,
    resize_for_display,
    render_prediction_results,
    render_dataset_card,
    success,
    error,
    info,
    warning,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")


# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="TeachableMachine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Injected CSS — dark theme, professional aesthetics
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    /* ── Import fonts ──────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;700&display=swap');

    /* ── Root theme ────────────────────────────────────────────────── */
    :root {
        --bg-primary:   #0d0d1a;
        --bg-card:      #13131f;
        --bg-elevated:  #1a1a2e;
        --accent-blue:  #4fc3f7;
        --accent-green: #69f0ae;
        --accent-orange:#ff8a65;
        --accent-purple:#ce93d8;
        --text-primary: #e8eaf6;
        --text-muted:   #7986cb;
        --border:       rgba(79,195,247,0.15);
    }

    /* ── Global ────────────────────────────────────────────────────── */
    .stApp { background-color: var(--bg-primary); }
    html, body, .stApp * { font-family: 'DM Sans', sans-serif; }

    /* ── Sidebar ───────────────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: var(--bg-card);
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] * { color: var(--text-primary) !important; }

    /* ── Hide Streamlit chrome ──────────────────────────────────────── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Tab styling ───────────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: var(--bg-elevated);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid var(--border);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: var(--text-muted);
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        border-radius: 8px;
        padding: 8px 20px;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #1565c0, #0d47a1) !important;
        color: #fff !important;
        box-shadow: 0 2px 12px rgba(21,101,192,0.4);
    }

    /* ── Buttons ───────────────────────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #1565c0, #0d47a1);
        color: #fff;
        font-family: 'Space Mono', monospace;
        font-weight: 700;
        font-size: 0.82rem;
        letter-spacing: 0.06em;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        transition: all 0.2s;
        box-shadow: 0 2px 8px rgba(21,101,192,0.3);
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 16px rgba(21,101,192,0.5);
    }
    .stButton > button:active { transform: translateY(0); }

    /* ── Inputs ────────────────────────────────────────────────────── */
    .stTextInput > div > div > input,
    .stSelectbox > div > div {
        background: var(--bg-elevated) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-primary) !important;
        border-radius: 8px !important;
    }

    /* ── File uploader ─────────────────────────────────────────────── */
    [data-testid="stFileUploader"] {
        background: var(--bg-elevated);
        border: 2px dashed var(--border);
        border-radius: 12px;
        padding: 16px;
    }

    /* ── Metrics ───────────────────────────────────────────────────── */
    [data-testid="metric-container"] {
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 12px 18px;
    }
    [data-testid="metric-container"] label {
        color: var(--text-muted) !important;
        font-size: 0.75rem !important;
        font-family: 'Space Mono', monospace !important;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: var(--accent-blue) !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 1.4rem !important;
    }

    /* ── Alerts ────────────────────────────────────────────────────── */
    .stAlert { border-radius: 8px !important; }

    /* ── Progress bar ──────────────────────────────────────────────── */
    .stProgress > div > div { border-radius: 8px; }

    /* ── Divider ───────────────────────────────────────────────────── */
    hr { border-color: var(--border) !important; }

    /* ── Section cards ─────────────────────────────────────────────── */
    .phase-card {
        background: var(--bg-elevated);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }

    /* ── Scrollbar ─────────────────────────────────────────────────── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: var(--bg-primary); }
    ::-webkit-scrollbar-thumb { background: #333; border-radius: 3px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    defaults = {
        "model_trained": False,
        "training_metrics": None,
        "last_prediction": None,
        "backend_ok": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ---------------------------------------------------------------------------
# API client (cached per session)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_client() -> TeachableAPIClient:
    return TeachableAPIClient(base_url=BACKEND_URL, timeout=180)


client = get_client()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding:20px 0 10px">
                <div style="font-size:2.5rem">🧠</div>
                <div style="font-family:'Space Mono',monospace; font-size:1.1rem;
                             font-weight:700; color:#4fc3f7; letter-spacing:0.1em">
                    TEACHABLE<br>MACHINE
                </div>
                <div style="color:#555; font-size:0.7rem; margin-top:4px">
                    MobileNetV3 + LogisticRegression
                </div>
            </div>
            <hr>
            """,
            unsafe_allow_html=True,
        )

        # Backend status
        st.markdown("#### Backend Status")
        try:
            health = client.health()
            st.markdown(
                """
                <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px">
                    <span style="color:#69f0ae;font-size:0.9rem">● Connected</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.session_state.backend_ok = True

            # Model badge
            if health.get("model_ready"):
                st.session_state.model_trained = True
                st.markdown(
                    '<span style="background:#1b5e2044;color:#69f0ae;padding:3px 10px;'
                    'border-radius:20px;font-size:0.75rem;border:1px solid #69f0ae44">'
                    '✓ Model ready</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span style="background:#e65100222;color:#ff8a65;padding:3px 10px;'
                    'border-radius:20px;font-size:0.75rem;border:1px solid #ff8a6544">'
                    '⚠ No model</span>',
                    unsafe_allow_html=True,
                )
        except Exception:
            st.markdown(
                """
                <div style="color:#ef5350;font-size:0.85rem">● Backend offline</div>
                """,
                unsafe_allow_html=True,
            )
            st.session_state.backend_ok = False

        st.markdown("<hr>", unsafe_allow_html=True)

        # Dataset overview
        st.markdown("#### Dataset")
        try:
            ds = client.dataset_status()
            render_dataset_card(ds)
        except Exception:
            st.caption("Could not load dataset status.")

        st.markdown("<hr>", unsafe_allow_html=True)

        # Workflow guide
        st.markdown(
            """
            <div style="font-size:0.8rem; color:#7986cb; line-height:1.8">
                <div><b style="color:#4fc3f7">1. COLLECT</b><br>
                Upload images per class</div><br>
                <div><b style="color:#4fc3f7">2. TRAIN</b><br>
                One-click model training</div><br>
                <div><b style="color:#4fc3f7">3. PREDICT</b><br>
                Classify new images live</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<hr>", unsafe_allow_html=True)
        st.caption(f"Backend: `{BACKEND_URL}`")


# ---------------------------------------------------------------------------
# Phase 1 — Data Collection
# ---------------------------------------------------------------------------

def phase_collect() -> None:
    st.markdown(
        """
        <div class="phase-card">
            <h3 style="color:#4fc3f7;font-family:'Space Mono',monospace;
                       letter-spacing:0.08em;margin:0 0 6px">
                01 / COLLECT
            </h3>
            <p style="color:#7986cb;margin:0;font-size:0.9rem">
                Add images to each class. Upload files or capture from webcam.
                You need at least <b>2 classes</b> with images to train.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_input, col_preview = st.columns([1, 1])

    with col_input:
        class_name = st.text_input(
            "Class Name",
            placeholder="e.g. cat, dog, bottle",
            help="Enter a label for the images you are about to upload.",
        )

        source = st.radio(
            "Image Source",
            options=["📁 Upload Files", "📷 Webcam"],
            horizontal=True,
        )

        image_bytes_list: list[tuple[str, bytes, str]] = []

        if source == "📁 Upload Files":
            uploaded = st.file_uploader(
                "Select images",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                accept_multiple_files=True,
                label_visibility="collapsed",
            )
            if uploaded:
                for uf in uploaded:
                    image_bytes_list.append(
                        (uf.name, uf.read(), uf.type or "image/jpeg")
                    )
                st.caption(f"{len(uploaded)} file(s) selected")

        else:  # Webcam
            camera_photo = st.camera_input("Capture image")
            if camera_photo:
                image_bytes_list.append(
                    ("webcam_capture.jpg", camera_photo.read(), "image/jpeg")
                )
                st.caption("1 image captured from webcam")

        # Upload button
        if st.button("⬆️  Upload to Class", use_container_width=True):
            if not class_name.strip():
                warning("Enter a class name before uploading.")
            elif not image_bytes_list:
                warning("Select or capture at least one image.")
            else:
                with st.spinner(f"Uploading {len(image_bytes_list)} image(s)…"):
                    try:
                        result = client.upload_sample(
                            class_name=class_name.strip(),
                            file_objects=image_bytes_list,
                        )
                        success(
                            f"Saved **{result['saved_count']}** image(s) "
                            f"to class **{result['class_name']}** "
                            f"(total: {result['total_in_class']})."
                        )
                        st.rerun()
                    except APIError as exc:
                        error(f"Upload failed: {exc.detail}")
                    except ConnectionError as exc:
                        error(str(exc))

    with col_preview:
        # Show previews of selected images
        if image_bytes_list:
            st.markdown("**Preview**")
            preview_cols = st.columns(min(len(image_bytes_list), 4))
            for i, (fname, data, _) in enumerate(image_bytes_list[:8]):
                try:
                    img = bytes_to_pil(data)
                    img = resize_for_display(img, max_width=150)
                    with preview_cols[i % 4]:
                        st.image(img, caption=fname[:20], use_container_width=True)
                except Exception:
                    pass
        else:
            st.markdown(
                """
                <div style="height:350px;display:flex;align-items:center;
                            justify-content:center;border:1px dashed #333;
                            border-radius:10px;color:#444;font-size:2rem">
                    🖼️
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Class manager
    st.markdown("---")
    st.markdown("#### Manage Classes")
    try:
        ds = client.dataset_status()
        classes = ds.get("classes", [])
        if classes:
            del_class = st.selectbox("Select class to delete", options=["— select —"] + classes)
            if del_class != "— select —":
                if st.button(f"🗑️ Delete class '{del_class}'", type="secondary"):
                    try:
                        client.delete_class(del_class)
                        success(f"Class '{del_class}' deleted.")
                        st.rerun()
                    except APIError as exc:
                        error(f"Delete failed: {exc.detail}")
        else:
            info("No classes yet. Upload images above to get started.")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Phase 2 — Training
# ---------------------------------------------------------------------------

def phase_train() -> None:
    st.markdown(
        """
        <div class="phase-card">
            <h3 style="color:#69f0ae;font-family:'Space Mono',monospace;
                       letter-spacing:0.08em;margin:0 0 6px">
                02 / TRAIN
            </h3>
            <p style="color:#7986cb;margin:0;font-size:0.9rem">
                One click triggers the full transfer-learning pipeline:
                MobileNetV3 extracts embeddings → LogisticRegression classifier trains.
                Typically completes in &lt;30 seconds.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Dataset readiness check
    try:
        ds = client.dataset_status()
        render_dataset_card(ds)
        ready = ds.get("ready_to_train", False)
    except ConnectionError as exc:
        error(str(exc))
        return
    except APIError as exc:
        error(f"Could not fetch dataset status: {exc.detail}")
        return

    if not ready:
        warning(
            "Dataset not ready. Upload images for at least **2 different classes** "
            "in the Collect tab before training."
        )

    # Train button
    col_btn, col_status = st.columns([1, 2])
    with col_btn:
        train_disabled = not ready
        if st.button(
            "🚀  Train Model",
            disabled=train_disabled,
            use_container_width=True,
        ):
            _run_training()

    with col_status:
        if st.session_state.model_trained and st.session_state.training_metrics:
            m = st.session_state.training_metrics
            st.markdown("**Last training result**")
            c1, c2, c3 = st.columns(3)
            c1.metric("Classes", len(m.get("classes", [])))
            c2.metric("Images", m.get("total_samples", 0))
            c3.metric("Train Acc", f"{m.get('train_accuracy', 0):.1f}%")

            trained_classes = m.get("classes", [])
            if trained_classes:
                st.markdown(
                    "**Trained on:** " + " · ".join(
                        f"`{c}`" for c in trained_classes
                    )
                )

    # Model status section
    st.markdown("---")
    st.markdown("#### Model Details")
    try:
        ms = client.model_status()
        if ms.get("model_ready"):
            meta = ms.get("metadata", {})
            if meta:
                cols = st.columns(4)
                cols[0].metric("Classes", meta.get("num_classes", "—"))
                cols[1].metric("Samples", meta.get("total_samples", "—"))
                cols[2].metric("Train Acc", f"{meta.get('train_accuracy', 0):.1f}%")
                cols[3].metric(
                    "Trained at",
                    (meta.get("trained_at", "—") or "—")[:10],
                )
            else:
                info("Model is ready but metadata unavailable.")
        else:
            info("No trained model on disk yet.")
    except Exception:
        pass


def _run_training() -> None:
    """Execute training with progress feedback."""
    progress_bar = st.progress(0, text="Initialising…")
    status_placeholder = st.empty()

    try:
        progress_bar.progress(10, text="Scanning dataset…")
        status_placeholder.info("⚙️ Extracting MobileNetV3 features…")

        result = client.train()

        progress_bar.progress(100, text="Complete!")
        status_placeholder.empty()

        st.session_state.model_trained = True
        st.session_state.training_metrics = result

        success(
            f"Model trained! "
            f"**{len(result.get('classes', []))} classes** · "
            f"**{result.get('total_samples', 0)} images** · "
            f"**{result.get('train_accuracy', 0):.1f}% accuracy**"
        )
        st.rerun()

    except APIError as exc:
        progress_bar.empty()
        status_placeholder.empty()
        error(f"Training failed: {exc.detail}")
    except ConnectionError as exc:
        progress_bar.empty()
        status_placeholder.empty()
        error(str(exc))
    except Exception as exc:
        progress_bar.empty()
        status_placeholder.empty()
        error(f"Unexpected error: {exc}")


# ---------------------------------------------------------------------------
# Phase 3 — Prediction
# ---------------------------------------------------------------------------

def phase_predict() -> None:
    st.markdown(
        """
        <div class="phase-card">
            <h3 style="color:#ce93d8;font-family:'Space Mono',monospace;
                       letter-spacing:0.08em;margin:0 0 6px">
                03 / PREDICT
            </h3>
            <p style="color:#7986cb;margin:0;font-size:0.9rem">
                Upload or capture an image — the model classifies it instantly and
                shows confidence scores for all trained classes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.model_trained:
        # Check live from backend (in case page was refreshed)
        try:
            ms = client.model_status()
            if ms.get("model_ready"):
                st.session_state.model_trained = True
            else:
                warning(
                    "No trained model found. "
                    "Complete the **Collect** and **Train** phases first."
                )
                return
        except Exception:
            warning("Cannot reach backend. Check connection.")
            return

    col_input, col_result = st.columns([1, 1])

    with col_input:
        source = st.radio(
            "Image Source",
            options=["📁 Upload Image", "📷 Webcam"],
            horizontal=True,
            key="predict_source",
        )

        predict_bytes: Optional[bytes] = None
        predict_filename = "image.jpg"

        if source == "📁 Upload Image":
            uploaded = st.file_uploader(
                "Choose an image to classify",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                key="predict_upload",
                label_visibility="collapsed",
            )
            if uploaded:
                predict_bytes = uploaded.read()
                predict_filename = uploaded.name
                try:
                    img = bytes_to_pil(predict_bytes)
                    st.image(resize_for_display(img, 280), caption="Input image", use_container_width=True)
                except Exception:
                    pass
        else:
            captured = st.camera_input("Capture to classify", key="predict_camera")
            if captured:
                predict_bytes = captured.read()
                predict_filename = "webcam_capture.jpg"

        if st.button("🔍  Classify Image", use_container_width=True, disabled=predict_bytes is None):
            if predict_bytes:
                with st.spinner("Running inference…"):
                    try:
                        result = client.predict(predict_bytes, predict_filename)
                        st.session_state.last_prediction = result
                    except APIError as exc:
                        error(f"Prediction failed: {exc.detail}")
                    except ConnectionError as exc:
                        error(str(exc))
                    except Exception as exc:
                        error(f"Unexpected error: {exc}")

    with col_result:
        if st.session_state.last_prediction:
            result = st.session_state.last_prediction
            st.markdown("### 🎯 Result")
            render_prediction_results(result)
        else:
            st.markdown(
                """
                <div style="height:280px;display:flex;align-items:center;
                            justify-content:center;border:1px dashed #333;
                            border-radius:12px;color:#444;text-align:center;
                            padding:20px">
                    <div>
                        <div style="font-size:2.5rem;margin-bottom:10px">🔮</div>
                        <div style="font-size:0.85rem">
                            Prediction results will<br>appear here
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

def main() -> None:
    render_sidebar()

    # Header
    st.markdown(
        """
        <div style="padding:20px 0 10px">
            <div style="font-family:'Space Mono',monospace; font-size:1.8rem;
                         font-weight:700; color:#e8eaf6; letter-spacing:0.06em">
                🧠 TEACHABLE MACHINE
            </div>
            <div style="color:#7986cb; font-size:0.9rem; margin-top:4px">
                Train a custom image classifier in minutes — no coding required.
                &nbsp;·&nbsp; MobileNetV3 transfer learning
            </div>
        </div>
        <hr style="margin:0 0 20px">
        """,
        unsafe_allow_html=True,
    )

    # Check backend on first load
    if st.session_state.backend_ok is False:
        st.error(
            "⚠️ Cannot connect to the backend. "
            f"Ensure the FastAPI server is running at `{BACKEND_URL}`."
        )
        st.stop()

    # Three-tab workflow
    tab1, tab2, tab3 = st.tabs(
        ["01  COLLECT  📷", "02  TRAIN  🚀", "03  PREDICT  🔮"]
    )

    with tab1:
        phase_collect()

    with tab2:
        phase_train()

    with tab3:
        phase_predict()


if __name__ == "__main__":
    main()
