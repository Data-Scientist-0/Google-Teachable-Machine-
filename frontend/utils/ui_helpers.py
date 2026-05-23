"""
UI helper utilities for the Streamlit frontend.

Centralises all rendering logic that is reused across multiple sections
of app.py so the main app stays clean and declarative.
"""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Optional

import streamlit as st
from PIL import Image


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def bytes_to_pil(data: bytes) -> Image.Image:
    """Convert raw bytes to a PIL Image (RGB)."""
    return Image.open(BytesIO(data)).convert("RGB")


def pil_to_bytes(img: Image.Image, fmt: str = "JPEG") -> bytes:
    """Serialize a PIL Image to bytes."""
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def resize_for_display(img: Image.Image, max_width: int = 300) -> Image.Image:
    """Proportionally resize an image so width ≤ max_width."""
    w, h = img.size
    if w <= max_width:
        return img
    ratio = max_width / w
    return img.resize((max_width, int(h * ratio)), Image.LANCZOS)


# ---------------------------------------------------------------------------
# Probability / confidence rendering
# ---------------------------------------------------------------------------


def render_prediction_results(result: dict) -> None:
    """
    Render prediction output: metric + colour-coded probability bars.

    Parameters
    ----------
    result : dict with keys "prediction", "confidence", "probabilities"
    """
    prediction = result["prediction"]
    confidence = result["confidence"]
    probabilities: dict[str, float] = result["probabilities"]

    # Top metric
    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric(
            label="🏆 Predicted Class",
            value=prediction.upper(),
            delta=f"{confidence:.1f}% confidence",
        )

    # Probability bars — st.bar_chart() as required by spec,
    # plus custom HTML labels showing exact percentages
    with col2:
        st.markdown("**Class Probabilities**")
        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)

        # ── st.bar_chart() — explicit prompt requirement ──────────────────
        import pandas as pd
        chart_data = pd.DataFrame(
            {"Probability (%)": [pct for _, pct in sorted_probs]},
            index=[cls for cls, _ in sorted_probs],
        )
        st.bar_chart(chart_data, use_container_width=True, height=200)

        # ── Detailed percentage labels below the chart ─────────────────────
        for cls, pct in sorted_probs:
            colour = "#00c853" if cls == prediction else "#4fc3f7"
            st.markdown(
                f"""<div style="display:flex;justify-content:space-between;
                         font-size:0.82rem;margin-bottom:3px">
                    <span style="color:{colour};font-weight:600">{cls}</span>
                    <span style="color:#aaa">{pct:.1f}%</span>
                </div>""",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Dataset status card
# ---------------------------------------------------------------------------


def render_dataset_card(status: dict) -> None:
    """Render a compact dataset summary card."""
    classes = status.get("classes", [])
    class_counts = status.get("class_counts", {})
    total = status.get("total_images", 0)
    ready = status.get("ready_to_train", False)

    badge_colour = "#00c853" if ready else "#ff6d00"
    badge_text = "Ready to train" if ready else "Not ready"

    st.markdown(
        f"""
        <div style="background:#1a1a2e; border:1px solid #333; border-radius:10px;
                    padding:16px; margin-bottom:12px">
            <div style="display:flex; justify-content:space-between; align-items:center">
                <span style="font-size:1rem; font-weight:700; color:#e0e0e0">
                    📦 Dataset Overview
                </span>
                <span style="background:{badge_colour}22; color:{badge_colour};
                             font-size:0.75rem; font-weight:600; padding:3px 10px;
                             border-radius:20px; border:1px solid {badge_colour}44">
                    {badge_text}
                </span>
            </div>
            <div style="margin-top:10px; color:#aaa; font-size:0.85rem">
                {len(classes)} class(es) &nbsp;·&nbsp; {total} total image(s)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if classes:
        cols = st.columns(min(len(classes), 4))
        for i, cls in enumerate(classes):
            count = class_counts.get(cls, 0)
            with cols[i % len(cols)]:
                st.markdown(
                    f"""
                    <div style="background:#16213e; border:1px solid #0f3460;
                                border-radius:8px; padding:10px; text-align:center">
                        <div style="font-size:1.4rem">🏷️</div>
                        <div style="font-weight:700; font-size:0.9rem; color:#e0e0e0;
                                    margin:4px 0">{cls}</div>
                        <div style="color:#64b5f6; font-size:0.8rem">{count} images</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# Alert helpers
# ---------------------------------------------------------------------------


def success(msg: str) -> None:
    st.success(f"✅ {msg}")


def error(msg: str) -> None:
    st.error(f"❌ {msg}")


def info(msg: str) -> None:
    st.info(f"ℹ️ {msg}")


def warning(msg: str) -> None:
    st.warning(f"⚠️ {msg}")
