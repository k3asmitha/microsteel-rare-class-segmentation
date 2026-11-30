from __future__ import annotations

from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image

from inference import (
    CHECKPOINTS,
    CLASS_COLORS,
    CLASS_NAMES,
    get_predictor,
    run_segmentation,
)

st.set_page_config(
    page_title="MicroSteel Segmentation Demo",
    page_icon="🔬",
    layout="wide",
)

st.title("MicroSteel — Rare-Class Semantic Segmentation")
st.write(
    "Upload a microstructure image, select its steel type, and run the trained "
    "segmentation model. Inference runs locally on your machine."
)

@st.cache_resource(show_spinner="Loading trained model...")
def cached_predictor(steel_type: str):
    return get_predictor(steel_type)

def colorize_mask(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id, color in enumerate(CLASS_COLORS):
        rgb[mask == class_id] = color
    return rgb

def make_overlay(gray_image: np.ndarray, mask_rgb: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    original_rgb = np.repeat(gray_image[:, :, None], 3, axis=2)
    return np.clip(
        (1.0 - alpha) * original_rgb.astype(np.float32)
        + alpha * mask_rgb.astype(np.float32),
        0, 255
    ).astype(np.uint8)

def mask_png_bytes(mask: np.ndarray) -> bytes:
    image = Image.fromarray(mask.astype(np.uint8), mode="L")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

with st.sidebar:
    st.header("Inference settings")
    steel_type = st.selectbox("Steel type", ["Type I", "Type II", "Type III"])
    uploaded = st.file_uploader(
        "Upload microstructure image",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
    )
    st.caption("Patch size: 256 × 256 | Stride: 128 | Inference device: CPU")
    run_button = st.button("Run segmentation", type="primary", use_container_width=True)

st.subheader("Selected model")
st.code(str(CHECKPOINTS[steel_type]), language="text")

if uploaded is None:
    st.info("Upload an image using the sidebar to begin.")
elif run_button:
    try:
        pil_image = Image.open(uploaded).convert("L")
        gray = np.asarray(pil_image, dtype=np.uint8)

        with st.spinner(f"Running {steel_type} segmentation..."):
            predict_fn, metadata = cached_predictor(steel_type)
            mask, patch_count = run_segmentation(gray, predict_fn)

        mask_rgb = colorize_mask(mask)
        overlay = make_overlay(gray, mask_rgb)

        st.success(f"Segmentation complete — processed {patch_count} patch(es).")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Original image**")
            st.image(gray, use_container_width=True, clamp=True)
        with col2:
            st.markdown("**Predicted segmentation mask**")
            st.image(mask_rgb, use_container_width=True)
        with col3:
            st.markdown("**Overlay**")
            st.image(overlay, use_container_width=True)

        st.subheader("Predicted class distribution")
        counts = np.bincount(mask.ravel(), minlength=len(CLASS_NAMES))
        total = int(mask.size)
        percentages = counts / total * 100.0

        metric_cols = st.columns(len(CLASS_NAMES))
        for i, col in enumerate(metric_cols):
            with col:
                st.metric(CLASS_NAMES[i], f"{percentages[i]:.2f}%")
                st.caption(f"{counts[i]:,} pixels")

        st.subheader("Class legend")
        legend_cols = st.columns(len(CLASS_NAMES))
        for i, col in enumerate(legend_cols):
            color = "#{:02x}{:02x}{:02x}".format(*CLASS_COLORS[i])
            with col:
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:8px;">'
                    f'<span style="display:inline-block;width:16px;height:16px;'
                    f'background:{color};border:1px solid #777;"></span>'
                    f'<span>{CLASS_NAMES[i]}</span></div>',
                    unsafe_allow_html=True,
                )

        st.subheader("Checkpoint information")
        info_cols = st.columns(4)
        info_cols[0].metric("Architecture", str(metadata.get("architecture", "—")))
        info_cols[1].metric("Configuration", str(metadata.get("configuration", "—")))
        info_cols[2].metric("Training epoch", str(metadata.get("trained_epoch", "—")))
        val_loss = metadata.get("val_loss_at_checkpoint")
        info_cols[3].metric(
            "Checkpoint val loss",
            f"{val_loss:.5f}" if isinstance(val_loss, (float, int)) else "—",
        )

        st.download_button(
            "Download predicted mask (class IDs)",
            data=mask_png_bytes(mask),
            file_name=f"{steel_type.lower().replace(' ', '_')}_predicted_mask.png",
            mime="image/png",
            use_container_width=True,
        )

        st.caption(
            "Class distribution is calculated from the model's predicted mask, "
            "not from ground-truth labels. Pixel percentages are not evaluation metrics."
        )

    except Exception as exc:
        st.error(f"Segmentation failed: {exc}")
        st.exception(exc)
elif uploaded is not None:
    st.info("Click **Run segmentation** in the sidebar when you're ready.")
