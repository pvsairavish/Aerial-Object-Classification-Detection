"""
SkyGuard AI — Aerial Bird & Drone Intelligence
Interactive Streamlit web application with a custom Bird & Drone visual theme,
animated radar/flight loaders, and clean non-technical airspace monitoring UI.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Paths & Internal Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MY_OUTPUT_DIR = BASE_DIR / "my_output"

IMG_SIZE = (224, 224)
YOLO_CLASS_NAMES = {0: "bird", 1: "drone"}

THRESHOLD_POLICIES = {
    "Balanced (Standard)": 0.50,
    "Strict Drone Confirmation": 0.6123,
    "High-Alert Security (Max Drone Recall)": 0.2069,
}

YOLO_IOU_THRESH = 0.60
PERSON_DET_CONF = 0.60
MIN_PERSON_AREA_RATIO = 0.03
PERSON_VETO_IOA = 0.65
PERSON_VETO_MAX_BIRD_CONF = 0.80

CROP_PAD_RATIO = 0.40
TWO_STAGE_SCAN_CONF = 0.20
TWO_STAGE_DISPLAY_CONF = 0.25
TWO_STAGE_GATE_CONF = 0.55
H5_OVERRIDE_CONF = 0.92
MIN_OVERRIDE_BOX_PX = 32
MIN_BORDERLINE_BOX_PX = 20

MODEL_DISPLAY_NAMES = {
    "best_aerial_classifier.h5": "SkyGuard Pro (ResNet50 — 99.1% Accuracy)",
    "resnet50_best.h5": "SkyGuard Pro (ResNet50 — 99.1% Accuracy)",
    "mobilenetv2_best.h5": "SkyGuard Lite (MobileNetV2 — Ultra Fast)",
    "efficientnetb0_best.h5": "SkyGuard Precision (EfficientNetB0 — Balanced)",
    "custom_cnn_best.h5": "SkyGuard Compact (Custom Aerial CNN)",
    "best_yolov8_detector.pt": "Rapid Scout Scanner (YOLOv8n — 6.9 ms)",
    "yolov8s_best.pt": "High-Precision Scanner (YOLOv8s — High Precision)",
}

DEFAULT_CLS_BENCHMARK = [
    {"Model": "SkyGuard Pro (ResNet50)", "Accuracy": "99.07%", "Precision": "97.92%", "Drone Recall": "100.00%", "F1 Score": "98.95%", "ROC-AUC": "0.9996", "Speed": "3.68 ms"},
    {"Model": "SkyGuard Lite (MobileNetV2)", "Accuracy": "97.66%", "Precision": "97.85%", "Drone Recall": "96.81%", "F1 Score": "97.33%", "ROC-AUC": "0.9975", "Speed": "1.45 ms"},
    {"Model": "SkyGuard Precision (EfficientNetB0)", "Accuracy": "97.66%", "Precision": "100.00%", "Drone Recall": "94.68%", "F1 Score": "97.27%", "ROC-AUC": "0.9979", "Speed": "1.39 ms"},
    {"Model": "SkyGuard Compact (Custom CNN)", "Accuracy": "90.19%", "Precision": "90.11%", "Drone Recall": "87.23%", "F1 Score": "88.65%", "ROC-AUC": "0.9653", "Speed": "2.32 ms"},
]

DEFAULT_YOLO_BENCHMARK = [
    {"Scanner": "Rapid Scout (YOLOv8n)", "mAP@50": "82.80%", "mAP@50-95": "50.77%", "Precision": "83.32%", "Recall": "82.11%", "Speed": "6.89 ms"},
    {"Scanner": "High-Precision (YOLOv8s)", "mAP@50": "82.77%", "mAP@50-95": "51.82%", "Precision": "87.88%", "Recall": "77.66%", "Speed": "15.63 ms"},
]

# Single-line SVGs so Markdown never interprets indentation as a code block
BIRD_SVG = (
    '<svg viewBox="0 0 64 64" width="34" height="34" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M54 18C45 18 38 23 33 29C27 21 16 14 7 15C14 21 18 28 20 34C14 35 9 39 7 44C14 42 21 43 27 46C35 49 44 45 48 36C50 31 51 26 57 22L54 18Z" '
    'fill="#38BDF8" fill-opacity="0.24" stroke="#38BDF8" stroke-width="2.5" stroke-linejoin="round"/>'
    '<circle cx="46" cy="24" r="2" fill="#E0F2FE"/>'
    '</svg>'
)

DRONE_SVG = (
    '<svg viewBox="0 0 64 64" width="34" height="34" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect x="24" y="25" width="16" height="14" rx="4" fill="#00F5D4" fill-opacity="0.22" stroke="#00F5D4" stroke-width="2.4"/>'
    '<circle cx="32" cy="32" r="3" fill="#00F5D4"/>'
    '<path d="M24 27L13 17M40 27L51 17M24 37L13 47M40 37L51 47" stroke="#00F5D4" stroke-width="2.4" stroke-linecap="round"/>'
    '<ellipse cx="13" cy="17" rx="8" ry="2.6" stroke="#A7F3D0" stroke-width="2"/>'
    '<ellipse cx="51" cy="17" rx="8" ry="2.6" stroke="#A7F3D0" stroke-width="2"/>'
    '<ellipse cx="13" cy="47" rx="8" ry="2.6" stroke="#A7F3D0" stroke-width="2"/>'
    '<ellipse cx="51" cy="47" rx="8" ry="2.6" stroke="#A7F3D0" stroke-width="2"/>'
    '</svg>'
)


def _html(markup: str) -> str:
    """Strip indentation from HTML blocks so Streamlit never parses them as Markdown code."""
    return "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())


def inject_custom_theme() -> None:
    """Apply crisp high-contrast dark aviation radar theme across all Streamlit widgets."""
    st.markdown(
        _html(
            """
            <style>
            .stApp {
                background: radial-gradient(circle at 18% 12%, #13254A 0%, #090F1E 55%, #050811 100%);
                color: #F1F5F9;
            }
            [data-testid="stHeader"] {
                background: rgba(9, 15, 30, 0.88);
                backdrop-filter: blur(8px);
                border-bottom: 1px solid rgba(56, 189, 248, 0.14);
            }
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0D162D 0%, #070C1A 100%);
                border-right: 1px solid rgba(56, 189, 248, 0.22);
            }
            /* High-contrast readable labels & controls */
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] p,
            [data-testid="stSidebar"] span,
            .stApp label,
            .stApp p {
                color: #E2E8F0;
            }
            /* File uploader dark glass dropzone */
            [data-testid="stFileUploaderDropzone"] {
                background: rgba(15, 23, 42, 0.82) !important;
                border: 1.5px dashed rgba(56, 189, 248, 0.45) !important;
                border-radius: 14px !important;
                color: #E2E8F0 !important;
            }
            [data-testid="stFileUploaderDropzone"] small,
            [data-testid="stFileUploaderDropzone"] span {
                color: #CBD5E1 !important;
            }
            [data-testid="stFileUploaderDropzone"] button {
                background: rgba(56, 189, 248, 0.16) !important;
                color: #7DD3FC !important;
                border: 1px solid rgba(56, 189, 248, 0.45) !important;
                border-radius: 8px !important;
            }
            /* Tabs */
            button[data-baseweb="tab"] {
                color: #94A3B8 !important;
                font-weight: 600 !important;
            }
            button[data-baseweb="tab"][aria-selected="true"] {
                color: #38BDF8 !important;
            }
            div[data-baseweb="tab-highlight"] {
                background-color: #38BDF8 !important;
            }
            /* Selectbox dark surface */
            div[data-baseweb="select"] > div {
                background-color: #0F172A !important;
                border-color: rgba(56, 189, 248, 0.30) !important;
                color: #F8FAFC !important;
            }
            /* Hero banner */
            .hero-banner {
                background: linear-gradient(135deg, rgba(16, 33, 68, 0.94), rgba(10, 22, 46, 0.94));
                border: 1px solid rgba(56, 189, 248, 0.32);
                border-radius: 18px;
                padding: 20px 26px;
                margin-bottom: 18px;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
                display: flex;
                align-items: center;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 16px;
            }
            .hero-title {
                font-size: 1.72rem;
                font-weight: 800;
                letter-spacing: -0.02em;
                background: linear-gradient(90deg, #38BDF8 0%, #E0F2FE 52%, #00F5D4 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin: 0;
            }
            .hero-sub {
                color: #CBD5E1;
                font-size: 0.95rem;
                margin-top: 6px;
                margin-bottom: 0;
            }
            .icon-duo {
                display: flex;
                align-items: center;
                gap: 12px;
            }
            .icon-pill {
                background: rgba(15, 23, 42, 0.85);
                border: 1px solid rgba(148, 163, 184, 0.28);
                border-radius: 14px;
                padding: 8px 14px;
                display: flex;
                align-items: center;
                gap: 8px;
                font-size: 0.85rem;
                font-weight: 600;
            }
            .bird-pill { border-color: rgba(56, 189, 248, 0.5); color: #7DD3FC; }
            .drone-pill { border-color: rgba(0, 245, 212, 0.5); color: #5EEAD4; }
            .sidebar-brand {
                background: rgba(15, 23, 42, 0.82);
                border: 1px solid rgba(56, 189, 248, 0.28);
                border-radius: 14px;
                padding: 12px 14px;
                margin-bottom: 14px;
                display: flex;
                align-items: center;
                gap: 10px;
            }
            .result-card {
                background: rgba(15, 23, 42, 0.82);
                border: 1px solid rgba(148, 163, 184, 0.24);
                border-radius: 16px;
                padding: 18px 20px;
                margin-top: 12px;
                margin-bottom: 14px;
            }
            .result-card.bird-card {
                border-color: rgba(56, 189, 248, 0.55);
                box-shadow: 0 0 24px rgba(56, 189, 248, 0.14);
            }
            .result-card.drone-card {
                border-color: rgba(0, 245, 212, 0.55);
                box-shadow: 0 0 24px rgba(0, 245, 212, 0.14);
            }
            .badge-bird {
                display: inline-block;
                background: rgba(56, 189, 248, 0.18);
                color: #7DD3FC;
                border: 1px solid rgba(56, 189, 248, 0.55);
                border-radius: 999px;
                padding: 4px 14px;
                font-weight: 700;
                font-size: 0.88rem;
            }
            .badge-drone {
                display: inline-block;
                background: rgba(0, 245, 212, 0.18);
                color: #5EEAD4;
                border: 1px solid rgba(0, 245, 212, 0.55);
                border-radius: 999px;
                padding: 4px 14px;
                font-weight: 700;
                font-size: 0.88rem;
            }
            .conf-track {
                width: 100%;
                height: 10px;
                background: rgba(148, 163, 184, 0.20);
                border-radius: 999px;
                overflow: hidden;
                margin-top: 12px;
            }
            .conf-fill-bird {
                height: 100%;
                background: linear-gradient(90deg, #0284C7, #38BDF8);
                border-radius: 999px;
            }
            .conf-fill-drone {
                height: 100%;
                background: linear-gradient(90deg, #0D9488, #00F5D4);
                border-radius: 999px;
            }
            .radar-loader {
                display: flex;
                align-items: center;
                gap: 18px;
                background: rgba(15, 23, 42, 0.9);
                border: 1px solid rgba(56, 189, 248, 0.4);
                border-radius: 16px;
                padding: 16px 22px;
                margin: 12px 0;
            }
            .radar-ring {
                position: relative;
                width: 54px;
                height: 54px;
                border-radius: 50%;
                border: 2px solid rgba(0, 245, 212, 0.35);
                background: radial-gradient(circle, rgba(0,245,212,0.12) 0%, rgba(15,23,42,0.2) 70%);
                flex-shrink: 0;
            }
            .radar-sweep {
                position: absolute;
                inset: 0;
                border-radius: 50%;
                background: conic-gradient(from 0deg, rgba(0, 245, 212, 0.6) 0deg, transparent 70deg);
                animation: spinRadar 1.3s linear infinite;
            }
            .flight-icons {
                display: flex;
                align-items: center;
                gap: 10px;
                animation: floatGlide 1.8s ease-in-out infinite;
            }
            @keyframes spinRadar {
                from { transform: rotate(0deg); }
                to { transform: rotate(360deg); }
            }
            @keyframes floatGlide {
                0%, 100% { transform: translateY(0px); }
                50% { transform: translateY(-4px); }
            }
            div[data-testid="stMetric"] {
                background: rgba(15, 23, 42, 0.82);
                border: 1px solid rgba(56, 189, 248, 0.24);
                border-radius: 14px;
                padding: 12px 16px;
            }
            </style>
            """
        ),
        unsafe_allow_html=True,
    )


def render_hero_banner() -> None:
    """Display branded Bird & Drone header."""
    st.markdown(
        _html(
            f"""
            <div class="hero-banner">
                <div>
                    <h1 class="hero-title">SkyGuard AI — Aerial Bird &amp; Drone Intelligence</h1>
                    <p class="hero-sub">Real-time airspace classification, multi-target localization &amp; visual attention insights</p>
                </div>
                <div class="icon-duo">
                    <div class="icon-pill bird-pill">{BIRD_SVG}<span>Avian Wildlife</span></div>
                    <div class="icon-pill drone-pill">{DRONE_SVG}<span>Aerial Drones</span></div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def show_aerial_loader(placeholder, title: str, subtitle: str) -> None:
    """Render an animated Bird & Drone radar loading indicator."""
    placeholder.markdown(
        _html(
            f"""
            <div class="radar-loader">
                <div class="radar-ring"><div class="radar-sweep"></div></div>
                <div class="flight-icons">{BIRD_SVG}{DRONE_SVG}</div>
                <div>
                    <div style="font-weight:700; color:#F8FAFC; font-size:1.0rem;">{title}</div>
                    <div style="color:#CBD5E1; font-size:0.86rem;">{subtitle}</div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Artifact Discovery & Cached Loaders
# ---------------------------------------------------------------------------
def find_artifact(filename: str) -> Path | None:
    for folder in (MODELS_DIR, BASE_DIR):
        candidate = folder / filename
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def discover_available_models() -> dict[str, list[Path]]:
    seen_h5: dict[str, Path] = {}
    seen_pt: dict[str, Path] = {}
    internal_pt = {"coco_person.pt", "yolov8n.pt"}
    h5_priority = {
        "best_aerial_classifier.h5": 0,
        "resnet50_best.h5": 1,
        "mobilenetv2_best.h5": 2,
        "efficientnetb0_best.h5": 3,
        "custom_cnn_best.h5": 4,
    }
    for folder in (MODELS_DIR, BASE_DIR):
        if not folder.exists():
            continue
        for p in sorted(folder.glob("*.h5")):
            seen_h5.setdefault(p.name, p)
        for p in sorted(folder.glob("*.pt")):
            if p.name not in internal_pt:
                seen_pt.setdefault(p.name, p)
    ordered_h5 = sorted(seen_h5.values(), key=lambda p: (h5_priority.get(p.name, 99), p.name))
    return {"h5": ordered_h5, "pt": list(seen_pt.values())}


def friendly_model_label(path_obj: Path) -> str:
    return MODEL_DISPLAY_NAMES.get(path_obj.name, path_obj.stem.replace("_", " ").title())


@st.cache_data
def load_metadata() -> dict:
    meta_path = find_artifact("model_metadata.json")
    if meta_path is None:
        return {}
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def infer_preprocess_mode(h5_path: Path, metadata: dict) -> str:
    name = h5_path.name.lower()
    if "mobilenet" in name:
        return "minus1_1"
    if "resnet" in name:
        return "caffe_bgr"
    if "efficientnet" in name:
        return "0_255_native"
    if "custom_cnn" in name:
        return "0_1"
    return metadata.get("champion_classifier", {}).get("preprocessing_mode", "caffe_bgr")


def get_preprocess_fn(mode: str) -> Callable[[np.ndarray], np.ndarray]:
    from tensorflow.keras.applications.efficientnet import preprocess_input as eff_prep
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mob_prep
    from tensorflow.keras.applications.resnet50 import preprocess_input as res_prep

    return {
        "0_1": lambda x: x / 255.0,
        "minus1_1": mob_prep,
        "caffe_bgr": res_prep,
        "0_255_native": eff_prep,
    }.get(mode, res_prep)


@st.cache_resource(show_spinner=False, max_entries=1)
def load_keras_classifier(model_path_str: str) -> dict:
    """Load Keras .h5 model and compile cached TF graphs for sub-second inference & Grad-CAM."""
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path_str, compile=False)

    @tf.function(input_signature=[tf.TensorSpec(shape=[None, 224, 224, 3], dtype=tf.float32)])
    def infer_batch(batch_inp):
        return model(batch_inp, training=False)[:, 0]

    backbone, backbone_idx = None, None
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            backbone, backbone_idx = layer, idx
            break

    if backbone is None:
        last_4d_idx = max(
            idx for idx, layer in enumerate(model.layers)
            if hasattr(layer, "output") and len(layer.output.shape) == 4
        )
        conv_extractor = tf.keras.Model(model.input, model.layers[last_4d_idx].output)
        head_layers = model.layers[last_4d_idx + 1:]

        @tf.function(input_signature=[tf.TensorSpec(shape=[1, 224, 224, 3], dtype=tf.float32)])
        def infer_and_cam(single_inp):
            with tf.GradientTape() as tape:
                conv_out = conv_extractor(single_inp, training=False)
                tape.watch(conv_out)
                x = conv_out
                for hl in head_layers:
                    x = hl(x, training=False)
                prob = x[:, 0]
            grads = tape.gradient(prob, conv_out)
            pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
            hmap = tf.reduce_sum(conv_out[0] * pooled, axis=-1)
            hmap = tf.maximum(hmap, 0.0) / (tf.reduce_max(hmap) + 1e-8)
            return prob[0], hmap
    else:
        head_layers = model.layers[backbone_idx + 1:]

        @tf.function(input_signature=[tf.TensorSpec(shape=[1, 224, 224, 3], dtype=tf.float32)])
        def infer_and_cam(single_inp):
            with tf.GradientTape() as tape:
                conv_out = backbone(single_inp, training=False)
                tape.watch(conv_out)
                x = conv_out
                for hl in head_layers:
                    x = hl(x, training=False)
                prob = x[:, 0]
            grads = tape.gradient(prob, conv_out)
            pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
            hmap = tf.reduce_sum(conv_out[0] * pooled, axis=-1)
            hmap = tf.maximum(hmap, 0.0) / (tf.reduce_max(hmap) + 1e-8)
            return prob[0], hmap

    # Warmup compiled graphs once on load so live user requests stay sub-second
    dummy = tf.zeros((1, 224, 224, 3), dtype=tf.float32)
    _ = infer_batch(dummy)
    _ = infer_and_cam(dummy)

    return {"model": model, "infer_batch": infer_batch, "infer_and_cam": infer_and_cam}


@st.cache_resource(show_spinner=False, max_entries=2)
def load_yolo_detector(weights_path_str: str):
    """Load and warm up an Ultralytics YOLOv8 .pt model."""
    from ultralytics import YOLO

    detector = YOLO(weights_path_str)
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    _ = detector.predict(source=dummy, imgsz=800, verbose=False)
    return detector


# ---------------------------------------------------------------------------
# Inference, Focus Heatmap & Dual-Verification Logic
# ---------------------------------------------------------------------------
def preprocess_rgb_batch(rgb_img: np.ndarray, mode: str) -> np.ndarray:
    resized = cv2.resize(rgb_img, IMG_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
    return get_preprocess_fn(mode)(np.expand_dims(resized, axis=0))


def predict_classifier_prob(clf_bundle: dict, rgb_img: np.ndarray, prep_mode: str) -> float:
    import tensorflow as tf

    inp = tf.convert_to_tensor(preprocess_rgb_batch(rgb_img, prep_mode), dtype=tf.float32)
    return float(clf_bundle["infer_batch"](inp).numpy()[0])


def predict_classifier_batch(clf_bundle: dict, rgb_crops: list[np.ndarray], prep_mode: str) -> np.ndarray:
    """Run one batched compiled forward pass across all Stage-2 crops."""
    import tensorflow as tf

    prep_fn = get_preprocess_fn(prep_mode)
    resized = np.stack(
        [cv2.resize(crop, IMG_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) for crop in rgb_crops],
        axis=0,
    )
    batch_inp = tf.convert_to_tensor(prep_fn(resized), dtype=tf.float32)
    return clf_bundle["infer_batch"](batch_inp).numpy()


def compute_prob_and_heatmap(clf_bundle: dict, rgb_img: np.ndarray, prep_mode: str) -> tuple[float, np.ndarray]:
    """Compute both P(drone) and Grad-CAM overlay in a single compiled TF pass."""
    import tensorflow as tf

    inp = tf.convert_to_tensor(preprocess_rgb_batch(rgb_img, prep_mode), dtype=tf.float32)
    prob_t, hmap_t = clf_bundle["infer_and_cam"](inp)

    hmap_resized = cv2.resize(hmap_t.numpy(), IMG_SIZE)
    hmap_color = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * hmap_resized), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    rgb_224 = cv2.resize(rgb_img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    overlay = cv2.addWeighted(rgb_224, 0.58, hmap_color, 0.42, 0)
    return float(prob_t.numpy()), overlay


def compute_ioa(box_a: list[int], box_b: list[int]) -> float:
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    return inter / area_a


def extract_context_padded_square_crop(
    rgb_img: np.ndarray, x1: int, y1: int, x2: int, y2: int, pad_ratio: float = CROP_PAD_RATIO
) -> np.ndarray:
    img_h, img_w = rgb_img.shape[:2]
    side = int(round(max(max(1, x2 - x1), max(1, y2 - y1)) * (1.0 + pad_ratio)))
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

    sx1, sy1 = cx - side // 2, cy - side // 2
    sx2, sy2 = sx1 + side, sy1 + side
    pad_l, pad_t = max(0, -sx1), max(0, -sy1)
    pad_r, pad_b = max(0, sx2 - img_w), max(0, sy2 - img_h)

    crop = rgb_img[max(0, sy1):min(img_h, sy2), max(0, sx1):min(img_w, sx2)]
    if any(p > 0 for p in (pad_l, pad_t, pad_r, pad_b)):
        mean_col = [int(c) for c in rgb_img.mean(axis=(0, 1))]
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=mean_col)
    return crop


def run_scanner(
    detector,
    rgb_img: np.ndarray,
    conf_thresh: float,
    use_person_filter: bool = False,
) -> tuple[list[dict], list[dict]]:
    bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    res = detector.predict(
        source=bgr_img, imgsz=800, conf=conf_thresh,
        iou=YOLO_IOU_THRESH, agnostic_nms=False, verbose=False,
    )[0]

    raw_items: list[dict] = []
    if res.boxes is not None:
        for box in res.boxes:
            raw_items.append({
                "xyxy": list(map(int, box.xyxy[0].tolist())),
                "class_name": YOLO_CLASS_NAMES.get(int(box.cls[0]), "target"),
                "conf": float(box.conf[0]),
            })

    # Skip COCO person detector completely unless at least one uncertain bird detection exists
    needs_person_check = use_person_filter and any(
        it["class_name"] == "bird" and it["conf"] < PERSON_VETO_MAX_BIRD_CONF for it in raw_items
    )
    person_boxes: list[list[int]] = []
    if needs_person_check:
        coco_path = find_artifact("coco_person.pt") or find_artifact("yolov8n.pt")
        coco_model = load_yolo_detector(str(coco_path) if coco_path else "yolov8n.pt")
        p_res = coco_model.predict(source=bgr_img, imgsz=640, classes=[0], conf=PERSON_DET_CONF, verbose=False)[0]
        if p_res.boxes is not None:
            img_h, img_w = p_res.orig_shape
            min_p_area = MIN_PERSON_AREA_RATIO * max(1, img_h * img_w)
            for box in p_res.boxes:
                pb = list(map(int, box.xyxy[0].tolist()))
                if max(0, pb[2] - pb[0]) * max(0, pb[3] - pb[1]) >= min_p_area:
                    person_boxes.append(pb)

    kept, filtered = [], []
    for item in raw_items:
        is_person_fp = (
            bool(person_boxes)
            and item["class_name"] == "bird"
            and item["conf"] < PERSON_VETO_MAX_BIRD_CONF
            and max(compute_ioa(item["xyxy"], pb) for pb in person_boxes) >= PERSON_VETO_IOA
        )
        (filtered if is_person_fp else kept).append(item)
    return kept, filtered


def draw_annotated_scene(rgb_img: np.ndarray, boxes: list[dict], dual_verified: bool = False) -> np.ndarray:
    canvas = rgb_img.copy()
    h, w = canvas.shape[:2]
    for b in boxes:
        x1, y1, x2, y2 = b["xyxy"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        cls_name = b.get("final_cls") or b.get("class_name", "target")
        color = (56, 189, 248) if cls_name == "bird" else (0, 245, 212)
        conf_val = b["display_conf"] if "display_conf" in b else b.get("conf", 0.0)
        label = f"{cls_name.upper()} {conf_val:.0%}"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        tag_y = max(th + 8, y1)
        cv2.rectangle(canvas, (x1, tag_y - th - 8), (x1 + tw + 10, tag_y), color, -1)
        cv2.putText(canvas, label, (x1 + 5, tag_y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (9, 15, 30), 2)
    return canvas


def run_dual_verified_scan(
    rgb_img: np.ndarray,
    detector,
    clf_bundle: dict,
    prep_mode: str,
    cls_threshold: float,
    use_person_filter: bool,
) -> tuple[list[dict], list[dict], list[dict]]:
    kept, filtered = run_scanner(detector, rgb_img, conf_thresh=TWO_STAGE_SCAN_CONF, use_person_filter=use_person_filter)
    final_boxes, summary_rows = [], []

    # Collect only boxes that require Stage-2 verification and batch them into ONE forward pass
    crops_to_eval: list[np.ndarray] = []
    crop_indices: list[int] = []
    for idx, b in enumerate(kept):
        x1, y1, x2, y2 = b["xyxy"]
        min_side = min(max(0, x2 - x1), max(0, y2 - y1))
        y_cls, y_conf = b["class_name"], b["conf"]
        needs_h5 = (
            (y_conf < TWO_STAGE_GATE_CONF)
            or (y_cls == "bird" and min_side >= MIN_OVERRIDE_BOX_PX and y_conf >= 0.35)
        )
        if needs_h5 and min_side > 2:
            crop = extract_context_padded_square_crop(rgb_img, x1, y1, x2, y2, pad_ratio=CROP_PAD_RATIO)
            if crop.size > 0:
                crops_to_eval.append(crop)
                crop_indices.append(idx)

    h5_preds_by_idx: dict[int, tuple[str, float]] = {}
    if crops_to_eval:
        probs = predict_classifier_batch(clf_bundle, crops_to_eval, prep_mode)
        for box_idx, p_drone in zip(crop_indices, probs):
            p_val = float(p_drone)
            h5_cls = "drone" if p_val >= cls_threshold else "bird"
            h5_conf = p_val if h5_cls == "drone" else (1.0 - p_val)
            h5_preds_by_idx[box_idx] = (h5_cls, h5_conf)

    for idx, b in enumerate(kept):
        x1, y1, x2, y2 = b["xyxy"]
        min_side = min(max(0, x2 - x1), max(0, y2 - y1))
        y_cls, y_conf = b["class_name"], b["conf"]
        h5_cls, h5_conf = h5_preds_by_idx.get(idx, (y_cls, y_conf))

        if y_cls == "bird" and h5_cls == "drone" and min_side >= MIN_OVERRIDE_BOX_PX and y_conf >= 0.35 and h5_conf >= H5_OVERRIDE_CONF:
            final_cls, status, keep = "drone", "Reclassified as Drone (Secondary Check)", True
        elif y_conf < TWO_STAGE_DISPLAY_CONF:
            if min_side >= MIN_BORDERLINE_BOX_PX and h5_conf >= 0.85 and h5_cls == y_cls:
                final_cls, status, keep = y_cls, "Confirmed Low-Visibility Target", True
            else:
                final_cls, status, keep = y_cls, "Filtered Background Clutter", False
        elif y_conf >= TWO_STAGE_GATE_CONF:
            final_cls, status, keep = y_cls, "High-Confidence Detection", True
        else:
            final_cls = h5_cls if (min_side >= MIN_OVERRIDE_BOX_PX and h5_conf >= H5_OVERRIDE_CONF) else y_cls
            status, keep = "Verified by Context Classifier", True

        if keep:
            disp_conf = max(y_conf, h5_conf) if final_cls == h5_cls else y_conf
            final_boxes.append({"xyxy": [x1, y1, x2, y2], "final_cls": final_cls, "display_conf": disp_conf})
            summary_rows.append({
                "Target": f"#{len(final_boxes)}",
                "Classification": "🦅 Bird" if final_cls == "bird" else "🛸 Drone",
                "Confidence": f"{disp_conf:.1%}",
                "Verification": status,
                "Region": f"({x1}, {y1}) → ({x2}, {y2})",
            })
        else:
            summary_rows.append({
                "Target": f"Clutter-{idx + 1}",
                "Classification": "Ignored",
                "Confidence": f"{y_conf:.1%}",
                "Verification": status,
                "Region": f"({x1}, {y1}) → ({x2}, {y2})",
            })
    return final_boxes, filtered, summary_rows


# ---------------------------------------------------------------------------
# Sidebar & Tabs
# ---------------------------------------------------------------------------
def render_sidebar(available: dict[str, list[Path]], metadata: dict) -> dict:
    st.sidebar.markdown(
        _html(
            f"""
            <div class="sidebar-brand">
                {BIRD_SVG}{DRONE_SVG}
                <div>
                    <div style="font-weight:800; font-size:1.04rem; color:#F8FAFC;">Airspace Controls</div>
                    <div style="font-size:0.78rem; color:#94A3B8;">Configure detection &amp; sensitivity</div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    mode = st.sidebar.radio(
        "Surveillance Mode",
        [
            "🦅 Single Target Identifier",
            "🛸 Multi-Target Airspace Scanner",
            "🛡️ Dual-Verified Surveillance Mode",
        ],
    )

    selected_h5 = None
    if available["h5"]:
        selected_h5 = st.sidebar.selectbox(
            "Identification Engine",
            available["h5"],
            format_func=friendly_model_label,
        )

    selected_pt = None
    if available["pt"]:
        selected_pt = st.sidebar.selectbox(
            "Object Scanner Engine",
            available["pt"],
            format_func=friendly_model_label,
        )

    st.sidebar.markdown("---")
    policy = st.sidebar.selectbox(
        "Alert Sensitivity",
        list(THRESHOLD_POLICIES.keys()) + ["Custom Sensitivity"],
    )
    if policy == "Custom Sensitivity":
        cls_thresh = st.sidebar.slider("Drone Alert Threshold", 0.05, 0.95, 0.50, 0.01)
    else:
        cls_thresh = THRESHOLD_POLICIES[policy]
        champ_meta = metadata.get("champion_classifier", {})
        if "Strict Drone" in policy and "optimal_f1_threshold" in champ_meta:
            cls_thresh = float(champ_meta["optimal_f1_threshold"])
        elif "High-Alert" in policy and "security_high_recall_threshold" in champ_meta:
            cls_thresh = float(champ_meta["security_high_recall_threshold"])

    scan_conf = st.sidebar.slider("Scanner Sensitivity", 0.10, 0.80, 0.25, 0.05)
    use_person_filter = st.sidebar.checkbox("Filter Ground People False Alerts", value=True)
    show_heatmap = st.sidebar.checkbox("Show AI Focus Heatmap", value=True)

    return {
        "mode": mode,
        "h5_path": selected_h5,
        "pt_path": selected_pt,
        "cls_thresh": cls_thresh,
        "scan_conf": scan_conf,
        "use_person_filter": use_person_filter,
        "show_heatmap": show_heatmap,
    }


def render_performance_tab() -> None:
    st.markdown("### Model Accuracy & Speed Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🦅 vs 🛸 Best Accuracy", "99.07%", "SkyGuard Pro")
    c2.metric("🛸 Drone Detection Recall", "100.0%", "Zero Missed Drones")
    c3.metric("⚡ Fastest Identifier", "1.39 ms", "718 FPS")
    c4.metric("📡 Best Scanner mAP@50", "82.80%", "6.89 ms / frame")

    st.markdown("#### Classification Engine Comparison")
    st.dataframe(pd.DataFrame(DEFAULT_CLS_BENCHMARK), width="stretch", hide_index=True)

    st.markdown("#### Airspace Object Scanner Comparison")
    st.dataframe(pd.DataFrame(DEFAULT_YOLO_BENCHMARK), width="stretch", hide_index=True)

    plot_roots = [d for d in (MY_OUTPUT_DIR, MODELS_DIR / "yolo_runs") if d.exists()]
    run_dirs = sorted([sub for root in plot_roots for sub in root.iterdir() if sub.is_dir()])
    if run_dirs:
        st.markdown("#### Training & Validation Visual Curves")
        run_labels = {
            "aerial_yolov8n_clean": "Rapid Scout Scanner (YOLOv8n)",
            "aerial_yolov8s_clean": "High-Precision Scanner (YOLOv8s)",
        }
        chosen_dir = st.selectbox(
            "Select Scanner Evaluation",
            run_dirs,
            format_func=lambda d: run_labels.get(d.name, d.name.replace("_", " ").title()),
        )
        chart_titles = [
            ("results.png", "Training Loss & Accuracy Progression"),
            ("BoxPR_curve.png", "Precision–Recall Performance Curve"),
            ("BoxF1_curve.png", "Confidence vs. F1-Score Curve"),
            ("confusion_matrix.png", "Bird vs. Drone Confusion Matrix"),
        ]
        found = [(chosen_dir / fn, title) for fn, title in chart_titles if (chosen_dir / fn).exists()]
        if found:
            cols = st.columns(2)
            for idx, (img_p, title) in enumerate(found):
                cols[idx % 2].image(str(img_p), caption=title, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="SkyGuard AI — Bird & Drone Surveillance",
        page_icon="🛸",
        layout="wide",
    )
    inject_custom_theme()
    render_hero_banner()

    metadata = load_metadata()
    available = discover_available_models()
    cfg = render_sidebar(available, metadata)

    # Pre-warm selected engines once into cache so image analysis completes in <1s
    warmup_slot = st.empty()
    if cfg["h5_path"] is not None or cfg["pt_path"] is not None:
        show_aerial_loader(
            warmup_slot,
            "Initializing Airspace Engines...",
            "Loading neural models into memory for sub-second analysis",
        )
        if cfg["h5_path"] is not None:
            _ = load_keras_classifier(str(cfg["h5_path"]))
        if cfg["pt_path"] is not None:
            _ = load_yolo_detector(str(cfg["pt_path"]))
        warmup_slot.empty()

    tab_scan, tab_perf = st.tabs(["📡 Live Airspace Analysis", "📊 System Performance & Benchmarks"])

    with tab_scan:
        uploaded = st.file_uploader(
            "Upload an aerial photo or surveillance frame (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )

        if uploaded is None:
            st.markdown(
                _html(
                    f"""
                    <div class="result-card">
                        <div style="display:flex; align-items:center; gap:14px;">
                            <div class="flight-icons">{BIRD_SVG}{DRONE_SVG}</div>
                            <div>
                                <div style="font-weight:700; font-size:1.05rem; color:#F8FAFC;">Ready for Airspace Inspection</div>
                                <div style="color:#CBD5E1; font-size:0.9rem;">
                                    Drop an aerial image above to distinguish <strong>Birds</strong> from <strong>Drones</strong>,
                                    highlight targets with bounding boxes, and visualize AI focus regions.
                                </div>
                            </div>
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            return

        rgb_img = np.array(Image.open(uploaded).convert("RGB"))
        loader_box = st.empty()

        if cfg["mode"] == "🦅 Single Target Identifier":
            if cfg["h5_path"] is None:
                st.warning("Identifier engine weights are unavailable in the workspace.")
                return

            show_aerial_loader(
                loader_box,
                "Scanning Target Silhouette & Flight Profile...",
                "Analyzing wing geometry, rotor symmetry, and background sky cues",
            )
            prep_mode = infer_preprocess_mode(cfg["h5_path"], metadata)
            clf_bundle = load_keras_classifier(str(cfg["h5_path"]))
            t0 = time.time()
            if cfg["show_heatmap"]:
                p_drone, heatmap_img = compute_prob_and_heatmap(clf_bundle, rgb_img, prep_mode)
            else:
                p_drone = predict_classifier_prob(clf_bundle, rgb_img, prep_mode)
                heatmap_img = None
            elapsed_ms = (time.time() - t0) * 1000.0
            loader_box.empty()

            is_drone = p_drone >= cfg["cls_thresh"]
            pred_label = "Drone" if is_drone else "Bird"
            conf = p_drone if is_drone else (1.0 - p_drone)
            card_cls = "drone-card" if is_drone else "bird-card"
            badge_cls = "badge-drone" if is_drone else "badge-bird"
            fill_cls = "conf-fill-drone" if is_drone else "conf-fill-bird"
            icon_svg = DRONE_SVG if is_drone else BIRD_SVG
            emoji_tag = "🛸 DRONE DETECTED" if is_drone else "🦅 BIRD DETECTED"

            st.markdown(
                _html(
                    f"""
                    <div class="result-card {card_cls}">
                        <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px;">
                            <div style="display:flex; align-items:center; gap:12px;">
                                {icon_svg}
                                <div>
                                    <span class="{badge_cls}">{emoji_tag}</span>
                                    <div style="font-size:1.35rem; font-weight:800; color:#F8FAFC; margin-top:6px;">
                                        {pred_label} — {conf:.1%} Confidence
                                    </div>
                                </div>
                            </div>
                            <div style="color:#CBD5E1; font-size:0.88rem;">Analysis completed in {elapsed_ms:.0f} ms</div>
                        </div>
                        <div class="conf-track">
                            <div class="{fill_cls}" style="width:{min(100, max(3, int(conf * 100)))}%;"></div>
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            col1, col2 = st.columns(2)
            col1.image(rgb_img, caption="Uploaded Aerial Scene", width="stretch")
            if heatmap_img is not None:
                col2.image(heatmap_img, caption="AI Visual Focus Heatmap", width="stretch")

        elif cfg["mode"] == "🛸 Multi-Target Airspace Scanner":
            if cfg["pt_path"] is None:
                st.warning("Object scanner weights are unavailable in the workspace.")
                return

            show_aerial_loader(
                loader_box,
                "Sweeping Airspace for Birds & Drones...",
                "Locating multiple aerial objects and filtering ground distractions",
            )
            detector = load_yolo_detector(str(cfg["pt_path"]))
            t0 = time.time()
            kept, filtered = run_scanner(detector, rgb_img, conf_thresh=cfg["scan_conf"], use_person_filter=cfg["use_person_filter"])
            elapsed_ms = (time.time() - t0) * 1000.0
            loader_box.empty()

            annotated = draw_annotated_scene(rgb_img, kept, dual_verified=False)
            col1, col2 = st.columns(2)
            col1.image(rgb_img, caption="Original Scene", width="stretch")
            col2.image(annotated, caption="Detected Aerial Targets", width="stretch")

            birds = sum(1 for b in kept if b["class_name"] == "bird")
            drones = sum(1 for b in kept if b["class_name"] == "drone")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🦅 Birds Located", birds)
            m2.metric("🛸 Drones Located", drones)
            m3.metric("🧹 False Alerts Filtered", len(filtered))
            m4.metric("⚡ Scan Time", f"{elapsed_ms:.0f} ms")

            if kept:
                rows = [
                    {
                        "Target": f"#{i}",
                        "Classification": "🦅 Bird" if b["class_name"] == "bird" else "🛸 Drone",
                        "Confidence": f"{b['conf']:.1%}",
                        "Location": f"({b['xyxy'][0]}, {b['xyxy'][1]}) → ({b['xyxy'][2]}, {b['xyxy'][3]})",
                    }
                    for i, b in enumerate(kept, start=1)
                ]
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            else:
                st.info("Airspace clear — no birds or drones detected above the current sensitivity setting.")

        else:  # Dual-Verified Surveillance Mode
            if cfg["pt_path"] is None or cfg["h5_path"] is None:
                st.warning("Dual-Verified Mode requires both the Identifier and Object Scanner engines.")
                return

            show_aerial_loader(
                loader_box,
                "Running Dual-Verified Surveillance Sweep...",
                "Stage 1: Locating aerial targets • Stage 2: Verifying uncertain wings & rotors",
            )
            detector = load_yolo_detector(str(cfg["pt_path"]))
            classifier = load_keras_classifier(str(cfg["h5_path"]))
            prep_mode = infer_preprocess_mode(cfg["h5_path"], metadata)

            t0 = time.time()
            final_boxes, filtered, summary_rows = run_dual_verified_scan(
                rgb_img, detector, classifier, prep_mode, cfg["cls_thresh"], cfg["use_person_filter"]
            )
            elapsed_ms = (time.time() - t0) * 1000.0
            loader_box.empty()

            annotated = draw_annotated_scene(rgb_img, final_boxes, dual_verified=True)
            col1, col2 = st.columns(2)
            col1.image(rgb_img, caption="Original Scene", width="stretch")
            col2.image(annotated, caption="Dual-Verified Airspace Map", width="stretch")

            birds = sum(1 for b in final_boxes if b["final_cls"] == "bird")
            drones = sum(1 for b in final_boxes if b["final_cls"] == "drone")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🦅 Verified Birds", birds)
            m2.metric("🛸 Verified Drones", drones)
            m3.metric("🧹 Filtered Alerts", len(filtered))
            m4.metric("⚡ Total Time", f"{elapsed_ms:.0f} ms")

            if summary_rows:
                st.markdown("#### Target Verification Summary")
                st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
            else:
                st.info("Airspace clear — no verified aerial targets found.")

    with tab_perf:
        render_performance_tab()


if __name__ == "__main__":
    main()
