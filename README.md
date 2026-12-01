<div align="center">

# 🦅 SkyGuard AI — Aerial Object Classification & Detection 🛸
### *Distinguishing Birds from Drones & Localizing Airspace Targets with Deep Learning & YOLOv8*

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8-0052CC?style=for-the-badge)](https://docs.ultralytics.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://aerial-object-classification-detection-tctbw8zktzrdq64tkhsm8r.streamlit.app/)
[![MLflow](https://img.shields.io/badge/MLflow-8%20Tracked%20Runs-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Author](https://img.shields.io/badge/Author-Venkata%20Sai%20Ravish%20Punati-blueviolet?style=for-the-badge)](https://github.com/pvsairavish)

<br/>

[![System Architecture](https://img.shields.io/badge/🏗️_System_Architecture-0EA5E9?style=for-the-badge)](#-system-architecture)
[![Model Architectures](https://img.shields.io/badge/🧠_Model_Architectures-8B5CF6?style=for-the-badge)](#-model-architectures)
[![Comparison Report](https://img.shields.io/badge/📊_Comparison_Report-10B981?style=for-the-badge)](./comparison_report.md)
[![UI / UX Flow](https://img.shields.io/badge/🎨_UI_%2F_UX_Design-EC4899?style=for-the-badge)](#-interactive-ui--ux-design--capabilities)
[![Run Locally](https://img.shields.io/badge/🚀_Local_Setup-F59E0B?style=for-the-badge)](#-local-installation--setup)

---

### 🌐 **Live Interactive Web Application**
👉 **[Launch SkyGuard AI on Streamlit Cloud](https://aerial-object-classification-detection-tctbw8zktzrdq64tkhsm8r.streamlit.app/)** 👈  
*[View Comparison Report (`comparison_report.md`)](./comparison_report.md) · [Explore Kaggle Notebook](./aerial-object-classification-detection.ipynb)*

</div>

---

## 📌 Table of Contents
- [Executive Summary](#-executive-summary)
- [Key Problems Addressed](#-key-problems-addressed)
- [System Architecture](#-system-architecture)
- [Model Architectures](#-model-architectures)
- [Data Quality & 20-Chart EDA Findings](#-data-quality--20-chart-eda-findings)
- [Deep Learning Dual-Engine & Benchmarks](#-deep-learning-dual-engine--benchmarks)
- [MLflow Experiment Tracking](#-mlflow-experiment-tracking)
- [Preprocessing & Dual-Verification Pipeline](#-preprocessing--dual-verification-pipeline)
- [Interactive UI / UX Design & Capabilities](#-interactive-ui--ux-design--capabilities)
- [Project Directory Structure](#-project-directory-structure)
- [Local Installation & Setup](#-local-installation--setup)
- [Author & Acknowledgements](#-author--acknowledgements)
- [License & Disclaimer](#-license--disclaimer)

---

## 🚀 Executive Summary

**SkyGuard AI** is an end-to-end Computer Vision and Deep Learning surveillance platform built to distinguish **Birds** from **Drones** in sky, foliage, coastal, and urban environments. Trained and validated on **3,319 classification images** and **3,400 object-detection scenes** (`4,859` bounding boxes), the project pairs a complete Kaggle GPU experimentation notebook ([`aerial-object-classification-detection.ipynb`](./aerial-object-classification-detection.ipynb)) with a custom Bird & Drone themed Streamlit application ([`app.py`](./app.py)) offering:

1. **AI Target Classification:** Classifies aerial scenes as **Bird** (`0`) or **Drone** (`1`) with calibrated confidence scores, benchmarked across a Majority-Class Baseline, a 4-stage **Custom Residual CNN**, **MobileNetV2**, **EfficientNetB0**, and **ResNet50** (`99.07%` accuracy, `100%` drone recall).
2. **Real-Time YOLOv8 Object Detection:** Locates and labels multiple flying or perched targets using **YOLOv8n** (`82.80%` mAP@50, `6.89 ms`) and **YOLOv8s** (`51.82%` mAP@50-95, `87.88%` precision) with flock-preserving NMS (`iou=0.60`).
3. **Dual-Verified Context Verification (`+40%` Crop):** Scans uncertain or borderline YOLOv8 detections (`conf < 0.55`) by cropping a `+40%` context-padded square around each target and verifying it with the champion classifier.
4. **Visual Explainability (Grad-CAM Heatmaps):** Highlights the exact spatial regions (wings, beaks, rotors, airframe) driving each classification decision.
5. **Ground-Person False-Positive Filter:** Applies a puffin-safe COCO `person` veto (`IoA >= 0.65`) to suppress human silhouettes mistakenly flagged as birds.

---

## 🔍 Key Problems Addressed

| Traditional Aerial Monitoring | SkyGuard AI Solution |
| :--- | :--- |
| **Visual Ambiguity at Distance:** Small birds and quadcopters look nearly identical against bright skies or trees. | **Dual-Engine Deep Learning:** Combines high-resolution `800×800` YOLOv8 localization with `224×224` ResNet50 context verification. |
| **Noisy Training Datasets:** Scraped aerial datasets often contain memes, book covers, artwork, or non-aerial clutter. | **Automated Out-of-Domain Audit:** Quarantined `31` non-aerial images via ImageNet `MobileNetV2` semantics before training. |
| **Flock Suppression & Human False Alerts:** Standard aggressive NMS drops overlapping birds; ground people trigger false alarms. | **Class-Aware NMS + Person Veto:** Preserves dense bird flocks (`iou=0.60`) while suppressing human false positives (`IoA >= 0.65`). |
| **Opaque Predictions:** Black-box scores offer little trust in security or airport surveillance workflows. | **Grad-CAM & Verification Logs:** Renders live AI Focus Heatmaps alongside per-target verification statuses in the UI. |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data_Layer ["1. Data, Quality Audit & Preprocessing Layer"]
        A["classification_dataset (3,319) &<br/>object_detection_Dataset (3,400)"] --> B["MD5 Leak Check + Out-of-Domain<br/>Quarantine (-31 Noise Images)"]
        B --> C["Classification Pipeline:<br/>224x224 Aug + Backbone Scaling"]
        B --> D["Clean YOLO Pipeline:<br/>3,369 Scenes at 800x800"]
    end

    subgraph Model_Layer ["2. Dual-Engine CV Training & MLflow Tracking"]
        C --> E["Classification Candidates<br/>Dummy / Custom CNN / MobileNetV2 / ResNet50 / EfficientNetB0"]
        D --> F["Detection Candidates<br/>YOLOv8n (25 ep) vs. YOLOv8s (50 ep)"]
        E --> G[("MLflow SQLite Store<br/>8 Finished Runs")]
        F --> G
        E --> H["Champion Classifier:<br/>ResNet50 - Acc: 99.07%, F1: 0.9895"]
        F --> I["Exported Detectors:<br/>YOLOv8n (6.89ms) & YOLOv8s (87.88% P)"]
    end

    subgraph Service_Layer ["3. Deployment Artifacts & Verification Engine"]
        H --> J["best_aerial_classifier.h5 +<br/>Lightweight .h5 Variants"]
        I --> K["best_yolov8_detector.pt &<br/>yolov8s_best.pt"]
        G --> L["model_metadata.json +<br/>yolo_runs/ Diagnostics"]
        J --> M["app.py Inference Engine<br/>Grad-CAM + +40% Dual Verification"]
        K --> M
        L --> M
    end

    subgraph UI_Layer ["4. Bird & Drone Streamlit UI"]
        M --> N1["Mode 1: Single Target Identifier + Focus Heatmap"]
        M --> N2["Mode 2: Multi-Target Airspace Scanner"]
        M --> N3["Mode 3: Dual-Verified Surveillance Radar"]
        M --> N4["Tab 2: System Performance & YOLOv8 Curves"]
    end
```

---

## 🧠 Model Architectures

```mermaid
flowchart LR
    subgraph CNN_Scratch ["Custom Residual CNN (1.26M Params)"]
        C0["224x224x3 Input [0..1]"] --> C1["Conv2D(32) + BN + ReLU"]
        C1 --> C2["4x Residual Blocks (32->64->128->256)<br/>1x1 Shortcut + MaxPool + L2"]
        C2 --> C3["GAP + BN + Drop(0.4) -> Dense(128) -> Sigmoid"]
    end

    subgraph Transfer_Models ["Transfer Learning (ResNet50 / MobileNetV2 / EfficientNetB0)"]
        T0["224x224x3 Backbone Scaling"] --> T1["ImageNet Backbone (Top-30 Unfrozen, BN Frozen)"]
        T1 --> T2["GAP + BN + Drop(0.35) -> Dense(128) -> Sigmoid"]
    end

    subgraph YOLO_Arch ["YOLOv8 Detector + Stage-2 Verifier"]
        Y0["800x800x3 RGB"] --> Y1["CSPDarknet -> PAN-FPN -> Decoupled Head"]
        Y1 --> Y2["Class-Aware NMS (iou=0.60) + Person Veto"]
        Y2 --> Y3["Uncertain Boxes -> +40% Square Crop -> ResNet50"]
    end
```

| Model | Input & Scaling | Core Backbone / Layers | Head & Regularization | Parameters |
| :--- | :--- | :--- | :--- | :---: |
| **Custom Residual CNN** | `224×224×3`, `[0, 1]` | `Conv32` stem + `4` residual skip blocks (`32, 64, 128, 256`) | `GAP` → `BN` → `Drop(0.4)` → `Dense(128)` → `Drop(0.3)` → `Sigmoid` | `1,263,329` |
| **ResNet50** | `224×224×3`, Caffe BGR | ImageNet `ResNet50` (`top-30` fine-tuned, `BN` frozen) | `GAP` → `BN` → `Drop(0.35)` → `Dense(128)` → `Drop(0.3)` → `Sigmoid` | `23,858,305` |
| **MobileNetV2** | `224×224×3`, `[-1, 1]` | ImageNet `MobileNetV2` (`top-30` fine-tuned, `BN` frozen) | Same unified `GAP + BN + Dense(128) + Sigmoid` head | `2,427,201` |
| **EfficientNetB0** | `224×224×3`, `[0, 255]` | ImageNet `EfficientNetB0` (`top-30` fine-tuned, `BN` frozen) | Same unified `GAP + BN + Dense(128) + Sigmoid` head | `4,218,788` |
| **YOLOv8n / YOLOv8s** | `800×800×3` RGB | `CSPDarknet` + `PAN-FPN` (`73` / `72` fused layers) | Anchor-free Decoupled `Box + DFL + Cls` (`2` classes) | `3.13M` / `11.13M` |

---

## 📊 Data Quality & 20-Chart EDA Findings

The notebook executes full integrity checks and **20 visual EDA charts** across all classification and detection images:

- **Completeness & Zero Leakage:** **0** exact MD5 duplicates, **0** cross-split duplicates, **0** corrupt images, **0** missing `.txt` label files, and **0** malformed YOLO coordinates across `3,319` classification and `3,400` detection images (`416×416` RGB).
- **Out-of-Domain Quarantine:** Flagged and removed **31** noisy non-aerial samples (`26` train, `4` valid, `1` test — memes, book covers, artwork) before training, leaving **`3,288`** clean classification images (`2,636 / 438 / 214`) and **`3,369`** clean detection scenes (`2,702 / 444 / 223`).
- **Class & Box Distribution:** Classification classes are balanced (`1,752` Bird `52.8%` vs. `1,567` Drone `47.2%` raw); detection annotations total **`4,859`** boxes (`3,157` Bird, `1,702` Drone) plus **`81`** empty background frames to curb false positives.
- **Visual Domain Insights:** Bird images exhibit higher natural hue/foliage variance and tiny distant targets, whereas drone images show stronger geometric edges and metallic contrast—motivating multi-scale `800×800` detection and `+40%` context padding.

---

## 🤖 Deep Learning Dual-Engine & Benchmarks

Models are evaluated on the exact held-out clean **Test** splits (`214` classification images / `223` detection images with `270` objects). Full breakdowns are available in [`comparison_report.md`](./comparison_report.md).

### 1. Classification Benchmarks (Target: `Bird [0]` vs. `Drone [1]`)
*Selection Criterion: Highest test **F1-Score** (tie-breaker: **ROC-AUC** & **Accuracy**)*

| Model | Accuracy | Precision | Drone Recall | F1-Score | ROC-AUC | `.h5` Size | Latency / FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **🏆 ResNet50 (Champion)** | **0.9907** | 0.9792 | **1.0000** | **0.9895** | **0.9996** | 203.53 MB | 3.68 ms / 271.7 |
| **MobileNetV2** | 0.9766 | 0.9785 | 0.9681 | 0.9733 | 0.9975 | 22.43 MB | 1.45 ms / 691.4 |
| **EfficientNetB0** | 0.9766 | **1.0000** | 0.9468 | 0.9727 | 0.9979 | 29.16 MB | **1.39 ms** / **718.8** |
| **Custom Residual CNN** | 0.9019 | 0.9011 | 0.8723 | 0.8865 | 0.9653 | **14.62 MB** | 2.32 ms / 431.9 |
| **Majority Baseline** | 0.5607 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | — | — |

### 2. Object Detection Benchmarks (Target: `bird [0]`, `drone [1]`)
*Evaluated at `imgsz=800`, `iou=0.60`, class-aware NMS (`agnostic_nms=False`)*

| Detector | Epochs | `mAP@50` | `mAP@50-95` | Precision | Recall | Bird AP@50 | Drone AP@50 | Inference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **🚀 YOLOv8n (Exported Champion)** | 25 | **0.8280** | 0.5077 | 0.8332 | **0.8211** | **0.735** | 0.921 | **6.89 ms** |
| **🛡️ YOLOv8s (High Precision)** | 50 | 0.8277 | **0.5182** | **0.8788** | 0.7766 | 0.733 | **0.922** | 15.63 ms |

---

## 📈 MLflow Experiment Tracking

All **8 experiments** (`FINISHED`) are logged in MLflow (`Aerial_Object_Classification_Detection`, SQLite backend):
- **6 Classification Runs:** `Baseline_Majority_Class`, `Custom CNN`, `MobileNetV2`, `ResNet50`, `EfficientNetB0`, and `SoftVoting_Ensemble_TTA`.
- **2 Detection Runs:** `YOLOv8n_Clean_Detector` and `YOLOv8s_Clean_Detector`.
- **Logged Artifacts:** Hyperparameters, test/validation metrics, training duration, and serialized `.h5` / `.pt` model checkpoints.

---

## 🧪 Preprocessing & Dual-Verification Pipeline

| Stage | Configuration / Rule | Purpose |
| :--- | :--- | :--- |
| **Training Augmentation** | Flip, Rotation (`0.12`), Zoom (`0.15`), Crop (`192→224`), Contrast/Brightness (`0.15`) | Prevents overfitting on training batches only |
| **Model-Exact Scaling** | `[0,1]` (Custom), `[-1,1]` (MobileNetV2), Caffe BGR (ResNet50), `[0,255]` (EfficientNetB0) | Prevents `.h5` `Lambda` serialization errors |
| **Ground Person Filter** | COCO `person` (`conf >= 0.60`, `area >= 3%`) vetoes overlapping `bird` boxes (`IoA >= 0.65`) | Eliminates false bird alerts on people |
| **Dual-Verified `+40%` Crop** | `conf >= 0.55` Direct Keep · `0.25–0.55` `.h5` Stage-2 · `0.20–0.25` Recover/Suppress | Recovers borderline targets & cuts clutter |

---

## 🎨 Interactive UI / UX Design & Capabilities

```mermaid
sequenceDiagram
    autonumber
    actor Operator as Airspace Operator
    participant UI as SkyGuard AI Dashboard
    participant Loader as Animated Bird/Drone Radar
    participant Engine as Dual CV Engine (.h5 + .pt)
    participant XAI as Grad-CAM & Audit Summary

    Operator->>UI: Select Mode, Engine & Alert Sensitivity
    Operator->>UI: Upload Aerial Photo / Frame
    UI->>Loader: Display Animated Bird & Drone Radar Sweep
    UI->>Engine: Dispatch Image (Identifier / Scanner / Dual-Verified)
    Engine-->>UI: Return Predictions, Boxes & Confidence Scores
    UI->>XAI: Generate AI Focus Heatmap / Target Verification Table
    XAI-->>Operator: Render High-Contrast Results & Performance Tab
```

- **🦅 Mode 1 — Single Target Identifier:** Displays Bird/Drone classification badge, confidence progress bar, inference latency, and side-by-side **AI Focus Heatmap** (Grad-CAM).
- **🛸 Mode 2 — Multi-Target Airspace Scanner:** Draws color-coded bounding boxes (`#38BDF8` Bird, `#00F5D4` Drone), target counts, false-alert counter, and structured location table.
- **🛡️ Mode 3 — Dual-Verified Surveillance Mode:** Runs Stage-1 YOLOv8 scanning (`conf=0.20`) followed by Stage-2 `+40%` context crop verification with a per-target verification log.
- **📊 Tab 2 — System Performance & Benchmarks:** Interactive KPI cards, classifier & scanner comparison tables, and saved YOLOv8 training/PR/confusion matrix plots.

---

## 📂 Project Directory Structure

```text
Aerial Object Classification Detection/
│
├── app.py                                        # Bird & Drone themed Streamlit application
├── aerial-object-classification-detection.ipynb  # Executed EDA, Training, Grad-CAM, YOLOv8 & MLflow notebook
├── comparison_report.md                          # Quantitative & visual model comparison report
├── requirements.txt                              # Python dependencies for Streamlit & CV deployment
├── packages.txt                                  # Linux OS packages (libgl1, libglib2.0-0) for Streamlit Cloud
├── README.md                                     # Project documentation & architecture guide
├── .streamlit/
│   └── config.toml                               # Native dark airspace theme configuration
└── models/
    ├── best_aerial_classifier.h5                 # Champion ResNet50 classifier (203.53 MB)
    ├── mobilenetv2_best.h5                       # Lightweight MobileNetV2 classifier (22.43 MB)
    ├── efficientnetb0_best.h5                    # Fastest EfficientNetB0 classifier (29.16 MB)
    ├── custom_cnn_best.h5                        # Custom Residual CNN (14.62 MB)
    ├── best_yolov8_detector.pt                   # YOLOv8n detector (6.23 MB)
    ├── yolov8s_best.pt                           # YOLOv8s detector (21.51 MB)
    ├── model_metadata.json                       # Preprocessing modes & calibrated thresholds
    └── yolo_runs/                                # YOLOv8 training curves, PR curves & confusion matrices
```

---

## 💻 Local Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/pvsairavish/Aerial-Object-Classification-Detection.git
cd Aerial-Object-Classification-Detection
```

### 2. Create and Activate Virtual Environment
```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501` — or open the deployed app directly at **[SkyGuard AI Live App](https://aerial-object-classification-detection-tctbw8zktzrdq64tkhsm8r.streamlit.app/)**.

### 5. Why `packages.txt` Is Included (Streamlit Cloud Deployment)
- **Why it was created:** When deploying on **Streamlit Community Cloud** (which runs inside a minimal Debian Linux container), `ultralytics` installs `opencv-python`. Without OS-level graphics libraries, `import cv2` fails with `ImportError: libGL.so.1: cannot open shared object file`.
- **What it is used for:** Unlike `requirements.txt` (which installs **Python** packages via `pip`), [`packages.txt`](./packages.txt) instructs Streamlit Cloud's Linux builder to automatically run `apt-get install` for **system-level APT dependencies** before launching `app.py`.
- **Purpose of each package in `packages.txt`:**
  - `libgl1` — Provides the OpenGL shared library (`libGL.so.1`) required by OpenCV (`cv2`).
  - `libglib2.0-0` — Provides GLib runtime libraries (`libglib-2.0.so.0` / `libgthread-2.0.so.0`) needed for OpenCV image processing on headless Linux servers.

> [!NOTE]
> **GitHub File Size Tip:** `models/best_aerial_classifier.h5` (`203.53 MB`) exceeds GitHub's `100 MB` file limit. Use **Git LFS** for the full `ResNet50` file, or deploy `models/mobilenetv2_best.h5` (`22.43 MB`) + `models/best_yolov8_detector.pt` (`6.23 MB`) directly for Streamlit Cloud.

---

## 👨‍💻 Author & Acknowledgements

**Venkata Sai Ravish Punati**  
- **GitHub:** [@pvsairavish](https://github.com/pvsairavish)  
- **Repository:** [Aerial-Object-Classification-Detection](https://github.com/pvsairavish/Aerial-Object-Classification-Detection)  
- **Email:** punatiravish@gmail.com  
- **Live App:** [https://aerial-object-classification-detection-tctbw8zktzrdq64tkhsm8r.streamlit.app/](https://aerial-object-classification-detection-tctbw8zktzrdq64tkhsm8r.streamlit.app/)

---

## ⚖️ License & Disclaimer

*Educational & Research Disclaimer: Models are trained on curated aerial image benchmarks (`classification_dataset` and `object_detection_Dataset`). Real-world airspace, radar, and defense deployments require domain-specific validation across weather, lighting, and sensor conditions.*
