<div align="center">

# 📊 SkyGuard AI — Model Comparison & Evaluation Report
### *Quantitative Benchmarks, Error Analysis & YOLOv8 Diagnostics (`Bird` vs. `Drone`)*

[![Champion Classifier](https://img.shields.io/badge/Champion%20Classifier-ResNet50%20(99.07%25)-0284C7?style=for-the-badge)](./models/best_aerial_classifier.h5)
[![Drone Recall](https://img.shields.io/badge/Drone%20Recall-100.0%25-0D9488?style=for-the-badge)](#-classification-benchmarks-214-clean-test-images)
[![ROC AUC](https://img.shields.io/badge/ROC--AUC-0.9996-6366F1?style=for-the-badge)](#-classification-benchmarks-214-clean-test-images)
[![YOLOv8n mAP50](https://img.shields.io/badge/YOLOv8n%20mAP%4050-82.80%25-F59E0B?style=for-the-badge)](#-object-detection-benchmarks-yolov8n-vs-yolov8s)
[![YOLOv8s Precision](https://img.shields.io/badge/YOLOv8s%20Precision-87.88%25-8B5CF6?style=for-the-badge)](#-object-detection-benchmarks-yolov8n-vs-yolov8s)

<br/>

[![Back to README](https://img.shields.io/badge/📘_Back_to_README-334155?style=for-the-badge)](./README.md)
[![Eval Architecture](https://img.shields.io/badge/🏗️_Evaluation_Architecture-0EA5E9?style=for-the-badge)](#-evaluation-architecture)
[![CNN Benchmarks](https://img.shields.io/badge/🧠_CNN_Benchmarks-10B981?style=for-the-badge)](#-classification-benchmarks-214-clean-test-images)
[![YOLO Diagnostics](https://img.shields.io/badge/📡_YOLOv8_Diagnostics-F97316?style=for-the-badge)](#-object-detection-benchmarks-yolov8n-vs-yolov8s)
[![Deployment Matrix](https://img.shields.io/badge/🧭_Deployment_Matrix-EC4899?style=for-the-badge)](#-deployment-selection-matrix)

---

*Notebook Source: [`aerial-object-classification-detection.ipynb`](./aerial-object-classification-detection.ipynb) · Metadata: [`models/model_metadata.json`](./models/model_metadata.json) · Hardware: Kaggle Tesla T4 (`14,912 MiB`)*

</div>

---

## 📌 Table of Contents
- [Executive Benchmark Summary](#-executive-benchmark-summary)
- [Evaluation Architecture](#-evaluation-architecture)
- [Dataset Cleaning & Split Integrity](#-dataset-cleaning--split-integrity)
- [Classification Benchmarks (214 Clean Test Images)](#-classification-benchmarks-214-clean-test-images)
- [Object Detection Benchmarks (YOLOv8n vs. YOLOv8s)](#-object-detection-benchmarks-yolov8n-vs-yolov8s)
- [Post-Processing & Dual-Verified Stage-2 Audit](#-post-processing--dual-verified-stage-2-audit)
- [Deployment Selection Matrix](#-deployment-selection-matrix)

---

## 🎯 Executive Benchmark Summary

| Badge | Track | Winning Model | Test Score | Model Size | Latency | Recommended Scenario |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| ![1st](https://img.shields.io/badge/🥇_Max_Accuracy-0284C7?style=flat-square) | **Classification** | **ResNet50** | **99.07%** Acc · **0.9895** F1 · **100%** Drone Recall | `203.53 MB` | `3.68 ms` | Airspace security & GPU servers |
| ![Edge](https://img.shields.io/badge/⚡_Cloud_%2F_Edge-10B981?style=flat-square) | **Classification** | **MobileNetV2** | **97.66%** Acc · **0.9733** F1 · **0.9975** AUC | `22.43 MB` | `1.45 ms` | Streamlit Cloud (`<100 MB` repo) |
| ![FastCNN](https://img.shields.io/badge/🎯_Zero_FP-8B5CF6?style=flat-square) | **Classification** | **EfficientNetB0** | **97.66%** Acc · **100%** Precision · **0.9979** AUC | `29.16 MB` | **`1.39 ms`** | Wildlife monitoring (`0` bird FPs) |
| ![FastYOLO](https://img.shields.io/badge/🚀_Fast_Detector-F59E0B?style=flat-square) | **Detection** | **YOLOv8n** | **0.8280** mAP@50 · **0.8211** Recall | **`6.23 MB`** | **`6.89 ms`** | Real-time video & Stage-1 scanning |
| ![PrecYOLO](https://img.shields.io/badge/🛡️_High_Precision-0D9488?style=flat-square) | **Detection** | **YOLOv8s** | **0.5182** mAP@50-95 · **0.8788** Precision | `21.51 MB` | `15.63 ms` | Tighter boxes & fewer false alarms |

---

## 🏗️ Evaluation Architecture

```mermaid
flowchart TD
    subgraph Input_Splits ["1. Audited & Cleaned Evaluation Splits"]
        A["Clean Classification Test<br/>214 Images (120 Bird / 94 Drone)"]
        B["Clean Detection Test<br/>223 Images / 270 Boxes (174 Bird / 96 Drone)"]
    end

    subgraph Cls_Eval ["2. Classification Benchmarking"]
        A --> C["Majority Baseline + Custom CNN +<br/>MobileNetV2 + ResNet50 + EfficientNetB0"]
        C --> D["Test-Time Augmentation (TTA) &<br/>3-Model Soft-Voting Ensemble"]
        C --> E["Validation PR Threshold Calibration &<br/>Grad-CAM Error Inspection"]
    end

    subgraph Det_Eval ["3. Detection & Dual-Stage Audit"]
        B --> F["YOLOv8n (25 ep) vs. YOLOv8s (50 ep)<br/>imgsz=800, iou=0.60, Class-Aware NMS"]
        F --> G["Confidence Sweep (0.15 -> 0.45) &<br/>COCO Person Veto (IoA >= 0.65)"]
        G --> H["+40% Context Square Crop<br/>ResNet50 Stage-2 Verification"]
    end

    D --> I["🏆 Final Model Selection &<br/>model_metadata.json Export"]
    E --> I
    H --> I
```

---

## 🧹 Dataset Cleaning & Split Integrity

| Split | Raw Classification | Clean Classification | Raw Detection (`Images / Boxes`) | Clean Detection |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | `2,662` (`1,414` 🦅 / `1,248` 🛸) | **`2,636`** (`-26` noise) | `2,728` / `3,923` boxes | **`2,702`** |
| **Valid** | `442` (`217` 🦅 / `225` 🛸) | **`438`** (`-4` noise) | `448` / `663` boxes | **`444`** (`624` instances) |
| **Test** | `215` (`121` 🦅 / `94` 🛸) | **`214`** (`-1` noise) | `224` / `273` boxes | **`223`** (`270` instances) |
| **Total** | **`3,319`** | **`3,288`** | **`3,400`** / **`4,859`** (`81` background) | **`3,369`** |

---

## 🧠 Classification Benchmarks (`214` Clean Test Images)

### 1. Model Scorecard (Selection Criterion: Highest **F1-Score**, tie-broken by **ROC-AUC**)

```mermaid
xychart-beta
    title "Test Accuracy (%) Across Classification Candidates"
    x-axis ["ResNet50", "MobileNetV2", "EfficientNetB0", "Custom CNN", "Baseline"]
    y-axis "Accuracy (%)" 50 --> 100
    bar [99.07, 97.66, 97.66, 90.19, 56.07]
```

| Rank | Model | Accuracy | Precision | Drone Recall | F1-Score | ROC-AUC | Best Val Acc | Train–Val Gap | Train Time | Params | `.h5` Size | Latency |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **ResNet50** | **0.9907** | 0.9792 | **1.0000** | **0.9895** | **0.9996** | **0.9863** | -0.0064 | **304.47 s** | 23.86M | 203.53 MB | 3.68 ms |
| 🥈 | **MobileNetV2** | 0.9766 | 0.9785 | 0.9681 | 0.9733 | 0.9975 | 0.9795 | 0.0092 | 337.24 s | 2.43M | 22.43 MB | 1.45 ms |
| 🥉 | **EfficientNetB0** | 0.9766 | **1.0000** | 0.9468 | 0.9727 | 0.9979 | 0.9817 | **0.0016** | 392.67 s | 4.22M | 29.16 MB | **1.39 ms** |
| 4 | **Custom CNN** | 0.9019 | 0.9011 | 0.8723 | 0.8865 | 0.9653 | 0.8584 | 0.0475 | 912.30 s | **1.26M** | **14.62 MB** | 2.32 ms |
| 5 | **Majority Baseline** | 0.5607 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | — | — | 0.00 s | 0 | — | — |

### 2. Test Confusion Matrix Breakdown (`120` 🦅 Bird · `94` 🛸 Drone)

| Model | 🦅 Bird Correct | 🦅→🛸 False Drone (FP) | 🛸 Drone Correct | 🛸→🦅 Missed Drone (FN) | Total Errors |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | `118 / 120` | `2` | **`94 / 94`** | **`0`** | **`2 / 214`** |
| **MobileNetV2** | `118 / 120` | `2` | `91 / 94` | `3` | `5 / 214` |
| **EfficientNetB0** | **`120 / 120`** | **`0`** | `89 / 94` | `5` | `5 / 214` |
| **Custom CNN** | `111 / 120` | `9` | `82 / 94` | `12` | `21 / 214` |

### 3. TTA, Soft-Voting Ensemble & Threshold Calibration (`ResNet50`)

| Strategy / Threshold Policy | Threshold | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC | Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50 (Single, Default)** | `0.5000` | **0.9907** | 0.9792 | **1.0000** | **0.9895** | **0.9996** | **2** |
| **ResNet50 (+ Horizontal Flip TTA)** | `0.5000` | 0.9813 | 0.9688 | 0.9894 | 0.9789 | 0.9995 | 4 |
| **3-Model Soft-Voting Ensemble (+ TTA)** | `0.5000` | **0.9907** | **1.0000** | 0.9787 | 0.9892 | **0.9996** | **2** |
| **ResNet50 (Val F1-Optimal)** | `0.6123` | 0.9860 | 0.9789 | 0.9894 | 0.9841 | 0.9996 | 3 |
| **ResNet50 (Security ≥99% Recall)** | `0.2069` | 0.9813 | 0.9592 | **1.0000** | 0.9792 | 0.9996 | 4 |

> [!NOTE]
> **Error & Grad-CAM Diagnosis:** ResNet50's only 2 test errors occurred on non-aerial clutter (a ceramic goose in a garden patio and a vintage photo of a man beside a tiny pigeon). Grad-CAM confirmed tight focus on drone frames/rotors, whereas tiny sky birds showed border context sensitivity—validating the Dual-Verified (`+40%` crop) architecture.

---

## 📡 Object Detection Benchmarks (`YOLOv8n` vs. `YOLOv8s`)

Evaluated on the cleaned **Test** split (`223` images, `270` boxes: `174` Bird, `96` Drone) at `imgsz=800`, `iou=0.60`, class-aware NMS.

| Detector | Epochs | Augmentation | `mAP@50` | `mAP@50-95` | Precision | Recall | Bird `mAP@50-95` | Drone `mAP@50-95` | Inference | Train Time |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **🚀 YOLOv8n** | 25 | `mosaic=1.0`, `erasing=0.2` | **0.8280** | 0.5077 | 0.8332 | **0.8211** | 0.4236 | 0.5918 | **6.89 ms** | **865.84 s** |
| **🛡️ YOLOv8s** | 50 | `+ erasing=0.4, mixup=0.15, copy_paste=0.25, cos_lr` | 0.8277 | **0.5182** | **0.8788** | 0.7766 | **0.4388** | **0.5975** | 15.63 ms | 2,596.23 s |

| `YOLOv8n` Training Curves (`25` Epochs) | `YOLOv8s` Training Curves (`50` Epochs) |
| :---: | :---: |
| ![YOLOv8n Results](./models/yolo_runs/aerial_yolov8n_clean/results.png) | ![YOLOv8s Results](./models/yolo_runs/aerial_yolov8s_clean/results.png) |

| `YOLOv8n` Precision–Recall Curve | `YOLOv8s` Precision–Recall Curve |
| :---: | :---: |
| ![YOLOv8n PR](./models/yolo_runs/aerial_yolov8n_clean/BoxPR_curve.png) | ![YOLOv8s PR](./models/yolo_runs/aerial_yolov8s_clean/BoxPR_curve.png) |

> [!IMPORTANT]
> **YOLOv8n vs. YOLOv8s Trade-Off:** `YOLOv8n` edged out `YOLOv8s` by `0.0003` on `mAP@50` (`0.8280` vs. `0.8277`) while still converging at epoch 25. **`YOLOv8s`** achieved higher `mAP@50-95` (`0.5182`), higher precision (`0.8788`), and substantially fewer background false positives (`1,874` bird + `253` drone background FPs vs. `2,892` + `289` for `YOLOv8n`).

---

## 🛡️ Post-Processing & Dual-Verified Stage-2 Audit

| Test Inference Pipeline (`223` Images / `270` GT Boxes) | Predicted Boxes | Extra FP/Dup Images | Missed Object Images | Person FPs Vetoed |
| :--- | :---: | :---: | :---: | :---: |
| `Raw (conf=0.15, iou=0.55)` | 337 | 54 | **13** | 0 |
| `Baseline (conf=0.25, iou=0.60)` | 299 | 43 | 20 | 0 |
| `Filtered + COCO Person Veto (conf=0.25, iou=0.60)` | 296 | 42 | 20 | **3** |
| `Strict + COCO Person Veto (conf=0.35, iou=0.60)` | **270** | **32** | 24 | **3** |

- **Validation Confidence Sweep (`444` images / `624` boxes):** `conf=0.15` → `mAP50=0.7953`, `conf=0.25` → `0.7725`, `conf=0.35` → `0.7565` (peak Recall `0.7833`), `conf=0.45` → `0.7169` (peak Precision `0.9076`).
- **Two-Stage `+40%` Verification (`315` Stage-1 boxes at `conf=0.20`):** `224` Direct YOLO (`conf >= 0.55`), `72` Gated → `.h5` Stage-2, `11` Borderline Recovered (`.h5 >= 0.85`), and `8` Low-Confidence Clutter Suppressed.

---

## 🧭 Deployment Selection Matrix

| Profile | Deployment Target | Classifier | Detector | Rationale |
| :---: | :--- | :--- | :--- | :--- |
| ![Sec](https://img.shields.io/badge/🛡️_Security-0284C7?style=flat-square) | **Max Accuracy / GPU Server** | **ResNet50** (`best_aerial_classifier.h5`) | **YOLOv8s** (`yolov8s_best.pt`) | `99.07%` accuracy, `100%` drone recall, highest `mAP@50-95` |
| ![Cloud](https://img.shields.io/badge/☁️_Cloud_%2F_Edge-10B981?style=flat-square) | **Streamlit Cloud / GitHub** | **MobileNetV2** (`mobilenetv2_best.h5`) | **YOLOv8n** (`best_yolov8_detector.pt`) | `28.7 MB` combined (`<100 MB` limit), `97.66%` acc, fast CPU speed |
| ![Wild](https://img.shields.io/badge/🦅_Wildlife-8B5CF6?style=flat-square) | **Wind-Farm / Wildlife** | **EfficientNetB0** (`efficientnetb0_best.h5`) | **YOLOv8n/s** (`conf=0.25` + Person Veto) | `100%` drone precision (`0` false alarms on birds) & `1.39 ms` CNN speed |
