# Facial Emotion Recognition using CNN + YOLOv8

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![Gradio](https://img.shields.io/badge/Interface-Gradio-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-FER--2013-lightgrey)
![License](https://img.shields.io/badge/License-MIT-green)

A deep learning pipeline for real-time facial emotion recognition. Trained on the FER-2013 dataset using a custom CNN with advanced image preprocessing techniques. Supports single-image prediction, multi-face detection via YOLOv8, and a Gradio web interface for easy demo.

---

## Demo

> Test screenshots are available in [`Test/Tested_pics/`](./Test/Tested_pics/)

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Model Architecture](#model-architecture)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Results](#results)
- [Project Structure](#project-structure)
- [Setup & Usage](#setup--usage)
- [Dataset](#dataset)
- [Authors](#authors)

---

## Overview

This project tackles the challenge of recognizing human facial emotions from static images. It combines a custom-built Convolutional Neural Network with classic image preprocessing techniques — implemented largely from scratch — to classify faces into 7 emotion categories.

The system is designed to run on Google Colab and includes three inference modes: a simple upload widget, a multi-face YOLO-based detector, and a shareable Gradio web app.

---

## Features

- **Custom preprocessing from scratch** — Histogram Equalization, Percentile Normalization, Sharpening, and Wavelet Denoising, all implemented without high-level library wrappers
- **CNN classifier** — Trained on FER-2013, achieving ~62% validation accuracy
- **YOLOv8 face detection** — Detects and crops multiple faces in a single image before classifying each one
- **Gradio web interface** — Upload an image in the browser and get annotated emotion predictions instantly, with optional public sharing
- **Class-weighted training** — Handles the FER-2013 class imbalance automatically

---

## Model Architecture

```
Input (48x48 grayscale)
  └─ Conv2D(64, 3x3, ReLU) → BatchNorm → MaxPool(2x2) → Dropout(0.3)
  └─ Conv2D(128, 3x3, ReLU) → BatchNorm → MaxPool(2x2) → Dropout(0.4)
  └─ Conv2D(256, 3x3, ReLU) → BatchNorm → MaxPool(2x2) → Dropout(0.5)
  └─ Flatten
  └─ Dense(256, ReLU) → Dropout(0.5)
  └─ Dense(7, Softmax)

Optimizer : Adam
Loss      : Sparse Categorical Crossentropy
Metric    : Accuracy
```

---

## Preprocessing Pipeline

Each image passes through the following steps before training or inference:

| Step | Method | Description |
|------|--------|-------------|
| 1 | Histogram Equalization | Manual CDF-based LUT equalization |
| 2 | Normalization | Percentile stretching (5th–95th) to reduce outlier influence |
| 3 | Sharpening | Variance-adaptive unsharp masking via custom convolution |
| 4 | Wavelet Denoising | Skimage `denoise_wavelet` for noise reduction |

---

## Results

| Metric | Value |
|--------|-------|
| Best Validation Accuracy | ~62% |
| Best Validation Loss | ~1.01 |
| Emotions | angry, disgust, fear, happy, sad, surprise, neutral |
| Dataset | FER-2013 (35,887 images) |

---

## Project Structure

```
facial-emotion-recognition/
├── notebook/
│   └── emotion_recognition.ipynb      # Main training + inference notebook
├── models/
│   ├── best_model.keras               # Trained CNN weights (download separately)
│   └── face_yolov8n.pt                # YOLOv8 nano face detection weights
├── Test/
│   ├── Tested_pics/                   # Sample prediction screenshots
│   └── *.mp4                          # Demo video
├── docs/
│   └── ...                            # Project report and references
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note:** `best_model.keras` is not committed to this repo due to file size.
> Download it from: [Google Drive / HuggingFace link — add yours here]

---

## Setup & Usage

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/facial-emotion-recognition.git
cd facial-emotion-recognition
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your Kaggle credentials

Place your `kaggle.json` file in the project root (or `~/.kaggle/` on Linux/macOS).  
**Never commit this file — it is listed in `.gitignore`.**

### 4. Run on Google Colab (recommended)

Open `notebook/emotion_recognition.ipynb` in Google Colab and run all cells in order:

1. Cells 1–2 — Configure Kaggle and download the FER-2013 dataset
2. Cells 3–7 — Define preprocessing functions
3. Cells 8–12 — Load data and build the CNN
4. Cell 13 — Train the model
5. Cells 14+ — Run inference (widget, YOLO, or Gradio)

### 5. Inference options

**Option A — Upload widget (single face)**
```python
# Run the ipywidgets cell to upload an image and get a prediction
```

**Option B — YOLO multi-face detection**
```python
# Upload an image; YOLO detects faces, each is cropped and classified
```

**Option C — Gradio web interface**
```python
import gradio as gr
# Run the Gradio cell; a public shareable URL is generated automatically
```

---

## Dataset

**FER-2013** — Facial Expression Recognition 2013  
Source: [Kaggle — msambare/fer2013](https://www.kaggle.com/datasets/msambare/fer2013)  
License: DbCL-1.0  
Size: ~60 MB, 35,887 grayscale 48×48 images across 7 emotion classes

---

## Authors

**Mahmoud Adel** · **Youssef Omran**  
Computer Science — Image Processing Final Project
