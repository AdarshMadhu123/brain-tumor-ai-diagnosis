# Advanced AI Medical Intelligence Platform

An end-to-end AI application for brain tumor detection from MRI scans, combining Deep Learning, Explainable AI (Grad-CAM), and LLM-generated medical reports.

## Overview

This platform:
- Classifies brain MRI scans into 4 categories: glioma, meningioma, pituitary tumor, or no tumor
- Explains predictions visually using Grad-CAM heatmaps
- Generates plain-language preliminary reports using Google's Gemini LLM
- Exposes REST API endpoints for predictions and history
- Logs every prediction to a SQLite database
- Provides a Streamlit web interface for easy interaction

**Disclaimer:** This is an AI-assisted decision-support tool only. It does not provide medical diagnoses. All results must be reviewed and confirmed by a qualified radiologist.

## Model Performance

- **Test Accuracy:** 95.12%
- **Classes:** glioma, meningioma, notumor, pituitary
- Precision/Recall breakdown available in the project report (PDF)

## Architecture

```
MRI Image → CNN Model → Prediction + Confidence
                ↓
          Grad-CAM Heatmap (explainability)
                ↓
          Gemini LLM (plain-language report)
                ↓
     Flask REST API → SQLite Database (logging)
                ↓
          Streamlit Web UI (user interface)
```

## Tech Stack

- **Deep Learning:** TensorFlow / Keras (CNN)
- **Explainable AI:** Grad-CAM
- **LLM:** Google Gemini API
- **Backend:** Flask (REST API)
- **Database:** SQLite
- **Frontend:** Streamlit
- **Containerization:** Docker

## Project Structure

```
brain_tumor_project/
├── app.py                  # Flask API (predict, history, health endpoints)
├── streamlit_app.py        # Streamlit web interface
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── model/
│   └── brain_tumor_weights.weights.h5   # Download separately, see below
└── database/                # Created automatically at runtime
```

## Setup Instructions

### 1. Download the trained model

The model weights file (~210MB) is hosted separately on Hugging Face due to GitHub's file size limits.

Download it from:
**[brain_tumor_weights.weights.h5](https://huggingface.co/adarshmadhu/brain-tumor-classifier-weights/resolve/main/brain_tumor_weights.weights.h5)**

Place it inside a `model/` folder in the project root.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set your Gemini API key

```bash
# Windows PowerShell
$env:GEMINI_API_KEY="your_api_key_here"

# macOS/Linux
export GEMINI_API_KEY="your_api_key_here"
```

### 4. Run the Flask API

```bash
python app.py
```

API will be available at `http://127.0.0.1:5000`

### 5. Run the Streamlit interface (in a separate terminal)

```bash
streamlit run streamlit_app.py
```

## API Endpoints

| Endpoint    | Method | Description                                                              |
|-------------|--------|---------------------------------------------------------------------------|
| `/health`   | GET    | Health check                                                             |
| `/predict`  | POST   | Upload an MRI image, returns prediction, confidence, Grad-CAM image, and LLM report |
| `/history`  | GET    | Returns all past predictions from the database                           |

## Running with Docker

```bash
docker build -t brain-tumor-api .
docker run -p 5000:5000 -e GEMINI_API_KEY="your_api_key_here" brain-tumor-api
```

## Dataset

Model trained on a brain tumor MRI classification dataset (4 classes: glioma, meningioma, notumor, pituitary).

## Limitations & Future Improvements

- Model trained on a limited dataset; larger and more diverse datasets would improve generalization
- Current architecture is a simple CNN; transfer learning (e.g., ResNet, EfficientNet) could improve accuracy further
- No user authentication on the API currently
- LLM report generation depends on external API availability and rate limits

## Author

Adarsh Madhu
