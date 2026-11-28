# 🌱 AgriSense AI — Crop Disease Detection + Hindi/English Treatment Advisory

[![CI](https://github.com/narendrakalam2001/agrisense-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/narendrakalam2001/agrisense-ai/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-FF6F00.svg)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-3-D00000.svg)](https://keras.io)
[![EfficientNetB3](https://img.shields.io/badge/Model-EfficientNetB3-2E7D32.svg)](https://arxiv.org/abs/1905.11946)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.44%25-brightgreen.svg)](#-model-results)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-Farmer%20Portal-FF4B4B.svg)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/RAG-ChromaDB-5D4037.svg)](https://www.trychroma.com)
[![Gemini](https://img.shields.io/badge/LLM-Gemini%203.8%20Flash-4285F4.svg)](https://ai.google.dev)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://docker.com)
[![AWS Lambda](https://img.shields.io/badge/AWS-Lambda%20(live%20API)-FF9900.svg)](#-aws-lambda-deployment-live-api)
[![Tests](https://img.shields.io/badge/Tests-85%20passed-brightgreen.svg)](#-test-coverage)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Domain:** AgriTech / Computer Vision + RAG + Conversational AI  
> **Problem:** Multi-class leaf-image classification (38 classes: 26 diseases + 12 healthy) with a bilingual treatment plan and a farmer chatbot  
> **Dataset:** [New Plant Diseases Dataset (Augmented) — 87,867 images · 38 classes · 14 crops](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) (augmented version of [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease))  
> **Target stakeholders:** Agri-input and agri-tech companies · State Agriculture Departments · Krishi Vigyan Kendras — aligned with the Digital Agriculture Mission

---

## 💡 Why This Project Matters

Crop disease is caught late because the people who can diagnose it are far away. The project brief this system was built against cites roughly **30 % of Indian crop yield lost to disease (≈ ₹90,000 crore a year)** and about **one agriculture extension officer per 1,000 farmers**. Existing diagnosis apps are mostly English-only. AgriSense AI is a working end-to-end prototype of the alternative:

- A **leaf photo** goes in; an **EfficientNetB3** classifier returns the disease, a confidence score, the top-3 candidates and a **Grad-CAM heatmap** showing which part of the leaf drove the decision
- A **RAG treatment engine** (ChromaDB + curated JSON knowledge base) returns a structured plan — *immediate action · chemical treatment (dose, frequency, safety) · organic alternative · prevention · expected recovery* — in **Hindi or English**
- **Kisan Saathi**, a Gemini-powered chatbot with 5 tools, answers follow-up questions in **Hindi, English or Hinglish** and refuses non-farming topics
- A **weather module** turns a 5-day OpenWeatherMap forecast into a daily fungal-risk rating and recommended spray days
- Everything is served two ways: a **Streamlit farmer portal** and a **FastAPI backend** (for mobile apps, WhatsApp bots or partner systems)

> ⚠️ **This is an advisory prototype.** The treatment knowledge base is starter content compiled for this project — not a reproduction of ICAR publications — and must be validated by an agronomist / Krishi Vigyan Kendra before any real-world use. See [Ethical Considerations & Limitations](#-ethical-considerations--limitations).

---

## 🏆 Model Results

Single architecture, trained once on Kaggle (T4 ×2). Metrics are on the held-out test half of the dataset's `valid/` split.

| Metric | Result | Target |
|---|---|---|
| **Test accuracy** | **98.44 %** | ≥ 92 % ✅ |
| **Top-5 accuracy** | **100.00 %** | — |
| **Macro F1** | **0.9843** | — |
| **Weakest class F1** | **0.8847** | ≥ 0.85 ✅ |
| Mean inference latency | 0.112 s / image (measured on Kaggle T4 GPU) | ≤ 2 s on CPU — *CPU latency not yet benchmarked* |
| Model size | 12.01 MB (TFLite) | mobile-friendly |
| Training time | ≈ 2 h 39 min fit time (≈ 2 h 48 min full pipeline) | — |

**Training configuration:** EfficientNetB3 (ImageNet weights, 300×300 input, 11.6 M parameters) → GlobalAveragePooling → BatchNorm → Dense(512) → Dropout → Softmax(38). Two phases: **Phase 1** trains the new head with the base frozen (3 epochs, lr 1e-3); **Phase 2** unfreezes the top 30 base layers — BatchNorm kept frozen, leaving 23 trainable layers — and fine-tunes (6 epochs, lr 1e-5). Best epoch is restored by `EarlyStopping(restore_best_weights=True)`.

### All epochs (nothing hidden)

| Phase | Epoch | Train acc | Val acc | Val loss | |
|---|---|---|---|---|---|
| 1 | 1 | 0.8707 | 0.9491 | 0.1545 | |
| 1 | 2 | 0.9165 | 0.9615 | 0.1201 | ⭐ best of phase 1 |
| 1 | 3 | 0.9305 | 0.9531 | 0.1564 | |
| 2 | 1 | 0.9493 | 0.9723 | 0.0853 | |
| 2 | 2 | 0.9609 | 0.9733 | 0.0738 | |
| 2 | 3 | 0.9672 | 0.9770 | 0.0623 | |
| 2 | 4 | 0.9700 | 0.9782 | 0.0578 | |
| 2 | 5 | 0.9739 | 0.9823 | 0.0508 | |
| 2 | 6 | 0.9758 | 0.9824 | 0.0487 | ⭐ **final model** |

Per-class precision / recall / F1 for **all 38 classes** (including the weakest) are stored in [`models/model_card.json`](models/model_card.json); the confusion matrix is in [`docs/plots/confusion_matrix.png`](docs/plots/confusion_matrix.png).

> **Model selection note:** one architecture (EfficientNetB3, as specified in the project brief) was trained; "best" above means the best *epoch*, not the best of several models. A challenger comparison (e.g. MobileNetV2 / EfficientNetB0) is on the [roadmap](#-roadmap).

---

## 🔗 Live Links

| Service | URL |
|---|---|
| 🌾 **Farmer Portal (Streamlit)** |[https://agrisense-ai-dashboard.streamlit.app](https://agrisense-ai-dashboard.streamlit.app) |
| 🚀 **FastAPI (Swagger UI) — AWS Lambda** | [https://27u3kfls57iudbbzpnpneochwy0faytk.lambda-url.ap-southeast-2.on.aws/docs](https://27u3kfls57iudbbzpnpneochwy0faytk.lambda-url.ap-southeast-2.on.aws/docs) · health check: [`/health`](https://27u3kfls57iudbbzpnpneochwy0faytk.lambda-url.ap-southeast-2.on.aws/health) · see [AWS Lambda Deployment](#-aws-lambda-deployment-live-api) |
| 🖥️ **FastAPI — local / Docker** | `python scripts/run_api.py` → `http://localhost:8000/docs` (full build with Grad-CAM; the Render Blueprint is also included, but it needs a plan with at least 2 GB RAM) |
| 📓 **EDA Notebook** | [notebooks/agrisense_ai_eda.ipynb](notebooks/agrisense_ai_eda.ipynb) |
| 🧠 **Model Card** | [models/model_card.json](models/model_card.json) |


> ⚠️ AWS Lambda cold start: ~1–10 s on the first request after the function has been idle (CloudWatch `Init Duration`, see [measured numbers](#-aws-lambda-deployment-live-api)). Later requests are fast.

---

## 🌍 AWS Lambda Deployment (Live API)

The FastAPI backend runs on **AWS Lambda** as a **container image** and is exposed through a **Lambda Function URL** (the Streamlit portal stays hosted where it already is and does not call this API).

- **Swagger UI:** [https://27u3kfls57iudbbzpnpneochwy0faytk.lambda-url.ap-southeast-2.on.aws/docs](https://27u3kfls57iudbbzpnpneochwy0faytk.lambda-url.ap-southeast-2.on.aws/docs)
- **Endpoints:** `/health` · `/detect` · `/chat` · `/disease/{class_name}` · `/diseases`

### Setup

| Item | Value |
|---|---|
| Compute | AWS Lambda, container image, `x86_64`, Python 3.11 base image |
| Region | `ap-southeast-2` (Sydney) |
| Memory / timeout | 1536 MB / 90 s |
| Handler | `serving.api.handler` (FastAPI wrapped with [Mangum](https://github.com/jordaneremieff/mangum)) |
| Image registry | Amazon ECR · image size **323 MB** |
| Public endpoint | Lambda Function URL, auth type `NONE`; CORS is handled by FastAPI, not by the Function URL |
| Secrets | `GEMINI_API_KEY`, `OPENWEATHERMAP_API_KEY` are Lambda environment variables (never baked into the image) |
| Logs | Amazon CloudWatch Logs |
| Cost guardrails | Reserved concurrency = 5 · monthly spend limit $20 · AWS Budgets alert at $1/month |

**AWS services used:** Lambda · ECR · Function URL · CloudWatch · Budgets · IAM

### Lite build

The image is built from [`Dockerfile.lambda`](Dockerfile.lambda) with [`requirements-lambda.txt`](requirements-lambda.txt) and runs with `AGRISENSE_LITE=1`. The full `Dockerfile` (TensorFlow + ChromaDB) is unchanged and is used when `AGRISENSE_LITE` is not set.

| | Full build (local / Render) | Lite build (AWS Lambda) |
|---|---|---|
| Inference | TensorFlow / Keras `.h5` | TFLite model through `ai-edge-litert` |
| Treatment-plan retrieval | ChromaDB + `all-MiniLM-L6-v2` (PyTorch) | NumPy TF-IDF search over the same knowledge base (`src/lite_retriever.py`) |
| Grad-CAM | Yes | **No** (TFLite exposes no gradients), so `gradcam_image_base64` is `null` |
| Image | several GB | 323 MB (ECR) |

### Measured numbers (CloudWatch, 1536 MB)

| Metric | Observed |
|---|---|
| Cold start (CloudWatch `Init Duration`) | ~1–10 s (the slowest ones came right after deploying a new image) |
| `/health` (warm) | about 90 ms |
| `/detect` | about 4 s on a request made right after a cold start |
| `/chat` (warm) | about 13 s, because the Gemini tool-calling loop makes several model calls |
| Peak memory used | 161–224 MB |

These are single observations, not a benchmark.

### Updating the deployment

```bash
docker build --platform linux/amd64 --provenance=false -f Dockerfile.lambda -t agrisense-api .
aws ecr get-login-password --region ap-southeast-2 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.ap-southeast-2.amazonaws.com
docker tag agrisense-api:latest <ACCOUNT_ID>.dkr.ecr.ap-southeast-2.amazonaws.com/agrisense-api:latest
docker push <ACCOUNT_ID>.dkr.ecr.ap-southeast-2.amazonaws.com/agrisense-api:latest
# then: Lambda console → agrisense-api → Code → Deploy new image → pick the new :latest
```

Lambda pins the image by digest, so pushing a new `:latest` does not change the function until you deploy the new image.

> Never commit `.env`. On Lambda the two API keys live only in the function's environment variables.

---

## 🏗️ System Architecture

<p align="center">
  <img src="docs/architecture/agrisense_system_architecture.svg" alt="AgriSense AI system architecture" width="100%"/>
</p>

```
╔════════════════════════════════════════════════════════════════════════════════════════╗
║   AGRISENSE AI — 5-LAYER PRODUCTION SYSTEM                                             ║
╠════════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                        ║
║  ┌─────────────────────────────────── DATA LAYER ───────────────────────────────────┐  ║
║  │ New Plant Diseases Dataset (Augmented) → train/ + valid/ → 38 class folders      │  ║
║  │ 70,295 train · 17,572 valid images · valid split ~50/50 → validation + test      │  ║
║  │ Knowledge base: disease_info.json · pesticide_database.json · ICAR + FAQ PDFs    │  ║
║  └─────────────────────────────────────────┬────────────────────────────────────────┘  ║
║                                            ▼                                           ║
║  ┌─────────────────────────────── TRAINING PIPELINE ────────────────────────────────┐  ║
║  │                                                                                  │  ║
║  │ ┌────────────────────┐   ┌────────────────────────┐   ┌────────────────────────┐ │  ║
║  │ │ Augmentation       │   │ EfficientNetB3         │   │ Evaluation             │ │  ║
║  │ │ Flip · Rotate ±15° │   │ ImageNet pretrained    │   │ Accuracy · F1 · Top-5  │ │  ║
║  │ │ Zoom · Brightness  │ ─▶│ P1: head only (3 ep)   │ ─▶│ Confusion matrix      │ │  ║
║  │ │ Contrast · Crop    │   │ P2: top-30 tuned (6)   │   │ Grad-CAM · model card  │ │  ║
║  │ └────────────────────┘   └────────────────────────┘   └────────────────────────┘ │  ║
║  │                                                                                  │  ║
║  │ Categorical crossentropy · Adam 1e-3 → 1e-5 · EarlyStopping · ReduceLROnPlateau  │  ║
║  │ Trained on Kaggle T4 ×2 GPU · TensorFlow 2.16 · Keras 3                          │  ║
║  │                                                                                  │  ║
║  │ RESULT → EfficientNetB3  Test acc=98.44%  Top-5=100%  Macro-F1=0.9843            │  ║
║  └─────────────────────────────────────────┬────────────────────────────────────────┘  ║
║                                            ▼                                           ║
║  ┌───────────────────────── RAG TREATMENT ADVISORY ENGINE ──────────────────────────┐  ║
║  │ Knowledge Ingestor → ChromaDB (all-MiniLM-L6-v2 · 48 chunks) → RAG Engine        │  ║
║  │ Exact JSON lookup (no hallucination) + semantic context for follow-up questions  │  ║
║  │ Gemini LLM Advisor (gemini-3.8-flash) → Hindi / English / Hinglish explanation   │  ║
║  │ Plan = immediate action · chemical · organic · prevention · recovery time        │  ║
║  └─────────────────────────────────────────┬────────────────────────────────────────┘  ║
║                                            ▼                                           ║
║  ┌───────────────────────────────── SERVING LAYER ──────────────────────────────────┐  ║
║  │                                                                                  │  ║
║  │ DetectionService (model + Grad-CAM) · RAGEngine · KisanSaathiChatbot · Weather   │  ║
║  │                                                                                  │  ║
║  │ POST /detect   → leaf image → disease · top-3 · Grad-CAM · treatment plan        │  ║
║  │ POST /chat     → Kisan Saathi reply (5 tools · farming-only guardrail)           │  ║
║  │ GET  /disease/{class_name} · GET /diseases · GET /health                         │  ║
║  │                                                                                  │  ║
║  │ Weather risk: humidity>=80% & 15-25C → HIGH · rain & humidity>=65% → HIGH        │  ║
║  │ Spray recommended only when risk != HIGH and no rain is forecast                 │  ║
║  └─────────────────────────────────────────┬────────────────────────────────────────┘  ║
║                                            ▼                                           ║
║  ┌──────────────────── FRONTEND LAYER — STREAMLIT FARMER PORTAL ────────────────────┐  ║
║  │                                                                                  │  ║
║  │ Screen 1  Home         → language toggle (English / Hindi) · feature cards       │  ║
║  │ Screen 2  Detection    → upload leaf → top-3 · Grad-CAM · treatment card         │  ║
║  │ Screen 3  Chatbot      → Kisan Saathi · suggested chips · Hindi/English/Hinglish │  ║
║  │ Screen 4  Weather      → 5-day forecast · risk colours · best spray days         │  ║
║  │ Screen 5  Encyclopedia → 38 diseases · crop filter · symptom search · bilingual  │  ║
║  │                                                                                  │  ║
║  │ Streamlit calls the same service layer in-process; FastAPI exposes it over HTTP  │  ║
║  └──────────────────────────────────────────────────────────────────────────────────┘  ║
╚════════════════════════════════════════════════════════════════════════════════════════╝
```

> The Streamlit portal imports the same service layer (`DetectionService`, `RAGEngine`, `KisanSaathiChatbot`) **in-process**, so it runs without the API. The FastAPI app exposes the same capabilities over HTTP for other clients.

---

## 📸 Portal Screenshots

### 🖥️ Full Portal UI
![Full portal UI](docs/screenshots/dashboard_full_ui.png)

The Streamlit farmer portal: sidebar with the language toggle (English / हिंदी) and five navigation screens, green/brown/cream colour scheme, and the home screen's feature cards.

### 📸 Disease Detection
![Disease detection](docs/screenshots/disease_detection.png)

Upload a leaf photo → detected disease, confidence bar, **top-3 predictions**, **Grad-CAM overlay** (red = region that drove the prediction) and the colour-coded treatment cards: immediate action (red), chemical treatment with dose / frequency / safety (blue), organic alternative (green), prevention (yellow). A text report can be downloaded.

### 💬 Kisan Saathi Chatbot
![Kisan Saathi chatbot](docs/screenshots/kisan_saathi_chatbot.png)

Chat interface with suggested-question chips. Gemini decides when to call a tool (disease lookup, treatment retrieval, weather, mandi price, nearby stores) and replies in the farmer's own language style. Non-farming questions get a polite refusal.

### 🌤️ Weather Advisory
![Weather advisory](docs/screenshots/weather_advisory.png)

Enter a city → 5-day forecast strip with a **Low / Medium / High** fungal-disease risk per day, rain flags, and the recommended spray days.

### 📖 Disease Encyclopedia
![Disease encyclopedia](docs/screenshots/disease_encyclopedia.png) 

All 38 classes in expandable cards with pathogen and symptoms in English or Hindi; filter by crop and search by symptom keyword.

---

## 📊 Training Reports

| Training Curves | Confusion Matrix (38 × 38) |
|---|---|
| ![Training curves](docs/plots/training_curves.png) | ![Confusion matrix](docs/plots/confusion_matrix.png) |
| Phase 1 → Phase 2 accuracy and loss; the jump at the phase boundary is the fine-tuning of the top-30 base layers | Rows = true class, columns = predicted class; the diagonal dominates, residual confusion sits between visually similar diseases of the same crop |

| Grad-CAM Sample |
|---|
| ![Grad-CAM sample](docs/plots/sample_gradcam.png) |
| `top_conv` activations overlaid on the leaf — shows *where* the model looked, so a farmer or agronomist can sanity-check the diagnosis |

---

## 🎬 System Demo

![System demo](docs/gifs/system_demo.gif)

---

## 📁 Project Structure

```
agrisense-ai/
│
├── src/                              # Core library
│   ├── config.py                     # Paths, 38 class names, hyper-parameters, env keys, logging
│   ├── data_loader.py                # Dataset validation, flat OR pre-split train/valid loading
│   ├── preprocessing.py              # Augmentation pipeline (flip, rotate, zoom, brightness, contrast, crop)
│   ├── model_training.py             # EfficientNetB3 + two-phase fine-tuning + TFLite export
│   ├── model_evaluation.py           # Accuracy, top-5, per-class P/R/F1, confusion matrix, model card
│   ├── grad_cam.py                   # Grad-CAM heatmap + overlay
│   ├── knowledge_ingestor.py         # PDF + JSON → chunks → ChromaDB
│   ├── lite_retriever.py             # NumPy TF-IDF retriever used by the Lambda lite build (no ChromaDB)
│   ├── rag_engine.py                 # Treatment plan retrieval (exact JSON + semantic context)
│   ├── llm_client.py                 # Thin wrapper over the google-genai SDK
│   ├── llm_advisor.py                # Gemini explanation of a treatment plan (+ template fallback)
│   ├── chatbot.py                    # Kisan Saathi: Gemini function-calling, 5 tools, guardrail, memory
│   ├── translator.py                 # Hindi / Hinglish / English detection
│   └── weather_service.py            # OpenWeatherMap forecast → disease risk → spray days
│
├── serving/
│   └── api.py                        # FastAPI: /detect /chat /disease/{name} /diseases /health
│
├── services/
│   ├── detection_service.py          # Loads the model once; inference + Grad-CAM (class names from model card)
│   └── lite_detection_service.py     # TFLite inference via ai-edge-litert (AWS Lambda lite build, no Grad-CAM)
│
├── frontend/
│   └── app.py                        # Streamlit farmer portal (5 screens)
│
├── scripts/
│   ├── train_model.py                # End-to-end training CLI (--raw-data-dir, --phase1/2-epochs)
│   ├── ingest_knowledge_base.py      # Build the ChromaDB store
│   ├── run_api.py                    # Start FastAPI (port 8000)
│   ├── run_app.py                    # Start Streamlit (port 8501)
│   └── fix_model_compat.py           # One-off patch for .h5 files trained on a newer Keras (see Troubleshooting)
│
├── notebooks/
│   └── agrisense_ai_eda.ipynb         # Professional EDA — 26 steps
│
├── data/
│   ├── knowledge_base/               # disease_info.json · pesticide_database.json · 2 PDFs (+ markdown sources)
│   ├── sample_images                 # Representative sample for quick testing
│   └── processed/                    # (git-ignored) split manifests
│
├── models/                           # efficientnet_plantvillage.h5 · .tflite · model_card.json
├── chromadb_store/                   # (git-ignored) vector store, rebuilt by the ingest script
├── notebooks/
│   └── EDA_and_Training.ipynb        # 25-step EDA + training walkthrough
│
├── tests/                            # 85 pytest tests (12 files + conftest)
├── plots/                            # Training outputs written by train_model.py
├── logs/                             # Training / API / app logs
│
├── docs/
│   ├── architecture/                 # agrisense_system_architecture.svg
│   ├── gifs/                         # system_demo.gif
│   ├── plots/                        # confusion_matrix · training_curves · sample_gradcam
│   └── screenshots/                  # portal screens + test coverage
│
├── .github/workflows/ci.yml          # pytest → model-size check → Docker build
├── Dockerfile                        # FastAPI image (full build)
├── Dockerfile.lambda                 # Lite image for AWS Lambda (container image, handler serving.api.handler)
├── requirements-lambda.txt           # Lite dependencies (no TensorFlow / PyTorch / ChromaDB)
├── render.yaml                       # Render.com blueprint
├── requirements.txt
├── pytest.ini
├── .env.example                      # GEMINI_API_KEY · OPENWEATHERMAP_API_KEY
├── .gitignore                        # keeps logs/, plots/ and docs/ tracked
├── LICENSE
└── README.md
```

---

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/narendrakalam2001/agrisense-ai.git
cd agrisense-ai
conda create -n agrisense python=3.10 -y && conda activate agrisense   # optional but recommended
pip install -r requirements.txt
pip install "tf-keras==2.16.0" --no-deps    # compatibility shim needed by sentence-transformers (see Troubleshooting)
```

### 2. Configure API keys

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

```env
GEMINI_API_KEY=your_key_from_google_ai_studio        # chatbot + LLM explanations
OPENWEATHERMAP_API_KEY=your_openweathermap_key       # optional — only the Weather screen / weather tool
```

### 3. Download the dataset

```bash
kaggle datasets download -d vipoooool/new-plant-diseases-dataset
```

Unzip it and note the folder that **directly contains `train/` and `valid/`**:

```
New Plant Diseases Dataset(Augmented)/
├── train/    # 70,295 images · 38 class folders
└── valid/    # 17,572 images · 38 class folders
```

The loader detects this pre-split layout automatically (a flat folder of class sub-folders also works). Class names are discovered from the folder names on disk.

### 4. Train the model (GPU strongly recommended)

```bash
python scripts/train_model.py --raw-data-dir "D:\Data_Science_Capstone_Datasets\agrisense-ai\New Plant Diseases Dataset(Augmented)"
# quick pipeline smoke test:
python scripts/train_model.py --raw-data-dir "<path>" --phase1-epochs 1 --phase2-epochs 1
```

Expected log lines:

```
Validated raw dataset ... (pre-split train/valid layout): 38 class folders found.
Found 70295 files belonging to 38 classes.
Found 17572 files belonging to 38 classes.
Built datasets — train batches: 2197, val batches: 275, test batches: 275, classes: 38
Built model 'agrisense_efficientnetb3' — base_trainable=False, total_params=11596117
Unfroze top 30 layers of base model (23/385 layers now trainable).
Evaluation complete — accuracy=0.9844, top5=1.0000, macro_f1=0.9843, min_per_class_f1=0.8847
Exported TFLite model to '.../efficientnet_plantvillage.tflite' (12.01 MB).
```

> ⏱️ **Compute:** ≈ 2 h 39 min of training on a Kaggle T4 ×2. On a 4-core laptop CPU one epoch took ≈ 3.6 h (about 6 s/step), so CPU-only training is impractical. TensorFlow 2.16 has no native-Windows GPU support — use Kaggle / Colab / WSL2.

Outputs: `models/efficientnet_plantvillage.h5`, `models/efficientnet_plantvillage.tflite`, `models/model_card.json`, and the plots in `plots/`.

> If the `.h5` was trained elsewhere (e.g. Kaggle) and fails to load with `quantization_config`, run `python scripts/fix_model_compat.py` once — see [Troubleshooting](#-troubleshooting).

### 5. Build the knowledge base

```bash
python scripts/ingest_knowledge_base.py
# → "Stored 48 chunks in collection 'agrisense_knowledge_base'"   (10 PDF chunks + 38 disease chunks)
```

The first run downloads the `all-MiniLM-L6-v2` embedding model (~80 MB).

### 6. Start the API

```bash
python scripts/run_api.py
# http://localhost:8000/docs   ·   http://localhost:8000/health
```

### 7. Start the farmer portal

```bash
python scripts/run_app.py
# http://localhost:8501
```

### 8. Run the tests

```bash
pytest tests/ -v
# 85 passed
```

---

## 🐳 Docker

```bash
docker build -t agrisense-ai-api .

# the trained model is NOT baked into the image — mount it
docker run -p 8000:8000 --env-file .env -v "$(pwd)/models:/app/models" agrisense-ai-api
# PowerShell: -v "${PWD}/models:/app/models"
```

The image bundles the knowledge base and builds the ChromaDB store on first start (needs internet once, for the embedding model). A `HEALTHCHECK` polls `/health`. `render.yaml` is a Render.com blueprint for the same image.

---

## 🌐 API Reference

### GET /health

```bash
curl http://localhost:8000/health
```
```json
{"status": "ok", "model_loaded": true, "rag_loaded": true}
```
`status` is `"degraded"` (and dependent endpoints return `503`) if the model or the RAG engine failed to load.

### POST /detect — Disease detection + treatment plan

```bash
curl -X POST "http://localhost:8000/detect?language=hinglish" -F "file=@leaf.jpg"
```

`language` is a query parameter: `hindi` · `english` · `hinglish` (default) — it controls the Gemini explanation text.

Response shape (values illustrative):
```json
{
  "predicted_class": "Tomato___Late_blight",
  "confidence": 0.97,
  "top_3": [
    {"class_name": "Tomato___Late_blight",  "confidence": 0.97},
    {"class_name": "Tomato___Early_blight", "confidence": 0.02},
    {"class_name": "Potato___Late_blight",  "confidence": 0.01}
  ],
  "gradcam_image_base64": "<base64-encoded PNG>",
  "treatment_plan": { "immediate_action_en": "...", "chemical_treatment": { "pesticide_name": "...", "dosage": "...", "frequency": "...", "safety_en": "..." }, "organic_alternative_en": "...", "prevention_en": "...", "estimated_recovery": "..." },
  "explanation_text": "<Gemini explanation — or a template fallback if Gemini is unavailable>"
}
```
`400` for an unreadable image · `503` if the model is not loaded.

> On the AWS Lambda lite build `gradcam_image_base64` is `null` (no Grad-CAM). To try the live API, use the Swagger UI at the [Lambda URL](#-aws-lambda-deployment-live-api).

### POST /chat — Kisan Saathi

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"conversation_id": "farmer-001", "message": "Mere tomato ke patte pe kale daag hain"}'
```
```json
{"reply": "..."}
```
Each `conversation_id` gets its own in-memory session (last 10 messages). Sessions are not persisted across API restarts. On AWS Lambda the memory lives inside one execution environment, so a follow-up request may land on a fresh one and lose earlier turns.

### GET /disease/{class_name} · GET /diseases

```bash
curl http://localhost:8000/disease/Tomato___Late_blight   # merged disease info + treatment record (404 if unknown)
curl http://localhost:8000/diseases                       # sorted list of all 38 class names
```

---

## 🧰 Kisan Saathi — Chatbot Tools

| Tool | What it does | Data source |
|---|---|---|
| `disease_lookup` | Semantic search over the knowledge base from a symptom description | ChromaDB (live) |
| `treatment_retriever` | Structured treatment plan for a disease, or retrieval for a follow-up question | ChromaDB + JSON (live) |
| `weather_advisory` | 5-day forecast, risk level per day, recommended spray days | OpenWeatherMap (live) |
| `market_price` | Mandi price per quintal | **Mock data** |
| `nearby_store_finder` | Nearby agri-input stores | **Mock data** |

**Guardrail:** a keyword-based domain filter refuses non-agriculture questions *before* the LLM is called. **Memory:** the last 10 messages. **Model:** `gemini-3.5-flash` (with `gemini-3.1-flash-lite` and `gemini-flash-latest` as fallbacks when it is overloaded) through the `google-genai` SDK (native function calling; Gemini can chain several tool calls, so the loop runs up to `MAX_TOOL_ROUNDS` = 4 rounds). The keyword guardrail only knows English and some Hinglish words, so Hindi spellings such as `tamatar` or `patton` may be refused as off-topic.

---

## 🌦️ Weather → Disease-Risk Rules

| Condition (daily average) | Risk |
|---|---|
| Humidity ≥ 80 % **and** 15 °C ≤ temperature ≤ 25 °C | 🔴 High |
| Rain expected **and** humidity ≥ 65 % | 🔴 High |
| Humidity ≥ 65 % (otherwise) | 🟡 Medium |
| Everything else | 🟢 Low |

A day is a **recommended spray day** when the risk is not High *and* no rain is forecast. These thresholds are a simple rule of thumb for fungal disease, not a calibrated epidemiological model.

---

## 🧪 Test Coverage

![Test coverage](docs/screenshots/test_coverage.png)

**85 tests passing.**

| File | Tests | Covers |
|---|---|---|
| `test_api.py` | 8 | health (ok/degraded), /detect, 503 paths, /chat session reuse, /disease 404, /diseases |
| `test_chatbot.py` | 10 | domain guardrail, memory window, mock tools, off-topic refusal, Gemini call path |
| `test_config.py` | 7 | class list integrity, API-key helpers |
| `test_data_loader.py` | 11 | dataset validation, pre-split detection, class distribution, manifest |
| `test_detection_service.py` | 6 | top-3 output, bad-image handling, class names from the model card |
| `test_grad_cam.py` | 3 | conv-layer discovery, missing base model, overlay shape |
| `test_knowledge_ingestor.py` | 8 | chunking + overlap, JSON flattening, missing-file errors |
| `test_llm_advisor.py` | 7 | prompt building, empty / failing LLM, deterministic fallback |
| `test_model_training.py` | 6 | model build, freezing / unfreezing, compile settings |
| `test_rag_engine.py` | 4 | exact JSON match, unknown disease, empty store, free-text retrieval |
| `test_translator.py` | 7 | Devanagari / Hinglish / English detection |
| `test_weather_service.py` | 8 | risk rules, spray-day logic, mocked API parsing, missing key |

External services (Gemini, OpenWeatherMap, the embedding model download) are mocked, so the suite runs offline.

---

## 🧠 Technical Standards

| Area | Implementation |
|---|---|
| Backbone | EfficientNetB3, ImageNet weights, 300×300 RGB |
| Fine-tuning | 2 phases: frozen head (lr 1e-3) → top-30 layers (lr 1e-5), BatchNorm kept frozen |
| Loss / optimiser | Categorical cross-entropy · Adam |
| Callbacks | EarlyStopping (patience 5, restore best) · ModelCheckpoint · ReduceLROnPlateau · TensorBoard |
| Augmentation | Flip (H+V) · rotation ±15° · zoom ±10 % · brightness ±0.15 · contrast ±0.15 · 90 % random crop |
| Data split | Dataset's own train / valid; valid split ~50/50 into validation and test |
| Explainability | Grad-CAM on `top_conv` |
| Export | Keras `.h5` + TFLite (12 MB) + `model_card.json` |
| Retrieval | ChromaDB · `all-MiniLM-L6-v2` · 48 chunks (10 PDF + 38 disease records) |
| Treatment plans | Exact JSON lookup keyed by class name (no generative step), optional Gemini explanation |
| LLM | Gemini via `google-genai` · deterministic fallback when the API fails |
| Serving | FastAPI + Streamlit · model loaded once at start-up · graceful `503` degradation |
| Quality | Type hints + Google-style docstrings · `logging` module · env-based secrets · custom exceptions |
| Testing | 85 pytest tests, external services mocked |
| CI | GitHub Actions: pytest → model-size check → Docker build |
| Deployment | Dockerfile · **AWS Lambda (container image + Function URL)** · Render blueprint · Streamlit Cloud |

---

## 📊 Business Context

> The figures below are **estimates stated in the project brief**. They give context for why the problem matters; they are **not measured by this project**.

| Item | Brief estimate |
|---|---|
| Yield lost to crop disease in India | ~30 % per year |
| Annual economic loss | ~₹90,000 crore |
| Extension-officer coverage | ~1 officer per 1,000 farmers |
| People dependent on agriculture | ~600 million |
| Potential saving from early detection | ₹15,000 – 50,000 per acre |
| Potential reach | up to 120 million farmers |

---

## 🛡️ Ethical Considerations & Limitations

- **Advisory only.** Output is decision support, not a prescription. Pesticide doses, frequencies and brand examples in `pesticide_database.json` are **starter content compiled for this project**, not copied from ICAR or any regulator. Validate with an agronomist / Krishi Vigyan Kendra and check local pesticide registration before use.
- **Placeholder documents.** `icar_guidelines.pdf` and `farmer_faq.pdf` are original starter documents written for the RAG pipeline — replace them with real ICAR / State Agriculture Department PDFs and re-run `scripts/ingest_knowledge_base.py`.
- **Crop coverage.** PlantVillage covers 14 crops (apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato, raspberry, soybean, squash, strawberry, tomato). Major Indian staples such as **rice, wheat and cotton are not covered**.
- **Domain gap.** PlantVillage images are single leaves photographed on controlled backgrounds. Accuracy on in-field photos (clutter, lighting, partial leaves, multiple diseases) has **not been measured**.
- **Optimistic metrics.** The Kaggle "Augmented" set is produced by offline augmentation, so near-duplicate leaves across its train/valid splits cannot be ruled out; in addition, validation and test halves are carved from `valid/` with `take`/`skip` on a locally-shuffled pipeline, so a small boundary overlap between them is possible. Treat **98.44 %** as an upper bound, not a field-accuracy claim. A strict file-level split is on the roadmap.
- **Weakest class.** The lowest per-class F1 is 0.8847 — see `models/model_card.json` for which class. Low-confidence results should be re-photographed or referred to an extension officer.
- **Mock tools.** `market_price` and `nearby_store_finder` return mock data.
- **Lite build on AWS.** The Lambda deployment has no Grad-CAM, and retrieval uses TF-IDF instead of embeddings, so wording-heavy follow-up questions may retrieve less precisely than the full build. The endpoint is public (auth `NONE`) and protected only by reserved concurrency and a spend limit.
- **Chat latency.** `/chat` took about 13 s in a warm Lambda test because Gemini makes several calls per answer; the chat turn has a 45 s time budget and the Lambda timeout is 90 s.
- **Connectivity.** Detection runs locally, but the chatbot (Gemini) and weather module need internet. A fully offline mode (TFLite on-device) is a roadmap item.
- **Not a replacement** for agricultural extension officers.

---

## 🩺 Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Unrecognized keyword arguments passed to Dense: {'quantization_config': None}` when loading the `.h5` | Model saved by a newer Keras build (e.g. on Kaggle); the legacy H5 loader is strict | `python scripts/fix_model_compat.py` — once per downloaded `.h5` |
| `Your currently installed version of Keras is Keras 3, but this is not yet supported in Transformers` during ingestion | `sentence-transformers` needs the `tf-keras` shim | `pip install "tf-keras==2.16.0" --no-deps` — **not** a bare `pip install tf-keras` (the latest release drags in TensorFlow 2.21 + NumPy 2 and breaks ChromaDB / Streamlit) |
| `404 NOT_FOUND ... model ... is no longer available` | Google retired the Gemini model | Update `DEFAULT_GEMINI_MODEL` in `src/llm_client.py` and `GEMINI_MODEL_NAME` in `src/chatbot.py` |
| `503 UNAVAILABLE ... high demand` | Temporary Gemini overload (Google side) | The chat client retries once after 2 s, then falls back to other Gemini models within a 45 s budget; if it still fails, try again in a minute |
| `400 INVALID_ARGUMENT ... missing a thought_signature in functionCall parts` on `/chat` | Old `google-genai==0.3.0` drops Gemini 3 thought signatures during tool calling | Use `google-genai>=1.x` (the Lambda image pins `1.75.0`); tool results are sent with `types.Part.from_function_response` |
| `/chat` answers "Maaf kijiye, main abhi jawab nahi de saka" | The model asked for another tool call and the loop stopped | Fixed by the multi-round tool loop in `src/chatbot.py` |
| Lambda still runs the old code after `docker push` | Lambda pins the image by digest | Console → Code → **Deploy new image** and select the new `:latest` |
| `explicit deny in a service control policy` on ECR / Lambda | The AWS project is restricted to one region (here Sydney `ap-southeast-2`) | Create the ECR repo and Lambda in the allowed region |
| `Failed to send telemetry event ... capture()` | ChromaDB telemetry client mismatch | Harmless — ignore |
| `/health` returns `"status": "degraded"` | Model or RAG failed to load | Check `logs/api.log`; confirm the three files in `models/` and that ingestion has run |

---

## 🗺️ Roadmap

- [ ] **Challenger model** (MobileNetV2 / EfficientNetB0) with a documented selection rationale
- [ ] **Strict file-level val/test split** and re-evaluation without retraining
- [ ] **Indian-crop coverage** (rice, wheat, cotton, …) and **in-field photo** validation
- [ ] **Real knowledge base** — ICAR / State Agriculture Department PDFs; live mandi prices (Agmarknet); real store directory
- [ ] **Camera capture, voice input, PDF report, WhatsApp share, photo examples** in the portal
- [x] Retry, model fallback and a time budget for transient Gemini errors (429 / 5xx)
- [ ] FastAPI lifespan handlers
- [ ] **MLflow experiment tracking** and **PSI drift monitoring** on prediction distributions
- [ ] **Offline mode** — TFLite on device · React Native app
- [ ] Drone field scanning · IoT soil-sensor integration
- [x] Deploy API on AWS Lambda (container image + Function URL)
- [x] Deploy portal (Streamlit Cloud)
- [ ] Lambda hardening: least-privilege execution role, API Gateway / throttling, CI/CD push to ECR
- [ ] Add Hindi (Devanagari and common Hinglish) terms to the chatbot keyword guardrail; reduce `/chat` latency

---

## 👨‍💻 About

**Narendra Kalam** — MSc Computer Science (Gold Medalist — NASSCOM, Full Stack Data Science + AI)

> Building 30+ industry-level, end-to-end ML systems across all domains.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/narendra-kalam)
[![Kaggle](https://img.shields.io/badge/Kaggle-Profile-20BEFF?logo=kaggle)](https://www.kaggle.com/narendrakalam)
[![Portfolio](https://img.shields.io/badge/Portfolio-Visit-green?logo=github)](https://narendrakalam2001.github.io)
[![Email](https://img.shields.io/badge/Email-Contact-red?logo=gmail)](mailto:kalamnarendra2001@gmail.com)

### Portfolio Projects

| # | Project | Domain | Champion Model | Key Metric |
|---|---|---|---|---|
| 1 | Credit Card Fraud Detection | BFSI / Fintech | ExtraTrees | F1 = 0.8962 · 284K transactions |
| 2 | Credit Risk Prediction | BFSI / Lending | LightGBM | F1 = 0.9741 · ROC-AUC = 0.9991 |
| 3 | Customer Churn Prediction | Telecom / BFSI | CatBoost | F1 = 0.634 · Recall = 0.7312 |
| 4 | House Price Prediction | Real Estate | CatBoost | RMSE = $20,128 · R² = 0.9053 |
| 5 | Store Sales Forecasting | Retail / Supply Chain | LightGBM (Ensemble) | RMSLE = 0.3739 · R² = 0.9761 |
| 6 | Energy Demand Forecasting | Energy / Utilities | ElasticNet | RMSE = 712.04 MW · R² = 0.9759 |
| 7 | Stock Price & Risk Forecasting | Fintech / Capital Markets | Ridge | DirAcc = 53.44% · Sharpe = 0.80 |
| 8 | Resume Screener AI | HR Tech | LightGBM | F1 = 0.7608 · Top-3 = 0.9416 |
| 9 | ABSA Sentiment Analysis | E-Commerce / Banking | RidgeClassifier | Macro-F1 = 0.6212 · ROC-AUC = 0.823 |
| 10 | Fake News Detector | Media Tech / Gov Tech | XGBoost | F1 = 0.9993 · ROC = 1.0000 |
| 11 | BC5CDR Clinical NER | Biomedical NLP | BioBERT | F1 = 0.8847 · Chemical F1 = 0.9239 |
| 12 | News Topic Modeling | Media Analytics | LDA (Gensim) | Cv = 0.6225 · Diversity = 0.92 |
| 13 | Chest X-Ray Diagnosis | Healthcare AI | DenseNet121 | Mean AUC = 0.7864 · 14 classes |
| 14 | Real-Time Object Detection | Computer Vision / Retail-Security | YOLOv8s | mAP50-95 = 0.5341 · 32 FPS |
| 15 | Face Emotion Recognition | EdTech / Retail CX | CNN-from-scratch | Macro-F1 = 0.5950 · 7 classes |
| 16 | Customer Segmentation Engine | E-Commerce / BFSI | DBSCAN (Unsupervised) | Silhouette = 0.4056 |
| 17 | Market Basket Analysis (Instacart) | Retail / Quick-Commerce | Apriori | 68,820 rules · mean lift = 15.66 |
| 18 | E-Commerce / OTT Recommender | E-Commerce / Streaming | Hybrid (SVD + Content) | NDCG@10 = 0.0407 · 4 candidates |
| 19 | Hospital Readmission Prediction | Healthcare / Hospital Ops | ExtraTrees | F1 = 0.2702 · ROC-AUC = 0.6513 |
| 20 | HR Policy Intelligence Chatbot | HR Tech / Enterprise GenAI | Gemini 3.6 Flash + RAG | 30/30 tests · guardrail threshold=0.35 |
| 21 | Employee Attrition Prediction | HR Tech / People Analytics | NeuralNet (MLP) | F1 = 0.3902 · ROC-AUC = 0.6698 |
| 22 | ANN From Scratch — MNIST Digit Recognizer | Deep Learning Fundamentals | From-scratch ANN | Test Acc = 0.9740 · Macro F1 = 0.9739 |
| 23 | Insurance Premium Prediction | Insurance / Actuarial ML | RandomForest | RMSLE = 1.1586 · 1.2M real policies |
| 24 | Health Insurance Cross-Sell | Insurance / BFSI | ExtraTrees | ROC-AUC = 0.8404 · 67.8% calls saved |
| 25 | Ride Fare Price Prediction | Mobility / Ride-Hailing | LightGBM | RMSE = $3.81 · R² = 0.8419 · 55M rows |
| 26 | E-Commerce BI & SQL Analytics | Retail Analytics / BI | SQL + FastAPI + Streamlit | 40 tests passing · 100K orders |
| 27 | **AgriSense AI** | **AgriTech** | **EfficientNetB3** | **Accuracy = 98.44% · Macro-F1 = 0.9843 · 38 classes** |
| 28 | AI Loan Underwriting Platform | BFSI / Fintech | XGBoost (credit + fraud) | Credit ROC-AUC = 0.858 · Fraud ROC-AUC = 0.955 · 242 tests |
| 29 | CineMatch Pro | Entertainment / Media Tech | Hybrid SVD + TF-IDF + SBERT · CLIP · RoBERTa | RMSE = 0.8005 · Sentiment Acc = 94.26% · 56K posters |
| 30 | DriveGuard AI | Computer Vision / Smart Cities | YOLOv8m + DeepSORT + Gemini RAG | mAP@0.5 = 0.680 · 31 API routes · 364 tests |
| 31 | MathVision AI | EdTech / Computer Vision | TrOCR-large + SymPy | CER = 0.138 · 350/350 symbolic solved |

---

## 📚 References

- Tan & Le (2019) — [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946)
- Selvaraju et al. (2017) — [Grad-CAM: Visual Explanations from Deep Networks](https://arxiv.org/abs/1610.02391)
- Hughes & Salathé (2015) — [An open access repository of images on plant health (PlantVillage)](https://arxiv.org/abs/1511.08060)
- Mohanty, Hughes & Salathé (2016) — [Using Deep Learning for Image-Based Plant Disease Detection](https://arxiv.org/abs/1604.03169)
- Lewis et al. (2020) — [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- Datasets — [New Plant Diseases Dataset (Augmented)](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) · [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease)

---

## 📄 License

MIT License — see [LICENSE](LICENSE)