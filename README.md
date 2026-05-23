# 🧠 TeachableMachine — Production Clone

A fully decoupled, production-grade clone of [Google Teachable Machine](https://teachablemachine.withgoogle.com/) built with FastAPI, Streamlit, PyTorch, and Docker.

---

## Architecture

```
Streamlit Frontend  ──HTTP──►  FastAPI Backend  ──►  MobileNetV3 + LogisticRegression
    :8501                          :8000
```

| Layer     | Technology                       |
|-----------|----------------------------------|
| Frontend  | Streamlit                        |
| Backend   | FastAPI + Uvicorn                |
| ML        | PyTorch MobileNetV3 + Sklearn LR |
| Deploy    | Docker + Docker Compose          |

---

## Quick Start

### Prerequisites
- Docker + Docker Compose installed
- Internet access (first run downloads MobileNetV3 weights ~10 MB)

### One-command startup

```bash
docker-compose up --build
```

| Service  | URL                         |
|----------|-----------------------------|
| Frontend | http://localhost:8501       |
| Backend  | http://localhost:8000       |
| API Docs | http://localhost:8000/docs  |

---

## Workflow

### 1. COLLECT
- Enter a class name (e.g. `cat`)
- Upload images or capture from webcam
- Repeat for at least 2 classes

### 2. TRAIN
- Click **Train Model**
- MobileNetV3 extracts embeddings from all images
- LogisticRegression classifier trains on the embeddings
- Typical training time: 5–30 seconds depending on dataset size

### 3. PREDICT
- Upload or capture a test image
- View predicted class, confidence score, and full probability distribution

---

## API Reference

| Method | Endpoint                        | Description                     |
|--------|---------------------------------|---------------------------------|
| POST   | `/upload-sample`                | Upload training images          |
| GET    | `/dataset/status`               | Dataset statistics              |
| DELETE | `/dataset/class/{name}`         | Remove a class                  |
| POST   | `/train`                        | Train the classifier            |
| GET    | `/model/status`                 | Check model availability        |
| POST   | `/predict`                      | Classify an image               |
| GET    | `/health`                       | Liveness probe                  |

Full interactive docs at `http://localhost:8000/docs`

---

## Local Development (without Docker)

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
BACKEND_URL=http://localhost:8000 streamlit run app.py
```

---

## Project Structure

```
teachable-machine/
├── backend/
│   ├── app/
│   │   ├── api/routes/          # dataset.py, training.py, prediction.py
│   │   ├── core/config.py       # All settings (BaseSettings)
│   │   ├── ml/
│   │   │   ├── feature_extractor.py   # MobileNetV3 backbone
│   │   │   └── classifier.py          # LogisticRegression wrapper
│   │   ├── schemas/__init__.py  # All Pydantic v2 schemas
│   │   ├── services/            # Business logic (dataset, training, prediction)
│   │   ├── utils/
│   │   │   ├── preprocessing.py # SINGLE source of image transforms
│   │   │   └── file_utils.py    # All filesystem operations
│   │   └── main.py              # FastAPI app factory
│   ├── datasets/                # Training images (volume-mounted)
│   ├── trained_models/          # Saved artifacts (volume-mounted)
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app.py                   # Streamlit UI (3 phases)
│   ├── services/api_client.py   # Typed HTTP client
│   ├── utils/ui_helpers.py      # Reusable UI components
│   ├── requirements.txt
│   └── Dockerfile
└── docker-compose.yml
```

---

## Design Decisions

### Why MobileNetV3 + LogisticRegression?
Mirrors Google Teachable Machine's architecture:
- **MobileNetV3**: lightweight backbone, sub-100ms CPU inference, ships with TorchVision
- **LogisticRegression**: trains in seconds on small datasets, probabilistic outputs

### Single preprocessing source
`backend/app/utils/preprocessing.py` defines `INFERENCE_TRANSFORM` **once**.
Both training and prediction import from here — eliminates the most common
silent accuracy bug in transfer-learning pipelines.

### Prediction cache invalidation
`PredictionService` caches the loaded classifier in memory.
`POST /train` calls `prediction_service.invalidate_cache()` so the next
prediction loads the fresh model without a server restart.

---

## License
MIT
