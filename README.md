# Child Safe Browsing Extension

An intelligent biometric-driven browser extension for adaptive child-safe web browsing.
Uses face recognition to detect child vs parent and dynamically switches content filtering policies.

## Project Structure

```
Child_lock_btp/
├── backend/                  # Python FastAPI Backend
│   ├── main.py               # App entry point
│   ├── config.py             # Configuration & thresholds
│   ├── routers/
│   │   ├── identity.py       # /api/identify — face recognition
│   │   ├── classify.py       # /api/classify — text & image classification
│   │   └── url_check.py      # /api/url-check — phishing detection
│   ├── models/               # ML model wrappers (added in later steps)
│   ├── data/                 # Stored embeddings & model data
│   ├── venv/                 # Python virtual environment
│   └── requirements.txt
│
├── extension/                # Chrome Extension (Manifest V3)
│   ├── manifest.json         # Extension config
│   ├── background.js         # Service worker (orchestrator)
│   ├── content.js            # Content script (blur/block pages)
│   ├── content-styles.css    # Styles for blur effect
│   ├── popup.html            # Extension popup
│   ├── popup.js              # Popup logic
│   ├── styles.css            # Popup styling
│   └── icons/
│
└── training/                 # Model training notebooks (added later)
```

## Quick Start

### 1. Start the Backend

```bash
cd backend
source venv/bin/activate
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Verify it's running: open http://127.0.0.1:8000/api/health

### 2. Load the Extension in Chrome

1. Open Chrome and go to `chrome://extensions/`
2. Enable **Developer mode** (toggle in the top-right)
3. Click **Load unpacked**
4. Select the `extension/` folder
5. Click the extension icon in the toolbar — it should show "Connected" if the backend is running

### 3. API Docs

With the backend running, open http://127.0.0.1:8000/docs for interactive API documentation.

### 4. Run Evaluation (metrics vs base paper)

From `backend/` with venv activated:

```bash
python -m evaluation.run_evaluation
```

This loads both models, runs text classification on 31 test sentences and face self-consistency on enrolled embeddings, then prints **Accuracy**, **Precision**, **Recall**, **F1**, and a **comparison table** with the base paper. See `backend/evaluation/README.md` for details and optional face test images.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Browser Extension | Chrome Manifest V3 (JavaScript) |
| Backend API | FastAPI (Python) |
| Face Recognition | InsightFace / ArcFace (Step 2) |
| Text Classification | RoBERTa toxicity classifier (Step 3) |
| Image Classification | Hugging Face NSFW image detector (Step 4) |
| URL Detection | Lightweight phishing-feature risk scorer (Step 5) |

## Implemented Modules

- **Face Recognition:** Parent enrollment and parent/child-or-unknown policy switching using InsightFace/ArcFace.
- **Text Classification:** RoBERTa toxicity classifier for harmful text detection.
- **Image Classification:** NSFW image model that scores image URLs and returns `allow`, `blur`, or `block`.
- **URL Detection:** Feature-based phishing risk scoring using URL length, HTTPS, suspicious keywords, IP-address URLs, shorteners, entropy, and encoded characters.

## Manual Backend Tests

```bash
# Health check
curl -s http://127.0.0.1:8000/api/health | python3 -m json.tool

# Toxic text should be blocked at page level
curl -s -X POST http://127.0.0.1:8000/api/classify/page \
  -H "Content-Type: application/json" \
  -d '{"text": "I will kill you, you stupid worthless idiot", "image_urls": []}' | python3 -m json.tool

# Suspicious URL should be blocked
curl -s -X POST http://127.0.0.1:8000/api/url-check \
  -H "Content-Type: application/json" \
  -d '{"url": "http://192.168.1.10/login/verify-account?password=reset&otp=123"}' | python3 -m json.tool

# Safe image should be allowed
curl -s -X POST http://127.0.0.1:8000/api/classify/image \
  -H "Content-Type: application/json" \
  -d '{"image_url": "https://picsum.photos/200"}' | python3 -m json.tool
```

## Base Paper

Suneetha et al., "Safe Browsing for Kids Under Parental Supervision Using Machine Learning,"
ICRDICCT'25, 2025. DOI: 10.5220/0013924300004919
