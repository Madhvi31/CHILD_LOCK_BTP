"""
Child Safe Browsing — FastAPI Backend
Main application entry point.

Run with: uvicorn main:app --reload --host 127.0.0.1 --port 8000
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers import identity, classify, url_check
from models.face_recognizer import face_recognizer
from models.image_classifier import image_classifier
from models.text_classifier import text_classifier
from models.url_classifier import url_classifier
from config import API_HOST, API_PORT

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize ML models on startup, clean up on shutdown."""
    logger.info("Initializing face recognition model...")
    face_recognizer.initialize()
    logger.info("Initializing text classification model...")
    text_classifier.initialize()
    logger.info("Initializing image classification model...")
    image_classifier.initialize()
    logger.info("Initializing URL detector...")
    url_classifier.initialize()
    logger.info("All models loaded. Backend ready.")
    yield
    logger.info("Shutting down backend.")

app = FastAPI(
    title="Child Safe Browsing API",
    description="Backend for biometric-driven child-safe browser extension",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(identity.router)
app.include_router(classify.router)
app.include_router(url_check.router)


@app.get("/api/health")
async def health_check():
    """Health check endpoint — the extension pings this to verify the backend is running."""
    return {
        "status": "ok",
        "version": "0.1.0",
        "modules": {
            "face_recognition": "active" if face_recognizer.model is not None else "error",
            "text_classification": "active" if text_classifier.model is not None else "error",
            "image_classification": "active" if image_classifier.model is not None else "error",
            "url_detection": "active",
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=True)
