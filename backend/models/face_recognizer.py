"""
Face Recognition Module using InsightFace (ArcFace).

Handles:
- Loading the face analysis model
- Parent face enrollment (extract + store embeddings)
- Identity verification (compare live capture against stored embeddings)
"""

import os
import logging
from pathlib import Path

import numpy as np
import insightface
from insightface.app import FaceAnalysis
from numpy.linalg import norm

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class FaceRecognizer:
    def __init__(self, embeddings_path: str = "data/parent_embeddings.npy",
                 similarity_threshold: float = 0.6):
        self.embeddings_path = Path(__file__).resolve().parent.parent / embeddings_path
        self.similarity_threshold = similarity_threshold
        self.parent_embeddings: list[np.ndarray] = []
        self.model: FaceAnalysis | None = None
        self._last_result = {"user": "unknown", "confidence": 0.0}

    def initialize(self):
        """Load the InsightFace model and any saved parent embeddings."""
        logger.info("Loading InsightFace model (this may take a moment on first run)...")
        self.model = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
        )
        self.model.prepare(ctx_id=-1, det_size=(640, 640))
        logger.info("InsightFace model loaded successfully.")

        self._load_embeddings()

    def _load_embeddings(self):
        """Load saved parent embeddings from disk."""
        if self.embeddings_path.exists():
            data = np.load(str(self.embeddings_path), allow_pickle=True)
            self.parent_embeddings = list(data)
            logger.info("Loaded %d parent embedding(s) from disk.", len(self.parent_embeddings))
        else:
            self.parent_embeddings = []
            logger.info("No saved parent embeddings found. Enrollment required.")

    def _save_embeddings(self):
        """Persist parent embeddings to disk."""
        self.embeddings_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(self.embeddings_path), np.array(self.parent_embeddings, dtype=object), allow_pickle=True)
        logger.info("Saved %d parent embedding(s) to disk.", len(self.parent_embeddings))

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two embedding vectors."""
        return float(np.dot(a, b) / (norm(a) * norm(b)))

    def extract_embedding(self, image: np.ndarray) -> np.ndarray | None:
        """
        Detect a face in the image and return its 512-dim embedding.
        Returns None if no face is detected.
        """
        if self.model is None:
            logger.error("Model not initialized. Call initialize() first.")
            return None

        faces = self.model.get(image)
        if not faces:
            return None

        # Use the largest face (closest to camera)
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return largest.embedding

    def enroll(self, image: np.ndarray) -> dict:
        """
        Enroll a parent face: extract embedding and add to stored set.
        Returns enrollment status dict.
        """
        embedding = self.extract_embedding(image)
        if embedding is None:
            return {
                "success": False,
                "message": "No face detected in the image. Please ensure your face is clearly visible.",
                "embeddings_count": len(self.parent_embeddings),
            }

        self.parent_embeddings.append(embedding)
        self._save_embeddings()

        return {
            "success": True,
            "message": f"Face enrolled successfully. Total samples: {len(self.parent_embeddings)}",
            "embeddings_count": len(self.parent_embeddings),
        }

    def identify(self, image: np.ndarray) -> dict:
        """
        Identify whether the person in the image is the enrolled parent.
        Returns identification result dict.
        """
        if not self.parent_embeddings:
            result = {
                "user": "unknown",
                "confidence": 0.0,
                "message": "No parent enrolled. Please complete enrollment first.",
            }
            self._last_result = result
            return result

        embedding = self.extract_embedding(image)
        if embedding is None:
            result = {
                "user": "unknown",
                "confidence": 0.0,
                "message": "No face detected. Defaulting to child mode.",
            }
            self._last_result = result
            return result

        # Compare against all stored parent embeddings, take the best match
        similarities = [self._cosine_similarity(embedding, pe) for pe in self.parent_embeddings]
        max_similarity = max(similarities)

        if max_similarity >= self.similarity_threshold:
            result = {
                "user": "parent",
                "confidence": round(max_similarity, 4),
                "message": f"Parent identified (confidence: {max_similarity:.2%})",
            }
        else:
            result = {
                "user": "child",
                "confidence": round(max_similarity, 4),
                "message": f"Not recognized as parent (best match: {max_similarity:.2%}). Filtering active.",
            }

        self._last_result = result
        return result

    def get_last_result(self) -> dict:
        """Return the most recent identification result."""
        return self._last_result

    def clear_enrollments(self):
        """Delete all stored parent embeddings."""
        self.parent_embeddings = []
        if self.embeddings_path.exists():
            os.remove(str(self.embeddings_path))
        self._last_result = {"user": "unknown", "confidence": 0.0}
        logger.info("All parent enrollments cleared.")

    @property
    def is_enrolled(self) -> bool:
        return len(self.parent_embeddings) > 0


# Singleton instance used across the app
face_recognizer = FaceRecognizer()
