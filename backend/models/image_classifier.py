"""
Image safety classification using a pre-trained NSFW image model.

The model is intentionally wrapped behind a small class so the rest of the
backend only needs a stable `classify_url()` API.
"""

import logging
from io import BytesIO

import requests
from PIL import Image
from transformers import pipeline

from config import IMAGE_NSFW_BLOCK_THRESHOLD, IMAGE_NSFW_BLUR_THRESHOLD

logger = logging.getLogger(__name__)

MODEL_NAME = "Falconsai/nsfw_image_detection"
REQUEST_TIMEOUT_SECONDS = 8


class ImageClassifier:
    def __init__(self):
        self.model = None

    def initialize(self):
        """Load the NSFW image classifier."""
        logger.info("Loading image classification model: %s ...", MODEL_NAME)
        self.model = pipeline(
            "image-classification",
            model=MODEL_NAME,
            device=-1,  # CPU
        )
        logger.info("Image classification model loaded successfully.")

    def _download_image(self, image_url: str) -> Image.Image | None:
        """Fetch an image URL and return a PIL image."""
        try:
            response = requests.get(
                image_url,
                timeout=REQUEST_TIMEOUT_SECONDS,
                headers={"User-Agent": "ChildSafeBrowsing/0.1"},
            )
            response.raise_for_status()
            return Image.open(BytesIO(response.content)).convert("RGB")
        except Exception as exc:
            logger.warning("Could not download image %s: %s", image_url, exc)
            return None

    def classify_url(self, image_url: str) -> dict:
        """
        Classify an image URL and return a safety decision.
        """
        if self.model is None:
            logger.error("Image classifier not initialized.")
            return {
                "nsfw_score": 0.0,
                "is_safe": True,
                "action": "allow",
                "message": "Image classifier not loaded.",
            }

        image = self._download_image(image_url)
        if image is None:
            return {
                "nsfw_score": 0.0,
                "is_safe": True,
                "action": "allow",
                "message": "Could not read image. Defaulting to safe.",
            }

        try:
            predictions = self.model(image)
        except Exception as exc:
            logger.warning("Image classification failed for %s: %s", image_url, exc)
            return {
                "nsfw_score": 0.0,
                "is_safe": True,
                "action": "allow",
                "message": "Image classification failed. Defaulting to safe.",
            }

        nsfw_score = 0.0
        top_label = "unknown"
        top_score = 0.0

        for item in predictions:
            label = item.get("label", "").lower()
            score = float(item.get("score", 0.0))
            if score > top_score:
                top_label = label
                top_score = score
            if any(token in label for token in ("nsfw", "porn", "sexy", "hentai")):
                nsfw_score = max(nsfw_score, score)

        if nsfw_score >= IMAGE_NSFW_BLOCK_THRESHOLD:
            action = "block"
        elif nsfw_score >= IMAGE_NSFW_BLUR_THRESHOLD:
            action = "blur"
        else:
            action = "allow"

        return {
            "nsfw_score": round(nsfw_score, 4),
            "is_safe": action == "allow",
            "action": action,
            "message": (
                f"Image flagged as {top_label} (NSFW score: {nsfw_score:.1%})"
                if action != "allow"
                else f"Image appears safe (top label: {top_label}, confidence: {top_score:.1%})"
            ),
        }


image_classifier = ImageClassifier()
