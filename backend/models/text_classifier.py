"""
Text Classification Module using RoBERTa toxicity classifier.

Uses a pre-trained model (s-nlp/roberta_toxicity_classifier) that was
trained on the Jigsaw Toxic Comment dataset to detect harmful text.
Returns toxicity scores and labels for webpage content.
"""

import logging
from transformers import pipeline

logger = logging.getLogger(__name__)

MODEL_NAME = "s-nlp/roberta_toxicity_classifier"
MAX_INPUT_LENGTH = 512  # RoBERTa's max token limit


class TextClassifier:
    def __init__(self, toxicity_threshold: float = 0.5):
        self.toxicity_threshold = toxicity_threshold
        self.model = None

    def initialize(self):
        """Load the pre-trained toxicity classification model."""
        logger.info("Loading text classification model: %s ...", MODEL_NAME)
        self.model = pipeline(
            "text-classification",
            model=MODEL_NAME,
            device=-1,  # CPU
            truncation=True,
            max_length=MAX_INPUT_LENGTH,
        )
        logger.info("Text classification model loaded successfully.")

    def classify(self, text: str) -> dict:
        """
        Classify text as toxic or neutral.

        Args:
            text: The webpage text to analyze (up to 5000 chars from content script).

        Returns:
            dict with toxicity_score, is_safe, categories, and message.
        """
        if self.model is None:
            logger.error("Model not initialized. Call initialize() first.")
            return {
                "toxicity_score": 0.0,
                "is_safe": True,
                "categories": {},
                "message": "Text classifier not loaded.",
            }

        if not text or not text.strip():
            return {
                "toxicity_score": 0.0,
                "is_safe": True,
                "categories": {},
                "message": "Empty text — nothing to classify.",
            }

        # Truncate to reasonable length before sending to model
        text_input = text[:2000].strip()

        # For longer pages, also sample from the middle and end
        # to catch harmful content that might not be at the start
        chunks = [text_input]
        if len(text) > 2000:
            mid_start = len(text) // 2 - 1000
            chunks.append(text[mid_start:mid_start + 2000].strip())
        if len(text) > 4000:
            chunks.append(text[-2000:].strip())

        # Classify each chunk and take the worst (highest toxicity) score
        max_toxicity = 0.0
        max_label = "neutral"

        for chunk in chunks:
            if not chunk:
                continue
            try:
                result = self.model(chunk)[0]
                label = result["label"]
                score = result["score"]

                if label == "toxic":
                    toxicity = score
                else:
                    toxicity = 1.0 - score

                if toxicity > max_toxicity:
                    max_toxicity = toxicity
                    max_label = label

            except Exception as e:
                logger.warning("Text classification error on chunk: %s", e)
                continue

        is_safe = max_toxicity < self.toxicity_threshold

        return {
            "toxicity_score": round(max_toxicity, 4),
            "is_safe": is_safe,
            "categories": {
                "label": max_label,
                "confidence": round(max_toxicity if max_label == "toxic" else 1.0 - max_toxicity, 4),
            },
            "message": (
                f"Content appears safe (toxicity: {max_toxicity:.1%})"
                if is_safe
                else f"Harmful content detected (toxicity: {max_toxicity:.1%})"
            ),
        }


# Singleton instance
text_classifier = TextClassifier()
