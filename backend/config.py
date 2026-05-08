"""
Central configuration for the Child Safe Browsing backend.
Thresholds, model paths, and API settings live here.
"""

API_HOST = "127.0.0.1"
API_PORT = 8000

# Face recognition
FACE_SIMILARITY_THRESHOLD = 0.6
FACE_CHECK_INTERVAL_SECONDS = 30
PARENT_EMBEDDINGS_PATH = "data/parent_embeddings.npy"

# Text classification
TEXT_TOXICITY_THRESHOLD = 0.5

# Image classification
IMAGE_NSFW_BLUR_THRESHOLD = 0.4
IMAGE_NSFW_BLOCK_THRESHOLD = 0.7

# URL classification
URL_PHISHING_THRESHOLD = 0.5

# Combined content score weights
TEXT_WEIGHT = 0.6
IMAGE_WEIGHT = 0.4

# Page-level thresholds
PAGE_BLOCK_THRESHOLD = 0.7
PAGE_BLUR_THRESHOLD = 0.4
