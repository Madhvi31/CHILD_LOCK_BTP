"""
Webcam capture utility.
Opens the camera, grabs a single frame, and releases immediately.
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


def capture_frame(camera_index: int = 0) -> np.ndarray | None:
    """
    Capture a single frame from the webcam.
    Returns a BGR numpy array, or None if capture fails.
    """
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        logger.warning("Could not open webcam at index %d", camera_index)
        return None

    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # Discard a few frames to let the camera auto-adjust exposure
        for _ in range(5):
            cap.read()

        ret, frame = cap.read()
        if not ret or frame is None:
            logger.warning("Failed to capture frame from webcam")
            return None

        return frame
    finally:
        cap.release()


def decode_uploaded_image(image_bytes: bytes) -> np.ndarray | None:
    """
    Decode an uploaded image (JPEG/PNG bytes) into a BGR numpy array.
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        logger.warning("Failed to decode uploaded image")
    return img
