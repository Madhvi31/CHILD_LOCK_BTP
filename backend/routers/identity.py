"""
Face Recognition Router — /api/identify
Handles parent enrollment and child-vs-parent identification.
"""

import logging

from fastapi import APIRouter, UploadFile, File
from pydantic import BaseModel

from models.face_recognizer import face_recognizer
from models.camera import capture_frame, decode_uploaded_image

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["identity"])


class IdentifyResponse(BaseModel):
    user: str
    confidence: float
    message: str


class EnrollResponse(BaseModel):
    success: bool
    message: str
    embeddings_count: int


class EnrollmentStatus(BaseModel):
    is_enrolled: bool
    embeddings_count: int
    message: str


@router.post("/identify", response_model=IdentifyResponse)
async def identify_user():
    """
    Capture a frame from the webcam, compute face embedding,
    and compare against stored parent embeddings.
    """
    frame = capture_frame()
    if frame is None:
        return IdentifyResponse(
            user="unknown",
            confidence=0.0,
            message="Could not access webcam. Defaulting to child mode.",
        )

    result = face_recognizer.identify(frame)
    return IdentifyResponse(**result)


@router.post("/enroll", response_model=EnrollResponse)
async def enroll_parent(image: UploadFile = File(...)):
    """
    Accept a parent's face image and store the embedding.
    """
    image_bytes = await image.read()
    img = decode_uploaded_image(image_bytes)

    if img is None:
        return EnrollResponse(
            success=False,
            message="Could not decode the uploaded image.",
            embeddings_count=face_recognizer.parent_embeddings.__len__(),
        )

    result = face_recognizer.enroll(img)
    return EnrollResponse(**result)


@router.post("/enroll-webcam", response_model=EnrollResponse)
async def enroll_parent_webcam():
    """
    Capture a frame from the webcam and enroll it as a parent face.
    Called repeatedly by the extension (e.g., 5 times) to collect multiple samples.
    """
    frame = capture_frame()
    if frame is None:
        return EnrollResponse(
            success=False,
            message="Could not access webcam. Please check camera permissions.",
            embeddings_count=len(face_recognizer.parent_embeddings),
        )

    result = face_recognizer.enroll(frame)
    return EnrollResponse(**result)


@router.get("/enrollment-status", response_model=EnrollmentStatus)
async def get_enrollment_status():
    """Check if a parent has been enrolled."""
    count = len(face_recognizer.parent_embeddings)
    return EnrollmentStatus(
        is_enrolled=face_recognizer.is_enrolled,
        embeddings_count=count,
        message=f"Parent enrolled with {count} sample(s)." if count > 0 else "No parent enrolled yet.",
    )


@router.get("/current-user")
async def get_current_user():
    """Return the most recently identified user and active policy."""
    result = face_recognizer.get_last_result()
    user = result.get("user", "unknown")
    policy = "unrestricted" if user == "parent" else "filtered"
    return {
        "user": user,
        "confidence": result.get("confidence", 0.0),
        "policy": policy,
        "message": result.get("message", ""),
    }


@router.delete("/enrollments")
async def clear_enrollments():
    """Delete all stored parent embeddings and reset to default."""
    face_recognizer.clear_enrollments()
    return {
        "success": True,
        "message": "All parent enrollments have been cleared.",
    }
