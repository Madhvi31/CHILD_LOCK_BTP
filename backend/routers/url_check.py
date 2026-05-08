"""
URL Safety Router — /api/url-check
Handles phishing and malicious URL detection.
"""

from fastapi import APIRouter
from pydantic import BaseModel

from models.url_classifier import url_classifier

router = APIRouter(prefix="/api", tags=["url-safety"])


class URLCheckRequest(BaseModel):
    url: str


class URLCheckResponse(BaseModel):
    is_safe: bool
    phishing_score: float
    action: str  # "allow" or "block"
    message: str
    features: dict = {}


@router.post("/url-check", response_model=URLCheckResponse)
async def check_url(request: URLCheckRequest):
    """Analyze a URL for phishing/malicious indicators."""
    result = url_classifier.classify(request.url)
    return URLCheckResponse(**result)
