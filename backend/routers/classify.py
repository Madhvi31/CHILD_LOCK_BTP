"""
Content Classification Router — /api/classify
Handles text toxicity analysis and image safety scoring.
"""

import logging

from fastapi import APIRouter
from pydantic import BaseModel, Field

from models.image_classifier import image_classifier
from models.text_classifier import text_classifier
from config import IMAGE_WEIGHT, PAGE_BLOCK_THRESHOLD, PAGE_BLUR_THRESHOLD, TEXT_WEIGHT

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["classification"])


class TextClassifyRequest(BaseModel):
    text: str


class TextClassifyResponse(BaseModel):
    toxicity_score: float
    is_safe: bool
    categories: dict
    message: str


class ImageClassifyRequest(BaseModel):
    image_url: str


class ImageClassifyResponse(BaseModel):
    nsfw_score: float
    is_safe: bool
    action: str  # "allow", "blur", or "block"
    message: str


class PageClassifyRequest(BaseModel):
    text: str
    image_urls: list[str] = Field(default_factory=list)


class PageClassifyResponse(BaseModel):
    text_score: float
    image_score: float
    combined_score: float
    action: str  # "allow", "blur", or "block"
    flagged_images: list[str]
    message: str


@router.post("/classify/text", response_model=TextClassifyResponse)
async def classify_text(request: TextClassifyRequest):
    """Analyze text content for toxicity using RoBERTa."""
    result = text_classifier.classify(request.text)
    return TextClassifyResponse(**result)


@router.post("/classify/image", response_model=ImageClassifyResponse)
async def classify_image(request: ImageClassifyRequest):
    """Analyze an image URL for NSFW/unsafe content."""
    result = image_classifier.classify_url(request.image_url)
    return ImageClassifyResponse(**result)


@router.post("/classify/page", response_model=PageClassifyResponse)
async def classify_page(request: PageClassifyRequest):
    """
    Full page classification: text + images combined.
    """
    text_result = text_classifier.classify(request.text)
    text_score = text_result["toxicity_score"]

    image_results = []
    flagged_images = []

    for image_url in request.image_urls[:10]:
        image_result = image_classifier.classify_url(image_url)
        image_results.append(image_result)
        if image_result["action"] in {"blur", "block"}:
            flagged_images.append(image_url)

    image_score = max((item["nsfw_score"] for item in image_results), default=0.0)
    combined_score = (TEXT_WEIGHT * text_score) + (IMAGE_WEIGHT * image_score)

    # Determine action based on combined score
    if (
        text_score >= PAGE_BLOCK_THRESHOLD
        or any(item["action"] == "block" for item in image_results)
        or combined_score >= PAGE_BLOCK_THRESHOLD
    ):
        action = "block"
    elif text_score >= PAGE_BLUR_THRESHOLD or flagged_images or combined_score >= PAGE_BLUR_THRESHOLD:
        action = "blur"
    else:
        action = "allow"

    return PageClassifyResponse(
        text_score=text_score,
        image_score=image_score,
        combined_score=round(combined_score, 4),
        action=action,
        flagged_images=flagged_images,
        message=(
            f"{text_result['message']} Image max NSFW score: {image_score:.1%}."
            if image_results
            else text_result["message"]
        ),
    )
