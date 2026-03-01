"""
API Routes
-----------
Defines /health and /recommend endpoints.
"""

import logging
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from api.models import (
    HealthResponse,
    RecommendRequest,
    RecommendResponse,
    AssessmentResult,
)
from pipeline.recommender import get_recommender

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    Returns {"status": "healthy"} when the API is running.
    """
    return HealthResponse(status="healthy")


@router.post("/recommend", response_model=RecommendResponse, tags=["Recommendations"])
async def recommend_assessments(body: RecommendRequest, request: Request):
    """
    Assessment recommendation endpoint.

    Accepts a job description (text or URL) and returns 1-10 relevant
    SHL Individual Test Solutions.
    """
    start_time = time.time()
    query = body.query

    logger.info(f"Received recommendation request. Query length: {len(query)} chars")

    try:
        recommender = get_recommender()
        results = recommender.recommend(query=query, n_results=10)

        if not results:
            raise HTTPException(
                status_code=404,
                detail="No assessments found for the given query. "
                       "Ensure the catalog index is built."
            )

        # Convert to Pydantic models (validates fields)
        assessment_results = []
        for r in results:
            try:
                assessment_results.append(AssessmentResult(**r))
            except Exception as e:
                logger.warning(f"Skipping malformed result {r.get('url', 'unknown')}: {e}")

        elapsed = time.time() - start_time
        logger.info(
            f"Recommendation complete: {len(assessment_results)} results in {elapsed:.2f}s"
        )

        return RecommendResponse(recommended_assessments=assessment_results)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Unexpected error in /recommend: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")
