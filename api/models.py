"""
Pydantic models for API request/response validation.
Exactly matches the API specification in the assignment.
"""

from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class RecommendRequest(BaseModel):
    """Request body for POST /recommend"""
    query: str = Field(
        ...,
        description="Natural language query, job description text, or URL to a job description",
        min_length=1,
        max_length=10000,
    )

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query cannot be blank")
        return v.strip()


class AssessmentResult(BaseModel):
    """Single assessment recommendation result."""
    url: str = Field(..., description="Valid URL to the assessment resource on SHL website")
    name: str = Field(..., description="Name of the assessment")
    adaptive_support: str = Field(
        ...,
        description="Either 'Yes' or 'No' indicating if the assessment supports adaptive testing",
    )
    description: str = Field(..., description="Detailed description of the assessment")
    duration: int = Field(..., description="Duration of the assessment in minutes")
    remote_support: str = Field(
        ...,
        description="Either 'Yes' or 'No' indicating if the assessment can be taken remotely",
    )
    test_type: List[str] = Field(..., description="Categories or types of the assessment")

    @field_validator("adaptive_support", "remote_support")
    @classmethod
    def validate_yes_no(cls, v: str) -> str:
        if v not in ("Yes", "No"):
            return "No"
        return v


class RecommendResponse(BaseModel):
    """Response body for POST /recommend"""
    recommended_assessments: List[AssessmentResult] = Field(
        ...,
        description="List of 1-10 recommended SHL assessments",
    )


class HealthResponse(BaseModel):
    """Response body for GET /health"""
    status: str = Field(default="healthy")
