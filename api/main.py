"""
FastAPI Application Entry Point
---------------------------------
Runs the SHL Assessment Recommendation API.

Start with:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application startup/shutdown lifecycle.
    Pre-warms the recommendation pipeline so first request is fast.
    """
    logger.info("Starting SHL Assessment Recommender API...")

    # Pre-warm the recommender (loads model + ChromaDB)
    try:
        from pipeline.recommender import get_recommender
        recommender = get_recommender()
        count = recommender.retriever.collection.count()
        logger.info(f"Pipeline ready. ChromaDB has {count} assessments indexed.")
        if count == 0:
            logger.warning(
                "ChromaDB is empty! Run 'python scripts/build_index.py' first."
            )
    except Exception as e:
        logger.error(f"Failed to pre-warm pipeline: {e}")

    yield

    logger.info("Shutting down SHL Assessment Recommender API...")


# Create FastAPI app
app = FastAPI(
    title="SHL Assessment Recommendation API",
    description=(
        "Intelligent recommendation system for SHL assessments. "
        "Given a natural language query or job description, returns "
        "the most relevant Individual Test Solutions from the SHL catalog."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware (allow all origins for development/demo)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(router)


if __name__ == "__main__":
    import uvicorn
    from pathlib import Path
    import yaml

    config_path = Path(__file__).parent.parent / "configs" / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    api_cfg = config.get("api", {})
    uvicorn.run(
        "api.main:app",
        host=api_cfg.get("host", "0.0.0.0"),
        port=api_cfg.get("port", 8000),
        reload=True,
        log_level="info",
    )
