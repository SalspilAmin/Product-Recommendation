"""FastAPI service for product recommendations."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from recommender import DEFAULT_MODEL_PATH, DemographicRecommender

app = FastAPI(
    title="Product Recommendation API",
    description="Recommends products based on users with similar demographics and purchase history.",
    version="1.0.0",
)

_model: DemographicRecommender | None = None


class RecommendationRequest(BaseModel):
    birthdate: date = Field(..., description="User birthdate (YYYY-MM-DD)")
    gender: str = Field(..., examples=["male", "female"])
    city: str = Field(..., examples=["Cairo", "Alexandria"])
    country: str = Field(default="Egypt", examples=["Egypt"])
    top_k: int = Field(default=10, ge=1, le=50, description="Number of product IDs to return")


class RecommendationResponse(BaseModel):
    product_ids: list[int]
    count: int


def get_model() -> DemographicRecommender:
    global _model
    if _model is None:
        path = Path(DEFAULT_MODEL_PATH)
        if not path.exists():
            raise HTTPException(
                status_code=503,
                detail="Model not trained. Run generate_data.py then train_model.py.",
            )
        _model = DemographicRecommender.load(path)
    return _model


@app.on_event("startup")
def load_model_on_startup() -> None:
    path = Path(DEFAULT_MODEL_PATH)
    if path.exists():
        get_model()


@app.get("/health")
def health() -> dict[str, str]:
    trained = Path(DEFAULT_MODEL_PATH).exists()
    return {"status": "ok", "model_loaded": str(trained)}


@app.post("/recommend", response_model=RecommendationResponse)
def recommend(body: RecommendationRequest) -> RecommendationResponse:
    model = get_model()
    gender = body.gender.lower().strip()
    if gender not in ("male", "female"):
        raise HTTPException(status_code=422, detail="gender must be 'male' or 'female'")

    product_ids = model.recommend(
        birthdate=body.birthdate,
        gender=gender,
        city=body.city,
        country=body.country,
        top_k=body.top_k,
    )
    return RecommendationResponse(product_ids=product_ids, count=len(product_ids))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
