"""FastAPI app. Run from the project root:  uvicorn backend.app.main:app --reload"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from . import schemas
from .config import get_settings
from .recommender import Filters, HybridRecommender, load_or_build_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = load_or_build_engine(get_settings())
    yield


app = FastAPI(
    title="Hybrid Movie Recommender API",
    description="Content-based + quality + popularity (+ optional collaborative) movie recommendations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(get_settings().cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_engine(request: Request) -> HybridRecommender:
    return request.app.state.engine


def _to_filters(f: schemas.FilterOptions) -> Filters:
    if f.year_min is not None and f.year_max is not None and f.year_min > f.year_max:
        raise HTTPException(status_code=422, detail="year_min must be <= year_max")
    return Filters(
        genres=f.genres or None, year_min=f.year_min, year_max=f.year_max,
        min_votes=f.min_votes, languages=f.languages or None,
    )


def _weights_dict(w: schemas.Weights | None) -> dict | None:
    return None if w is None else w.model_dump()


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok"}


@app.get("/info", response_model=schemas.InfoResponse, tags=["meta"])
def info(engine: HybridRecommender = Depends(get_engine)):
    """Dataset facts + defaults the UI needs (genres, year range, whether CF is on)."""
    return engine.info()


@app.get("/movies/search", response_model=schemas.SearchResponse, tags=["movies"])
def search_movies(
    q: str = Query(..., min_length=1, description="Part of a movie title"),
    limit: int = Query(10, ge=1, le=50),
    engine: HybridRecommender = Depends(get_engine),
):
    return {"results": engine.search(q, limit)}


@app.get("/movies/{movie_id}", response_model=schemas.Movie, tags=["movies"])
def get_movie(movie_id: int, engine: HybridRecommender = Depends(get_engine)):
    movie = engine.get_movie(movie_id)
    if movie is None:
        raise HTTPException(status_code=404, detail=f"Movie {movie_id} not found")
    return movie


@app.post("/recommend/similar", response_model=schemas.RecommendationResponse, tags=["recommend"])
def recommend_similar(req: schemas.SimilarRequest, engine: HybridRecommender = Depends(get_engine)):
    """Movies similar to one movie."""
    if not engine.has_movie(req.movie_id):
        raise HTTPException(status_code=404, detail=f"Movie {req.movie_id} not found")
    recs, weights = engine.recommend_similar(
        req.movie_id, req.top_n, _weights_dict(req.weights), _to_filters(req.filters)
    )
    return {"weights_used": weights, "recommendations": recs}


@app.post("/recommend/profile", response_model=schemas.RecommendationResponse, tags=["recommend"])
def recommend_profile(req: schemas.ProfileRequest, engine: HybridRecommender = Depends(get_engine)):
    """Movies matching the combined taste of several liked movies."""
    try:
        recs, weights = engine.recommend_for_profile(
            req.liked_movie_ids, req.top_n, _weights_dict(req.weights), _to_filters(req.filters)
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
    return {"weights_used": weights, "recommendations": recs}


@app.post("/recommend/top-rated", response_model=schemas.TopRatedResponse, tags=["recommend"])
def top_rated(req: schemas.TopRatedRequest, engine: HybridRecommender = Depends(get_engine)):
    """Cold-start fallback: best movies by weighted rating, optionally filtered by genre/year."""
    return {"recommendations": engine.top_rated(req.top_n, _to_filters(req.filters))}
