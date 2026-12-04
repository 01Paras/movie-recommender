"""Pydantic models (v2) for the API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Weights(BaseModel):
    """Relative importance of each signal. Values are re-normalised server-side."""
    content: float = Field(0.65, ge=0, le=1)
    quality: float = Field(0.20, ge=0, le=1)
    popularity: float = Field(0.15, ge=0, le=1)
    collaborative: float = Field(0.0, ge=0, le=1)


class FilterOptions(BaseModel):
    genres: list[str] = Field(default_factory=list, description="Keep movies with ANY of these genres")
    year_min: int | None = Field(None, ge=1870, le=2100)
    year_max: int | None = Field(None, ge=1870, le=2100)
    min_votes: int = Field(20, ge=0, description="Ignore movies with fewer TMDB votes")
    languages: list[str] = Field(default_factory=list, description="ISO 639-1 codes, e.g. 'en'")


class Movie(BaseModel):
    id: int
    imdb_id: str | None = None
    title: str
    year: int | None = None
    genres: list[str] = []
    overview: str | None = None
    tagline: str | None = None
    language: str | None = None
    runtime: int | None = None
    vote_average: float
    vote_count: int
    popularity: float
    poster_url: str | None = None


class Recommendation(Movie):
    score: float = Field(description="Final hybrid score in [0, ~1]")
    content_score: float | None = None
    collaborative_score: float | None = None
    quality_score: float | None = None
    popularity_score: float | None = None
    shared_genres: list[str] = []


class SimilarRequest(BaseModel):
    movie_id: int
    top_n: int = Field(10, ge=1, le=50)
    weights: Weights | None = None
    filters: FilterOptions = Field(default_factory=FilterOptions)


class ProfileRequest(BaseModel):
    liked_movie_ids: list[int] = Field(min_length=1, max_length=50)
    top_n: int = Field(10, ge=1, le=50)
    weights: Weights | None = None
    filters: FilterOptions = Field(default_factory=FilterOptions)


class TopRatedRequest(BaseModel):
    top_n: int = Field(10, ge=1, le=50)
    filters: FilterOptions = Field(default_factory=lambda: FilterOptions(min_votes=100))


class RecommendationResponse(BaseModel):
    weights_used: Weights
    recommendations: list[Recommendation]


class TopRatedResponse(BaseModel):
    recommendations: list[Recommendation]


class SearchResponse(BaseModel):
    results: list[Movie]


class InfoResponse(BaseModel):
    n_movies: int
    collaborative_enabled: bool
    default_weights: Weights
    genres: list[str]
    languages: list[str]
    year_min: int
    year_max: int
