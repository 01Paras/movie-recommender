"""Unit tests for the data loader and the hybrid engine (run with `pytest`)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.app.data_loader import load_movies
from backend.app.recommender import (
    Filters, HybridRecommender, build_cf_factors, build_tfidf, load_or_build_engine,
)
from tests.synthetic import ANIMATION_IDS, ROMANCE_IDS, SCIFI_IDS, build_movies_csv, build_ratings


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    build_movies_csv(d / "movies_metadata.csv")
    build_ratings(d / "ratings_small.csv", d / "links_small.csv")
    return d


@pytest.fixture(scope="module")
def movies(data_dir):
    return load_movies(data_dir / "movies_metadata.csv")


@pytest.fixture(scope="module")
def engine(movies):
    return HybridRecommender(movies, build_tfidf(movies))


@pytest.fixture(scope="module")
def cf_engine(movies, data_dir):
    cf = build_cf_factors(movies, data_dir / "ratings_small.csv", data_dir / "links_small.csv", n_components=8)
    return HybridRecommender(movies, build_tfidf(movies), cf)


# ------------------------------------------------------------------ loader
def test_loader_drops_bad_rows(movies):
    assert len(movies) == 60                      # 60 real + malformed + adult + rumored + duplicate
    assert movies["id"].is_unique
    assert 900 not in set(movies["id"])           # adult
    assert 901 not in set(movies["id"])           # not released
    assert movies.loc[movies["id"] == 1, "vote_count"].iloc[0] > 1   # kept the most-voted duplicate


def test_loader_parses_lists(movies):
    row = movies[movies["id"] == 1].iloc[0]
    assert row["genres"] == ["Science Fiction"]
    assert row["year"] == 1980


def test_loader_missing_file_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="kaggle"):
        load_movies(tmp_path / "nope.csv")


# ------------------------------------------------------------------ content / hybrid
def test_similar_returns_same_theme(engine):
    recs, weights = engine.recommend_similar(1, top_n=10, filters=Filters(min_votes=0))
    assert len(recs) == 10
    assert all(r["id"] in SCIFI_IDS for r in recs[:8])
    assert 1 not in {r["id"] for r in recs}       # seed excluded
    scores = [r["score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert abs(sum(weights.values()) - 1) < 1e-9
    assert recs[0]["collaborative_score"] is None  # no ratings loaded


def test_profile_of_two_romances(engine):
    recs, _ = engine.recommend_for_profile([21, 22], top_n=8, filters=Filters(min_votes=0))
    assert all(r["id"] in ROMANCE_IDS for r in recs[:6])


def test_quality_only_weights_sort_by_quality(engine):
    recs, _ = engine.recommend_similar(
        1, 10, weights={"content": 0, "quality": 1, "popularity": 0, "collaborative": 0},
        filters=Filters(min_votes=0),
    )
    q = [r["quality_score"] for r in recs]
    assert q == sorted(q, reverse=True)


def test_zero_weights_fall_back_to_defaults(engine):
    _, w = engine.recommend_similar(1, 5, weights={"content": 0, "quality": 0, "popularity": 0, "collaborative": 0})
    assert abs(sum(w.values()) - 1) < 1e-9 and w["content"] > 0


def test_filters(engine):
    recs, _ = engine.recommend_similar(1, 20, filters=Filters(genres=["Romance"], min_votes=0))
    assert recs and all("Romance" in r["genres"] for r in recs)

    recs, _ = engine.recommend_similar(1, 20, filters=Filters(year_min=1990, year_max=1999, min_votes=0))
    assert recs and all(1990 <= r["year"] <= 1999 for r in recs)

    recs, _ = engine.recommend_similar(1, 20, filters=Filters(min_votes=10_000))
    assert recs == []

    recs, _ = engine.recommend_similar(1, 20, filters=Filters(languages=["fr"], min_votes=0))
    assert recs == []


def test_unknown_movie_raises(engine):
    with pytest.raises(KeyError):
        engine.recommend_for_profile([123456])
    assert engine.get_movie(123456) is None


def test_search_ranks_prefix_matches_first(engine):
    res = engine.search("movie 05")
    assert {r["title"] for r in res} == {"Scifi Movie 05", "Romance Movie 05", "Animation Movie 05"}
    res = engine.search("romance m", limit=3)
    assert len(res) == 3 and all(r["title"].startswith("Romance") for r in res)
    assert engine.search("zzzz") == []
    assert engine.search("   ") == []


def test_top_rated(engine):
    recs = engine.top_rated(5, Filters(min_votes=0))
    assert len(recs) == 5
    assert [r["score"] for r in recs] == sorted([r["score"] for r in recs], reverse=True)
    only_romance = engine.top_rated(5, Filters(genres=["Romance"], min_votes=0))
    assert all("Romance" in r["genres"] for r in only_romance)


def test_info(engine):
    info = engine.info()
    assert info["n_movies"] == 60 and not info["collaborative_enabled"]
    assert set(info["genres"]) == {"Science Fiction", "Romance", "Animation"}


# ------------------------------------------------------------------ collaborative
def test_cf_signal_recovers_taste_groups(cf_engine):
    assert cf_engine.cf_enabled
    recs, w = cf_engine.recommend_similar(
        1, 10, weights={"content": 0, "quality": 0, "popularity": 0, "collaborative": 1},
        filters=Filters(min_votes=0),
    )
    assert w["collaborative"] == pytest.approx(1.0)
    assert all(r["id"] in SCIFI_IDS for r in recs[:8])
    assert recs[0]["collaborative_score"] is not None


def test_cf_weight_dropped_when_seed_has_no_ratings(cf_engine):
    recs, w = cf_engine.recommend_similar(20, 5, filters=Filters(min_votes=0))   # movie 20 is unrated
    assert w["collaborative"] == 0.0
    assert recs and recs[0]["collaborative_score"] is None


def test_cf_disabled_without_links_file(movies, data_dir, tmp_path):
    assert build_cf_factors(movies, data_dir / "ratings_small.csv", tmp_path / "missing.csv") is None
    assert build_cf_factors(movies, tmp_path / "missing.csv", tmp_path / "missing.csv") is None


# ------------------------------------------------------------------ caching
def test_artifact_cache_roundtrip(data_dir, tmp_path):
    settings = SimpleNamespace(
        data_path=data_dir / "movies_metadata.csv", ratings_path=data_dir / "ratings_small.csv",
        links_path=data_dir / "links_small.csv", artifact_dir=tmp_path / "art", include_adult=False,
    )
    first = load_or_build_engine(settings)
    assert (tmp_path / "art" / "engine.joblib").exists()
    second = load_or_build_engine(settings)       # served from cache
    assert len(first.movies) == len(second.movies) == 60
    assert second.cf_enabled
