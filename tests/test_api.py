"""API tests. Skipped automatically if FastAPI/httpx are not installed."""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from backend.app import main  # noqa: E402
from backend.app.config import Settings  # noqa: E402
from backend.app.recommender import load_or_build_engine  # noqa: E402
from tests.synthetic import build_movies_csv  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("api")
    build_movies_csv(d / "movies_metadata.csv")
    settings = Settings(data_path=d / "movies_metadata.csv", ratings_path=d / "r.csv",
                        links_path=d / "l.csv", artifact_dir=d / "art")
    # Skip the lifespan startup (which reads env settings) and inject a test engine instead.
    main.app.router.lifespan_context = _noop_lifespan
    main.app.state.engine = load_or_build_engine(settings)
    with TestClient(main.app) as c:
        yield c


from contextlib import asynccontextmanager  # noqa: E402


@asynccontextmanager
async def _noop_lifespan(app):
    yield


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_info(client):
    body = client.get("/info").json()
    assert body["n_movies"] == 60 and body["collaborative_enabled"] is False


def test_search_and_get(client):
    res = client.get("/movies/search", params={"q": "scifi movie 01"}).json()["results"]
    assert res[0]["title"] == "Scifi Movie 01"
    assert client.get(f"/movies/{res[0]['id']}").status_code == 200
    assert client.get("/movies/999999").status_code == 404


def test_recommend_similar(client):
    r = client.post("/recommend/similar", json={"movie_id": 1, "top_n": 5, "filters": {"min_votes": 0}})
    assert r.status_code == 200
    body = r.json()
    assert len(body["recommendations"]) == 5
    assert abs(sum(body["weights_used"].values()) - 1) < 1e-6
    assert client.post("/recommend/similar", json={"movie_id": 999999}).status_code == 404
    assert client.post("/recommend/similar", json={"movie_id": 1, "top_n": 0}).status_code == 422


def test_recommend_profile(client):
    r = client.post("/recommend/profile", json={"liked_movie_ids": [21, 22], "filters": {"min_votes": 0}})
    assert r.status_code == 200 and r.json()["recommendations"]
    assert client.post("/recommend/profile", json={"liked_movie_ids": []}).status_code == 422
    assert client.post("/recommend/profile", json={"liked_movie_ids": [999999]}).status_code == 404


def test_bad_year_range(client):
    r = client.post("/recommend/similar", json={"movie_id": 1, "filters": {"year_min": 2000, "year_max": 1990}})
    assert r.status_code == 422


def test_top_rated(client):
    r = client.post("/recommend/top-rated", json={"top_n": 3, "filters": {"min_votes": 0}})
    assert r.status_code == 200 and len(r.json()["recommendations"]) == 3
