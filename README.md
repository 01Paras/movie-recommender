# 🎬 Hybrid Movie Recommender

An end-to-end movie recommendation system built on Kaggle's
[The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) (`movies_metadata.csv`, ~45k films).

- **Backend:** FastAPI (REST API, auto docs at `/docs`)
- **Frontend:** Streamlit (search, recommendations, adjustable hybrid weights, filters)
- **Model:** scikit-learn + pandas, pre-computed once and cached to disk

```
┌────────────────┐   HTTP/JSON   ┌────────────────────┐      ┌─────────────────────────┐
│ Streamlit UI   │ ────────────► │ FastAPI            │ ───► │ HybridRecommender       │
│ frontend/app.py│ ◄──────────── │ backend/app/main.py│      │ TF-IDF + quality + pop. │
└────────────────┘               └────────────────────┘      │ (+ optional CF via SVD) │
                                                             └─────────────────────────┘
```

## How the hybrid model works

Each candidate movie gets a score in [0, 1] that blends up to four signals. You control the weights in the UI.

| Signal | What it is | Source columns |
|---|---|---|
| **Content** | TF-IDF cosine similarity to the seed movie(s) | genres, collection, studios, tagline, overview |
| **Quality** | IMDB-style *weighted rating* (Bayesian average, so 9.5★ from 3 votes doesn't win), rank-normalised | `vote_average`, `vote_count` |
| **Popularity** | TMDB popularity, rank-normalised | `popularity` |
| **Collaborative** *(optional)* | Item-item similarity from SVD on user ratings | `ratings_small.csv` + `links_small.csv` |

Pipeline: **filter** (genre / year / language / min votes) → **retrieve** the top 400 candidates by content (and CF) → **re-rank** with the weighted blend.

Two recommendation modes: *similar to one movie*, and *taste profile* (the average of several liked movies). A **top-rated** endpoint covers the cold-start case.

> **Note on collaborative filtering.** `movies_metadata.csv` contains no per-user data, so with only that file the
> model is content + quality + popularity. Drop `ratings_small.csv` and `links_small.csv` (same Kaggle dataset) into
> `data/` and the collaborative signal switches on automatically, with no code changes.

## Quick start

Requires **Python 3.10+**.

```bash
git clone <your-repo-url> && cd movie-recommender
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. put movies_metadata.csv in data/   (see data/README.md)

# 2. (optional) pre-build the model, ~10-60 s depending on your machine; otherwise the API does it on first start
python -m scripts.build_artifacts

# 3. start the API  (terminal 1)
uvicorn backend.app.main:app --reload

# 4. start the UI   (terminal 2)
streamlit run frontend/app.py
```

- UI: http://localhost:8501
- API docs (Swagger): http://localhost:8000/docs

### Docker

```bash
docker compose up --build        # UI on :8501, API on :8000; ./data is mounted into the container
```

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/info` | Dataset size, genres, languages, default weights, whether CF is on |
| GET | `/movies/search?q=toy&limit=10` | Title search (prefix matches first, then by votes) |
| GET | `/movies/{id}` | One movie |
| POST | `/recommend/similar` | Recommendations for one movie |
| POST | `/recommend/profile` | Recommendations for several liked movies |
| POST | `/recommend/top-rated` | Best-rated movies, optionally filtered |

Example:

```bash
curl -X POST localhost:8000/recommend/similar -H "Content-Type: application/json" -d '{
  "movie_id": 862,
  "top_n": 5,
  "weights": {"content": 0.7, "quality": 0.2, "popularity": 0.1, "collaborative": 0},
  "filters": {"genres": ["Animation"], "year_min": 1990, "min_votes": 100}
}'
```

Each result includes the final `score`, the per-signal scores, and the genres it shares with your seed.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `DATA_PATH` | `data/movies_metadata.csv` | Movie catalogue |
| `RATINGS_PATH` / `LINKS_PATH` | `data/ratings_small.csv` / `data/links_small.csv` | Optional CF data |
| `ARTIFACT_DIR` | `artifacts/` | Where the cached model is stored (auto-rebuilt if the data files change) |
| `INCLUDE_ADULT` | `false` | Include adult-flagged titles |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins |
| `API_URL` | `http://localhost:8000` | (Frontend) where the API lives |

## Data cleaning

`movies_metadata.csv` has some known problems, all handled in `backend/app/data_loader.py`: 3 malformed rows,
numeric columns stored as text, Python-literal (not JSON) list columns, duplicate ids, and unreleased titles.
45,466 raw rows → ~44.7k usable movies.

## Project structure

```
backend/app/
  config.py        settings from env vars
  data_loader.py   CSV cleaning
  recommender.py   hybrid engine + artifact caching
  schemas.py       Pydantic models
  main.py          FastAPI routes
frontend/app.py    Streamlit UI
scripts/           build_artifacts.py
tests/             engine tests (synthetic data) + API tests
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Limitations / ideas

- Content similarity uses overview/tagline/genres only; the Kaggle dataset's `credits.csv` and `keywords.csv` (cast, director, keywords) would improve it.
- Some results are short films that share a franchise's text; raise **Minimum votes** in the sidebar to filter them out.
- Possible upgrades: sentence-embedding similarity (e.g. `sentence-transformers`), per-user accounts with stored ratings, an ANN index for much larger catalogues.
