"""Hybrid movie recommender.

Final score for a candidate movie is a weighted blend of up to four signals, all in [0, 1]:

  content        TF-IDF cosine similarity (genres, collection, studio, tagline, overview)
  collaborative  item-item similarity from SVD on user ratings (optional, needs ratings + links files)
  quality        IMDB-style weighted rating (Bayesian average), rank-normalised
  popularity     TMDB popularity, rank-normalised

Pipeline: filter -> retrieve top-K candidates by content (and CF) -> re-rank with the blend.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = {"content": 0.65, "quality": 0.20, "popularity": 0.15, "collaborative": 0.0}
DEFAULT_WEIGHTS_WITH_CF = {"content": 0.45, "quality": 0.15, "popularity": 0.10, "collaborative": 0.30}
CANDIDATE_POOL = 400


@dataclass
class Filters:
    genres: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None
    min_votes: int = 20
    languages: list[str] | None = None


# --------------------------------------------------------------------------- feature building
def _build_text(df: pd.DataFrame) -> pd.Series:
    """One text 'soup' per movie. Multi-word tags are fused into single tokens."""
    def fuse(items) -> str:
        return " ".join(i.lower().replace(" ", "").replace("-", "") for i in items)

    genres = df["genres"].map(fuse)
    companies = df["companies"].map(fuse)
    collection = df["collection"].str.replace(" Collection", "", regex=False).str.lower()
    # genres and collection are repeated to give them more weight than a single overview word
    return (
        (genres + " ") * 3 + (collection + " ") * 2 + companies + " " + df["tagline"] + " " + df["overview"]
    ).str.strip()


def build_tfidf(df: pd.DataFrame) -> sparse.csr_matrix:
    vec = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), min_df=3, max_df=0.4,
        sublinear_tf=True, max_features=120_000, dtype=np.float32,
    )
    matrix = vec.fit_transform(_build_text(df))
    return matrix.tocsr()  # rows are L2-normalised -> dot product == cosine similarity


def build_cf_factors(
    movies: pd.DataFrame, ratings_path: Path, links_path: Path,
    n_components: int = 50, min_item_ratings: int = 5,
) -> np.ndarray | None:
    """Item embeddings (rows aligned with `movies`) from SVD of the mean-centred user-item matrix.

    ratings file: userId, movieId, rating     links file: movieId, tmdbId
    Movies without enough ratings get an all-zero row.
    """
    ratings_path, links_path = Path(ratings_path), Path(links_path)
    if not ratings_path.exists():
        return None
    if not links_path.exists():
        logger.warning("Ratings found but links file missing (%s); collaborative signal disabled.", links_path)
        return None

    ratings = pd.read_csv(ratings_path, usecols=["userId", "movieId", "rating"])
    links = pd.read_csv(links_path, usecols=["movieId", "tmdbId"]).dropna()
    links["tmdbId"] = links["tmdbId"].astype("int64")

    ratings = ratings.merge(links, on="movieId")
    id_to_row = pd.Series(np.arange(len(movies)), index=movies["id"].values)
    ratings = ratings[ratings["tmdbId"].isin(id_to_row.index)]
    counts = ratings["tmdbId"].value_counts()
    ratings = ratings[ratings["tmdbId"].isin(counts[counts >= min_item_ratings].index)]
    if ratings.empty:
        logger.warning("No usable ratings after filtering; collaborative signal disabled.")
        return None

    ratings = ratings.assign(rating=ratings["rating"] - ratings.groupby("userId")["rating"].transform("mean"))
    user_codes, _ = pd.factorize(ratings["userId"])
    item_codes, item_ids = pd.factorize(ratings["tmdbId"])
    mat = sparse.csr_matrix(
        (ratings["rating"].values.astype(np.float32), (user_codes, item_codes)),
        shape=(user_codes.max() + 1, len(item_ids)),
    )

    k = min(n_components, min(mat.shape) - 1)
    if k < 2:
        return None
    svd = TruncatedSVD(n_components=k, random_state=42)
    svd.fit(mat)
    item_vecs = (svd.components_.T * svd.singular_values_).astype(np.float32)
    norms = np.linalg.norm(item_vecs, axis=1, keepdims=True)
    item_vecs = np.divide(item_vecs, norms, out=np.zeros_like(item_vecs), where=norms > 0)

    factors = np.zeros((len(movies), k), dtype=np.float32)
    factors[id_to_row[item_ids].values] = item_vecs
    logger.info("Collaborative factors built for %d movies (k=%d)", len(item_ids), k)
    return factors


# --------------------------------------------------------------------------- engine
class HybridRecommender:
    def __init__(self, movies: pd.DataFrame, tfidf: sparse.csr_matrix, cf_factors: np.ndarray | None = None):
        self.movies = movies.reset_index(drop=True)
        self.tfidf = tfidf
        self.cf = cf_factors
        self.cf_enabled = cf_factors is not None
        self.id_to_row = pd.Series(np.arange(len(self.movies)), index=self.movies["id"].values)
        self._title_lower = self.movies["title"].str.lower()

        # IMDB weighted rating: WR = v/(v+m)*R + m/(v+m)*C, m = 80th percentile of vote counts
        v, r = self.movies["vote_count"], self.movies["vote_average"]
        m = v.quantile(0.80)
        c = (r * v).sum() / max(v.sum(), 1)
        self.weighted_rating = ((v / (v + m)) * r + (m / (v + m)) * c).values
        self.quality = self.movies.assign(_wr=self.weighted_rating)["_wr"].rank(pct=True).values
        self.popularity = self.movies["popularity"].rank(pct=True).values

        genre_set = sorted({g for gs in self.movies["genres"] for g in gs})
        self.all_genres = genre_set
        self._genre_masks = {
            g: self.movies["genres"].map(lambda gs, g=g: g in gs).values for g in genre_set
        }

    # ---- metadata ---------------------------------------------------------------
    @property
    def default_weights(self) -> dict[str, float]:
        return dict(DEFAULT_WEIGHTS_WITH_CF if self.cf_enabled else DEFAULT_WEIGHTS)

    def info(self) -> dict:
        years = self.movies["year"].dropna()
        langs = self.movies["language"].value_counts().head(15).index.tolist()
        return {
            "n_movies": len(self.movies),
            "collaborative_enabled": self.cf_enabled,
            "default_weights": self.default_weights,
            "genres": self.all_genres,
            "languages": langs,
            "year_min": int(years.min()),
            "year_max": int(years.max()),
        }

    def has_movie(self, movie_id: int) -> bool:
        return movie_id in self.id_to_row.index

    def movie_record(self, row: int) -> dict:
        m = self.movies.iloc[row]
        return {
            "id": int(m["id"]), "imdb_id": _clean(m["imdb_id"]), "title": m["title"],
            "year": None if pd.isna(m["year"]) else int(m["year"]),
            "genres": list(m["genres"]), "overview": m["overview"] or None,
            "tagline": m["tagline"] or None, "language": m["language"] or None,
            "runtime": None if pd.isna(m["runtime"]) else int(m["runtime"]),
            "vote_average": float(m["vote_average"]), "vote_count": int(m["vote_count"]),
            "popularity": float(m["popularity"]), "poster_url": _clean(m["poster_url"]),
        }

    def get_movie(self, movie_id: int) -> dict | None:
        if not self.has_movie(movie_id):
            return None
        return self.movie_record(int(self.id_to_row[movie_id]))

    # ---- search -----------------------------------------------------------------
    def search(self, query: str, limit: int = 10) -> list[dict]:
        q = query.strip().lower()
        if not q:
            return []
        mask = self._title_lower.str.contains(q, regex=False).values
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return []
        sub = self.movies.iloc[idx]
        starts = self._title_lower.iloc[idx].str.startswith(q).values
        order = np.lexsort((-sub["vote_count"].values, ~starts))  # primary: startswith, then votes
        return [self.movie_record(int(idx[i])) for i in order[:limit]]

    # ---- filtering --------------------------------------------------------------
    def _allowed_mask(self, f: Filters) -> np.ndarray:
        df = self.movies
        mask = (df["vote_count"].values >= f.min_votes)
        if f.genres:
            gmask = np.zeros(len(df), dtype=bool)
            for g in f.genres:
                if g in self._genre_masks:
                    gmask |= self._genre_masks[g]
            mask &= gmask
        years = df["year"]
        if f.year_min is not None:
            mask &= (years >= f.year_min).fillna(False).values
        if f.year_max is not None:
            mask &= (years <= f.year_max).fillna(False).values
        if f.languages:
            mask &= df["language"].isin(f.languages).values
        return mask

    # ---- weights ----------------------------------------------------------------
    def _resolve_weights(self, weights: dict | None, cf_usable: bool) -> dict[str, float]:
        w = dict(self.default_weights if weights is None else weights)
        for k in DEFAULT_WEIGHTS:
            w.setdefault(k, 0.0)
        if not cf_usable:
            w["collaborative"] = 0.0
        total = sum(w.values())
        if total <= 0:
            w = dict(DEFAULT_WEIGHTS)
            total = sum(w.values())
        return {k: v / total for k, v in w.items()}

    # ---- core scoring -----------------------------------------------------------
    def _recommend_from_rows(
        self, seed_rows: list[int], top_n: int, weights: dict | None, filters: Filters | None,
    ) -> tuple[list[dict], dict[str, float]]:
        filters = filters or Filters()
        allowed = self._allowed_mask(filters)
        allowed[seed_rows] = False

        # content similarity against the mean TF-IDF profile of the seed movie(s)
        profile = sparse.csr_matrix(self.tfidf[seed_rows].mean(axis=0))
        content = (self.tfidf @ profile.T).toarray().ravel()

        cf_sim = None
        if self.cf_enabled:
            seed_cf = self.cf[seed_rows].sum(axis=0)
            if np.linalg.norm(seed_cf) > 0:
                cf_sim = np.clip(self.cf @ (seed_cf / np.linalg.norm(seed_cf)), 0, None)

        w = self._resolve_weights(weights, cf_usable=cf_sim is not None)

        # candidate retrieval: top-K by content (+ top-K by CF)
        cand_scores = np.where(allowed, content, -1.0)
        k = min(CANDIDATE_POOL, int(allowed.sum()))
        if k == 0:
            return [], w
        cand = np.argpartition(-cand_scores, k - 1)[:k]
        if cf_sim is not None and w["collaborative"] > 0:
            cf_scores = np.where(allowed, cf_sim, -1.0)
            cand = np.union1d(cand, np.argpartition(-cf_scores, k - 1)[:k])
        cand = cand[allowed[cand]]

        # normalise relevance signals within the candidate pool
        c_norm = content[cand] / max(content[cand].max(), 1e-9)
        blended = w["content"] * c_norm + w["quality"] * self.quality[cand] + w["popularity"] * self.popularity[cand]
        cf_norm = None
        if cf_sim is not None:
            cf_norm = cf_sim[cand] / max(cf_sim[cand].max(), 1e-9)
            blended = blended + w["collaborative"] * cf_norm

        order = np.argsort(-blended)[:top_n]
        seed_genres = {g for r in seed_rows for g in self.movies.at[r, "genres"]}
        results = []
        for i in order:
            row = int(cand[i])
            rec = self.movie_record(row)
            rec.update(
                score=float(blended[i]),
                content_score=float(c_norm[i]),
                quality_score=float(self.quality[row]),
                popularity_score=float(self.popularity[row]),
                collaborative_score=None if cf_norm is None else float(cf_norm[i]),
                shared_genres=[g for g in rec["genres"] if g in seed_genres],
            )
            results.append(rec)
        return results, w

    # ---- public API -------------------------------------------------------------
    def recommend_similar(self, movie_id: int, top_n: int = 10, weights: dict | None = None,
                          filters: Filters | None = None):
        return self.recommend_for_profile([movie_id], top_n, weights, filters)

    def recommend_for_profile(self, movie_ids: list[int], top_n: int = 10, weights: dict | None = None,
                              filters: Filters | None = None):
        rows = [int(self.id_to_row[i]) for i in dict.fromkeys(movie_ids) if self.has_movie(i)]
        if not rows:
            raise KeyError("None of the given movie ids exist in the dataset.")
        return self._recommend_from_rows(rows, top_n, weights, filters)

    def top_rated(self, top_n: int = 10, filters: Filters | None = None) -> list[dict]:
        """Cold-start fallback: best movies by weighted rating (popularity-blended)."""
        filters = filters or Filters(min_votes=100)
        allowed = self._allowed_mask(filters)
        score = np.where(allowed, 0.8 * self.quality + 0.2 * self.popularity, -1.0)
        top = np.argsort(-score)[:top_n]
        out = []
        for row in top:
            if score[row] < 0:
                break
            rec = self.movie_record(int(row))
            rec.update(score=float(score[row]), quality_score=float(self.quality[row]),
                       popularity_score=float(self.popularity[row]),
                       content_score=None, collaborative_score=None, shared_genres=[])
            out.append(rec)
        return out


def _clean(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value) else value


# --------------------------------------------------------------------------- caching
def load_or_build_engine(settings) -> HybridRecommender:
    """Load cached artifacts if they match the source files, otherwise rebuild and cache."""
    from .data_loader import load_movies

    sources = [settings.data_path, settings.ratings_path, settings.links_path]
    signature = [(p.name, p.stat().st_size, int(p.stat().st_mtime)) if p.exists() else (p.name, 0, 0) for p in sources]
    signature.append(("include_adult", settings.include_adult))
    cache_file = Path(settings.artifact_dir) / "engine.joblib"

    if cache_file.exists():
        try:
            cached = joblib.load(cache_file)
            if cached.get("signature") == signature:
                logger.info("Loaded cached artifacts from %s", cache_file)
                return HybridRecommender(cached["movies"], cached["tfidf"], cached["cf"])
        except Exception:  # corrupt / incompatible cache -> rebuild
            logger.warning("Cache unreadable, rebuilding.", exc_info=True)

    logger.info("Building artifacts (first run takes ~30-60 s)...")
    movies = load_movies(settings.data_path, include_adult=settings.include_adult)
    tfidf = build_tfidf(movies)
    cf = build_cf_factors(movies, settings.ratings_path, settings.links_path)
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"signature": signature, "movies": movies, "tfidf": tfidf, "cf": cf}, cache_file)
    except OSError:
        logger.warning("Could not write cache file %s", cache_file, exc_info=True)
    return HybridRecommender(movies, tfidf, cf)
