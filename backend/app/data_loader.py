"""Load and clean `movies_metadata.csv` (Kaggle: The Movies Dataset).

Known quirks of this file that are handled here:
  * 3 rows are malformed (columns shifted, `id` holds a date) -> dropped.
  * Numeric columns (`id`, `budget`, `popularity`) are stored as text.
  * `genres`, `production_companies`, `belongs_to_collection` are Python-literal
    strings (single quotes), not JSON -> parsed with `ast.literal_eval`.
  * Duplicate ids exist -> the row with the most votes is kept.
  * Rumoured / planned / in-production titles have no ratings -> dropped.
"""
from __future__ import annotations

import ast
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

POSTER_BASE_URL = "https://image.tmdb.org/t/p/w342"

USE_COLUMNS = [
    "adult", "belongs_to_collection", "genres", "id", "imdb_id", "original_language",
    "overview", "popularity", "poster_path", "production_companies", "release_date",
    "runtime", "status", "tagline", "title", "vote_average", "vote_count",
]


def _parse_list_of_names(value) -> list[str]:
    """Turn a stringified list of dicts into a list of their 'name' values."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        items = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(items, list):
        return []
    return [i["name"] for i in items if isinstance(i, dict) and i.get("name")]


def _parse_collection_name(value) -> str:
    """Extract the 'name' from a stringified collection dict."""
    if not isinstance(value, str) or not value.strip():
        return ""
    try:
        item = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return ""
    return item.get("name", "") if isinstance(item, dict) else ""


def load_movies(path: str | Path, include_adult: bool = False) -> pd.DataFrame:
    """Return a clean, de-duplicated movie DataFrame with a fresh 0..n-1 index."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download 'movies_metadata.csv' from "
            "https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset and place it in the data/ folder."
        )

    raw = pd.read_csv(path, usecols=USE_COLUMNS, dtype=str, low_memory=False)
    n_raw = len(raw)

    # --- numeric coercion; malformed rows become NaN here and are dropped ---------------
    df = raw.copy()
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    for col in ("popularity", "vote_average", "vote_count", "runtime"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["id", "title", "vote_average", "vote_count", "popularity"])
    df["id"] = df["id"].astype("int64")

    # --- keep only real, released films -------------------------------------------------
    df = df[df["status"] == "Released"]
    if not include_adult:
        df = df[df["adult"].astype(str).str.lower() != "true"]

    # --- de-duplicate: keep the most-voted record per id ---------------------------------
    df = df.sort_values("vote_count", ascending=False).drop_duplicates("id", keep="first")

    # --- text / list columns ------------------------------------------------------------
    df["title"] = df["title"].str.strip()
    df["overview"] = df["overview"].fillna("").str.strip()
    df["tagline"] = df["tagline"].fillna("").str.strip()
    df["genres"] = df["genres"].map(_parse_list_of_names)
    df["companies"] = df["production_companies"].map(_parse_list_of_names).map(lambda x: x[:3])
    df["collection"] = df["belongs_to_collection"].map(_parse_collection_name)
    df["language"] = df["original_language"].fillna("")

    # --- dates --------------------------------------------------------------------------
    release = pd.to_datetime(df["release_date"], errors="coerce")
    df["year"] = release.dt.year.astype("Int64")

    # --- poster URL ---------------------------------------------------------------------
    df["poster_url"] = np.where(
        df["poster_path"].notna() & (df["poster_path"].str.len() > 1),
        POSTER_BASE_URL + df["poster_path"].fillna(""),
        None,
    )

    # --- drop rows with nothing to build content features from ---------------------------
    has_content = (df["overview"] != "") | (df["genres"].map(len) > 0)
    df = df[has_content]

    cols = [
        "id", "imdb_id", "title", "year", "genres", "overview", "tagline", "collection",
        "companies", "language", "runtime", "vote_average", "vote_count", "popularity", "poster_url",
    ]
    df = df[cols].reset_index(drop=True)
    logger.info("Loaded %d movies (from %d raw rows)", len(df), n_raw)
    return df
