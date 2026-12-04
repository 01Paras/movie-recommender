"""Builds a tiny dataset in the exact schema of Kaggle's movies_metadata.csv (incl. its quirks)."""
from __future__ import annotations

import csv
import random
from pathlib import Path

COLUMNS = [
    "adult", "belongs_to_collection", "budget", "genres", "homepage", "id", "imdb_id", "original_language",
    "original_title", "overview", "popularity", "poster_path", "production_companies", "production_countries",
    "release_date", "revenue", "runtime", "spoken_languages", "status", "tagline", "title", "video",
    "vote_average", "vote_count",
]

THEMES = {
    "scifi": ("Science Fiction", "space alien starship galaxy robot future planet laser"),
    "romance": ("Romance", "love wedding heart romance couple kiss marriage passion"),
    "animation": ("Animation", "toys animated talking animals family friendly cartoon puppets"),
}
SCIFI_IDS = range(1, 21)
ROMANCE_IDS = range(21, 41)
ANIMATION_IDS = range(41, 61)


def _row(**kw) -> dict:
    base = {c: "" for c in COLUMNS}
    base.update(adult="False", status="Released", original_language="en", video="False",
                budget="0", revenue="0", runtime="100.0")
    base.update(kw)
    return base


def build_movies_csv(path: Path) -> Path:
    rng = random.Random(7)
    rows = []
    for theme_idx, (theme, (genre, vocab)) in enumerate(THEMES.items()):
        words = vocab.split()
        for n in range(20):
            mid = theme_idx * 20 + n + 1
            overview = " ".join(rng.sample(words, 5)) + " story"
            rows.append(_row(
                id=str(mid), title=f"{theme.title()} Movie {n + 1:02d}", overview=overview,
                genres=str([{"id": 1, "name": genre}]),
                release_date=f"{1980 + theme_idx * 10 + n % 10}-05-01",
                popularity=str(round(rng.uniform(1, 30), 3)),
                vote_average=str(round(rng.uniform(4, 9), 1)), vote_count=str(rng.randint(30, 3000)),
                poster_path="/abc.jpg", imdb_id=f"tt{mid:07d}",
            ))
    # --- the quirks the loader must handle ---
    rows.append(_row(id="1997-08-20", title="", overview=" - Written by Someone"))                # malformed row
    rows.append(_row(id="900", title="Adult Film", adult="True", overview="space love", vote_count="100",
                     vote_average="5", popularity="3", genres=str([{"id": 1, "name": "Romance"}])))
    rows.append(_row(id="901", title="Rumored Film", status="Rumored", overview="space", vote_count="0",
                     vote_average="0", popularity="0", genres=str([{"id": 1, "name": "Science Fiction"}])))
    dup = dict(rows[0]); dup["vote_count"] = "1"                                                   # duplicate id 1
    rows.append(dup)

    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def build_ratings(ratings_path: Path, links_path: Path) -> None:
    """Users 1-30 love sci-fi & dislike romance; users 31-60 the opposite. Animation is neutral/rare.
    Movie 20 (a sci-fi title) is deliberately left unrated -> has no collaborative vector."""
    rng = random.Random(3)
    with Path(ratings_path).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        for user in range(1, 61):
            likes, dislikes = (SCIFI_IDS, ROMANCE_IDS) if user <= 30 else (ROMANCE_IDS, SCIFI_IDS)
            for mid in likes:
                if mid != 20 and rng.random() < 0.8:
                    w.writerow([user, mid + 1000, rng.choice([4.5, 5.0]), 0])
            for mid in dislikes:
                if mid != 20 and rng.random() < 0.8:
                    w.writerow([user, mid + 1000, rng.choice([1.0, 1.5]), 0])
    with Path(links_path).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["movieId", "imdbId", "tmdbId"])
        for mid in range(1, 61):
            w.writerow([mid + 1000, mid, mid])
