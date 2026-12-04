"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    """Path from env var `name`, falling back to `default`."""
    return Path(os.getenv(name, str(default)))


@dataclass(frozen=True)
class Settings:
    # Required: the Kaggle "The Movies Dataset" movies_metadata.csv
    data_path: Path = field(
        default_factory=lambda: _env_path("DATA_PATH", PROJECT_ROOT / "data" / "movies_metadata.csv")
    )
    # Optional: enables the collaborative-filtering component of the hybrid model.
    # (ratings_small.csv + links_small.csv from the same Kaggle dataset.)
    ratings_path: Path = field(
        default_factory=lambda: _env_path("RATINGS_PATH", PROJECT_ROOT / "data" / "ratings_small.csv")
    )
    links_path: Path = field(
        default_factory=lambda: _env_path("LINKS_PATH", PROJECT_ROOT / "data" / "links_small.csv")
    )
    # Where the pre-computed TF-IDF matrix etc. are cached.
    artifact_dir: Path = field(
        default_factory=lambda: _env_path("ARTIFACT_DIR", PROJECT_ROOT / "artifacts")
    )
    include_adult: bool = field(default_factory=lambda: os.getenv("INCLUDE_ADULT", "false").lower() == "true")
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip())
    )


def get_settings() -> Settings:
    return Settings()
