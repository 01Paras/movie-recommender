"""Pre-compute the model so the API starts instantly.  Usage (from project root):

    python -m scripts.build_artifacts
"""
import logging
import time

from backend.app.config import get_settings
from backend.app.recommender import load_or_build_engine

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    start = time.time()
    engine = load_or_build_engine(get_settings())
    info = engine.info()
    print(f"Done in {time.time() - start:.1f}s: {info['n_movies']:,} movies, "
          f"collaborative signal {'ON' if info['collaborative_enabled'] else 'OFF'}.")
