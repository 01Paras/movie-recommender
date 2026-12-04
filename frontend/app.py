"""Streamlit UI. Run from the project root:  streamlit run frontend/app.py"""
from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
GRID_COLS = 5

st.set_page_config(page_title="Hybrid Movie Recommender", page_icon="🎬", layout="wide")


# ------------------------------------------------------------------ API helpers
def _request(method: str, path: str, **kwargs):
    resp = requests.request(method, f"{API_URL}{path}", timeout=60, **kwargs)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=600, show_spinner=False)
def api_info() -> dict:
    return _request("GET", "/info")


@st.cache_data(ttl=300, show_spinner=False)
def api_search(query: str) -> list[dict]:
    return _request("GET", "/movies/search", params={"q": query, "limit": 15})["results"]


def api_recommend(path: str, payload: dict) -> dict:
    return _request("POST", path, json=payload)


# ------------------------------------------------------------------ UI components
def movie_label(m: dict) -> str:
    year = m.get("year") or "—"
    return f"{m['title']} ({year})  ·  ★ {m['vote_average']:.1f}"


def render_cards(movies: list[dict], show_scores: bool = True) -> None:
    if not movies:
        st.info("No movies match these filters. Try relaxing them in the sidebar.")
        return
    for start in range(0, len(movies), GRID_COLS):
        cols = st.columns(GRID_COLS)
        for col, m in zip(cols, movies[start:start + GRID_COLS]):
            with col:
                if m.get("poster_url"):
                    st.image(m["poster_url"], use_container_width=True)
                else:
                    st.markdown("🎞️ *No poster*")
                st.markdown(f"**{m['title']}**")
                st.caption(f"{m.get('year') or '—'} · ★ {m['vote_average']:.1f} ({m['vote_count']:,} votes)")
                if m.get("genres"):
                    st.caption(" · ".join(m["genres"][:3]))
                if show_scores and m.get("score") is not None:
                    st.progress(min(max(m["score"], 0.0), 1.0), text=f"Match {m['score'] * 100:.0f}%")
                    parts = []
                    if m.get("content_score") is not None:
                        parts.append(f"content {m['content_score']:.2f}")
                    if m.get("collaborative_score") is not None:
                        parts.append(f"collab {m['collaborative_score']:.2f}")
                    parts.append(f"quality {m['quality_score']:.2f}")
                    parts.append(f"popularity {m['popularity_score']:.2f}")
                    st.caption(" · ".join(parts))
                    if m.get("shared_genres"):
                        st.caption("Shared genres: " + ", ".join(m["shared_genres"]))
                with st.expander("Overview"):
                    st.write(m.get("overview") or "No overview available.")


def movie_picker(key: str, label: str = "Search a movie title") -> dict | None:
    """Text search -> selectbox. Returns the selected movie dict or None."""
    query = st.text_input(label, key=f"{key}_query", placeholder="e.g. Inception, The Matrix, Toy Story")
    if len(query.strip()) < 2:
        return None
    try:
        results = api_search(query.strip())
    except requests.RequestException as exc:
        st.error(f"Search failed: {exc}")
        return None
    if not results:
        st.warning("No movie found with that title.")
        return None
    idx = st.selectbox(
        "Pick the exact movie", options=list(range(len(results))),
        format_func=lambda i: movie_label(results[i]), key=f"{key}_select",
    )
    return results[idx]


# ------------------------------------------------------------------ bootstrap
try:
    info = api_info()
except requests.RequestException:
    st.title("🎬 Hybrid Movie Recommender")
    st.error(
        f"Cannot reach the API at **{API_URL}**. Start it first:\n\n"
        "`uvicorn backend.app.main:app --reload`  (the first start builds the model, ~30 s)"
    )
    st.stop()

if "profile" not in st.session_state:
    st.session_state.profile = {}  # movie_id -> movie dict

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    top_n = st.slider("Number of recommendations", 5, 30, 10, step=5)

    st.subheader("Hybrid weights")
    st.caption("How much each signal counts. They are normalised automatically.")
    defaults = info["default_weights"]
    w_content = st.slider("Content similarity", 0.0, 1.0, float(defaults["content"]), 0.05)
    w_quality = st.slider("Quality (weighted rating)", 0.0, 1.0, float(defaults["quality"]), 0.05)
    w_pop = st.slider("Popularity", 0.0, 1.0, float(defaults["popularity"]), 0.05)
    if info["collaborative_enabled"]:
        w_collab = st.slider("Collaborative (user ratings)", 0.0, 1.0, float(defaults["collaborative"]), 0.05)
    else:
        w_collab = 0.0
        st.caption("Collaborative signal is off (no ratings file loaded).")

    st.subheader("Filters")
    genres = st.multiselect("Genres (any of)", info["genres"])
    year_min, year_max = st.slider("Release year", info["year_min"], info["year_max"], (1970, info["year_max"]))
    min_votes = st.slider("Minimum votes", 0, 2000, 50, step=10,
                          help="Hides obscure titles with very few ratings.")
    languages = st.multiselect("Original language", info["languages"])

    st.divider()
    st.caption(f"{info['n_movies']:,} movies · API: {API_URL}")

weights = {"content": w_content, "quality": w_quality, "popularity": w_pop, "collaborative": w_collab}
filters = {"genres": genres, "year_min": year_min, "year_max": year_max,
           "min_votes": min_votes, "languages": languages}

# ------------------------------------------------------------------ main
st.title("🎬 Hybrid Movie Recommender")
st.caption("Blends content similarity, rating quality and popularity"
           + (", plus collaborative filtering." if info["collaborative_enabled"] else "."))

tab_similar, tab_profile, tab_top = st.tabs(["🎯 Similar to a movie", "🧑 My taste profile", "🏆 Top rated"])

# ---- tab 1: similar -------------------------------------------------------------
with tab_similar:
    seed = movie_picker("similar")
    if seed and st.button("Recommend similar movies", type="primary", key="go_similar"):
        try:
            with st.spinner("Finding similar movies..."):
                data = api_recommend("/recommend/similar", {
                    "movie_id": seed["id"], "top_n": top_n, "weights": weights, "filters": filters,
                })
            st.subheader(f"Because you liked *{seed['title']}*")
            render_cards(data["recommendations"])
        except requests.HTTPError as exc:
            st.error(f"API error: {exc.response.text}")
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")

# ---- tab 2: profile -------------------------------------------------------------
with tab_profile:
    st.write("Add several movies you like — recommendations match their combined taste.")
    pick = movie_picker("profile", "Search a movie to add")
    if pick and st.button("➕ Add to my list", key="add_profile"):
        st.session_state.profile[pick["id"]] = pick

    if st.session_state.profile:
        st.markdown("**My list**")
        for mid, m in list(st.session_state.profile.items()):
            c1, c2 = st.columns([6, 1])
            c1.write(movie_label(m))
            if c2.button("✖", key=f"rm_{mid}", help="Remove"):
                del st.session_state.profile[mid]
                st.rerun()

        if st.button("Get my recommendations", type="primary", key="go_profile"):
            try:
                with st.spinner("Analysing your taste..."):
                    data = api_recommend("/recommend/profile", {
                        "liked_movie_ids": list(st.session_state.profile.keys()),
                        "top_n": top_n, "weights": weights, "filters": filters,
                    })
                st.subheader("Recommended for you")
                render_cards(data["recommendations"])
            except requests.HTTPError as exc:
                st.error(f"API error: {exc.response.text}")
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}")
    else:
        st.info("Your list is empty.")

# ---- tab 3: top rated -----------------------------------------------------------
with tab_top:
    st.write("Best-rated movies by weighted rating (uses the sidebar filters).")
    if st.button("Show top rated", key="go_top"):
        try:
            data = api_recommend("/recommend/top-rated", {
                "top_n": top_n, "filters": {**filters, "min_votes": max(min_votes, 100)},
            })
            render_cards(data["recommendations"], show_scores=False)
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
