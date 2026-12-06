"""MoodTune - Hybrid Music Recommendation System (Streamlit Application).

Run from the project root using:
    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import html
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import pandas as pd
import streamlit as st

from src.models import MoodTuneRecommender
from src.preprocess import (
    CLEANED_DATA_PATH,
    DatasetNotFoundError,
    DatasetValidationError,
    KAGGLE_DATASET_URL,
    PROJECT_ROOT,
    RAW_DATA_PATH,
)

RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_PATH = RESULTS_DIR / "metrics.csv"

MOOD_OPTIONS = {
    "Happy": {
        "label": "😊 Happy",
        "emoji": "😊",
        "description": "Upbeat, bright, and feel-good tracks with high valence and energy.",
        "accent": "#F59E0B",
    },
    "Energetic": {
        "label": "⚡ Energetic",
        "emoji": "⚡",
        "description": "High-tempo, danceable songs built for workouts and parties.",
        "accent": "#EC4899",
    },
    "Chill": {
        "label": "🌙 Chill",
        "emoji": "🌙",
        "description": "Relaxed, acoustic-leaning tracks with softer energy.",
        "accent": "#06B6D4",
    },
    "Sad": {
        "label": "💙 Sad",
        "emoji": "💙",
        "description": "Emotional, mellow songs with lower valence and calmer energy.",
        "accent": "#6366F1",
    },
}

EDA_CHARTS = [
    (
        "1. Genre Distribution (Top 15 Genres)",
        RESULTS_DIR / "genre_distribution.png",
        "Shows the 15 most frequent music genres in the cleaned dataset.",
    ),
    (
        "2. Popularity Distribution",
        RESULTS_DIR / "popularity_distribution.png",
        "Displays the distribution of Spotify popularity scores (0–100).",
    ),
    (
        "3. Audio Feature Distributions",
        RESULTS_DIR / "audio_feature_distribution.png",
        "Compares distributions for danceability, energy, valence, tempo, and acousticness.",
    ),
    (
        "4. Correlation Heatmap",
        RESULTS_DIR / "correlation_heatmap.png",
        "Shows linear correlations across numerical audio features and popularity.",
    ),
    (
        "5. K-Means Mood Clusters (PCA 2D Projection)",
        RESULTS_DIR / "mood_clusters.png",
        "Visualizes the 4 K-Means mood clusters reduced to 2 dimensions via PCA.",
    ),
]


def inject_custom_css() -> None:
    """Apply a clean, dark purple/violet/blue theme with modern song cards."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #1B1438 0%, #0B0F19 48%, #090D16 100%);
            color: #F8FAFC;
        }
        .hero-box {
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.22), rgba(59, 130, 246, 0.14));
            border: 1px solid rgba(139, 92, 246, 0.35);
            border-radius: 16px;
            padding: 1.4rem 1.7rem;
            margin-bottom: 1.25rem;
        }
        .hero-title {
            font-size: 2.15rem;
            font-weight: 800;
            margin: 0;
            background: linear-gradient(90deg, #C4B5FD, #93C5FD);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-tagline {
            color: #CBD5E1;
            font-size: 1.02rem;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        .song-card {
            background: rgba(19, 26, 42, 0.9);
            border: 1px solid rgba(139, 92, 246, 0.25);
            border-radius: 14px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.65rem;
        }
        .song-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-bottom: 0.2rem;
        }
        .song-artist {
            font-size: 0.92rem;
            color: #CBD5E1;
            margin-bottom: 0.55rem;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.65rem;
        }
        .badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(99, 102, 241, 0.2);
            border: 1px solid rgba(139, 92, 246, 0.35);
            color: #E2E8F0;
        }
        .badge-accent {
            background: rgba(59, 130, 246, 0.2);
            border-color: rgba(96, 165, 250, 0.4);
            color: #BFDBFE;
        }
        .spotify-link {
            display: inline-block;
            color: #C4B5FD !important;
            text-decoration: none;
            font-size: 0.86rem;
            font-weight: 600;
        }
        .spotify-link:hover {
            color: #93C5FD !important;
            text-decoration: underline;
        }
        .workflow-box {
            background: rgba(30, 41, 59, 0.65);
            border: 1px solid rgba(99, 102, 241, 0.35);
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            text-align: center;
            font-weight: 600;
            color: #E2E8F0;
            margin: 0.75rem 0 1rem 0;
        }
        .feedback-footer {
            background: rgba(19, 26, 42, 0.85);
            border: 1px solid rgba(139, 92, 246, 0.25);
            border-radius: 12px;
            padding: 0.9rem 1.2rem;
            margin-top: 1.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    """Initialize session state keys for feedback and UI selection."""
    if "likes" not in st.session_state:
        st.session_state["likes"] = 0
    if "dislikes" not in st.session_state:
        st.session_state["dislikes"] = 0
    if "card_votes" not in st.session_state:
        st.session_state["card_votes"] = {}
    if "selected_mood" not in st.session_state:
        st.session_state["selected_mood"] = "Happy"


@st.cache_resource(show_spinner="Loading MoodTune recommendation models...")
def load_recommender_cached(data_path_str: str, file_mtime: float) -> MoodTuneRecommender:
    """Load and cache the MoodTuneRecommender (dataset + K-Means model)."""
    _ = file_mtime  # Invalidates cache automatically when cleaned.csv is regenerated
    return MoodTuneRecommender.from_csv(data_path=Path(data_path_str))


@st.cache_data(show_spinner=False)
def get_available_songs(data_path_str: str, file_mtime: float) -> list[str]:
    """Return sorted unique track names from the cached recommender."""
    rec = load_recommender_cached(data_path_str, file_mtime)
    return sorted(rec.df["track_name"].astype(str).unique().tolist())


@st.cache_data(show_spinner=False)
def load_metrics_cached(metrics_path_str: str, file_mtime: float) -> pd.DataFrame:
    """Load evaluation metrics CSV with Streamlit data caching."""
    _ = file_mtime
    return pd.read_csv(metrics_path_str)


def get_recommender_safe() -> tuple[Optional[MoodTuneRecommender], Optional[str]]:
    """Safely load the recommender and return a friendly message if unavailable."""
    if not CLEANED_DATA_PATH.exists():
        if RAW_DATA_PATH.exists():
            return None, (
                "Cleaned dataset `data/cleaned.csv` was not found, although "
                "`data/spotify_tracks.csv` exists. Please run `python -m src.preprocess` "
                "first and refresh this page."
            )
        return None, (
            "Dataset not found. Download the Spotify Tracks dataset from "
            f"[Kaggle]({KAGGLE_DATASET_URL}), save it as `data/spotify_tracks.csv`, "
            "and run `python -m src.preprocess`."
        )

    try:
        mtime = CLEANED_DATA_PATH.stat().st_mtime
        rec = load_recommender_cached(str(CLEANED_DATA_PATH), mtime)
        return rec, None
    except (DatasetNotFoundError, DatasetValidationError, Exception) as exc:
        return None, f"Could not load the recommendation engine: {exc}"


def build_spotify_search_url(song_name: str) -> str:
    """Create a Spotify search URL for the given track name."""
    return f"https://open.spotify.com/search/{quote(str(song_name))}"


def record_vote(vote_id: str, vote_type: str) -> None:
    """Update session-only Like/Dislike totals without double-counting."""
    previous = st.session_state["card_votes"].get(vote_id)
    if previous == vote_type:
        return
    if previous == "like":
        st.session_state["likes"] = max(0, st.session_state["likes"] - 1)
    elif previous == "dislike":
        st.session_state["dislikes"] = max(0, st.session_state["dislikes"] - 1)

    st.session_state["card_votes"][vote_id] = vote_type
    if vote_type == "like":
        st.session_state["likes"] += 1
    else:
        st.session_state["dislikes"] += 1


def render_song_card(
    row: pd.Series,
    card_index: int,
    section_prefix: str,
    show_similarity: bool = False,
    show_final_score: bool = False,
) -> None:
    """Render a recommendation card with metadata, Spotify link, and Like/Dislike buttons."""
    track_name = str(row["track_name"])
    artists = str(row["artists"])
    genre = str(row["track_genre"])
    popularity = int(round(float(row["popularity"])))
    spotify_url = build_spotify_search_url(track_name)

    badges = [
        f'<span class="badge">Genre: {html.escape(genre)}</span>',
        f'<span class="badge badge-accent">Popularity: {popularity}/100</span>',
    ]
    if show_similarity and "similarity_score" in row:
        badges.append(
            f'<span class="badge">Similarity: {float(row["similarity_score"]):.3f}</span>'
        )
    if show_final_score and "final_score" in row:
        badges.append(
            f'<span class="badge badge-accent">Hybrid Score: {float(row["final_score"]):.3f}</span>'
        )

    st.markdown(
        f"""
        <div class="song-card">
            <div class="song-title">{card_index + 1}. {html.escape(track_name)}</div>
            <div class="song-artist">by {html.escape(artists)}</div>
            <div class="badge-row">{"".join(badges)}</div>
            <a class="spotify-link" href="{spotify_url}" target="_blank" rel="noopener noreferrer">
                Search on Spotify ↗
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Deterministic unique key per card in section
    raw_sig = f"{section_prefix}|{card_index}|{track_name}|{artists}"
    uid = hashlib.md5(raw_sig.encode("utf-8")).hexdigest()[:10]
    vote_id = f"{section_prefix}_{uid}"
    current_vote = st.session_state["card_votes"].get(vote_id)

    btn_col1, btn_col2, _ = st.columns([1, 1, 4])
    with btn_col1:
        like_label = "👍 Liked" if current_vote == "like" else "👍 Like"
        if st.button(like_label, key=f"like_{vote_id}", use_container_width=True):
            record_vote(vote_id, "like")
            st.rerun()
    with btn_col2:
        dislike_label = "👎 Disliked" if current_vote == "dislike" else "👎 Dislike"
        if st.button(dislike_label, key=f"dislike_{vote_id}", use_container_width=True):
            record_vote(vote_id, "dislike")
            st.rerun()


def render_find_similar_section(recommender: Optional[MoodTuneRecommender], err: Optional[str]) -> None:
    """Section 1: Content-Based and Hybrid song similarity recommendations."""
    st.subheader("Find Similar Songs")
    if err or recommender is None:
        st.warning(err or "Recommendation engine unavailable.")
        return

    songs = get_available_songs(
        str(CLEANED_DATA_PATH), CLEANED_DATA_PATH.stat().st_mtime
    )
    if not songs:
        st.warning("No songs available in the cleaned dataset.")
        return

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_song = st.selectbox(
            "Select a song from the catalog",
            options=songs,
            index=0,
            help="Pick a seed song, or type a custom query below to test fuzzy matching.",
        )
    with col2:
        method = st.radio(
            "Recommendation Method",
            options=["Content-Based", "Hybrid"],
            horizontal=True,
        )

    custom_query = st.text_input(
        "Or type a song name directly (supports typo-tolerant RapidFuzz search)",
        value="",
        placeholder="e.g., Blinding Light",
    )

    ctrl_col1, ctrl_col2 = st.columns(2)
    with ctrl_col1:
        top_n = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)
    with ctrl_col2:
        alpha = 0.7
        if method == "Hybrid":
            alpha = st.slider(
                "Similarity weight (alpha)",
                min_value=0.0,
                max_value=1.0,
                value=0.7,
                step=0.05,
                help="final_score = alpha * cosine_similarity + (1 - alpha) * normalized_popularity",
            )

    query_song = custom_query.strip() if custom_query.strip() else selected_song

    if method == "Content-Based":
        results = recommender.recommend_by_song(query_song, n=top_n)
    else:
        results = recommender.recommend_hybrid(query_song, n=top_n, alpha=alpha)

    if isinstance(results, str):
        st.error(results)
        return

    if results.empty:
        st.info("No similar songs could be generated for this selection.")
        return

    if results.attrs.get("fuzzy_matched"):
        st.info(
            f"Exact match not found for `{query_song}`. "
            f"Showing recommendations for closest match: **{results.attrs.get('seed_song')}** "
            f"(fuzzy score: {results.attrs.get('match_score', 0):.0f}%)."
        )
    else:
        st.caption(
            f"Showing top {len(results)} {method.lower()} recommendations based on "
            f"**{results.attrs.get('seed_song', query_song)}**."
        )

    for idx, row in results.iterrows():
        render_song_card(
            row=row,
            card_index=int(idx),
            section_prefix=f"similar_{method.lower().replace('-', '_')}",
            show_similarity=True,
            show_final_score=(method == "Hybrid"),
        )


def render_pick_mood_section(recommender: Optional[MoodTuneRecommender], err: Optional[str]) -> None:
    """Section 2: K-Means mood-based playlist recommendations."""
    st.subheader("Pick Your Mood")
    if err or recommender is None:
        st.warning(err or "Recommendation engine unavailable.")
        return

    st.write("Choose a mood below to explore tracks grouped by K-Means (`k=4`) audio clustering:")

    mood_cols = st.columns(4)
    for col, mood_key in zip(mood_cols, MOOD_OPTIONS.keys()):
        meta = MOOD_OPTIONS[mood_key]
        is_selected = st.session_state["selected_mood"] == mood_key
        with col:
            btn_type = "primary" if is_selected else "secondary"
            if st.button(
                meta["label"],
                key=f"mood_btn_{mood_key}",
                type=btn_type,
                use_container_width=True,
            ):
                st.session_state["selected_mood"] = mood_key
                st.rerun()

    selected_mood = st.session_state["selected_mood"]
    st.caption(MOOD_OPTIONS[selected_mood]["description"])

    playlist_size = st.slider(
        "Playlist size",
        min_value=5,
        max_value=20,
        value=10,
        key="mood_playlist_size",
    )

    playlist = recommender.recommend_by_mood(selected_mood, n=playlist_size)
    if isinstance(playlist, str):
        st.error(playlist)
        return
    if playlist.empty:
        st.info("No tracks were found for this mood cluster.")
        return

    for idx, row in playlist.iterrows():
        render_song_card(
            row=row,
            card_index=int(idx),
            section_prefix=f"mood_{selected_mood.lower()}",
            show_similarity=False,
            show_final_score=False,
        )


def render_insights_section(recommender: Optional[MoodTuneRecommender]) -> None:
    """Section 3: Exploratory Data Analysis, evaluation metrics, and explanation."""
    st.subheader("Explore the Data")

    # Model Evaluation Metrics
    st.markdown("### Model Evaluation & Comparison")
    if METRICS_PATH.exists():
        try:
            metrics_df = load_metrics_cached(
                str(METRICS_PATH), METRICS_PATH.stat().st_mtime
            )
            purity_rows = metrics_df[metrics_df["metric_name"] == "Cluster Purity"]
            precision_rows = metrics_df[metrics_df["metric_name"] != "Cluster Purity"]

            if not purity_rows.empty:
                purity_val = float(purity_rows["score"].iloc[0])
                st.metric(
                    label="K-Means Mood Cluster Purity (Weighted Average)",
                    value=f"{purity_val:.4f}",
                )

            if not precision_rows.empty:
                st.dataframe(precision_rows, use_container_width=True, hide_index=True)
            else:
                st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.warning(f"Could not read `results/metrics.csv`: {exc}")
    else:
        st.info(
            "Evaluation metrics (`results/metrics.csv`) have not been generated yet. "
            "Run `python -m src.evaluate` after preprocessing the dataset."
        )

    comparison_chart = RESULTS_DIR / "model_comparison.png"
    if comparison_chart.exists():
        st.image(
            str(comparison_chart),
            caption="Model Comparison: Average Precision@10",
            use_container_width=True,
        )
    else:
        st.info(
            "Model comparison chart (`results/model_comparison.png`) not found. "
            "Run `python -m src.evaluate` to generate it."
        )

    if recommender is not None and not METRICS_PATH.exists():
        live_purity = recommender.compute_cluster_purity()
        st.metric(
            label="Live K-Means Mood Cluster Purity",
            value=f"{live_purity:.4f}",
        )

    # Exploratory Data Analysis Charts
    st.markdown("### Exploratory Data Analysis (EDA) Visuals")
    missing_charts = [title for title, path, _ in EDA_CHARTS if not path.exists()]
    if missing_charts:
        st.info(
            "Some EDA charts are missing from `results/`. "
            "Run `notebooks/eda.ipynb` after placing `data/spotify_tracks.csv` to generate all five visuals."
        )

    for title, chart_path, caption in EDA_CHARTS:
        if chart_path.exists():
            st.markdown(f"**{title}**")
            st.image(str(chart_path), caption=caption, use_container_width=True)

    # Beginner-Friendly Explanation
    st.markdown("### How MoodTune Works")
    st.markdown(
        """
        <div class="workflow-box">
            Spotify Dataset &rarr; Data Preprocessing &rarr; Feature Scaling &rarr; Recommendation Models &rarr; Recommended Songs
        </div>
        """,
        unsafe_allow_html=True,
    )

    exp_col1, exp_col2 = st.columns(2)
    with exp_col1:
        st.markdown(
            """
            **1. Content-Based Filtering**
            Every track is represented as a 9-dimensional vector of normalized audio features
            (`danceability`, `energy`, `valence`, `tempo`, `acousticness`, `instrumentalness`,
            `speechiness`, `liveness`, and `loudness`). MoodTune measures the angle between songs
            using **Cosine Similarity** and recommends the closest tracks. If a user makes a typo,
            **RapidFuzz** finds the closest matching song name.

            **2. K-Means Clustering (Mood Discovery)**
            MoodTune groups songs into `k = 4` clusters using `valence`, `energy`, `danceability`,
            `tempo`, and `acousticness`. Instead of assuming cluster numbers, it inspects the
            4 cluster centroids and maps them 1-to-1 to **Happy**, **Energetic**, **Chill**, and **Sad**.
            """
        )
    with exp_col2:
        st.markdown(
            """
            **3. Hybrid Recommendation**
            Pure audio similarity can sometimes suggest obscure tracks. The Hybrid model blends
            content similarity and normalized popularity:
            `final_score = alpha * cosine_similarity + (1 - alpha) * normalized_popularity`
            (with `alpha = 0.7` by default), balancing musical match with listener appeal.

            **4. Model Evaluation**
            We sample 50 random seed songs (`random_state = 42`) and measure **Precision@10**
            (the fraction of top-10 recommendations sharing the seed song's genre) across
            Content-Based, Popularity Baseline, and Hybrid models, plus **Cluster Purity** for K-Means.
            """
        )


def render_feedback_footer() -> None:
    """Render session-wide feedback summary at the bottom of the page."""
    likes = st.session_state["likes"]
    dislikes = st.session_state["dislikes"]
    total = likes + dislikes

    st.markdown('<div class="feedback-footer">', unsafe_allow_html=True)
    st.markdown("#### Session Feedback Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Likes", likes)
    col2.metric("Total Dislikes", dislikes)
    col3.metric("Total Ratings", total)
    st.caption(
        "Feedback is stored in your active browser session only. "
        "Note: Songs are linked to Spotify Search and are not streamed inside the app."
    )
    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    """Main entry point for the MoodTune Streamlit web application."""
    st.set_page_config(
        page_title="MoodTune – Hybrid Music Recommendation System",
        page_icon="🎵",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    init_session_state()

    st.markdown(
        """
        <div class="hero-box">
            <h1 class="hero-title">🎵 MoodTune</h1>
            <p class="hero-tagline">Discover your next favourite song, one mood at a time.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    recommender, load_error = get_recommender_safe()

    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio(
            "Go to",
            options=["Find Similar Songs", "Pick Your Mood", "Explore the Data"],
            label_visibility="collapsed",
        )
        st.divider()
        st.markdown("### Session Stats")
        st.write(f"👍 Likes: **{st.session_state['likes']}**")
        st.write(f"👎 Dislikes: **{st.session_state['dislikes']}**")
        if recommender is not None:
            st.caption(f"Catalog loaded: {len(recommender.df):,} tracks")
        else:
            st.caption("Catalog status: Dataset not loaded")

    if page == "Find Similar Songs":
        render_find_similar_section(recommender, load_error)
    elif page == "Pick Your Mood":
        render_pick_mood_section(recommender, load_error)
    else:
        render_insights_section(recommender)

    render_feedback_footer()


if __name__ == "__main__":
    main()
