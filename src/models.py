"""Recommendation models for MoodTune.

Implements:
1. Content-Based Filtering using Cosine Similarity on normalized audio features,
   with RapidFuzz fuzzy matching for approximate song queries.
2. Mood-Based Clustering using K-Means (k=4) with centroid-based optimal
   1-to-1 mapping to Happy, Energetic, Chill, and Sad.
3. Hybrid Recommendation combining cosine similarity and normalized popularity.
4. Popularity-Based Baseline used during model evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

from src.preprocess import (
    AUDIO_FEATURES,
    CLEANED_DATA_PATH,
    DatasetNotFoundError,
    DatasetValidationError,
    NORMALIZED_AUDIO_FEATURES,
)

MAX_SONGS = 20_000
RANDOM_STATE = 42
FUZZY_SCORE_CUTOFF = 65

MOOD_FEATURES: List[str] = [
    "valence",
    "energy",
    "danceability",
    "tempo",
    "acousticness",
]
NORMALIZED_MOOD_FEATURES: List[str] = [f"{col}_norm" for col in MOOD_FEATURES]
VALID_MOODS: List[str] = ["Happy", "Energetic", "Chill", "Sad"]

# In-memory cache keyed by resolved path and file modification time
_RECOMMENDER_CACHE: Dict[Tuple[Path, float], "MoodTuneRecommender"] = {}


def load_cleaned_dataset(
    data_path: Path = CLEANED_DATA_PATH,
    max_songs: int = MAX_SONGS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Load ``data/cleaned.csv`` and optionally sample up to ``max_songs`` rows."""
    if not data_path.exists():
        raise DatasetNotFoundError(
            f"Cleaned dataset not found at '{data_path}'. "
            "Run 'python -m src.preprocess' after placing the Kaggle CSV at "
            "'data/spotify_tracks.csv'."
        )

    try:
        df = pd.read_csv(data_path)
    except Exception as exc:
        raise DatasetValidationError(
            f"Could not load cleaned dataset '{data_path}': {exc}"
        ) from exc

    if df.empty:
        raise DatasetValidationError(f"Cleaned dataset '{data_path}' is empty.")

    required_cols = ["track_name", "artists", "track_genre", "popularity"] + AUDIO_FEATURES
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise DatasetValidationError(
            "Cleaned dataset is missing required columns: " + ", ".join(missing)
        )

    # Reproducible sampling if dataset exceeds memory-friendly cap
    if max_songs and len(df) > max_songs:
        df = df.sample(n=max_songs, random_state=random_state).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    # Ensure normalized audio feature columns exist (supports custom/external cleaned DataFrames)
    missing_norm = [col for col in NORMALIZED_AUDIO_FEATURES if col not in df.columns]
    if missing_norm:
        scaler = MinMaxScaler()
        scaled = np.clip(scaler.fit_transform(df[AUDIO_FEATURES]), 0.0, 1.0)
        for idx, norm_col in enumerate(NORMALIZED_AUDIO_FEATURES):
            df[norm_col] = scaled[:, idx]

    if "popularity_norm" not in df.columns:
        pop_min = float(df["popularity"].min())
        pop_max = float(df["popularity"].max())
        if pop_max > pop_min:
            df["popularity_norm"] = (df["popularity"] - pop_min) / (pop_max - pop_min)
        else:
            df["popularity_norm"] = 0.0

    return df


def _map_clusters_to_moods(centroids: np.ndarray) -> Dict[str, int]:
    """Map 4 K-Means cluster centroids to Happy, Energetic, Chill, and Sad.

    K-Means assigns arbitrary numeric cluster IDs (0..3) on every run. To label
    clusters reliably, we inspect each centroid's normalized feature values
    (order: valence, energy, danceability, tempo, acousticness) and score how
    strongly each cluster matches each mood profile:
      - Happy: high valence and relatively high energy.
      - Energetic: high energy, high danceability, and upbeat tempo.
      - Chill: lower energy, higher acousticness, and moderate valence.
      - Sad: low valence and relatively low energy.

    We then evaluate all 4! = 24 permutations to find the globally optimal
    one-to-one mapping so no two moods share the same cluster.
    """
    n_clusters = centroids.shape[0]
    if n_clusters != len(VALID_MOODS):
        raise ValueError(f"Expected {len(VALID_MOODS)} clusters, got {n_clusters}.")

    # Normalize each centroid column relative to the 4 centroids so every mood
    # differentiates clearly even when dataset averages are skewed.
    col_min = centroids.min(axis=0)
    col_range = np.where(
        (centroids.max(axis=0) - col_min) > 1e-9,
        centroids.max(axis=0) - col_min,
        1.0,
    )
    rel = (centroids - col_min) / col_range  # shape: (4, 5)

    # Feature indices in NORMALIZED_MOOD_FEATURES:
    # 0: valence, 1: energy, 2: danceability, 3: tempo, 4: acousticness
    mood_scores: Dict[str, np.ndarray] = {
        "Happy": 1.3 * rel[:, 0] + 0.8 * rel[:, 1] + 0.3 * rel[:, 2] - 0.3 * rel[:, 4],
        "Energetic": 1.2 * rel[:, 1] + 1.0 * rel[:, 2] + 0.4 * rel[:, 3] - 0.5 * rel[:, 4],
        "Chill": 1.2 * rel[:, 4] + 0.7 * (1.0 - rel[:, 1]) + 0.4 * (1.0 - np.abs(rel[:, 0] - 0.5)),
        "Sad": 1.3 * (1.0 - rel[:, 0]) + 0.9 * (1.0 - rel[:, 1]) - 0.3 * rel[:, 2],
    }

    best_assignment: Optional[Dict[str, int]] = None
    best_total_score = -np.inf

    for perm in itertools.permutations(range(n_clusters)):
        total_score = sum(
            float(mood_scores[mood][cluster_id])
            for mood, cluster_id in zip(VALID_MOODS, perm)
        )
        if total_score > best_total_score:
            best_total_score = total_score
            best_assignment = dict(zip(VALID_MOODS, perm))

    assert best_assignment is not None
    return best_assignment


@dataclass
class SongMatchResult:
    """Result of resolving a user-provided song name against the catalog."""

    found: bool
    index: Optional[int]
    matched_name: Optional[str]
    score: float
    is_exact: bool


class MoodTuneRecommender:
    """Encapsulates the dataset, feature matrices, and trained K-Means model."""

    def __init__(self, df: pd.DataFrame, random_state: int = RANDOM_STATE) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.random_state = random_state

        # Pre-extract feature matrices as contiguous float arrays for fast math
        self.audio_matrix = self.df[NORMALIZED_AUDIO_FEATURES].to_numpy(dtype=np.float64)
        self.mood_matrix = self.df[NORMALIZED_MOOD_FEATURES].to_numpy(dtype=np.float64)
        self.popularity_norm = self.df["popularity_norm"].to_numpy(dtype=np.float64)

        # Lookup map for fast case-insensitive exact song matching
        self.track_names: List[str] = self.df["track_name"].astype(str).tolist()
        self._exact_lookup: Dict[str, int] = {}
        for idx, name in enumerate(self.track_names):
            key = name.strip().lower()
            if key not in self._exact_lookup:
                self._exact_lookup[key] = idx

        # Train K-Means mood clustering model (k=4) once
        if len(self.df) >= len(VALID_MOODS):
            self.kmeans = KMeans(
                n_clusters=len(VALID_MOODS),
                random_state=self.random_state,
                n_init=10,
            )
            self.cluster_labels = self.kmeans.fit_predict(self.mood_matrix)
            self.df["mood_cluster"] = self.cluster_labels
            self.mood_to_cluster = _map_clusters_to_moods(self.kmeans.cluster_centers_)
            self.cluster_to_mood = {
                cluster_id: mood for mood, cluster_id in self.mood_to_cluster.items()
            }
            self.df["mood_label"] = self.df["mood_cluster"].map(self.cluster_to_mood)
        else:
            # Graceful fallback for tiny test DataFrames with fewer than 4 songs
            self.kmeans = None
            self.cluster_labels = np.zeros(len(self.df), dtype=int)
            self.df["mood_cluster"] = self.cluster_labels
            self.mood_to_cluster = {mood: 0 for mood in VALID_MOODS}
            self.cluster_to_mood = {0: "Happy"}
            self.df["mood_label"] = "Happy"

    @classmethod
    def from_csv(
        cls,
        data_path: Path = CLEANED_DATA_PATH,
        max_songs: int = MAX_SONGS,
        random_state: int = RANDOM_STATE,
    ) -> "MoodTuneRecommender":
        """Build a recommender instance directly from ``data/cleaned.csv``."""
        df = load_cleaned_dataset(
            data_path=data_path,
            max_songs=max_songs,
            random_state=random_state,
        )
        return cls(df=df, random_state=random_state)

    def resolve_song(
        self,
        song_name: str,
        score_cutoff: int = FUZZY_SCORE_CUTOFF,
    ) -> SongMatchResult:
        """Find a song by exact match or RapidFuzz fuzzy matching."""
        if not isinstance(song_name, str) or not song_name.strip():
            return SongMatchResult(
                found=False,
                index=None,
                matched_name=None,
                score=0.0,
                is_exact=False,
            )

        query = song_name.strip()
        lower_query = query.lower()

        if lower_query in self._exact_lookup:
            idx = self._exact_lookup[lower_query]
            return SongMatchResult(
                found=True,
                index=idx,
                matched_name=self.track_names[idx],
                score=100.0,
                is_exact=True,
            )

        # Fuzzy match against available track names
        match = process.extractOne(
            query,
            self.track_names,
            scorer=fuzz.WRatio,
            score_cutoff=score_cutoff,
        )
        if match is None:
            return SongMatchResult(
                found=False,
                index=None,
                matched_name=None,
                score=0.0,
                is_exact=False,
            )

        matched_name, score, idx = match
        return SongMatchResult(
            found=True,
            index=int(idx),
            matched_name=str(matched_name),
            score=float(score),
            is_exact=False,
        )

    def _compute_cosine_similarities(self, seed_idx: int) -> np.ndarray:
        """Compute cosine similarity between a seed song and all catalog songs."""
        seed_vector = self.audio_matrix[seed_idx : seed_idx + 1]
        return cosine_similarity(seed_vector, self.audio_matrix).ravel()

    def recommend_by_song(
        self,
        song_name: str,
        n: int = 10,
    ) -> Union[pd.DataFrame, str]:
        """Recommend top-N songs using content-based cosine similarity."""
        if n <= 0:
            return "Please request at least 1 recommendation."

        match = self.resolve_song(song_name)
        if not match.found or match.index is None:
            return (
                f"Song '{song_name}' was not found in the dataset, and no reliable "
                "close match was found. Please check the spelling or choose a song "
                "from the dropdown."
            )

        seed_idx = match.index
        similarities = self._compute_cosine_similarities(seed_idx)

        # Exclude the seed song itself
        similarities[seed_idx] = -np.inf
        top_count = min(n, len(self.df) - 1)
        if top_count <= 0:
            return "Not enough songs in the dataset to generate recommendations."

        top_indices = np.argsort(similarities)[::-1][:top_count]

        result = self.df.loc[
            top_indices,
            ["track_name", "artists", "track_genre", "popularity"],
        ].copy()
        result["similarity_score"] = np.round(similarities[top_indices], 4)
        result = result.reset_index(drop=True)

        # Store match metadata so the UI can notify the user about fuzzy suggestions
        result.attrs["seed_song"] = match.matched_name
        result.attrs["fuzzy_matched"] = not match.is_exact
        result.attrs["match_score"] = match.score
        return result

    def recommend_hybrid(
        self,
        song_name: str,
        n: int = 10,
        alpha: float = 0.7,
    ) -> Union[pd.DataFrame, str]:
        """Recommend top-N songs combining cosine similarity and popularity."""
        if n <= 0:
            return "Please request at least 1 recommendation."
        if not 0.0 <= alpha <= 1.0:
            return "Alpha must be between 0.0 and 1.0."

        match = self.resolve_song(song_name)
        if not match.found or match.index is None:
            return (
                f"Song '{song_name}' was not found in the dataset, and no reliable "
                "close match was found. Please check the spelling or choose a song "
                "from the dropdown."
            )

        seed_idx = match.index
        similarities = self._compute_cosine_similarities(seed_idx)
        hybrid_scores = alpha * similarities + (1.0 - alpha) * self.popularity_norm

        # Exclude the seed song itself
        hybrid_scores[seed_idx] = -np.inf
        top_count = min(n, len(self.df) - 1)
        if top_count <= 0:
            return "Not enough songs in the dataset to generate recommendations."

        top_indices = np.argsort(hybrid_scores)[::-1][:top_count]

        result = self.df.loc[
            top_indices,
            ["track_name", "artists", "track_genre", "popularity"],
        ].copy()
        result["similarity_score"] = np.round(similarities[top_indices], 4)
        result["final_score"] = np.round(hybrid_scores[top_indices], 4)
        result = result.reset_index(drop=True)

        result.attrs["seed_song"] = match.matched_name
        result.attrs["fuzzy_matched"] = not match.is_exact
        result.attrs["match_score"] = match.score
        return result

    def recommend_by_mood(
        self,
        mood: str,
        n: int = 10,
    ) -> Union[pd.DataFrame, str]:
        """Return a playlist of songs from the K-Means cluster matching ``mood``."""
        if n <= 0:
            return "Please request at least 1 song for the mood playlist."
        if not isinstance(mood, str) or not mood.strip():
            return f"Please select a valid mood from: {', '.join(VALID_MOODS)}."

        # Support labels like "😊 Happy" as well as "happy" or "Happy"
        cleaned_mood = mood.strip().split()[-1].capitalize()
        if cleaned_mood not in VALID_MOODS:
            return (
                f"Mood '{mood}' is not recognized. "
                f"Please choose one of: {', '.join(VALID_MOODS)}."
            )

        target_cluster = self.mood_to_cluster[cleaned_mood]
        cluster_mask = self.df["mood_cluster"] == target_cluster
        cluster_indices = np.where(cluster_mask)[0]

        if len(cluster_indices) == 0:
            return f"No songs were assigned to the '{cleaned_mood}' mood cluster."

        # Rank songs inside the mood cluster by centroid proximity and popularity
        if self.kmeans is not None:
            centroid = self.kmeans.cluster_centers_[target_cluster : target_cluster + 1]
            cluster_vectors = self.mood_matrix[cluster_indices]
            distances = np.linalg.norm(cluster_vectors - centroid, axis=1)
            max_dist = float(distances.max()) if len(distances) > 0 else 1.0
            proximity = 1.0 - (distances / max_dist if max_dist > 0 else 0.0)
            mood_rank_score = 0.5 * proximity + 0.5 * self.popularity_norm[cluster_indices]
        else:
            mood_rank_score = self.popularity_norm[cluster_indices]

        top_count = min(n, len(cluster_indices))
        best_local_order = np.argsort(mood_rank_score)[::-1][:top_count]
        selected_indices = cluster_indices[best_local_order]

        playlist = self.df.loc[
            selected_indices,
            [
                "track_name",
                "artists",
                "track_genre",
                "popularity",
                "valence",
                "energy",
                "danceability",
                "tempo",
                "acousticness",
            ],
        ].copy()
        playlist["mood"] = cleaned_mood
        return playlist.reset_index(drop=True)

    def recommend_by_popularity(
        self,
        n: int = 10,
        exclude_song: Optional[str] = None,
    ) -> pd.DataFrame:
        """Recommend top-N songs purely by popularity (baseline for evaluation)."""
        if n <= 0:
            return pd.DataFrame(
                columns=["track_name", "artists", "track_genre", "popularity"]
            )

        scores = self.popularity_norm.copy()
        if exclude_song:
            match = self.resolve_song(exclude_song)
            if match.found and match.is_exact and match.index is not None:
                scores[match.index] = -np.inf

        top_count = min(n, len(self.df) - (1 if exclude_song else 0))
        top_indices = np.argsort(scores)[::-1][:max(top_count, 0)]
        return self.df.loc[
            top_indices,
            ["track_name", "artists", "track_genre", "popularity"],
        ].reset_index(drop=True)

    def compute_cluster_purity(self) -> float:
        """Calculate weighted average genre purity across K-Means mood clusters."""
        if self.df.empty:
            return 0.0

        total_songs = len(self.df)
        weighted_correct = 0

        for _, group in self.df.groupby("mood_cluster"):
            top_genre_count = int(group["track_genre"].value_counts().iloc[0])
            weighted_correct += top_genre_count

        return float(weighted_correct / total_songs)

    def get_pca_projection(self) -> pd.DataFrame:
        """Project mood clustering features into 2D using PCA for visualization."""
        if len(self.df) < 2:
            return pd.DataFrame(columns=["pca_1", "pca_2", "mood_label"])

        pca = PCA(n_components=2, random_state=self.random_state)
        coords = pca.fit_transform(self.mood_matrix)
        return pd.DataFrame(
            {
                "pca_1": coords[:, 0],
                "pca_2": coords[:, 1],
                "mood_label": self.df["mood_label"].values,
            }
        )


def get_recommender(
    data_path: Path = CLEANED_DATA_PATH,
    max_songs: int = MAX_SONGS,
    random_state: int = RANDOM_STATE,
) -> MoodTuneRecommender:
    """Return a cached ``MoodTuneRecommender`` instance for standalone scripts."""
    resolved = Path(data_path).resolve()
    if not resolved.exists():
        raise DatasetNotFoundError(
            f"Cleaned dataset not found at '{resolved}'. "
            "Run 'python -m src.preprocess' after placing the Kaggle CSV at "
            "'data/spotify_tracks.csv'."
        )

    mtime = resolved.stat().st_mtime
    cache_key = (resolved, mtime)
    if cache_key not in _RECOMMENDER_CACHE:
        _RECOMMENDER_CACHE.clear()
        _RECOMMENDER_CACHE[cache_key] = MoodTuneRecommender.from_csv(
            data_path=resolved,
            max_songs=max_songs,
            random_state=random_state,
        )
    return _RECOMMENDER_CACHE[cache_key]


def recommend_by_song(
    song_name: str,
    n: int = 10,
    recommender: Optional[MoodTuneRecommender] = None,
) -> Union[pd.DataFrame, str]:
    """Top-level content-based recommendation function."""
    rec = recommender if recommender is not None else get_recommender()
    return rec.recommend_by_song(song_name=song_name, n=n)


def recommend_by_mood(
    mood: str,
    n: int = 10,
    recommender: Optional[MoodTuneRecommender] = None,
) -> Union[pd.DataFrame, str]:
    """Top-level K-Means mood recommendation function."""
    rec = recommender if recommender is not None else get_recommender()
    return rec.recommend_by_mood(mood=mood, n=n)


def recommend_hybrid(
    song_name: str,
    n: int = 10,
    alpha: float = 0.7,
    recommender: Optional[MoodTuneRecommender] = None,
) -> Union[pd.DataFrame, str]:
    """Top-level hybrid recommendation function."""
    rec = recommender if recommender is not None else get_recommender()
    return rec.recommend_hybrid(song_name=song_name, n=n, alpha=alpha)
