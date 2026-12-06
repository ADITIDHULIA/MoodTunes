"""Evaluation pipeline for MoodTune recommendation models.

Compares:
1. Content-Based Filtering (Cosine Similarity)
2. Popularity-Based Recommendation (Baseline)
3. Hybrid Recommendation (alpha = 0.7)

Also computes weighted average genre cluster purity for the K-Means (k=4)
mood clustering model and saves results to ``results/metrics.csv`` and
``results/model_comparison.png``.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.models import (
    MoodTuneRecommender,
    RANDOM_STATE,
    get_recommender,
    recommend_by_song,
    recommend_hybrid,
)
from src.preprocess import (
    CLEANED_DATA_PATH,
    DatasetNotFoundError,
    DatasetValidationError,
    PROJECT_ROOT,
)

RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_PATH = RESULTS_DIR / "metrics.csv"
COMPARISON_PLOT_PATH = RESULTS_DIR / "model_comparison.png"

DEFAULT_NUM_SEEDS = 50
TOP_K = 10


def precision_at_k(
    recommendations: pd.DataFrame,
    seed_genre: str,
    k: int = TOP_K,
) -> float:
    """Compute Precision@K using shared ``track_genre`` as the relevance criterion."""
    if recommendations.empty or k <= 0:
        return 0.0
    top_recs = recommendations.head(k)
    relevant_count = int((top_recs["track_genre"] == seed_genre).sum())
    return relevant_count / float(k)


def save_model_comparison_chart(
    precision_df: pd.DataFrame,
    output_path: Path = COMPARISON_PLOT_PATH,
) -> None:
    """Save a bar chart comparing Precision@10 across the evaluated models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 5), facecolor="#0E1117")
    ax.set_facecolor("#161B26")

    colors = ["#8B5CF6", "#3B82F6", "#EC4899"]
    bars = ax.bar(
        precision_df["model"],
        precision_df["score"],
        color=colors[: len(precision_df)],
        width=0.52,
        edgecolor="#E2E8F0",
        linewidth=0.7,
    )

    ax.set_title(
        f"Model Comparison: Average Precision@{TOP_K}",
        fontsize=14,
        fontweight="bold",
        color="#F8FAFC",
        pad=14,
    )
    ax.set_ylabel(f"Precision@{TOP_K}", fontsize=11, color="#CBD5E1")
    ax.set_ylim(0, max(0.05, float(precision_df["score"].max()) * 1.25))
    ax.tick_params(colors="#CBD5E1", labelsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#94A3B8")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.01 * max(1.0, float(precision_df["score"].max())),
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#F8FAFC",
        )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_evaluation(
    data_path: Path = CLEANED_DATA_PATH,
    metrics_path: Path = METRICS_PATH,
    plot_path: Path = COMPARISON_PLOT_PATH,
    num_seeds: int = DEFAULT_NUM_SEEDS,
    k: int = TOP_K,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Run reproducible Precision@10 and K-Means cluster purity evaluation."""
    recommender: MoodTuneRecommender = get_recommender(
        data_path=data_path,
        random_state=random_state,
    )
    df = recommender.df

    if len(df) < 2:
        raise DatasetValidationError(
            "At least 2 songs are required to evaluate recommendations."
        )

    actual_num_seeds = min(num_seeds, len(df))
    seed_df = df.sample(n=actual_num_seeds, random_state=random_state)

    content_scores = []
    popularity_scores = []
    hybrid_scores = []

    for _, seed_row in seed_df.iterrows():
        seed_name = str(seed_row["track_name"])
        seed_genre = str(seed_row["track_genre"])

        # Use the exact same recommendation functions as app.py
        content_recs = recommend_by_song(seed_name, n=k, recommender=recommender)
        if isinstance(content_recs, pd.DataFrame):
            content_scores.append(precision_at_k(content_recs, seed_genre, k=k))

        pop_recs = recommender.recommend_by_popularity(n=k, exclude_song=seed_name)
        popularity_scores.append(precision_at_k(pop_recs, seed_genre, k=k))

        hybrid_recs = recommend_hybrid(
            seed_name, n=k, alpha=0.7, recommender=recommender
        )
        if isinstance(hybrid_recs, pd.DataFrame):
            hybrid_scores.append(precision_at_k(hybrid_recs, seed_genre, k=k))

    avg_content = float(sum(content_scores) / len(content_scores)) if content_scores else 0.0
    avg_pop = float(sum(popularity_scores) / len(popularity_scores)) if popularity_scores else 0.0
    avg_hybrid = float(sum(hybrid_scores) / len(hybrid_scores)) if hybrid_scores else 0.0
    cluster_purity = recommender.compute_cluster_purity()

    metrics_df = pd.DataFrame(
        [
            {
                "model": "Content-Based Filtering",
                "metric_name": f"Precision@{k}",
                "score": round(avg_content, 4),
                "sample_size": actual_num_seeds,
            },
            {
                "model": "Popularity Baseline",
                "metric_name": f"Precision@{k}",
                "score": round(avg_pop, 4),
                "sample_size": actual_num_seeds,
            },
            {
                "model": "Hybrid Recommendation (alpha=0.7)",
                "metric_name": f"Precision@{k}",
                "score": round(avg_hybrid, 4),
                "sample_size": actual_num_seeds,
            },
            {
                "model": "K-Means Mood Clustering (k=4)",
                "metric_name": "Cluster Purity",
                "score": round(cluster_purity, 4),
                "sample_size": len(df),
            },
        ]
    )

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_path, index=False)

    precision_only = metrics_df[metrics_df["metric_name"] == f"Precision@{k}"].copy()
    save_model_comparison_chart(precision_only, output_path=plot_path)

    summary = {
        "content_precision_at_10": avg_content,
        "popularity_precision_at_10": avg_pop,
        "hybrid_precision_at_10": avg_hybrid,
        "cluster_purity": cluster_purity,
    }

    print("\n=== MoodTune Model Evaluation Results ===")
    print(f"Seed songs evaluated : {actual_num_seeds} (random_state={random_state})")
    print(f"Catalog size used    : {len(df)} songs\n")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved metrics table to : {metrics_path}")
    print(f"Saved comparison chart : {plot_path}")

    return metrics_df, summary


if __name__ == "__main__":
    try:
        run_evaluation()
    except (DatasetNotFoundError, DatasetValidationError) as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)
