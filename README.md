---
title: MoodTune
emoji: 🎵
colorFrom: purple
colorTo: blue
sdk: streamlit
app_file: app.py
pinned: false
---

# 🎵 MoodTune – Hybrid Music Recommendation System

> **"Discover your next favourite song, one mood at a time."**

MoodTune is a beginner-friendly AI/ML college capstone project that recommends songs using audio feature similarity, K-Means mood clustering, and a hybrid scoring formula combining content similarity with track popularity. It ships with an interactive dark-themed **Streamlit** web application, an offline evaluation pipeline, and an Exploratory Data Analysis (EDA) Jupyter notebook.

---

## 1. Project Objective

The objective of **MoodTune** is to help listeners discover relevant music through three complementary approaches without relying on paid APIs, user accounts, or external music streaming integrations:

1. **Song-to-Song Similarity (Content-Based Filtering)** using audio characteristics.
2. **Mood-Based Playlist Discovery (Unsupervised Learning)** using K-Means clustering.
3. **Balanced Discovery (Hybrid Recommendation)** combining audio similarity with track popularity.

---

## 2. Features

- **Find Similar Songs:** Pick a track from the catalog or type a query (with typo-tolerant **RapidFuzz** fuzzy matching) and switch between **Content-Based** and **Hybrid** modes.
- **Pick Your Mood:** Generate playlists for four moods (**😊 Happy**, **⚡ Energetic**, **🌙 Chill**, **💙 Sad**) powered by K-Means (`k = 4`) clustering and centroid-based 1-to-1 mood mapping.
- **Explore the Data (Insights):** View EDA visualizations, model comparison metrics (`Precision@10` and `Cluster Purity`), and an approachable explanation of how MoodTune works.
- **Spotify Search Links:** Every recommended song includes a direct link to `https://open.spotify.com/search/<song>` (songs are not streamed inside the app).
- **Session Feedback:** Like and Dislike buttons on every card track total feedback in `st.session_state` for the active browser session.
- **Graceful Error Handling:** Missing datasets, missing charts, or unmatched songs produce clear, helpful guidance instead of crashes.

---

## 3. Technologies Used

| Category | Tools / Libraries |
| :--- | :--- |
| Language | Python 3.11+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (`MinMaxScaler`, `Cosine Similarity`, `KMeans`, `PCA`) |
| Fuzzy Search | RapidFuzz |
| Web Interface | Streamlit |
| Visualization | Matplotlib, Seaborn |
| Notebooks | Jupyter, nbformat |

---

## 4. Recommendation Algorithms Explained

### A. Content-Based Filtering (`recommend_by_song`)
Each song is represented by 9 MinMax-normalized audio features:
`danceability`, `energy`, `valence`, `tempo`, `acousticness`, `instrumentalness`, `speechiness`, `liveness`, `loudness`.
MoodTune computes **Cosine Similarity** between the selected seed song and all other songs, excludes the seed song, and returns the top *N* closest matches. If a song name is slightly misspelled, **RapidFuzz** finds the closest match.

### B. Mood-Based Clustering (`recommend_by_mood`)
MoodTune runs **K-Means (`k = 4`, `random_state = 42`)** on 5 mood-defining features:
`valence`, `energy`, `danceability`, `tempo`, `acousticness`.
Because K-Means cluster IDs (`0..3`) are arbitrary, MoodTune inspects each cluster centroid and computes an optimal 1-to-1 assignment across all 24 permutations:
- **Happy:** High valence and relatively high energy.
- **Energetic:** High energy, high danceability, and upbeat tempo.
- **Chill:** Lower energy, higher acousticness, and moderate valence.
- **Sad:** Low valence and relatively low energy.

### C. Hybrid Recommendation (`recommend_hybrid`)
Blends content similarity and normalized popularity (`[0, 1]`):

```text
final_score = alpha * cosine_similarity + (1 - alpha) * normalized_popularity
```

By default, `alpha = 0.7` (70% musical similarity, 30% track popularity).

### D. Model Evaluation
MoodTune evaluates **Content-Based Filtering**, **Popularity Baseline**, and **Hybrid Recommendation** across 50 randomly sampled seed songs (`random_state = 42`) using **Precision@10** (fraction of top-10 recommendations sharing the seed song's `track_genre`), alongside **Weighted Cluster Purity** for the K-Means mood model.

---

## 5. Dataset Source & Download Instructions

MoodTune uses the **Spotify Tracks Dataset** from Kaggle:
- **Kaggle Link:** https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

### How to Set Up the Dataset
1. Visit the Kaggle dataset link above (free Kaggle account required) and download the dataset archive.
2. Extract the CSV file and rename/place it at:
   ```text
   data/spotify_tracks.csv
   ```
3. Verify the CSV contains the expected columns:
   `track_id`, `track_name`, `artists`, `album_name`, `track_genre`, `popularity`, `danceability`, `energy`, `valence`, `tempo`, `acousticness`, `instrumentalness`, `speechiness`, `liveness`, `loudness`.

> **Important:** `data/spotify_tracks.csv` is **not** bundled in this repository and MoodTune never generates fake Spotify data.

---

## 6. Project Folder Structure

```text
MoodTune/
│
├── app.py                              # Streamlit web application
├── requirements.txt                    # Pinned Python dependencies
├── README.md                           # Project documentation & HF Spaces metadata
│
├── .streamlit/
│   └── config.toml                     # Dark purple/violet Streamlit theme
│
├── data/
│   ├── spotify_tracks.csv              # Raw Kaggle dataset (download manually)
│   └── cleaned.csv                     # Generated by src/preprocess.py
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py                   # Data cleaning & MinMax normalization
│   ├── models.py                       # Content-based, Mood K-Means & Hybrid models
│   └── evaluate.py                     # Precision@10 & Cluster Purity evaluation
│
├── notebooks/
│   └── eda.ipynb                       # Exploratory Data Analysis (5 charts)
│
└── results/
    ├── metrics.csv                     # Generated by src/evaluate.py
    ├── model_comparison.png            # Generated by src/evaluate.py
    ├── genre_distribution.png          # Generated by notebooks/eda.ipynb
    ├── popularity_distribution.png     # Generated by notebooks/eda.ipynb
    ├── audio_feature_distribution.png  # Generated by notebooks/eda.ipynb
    ├── correlation_heatmap.png         # Generated by notebooks/eda.ipynb
    └── mood_clusters.png               # Generated by notebooks/eda.ipynb
```

---

## 7. Installation & Running Locally

Run all commands from the project root directory:

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Data Preprocessing
*(Requires `data/spotify_tracks.csv` to be present.)*
```bash
python -m src.preprocess
```
This cleans duplicates and invalid rows, scales audio features with `MinMaxScaler` (while preserving original columns), and saves `data/cleaned.csv`.

### Step 3: Run Model Evaluation
```bash
python -m src.evaluate
```
This evaluates all models on 50 random seed songs (`random_state=42`) and outputs `results/metrics.csv` and `results/model_comparison.png`.

### Step 4: Run the EDA Notebook (Optional but Recommended)
```bash
jupyter notebook notebooks/eda.ipynb
```
Execute all cells to generate the five EDA visualizations in `results/` so they appear in the **Explore the Data** tab.

### Step 5: Launch the Streamlit App
```bash
streamlit run app.py
```

---

## 8. Deployment Instructions

> **Note:** This repository is prepared for deployment, though it has not been deployed to a live cloud URL yet. Make sure `data/cleaned.csv` and `results/*` are generated and committed before pushing if you want the cloud app to serve recommendations and charts immediately.

### Option A: Streamlit Community Cloud
1. Push this project repository to GitHub (ensure `app.py`, `requirements.txt`, `.streamlit/config.toml`, `src/`, `data/cleaned.csv`, and `results/` are included).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/).
3. Click **New app** and select your GitHub repository and branch.
4. Set **Main file path** to `app.py`.
5. Click **Deploy!** (no secrets or environment variables are needed).

### Option B: Hugging Face Spaces (Streamlit SDK)
1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces).
2. Select **Streamlit** as the **Space SDK** (note that `README.md` already includes the `sdk: streamlit` and `app_file: app.py` YAML header).
3. Push or upload all repository files (`app.py`, `requirements.txt`, `.streamlit/config.toml`, `src/`, `data/cleaned.csv`, and `results/`) to the Space repository root.
4. Hugging Face Spaces will automatically install `requirements.txt` and run `streamlit run app.py`.

---

## 9. Screenshots (Placeholders)

*Replace these placeholders with screenshots captured during your demo:*

- `[Screenshot Placeholder 1: Find Similar Songs – Content-Based & Hybrid Cards]`
- `[Screenshot Placeholder 2: Pick Your Mood – Happy / Energetic / Chill / Sad]`
- `[Screenshot Placeholder 3: Explore the Data – EDA Charts & Model Evaluation]`

---

## 10. Team Contributions (3 Students)

*Update with your team members' names and roll numbers before final submission:*

- **Student 1 (`[Name / ID]`):** Data collection, preprocessing pipeline (`src/preprocess.py`), and Exploratory Data Analysis (`notebooks/eda.ipynb`).
- **Student 2 (`[Name / ID]`):** Recommendation models (`src/models.py`), K-Means mood mapping logic, and evaluation pipeline (`src/evaluate.py`).
- **Student 3 (`[Name / ID]`):** Streamlit UI design (`app.py`), RapidFuzz integration, session feedback system, testing, and documentation (`README.md`).

---

## 11. Limitations & Future Improvements

### Current Limitations
- Relies on static CSV metadata rather than live Spotify API streaming or real-time user listening history.
- Evaluation uses shared `track_genre` as a proxy for relevance, which may underestimate valid cross-genre recommendations.
- Session likes/dislikes reset when the browser session closes (no persistent database).

### Future Improvements
- Incorporate collaborative filtering or implicit user feedback to personalize weights (`alpha`) dynamically.
- Add multi-seed playlist generation and audio feature radar charts per song.
- Persist anonymized feedback logs to lightweight SQLite storage if multi-session analytics are desired.
