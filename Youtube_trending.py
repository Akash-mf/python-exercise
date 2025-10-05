"""
YouTube Trending Songs Analysis — Step-by-step script
Filename: YouTube_Trending_Songs_Project.py

Purpose:
A reproducible end-to-end data analysis script (Beginner → Advanced) for the
uploaded dataset: /mnt/data/youtube-top-100-songs-2025.csv

Skills & libraries used:
- pandas, numpy: data wrangling
- matplotlib, seaborn: plotting & visualization
- sklearn: simple predictive model (Linear Regression)

How to run:
  1. (Optional) Create a virtualenv and install requirements:
       pip install pandas numpy matplotlib seaborn scikit-learn wordcloud
  2. Run the script:
       python YouTube_Trending_Songs_Project.py

Outputs produced (saved to ./outputs/):
- figures (png) for each major plot
- youtube_trending_analysis_results.csv containing engineered features + predictions

Structure (step-by-step):
  STEP 0: Imports & helper functions
  STEP 1: Load data & quick inspection
  STEP 2: Cleaning & feature engineering
  STEP 3: Beginner EDA & visuals
  STEP 4: Intermediate analysis (channels, correlations, wordfreq)
  STEP 5: Advanced analysis & predictive model
  STEP 6: Save results

"""

import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Optional imports for modeling + metrics
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# ------------------------- STEP 0: Setup -------------------------

INPUT_CSV = "/mnt/data/youtube-top-100-songs-2025.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set(style="whitegrid")
plt.rcParams.update({"figure.max_open_warning": 0})

# -------------------- Helper functions ---------------------------

def parse_count(s):
    """Parse view/follower counts which may be strings like '1.2M', '3,456', or numbers.
    Returns float or np.nan.
    """
    if pd.isna(s):
        return np.nan
    try:
        if isinstance(s, (int, float, np.integer, np.floating)):
            return float(s)
        s = str(s).strip()
        if s == "":
            return np.nan
        # Handle suffix multipliers
        multipliers = {"K": 1e3, "M": 1e6, "B": 1e9}
        if s[-1].upper() in multipliers:
            return float(s[:-1].replace(",", "")) * multipliers[s[-1].upper()]
        # Otherwise remove commas and convert
        return float(s.replace(",", ""))
    except Exception:
        return np.nan


def parse_duration_to_seconds(s):
    """Convert duration strings like '3:51' or '1:03:51' to seconds.
    Accepts numeric seconds as well.
    """
    if pd.isna(s):
        return np.nan
    # If already numeric
    if isinstance(s, (int, float, np.integer, np.floating)):
        return float(s)
    s = str(s).strip()
    # Simple mm:ss or hh:mm:ss
    if re.match(r"^\d+:\d{2}(:\d{2})?$", s):
        parts = [float(p) for p in s.split(":")]
        if len(parts) == 2:
            m, sec = parts
            return m * 60 + sec
        else:
            h, m, sec = parts
            return h * 3600 + m * 60 + sec
    # ISO8601 (e.g. PT3M51S)
    m = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", s)
    if m:
        h = int(m.group(1) or 0)
        mm = int(m.group(2) or 0)
        ss = int(m.group(3) or 0)
        return h * 3600 + mm * 60 + ss
    # fallback: try to parse numeric characters
    digits = re.findall(r"\d+", s)
    if len(digits) == 1:
        return float(digits[0])
    return np.nan


def count_tags(tag_value):
    """Count tags in a tag-like string. Split on common separators.
    """
    if pd.isna(tag_value):
        return 0
    s = str(tag_value).strip()
    if s == "":
        return 0
    parts = re.split(r"[;,|]+", s)
    parts = [p.strip() for p in parts if p.strip() != ""]
    # if still one part, maybe space-separated; split on spaces as last resort
    if len(parts) == 1:
        parts = [p for p in re.split(r"\s+", parts[0]) if p]
    return len(parts)


def clean_title_words(title, stopwords=None):
    if pd.isna(title):
        return []
    text = str(title).lower()
    # remove punctuation
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = [w for w in text.split() if w and (stopwords is None or w not in stopwords)]
    return words


# A small stopword list (expandable)
STOPWORDS = set(
    [
        "the",
        "a",
        "an",
        "and",
        "or",
        "feat",
        "ft",
        "official",
        "music",
        "video",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "by",
        "remix",
        "live",
    ]
)

# -------------------- STEP 1: Load data --------------------------

def load_data(path=INPUT_CSV):
    df = pd.read_csv(path)
    print("Loaded data shape:", df.shape)
    return df


# -------------------- STEP 2: Cleaning & features ----------------

def clean_and_engineer(df):
    df = df.copy()

    # Normalize numeric counts
    if "view_count" in df.columns:
        df["view_count_clean"] = df["view_count"].apply(parse_count)
    else:
        df["view_count_clean"] = np.nan

    if "channel_follower_count" in df.columns:
        df["channel_follower_count_clean"] = df["channel_follower_count"].apply(parse_count)
    else:
        df["channel_follower_count_clean"] = np.nan

    # Duration: prefer duration_string if present, fallback to duration
    if "duration_string" in df.columns:
        df["duration_seconds"] = df["duration_string"].apply(parse_duration_to_seconds)
    elif "duration" in df.columns:
        df["duration_seconds"] = df["duration"].apply(parse_duration_to_seconds)
    else:
        df["duration_seconds"] = np.nan

    # Title / tag features
    df["title_clean"] = df["title"].fillna("")
    df["title_word_count"] = df["title_clean"].apply(lambda x: len(str(x).split()))
    df["tag_count"] = df.get("tags", "").apply(count_tags)

    # Binary flag: collaboration (detect 'feat.' or '&' or ',')
    df["is_collab"] = df["title_clean"].str.contains(r"\b(feat\.|feat\b|ft\.|ft\b|&|,| x )", case=False, na=False)

    # Views per follower (normalized popularity)
    df["views_per_follower"] = df["view_count_clean"] / (df["channel_follower_count_clean"].replace(0, np.nan))

    # Keep a cleaned subset for numeric analysis
    numeric_cols = [
        "view_count_clean",
        "channel_follower_count_clean",
        "duration_seconds",
        "title_word_count",
        "tag_count",
        "views_per_follower",
    ]

    # Quick conversions
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    return df


# -------------------- STEP 3: Beginner EDA ------------------------

def beginner_eda(df):
    print("\n--- Beginner EDA ---")
    print("Columns:", df.columns.tolist())
    print("Missing values per column:\n", df.isna().sum())
    print("\nTop 5 rows:\n", df.head())

    # Top 10 songs by views
    top10 = df.sort_values("view_count_clean", ascending=False).head(10)
    print("\nTop 10 songs by views:\n", top10[["title", "channel", "view_count_clean"]])

    # Plot: Top 10 bar chart
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top10, x="view_count_clean", y="title")
    plt.title("Top 10 Trending Songs by Views")
    plt.xlabel("Views")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "top10_by_views.png"))
    plt.close()

    # Histogram: durations
    plt.figure(figsize=(8, 5))
    sns.histplot(df["duration_seconds"].dropna() / 60, bins=20)
    plt.xlabel("Duration (minutes)")
    plt.title("Distribution of Song Durations")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "duration_distribution.png"))
    plt.close()

    # Countplot: channels with most trending songs
    plt.figure(figsize=(10, 6))
    top_channels = df["channel"].value_counts().nlargest(10)
    sns.barplot(x=top_channels.values, y=top_channels.index)
    plt.title("Channels with Most Trending Songs (Top 10)")
    plt.xlabel("# Trending Songs")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "top_channels_count.png"))
    plt.close()


# -------------------- STEP 4: Intermediate Analysis ---------------

def intermediate_analysis(df):
    print("\n--- Intermediate Analysis ---")

    # Channel-level aggregation
    channel_stats = (
        df.groupby("channel")
        .agg(num_songs=("title", "count"), total_views=("view_count_clean", "sum"), avg_views=("view_count_clean", "mean"))
        .sort_values("total_views", ascending=False)
    )
    print("\nTop channels by total views:\n", channel_stats.head(10))

    # Scatter: followers vs views (take top songs per channel or random sample)
    sample = df[["channel_follower_count_clean", "view_count_clean", "title"]].dropna()
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x="channel_follower_count_clean", y="view_count_clean", data=sample)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Channel followers (log scale)")
    plt.ylabel("Views (log scale)")
    plt.title("Channel followers vs Views (log-log)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "followers_vs_views.png"))
    plt.close()

    # Correlation heatmap (numeric features)
    corr_cols = ["view_count_clean", "channel_follower_count_clean", "duration_seconds", "title_word_count", "tag_count"]
    corr = df[corr_cols].corr()
    plt.figure(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag")
    plt.title("Correlation matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
    plt.close()

    # Word frequency in titles
    words = []
    for t in df["title_clean"].fillna(""):
        words.extend(clean_title_words(t, stopwords=STOPWORDS))
    freq = Counter(words)
    top_words = freq.most_common(25)
    print("\nTop title words:\n", top_words[:20])

    # Bar chart for top words
    if top_words:
        words_plot, counts_plot = zip(*top_words)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=list(counts_plot), y=list(words_plot))
        plt.title("Top words in titles")
        plt.xlabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "top_title_words.png"))
        plt.close()


# -------------------- STEP 5: Advanced Analysis ------------------

def advanced_analysis_and_modeling(df):
    print("\n--- Advanced Analysis & Modeling ---")

    df = df.copy()
    # Prepare features
    features = ["duration_seconds", "channel_follower_count_clean", "title_word_count", "tag_count", "is_collab"]
    df_model = df.dropna(subset=["view_count_clean"] + features)

    # Target: log1p(view_count)
    y = np.log1p(df_model["view_count_clean"].values)

    # Feature matrix: numeric + cast boolean to int
    X = df_model[features].copy()
    X["is_collab"] = X["is_collab"].astype(int)

    # Log-transform heavily skewed numeric predictors
    for c in ["channel_follower_count_clean", "duration_seconds"]:
        if c in X.columns:
            X[c] = np.log1p(X[c].replace(0, np.nan)).fillna(0)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train/test split
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X_scaled, y, df_model.index.values, test_size=0.2, random_state=42
    )

    # Fit a simple linear regression
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred_log = model.predict(X_test)
    y_pred = np.expm1(y_pred_log)  # back to original scale
    y_true = np.expm1(y_test)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"Model RMSE (on test set): {rmse:,.0f} views")
    print(f"Model R^2 (on test set): {r2:.3f}")

    # Attach predictions back to df
    # Predict on entire df_model
    y_all_log = model.predict(scaler.transform(X))
    df.loc[df_model.index, "predicted_views"] = np.expm1(y_all_log)
    df.loc[df_model.index, "predicted_views_log"] = y_all_log
    df.loc[df_model.index, "actual_views"] = df_model["view_count_clean"].values
    df.loc[df_model.index, "residual_views"] = df.loc[df_model.index, "actual_views"] - df.loc[df_model.index, "predicted_views"]
    df.loc[df_model.index, "residual_log"] = np.log1p(df.loc[df_model.index, "actual_views"]) - df.loc[df_model.index, "predicted_views_log"]

    # Find top undervalued (actual > predicted)
    undervalued = df.loc[df_model.index].sort_values("residual_log", ascending=False).head(15)
    print("\nTop 10 songs that overperform vs model prediction (log residual):\n", undervalued[["title", "channel", "actual_views", "predicted_views", "residual_views"]].head(10))

    # Feature importance (coefficients)
    coef = model.coef_
    feat_names = X.columns.tolist()
    feat_imp = pd.DataFrame({"feature": feat_names, "coef": coef})
    feat_imp["abs_coef"] = feat_imp["coef"].abs()
    feat_imp = feat_imp.sort_values("abs_coef", ascending=False)
    print("\nFeature importance (by absolute coefficient):\n", feat_imp)

    # Save model results
    results_path = os.path.join(OUTPUT_DIR, "youtube_trending_analysis_results.csv")
    df.to_csv(results_path, index=False)
    print(f"\nSaved results to {results_path}")

    # Optional: plot actual vs predicted (log-log)
    plt.figure(figsize=(7, 6))
    valid = df.loc[df_model.index]
    sns.scatterplot(x=np.log1p(valid["predicted_views"]), y=np.log1p(valid["actual_views"]))
    plt.plot([0, np.log1p(valid["actual_views"]).max()], [0, np.log1p(valid["actual_views"]).max()], color="red", linestyle="--")
    plt.xlabel("Predicted log(views)")
    plt.ylabel("Actual log(views)")
    plt.title("Actual vs Predicted (log scale)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted_log.png"))
    plt.close()

    return df


# -------------------- STEP 6: Run everything ---------------------

def main():
    df = load_data(INPUT_CSV)
    df = clean_and_engineer(df)
    beginner_eda(df)
    intermediate_analysis(df)
    df_results = advanced_analysis_and_modeling(df)
    print("\nAll done. Check the 'outputs' folder for figures and the results CSV.")


if __name__ == "__main__":
    main()
