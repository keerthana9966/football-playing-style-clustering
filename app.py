"""
Football Playing Style Clustering Dashboard
--------------------------------------------
Analyze football player statistics and cluster players into playing
styles using K-Means, with interactive filters, Plotly + Seaborn
visualizations, all wrapped in Streamlit.

Run with:
    streamlit run app.py
"""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

from data_utils import (
    DEFAULT_CLUSTER_FEATURES,
    engineer_features,
    label_clusters,
    load_data,
    run_clustering,
)

# ----------------------------------------------------------------------
# Page config & style
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Football Playing Style Clustering",
    page_icon="⚽",
    layout="wide",
)

sns.set_theme(style="whitegrid")

st.title("⚽ Football Player Playing-Style Clustering")
st.caption(
    "Cluster players into data-driven playing styles using per-90 metrics, "
    "K-Means, and interactive visual exploration."
)

# ----------------------------------------------------------------------
# Sidebar: data source
# ----------------------------------------------------------------------
st.sidebar.header("1. Data")

data_source = st.sidebar.radio(
    "Choose data source",
    ["Use sample dataset", "Upload Kaggle/Transfermarkt CSV"],
    help=(
        "Upload a Transfermarkt-based stats CSV from Kaggle (e.g. search "
        "'Football Player Stats' or 'Transfermarkt' on Kaggle). Columns are "
        "auto-mapped where possible; unmapped numeric stats default to 0."
    ),
)

uploaded_file = None
n_sample = 400
if data_source == "Upload Kaggle/Transfermarkt CSV":
    uploaded_file = st.sidebar.file_uploader("Upload player stats CSV", type=["csv"])
else:
    n_sample = st.sidebar.slider("Sample dataset size (players)", 100, 800, 400, 50)

raw_df = load_data(uploaded_file=uploaded_file, n_sample=n_sample)

if uploaded_file is None and data_source == "Upload Kaggle/Transfermarkt CSV":
    st.sidebar.info("No file uploaded yet — showing sample dataset instead.")
    raw_df = load_data(uploaded_file=None, n_sample=n_sample)

# ----------------------------------------------------------------------
# Sidebar: filters
# ----------------------------------------------------------------------
st.sidebar.header("2. Filters")

leagues = sorted(raw_df["league"].dropna().unique().tolist())
positions = sorted(raw_df["position"].dropna().unique().tolist())

selected_leagues = st.sidebar.multiselect("League", leagues, default=leagues)
selected_positions = st.sidebar.multiselect("Position", positions, default=positions)

min_minutes = st.sidebar.slider(
    "Minimum minutes played", 0, 3400, 500, 100,
    help="Players below this threshold are excluded — per-90 rates get noisy on tiny samples.",
)

age_min, age_max = int(raw_df["age"].min()), int(raw_df["age"].max())
age_range = st.sidebar.slider("Age range", age_min, age_max, (age_min, age_max))

filtered_df = raw_df[
    raw_df["league"].isin(selected_leagues)
    & raw_df["position"].isin(selected_positions)
    & raw_df["age"].between(age_range[0], age_range[1])
]

# ----------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------
engineered_df = engineer_features(filtered_df, min_minutes=min_minutes)

if len(engineered_df) < 4:
    st.warning(
        "Fewer than 4 players match the current filters — widen your filters "
        "to run clustering (K-Means needs a reasonable sample size)."
    )
    st.stop()

# ----------------------------------------------------------------------
# Sidebar: clustering controls
# ----------------------------------------------------------------------
st.sidebar.header("3. Clustering")

available_features = [
    "goals_p90", "assists_p90", "shots_p90", "key_passes_p90",
    "tackles_p90", "interceptions_p90", "blocks_p90", "dribbles_p90",
    "aerial_p90", "fouls_drawn_p90", "pass_accuracy", "shot_accuracy",
    "dribble_success_rate", "aerial_win_rate",
]

selected_features = st.sidebar.multiselect(
    "Features used for clustering",
    available_features,
    default=DEFAULT_CLUSTER_FEATURES,
)

max_k = min(10, len(engineered_df) - 1)
k = st.sidebar.slider("Number of clusters (k)", 2, max(2, max_k), min(5, max(2, max_k)))

if len(selected_features) < 2:
    st.error("Select at least 2 features for clustering.")
    st.stop()

# ----------------------------------------------------------------------
# Run clustering
# ----------------------------------------------------------------------
clustered_df, scaler, kmeans, centroids_df, explained_var = run_clustering(
    engineered_df, selected_features, k
)
cluster_labels_map = label_clusters(centroids_df)
clustered_df["style_label"] = clustered_df["cluster"].map(cluster_labels_map)

# ----------------------------------------------------------------------
# KPI row
# ----------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Players analyzed", len(clustered_df))
c2.metric("Clusters (k)", k)
c3.metric("Features used", len(selected_features))
c4.metric("PCA variance explained", f"{sum(explained_var) * 100:.1f}%")

st.divider()

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
tab_overview, tab_scatter, tab_radar, tab_distributions, tab_table = st.tabs(
    ["📋 Cluster Overview", "🗺️ PCA Scatter", "🕸️ Style Radar", "📊 Feature Distributions", "🔍 Player Table"]
)

# --- Overview ---
with tab_overview:
    st.subheader("Cluster sizes & auto-generated style labels")
    size_df = (
        clustered_df.groupby(["cluster", "style_label"])
        .size()
        .reset_index(name="players")
        .sort_values("cluster")
    )
    fig_bar = px.bar(
        size_df, x="style_label", y="players", color="cluster",
        text="players", title="Players per cluster",
        labels={"style_label": "Playing Style", "players": "Number of Players"},
    )
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_layout(showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Cluster centroid heatmap (standardized feature values)")
    z_centroids = (centroids_df - centroids_df.mean()) / centroids_df.std(ddof=0).replace(0, 1)
    fig, ax = plt.subplots(figsize=(10, max(2.5, 0.6 * len(z_centroids))))
    sns.heatmap(
        z_centroids, annot=centroids_df.round(2), fmt="", cmap="RdBu_r",
        center=0, ax=ax, cbar_kws={"label": "relative strength (z-score)"}
    )
    ax.set_xlabel("Feature")
    ax.set_ylabel("Cluster")
    ax.set_title("What defines each cluster (annotated with raw per-90 values)")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Style labels")
    for cl, label in sorted(cluster_labels_map.items(), key=lambda x: x[0]):
        n = (clustered_df["cluster"] == cl).sum()
        st.markdown(f"**Cluster {cl} — {label}** &nbsp;·&nbsp; {n} players")

# --- PCA scatter ---
with tab_scatter:
    st.subheader("Player clusters projected onto 2 principal components")
    hover_cols = ["player", "position", "club", "league", "minutes_played"]
    fig_scatter = px.scatter(
        clustered_df, x="pca_x", y="pca_y", color="style_label",
        hover_data=hover_cols, symbol="position",
        labels={"pca_x": "PCA Component 1", "pca_y": "PCA Component 2", "style_label": "Playing Style"},
        title="K-Means clusters (PCA-reduced feature space)",
        height=600,
    )
    fig_scatter.update_traces(marker=dict(size=9, line=dict(width=0.5, color="white")))
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.caption(
        f"Together, the two principal components explain "
        f"{sum(explained_var) * 100:.1f}% of the variance in the selected features."
    )

# --- Radar chart ---
with tab_radar:
    st.subheader("Average style profile per cluster")
    norm_centroids = (centroids_df - centroids_df.min()) / (centroids_df.max() - centroids_df.min()).replace(0, 1)
    categories = selected_features + [selected_features[0]]

    fig_radar = go.Figure()
    for cl in norm_centroids.index:
        values = norm_centroids.loc[cl].tolist()
        values += values[:1]
        fig_radar.add_trace(go.Scatterpolar(
            r=values, theta=categories, fill="toself",
            name=f"Cluster {cl}: {cluster_labels_map.get(cl, '')}",
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True, height=600,
        title="Normalized feature profile by cluster (0=lowest, 1=highest across clusters)",
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# --- Distributions ---
with tab_distributions:
    st.subheader("Feature distribution by cluster")
    feat_to_plot = st.selectbox("Feature", selected_features, index=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=clustered_df, x="cluster", y=feat_to_plot, hue="cluster",
        palette="Set2", ax=ax, legend=False,
    )
    sns.stripplot(
        data=clustered_df, x="cluster", y=feat_to_plot,
        color="black", alpha=0.35, size=3, ax=ax,
    )
    ax.set_title(f"Distribution of {feat_to_plot} across clusters")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Feature correlation heatmap")
    fig2, ax2 = plt.subplots(figsize=(9, 7))
    corr = clustered_df[selected_features].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax2)
    plt.tight_layout()
    st.pyplot(fig2)

# --- Table ---
with tab_table:
    st.subheader("Players with assigned cluster & style label")
    display_cols = [
        "player", "position", "club", "league", "age", "minutes_played",
        "cluster", "style_label",
    ] + selected_features
    display_cols = [c for c in display_cols if c in clustered_df.columns]

    search = st.text_input("Search player name")
    table_df = clustered_df[display_cols].copy()
    if search:
        table_df = table_df[table_df["player"].str.contains(search, case=False, na=False)]

    st.dataframe(
        table_df.sort_values(["cluster", "player"]).round(2),
        use_container_width=True, height=450,
    )

    csv_buffer = io.StringIO()
    table_df.to_csv(csv_buffer, index=False)
    st.download_button(
        "Download clustered data as CSV",
        data=csv_buffer.getvalue(),
        file_name="clustered_players.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Data source: sample dataset generated for demo purposes, or a "
    "user-uploaded Transfermarkt-style CSV from Kaggle. "
    "Pipeline: pandas → feature engineering (per-90 metrics) → "
    "StandardScaler → K-Means → PCA (visualization) → Plotly/Seaborn/Streamlit."
)
