# ⚽ Football Playing Style Clustering Dashboard

Cluster football players into data-driven playing styles (poacher, playmaker,
ball-winner, aerial target, etc.) using per-90 stats and K-Means, explored
through an interactive Streamlit dashboard.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app runs immediately with a **built-in synthetic sample dataset** (400
realistic players across 5 leagues and 4 positions), so you don't need any
download to try it out.

## Using real Kaggle / Transfermarkt data

1. Go to Kaggle and search for a Transfermarkt-based player stats dataset,
   e.g. **"Football Player Stats"** or **"Transfermarkt Data"**
   (`https://www.kaggle.com/datasets`).
2. Download the CSV (you'll need a free Kaggle account and either the web UI
   or the `kaggle` CLI: `kaggle datasets download -d <dataset-slug>`).
3. In the app sidebar, choose **"Upload Kaggle/Transfermarkt CSV"** and
   upload the file.

Column names vary a lot between Kaggle datasets. `data_utils.py` includes a
`COLUMN_ALIASES` dictionary that auto-maps common naming variants (e.g.
`Gls` → `goals`, `Tkl` → `tackles`, `Min` → `minutes_played`) onto the
canonical schema the app expects. If your dataset uses different headers,
just add an entry to `COLUMN_ALIASES` in `data_utils.py`.

### Canonical columns the app understands

```
player, position, league, club, age, minutes_played,
goals, assists, shots, shots_on_target, key_passes,
passes_completed, passes_attempted, tackles, interceptions,
blocks, dribbles_completed, dribbles_attempted,
aerial_duels_won, aerial_duels_total, fouls_committed,
fouls_drawn, yellow_cards, red_cards, market_value_eur
```

Any missing numeric column is filled with 0 so the app won't crash on a
partial dataset — just note that clustering quality depends on which stats
are actually present.

## How it works

1. **Load** — `pandas` reads the CSV (uploaded or synthetic sample).
2. **Engineer features** — raw counting stats are converted to **per-90**
   rates (`goals_p90`, `assists_p90`, `tackles_p90`, ...) plus efficiency
   ratios (`pass_accuracy`, `dribble_success_rate`, `aerial_win_rate`).
   Players below a minimum-minutes threshold are dropped since per-90 rates
   are noisy on small samples.
3. **Standardize** — `StandardScaler` z-scores the selected features so no
   single stat (e.g. raw shot counts) dominates the distance metric.
4. **Cluster** — `KMeans` groups players into `k` playing styles (k is
   adjustable in the sidebar).
5. **Visualize**:
   - **Plotly** — PCA scatter of clusters, bar chart of cluster sizes,
     radar chart of style profiles.
   - **Seaborn/Matplotlib** — centroid heatmap, box plots of feature
     distributions per cluster, feature correlation heatmap.
6. **Explore** — Streamlit sidebar filters (league, position, age, minimum
   minutes) and a searchable/downloadable player table with cluster labels.

## Files

- `app.py` — Streamlit dashboard (UI, filters, charts).
- `data_utils.py` — data loading, column normalization, feature
  engineering, and clustering logic (importable/testable independently of
  Streamlit).
- `requirements.txt` — pinned-free dependency list.

## Notes on cluster labeling

Cluster style labels (e.g. "Goal Threat + High Shot Volume") are
auto-generated from each cluster centroid's top standardized features. This
is a heuristic, not ground truth — use the radar chart and centroid heatmap
in the "Cluster Overview" tab to sanity-check and, if you like, rename
clusters yourself once you see the profiles.
