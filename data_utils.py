"""
data_utils.py
--------------
Data loading, feature engineering, and clustering utilities for the
Football Playing Style Clustering dashboard.

Designed to work with Transfermarkt-style player stats from Kaggle
(e.g. datasets titled "Football Player Stats" / "Transfermarkt Data"),
but also ships a realistic synthetic dataset generator so the app runs
out of the box without any download.

Expected raw column schema (case-insensitive, flexible via COLUMN_ALIASES):
    player, position, league, club, age, minutes_played,
    goals, assists, shots, shots_on_target, key_passes,
    passes_completed, passes_attempted, tackles, interceptions,
    blocks, dribbles_completed, dribbles_attempted,
    aerial_duels_won, aerial_duels_total, fouls_committed,
    fouls_drawn, yellow_cards, red_cards, market_value_eur
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

RANDOM_STATE = 42

# ---------------------------------------------------------------------
# 1. Sample / fallback data generation
# ---------------------------------------------------------------------

POSITIONS = ["Goalkeeper", "Defender", "Midfielder", "Forward"]
LEAGUES = [
    "Premier League", "La Liga", "Serie A", "Bundesliga", "Ligue 1"
]
CLUBS_BY_LEAGUE = {
    "Premier League": ["Arsenal", "Man City", "Liverpool", "Chelsea", "Spurs"],
    "La Liga": ["Real Madrid", "Barcelona", "Atletico", "Sevilla", "Valencia"],
    "Serie A": ["Juventus", "Inter", "AC Milan", "Napoli", "Roma"],
    "Bundesliga": ["Bayern", "Dortmund", "Leipzig", "Leverkusen", "Frankfurt"],
    "Ligue 1": ["PSG", "Marseille", "Lyon", "Monaco", "Lille"],
}

FIRST_NAMES = ["Alex", "Luis", "Marco", "Kwame", "Noah", "Lucas", "Diego",
               "Kai", "Mateo", "Sami", "Yusuf", "Theo", "Igor", "Bruno",
               "Jonas", "Rico", "Adama", "Felix", "Omar", "Erik"]
LAST_NAMES = ["Silva", "Mueller", "Garcia", "Rossi", "Kone", "Dubois",
              "Nilsson", "Kovac", "Santos", "Novak", "Hansen", "Petit",
              "Okafor", "Braga", "Costa", "Weber", "Lund", "Moreau",
              "Diallo", "Fischer"]


def _generate_player_name(rng: np.random.Generator, used: set) -> str:
    while True:
        name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
        if name not in used:
            used.add(name)
            return name


def generate_sample_data(n_players: int = 400, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate a realistic synthetic Transfermarkt-like player stats dataset.

    Stat ranges are position-aware so clustering produces sensible,
    interpretable playing-style groups (e.g. poachers, playmakers,
    ball-winners, aerial targets, sweeper-keepers).
    """
    rng = np.random.default_rng(seed)
    used_names = set()

    rows = []
    # weight positions so outfield players dominate, like a real league
    position_weights = [0.10, 0.35, 0.35, 0.20]

    for _ in range(n_players):
        position = rng.choice(POSITIONS, p=position_weights)
        league = rng.choice(LEAGUES)
        club = rng.choice(CLUBS_BY_LEAGUE[league])
        age = int(np.clip(rng.normal(25, 4), 17, 38))
        minutes_played = int(np.clip(rng.normal(2000, 700), 200, 3400))
        name = _generate_player_name(rng, used_names)

        mins_factor = minutes_played / 90.0  # "90s played"

        if position == "Goalkeeper":
            goals = 0
            assists = int(rng.poisson(0.03 * mins_factor))
            shots = int(rng.poisson(0.02 * mins_factor))
            key_passes = int(rng.poisson(0.15 * mins_factor))
            tackles = int(rng.poisson(0.05 * mins_factor))
            interceptions = int(rng.poisson(0.1 * mins_factor))
            blocks = int(rng.poisson(0.05 * mins_factor))
            dribbles_att = int(rng.poisson(0.05 * mins_factor))
            aerial_total = int(rng.poisson(1.2 * mins_factor))
            pass_acc = np.clip(rng.normal(0.72, 0.08), 0.4, 0.95)

        elif position == "Defender":
            style_roll = rng.random()
            if style_roll < 0.4:  # ball-playing CB
                goals = int(rng.poisson(0.03 * mins_factor))
                assists = int(rng.poisson(0.06 * mins_factor))
                key_passes = int(rng.poisson(0.4 * mins_factor))
                tackles = int(rng.poisson(2.2 * mins_factor))
                interceptions = int(rng.poisson(1.8 * mins_factor))
                aerial_total = int(rng.poisson(4.5 * mins_factor))
                pass_acc = np.clip(rng.normal(0.88, 0.05), 0.6, 0.98)
            else:  # attacking full-back / wing-back
                goals = int(rng.poisson(0.08 * mins_factor))
                assists = int(rng.poisson(0.15 * mins_factor))
                key_passes = int(rng.poisson(0.9 * mins_factor))
                tackles = int(rng.poisson(2.6 * mins_factor))
                interceptions = int(rng.poisson(1.5 * mins_factor))
                aerial_total = int(rng.poisson(2.2 * mins_factor))
                pass_acc = np.clip(rng.normal(0.82, 0.06), 0.55, 0.95)
            shots = int(rng.poisson(0.4 * mins_factor))
            blocks = int(rng.poisson(1.2 * mins_factor))
            dribbles_att = int(rng.poisson(0.8 * mins_factor))

        elif position == "Midfielder":
            style_roll = rng.random()
            if style_roll < 0.34:  # deep-lying playmaker / DM
                goals = int(rng.poisson(0.06 * mins_factor))
                assists = int(rng.poisson(0.15 * mins_factor))
                key_passes = int(rng.poisson(1.4 * mins_factor))
                tackles = int(rng.poisson(2.6 * mins_factor))
                interceptions = int(rng.poisson(2.0 * mins_factor))
                pass_acc = np.clip(rng.normal(0.89, 0.05), 0.6, 0.98)
                dribbles_att = int(rng.poisson(1.2 * mins_factor))
                aerial_total = int(rng.poisson(2.0 * mins_factor))
            elif style_roll < 0.67:  # attacking playmaker / no.10
                goals = int(rng.poisson(0.25 * mins_factor))
                assists = int(rng.poisson(0.32 * mins_factor))
                key_passes = int(rng.poisson(2.4 * mins_factor))
                tackles = int(rng.poisson(1.0 * mins_factor))
                interceptions = int(rng.poisson(0.8 * mins_factor))
                pass_acc = np.clip(rng.normal(0.85, 0.06), 0.55, 0.96)
                dribbles_att = int(rng.poisson(3.2 * mins_factor))
                aerial_total = int(rng.poisson(0.9 * mins_factor))
            else:  # box-to-box
                goals = int(rng.poisson(0.15 * mins_factor))
                assists = int(rng.poisson(0.18 * mins_factor))
                key_passes = int(rng.poisson(1.2 * mins_factor))
                tackles = int(rng.poisson(2.0 * mins_factor))
                interceptions = int(rng.poisson(1.4 * mins_factor))
                pass_acc = np.clip(rng.normal(0.84, 0.06), 0.55, 0.95)
                dribbles_att = int(rng.poisson(1.8 * mins_factor))
                aerial_total = int(rng.poisson(1.6 * mins_factor))
            shots = int(rng.poisson(1.5 * mins_factor))
            blocks = int(rng.poisson(0.7 * mins_factor))

        else:  # Forward
            style_roll = rng.random()
            if style_roll < 0.4:  # poacher / no.9
                goals = int(rng.poisson(0.55 * mins_factor))
                assists = int(rng.poisson(0.12 * mins_factor))
                shots = int(rng.poisson(3.6 * mins_factor))
                key_passes = int(rng.poisson(0.8 * mins_factor))
                dribbles_att = int(rng.poisson(1.5 * mins_factor))
                aerial_total = int(rng.poisson(3.5 * mins_factor))
                pass_acc = np.clip(rng.normal(0.76, 0.07), 0.5, 0.92)
            elif style_roll < 0.75:  # dribbling winger
                goals = int(rng.poisson(0.32 * mins_factor))
                assists = int(rng.poisson(0.28 * mins_factor))
                shots = int(rng.poisson(2.6 * mins_factor))
                key_passes = int(rng.poisson(2.0 * mins_factor))
                dribbles_att = int(rng.poisson(4.8 * mins_factor))
                aerial_total = int(rng.poisson(1.0 * mins_factor))
                pass_acc = np.clip(rng.normal(0.80, 0.06), 0.5, 0.94)
            else:  # aerial target man
                goals = int(rng.poisson(0.42 * mins_factor))
                assists = int(rng.poisson(0.10 * mins_factor))
                shots = int(rng.poisson(2.8 * mins_factor))
                key_passes = int(rng.poisson(0.7 * mins_factor))
                dribbles_att = int(rng.poisson(1.0 * mins_factor))
                aerial_total = int(rng.poisson(5.5 * mins_factor))
                pass_acc = np.clip(rng.normal(0.74, 0.07), 0.5, 0.9)
            tackles = int(rng.poisson(0.6 * mins_factor))
            interceptions = int(rng.poisson(0.4 * mins_factor))
            blocks = int(rng.poisson(0.2 * mins_factor))

        shots_on_target = int(np.clip(rng.binomial(max(shots, 0), 0.38), 0, shots))
        passes_attempted = int(rng.poisson((28 if position != "Goalkeeper" else 20) * mins_factor))
        passes_completed = int(np.clip(rng.binomial(max(passes_attempted, 0), pass_acc), 0, passes_attempted))
        dribbles_completed = int(np.clip(rng.binomial(max(dribbles_att, 0), rng.uniform(0.45, 0.75)), 0, dribbles_att))
        aerial_won = int(np.clip(rng.binomial(max(aerial_total, 0), rng.uniform(0.4, 0.65)), 0, aerial_total))
        fouls_committed = int(rng.poisson(1.0 * mins_factor))
        fouls_drawn = int(rng.poisson(1.0 * mins_factor))
        yellow_cards = int(rng.poisson(0.12 * mins_factor))
        red_cards = int(rng.binomial(1, 0.02))
        base_value = {"Goalkeeper": 8, "Defender": 12, "Midfielder": 15, "Forward": 18}[position]
        market_value_eur = int(max(0.3, rng.gamma(2.0, base_value / 2)) * 1_000_000)

        rows.append(dict(
            player=name, position=position, league=league, club=club, age=age,
            minutes_played=minutes_played, goals=goals, assists=assists,
            shots=shots, shots_on_target=shots_on_target, key_passes=key_passes,
            passes_completed=passes_completed, passes_attempted=passes_attempted,
            tackles=tackles, interceptions=interceptions, blocks=blocks,
            dribbles_completed=dribbles_completed, dribbles_attempted=dribbles_att,
            aerial_duels_won=aerial_won, aerial_duels_total=aerial_total,
            fouls_committed=fouls_committed, fouls_drawn=fouls_drawn,
            yellow_cards=yellow_cards, red_cards=red_cards,
            market_value_eur=market_value_eur,
        ))

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 2. Loading + column normalization for real Kaggle CSVs
# ---------------------------------------------------------------------

# Map common Kaggle/Transfermarkt column spellings -> our canonical names.
COLUMN_ALIASES = {
    "name": "player", "player_name": "player", "full_name": "player",
    "pos": "position", "main_position": "position",
    "team": "club", "squad": "club", "current_club": "club",
    "competition": "league", "league_name": "league",
    "minutes": "minutes_played", "min": "minutes_played", "mins_played": "minutes_played",
    "goals_scored": "goals", "gls": "goals",
    "ast": "assists",
    "sh": "shots", "shots_total": "shots",
    "sot": "shots_on_target",
    "kp": "key_passes",
    "cmp": "passes_completed", "passes_cmp": "passes_completed",
    "att": "passes_attempted", "passes_att": "passes_attempted",
    "tkl": "tackles",
    "int": "interceptions",
    "blocks_total": "blocks",
    "drb_cmp": "dribbles_completed", "succ": "dribbles_completed",
    "drb_att": "dribbles_attempted", "att_drb": "dribbles_attempted",
    "aerials_won": "aerial_duels_won", "won": "aerial_duels_won",
    "aerials_total": "aerial_duels_total",
    "fouls": "fouls_committed", "fls": "fouls_committed",
    "fld": "fouls_drawn",
    "yellow": "yellow_cards", "crdy": "yellow_cards",
    "red": "red_cards", "crdr": "red_cards",
    "value_eur": "market_value_eur", "market_value": "market_value_eur",
}

REQUIRED_NUMERIC = [
    "minutes_played", "goals", "assists", "shots", "shots_on_target",
    "key_passes", "passes_completed", "passes_attempted", "tackles",
    "interceptions", "blocks", "dribbles_completed", "dribbles_attempted",
    "aerial_duels_won", "aerial_duels_total", "fouls_committed",
    "fouls_drawn", "yellow_cards", "red_cards",
]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase, strip, and alias-map columns from a raw Kaggle CSV
    onto our canonical schema. Missing numeric columns are filled with 0
    so the app degrades gracefully instead of crashing.
    """
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={k: v for k, v in COLUMN_ALIASES.items() if k in df.columns})

    if "player" not in df.columns:
        df["player"] = [f"Player {i+1}" for i in range(len(df))]
    if "position" not in df.columns:
        df["position"] = "Unknown"
    if "league" not in df.columns:
        df["league"] = "Unknown"
    if "club" not in df.columns:
        df["club"] = "Unknown"
    if "age" not in df.columns:
        df["age"] = np.nan
    if "market_value_eur" not in df.columns:
        df["market_value_eur"] = np.nan

    for col in REQUIRED_NUMERIC:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df


def load_data(uploaded_file=None, n_sample: int = 400) -> pd.DataFrame:
    """Load a user-uploaded CSV if provided, else fall back to synthetic data."""
    if uploaded_file is not None:
        raw = pd.read_csv(uploaded_file)
        return normalize_columns(raw)
    return generate_sample_data(n_players=n_sample)


# ---------------------------------------------------------------------
# 3. Feature engineering: per-90 metrics
# ---------------------------------------------------------------------

def engineer_features(df: pd.DataFrame, min_minutes: int = 300) -> pd.DataFrame:
    """Add per-90 and rate-based metrics. Filters out players below
    `min_minutes` since per-90 stats are noisy on tiny samples.
    """
    df = df[df["minutes_played"] >= min_minutes].copy()
    if df.empty:
        return df

    nineties = (df["minutes_played"] / 90.0).replace(0, np.nan)

    df["goals_p90"] = df["goals"] / nineties
    df["assists_p90"] = df["assists"] / nineties
    df["shots_p90"] = df["shots"] / nineties
    df["key_passes_p90"] = df["key_passes"] / nineties
    df["tackles_p90"] = df["tackles"] / nineties
    df["interceptions_p90"] = df["interceptions"] / nineties
    df["blocks_p90"] = df["blocks"] / nineties
    df["dribbles_p90"] = df["dribbles_completed"] / nineties
    df["aerial_p90"] = df["aerial_duels_won"] / nineties
    df["fouls_drawn_p90"] = df["fouls_drawn"] / nineties

    df["pass_accuracy"] = np.where(
        df["passes_attempted"] > 0,
        df["passes_completed"] / df["passes_attempted"], 0
    )
    df["shot_accuracy"] = np.where(
        df["shots"] > 0, df["shots_on_target"] / df["shots"], 0
    )
    df["dribble_success_rate"] = np.where(
        df["dribbles_attempted"] > 0,
        df["dribbles_completed"] / df["dribbles_attempted"], 0
    )
    df["aerial_win_rate"] = np.where(
        df["aerial_duels_total"] > 0,
        df["aerial_duels_won"] / df["aerial_duels_total"], 0
    )

    df = df.fillna(0)
    return df


# Default feature set used for clustering. Chosen to represent attacking
# output, creativity, defensive work-rate, dribbling, and aerial presence
# without heavily overweighting any single phase of play.
DEFAULT_CLUSTER_FEATURES = [
    "goals_p90", "assists_p90", "shots_p90", "key_passes_p90",
    "tackles_p90", "interceptions_p90", "dribbles_p90", "aerial_p90",
    "pass_accuracy", "dribble_success_rate",
]


# ---------------------------------------------------------------------
# 4. Standardization + K-Means clustering
# ---------------------------------------------------------------------

def run_clustering(df: pd.DataFrame, features: list, k: int, seed: int = RANDOM_STATE):
    """Standardize selected features and run K-Means.

    Returns:
        df_out: original df + cluster label + 2D PCA coords
        scaler, kmeans: fitted objects
        centroids_df: cluster centroids in original (unstandardized-scale z-score) space
    """
    features = [f for f in features if f in df.columns]
    X = df[features].fillna(0).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k = max(2, min(k, len(df) - 1)) if len(df) > 2 else 2
    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X_scaled)

    df_out = df.copy()
    df_out["cluster"] = labels.astype(str)
    df_out["pca_x"] = coords[:, 0]
    df_out["pca_y"] = coords[:, 1]

    centroids_df = pd.DataFrame(kmeans.cluster_centers_, columns=features)
    centroids_df.index.name = "cluster"
    centroids_df.index = centroids_df.index.astype(str)

    explained_var = pca.explained_variance_ratio_
    return df_out, scaler, kmeans, centroids_df, explained_var


def label_clusters(centroids_df: pd.DataFrame, top_n: int = 2) -> dict:
    """Auto-generate a human-readable style label per cluster based on
    its top standardized (z-score) features, e.g. 'Poacher (goals, shots)'.
    """
    readable = {
        "goals_p90": "Goal Threat", "assists_p90": "Chance Creation",
        "shots_p90": "High Shot Volume", "key_passes_p90": "Playmaking",
        "tackles_p90": "Tackling", "interceptions_p90": "Reading the Game",
        "dribbles_p90": "Dribbling", "aerial_p90": "Aerial Presence",
        "pass_accuracy": "Passing Precision", "dribble_success_rate": "1v1 Success",
        "blocks_p90": "Shot Blocking", "fouls_drawn_p90": "Drawing Fouls",
    }
    labels = {}
    for cluster, row in centroids_df.iterrows():
        top_feats = row.sort_values(ascending=False).head(top_n).index.tolist()
        tags = [readable.get(f, f) for f in top_feats]
        labels[cluster] = " + ".join(tags)
    return labels
