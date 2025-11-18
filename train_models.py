import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os


DATA_PATH = "data_in/orders.csv"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)


def load_and_prepare_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df = df.sort_values(["client_id", "article_id", "order_date"])

    df["day_of_week"] = df["order_date"].dt.dayofweek
    df["month"] = df["order_date"].dt.month

    return df


def engineer_anomaly_features(df):
    """
    Crée des features statistiques par (client, article) pour détecter les anomalies.
    """
    df = df.copy()
    
    # Statistiques historiques par (client, article)
    stats = df.groupby(["client_id", "article_id"])["quantity"].agg([
        ("qty_mean", "mean"),
        ("qty_std", "std"),
        ("qty_min", "min"),
        ("qty_max", "max"),
        ("qty_median", "median")
    ]).reset_index()
    
    # Remplacer std=0 par une petite valeur pour éviter division par zéro
    stats["qty_std"] = stats["qty_std"].fillna(1).replace(0, 1)
    
    df = df.merge(stats, on=["client_id", "article_id"], how="left")
    
    # Features dérivées : écart à la moyenne, z-score
    df["qty_deviation"] = df["quantity"] - df["qty_mean"]
    df["qty_zscore"] = df["qty_deviation"] / df["qty_std"]
    
    # Ratio par rapport au min/max
    df["qty_ratio_to_max"] = df["quantity"] / df["qty_max"]
    
    return df


def train_anomaly_model(df):
    """
    Modèle d'anomalie amélioré avec features statistiques.
    """
    
    # Engineering des features
    df_eng = engineer_anomaly_features(df)
    
    # Features pour l'anomalie
    feature_cols = [
        "client_id", "article_id",
        "quantity", "qty_mean", "qty_std", "qty_zscore",
        "qty_deviation", "qty_ratio_to_max",
        "day_of_week", "month"
    ]
    
    X = df_eng[feature_cols]
    
    categorical_features = ["client_id", "article_id"]
    numeric_features = [
        "quantity", "qty_mean", "qty_std", "qty_zscore",
        "qty_deviation", "qty_ratio_to_max",
        "day_of_week", "month"
    ]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ]
    )
    
    # Sensibilité accrue aux anomalies via un taux de contamination plus élevé
    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=0.1,  # ~10% d'anomalies attendues
        random_state=42,
        max_samples="auto",
        bootstrap=True,
    )
    
    anomaly_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", iso_forest)
        ]
    )
    
    anomaly_pipeline.fit(X)
    
    joblib.dump(anomaly_pipeline, os.path.join(MODELS_DIR, "anomaly_model.joblib"))
    print("✓ Modèle d'anomalie entraîné et sauvegardé.")
    
    # Stats pour validation
    preds = anomaly_pipeline.predict(X)
    n_anomalies = (preds == -1).sum()
    print(f"  → Anomalies détectées sur train : {n_anomalies}/{len(X)} ({100*n_anomalies/len(X):.1f}%)")
    
    return anomaly_pipeline


def build_next_order_dataset(df):
    """
    Amélioration : ajoute des features de régularité historique.
    """
    df = df.sort_values(["client_id", "article_id", "order_date"]).copy()
    
    # Date et quantité de la prochaine commande
    df["next_order_date"] = df.groupby(["client_id", "article_id"])["order_date"].shift(-1)
    df["next_quantity"] = df.groupby(["client_id", "article_id"])["quantity"].shift(-1)
    
    # Délai jusqu'à prochaine commande
    df["days_to_next"] = (df["next_order_date"] - df["order_date"]).dt.days
    
    # Feature : délai depuis la commande précédente (pour détecter la régularité)
    df["prev_order_date"] = df.groupby(["client_id", "article_id"])["order_date"].shift(1)
    df["days_since_prev"] = (df["order_date"] - df["prev_order_date"]).dt.days
    
    # Statistiques de régularité par (client, article)
    delay_stats = df.groupby(["client_id", "article_id"])["days_since_prev"].agg([
        ("avg_delay", "mean"),
        ("std_delay", "std")
    ]).reset_index()
    delay_stats["std_delay"] = delay_stats["std_delay"].fillna(0)
    
    df = df.merge(delay_stats, on=["client_id", "article_id"], how="left")
    
    # On enlève les lignes sans commande suivante
    train_df = df.dropna(subset=["days_to_next", "next_quantity"]).copy()
    train_df["days_to_next"] = train_df["days_to_next"].astype(int)
    
    # Features pour la régression
    feature_cols = [
        "client_id", "article_id",
        "quantity",
        "day_of_week", "month",
        "days_since_prev",  # Nouveau
        "avg_delay",        # Nouveau
        "std_delay"         # Nouveau
    ]
    
    X = train_df[feature_cols]
    y = train_df[["days_to_next", "next_quantity"]]

    # Suppression des lignes contenant encore des NaN dans les features/targets
    mask_not_na = X.notna().all(axis=1) & y.notna().all(axis=1)
    X = X[mask_not_na]
    y = y[mask_not_na]

    return X, y


def train_next_order_model(df):
    X, y = build_next_order_dataset(df)
    
    categorical_features = ["client_id", "article_id"]
    numeric_features = [
        "quantity", "day_of_week", "month",
        "days_since_prev", "avg_delay", "std_delay"
    ]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ]
    )
    
    reg_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,  # Limitation pour éviter l'overfitting
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    
    reg_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", reg_model)
        ]
    )
    
    reg_pipeline.fit(X, y)
    
    joblib.dump(reg_pipeline, os.path.join(MODELS_DIR, "next_order_model.joblib"))
    print("✓ Modèle de prédiction de prochaine commande entraîné et sauvegardé.")
    
    # Score pour validation
    score = reg_pipeline.score(X, y)
    print(f"  → R² score sur train : {score:.3f}")
    
    return reg_pipeline


if __name__ == "__main__":
    df = load_and_prepare_data(DATA_PATH)
    print(f"Données chargées : {len(df)} lignes")
    print(f"Période : {df['order_date'].min()} → {df['order_date'].max()}")
    print()
    
    anomaly_model = train_anomaly_model(df)
    print()
    next_order_model = train_next_order_model(df)
    print()
    print("✓ Entraînement terminé.")
