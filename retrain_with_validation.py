import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
import joblib
import os


DATA_PATH = "data_in/orders.csv"
MODELS_DIR = "models"
VALIDATION_FILE = "data_in/anomaly_validation.csv"
os.makedirs(MODELS_DIR, exist_ok=True)


def engineer_anomaly_features(df):
    """Feature engineering pour anomalies"""
    df = df.copy()
    
    stats = df.groupby(["client_id", "article_id"])["quantity"].agg([
        ("qty_mean", "mean"),
        ("qty_std", "std"),
        ("qty_min", "min"),
        ("qty_max", "max"),
        ("qty_median", "median")
    ]).reset_index()
    
    stats["qty_std"] = stats["qty_std"].fillna(1).replace(0, 1)
    df = df.merge(stats, on=["client_id", "article_id"], how="left")
    
    df["qty_deviation"] = df["quantity"] - df["qty_mean"]
    df["qty_zscore"] = df["qty_deviation"] / df["qty_std"]
    df["qty_ratio_to_max"] = df["quantity"] / df["qty_max"]
    
    return df


def load_and_prepare_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df = df.sort_values(["client_id", "article_id", "order_date"])
    df["day_of_week"] = df["order_date"].dt.dayofweek
    df["month"] = df["order_date"].dt.month
    return df


def estimate_optimal_contamination(validation_file=VALIDATION_FILE):
    """
    Estime la contamination optimale basée sur les validations manuelles.
    """
    if not os.path.exists(validation_file):
        print("⚠️  Aucune validation trouvée, utilisation de la contamination par défaut (0.02)")
        return 0.02
    
    df_val = pd.read_csv(validation_file)
    
    # Taux réel d'anomalies dans les validations
    true_anomaly_rate = df_val["is_true_anomaly"].mean()
    
    print(f"📊 Taux d'anomalies dans les validations : {true_anomaly_rate:.1%}")
    
    # Arrondir à des valeurs raisonnables
    if true_anomaly_rate < 0.01:
        return 0.01
    elif true_anomaly_rate < 0.03:
        return 0.02
    elif true_anomaly_rate < 0.07:
        return 0.05
    else:
        return 0.1


def train_anomaly_model_with_tuning(df, contamination_range=None):
    """
    Entraîne le modèle d'anomalie avec recherche d'hyperparamètres.
    """
    df_eng = engineer_anomaly_features(df)
    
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
    
    # Déterminer la contamination
    if contamination_range is None:
        optimal_contam = estimate_optimal_contamination()
        contamination_values = [optimal_contam]
    else:
        contamination_values = contamination_range
    
    print(f"🔧 Test de contamination : {contamination_values}")
    
    # Tester différents modèles
    best_model = None
    best_score = -float('inf')
    best_contam = None
    
    for contam in contamination_values:
        print(f"\n  → Test contamination={contam}...")
        
        iso_forest = IsolationForest(
            n_estimators=200,
            contamination=contam,
            random_state=42,
            max_samples='auto',
            bootstrap=True
        )
        
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", iso_forest)
            ]
        )
        
        pipeline.fit(X)
        
        # Score de décision moyen (plus négatif = plus anormal)
        # On veut un bon équilibre
        scores = pipeline.decision_function(X)
        preds = pipeline.predict(X)
        
        n_anomalies = (preds == -1).sum()
        avg_score = scores.mean()
        
        print(f"    Anomalies détectées : {n_anomalies} ({100*n_anomalies/len(X):.1f}%)")
        print(f"    Score moyen : {avg_score:.3f}")
        
        # Si on a des validations, calculer la précision
        if os.path.exists(VALIDATION_FILE):
            df_val = pd.read_csv(VALIDATION_FILE)
            df_val["order_date"] = pd.to_datetime(df_val["order_date"])
            
            # Fusionner avec prédictions
            df_test = df_eng.merge(
                df_val[["client_id", "article_id", "order_date", "is_true_anomaly"]],
                on=["client_id", "article_id", "order_date"],
                how="inner"
            )
            
            if len(df_test) > 0:
                X_test = df_test[feature_cols]
                preds_test = pipeline.predict(X_test)
                
                tp = ((df_test["is_true_anomaly"] == True) & (preds_test == -1)).sum()
                fp = ((df_test["is_true_anomaly"] == False) & (preds_test == -1)).sum()
                fn = ((df_test["is_true_anomaly"] == True) & (preds_test == 1)).sum()
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                
                print(f"    Précision : {precision:.2%}")
                print(f"    Rappel    : {recall:.2%}")
                print(f"    F1-Score  : {f1:.2%}")
                
                # Utiliser F1 comme critère de sélection
                if f1 > best_score:
                    best_score = f1
                    best_model = pipeline
                    best_contam = contam
            else:
                # Sans validation, utiliser un score heuristique
                if abs(n_anomalies / len(X) - contam) < abs(best_score):
                    best_score = abs(n_anomalies / len(X) - contam)
                    best_model = pipeline
                    best_contam = contam
        else:
            # Critère par défaut sans validation
            if best_model is None:
                best_model = pipeline
                best_contam = contam
    
    print(f"\n✅ Meilleur modèle : contamination={best_contam}")
    
    # Sauvegarder
    joblib.dump(best_model, os.path.join(MODELS_DIR, "anomaly_model.joblib"))
    print(f"💾 Modèle sauvegardé : {os.path.join(MODELS_DIR, 'anomaly_model.joblib')}")
    
    return best_model


def build_next_order_dataset(df):
    """Construction dataset pour prédiction de prochaine commande"""
    df = df.sort_values(["client_id", "article_id", "order_date"]).copy()
    
    df["next_order_date"] = df.groupby(["client_id", "article_id"])["order_date"].shift(-1)
    df["next_quantity"] = df.groupby(["client_id", "article_id"])["quantity"].shift(-1)
    df["days_to_next"] = (df["next_order_date"] - df["order_date"]).dt.days
    
    df["prev_order_date"] = df.groupby(["client_id", "article_id"])["order_date"].shift(1)
    df["days_since_prev"] = (df["order_date"] - df["prev_order_date"]).dt.days
    
    delay_stats = df.groupby(["client_id", "article_id"])["days_since_prev"].agg([
        ("avg_delay", "mean"),
        ("std_delay", "std")
    ]).reset_index()
    delay_stats["std_delay"] = delay_stats["std_delay"].fillna(0)
    
    df = df.merge(delay_stats, on=["client_id", "article_id"], how="left")
    
    train_df = df.dropna(subset=["days_to_next", "next_quantity"]).copy()
    train_df["days_to_next"] = train_df["days_to_next"].astype(int)
    
    feature_cols = [
        "client_id", "article_id",
        "quantity", "day_of_week", "month",
        "days_since_prev", "avg_delay", "std_delay"
    ]
    
    X = train_df[feature_cols]
    y = train_df[["days_to_next", "next_quantity"]]

    # Supprimer toutes les lignes qui contiennent encore des NaN
    mask_not_na = X.notna().all(axis=1) & y.notna().all(axis=1)
    X = X[mask_not_na]
    y = y[mask_not_na]

    return X, y


def train_next_order_model(df):
    """Entraînement du modèle de prédiction"""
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
        max_depth=15,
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
    print("✓ Modèle de prédiction de prochaine commande sauvegardé")
    
    score = reg_pipeline.score(X, y)
    print(f"  → R² score sur train : {score:.3f}")
    
    return reg_pipeline


def main():
    print("="*80)
    print("🔧 RÉ-ENTRAÎNEMENT DES MODÈLES AVEC CALIBRAGE")
    print("="*80)
    
    # Charger données
    df = load_and_prepare_data(DATA_PATH)
    print(f"\n✓ {len(df)} commandes chargées")
    print(f"  Période : {df['order_date'].min().date()} → {df['order_date'].max().date()}")
    
    # Vérifier validations
    has_validation = os.path.exists(VALIDATION_FILE)
    if has_validation:
        df_val = pd.read_csv(VALIDATION_FILE)
        print(f"✓ {len(df_val)} validations manuelles trouvées")
        print(f"  → Taux d'anomalies réelles : {df_val['is_true_anomaly'].mean():.1%}")
    else:
        print("⚠️  Aucune validation trouvée")
        print("  → Recommandation : exécutez validate_anomalies.py d'abord")
    
    # Choix du mode d'entraînement
    print("\n" + "="*80)
    print("Mode d'entraînement:")
    print("  1. Auto (recommandé) - Utilise les validations pour optimiser")
    print("  2. Manuel - Tester plusieurs valeurs de contamination")
    print("="*80)
    
    choice = input("Choix (1/2) : ").strip() or "1"
    
    if choice == "2":
        print("\nValeurs de contamination à tester (ex: 0.01,0.02,0.05)")
        contam_input = input("Contaminations (défaut: 0.01,0.02,0.05) : ").strip()
        if contam_input:
            contamination_range = [float(x.strip()) for x in contam_input.split(",")]
        else:
            contamination_range = [0.01, 0.02, 0.05]
    else:
        contamination_range = None
    
    # Entraînement modèle d'anomalie
    print("\n" + "="*80)
    print("🤖 ENTRAÎNEMENT - Modèle d'anomalie")
    print("="*80)
    anomaly_model = train_anomaly_model_with_tuning(df, contamination_range)
    
    # Entraînement modèle de prédiction
    print("\n" + "="*80)
    print("🤖 ENTRAÎNEMENT - Modèle de prédiction")
    print("="*80)
    next_order_model = train_next_order_model(df)
    
    print("\n" + "="*80)
    print("✅ ENTRAÎNEMENT TERMINÉ")
    print("="*80)
    print(f"💾 Modèles sauvegardés dans : {MODELS_DIR}/")
    print("\nProchaine étape : Testez dans l'application Streamlit (app_fixed.py)")


if __name__ == "__main__":
    main()
