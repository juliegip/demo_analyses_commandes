import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns


DATA_PATH = "data_in/orders.csv"
MODELS_DIR = "models"
ANOMALY_MODEL_PATH = os.path.join(MODELS_DIR, "anomaly_model.joblib")
VALIDATION_FILE = "data_in/anomaly_validation.csv"


def engineer_anomaly_features(df):
    """Même fonction que dans train_models_fixed.py"""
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


def load_and_detect():
    """Charge les données et détecte les anomalies"""
    df = pd.read_csv(DATA_PATH)
    df["order_date"] = pd.to_datetime(df["order_date"])
    # Ajouter les mêmes features temporelles que dans train_models.py
    df["day_of_week"] = df["order_date"].dt.dayofweek
    df["month"] = df["order_date"].dt.month
    df = df.sort_values(["client_id", "article_id", "order_date"])
    
    # Charger le modèle
    anomaly_model = joblib.load(ANOMALY_MODEL_PATH)
    
    # Features engineering
    df_eng = engineer_anomaly_features(df)
    
    feature_cols = [
        "client_id", "article_id",
        "quantity", "qty_mean", "qty_std", "qty_zscore",
        "qty_deviation", "qty_ratio_to_max",
        "day_of_week", "month"
    ]
    
    X = df_eng[feature_cols]
    
    # Prédictions
    preds = anomaly_model.predict(X)
    scores = anomaly_model.decision_function(X)
    
    df_eng["is_anomaly"] = (preds == -1)
    df_eng["anomaly_score"] = scores
    
    return df_eng, anomaly_model


def create_validation_dataset(df, n_samples=50, stratify=True):
    """
    Crée un échantillon de données à valider manuellement.
    
    Args:
        n_samples: nombre total d'échantillons
        stratify: si True, équilibre anomalies/normaux
    """
    
    if stratify:
        # 50% d'anomalies détectées, 50% de cas normaux
        anomalies = df[df["is_anomaly"]].copy()
        normals = df[~df["is_anomaly"]].copy()
        
        n_anom = min(n_samples // 2, len(anomalies))
        n_norm = n_samples - n_anom
        
        # Prendre les anomalies les plus "extrêmes" (score le plus négatif)
        sample_anom = anomalies.nsmallest(n_anom, "anomaly_score")
        
        # Prendre des normaux variés (aléatoire)
        sample_norm = normals.sample(n=min(n_norm, len(normals)), random_state=42)
        
        validation_sample = pd.concat([sample_anom, sample_norm])
    else:
        validation_sample = df.sample(n=min(n_samples, len(df)), random_state=42)
    
    # Mélanger
    validation_sample = validation_sample.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Ajouter colonnes de validation
    validation_sample["validated"] = False
    validation_sample["is_true_anomaly"] = None  # À remplir manuellement
    validation_sample["validation_comment"] = ""
    
    return validation_sample


def display_validation_interface(df_val, start_idx=0):
    """Interface simple pour validation manuelle dans le terminal"""
    
    print("\n" + "="*80)
    print("🔍 VALIDATION MANUELLE DES ANOMALIES")
    print("="*80)
    print("\nInstructions:")
    print("  - Pour chaque ligne, indiquez si c'est une VRAIE anomalie (o/n)")
    print("  - Vous pouvez ajouter un commentaire (optionnel)")
    print("  - Tapez 'q' pour quitter et sauvegarder")
    print("  - Tapez 's' pour passer cette ligne")
    print("="*80 + "\n")
    
    for idx in range(start_idx, len(df_val)):
        row = df_val.iloc[idx]
        
        # Afficher le contexte
        print(f"\n📋 LIGNE {idx + 1}/{len(df_val)}")
        print("-" * 80)
        print(f"Client       : {row['client_id']}")
        print(f"Article      : {row['article_id']}")
        print(f"Date         : {row['order_date']}")
        print(f"Quantité     : {row['quantity']:.0f}")
        print(f"Prix unitaire: {row['unit_price']:.2f}€")
        print("-" * 80)
        print(f"Quantité moyenne (historique) : {row['qty_mean']:.1f}")
        print(f"Écart-type                     : {row['qty_std']:.1f}")
        print(f"Z-score                        : {row['qty_zscore']:.2f}")
        print(f"Score d'anomalie (modèle)      : {row['anomaly_score']:.3f}")
        print(f"Prédiction modèle              : {'🚨 ANOMALIE' if row['is_anomaly'] else '✅ NORMAL'}")
        print("-" * 80)
        
        # Demander validation
        while True:
            response = input("\n❓ Est-ce une VRAIE anomalie ? (o/n/s=skip/q=quit) : ").lower().strip()
            
            if response == 'q':
                print("\n💾 Sauvegarde et sortie...")
                return df_val, idx
            elif response == 's':
                break
            elif response in ['o', 'n']:
                df_val.at[idx, "validated"] = True
                df_val.at[idx, "is_true_anomaly"] = (response == 'o')
                
                # Demander un commentaire
                comment = input("💬 Commentaire (optionnel, Enter pour passer) : ").strip()
                if comment:
                    df_val.at[idx, "validation_comment"] = comment
                
                print(f"✅ Validé : {'ANOMALIE' if response == 'o' else 'NORMAL'}")
                break
            else:
                print("⚠️  Réponse invalide. Utilisez 'o', 'n', 's' ou 'q'")
    
    print("\n✅ Validation complète !")
    return df_val, len(df_val)


def save_validation(df_val, filepath=VALIDATION_FILE):
    """Sauvegarde les validations"""
    # Garder uniquement les lignes validées
    df_validated = df_val[df_val["validated"]].copy()
    
    if os.path.exists(filepath):
        # Fusionner avec les validations existantes
        df_existing = pd.read_csv(filepath)
        df_combined = pd.concat([df_existing, df_validated]).drop_duplicates(
            subset=["client_id", "article_id", "order_date"],
            keep="last"
        )
        df_combined.to_csv(filepath, index=False)
        print(f"💾 {len(df_validated)} validations ajoutées à {filepath}")
    else:
        df_validated.to_csv(filepath, index=False)
        print(f"💾 {len(df_validated)} validations sauvegardées dans {filepath}")


def compute_metrics(df_val):
    """Calcule les métriques de performance du modèle"""
    df_validated = df_val[df_val["validated"]].copy()
    
    if len(df_validated) == 0:
        print("⚠️  Aucune validation disponible")
        return
    
    print("\n" + "="*80)
    print("📊 MÉTRIQUES DE PERFORMANCE")
    print("="*80)
    
    # Matrice de confusion
    y_true = df_validated["is_true_anomaly"]
    y_pred = df_validated["is_anomaly"]
    
    tp = ((y_true == True) & (y_pred == True)).sum()
    tn = ((y_true == False) & (y_pred == False)).sum()
    fp = ((y_true == False) & (y_pred == True)).sum()
    fn = ((y_true == True) & (y_pred == False)).sum()
    
    print(f"\nNombre de validations : {len(df_validated)}")
    print("\nMatrice de confusion:")
    print(f"  Vrais Positifs  (TP) : {tp} - Anomalies correctement détectées")
    print(f"  Vrais Négatifs  (TN) : {tn} - Normaux correctement identifiés")
    print(f"  Faux Positifs   (FP) : {fp} - Normaux classés comme anomalies")
    print(f"  Faux Négatifs   (FN) : {fn} - Anomalies manquées")
    
    # Métriques
    if (tp + fp) > 0:
        precision = tp / (tp + fp)
        print(f"\n✓ Précision    : {precision:.2%} (des anomalies détectées, combien sont vraies)")
    else:
        precision = 0
        print(f"\n✗ Précision    : N/A (aucune anomalie détectée)")
    
    if (tp + fn) > 0:
        recall = tp / (tp + fn)
        print(f"✓ Rappel       : {recall:.2%} (des vraies anomalies, combien détectées)")
    else:
        recall = 0
        print(f"✗ Rappel       : N/A (aucune vraie anomalie)")
    
    if precision + recall > 0:
        f1 = 2 * (precision * recall) / (precision + recall)
        print(f"✓ F1-Score     : {f1:.2%} (moyenne harmonique)")
    else:
        print(f"✗ F1-Score     : N/A")
    
    if (tp + tn + fp + fn) > 0:
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        print(f"✓ Accuracy     : {accuracy:.2%} (taux global de bonnes prédictions)")
    
    # Recommandations
    print("\n" + "="*80)
    print("💡 RECOMMANDATIONS")
    print("="*80)
    
    if fp > tp:
        print("⚠️  TROP DE FAUX POSITIFS")
        print("   → Le modèle crie au loup trop souvent")
        print("   → Réduisez la contamination (ex: 0.01 au lieu de 0.02)")
        print("   → Ou augmentez les seuils de décision")
    
    if fn > tp:
        print("⚠️  TROP DE FAUX NÉGATIFS")
        print("   → Le modèle manque des vraies anomalies")
        print("   → Augmentez la contamination (ex: 0.05 au lieu de 0.02)")
        print("   → Ou ajoutez plus de features discriminantes")
    
    if precision > 0.8 and recall > 0.8:
        print("✅ EXCELLENT ! Le modèle est bien calibré")
    elif precision > 0.7 and recall > 0.7:
        print("✓ BON. Le modèle est utilisable en production")
    else:
        print("⚠️  PERFECTIBLE. Continuez les validations pour améliorer le calibrage")
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1 if precision + recall > 0 else 0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn
    }


def plot_validation_analysis(df_val):
    """Visualise les résultats de validation"""
    df_validated = df_val[df_val["validated"]].copy()
    
    if len(df_validated) == 0:
        print("Aucune validation à visualiser")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Distribution des scores par classe réelle
    ax = axes[0, 0]
    for label, color in [(True, "red"), (False, "green")]:
        data = df_validated[df_validated["is_true_anomaly"] == label]["anomaly_score"]
        ax.hist(data, bins=20, alpha=0.6, label=f"{'Anomalies' if label else 'Normaux'}", 
                color=color, edgecolor="black")
    ax.set_xlabel("Score d'anomalie (plus négatif = plus anormal)")
    ax.set_ylabel("Fréquence")
    ax.set_title("Distribution des scores par classe réelle")
    ax.legend()
    ax.axvline(0, color="black", linestyle="--", label="Seuil par défaut")
    
    # 2. Z-scores des vraies vs fausses anomalies
    ax = axes[0, 1]
    df_validated.boxplot(column="qty_zscore", by="is_true_anomaly", ax=ax)
    ax.set_xlabel("Vraie anomalie ?")
    ax.set_ylabel("Z-score de quantité")
    ax.set_title("Z-score : Vraies vs Fausses anomalies")
    plt.suptitle("")
    
    # 3. Confusion matrix visuelle
    ax = axes[1, 0]
    y_true = df_validated["is_true_anomaly"]
    y_pred = df_validated["is_anomaly"]
    
    tp = ((y_true == True) & (y_pred == True)).sum()
    tn = ((y_true == False) & (y_pred == False)).sum()
    fp = ((y_true == False) & (y_pred == True)).sum()
    fn = ((y_true == True) & (y_pred == False)).sum()
    
    confusion = np.array([[tn, fp], [fn, tp]])
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Prédit Normal", "Prédit Anomalie"],
                yticklabels=["Vrai Normal", "Vraie Anomalie"])
    ax.set_title("Matrice de confusion")
    
    # 4. Distribution des quantités
    ax = axes[1, 1]
    for label, color in [(True, "red"), (False, "green")]:
        data = df_validated[df_validated["is_true_anomaly"] == label]
        ax.scatter(data["qty_mean"], data["quantity"], 
                  alpha=0.6, label=f"{'Anomalies' if label else 'Normaux'}", 
                  color=color, s=50)
    ax.plot([0, df_validated["qty_mean"].max()], 
            [0, df_validated["qty_mean"].max()], 
            'k--', alpha=0.3, label="y=x")
    ax.set_xlabel("Quantité moyenne historique")
    ax.set_ylabel("Quantité observée")
    ax.set_title("Quantité observée vs moyenne")
    ax.legend()
    
    plt.tight_layout()
    plt.savefig("output/validation_analysis.png", dpi=150, bbox_inches="tight")
    print("\n📊 Graphiques sauvegardés : validation_analysis.png")
    plt.show()


def suggest_contamination(metrics):
    """Suggère un nouveau paramètre de contamination"""
    if metrics["fp"] > metrics["tp"] * 2:
        new_contam = 0.01
        print(f"\n💡 Essayez contamination={new_contam} (réduire les faux positifs)")
    elif metrics["fn"] > metrics["tp"]:
        new_contam = 0.05
        print(f"\n💡 Essayez contamination={new_contam} (détecter plus d'anomalies)")
    else:
        print("\n✅ La contamination actuelle semble appropriée")


def main():
    print("🔍 Chargement des données et détection des anomalies...")
    df, model = load_and_detect()
    
    print(f"✓ {len(df)} commandes chargées")
    print(f"✓ {df['is_anomaly'].sum()} anomalies détectées par le modèle ({100*df['is_anomaly'].mean():.1f}%)")
    
    # Vérifier si des validations existent déjà
    if os.path.exists(VALIDATION_FILE):
        print(f"\n📂 Fichier de validation trouvé : {VALIDATION_FILE}")
        choice = input("Voulez-vous (c)ontinuer la validation ou (r)ecommencer ? (c/r) : ").lower()
        
        if choice == 'r':
            os.remove(VALIDATION_FILE)
            print("🗑️  Anciennes validations supprimées")
        else:
            # Charger et afficher les métriques existantes
            df_existing = pd.read_csv(VALIDATION_FILE)
            print(f"\n✓ {len(df_existing)} validations déjà effectuées")
            
            # Fusionner avec les nouvelles détections
            df = df.merge(
                df_existing[["client_id", "article_id", "order_date", 
                            "is_true_anomaly", "validation_comment"]],
                on=["client_id", "article_id", "order_date"],
                how="left",
                suffixes=("", "_validated")
            )
            df["validated"] = df["is_true_anomaly"].notna()
    
    # Créer l'échantillon de validation
    print("\n📋 Création de l'échantillon de validation...")
    n_samples = int(input("Combien de lignes voulez-vous valider ? (recommandé: 30-50) : ") or "30")
    
    df_val = create_validation_dataset(df, n_samples=n_samples, stratify=True)
    print(f"✓ {len(df_val)} lignes à valider ({df_val['is_anomaly'].sum()} anomalies détectées)")
    
    # Lancer l'interface de validation
    df_val, last_idx = display_validation_interface(df_val)
    
    # Sauvegarder
    save_validation(df_val)
    
    # Calculer et afficher les métriques
    metrics = compute_metrics(df_val)
    
    # Visualiser
    if metrics:
        plot_validation_analysis(df_val)
        suggest_contamination(metrics)
    
    print("\n" + "="*80)
    print("✅ Processus de validation terminé")
    print("="*80)
    print(f"💾 Résultats sauvegardés dans : {VALIDATION_FILE}")
    print(f"📊 Graphiques sauvegardés dans : validation_analysis.png")
    print("\nProchaine étape : ré-entraîner le modèle avec les insights obtenus")


if __name__ == "__main__":
    main()
