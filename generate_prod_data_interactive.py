"""
Script interactif pour générer des données de production simulées
Usage: python generate_prod_data_interactive.py
"""

import numpy as np
import pandas as pd
from datetime import datetime
import os


def generate_orders_for_client(
    start_date: str,
    end_date: str,
    client_id: str,
    output_path: str,
    avg_orders_per_day: float = 3.0,
    n_articles: int = 20,
    random_state: int = 123,
    no_order_after_date: str | None = None,
    fraction_articles_stopped: float = 0.3,
    anomaly_rate: float = 0.3,
) -> pd.DataFrame:

    rng = np.random.default_rng(random_state)

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    articles = [f"A{str(i+1).zfill(3)}" for i in range(n_articles)]

    stopped_articles = set()
    stop_date = None
    if no_order_after_date is not None:
        stop_date = pd.to_datetime(no_order_after_date)
        n_stopped = max(1, int(len(articles) * fraction_articles_stopped))
        stopped_articles = set(rng.choice(articles, size=n_stopped, replace=False))

    base_prices = {art: rng.uniform(0.5, 20.0) for art in articles}

    rows = []

    for day in dates:
        n_orders_today = rng.poisson(avg_orders_per_day)

        for _ in range(n_orders_today):
            article_id = rng.choice(articles)

            if stop_date is not None and day > stop_date and article_id in stopped_articles:
                continue

            base_q = rng.integers(5, 200)
            quantity = rng.normal(loc=base_q, scale=base_q * 0.3)
            quantity = max(1, int(round(quantity)))

            price = rng.normal(
                loc=base_prices[article_id],
                scale=base_prices[article_id] * 0.05
            )
            price = round(max(0.1, price), 2)

            # Injection d'anomalies
            if rng.random() < anomaly_rate:
                if rng.random() < 0.5:
                    quantity = quantity * 10
                else:
                    price = round(price * 5, 2)

            rows.append({
                "client_id": client_id,
                "article_id": article_id,
                "order_date": day,
                "quantity": quantity,
                "unit_price": price
            })

    df = pd.DataFrame(rows)
    df = df.sort_values("order_date")
    
    # Créer le dossier si nécessaire
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    df.to_csv(output_path, index=False)

    return df


def interactive_config():
    """Interface interactive pour configurer la génération"""
    
    print("="*80)
    print("🎯 GÉNÉRATEUR DE DONNÉES DE PRODUCTION SIMULÉES")
    print("="*80)
    
    # Mode de configuration
    print("\nMode de configuration :")
    print("  1. Rapide (valeurs par défaut)")
    print("  2. Personnalisé (choix détaillés)")
    print("  3. Scénarios prédéfinis")
    
    mode = input("\nChoix (1/2/3) : ").strip() or "1"
    
    if mode == "3":
        return select_scenario()
    elif mode == "2":
        return custom_config()
    else:
        return default_config()


def default_config():
    """Configuration par défaut"""
    print("\n✓ Configuration rapide sélectionnée")
    
    return {
        "start_date": "2025-01-01",
        "end_date": "2025-03-31",
        "client_id": "C001",
        "output_path": "data_in/commandes_C001_Q1_2025.csv",
        "avg_orders_per_day": 5.0,
        "n_articles": 20,
        "no_order_after_date": "2025-02-01",
        "fraction_articles_stopped": 0.5,
        "anomaly_rate": 0.3,
        "random_state": 1234
    }


def custom_config():
    """Configuration personnalisée"""
    print("\n🔧 Configuration personnalisée")
    print("-" * 80)
    
    config = {}
    
    # Dates
    print("\n📅 PÉRIODE")
    config["start_date"] = input("Date début (YYYY-MM-DD) [2025-01-01] : ").strip() or "2025-01-01"
    config["end_date"] = input("Date fin (YYYY-MM-DD) [2025-03-31] : ").strip() or "2025-03-31"
    
    # Client
    print("\n👤 CLIENT")
    config["client_id"] = input("ID client [C001] : ").strip() or "C001"
    
    # Fichier de sortie
    print("\n💾 FICHIER DE SORTIE")
    default_path = f"data_in/commandes_{config['client_id']}_Q1_2025.csv"
    config["output_path"] = input(f"Chemin [{default_path}] : ").strip() or default_path
    
    # Volume
    print("\n📊 VOLUME DE DONNÉES")
    orders_input = input("Commandes par jour en moyenne [5.0] : ").strip()
    config["avg_orders_per_day"] = float(orders_input) if orders_input else 5.0
    
    articles_input = input("Nombre d'articles différents [20] : ").strip()
    config["n_articles"] = int(articles_input) if articles_input else 20
    
    # Anomalies
    print("\n🚨 ANOMALIES")
    anom_input = input("Taux d'anomalies (0.0-1.0) [0.3 = 30%] : ").strip()
    config["anomaly_rate"] = float(anom_input) if anom_input else 0.3
    
    # Commandes manquantes
    print("\n⚠️  COMMANDES MANQUANTES")
    stop_date = input("Date d'arrêt (YYYY-MM-DD) [2025-02-01 ou 'none'] : ").strip()
    config["no_order_after_date"] = stop_date if stop_date.lower() != "none" else None
    
    if config["no_order_after_date"]:
        frac_input = input("Fraction d'articles arrêtés (0.0-1.0) [0.5 = 50%] : ").strip()
        config["fraction_articles_stopped"] = float(frac_input) if frac_input else 0.5
    else:
        config["fraction_articles_stopped"] = 0.0
    
    config["random_state"] = 1234
    
    return config


def select_scenario():
    """Scénarios prédéfinis"""
    print("\n🎭 SCÉNARIOS PRÉDÉFINIS")
    print("-" * 80)
    print("  1. Test rapide (1 mois, beaucoup d'anomalies)")
    print("  2. Réaliste (3 mois, anomalies modérées)")
    print("  3. Données propres (3 mois, peu d'anomalies)")
    print("  4. Longue période (12 mois, pour tests de prédiction)")
    print("  5. Stress test (1 mois, 50% d'anomalies)")
    
    choice = input("\nChoix (1-5) : ").strip() or "2"
    
    scenarios = {
        "1": {
            "name": "Test rapide",
            "start_date": "2025-01-01",
            "end_date": "2025-01-31",
            "client_id": "C001",
            "output_path": "data_in/test_rapide.csv",
            "avg_orders_per_day": 10.0,
            "n_articles": 15,
            "no_order_after_date": "2025-01-15",
            "fraction_articles_stopped": 0.7,
            "anomaly_rate": 0.4,
            "random_state": 1234
        },
        "2": {
            "name": "Réaliste",
            "start_date": "2025-01-01",
            "end_date": "2025-03-31",
            "client_id": "C001",
            "output_path": "data_in/commandes_realiste.csv",
            "avg_orders_per_day": 5.0,
            "n_articles": 20,
            "no_order_after_date": "2025-02-01",
            "fraction_articles_stopped": 0.3,
            "anomaly_rate": 0.15,
            "random_state": 1234
        },
        "3": {
            "name": "Données propres",
            "start_date": "2025-01-01",
            "end_date": "2025-03-31",
            "client_id": "C001",
            "output_path": "data_in/commandes_propres.csv",
            "avg_orders_per_day": 5.0,
            "n_articles": 20,
            "no_order_after_date": None,
            "fraction_articles_stopped": 0.0,
            "anomaly_rate": 0.05,
            "random_state": 1234
        },
        "4": {
            "name": "Longue période",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
            "client_id": "C001",
            "output_path": "data_in/commandes_longue_periode.csv",
            "avg_orders_per_day": 4.0,
            "n_articles": 25,
            "no_order_after_date": "2024-10-01",
            "fraction_articles_stopped": 0.2,
            "anomaly_rate": 0.1,
            "random_state": 1234
        },
        "5": {
            "name": "Stress test",
            "start_date": "2025-01-01",
            "end_date": "2025-01-31",
            "client_id": "C001",
            "output_path": "data_in/stress_test.csv",
            "avg_orders_per_day": 15.0,
            "n_articles": 30,
            "no_order_after_date": "2025-01-20",
            "fraction_articles_stopped": 0.6,
            "anomaly_rate": 0.5,
            "random_state": 1234
        }
    }
    
    config = scenarios.get(choice, scenarios["2"])
    print(f"\n✓ Scénario sélectionné : {config['name']}")
    
    return config


def display_summary(config, df):
    """Affiche un résumé des données générées"""
    
    print("\n" + "="*80)
    print("📊 RÉSUMÉ DES DONNÉES GÉNÉRÉES")
    print("="*80)
    
    print(f"\n✓ Fichier créé : {config['output_path']}")
    print(f"✓ Nombre de commandes : {len(df)}")
    print(f"✓ Période : {df['order_date'].min().date()} → {df['order_date'].max().date()}")
    print(f"✓ Client(s) : {df['client_id'].unique()}")
    print(f"✓ Articles : {len(df['article_id'].unique())}")
    
    # Statistiques sur les anomalies potentielles
    stats = df.groupby("article_id")["quantity"].agg(["mean", "std"])
    df_merged = df.merge(stats, on="article_id", suffixes=("", "_mean"))
    df_merged["z_score"] = (df_merged["quantity"] - df_merged["mean"]) / df_merged["std"].replace(0, 1)
    
    n_potential_anomalies = (abs(df_merged["z_score"]) > 3).sum()
    
    print(f"\n🚨 Anomalies potentielles (|z-score| > 3) : {n_potential_anomalies}")
    print(f"   → {100*n_potential_anomalies/len(df):.1f}% du total")
    
    # Commandes manquantes
    if config["no_order_after_date"]:
        cutoff = pd.Timestamp(config["no_order_after_date"])
        last_orders = df.groupby("article_id")["order_date"].max()
        stopped = last_orders[last_orders < cutoff]
        
        print(f"\n⚠️  Articles sans commande après {cutoff.date()} : {len(stopped)}")
        if len(stopped) > 0 and len(stopped) <= 5:
            print(f"   → Articles : {', '.join(stopped.index)}")
    
    print("\n" + "="*80)
    print("✅ Génération terminée avec succès !")
    print("="*80)
    
    print("\n📝 Prochaines étapes :")
    print("  1. Vérifiez le fichier généré")
    print("  2. Utilisez-le dans l'app Streamlit (app_fixed.py)")
    print("  3. Ou validez-le avec validate_anomalies.py")


def main():
    try:
        # Configuration
        config = interactive_config()
        
        # Confirmation
        print("\n" + "="*80)
        print("📋 CONFIGURATION")
        print("="*80)
        for key, value in config.items():
            if key != "random_state":
                print(f"  {key:30s} : {value}")
        
        confirm = input("\nGénérer les données ? (o/n) [o] : ").strip().lower()
        
        if confirm == "n":
            print("❌ Génération annulée")
            return
        
        # Génération
        print("\n🔄 Génération en cours...")
        
        # On ne passe à la fonction que les paramètres attendus
        gen_kwargs = {
            k: v for k, v in config.items()
            if k not in {"name"}  # 'name' sert uniquement pour l'affichage des scénarios
        }
        df = generate_orders_for_client(**gen_kwargs)
        
        # Résumé
        display_summary(config, df)
        
        # Afficher aperçu
        print("\n📄 Aperçu des données :")
        print(df.head(10).to_string(index=False))
        
    except KeyboardInterrupt:
        print("\n\n❌ Génération interrompue par l'utilisateur")
    except Exception as e:
        print(f"\n❌ Erreur : {e}")
        raise


if __name__ == "__main__":
    main()
