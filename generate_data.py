import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_synthetic_orders(
    start_date="2024-01-01",
    end_date="2024-12-31",
    n_clients=3,
    n_articles=20,
    n_orders=1000,
    random_state=42
):
    rng = np.random.default_rng(random_state)

    # Paramètres de base
    clients = [f"C{str(i+1).zfill(3)}" for i in range(n_clients)]
    articles = [f"A{str(i+1).zfill(3)}" for i in range(n_articles)]

    # Générer des prix de base par article
    base_prices = {
        art: rng.uniform(0.5, 20.0) for art in articles  # agroalimentaire
    }

    # Générer des dates aléatoires sur l’année
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    n_days = (end_dt - start_dt).days + 1
    days_offset = rng.integers(0, n_days, size=n_orders)
    dates = (start_dt + pd.to_timedelta(days_offset, unit="D")).sort_values()

    # Probabilité par client & article pour créer des comportements différents
    client_probs = rng.dirichlet(np.ones(n_clients))
    article_probs = rng.dirichlet(np.ones(n_articles))

    client_ids = rng.choice(clients, size=n_orders, p=client_probs)
    article_ids = rng.choice(articles, size=n_orders, p=article_probs)

    quantities = []
    unit_prices = []

    for art in article_ids:
        # Base quantity par article
        base_q = rng.integers(10, 200)
        q = rng.normal(loc=base_q, scale=base_q * 0.3)
        q = max(1, int(round(q)))
        quantities.append(q)

        # Prix autour du prix de base
        price = rng.normal(loc=base_prices[art], scale=base_prices[art] * 0.05)
        price = round(max(0.1, price), 2)
        unit_prices.append(price)

    df = pd.DataFrame({
        "client_id": client_ids,
        "article_id": article_ids,
        "order_date": dates,
        "quantity": quantities,
        "unit_price": unit_prices
    })

    return df


if __name__ == "__main__":
    df = generate_synthetic_orders()
    df.to_csv("data_in/orders.csv", index=False)
    print("Fichier généré : data_in/orders.csv")
    print(df.head())
