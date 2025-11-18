import numpy as np
import pandas as pd
from datetime import datetime


# -------------------------------------------------------------------
# start_date = "2025-01-01"
# end_date = "2025-03-31"
# client_id = "C001"
# output_path = "commandes_C001_Q1_2025.csv"
# avg_orders_per_day = 5.0
# -------------------------------------------------------------------

start_date = "2025-01-01"
end_date = "2025-03-31"  # trimestre complet pour voir des trous
client_id = "C001"
output_path = "data_in/commandes_C001_Q1_2025.csv"
avg_orders_per_day = 5.0

# Nombre d’articles simulés 
n_articles = 20

# Seed aléatoire pour reproductibilité
random_state = 1234

# Date à partir de laquelle certaines commandes cessent (absence de commande)
# (les articles sélectionnés n'ont plus de commandes après cette date)
no_order_after_date = "2025-02-01"
fraction_articles_stopped = 0.5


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
) -> pd.DataFrame:

    rng = np.random.default_rng(random_state)

    # Génération des dates
    dates = pd.date_range(start=start_date, end=end_date, freq="D")

    # Articles
    articles = [f"A{str(i+1).zfill(3)}" for i in range(n_articles)]

    # Certains articles cessent d'être commandés après une date donnée
    stopped_articles = set()
    stop_date = None
    if no_order_after_date is not None:
        stop_date = pd.to_datetime(no_order_after_date)
        n_stopped = max(1, int(len(articles) * fraction_articles_stopped))
        stopped_articles = set(rng.choice(articles, size=n_stopped, replace=False))

    # Prix de base par article
    base_prices = {
        art: rng.uniform(0.5, 20.0) for art in articles
    }

    rows = []

    for day in dates:
        # Nombre de commandes du jour (Poisson)
        n_orders_today = rng.poisson(avg_orders_per_day)

        for _ in range(n_orders_today):
            article_id = rng.choice(articles)

            # Cas d'absence de commande pour certains articles après une date
            if stop_date is not None and day > stop_date and article_id in stopped_articles:
                continue

            # Quantité
            base_q = rng.integers(5, 200)
            quantity = rng.normal(loc=base_q, scale=base_q * 0.3)
            quantity = max(1, int(round(quantity)))

            # Prix
            price = rng.normal(
                loc=base_prices[article_id],
                scale=base_prices[article_id] * 0.05
            )
            price = round(max(0.1, price), 2)

            # Injection d'anomalies sur une petite proportion des commandes
            # (par exemple 5% des lignes)
            if rng.random() < 0.3:
                # Soit quantité anormalement élevée, soit prix anormal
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
    df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    # Validation simple des dates
    try:
        _ = datetime.fromisoformat(start_date)
        _ = datetime.fromisoformat(end_date)
    except ValueError as e:
        raise SystemExit(
            f"Format de date incorrect. Utiliser YYYY-MM-DD. Détails : {e}"
        )

    df = generate_orders_for_client(
        start_date=start_date,
        end_date=end_date,
        client_id=client_id,
        output_path=output_path,
        avg_orders_per_day=avg_orders_per_day,
        n_articles=n_articles,
        random_state=random_state,
        no_order_after_date=no_order_after_date,
        fraction_articles_stopped=fraction_articles_stopped,
    )

    print(f"Fichier généré : {output_path}")
    print(f"Nombre de commandes générées : {len(df)}")
    print(df.head())
