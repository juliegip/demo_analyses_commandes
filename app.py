import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import joblib
import os
import matplotlib.pyplot as plt


DATA_PATH = "data_in/orders.csv"
MODELS_DIR = "models"
ANOMALY_MODEL_PATH = os.path.join(MODELS_DIR, "anomaly_model.joblib")
NEXT_ORDER_MODEL_PATH = os.path.join(MODELS_DIR, "next_order_model.joblib")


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


@st.cache_data
def load_orders(uploaded_file=None):
    if uploaded_file is not None:
        df_train = pd.read_csv(DATA_PATH)
        df_new = pd.read_csv(uploaded_file)
        df = pd.concat([df_train, df_new], ignore_index=True).drop_duplicates()
    else:
        df = pd.read_csv(DATA_PATH)

    df["order_date"] = pd.to_datetime(df["order_date"])
    df["day_of_week"] = df["order_date"].dt.dayofweek
    df["month"] = df["order_date"].dt.month
    df = df.sort_values(["client_id", "article_id", "order_date"])

    return df


@st.cache_resource
def load_models():
    anomaly_model = joblib.load(ANOMALY_MODEL_PATH)
    next_order_model = joblib.load(NEXT_ORDER_MODEL_PATH)
    return anomaly_model, next_order_model


def detect_anomalies(df, anomaly_model):
    """Version corrigée avec features enrichies"""
    df_eng = engineer_anomaly_features(df)
    
    feature_cols = [
        "client_id", "article_id",
        "quantity", "qty_mean", "qty_std", "qty_zscore",
        "qty_deviation", "qty_ratio_to_max",
        "day_of_week", "month"
    ]
    
    X = df_eng[feature_cols]
    preds = anomaly_model.predict(X)
    
    # Score de décision (plus négatif = plus anormal)
    scores = anomaly_model.decision_function(X)
    
    df_eng["is_anomaly"] = (preds == -1)
    df_eng["anomaly_score"] = scores
    
    return df_eng


def compute_next_order_predictions(df, next_order_model):
    """Version améliorée avec features de régularité"""
    df = df.sort_values(["client_id", "article_id", "order_date"]).copy()
    
    # Calcul du délai depuis commande précédente
    df["prev_order_date"] = df.groupby(["client_id", "article_id"])["order_date"].shift(1)
    df["days_since_prev"] = (df["order_date"] - df["prev_order_date"]).dt.days
    
    # Statistiques de régularité
    delay_stats = df.groupby(["client_id", "article_id"])["days_since_prev"].agg([
        ("avg_delay", "mean"),
        ("std_delay", "std")
    ]).reset_index()
    delay_stats["std_delay"] = delay_stats["std_delay"].fillna(0)
    
    df = df.merge(delay_stats, on=["client_id", "article_id"], how="left")
    
    # Dernière commande de chaque couple
    last_orders = df.groupby(["client_id", "article_id"]).tail(1).copy()
    
    feature_cols = [
        "client_id", "article_id",
        "quantity", "day_of_week", "month",
        "days_since_prev", "avg_delay", "std_delay"
    ]
    
    X_last = last_orders[feature_cols].fillna(0)  # Remplir NaN pour premiers achats
    preds = next_order_model.predict(X_last)
    
    predicted_days = preds[:, 0]
    predicted_qty = preds[:, 1]
    
    last_orders["predicted_days_to_next"] = predicted_days
    last_orders["predicted_next_order_date"] = last_orders["order_date"] + \
        pd.to_timedelta(predicted_days.round().astype(int), unit="D")
    last_orders["predicted_next_quantity"] = predicted_qty
    
    return last_orders


def find_missing_orders_alerts(df, last_orders_pred, reference_date=None):
    """
    CORRECTION MAJEURE : utiliser la date max des données comme référence par défaut
    """
    if reference_date is None:
        # Utiliser la dernière date des données, pas aujourd'hui !
        reference_date = df["order_date"].max()
        st.info(f"📅 Date de référence pour alertes : **{reference_date.date()}** (dernière commande)")
    
    alerts = []
    
    for _, row in last_orders_pred.iterrows():
        client = row["client_id"]
        article = row["article_id"]
        pred_date = row["predicted_next_order_date"]
        last_order_date = row["order_date"]
        
        if pd.isna(pred_date):
            continue
        
        # Alerte si la date prédite est dépassée
        if pred_date <= reference_date:
            days_overdue = (reference_date - pred_date).days
            alerts.append({
                "client_id": client,
                "article_id": article,
                "last_order_date": last_order_date,
                "predicted_next_order_date": pred_date,
                "days_overdue": days_overdue
            })
    
    alert_df = pd.DataFrame(alerts)
    
    if alert_df.empty:
        alert_df = pd.DataFrame(
            columns=[
                "client_id", "article_id",
                "last_order_date", "predicted_next_order_date",
                "days_overdue"
            ]
        )
    
    return alert_df


def plot_time_series(df_client_article):
    df_plot = df_client_article.sort_values("order_date")
    
    fig, ax = plt.subplots(figsize=(10, 4))
    # Nuage de points (sans lignes reliées)
    # On ajoute un label pour éviter l'avertissement de légende vide
    ax.scatter(
        df_plot["order_date"],
        df_plot["quantity"],
        marker="o",
        label="Historique"
    )
    
    # Marquer les anomalies si présentes
    if "is_anomaly" in df_plot.columns:
        anomalies = df_plot[df_plot["is_anomaly"]]
        if not anomalies.empty:
            ax.scatter(
                anomalies["order_date"], 
                anomalies["quantity"], 
                color="red", s=100, zorder=5,
                label="Anomalie détectée"
            )
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Quantité commandée")
    ax.set_title(
        f"Historique - {df_plot['client_id'].iloc[0]} / {df_plot['article_id'].iloc[0]}"
    )
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def plot_next_order_histogram(
    df_client_article,
    predicted_date=None,
    predicted_quantity=None,
    show_prediction=False
):
    df_plot = df_client_article.sort_values("order_date")
    
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Historique
    ax.bar(
        df_plot["order_date"],
        df_plot["quantity"],
        width=5,
        align="center",
        color="C0",
        label="Historique"
    )
    
    # Prédiction
    if show_prediction and predicted_date is not None and predicted_quantity is not None:
        ax.scatter(
            [predicted_date],
            [predicted_quantity],
            color="red",
            s=150,
            zorder=5,
            marker="^",
            label="Commande prédite"
        )
        ax.axvline(predicted_date, color="red", linestyle="--", alpha=0.7)
    
    ax.set_xlabel("Date")
    ax.set_ylabel("Quantité commandée")
    ax.set_title(
        f"Historique et prédiction - {df_plot['client_id'].iloc[0]} / {df_plot['article_id'].iloc[0]}"
    )
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def main():
    st.set_page_config(layout="wide")
    st.title("🔍 Détection d'anomalies et commandes manquantes")

    st.sidebar.header("📂 Chargement des données")
    uploaded_file = st.sidebar.file_uploader(
        "Importer un fichier CSV",
        type=["csv"],
        help="Données de production à analyser"
    )

    df = load_orders(uploaded_file)
    last_order_date = df["order_date"].max()
    
    st.sidebar.success(f"✓ {len(df)} commandes chargées")
    st.sidebar.info(f"📅 Période : {df['order_date'].min().date()} → {last_order_date.date()}")

    anomaly_model, next_order_model = load_models()

    st.sidebar.header("🔎 Filtres")
    selected_client = st.sidebar.selectbox(
        "Client",
        sorted(df["client_id"].unique())
    )

    df_client = df[df["client_id"] == selected_client]
    selected_article = st.sidebar.selectbox(
        "Article",
        sorted(df_client["article_id"].unique())
    )

    df_selection = df_client[df_client["article_id"] == selected_article]

    # Filtre de période
    df_range = df_selection.copy()
    start_date = end_date = None
    
    if not df_selection.empty:
        min_date = df_selection["order_date"].min().date()
        max_date = df_selection["order_date"].max().date()

        start_date, end_date = st.date_input(
            "Période à afficher",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )

        if start_date > end_date:
            st.warning("⚠️ Date de début > date de fin")
        else:
            mask = (
                (df_selection["order_date"] >= pd.to_datetime(start_date)) &
                (df_selection["order_date"] <= pd.to_datetime(end_date))
            )
            df_range = df_selection[mask]

    # Détection d'anomalies (sur TOUTES les données pour avoir les stats)
    df_with_anom = detect_anomalies(df, anomaly_model)
    
    col_hist, col_anom = st.columns(2)

    with col_hist:
        st.subheader("Historique des commandes")
        if not df_selection.empty:
            if not df_range.empty:
                # Fusionner avec les scores d'anomalie
                df_range_anom = df_range.merge(
                    df_with_anom[["client_id", "article_id", "order_date", "is_anomaly"]],
                    on=["client_id", "article_id", "order_date"],
                    how="left"
                )
                plot_time_series(df_range_anom)
            else:
                st.info("Aucune commande sur cette période")
        else:
            st.info("Aucune commande pour ce couple")

    with col_anom:
        st.subheader("⚠️ Anomalies détectées")
        
        anomalies_selection = df_with_anom[
            (df_with_anom["client_id"] == selected_client) &
            (df_with_anom["article_id"] == selected_article) &
            (df_with_anom["is_anomaly"])
        ]

        if start_date is not None and end_date is not None:
            anomalies_selection = anomalies_selection[
                (anomalies_selection["order_date"] >= pd.to_datetime(start_date)) &
                (anomalies_selection["order_date"] <= pd.to_datetime(end_date))
            ]

        if not anomalies_selection.empty:
            st.error(
                f"🚨 **{len(anomalies_selection)} anomalie(s)** détectée(s)"
            )
            
            display_cols = [
                "order_date", "quantity", 
                "qty_mean", "qty_zscore", "anomaly_score"
            ]
            st.dataframe(
                anomalies_selection[display_cols].sort_values("order_date", ascending=False),
                width='stretch'
            )
        else:
            st.success("✓ Aucune anomalie détectée")

    # Prédictions et alertes
    st.subheader("Prédictions et alertes de commandes manquantes")

    last_orders_pred = compute_next_order_predictions(df, next_order_model)
    alerts_df = find_missing_orders_alerts(df, last_orders_pred)

    alerts_sel = alerts_df[
        (alerts_df["client_id"] == selected_client) &
        (alerts_df["article_id"] == selected_article)
    ]

    # Appliquer le filtre de dates aux alertes (sur la date prédite)
    if start_date is not None and end_date is not None:
        alerts_sel = alerts_sel[
            (alerts_sel["predicted_next_order_date"] >= pd.to_datetime(start_date)) &
            (alerts_sel["predicted_next_order_date"] <= pd.to_datetime(end_date))
        ]

    col_pred_graph, col_pred_alerts = st.columns(2)

    with col_pred_graph:
        st.markdown("**📈 Graphique prévisionnel**")
        
        last_pred_sel = last_orders_pred[
            (last_orders_pred["client_id"] == selected_client) &
            (last_orders_pred["article_id"] == selected_article)
        ]
        
        if not df_selection.empty and not last_pred_sel.empty:
            # Toujours afficher l'historique filtré,
            # mais ne montrer le point rouge que s'il y a une commande manquante
            predicted_date = last_pred_sel["predicted_next_order_date"].iloc[0]
            predicted_qty = last_pred_sel["predicted_next_quantity"].iloc[0]
            show_prediction = not alerts_sel.empty

            if not df_range.empty:
                plot_next_order_histogram(
                    df_range,
                    predicted_date,
                    predicted_qty,
                    show_prediction=show_prediction
                )

                if not alerts_sel.empty:
                    st.metric(
                        "Quantité prédite (commande manquante)",
                        f"{predicted_qty:.0f}",
                        delta=None
                    )
                    st.metric(
                        "Date prédite (commande manquante)",
                        predicted_date.strftime("%Y-%m-%d"),
                        delta=None
                    )
                else:
                    st.info(
                        "Aucune commande manquante sur la période sélectionnée pour ce couple client/article."
                    )

    with col_pred_alerts:
        st.markdown("**🚨 Alertes**")
        
        if not alerts_sel.empty:
            row = alerts_sel.iloc[0]
            st.error(
                f"""
                **Commande en retard !**
                
                - Client : {selected_client}
                - Article : {selected_article}
                - Dernière commande : {row['last_order_date'].date()}
                - Attendue le : {row['predicted_next_order_date'].date()}
                - **Retard : {row['days_overdue']} jours**
                """,
                icon="🚨"
            )
        else:
            st.success("✓ Aucune alerte de commande manquante")

    # Vue globale
    with st.expander("📋 Toutes les alertes (tous clients/articles)"):
        if not alerts_df.empty:
            st.dataframe(
                alerts_df.sort_values("days_overdue", ascending=False),
                width='stretch'
            )
            st.caption(f"Total : {len(alerts_df)} alertes")
        else:
            st.write("Aucune alerte globale")


if __name__ == "__main__":
    main()
