#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
crypto_pipeline_2025.py
Versión extendida: incluye BTC, ETH, SOL, ADA y DOGE.
Añadido K-Means Clustering + Fix de backend Tkinter.
"""

import os
import time
import math
import json
import requests
from datetime import datetime, timedelta
from tqdm import tqdm

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # evitar errores Tkinter en modo no interactivo
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_squared_error
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

# ======================================================
# CONFIGURACIÓN
# ======================================================
SYMBOLS = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
    "ADA": "ADAUSDT",
    "DOGE": "DOGEUSDT"
}

INTERVAL = "1m"
START_DATE = "2025-08-01"
END_DATE   = "2025-09-30"

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

BINANCE_KLINES = "https://api.binance.com/api/v3/klines"
MAX_LIMIT = 1000

# ======================================================
# FUNCIONES AUXILIARES
# ======================================================
def dt_to_ms(dt):
    return int(dt.timestamp() * 1000)

def download_klines(symbol, interval, start_str, end_str):
    start_dt = datetime.fromisoformat(start_str)
    end_dt = datetime.fromisoformat(end_str) + timedelta(days=1) - timedelta(seconds=1)
    start_ms = dt_to_ms(start_dt)
    end_ms = dt_to_ms(end_dt)

    rows = []
    fetch_start = start_ms
    pbar = tqdm(desc=f"Descargando {symbol}", unit="req")
    while fetch_start < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": fetch_start,
            "endTime": end_ms,
            "limit": MAX_LIMIT
        }
        r = requests.get(BINANCE_KLINES, params=params, timeout=30)
        if r.status_code != 200:
            time.sleep(2)
            continue
        data = r.json()
        if not data:
            break
        rows.extend(data)
        last_open_time = data[-1][0]
        fetch_start = last_open_time + 60 * 1000
        pbar.update(1)
        time.sleep(0.2)
    pbar.close()

    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time",
            "quote_asset_volume", "num_trades", "taker_buy_base_vol", "taker_buy_quote_vol", "ignore"]
    df = pd.DataFrame(rows, columns=cols)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    numeric_cols = ["open", "high", "low", "close", "volume"]
    df[numeric_cols] = df[numeric_cols].astype(float)
    return df.rename(columns={"open_time": "timestamp"})[["timestamp", "close", "volume"]]

def compute_RSI(series, window=14):
    delta = series.diff()
    up = delta.clip(lower=0.0)
    down = -1 * delta.clip(upper=0.0)
    ma_up = up.ewm(alpha=1/window, adjust=False).mean()
    ma_down = down.ewm(alpha=1/window, adjust=False).mean()
    rs = ma_up / (ma_down + 1e-12)
    return 100 - (100 / (1 + rs))

# ======================================================
# DESCARGA Y PREPROCESAMIENTO
# ======================================================
def fetch_all(symbols, start_date, end_date):
    data = {}
    for code, symbol in symbols.items():
        df = download_klines(symbol, INTERVAL, start_date, end_date)
        df = df.set_index("timestamp").tz_convert(None)
        df = df.rename(columns={"close": f"{code}_close", "volume": f"{code}_volume"})
        data[code] = df
    return data

def merge_data(data_dict):
    df_all = None
    for code, df in data_dict.items():
        df_all = df if df_all is None else df_all.join(df, how="outer")
    df_all = df_all.sort_index()
    df_all.replace(0, np.nan, inplace=True)
    df_all.fillna(method="ffill", inplace=True)
    df_all.fillna(method="bfill", inplace=True)
    return df_all

def add_technical_indicators(df):
    for code in SYMBOLS.keys():
        series = df[f"{code}_close"]
        df[f"{code}_MA15"] = series.rolling(window=15, min_periods=1).mean()
        df[f"{code}_MA200"] = series.rolling(window=200, min_periods=1).mean()
        df[f"{code}_RSI200"] = compute_RSI(series, window=200)
        df[f"{code}_logret"] = np.log(series).diff()
    return df

# ======================================================
# ANÁLISIS Y MODELOS
# ======================================================
def run_ols_relationships(df):
    price_cols = [f"{c}_close" for c in SYMBOLS.keys()]
    dfp = df[price_cols].dropna()
    results = {}
    for target in SYMBOLS.keys():
        y_col = f"{target}_close"
        X_cols = [c for c in price_cols if c != y_col]
        X = dfp[X_cols]
        y = dfp[y_col]
        X_const = sm.add_constant(X)
        model = sm.OLS(y, X_const).fit()
        results[target] = model
        with open(os.path.join(OUT_DIR, f"ols_{target}.txt"), "w") as f:
            f.write(model.summary().as_text())
    return results

def prepare_features_targets(df, target_coin):
    target_close = f"{target_coin}_close"
    cols = [f"{c}_close" for c in SYMBOLS.keys()] + [f"{target_coin}_MA15", f"{target_coin}_MA200", f"{target_coin}_RSI200"]
    df_model = df[cols].dropna()
    X = df_model.drop(columns=[target_close])
    y = df_model[target_close]
    split = int(len(X) * 0.85)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    return X_train, X_test, y_train, y_test

def evaluate_models(df):
    metrics = {}
    for target in SYMBOLS.keys():
        X_train, X_test, y_train, y_test = prepare_features_targets(df, target)
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        knn = KNeighborsRegressor(n_neighbors=34)
        knn.fit(X_train_s, y_train)
        pred_knn = knn.predict(X_test_s)

        dt = DecisionTreeRegressor(max_depth=3, random_state=42)
        dt.fit(X_train, y_train)
        pred_dt = dt.predict(X_test)

        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)
        pred_rf = rf.predict(X_test)

        metrics[target] = {
            "KNN": {"r2": r2_score(y_test, pred_knn), "rmse": math.sqrt(mean_squared_error(y_test, pred_knn))},
            "DecisionTree": {"r2": r2_score(y_test, pred_dt), "rmse": math.sqrt(mean_squared_error(y_test, pred_dt))},
            "RandomForest": {"r2": r2_score(y_test, pred_rf), "rmse": math.sqrt(mean_squared_error(y_test, pred_rf))}
        }

        plt.figure(figsize=(8,6))
        plt.scatter(y_test, pred_rf, s=5, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.xlabel("Actual")
        plt.ylabel("Predicho (RF)")
        plt.title(f"{target}: Actual vs Predicho")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{target}_rf_plot.png"))
        plt.close()

    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    return metrics

# ======================================================
# NUEVO: K-MEANS CLUSTERING
# ======================================================
def run_kmeans(df, n_clusters=3):
    logret_cols = [f"{c}_logret" for c in SYMBOLS.keys()]
    data = df[logret_cols].dropna()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled)
    data["cluster"] = labels

    # Reducción de dimensionalidad (PCA para visualizar)
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(scaled)
    plt.figure(figsize=(7,6))
    plt.scatter(reduced[:,0], reduced[:,1], c=labels, cmap="tab10", s=10)
    plt.title(f"K-Means Clustering ({n_clusters} clusters)")
    plt.xlabel("PCA1")
    plt.ylabel("PCA2")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "kmeans_clusters.png"))
    plt.close()

    # Guardar resumen
    centers = pd.DataFrame(kmeans.cluster_centers_, columns=logret_cols)
    with open(os.path.join(OUT_DIR, "kmeans_summary.txt"), "w") as f:
        f.write("=== K-MEANS SUMMARY ===\n")
        f.write(f"Número de clusters: {n_clusters}\n\n")
        f.write("Centroides de cada cluster (en escala estandarizada):\n")
        f.write(str(centers))
        f.write("\n\nTamaño de cada cluster:\n")
        f.write(str(pd.Series(labels).value_counts()))
    return kmeans, data

# ======================================================
# EDA
# ======================================================
def generate_eda_plots(df):
    os.makedirs(os.path.join(OUT_DIR, "plots"), exist_ok=True)
    price_cols = [f"{c}_close" for c in SYMBOLS.keys()]
    df_norm = df[price_cols] / df[price_cols].iloc[0]
    plt.figure(figsize=(12,6))
    for c in price_cols:
        plt.plot(df_norm.index, df_norm[c], label=c.replace("_close",""))
    plt.legend()
    plt.title("Series normalizadas (inicio = 1)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "plots", "normalized_prices.png"))
    plt.close()

    corr = df[price_cols].corr()
    plt.figure(figsize=(6,5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Matriz de correlación (Pearson)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "plots", "correlation_matrix.png"))
    plt.close()

# ======================================================
# MAIN
# ======================================================
def main():
    print("Inicio del pipeline (Ago-Sep 2025): BTC, ETH, SOL, ADA, DOGE")

    data = fetch_all(SYMBOLS, START_DATE, END_DATE)
    df = merge_data(data)
    df.to_csv(os.path.join(OUT_DIR, "merged_prices.csv"))

    df = add_technical_indicators(df)
    df.to_csv(os.path.join(OUT_DIR, "data_with_indicators.csv"))

    generate_eda_plots(df)
    print("EDA completado.")

    ols_models = run_ols_relationships(df)
    print("Análisis OLS completado.")

    metrics = evaluate_models(df)
    print("Modelos predictivos completados. Métricas guardadas.")

    run_kmeans(df, n_clusters=3)
    print("Análisis K-Means completado. Resultados guardados en 'results/kmeans_summary.txt'.")

    with open(os.path.join(OUT_DIR, "btc_influence.txt"), "w") as f:
        for target, model in ols_models.items():
            if "BTC_close" in model.params.index:
                f.write(f"{target}: coef(BTC) = {model.params['BTC_close']}\n")

    print("Pipeline completado correctamente ✅")

if __name__ == "__main__":
    main()
