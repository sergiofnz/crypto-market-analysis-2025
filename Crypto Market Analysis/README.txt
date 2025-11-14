

# 📊 Crypto Market Analysis (Aug–Sep 2025)

### *Machine Learning, Estadística y Minería Exploratoria de Datos con Python*

Este proyecto realiza un análisis completo del comportamiento del mercado de criptomonedas entre **agosto y septiembre de 2025**, incluyendo **descarga automática de datos**, análisis exploratorio, modelado predictivo, y agrupamiento mediante técnicas de aprendizaje no supervisado.

El enfoque combina:

* Series temporales
* Modelos estadísticos (OLS)
* Modelos de Machine Learning (Random Forest)
* Feature engineering
* Reducción de dimensionalidad (PCA)
* Clustering con K-Means

---

## 🚀 Características principales del proyecto

### ✔ **1. Descarga automática de datos (Binance API)**

El script descarga precios *minuto a minuto* para las criptomonedas:

* **BTC**
* **ETH**
* **SOL**
* **ADA**
* **DOGE**

Periodo: **2025-08-01 al 2025-09-30**

Se generan precios OHLC y se exportan a formato CSV.

---

### ✔ **2. Análisis Exploratorio de Datos (EDA)**

Incluye:

* **Series normalizadas** para comparar tendencias entre criptomonedas.
  → Archivo: `normalized_prices.png`
* **Matriz de correlación (Pearson)**
  → Archivo: `correlation_matrix.png`
* Análisis de distribución y comportamiento multivariable.

Estas visualizaciones permiten identificar relaciones lineales, co-movimientos, y diferencias estructurales.

---

### ✔ **3. Modelos OLS (Regresión Lineal)**

Para cada moneda se estima un modelo OLS:

[
\text{Crypto}_i = \beta_0 + \beta_1 BTC + \beta_2 ETH + \beta_3 SOL + \beta_4 ADA + \beta_5 DOGE
]

Resultados generados:

* Resúmenes completos en consola
* Identificación de influencias entre criptos
* Indicadores de ajuste (R², AIC, BIC)

---

### ✔ **4. Modelos Random Forest para predicción**

Se entrena un **Random Forest Regressor** para cada criptomoneda.
El objetivo es predecir el precio real utilizando:

* Precios de otras criptos
* MA15 / MA200
* RSI200
* Volumen
* Variaciones logarítmicas
* Otras características derivadas

Cada modelo genera un gráfico **Actual vs Predicho**, por ejemplo:

* `BTC_rf_plot.png`
* `ETH_rf_plot.png`
* `SOL_rf_plot.png`
* `ADA_rf_plot.png`
* `DOGE_rf_plot.png`

Los resultados muestran una predicción muy precisa en el conjunto de prueba.

---

### ✔ **5. K-Means + PCA (Clustering)**

Se generan clusters basados en los **log-returns estandarizados** de las 5 criptomonedas.

* Número de clusters: **3**
* Tipos identificados:

  * Régimen Alcista
  * Régimen Bajista
  * Régimen Estable / Neutral

Archivo generado:

* `kmeans_clusters.png`

También se muestra:

* Centroides estandarizados
* Tamaño de cada cluster

---

## 📁 Estructura del proyecto

```
├── data/
│   ├── raw/                # Datos descargados por criptomoneda
│   └── processed/          # Dataset consolidado
│
├── plots/
│   ├── normalized_prices.png
│   ├── correlation_matrix.png
│   ├── BTC_rf_plot.png
│   ├── ETH_rf_plot.png
│   ├── SOL_rf_plot.png
│   ├── ADA_rf_plot.png
│   ├── DOGE_rf_plot.png
│   └── kmeans_clusters.png
│
├── models/
│   ├── rf_BTC.pkl
│   ├── rf_ETH.pkl
│   ├── rf_SOL.pkl
│   ├── rf_ADA.pkl
│   └── rf_DOGE.pkl
│
├── crypto_pipeline_2025.py                 # Script principal (descarga + EDA + OLS + RF + K-Means)
├── requirements.txt
└── README.md
```

---


## ▶️ Ejecución

```
python crypto_pipeline_2025.py
```

Esto ejecuta automáticamente:

1. Descarga de datos
2. Limpieza y unificación
3. Cálculo de indicadores
4. EDA y gráficos
5. OLS
6. Entrenamiento de Random Forest
7. PCA + K-Means
8. Exportación de resultados

---

## 🧠 Skills y técnicas aplicadas

* Python (pandas, numpy, matplotlib, seaborn)
* scikit-learn (RandomForest, PCA, KMeans)
* statsmodels (OLS)
* API REST de Binance
* Feature engineering
* Validación temporal
* Interpretación estadística

---

## 📌 Objetivo del proyecto

Proveer un pipeline completo que permita:

* Analizar relaciones entre criptomonedas
* Construir modelos predictivos robustos
* Identificar regímenes de mercado
* Automatizar un flujo profesional de análisis financiero

El proyecto es completamente reproducible y extensible (más criptos, más indicadores, nuevos modelos, etc.).

---


