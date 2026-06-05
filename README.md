# 🛒 E-Commerce Customer Segmentation (K-Means Clustering)

A Streamlit web app that segments e-commerce customers into 5 behavioral clusters
using K-Means clustering on 6 RFM-inspired features.

---

## 📁 Project Structure

```
ecommerce_clustering/
├── app.py                          ← Streamlit application
├── generate_model.py               ← Script to create dataset + train model
├── requirements.txt                ← Python dependencies
├── ECommerce_Customers.csv         ← Raw synthetic dataset (500 customers)
├── ECommerce_Customers_Clustered.csv ← Dataset with cluster labels
├── ecommerce_kmeans_model.pkl      ← Trained KMeans model (k=5)
├── ecommerce_scaler.pkl            ← Fitted StandardScaler
└── README.md                       ← This file
```

---

## 🎯 Customer Segments

| Cluster | Segment | Key Traits |
|---------|---------|------------|
| 0 | ⚡ Frequent Budget Shoppers | Young, high frequency, small orders, high returns |
| 1 | 🎯 Occasional Mid-Spenders  | Moderate spend, infrequent, stable             |
| 2 | 👑 Premium Shoppers         | High spend, large orders, very loyal           |
| 3 | 🔴 Churned / At-Risk        | Older, long inactive, very low activity        |
| 4 | 🌱 New Explorers            | Young, recent, few purchases, high potential   |

---

## ⚙️ Features Used

| Feature | Description |
|---------|-------------|
| Age | Customer age in years |
| Annual_Spend ($) | Total yearly spend |
| Num_Purchases | Number of purchases per year |
| Avg_Order_Value ($) | Average order size in USD |
| Days_Since_Last_Purchase | Recency indicator |
| Return_Rate (%) | Percentage of orders returned |

---

## 🚀 Setup & Run

### Step 1 — Clone or copy the project folder

```bash
cd ecommerce_clustering
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Generate dataset & train the model

> Skip this if the `.csv` and `.pkl` files already exist in the folder.

```bash
python generate_model.py
```

You should see:
```
✅  All files generated successfully!
```

### Step 5 — Launch the app

```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**

---

## 🛠️ How It Works

1. **Data generation** — `generate_model.py` creates 500 synthetic customers
   across 5 distinct behavioral archetypes.
2. **Preprocessing** — Features are standardized with `StandardScaler`.
3. **Clustering** — `KMeans(n_clusters=5)` is fit on the scaled features.
4. **Prediction** — User inputs are scaled and predicted in real-time.
5. **Visualization** — Scatter plots (Spend vs Order Value, Recency vs Frequency)
   and a donut chart show where the input falls among all segments.

---

## 📦 Tech Stack

- **Python 3.8+**
- **scikit-learn** — KMeans, StandardScaler
- **Streamlit** — Web UI
- **Plotly** — Interactive charts
- **pandas / numpy** — Data handling
- **joblib** — Model persistence
