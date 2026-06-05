"""
Run this script ONCE to generate:
  - ECommerce_Customers.csv
  - ECommerce_Customers_Clustered.csv
  - ecommerce_kmeans_model.pkl
  - ecommerce_scaler.pkl
"""
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib

np.random.seed(42)

segments = [
    # (Age range, Spend range, Purchases, AvgOrder, DaysSince, ReturnRate, n)
    ((18, 35), (800, 2000),  (30, 60), (20,  60),  (1,  10), (20, 40), 100),   # Frequent Budget
    ((28, 50), (1500, 3500), (8,  18), (80,  160), (20, 60), (5,  20), 100),   # Occasional Mid
    ((30, 55), (3000, 6000), (25, 50), (150, 300), (1,  15), (0,  10), 100),   # Premium
    ((35, 65), (100, 600),   (1,   6), (30,  90),  (90,180), (10, 35), 100),   # Churned
    ((18, 30), (200, 900),   (1,   5), (40,  120), (5,  30), (15, 45), 100),   # New Explorers
]

dfs = []
for (a0,a1),(s0,s1),(p0,p1),(o0,o1),(d0,d1),(r0,r1),n in segments:
    dfs.append(pd.DataFrame({
        'Age':                      np.random.randint(a0,a1,n),
        'Annual_Spend ($)':         np.random.randint(s0,s1,n),
        'Num_Purchases':            np.random.randint(p0,p1,n),
        'Avg_Order_Value ($)':      np.random.randint(o0,o1,n),
        'Days_Since_Last_Purchase': np.random.randint(d0,d1,n),
        'Return_Rate (%)':          np.random.randint(r0,r1,n),
    }))

df = pd.concat(dfs, ignore_index=True)
df.insert(0, 'CustomerID', range(1001, 1001+len(df)))
df.to_csv('ECommerce_Customers.csv', index=False)

features = ['Age','Annual_Spend ($)','Num_Purchases','Avg_Order_Value ($)',
            'Days_Since_Last_Purchase','Return_Rate (%)']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)
df.to_csv('ECommerce_Customers_Clustered.csv', index=False)

joblib.dump(kmeans,  'ecommerce_kmeans_model.pkl')
joblib.dump(scaler, 'ecommerce_scaler.pkl')
print("✅  All files generated successfully!")
