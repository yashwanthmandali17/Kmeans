import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ======================================
# PAGE CONFIG
# ======================================
st.set_page_config(
    page_title="E-Commerce Customer Segmentation",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================================
# CUSTOM CSS
# ======================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    h1, h2, h3 { font-family: 'Space Mono', monospace; }

    .main { background-color: #0f0f14; color: #e8e8f0; }

    .stApp { background: linear-gradient(135deg, #0f0f14 0%, #1a1a2e 50%, #0f0f14 100%); }

    .cluster-card {
        background: linear-gradient(135deg, #1e1e30, #252540);
        border: 1px solid #3a3a60;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
    }
    .metric-box {
        background: #1e1e30;
        border-left: 3px solid #7c6df0;
        border-radius: 8px;
        padding: 14px 18px;
    }
    .badge {
        display: inline-block;
        background: #7c6df0;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.82em;
        font-weight: 600;
        font-family: 'Space Mono', monospace;
    }
    .prediction-banner {
        background: linear-gradient(90deg, #7c6df0, #5ce0c8);
        border-radius: 12px;
        padding: 18px 24px;
        color: white;
        font-family: 'Space Mono', monospace;
        font-size: 1.1em;
        margin: 16px 0;
    }
    div[data-testid="stMetricValue"] { font-family: 'Space Mono', monospace; font-size: 1.5em; color: #5ce0c8; }
    div[data-testid="stMetricLabel"] { color: #9090b0; font-size: 0.85em; }
</style>
""", unsafe_allow_html=True)

# ======================================
# LOAD MODEL, SCALER & DATA
# ======================================
@st.cache_resource
def load_model_and_scaler():
    try:
        model = joblib.load("ecommerce_kmeans_model.pkl")
        scaler = joblib.load("ecommerce_scaler.pkl")
        return model, scaler
    except FileNotFoundError:
        return None, None

@st.cache_data
def load_data():
    try:
        df = pd.read_csv("ECommerce_Customers.csv")
        clustered_df = pd.read_csv("ECommerce_Customers_Clustered.csv")
        return df, clustered_df
    except FileNotFoundError:
        return None, None

model, scaler = load_model_and_scaler()
df, clustered_df = load_data()

if model is None or df is None:
    st.error("❌ Required files not found. Make sure all .pkl and .csv files are in the same directory.")
    st.stop()

# ======================================
# CLUSTER METADATA
# ======================================
CLUSTER_INFO = {
    0: {
        "name": "Frequent Budget Shoppers",
        "emoji": "⚡",
        "color": "#f0a830",
        "desc": "Young, frequent buyers with small cart sizes and high return rates. Price-sensitive.",
        "strategy": "Loyalty rewards, flash sales, gamified discounts"
    },
    1: {
        "name": "Occasional Mid-Spenders",
        "emoji": "🎯",
        "color": "#5ce0c8",
        "desc": "Mid-age customers with moderate spend and recent activity. Steady contributors.",
        "strategy": "Bundle deals, seasonal campaigns, targeted upsells"
    },
    2: {
        "name": "Premium Shoppers",
        "emoji": "👑",
        "color": "#7c6df0",
        "desc": "High earners with large orders and very low return rates. Your best customers.",
        "strategy": "VIP programs, early access, exclusive offers"
    },
    3: {
        "name": "Churned / At-Risk",
        "emoji": "🔴",
        "color": "#e05c5c",
        "desc": "Older customers who haven't purchased in months. Significant churn risk.",
        "strategy": "Win-back emails, time-limited offers, surveys"
    },
    4: {
        "name": "New Explorers",
        "emoji": "🌱",
        "color": "#60d080",
        "desc": "Young recent shoppers with few purchases. High potential if nurtured well.",
        "strategy": "Onboarding offers, category discovery, first-order discounts"
    }
}

FEATURES = ['Age', 'Annual_Spend ($)', 'Num_Purchases',
            'Avg_Order_Value ($)', 'Days_Since_Last_Purchase', 'Return_Rate (%)']

# ======================================
# HEADER
# ======================================
st.markdown("# E-Commerce Customer Segmentation")
st.markdown("**K-Means Clustering** · 5 Segments · 500 Synthetic Customers · 6 Behavioral Features")
st.divider()

# ======================================
# SIDEBAR: INPUT
# ======================================
with st.sidebar:
    st.markdown("## Customer Profile")
    st.markdown("Adjust the sliders to describe a customer.")

    age = st.slider("Age", int(df['Age'].min()), int(df['Age'].max()), 30)
    annual_spend = st.slider(
        "Annual Spend ($)",
        int(df['Annual_Spend ($)'].min()),
        int(df['Annual_Spend ($)'].max()),
        1500
    )
    num_purchases = st.slider(
        "Number of Purchases / Year",
        int(df['Num_Purchases'].min()),
        int(df['Num_Purchases'].max()),
        12
    )
    avg_order = st.slider(
        "Avg Order Value ($)",
        int(df['Avg_Order_Value ($)'].min()),
        int(df['Avg_Order_Value ($)'].max()),
        80
    )
    days_since = st.slider(
        "Days Since Last Purchase",
        int(df['Days_Since_Last_Purchase'].min()),
        int(df['Days_Since_Last_Purchase'].max()),
        30
    )
    return_rate = st.slider("Return Rate (%)", 0, 45, 15)

    st.divider()
    predict_btn = st.button("🔍 Predict Segment", use_container_width=True, type="primary")

# ======================================
# OVERVIEW METRICS
# ======================================
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Customers", f"{len(df):,}")
with col2:
    st.metric("Avg Annual Spend", f"${df['Annual_Spend ($)'].mean():,.0f}")
with col3:
    st.metric("Avg Order Value", f"${df['Avg_Order_Value ($)'].mean():,.0f}")
with col4:
    st.metric("Avg Return Rate", f"{df['Return_Rate (%)'].mean():.1f}%")

# ======================================
# CLUSTER OVERVIEW TABLE
# ======================================
st.markdown("### 📋 Segment Overview")
summary = clustered_df.groupby('Cluster')[FEATURES].mean().round(1).reset_index()
summary['Segment'] = summary['Cluster'].map(lambda c: f"{CLUSTER_INFO[c]['emoji']} {CLUSTER_INFO[c]['name']}")
summary = summary[['Cluster', 'Segment', 'Age', 'Annual_Spend ($)', 'Num_Purchases',
                    'Avg_Order_Value ($)', 'Days_Since_Last_Purchase', 'Return_Rate (%)']]
st.dataframe(summary, use_container_width=True, hide_index=True)

# ======================================
# PREDICTION RESULT
# ======================================
if predict_btn:
    input_data = pd.DataFrame([{
        'Age': age,
        'Annual_Spend ($)': annual_spend,
        'Num_Purchases': num_purchases,
        'Avg_Order_Value ($)': avg_order,
        'Days_Since_Last_Purchase': days_since,
        'Return_Rate (%)': return_rate
    }])

    input_scaled = scaler.transform(input_data)
    cluster = int(model.predict(input_scaled)[0])
    info = CLUSTER_INFO[cluster]

    st.divider()
    st.markdown(f"""
    <div class="prediction-banner">
        {info['emoji']} Predicted Segment: <strong>Cluster {cluster} — {info['name']}</strong>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown(f"""
        <div class="cluster-card">
            <div class="badge">Cluster {cluster}</div>
            <h3 style="color:{info['color']}; font-family:'Space Mono',monospace;">{info['emoji']} {info['name']}</h3>
            <p style="color:#b0b0c8;">{info['desc']}</p>
            <hr style="border-color:#3a3a60;">
            <p><strong style="color:#9090b0;">💡 Recommended Strategy:</strong><br>
            <span style="color:#e0e0f0;">{info['strategy']}</span></p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        cluster_data = clustered_df[clustered_df['Cluster'] == cluster]
        m1, m2, m3 = st.columns(3)
        with m1: st.metric("Customers", len(cluster_data))
        with m2: st.metric("Avg Spend", f"${cluster_data['Annual_Spend ($)'].mean():,.0f}")
        with m3: st.metric("Avg Orders", f"{cluster_data['Num_Purchases'].mean():.1f}")
        m4, m5, m6 = st.columns(3)
        with m4: st.metric("Avg Order $", f"${cluster_data['Avg_Order_Value ($)'].mean():,.0f}")
        with m5: st.metric("Days Since", f"{cluster_data['Days_Since_Last_Purchase'].mean():.0f}")
        with m6: st.metric("Return Rate", f"{cluster_data['Return_Rate (%)'].mean():.1f}%")

    # ======================================
    # SCATTER: INCOME vs SPEND vs CLUSTER
    # ======================================
    st.markdown("### 📈 Annual Spend vs Avg Order Value")
    fig = px.scatter(
        clustered_df,
        x="Annual_Spend ($)",
        y="Avg_Order_Value ($)",
        color=clustered_df["Cluster"].astype(str),
        hover_data=["Age", "Num_Purchases", "Return_Rate (%)"],
        color_discrete_map={
            "0": CLUSTER_INFO[0]["color"],
            "1": CLUSTER_INFO[1]["color"],
            "2": CLUSTER_INFO[2]["color"],
            "3": CLUSTER_INFO[3]["color"],
            "4": CLUSTER_INFO[4]["color"],
        },
        labels={"color": "Cluster"},
        template="plotly_dark",
        title="Customer Segments: Annual Spend vs Avg Order Value"
    )
    fig.add_trace(go.Scatter(
        x=[annual_spend],
        y=[avg_order],
        mode="markers",
        marker=dict(size=16, color="white", symbol="diamond", line=dict(color="red", width=2)),
        name="Your Input"
    ))
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,20,35,1)')
    st.plotly_chart(fig, use_container_width=True)

    # ======================================
    # SCATTER: RECENCY vs FREQUENCY
    # ======================================
    st.markdown("### 🔄 Recency vs Frequency (RFM View)")
    fig2 = px.scatter(
        clustered_df,
        x="Days_Since_Last_Purchase",
        y="Num_Purchases",
        color=clustered_df["Cluster"].astype(str),
        size="Annual_Spend ($)",
        hover_data=["Age", "Return_Rate (%)"],
        color_discrete_map={
            "0": CLUSTER_INFO[0]["color"],
            "1": CLUSTER_INFO[1]["color"],
            "2": CLUSTER_INFO[2]["color"],
            "3": CLUSTER_INFO[3]["color"],
            "4": CLUSTER_INFO[4]["color"],
        },
        template="plotly_dark",
        title="Recency (Days Since Last Purchase) vs Frequency (Purchases/Year)"
    )
    fig2.add_trace(go.Scatter(
        x=[days_since],
        y=[num_purchases],
        mode="markers",
        marker=dict(size=16, color="white", symbol="diamond", line=dict(color="red", width=2)),
        name="Your Input"
    ))
    fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(20,20,35,1)')
    st.plotly_chart(fig2, use_container_width=True)

    # ======================================
    # DONUT CHART
    # ======================================
    st.markdown("### 🥧 Segment Distribution")
    cluster_counts = clustered_df['Cluster'].value_counts().sort_index()
    labels = [f"{CLUSTER_INFO[i]['emoji']} {CLUSTER_INFO[i]['name']}" for i in cluster_counts.index]
    colors = [CLUSTER_INFO[i]["color"] for i in cluster_counts.index]

    fig3 = go.Figure(data=[go.Pie(
        labels=labels,
        values=cluster_counts.values,
        hole=0.45,
        marker=dict(colors=colors)
    )])
    fig3.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="bottom", y=-0.2)
    )
    st.plotly_chart(fig3, use_container_width=True)

# ======================================
# FOOTER
# ======================================
st.divider()
st.markdown(
    "<p style='text-align:center; color:#505070; font-size:0.8em;'>"
    "Built with Streamlit · KMeans (k=5) · StandardScaler · Plotly"
    "</p>",
    unsafe_allow_html=True
)
