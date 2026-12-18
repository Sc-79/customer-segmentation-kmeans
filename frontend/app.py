import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
import yaml

st.set_page_config(page_title="K-Means Customer Segmentation", page_icon="🎯", layout="wide")

config = yaml.safe_load(Path("configs/config.yaml").read_text())
model_path = Path(config["model"]["save_path"])
data_path = Path(config["model"]["clustered_data_path"])

st.title("🎯 K-Means Customer Segmentation")
st.caption("Automatically group mall customers into smart marketing segments using Unsupervised Learning ✨")

if not model_path.exists() or not data_path.exists():
    st.error("Model not found! Run `python -m src.train` first.")
    st.stop()

model = joblib.load(model_path)
df = pd.read_csv(data_path)
features = config["data"]["features"]

# Sidebar: Predict new customer segment
st.sidebar.header("Test a New Customer")
income = st.sidebar.slider("Annual Income (k$)", 15, 140, 60)
spending = st.sidebar.slider("Spending Score (1-100)", 1, 100, 50)

new_point = pd.DataFrame([[income, spending]], columns=features)
pred_cluster = int(model.predict(new_point)[0])

st.sidebar.success(f"Assigned Segment: **Cluster {pred_cluster}**")

# Main Plot
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Interactive Customer Clusters")
    df["Cluster Label"] = df["Cluster"].astype(str)
    fig = px.scatter(
        df,
        x=features[0],
        y=features[1],
        color="Cluster Label",
        hover_data=["Age", "Gender"] if "Age" in df.columns else None,
        title="Annual Income vs Spending Score",
    )
    fig.add_scatter(
        x=[income], y=[spending],
        mode="markers",
        marker=dict(size=16, color="black", symbol="star"),
        name="New Customer",
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Cluster Averages")
    summary = df.groupby("Cluster")[features].mean().round(1)
    summary["Count"] = df.groupby("Cluster").size()
    st.dataframe(summary, use_container_width=True)