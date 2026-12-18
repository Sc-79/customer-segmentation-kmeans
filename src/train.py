import logging
from pathlib import Path
import joblib
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.data_loader import load_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def train():
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    df = load_data(config)

    features = config["data"]["features"]
    X = df[features]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=config["model"]["n_clusters"], random_state=config["model"]["random_state"], n_init=10)),
    ])

    logging.info("Training K-Means Clustering pipeline...")
    df["Cluster"] = pipeline.fit_predict(X)

    # Quality check (Silhouette Score: -1 to +1, higher is better)
    X_scaled = pipeline.named_steps["scaler"].transform(X)
    score = silhouette_score(X_scaled, df["Cluster"])
    logging.info(f"Silhouette Score: {score:.4f}")

    # Save model & clustered dataset
    save_path = Path(config["model"]["save_path"])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, save_path)
    df.to_csv(config["model"]["clustered_data_path"], index=False)
    logging.info(f"Model saved to {save_path}")


if __name__ == "__main__":
    train()