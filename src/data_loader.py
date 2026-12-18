import shutil
from pathlib import Path
import kagglehub
import pandas as pd


def load_data(config: dict) -> pd.DataFrame:
    data_cfg = config["data"]
    raw_dir = Path(data_cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / data_cfg["file_name"]

    if not destination.exists():
        print(f"Downloading {data_cfg['kaggle_dataset']} from Kaggle...")
        cached_path = Path(kagglehub.dataset_download(data_cfg["kaggle_dataset"]))
        shutil.copy(cached_path / data_cfg["file_name"], destination)
        print(f"Saved dataset to {destination}")

    return pd.read_csv(destination)