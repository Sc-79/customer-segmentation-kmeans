from pathlib import Path
import joblib
import pandas as pd
import yaml


def test_model_and_prediction():
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    model_path = Path(config["model"]["save_path"])
    assert model_path.exists(), "Run 'python -m src.train' first!"
    model = joblib.load(model_path)
    sample = pd.DataFrame([[50, 50]], columns=config["data"]["features"])
    pred = model.predict(sample)
    assert len(pred) == 1