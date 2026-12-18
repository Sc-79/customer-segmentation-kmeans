# Customer Segmentation (K-Means Clustering)

An end-to-end **Unsupervised Machine Learning** project using **K-Means Clustering**, direct **Kaggle** dataset ingestion via `kagglehub`, an interactive **Streamlit + Plotly** dashboard, and `pytest` tests.

## Quickstart
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.train
python -m pytest -v
streamlit run frontend/app.py