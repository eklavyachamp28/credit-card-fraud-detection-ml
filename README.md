# Credit Card Fraud Detection (ML)

An end-to-end, reproducible baseline for detecting rare fraudulent transactions. The project uses a synthetic, imbalanced dataset so it runs without private financial data.

## What it demonstrates
- Data preparation and stratified train/test split
- Class-weighted logistic regression in a scikit-learn pipeline
- Imbalance-aware evaluation: precision, recall, F1, ROC-AUC and average precision (PR-AUC)
- Fixed demo decision threshold and saved model artifact
- FastAPI prediction endpoint with input validation

## Run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
uvicorn app:app --reload
```
Open http://127.0.0.1:8000/docs.

## Example
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"amount":125.50,"txn_hour":2,"distance_from_home_km":42.0,"velocity_1h":8,"is_foreign":1}'
```

The training script prints metrics and writes `model.joblib`. The API loads that artifact during prediction requests. Training can finish after the API starts, but predictions require the file. Synthetic results are illustrative, not evidence of real-world fraud performance. A production system would need temporal validation, leakage controls, calibrated thresholds, drift monitoring, explainability, access controls and review workflows.

## Stack
Python · pandas · NumPy · scikit-learn · joblib · FastAPI · pytest

## Experiment tracking extension (optional)
Install `pip install -r requirements-tracking.txt`, then run `python experiment_tracking.py --tracker mlflow` for local **MLflow** metrics or `python experiment_tracking.py --tracker wandb` for **Weights & Biases** (requires your W&B account configuration). `--tracker none` runs without logging. The extension trains a reproducible, class-weighted synthetic-data baseline and logs ROC-AUC/PR-AUC with configuration metadata. It does not upload raw transactions. This is separate from the primary `train.py` pipeline; no production tracking is claimed.

## API readiness and review decisions

`GET /health` reports whether the trained model artifact exists through `model_loaded`. The service can respond to health checks before training, but `POST /predict` returns HTTP 503 until `model.joblib` exists. Run the API from the directory where `python train.py` wrote the file. The demo returns `review` for scores at or above 0.5. The score and threshold are intended for synthetic-data demonstrations.

For the optional tracking experiment, compare average precision (`pr_auc`) with `positive_base_rate` from the same holdout. The positive rate is the reference level for random ranking. Compare runs on the same holdout because changing class prevalence can change average precision.

The prediction API expects `txn_hour` in the range 0–23 and `is_foreign` as 0 or 1. Requests with out-of-range values receive HTTP 422. These fields use the same representation as the training pipeline.
