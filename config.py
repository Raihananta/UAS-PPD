"""Konfigurasi terpusat untuk pipeline ML prediksi harga pangan (World Bank RTFP)."""

from pathlib import Path

# Direktori proyek
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
EVAL_DIR = BASE_DIR / "evaluation"

# File dataset mentah
COUNTRY_CSV = DATA_DIR / "WLD_RTFP_country_2023-10-02.csv"
DETAILS_CSV = DATA_DIR / "WLD_RTP_details_2023-10-02.csv"

# Parameter preprocessing & split (identik dengan notebook UTS)
HORIZON_MONTHS = 1
COUNTRIES_FILTER = None  # None = gunakan seluruh 25 negara
TRAIN_END = "2019-12-01"
VAL_END = "2021-12-01"
SPIKE_QUANTILE = 0.80
MIN_CLOSE = 0.05
CLIP_QUANTILES = (0.01, 0.99)
RANDOM_STATE = 42

# Urutan baku fitur numerik (16 fitur) yang di-winsorize & di-scale
NUM_FEATURES = (
    [f"chg_{k}m" for k in [1, 2, 3, 6, 12]]
    + ["ret_lag1", "ret_lag2", "ret_lag3"]
    + [f"ma_gap_{w}" for w in [3, 6, 12]]
    + [f"vol_{w}" for w in [3, 6, 12]]
    + ["range_pct", "intra_ret"]
)

# Fitur temporal siklik (2 fitur, tidak di-scale)
TEMPORAL_FEATURES = ["month_sin", "month_cos"]

# Hyperparameter model terbaik dari hasil tuning UTS
RF_PARAMS = {
    "n_estimators": 150,
    "max_depth": 15,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

MLP_PARAMS = {
    "hidden_layer_sizes": (64, 32),
    "alpha": 0.01,
    "learning_rate_init": 0.001,
    "max_iter": 500,
    "random_state": RANDOM_STATE,
    "early_stopping": True,
    "validation_fraction": 0.1,
}

# Pemetaan nama model <-> nama kolom prediksi & nama file artefak
MODEL_SPECS = {
    "Linear Regression": {"key": "lr", "pred_col": "pred_lr", "filename": "model_lr.pkl"},
    "Random Forest": {"key": "rf", "pred_col": "pred_rf", "filename": "model_rf.pkl"},
    "MLP": {"key": "mlp", "pred_col": "pred_mlp", "filename": "model_mlp.pkl"},
}
