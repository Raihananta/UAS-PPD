"""Script training modular & reproducible untuk prediksi harga pangan (World Bank RTFP).

Menjalankan:
1. Preprocessing bebas data leakage (fit scaler & batas winsorize hanya di data train)
2. Training 3 model: Linear Regression, Random Forest, dan MLP Regressor
3. Penyimpanan seluruh artefak .pkl dan metadata JSON di folder `artifacts/`
4. Evaluasi Val & Test + ekspor ringkasan CSV/JSON di folder `evaluation/`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor

from config import (
    ARTIFACTS_DIR,
    COUNTRY_CSV,
    DETAILS_CSV,
    EVAL_DIR,
    HORIZON_MONTHS,
    MLP_PARAMS,
    MODEL_SPECS,
    RF_PARAMS,
    TRAIN_END,
    VAL_END,
)
from preprocessing import prepare_datasets


def eval_regression(
    y_true_ret: pd.Series | np.ndarray,
    y_pred_ret: pd.Series | np.ndarray,
    close_raw: pd.Series | np.ndarray,
    close_next_true: pd.Series | np.ndarray,
) -> Dict[str, float]:
    """Menghitung MAE (return), RMSE (return), R^2, dan MAPE harga (%)."""
    mae = float(mean_absolute_error(y_true_ret, y_pred_ret))
    rmse = float(np.sqrt(mean_squared_error(y_true_ret, y_pred_ret)))
    r2 = float(r2_score(y_true_ret, y_pred_ret))
    close_pred = np.asarray(close_raw) * np.exp(np.asarray(y_pred_ret))
    mape = float(np.mean(np.abs((np.asarray(close_next_true) - close_pred) / np.asarray(close_next_true))) * 100)
    return {
        "MAE (return)": mae,
        "RMSE (return)": rmse,
        "R2": r2,
        "MAPE harga %": mape,
    }


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Dict[str, object]:
    """Melatih ketiga model regresi dengan hyperparameter baku dari UTS."""
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    rf_model = RandomForestRegressor(**RF_PARAMS)
    rf_model.fit(X_train, y_train)

    mlp_model = MLPRegressor(**MLP_PARAMS)
    mlp_model.fit(X_train, y_train)

    return {
        "Linear Regression": lr_model,
        "Random Forest": rf_model,
        "MLP": mlp_model,
    }


def build_metrics_table(val: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Menghitung tabel metrik Val & Test untuk Naive Baseline + 3 model."""
    records: List[Dict[str, object]] = []
    for split_name, df_split in [("Val", val), ("Test", test)]:
        y_true = df_split["ret_next"]
        close_raw = df_split["close_raw"]
        close_next = df_split["close_next"]

        # Naive Baseline: prediksi return = 0 (harga bulan depan = harga bulan ini)
        naive_row = eval_regression(y_true, np.zeros(len(y_true)), close_raw, close_next)
        naive_row.update({"Split": split_name, "Model": "Naive Baseline"})
        records.append(naive_row)

        for model_name, spec in MODEL_SPECS.items():
            pred_col = spec["pred_col"]
            row = eval_regression(y_true, df_split[pred_col], close_raw, close_next)
            row.update({"Split": split_name, "Model": model_name})
            records.append(row)

    cols = ["Split", "Model", "MAE (return)", "RMSE (return)", "R2", "MAPE harga %"]
    return pd.DataFrame(records)[cols]


def export_evaluation_summaries(
    val: pd.DataFrame,
    test: pd.DataFrame,
    models: Dict[str, object],
    features: List[str],
    country_profile: pd.DataFrame | None,
    eval_dir: Path = EVAL_DIR,
) -> pd.DataFrame:
    """Mengekspor ringkasan evaluasi (metrik, prediksi test, koefisien fitur) ke CSV & JSON."""
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tabel metrik Val/Test
    metrics_df = build_metrics_table(val, test)
    metrics_df.to_csv(eval_dir / "metrics_summary.csv", index=False)
    metrics_json = {
        "splits": {
            split: metrics_df[metrics_df["Split"] == split]
            .drop(columns=["Split"])
            .to_dict(orient="records")
            for split in ["Val", "Test"]
        },
        "records": metrics_df.to_dict(orient="records"),
    }
    (eval_dir / "metrics_summary.json").write_text(
        json.dumps(metrics_json, indent=2), encoding="utf-8"
    )

    # 2. Data prediksi test set (dan val set untuk kelengkapan halaman Evaluasi)
    base_cols = ["country", "date", "close_raw", "close_next", "ret_next", "spike", "spike_thr"]
    pred_cols = [spec["pred_col"] for spec in MODEL_SPECS.values()]

    def _format_preds(df_split: pd.DataFrame) -> pd.DataFrame:
        out = df_split[base_cols + pred_cols].copy()
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        for spec in MODEL_SPECS.values():
            key = spec["key"]
            pcol = spec["pred_col"]
            out[f"close_pred_{key}"] = out["close_raw"] * np.exp(out[pcol])
            out[f"residual_{key}"] = out[pcol] - out["ret_next"]
        return out

    test_pred_df = _format_preds(test)
    val_pred_df = _format_preds(val)

    test_pred_df.to_csv(eval_dir / "test_predictions.csv", index=False)
    (eval_dir / "test_predictions.json").write_text(
        test_pred_df.to_json(orient="records", indent=2), encoding="utf-8"
    )
    val_pred_df.to_csv(eval_dir / "val_predictions.csv", index=False)

    # 3. Koefisien fitur Linear Regression + Feature Importance Random Forest
    lr_model = models["Linear Regression"]
    rf_model = models["Random Forest"]
    coef_df = pd.DataFrame(
        {
            "feature": features,
            "lr_coefficient": lr_model.coef_,
            "abs_lr_coefficient": np.abs(lr_model.coef_),
            "rf_importance": rf_model.feature_importances_,
        }
    ).sort_values("abs_lr_coefficient", ascending=False).reset_index(drop=True)

    coef_df.to_csv(eval_dir / "feature_coefficients.csv", index=False)
    coef_json = {
        "intercept_lr": float(lr_model.intercept_),
        "features": coef_df.to_dict(orient="records"),
    }
    (eval_dir / "feature_coefficients.json").write_text(
        json.dumps(coef_json, indent=2), encoding="utf-8"
    )

    # 4. Profil negara (dari data train + metadata)
    if country_profile is not None:
        country_profile.to_csv(eval_dir / "country_profile.csv")

    return metrics_df


def run_training_pipeline(
    country_csv: Path | str = COUNTRY_CSV,
    details_csv: Path | str = DETAILS_CSV,
    artifacts_dir: Path = ARTIFACTS_DIR,
    eval_dir: Path = EVAL_DIR,
) -> Dict[str, object]:
    """Menjalankan seluruh pipeline training end-to-end."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Menjalankan preprocessing (fit hanya pada data train)...")
    data = prepare_datasets(country_csv=country_csv, details_csv=details_csv)
    train = data["train"]
    val = data["val"]
    test = data["test"]
    scaler = data["scaler"]
    winsorize_bounds = data["winsorize_bounds"]
    features = data["features"]
    country_profile = data["country_profile"]

    print(
        f"      Train: {len(train)} baris ({train['date'].min():%Y-%m} s/d {train['date'].max():%Y-%m}) | "
        f"Val: {len(val)} baris | Test: {len(test)} baris | Fitur: {len(features)}"
    )

    X_train, y_train = train[features], train["ret_next_clip"]
    X_val = val[features]
    X_test = test[features]

    print("[2/4] Melatih model (Linear Regression, Random Forest, MLP)...")
    models = train_models(X_train, y_train)

    for model_name, model in models.items():
        pred_col = MODEL_SPECS[model_name]["pred_col"]
        train[pred_col] = model.predict(X_train)
        val[pred_col] = model.predict(X_val)
        test[pred_col] = model.predict(X_test)

    print(f"[3/4] Menyimpan artefak model & preprocessing ke '{artifacts_dir}'...")
    for model_name, model in models.items():
        joblib.dump(model, artifacts_dir / MODEL_SPECS[model_name]["filename"])
    joblib.dump(scaler, artifacts_dir / "scaler.pkl")
    joblib.dump(winsorize_bounds, artifacts_dir / "winsorize_bounds.pkl")

    features_meta = {
        "features": features,
        "num_features": winsorize_bounds["num_features"],
        "temporal_features": winsorize_bounds["temporal_features"],
        "countries": winsorize_bounds["countries"],
        "target": "ret_next",
        "target_clipped": "ret_next_clip",
        "label": "spike",
        "horizon_months": HORIZON_MONTHS,
        "price_from_return": "close_next = close_raw * exp(ret_pred)",
        "train_end": TRAIN_END,
        "val_end": VAL_END,
        "clip_bounds": {
            "lo": winsorize_bounds["lo"],
            "hi": winsorize_bounds["hi"],
        },
        "target_clip_bounds": winsorize_bounds["target_clip_bounds"],
        "spike_thresholds": winsorize_bounds["spike_thresholds"],
    }
    (artifacts_dir / "features.json").write_text(
        json.dumps(features_meta, indent=2), encoding="utf-8"
    )

    print(f"[4/4] Mengevaluasi model dan mengekspor ringkasan ke '{eval_dir}'...")
    metrics_df = export_evaluation_summaries(
        val=val,
        test=test,
        models=models,
        features=features,
        country_profile=country_profile,
        eval_dir=eval_dir,
    )

    print("\n=== RINGKASAN EVALUASI (VAL & TEST) ===")
    print(metrics_df.to_string(index=False))
    print("\nPipeline selesai dengan sukses!")

    return {
        "models": models,
        "metrics": metrics_df,
        "artifacts_dir": artifacts_dir,
        "eval_dir": eval_dir,
    }


if __name__ == "__main__":
    run_training_pipeline()
