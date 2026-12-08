

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inference import FoodPricePredictor


class TestMLPipelineQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = FoodPricePredictor()
        cls.df_raw = pd.read_csv(
            ROOT / "data" / "WLD_RTFP_country_2023-10-02.csv",
            parse_dates=["date"],
        ).rename(columns=str.lower)

    def test_01_artifacts_and_size_limit(self):
        """Pastikan semua artefak ada dan ukuran < 100 MB (aman untuk GitHub)."""
        required_artifacts = [
            "model_lr.pkl",
            "model_rf.pkl",
            "model_mlp.pkl",
            "scaler.pkl",
            "winsorize_bounds.pkl",
            "features.json",
        ]
        for fname in required_artifacts:
            fpath = ROOT / "artifacts" / fname
            self.assertTrue(fpath.exists(), f"Artefak hilang: {fname}")
            size_mb = fpath.stat().st_size / (1024 * 1024)
            self.assertLess(size_mb, 100, f"{fname} terlalu besar ({size_mb:.1f} MB)")

    def test_02_evaluation_files_integrity(self):
        """Cek jumlah baris file evaluasi & konsistensi metrik utama."""
        test_pred = pd.read_csv(ROOT / "evaluation" / "test_predictions.csv")
        val_pred = pd.read_csv(ROOT / "evaluation" / "val_predictions.csv")
        feat_coef = pd.read_csv(ROOT / "evaluation" / "feature_coefficients.csv")
        profile = pd.read_csv(ROOT / "evaluation" / "country_profile.csv")
        metrics = pd.read_csv(ROOT / "evaluation" / "metrics_summary.csv")

        self.assertEqual(len(test_pred), 525, "Test set harus 525 baris")
        self.assertEqual(len(val_pred), 575, "Val set harus 575 baris")
        self.assertEqual(len(feat_coef), 43, "Jumlah fitur harus 43")
        self.assertEqual(len(profile), 25, "Profil negara harus 25 baris")
        self.assertFalse(metrics.isna().any().any(), "metrics_summary mengandung NaN")

        with open(ROOT / "artifacts" / "features.json", encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(len(meta["countries"]), 25)
        self.assertEqual(len(self.predictor.countries), 25)

    def test_03_parity_against_readme_benchmarks(self):
        """Uji konsistensi 3 sampel acuan 2023-09-01 dari README Anggota 1."""
        benchmarks = [
            ("Afghanistan", -0.00611, -0.00126, "Rendah"),
            ("Sudan", 0.04534, 0.04262, "Sedang"),
            ("Cameroon", -0.00732, -0.00091, "Rendah"),
        ]
        for country, exp_lr, exp_rf, exp_risk in benchmarks:
            hist = (
                self.df_raw[
                    (self.df_raw["country"] == country)
                    & (self.df_raw["date"] <= "2023-09-01")
                ]
                .dropna(subset=["close"])
                .sort_values("date")[["date", "open", "high", "low", "close"]]
            )
            res = self.predictor.predict(
                country=country, latest_data=hist, model_name="all"
            )
            lr_res = res["predictions"]["lr"]
            rf_res = res["predictions"]["rf"]

            self.assertAlmostEqual(
                lr_res["pred_log_return"], exp_lr, places=3,
                msg=f"LR mismatch pada {country}",
            )
            self.assertAlmostEqual(
                rf_res["pred_log_return"], exp_rf, places=3,
                msg=f"RF mismatch pada {country}",
            )
            self.assertEqual(rf_res["risk_category"], exp_risk)

            # Verifikasi rumus konversi harga: close_current * exp(pred_log_return)
            expected_price = lr_res["close_current"] * math.exp(lr_res["pred_log_return"])
            self.assertAlmostEqual(lr_res["close_next_pred"], expected_price, places=4)

    def test_04_all_25_countries_smoke_and_extreme_cases(self):
        """Uji seluruh 25 negara termasuk hiperinflasi & data awal kosong (Cameroon/Lao PDR)."""
        valid_risks = {"Rendah", "Sedang", "Tinggi"}
        for country in self.predictor.countries:
            last_row = (
                self.df_raw[self.df_raw["country"] == country]
                .dropna(subset=["close"])
                .sort_values("date")
                .iloc[-1]
            )
            latest_input = {
                "date": last_row["date"].strftime("%Y-%m-%d"),
                "open": float(last_row["open"]),
                "high": float(last_row["high"]),
                "low": float(last_row["low"]),
                "close": float(last_row["close"]),
            }
            res = self.predictor.predict(
                country=country, latest_data=latest_input, model_name="all"
            )
            for m in ("lr", "rf", "mlp"):
                pred = res["predictions"][m]
                self.assertTrue(np.isfinite(pred["pred_log_return"]), f"{country}/{m} NaN/Inf")
                self.assertGreater(pred["close_next_pred"], 0, f"{country}/{m} harga <= 0")
                self.assertIn(pred["risk_category"], valid_risks)

    def test_05_audit_edge_case_validation(self):
        """Audit input tidak valid untuk dicatat apakah sudah ditangani inference.py atau perlu di Backend."""
        bad_cases = [
            ("negara_tidak_valid", "Indonesia", {"date": "2023-10-01", "open": 1.0, "high": 1.1, "low": 0.9, "close": 1.0}, "rf"),
            ("model_tidak_valid", "Sudan", {"date": "2023-10-01", "open": 94.0, "high": 98.5, "low": 93.2, "close": 96.0}, "xgboost"),
            ("ohlc_terbalik_low_gt_high", "Sudan", {"date": "2023-10-01", "open": 94.0, "high": 90.0, "low": 99.0, "close": 96.0}, "rf"),
            ("harga_di_bawah_0_05", "South Sudan", {"date": "2023-10-01", "open": 0.02, "high": 0.03, "low": 0.01, "close": 0.02}, "rf"),
            ("harga_negatif", "Sudan", {"date": "2023-10-01", "open": -1.0, "high": 1.0, "low": -2.0, "close": -0.5}, "rf"),
        ]
        print("\n=== AUDIT VALIDASI EDGE CASE DI inference.py ===")
        for label, country, data, model in bad_cases:
            try:
                self.predictor.predict(country=country, latest_data=data, model_name=model)
                print(f"[PERLU GUARD DI BACKEND] {label}: tidak ditolak oleh inference.py")
            except Exception as exc:
                print(f"[SUDAH DITOLAK] {label}: {type(exc).__name__} -> {exc}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

EOF