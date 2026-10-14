"""Recompute all reported LS–SDP metrics without MOSEK or model fitting."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from comparison import CASES, CASE_PATHS, load_case, compare_matrices

for case in CASES:
    data = load_case(ROOT, case)
    P = data["Y"][-data["S"].shape[1]:] @ np.linalg.pinv(data["F"], rcond=1e-12)
    matrices, errors, metrics = compare_matrices(data, P, data["P_robust"])
    saved = json.loads((ROOT / "results" / CASE_PATHS[case] / "comparison.json").read_text())
    for field in ("P_relative_difference", "P_max_abs_difference", "calibration_prediction_relative_difference"):
        np.testing.assert_allclose(metrics[field], saved[field], rtol=1e-7, atol=1e-14)
    for name, row in (("ls", 0), ("robust", 1)):
        np.testing.assert_allclose(errors.iloc[row].RMSE, saved[f"test_mean_series_RMSE_{name}"], rtol=1e-12)
    assert metrics["rank"] == saved["forecast_rank"]
    print(case, "OK; relative P difference =", metrics["P_relative_difference"])
print("All four comparisons match the recorded results.")
