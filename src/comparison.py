"""Matrix and forecast checks from saved inputs; solver imports are optional."""
from pathlib import Path
import numpy as np
import pandas as pd

CASES = ("simulation_T36", "simulation_T16", "ny_taxi", "electricity20")
CASE_PATHS = {
    "simulation_T36": "simulation/ls_sdp_comparison/T36_seed2026",
    "simulation_T16": "simulation/ls_sdp_comparison/T16_seed2026",
    "ny_taxi": "ny_taxi/ls_sdp_comparison/final_fit",
    "electricity20": "electricity20/ls_sdp_comparison/final_fit",
}

def load_case(root, case):
    if case not in CASES:
        raise ValueError(case)
    with np.load(Path(root) / "results" / CASE_PATHS[case] / "matrices.npz", allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}

def compare_matrices(data, P_ls, P_sdp):
    S, F, Y = data["S"], data["F"], data["Y"]
    delta = P_sdp - P_ls
    relative = float(np.linalg.norm(delta, "fro") / max(np.linalg.norm(P_ls, "fro"), 1e-30))
    maximum = float(np.abs(delta).max())
    matrix_table = pd.DataFrame({"Measure": ["Relative Frobenius difference", "Maximum absolute coefficient difference"],
                                 "Value": [relative, maximum]})
    rows = []
    for name, P in (("Least squares", P_ls), ("Original SDP", P_sdp)):
        error = S @ P @ data["F_test"] - data["Y_test"]
        rows.append({"Method": name, "MAE": float(np.abs(error).mean()),
                     "RMSE": float(np.sqrt(np.mean(error**2, axis=1)).mean())})
    singular = np.linalg.svd(F, compute_uv=False)
    rank = int(np.sum(singular > singular[0]*1e-12))
    diagnostics = {"n_series": F.shape[0], "T": F.shape[1], "rank": rank,
                   "nullity": F.shape[0]-rank, "P_shape": list(P_ls.shape),
                   "P_relative_difference": relative, "P_max_abs_difference": maximum,
                   "forecast_condition_retained": float(singular[0]/singular[rank-1]),
                   "calibration_prediction_relative_difference": float(np.linalg.norm(S@delta@F)/max(np.linalg.norm(Y),1e-30)),
                   "n_test": data["Y_test"].shape[1]}
    return matrix_table, pd.DataFrame(rows), diagnostics

def rerun_legacy_sdp(data, *, time_limit=180):
    """Re-solve the saved final-fit legacy model with fixed saved bounds.

    This does not rerun bootstrap or hyperparameter selection. It retains the
    original extra PSD attributes of Xu/Xl. A rank-deficient case may return
    a different optimal P in a different solver run. Frozen files are not updated.
    """
    from electricity20 import Config, robust_projection
    P, info = robust_projection(data["Y"].T, data["F"].T, data["S"],
                                data["lower"], data["upper"],
                                Config(solver_time_limit_sec=time_limit))
    if info["status"] != "optimal" or P is None:
        raise RuntimeError(f"No accepted SDP solution: {info}")
    return P, info
