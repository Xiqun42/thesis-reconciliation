"""Append-only notebook diagnostics for P_ls = B @ pinv(F).

The existing Robust function is called unchanged and its actual CVXPY P.value
is captured. No matrix is reconstructed from forecasts. The temporary solve
wrapper is restored even on failure; use this helper sequentially, not in threads.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import time

import cvxpy as cp
import numpy as np
import pandas as pd


def capture_robust_fit(callback, shape, output_dir, *, time_limit=180.0, eps=None):
    """Run one existing final fit and retrieve its actual optimization variable."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    previous_solve = cp.Problem.solve
    captured = []

    def solve_and_capture(problem, *args, **kwargs):
        params = dict(kwargs.get("mosek_params", {}))
        params["MSK_DPAR_OPTIMIZER_MAX_TIME"] = float(time_limit)
        kwargs["mosek_params"] = params
        if eps is not None:
            kwargs["eps"] = float(eps)
        start = time.perf_counter()
        value = previous_solve(problem, *args, **kwargs)
        matches = [v for v in problem.variables() if v.shape == tuple(shape)]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one P variable of shape {shape}; found {len(matches)}.")
        variable = matches[0]
        if problem.status != cp.OPTIMAL or variable.value is None:
            raise RuntimeError(f"No accepted Robust P: status={problem.status}.")
        P = np.asarray(variable.value, dtype=float).copy()
        if not np.isfinite(P).all():
            raise RuntimeError("Robust P contains nonfinite coefficients.")
        captured.append((P, {
            "status": problem.status,
            "solver": problem.solver_stats.solver_name,
            "objective": float(problem.value),
            "solve_wall_seconds": time.perf_counter() - start,
            "solver_seconds": problem.solver_stats.solve_time,
            "comparison_time_limit": time_limit,
            "comparison_eps": eps,
            "legacy_psd_auxiliary_variables": sum(
                v.shape == (shape[1], shape[1]) and v.attributes.get("PSD", False)
                for v in problem.variables()),
        }))
        return value

    cp.Problem.solve = solve_and_capture
    try:
        with (output_dir / "robust_replay.log").open("w", encoding="utf-8") as stream:
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                returned = callback()
        if len(captured) != 1:
            raise RuntimeError(f"Expected one final fit; captured {len(captured)} solves.")
        P, diagnostic = captured[0]
        (output_dir / "robust_replay.json").write_text(
            json.dumps(diagnostic, indent=2), encoding="utf-8")
        return P, diagnostic, returned
    except Exception as exc:
        (output_dir / "robust_replay_error.json").write_text(
            json.dumps({"error": type(exc).__name__, "message": str(exc)}, indent=2),
            encoding="utf-8")
        raise
    finally:
        cp.Problem.solve = previous_solve


def _relative(a, reference):
    return float(np.linalg.norm(a) / max(np.linalg.norm(reference), 1e-30))


def _worst_case(E, lower, upper, *, y_scale, w_scale, output_dir, name, time_limit):
    """Evaluate the same fixed PSD uncertainty box for each fitted matrix."""
    m, T = E.shape
    G = (E / y_scale) @ (E / y_scale).T / T
    M = cp.Variable((m, m), PSD=True)
    problem = cp.Problem(cp.Maximize(cp.sum(cp.multiply(G, M))),
                         [M >= lower / w_scale, M <= upper / w_scale])
    start = time.perf_counter()
    problem.solve(solver=cp.MOSEK, verbose=False,
                  mosek_params={"MSK_DPAR_OPTIMIZER_MAX_TIME": float(time_limit)})
    if problem.status != cp.OPTIMAL or M.value is None:
        raise RuntimeError(f"Cannot certify the fixed PSD uncertainty box: {problem.status}.")
    W = (M.value + M.value.T) / 2
    minimum_eigenvalue = float(np.linalg.eigvalsh(W).min())
    violation = float(max(0., np.max(lower / w_scale - W),
                          np.max(W - upper / w_scale), -minimum_eigenvalue))
    relative_violation = violation / max(float(np.linalg.norm(W, ord=2)),
                                          float(np.max(np.abs(lower / w_scale))),
                                          float(np.max(np.abs(upper / w_scale))), 1.)
    if relative_violation > 1e-5:
        raise RuntimeError(f"Uncertainty witness failed feasibility: {relative_violation:g}.")
    np.save(output_dir / f"M_worst_{name}.npy", W * w_scale)
    return {
        "loss": float(np.sum(G * W) * w_scale * y_scale**2),
        "status": problem.status,
        "seconds": time.perf_counter() - start,
        "relative_violation": relative_violation,
        "minimum_eigenvalue_scaled": minimum_eigenvalue,
    }


def compare_projection(Y, F, S, P_robust, *, lower, upper, output_dir,
                       case, series, bottoms, F_test=None, Y_test=None,
                       calibration_index=None, robust_diagnostic=None,
                       rcond=1e-12, time_limit=180.0):
    """Inputs use paper orientation: Y,F are m x T, and S is m x n.

    Raw P equality is distinct from equality on the calibration input span.
    The optional aligned LS matrix only copies Robust's unidentified directions;
    it does not replace the unanchored Moore-Penrose matrix being compared.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    Y, F, S, P_robust = [np.asarray(a, dtype=float) for a in (Y, F, S, P_robust)]
    m, T = F.shape
    n = S.shape[1]
    if Y.shape != F.shape or S.shape[0] != m or P_robust.shape != (n, m):
        raise ValueError("Inconsistent Y, F, S, or P dimensions.")
    if not all(np.isfinite(a).all() for a in (Y, F, S, P_robust)):
        raise ValueError("Nonfinite calibration data or coefficients.")
    if not np.allclose(S[-n:], np.eye(n), rtol=0, atol=1e-12):
        raise ValueError("Bottom series must occupy the last n rows, as in these notebooks.")
    B = Y[-n:]
    coherence = _relative(Y - S @ B, Y)
    if coherence > 1e-10:
        raise ValueError(f"Observed calibration data are not coherent: {coherence:g}.")
    start = time.perf_counter()
    F_plus = np.linalg.pinv(F, rcond=rcond)
    P_ls = B @ F_plus
    ls_seconds = time.perf_counter() - start
    singular = np.linalg.svd(F, compute_uv=False)
    rank = int(np.sum(singular > rcond * singular[0]))
    Q = F @ F_plus
    delta = P_robust - P_ls
    identified_delta = delta @ Q
    null_delta = delta @ (np.eye(m) - Q)
    P_aligned = P_ls + null_delta
    E_ls, E_robust = Y - S @ P_ls @ F, Y - S @ P_robust @ F
    y_scale = max(float((np.abs(Y).mean() + np.abs(F).mean()) / 2), 1e-30)
    lower, upper = np.asarray(lower), np.asarray(upper)
    if lower.shape != (m, m) or upper.shape != (m, m) or np.any(lower > upper):
        raise ValueError("Invalid fixed uncertainty bounds.")
    w_scale = max(float((np.abs(lower).mean() + np.abs(upper).mean()) / 2), 1e-30)
    loss_ls = _worst_case(E_ls, lower, upper, y_scale=y_scale, w_scale=w_scale,
                          output_dir=output_dir, name="ls", time_limit=time_limit)
    loss_robust = _worst_case(E_robust, lower, upper, y_scale=y_scale, w_scale=w_scale,
                              output_dir=output_dir, name="robust", time_limit=time_limit)
    loss_relative_gap = abs(loss_robust["loss"] - loss_ls["loss"]) / max(
        abs(loss_ls["loss"]), abs(loss_robust["loss"]), 1e-12 * w_scale * y_scale**2)
    # Numerical checks of the proof for several nonzero perturbations.
    rng = np.random.default_rng(20261010)
    gram_errors = []
    G0 = E_ls @ E_ls.T
    for _ in range(5):
        D = rng.normal(size=(n, m)) * max(np.linalg.norm(P_ls), 1.) / np.sqrt(n*m) * .01
        H = S @ D @ F
        actual = (E_ls - H) @ (E_ls - H).T
        gram_errors.append(_relative(actual - G0 - H @ H.T, actual))
    row = {
        "case": case, "n_bottom": n, "n_series": m, "T": T,
        "forecast_rank": rank, "nullity": m-rank, "pinv_rcond": rcond,
        "forecast_condition_retained": float(singular[0] / singular[rank-1]),
        "coherence_relative_error": coherence,
        "ls_seconds": ls_seconds,
        "P_max_abs_difference": float(np.max(np.abs(delta))),
        "P_relative_difference": _relative(delta, P_ls),
        "P_allclose": bool(np.allclose(P_robust, P_ls, rtol=1e-4, atol=1e-6)),
        "identified_P_relative_difference": _relative(identified_delta, P_ls),
        "nullspace_P_relative_difference": _relative(null_delta, P_ls),
        "aligned_P_relative_difference": _relative(P_robust-P_aligned, P_robust),
        "calibration_prediction_relative_difference": _relative(S @ delta @ F, Y),
        "ls_normal_equation_relative_error": float(np.linalg.norm(E_ls @ F.T) /
            max(np.linalg.norm(Y)*np.linalg.norm(F), 1e-30)),
        "robust_normal_equation_relative_error": float(np.linalg.norm(E_robust @ F.T) /
            max(np.linalg.norm(Y)*np.linalg.norm(F), 1e-30)),
        "gram_identity_max_relative_error": max(gram_errors),
        "worst_case_mean_loss_ls": loss_ls["loss"],
        "worst_case_mean_loss_robust": loss_robust["loss"],
        "worst_case_loss_relative_gap": float(loss_relative_gap),
        "ls_witness_relative_violation": loss_ls["relative_violation"],
        "robust_witness_relative_violation": loss_robust["relative_violation"],
    }
    if robust_diagnostic:
        row.update({"robust_status": robust_diagnostic["status"],
                    "robust_solve_wall_seconds": robust_diagnostic["solve_wall_seconds"],
                    "legacy_psd_auxiliary_variables": robust_diagnostic["legacy_psd_auxiliary_variables"]})
    arrays = dict(P_ls=P_ls, P_robust=P_robust, P_ls_aligned=P_aligned, Y=Y, F=F,
                  S=S, lower=lower, upper=upper, series=np.asarray(series, dtype=str),
                  bottoms=np.asarray(bottoms, dtype=str))
    if calibration_index is not None:
        arrays["calibration_index"] = np.asarray(calibration_index, dtype=str)
    if F_test is not None:
        F_test = np.asarray(F_test, dtype=float)
        pred_ls, pred_r, pred_a = [S @ P @ F_test for P in (P_ls,P_robust,P_aligned)]
        row["test_prediction_relative_difference"] = _relative(pred_r-pred_ls, pred_r)
        row["aligned_test_prediction_relative_difference"] = _relative(pred_r-pred_a, pred_r)
        arrays["F_test"] = F_test
        if Y_test is not None:
            Y_test = np.asarray(Y_test, dtype=float)
            arrays["Y_test"] = Y_test
            for name,pred in [("ls",pred_ls),("robust",pred_r),("ls_aligned",pred_a)]:
                row[f"test_mean_series_RMSE_{name}"] = float(np.sqrt(np.mean((pred-Y_test)**2,axis=1)).mean())
    row["calibration_predictions_close"] = row["calibration_prediction_relative_difference"] < 1e-5
    row["worst_case_losses_close"] = row["worst_case_loss_relative_gap"] < 1e-4
    if row["P_allclose"] and row["worst_case_losses_close"]:
        row["interpretation"] = "Matrices and worst-case losses agree within the reported tolerances."
    elif row["calibration_predictions_close"] and rank < m:
        row["interpretation"] = "Calibration fits agree; compare nullspace components and test predictions separately."
    else:
        row["interpretation"] = "Numerical discrepancy remains; inspect rank, conditioning, solver accuracy, and losses."
    np.savez_compressed(output_dir / "matrices.npz", **arrays)
    for name,P in [("P_ls",P_ls),("P_robust",P_robust),("P_difference",delta),("P_ls_aligned",P_aligned)]:
        pd.DataFrame(P,index=bottoms,columns=series).to_csv(output_dir / f"{name}.csv")
    pd.DataFrame([row]).to_csv(output_dir / "comparison.csv",index=False)
    (output_dir / "comparison.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
    return row, P_ls, P_aligned


def show_comparison(rows):
    """Compact notebook output; full matrices and diagnostics are saved on disk."""
    from IPython.display import display
    df = pd.DataFrame(rows)
    columns = ["case","T","n_series","forecast_rank","P_relative_difference",
               "P_allclose","calibration_prediction_relative_difference",
               "worst_case_loss_relative_gap","test_mean_series_RMSE_ls",
               "test_mean_series_RMSE_robust"]
    display(df[[c for c in columns if c in df]].round(8))
    for row in rows:
        print(row["case"],":",row["interpretation"])
    return df
