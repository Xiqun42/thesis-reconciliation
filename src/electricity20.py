"""Reproducible 20-client electricity reconciliation experiment.

The fit period selects clients, groups them, and tunes seasonal-naive lags.
The validation week selects Robust alpha and calibration size. Only after that
selection do we refit with fit+validation data and score the test week.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Config:
    data_path: Path = Path(__file__).resolve().parents[1] / "data" / "processed" / "electricity_jan2013.txt"
    output_dir: Path = Path(__file__).resolve().parents[1] / "runs" / "electricity20"
    n_clients: int = 20
    n_groups: int = 4
    row_grid: tuple[int, ...] = (96, 192)
    alpha_grid: tuple[float, ...] = (0.5, 0.7, 0.9, 0.99)
    bootstrap: int = 300
    seed: int = 42
    solver: str = "MOSEK"
    solver_time_limit_sec: float = 300.0
    start: str = "2013-01-01 00:00:00"
    fit_end: str = "2013-01-15 00:00:00"
    val_end: str = "2013-01-22 00:00:00"
    test_end: str = "2013-01-29 00:00:00"


def _read_window(path: Path, columns: list[str], first: str, end: str, time_col: str) -> pd.DataFrame:
    pieces = []
    for chunk in pd.read_csv(
        path, sep=";", decimal=",", usecols=[time_col] + columns,
        chunksize=20_000, low_memory=False,
    ):
        timestamps = pd.to_datetime(chunk[time_col])
        keep = (timestamps >= pd.Timestamp(first)) & (timestamps < pd.Timestamp(end))
        if keep.any():
            part = chunk.loc[keep].copy()
            part.index = pd.DatetimeIndex(timestamps.loc[keep], name="datetime")
            pieces.append(part.drop(columns=time_col))
    if not pieces:
        raise ValueError(f"No observations in {first} to {end}")
    frame = pd.concat(pieces).sort_index()
    if frame.index.has_duplicates:
        raise ValueError("Duplicate timestamps in electricity data")
    return frame.loc[:, columns].astype(float)


def select_clients(fit_all: pd.DataFrame, all_clients: list[str], n_clients: int) -> tuple[list[str], pd.DataFrame]:
    """Replace each invalid original position by the nearest unused fit-active client."""
    fit = fit_all.loc[:, all_clients]
    finite = fit.notna().all(axis=0)
    nonzero = fit.abs().gt(0).any(axis=0)
    varying = fit.var(axis=0, ddof=1).gt(1e-12)
    eligible = finite & nonzero & varying
    positions = np.linspace(0, len(all_clients) - 1, n_clients, dtype=int)
    available = [i for i, name in enumerate(all_clients) if eligible[name]]
    if len(available) < n_clients:
        raise ValueError("Fewer than 20 fit-active clients")
    selected = []
    audit = []
    for position in positions:
        choice = min((i for i in available if i not in selected), key=lambda i: (abs(i - position), i))
        selected.append(choice)
        name = all_clients[choice]
        audit.append({
            "original_client": all_clients[position], "selected_client": name,
            "replaced": choice != position, "original_fit_eligible": bool(eligible.iloc[position]),
            "selected_fit_nonzero_fraction": float(fit[name].ne(0).mean()),
            "selected_fit_mean": float(fit[name].mean()),
            "selected_fit_variance": float(fit[name].var(ddof=1)),
        })
    return [all_clients[i] for i in selected], pd.DataFrame(audit)


def prepare_data(cfg: Config) -> dict:
    if not cfg.data_path.exists():
        raise FileNotFoundError(cfg.data_path)
    header = pd.read_csv(cfg.data_path, sep=";", nrows=0).columns.tolist()
    time_col, all_clients = header[0], header[1:]
    # The selection pass reads only Jan 1–14, never validation or test rows.
    fit_all = _read_window(cfg.data_path, all_clients, cfg.start, cfg.fit_end, time_col)
    selected, selection_audit = select_clients(fit_all, all_clients, cfg.n_clients)
    # Only after the selection is frozen are the 20 selected series read for 28 days.
    subset = _read_window(cfg.data_path, selected, cfg.start, cfg.test_end, time_col)
    fit = subset.loc[subset.index < cfg.fit_end]
    val = subset.loc[(subset.index >= cfg.fit_end) & (subset.index < cfg.val_end)]
    test = subset.loc[(subset.index >= cfg.val_end) & (subset.index < cfg.test_end)]
    if not (len(fit) == 14 * 96 and len(val) == len(test) == 7 * 96):
        raise ValueError(f"Unexpected split sizes: {len(fit)}, {len(val)}, {len(test)}")
    slot = fit.index.hour * 4 + fit.index.minute // 15
    profile = fit.assign(time_slot=slot).groupby("time_slot")[selected].mean().reindex(range(96)).T
    profile = profile.div(profile.mean(axis=1).replace(0, np.nan), axis=0)
    if profile.isna().any().any():
        raise ValueError("Fit-only grouping profile contains NaNs")
    centers, _ = kmeans2(profile.to_numpy(), cfg.n_groups, minit="++", iter=100,
                         rng=np.random.default_rng(cfg.seed))
    if cfg.n_clients % cfg.n_groups:
        raise ValueError("Balanced groups require divisible client count")
    repeated = np.repeat(centers, cfg.n_clients // cfg.n_groups, axis=0)
    costs = ((profile.to_numpy()[:, None, :] - repeated[None, :, :]) ** 2).sum(axis=2)
    row_ids, slot_ids = linear_sum_assignment(costs)
    assignments = np.empty(cfg.n_clients, dtype=int)
    assignments[row_ids] = slot_ids // (cfg.n_clients // cfg.n_groups) + 1
    group_map = pd.DataFrame({"client": selected, "group": [f"Group_{v:02d}" for v in assignments]})
    group_map = group_map.sort_values(["group", "client"]).reset_index(drop=True)
    groups = sorted(group_map.group.unique())
    actual = pd.DataFrame(index=subset.index)
    for group in groups:
        members = group_map.loc[group_map.group.eq(group), "client"].tolist()
        actual[group] = subset[members].sum(axis=1)
    actual["Total"] = actual[groups].sum(axis=1)
    actual = pd.concat([actual[["Total"] + groups], subset[selected]], axis=1)
    summing = np.zeros((1 + cfg.n_groups + cfg.n_clients, cfg.n_clients))
    summing[0] = 1
    for row, group in enumerate(groups, start=1):
        members = group_map.loc[group_map.group.eq(group), "client"].tolist()
        summing[row, [selected.index(member) for member in members]] = 1
    summing[1 + cfg.n_groups:] = np.eye(cfg.n_clients)
    if not np.allclose((summing @ subset[selected].to_numpy().T).T, actual.to_numpy()):
        raise AssertionError("Hierarchy is not coherent")
    return {"actual": actual, "selected": selected, "selection_audit": selection_audit,
            "group_map": group_map, "groups": groups, "S": summing,
            "split_sizes": {"fit": len(fit), "validation": len(val), "test": len(test)},
            "all_clients": len(all_clients)}


def seasonal_naive(actual: pd.DataFrame, tune_end: str) -> tuple[pd.DataFrame, dict[str, int]]:
    tune = actual.loc[actual.index < tune_end]
    lags = {}
    for name in actual.columns:
        values = tune[name].to_numpy(dtype=float)
        scores = {lag: np.mean((values[lag:] - values[:-lag]) ** 2) for lag in (96, 672)}
        lags[name] = int(min(scores, key=scores.get))
    return pd.DataFrame({name: actual[name].shift(lag) for name, lag in lags.items()}, index=actual.index), lags


def covariance_shrinkage(errors: pd.DataFrame) -> tuple[np.ndarray, float]:
    x = errors.to_numpy(dtype=float)
    n, p = x.shape
    sample = np.cov(x, rowvar=False, ddof=1)
    centered = x - x.mean(axis=0)
    outer = centered[:, :, None] * centered[:, None, :]
    outer_mean = outer.mean(axis=0)
    cov_x = outer_mean * n / (n - 1)
    var_s = ((outer - outer_mean[None]) ** 2).sum(axis=0) * n / ((n - 1) ** 3)
    off_diag = ~np.eye(p, dtype=bool)
    denominator = np.square(cov_x[off_diag]).sum()
    intensity = 1.0 if denominator < 1e-12 else float(np.clip(var_s[off_diag].sum() / denominator, 0, 1))
    target = np.diag(np.diag(sample))
    return intensity * target + (1 - intensity) * sample, intensity


def bootstrap_precisions(errors: pd.DataFrame, cfg: Config) -> tuple[np.ndarray, float, float]:
    start = time.perf_counter()
    x = errors.to_numpy(dtype=float)
    n = len(x)
    _, intensity = covariance_shrinkage(errors)
    generator = np.random.default_rng(cfg.seed)
    samples = np.empty((cfg.bootstrap, x.shape[1], x.shape[1]))
    for i in range(cfg.bootstrap):
        draw = x[generator.integers(0, n, size=n)]
        cov = np.cov(draw, rowvar=False, ddof=1)
        cov = intensity * np.diag(np.diag(cov)) + (1 - intensity) * cov
        samples[i] = np.linalg.pinv((cov + cov.T) / 2)
    return samples, intensity, time.perf_counter() - start


def bounds(samples: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    return (np.percentile(samples, 50 * (1 - alpha), axis=0),
            np.percentile(samples, 50 * (1 + alpha), axis=0))


def robust_projection(y: np.ndarray, yhat: np.ndarray, S: np.ndarray,
                      W_lower: np.ndarray, W_upper: np.ndarray,
                      cfg: Config) -> tuple[np.ndarray | None, dict]:
    start = time.perf_counter()
    n_obs, n_series = y.shape
    scale_w = (np.abs(W_lower).mean() + np.abs(W_upper).mean()) / 2
    scale_y = (np.abs(y).mean() + np.abs(yhat).mean()) / 2
    lower = W_lower / max(scale_w, 1e-12)
    upper = W_upper / max(scale_w, 1e-12)
    scaled_y = y / max(scale_y, 1e-12)
    scaled_hat = yhat / max(scale_y, 1e-12)
    P = cp.Variable((S.shape[1], n_series))
    Xu = cp.Variable((n_series, n_series), PSD=True)
    Xl = cp.Variable((n_series, n_series), PSD=True)
    residual = scaled_y.T - S @ P @ scaled_hat.T
    block = cp.bmat([[Xu - Xl, residual], [residual.T, np.eye(n_obs)]])
    problem = cp.Problem(cp.Minimize(cp.trace(upper.T @ Xu) - cp.trace(lower.T @ Xl)),
                         [block >> 0, Xu >= 0, Xl >= 0])
    error = None
    try:
        problem.solve(solver=cfg.solver, verbose=False,
                      mosek_params={"MSK_DPAR_OPTIMIZER_MAX_TIME": float(cfg.solver_time_limit_sec)})
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    coefficients = None if P.value is None else np.asarray(P.value, dtype=float)
    diagnostics = {
        "solver_requested": cfg.solver,
        "solver_used": getattr(problem.solver_stats, "solver_name", None),
        "status": problem.status or "exception",
        "solve_seconds": time.perf_counter() - start,
        "max_abs_P": np.nan if coefficients is None else float(np.abs(coefficients).max()),
        "objective": np.nan if problem.value is None else float(problem.value),
        "error": error,
    }
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or coefficients is None:
        return None, diagnostics
    return coefficients, diagnostics


def _even_rows(index: pd.Index, n: int) -> pd.Index:
    if len(index) < n:
        raise ValueError(f"Only {len(index)} residual rows for requested {n}")
    positions = np.linspace(0, len(index) - 1, n, dtype=int)
    if len(np.unique(positions)) != n:
        raise AssertionError("Calibration row sample contains duplicates")
    return index[positions]


def _forecast_from_P(base: pd.DataFrame, S: np.ndarray, P: np.ndarray) -> pd.DataFrame:
    values = (S @ P @ base.to_numpy(dtype=float).T).T
    return pd.DataFrame(values, index=base.index, columns=base.columns)


def run_validation(data: dict, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    actual, S = data["actual"], data["S"]
    base, fit_lags = seasonal_naive(actual, cfg.fit_end)
    fit_index = actual.index[actual.index < cfg.fit_end]
    val_index = actual.index[(actual.index >= cfg.fit_end) & (actual.index < cfg.val_end)]
    errors_fit = (base.loc[fit_index] - actual.loc[fit_index]).dropna()
    if not base.loc[val_index].notna().all().all():
        raise ValueError("Validation base forecasts contain NaNs")
    grid_rows, solver_rows = [], []
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    for n_rows in cfg.row_grid:
        chosen = _even_rows(errors_fit.index, n_rows)
        samples, intensity, bounds_seconds = bootstrap_precisions(errors_fit.loc[chosen], cfg)
        for alpha in cfg.alpha_grid:
            lower, upper = bounds(samples, alpha)
            P, diagnostic = robust_projection(actual.loc[chosen].to_numpy(),
                                              base.loc[chosen].to_numpy(), S, lower, upper, cfg)
            row = {"calibration_rows": n_rows, "alpha": alpha,
                   "bootstrap": cfg.bootstrap, "fit_shrinkage_intensity": intensity,
                   "bootstrap_seconds": bounds_seconds, **diagnostic}
            if P is None:
                row.update(validation_MAE=np.nan, validation_RMSE=np.nan)
            else:
                candidate = _forecast_from_P(base.loc[val_index], S, P)
                diff = candidate.to_numpy() - actual.loc[val_index].to_numpy()
                row.update(validation_MAE=float(np.abs(diff).mean()),
                           validation_RMSE=float(np.sqrt(np.square(diff).mean())))
            grid_rows.append(row)
            solver_rows.append({"phase": "validation", **row})
            pd.DataFrame(grid_rows).to_csv(cfg.output_dir / "robust_validation_grid.csv", index=False)
            pd.DataFrame(solver_rows).to_csv(cfg.output_dir / "robust_solver_diagnostics.csv", index=False)
            print(f"rows={n_rows} alpha={alpha:.2f} status={row['status']} "
                  f"validation_RMSE={row['validation_RMSE']:.3f} "
                  f"solve={row['solve_seconds']:.1f}s", flush=True)
    grid = pd.DataFrame(grid_rows)
    successful = grid.loc[grid.status.isin([cp.OPTIMAL, cp.OPTIMAL_INACCURATE]) &
                          grid.validation_RMSE.notna()]
    if successful.empty:
        raise RuntimeError("No Robust candidate solved; inspect robust_solver_diagnostics.csv")
    best = successful.sort_values(["validation_RMSE", "calibration_rows", "alpha"]).iloc[0]
    chosen_params = {"calibration_rows": int(best.calibration_rows), "alpha": float(best.alpha),
                     "validation_RMSE": float(best.validation_RMSE),
                     "fit_lags": fit_lags,
                     "fit_residual_rows_available": len(errors_fit)}
    return grid, pd.DataFrame(solver_rows), chosen_params


def _mint_P(S: np.ndarray, W: np.ndarray) -> np.ndarray:
    W_inv = np.linalg.pinv((W + W.T) / 2)
    return np.linalg.pinv(S.T @ W_inv @ S) @ S.T @ W_inv


def _method_forecasts(actual_cal: pd.DataFrame, errors_cal: pd.DataFrame,
                      base_test: pd.DataFrame, S: np.ndarray, n_groups: int,
                      robust_P: np.ndarray) -> dict[str, pd.DataFrame]:
    p = S.shape[0]
    b = S.shape[1]
    P_bu = np.zeros((b, p))
    P_bu[:, p-b:] = np.eye(b)
    bottom_names = actual_cal.columns[p-b:]
    ratio = actual_cal[bottom_names].mean().to_numpy() / actual_cal["Total"].mean()
    P_td = np.zeros((b, p))
    P_td[:, 0] = ratio
    sample = np.cov(errors_cal.to_numpy(), rowvar=False, ddof=1)
    shrunk, _ = covariance_shrinkage(errors_cal)
    W_by_method = {
        "GLS": np.eye(p), "MinT OLS": np.eye(p),
        "MinT WLSv": np.diag(np.diag(sample)),
        "MinT WLSs": np.diag(np.sum(S ** 2, axis=1)),
        "MinT Sample": sample, "MinT Shrinkage": shrunk,
    }
    forecasts = {"Base forecast": base_test,
                 "Bottom-Up": _forecast_from_P(base_test, S, P_bu),
                 "Top-Down": _forecast_from_P(base_test, S, P_td)}
    for method, W in W_by_method.items():
        forecasts[method] = _forecast_from_P(base_test, S, _mint_P(S, W))
    forecasts["Robust"] = _forecast_from_P(base_test, S, robust_P)
    return forecasts


def evaluate(actual_test: pd.DataFrame, forecasts: dict[str, pd.DataFrame],
             groups: list[str], selected: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    level_map = {"Total": "Total", **{g: "Group" for g in groups},
                 **{c: "Client" for c in selected}}
    series_rows, level_rows = [], []
    for method, forecast in forecasts.items():
        residual = forecast.loc[actual_test.index] - actual_test
        if not np.isfinite(residual.to_numpy()).all():
            raise ValueError(f"Nonfinite test forecasts for {method}")
        for series in actual_test.columns:
            x = residual[series].to_numpy()
            series_rows.append({"method": method, "series": series,
                                "level": level_map[series],
                                "MAE": float(np.abs(x).mean()),
                                "RMSE": float(np.sqrt(np.square(x).mean())),
                                "SSE": float(np.square(x).sum())})
        for level, columns in (("All", list(actual_test.columns)), ("Total", ["Total"]),
                               ("Group", groups), ("Client", selected)):
            values = residual[columns].to_numpy()
            level_rows.append({"method": method, "level": level, "n_series": len(columns),
                               "MAE": float(np.abs(values).mean()),
                               "RMSE": float(np.sqrt(np.square(values).mean())),
                               "SSE": float(np.square(values).sum())})
    per_series = pd.DataFrame(series_rows)
    by_level = pd.DataFrame(level_rows)
    series_baseline = per_series[per_series.method.eq("Base forecast")].set_index("series")
    per_series["MAE_vs_Base"] = per_series.MAE / per_series.series.map(series_baseline.MAE)
    per_series["RMSE_vs_Base"] = per_series.RMSE / per_series.series.map(series_baseline.RMSE)
    series_total_sse = per_series.groupby("method").SSE.transform("sum")
    per_series["SSE_share_of_all"] = per_series.SSE / series_total_sse
    baseline = by_level[by_level.method.eq("Base forecast")].set_index("level")
    by_level["MAE_vs_Base"] = by_level.MAE / by_level.level.map(baseline.MAE)
    by_level["RMSE_vs_Base"] = by_level.RMSE / by_level.level.map(baseline.RMSE)
    all_sse = by_level.loc[by_level.level.eq("All")].set_index("method").SSE
    by_level["SSE_share_of_all"] = by_level.SSE / by_level.method.map(all_sse)
    return per_series, by_level


def finalize(data: dict, diagnostics: pd.DataFrame, chosen: dict, cfg: Config) -> dict:
    actual, S = data["actual"], data["S"]
    base, final_lags = seasonal_naive(actual, cfg.val_end)
    cal_index = actual.index[actual.index < cfg.val_end]
    test_index = actual.index[(actual.index >= cfg.val_end) & (actual.index < cfg.test_end)]
    errors_cal = (base.loc[cal_index] - actual.loc[cal_index]).dropna()
    chosen_rows = _even_rows(errors_cal.index, chosen["calibration_rows"])
    bootstrap, intensity, bounds_seconds = bootstrap_precisions(errors_cal.loc[chosen_rows], cfg)
    lower, upper = bounds(bootstrap, chosen["alpha"])
    P, final_diag = robust_projection(actual.loc[chosen_rows].to_numpy(),
                                      base.loc[chosen_rows].to_numpy(), S, lower, upper, cfg)
    final_diag = {"phase": "final_fit", "calibration_rows": len(chosen_rows),
                  "alpha": chosen["alpha"], "bootstrap": cfg.bootstrap,
                  "fit_shrinkage_intensity": intensity,
                  "bootstrap_seconds": bounds_seconds, **final_diag}
    all_diagnostics = pd.concat([diagnostics, pd.DataFrame([final_diag])], ignore_index=True)
    all_diagnostics.to_csv(cfg.output_dir / "robust_solver_diagnostics.csv", index=False)
    if P is None:
        raise RuntimeError(f"Final Robust solve failed: {final_diag['status']} {final_diag['error']}")
    actual_test = actual.loc[test_index]
    base_test = base.loc[test_index]
    if not base_test.notna().all().all():
        raise ValueError("Test base forecasts contain NaNs")
    forecasts = _method_forecasts(actual.loc[errors_cal.index], errors_cal, base_test, S,
                                  cfg.n_groups, P)
    per_series, by_level = evaluate(actual_test, forecasts, data["groups"], data["selected"])
    # Control: all covariance estimators see the same final calibration timestamps as Robust.
    matched_forecasts = _method_forecasts(actual.loc[chosen_rows], errors_cal.loc[chosen_rows],
                                          base_test, S, cfg.n_groups, P)
    _, matched_level = evaluate(actual_test, matched_forecasts, data["groups"], data["selected"])
    summary = per_series.groupby("method", as_index=False).agg(MAE=("MAE", "mean"), RMSE=("RMSE", "mean"))
    summary = summary.sort_values("RMSE").reset_index(drop=True)
    paper = per_series.groupby("method").agg(MAE_mean=("MAE", "mean"),
                                              RMSE_mean=("RMSE", "mean"),
                                              MAE_std=("MAE", "std"),
                                              RMSE_std=("RMSE", "std"))
    best_mae = per_series.loc[per_series.groupby("series").MAE.idxmin(), "method"].value_counts()
    best_rmse = per_series.loc[per_series.groupby("series").RMSE.idxmin(), "method"].value_counts()
    paper["MAE_best_count"] = best_mae
    paper["RMSE_best_count"] = best_rmse
    paper = paper.fillna(0).reset_index()
    total = per_series[per_series.series.eq("Total")][["method", "MAE", "RMSE"]]
    paper = paper.merge(total.rename(columns={"MAE": "MAE_Total", "RMSE": "RMSE_Total"}),
                        on="method").sort_values("RMSE_mean")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    per_series.to_csv(cfg.output_dir / "electricity_evaluation_all_20clients_robust.csv", index=False)
    by_level.to_csv(cfg.output_dir / "electricity_evaluation_by_level_20clients_robust.csv", index=False)
    summary.to_csv(cfg.output_dir / "electricity_summary_20clients_robust.csv", index=False)
    paper.to_csv(cfg.output_dir / "electricity_paper_summary_20clients_robust.csv", index=False)
    matched_level.to_csv(cfg.output_dir / "matched_calibration_by_level.csv", index=False)
    data["group_map"].to_csv(cfg.output_dir / "electricity_group_mapping_20clients.csv", index=False)
    data["selection_audit"].to_csv(cfg.output_dir / "client_selection_fit_only.csv", index=False)
    detail = {
        "data_path": str(cfg.data_path), "split_sizes": data["split_sizes"],
        "selection_and_grouping_period": [cfg.start, cfg.fit_end],
        "validation_period": [cfg.fit_end, cfg.val_end],
        "test_period": [cfg.val_end, cfg.test_end],
        "forecast_protocol": "rolling seasonal-naive: lagged actuals available before each timestamp",
        "n_bottom": cfg.n_clients, "n_groups": cfg.n_groups, "n_all_series": S.shape[0],
        "bootstrap": cfg.bootstrap, "alpha_grid": list(cfg.alpha_grid),
        "row_grid": list(cfg.row_grid), "chosen_alpha": chosen["alpha"],
        "chosen_rows": chosen["calibration_rows"],
        "fit_residual_rows_available": chosen["fit_residual_rows_available"],
        "final_residual_rows_available": len(errors_cal),
        "fit_lags": chosen["fit_lags"], "final_lags": final_lags,
        "solver": cfg.solver, "solver_time_limit_sec": cfg.solver_time_limit_sec,
        "seed": cfg.seed,
    }
    (cfg.output_dir / "experiment_manifest.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
    return {"summary": summary, "by_level": by_level, "matched_by_level": matched_level,
            "per_series": per_series, "solver_diagnostics": all_diagnostics,
            "selection": data["selection_audit"], "manifest": detail}
