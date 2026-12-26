# Hierarchical time series forecasting with MinT

**Xiqun Li · Bachelor’s thesis · LMU Munich**  
[Interactive project website](https://xiqun42.github.io/thesis-reconciliation/) · [Notebooks](notebooks/) · [Recorded results](results/) · [Verification](docs/VALIDATION.md)

If each taxi zone has its own demand forecast, how can we make those forecasts add up to the city total while keeping errors low? I compared reconciliation methods on two real datasets and a simulation.

## Findings

| Experiment | Lowest mean error | Comparison with base forecasts |
|---|---|---|
| [NYC taxi demand](results/ny_taxi/paper_style_summary.csv) | Robust | MAE fell from 44.64 to **40.63** (9.0%). RMSE fell from 58.46 to **52.78** (9.7%). |
| [Electricity demand](results/electricity20/electricity_paper_summary_20clients_robust.csv) | MinT WLSs | MAE fell from 327.28 to **326.02**. Robust reconciliation increased error. |
| [Simulation](results/simulation/summary.csv) | MinT Shrinkage among non-oracle methods | RMSE fell from 1.780 to **1.246**. Oracle MinT uses the true covariance. |

The choice of method mattered. Robust reconciliation performed best for taxi demand, while structural scaling worked better for electricity. Compare errors within each dataset because their units differ.

## Research contribution

I derived a closed-form least-squares solution for unconstrained empirical robust reconciliation. In four recorded comparisons against the original semidefinite program, relative gaps in worst-case loss were below 10⁻⁹. Similar calibration losses do not guarantee identical coefficients or test predictions.

[Inspect the taxi comparison](results/ny_taxi/ls_sdp_comparison/final_fit/comparison.csv) · [Check the four fits](scripts/verify_submission.py)

## Start here

Use Python 3.12 (the recorded computation environment), then:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_submission.py
jupyter lab
```

The verification script recomputes the four comparisons from stored inputs;
it needs NumPy and pandas and does not require a MOSEK license. The notebooks
default to saved-result review. Full SDP runs require CVXPY, MOSEK and a valid
MOSEK license; there is no silent solver fallback or MinT substitution.

## Data sources

The Taxi experiment uses an hourly, 20-zone subset of the January 2025 TLC
Yellow Taxi records. The electricity experiment uses a January 2013 window
from UCI ElectricityLoadDiagrams20112014 and selects 20 clients within the
experiment. Original download links, extraction periods, hierarchy construction
and the supplied processed files are documented in
[Data sources and preprocessing](data/README.md).

## Thesis-to-code map

| Notebook | Thesis results | Frozen files |
|---|---|---|
| `01_simulation.ipynb` | §5.1; Tables 1–5; Figures 4–6; Appendix Tables 12–13 and 16–21 | `results/simulation/` |
| `02_ny_taxi.ipynb` | §5.2; Tables 6–8; Figure 7; Appendix Table 14 | `results/ny_taxi/` |
| `03_electricity20.ipynb` | §5.3; Tables 9–11; Figure 8; Appendix Tables 15 and 22–24 | `results/electricity20/` |

Each notebook follows its thesis section: data and forecasting, reconciliation
performance, then the LS–SDP matrix comparison. Shared comparison functions
implement the closed-form method of §4.6. Comparison files are kept in
`results/<theme>/ls_sdp_comparison/` beside the corresponding main results.

The original simulation uses 20 seeds (2026–2045) for every calibration sample
size T in [16, 24, 36, 60, 120]. The new simulation matrix comparisons use
seed 2026 only; their numbers are not averages over 20 replications.

## Reading and rerunning

- Run each notebook from its first cell. They do not depend on another
  notebook's in-memory variables.
- In notebooks 01–03, set `RUN_FULL_EXPERIMENT=True` to recompute the full study.
- The final section of each notebook recomputes
  `P_ls = B @ np.linalg.pinv(F, rcond=1e-12)` and compares it with the recorded
  actual SDP variable. Set `RERUN_SDP=True` in that section for a fresh final-fit
  solve with the saved calibration inputs and uncertainty bounds.
  The bootstrap/selection pipeline is in the preceding main-experiment sections.
- New files go to `runs/`. `results/` preserves the reported runs.
- MAE is averaged across series. RMSE is calculated per series before averaging.

## Structure

`notebooks/` holds the three thematic reading/running entry points; `src/` holds shared
methods; `data/` holds input information and prepared data; `results/` holds
the frozen numerical results. See `data/README.md` for input provenance and
`docs/PROVENANCE.md` for upstream code and the legacy SDP constraints.

The 80-client exploratory/Stable experiments and obsolete manuscript packages
are outside the scope of this final-thesis submission.
