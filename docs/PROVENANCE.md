# Source provenance and thesis modifications

The reference implementation is from
https://github.com/isct-nakatalab/hierarchical-tsf-robust-reconciliation .
`src/hierarchical_forecast/proposal.py`, `previous.py` and `evaluation.py`
are preserved copies. `src/forecasting.py` contains the original `base_prophet`
function extracted without numerical changes. No new licensing claim is made
for upstream material.

The thesis work includes the B3 simulation design, sample-size sensitivity study,
balanced Taxi application, fit-only Electricity20 selection/grouping and revised
evaluation protocol, and closed-form LS–SDP comparisons. The original research
notebooks remain outside this independent submission directory.

The legacy SDP uses `PSD=True` for Xu and Xl as well as entrywise nonnegativity.
The thesis comparisons reproduce that implementation. These extra attributes
are retained explicitly; a corrected alternative or the 80-client Stable
experiment is not substituted into the reported results.

Solver runs can differ numerically, particularly for rank-deficient or ill-conditioned
inputs. Frozen results record the thesis run; new runs are written elsewhere.
An optional fixed-bound replay in each notebook's final section re-solves the same legacy SDP
formulation and does not reselect hyperparameters or regenerate bootstrap bounds.
