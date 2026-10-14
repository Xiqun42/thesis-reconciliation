# Submission checks (2026-10-14)

- All three thematic notebooks passed a fresh-kernel Run All in their default
  review mode, including their appended matrix-comparison sections.
- The independent verification script recomputed the LS matrices, coefficient
  comparisons and test RMSEs for all four cases and matched the recorded values.
- The electricity period extraction contains 2,688 observations and all 370
  original client columns. Reprocessing it reproduced the original selected
  clients, group assignments, split sizes, final seasonal-naive lags and the
  exact calibration observations/base forecasts saved for the comparison.
- Original research notebooks and numerical source files were not modified;
  their SHA-256 hashes are recorded in `submission_manifest.json`.

The full 20-seed sensitivity study, Prophet fits, bootstrap grids and fresh
SDP solves were not rerun during packaging. Their recorded results are bundled.
The full rerun entry points retain the original numerical routines, with
portable input/output paths and explicit switches added for the submission.
