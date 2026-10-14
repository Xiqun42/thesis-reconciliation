# Frozen thesis results

These files were copied from the research runs that generated the thesis tables.
No model was refitted to generate this submission. Each theme contains its own
`ls_sdp_comparison` directory: two cases for simulation and one each for Taxi
and Electricity20. The original per-case JSON includes additional diagnostics
that are not all printed in the manuscript. The final section of each thematic
notebook regenerates its comparison tables from the stored matrices and inputs.

`P_ls_aligned` is an auxiliary nullspace diagnostic, not the primary LS method.
The primary comparison uses the pure Moore–Penrose solution and actual saved
`P_robust`. Small copied logs and historical metadata may use the original
research folder names; they are not runtime dependencies.
