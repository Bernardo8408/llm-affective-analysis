# IPSA 2026 — recovered analysis code (review snapshot)

This directory archives the recovered R script associated with the July 2026 IPSA Work-in-Progress paper, *Epistemic-Affective Engineering: How Narrative Structure Predicts Engagement in Political Videos*.

## Status and provenance

- `Script_IPSA_corrigido.R`: author-supplied historical script, preserved without analytical changes (line endings normalized). The header's date is retained as originally written.
- This is a review snapshot, not a certified reproduction package. The script has not been rerun in R in this review.
- The source data, raw transcripts, and saved R workspace are not included in this public snapshot.
- The current script uses a machine-specific working directory; set the working directory to the location of the original input files before running it.

## Inputs expected by the historical script

- `analise_emocoes_chunks_raw.csv` (semicolon-separated)
- `analise_frames_chunks_raw.csv` (semicolon-separated)
- `base_dissertacao_completa_2026.csv` (comma-separated)

## R dependencies

The script loads readr, dplyr, tidyr, lme4, sandwich, lmtest, EValue, purrr, broom.mixed, modelsummary, ggplot2, pandoc and TraMineR. The original package versions and session information have not yet been verified. Word table exports may require additional dependencies. No execution or installation guarantee is made.

## Scope

The archived script contains the frame/emotion joins, lagged variables, synchronous and sequential logistic models with channel-clustered standard errors, four pathway indicators, global and stratified negative-binomial mixed models, far-right anger-density models, E-value calculation, and figure/table exports.

## Verification pending

A separate read-only inspection of the recovered CSVs reproduced 531 videos and 3,992 rows after the historical lag filter. These counts do not constitute numerical replication of the models. Duplicate segment keys in both annotation files require provenance review before rerunning or interpreting the sequential analysis. The channel count after the filter also needs reconciliation. The human-validation workflow and the complete Appendix A1 model code have not yet been recovered and verified.

The original script is retained as evidence of the historical workflow; any subsequent correction should be committed separately and described explicitly.

## Additional recovered script: IPSA_v3.R

`IPSA_v3.R` is an author-supplied historical audit script, archived without analytical changes (line endings normalized). It includes deduplication, global and subgroup pathway models, table-audit routines, bidirectional emotion models, and the Right/Left models corresponding in structure to Appendix A1. It should not be treated as a standalone, validated reproduction script.

A read-only comparison of the recovered CSVs, using the original inner join versus the v3 first-record deduplication and left join, found:

| Diagnostic | Earlier script | v3 |
| --- | ---: | ---: |
| Rows after frame/emotion join | 4557 | 4588 |
| Rows after metadata and lag filters | 3992 | 4023 |
| Distinct videos after filtering | 531 | 531 |
| Distinct channels after filtering | 183 | 183 |
| Same-segment transitions after filtering | 87 | 0 |
| Rows after filtering without matching emotion annotations | 0 | 118 |

The 531 video IDs and all four binary pathway indicators per video were unchanged in this comparison. This is a data-preparation check, not a rerun of the fitted R models. The first-record rule still needs a provenance check for conflicting duplicate annotations; the left join and missing emotion values also need to be documented.

The v3 H1 audit uses logistic mixed models with channel random intercepts, rather than the paper's reported channel-clustered logistic regressions. Its lagged H1 formulas also omit the lagged emotion controls reported in the paper. The script references objects (`mod_h2_global`, `df_ed_completo`) not created within v3 and calls `tidy` and `map_dfr` without explicitly loading their packages. The recovered files therefore provide useful historical evidence but do not yet establish which exact model specification generated each published coefficient. No model coefficients have been independently reproduced. The earlier script and its documentation are retained for provenance.

## Recovered historical tables and command history: follow-up audit (2026-11-30)

The author provided an additional manuscript copy, historical exported Word tables, an R command history, and a second variant of the corrected script. The two supplied manuscript DOCX files were byte-identical. The second script variant uses bobyqa for global/stratified H2 rather than nloptwrap; the H1 formulas and join logic are unchanged. The command history records both the initial clustered GLMs and the later deduplicated mixed-logit audit, and includes Appendix A1 confidence-interval extraction. The history and Word files are not published here.

Independent numerical checks on the recovered CSV files:
- All 32 displayed frame coefficients in the historical exported H1 tables were recovered to three decimals by Python GLMs using the earlier inner join and 3,992-row sample. Cluster-robust standard errors were also close (small implementation differences in finite-sample correction).
- The v3 deduplicated preparation has 4,023 rows after filtering, of which 118 lack emotion annotations. The eight v3 mixed-logit models use 3,905 complete observations and 183 channels in this check.
- An independently implemented Python Laplace approximation for the v3 random-intercept logistic models matched 30 of the manuscript's 32 displayed H1 frame coefficients to three decimals; the remaining two differed by 0.001. All four bidirectional emotion coefficients matched to three decimals.
- The historical exported H2 global and far-right anger-density tables match all ten corresponding displayed manuscript IRRs to three decimals. This is documentary corroboration, not a fresh numerical fit of the negative-binomial models.

These checks strongly suggest the manuscript H1 point estimates come from v3, not the earlier clustered GLMs. The manuscript's reported H1 standard-error procedure, lagged emotion controls, and observation/channel counts need reconciliation with the actual v3 specification. Verification of standard errors, p-values, and negative-binomial fits in R remains pending. No changes were made to historical code or input data to achieve these results; no manuscript changes were made. This note is an audit record, not a certified replication claim.
