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

## Inventory follow-up: publication scope

- `archive/Script_IPSA_corrigido_bobyqa.R`: distinct historical author-supplied variant, retained without analytical changes. The main recovered corrected script uses nloptwrap for global/stratified H2; this archived variant uses bobyqa and does not explicitly cast comments to integers. Both use the earlier clustered H1 specifications. Neither should be represented as the final H1 workflow.
- The additional v3 and manuscript copies were identical to the previously provided files. The full exploratory script, condensed intermediate script, transaction export and older H4 table are retained offline rather than duplicating or conflating exploratory analyses with the paper.
- The supplied H2 stratified figure visually matches the four displayed IRRs and intervals in manuscript Table 4. The historical H1 heatmap matches the earlier clustered-logit table rather than the current manuscript. Neither is published here as a final figure.
- The exploratory chronograms assign one state per chunk in fixed priority order (anger, fear, disgust, joy, neutral), which is different from the multi-label regression data; later positions also have fewer eligible videos. They are not direct evidence of unique far-right anger saturation.
- The recovered video-level CSV is identical to the copy extracted from the earlier archive; it contains 557 distinct video IDs, full transcripts and metadata. The separate emotion-density CSV contains 559 rows representing 557 distinct IDs. The transaction file contains 4,470 distinct numeric video/segment pairs and does not provide a verified crosswalk to the video metadata. Raw datasets are not published here.
- Descriptive checks using the 531 video IDs selected by the v3 lag filter and the original video-level anger-density field: anger density equals 1 for 162/248 Far-Right videos, 31/53 Right videos, 44/100 Left videos and 42/130 Non-partisan videos. Median density is 1 in both Right and Far-Right groups. This describes stored annotations, not independently observed audience emotions or a demonstrated saturation mechanism.
- The same 531 video records have mean transcript length 28,660 characters, mean duration 2,055 seconds (median 981) and mean comment count 318 (median 90; sample SD 622). These differ from manuscript descriptives, which require sample and unit reconciliation. No manuscript edits, R model refits, or validation claims were made in this follow-up.

Recommended eventual release: collection and annotation scripts, documented original statistical scripts with version labels, verified output tables and a codebook/input manifest; a reduced analytic dataset only after a separate rights and disclosure review. The human-validation workflow remains unlocated. The default branch remains unchanged.

## Retrospective consolidated reproduction candidate (2026-11-30)

[reproduce_ipsa2026.R](reproduce_ipsa2026.R) is an AI-assisted organizational assembly of recovered author-written analytical commands. It is dated November 2026 and is not represented as the original July 2026 script. Historical scripts remain unchanged. The consolidation supplies explicit dependencies, configurable input/output locations, missing workspace-object construction, fit diagnostics and independent comparison with manuscript values.

### Run locally

Install the required R packages if absent:

```r
install.packages(c("readr", "dplyr", "lme4", "broom.mixed", "EValue"))
```

Download the consolidated R script. In RStudio, point to the directory containing all three original CSV files and source the downloaded script:

```r
Sys.setenv(IPSA_DATA_DIR = "D:/DISSERTAÇÃO/IPSA")
source(file.choose(), encoding = "UTF-8")
```

Alternatively, use `Rscript reproduce_ipsa2026.R INPUT_DIRECTORY OUTPUT_DIRECTORY`. The default output directory is IPSA_replication_output inside the input directory. Repeated runs into the same output directory may overwrite reports; use a new directory for each run. No data are uploaded by the script.

### Outputs and validation status

- input_manifest.csv: input checksums (MD5 for identity checking, not security)
- sample_diagnostics.csv and descriptives.csv: sample and preprocessing checks
- model_estimates.csv: estimated coefficients, uncertainty and p-values
- model_diagnostics.csv: model sample counts, optimizer status, singularity, warnings and errors
- comparison_to_paper.csv: independent comparison of estimates, reported SEs or CIs, and p-values/significance levels against manuscript Tables 1–5, A1 and section 4.2 at displayed precision
- E_value.txt (or E_value_error.txt): E-value computed from the fitted global model
- session_info.txt: actual R/package versions

The reference numbers are never used in estimation. Both recovered Table 5 optimizer variants are retained and compared separately; there is no automatic selection based on closeness to the published values. The historical nloptwrap control settings, including calc.derivs=FALSE and maxfun, are preserved; maxfun may not be the operative limit for nloptwrap. Inspect convergence independently. The original row order matters for first-record deduplication. The original video-level anger-density field is retained for H2b/A1. H1's final candidate uses random channel intercepts and no lagged-emotion covariates in the frame-lag specification. Missing emotion values are retained after the left join and handled by model omission and the historical na.rm aggregation. The original lag routine does not explicitly enforce consecutive chunk numbers; nonadjacent lags are counted.

This candidate has been reviewed against the source commands but has not yet been run in R in the audit environment (R unavailable). Do not describe it as a validated or complete reproduction until the author runs it, examines fit diagnostics and reconciles any discrepancies. Annotation validation scripts and the complete public input data are still unavailable. The audit is not a replacement for the author's own methodological account.

## Author-run R verification (2026-11-30)

The author ran the consolidated candidate locally and supplied the six aggregate output reports. All 21 fits (including both historical Table 5 optimizer variants) returned optimizer code 0, with no recorded errors, warnings, convergence messages or singular fits. Derivative-based convergence checks remain limited in fits using the historical calc.derivs=FALSE setting. Input checksums and session-info files were not supplied in this follow-up.

- The v3 left join contains 4,588 rows; the lag-filtered data contain 4,023 rows, including 118 unmatched emotion annotations. All H1 and battery fits use 3,905 observations, 531 videos and 183 channels. No nonconsecutive segment lags were detected. There are 29 excess rows per raw annotation input before first-record deduplication.
- H2 uses 531 videos and 183 channels. The Right, Left, Far-Right and Non-partisan samples contain respectively 53/25, 100/36, 248/85 and 130/37 videos/channels.
- Using the documented v3 nloptwrap Table 5 candidate (and excluding the separately reported bobyqa alternative), 50 of 56 manuscript point estimates match at the displayed three-decimal precision; 36 of 56 comparison rows match all checked fields. All 56 agree on significance at the 5% threshold. All four battery coefficients, SEs and reported significance match. The global H2 IRR is 1.056475 (95% CI 1.010534–1.104503; p=0.015437). E-values are 1.300737 (point) and 1.113706 (lower limit).
- The non-partisan Table 4 estimate differs materially in magnitude (reported 1.035 [0.924, 1.159], p=.557; rerun 1.010557 [0.923212, 1.106165], p=.819892). Both are nonsignificant. Its historical numerical provenance remains unresolved; the rerun is not tuned to recover the published number.
- All other point-estimate differences are at most 0.001362 on their reported scales. Several H1 SEs and H2/A1 confidence limits or p-values differ slightly at displayed precision; Table 5 via_nojo lower limit is 0.855987 rather than 0.865. The nloptwrap Table 5 candidate agrees on all five point estimates and p-values at displayed precision, and four of five full comparison rows. The bobyqa alternative is retained but differs in uncertainty estimates. The manuscript needs reconciliation with the actual output.
- The author-run descriptive output confirms mean/median duration 2055.44/981 seconds, mean/median comments 318.11/90, sample SD 621.86, range 10–4539, and mean transcript length 28660.13 characters for the 531 selected videos.

This is evidence of substantial numerical reproduction, not exact replication of all manuscript cells or validation of the annotation process. The original CSVs, aggregate output files and private history were not added to the repository in this update. No model or input data was changed to achieve agreement. Human-validation provenance, package versions/input fingerprints, and the non-partisan discrepancy remain open.
