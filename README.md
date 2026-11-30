# Epistemic-Affective Engineering — computational research code

Research on political discourse, frames, emotional expression and comment engagement on YouTube, developed during the author's master's research at IESP-UERJ and subsequent IPSA 2026 working-paper analysis.

## Code and documentation

The Python scripts at the repository root cover data collection, audio download, transcription, fine-tuning and LLM-based annotation. The political orientation codebook is also at the root.

For the July 2026 IPSA working paper, see [the R analysis directory](analysis/ipsa2026/README.md), including:

- Original recovered R scripts and historical variants, retained for provenance.
- [Consolidated reproduction candidate](analysis/ipsa2026/reproduce_ipsa2026.R), assembled with AI assistance in November 2026 from recovered historical commands, with diagnostics and independent comparisons to manuscript results.

The author ran the consolidated candidate locally in R on November 30, 2026. All 21 fits completed; the results substantially reproduce the manuscript, with numerical discrepancies (especially the non-partisan subgroup) documented in the analysis README. Original input CSVs and the full human-validation workflow are not included. Consult the analysis README for dependencies, instructions, verification results and limitations. This is not yet a validated end-to-end replication package.

## Contexto acadêmico

Pesquisa de mestrado em Sociologia (IESP-UERJ), com resultados preliminares apresentados na WAPOR Latam e desenvolvimento posterior no IPSA Work-in-Progress, julho de 2026. Os códigos Python cobrem coleta, transcrição e classificação; a pasta de análise contém os materiais estatísticos em R recuperados. Os dados brutos não são disponibilizados neste repositório.
