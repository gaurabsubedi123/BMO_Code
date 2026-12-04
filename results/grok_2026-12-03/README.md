# Grok models and the 50-system comparison (3 December 2026)

Summary metrics only. No outcome text, labels or trial identifiers are included.

| File | Produced by | What it is |
|---|---|---|
| `grok_summary.csv` | `analysis/grok_runs.py score` | Grok 4.20 (`grok-4.20-0309-non-reasoning`, one step, max 50 tokens) and Grok 4.7 (`grok-4.7`, always reasons, max 16,000 tokens). Misses, false positives and flagged on the 341 held-out records; misses and false positives on all 1,900 annotated outcomes; unreadable replies (none); agreement between two passes over the held-out records. |
| `all_50_systems_test.csv` | `analysis/supplement_50.py` | All 50 systems on the 341 held-out records: misses, false positives, flagged, weighted F1, and exact McNemar tests against BiomedBERT-large (all errors and misses only), Holm-corrected over 49 comparisons (Supplementary Table S3). |
| `newer_trials_outcomes_comparison_50.csv` | `scripts/new_trials_2026_11_14/compare_2025_definition_50.py` | Every model on the 2,361 newer-trial outcome lines (drug-level lines set aside), with exact 95% intervals and McNemar tests of misses against BiomedBERT-large, Holm-corrected over 18 comparisons (Table 3, Supplementary Table S7). |

The Grok models received the same "direct" prompt as the other prompted models, read from notebook 06, and replies
were scored by their first word; a reply not beginning with yes or no counts as wrong. All 9,990 requests were answered
with a readable yes or no, at a total cost of US$18.80. The raw replies quote trial text and are not included.

Figures: `analysis/confusion_matrices.py` (Figure 3, BiomedBERT-large in the four experiments) and
`analysis/scatter_50_systems.py` (Supplementary Figure S2).
