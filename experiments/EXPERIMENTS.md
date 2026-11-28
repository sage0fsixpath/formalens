# Experiment registry

Every number here is read from the artifact files in `experiments/<id>/`. Synthetic results do not show real-world generalisation.

## EXP-0001 — pretrained ColQwen2 counterfactual sensitivity (pilot)

| Field | Value |
|---|---|
| Date | 2026-11-28 |
| Code | started from commit `35d7242` **with uncommitted generator/eval code**, which was committed unchanged in `3c45e30` |
| Dataset | FormaLens-HardNegatives 0.1.0-pilot, seed 1234, 40 source invoices (20 per template), 280 pages, 240 queries, all splits; manifest SHA-256 in `config.json` |
| Model | `vidore/colqwen2-v1.0`, bf16, no fine-tuning |
| Hardware | RTX 3050 6 GB, Windows 11, torch 2.11.0+cu128 |
| Metric | pairwise accuracy 1[S(q,p⁺) > S(q,p⁻)] over verified negatives; 95% document-group bootstrap CI (2,000 resamples) |
| Status | completed |

| Negative type (decisive change) | pairs | acc. (default tokens) | 95% CI | mean margin | acc. (256 tokens) | 95% CI | mean margin |
|---|---|---|---|---|---|---|---|
| all | 360 | **0.989** | 0.978–0.997 | — | **0.961** | 0.942–0.978 | — |
| entity (vendor name) | 120 | 1.000 | 1.000–1.000 | 4.37 | 1.000 | 1.000–1.000 | 4.73 |
| invoice ID | 40 | 1.000 | 1.000–1.000 | 1.56 | 0.975 | 0.925–1.000 | 1.38 |
| form value (payment terms) | 40 | 1.000 | 1.000–1.000 | 1.18 | 0.925 | 0.825–1.000 | 0.91 |
| numeric value (total) | 40 | 0.950 | 0.875–1.000 | 0.95 | 0.950 | 0.875–1.000 | 1.17 |
| unit (currency) | 80 | 0.988 | 0.963–1.000 | 0.84 | 0.975 | 0.938–1.000 | 0.69 |
| reporting period (issue year) | 40 | 0.975 | 0.925–1.000 | 0.75 | **0.850** | 0.725–0.950 | 0.40 |

Runtime: 396 s (default) and 179 s (256 tokens) for 280 pages + 240 queries; peak VRAM 4.60 and 4.32 GB.

**Observations (descriptive only).**
1. Accuracy is near ceiling at the default resolution, so this pilot has little power to separate attribute types.
2. Margins are largest for the entity (large-font company name) and smallest for small-text fields (date, currency), which fits H1.
3. Cutting the budget to 256 visual tokens lowers overall accuracy, and the CIs do not overlap. The reporting-period drop is largest.
   The CIs are unpaired, so the paired test is still to do (per-pair scores are now saved; see EXP-0002).

**Limitations.** n = 40 pairs per type for most types; one document type; synthetic pages from 2 templates; test and train
splits pooled (no training was involved); the default visual-token count was not recorded.

## EXP-0002 — pretrained ColQwen2 on the held-out template family (H2 baseline)

| Field | Value |
|---|---|
| Date | 2026-11-28 |
| Code | commit `6f07451` (recorded in `config.json`) |
| Dataset | FormaLens-HardNegatives 0.1.0-pilot, seed 2026, 400 source invoices; **test split only** = template family `invoice_b`, never used in training: 200 invoices, 1,400 pages, 1,200 queries |
| Model | `vidore/colqwen2-v1.0`, bf16, no fine-tuning, `max_num_visual_tokens=512` (mean 505 tokens per page) |
| Status | completed; 1,109 s, peak VRAM 4.46 GB |

| Negative type | pairs | pairwise accuracy | 95% CI | mean margin |
|---|---|---|---|---|
| all | 1,800 | **0.982** | 0.976–0.988 | — |
| entity (vendor name) | 600 | 1.000 | 1.000–1.000 | 4.39 |
| form value (payment terms) | 200 | 1.000 | 1.000–1.000 | 1.25 |
| unit (currency) | 400 | 0.998 | 0.993–1.000 | 0.83 |
| numeric value (total) | 200 | 0.990 | 0.975–1.000 | 1.09 |
| invoice ID | 200 | 0.970 | 0.940–0.990 | 1.32 |
| reporting period (issue year ±1) | 200 | **0.885** | 0.840–0.925 | 0.72 |

**Observation.** With 200 independent invoices, the reporting-period failure seen in the pilot holds up: about 1 in 9
period-shifted pages outranks the correct page. Every other attribute is ≥ 0.97. The date is drawn in
the same font, size and colour as the invoice ID (0.97) and is close in size to the total (0.99), so text size alone does
not explain it. One untested explanation: a ±1-year change alters a single digit inside a date string. Diagnosing this
needs a controlled follow-up (for example, changing the day vs. the year, and the digit position).
