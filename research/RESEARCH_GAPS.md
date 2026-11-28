# Research gaps (round 1)

## Gap 1 (primary): sensitivity of visual retrievers to small, semantically decisive edits
Enterprise documents often share a template and differ only in a reporting period, a value, a unit, an entity or an
identifier. Existing evidence:
- Invoice Haystack shows retrievers collapse on visually homogeneous invoices, but its anonymisation **removes** invoice
  numbers and dates, so it does not measure sensitivity to them.
- False negatives for generic queries ("What is the date?") are known to corrupt hard-negative mining.
- No benchmark found (round 1) applies **template-preserving, verified content edits** to document images and measures per-attribute
  retrieval sensitivity (period, value, unit, entity, ID, legend, component label).

**Proposed contribution.** FormaLens-HardNegatives: generated from structured source data, with known answers, known
evidence boxes, and an explicit relevance label per variant (irrelevant vs. still relevant), plus
1. a per-attribute **sensitivity benchmark** (pairwise discrimination accuracy: S(q, p⁺) > S(q, p⁻) on matched pairs);
2. **controlled hard-negative fine-tuning** of ColQwen2 (QLoRA, local GPU), compared with random and naturally mined negatives;
3. analysis of **which attributes late-interaction retrieval can and cannot separate** at a given image token budget
   (hypothesis: small numerals and units are lost first at low resolution).

## Gap 2 (secondary, engineering + replication)
Region retrieval, graph expansion, modality routing and budgeted selection exist in separate papers. FormaLens implements
simple versions as baselines inside one open system and reports whether they help **on the counterfactual benchmark**.
Claims are limited to measured effects under these conditions.

## Round 2 checks before finalising Gap 1
- Narrow searches: "counterfactual document VQA", "minimal pair" document retrieval, "number sensitivity" ColPali,
  "temporal sensitivity" document retrieval, chart value perturbation retrieval.
- Read in full: Invoice Haystack, the EMNLP 2025 hard-negative paper, the VLM-teacher paper, ViDoRe V3.
