# Hypotheses — DRAFT (pre-literature-review)

These are working hypotheses for planning experiments. They become final only after
`RESEARCH_VERIFICATION_PLAN.md` is complete. Each is falsifiable and has a planned test.

**H1 (budgeted adaptive evidence selection).** At a fixed visual-token budget B, selecting a mixed set of pages and
regions by maximising U(E,q) = Rel + Cov + Conn − Red − Cost yields higher evidence recall and answer accuracy than
fixed top-k page retrieval using the same retriever.
*Test:* evidence recall@B and answer accuracy for B ∈ {512, 1024, 2048, 4096} visual tokens; paired document-group bootstrap.

**H2 (layout-aware graph expansion).** For questions whose evidence spans more than one element (chart + commentary,
table + footnote), query-conditioned expansion over spatial + semantic edges increases evidence completeness over
no expansion, without lowering precision by more than a pre-registered tolerance (δ = 2 points).
*Test:* subset of multi-evidence questions; ablation spatial-only / semantic-only / combined.

**H3 (query-conditioned modality weighting).** A learned controller trained on measured per-modality retrieval
outcomes beats RRF and the best fixed-weight fusion on unseen document families.
*Null result is acceptable and will be reported.*

**H4 (controlled visual hard negatives).** Fine-tuning ColQwen2 with verified, template-preserving semantic
negatives (period, entity, value and unit swaps) improves hard-negative discrimination accuracy over random
negatives and naturally mined negatives, without degrading in-domain nDCG@5 by more than 1 point.

Primary hypothesis candidate: **H1**, with H2–H4 as supporting components.
