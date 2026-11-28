# Novelty matrix (round 1, from abstracts and snippets — see LITERATURE_REVIEW.md for verification levels)

Y = implements, P = partially, N = not found, ? = not determined. Only cells with a claim in the source are filled.

| Capability | Closest existing work | Status | Comment |
|---|---|---|---|
| Adaptive page-versus-region retrieval | RegionRAG, Multi-Granularity Framework, GARRET, ColSNAP, MAGE-RAG | **Y** | not novel |
| Query-conditioned modality weighting | HC-RAG (learned text/table weight), RAG-Anything (lexical), DRAG (page composition), 2008 query-adaptive fusion | **Y** | not novel; at most a replication across 6 modalities |
| Layout-aware evidence graphs | LMEG-Doc, MAGE-RAG, KG4VD, HVM-GraphRAG | **Y** | not novel |
| Cross-page evidence relationships | LMEG-Doc (VLM-verified cross-page edges), KG4VD | **Y** | not novel |
| Semantically controlled visual hard negatives (template-preserving edits of period, value, unit, entity, ID; verified relevance) | Invoice Haystack (natural near-duplicates, IDs and dates removed); single-page hard negative *queries*; RePair (non-document) | **N found** | **most promising gap**; needs a narrower round-2 search |
| Region-level visual citations | ViDoRe V3 (bbox grounding annotations), RegionRAG | P | engineering feature, not a research claim |
| Budget-constrained evidence selection | Hypergraph-Enhanced Evidence Selection, MAGE-RAG, AdaGReS, Marginal Viewpoint Utility, Query-Aware Token Budgeting | **Y** | not novel |
| Joint multimodal evidence optimisation (all of the above together) | MAGE-RAG and the hypergraph paper come close | P | a combination, not a defensible contribution on its own |

## Conclusion
Three of the four proposed modules (AGR, LACEG, MAHR) and the budgeted objective U(E,q) are **already published in 2025–2026**.
Presenting them as novel would be wrong. They stay as engineering modules and reproduced baselines.
The defensible research direction is **controlled counterfactual robustness for enterprise visual document retrieval** (see RESEARCH_GAPS.md).
