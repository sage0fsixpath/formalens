# Literature review (round 1, 2026-11-28)

**Verification level.** Every entry below was found by web search on 2026-11-28. **S** = checked against the arXiv
abstract or venue page (title, authors or ID, venue). **s** = seen only in search-result snippets; the claims are as
summarised there and need a full-text read before they are cited in the paper. No numbers from these papers are reused in
FormaLens results. Round 2 (full-text reads, licenses, repositories) is pending.

## A. Page-level visual document retrieval and multimodal RAG
| Work | ID / venue | Level | Contribution | Relation to FormaLens |
|---|---|---|---|---|
| ColPali — Faysse, Sibille, Wu, Omrani, Viaud, Hudelot, Colombo | arXiv 2407.01449, ICLR 2025 | S | VLM page embeddings + late interaction (MaxSim); introduces ViDoRe | base method; ColQwen2 follows it |
| VisRAG — Yu, Tang, et al. (Tsinghua, ModelBest, …) | arXiv 2410.10594, ICLR 2025 | S | pure-vision RAG pipeline (VLM retriever + VLM generator); reports 20–40% end-to-end gain over text RAG on their setup | baseline pipeline (visual page RAG) |
| M3DocRAG — Cho, Mahata, Irsoy, He, Bansal | arXiv 2411.04952; M3DocVQA at ICCV 2025 Workshops | S | ColPali retrieval + Qwen2-VL answering over multi-page, multi-document corpora | baseline for multi-document setting |
| ViDoRe V2 | arXiv 2505.17166 | S | harder, cross-document, blind contextual queries; V1 saturated (> 90 nDCG@5) | external benchmark |
| ViDoRe V3 | arXiv 2601.08620; ACL 2026 (2026.acl-long.755) | S | enterprise RAG benchmark: 10 datasets, ~26k pages, 3,099 human-verified queries, 6 languages, retrieval + generation + bounding-box grounding; 2 private sets | **primary external benchmark** (enterprise domain, has grounding) |
| Nemotron ColEmbed V2 | arXiv 2602.03992 | s | late-interaction retrievers; reported #1 on ViDoRe V3 in Feb 2026 (8B) | stronger but too large for 6 GB; reference point only |
| Qwen3-VL-Embedding / Reranker | arXiv 2601.04720 | s | unified multimodal retrieval + reranking | candidate reranker; license and size to check |
| RAG-Anything | arXiv 2510.12323 | s | all-in-one multimodal RAG; modality preference inferred from lexical cues | closest system-level competitor |

## B. Region-level and multi-granularity retrieval (overlaps proposed AGR)
| Work | ID | Level | Contribution |
|---|---|---|---|
| RegionRAG | arXiv 2510.27261 | s | region-level retrieval units, hybrid supervision, dynamic patch grouping to cut redundant visual context |
| Multi-Granularity Retrieval Framework for VRDs | arXiv 2505.01457 | s | page + region + OCR-text indexes, RRF, VLM verification of top candidates (MMDocIR, M2KR) |
| GARRET | arXiv 2610.27829 | s | weakly supervised region retrieval from (page, question, answer) triplets; one index for region and page |
| Spatially-grounded retrieval via patch-to-region relevance propagation | arXiv 2512.02660 | s | training-free region localisation from ColPali patch similarities + OCR regions |
| ColSNAP — Spatial Matryoshka training | arXiv 2608.29951 | s | multi-granularity visual retrieval; mined hard negatives help compressed tiers |
| Argus-Retriever | arXiv 2606.04300 | s | region-aware, query-conditioned MoE late interaction |
| Survey: multimodal RAG for document understanding | arXiv 2510.15253 | s | taxonomy incl. VRAG-RL, MG-RAG, MARA |

## C. Budgeted evidence selection (overlaps the proposed U(E,q) objective)
| Work | ID | Level | Contribution |
|---|---|---|---|
| Hypergraph-Enhanced Evidence Selection for long-context multimodal doc QA | arXiv 2610.35542 | s | hypergraph over pages and regions, cost-aware greedy selection under an input budget |
| Learning Marginal Viewpoint Utility for budgeted evidence selection | arXiv 2610.29234 | s | monotone submodular coverage under a token budget (text RAG) |
| AdaGReS | arXiv 2512.25052 | s | redundancy-aware greedy context selection under a token budget; notes knapsack ≠ cardinality guarantees |
| Optimal document selection via combinatorial optimisation | OpenReview gtcOku1v2s | s | submodular + knapsack framing with a (1−1/e) bound on a surrogate |
| Query-Aware Token Budgeting for late-interaction VDR | arXiv 2609.07262 | s | visual-token selection per page as coverage under a cardinality budget |
| Loud and Clear: making visual evidence count | arXiv 2610.21318 | s | generator visual-token budget matters (1K → 32K tokens: 65.7 → 81.0 accuracy, page-only inputs) |

## D. Layout and evidence graphs (overlaps proposed LACEG)
| Work | ID | Level | Contribution |
|---|---|---|---|
| LMEG-Doc | arXiv 2611.18901 | s | layout-grounded multi-view evidence graph, VLM-verified cross-page edges, layout + page retrieval |
| MAGE-RAG | arXiv 2606.15906 | s | page retrieval as entry point, expansion over page/element graph (containment, reading order, adjacency), budgeted selection |
| KG4VD / Multimodal Graph RAG for long-range VRDs | arXiv 2606.28780 | s | cross-page entity knowledge graph |
| HVM-GraphRAG | arXiv 2607.24861 | s | holistic-view multimodal graph over a concept-level index |
| Hypergraph-based multimodal RAG with incremental refinement | arXiv 2608.16628 | s | hypergraph for group-wise dependencies |
| TopoGraphRAG-Bench | arXiv 2610.09360 | s | 2,024 questions over 201 documents testing recovery of evidence topology |
| Entity-aligned cross-modal KGs for evidence completion | Springer LNCS chapter | s | entity alignment across text, figures, captions |

## E. Modality routing and fusion (overlaps proposed MAHR)
| Work | ID | Level | Contribution |
|---|---|---|---|
| HC-RAG (financial filings) | arXiv 2608.12335 | s | learned, intent-dependent text/table routing weight; small reported ablation effect (F1 56.5 → 56.0 without it) |
| DRAG dual-channel RAG | Electronics 15(4):843, doi 10.3390/electronics15040843 | s | parallel text + visual channels weighted by page composition |
| VLD-RAG | arXiv 2607.24748 | s | hybrid visual-text retrieval with a cross-modal consistency penalty; lists query-adaptive fusion as future work |
| Query-adaptive fusion for multimodal search (Columbia, Proc. IEEE 2008) | — | s | classic per-query fusion weights from query classes |

## F. Hard negatives and visually similar distractors (overlaps proposed VHNL)
| Work | ID | Level | Contribution |
|---|---|---|---|
| Single-page hard negative query generation | EMNLP 2025 (2025.emnlp-main.436) | s | synthetic hard negative *queries* per page; mined negatives can be false negatives |
| What transfers from a VLM teacher? | arXiv 2610.09177 | s | false negatives for generic queries ("What is the date?"); hard negatives + score distillation gains on ViDoRe V2 |
| Invoice Haystack | arXiv 2606.25343 | s | 1,500 anonymised invoices, 200 QA, near-identical layouts ("embedding collapse"); anonymisation removes invoice numbers and dates |
| RePair | arXiv 2608.29604 | s | counterfactual hard pairs from retrieval failures (CLIP image–text, not documents) |
| Why So Gullible? | arXiv 2305.01579 | s | counterfactual entity noise in text RAG |
| DocPTBench | arXiv 2511.18434 | s | photographic degradations of documents (not content edits) |

## G. Retriever model landscape vs. the local 6 GB GPU
Larger late-interaction retrievers (Nemotron ColEmbed V2 8B and 3B, tomoro-colqwen3-embed-8b, colnomic-embed-multimodal-7b,
jina-embeddings-v4) score higher on ViDoRe V3 in snapshots from 2026, but 7–8B models cannot be fine-tuned on 6 GB VRAM.
ColQwen2 (2B, Apache-2.0 chain) stays the trainable retriever. A 3B model (ColEmbed-3B-v2) is a candidate if its license allows
it and 4-bit QLoRA fits; to be checked in round 2.

## Sources
[ColPali](https://arxiv.org/abs/2407.01449) · [VisRAG](https://arxiv.org/abs/2410.10594) · [M3DocRAG](https://arxiv.org/abs/2411.04952) ·
[ViDoRe V2](https://arxiv.org/pdf/2505.17166) · [ViDoRe V3](https://arxiv.org/html/2601.08620v2) · [ColEmbed V2](https://arxiv.org/html/2602.03992v2) ·
[Qwen3-VL-Embedding](https://arxiv.org/pdf/2601.04720) · [RAG-Anything](https://arxiv.org/pdf/2510.12323) · [RegionRAG](https://paperswithcode.co/paper/2510.27261) ·
[Multi-Granularity](https://arxiv.org/html/2505.01457) · [GARRET](https://arxiv.org/pdf/2610.27829) · [Patch-to-Region](https://arxiv.org/html/2512.02660v2) ·
[ColSNAP](https://arxiv.org/html/2608.29951v1) · [Argus](https://arxiv.org/pdf/2606.04300) · [Survey](https://arxiv.org/html/2510.15253) ·
[Hypergraph Evidence Selection](https://arxiv.org/pdf/2610.35542) · [Marginal Viewpoint Utility](https://arxiv.org/pdf/2610.29234) · [AdaGReS](https://arxiv.org/pdf/2512.25052) ·
[Optimal Document Selection](https://openreview.net/forum?id=gtcOku1v2s) · [Query-Aware Token Budgeting](https://arxiv.org/pdf/2609.07262) · [Loud and Clear](https://arxiv.org/html/2610.21318) ·
[LMEG-Doc](https://arxiv.org/html/2611.18901) · [MAGE-RAG](https://arxiv.org/pdf/2606.15906) · [KG4VD](https://arxiv.org/html/2606.28780v1) · [HVM-GraphRAG](https://arxiv.org/pdf/2607.24861) ·
[Hypergraph MRAG](https://arxiv.org/pdf/2608.16628) · [TopoGraphRAG-Bench](https://arxiv.org/abs/2610.09360) · [Entity-aligned KGs](https://link.springer.com/chapter/10.1007/978-981-92-3432-5_25) ·
[HC-RAG](https://arxiv.org/html/2608.12335) · [DRAG](https://doi.org/10.3390/electronics15040843) · [VLD-RAG](https://arxiv.org/html/2607.24748) ·
[Query-Adaptive Fusion 2008](https://www.ee.columbia.edu/~lyndon/pubs/pieee2008-queryadaptive.pdf) · [Single-page hard negatives](https://aclanthology.org/2025.emnlp-main.436.pdf) ·
[VLM teacher supervision](https://arxiv.org/html/2610.09177) · [Invoice Haystack](https://arxiv.org/html/2606.25343v2) · [RePair](https://arxiv.org/pdf/2608.29604) ·
[Why So Gullible](https://arxiv.org/abs/2305.01579) · [DocPTBench](https://arxiv.org/pdf/2511.18434)
