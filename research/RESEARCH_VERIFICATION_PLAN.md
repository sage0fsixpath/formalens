# Research verification plan (Phase 2)

**Status: IN PROGRESS. No literature has been verified online yet.** Every bibliographic entry in
`LITERATURE_REVIEW.md` is currently a *seed* written from prior knowledge and marked `UNVERIFIED` until
its title, authors, venue, year, URL, repository and license are checked against the primary source.
No novelty claim may be made before this plan is complete.

## Procedure
1. For each seed entry, open the arXiv / venue page and the official repository. Record: title, authors, year,
   venue, DOI/URL, repo, model availability, license, contribution, method, reported results (as the paper
   reports them, with the dataset and metric), limitations, relationship to FormaLens. Then change the mark to `VERIFIED`.
2. Run the searches below on arXiv, Semantic Scholar, OpenReview, ACL Anthology, Papers with Code, GitHub and the
   Hugging Face Hub. Restrict to 2023-01-01 to the present first, then follow citations backward.
3. For each of the 8 capability columns in `NOVELTY_MATRIX.md`, record, per system: implements / partially / no / unknown,
   with a quote location (section or figure) as evidence.
4. Only after step 3: write `RESEARCH_GAPS.md` and the final `HYPOTHESES.md`. If a proposed contribution
   is already covered, refine or consolidate it (see "consolidation rule").

## Search strings
| Topic | Query |
|---|---|
| Visual doc retrieval | "visual document retrieval" late interaction; ColPali follow-up; "ViDoRe benchmark" v2 / v3 |
| Multimodal RAG over documents | "multimodal RAG" document pages; "visually rich document" retrieval augmented generation |
| Region / granularity | "region-level" document retrieval; "multi-granularity" document RAG; "adaptive granularity" retrieval |
| Budgeted evidence selection | "token budget" multimodal RAG; "visual token" budget retrieval; submodular evidence selection RAG |
| Layout graphs | "layout graph" document retrieval; "document graph" multimodal RAG; "knowledge graph" visually rich documents |
| Modality routing | "modality routing" retrieval; "query-adaptive fusion" hybrid retrieval; "adaptive retrieval" multimodal |
| Hard negatives | "hard negative" visual document retrieval; synthetic hard negatives document images; "counterfactual" document retrieval |
| Grounding / citations | "visual citation" document QA; evidence localization document VQA; "attribution" multimodal RAG |
| Benchmarks | multi-page document QA benchmark 2024 2025; enterprise document retrieval benchmark; financial chart retrieval benchmark |

## Seed systems to verify (from the brief plus known related work)
ColPali, ColQwen2/2.5, ViDoRe (v1, v2 and any later version), VisRAG, M3DocRAG, VDocRAG, RAG-Anything,
Docling, MinerU, PaddleOCR (PP-Structure), LayoutLMv3, Donut, Florence-2, Table Transformer / PubTables-1M,
Qwen-VL family, InternVL family, DSE (document screenshot embedding), GME, jina-embeddings (multimodal),
Nomic embed multimodal, MM-Embed, ColBERT/ColBERTv2/PLAID, GraphRAG, HippoRAG, SV-RAG, MDocAgent, VisDoM.
Several of these names are from prior knowledge and may be mis-remembered; verification decides.

## Consolidation rule
The four proposed modules (AGR, LACEG, MAHR, VHNL) will likely overlap existing work individually
(for example RRF and learned fusion are well known; hard-negative mining is standard). The working plan is to
present **one** methodological contribution, *budget-constrained, query-adaptive multimodal evidence selection over
a layout-aware evidence graph*, with MAHR and VHNL as supporting components evaluated by ablation, unless
the review shows one of them is novel in its own right.

## Blocker handling
Internet access works on this machine. If a source is paywalled, record the DOI and mark the entry
`PARTIAL — abstract only`.
