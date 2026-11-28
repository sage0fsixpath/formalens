r"""Differentiable retrieval losses for late-interaction (ColQwen-style) training.

Scores
    S(q, d) = Σ_i m^q_i · max_{j : m^d_j = 1} ⟨q_i, d_j⟩        (padding masked on both sides)

Contrastive (InfoNCE over in-batch documents plus explicit negatives)
    L_ret = − (1/B) Σ_b log softmax_c( S(q_b, d_c) / τ )[pos(b)]
    Candidates flagged as false negatives for query b (``valid[b, c] = False``, e.g. FormaLens ``also_relevant``
    pages) are removed from that query's softmax.

Hard-negative margin (only verified negatives)
    L_hn = mean_{(b, n)} max(0, δ − S̄(q_b, d⁺_b) + S̄(q_b, d⁻_{b,n}))   with S̄ = S / |q| (see total_loss)

Total
    L = L_ret + λ_h · L_hn
Region-level supervision (λ_r · L_region) is not implemented yet: it needs patch-to-region targets.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def maxsim(q: torch.Tensor, q_mask: torch.Tensor, d: torch.Tensor, d_mask: torch.Tensor) -> torch.Tensor:
    """q: [B, Nq, D], d: [M, Nd, D], masks bool [B, Nq] / [M, Nd] → scores [B, M]."""
    sim = torch.einsum("bqd,mnd->bmqn", q, d)  # [B, M, Nq, Nd]
    neg_inf = torch.finfo(sim.dtype).min
    sim = sim.masked_fill(~d_mask[None, :, None, :], neg_inf)
    best = sim.max(dim=-1).values  # [B, M, Nq]
    best = best * q_mask[:, None, :].to(best.dtype)
    return best.sum(dim=-1)


def contrastive_loss(
    scores: torch.Tensor, positive_index: torch.Tensor, valid: torch.Tensor | None = None, temperature: float = 0.02
) -> torch.Tensor:
    """scores [B, C]; positive_index [B]; valid [B, C] bool (the positive must be valid)."""
    logits = scores / temperature
    if valid is not None:
        if not bool(valid.gather(1, positive_index[:, None]).all()):
            raise ValueError("the positive candidate must be valid")
        logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
    return F.cross_entropy(logits, positive_index)


def hard_negative_margin_loss(
    pos: torch.Tensor, neg: torch.Tensor, neg_mask: torch.Tensor, margin: float
) -> torch.Tensor:
    """pos [B]; neg [B, N]; neg_mask [B, N] bool (verified negatives only). Mean over valid pairs (0 if none)."""
    viol = F.relu(margin - pos[:, None] + neg) * neg_mask.to(neg.dtype)
    n = neg_mask.sum()
    return viol.sum() / n.clamp(min=1)


def total_loss(
    q: torch.Tensor,
    q_mask: torch.Tensor,
    pos_docs: torch.Tensor,
    pos_mask: torch.Tensor,
    neg_docs: torch.Tensor,
    neg_mask_tokens: torch.Tensor,
    neg_owner: torch.Tensor,
    false_negative: torch.Tensor | None = None,
    lambda_h: float = 1.0,
    margin: float = 0.05,
    temperature: float = 0.02,
    normalize_by_query_len: bool = True,
) -> dict[str, torch.Tensor]:
    """Batch of B queries with one positive each and K explicit negatives (``neg_owner[k]`` = query index).

    Candidates = [B positives] + [K negatives]. For query b the softmax includes all in-batch positives and all
    negatives, except entries marked in ``false_negative`` [B, B + K] (bool, True = drop).
    Margin loss uses only each query's own negatives.
    With ``normalize_by_query_len`` (default, as in colpali-engine) scores are divided by the number of valid
    query tokens, so they lie in [−1, 1] for unit vectors; temperature and margin δ apply to these normalised scores.
    """
    B, K = q.shape[0], neg_docs.shape[0]
    docs = torch.cat([pos_docs, neg_docs], dim=0) if K else pos_docs
    dmask = torch.cat([pos_mask, neg_mask_tokens], dim=0) if K else pos_mask
    scores = maxsim(q, q_mask, docs, dmask)  # [B, B + K]
    if normalize_by_query_len:
        scores = scores / q_mask.sum(dim=1, keepdim=True).clamp(min=1).to(scores.dtype)
    idx = torch.arange(B, device=q.device)
    valid = torch.ones_like(scores, dtype=torch.bool)
    if false_negative is not None:
        valid &= ~false_negative
    valid[idx, idx] = True
    l_ret = contrastive_loss(scores, idx, valid, temperature)
    if K:
        own = neg_owner[None, :] == idx[:, None]  # [B, K]
        l_hn = hard_negative_margin_loss(scores[idx, idx], scores[:, B:], own, margin)
    else:
        l_hn = scores.new_zeros(())
    return {"loss": l_ret + lambda_h * l_hn, "l_ret": l_ret.detach(), "l_hn": l_hn.detach(), "scores": scores.detach()}
