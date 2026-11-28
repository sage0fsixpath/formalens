import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from losses.retrieval import (  # noqa: E402
    contrastive_loss,
    hard_negative_margin_loss,
    maxsim,
    total_loss,
)


def _norm(x):
    return torch.nn.functional.normalize(x, dim=-1)


def test_maxsim_matches_loop_and_respects_masks():
    torch.manual_seed(0)
    q, d = _norm(torch.randn(2, 4, 8)), _norm(torch.randn(3, 5, 8))
    qm = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
    dm = torch.tensor([[1] * 5, [1, 1, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=torch.bool)
    got = maxsim(q, qm, d, dm)
    for b in range(2):
        for m in range(3):
            ref = sum(max(float(q[b, i] @ d[m, j]) for j in range(5) if dm[m, j]) for i in range(4) if qm[b, i])
            assert got[b, m].item() == pytest.approx(ref, abs=1e-5)


def test_margin_loss_values():
    pos = torch.tensor([1.0, 1.0])
    neg = torch.tensor([[0.5, 0.95], [2.0, 0.0]])
    mask = torch.tensor([[True, True], [True, False]])
    # violations with margin 0.2: [0, 0.15], [1.2, -]
    assert hard_negative_margin_loss(pos, neg, mask, 0.2).item() == pytest.approx((0.15 + 1.2) / 3)
    assert hard_negative_margin_loss(pos, neg, torch.zeros_like(mask), 0.2).item() == 0.0


def test_false_negative_is_excluded_from_softmax():
    scores = torch.tensor([[1.0, 5.0], [0.0, 1.0]])
    pos = torch.tensor([0, 1])
    with_fn = contrastive_loss(scores, pos, temperature=1.0)
    valid = torch.tensor([[True, False], [True, True]])
    without = contrastive_loss(scores, pos, valid, temperature=1.0)
    assert without < with_fn
    with pytest.raises(ValueError):
        contrastive_loss(scores, pos, torch.tensor([[False, True], [True, True]]))


def test_gradients_reach_query_and_documents():
    torch.manual_seed(1)
    B, K, N, D = 2, 3, 6, 16
    q = torch.randn(B, 4, D, requires_grad=True)
    pos = torch.randn(B, N, D, requires_grad=True)
    neg = torch.randn(K, N, D, requires_grad=True)
    out = total_loss(
        _norm(q),
        torch.ones(B, 4, dtype=torch.bool),
        _norm(pos),
        torch.ones(B, N, dtype=torch.bool),
        _norm(neg),
        torch.ones(K, N, dtype=torch.bool),
        neg_owner=torch.tensor([0, 0, 1]),
        lambda_h=1.0,
        margin=10.0,  # large margin → hinge active
    )
    out["loss"].backward()
    for t in (q, pos, neg):
        assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0
    assert out["l_hn"] > 0


def test_training_steps_separate_hard_negative():
    """A few SGD steps on free embeddings must raise S(q, pos) − S(q, neg): the objective optimises what it claims."""
    torch.manual_seed(2)
    q = torch.randn(1, 3, 8, requires_grad=True)
    pos = torch.randn(1, 5, 8, requires_grad=True)
    neg = (pos.detach() + 0.05 * torch.randn(1, 5, 8)).requires_grad_(True)  # near-duplicate distractor
    opt = torch.optim.SGD([q, pos, neg], lr=0.5)
    ones = lambda *s: torch.ones(*s, dtype=torch.bool)  # noqa: E731

    def gap():
        s = maxsim(_norm(q), ones(1, 3), torch.cat([_norm(pos), _norm(neg)]), ones(2, 5))
        return (s[0, 0] - s[0, 1]).item()

    before = gap()
    for _ in range(30):
        opt.zero_grad()
        total_loss(
            _norm(q),
            ones(1, 3),
            _norm(pos),
            ones(1, 5),
            _norm(neg),
            ones(1, 5),
            torch.tensor([0]),
            margin=1.0,
            temperature=0.1,
        )["loss"].backward()
        opt.step()
    assert gap() > before + 0.1
