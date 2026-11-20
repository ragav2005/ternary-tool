from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from train.loss import compute_distill_loss

K = 32


def teacher_cache_like_labels(teacher_logits: torch.Tensor, k: int = K):
    """Return (topk_lp, topk_ids) laid out like labels (index t predicts token t)."""
    lp = F.log_softmax(teacher_logits.float(), dim=-1)
    top_lp, top_ids = torch.topk(lp, k=k, dim=-1)
    B, T, _ = top_lp.shape
    out_lp = torch.zeros(B, T, k)
    out_ids = torch.zeros(B, T, k, dtype=torch.long)
    out_lp[:, 1:] = top_lp[:, :-1]          # logits at t-1 predict label t
    out_ids[:, 1:] = top_ids[:, :-1]
    return out_lp, out_ids


def _batch(seed=0, B=2, T=8, V=64):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, V, (B, T), generator=g)
    labels[:, :3] = -100                     # prompt
    labels[1, -1] = -100                     # padding
    weights = torch.ones(B, T)
    weights[:, 4] = 2.0
    return labels, weights


def test_kl_zero_when_student_equals_teacher_tau1():
    torch.manual_seed(0)
    V = 64
    labels, weights = _batch(V=V)
    t = torch.randn(2, 8, V) * 3
    lp, ids = teacher_cache_like_labels(t)
    out = compute_distill_loss(
        t.clone(), labels, weights, ids, lp, torch.tensor([False, False]), kl_weight=0.5
    )
    assert out.kl.item() < 1e-5
    assert abs(out.total.item() - out.ce.item()) < 1e-5


def test_kl_zero_when_student_equals_teacher_tau2():
    torch.manual_seed(0)
    V = 64
    labels, weights = _batch(V=V)
    t = torch.randn(2, 8, V)
    lp, ids = teacher_cache_like_labels(t)
    out = compute_distill_loss(
        t.clone(), labels, weights, ids, lp, kl_weight=0.5, temperature=2.0
    )
    assert out.kl.item() < 1e-5


def test_misaligned_cache_is_detected():
    """If the collator stores the cache at logit positions instead of label
    positions, an identical student must NOT give zero KL."""
    torch.manual_seed(0)
    V = 64
    labels, weights = _batch(V=V)
    t = torch.randn(2, 8, V) * 3
    lp_wrong, ids_wrong = torch.topk(F.log_softmax(t, -1), k=K, dim=-1)
    out = compute_distill_loss(t.clone(), labels, weights, ids_wrong, lp_wrong, kl_weight=0.5)
    assert out.kl.item() > 0.1


def test_hand_computed_ce_and_kl():
    V, k = 4, 2
    t_logits = torch.tensor([[[2.0, 1.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0]]])
    s_logits = torch.tensor([[[0.5, 1.5, 0.5, -0.5], [0.0, 0.0, 0.0, 0.0]]])
    lp, ids = teacher_cache_like_labels(t_logits, k=k)
    labels = torch.tensor([[-100, 0]])
    weights = torch.tensor([[1.0, 2.0]])

    s = F.log_softmax(s_logits[0, 0], -1)
    tl = F.log_softmax(t_logits[0, 0], -1)
    expected_ce = 2.0 * -s[0].item()
    p0, p1 = tl[0].exp().item(), tl[1].exp().item()
    q0, q1 = s[0].exp().item(), s[1].exp().item()
    pt, qt = 1 - p0 - p1, 1 - q0 - q1
    expected_kl = (
        p0 * math.log(p0 / q0) + p1 * math.log(p1 / q1) + pt * math.log(pt / qt)
    )

    out = compute_distill_loss(s_logits, labels, weights, ids, lp, kl_weight=0.5)
    assert math.isclose(out.ce.item(), expected_ce, rel_tol=1e-5)
    assert math.isclose(out.kl.item(), expected_kl, rel_tol=1e-5)
    assert math.isclose(out.total.item(), expected_ce + 0.5 * expected_kl, rel_tol=1e-5)

    # tau = 2, support-matched over the 2 ids, times 4.
    lpt = F.log_softmax(torch.tensor([tl[0], tl[1]]) / 2, -1)
    lqt = F.log_softmax(torch.tensor([s_logits[0, 0, 0], s_logits[0, 0, 1]]) / 2, -1)
    expected_kl2 = 4 * (lpt.exp() * (lpt - lqt)).sum().item()
    out2 = compute_distill_loss(
        s_logits, labels, weights, ids, lp, kl_weight=0.5, temperature=2.0
    )
    assert math.isclose(out2.kl.item(), expected_kl2, rel_tol=1e-5)


def test_irrelevance_rows_get_no_kl_and_do_not_change_tool_kl():
    torch.manual_seed(1)
    V = 64
    labels, weights = _batch(V=V)
    s = torch.randn(2, 8, V)
    lp, ids = teacher_cache_like_labels(torch.randn(2, 8, V))

    both_irr = compute_distill_loss(
        s, labels, weights, ids, lp, torch.tensor([True, True]), kl_weight=0.8
    )
    assert both_irr.num_kl_tokens == 0 and both_irr.kl.item() == 0.0
    assert torch.isclose(both_irr.total, both_irr.ce)

    mixed = compute_distill_loss(
        s, labels, weights, ids, lp, torch.tensor([False, True]), kl_weight=0.8
    )
    alone = compute_distill_loss(
        s[:1], labels[:1], weights[:1], ids[:1], lp[:1], torch.tensor([False]), kl_weight=0.8
    )
    assert torch.isclose(mixed.kl, alone.kl)
    assert mixed.num_ce_tokens == both_irr.num_ce_tokens


def test_padding_and_prompt_ignored():
    torch.manual_seed(2)
    V = 64
    labels, weights = _batch(V=V)
    s = torch.randn(2, 8, V)
    lp, ids = teacher_cache_like_labels(torch.randn(2, 8, V))
    a = compute_distill_loss(s, labels, weights, ids, lp, kl_weight=0.5)
    s2 = s.clone()
    s2[:, :2] += 100.0
    s2[1, -2] += 100.0
    b = compute_distill_loss(s2, labels, weights, ids, lp, kl_weight=0.5)
    assert torch.isclose(a.total, b.total)


def test_fp16_cache_overshoot_is_safe_and_grads_finite():
    torch.manual_seed(3)
    V = 64
    labels, weights = _batch(V=V)
    s = torch.randn(2, 8, V, requires_grad=True)
    lp, ids = teacher_cache_like_labels(torch.randn(2, 8, V) * 5)
    lp = (lp + 0.001).half()
    out = compute_distill_loss(s, labels, weights, ids, lp, kl_weight=0.5)
    out.total.backward()
    assert torch.isfinite(out.total) and out.kl.item() >= -1e-6
    assert torch.isfinite(s.grad).all()


def test_kl_gradient_moves_student_toward_teacher():
    torch.manual_seed(4)
    V = 64
    labels, weights = _batch(V=V)
    t = torch.randn(2, 8, V) * 3
    lp, ids = teacher_cache_like_labels(t)
    s = torch.zeros(2, 8, V, requires_grad=True)
    opt = torch.optim.SGD([s], lr=5.0)
    first = None
    for _ in range(300):
        opt.zero_grad()
        out = compute_distill_loss(s, labels, weights, ids, lp, ce_weight=0.0, kl_weight=1.0)
        out.total.backward()
        opt.step()
        first = first if first is not None else out.kl.item()
    assert out.kl.item() < 0.1 * first
