from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LossBreakdown:
    total: torch.Tensor
    ce: torch.Tensor
    kl: torch.Tensor
    num_ce_tokens: int
    num_kl_tokens: int


def _kl_tau1(z: torch.Tensor, ids: torch.Tensor, lp_t: torch.Tensor) -> torch.Tensor:
    """Exact 33-bucket KL(teacher || student) per token at tau = 1."""
    p_top = lp_t.exp()
    # fp16 cache can sum to slightly above 1 (measured 1.0009).
    s = p_top.sum(-1, keepdim=True)
    p_top = p_top / s.clamp(min=1.0)
    p_tail = (1.0 - p_top.sum(-1)).clamp(min=0.0)
    log_p_top = torch.log(p_top.clamp(min=1e-30))

    lse = torch.logsumexp(z, dim=-1)
    log_q_top = z.gather(-1, ids) - lse[:, None]
    # Exact student tail: logsumexp over the non-top ids, avoiding 1 - sum(q) precision loss.
    z_tail = z.scatter(-1, ids, float("-inf"))
    log_q_tail = torch.logsumexp(z_tail, dim=-1) - lse

    kl_top = (p_top * (log_p_top - log_q_top)).sum(-1)
    kl_tail = torch.where(
        p_tail > 0,
        p_tail * (torch.log(p_tail.clamp(min=1e-30)) - log_q_tail),
        torch.zeros_like(p_tail),
    )
    return kl_top + kl_tail


def _kl_tau(z: torch.Tensor, ids: torch.Tensor, lp_t: torch.Tensor, tau: float) -> torch.Tensor:
    """Support-matched KL over the top-32 ids at temperature tau, times tau**2."""
    log_p = F.log_softmax(lp_t / tau, dim=-1)
    log_q = F.log_softmax(z.gather(-1, ids) / tau, dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(-1) * tau**2


def compute_distill_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    target_weights: torch.Tensor | None = None,
    topk_ids: torch.Tensor | None = None,
    topk_logprobs: torch.Tensor | None = None,
    is_irrelevance: torch.Tensor | None = None,
    ce_weight: float = 1.0,
    kl_weight: float = 0.0,
    temperature: float = 1.0,
) -> LossBreakdown:
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    shift_labels = labels[:, 1:]
    valid = shift_labels != -100                        # (B, T-1)
    n_ce = int(valid.sum())
    zero = logits.new_zeros((), dtype=torch.float32)
    if n_ce == 0:
        return LossBreakdown(zero, zero, zero, 0, 0)

    # Select supervised positions BEFORE upcasting: only ~9% of tokens are
    # assistant tokens, and a full (B, T, 151936) fp32 copy costs GBs.
    z = logits[:, :-1][valid].float()                   # (N, V)
    y = shift_labels[valid]                             # (N,)

    # 1. CE, span-weighted.
    log_q = F.log_softmax(z, dim=-1)
    ce_tok = -log_q.gather(-1, y[:, None]).squeeze(-1)
    if target_weights is not None:
        w = target_weights[:, 1:][valid].float()
    else:
        w = torch.ones_like(ce_tok)
    ce = (w * ce_tok).sum() / n_ce

    # 2. KL on tool rows only.
    kl, n_kl = zero, 0
    if kl_weight != 0.0 and topk_ids is not None and topk_logprobs is not None:
        kl_rows = torch.ones_like(valid)
        if is_irrelevance is not None:
            kl_rows = (~is_irrelevance.bool())[:, None].expand_as(valid)
        sel = kl_rows[valid]                            # (N,) among supervised tokens
        n_kl = int(sel.sum())
        if n_kl > 0:
            ids = topk_ids[:, 1:][valid][sel].long()
            lp_t = topk_logprobs[:, 1:][valid][sel].float()
            z_kl = z[sel]
            if abs(temperature - 1.0) < 1e-6:
                kl_tok = _kl_tau1(z_kl, ids, lp_t)
            else:
                kl_tok = _kl_tau(z_kl, ids, lp_t, temperature)
            kl = kl_tok.mean()

    total = ce_weight * ce + kl_weight * kl
    return LossBreakdown(total, ce, kl, n_ce, n_kl)
