"""LoopRes read for the Megatron hybrid stack (arXiv 2611.31094).

Every core sub-layer input is a per-token softmax over depth sources:

    logit_s = pseudo_query . (RMSNorm(v_s) * key_norm_weight)  +  loop_key . static_key_s
    h       = sum_s softmax(logit)_s * v_s

``pseudo_query`` and ``loop_key`` start at zero, so the first read is a uniform average
(paper section 3). The module is standalone instead of subclassing Megatron's native
``AttentionResidual``: switching the native AttnRes on wraps every hybrid entry (prelude,
coda, MTP) and renames its parameters, which breaks the HF weight mapping. LoopRes only
touches the core, and every new parameter lives under a ``loopres`` module name so the
weight import can skip it (those parameters do not exist in the base checkpoint).
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.utils import nvtx_range_pop, nvtx_range_push


def _aggregate(pseudo_query: Tensor, key_norm_weight: Tensor, loop_key: Tensor,
               static_keys: Tensor, eps: float, *values: Tensor) -> Tensor:
    """FP32 softmax over the sources; returns the mix in the sources' dtype."""
    query = pseudo_query.float() * key_norm_weight.float()
    logits = torch.stack([
        (value.float() * query).sum(-1) * torch.rsqrt(value.float().pow(2).mean(-1) + eps)
        for value in values
    ])
    bias = static_keys.float() @ loop_key.float()
    logits = logits + bias.view(-1, *([1] * (logits.dim() - 1)))
    weights = logits.softmax(0)
    mixed = sum(weight.unsqueeze(-1) * value.float() for weight, value in zip(weights, values))
    return mixed.to(values[0].dtype)


class LoopResidual(nn.Module):
    """One read: content key (pseudo-query over RMS-normed sources) plus loop-aware key."""

    def __init__(self, config, recompute: bool = False):
        super().__init__()
        hidden = config.hidden_size
        self.eps = config.layernorm_epsilon
        self.recompute = recompute
        self.pseudo_query = mark_keep_in_fp32(nn.Parameter(torch.zeros(hidden)))
        self.key_norm_weight = mark_keep_in_fp32(nn.Parameter(torch.ones(hidden)))
        self.loop_key = mark_keep_in_fp32(nn.Parameter(torch.zeros(hidden)))
        if config.sequence_parallel:
            for parameter in self.parameters():
                parameter.sequence_parallel = True

    def forward_with_keys(self, sources: Sequence[Tuple[Tensor, Tensor]], static_keys: Tensor) -> Tensor:
        values = [tensor for tensor, _ in sources]
        nvtx_range_push(msg=f"loopres.aggregate_n{len(values)}")
        args = (self.pseudo_query, self.key_norm_weight, self.loop_key, static_keys, self.eps, *values)
        if self.recompute and self.training and torch.is_grad_enabled():
            out = checkpoint(_aggregate, *args, use_reentrant=False)
        else:
            out = _aggregate(*args)
        nvtx_range_pop(msg=f"loopres.aggregate_n{len(values)}")
        return out
