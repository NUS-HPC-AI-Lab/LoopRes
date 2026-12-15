"""LoopRes on the Megatron hybrid stack (arXiv 2611.31094).

The stack is the bridge's stock ``HybridStack`` (native AttnRes stays OFF, so the prelude,
coda and MTP layers keep their stock names and weights). Only the core entries
``[first, last)`` run ``steps`` times, each entry's input replaced by a LoopRes read over
depth sources. All LoopRes parameters live on the stack itself under a ``loopres`` module
name, so the base layers' parameter names are untouched and the HF importer maps them as
usual; ``loopres*`` parameters are excluded from the import (they are new, initialised here).
"""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor, nn

from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.tensor_parallel import checkpoint
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.transformer_layer import TransformerLayer

from loopres_megatron.loopres_stack import LoopResidual

class LoopResParams(nn.Module):
    """Every LoopRes parameter of the stack, kept off the base layers.

    * ``reads[e][s]``  — the read before core entry ``e`` at step ``s``;
    * ``readout``      — the read after the last step, feeding the coda;
    * static keys      — prelude, per-(step, block) block outputs and update sums, N(0, 1).
    """

    def __init__(self, config, *, entries: int, steps: int, blocks: int, recompute: bool):
        super().__init__()
        hidden = config.hidden_size
        self.reads = nn.ModuleList(
            nn.ModuleList(LoopResidual(config, recompute=recompute) for _ in range(steps))
            for _ in range(entries)
        )
        self.readout = LoopResidual(config, recompute=recompute)
        self.prelude_key = mark_keep_in_fp32(nn.Parameter(torch.randn(hidden)))
        self.block_keys = mark_keep_in_fp32(nn.Parameter(torch.randn(steps, blocks, hidden)))
        self.update_keys = mark_keep_in_fp32(nn.Parameter(torch.randn(steps, blocks, hidden)))
        if config.sequence_parallel:
            for parameter in (self.prelude_key, self.block_keys, self.update_keys):
                parameter.sequence_parallel = True


def _run_entry(layer: nn.Module, hidden_states: Tensor, kwargs: dict, *, delta=False) -> Tensor:
    """Run one native hybrid entry, optionally returning only its branch update."""
    extra = {}
    if isinstance(layer, TransformerLayer):
        extra.update(padding_mask=kwargs.get("padding_mask"), input_ids=kwargs.get("input_ids"))
        if delta:
            extra.update(_called_from_hybrid_attn_res_wrapper=True, _return_layer_delta=True)
    elif delta:
        raise TypeError(f"Unsupported LoopRes core entry: {type(layer).__name__}")
    out = layer(
        hidden_states,
        attention_mask=kwargs.get("attention_mask"),
        inference_context=None,
        rotary_pos_emb=kwargs.get("rotary_pos_emb"),
        packed_seq_params=kwargs.get("packed_seq_params"),
        **extra,
    )
    return out[0] if isinstance(out, tuple) else out


def _checkpoint_entry(layer, hidden_states, kwargs, *, delta=False):
    return checkpoint(partial(_run_entry, layer, kwargs=kwargs, delta=delta), False, hidden_states)


class LoopResStack(HybridStack):
    """The hybrid stack with a looped core; prelude and coda run unchanged."""

    def __init__(self, *args, **kwargs) -> None:
        steps = kwargs.pop("loopres_steps", 3)
        layers = kwargs.pop("loopres_layers", None)
        previous = kwargs.pop("loopres_previous_step", 1)
        block_layers = kwargs.pop("loopres_block_layers", None)
        super().__init__(*args, **kwargs)
        config = self.config
        if self.is_mtp_layer:
            # The MTP depth reuses this spec; it stays a plain stack.
            self.loopres_enabled = False
            return
        count = len(self.layers)
        first, last = layers if layers is not None else (count // 4, 3 * count // 4)
        if config.pipeline_model_parallel_size != 1 or config.context_parallel_size != 1:
            raise ValueError("LoopRes currently requires PP=1 and CP=1.")
        if steps < 1 or previous < 0 or not 0 <= first < last <= count:
            raise ValueError("Invalid LoopRes steps, window or core bounds.")
        block_layers = block_layers or (last - first) // 2
        if (last - first) % block_layers:
            raise ValueError("The core must hold whole blocks.")
        self.loopres_enabled = True
        self.loopres_first, self.loopres_last = first, last
        self.loopres_steps, self.loopres_previous = steps, previous
        self.loopres_block_layers = block_layers
        self.loopres_blocks = (last - first) // block_layers
        self.loopres_full_recompute = config.recompute_granularity == "full"
        if self.loopres_full_recompute and (config.recompute_method, config.recompute_num_layers) != ("uniform", 1):
            raise ValueError("LoopRes full recompute requires uniform checkpointing one entry at a time.")
        recompute = config.recompute_granularity in ("selective", "full")
        self.loopres = LoopResParams(
            config, entries=last - first, steps=steps, blocks=self.loopres_blocks, recompute=recompute
        )

    def forward(self, hidden_states, attention_mask=None, rotary_pos_emb=None, **kwargs):
        if not getattr(self, "loopres_enabled", False):
            return super().forward(hidden_states, attention_mask=attention_mask,
                                   rotary_pos_emb=rotary_pos_emb, **kwargs)
        if kwargs.get("inference_context") is not None:
            raise NotImplementedError("LoopRes Megatron cached inference is not implemented.")
        kwargs = dict(kwargs, attention_mask=attention_mask, rotary_pos_emb=rotary_pos_emb)
        if not self.pre_process and self.input_tensor is not None:
            hidden_states = self.input_tensor
        p = self.loopres
        run_entry = _checkpoint_entry if getattr(self, "loopres_full_recompute", False) and self.training else _run_entry
        first, last = self.loopres_first, self.loopres_last
        size, blocks = self.loopres_block_layers, self.loopres_blocks

        # 1. Prelude once, stock residual stream; its output is a source every read sees.
        for layer in self.layers[:first]:
            hidden_states = run_entry(layer, hidden_states, kwargs)
        window = [(hidden_states, p.prelude_key)]

        # 2. Core steps. Each entry reads (window + this step's finished blocks + its block's
        #    running update sum), runs the shared layer, and adds the layer's delta to the sum.
        finished: list = []
        for step in range(self.loopres_steps):
            finished = []
            for block in range(blocks):
                partial_sum = None
                update_key = p.update_keys[step, block]
                for offset in range(block * size, (block + 1) * size):
                    sources = [*window, *finished]
                    if partial_sum is not None:
                        sources.append((partial_sum, update_key))
                    static = torch.stack([key for _, key in sources])
                    read = p.reads[offset][step].forward_with_keys(sources, static)
                    delta = run_entry(self.layers[first + offset], read, kwargs, delta=True)
                    partial_sum = delta if partial_sum is None else partial_sum + delta
                finished.append((partial_sum, p.block_keys[step, block]))
            if step + 1 < self.loopres_steps:
                history = [*window[1:], *finished]
                keep = self.loopres_previous * blocks
                window = [window[0], *(history[-keep:] if keep else [])]

        # 3. Readout over the window and the last step's blocks, then the coda.
        sources = [*window, *finished]
        hidden_states = p.readout.forward_with_keys(sources, torch.stack([k for _, k in sources]))
        for layer in self.layers[last:]:
            hidden_states = run_entry(layer, hidden_states, kwargs)
        if self.post_process and self.post_layer_norm:
            hidden_states = self.final_norm(hidden_states)
        return hidden_states
