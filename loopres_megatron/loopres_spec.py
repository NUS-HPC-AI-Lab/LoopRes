"""The spec and the provider wiring that turn the qwen3.5/3.6 hybrid stack into a LoopRes stack.

The bridge already configures the Qwen3.5/3.6 MoE hybrid pattern (``configure_qwen35_hybrid``
in Megatron-Bridge) with the stock ``HybridStack``; this module swaps the stack module for
:class:`loopres_megatron.loopres_hybrid.LoopResStack` and sets the config fields both the
native AttnRes machinery and the loop need:

* ``enable_attention_residuals`` — turns on the AttnRes wrappers the loop builds on;
* ``attn_res_block_layers`` — the paper's B=2 core blocks at 40 entries: 10 entries a block;
* ``loopres_steps`` / ``loopres_layers`` / ``loopres_previous_step`` — the loop's own knobs.

The stack swap happens through the spec: ``HybridModel`` builds its decoder through
``build_module(hybrid_stack_spec, ...)`` (hybrid_model.py:589), so a deep-copied spec with
``module = LoopResStack`` carries the whole change; the layer specs inside stay the bridge's,
which already give the Qwen entries their per-head Q/K norms.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Optional

from megatron.bridge import AutoBridge


class LoopResAutoBridge(AutoBridge):
    @property
    def _model_bridge(self):
        bridge = super()._model_bridge
        build_tasks = bridge.build_conversion_tasks

        def build_loopres_tasks(*args, exclude_param_patterns=(), **kwargs):
            return build_tasks(
                *args, exclude_param_patterns=(*exclude_param_patterns, "*.decoder.loopres.*"), **kwargs
            )

        bridge.build_conversion_tasks = build_loopres_tasks
        return bridge


def loopres_hybrid_stack_spec(base_spec, *, steps, loop_layers, previous_step, block_layers):
    """The bridge's hybrid spec with the stack module swapped for the loop.

    The loop's knobs ride in the spec's ``params`` — ``build_module`` passes them to the
    constructor — because the bridge's config classes are strictly validated and the MCore
    TransformerConfig, though permissive, belongs to the base model's fields. The stack
    itself owns the loop: its constructor pops the ``loopres_*`` params before chaining to
    ``HybridStack``."""
    spec = deepcopy(base_spec() if callable(base_spec) else base_spec)
    from loopres_megatron.loopres_hybrid import LoopResStack

    spec.module = LoopResStack
    spec.params = {
        **spec.params,
        "loopres_steps": steps,
        "loopres_layers": list(loop_layers) if loop_layers is not None else None,
        "loopres_previous_step": previous_step,
        "loopres_block_layers": block_layers,
    }
    return spec


def configure_loopres(
    model_config: Any,
    *,
    steps: int = 3,
    loop_layers: Optional[list[int]] = None,
    previous_step: int = 1,
    block_layers: Optional[int] = None,
) -> None:
    """Install LoopRes without changing base layer names or enabling native AttnRes."""
    transformer = getattr(model_config, "transformer", model_config)
    num_layers = transformer.num_layers
    first, last = loop_layers if loop_layers is not None else [num_layers // 4, 3 * num_layers // 4]
    if block_layers is None:
        block_layers = (last - first) // 2
    if steps < 1 or previous_step < 0 or not 0 <= first < last <= num_layers:
        raise ValueError("Invalid LoopRes steps, window or core bounds.")
    if block_layers < 1 or (last - first) % block_layers:
        raise ValueError("The core must hold whole blocks.")
    # LoopRes owns the depth reads itself. Native AttnRes would wrap every hybrid entry,
    # including the prelude, coda and MTP stack, and would also change the layer parameter
    # names expected by the Qwen bridge.
    transformer.enable_attention_residuals = False
    if model_config.hybrid_stack_spec is None:
        raise ValueError("LoopRes requires a Qwen hybrid stack spec.")
    model_config.hybrid_stack_spec = loopres_hybrid_stack_spec(
        model_config.hybrid_stack_spec, steps=steps, loop_layers=[first, last],
        previous_step=previous_step, block_layers=block_layers,
    )
