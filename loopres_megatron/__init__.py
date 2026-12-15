"""LoopRes on the Megatron hybrid stack: attention residuals that loop (arXiv 2611.31094).

The pieces:
* ``loopres_stack`` — :class:`LoopResidual`, the AttnRes read with a loop-aware key;
* ``loopres_hybrid`` — :class:`LoopResHybridLayer` and :class:`LoopResStack`, the looped core;
* ``loopres_spec`` — the spec swap and the config wiring for the Qwen3.5/3.6 bridge.
"""
