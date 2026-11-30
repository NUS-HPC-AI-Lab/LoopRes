import unittest

import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

from loopres.kernels import loopres_read


def reference(sources, loop_key, keys, content_key, weight, eps) -> torch.Tensor:
    """The documented mixture in float64: softmax over static-key dot plus RMS-normed value dot, sources averaged."""
    key = weight * content_key
    logits = []
    for index, source in enumerate(sources):
        value = (source @ key) * torch.rsqrt(source.pow(2).mean(-1) + eps)
        logits.append(keys[index] @ loop_key + value)
    weights = torch.stack(logits).softmax(0)
    return sum(w.unsqueeze(-1) * source for w, source in zip(weights, sources))


class LoopresReadTest(unittest.TestCase):
    def test_the_cpu_read_matches_the_float64_mixture_in_values_and_gradients(self) -> None:
        torch.manual_seed(0)
        hidden = 16
        eps = 1.0e-6
        norm = Qwen3RMSNorm(hidden, eps=eps)
        with torch.no_grad():
            norm.weight.add_(torch.randn(hidden) * 0.1)
        sources = [torch.randn(2, 5, hidden, requires_grad=True) for _ in range(3)]
        loop_key = torch.randn(hidden, requires_grad=True)
        keys = torch.randn(3, hidden, requires_grad=True)
        content_key = torch.randn(hidden, requires_grad=True)
        leaves = [loop_key, keys, content_key, norm.weight, *sources]

        out = loopres_read(list(zip(sources, keys)), loop_key, content_key, norm)
        grad = torch.randn_like(out)
        out.backward(grad)

        doubles = [leaf.detach().double().requires_grad_() for leaf in leaves]
        d_loop_key, d_keys, d_content_key, d_weight, *d_sources = doubles
        expected = reference(d_sources, d_loop_key, d_keys, d_content_key, d_weight, eps)
        expected.backward(grad.double())

        torch.testing.assert_close(out.double(), expected, rtol=1.0e-4, atol=1.0e-4)
        for leaf, double in zip(leaves, doubles):
            torch.testing.assert_close(leaf.grad.double(), double.grad, rtol=1.0e-4, atol=1.0e-5)


if __name__ == "__main__":
    unittest.main()
