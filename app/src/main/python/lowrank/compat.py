"""Small, honest back-ports so current PyTorch idioms run on the on-device build (torch 1.8.1).

Every function here is a plain reimplementation with the documented semantics of the modern
API. Nothing pretends to be faster than it is, and torch.compile is deliberately NOT faked.
"""
import math


def install():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if getattr(torch, "_lowrank_compat", False):
        return
    torch._lowrank_compat = True

    if not hasattr(F, "scaled_dot_product_attention"):
        def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                                         is_causal=False, scale=None):
            T, S = query.size(-2), key.size(-2)
            s = 1.0 / math.sqrt(query.size(-1)) if scale is None else scale
            att = query @ key.transpose(-2, -1) * s
            if is_causal:
                if attn_mask is not None:
                    raise ValueError("set either attn_mask or is_causal, not both")
                keep = torch.ones(T, S, dtype=torch.bool, device=query.device).tril()
                att = att.masked_fill(~keep, float("-inf"))
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    att = att.masked_fill(~attn_mask, float("-inf"))
                else:
                    att = att + attn_mask
            att = torch.softmax(att, dim=-1)
            if dropout_p > 0:
                att = torch.dropout(att, dropout_p, True)
            return att @ value
        F.scaled_dot_product_attention = scaled_dot_product_attention

    if not hasattr(torch, "inference_mode"):
        class inference_mode(torch.no_grad):
            def __init__(self, mode=True):
                super().__init__()
        torch.inference_mode = inference_mode

    if not hasattr(torch, "concat"):
        torch.concat = torch.cat

    if not hasattr(nn, "RMSNorm"):
        class RMSNorm(nn.Module):
            def __init__(self, normalized_shape, eps=1e-6, elementwise_affine=True):
                super().__init__()
                if isinstance(normalized_shape, int):
                    normalized_shape = (normalized_shape,)
                self.normalized_shape = tuple(normalized_shape)
                self.eps = eps
                self.weight = nn.Parameter(torch.ones(self.normalized_shape)) if elementwise_affine else None

            def forward(self, x):
                dims = tuple(range(-len(self.normalized_shape), 0))
                y = x * torch.rsqrt(x.pow(2).mean(dims, keepdim=True) + self.eps)
                return y if self.weight is None else y * self.weight
        nn.RMSNorm = RMSNorm

    if not hasattr(torch.Tensor, "mT"):
        torch.Tensor.mT = property(lambda self: self.transpose(-2, -1))
