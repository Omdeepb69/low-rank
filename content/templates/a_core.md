=== template causal-self-attention
title: Causal self-attention
group: Attention
node: shape.tfm

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, C, H, dropout=0.0):
        super().__init__()
        assert C % H == 0, 'C must divide evenly into H heads'
        self.H, self.dropout = H, dropout
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.proj = nn.Linear(C, C, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # (B, T, C) -> (B, H, T, C/H): each head gets its own slice of the features
        q, k, v = (t.view(B, T, self.H, C // self.H).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))

--- use
att = CausalSelfAttention(C=32, H=4)
x = torch.randn(2, 10, 32)
print(att(x).shape)
print(sum(p.numel() for p in att.parameters()), 'parameters')

--- what
Lets every position gather information from itself and earlier positions, in several independent subspaces.

--- why
It is the only part of a transformer where tokens exchange information. Everything else acts on one position at a time.

--- how
One linear layer makes queries, keys and values together. `view` then `transpose` turns heads into a batch-like axis, so a single batched matrix product serves all of them. The final projection mixes the heads.

--- when
Any autoregressive sequence model. Drop `is_causal` for encoders. Take `k` and `v` from another sequence for cross-attention.

--- params
- `C`: model width, a multiple of `H`.
- `H`: number of heads. Heads of 64 features are common.
- `dropout`: applied to the attention weights, only while training.

--- mistakes
- [shape] Calling `view(B, H, T, C // H)` directly. It runs, and scrambles time with features.
- [mask] Passing `dropout_p` in evaluation mode. The functional call does not know about `model.eval()`.
- [view] Using `view` after `transpose`. Use `reshape`.

--- performance
Cost grows with $\ax{T}^2$. The fused call can use FlashAttention on a GPU, which avoids writing the $\ax{T}\times\ax{T}$ matrix to memory. For generation, add a KV cache.

--- alternatives
Grouped-query attention shares keys and values between heads and shrinks the cache. `nn.MultiheadAttention` works, but hides the shapes and has an awkward mask convention.
