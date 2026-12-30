=== problem pre-norm-block
title: One transformer block
node: compose.tfm
also: skip.tfm scale.tfm shape.tfm
stage: torch
load: 3/3
minutes: 16
tags: api shape mask

--- brief
Assemble the classic GPT block from parts you know. `Block(C, H, hidden)` owns these modules, with exactly these names:

- `norm1`, `norm2`: `nn.LayerNorm(C)`
- `qkv`: `nn.Linear(C, 3 * C)`, `proj`: `nn.Linear(C, C)`
- `up`: `nn.Linear(C, hidden)`, `down`: `nn.Linear(hidden, C)`

The forward pass, with causal multi-head attention and a GELU:

$$x \leftarrow x + \mathrm{att}(\mathrm{norm1}(x))$$
$$x \leftarrow x + \mathrm{ffn}(\mathrm{norm2}(x))$$

`qkv(x).chunk(3, dim=-1)` gives `q`, `k`, `v` in this order.

--- goals
- Place norms and residual additions in the right order
- Check a block by turning its branches off

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, C, H, hidden):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, C, H, hidden):
        super().__init__()
        self.H = H
        self.norm1, self.norm2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.up, self.down = nn.Linear(C, hidden), nn.Linear(hidden, C)

    def att(self, x):
        B, T, C = x.shape
        q, k, v = [t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))

    def forward(self, x):
        x = x + self.att(self.norm1(x))
        x = x + self.down(F.gelu(self.up(self.norm2(x))))
        return x

--- tests
def pair(C=16, H=4, F_=40):
    m, r = Block(C, H, F_), ref.Block(C, H, F_)
    m.load_state_dict(r.state_dict())
    return m, r

def test_values():
    m, r = pair()
    x = torch.randn(2, 6, 16)
    close(m(x), r(x), msg='block output')

def test_silent_branches_give_the_identity():
    m, _ = pair()
    for layer in (m.proj, m.down):
        nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
    x = torch.randn(1, 4, 16)
    true(torch.allclose(m(x), x, atol=1e-6),
         'With both branches silenced the block should return its input unchanged. Is a norm sitting on the main path?', 'math')

def hidden_causal():
    m, _ = pair()
    x = torch.randn(1, 6, 16); y = x.clone(); y[:, 4:] = 3
    true(torch.allclose(m(x)[:, :4], m(y)[:, :4], atol=1e-5), 'Later tokens influence earlier ones.', 'mask')

def hidden_parameter_count():
    m, _ = pair(16, 4, 64)
    eq(sum(p.numel() for p in m.parameters()), 12 * 256 + 9 * 16 + 64, 'number of parameters')

--- hints
- The stream `x` itself is never normalised. Only the copy that enters a branch is.
- The second line must use the `x` that already contains the attention update.
- `x = x + self.att(self.norm1(x))`, then `x = x + self.down(F.gelu(self.up(self.norm2(x))))`.

--- why
Differentiate one line: $\partial x_{out}/\partial x_{in} = I + J$. The identity does not depend on any weight, so a gradient can travel from the loss to the first layer whatever the branches do. A norm placed *after* the addition, as in the 2017 paper, multiplies this path by its own Jacobian in every layer.

--- walkthrough
The test with silenced branches is worth keeping. A pre-norm block with `proj` and `down` at zero is exactly the identity, so a stack of 100 of them is too. That is also a popular way to initialise deep stacks.

--- mistakes
- [math] `self.norm1(x + self.att(x))` is post-norm. It trains, but needs careful warmup when deep.
- [logic] Computing both branches from the same `x` and adding them together is a *parallel* block, a real design but not this one.

--- further
- Count the parameters of the block for $\ax{C}=768$ and `hidden=3072`, and compare with GPT-2 small: 124 million in 12 layers plus embeddings.

--- wrong math
import torch
import torch.nn as nn
import torch.nn.functional as F
class Block(nn.Module):
    def __init__(self, C, H, hidden):
        super().__init__()
        self.H = H
        self.norm1, self.norm2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.up, self.down = nn.Linear(C, hidden), nn.Linear(hidden, C)
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = [t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = self.norm1(x + self.proj(y.transpose(1, 2).reshape(B, T, C)))
        return self.norm2(x + self.down(F.gelu(self.up(x))))

=== problem block-arithmetic
title: Size a transformer on paper
node: compose.tfm
also: gate.tfm trade.py
stage: predict
load: 2/1
minutes: 9
tags: math

--- brief
Predict the cost of a decoder before anyone builds it. The model has no biases, RMSNorm (one gain per feature), full multi-head attention, SwiGLU with hidden size `F`, tied input and output embeddings, and RoPE (no weights).

- `parameters(V, C, L, F)`: total number of weights. Do not forget the two norms per block and the final one.
- `flops_per_token(V, C, L, F, T)`: multiplications plus additions for **one** token in a full forward pass over a context of `T` tokens. Count two per weight for every matrix product, including the output layer. The input embedding is a table lookup and costs nothing. Count `4 * C * T` per block for the scores and the blend. Ignore norms, softmax and the savings from the causal mask.

Return integers.

--- goals
- Read parameter counts straight off a configuration
- See which term wins as the context grows

--- starter
def parameters(V, C, L, F):
    raise NotImplementedError

def flops_per_token(V, C, L, F, T):
    raise NotImplementedError

--- solution
def parameters(V, C, L, F):
    attention = 4 * C * C            # q, k, v, proj
    ffn = 3 * C * F                  # gate, up, down
    norms = 2 * C
    return V * C + L * (attention + ffn + norms) + C

def flops_per_token(V, C, L, F, T):
    matmuls = 2 * (4 * C * C + 3 * C * F)
    attention = 4 * C * T            # scores: 2CT, blend: 2CT
    return L * (matmuls + attention) + 2 * V * C

--- tests
def test_tiny():
    eq(parameters(10, 4, 1, 8), 40 + 64 + 96 + 8 + 4, 'parameters')

def test_tiny_flops():
    eq(flops_per_token(10, 4, 1, 8, 5), 2 * (64 + 96) + 80 + 80, 'FLOPs per token')

def hidden_scales_with_depth():
    a, b = parameters(100, 16, 2, 40), parameters(100, 16, 3, 40)
    eq(b - a, 4 * 256 + 3 * 640 + 32, 'weights added by one more block')

def hidden_context_matters():
    a, b = flops_per_token(100, 16, 2, 40, 10), flops_per_token(100, 16, 2, 40, 1010)
    eq(b - a, 2 * 4 * 16 * 1000, 'extra FLOPs for 1000 more tokens of context')

def hidden_7b():
    eq(parameters(32000, 4096, 32, 11008), 6607343616, 'the 7B configuration with tied embeddings')

--- hints
- One attention layer has four $\ax{C}\times\ax{C}$ matrices. One SwiGLU has three of size $\ax{C}\times F$.
- Tied embeddings are stored once, but the output layer still has to be *computed*: `2 * V * C`.
- Per block: `4*C*C + 3*C*F + 2*C`.

--- why
Per block and token the weights cost $2(4\ax{C}^2 + 3\ax{C}F)$ and attention over the context costs $4\ax{C}\ax{T}$. With $F = \tfrac{8}{3}\ax{C}$ the first is $24\ax{C}^2$. The two are equal at

$$\ax{T} = 6\,\ax{C}$$

Below that length a transformer is mostly feed-forward work and projections. Above it, attention dominates.

--- walkthrough
Llama 7B lists 6.74 billion parameters. Your function gives 6.61 billion, because that model does not tie its embeddings: add another $32000\cdot 4096 = 131$ million and you are there.

--- mistakes
- [math] Multiplying attention weights by $\ax{H}$. Heads divide $\ax{C}$, they do not multiply it.
- [math] Counting tied embeddings twice.

--- further
- At which context length does attention overtake the rest for $\ax{C}=4096$? Which published context sizes lie beyond it?

--- wrong
def parameters(V, C, L, F):
    return 2 * V * C + L * (4 * C * C + 3 * C * F + 2 * C) + C
def flops_per_token(V, C, L, F, T):
    return L * (2 * (4 * C * C + 3 * C * F) + 4 * C * T) + 2 * V * C

=== problem modern-block
title: A block as models ship today
node: compose.tfm
also: rank.tfm place.tfm gate.tfm scale.tfm
stage: combine
load: 4/4
minutes: 25
tags: shape index mask api

--- brief
Combine four edits to the classic block: RMSNorm, RoPE, grouped keys and values, SwiGLU. `rope(x, pos)` is given and rotates $(\ldots, \ax{T}, D)$.

`ModernBlock(C, H, G, hidden)` owns, all without bias and with these names:

- `norm1`, `norm2`: `nn.RMSNorm(C)`
- `q`: $\ax{C}\to\ax{C}$. `k`, `v`: $\ax{C}\to G D$ with $D=\ax{C}/\ax{H}$. `proj`: $\ax{C}\to\ax{C}$
- `gate`, `up`: $\ax{C}\to$ `hidden`. `down`: back

`G` key-value heads serve `H` query heads. Consecutive query heads share: with $\ax{H}=4$, $G=2$, heads 0 and 1 use group 0. `forward(x)` is pre-norm, causal, with positions $0..\ax{T}-1$ rotated into `q` and `k`.

--- goals
- Hold a complete modern architecture in your head
- Get four interacting shape conventions right at once

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

def rope(x, pos, base=10000.0):
    D = x.size(-1)
    ang = pos.float()[:, None] * base ** (-torch.arange(0, D, 2).float() / D)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()], -1).flatten(-2)

class ModernBlock(nn.Module):
    def __init__(self, C, H, G, hidden):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

def rope(x, pos, base=10000.0):
    D = x.size(-1)
    ang = pos.float()[:, None] * base ** (-torch.arange(0, D, 2).float() / D)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()], -1).flatten(-2)

class ModernBlock(nn.Module):
    def __init__(self, C, H, G, hidden):
        super().__init__()
        self.H, self.G, self.D = H, G, C // H
        lin = lambda a, b: nn.Linear(a, b, bias=False)
        self.norm1, self.norm2 = nn.RMSNorm(C), nn.RMSNorm(C)
        self.q, self.k, self.v, self.proj = lin(C, C), lin(C, G * self.D), lin(C, G * self.D), lin(C, C)
        self.gate, self.up, self.down = lin(C, hidden), lin(C, hidden), lin(hidden, C)

    def att(self, x):
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.H, self.D).transpose(1, 2)      # (B, H, T, D)
        k = self.k(x).view(B, T, self.G, self.D).transpose(1, 2)      # (B, G, T, D)
        v = self.v(x).view(B, T, self.G, self.D).transpose(1, 2)
        pos = torch.arange(T)
        q, k = rope(q, pos), rope(k, pos)
        k, v = [t.repeat_interleave(self.H // self.G, dim=1) for t in (k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))

    def forward(self, x):
        x = x + self.att(self.norm1(x))
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))

--- tests
def pair(C=32, H=4, G=2, F_=48):
    m, r = ModernBlock(C, H, G, F_), ref.ModernBlock(C, H, G, F_)
    m.load_state_dict(r.state_dict())
    return m, r

def test_values():
    m, r = pair()
    x = torch.randn(2, 7, 32)
    shape(m(x), (2, 7, 32), 'output')
    close(m(x), r(x), msg='block output')

def test_causal():
    m, _ = pair()
    x = torch.randn(1, 6, 32); y = x.clone(); y[:, -1] = 4
    true(torch.allclose(m(x)[:, :-1], m(y)[:, :-1], atol=1e-5), 'The last token influences earlier outputs.', 'mask')

def hidden_order_matters():
    m, _ = pair()
    a, b, c = torch.randn(3, 1, 1, 32)
    one, two = torch.cat([a, b, c], 1), torch.cat([b, a, c], 1)
    true(not torch.allclose(m(one)[:, -1], m(two)[:, -1], atol=1e-4), 'Swapping two earlier tokens changes nothing. Position is missing.', 'math')

def hidden_multi_query():
    m, r = pair(G=1)
    x = torch.randn(1, 5, 32)
    close(m(x), r(x), msg='G=1')

def hidden_parameter_count():
    m, _ = pair()
    eq(sum(p.numel() for p in m.parameters()), 1024 + 512 + 512 + 1024 + 3 * 32 * 48 + 64, 'number of parameters')

--- hints
- Handle one edit at a time. Start from your pre-norm block, then swap in RMSNorm and SwiGLU, then RoPE, then groups.
- Rotate `k` while it still has `G` heads. It is cheaper, and the result is the same.
- `k.repeat_interleave(H // G, dim=1)` gives the order 0, 0, 1, 1. `k.repeat` would give 0, 1, 0, 1.

--- why
Each edit answers a separate question. RMSNorm: is subtracting the mean needed? RoPE: how do tokens know their distance? Groups: must every query head have its own memory? SwiGLU: who decides what passes? The skeleton $x + f(\mathrm{norm}(x))$ has survived all of them.

--- walkthrough
The four conventions meet in `att`: heads before time for the batch-like axis, positions along the time axis for RoPE, groups expanded along the head axis, and the causal mask on the last two axes.

--- mistakes
- [index] `repeat` instead of `repeat_interleave`: the shape is right and heads are paired with the wrong group.
- [math] Rotating `v`, or rotating before the split into heads.
- [api] `norm2` applied twice, once for `gate` and once for `up`, is correct but wasteful.

--- faster
`expand` instead of `repeat_interleave` avoids the copy: view the keys as $(\ax{B}, G, 1, \ax{T}, D)$, expand and flatten.

--- further
- Load the weights of a small open model into your block. Names and the RoPE pairing are the two things you will have to translate.

--- wrong
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import arange
def rope(x, pos, base=10000.0):
    D = x.size(-1)
    ang = pos.float()[:, None] * base ** (-arange(0, D, 2).float() / D)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()], -1).flatten(-2)
class ModernBlock(nn.Module):
    def __init__(self, C, H, G, hidden):
        super().__init__()
        self.H, self.G, self.D = H, G, C // H
        lin = lambda a, b: nn.Linear(a, b, bias=False)
        self.norm1, self.norm2 = nn.RMSNorm(C), nn.RMSNorm(C)
        self.q, self.k, self.v, self.proj = lin(C, C), lin(C, G * self.D), lin(C, G * self.D), lin(C, C)
        self.gate, self.up, self.down = lin(C, hidden), lin(C, hidden), lin(hidden, C)
    def forward(self, x):
        B, T, C = x.shape
        h = self.norm1(x)
        q = self.q(h).view(B, T, self.H, self.D).transpose(1, 2)
        k = self.k(h).view(B, T, self.G, self.D).transpose(1, 2)
        v = self.v(h).view(B, T, self.G, self.D).transpose(1, 2)
        q, k = rope(q, arange(T)), rope(k, arange(T))
        k, v = [t.repeat(1, self.H // self.G, 1, 1) for t in (k, v)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))

=== problem tied-or-copied
title: Tied, or only copied?
node: share.tfm
also: embed.torch
stage: debug
load: 1/2
minutes: 7
tags: api grad

--- brief
This model is meant to use **one** matrix for reading tokens and for scoring them. At step 0 everything looks right. After one optimiser step the two matrices differ, and `size()` reports twice as many weights as planned.

Repair the class. `head` must stay a layer without bias, and `forward(idx)` must still return $(\ax{B}, \ax{T}, \ax{V})$ logits.

--- goals
- Tell sharing a parameter from copying its values
- Verify tying by identity, not by equality

--- starter
import torch
import torch.nn as nn

class TiedLM(nn.Module):
    def __init__(self, V, C):
        super().__init__()
        self.emb = nn.Embedding(V, C)
        self.head = nn.Linear(C, V, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(self.emb.weight)

    def forward(self, idx):
        return self.head(self.emb(idx))

    def size(self):
        return sum(p.numel() for p in self.parameters())

--- solution
import torch
import torch.nn as nn

class TiedLM(nn.Module):
    def __init__(self, V, C):
        super().__init__()
        self.emb = nn.Embedding(V, C)
        self.head = nn.Linear(C, V, bias=False)
        self.head.weight = self.emb.weight          # one Parameter, two names

    def forward(self, idx):
        return self.head(self.emb(idx))

    def size(self):
        return sum(p.numel() for p in self.parameters())

--- tests
def test_size():
    eq(TiedLM(50, 8).size(), 400, 'number of weights')

def test_still_equal_after_a_step():
    m = TiedLM(20, 8)
    opt = torch.optim.SGD(m.parameters(), lr=0.5)
    m(torch.randint(20, (2, 5))).pow(2).mean().backward(); opt.step()
    true(torch.equal(m.emb.weight, m.head.weight), 'After one step the two matrices differ. They were equal, but not the same object.', 'api')

def hidden_same_object():
    m = TiedLM(20, 8)
    true(m.emb.weight is m.head.weight, 'emb.weight and head.weight should be one and the same Parameter.', 'api')

def hidden_forward():
    m = TiedLM(20, 8)
    idx = torch.randint(20, (2, 5))
    close(m(idx), m.emb.weight[idx] @ m.emb.weight.T, msg='logits')

--- hints
- `copy_` moves numbers. What you want is for both layers to own the same `nn.Parameter`.
- `nn.Embedding(V, C).weight` and `nn.Linear(C, V).weight` both have the shape $(\ax{V}, \ax{C})$.
- One assignment does it: `self.head.weight = self.emb.weight`.

--- why
With one matrix $E$ the model scores token $v$ by $h\cdot E_v$: the closer the final vector points to the embedding of a word, the more likely that word. Its gradient is the sum of two paths, one from reading and one from predicting. PyTorch adds them because both uses reach the same leaf.

--- walkthrough
`parameters()` removes duplicates by identity, so the size drops by half and the optimiser sees the matrix once. After loading a checkpoint or moving a model to another device, check `is` again: some code paths replace parameters and untie them silently.

--- mistakes
- [api] `self.head.weight.data = self.emb.weight.data` shares memory but keeps two `Parameter` objects. Each gets its own gradient and its own optimiser state, and both are applied to the same numbers.

--- further
- Tie the weights of two layers in a deep network and compare `size()` with the number of multiplications.

=== problem three-masks
title: The three masks of an encoder-decoder
node: share.tfm
also: next.tfm shape.seq
stage: component
load: 2/2
minutes: 10
tags: mask shape
paper: paper-attention

--- brief
An encoder-decoder model runs attention in three places, and each needs another mask. Follow the PyTorch convention: `True` means "may look".

`src_pad` is $(\ax{B}, S)$ and `tgt_pad` is $(\ax{B}, \ax{T})$. Both are bool, and `True` marks padding, which nobody may look at.

- `encoder_mask(src_pad)`: source looks at source. Return $(\ax{B}, 1, S, S)$.
- `decoder_mask(tgt_pad)`: target looks at earlier and current target. Return $(\ax{B}, 1, \ax{T}, \ax{T})$.
- `cross_mask(src_pad, T)`: target looks at source. Return $(\ax{B}, 1, \ax{T}, S)$.

The 1 is the head axis.

--- goals
- Decide for each attention who asks and who answers
- Combine padding and causality

--- starter
import torch

def encoder_mask(src_pad):
    raise NotImplementedError

def decoder_mask(tgt_pad):
    raise NotImplementedError

def cross_mask(src_pad, T):
    raise NotImplementedError

--- solution
import torch

def encoder_mask(src_pad):
    return cross_mask(src_pad, src_pad.size(1))

def decoder_mask(tgt_pad):
    T = tgt_pad.size(1)
    past = torch.ones(T, T, dtype=torch.bool, device=tgt_pad.device).tril()
    return cross_mask(tgt_pad, T) & past                       # broadcasts over B and the head axis

def cross_mask(src_pad, T):
    B, S = src_pad.shape
    return (~src_pad)[:, None, None, :].expand(B, 1, T, S)     # every query row sees the same keys

--- tests
P = torch.tensor([[False, False, False], [False, False, True]])

def test_shapes():
    shape(encoder_mask(P), (2, 1, 3, 3), 'encoder mask')
    shape(decoder_mask(P), (2, 1, 3, 3), 'decoder mask')
    shape(cross_mask(P, 5), (2, 1, 5, 3), 'cross mask')

def test_nobody_looks_at_padding():
    for name, m in (('encoder', encoder_mask(P)), ('decoder', decoder_mask(P)), ('cross', cross_mask(P, 4))):
        true(not m[1, 0, :, 2].any(), f'The {name} mask allows a look at the padded key 2 of row 1.', 'mask')

def test_decoder_is_causal():
    m = decoder_mask(P)
    true(torch.equal(m[0, 0].long(), torch.ones(3, 3).tril().long()), 'Without padding the decoder mask should be lower triangular.', 'mask')

def hidden_encoder_sees_both_directions():
    true(encoder_mask(P)[0].all(), 'The encoder may look at later source tokens too.', 'mask')

def hidden_values():
    p = torch.rand(3, 6) < 0.3; p[:, 0] = False
    true(torch.equal(decoder_mask(p).long(), ref.decoder_mask(p).long()), 'The decoder mask is wrong when padding and causality meet.', 'mask')
    true(torch.equal(cross_mask(p, 4).long(), ref.cross_mask(p, 4).long()), 'The cross mask is wrong.', 'mask')

--- hints
- The last axis of the mask belongs to the keys. Padding is a property of keys, so it goes there.
- `(~pad)[:, None, None, :]` has the shape $(\ax{B}, 1, 1, S)$ and broadcasts over heads and queries.
- The decoder mask is the padding mask **and** a lower triangle.

--- why
Queries on padded rows still receive an output, and that is harmless: the loss ignores those rows. If you masked whole query rows instead, every score in them would be $-\infty$ and the softmax would return `nan`.

--- walkthrough
An encoder-only model such as BERT needs the first mask. A decoder-only model such as GPT needs the second. Encoder-decoder models such as T5 need all three. Family differences are mostly mask differences.

--- mistakes
- [mask] Older PyTorch modules and many papers use `True` for "blocked". Check the convention of each function before you pass a mask.
- [shape] Putting the padding on the query axis, `[:, None, :, None]`.

--- further
- Remove the causal part of the decoder mask and train a copy task. Loss falls to zero, and generation fails. Explain.

--- wrong mask
import torch
def cross_mask(src_pad, T):
    B, S = src_pad.shape
    return src_pad[:, None, None, :].expand(B, 1, T, S)
def encoder_mask(src_pad):
    return cross_mask(src_pad, src_pad.size(1))
def decoder_mask(tgt_pad):
    T = tgt_pad.size(1)
    return cross_mask(tgt_pad, T) & torch.ones(T, T).bool().tril()
