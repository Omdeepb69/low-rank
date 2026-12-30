=== problem split-heads
title: Split and merge heads
node: shape.tfm
also: view.torch
stage: component
load: 1/2
minutes: 7
tags: index view shape

--- brief
Attention heads are not separate layers. They are a different reading of the same features.

- `split(x, H)`: `x` is $(\ax{B}, \ax{T}, \ax{C})$. Return $(\ax{B}, \ax{H}, \ax{T}, \ax{C}/\ax{H})$. Head `i` holds features `i*D` up to `(i+1)*D` of **the same token**, where `D = C // H`.
- `merge(x)`: the exact inverse, back to $(\ax{B}, \ax{T}, \ax{C})$.
- Raise a `ValueError` in `split` when `C` is not a multiple of `H`.

No loops.

--- goals
- Move an axis without scrambling the data
- Know when `view` is enough and when it needs a `transpose`

--- starter
import torch

def split(x, H):
    raise NotImplementedError

def merge(x):
    raise NotImplementedError

--- solution
import torch

def split(x, H):
    B, T, C = x.shape
    if C % H:
        raise ValueError(f'C={C} is not a multiple of H={H}')
    return x.view(B, T, H, C // H).transpose(1, 2)      # (B, H, T, D)

def merge(x):
    B, H, T, D = x.shape
    return x.transpose(1, 2).reshape(B, T, H * D)       # (B, T, C)

--- tests
def test_shape():
    shape(split(torch.randn(2, 5, 12), 3), (2, 3, 5, 4), 'split')

def test_each_head_holds_a_slice_of_the_features():
    x = torch.arange(2 * 3 * 4.).view(2, 3, 4)
    y = split(x, 2)
    close(y[:, 0], x[..., :2], msg='head 0')
    close(y[:, 1], x[..., 2:], msg='head 1')

def test_round_trip():
    x = torch.randn(2, 5, 12)
    close(merge(split(x, 4)), x, msg='merge(split(x))')

def hidden_merge_alone():
    x = torch.randn(2, 3, 5, 4)
    close(merge(x), ref.merge(x), msg='merge')

def hidden_rejects_bad_sizes():
    raises(lambda: split(torch.randn(1, 2, 10), 3), ValueError, 'C=10 with H=3 should raise a ValueError.')

--- hints
- In memory the features of one token lie next to each other. Which axis can therefore be cut in two without moving anything?
- Cut the last axis first: `(B, T, H, D)`. Only then swap `T` and `H`.
- `merge` is the same two steps backwards: `transpose(1, 2)`, then `reshape(B, T, H * D)`.

--- why
`view` never moves a number. It only changes how the row of numbers in memory is cut. The features of one token are neighbours, so $\ax{C}$ may be cut into $\ax{H}\times D$. Putting $\ax{H}$ before $\ax{T}$ is a genuine reordering, and that is the job of `transpose`.

--- walkthrough
After `transpose` the tensor is no longer contiguous, so `merge` needs `reshape`, which copies when it must. The copy is the price for giving every head its own batch-like axis.

--- mistakes
- [index] `x.view(B, H, T, D)` has the right shape and the wrong content: head 0 receives whole early tokens instead of a slice of every token.
- [view] `view` straight after `transpose` raises an error about contiguity.

--- further
- Write `split` with `einops`-style thinking: say aloud which axes are cut, moved and kept.
- Print `split(x, 2).stride()` and explain every number.

--- wrong index
import torch
def split(x, H):
    B, T, C = x.shape
    if C % H: raise ValueError
    return x.view(B, H, T, C // H)
def merge(x):
    B, H, T, D = x.shape
    return x.reshape(B, T, H * D)

=== problem multi-head-attention
title: Multi-head attention with optional memory
node: shape.tfm
also: lookup.tfm share.tfm
stage: scratch
load: 3/3
minutes: 18
tags: shape index mask
paper: paper-attention

--- brief
Build `MultiHeadAttention(C, H)`.

- Four layers named `q`, `k`, `v` and `proj`, each `nn.Linear(C, C, bias=False)`.
- `forward(x, memory=None, causal=False)`: queries always come from `x` $(\ax{B}, \ax{T}, \ax{C})$. Keys and values come from `memory` $(\ax{B}, S, \ax{C})$ if it is given, otherwise from `x`.
- Every head attends in its own $D = \ax{C}/\ax{H}$ features. Merge the heads and apply `proj`.

$$\mathrm{head}_i = \mathrm{softmax}\!\left(\frac{Q_i K_i^{\top}}{\sqrt{D}}\right) V_i$$

You may call `F.scaled_dot_product_attention`.

--- goals
- Serve self-attention and cross-attention with one module
- Treat heads as one more batch axis

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        # self.q, self.k, self.v, self.proj

    def forward(self, x, memory=None, causal=False):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        assert C % H == 0
        self.H = H
        self.q = nn.Linear(C, C, bias=False)
        self.k = nn.Linear(C, C, bias=False)
        self.v = nn.Linear(C, C, bias=False)
        self.proj = nn.Linear(C, C, bias=False)

    def heads(self, x):
        B, T, C = x.shape
        return x.view(B, T, self.H, C // self.H).transpose(1, 2)       # (B, H, T, D)

    def forward(self, x, memory=None, causal=False):
        B, T, C = x.shape
        m = x if memory is None else memory                            # (B, S, C)
        q, k, v = self.heads(self.q(x)), self.heads(self.k(m)), self.heads(self.v(m))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)  # (B, H, T, D)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))

--- tests
def pair(C=16, H=4):
    m, r = MultiHeadAttention(C, H), ref.MultiHeadAttention(C, H)
    m.load_state_dict(r.state_dict())
    return m, r

def test_self_attention():
    m, r = pair()
    x = torch.randn(2, 5, 16)
    shape(m(x), (2, 5, 16), 'output')
    close(m(x), r(x), msg='self-attention')

def test_causal():
    m, r = pair()
    x = torch.randn(2, 5, 16)
    y = x.clone(); y[:, 3:] = 9
    true(torch.allclose(m(x, causal=True)[:, :3], m(y, causal=True)[:, :3], atol=1e-5),
         'Changing tokens 3 and 4 changed the output at tokens 0 to 2.', 'mask')
    close(m(x, causal=True), r(x, causal=True), msg='causal self-attention')

def hidden_cross_attention():
    m, r = pair()
    x, mem = torch.randn(2, 3, 16), torch.randn(2, 7, 16)
    shape(m(x, mem), (2, 3, 16), 'cross-attention output')
    close(m(x, mem), r(x, mem), msg='cross-attention')

def hidden_one_head_is_plain_attention():
    m, _ = pair(8, 1)
    x = torch.randn(1, 4, 8)
    q, k, v = x @ m.q.weight.T, x @ m.k.weight.T, x @ m.v.weight.T
    want = (q @ k.transpose(-2, -1) / 8 ** 0.5).softmax(-1) @ v @ m.proj.weight.T
    close(m(x), want, msg='H=1')

--- hints
- Write a helper that takes $(\ax{B}, \text{any length}, \ax{C})$ to $(\ax{B}, \ax{H}, \text{length}, D)$ and use it three times. Queries and keys may have different lengths.
- The output has one vector per query, so its length is that of `x`, never that of `memory`.
- `F.scaled_dot_product_attention` already divides by the square root of the last axis, which is now $D$.

--- why
One head has one softmax, so it can only spread one unit of attention per query. With $\ax{H}$ heads a token can look at $\ax{H}$ places for $\ax{H}$ reasons. The cost hardly changes: $\ax{H}$ matrices of size $\ax{T}\times\ax{T}$ with $D$ terms per score need $\ax{H}\cdot D = \ax{C}$ multiplications per pair, the same as one wide head.

--- walkthrough
Self-attention and cross-attention differ only in where `k` and `v` read. `proj` is needed because the merged heads sit side by side in separate slices. Without it, no feature could combine two heads.

--- mistakes
- [shape] Using `T` of `x` to reshape the keys fails as soon as `memory` has another length.
- [math] Dividing by $\sqrt{\ax{C}}$ instead of $\sqrt{D}$ makes the softmax too flat.
- [index] Merging with `y.reshape(B, T, C)` without the transpose mixes tokens.

--- faster
One `nn.Linear(C, 3 * C)` for `q`, `k` and `v` runs one large product instead of three. It only works when all three read the same input.

--- further
- Remove `proj` and compare the loss on a small language model.
- Look at the weights of each head for one sentence. Which heads look at the previous token?

--- wrong math
import torch
import torch.nn as nn
import torch.nn.functional as F
class MultiHeadAttention(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.q, self.k, self.v, self.proj = [nn.Linear(C, C, bias=False) for _ in range(4)]
    def forward(self, x, memory=None, causal=False):
        B, T, C = x.shape
        m = x if memory is None else memory
        h = lambda z: z.view(B, -1, self.H, C // self.H).transpose(1, 2)
        q, k, v = h(self.q(x)), h(self.k(m)), h(self.v(m))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        return 2 * self.proj(y.transpose(1, 2).reshape(B, T, C))

=== problem heads-scrambled
title: The model that peeks
node: shape.tfm
also: next.tfm view.torch
stage: debug
load: 2/2
minutes: 8
tags: index mask

--- brief
A colleague's language model reaches a training loss that is far too good and then writes nonsense. The causal mask is correct, and every shape is correct. Yet the output at position 0 changes when you change the last token.

Find the leak in `attention(x, qkv, proj, H)` and repair it. The function should compute causal multi-head self-attention. `qkv` maps $\ax{C}$ to $3\ax{C}$ and `proj` maps $\ax{C}$ to $\ax{C}$.

--- goals
- Use an invariant (the future must not matter) to locate a bug that no shape check can see

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

def attention(x, qkv, proj, H):
    B, T, C = x.shape
    q, k, v = qkv(x).chunk(3, dim=-1)
    q, k, v = [t.view(B, T, H, C // H).transpose(1, 2) for t in (q, k, v)]
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y = y.reshape(B, T, C)
    return proj(y)

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

def attention(x, qkv, proj, H):
    B, T, C = x.shape
    q, k, v = qkv(x).chunk(3, dim=-1)
    q, k, v = [t.view(B, T, H, C // H).transpose(1, 2) for t in (q, k, v)]
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)      # (B, H, T, D)
    y = y.transpose(1, 2).reshape(B, T, C)                           # tokens first again
    return proj(y)

--- tests
def layers(C):
    return nn.Linear(C, 3 * C, bias=False), nn.Linear(C, C, bias=False)

def test_the_future_does_not_matter():
    a, b = layers(8)
    x = torch.randn(1, 6, 8)
    y = x.clone(); y[:, -1] += 5
    true(torch.allclose(attention(x, a, b, 2)[:, :-1], attention(y, a, b, 2)[:, :-1], atol=1e-5),
         'Changing the last token still changes earlier outputs.', 'mask')

def hidden_values():
    a, b = layers(12)
    x = torch.randn(2, 5, 12)
    close(attention(x, a, b, 3), ref.attention(x, a, b, 3))

--- hints
- The mask works inside each head. So the leak happens before the heads are made or after they are used.
- Write the shape of `y` in the order `(B, H, T, D)`. Which two axes are neighbours when `reshape(B, T, C)` cuts it?
- Undo the split in reverse order: transpose first, reshape second.

--- why
`reshape(B, T, C)` on $(\ax{B}, \ax{H}, \ax{T}, D)$ reads head 0 for all tokens, then head 1 for all tokens. The first output row is then filled with features of several different tokens, including later ones.

--- walkthrough
The shape test passes because $\ax{H}\cdot\ax{T}\cdot D = \ax{T}\cdot\ax{C}$. Only a test about *meaning* finds the bug: perturb the future and demand that the past stays still. Keep that test in every project with a causal model.

--- mistakes
- [mask] Rewriting the mask. It was right all along.
- [index] Trusting shapes. Two axes with the wrong content can still have the right size.

--- further
- Set `H=1`. The bug disappears. Why?

=== problem softmax-wrong-axis
title: Attention that forgets to add up
node: lookup.tfm
also: scale.tfm
stage: debug
load: 1/1
minutes: 6
tags: index math

--- brief
`attend(q, k, v)` runs without errors on inputs of shape $(\ax{B}, \ax{T}, \ax{C})$, but the network does not learn. Two lines are wrong. The function should return

$$\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{\ax{C}}}\right)V$$

with one unit of attention spread over the keys for every query.

--- goals
- Name the axis a softmax must run over, and say why
- Divide by the size of the axis that was summed

--- starter
import torch

def attend(q, k, v):
    scores = q @ k.transpose(-2, -1)            # (B, T, S)
    scores = scores / scores.size(-1) ** 0.5
    weights = scores.softmax(dim=1)
    return weights @ v, weights

--- solution
import torch

def attend(q, k, v):
    scores = q @ k.transpose(-2, -1)            # (B, T, S)
    scores = scores / q.size(-1) ** 0.5         # C terms were added up in every score
    weights = scores.softmax(dim=-1)            # one distribution over keys per query
    return weights @ v, weights

--- tests
def test_each_query_spends_one_unit():
    x = torch.randn(2, 4, 8)
    _, w = attend(x, x, x)
    close(w.sum(-1), torch.ones(2, 4), msg='sum over keys')

def test_scale():
    q, k = torch.randn(1, 3, 64), torch.randn(1, 5, 64)
    _, w = attend(q, k, torch.randn(1, 5, 64))
    close(w, (q @ k.transpose(1, 2) / 8).softmax(-1), msg='weights for C=64')

def hidden_values():
    q, k, v = torch.randn(2, 3, 8), torch.randn(2, 6, 8), torch.randn(2, 6, 8)
    close(attend(q, k, v)[0], ref.attend(q, k, v)[0])

--- hints
- Print `weights.sum(1)` and `weights.sum(-1)`. Which of the two should be all ones?
- A score is a sum of how many products? Divide by the square root of that number.

--- why
Rows of the score matrix belong to queries, columns to keys. A query asks "where should I look?", so its row must be a distribution. Normalising columns answers another question: how the queries share one key.

Each score adds $\ax{C}$ products, so its variance grows with $\ax{C}$. The number of keys plays no part in it.

--- walkthrough
`dim=1` is the query axis when there is one batch axis, and the head axis when there are two. `dim=-1` is right in both cases, which is why attention code always counts axes from the end.

--- mistakes
- [index] Writing positive axis numbers in code that later receives a head axis.
- [math] Dividing by the sequence length makes the model change behaviour when the text gets longer.

=== problem depth-scaled-init
title: Initialise a deep residual stack
node: scale.tfm
also: skip.tfm scale.nets
stage: component
load: 2/2
minutes: 9
tags: init math

--- brief
Every block adds two updates to the residual stream, one from attention and one from the feed-forward net. With `L` blocks that makes `2L` additions. GPT-2 keeps their sum tame by shrinking the last layer of every branch.

Write `init_gpt(model, L)`, which changes `model` in place:

- Every `nn.Linear` and `nn.Embedding` weight: normal, mean 0, standard deviation `0.02`.
- Every bias of a `nn.Linear`: zero.
- Then every parameter whose name ends in `proj.weight`: normal with standard deviation $0.02/\sqrt{2L}$.

--- goals
- Turn "variances add" into an initialisation rule
- Walk over modules and named parameters

--- starter
import torch
import torch.nn as nn

def init_gpt(model, L):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

def init_gpt(model, L):
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)
    for name, p in model.named_parameters():
        if name.endswith('proj.weight'):                     # the layers that write to the stream
            nn.init.normal_(p, mean=0.0, std=0.02 / (2 * L) ** 0.5)

--- tests
class Net(nn.Module):
    def __init__(self, L, C=256):
        super().__init__()
        self.emb = nn.Embedding(200, C)
        self.blocks = nn.ModuleList([nn.ModuleDict({'fc': nn.Linear(C, C), 'proj': nn.Linear(C, C)}) for _ in range(L)])
        self.norm = nn.LayerNorm(C)

def test_ordinary_layers():
    m = Net(2); init_gpt(m, 2)
    close(m.emb.weight.std(), 0.02, tol=1e-3, msg='embedding std')
    close(m.blocks[0]['fc'].weight.std(), 0.02, tol=1e-3, msg='linear std')
    close(m.blocks[1]['fc'].bias, torch.zeros(256), msg='bias')

def test_branch_outputs_shrink_with_depth():
    m = Net(8); init_gpt(m, 8)
    got = m.blocks[3]['proj'].weight.std().item()
    true(abs(got - 0.005) < 2e-4, f'With 8 blocks the proj weights should have std 0.005, got {got:.4f}. Count the additions per block.', 'math')

def hidden_norm_is_untouched():
    m = Net(2); init_gpt(m, 2)
    close(m.norm.weight, torch.ones(256), msg='LayerNorm weight')

def hidden_works_without_bias():
    m = nn.Sequential(nn.Linear(4, 4, bias=False)); init_gpt(m, 1)
    true(m[0].weight.std() < 0.06, 'The weight was not initialised.', 'init')

--- hints
- `model.modules()` yields every submodule, including nested ones. Check the type before touching `weight`.
- Do the special case last, or the general rule will overwrite it.
- `for name, p in model.named_parameters(): if name.endswith('proj.weight'): ...`

--- why
Independent updates add their variances. After $2L$ additions of variance $s^2$ the stream has variance about $2L\,s^2$. Choosing

$$s = \frac{s_0}{\sqrt{2L}}$$

makes the total independent of depth. It is the $1/\sqrt{d}$ rule again, applied to a sum over layers instead of a sum over features.

--- walkthrough
Norm layers have a weight too, and theirs must stay at 1. The type check protects them. Working by name for the special case is a convention from GPT-2 code: whoever writes to the stream is called `proj` or `c_proj`.

--- mistakes
- [math] Using $\sqrt{L}$. Each block adds twice.
- [init] Setting the output layers to zero also works, but it is a different recipe: every block then starts as the identity.

--- further
- Stack 64 random blocks and plot the size of the stream with and without the rule.

--- wrong math
import torch
import torch.nn as nn
def init_gpt(model, L):
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)
    for name, p in model.named_parameters():
        if name.endswith('proj.weight'):
            nn.init.normal_(p, std=0.02 / L ** 0.5)

=== problem qk-norm-attention
title: Attention that cannot blow up
node: scale.tfm
also: lookup.tfm embed.math
stage: torch
load: 2/2
minutes: 9
tags: numerics math

--- brief
Dividing by $\sqrt{D}$ assumes that queries and keys have unit variance. During a long run nothing keeps them there, and one oversized query can saturate its softmax. **QK-norm** removes the assumption: it makes scores cosines.

Write `qk_attend(q, k, v, g, causal=False)`:

- Scale every query and every key to length 1 along the last axis.
- Multiply their dot products by the learned scalar `g`. Do **not** divide by $\sqrt{D}$.
- Softmax over keys, blend `v`, return the output.
- A query or key that is exactly zero must not produce `nan`.

Shapes are $(\ldots, \ax{T}, D)$.

--- goals
- Replace a statistical assumption by a guarantee
- Bound the scores between $-g$ and $g$

--- starter
import torch
import torch.nn.functional as F

def qk_attend(q, k, v, g, causal=False):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def qk_attend(q, k, v, g, causal=False):
    q = F.normalize(q, dim=-1)
    k = F.normalize(k, dim=-1)                                # both now have length 1
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=g)

--- tests
def test_size_of_q_and_k_does_not_matter():
    q, k, v = torch.randn(2, 4, 8), torch.randn(2, 4, 8), torch.randn(2, 4, 8)
    true(torch.allclose(qk_attend(100 * q, 0.3 * k, v, 5.0), qk_attend(q, k, v, 5.0), atol=1e-4),
         'Multiplying q by 100 and k by 0.3 changed the output. Scale every vector to length 1 first.', 'math')

def test_values():
    q, k, v = torch.randn(2, 4, 8), torch.randn(2, 6, 8), torch.randn(2, 6, 8)
    s = torch.cosine_similarity(q[:, :, None], k[:, None], dim=-1)
    close(qk_attend(q, k, v, 3.0), (3.0 * s).softmax(-1) @ v, msg='output')

def hidden_causal():
    x = torch.randn(1, 5, 8)
    close(qk_attend(x, x, x, 2.0, causal=True), ref.qk_attend(x, x, x, 2.0, causal=True), msg='causal output')

def hidden_zero_vector():
    x = torch.randn(1, 3, 4); x[0, 1] = 0
    true(torch.isfinite(qk_attend(x, x, x, 4.0)).all(), 'A zero vector produced nan. Guard the division.', 'numerics')

--- hints
- `F.normalize` divides by the length and guards against zero.
- With unit vectors the dot product is a cosine. What is its largest possible value?
- `F.scaled_dot_product_attention` accepts `scale=`, which replaces the default $1/\sqrt{D}$.

--- why
For unit vectors $|q\cdot k| \le 1$, so every score lies in $[-g, g]$. The ratio between the largest and the smallest attention weight is then at most $e^{2g}$, whatever the weights of the network do. The model may still sharpen its attention, but only through the single visible number $g$.

--- walkthrough
Why must $\sqrt{D}$ go? Cosines of random vectors have standard deviation $1/\sqrt{D}$ already. Dividing once more would leave almost uniform attention.

--- mistakes
- [math] Keeping the division by $\sqrt{D}$ after normalising.
- [index] Normalising over the token axis instead of the feature axis.
- [numerics] `q / q.norm(dim=-1, keepdim=True)` turns a zero vector into `nan`.

--- further
- Many recent models use RMSNorm on `q` and `k` and keep the $1/\sqrt{D}$. Show that this fixes $g$ at $\sqrt{D}$ before the learned gain acts.

--- wrong math
import torch
import torch.nn.functional as F
def qk_attend(q, k, v, g, causal=False):
    return F.scaled_dot_product_attention(q * g, k, v, is_causal=causal)
