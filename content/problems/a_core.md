=== problem einsum-four-ways
title: Four sums, one line each
node: mix.math
also: shape.math
stage: component
load: 2/1
minutes: 8
tags: shape index

--- brief
Implement four contractions. Use `torch.einsum` or `@`, but no Python loops.

- `gram(X)`: `X` is $(n, d)$. Return the $(n, n)$ matrix of dot products between rows.
- `bilinear(x, A, y)`: `x` is $(b, m)$, `A` is $(m, n)$, `y` is $(b, n)$. Return $x_b^{\top} A\, y_b$ for every row, shape $(b,)$.
- `trace_of_product(A, B)`: `A` is $(m, n)$, `B` is $(n, m)$. Return the trace of `A @ B` **without** forming `A @ B`.
- `weighted_rows(w, X)`: `w` is $(b, n)$, `X` is $(b, n, d)$. Return the weighted sum of rows, shape $(b, d)$.

--- goals
- Read an operation as "which axes survive?"
- Avoid work by never building an axis you are about to sum away

--- starter
import torch

def gram(X):
    raise NotImplementedError

def bilinear(x, A, y):
    raise NotImplementedError

def trace_of_product(A, B):
    raise NotImplementedError

def weighted_rows(w, X):
    raise NotImplementedError

--- solution
import torch

def gram(X):
    return torch.einsum('id,jd->ij', X, X)

def bilinear(x, A, y):
    return torch.einsum('bm,mn,bn->b', x, A, y)

def trace_of_product(A, B):
    return torch.einsum('mn,nm->', A, B)

def weighted_rows(w, X):
    return torch.einsum('bn,bnd->bd', w, X)

--- tests
def test_gram():
    X = torch.randn(4, 3)
    close(gram(X), X @ X.T)

def test_bilinear():
    x, A, y = torch.randn(5, 2), torch.randn(2, 3), torch.randn(5, 3)
    close(bilinear(x, A, y), torch.stack([x[i] @ A @ y[i] for i in range(5)]))

def test_weighted_rows():
    w, X = torch.rand(2, 4), torch.randn(2, 4, 3)
    close(weighted_rows(w, X), (w[..., None] * X).sum(1))

def hidden_trace():
    A, B = torch.randn(3, 6), torch.randn(6, 3)
    close(trace_of_product(A, B), torch.trace(A @ B))

def hidden_no_big_matrix():
    A, B = torch.randn(3000, 2), torch.randn(2, 3000)
    close(trace_of_product(A, B), (A * B.T).sum(), tol=1e-3)

--- hints
- For each function write the axes of the inputs, then underline the ones named in the output shape. Everything else is summed.
- `trace(AB)` is $\sum_m \sum_n A_{mn} B_{nm}$. Both letters are summed, so nothing follows the arrow.
- `bilinear` needs three inputs in one einsum: `'bm,mn,bn->b'`.

--- why
All four are the same sentence with different letters:

$$\mathrm{tr}(AB) = \sum_{m}\sum_{n} A_{mn} B_{nm}$$

Forming $AB$ costs $m^2 n$ multiplications, and the trace then throws away all but $m$ of the results. Summing directly costs $mn$.

--- walkthrough
`gram` keeps two different row letters, `i` and `j`, although both inputs are the same matrix. `weighted_rows` is attention without the softmax: one weight per row, features kept. `bilinear` keeps `b` everywhere, so it means "do this separately for each example".

--- mistakes
- [shape] Using the same letter for both row axes in `gram` gives only the diagonal.
- [perf] `torch.trace(A @ B)` is correct but builds the full matrix first.

--- faster
`(A * B.T).sum()` reads both matrices once, and is as fast as the einsum here.

--- further
- Time `trace_of_product` against `torch.trace(A @ B)` for `m = 2000` in the Bench.
- Write batch matrix multiplication and the outer product as einsums.

--- wrong shape
import torch
def gram(X): return torch.einsum('id,id->i', X, X)
def bilinear(x, A, y): return torch.einsum('bm,mn,bn->b', x, A, y)
def trace_of_product(A, B): return torch.einsum('mn,nm->', A, B)
def weighted_rows(w, X): return torch.einsum('bn,bnd->bd', w, X)

=== problem causal-attention
title: Causal self-attention from the formula
node: lookup.tfm
also: next.tfm scale.tfm
stage: scratch
load: 3/2
minutes: 15
tags: shape mask numerics

--- brief
Implement scaled dot-product attention.

`attend(q, k, v, causal=False)` takes tensors whose last two axes are $(\ax{T}, \ax{C})$. Any number of axes may come before them. Return `(out, weights)`.

$$\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{\ax{C}}}\right)V$$

When `causal=True`, position $t$ may only look at positions $\le t$. `q` and `k` may have different lengths when `causal=False`.

Do not call `F.scaled_dot_product_attention`.

--- goals
- Turn a formula into tensor code while keeping track of axes
- Mask before the softmax, never after

--- starter
import torch

def attend(q, k, v, causal=False):
    # scores: one row per query position, one column per key position
    raise NotImplementedError

--- solution
import torch

def attend(q, k, v, causal=False):
    C = q.size(-1)
    scores = q @ k.transpose(-2, -1) / C ** 0.5              # (..., T, S)
    if causal:
        T, S = scores.shape[-2:]
        future = torch.ones(T, S, dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(future, float('-inf'))
    weights = scores.softmax(dim=-1)                         # each row sums to 1
    return weights @ v, weights

--- tests
def test_shapes():
    out, w = attend(torch.randn(2, 5, 8), torch.randn(2, 7, 8), torch.randn(2, 7, 8))
    shape(out, (2, 5, 8), 'output')
    shape(w, (2, 5, 7), 'weights')

def test_values():
    q, k, v = torch.randn(2, 4, 8), torch.randn(2, 4, 8), torch.randn(2, 4, 8)
    out, w = attend(q, k, v)
    a, b = ref.attend(q, k, v)
    close(w, b, msg='weights')
    close(out, a, msg='output')

def test_causal_rows_sum_to_one():
    x = torch.randn(1, 6, 8)
    _, w = attend(x, x, x, causal=True)
    close(w.sum(-1), torch.ones(1, 6), msg='each row of weights')
    true(w.triu(1).abs().sum() == 0, 'Some weight lands on a future position.', 'mask')

def hidden_future_cannot_leak():
    x = torch.randn(1, 6, 8)
    y = x.clone()
    y[:, 4:] += 10
    a, _ = attend(x, x, x, causal=True)
    b, _ = attend(y, y, y, causal=True)
    true(torch.allclose(a[:, :4], b[:, :4], atol=1e-5), 'Changing later tokens changed earlier outputs.', 'mask')

def hidden_extra_axes():
    x = torch.randn(2, 3, 5, 4)
    out, _ = attend(x, x, x, causal=True)
    close(out, ref.attend(x, x, x, causal=True)[0])

--- hints
- Which axis do queries and keys share? That is the one the matrix product must sum over.
- `k.transpose(-2, -1)` swaps only the last two axes and leaves batch and head axes alone.
- `torch.ones(T, T).triu(1)` marks the future. Fill those scores with `-inf` and then take the softmax.

--- why
Softmax divides by the sum over a row. If you zero the future *after* the softmax, the future has already taken part in that sum, so the row adds up to less than 1. Setting scores to $-\infty$ makes $e^{-\infty} = 0$ before anything is added.

If the entries of $q$ and $k$ have variance 1, then $q\cdot k$ has variance $\ax{C}$. Dividing by $\sqrt{\ax{C}}$ brings the variance back to 1.

--- walkthrough
`(..., T, C) @ (..., C, S)` gives `(..., T, S)`. The mask is built once for the last two axes and broadcasts over the rest. `dim=-1` normalises over key positions, because each query spreads one unit of attention over the keys.

--- mistakes
- [mask] `triu(0)` also hides the current position, so the first row is all `-inf` and turns into `nan`.
- [shape] `k.T` or `k.transpose(0, 1)` touches the batch axis.
- [math] Dividing by the sequence length instead of the feature size.

--- faster
`F.scaled_dot_product_attention` fuses these steps and never stores the full weight matrix on a GPU. You lose the ability to look at the weights.

--- further
- Count the scores computed for T = 1000 and then for T = 100000.
- Replace the softmax by a plain average over the past and train it. How much does content matter?

--- wrong mask
import torch
def attend(q, k, v, causal=False):
    w = (q @ k.transpose(-2, -1) / q.size(-1) ** 0.5).softmax(-1)
    return w @ v, w

--- wrong math
import torch
def attend(q, k, v, causal=False):
    s = q @ k.transpose(-2, -1) / q.size(-1) ** 0.5
    if causal:
        s = s.masked_fill(torch.ones(s.shape[-2:]).triu(1).bool(), float('-inf'))
    w = s.softmax(-1)
    return 2 * (w @ v), w

=== problem lora-linear
title: Wrap a linear layer in LoRA
node: rank.llm
also: mix.nets compose.torch
stage: component
load: 3/3
minutes: 18
tags: init grad shape
paper: paper-lora

--- brief
Build `LoRALinear(base, r, alpha)` around an existing `nn.Linear`.

$$y = W x + b + \frac{\alpha}{r}\, B A x$$

- `A` is $(r, d_{in})$ with small random values. `B` is $(d_{out}, r)$ and starts at **zero**.
- The base weight and bias are frozen. Only `A` and `B` train.
- `merge()` returns a plain `nn.Linear` that computes the same function.

--- goals
- Express a low-rank correction as two small matrices
- Freeze parameters properly and check that they stay frozen
- Fold the correction back into the weight

--- starter
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base = base
        # freeze the base, then create self.A and self.B

    def forward(self, x):
        raise NotImplementedError

    def merge(self):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

    @torch.no_grad()
    def merge(self):
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        out.weight.copy_(self.base.weight + self.scale * self.B @ self.A)
        if self.base.bias is not None:
            out.bias.copy_(self.base.bias)
        return out

--- tests
def test_starts_as_the_base():
    base = nn.Linear(6, 5)
    x = torch.randn(3, 6)
    close(LoRALinear(base, r=2, alpha=4)(x), base(x), msg='before training')

def test_only_a_and_b_train():
    m = LoRALinear(nn.Linear(6, 5), r=2)
    names = sorted(n for n, p in m.named_parameters() if p.requires_grad)
    eq(names, ['A', 'B'], 'trainable parameters')
    shape(m.A, (2, 6), 'A')
    shape(m.B, (5, 2), 'B')

def test_scaling():
    base = nn.Linear(6, 5)
    m = LoRALinear(base, r=2, alpha=6)
    with torch.no_grad():
        m.A.copy_(torch.randn(2, 6)); m.B.copy_(torch.randn(5, 2))
    x = torch.randn(3, 6)
    close(m(x) - base(x), x @ (m.B @ m.A).T * 3, msg='the correction')

def hidden_merge():
    m = LoRALinear(nn.Linear(6, 5, bias=False), r=2, alpha=6)
    with torch.no_grad():
        m.B.copy_(torch.randn(5, 2))
    x = torch.randn(4, 6)
    plain = m.merge()
    true(type(plain) is nn.Linear, 'merge() should return a plain nn.Linear.', 'api')
    close(plain(x), m(x), msg='after merging')

def hidden_learns():
    m = LoRALinear(nn.Linear(6, 5), r=2, alpha=4)
    m(torch.randn(8, 6)).pow(2).sum().backward()
    true(m.B.grad.abs().sum() > 0, 'B receives no gradient. Is A zero as well?', 'grad')

--- hints
- `p.requires_grad_(False)` for every parameter of the base.
- `x` has its features last, so $BAx$ for a column vector becomes `x @ A.T @ B.T` for a batch of rows.
- `nn.Linear.weight` has shape `(out, in)`, which is exactly the shape of `B @ A`.

--- why
$BA$ has rank at most $r$ but costs only $r(d_{in} + d_{out})$ numbers. For a $4096 \times 4096$ weight and $r = 8$, that is 65 536 trained values instead of 16.8 million.

Why is $B$ zero and $A$ random? With $B = 0$ the model starts out unchanged. The gradient of $B$ is proportional to $Ax$, so $A$ must not be zero, or neither matrix would ever move.

--- walkthrough
Order matters for cost: `(x @ A.T) @ B.T` goes through the narrow $r$-dimensional bottleneck. `x @ (B @ A).T` gives the same answer, but builds the full matrix each time. `merge` copies into a fresh layer under `no_grad`, so inference pays nothing for the adapter.

--- mistakes
- [init] Setting both `A` and `B` to zero. Both gradients are then zero, and training never starts.
- [math] Forgetting the factor $\alpha / r$, which keeps the update size steady when you change $r$.
- [grad] Freezing the base by calling it under `no_grad`. That also blocks gradients to earlier layers.

--- faster
Merge before serving. While training, keep the two small products.

--- further
- Train the adapter and look at the singular values of `B @ A`.
- Try `r = 1` on the digits data. How much accuracy do you lose?

--- wrong grad
import torch
import torch.nn as nn
class LoRALinear(nn.Module):
    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base = base
        for p in base.parameters(): p.requires_grad_(False)
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)
    @torch.no_grad()
    def merge(self):
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        out.weight.copy_(self.base.weight + self.scale * self.B @ self.A)
        return out
