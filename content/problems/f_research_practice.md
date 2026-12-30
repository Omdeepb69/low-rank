=== problem matched-budget
title: Is it better, or only bigger?
node: surprise.research
also: measure.research
stage: component
load: 3/2
minutes: 14
tags: logic math concept

--- brief
A paper's table shows the new method in bold. Before you believe the bold number, compare at an **equal budget**.

A row is `(params, error)`. Lower error is better.

- `pareto(rows)`: indices of rows that no other row beats, in increasing order of `params`. Row `a` beats row `b` if it is at most as large **and** at most as wrong, and strictly better in at least one of the two.
- `matched_gain(baseline, new)`: `baseline` is a list of rows, `new` one row. Estimate the error of the baseline **at the size of `new`** by linear interpolation in $\log(\mathrm{params})$ between its two neighbours. Return baseline error minus new error, so a positive number is a real gain. If `new` lies outside the range of the baseline, return `None`: there is no fair comparison.

Baseline rows may arrive in any order and have distinct sizes.

--- goals
- Find the comparison a table does not print
- Refuse to answer when the evidence is missing

--- starter
import math

def pareto(rows):
    raise NotImplementedError

def matched_gain(baseline, new):
    raise NotImplementedError

--- solution
import math

def pareto(rows):
    def beats(a, b):
        return a[0] <= b[0] and a[1] <= b[1] and a != b
    keep = [i for i, r in enumerate(rows) if not any(beats(q, r) for q in rows)]
    return sorted(keep, key=lambda i: rows[i][0])

def matched_gain(baseline, new):
    rows = sorted(baseline)
    size, error = new
    if not rows[0][0] <= size <= rows[-1][0]:
        return None
    for (p0, e0), (p1, e1) in zip(rows, rows[1:]):
        if p0 <= size <= p1:
            w = (math.log(size) - math.log(p0)) / (math.log(p1) - math.log(p0))
            return e0 + w * (e1 - e0) - error
    return rows[0][1] - error                     # a baseline with a single row of the same size

--- tests
import torch

BASE = [(1e6, 10.0), (4e6, 8.0), (16e6, 7.0)]

def test_pareto():
    eq(pareto([(1, 9.0), (2, 9.5), (3, 7.0), (3, 8.0)]), [0, 2], 'rows on the front')

def test_real_gain():
    close(matched_gain(BASE, (2e6, 8.5)), 0.5, msg='at 2M the baseline should reach 9.0')

def test_only_bigger():
    close(matched_gain(BASE, (8e6, 7.5)), 0.0, msg='it beats the 4M baseline, and exactly matches the trend')

def hidden_any_order():
    close(matched_gain(BASE[::-1], (4e6, 7.0)), 1.0, msg='rows in another order')

def hidden_no_fair_comparison():
    eq(matched_gain(BASE, (64e6, 6.0)), None, 'four times larger than any baseline')

def hidden_pareto_ties():
    eq(pareto([(5, 1.0), (1, 5.0), (3, 3.0), (3, 3.0)]), [1, 2, 3, 0], 'identical rows do not beat each other')

--- hints
- Sort the baseline by size and find the two rows around the new one.
- The position between them is measured in logs: `(log s - log p0) / (log p1 - log p0)`.
- `a != b` covers "strictly better in at least one", once both `<=` hold.

--- why
Error usually falls along a smooth curve in $\log(\mathrm{params})$. Doubling the size therefore buys about the same improvement everywhere, with no new idea at all. The new idea is worth only the distance to that curve:

$$\Delta = \hat{e}_{\mathrm{base}}(s_{\mathrm{new}}) - e_{\mathrm{new}}$$

--- walkthrough
In `test_only_bigger` the new method beats the best smaller baseline by half a point, and a table would print it in bold. At equal size the gain is zero. The same check works with FLOPs, tokens or tuning runs as the budget.

--- mistakes
- [math] Interpolating in `params` instead of its logarithm. Between 4M and 16M that puts the middle at 10M instead of 8M.
- [concept] Extrapolating beyond the largest baseline and calling it a gain.

--- further
- Which budgets do papers fail to match most often? Think of pretraining data and of the number of tuning runs.

--- wrong logic
def pareto(rows):
    best = min(r[1] for r in rows)
    return [i for i, r in enumerate(rows) if r[1] == best]
def matched_gain(baseline, new):
    return min(e for p, e in baseline if p <= new[0]) - new[1]

=== problem annotate-equations
title: Four equations from four papers
node: shape.research
also: mix.math
stage: complete
load: 3/2
minutes: 14
tags: shape math

--- brief
Complete four functions, each one line from a paper. Write the axes under every symbol first. The rest is typing.

- `bilinear_score`: $s_{ij} = q_i^{\top} W k_j$ for each batch. `q` $(\ax{B}, \ax{T}, Q)$, `W` $(Q, K)$, `k` $(\ax{B}, S, K)$, result $(\ax{B}, \ax{T}, S)$.
- `film`: $\gamma(z)\odot x + \beta(z)$ with one scale and one shift **per channel**. `x` $(\ax{B}, \ax{C}, h, w)$, `g` and `b` $(\ax{B}, \ax{C})$.
- `squeeze_excite`: average each channel over space, $u_c = \frac{1}{hw}\sum_{ij} x_{cij}$, then $a = \sigma(W_2\,\mathrm{relu}(W_1 u))$, then scale channel $c$ of `x` by $a_c$. `W1` $(R, \ax{C})$, `W2` $(\ax{C}, R)$.
- `nce_logits`: $\ell_{ij} = \frac{u_i\cdot v_j}{\|u_i\|\,\|v_j\|\,\tau}$. `u`, `v` $(\ax{B}, D)$, result $(\ax{B}, \ax{B})$.

--- goals
- Read an index as an axis, and a missing index as a sum
- Notice where a formula hides broadcasting

--- starter
import torch
import torch.nn.functional as F

def bilinear_score(q, W, k):
    return torch.einsum('___', q, W, k)

def film(x, g, b):
    return ___ * x + ___

def squeeze_excite(x, W1, W2):
    u = x.mean(dim=___)
    a = torch.sigmoid(F.relu(___) @ ___)
    return x * ___

def nce_logits(u, v, tau):
    u, v = F.normalize(u, dim=___), F.normalize(v, dim=___)
    return ___

--- solution
import torch
import torch.nn.functional as F

def bilinear_score(q, W, k):
    return torch.einsum('btq,qk,bsk->bts', q, W, k)

def film(x, g, b):
    return g[:, :, None, None] * x + b[:, :, None, None]     # (B, C, 1, 1) stretches over h, w

def squeeze_excite(x, W1, W2):
    u = x.mean(dim=(2, 3))                                   # (B, C)
    a = torch.sigmoid(F.relu(u @ W1.T) @ W2.T)               # (B, C) -> (B, R) -> (B, C)
    return x * a[:, :, None, None]

def nce_logits(u, v, tau):
    u, v = F.normalize(u, dim=1), F.normalize(v, dim=1)
    return u @ v.T / tau

--- tests
def test_bilinear():
    q, W, k = torch.randn(2, 3, 4), torch.randn(4, 5), torch.randn(2, 6, 5)
    close(bilinear_score(q, W, k), q @ W @ k.transpose(1, 2), msg='bilinear score')

def test_film():
    x, g, b = torch.randn(3, 3, 3, 3), torch.randn(3, 3), torch.randn(3, 3)
    close(film(x, g, b), ref.film(x, g, b), msg='FiLM')

def test_squeeze_excite():
    x, W1, W2 = torch.randn(2, 6, 4, 5), torch.randn(3, 6), torch.randn(6, 3)
    close(squeeze_excite(x, W1, W2), ref.squeeze_excite(x, W1, W2), msg='squeeze and excite')

def hidden_nce():
    u, v = torch.randn(5, 8) * 3, torch.randn(5, 8)
    got = nce_logits(u, v, 0.1)
    shape(got, (5, 5), 'logits')
    close(got, ref.nce_logits(u, v, 0.1), msg='logits')

def hidden_film_uses_channels():
    x = torch.ones(2, 3, 4, 4)
    g = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    close(film(x, g, torch.zeros(2, 3))[:, :, 0, 0], g, msg='one scale per example and channel')

--- hints
- A formula for a column vector, $Wu$, becomes `u @ W.T` for a batch of rows.
- $\gamma$ has no indices for space. That means: the same value everywhere, so give it two axes of size 1.
- In `nce_logits` the sum runs over the features, and the norm too.

--- why
Papers write equations for one example, one position, one pixel. Code runs them for all. The translation is always the same: name each index, decide for each one whether it survives, is summed, or is missing and must broadcast.

$$\ell_{\ax{B}\ax{B}'} = \frac{1}{\tau}\sum_{D} \hat{u}_{\ax{B}D}\,\hat{v}_{\ax{B}'D}$$

--- walkthrough
The FiLM test uses size 3 for every axis on purpose. With `g * x` the shapes would fit by accident, and the scale would run along the height and width. Test with distinct sizes in your own work, or you will not see this error.

--- mistakes
- [shape] `g * x` with trailing alignment: $(\ax{B}, \ax{C})$ lands on $(h, w)$.
- [math] Normalising over the batch axis in `nce_logits`.

--- further
- Take the equation you found hardest this week and write only its index table. How far does that get you?

--- wrong shape
import torch
import torch.nn.functional as F
def bilinear_score(q, W, k): return torch.einsum('btq,qk,bsk->bst', q, W, k)
def film(x, g, b): return g * x + b
def squeeze_excite(x, W1, W2):
    a = torch.sigmoid(F.relu(x.mean((2, 3)) @ W1.T) @ W2.T)
    return x * a
def nce_logits(u, v, tau): return F.normalize(u, dim=0) @ F.normalize(v, dim=0).T / tau

=== problem gated-linear-attention
title: Blind: a decaying memory with a gate
node: shape.research
also: trade.tfm gate.nets
stage: blind
load: 4/3
minutes: 25
tags: shape mask math

--- brief
You get the equations of a sequence layer and nothing else. Implement `layer(x, Wq, Wk, Wv, Wg, gamma)`.

$$q, k = \phi(xW_q),\ \phi(xW_k) \qquad v = xW_v \qquad \phi(z) = \mathrm{elu}(z) + 1$$

$$S_t = \gamma\,S_{t-1} + k_t^{\top} v_t \qquad z_t = \gamma\,z_{t-1} + k_t$$

$$y_t = \sigma(x_t W_g)\ \odot\ \frac{q_t\,S_t}{q_t\, z_t^{\top}}$$

Legend:

- $x$ is $(\ax{B}, \ax{T}, \ax{C})$, and $x_t$, $q_t$, $k_t$, $v_t$ are **row** vectors.
- $W_q, W_k$ are $(\ax{C}, F)$, $W_v, W_g$ are $(\ax{C}, D)$.
- $S_0 = 0$ and $z_0 = 0$. The first token has $t = 1$.
- $\gamma$ is a number in $(0, 1]$. The output is $(\ax{B}, \ax{T}, D)$.

--- goals
- Go from symbols to shapes to code without a figure or a repository
- Check your own work with properties the equations promise

--- starter
import torch
import torch.nn.functional as F

def layer(x, Wq, Wk, Wv, Wg, gamma):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def layer(x, Wq, Wk, Wv, Wg, gamma):
    q, k = F.elu(x @ Wq) + 1, F.elu(x @ Wk) + 1          # (B, T, F), all positive
    v, g = x @ Wv, torch.sigmoid(x @ Wg)                 # (B, T, D)
    B, T, D = v.shape
    S = x.new_zeros(B, k.size(-1), D)                    # (B, F, D): what was stored, by feature
    z = x.new_zeros(B, k.size(-1))                       # (B, F): how much was stored
    out = []
    for t in range(T):
        S = gamma * S + k[:, t, :, None] * v[:, t, None, :]
        z = gamma * z + k[:, t]
        num = torch.einsum('bf,bfd->bd', q[:, t], S)
        den = (q[:, t] * z).sum(-1, keepdim=True)
        out.append(g[:, t] * num / den)
    return torch.stack(out, dim=1)

--- tests
def setup(C=5, Fe=7, D=3):
    return [torch.randn(C, Fe), torch.randn(C, Fe), torch.randn(C, D), torch.randn(C, D)]

def test_shape_and_values():
    W, x = setup(), torch.randn(2, 6, 5)
    y = layer(x, *W, 0.9)
    shape(y, (2, 6, 3), 'output')
    close(y, ref.layer(x, *W, 0.9), msg='output')

def test_first_token_sees_itself():
    W, x = setup(), torch.randn(2, 1, 5)
    close(layer(x, *W, 0.5), torch.sigmoid(x @ W[3]) * (x @ W[2]), msg='with one token the average is that token')

def hidden_causal():
    W, x = setup(), torch.randn(2, 6, 5)
    y = x.clone(); y[:, 4:] += 3
    true(torch.allclose(layer(x, *W, 0.9)[:, :4], layer(y, *W, 0.9)[:, :4], atol=1e-5), 'A later token changed an earlier output.', 'mask')

def hidden_equals_explicit_weights():
    W, x = setup(), torch.randn(1, 5, 5)
    q, k = F.elu(x @ W[0]) + 1, F.elu(x @ W[1]) + 1
    age = torch.arange(5)[:, None] - torch.arange(5)[None, :]
    A = (q @ k.transpose(1, 2)) * (0.8 ** age.clamp(min=0).float()) * (age >= 0)
    A = A / A.sum(-1, keepdim=True)
    close(layer(x, *W, 0.8), torch.sigmoid(x @ W[3]) * (A @ (x @ W[2])), msg='against the full weight matrix')

--- hints
- Write the shape under each symbol. $k_t^{\top}v_t$ is a column times a row, so $S_t$ is $(F, D)$ for each batch.
- $q_t z_t^{\top}$ is a single number per example. It divides all $D$ outputs.
- Two states, one loop over time, then stack.

--- why
Unroll the recurrence and the layer turns out to be attention with a decay:

$$y_t = \sigma(\cdot)\odot\frac{\sum_{s\le t}\gamma^{t-s}\,(q_t\cdot k_s)\,v_s}{\sum_{s\le t}\gamma^{t-s}\,(q_t\cdot k_s)}$$

The softmax is gone, so the sum over the past can be stored in $S$, whose size does not depend on $\ax{T}$. That is the whole trick of linear attention.

--- walkthrough
The best tests come from the equations. With one token the fraction must be exactly $v_1$, whatever the weights are. If all values are equal, the output must be that value times the gate. Such properties need no reference implementation, which you will not have when you reproduce a paper.

--- mistakes
- [shape] Building $v_t^{\top}k_t$ instead of $k_t^{\top}v_t$. It only shows if $F \ne D$.
- [math] Forgetting that $z$ decays as well. The weights then no longer add up to 1.

--- faster
For $\gamma = 1$ both states are cumulative sums over time and `torch.cumsum` replaces the loop.

--- further
- Use $\gamma$ close to 1 and close to 0. Which familiar layers do you approach?

--- wrong math
import torch
import torch.nn.functional as F
def layer(x, Wq, Wk, Wv, Wg, gamma):
    q, k = F.elu(x @ Wq) + 1, F.elu(x @ Wk) + 1
    v, g = x @ Wv, torch.sigmoid(x @ Wg)
    S = torch.einsum('btf,btd->btfd', k, v).cumsum(1); z = k.cumsum(1)
    y = torch.einsum('btf,btfd->btd', q, S) / (q * z).sum(-1, keepdim=True)
    return 2 * y * g

=== problem paper-to-modules
title: From a methods section to a module tree
node: compose.research
also: compose.tfm compose.torch
stage: combine
load: 4/4
minutes: 28
tags: api shape init math

--- brief
Implement the model from this methods section.

*"We use a decoder with parallel blocks. In each block one RMSNorm feeds both branches, $y = x + \mathrm{Attn}(\mathrm{N}(x)) + \mathrm{MLP}(\mathrm{N}(x))$. Queries and keys are normalised per head with RMSNorm before the scaled dot product. The feed-forward branch is a SwiGLU, $W_3(\mathrm{SiLU}(W_1x)\odot W_2x)$, whose hidden width is $\frac{8}{3}\ax{C}$, rounded up to a multiple of 16. No layer has a bias. Embedding and output matrix are shared."*

Classes and attribute names:

- `Block(C, H)`: `norm`, `qkv`, `proj`, `qnorm`, `knorm`, `w1`, `w2`, `w3`. `qkv` gives queries, keys and values concatenated in this order.
- `Model(V, C, H, L)`: `emb`, `blocks` (`nn.ModuleList`), `norm`. `forward(ids)` maps $(\ax{B}, \ax{T})$ to logits $(\ax{B}, \ax{T}, \ax{V})$. A final RMSNorm comes before the output matrix.

Attention is causal. There are no positional encodings in this exercise. Use `nn.RMSNorm(size)`.

--- goals
- Decide names, shapes and parameter counts before you write `forward`
- Find the sentences in a paper that change the code

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError

class Model(nn.Module):
    def __init__(self, V, C, H, L):
        super().__init__()
        raise NotImplementedError

    def forward(self, ids):
        raise NotImplementedError

--- solution
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H, D = H, C // H
        hidden = 16 * math.ceil(8 * C / 48)                        # 8/3 C, up to a multiple of 16
        self.norm = nn.RMSNorm(C)
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.proj = nn.Linear(C, C, bias=False)
        self.qnorm, self.knorm = nn.RMSNorm(D), nn.RMSNorm(D)      # per head: the last axis has D features
        self.w1 = nn.Linear(C, hidden, bias=False)
        self.w2 = nn.Linear(C, hidden, bias=False)
        self.w3 = nn.Linear(hidden, C, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        n = self.norm(x)                                           # one norm, two readers
        q, k, v = (t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(n).chunk(3, -1))
        a = F.scaled_dot_product_attention(self.qnorm(q), self.knorm(k), v, is_causal=True)
        a = self.proj(a.transpose(1, 2).reshape(B, T, C))
        return x + a + self.w3(F.silu(self.w1(n)) * self.w2(n))

class Model(nn.Module):
    def __init__(self, V, C, H, L):
        super().__init__()
        self.emb = nn.Embedding(V, C)
        self.blocks = nn.ModuleList([Block(C, H) for _ in range(L)])
        self.norm = nn.RMSNorm(C)

    def forward(self, ids):
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x)
        return self.norm(x) @ self.emb.weight.T

--- tests
def names(m):
    return sorted((n, tuple(p.shape)) for n, p in m.named_parameters())

def test_block_parameters():
    got, want = names(Block(48, 4)), names(ref.Block(48, 4))
    eq([n for n, _ in got], [n for n, _ in want], 'parameter names of a block')
    eq(got, want, 'names and shapes')

def test_forward():
    m = Model(20, 48, 4, 2)
    shape(m(torch.randint(0, 20, (3, 7))), (3, 7, 20), 'logits')

def hidden_same_numbers():
    m, r = Model(20, 48, 4, 2), ref.Model(20, 48, 4, 2)
    r.load_state_dict(m.state_dict())
    ids = torch.randint(0, 20, (2, 7))
    b, rb, x = m.blocks[0], r.blocks[0], torch.randn(2, 5, 48)
    close(b(x), rb(x), msg='one block with the same weights')
    close(m(ids), r(ids), tol=1e-3, msg='the whole model with the same weights')

def hidden_total_count():
    m = Model(100, 64, 4, 3)
    eq(sum(p.numel() for p in m.parameters()), 6400 + 3 * (4 * 64 * 64 + 3 * 64 * 176 + 64 + 32) + 64, 'number of parameters')

def hidden_causal():
    m, ids = Model(20, 48, 4, 2), torch.randint(0, 20, (1, 8))
    jds = ids.clone(); jds[0, 6] = (ids[0, 6] + 1) % 20
    true(torch.allclose(m(ids)[:, :6], m(jds)[:, :6], atol=1e-5), 'A later token changed earlier logits.', 'mask')

--- hints
- Count first: per block $4\ax{C}^2$ for attention, 3 matrices of $\ax{C}\times \mathrm{hidden}$, one norm of size $\ax{C}$ and two of size $\ax{C}/\ax{H}$.
- Rounding up to a multiple of 16: `16 * math.ceil(8 * C / 48)`. For C = 64 the width is 176.
- "Shared" means there is no second matrix. The logits are `x @ self.emb.weight.T`.
- Normalise queries and keys after the split into heads, when the last axis has size $\ax{C}/\ax{H}$.

--- why
Three details in the text decide the numbers: *one* norm feeds both branches, the norm of queries and keys is *per head*, and the output matrix is *shared*. Normalising bounds the scores: with unit gains each query and key has length $\sqrt{D}$, so

$$\left|\frac{q\cdot k}{\sqrt{D}}\right| \le \sqrt{D}$$

which keeps the softmax from saturating as the weights grow.

--- walkthrough
Work from the outside in: module names, then shapes, then a count you can compare with the paper's table, and `forward` last. In a real reproduction the parameter count is the first number that must match exactly. If it is off by a few thousand, look for biases and norms, and if it is off by $\ax{V}\ax{C}$, look at weight tying.

--- mistakes
- [shape] Applying `qnorm` before the split, on $\ax{C}$ features.
- [math] Rounding down, or to the nearest multiple.
- [api] Creating an output layer although the text says that the matrix is shared.

--- further
- In a sequential block the feed-forward part sees the output of attention. Here it does not. What does the parallel form gain on a GPU? Think of fused projections.

=== problem paired-seeds
title: Is the difference real?
node: measure.research
also: hold.math
stage: component
load: 3/2
minutes: 14
tags: math concept

--- brief
You trained a baseline and a variant with the same $n$ seeds. `a[i]` and `b[i]` are the scores with seed `i`, as float tensors.

- `paired(a, b)`: return `(mean, half)`, the mean of $d_i = b_i - a_i$ and the half-width of its 95% confidence interval:

$$\mathrm{half} = t_{n-1}\cdot\frac{s_d}{\sqrt{n}}$$

  $s_d$ is the sample standard deviation (divide by $n - 1$).
- `unpaired(a, b)`: the same, but ignore which scores share a seed. Use $\sqrt{s_a^2/n + s_b^2/n}$ as the standard error and $2(n-1)$ degrees of freedom.
- `verdict(mean, half)`: `'better'` if the whole interval lies above 0, `'worse'` if it lies below, `'unclear'` otherwise.

`T95[df]` in the starter holds the critical values.

--- goals
- Put an interval on every comparison
- See what sharing seeds buys for free

--- starter
import torch

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       12: 2.179, 14: 2.145, 16: 2.120, 18: 2.101}

def paired(a, b):
    raise NotImplementedError

def unpaired(a, b):
    raise NotImplementedError

def verdict(mean, half):
    raise NotImplementedError

--- solution
import torch

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       12: 2.179, 14: 2.145, 16: 2.120, 18: 2.101}

def paired(a, b):
    d, n = b - a, len(a)
    return d.mean().item(), T95[n - 1] * d.std().item() / n ** 0.5

def unpaired(a, b):
    n = len(a)
    se = (a.var() / n + b.var() / n).sqrt().item()
    return (b.mean() - a.mean()).item(), T95[2 * (n - 1)] * se

def verdict(mean, half):
    if mean - half > 0:
        return 'better'
    return 'worse' if mean + half < 0 else 'unclear'

--- tests
A = torch.tensor([0.80, 0.84, 0.76, 0.88, 0.82])
B = torch.tensor([0.81, 0.86, 0.77, 0.90, 0.83])

def test_paired():
    m, h = paired(A, B)
    close(m, 0.014, msg='mean difference')
    close(h * 100, 2.776 * 0.547723 / 5 ** 0.5, tol=1e-3, msg='half-width in points')

def test_verdict():
    eq(verdict(0.02, 0.01), 'better'); eq(verdict(-0.02, 0.01), 'worse'); eq(verdict(0.01, 0.02), 'unclear')

def hidden_unpaired():
    m, h = unpaired(A, B)
    r = ref.unpaired(A, B)
    close(m, r[0], msg='mean difference'); close(h, r[1], msg='half-width without pairing')
    eq((verdict(*paired(A, B)), verdict(*unpaired(A, B))), ('better', 'unclear'), 'verdicts with and without pairing')

def hidden_noise_is_unclear():
    a = torch.randn(8); b = torch.randn(8)
    m, h = paired(a, b); r = ref.paired(a, b)
    close(torch.tensor([m, h]), torch.tensor(list(r)), msg='random scores')

--- hints
- Subtract first, then treat the differences as one list of numbers.
- `Tensor.std()` already divides by $n - 1$.
- With $n$ pairs you have $n - 1$ degrees of freedom, and without pairing $2(n-1)$.

--- why
$$\mathrm{Var}(b - a) = \mathrm{Var}(a) + \mathrm{Var}(b) - 2\,\mathrm{Cov}(a, b)$$

A lucky initialisation or an easy batch order helps both methods, so their scores move together. The covariance is positive and subtracts noise that has nothing to do with your question.

--- walkthrough
In the example every seed improves by one or two points, while the seeds themselves spread over twelve. The paired interval sees the first number, the unpaired one is buried under the second. Pairing helps only if the seed controls something the two methods share, such as data order or the initial weights of common layers.

--- mistakes
- [math] Reporting the standard deviation as if it were the uncertainty of the mean. It lacks $1/\sqrt{n}$.
- [concept] Using 1.96 with three seeds. The right factor is 4.3.

--- further
- With 20 comparisons at 95%, how many look "better" by chance alone? What should an ablation table with 20 rows do about it?

--- wrong logic
import torch
def paired(a, b):
    d = b - a
    return d.mean().item(), 2.776 * d.std().item()
def unpaired(a, b): return paired(a, b)
def verdict(mean, half): return 'better' if mean > 0 else 'worse'

=== problem ablation-runner
title: A runner that keeps ablations honest
node: measure.research
also: hold.research
stage: scratch
load: 3/3
minutes: 18
tags: logic concept

--- brief
Write the small tool that every experiment section needs.

`ablate(train, base, changes, seeds)`:

- `train(seed, **config)` returns one score, higher is better.
- `base` is a dictionary, the full method.
- `changes` maps a name to a dictionary with the settings to change, for example `{'no warmup': {'warmup': 0}}`. Apply **one change at a time** to a fresh copy of `base`.
- Every configuration runs with the same seeds. Run the base **once** per seed.
- Return a list of rows `(name, mean, delta, half)`. The first row is `('base', mean, 0.0, 0.0)`. Then come the changes, sorted by `delta`, the most harmful first.
- `delta` is the mean of the paired differences `changed - base`. `half` is `2 * sd / sqrt(n)` of these differences, with the sample standard deviation.
- An unknown key in a change must raise a `KeyError` **before** any training: a typo would otherwise silently run the base again.

--- goals
- Change one thing, repeat with seeds, report a spread
- Make the two classic mistakes impossible

--- starter
import math

def ablate(train, base, changes, seeds):
    raise NotImplementedError

--- solution
import math

def ablate(train, base, changes, seeds):
    for name, change in changes.items():
        for key in change:
            if key not in base:
                raise KeyError('%s: %r is not a setting of the base' % (name, key))
    n = len(seeds)
    reference = [train(s, **base) for s in seeds]
    rows = []
    for name, change in changes.items():
        config = {**base, **change}                                   # a fresh copy each time
        d = [train(s, **config) - r for s, r in zip(seeds, reference)]
        mean = sum(d) / n
        sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
        rows.append((name, sum(reference) / n + mean, mean, 2 * sd / math.sqrt(n)))
    return [('base', sum(reference) / n, 0.0, 0.0)] + sorted(rows, key=lambda r: r[2])

--- tests
import torch

def fake(log):
    def train(seed, lr=1, warmup=1, clip=1):
        log.append((seed, lr, warmup, clip))
        return 10 * seed + 5 * warmup + 2 * clip * (1 + 0.1 * seed) - abs(lr - 1)
    return train

BASE = dict(lr=1, warmup=1, clip=1)
CHANGES = {'no clip': {'clip': 0}, 'no warmup': {'warmup': 0}, 'high lr': {'lr': 2}}

def test_order_and_deltas():
    rows = ablate(fake([]), BASE, CHANGES, [0, 1, 2])
    eq([r[0] for r in rows], ['base', 'no warmup', 'no clip', 'high lr'], 'names, most harmful first')
    close([r[2] for r in rows], [0., -5., -2.2, -1.], msg='deltas')

def test_one_change_at_a_time():
    log = []
    ablate(fake(log), BASE, CHANGES, [0, 1])
    true(all(sum(v != 1 for v in c[1:]) <= 1 for c in log), 'A run changed more than one setting. Start from a fresh copy of the base.', 'logic')
    eq(BASE, dict(lr=1, warmup=1, clip=1), 'the base configuration after the call')

def hidden_number_of_runs():
    log = []
    ablate(fake(log), BASE, CHANGES, [3, 4, 5])
    eq(len(log), 12, 'training runs for 3 changes and 3 seeds')

def hidden_spread_is_paired():
    rows = {r[0]: r for r in ablate(fake([]), BASE, CHANGES, [0, 1, 2])}
    close(rows['no warmup'][3], 0.0, msg='spread of a change that always costs 5')
    close(rows['no clip'][3], 2 * 0.2 / 3 ** 0.5, msg='spread of a change that depends on the seed')

def hidden_typo():
    log = []
    raises(lambda: ablate(fake(log), BASE, {'no clip': {'cilp': 0}}, [0, 1]), KeyError, 'A misspelled setting must raise a KeyError.')
    eq(log, [], 'runs started before the typo was found')

--- hints
- Validate all changes first, in their own loop.
- `{**base, **change}` builds a new dictionary and leaves `base` alone.
- Store the base scores in a list, one per seed, and subtract them seed by seed.

--- why
$$\delta = \frac{1}{n}\sum_i \left(f(\mathrm{changed}, i) - f(\mathrm{base}, i)\right)$$

An ablation asks what one part contributes **in the presence of all others**. That is why it removes parts from the full method, instead of adding them to an empty one. Two parts that replace each other will both look useless this way, so follow up by removing them together.

--- walkthrough
The runner prevents three common errors: changes that pile up in a shared dictionary, a baseline run with other seeds than the variants, and a typo that turns into "this part does not matter". The last one is the most expensive, because the result looks perfectly plausible.

--- mistakes
- [logic] `config = base; config.update(change)` changes the base for all later rows.
- [concept] Comparing with a base score copied from another table.

--- further
- Add a column with the number of seeds in which the change hurt. When does it tell you more than the mean?

--- wrong logic
import math
def ablate(train, base, changes, seeds):
    n = len(seeds); ref_ = [train(s, **base) for s in seeds]; rows = []; config = dict(base)
    for name, change in changes.items():
        for k in change:
            if k not in base: raise KeyError(k)
        config.update(change)
        d = [train(s, **config) - r for s, r in zip(seeds, ref_)]; m = sum(d) / n
        rows.append((name, sum(ref_) / n + m, m, 2 * math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)))
    return [('base', sum(ref_) / n, 0.0, 0.0)] + sorted(rows, key=lambda r: r[2])

=== problem three-deviations
title: Three deviations from the paper
node: hold.research
also: compose.research gate.tfm scale.tfm
stage: debug
load: 5/3
minutes: 22
tags: math init concept

--- brief
Your reproduction trains, but the loss stays a little above the paper's. No error, no `nan`. This is the text you were supposed to follow:

*"Blocks are pre-norm, $x \leftarrow x + f(\mathrm{N}(x))$, with $\mathrm{N}(x) = g \odot x\,/\sqrt{\mathrm{mean}(x^2) + \varepsilon}$. The feed-forward layer is $W_3(\mathrm{SiLU}(W_1x)\odot W_2x)$. Weights are drawn from $\mathcal{N}(0, 0.02^2)$, except the output matrix $W_3$ of each block, which uses $0.02/\sqrt{2L}$ for a model with $L$ blocks."*

The code deviates from it in **exactly three** places. Repair them and change nothing else. Class and attribute names must stay.

--- goals
- Compare code with text line by line instead of tuning until it fits
- Learn which deviations train happily and still cost quality

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class Norm(nn.Module):
    def __init__(self, C, eps=1e-6):
        super().__init__()
        self.g, self.eps = nn.Parameter(torch.ones(C)), eps

    def forward(self, x):
        return self.g * x / torch.sqrt(x.var(-1, keepdim=True, unbiased=False) + self.eps)

class FeedForward(nn.Module):
    def __init__(self, C, hidden):
        super().__init__()
        self.w1 = nn.Linear(C, hidden, bias=False)
        self.w2 = nn.Linear(C, hidden, bias=False)
        self.w3 = nn.Linear(hidden, C, bias=False)

    def forward(self, x):
        return self.w3(torch.sigmoid(self.w1(x)) * self.w2(x))

class Stack(nn.Module):
    def __init__(self, C, hidden, L):
        super().__init__()
        self.norms = nn.ModuleList([Norm(C) for _ in range(L)])
        self.ffs = nn.ModuleList([FeedForward(C, hidden) for _ in range(L)])
        for f in self.ffs:
            nn.init.normal_(f.w1.weight, std=0.02)
            nn.init.normal_(f.w2.weight, std=0.02)
            nn.init.normal_(f.w3.weight, std=0.02 / L ** 0.5)

    def forward(self, x):
        for n, f in zip(self.norms, self.ffs):
            x = x + f(n(x))
        return x

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class Norm(nn.Module):
    def __init__(self, C, eps=1e-6):
        super().__init__()
        self.g, self.eps = nn.Parameter(torch.ones(C)), eps

    def forward(self, x):
        return self.g * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)   # no mean is subtracted

class FeedForward(nn.Module):
    def __init__(self, C, hidden):
        super().__init__()
        self.w1 = nn.Linear(C, hidden, bias=False)
        self.w2 = nn.Linear(C, hidden, bias=False)
        self.w3 = nn.Linear(hidden, C, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

class Stack(nn.Module):
    def __init__(self, C, hidden, L):
        super().__init__()
        self.norms = nn.ModuleList([Norm(C) for _ in range(L)])
        self.ffs = nn.ModuleList([FeedForward(C, hidden) for _ in range(L)])
        for f in self.ffs:
            nn.init.normal_(f.w1.weight, std=0.02)
            nn.init.normal_(f.w2.weight, std=0.02)
            nn.init.normal_(f.w3.weight, std=0.02 / (2 * L) ** 0.5)

    def forward(self, x):
        for n, f in zip(self.norms, self.ffs):
            x = x + f(n(x))
        return x

--- tests
def test_whole_stack():
    m, r = Stack(16, 32, 3), ref.Stack(16, 32, 3)
    r.load_state_dict(m.state_dict())
    with torch.no_grad():
        for a, b in zip(m.parameters(), r.parameters()):
            a.mul_(10); b.mul_(10)
    x = torch.randn(4, 16) + 1
    true(torch.allclose(m(x), r(x), atol=1e-4), 'With the same weights your stack still differs from the paper. Check the forward passes against the text, symbol by symbol.', 'math')

def test_shapes_kept():
    shape(Stack(16, 32, 2)(torch.randn(3, 5, 16)), (3, 5, 16), 'output')

def hidden_norm():
    x = torch.tensor([[3., 3., 3., 3.], [1., -1., 2., 0.]])
    close(Norm(4)(x), ref.Norm(4)(x), tol=1e-3, msg='N(x) for a constant and a mixed row')

def hidden_feed_forward():
    f, r = FeedForward(8, 12), ref.FeedForward(8, 12)
    r.load_state_dict(f.state_dict())
    x = torch.randn(5, 8)
    close(f(x), r(x), msg='feed-forward layer')

def hidden_initial_scale():
    s = Stack(64, 256, 8)
    sd = torch.stack([f.w3.weight.std() for f in s.ffs]).mean().item()
    true(abs(sd / (0.02 / 4) - 1) < 0.05, 'The initial std of W3 is %.4f. For L = 8 the text asks for 0.02 / sqrt(16) = 0.005.' % sd, 'init')

--- hints
- Go through the text symbol by symbol and point at the matching piece of code. Do not run anything yet.
- What is the difference between `var` and the mean of the squares? Try both on a row of equal numbers.
- One deviation is a wrong function, one is a missing factor under a square root that you only see at initialisation.

--- why
$$\mathrm{var}(x) = \mathrm{mean}(x^2) - \mathrm{mean}(x)^2$$

The two norms agree when the features have mean zero, which is nearly true at the start of training. So the bug hides exactly when you would look for it. In the same way, `sigmoid` trains but its gate can only shrink, and $1/\sqrt{L}$ only starts the residual stream slightly too loud: a block writes to it twice (attention and feed-forward), hence $2L$.

--- walkthrough
All three survive a smoke test, a shape check and a falling loss. What finds them is comparing parts in isolation: same weights, same input, one module at a time. If you have the authors' checkpoint, load it. If you do not, test the properties the formulas promise, for example that $\mathrm{N}(x)$ of a constant row is a row of ones.

--- mistakes
- [concept] Raising the learning rate or training longer to close the gap. That hides the evidence.
- [math] "Fixing" lines that already match the text. Exactly three are wrong.

--- further
- Train both versions on `lab.text()` with three seeds each. Which single deviation costs the most?

--- wrong init
import torch
import torch.nn as nn
import torch.nn.functional as F
class Norm(nn.Module):
    def __init__(self, C, eps=1e-6):
        super().__init__(); self.g, self.eps = nn.Parameter(torch.ones(C)), eps
    def forward(self, x): return self.g * x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
class FeedForward(nn.Module):
    def __init__(self, C, hidden):
        super().__init__()
        self.w1, self.w2, self.w3 = nn.Linear(C, hidden, bias=False), nn.Linear(C, hidden, bias=False), nn.Linear(hidden, C, bias=False)
    def forward(self, x): return self.w3(F.silu(self.w1(x)) * self.w2(x))
class Stack(nn.Module):
    def __init__(self, C, hidden, L):
        super().__init__()
        self.norms = nn.ModuleList([Norm(C) for _ in range(L)]); self.ffs = nn.ModuleList([FeedForward(C, hidden) for _ in range(L)])
        for f in self.ffs:
            nn.init.normal_(f.w1.weight, std=0.02); nn.init.normal_(f.w2.weight, std=0.02); nn.init.normal_(f.w3.weight, std=0.02 / L ** 0.5)
    def forward(self, x):
        for n, f in zip(self.norms, self.ffs): x = x + f(n(x))
        return x

=== problem keep-or-kill
title: Keep it, kill it, or run more
node: descend.research
also: measure.research
stage: component
load: 3/2
minutes: 14
tags: math logic concept

--- brief
You have an idea, a pilot run, and a limited budget. Before you look at the results you fix `min_effect`, the smallest gain that would make the idea worth using.

- `runs_needed(effect, sd)`: how many paired runs do you need to detect a true gain `effect` when paired differences have standard deviation `sd`? For 95% confidence and 80% power:

$$n = \left\lceil \left(\frac{(1.96 + 0.84)\; \mathrm{sd}}{\mathrm{effect}}\right)^{2} \right\rceil$$

  Return at least 2.
- `decide(diffs, min_effect, t)`: `diffs` is a float tensor of paired differences and `t` the critical value. With the interval `mean ± t * sd / sqrt(n)`:
  - `'kill'` if even the **upper** end is below `min_effect`
  - `'keep'` if the **lower** end is above 0 and the mean is at least `min_effect`
  - `'more'` otherwise

--- goals
- Fix the rule before seeing the data
- Tell "shown to be useless" from "not shown to be useful"

--- starter
import math
import torch

def runs_needed(effect, sd):
    raise NotImplementedError

def decide(diffs, min_effect, t):
    raise NotImplementedError

--- solution
import math
import torch

def runs_needed(effect, sd):
    return max(2, math.ceil(((1.96 + 0.84) * sd / effect) ** 2))

def decide(diffs, min_effect, t):
    mean = diffs.mean().item()
    half = t * diffs.std().item() / len(diffs) ** 0.5
    if mean + half < min_effect:
        return 'kill'
    if mean - half > 0 and mean >= min_effect:
        return 'keep'
    return 'more'

--- tests
def test_runs_needed():
    eq(runs_needed(1.0, 1.0), 8, 'an effect as large as the noise')
    eq(runs_needed(0.5, 1.0), 32, 'half the effect')
    eq(runs_needed(10.0, 1.0), 2, 'a huge effect')

def test_decisions():
    eq(decide(torch.tensor([1.0, 1.2, 0.9, 1.1]), 0.5, 3.182), 'keep', 'a clear gain of about 1')
    eq(decide(torch.tensor([0.1, 0.0, -0.1, 0.05]), 0.5, 3.182), 'kill', 'a clear gain of about 0')
    eq(decide(torch.tensor([2.0, -1.0, 1.5, 0.1]), 0.5, 3.182), 'more', 'a wide interval')

def hidden_significant_but_too_small():
    eq(decide(torch.tensor([0.10, 0.11, 0.09, 0.10]), 0.5, 3.182), 'kill', 'a real gain that is far too small to matter')

def hidden_large_mean_wide_interval():
    eq(decide(torch.tensor([3.0, -0.5, 2.0, 0.5]), 0.5, 3.182), 'more', 'a good mean that could still be luck')

--- hints
- Halving the effect needs four times as many runs. Check your formula against this.
- Compute the two ends of the interval first. Each decision then is one comparison, or two.
- The order matters: test for `'kill'` first.

--- why
The standard error shrinks with $1/\sqrt{n}$. To see an effect it must be about 2.8 standard errors away from zero:

$$\frac{\mathrm{effect}}{\mathrm{sd}/\sqrt{n}} \ge 2.8$$

If the pilot shows that you need 200 runs, the idea is not wrong, but your experiment is. Reduce the noise, or test where the effect should be larger.

--- walkthrough
"Significant but too small" is a `'kill'`. Significance says that the effect is not zero, not that it is worth a line of code. And `'more'` is a legitimate result, but only if you decided before the pilot how many more runs you are willing to pay for.

--- mistakes
- [concept] Choosing `min_effect` after looking at the results.
- [logic] Killing an idea because the interval contains zero. Absence of evidence with four noisy runs says little.

--- further
- Simulate an idea with no effect, and look at the interval after every run, stopping at the first `'keep'`. How often do you fool yourself?

--- wrong logic
import math
import torch
def runs_needed(effect, sd): return max(2, math.ceil((1.96 + 0.84) * sd / effect))
def decide(diffs, min_effect, t):
    half = t * diffs.std().item() / len(diffs) ** 0.5
    return 'keep' if diffs.mean().item() > half else 'kill'
