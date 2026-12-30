=== problem sinusoidal-table
title: A clock with many hands
node: place.tfm
also: mix.math
stage: component
load: 2/2
minutes: 10
tags: index math
paper: paper-attention

--- brief
Write `sinusoid(T, C, base=10000.0)`, which returns a $(\ax{T}, \ax{C})$ float table. $\ax{C}$ is even. For pair $i = 0, 1, \dots, \ax{C}/2-1$:

$$P_{t,\,2i} = \sin\!\left(\frac{t}{\mathrm{base}^{2i/C}}\right)$$

$$P_{t,\,2i+1} = \cos\!\left(\frac{t}{\mathrm{base}^{2i/C}}\right)$$

Sines sit in the even columns and cosines in the odd ones. No Python loops.

--- goals
- Build a table from two index vectors with an outer product
- See each pair of columns as one hand of a clock

--- starter
import torch

def sinusoid(T, C, base=10000.0):
    raise NotImplementedError

--- solution
import torch

def sinusoid(T, C, base=10000.0):
    t = torch.arange(T, dtype=torch.float32)                              # (T,)
    freq = base ** (-torch.arange(0, C, 2, dtype=torch.float32) / C)      # (C/2,)
    angle = t[:, None] * freq                                             # (T, C/2)
    return torch.stack([angle.sin(), angle.cos()], dim=-1).flatten(1)     # (T, C)

--- tests
def test_first_row():
    p = sinusoid(3, 6)
    shape(p, (3, 6), 'table')
    close(p[0], torch.tensor([0., 1., 0., 1., 0., 1.]), msg='position 0')

def test_fast_and_slow_hands():
    import math
    p = sinusoid(50, 4)
    close(p[7, 0], math.sin(7), msg='P[7, 0]')
    close(p[7, 3], math.cos(7 / 100), msg='P[7, 3]')

def hidden_values():
    close(sinusoid(40, 16, base=500.0), ref.sinusoid(40, 16, base=500.0))

def hidden_similarity_depends_on_distance_only():
    p = sinusoid(60, 32)
    s = p @ p.T
    close(s[3, 10], s[33, 40], tol=1e-3, msg='dot product at distance 7')

--- hints
- Make one vector of positions and one vector of $\ax{C}/2$ frequencies. Their outer product holds every angle.
- `base ** (-torch.arange(0, C, 2) / C)` gives the frequencies. The first is 1.
- To interleave, stack sine and cosine on a new last axis and flatten the last two axes.

--- why
Each pair of columns is a point on a circle that turns at its own speed. The dot product of two positions is a sum over the hands:

$$P_s \cdot P_t = \sum_{i} \cos\big(\omega_i (s - t)\big)$$

because $\sin a \sin b + \cos a \cos b = \cos(a-b)$. Absolute position drops out and only the distance stays.

--- walkthrough
Fast hands tell neighbours apart, slow hands tell far apart positions from near ones, as the second and hour hands of a clock do. With one frequency alone, position 0 and one full turn later would look the same.

--- mistakes
- [index] All sines first and all cosines after them is a permutation of the columns. It works just as well in a model, but it is not the table asked for, so pretrained weights would not fit.
- [math] Using $i/\ax{C}$ instead of $2i/\ax{C}$ in the exponent uses only half of the frequency range.

--- further
- Find a $2\times 2$ matrix that maps the pair at position $t$ to the pair at $t+5$ for every $t$. That matrix is the seed of RoPE.

--- wrong index
import torch
def sinusoid(T, C, base=10000.0):
    t = torch.arange(T, dtype=torch.float32)
    f = base ** (-torch.arange(0, C, 2, dtype=torch.float32) / C)
    a = t[:, None] * f
    return torch.cat([a.sin(), a.cos()], -1)

=== problem rope-rotate
title: Rotate instead of add
node: place.tfm
also: embed.math
stage: scratch
load: 3/2
minutes: 14
tags: index sign math
paper: paper-rope

--- brief
RoPE writes the position into a vector by **turning** it. Features are taken in pairs, and pair $i$ at position $t$ is rotated by the angle $t\,\theta_i$ with $\theta_i = \mathrm{base}^{-2i/D}$.

$$\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos & -\sin \\ \sin & \cos \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$

- `angles(pos, D, base=10000.0)`: `pos` is a $(\ax{T},)$ tensor of positions. Return $(\ax{T}, D/2)$ angles.
- `rotate(x, ang)`: `x` is $(\ldots, \ax{T}, D)$. Rotate the pairs `(0, 1), (2, 3), ...`. Same shape out.

No loops.

--- goals
- Encode position without changing the length of a vector
- Verify that dot products now depend on distance alone

--- starter
import torch

def angles(pos, D, base=10000.0):
    raise NotImplementedError

def rotate(x, ang):
    raise NotImplementedError

--- solution
import torch

def angles(pos, D, base=10000.0):
    theta = base ** (-torch.arange(0, D, 2, dtype=torch.float32) / D)     # (D/2,)
    return pos.float()[:, None] * theta                                   # (T, D/2)

def rotate(x, ang):
    a, b = x[..., 0::2], x[..., 1::2]                                     # (..., T, D/2)
    cos, sin = ang.cos(), ang.sin()
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)

--- tests
def test_position_zero_is_unchanged():
    x = torch.randn(2, 1, 8)
    close(rotate(x, angles(torch.tensor([0]), 8)), x, msg='position 0')

def test_direction_of_the_turn():
    x = torch.tensor([[1., 0.]])
    a = torch.tensor([[0.5]])
    y = rotate(x, a)
    true(y[0, 1] > 0, 'Turning (1, 0) by a positive angle should give a positive second component.', 'sign')
    close(y, torch.tensor([[0.87758, 0.47943]]), msg='(1, 0) turned by 0.5')

def test_only_distance_matters():
    q, k = torch.randn(1, 16), torch.randn(1, 16)
    score = lambda s, t: (rotate(q, angles(torch.tensor([s]), 16)) * rotate(k, angles(torch.tensor([t]), 16))).sum()
    close(score(3, 8), score(103, 108), tol=1e-3, msg='score at distance 5')

def hidden_length_is_kept():
    x = torch.randn(2, 3, 10, 8)
    close(rotate(x, angles(torch.arange(10), 8)).norm(dim=-1), x.norm(dim=-1), msg='vector lengths')

def hidden_values():
    x = torch.randn(2, 4, 7, 12)
    pos = torch.tensor([0, 1, 2, 10, 11, 50, 51])
    close(rotate(x, angles(pos, 12)), ref.rotate(x, ref.angles(pos, 12)), msg='rotated vectors')

--- hints
- `x[..., 0::2]` holds the first partner of every pair and `x[..., 1::2]` the second.
- Two lines of school geometry: `a cos - b sin` and `a sin + b cos`.
- Interleave the two results again with `torch.stack(..., dim=-1).flatten(-2)`.

--- why
Rotations keep lengths, and the dot product of two rotated vectors depends only on the difference of the angles:

$$(R_{s}\,q)\cdot(R_{t}\,k) = q\cdot R_{t-s}\,k$$

So a score knows how far apart two tokens are, without any extra parameter and without touching the values.

--- walkthrough
The $(\ax{T}, D/2)$ angles broadcast over batch and head axes, because these stand in front. Nothing is added to the residual stream. RoPE acts inside attention, on `q` and `k`, freshly in every layer.

--- mistakes
- [sign] Swapping the signs turns the other way. The model would still train, but it could not load weights made with the usual convention.
- [index] Pairing feature `i` with `i + D/2` is a second common convention, used by several libraries. Mixing the two silently ruins pretrained weights.
- [math] Rotating the values as well. Position should decide where to look, not what is read.

--- faster
Compute `cos` and `sin` once for the longest length and slice them in every layer.

--- further
- Write the same thing with `torch.view_as_complex` as one complex multiplication.

--- wrong index
import torch
def angles(pos, D, base=10000.0):
    return pos.float()[:, None] * base ** (-torch.arange(0, D, 2).float() / D)
def rotate(x, ang):
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = ang.cos(), ang.sin()
    return torch.cat([a * c - b * s, a * s + b * c], -1)

--- wrong sign
import torch
def angles(pos, D, base=10000.0):
    return pos.float()[:, None] * base ** (-torch.arange(0, D, 2).float() / D)
def rotate(x, ang):
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = ang.cos(), ang.sin()
    return torch.stack([a * c + b * s, b * c - a * s], -1).flatten(-2)

=== problem alibi-bias
title: Distance as a penalty
node: place.tfm
also: next.tfm
stage: component
load: 2/2
minutes: 9
tags: sign index mask

--- brief
ALiBi uses no position vectors. It subtracts a penalty from each score that grows with distance, with a different slope per head.

Write `alibi(H, T)`, which returns a $(\ax{H}, \ax{T}, \ax{T})$ float tensor to be **added** to the scores before the softmax:

$$b_{h,t,s} = \begin{cases} -m_h\,(t - s) & s \le t \\ -\infty & s > t \end{cases}$$

The slopes are $m_h = 2^{-8h/H}$ for $h = 1, \dots, \ax{H}$. You may assume that $\ax{H}$ is a power of 2. No loops.

--- goals
- Express position as a bias on the scores
- Combine a soft preference and a hard mask in one tensor

--- starter
import torch

def alibi(H, T):
    raise NotImplementedError

--- solution
import torch

def alibi(H, T):
    m = 2.0 ** (-8.0 * torch.arange(1, H + 1).float() / H)         # (H,)
    t = torch.arange(T)
    distance = (t[:, None] - t[None, :]).float()                   # (T, T), query minus key
    bias = -m[:, None, None] * distance                            # (H, T, T)
    return bias.masked_fill(distance < 0, float('-inf'))

--- tests
def test_one_head():
    inf = float('inf')
    close(alibi(8, 3)[0], torch.tensor([[0., -inf, -inf], [-.5, 0., -inf], [-1., -.5, 0.]]), msg='head 0 of 8')

def test_slopes():
    b = alibi(4, 2)
    shape(b, (4, 2, 2), 'bias')
    close(b[:, 1, 0], -torch.tensor([1 / 4, 1 / 16, 1 / 64, 1 / 256]), msg='penalty one step back')

def test_works_as_attention_mask():
    w = (torch.zeros(4, 5, 5) + alibi(4, 5)).softmax(-1)
    true(w[0, 4, 4] > w[0, 4, 0], 'With equal scores the nearest token should get more weight than the farthest.', 'sign')

def hidden_values():
    close(alibi(16, 30), ref.alibi(16, 30))

--- hints
- `t[:, None] - t[None, :]` gives query position minus key position for all pairs.
- Give the slopes the shape $(\ax{H}, 1, 1)$ so that they broadcast over the distance table.
- Where the distance is negative the key lies in the future: fill with `-inf` at the end.

--- why
Adding $-m\,d$ to a score multiplies the unnormalised weight by $e^{-m d}$. Each head therefore sees the past through a window that fades exponentially. A head with a small slope looks far back, one with a large slope stays local.

--- walkthrough
Nothing in the formula refers to a maximum length. That is why a model trained on short texts can be run on longer ones: distance 5000 is new, but its penalty is an obvious continuation.

--- mistakes
- [sign] Key minus query turns the penalty into a reward for distant tokens.
- [mask] Forgetting the future. The linear bias alone would reward it.

--- further
- Which distance halves the weight in the head with slope 1/2? And in the one with slope 1/256?

--- wrong sign
import torch
def alibi(H, T):
    m = 2.0 ** (-8.0 * torch.arange(1, H + 1).float() / H)
    t = torch.arange(T)
    d = (t[:, None] - t[None, :]).float()
    return (m[:, None, None] * d).masked_fill(d < 0, float('-inf'))

=== problem rope-attention
title: RoPE inside attention, with an offset
node: place.tfm
also: shape.tfm trade.infer
stage: combine
load: 3/2
minutes: 12
tags: index math
paper: paper-rope

--- brief
`angles` and `rotate` are given. Write

`attend(q, k, v, offset=0)`

for tensors of shape $(\ax{B}, \ax{H}, \ax{T}, D)$ for `q` and $(\ax{B}, \ax{H}, S, D)$ for `k` and `v`, where $S \ge \ax{T}$. The keys sit at positions $0, 1, \dots, S-1$. The queries are the tokens that start at position `offset`.

- Rotate `q` and `k` at their true positions. Leave `v` alone.
- Causal: query at position $p$ may only see keys at positions $\le p$.

This is the form needed for generation, where one new query meets many old keys.

--- goals
- Keep apart "row number in this tensor" and "position in the text"
- Build a causal mask for a rectangular score matrix

--- starter
import torch
import torch.nn.functional as F

def angles(pos, D, base=10000.0):
    return pos.float()[:, None] * base ** (-torch.arange(0, D, 2).float() / D)

def rotate(x, ang):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()], -1).flatten(-2)

def attend(q, k, v, offset=0):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def angles(pos, D, base=10000.0):
    return pos.float()[:, None] * base ** (-torch.arange(0, D, 2).float() / D)

def rotate(x, ang):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()], -1).flatten(-2)

def attend(q, k, v, offset=0):
    T, S, D = q.size(-2), k.size(-2), q.size(-1)
    qpos = torch.arange(offset, offset + T)
    kpos = torch.arange(S)
    q, k = rotate(q, angles(qpos, D)), rotate(k, angles(kpos, D))
    keep = kpos[None, :] <= qpos[:, None]                             # (T, S)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=keep)

--- tests
def data(T=6, D=8):
    return [torch.randn(2, 3, T, D) for _ in range(3)]

def test_full_sequence():
    q, k, v = data()
    close(attend(q, k, v), ref.attend(q, k, v), msg='offset 0')

def test_last_token_alone():
    q, k, v = data()
    close(attend(q[:, :, -1:], k, v, offset=5), attend(q, k, v)[:, :, -1:], msg='one query at offset 5 against the full pass')

def hidden_middle_chunk():
    q, k, v = data(10)
    close(attend(q[:, :, 4:7], k[:, :, :7], v[:, :, :7], offset=4), attend(q, k, v)[:, :, 4:7], msg='a chunk of 3 queries')

def hidden_values_are_not_rotated():
    q, k, v = data()
    want = ref.attend(q, k, torch.ones_like(v))
    close(attend(q, k, torch.ones_like(v)), want, msg='constant values should come back unchanged')

--- hints
- Make two position vectors, one for queries and one for keys. Everything else follows from them.
- `is_causal=True` assumes that row 0 is position 0. With an offset you need your own mask.
- `keep = kpos[None, :] <= qpos[:, None]` has one row per query and one column per key.

--- why
The score of a rotated pair depends on $t - s$. If the new query is rotated as though it stood at position 0, every distance is wrong by `offset`, and the model sees a text whose newest word lies before the first one.

--- walkthrough
Comparing the cached call with a full pass is the test to write first in any generation code. It catches wrong rotations, wrong masks and wrong slices together.

--- mistakes
- [index] Rotating the single new query with `torch.arange(1)`.
- [mask] Passing `is_causal=True` for one query and many keys. The only row of the triangular mask then allows the first key alone.

--- further
- Store the keys already rotated. Why is that allowed with RoPE but would not be with a learned table that is added to the input?

--- wrong
import torch
import torch.nn.functional as F
def angles(pos, D, base=10000.0):
    return pos.float()[:, None] * base ** (-torch.arange(0, D, 2).float() / D)
def rotate(x, ang):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()], -1).flatten(-2)
def attend(q, k, v, offset=0):
    T, S, D = q.size(-2), k.size(-2), q.size(-1)
    q, k = rotate(q, angles(torch.arange(T), D)), rotate(k, angles(torch.arange(S), D))
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)

=== problem swiglu
title: The gated feed-forward net
node: gate.tfm
also: gate.nets
stage: component
load: 2/2
minutes: 9
tags: math shape

--- brief
Build `SwiGLU(C, hidden=None, multiple_of=8)`, the feed-forward net of most recent language models.

$$\mathrm{down}\big(\mathrm{silu}(\mathrm{gate}(x)) \odot \mathrm{up}(x)\big)$$

- Three layers without bias: `gate` and `up` map $\ax{C}$ to `hidden`, `down` maps back.
- If `hidden` is `None`, take two thirds of $4\ax{C}$, rounded down to an integer, then rounded **up** to a multiple of `multiple_of`.

--- goals
- Replace a fixed bend by a learned gate
- Size the hidden layer for a fair comparison with a plain net

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, C, hidden=None, multiple_of=8):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, C, hidden=None, multiple_of=8):
        super().__init__()
        if hidden is None:
            hidden = int(2 * 4 * C / 3)
            hidden = multiple_of * ((hidden + multiple_of - 1) // multiple_of)
        self.gate = nn.Linear(C, hidden, bias=False)
        self.up = nn.Linear(C, hidden, bias=False)
        self.down = nn.Linear(hidden, C, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

--- tests
def test_hidden_size():
    eq(SwiGLU(64).up.out_features, 176, 'hidden for C=64')
    eq(SwiGLU(4096, multiple_of=256).up.out_features, 11008, 'hidden for C=4096')
    eq(SwiGLU(64, hidden=100).up.out_features, 100, 'explicit hidden')

def test_no_bias():
    m = SwiGLU(64)
    eq(sum(p.numel() for p in m.parameters()), 3 * 64 * 176, 'number of parameters')

def test_values():
    m, r = SwiGLU(16), ref.SwiGLU(16)
    m.load_state_dict(r.state_dict())
    x = torch.randn(2, 5, 16)
    close(m(x), r(x), msg='output')

def hidden_acts_on_each_token_alone():
    m = SwiGLU(16)
    x = torch.randn(1, 4, 16)
    close(m(x)[:, 2:3], m(x[:, 2:3]), msg='token 2 alone and in context')

--- hints
- Rounding up to a multiple of `m`: `m * ((n + m - 1) // m)`.
- Only one of the two branches goes through `silu`. The other stays linear.
- `self.down(F.silu(self.gate(x)) * self.up(x))`.

--- why
A plain net with hidden size $4\ax{C}$ has $2\cdot 4\ax{C}\cdot\ax{C} = 8\ax{C}^2$ weights. The gated one has three matrices. With hidden size $F$ it needs $3F\ax{C}$, so $F = \tfrac{8}{3}\ax{C}$ gives the same budget. That is where the two thirds come from.

--- walkthrough
For $\ax{C}=64$: $2\cdot 4\cdot 64/3 = 170.67$, cut to 170, rounded up to 176. The same rule with multiples of 256 gives 11008 for $\ax{C}=4096$, the number you find in the configuration of Llama 7B.

--- mistakes
- [math] Keeping $4\ax{C}$ as the hidden size. The model gets 50% more feed-forward weights and every comparison becomes unfair.
- [math] Applying `silu` to both branches.

--- further
- Swap `silu` for `sigmoid` (GLU), `gelu` (GEGLU) or nothing at all (bilinear) and compare on a small model.

--- wrong
import torch
import torch.nn as nn
import torch.nn.functional as F
class SwiGLU(nn.Module):
    def __init__(self, C, hidden=None, multiple_of=8):
        super().__init__()
        hidden = hidden or 4 * C
        self.gate = nn.Linear(C, hidden, bias=False)
        self.up = nn.Linear(C, hidden, bias=False)
        self.down = nn.Linear(hidden, C, bias=False)
    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

=== problem residual-readout
title: Who voted for this token?
node: skip.tfm
also: embed.math mix.math
stage: component
load: 3/2
minutes: 14
tags: math index

--- brief
The residual stream is a running sum. So the final logits split exactly into one contribution per layer.

`parts` is $(N, \ax{C})$: what the embedding and every branch **added** to the stream at the last position. `U` is the unembedding, $(\ax{V}, \ax{C})$. The model computes `U @ norm(total)`, where `norm` divides a vector by its root mean square (no epsilon, no gain).

- `logits(parts, U)`: the model's output, $(\ax{V},)$.
- `contributions(parts, U)`: $(N, \ax{V})$. Row `n` is the share of part `n`. The rows must add up to `logits`.
- `lens(parts, U)`: $(N, \ax{V})$. Row `n` is what the model would answer if it stopped after part `n`.

No Python loops.

--- goals
- Read a network as a sum of independent writers
- Handle the one step that is not linear, the final norm

--- starter
import torch

def logits(parts, U):
    raise NotImplementedError

def contributions(parts, U):
    raise NotImplementedError

def lens(parts, U):
    raise NotImplementedError

--- solution
import torch

def rms(x):
    return x.pow(2).mean(-1, keepdim=True).sqrt()

def logits(parts, U):
    total = parts.sum(0)
    return U @ (total / rms(total))

def contributions(parts, U):
    return parts @ U.T / rms(parts.sum(0))        # one common scale for all parts

def lens(parts, U):
    stream = parts.cumsum(0)                      # the stream after each part
    return stream / rms(stream) @ U.T

--- tests
def test_shapes():
    P, U = torch.randn(5, 8), torch.randn(11, 8)
    shape(logits(P, U), (11,), 'logits'); shape(contributions(P, U), (5, 11), 'contributions'); shape(lens(P, U), (5, 11), 'lens')

def test_contributions_add_up():
    P, U = torch.randn(5, 8), torch.randn(11, 8)
    true(torch.allclose(contributions(P, U).sum(0), ref.logits(P, U), atol=1e-4),
         'The rows do not add up to the logits. Use one common scale, taken from the finished stream.', 'math')

def test_last_lens_row_is_the_output():
    P, U = torch.randn(5, 8), torch.randn(11, 8)
    close(lens(P, U)[-1], logits(P, U), msg='lens after the last part')

def hidden_values():
    P, U = torch.randn(6, 8), torch.randn(7, 8)
    close(logits(P, U), ref.logits(P, U), msg='logits')
    close(contributions(P, U), ref.contributions(P, U), msg='contributions')
    close(lens(P, U), ref.lens(P, U), msg='lens')

--- hints
- Matrix multiplication distributes over a sum. The division by the RMS does not, unless all parts share the same divisor.
- For `contributions`, compute the RMS of the *finished* stream once and divide every part by it.
- For `lens`, `parts.cumsum(0)` holds the stream after each part, and each row has its own RMS.

--- why
With the scale $s$ of the finished stream held fixed,

$$U\,\frac{\sum_n p_n}{s} = \sum_n \frac{U p_n}{s}$$

This is exact, not an approximation. It works because blocks only ever *add* to the stream.

--- walkthrough
`contributions` asks "how much of the final score came from here?". `lens` asks "what was the best guess so far?". The first is known as direct logit attribution, the second as the logit lens. Both are standard tools for looking inside transformers.

--- mistakes
- [math] Normalising every part by its own RMS. Small updates are then blown up and nothing adds up.
- [index] `cumsum(1)` runs along the features.

--- further
- A contribution counts only the direct path. Layer 1 can also influence layer 2. How would you measure that?

--- wrong math
import torch
def rms(x): return x.pow(2).mean(-1, keepdim=True).sqrt()
def logits(parts, U):
    t = parts.sum(0); return U @ (t / rms(t))
def contributions(parts, U):
    return parts / rms(parts) @ U.T
def lens(parts, U):
    s = parts.cumsum(0); return s / rms(s) @ U.T
