=== problem grouped-query-attention
title: Many queries, few keys
node: rank.tfm
also: shape.tfm trade.infer
stage: scratch
load: 3/2
minutes: 13
tags: index shape

--- brief
Write grouped-query attention as a function of ready-made projections.

`gqa(q, k, v, H, G)`:

- `q` is $(\ax{B}, \ax{T}, \ax{C})$, meant for `H` heads of size $D = \ax{C}/\ax{H}$.
- `k` and `v` are $(\ax{B}, \ax{T}, G D)$, meant for `G` key-value heads. $\ax{H}$ is a multiple of $G$.
- Consecutive query heads share one key-value head: with $\ax{H}=6$, $G=2$, query heads 0, 1, 2 use group 0.
- Causal. Return $(\ax{B}, \ax{T}, \ax{C})$, heads merged, without an output projection.

Also write `cache_numbers(L, G, D, T)`: how many numbers a KV cache holds for one sequence of `T` tokens in `L` layers.

--- goals
- Implement the whole family from multi-query to multi-head with one function
- Connect the group count to the size of the cache

--- starter
import torch
import torch.nn.functional as F

def gqa(q, k, v, H, G):
    raise NotImplementedError

def cache_numbers(L, G, D, T):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def gqa(q, k, v, H, G):
    B, T, C = q.shape
    D = C // H
    q = q.view(B, T, H, D).transpose(1, 2)                 # (B, H, T, D)
    k = k.view(B, T, G, D).transpose(1, 2)                 # (B, G, T, D)
    v = v.view(B, T, G, D).transpose(1, 2)
    k = k.repeat_interleave(H // G, dim=1)                 # 0 0 0 1 1 1
    v = v.repeat_interleave(H // G, dim=1)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return y.transpose(1, 2).reshape(B, T, C)

def cache_numbers(L, G, D, T):
    return 2 * L * G * D * T

--- tests
def test_as_many_groups_as_heads_is_multi_head():
    q, k, v = torch.randn(3, 2, 5, 12)
    h = lambda t: t.view(2, 5, 3, 4).transpose(1, 2)
    want = F.scaled_dot_product_attention(h(q), h(k), h(v), is_causal=True).transpose(1, 2).reshape(2, 5, 12)
    close(gqa(q, k, v, 3, 3), want, msg='G=H')

def test_one_group():
    q, k, v = torch.randn(2, 5, 12), torch.randn(2, 5, 4), torch.randn(2, 5, 4)
    shape(gqa(q, k, v, 3, 1), (2, 5, 12), 'G=1')
    close(gqa(q, k, v, 3, 1), ref.gqa(q, k, v, 3, 1), msg='G=1')

def test_cache():
    eq(cache_numbers(32, 8, 128, 1000), 65536000, 'numbers in the cache')

def hidden_neighbours_share():
    q, k, v = torch.randn(1, 4, 24), torch.randn(1, 4, 8), torch.randn(1, 4, 8)
    v2 = v.clone(); v2[..., 4:] += 1                       # touch group 1 only
    d = (gqa(q, k, v2, 6, 2) - gqa(q, k, v, 6, 2)).view(4, 6, 4).abs().sum((0, 2)) > 1e-5
    true(d.tolist() == [False] * 3 + [True] * 3,
         f'After changing group 1 these query heads changed: {[i for i, c in enumerate(d.tolist()) if c]}. Expected heads 3, 4, 5.', 'index')

def hidden_values():
    q, k, v = torch.randn(2, 6, 32), torch.randn(2, 6, 16), torch.randn(2, 6, 16)
    close(gqa(q, k, v, 8, 4), ref.gqa(q, k, v, 8, 4), msg='H=8, G=4')

--- hints
- Queries split into $\ax{H}$ heads, keys and values into $G$. Both use the same head size $D$.
- Before the attention call the head axes must agree. Repeat each key-value head $\ax{H}/G$ times.
- `repeat_interleave` repeats every element in place. `repeat` repeats the whole block.

--- why
The cache holds one key and one value per layer, group and token: $2 L G D \ax{T}$ numbers. The queries never enter it. So $G$ divides the largest memory cost of serving, while the number of attention patterns stays at $\ax{H}$.

--- walkthrough
$G = \ax{H}$ is multi-head attention, $G=1$ is multi-query attention (Shazeer, 2019). Values in between were studied by Ainslie and others in 2023, who found that a few groups keep nearly all of the quality.

--- mistakes
- [index] `repeat` pairs heads 0, 2, 4 with group 0. It trains, but cannot load published weights.
- [shape] Dividing $\ax{C}$ by $G$ for the keys. The head size $D$ is set by the queries.

--- faster
The repeat is only for the matrix product. Store the cache with $G$ heads and expand a view when you need it, so no copy is made.

--- further
- A model has 80 layers, $D=128$ and 128 000 tokens of context in 16-bit numbers. Compare the cache for $G=64$ and $G=8$.

--- wrong index
import torch
import torch.nn.functional as F
def gqa(q, k, v, H, G):
    B, T, C = q.shape
    D = C // H
    q = q.view(B, T, H, D).transpose(1, 2)
    k = k.view(B, T, G, D).transpose(1, 2).repeat(1, H // G, 1, 1)
    v = v.view(B, T, G, D).transpose(1, 2).repeat(1, H // G, 1, 1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
def cache_numbers(L, G, D, T): return 2 * L * G * D * T

=== problem latent-kv
title: Cache a summary, not the keys
node: rank.tfm
also: rank.math trade.infer
stage: component
load: 3/3
minutes: 17
tags: shape index mask

--- brief
Multi-head latent attention (DeepSeek-V2) stores one small vector per token and rebuilds keys and values from it. This is the core without RoPE.

`LatentAttention(C, H, R)` owns layers without bias: `q` ($\ax{C}\to\ax{C}$), `down` ($\ax{C}\to R$), `up_k` and `up_v` ($R\to\ax{C}$), `proj` ($\ax{C}\to\ax{C}$).

`forward(x, cache=None)` returns `(y, latent)`:

- `x` is $(\ax{B}, \ax{T}, \ax{C})$, the new tokens. `cache` is $(\ax{B}, P, R)$, the latents of `P` earlier tokens, or `None`.
- `latent` is the grown cache $(\ax{B}, P+\ax{T}, R)$.
- Attention is causal: new token `i` sees all `P` old tokens and new tokens up to `i`.

--- goals
- Use a low-rank factorisation to shrink a cache instead of a weight
- Handle the causal mask when queries and keys have different lengths

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class LatentAttention(nn.Module):
    def __init__(self, C, H, R):
        super().__init__()

    def forward(self, x, cache=None):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class LatentAttention(nn.Module):
    def __init__(self, C, H, R):
        super().__init__()
        self.H = H
        self.q = nn.Linear(C, C, bias=False)
        self.down = nn.Linear(C, R, bias=False)
        self.up_k = nn.Linear(R, C, bias=False)
        self.up_v = nn.Linear(R, C, bias=False)
        self.proj = nn.Linear(C, C, bias=False)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        latent = self.down(x)                                      # (B, T, R), all we ever store
        if cache is not None:
            latent = torch.cat([cache, latent], dim=1)             # (B, P + T, R)
        heads = lambda t: t.view(B, t.size(1), self.H, C // self.H).transpose(1, 2)
        q, k, v = heads(self.q(x)), heads(self.up_k(latent)), heads(self.up_v(latent))
        S = latent.size(1)
        keep = torch.ones(T, S, dtype=torch.bool).tril(S - T)      # shift the triangle by P
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        return self.proj(y.transpose(1, 2).reshape(B, T, C)), latent

--- tests
def pair():
    m, r = LatentAttention(16, 4, 6), ref.LatentAttention(16, 4, 6)
    m.load_state_dict(r.state_dict())
    return m, r

def test_full_pass():
    m, r = pair()
    x = torch.randn(2, 7, 16)
    y, latent = m(x)
    shape(latent, (2, 7, 6), 'latent cache')
    close(y, r(x)[0], msg='output')

def test_token_by_token():
    m, _ = pair()
    x = torch.randn(2, 6, 16)
    cache, out = None, []
    for t in range(6):
        y, cache = m(x[:, t:t + 1], cache)
        out.append(y)
    close(torch.cat(out, 1), m(x)[0], msg='decoding with a cache against one full pass')

def hidden_chunks():
    m, _ = pair()
    x = torch.randn(1, 9, 16)
    a, cache = m(x[:, :4])
    b, cache = m(x[:, 4:], cache)
    shape(cache, (1, 9, 6), 'cache after two chunks')
    close(torch.cat([a, b], 1), m(x)[0], msg='two chunks against one full pass')

--- hints
- Only `latent` crosses from one call to the next. Keys and values are rebuilt from it each time.
- `x` gives $\ax{T}$ queries, the latent gives $S = P + \ax{T}$ keys. The mask is $(\ax{T}, S)$.
- `torch.ones(T, S).bool().tril(S - T)` is a triangle moved right by the number of old tokens.

--- why
Keys are $K = X W_{down} W_{up}$. The product $W_{down}W_{up}$ has rank at most $R$, so this is a low-rank key projection, and the narrow point is a natural place to cut: store $X W_{down}$ and apply $W_{up}$ later. Per token and layer the cache falls from $2\ax{C}$ numbers to $R$.

--- walkthrough
Grouped queries save memory by making heads share. The latent keeps all $\ax{H}$ key heads different and compresses across them instead. The price is extra work at each step, because old latents are expanded again. The full method avoids most of that by absorbing `up_k` into the query side.

--- mistakes
- [mask] `is_causal=True` with $S > \ax{T}$ lets the first new token see only the oldest one.
- [shape] Caching the expanded keys. The model is then correct and saves nothing.

--- further
- RoPE must act on full keys, after `up_k`. Why does this get in the way of absorbing `up_k` into the query, and what could a small extra key made only for position do about it?

--- wrong
import torch
import torch.nn as nn
import torch.nn.functional as F
class LatentAttention(nn.Module):
    def __init__(self, C, H, R):
        super().__init__()
        self.H = H
        self.q, self.down = nn.Linear(C, C, bias=False), nn.Linear(C, R, bias=False)
        self.up_k, self.up_v = nn.Linear(R, C, bias=False), nn.Linear(R, C, bias=False)
        self.proj = nn.Linear(C, C, bias=False)
    def forward(self, x, cache=None):
        B, T, C = x.shape
        z = self.down(x)
        if cache is not None: z = torch.cat([cache, z], 1)
        h = lambda t: t.view(B, t.size(1), self.H, C // self.H).transpose(1, 2)
        y = F.scaled_dot_product_attention(h(self.q(x)), h(self.up_k(z)), h(self.up_v(z)), is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C)), z

=== problem window-mask
title: Look back only so far
node: trade.tfm
also: next.tfm
stage: complete
load: 1/1
minutes: 6
tags: mask index

--- brief
Fill the two gaps.

- `window_mask(T, W)`: a $(\ax{T}, \ax{T})$ bool tensor. Position $t$ may look at itself and at the $W-1$ positions before it. `True` means "may look".
- `reach(L, W)`: with `L` layers that all use this window, how many positions of the input can influence one output position? Count the position itself. Assume the text is long enough.

--- goals
- Turn an inequality on positions into a mask
- See how depth makes up for a short window

--- starter
import torch

def window_mask(T, W):
    t = torch.arange(T)
    back = t[:, None] - t[None, :]        # how far key s lies behind query t
    return ...                            # fill in: two conditions on back

def reach(L, W):
    return ...                            # fill in

--- solution
import torch

def window_mask(T, W):
    t = torch.arange(T)
    back = t[:, None] - t[None, :]
    return (back >= 0) & (back < W)

def reach(L, W):
    return L * (W - 1) + 1

--- tests
def test_mask():
    want = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
    eq(window_mask(4, 2).long(), want, 'T=4, W=2')

def test_reach():
    eq(reach(1, 4), 4, 'one layer')
    eq(reach(2, 4), 7, 'two layers')

def hidden_wide_window_is_causal():
    eq(window_mask(6, 6).long(), torch.ones(6, 6).long().tril(), 'W=T')

def hidden_reach_matches_the_mask():
    M = window_mask(40, 4).float()
    seen = (M @ M @ M)[-1] > 0
    eq(reach(3, 4), int(seen.sum()), 'three layers')

--- hints
- `back` is negative for the future. That gives the first condition.
- With `W = 1` a position sees only itself, so `back = 0` must pass and `back = 1` must not.
- Each further layer extends the reach by $W-1$, just as a stack of convolutions does.

--- why
Full causal attention computes about $\ax{T}^2/2$ scores. A window computes about $\ax{T} W$. For $\ax{T}=100\,000$ and $W=4096$ that is 12 times fewer. Information from farther back still arrives, relayed through intermediate positions, but each relay may lose detail.

--- walkthrough
The mask here only shows *what* may be seen. To save time a real implementation never computes the hidden scores: it works on blocks, or keeps a cache of the last $W$ keys as a ring buffer.

--- mistakes
- [index] `back <= W` lets one position too many through.
- [mask] Forgetting `back >= 0` opens the future.

--- further
- Let every fourth layer use full attention. What is the reach now, and what does it cost?

=== problem linear-attention
title: Attention without the T by T matrix
node: trade.tfm
also: lookup.tfm mix.math
stage: optimize
load: 3/2
minutes: 13
tags: perf index math

--- brief
Replace the softmax by a positive feature map $\phi(x) = \mathrm{elu}(x) + 1$. The weight between query $t$ and key $s$ is then the plain product $\phi(q_t)\cdot\phi(k_s)$, normalised over $s \le t$:

$$y_t = \frac{\sum_{s\le t} \big(\phi(q_t)\cdot\phi(k_s)\big)\, v_s}{\sum_{s\le t} \phi(q_t)\cdot\phi(k_s)}$$

The starter is correct and loops over $t$. Make it fast: **no Python loop** and **no** $\ax{T}\times\ax{T}$ matrix. Shapes are $(\ax{B}, \ax{T}, \ax{C})$ for all three inputs.

--- goals
- Reorder a product so that the expensive intermediate never exists
- Recognise a causal sum as a cumulative sum

--- starter
import torch
import torch.nn.functional as F

def linear_attention(q, k, v):
    q, k = F.elu(q) + 1, F.elu(k) + 1
    out = []
    for t in range(q.size(1)):
        w = torch.einsum('bc,bsc->bs', q[:, t], k[:, :t + 1])
        w = w / w.sum(-1, keepdim=True)
        out.append(torch.einsum('bs,bsc->bc', w, v[:, :t + 1]))
    return torch.stack(out, dim=1)

--- solution
import torch
import torch.nn.functional as F

def linear_attention(q, k, v):
    q, k = F.elu(q) + 1, F.elu(k) + 1
    kv = torch.einsum('bsc,bsd->bscd', k, v).cumsum(1)      # (B, T, C, C): memory after each token
    norm = k.cumsum(1)                                      # (B, T, C)
    num = torch.einsum('btc,btcd->btd', q, kv)
    den = torch.einsum('btc,btc->bt', q, norm)
    return num / den[..., None]

--- tests
def test_values():
    q, k, v = torch.randn(3, 2, 7, 4)
    close(linear_attention(q, k, v), ref.linear_attention(q, k, v), msg='output')

def test_first_token_reads_itself():
    q, k, v = torch.randn(3, 1, 3, 4)
    close(linear_attention(q, k, v)[:, 0], v[:, 0], msg='position 0')

def hidden_no_loop():
    q, k, v = torch.randn(3, 1, 64, 4)
    n = ops(lambda: linear_attention(q, k, v))
    true(n < 80, f'{n} torch operations for 64 tokens. The count should not grow with T.', 'perf')

def hidden_causal():
    q, k, v = torch.randn(3, 1, 6, 4)
    v2 = v.clone(); v2[:, 4:] = 50
    close(linear_attention(q, k, v2)[:, :4], linear_attention(q, k, v)[:, :4], msg='outputs before the change')

--- hints
- $\phi(q_t)$ does not depend on $s$, so it can leave the sum. What remains inside?
- The remaining sum $\sum_{s\le t} \phi(k_s)\, v_s^{\top}$ is a $\ax{C}\times\ax{C}$ matrix that grows by one outer product per token.
- `cumsum(1)` over the token axis gives this matrix for every $t$ at once. Do the same with $\phi(k_s)$ for the denominator.

--- why
Matrix products can be grouped freely: $(\phi(Q)\,\phi(K)^{\top})\,V = \phi(Q)\,(\phi(K)^{\top}V)$. The left grouping costs $\ax{T}^2\ax{C}$, the right one $\ax{T}\ax{C}^2$. The softmax stands in the way, because it acts on the finished $\ax{T}\times\ax{T}$ matrix. Remove it and the cheap order becomes legal.

--- walkthrough
Read `kv` as a state of fixed size that is updated once per token. Causal linear attention is therefore a recurrent network: generation needs the state only, not a growing cache. Katharopoulos and others made this point in 2020.

--- mistakes
- [perf] Building the scores once with `einsum` and masking them has no loop, but still holds $\ax{T}^2$ numbers.
- [math] Normalising the numerator by $\sum_s \phi(k_s)$ without the query.

--- further
- A state of $\ax{C}\times\ax{C}$ numbers cannot store arbitrarily many pairs exactly. Build a copy task that softmax attention solves and linear attention does not.

--- wrong
import torch
import torch.nn.functional as F
def linear_attention(q, k, v):
    q, k = F.elu(q) + 1, F.elu(k) + 1
    kv = torch.einsum('bsc,bsd->bcd', k, v)
    num = torch.einsum('btc,bcd->btd', q, kv)
    den = torch.einsum('btc,bc->bt', q, k.sum(1))
    return num / den[..., None]

=== problem leaky-batch
title: A loss that is too good
node: next.tfm
also: surprise.llm
stage: debug
load: 2/1
minutes: 8
tags: index mask leak

--- brief
The training loss of a small character model falls to 0.02 within a minute. Generated text is one letter repeated. Two functions each contain one bug, and each bug alone would explain the loss.

- `batch(data, starts, T)`: `data` is a 1-D tensor of ids. Return `(x, y)`, both $(\ax{B}, \ax{T})$, where `y[i, t]` is the token that **follows** `x[i, t]`.
- `keep(T)`: the $(\ax{T}, \ax{T})$ bool mask of causal attention, `True` where a query may look.

--- goals
- Treat a result that is too good as a symptom
- Check targets and mask separately

--- starter
import torch

def batch(data, starts, T):
    x = torch.stack([data[s:s + T] for s in starts])
    y = torch.stack([data[s:s + T] for s in starts])
    return x, y

def keep(T):
    return torch.ones(T, T, dtype=torch.bool).tril(1)

--- solution
import torch

def batch(data, starts, T):
    x = torch.stack([data[s:s + T] for s in starts])
    y = torch.stack([data[s + 1:s + T + 1] for s in starts])
    return x, y

def keep(T):
    return torch.ones(T, T, dtype=torch.bool).tril()

--- tests
def test_targets_follow_inputs():
    x, y = batch(torch.arange(100), [3, 50], 4)
    eq(x, torch.tensor([[3, 4, 5, 6], [50, 51, 52, 53]]), 'x')
    true(not torch.equal(x, y), 'Inputs and targets are identical, so the model only has to copy.', 'leak')
    eq(y, x + 1, 'y')

def test_mask():
    m = keep(4)
    true(not m[0, 1], 'Position 0 can see position 1, which is exactly the token it has to predict.', 'mask')
    eq(m.long(), torch.ones(4, 4).tril().long(), 'mask')

def hidden_shapes_near_the_end():
    x, y = batch(torch.arange(10), [5], 4)
    eq(y, torch.tensor([[6, 7, 8, 9]]), 'the last possible window')

--- hints
- What is the easiest way to predict `y[t]` if you may look at `x[t]`?
- Print the first row of the mask. How many positions may the very first token see?

--- why
The target of position $t$ is the input at position $t+1$. So a mask that is open by a single extra diagonal hands every position its own answer. The network learns to copy one step ahead, a skill that is useless in generation, where position $t+1$ does not exist yet.

--- walkthrough
A useful alarm: character models of English end near 1.5 nats, and good token models near 2 to 3 nats per token. A loss close to zero on real text means a leak or memorisation, never talent.

--- mistakes
- [leak] Repairing one bug, seeing the loss rise a little, and stopping there.

--- further
- Write a test that needs no knowledge of the code: feed random ids into a trained model. What must the loss be, at least?
