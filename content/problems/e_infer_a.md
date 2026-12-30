=== problem generate-loop
title: Write until everyone is done
node: next.infer
also: next.tfm
stage: component
load: 2/2
minutes: 11
tags: index logic

--- brief
`model(ids)` maps $(\ax{B}, \ax{T})$ ids to $(\ax{B}, \ax{T}, \ax{V})$ logits. It accepts at most `T_max` tokens.

`generate(model, ids, n, T_max, eos, pad)` extends the prompt greedily:

- Feed the last `T_max` tokens, take the argmax at the last position, append it.
- A row that has produced `eos` is finished. From then on it receives `pad`. An `eos` inside the prompt does not count.
- Stop after `n` new tokens, or as soon as all rows are finished.

Return $(\ax{B}, \ax{T} + m)$ with $m \le n$. No gradients.

--- goals
- Write the loop that every text generator runs
- Handle rows that end at different times

--- starter
import torch

def generate(model, ids, n, T_max, eos, pad):
    raise NotImplementedError

--- solution
import torch

@torch.no_grad()
def generate(model, ids, n, T_max, eos, pad):
    done = torch.zeros(ids.size(0), dtype=torch.bool)
    for _ in range(n):
        logits = model(ids[:, -T_max:])[:, -1]                    # (B, V)
        nxt = logits.argmax(-1)
        nxt = nxt.masked_fill(done, pad)                          # finished rows stay silent
        ids = torch.cat([ids, nxt[:, None]], dim=1)
        done = done | (nxt == eos)
        if done.all():
            break
    return ids

--- tests
def counter(V=10, calls=None, T_max=4):
    def model(ids):                                               # predicts the last token plus 1
        if ids.size(1) > T_max: raise RuntimeError(f'The model got {ids.size(1)} tokens and takes at most {T_max}.')
        if calls is not None: calls.append(ids.size(1))
        return torch.nn.functional.one_hot((ids + 1) % V, V).float()
    return model

def test_counts_up():
    out = generate(counter(), torch.tensor([[1, 2]]), 3, 4, eos=9, pad=0)
    eq(out, torch.tensor([[1, 2, 3, 4, 5]]), 'three new tokens')

def test_finished_rows_get_padding():
    out = generate(counter(), torch.tensor([[7], [4]]), 5, 4, eos=9, pad=0)
    eq(out, torch.tensor([[7, 8, 9, 0, 0, 0], [4, 5, 6, 7, 8, 9]]), 'two rows that end at different times')

def hidden_stops_early():
    calls = []
    out = generate(counter(calls=calls), torch.tensor([[8], [7]]), 50, 4, eos=9, pad=0)
    shape(out, (2, 3), 'output'); eq(len(calls), 2, 'number of model calls')

def hidden_long_context_is_cropped():
    out = generate(counter(V=100), torch.arange(6)[None], 3, 4, eos=99, pad=0)
    eq(out[0].tolist(), list(range(9)), 'a prompt longer than T_max')

def hidden_eos_in_the_prompt():
    out = generate(counter(), torch.tensor([[9, 1]]), 2, 4, eos=9, pad=0)
    eq(out, torch.tensor([[9, 1, 2, 3]]), 'an eos in the prompt')

--- hints
- Keep a bool vector `done` with one entry per row.
- Order inside the loop: predict, overwrite finished rows with `pad`, append, update `done`.
- Break when `done.all()`. The check comes after the append, so the last `eos` is kept.

--- why
The model gives $p(x_t \mid x_{<t})$ and nothing more. Text appears because the loop feeds each choice back as input. One call per token is also why generation is slow, and why the KV cache exists.

--- walkthrough
A batch runs until its slowest row is finished. Rows that end early burn compute on padding. Continuous batching solves this by replacing finished rows at once.

--- mistakes
- [index] Taking the argmax of all positions and appending a whole row.
- [logic] Updating `done` before writing the token replaces the `eos` itself by padding.
- [index] Prompts of different length need padding on the **left** here, so that the last position is a real token in each row.

--- further
- Add a stop condition on a *string*. Why is that harder than one on a token id?

--- wrong
import torch
def generate(model, ids, n, T_max, eos, pad):
    done = torch.zeros(len(ids)).bool()
    for _ in range(n):
        nxt = model(ids[:, -T_max:])[:, -1].argmax(-1)
        done = done | (nxt == eos)
        ids = torch.cat([ids, nxt.masked_fill(done, pad)[:, None]], 1)
        if done.all(): break
    return ids

=== problem beam-search
title: Keep several futures open
node: next.infer
also: score.infer
stage: scratch
load: 3/3
minutes: 17
tags: index shape

--- brief
Greedy decoding cannot take back a choice. Beam search keeps the `W` best partial sequences.

`step(seqs)` maps $(N, t)$ ids to $(N, \ax{V})$ **log-probabilities** of the next token.

`beam_search(step, start, W, n)` begins with the 1-D tensor `start`, adds `n` tokens, and returns `(ids, score)`: the best sequence, a 1-D tensor of length `len(start) + n`, and the sum of the log-probabilities of its new tokens, a float.

- At each round expand all kept sequences by all tokens and keep the `W` best of all candidates.
- In the first round there is only one sequence. There may be fewer than `W` candidates.
- All sequences have the same length. There is no end token.

--- goals
- Search over a flattened grid of beams and tokens
- Recover parent and token from one index

--- starter
import torch

def beam_search(step, start, W, n):
    raise NotImplementedError

--- solution
import torch

def beam_search(step, start, W, n):
    seqs, score = start[None], torch.zeros(1)                   # (1, t), (1,)
    for _ in range(n):
        logp = step(seqs)                                       # (N, V)
        V = logp.size(1)
        total = (score[:, None] + logp).flatten()               # (N * V,)
        score, at = total.topk(min(W, total.numel()))
        parent, token = at // V, at % V
        seqs = torch.cat([seqs[parent], token[:, None]], dim=1)
    return seqs[0], score[0].item()                             # topk returns the best first

--- tests
# token 1 looks best at first, but leads nowhere; token 2 opens a certain path
P = torch.tensor([[.0, .5, .4, .1], [.25, .25, .25, .25], [.0, .0, .0, 1.], [.1, .2, .3, .4]]).clamp_min(1e-9)
table = lambda P: (lambda s: P[s[:, -1]].log())

def test_width_one_is_greedy():
    ids, s = beam_search(table(P), torch.tensor([0]), 1, 2)
    eq(ids[1].item(), 1, 'first token of the greedy path')
    close(s, float(torch.tensor(.5 * .25).log()), msg='score of the greedy path')

def test_beam_escapes_the_trap():
    ids, s = beam_search(table(P), torch.tensor([0]), 2, 2)
    eq(ids.tolist(), [0, 2, 3], 'best sequence with W=2')
    close(s, float(torch.tensor(.4).log()), msg='score')

def hidden_wide_beam_is_exhaustive():
    import itertools
    Q = torch.rand(4, 4) ** 3; Q = Q / Q.sum(1, keepdim=True)
    best = max((float(sum(Q[a, b].log() for a, b in zip((0,) + p, p))), p) for p in itertools.product(range(4), repeat=3))
    ids, s = beam_search(table(Q), torch.tensor([0]), 64, 3)
    eq(tuple(ids[1:].tolist()), best[1], 'exhaustive search'); close(s, best[0], msg='score')

def hidden_longer():
    Q = torch.rand(9, 9).softmax(-1) ** 6; Q = Q / Q.sum(1, keepdim=True)
    a, b = beam_search(table(Q), torch.tensor([3, 1]), 3, 6), ref.beam_search(table(Q), torch.tensor([3, 1]), 3, 6)
    eq(a[0].tolist(), b[0].tolist(), 'sequence'); close(a[1], b[1], msg='score')

--- hints
- `score[:, None] + logp` is an $(N, \ax{V})$ grid with the total of every candidate.
- Flatten the grid and call `topk`. An index `i` then means parent `i // V` and token `i % V`.
- Pick the parents first, `seqs[parent]`, and then attach the tokens as a new column.

--- why
There are $\ax{V}^n$ sequences, so the best one cannot be found by trying all. Beam search keeps $W$ of them per step and costs $W$ model calls per token. It is a heuristic: a sequence whose beginning ranks below $W$ is lost for good.

--- walkthrough
In the first test token 1 has probability 0.5, but then every continuation has only 0.25, a total of 0.125. Token 2 starts at 0.4 and is followed by certainty.

--- mistakes
- [index] Taking `topk` in each row separately keeps the best children of every beam, even of hopeless ones.
- [shape] Assuming $W$ rows in the first round. Starting with $W$ copies of the prompt fills the beam with duplicates.

--- further
- Beam search helps in translation and hurts in open-ended writing: the most probable text is dull and repeats itself. Look at samples from your own model with $W=1$ and $W=8$.

--- wrong
import torch
def beam_search(step, start, W, n):
    seqs, score = start[None], torch.zeros(1)
    for _ in range(n):
        lp, tok = step(seqs).topk(1, -1)
        seqs, score = torch.cat([seqs, tok], 1), score + lp[:, 0]
    i = score.argmax()
    return seqs[i], score[i].item()

=== problem temperature
title: One knob from certain to random
node: score.infer
also: score.math
stage: complete
load: 1/1
minutes: 5
tags: numerics math

--- brief
Fill the gaps in `probs(logits, temperature)`, which returns next-token probabilities for logits of shape $(\ldots, \ax{V})$.

- Divide the logits by the temperature, then softmax over the vocabulary.
- `temperature=0` means greedy: probability 1 on the largest logit, 0 elsewhere. Do not divide by zero.

--- goals
- Know what temperature does to a distribution
- Treat the limit case explicitly

--- starter
import torch
import torch.nn.functional as F

def probs(logits, temperature=1.0):
    if temperature == 0:
        best = ...                                   # index of the largest logit
        return F.one_hot(best, logits.size(-1)).float()
    return ...                                       # the general case

--- solution
import torch
import torch.nn.functional as F

def probs(logits, temperature=1.0):
    if temperature == 0:
        best = logits.argmax(-1)
        return F.one_hot(best, logits.size(-1)).float()
    return (logits / temperature).softmax(-1)

--- tests
def test_temperature_one():
    z = torch.randn(3, 6)
    close(probs(z, 1.0), z.softmax(-1), msg='temperature 1')

def test_greedy():
    close(probs(torch.tensor([[1., 3., 2.]]), 0), torch.tensor([[0., 1., 0.]]), msg='temperature 0')

def test_low_is_sharper():
    z = torch.tensor([1., 2., 3.])
    true(probs(z, 0.5)[2] > probs(z, 1.0)[2] > probs(z, 2.0)[2], 'A lower temperature should give the best token more probability.', 'math')

def hidden_ratio():
    z = torch.tensor([0., 1.]); p = probs(z, 0.25)
    close(p[1] / p[0], 54.59815, tol=1e-3, msg='ratio of the two probabilities at temperature 0.25')

--- hints
- `argmax(-1)` works for any number of leading axes.
- Divide first, softmax second.

--- why
The ratio of two probabilities is $e^{(z_i - z_j)/\tau}$. Halving $\tau$ squares every ratio. So a temperature does not add or remove tokens and never changes their order. It only decides how much the differences count.

--- walkthrough
As $\tau\to 0$ all probability moves to the largest logit, as $\tau\to\infty$ the distribution becomes uniform. In 32-bit numbers a tiny temperature such as $10^{-40}$ overflows, which is why 0 is a separate case.

--- mistakes
- [math] Multiplying by the temperature turns the knob the wrong way round.
- [numerics] Replacing 0 by a very small number instead of using the argmax.

=== problem top-k-top-p
title: Cut off the tail
node: score.infer
also: score.math
stage: scratch
load: 2/3
minutes: 13
tags: index math

--- brief
Thousands of unlikely tokens together hold real probability, and each one can derail a text. Two filters remove them.

`filter_logits(logits, k=None, p=None)` takes $(\ax{B}, \ax{V})$ logits and returns a copy in which removed tokens are `-inf`.

- `k`: keep the `k` largest logits of each row. If `k` is larger than $\ax{V}$, keep all.
- `p`: sort the tokens by probability and keep the **smallest** set whose total reaches `p`. The token that crosses the threshold is kept, so at least one survives.
- If both are given, apply `k` first and compute the probabilities for `p` from the filtered logits.

Kept logits are unchanged and stay in their place. No loops.

--- goals
- Filter in sorted order and write back in the original order
- Get the boundary token right

--- starter
import torch

def filter_logits(logits, k=None, p=None):
    raise NotImplementedError

--- solution
import torch

def filter_logits(logits, k=None, p=None):
    z = logits.clone()
    if k is not None:
        kth = z.topk(min(k, z.size(-1)), dim=-1).values[:, -1:]        # smallest value that stays
        z = z.masked_fill(z < kth, float('-inf'))
    if p is not None:
        s, order = z.sort(dim=-1, descending=True)
        q = s.softmax(-1)
        before = q.cumsum(-1) - q                                      # probability of all better tokens
        drop = before >= p
        z = z.masked_fill(torch.zeros_like(drop).scatter(-1, order, drop), float('-inf'))
    return z

--- tests
P = torch.tensor([[0.1, 0.4, 0.05, 0.3, 0.15]])
kept = lambda z: (z > float('-inf')).long()

def test_top_k():
    eq(kept(filter_logits(P.log(), k=2)), torch.tensor([[0, 1, 0, 1, 0]]), 'kept tokens for k=2')

def test_top_p_keeps_the_crossing_token():
    m = kept(filter_logits(P.log(), p=0.6))
    true(m[0, 3] == 1, 'The set {0.4} has only reached 0.4. The next token must be kept to reach 0.6.', 'index')
    eq(m, torch.tensor([[0, 1, 0, 1, 0]]), 'kept tokens for p=0.6')

def test_kept_logits_are_unchanged():
    z = torch.randn(2, 6); f = filter_logits(z, k=3)
    close(f[f > float('-inf')], z[f > float('-inf')], msg='kept logits')

def hidden_never_empty():
    eq(kept(filter_logits(P.log(), p=0.01)), torch.tensor([[0, 1, 0, 0, 0]]), 'a tiny p keeps the best token')

def hidden_batch_and_both():
    z = 2 * torch.randn(4, 30)
    for k, p in ((None, 0.8), (5, None), (10, 0.7), (100, 0.5)):
        eq(kept(filter_logits(z, k, p)), kept(ref.filter_logits(z, k, p)), f'kept tokens for k={k}, p={p}')

def hidden_input_untouched():
    z = torch.randn(1, 5); c = z.clone(); filter_logits(z, k=1)
    close(z, c, msg='the input after the call')

--- hints
- For `k`, compare every logit with the `k`-th largest of its row.
- For `p`, sort in descending order. A token stays if the total of all tokens *before* it is still below `p`.
- To undo the sort, scatter the sorted decisions back with the sort indices: `torch.zeros_like(drop).scatter(-1, order, drop)`.

--- why
Top-k uses a fixed number, whatever the shape of the distribution. After "The capital of France is" one token is plenty, after "I like" fifty are reasonable. Top-p adapts: it keeps few tokens when the model is sure and many when it is not.

--- walkthrough
`before = cumsum - q` is the whole trick. With the plain cumulative sum the crossing token would fail the test, and for a confident model nothing would survive at all.

--- mistakes
- [index] Applying the sorted mask to unsorted logits removes the wrong tokens.
- [math] Filtering before dividing by the temperature gives another set for top-p than doing it after. Most libraries apply the temperature first.

--- further
- Add min-p: keep every token with at least a share $m$ of the probability of the best one. It is two lines.

--- wrong index
import torch
def filter_logits(logits, k=None, p=None):
    z = logits.clone()
    if k is not None:
        z = z.masked_fill(z < z.topk(min(k, z.size(-1)), -1).values[:, -1:], float('-inf'))
    if p is not None:
        s, o = z.sort(-1, descending=True)
        drop = s.softmax(-1).cumsum(-1) > p
        z = z.masked_fill(torch.zeros_like(drop).scatter(-1, o, drop), float('-inf'))
    return z

=== problem kv-cache-attention
title: Never compute the past twice
node: trade.infer
also: shape.tfm next.infer
stage: combine
load: 3/3
minutes: 17
tags: shape mask index

--- brief
Add a cache to causal attention. `CachedAttention(C, H)` owns `qkv`: `nn.Linear(C, 3 * C, bias=False)` and `proj`: `nn.Linear(C, C, bias=False)`.

`forward(x, cache=None)` returns `(y, cache)`:

- `x` $(\ax{B}, \ax{T}, \ax{C})$ holds only the **new** tokens.
- `cache` is `None` or a pair `(k, v)`, each $(\ax{B}, \ax{H}, P, D)$, from `P` earlier tokens. The returned pair has length $P + \ax{T}$.
- New token `i` sees all old tokens and new tokens up to `i`.

Feeding a text in any pieces must give the same outputs as feeding it at once: prefill with many tokens, then decode with one, or anything between.

--- goals
- Separate what must be recomputed from what can be stored
- Prove that caching changes the cost and not the result

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class CachedAttention(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.proj = nn.Linear(C, C, bias=False)

    def forward(self, x, cache=None):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class CachedAttention(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.proj = nn.Linear(C, C, bias=False)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = [t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, dim=-1)]
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)                       # (B, H, P + T, D)
            v = torch.cat([cache[1], v], dim=2)
        S = k.size(2)
        keep = torch.ones(T, S, dtype=torch.bool).tril(S - T)         # all of the past, then a triangle
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        return self.proj(y.transpose(1, 2).reshape(B, T, C)), (k, v)

--- tests
def setup_(C=16, H=4):
    m, r = CachedAttention(C, H), ref.CachedAttention(C, H)
    m.load_state_dict(r.state_dict())
    return m, r

def run(m, x, cuts):
    out, cache = [], None
    for part in x.split(cuts, dim=1):
        y, cache = m(part, cache); out.append(y)
    return torch.cat(out, 1), cache

def test_without_cache():
    m, r = setup_(); x = torch.randn(2, 6, 16)
    y, (k, v) = m(x)
    close(y, r(x)[0], msg='one full pass'); shape(k, (2, 4, 6, 4), 'cached keys')

def test_one_token_at_a_time():
    m, _ = setup_(); x = torch.randn(2, 6, 16)
    y, (k, v) = run(m, x, [1] * 6)
    close(y, m(x)[0], msg='six single tokens against one full pass'); shape(v, (2, 4, 6, 4), 'cached values')

def test_prefill_then_decode():
    m, _ = setup_(); x = torch.randn(1, 8, 16)
    close(run(m, x, [5, 1, 1, 1])[0], m(x)[0], msg='prefill of 5, then single tokens')

def hidden_any_chunks():
    m, _ = setup_(); x = torch.randn(1, 9, 16)
    y = run(m, x, [2, 4, 3])[0]
    true(torch.allclose(y, m(x)[0], atol=1e-5), 'Chunks of 2, 4 and 3 tokens give other outputs than one pass. Look at the mask of a chunk that has a past.', 'mask')

--- hints
- Old tokens never change their keys and values, because causal attention hides the future from them. Only the new tokens need a forward pass.
- Join along the time axis, which is axis 2 after the split into heads.
- The mask is $\ax{T}$ rows by $S = P + \ax{T}$ columns: `torch.ones(T, S).bool().tril(S - T)`.

--- why
Without a cache, token $n$ costs a pass over $n$ tokens, so $N$ tokens cost $1 + 2 + \dots + N \approx N^2/2$ token passes. With a cache they cost $N$. The price is memory: $2\ax{C}$ numbers per layer and token, held until the answer is finished.

--- walkthrough
For a single new token the mask is one row of ones, and you could leave it out. For a chunk with a past it is a rectangle followed by a triangle. `is_causal=True` is right only without a past, when queries and keys start at the same position.

--- mistakes
- [mask] `is_causal=True` during decoding: the only query is row 0 of the triangle and may see the first key alone.
- [shape] Joining along axis 1 mixes heads.
- [index] Forgetting to return the *grown* cache.

--- faster
`torch.cat` copies the whole cache at each step. Production code allocates the full length once and writes into slices.

--- further
- Count: how many bytes does the cache need for 32 layers, $\ax{C}=4096$, 8000 tokens, 2 bytes per number?

--- wrong mask
import torch
import torch.nn as nn
import torch.nn.functional as F
class CachedAttention(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.qkv, self.proj = nn.Linear(C, 3 * C, bias=False), nn.Linear(C, C, bias=False)
    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = [t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, -1)]
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        return self.proj(y.transpose(1, 2).reshape(B, T, C)), (k, v)

=== problem cache-position-bug
title: Fluent for one word, then nonsense
node: trade.infer
also: place.tfm next.infer
stage: debug
load: 3/2
minutes: 12
tags: index mask

--- brief
This small decoder has a cache. Without the cache it generates good text. With it, the first new token is right and everything after that is wrong. Loss curves cannot show the problem, because training never uses the cache.

Find and fix the **two** bugs in `forward`. The interface stays: `forward(idx, cache=None)` returns `(logits, cache)`, where `cache` is a pair `(k, v)` of $(\ax{B}, P, \ax{C})$ tensors. Any split of a text into pieces must give the same logits.

--- goals
- Find the hidden assumption "this input starts at position 0"
- Use the full pass as the reference for the cached one

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class Decoder(nn.Module):
    def __init__(self, V, C, T_max):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, C), nn.Embedding(T_max, C)
        self.q, self.k, self.v = nn.Linear(C, C), nn.Linear(C, C), nn.Linear(C, C)
        self.head = nn.Linear(C, V)

    def forward(self, idx, cache=None):
        T = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(T))
        q, k, v = self.q(x), self.k(x), self.v(x)
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=1), torch.cat([cache[1], v], dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.head(x + y), (k, v)

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class Decoder(nn.Module):
    def __init__(self, V, C, T_max):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, C), nn.Embedding(T_max, C)
        self.q, self.k, self.v = nn.Linear(C, C), nn.Linear(C, C), nn.Linear(C, C)
        self.head = nn.Linear(C, V)

    def forward(self, idx, cache=None):
        T = idx.size(1)
        P = 0 if cache is None else cache[0].size(1)                    # tokens already seen
        x = self.tok(idx) + self.pos(torch.arange(P, P + T))
        q, k, v = self.q(x), self.k(x), self.v(x)
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=1), torch.cat([cache[1], v], dim=1)
        keep = torch.ones(T, P + T, dtype=torch.bool).tril(P)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        return self.head(x + y), (k, v)

--- tests
def pieces(m, idx, cuts):
    out, cache = [], None
    for p in idx.split(cuts, dim=1):
        z, cache = m(p, cache); out.append(z)
    return torch.cat(out, 1)

def test_full_pass_is_unchanged():
    m, r = Decoder(20, 16, 12), ref.Decoder(20, 16, 12); m.load_state_dict(r.state_dict())
    idx = torch.randint(20, (2, 7))
    close(m(idx)[0], r(idx)[0], msg='without a cache')

def test_decode_one_by_one():
    m = Decoder(20, 16, 12); idx = torch.randint(20, (2, 7))
    full, cached = m(idx)[0], pieces(m, idx, [1] * 7)
    bad = (~torch.isclose(full, cached, atol=1e-4)).any(-1).any(0).nonzero().flatten().tolist()
    true(not bad, f'The cached logits differ from the full pass at positions {bad}.', 'index')

def hidden_chunk_with_a_past():
    m = Decoder(20, 16, 12); idx = torch.randint(20, (1, 9))
    true(torch.allclose(pieces(m, idx, [3, 4, 2]), m(idx)[0], atol=1e-4), 'Pieces of 3, 4 and 2 tokens differ from the full pass.', 'mask')

--- hints
- Which position does the second token get when it is fed alone?
- Print the $1\times S$ mask that `is_causal=True` builds for one query and $S$ keys.
- `P = cache[0].size(1)` is the number of tokens already seen. Both repairs need it.

--- why
Position is a property of the token in the text, not of its row in this call. The first bug gives every new token the embedding of position 0. The second lets a single query look at key 0 only, because the triangle is aligned to the top left corner.

--- walkthrough
The position lookup alone would explain "first token right, then wrong". So would the mask. After you have fixed one, the symptom stays the same, which tempts people to undo a correct repair. Compare the logits with the full pass after each change, not the generated text.

--- mistakes
- [index] Storing a counter in the module. It survives the end of a request and poisons the next one.
- [mask] Dropping the mask altogether works for single tokens and fails for chunks.

--- further
- Rewrite the model with RoPE. Where does the offset go now?

=== problem kv-memory
title: How many users fit?
node: trade.infer
also: rank.tfm lookup.infer
stage: predict
load: 1/1
minutes: 7
tags: math

--- brief
Estimate the memory of a KV cache before you rent a GPU.

- `kv_bytes(L, G, D, T, bytes_per=2)`: bytes for one sequence of `T` tokens in a model with `L` layers, `G` key-value heads of size `D`.
- `users(gpu_bytes, weight_bytes, L, G, D, T, bytes_per=2, reserve=0.1)`: how many sequences of length `T` fit at the same time, after the weights are loaded and the share `reserve` of the whole GPU memory is kept free. Return an int, never negative.

--- goals
- See why memory, not compute, limits the batch size of a server

--- starter
def kv_bytes(L, G, D, T, bytes_per=2):
    raise NotImplementedError

def users(gpu_bytes, weight_bytes, L, G, D, T, bytes_per=2, reserve=0.1):
    raise NotImplementedError

--- solution
def kv_bytes(L, G, D, T, bytes_per=2):
    return 2 * L * G * D * T * bytes_per                      # 2 for keys and values

def users(gpu_bytes, weight_bytes, L, G, D, T, bytes_per=2, reserve=0.1):
    free = gpu_bytes * (1 - reserve) - weight_bytes
    return max(0, int(free // kv_bytes(L, G, D, T, bytes_per)))

--- tests
GB = 1e9

def test_one_sequence():
    eq(kv_bytes(32, 32, 128, 1), 524288, 'bytes per token of a 7B model with 32 full heads')

def test_users():
    eq(users(24 * GB, 14 * GB, 32, 32, 128, 4096), 3, 'full heads on 24 GB')
    eq(users(24 * GB, 14 * GB, 32, 4, 128, 4096), 28, 'four key-value heads on 24 GB')

def hidden_weights_do_not_fit():
    eq(users(8 * GB, 14 * GB, 32, 32, 128, 100), 0, 'weights larger than the GPU')

def hidden_precision():
    eq(kv_bytes(2, 3, 4, 5, 1) * 2, kv_bytes(2, 3, 4, 5, 2), 'bytes per number')

--- hints
- Every layer stores keys **and** values.
- Free memory is `gpu_bytes * (1 - reserve) - weight_bytes`.

--- why
A 7B model with full heads needs half a megabyte per token. A conversation of 4096 tokens fills 2.1 GB, a seventh of the weights. Three users exhaust a 24 GB card that could compute for many more. With 4 key-value heads the same card serves 28.

--- walkthrough
This one formula explains most of the inference research of recent years: grouped queries attack $G$, latent attention attacks $G D$, windows attack $\ax{T}$, quantised caches attack the bytes, and paged memory makes sure that only tokens that exist are paid for.

--- mistakes
- [math] Forgetting the factor 2.
- [math] Using the number of query heads for a grouped model.

--- wrong
def kv_bytes(L, G, D, T, bytes_per=2):
    return L * G * D * T * bytes_per
def users(gpu_bytes, weight_bytes, L, G, D, T, bytes_per=2, reserve=0.1):
    return max(0, int((gpu_bytes * (1 - reserve) - weight_bytes) // kv_bytes(L, G, D, T, bytes_per)))
