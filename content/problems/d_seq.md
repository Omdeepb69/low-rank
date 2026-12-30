=== problem pad-and-mask
title: From ragged lists to a rectangle
node: shape.seq
stage: component
load: 2/2
minutes: 12
tags: shape mask dtype

--- brief
Sentences have different lengths. Tensors do not.

- `pad(seqs, value=0)`: `seqs` is a list of lists of ints. Return `(ids, lengths)`, both int64: `ids` is $(\ax{B}, \ax{T})$ with `T` the longest length, padded **on the right**.
- `make_mask(lengths, T)`: bool, $(\ax{B}, \ax{T})$, `True` at real tokens. No loops.
- `masked_mean(x, mask)`: `x` is $(\ax{B}, \ax{T}, \ax{C})$. Average over the real positions of each sequence. Return $(\ax{B}, \ax{C})$. An empty sequence gives zeros.
- `last(x, lengths)`: the features at the last **real** position of each sequence, $(\ax{B}, \ax{C})$.

--- goals
- Carry a mask next to every padded tensor
- Reduce over time without counting padding

--- starter
import torch

def pad(seqs, value=0):
    raise NotImplementedError

def make_mask(lengths, T):
    raise NotImplementedError

def masked_mean(x, mask):
    raise NotImplementedError

def last(x, lengths):
    raise NotImplementedError

--- solution
import torch

def pad(seqs, value=0):
    lengths = torch.tensor([len(s) for s in seqs])
    ids = torch.full((len(seqs), int(lengths.max())), value, dtype=torch.long)
    for row, s in zip(ids, seqs):
        row[:len(s)] = torch.tensor(s, dtype=torch.long)
    return ids, lengths

def make_mask(lengths, T):
    return torch.arange(T, device=lengths.device) < lengths[:, None]      # (T,) against (B, 1)

def masked_mean(x, mask):
    m = mask[..., None].to(x.dtype)                                       # (B, T, 1)
    return (x * m).sum(1) / m.sum(1).clamp(min=1)

def last(x, lengths):
    return x[torch.arange(len(x)), lengths - 1]

--- tests
def test_pad():
    ids, n = pad([[5, 6, 7], [8], [9, 1]], value=0)
    close(ids, torch.tensor([[5, 6, 7], [8, 0, 0], [9, 1, 0]]), msg='ids')
    close(n, torch.tensor([3, 1, 2]), msg='lengths')
    eq(ids.dtype, torch.int64, 'dtype of ids')

def test_mask():
    m = make_mask(torch.tensor([3, 1, 2]), 3)
    eq(m.dtype, torch.bool, 'dtype of the mask')
    eq(m.tolist(), [[True, True, True], [True, False, False], [True, True, False]], 'mask')

def test_mean_ignores_padding():
    x = torch.tensor([[[2.], [4.], [100.]]])
    got = masked_mean(x, torch.tensor([[True, True, False]]))
    if got is not None and got.numel() == 1:
        true(abs(float(got) - 2) > 1e-4, 'You divided by T = 3. Divide by the number of real tokens, 2.', 'mask')
        true(float(got) < 30, 'The padded position took part in the sum.', 'mask')
    close(got, torch.tensor([[3.]]), msg='mean of 2 and 4')

def test_last():
    x = torch.arange(12.).view(2, 3, 2)
    close(last(x, torch.tensor([3, 1])), torch.stack([x[0, 2], x[1, 0]]), msg='last real position')

def hidden_padding_content_is_irrelevant():
    x = torch.randn(3, 5, 4)
    m = make_mask(torch.tensor([5, 2, 3]), 5)
    y = x.clone()
    y[~m] = 1e6
    close(masked_mean(y, m), masked_mean(x, m), msg='mean after changing the padding')

def hidden_empty_sequence():
    m = make_mask(torch.tensor([0, 2]), 2)
    close(masked_mean(torch.ones(2, 2, 3), m), torch.tensor([[0., 0., 0.], [1., 1., 1.]]), msg='a sequence without tokens')

def hidden_pad_value():
    close(pad([[1], [2, 3]], value=-100)[0], torch.tensor([[1, -100], [2, 3]]), msg='padding with -100')

--- hints
- Position `t` is real when `t < length`. Compare one row of positions with one column of lengths.
- `torch.arange(T) < lengths[:, None]` broadcasts to $(\ax{B}, \ax{T})$. The mask needs one more axis to line up with the features.
- `last` pairs row `b` with position `lengths[b] - 1`: `x[torch.arange(B), lengths - 1]`.

--- why
$$\bar{x}_{bc} = \frac{\sum_t m_{bt}\,x_{btc}}{\sum_t m_{bt}}$$

The mask appears twice. Leaving it out of the denominator shrinks the average of short sequences, by a different factor in every row and in every batch.

--- walkthrough
Padding on the right leaves the real tokens at positions 0, 1, 2, and so on, which positional tables expect. `x[:, -1]` would return padding for every sequence but the longest.

--- mistakes
- [mask] `(x * m).mean(1)` divides by $\ax{T}$.
- [index] Taking `x[:, -1]` as the summary of a padded sequence.
- [shape] Multiplying $(\ax{B}, \ax{T}, \ax{C})$ by $(\ax{B}, \ax{T})$ without the extra axis.

--- faster
Sort sentences by length and batch neighbours together. That often halves the padding. `torch.nn.utils.rnn.pad_sequence` replaces the loop.

--- further
- For generation, language models pad on the **left**. Why?

--- wrong mask
import torch
def pad(seqs, value=0):
    T = max(map(len, seqs))
    return torch.tensor([s + [value] * (T - len(s)) for s in seqs]), torch.tensor([len(s) for s in seqs])
def make_mask(lengths, T): return torch.arange(T) < lengths[:, None]
def masked_mean(x, mask): return (x * mask[..., None]).mean(1)
def last(x, lengths): return x[:, -1]

=== problem bigram-by-counting
title: A language model without a gradient
node: next.seq
also: surprise.seq sample.py
stage: scratch
load: 2/2
minutes: 15
tags: index math shape

--- brief
`ids` is a long 1-D int64 tensor of character ids. The model knows one thing: how often each character follows another.

- `counts(ids, V)`: $(\ax{V}, \ax{V})$ float tensor. Entry `[a, b]` is how often `b` comes directly after `a`. No Python loops.
- `log_probs(N, k=1.0)`: add `k` to every count, normalise each **row**, return the logarithm.
- `nll(logp, ids)`: average surprise per predicted character, in nats, as a scalar.
- `generate(logp, start, n, g)`: sample `n` characters one after the other with `torch.multinomial(..., generator=g)`. Return a list of `n` ints without the start.

--- goals
- Build the simplest model of $p(x_t \mid x_{t-1})$
- See training as counting, and generation as repeated sampling

--- starter
import torch

def counts(ids, V):
    raise NotImplementedError

def log_probs(N, k=1.0):
    raise NotImplementedError

def nll(logp, ids):
    raise NotImplementedError

def generate(logp, start, n, g):
    raise NotImplementedError

--- solution
import torch

def counts(ids, V):
    pair = ids[:-1] * V + ids[1:]                      # one number for each pair (a, b)
    return torch.bincount(pair, minlength=V * V).view(V, V).float()

def log_probs(N, k=1.0):
    N = N + k
    return (N / N.sum(dim=1, keepdim=True)).log()

def nll(logp, ids):
    return -logp[ids[:-1], ids[1:]].mean()

def generate(logp, start, n, g):
    out, a = [], start
    for _ in range(n):
        a = int(torch.multinomial(logp[a].exp(), 1, generator=g))
        out.append(a)
    return out

--- tests
def test_counts():
    ids = torch.tensor([0, 1, 0, 1, 2])
    close(counts(ids, 3), torch.tensor([[0., 2., 0.], [1., 0., 1.], [0., 0., 0.]]), msg='counts for 0 1 0 1 2')

def test_rows_are_distributions():
    p = log_probs(torch.tensor([[0., 3.], [1., 5.]]), k=1.0).exp()
    if tuple(p.shape) == (2, 2) and torch.allclose(p.sum(0), torch.ones(2)) and not torch.allclose(p.sum(1), torch.ones(2)):
        true(False, 'The columns sum to 1. Each row must, because the row is the character you already know.', 'shape')
    close(p, torch.tensor([[.2, .8], [.25, .75]]), msg='probabilities')

def test_nll_of_a_uniform_model():
    logp = torch.full((4, 4), 0.25).log()
    close(nll(logp, torch.tensor([0, 3, 2, 1, 1])), 1.3863, msg='log 4')

def hidden_smoothing_keeps_it_finite():
    N = counts(torch.tensor([0, 1, 0, 1]), 3)
    true(torch.isfinite(nll(log_probs(N), torch.tensor([2, 2, 0]))), 'An unseen pair has infinite surprise. Add k before normalising.', 'numerics')

def hidden_beats_guessing_on_real_text():
    import lab
    s = lab.text()[:20000]
    chars = {c: i for i, c in enumerate(sorted(set(s)))}
    ids, V = torch.tensor([chars[c] for c in s]), len(chars)
    a = nll(log_probs(counts(ids, V)), ids)
    close(a, ref.nll(ref.log_probs(ref.counts(ids, V)), ids), msg='loss on Shakespeare')

def hidden_generate():
    logp = torch.tensor([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]).log()
    eq(generate(logp, 0, 5, torch.Generator().manual_seed(0)), [1, 2, 0, 1, 2], 'a chain without choice')

--- hints
- `ids[:-1]` and `ids[1:]` are the pairs. Give each pair one number, `a * V + b`, and count numbers.
- `torch.bincount(pair, minlength=V * V).view(V, V)`. Then `sum(dim=1, keepdim=True)` for the rows.
- The surprise of every transition is one indexing step: `-logp[ids[:-1], ids[1:]]`.

--- why
The counts are the maximum-likelihood solution. Minimise $-\sum_b n_{ab}\log p_{ab}$ with $\sum_b p_{ab} = 1$ and you get

$$p_{ab} = \frac{n_{ab}}{\sum_{b'} n_{ab'}}$$

Gradient descent on a $\ax{V}\times\ax{V}$ table of logits reaches the same place, slowly.

--- walkthrough
`keepdim=True` keeps the row sums as a column. Without it, `(V,)` lines up with the last axis, and each **column** would be divided. The model is a table, so generation only looks at the last character: `logp[a]`.

--- mistakes
- [shape] Forgetting `keepdim=True`. The result is still $\ax{V}\times\ax{V}$ and silently wrong.
- [numerics] No smoothing. One unseen pair makes the loss infinite.

--- further
- A trigram model has $\ax{V}^3$ entries. With 61 characters and 120 000 characters of text, how many counts does each row get on average?

--- wrong shape
import torch
def counts(ids, V):
    return torch.bincount(ids[:-1] * V + ids[1:], minlength=V * V).view(V, V).float()
def log_probs(N, k=1.0):
    N = N + k
    return (N / N.sum(dim=0, keepdim=True)).log()
def nll(logp, ids): return -logp[ids[:-1], ids[1:]].mean()
def generate(logp, start, n, g):
    out, a = [], start
    for _ in range(n):
        a = int(torch.multinomial(logp[a].exp(), 1, generator=g)); out.append(a)
    return out

=== problem context-window-lm
title: A neural language model with a real context
node: next.seq
also: embed.torch surprise.torch
stage: torch
load: 3/3
minutes: 18
tags: shape index view

--- brief
A count table cannot grow beyond a few characters of context. An embedding plus an MLP can.

- `windows(ids, K)`: from the 1-D tensor `ids` of length $n$, build `x` $(n-K, K)$ and `y` $(n-K,)$. Row `i` of `x` holds `ids[i : i+K]` and `y[i]` is the character after it. No Python loops.
- `WindowLM(V, K, C, hidden)`: embed each of the `K` characters with one shared `nn.Embedding(V, C)`, concatenate the embeddings, linear to `hidden`, tanh, linear to `V` logits. `forward(x)` maps $(\ax{B}, K)$ to $(\ax{B}, \ax{V})$.

Call the layers `emb`, `h`, `out`.

--- goals
- Turn one long text into many training examples
- Share one embedding table over all positions

--- starter
import torch
import torch.nn as nn

def windows(ids, K):
    raise NotImplementedError

class WindowLM(nn.Module):
    def __init__(self, V, K, C, hidden):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

def windows(ids, K):
    x = ids.unfold(0, K, 1)[:-1]              # (n-K+1, K), and the last window has no target
    return x, ids[K:]

class WindowLM(nn.Module):
    def __init__(self, V, K, C, hidden):
        super().__init__()
        self.emb = nn.Embedding(V, C)
        self.h = nn.Linear(K * C, hidden)
        self.out = nn.Linear(hidden, V)

    def forward(self, x):
        e = self.emb(x).flatten(1)            # (B, K, C) -> (B, K*C)
        return self.out(torch.tanh(self.h(e)))

--- tests
def test_windows():
    x, y = windows(torch.arange(6), 3)
    close(x, torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4]]), msg='x')
    close(y, torch.tensor([3, 4, 5]), msg='y')

def test_shapes():
    m = WindowLM(V=11, K=4, C=6, hidden=32)
    shape(m(torch.randint(0, 11, (5, 4))), (5, 11), 'logits')
    eq(sum(p.numel() for p in m.parameters()), 11 * 6 + 24 * 32 + 32 + 32 * 11 + 11, 'parameters')

def hidden_order_matters():
    m = WindowLM(11, 3, 6, 16)
    a, b = m(torch.tensor([[1, 2, 3]])), m(torch.tensor([[3, 2, 1]]))
    true((a - b).abs().max() > 1e-5, 'Reversing the context does not change the prediction. Concatenate the embeddings instead of averaging them.', 'logic')

def hidden_beats_the_bigram():
    import lab
    s = lab.text()[:30000]
    chars = sorted(set(s))
    ids = torch.tensor([chars.index(c) for c in s])
    x, y = windows(ids, 6)
    m = WindowLM(len(chars), 6, 12, 96)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-3)
    for _ in range(500):
        j = torch.randint(0, len(x), (128,))
        loss = nn.functional.cross_entropy(m(x[j]), y[j])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        final = nn.functional.cross_entropy(m(x[:4000]), y[:4000])
    true(final < 2.3, 'After 500 steps the loss is %.2f. Six characters of context should get below 2.3.' % final, 'logic')

--- hints
- `Tensor.unfold(0, K, 1)` slides a window of length `K` along axis 0. How many windows have a next character?
- `nn.Embedding` accepts any integer shape and adds one axis: $(\ax{B}, K) \to (\ax{B}, K, \ax{C})$.
- Drop the last window with `[:-1]`, take the targets as `ids[K:]`, and use `flatten(1)` after the embedding.

--- why
A table over 6 characters would need $61^6 \approx 5\cdot10^{10}$ rows, nearly all of them empty. The network has a few thousand weights and **generalises**: contexts whose embeddings are close get similar predictions, even if one of them was never seen.

--- walkthrough
`unfold` returns a view, so no text is copied. The same embedding table serves all positions. What tells the positions apart is the linear layer after the concatenation, which has its own weights for each of the `K` slots.

--- mistakes
- [index] Off by one: `y = ids[K-1:]` asks the model to repeat its last input. The loss gets suspiciously close to zero.
- [shape] Averaging the embeddings, which forgets the order.

--- further
- Print the nearest neighbours of the letter `a` in the trained table. Which letters behave alike?
- The number of weights in `h` grows with `K`. Which architecture removes that?

--- wrong shape
import torch
import torch.nn as nn
def windows(ids, K):
    x = ids.unfold(0, K, 1)
    return x, ids[K - 1:]
class WindowLM(nn.Module):
    def __init__(self, V, K, C, hidden):
        super().__init__()
        self.emb = nn.Embedding(V, C)
        self.h = nn.Linear(K * C, hidden)
        self.out = nn.Linear(hidden, V)
    def forward(self, x):
        return self.out(torch.tanh(self.h(self.emb(x).flatten(1))))

=== problem honest-perplexity
title: One number for a whole test set
node: surprise.seq
also: shape.seq
stage: component
load: 2/2
minutes: 10
tags: math mask logic

--- brief
Perplexity is $\exp$ of the average surprise per token. The word *per token* hides two traps.

`perplexity(batches)` receives a list of `(logits, targets)`:

- `logits`: $(\ax{B}, \ax{T}, \ax{V})$, unnormalised
- `targets`: $(\ax{B}, \ax{T})$ int64, with `-100` at padding, which does not count

Batches differ in size and in padding. Return a float: the perplexity of the **whole set**. If there is no real token, return `nan`.

Also write `bits_per_byte(nats, chars_per_token)`: convert a loss in nats per token into bits per character.

--- goals
- Average over tokens, not over batches
- Exponentiate last

--- starter
import math
import torch
import torch.nn.functional as F

def perplexity(batches):
    raise NotImplementedError

def bits_per_byte(nats, chars_per_token):
    raise NotImplementedError

--- solution
import math
import torch
import torch.nn.functional as F

def perplexity(batches):
    total, n = 0.0, 0
    for logits, targets in batches:
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100, reduction='sum')
        total += loss.item()
        n += int((targets != -100).sum())
    return math.exp(total / n) if n else float('nan')

def bits_per_byte(nats, chars_per_token):
    return nats / math.log(2) / chars_per_token

--- tests
def test_uniform_model():
    y = torch.randint(0, 50, (2, 7))
    close(perplexity([(torch.zeros(2, 7, 50), y)]), 50., tol=1e-3, msg='a model that knows nothing about 50 symbols')

def test_unequal_batches():
    sure = torch.full((1, 1, 4), -50.)
    sure[0, 0, 2] = 50.
    b1 = (sure, torch.tensor([[2]]))                          # one token, no surprise
    b2 = (torch.zeros(1, 3, 4), torch.tensor([[0, 1, 2]]))    # three tokens, log 4 each
    got = perplexity([b1, b2])
    true(abs(got - 2.0) > 1e-3, 'You averaged the batch losses. A batch with one token then counts as much as a batch with three.', 'math')
    true(abs(got - 2.5) > 1e-3, 'You averaged perplexities. Average the losses first and take exp once at the end.', 'math')
    close(got, 4 ** 0.75, tol=1e-3, msg='four tokens in total')

def hidden_padding():
    logits, y = torch.randn(2, 5, 8), torch.randint(0, 8, (2, 5))
    y[1, 2:] = -100
    want = math.exp(F.cross_entropy(logits.flatten(0, 1), y.flatten()).item())
    close(perplexity([(logits, y)]), want, tol=1e-3, msg='padded targets')

def hidden_nothing_to_predict():
    true(math.isnan(perplexity([(torch.zeros(1, 2, 3), torch.full((1, 2), -100))])), 'Without real tokens the answer is nan, not a crash.', 'numerics')

def hidden_bits():
    close(bits_per_byte(math.log(2) * 8, 4), 2.0, msg='8 bits per token, 4 characters per token')

--- hints
- Keep two running numbers over the whole set: total surprise and total tokens.
- `F.cross_entropy(..., reduction='sum', ignore_index=-100)` gives the first. `(targets != -100).sum()` gives the second.
- `math.exp(total / n)`, once, after the loop.

--- why
$$\mathrm{PPL} = \exp\!\Big(\frac{1}{N}\sum_{i} -\log p_i\Big)$$

This is the inverse of the geometric mean of the probabilities. Since $\exp$ is convex, the mean of exponentials is at least the exponential of the mean, so averaging perplexities reports a number that is too high.

--- walkthrough
Logits must be flattened to $(\ax{B}\ax{T}, \ax{V})$ because `cross_entropy` wants classes on axis 1. Dividing nats by $\log 2$ gives bits, and dividing by characters per token makes models with different tokenisers comparable.

--- mistakes
- [math] Averaging per-batch means, or per-batch perplexities.
- [mask] Counting padded positions in `n`.
- [logic] Comparing perplexities of models with different vocabularies. The tokens differ, so the numbers do too.

--- further
- A model has perplexity 20 per token at 4.5 characters per token. Another has 5 per token at 2 characters. Which compresses text better?

--- wrong math
import math
import torch
import torch.nn.functional as F
def perplexity(batches):
    p = [math.exp(F.cross_entropy(l.flatten(0, 1), t.flatten()).item()) for l, t in batches]
    return sum(p) / len(p)
def bits_per_byte(nats, chars_per_token):
    return nats / math.log(2) / chars_per_token

=== problem skipgram-loss
title: Words by the company they keep
node: embed.seq
also: embed.math surprise.torch
stage: component
load: 3/2
minutes: 15
tags: shape sign math index

--- brief
Word2vec learns vectors by telling real neighbours from random words.

- `pairs(ids, window)`: all ordered pairs `(centre, context)` with distance 1 to `window` in a list of ints. Return an int64 tensor $(n, 2)$ in any order. Loops are fine.
- `sgns_loss(u, v_pos, v_neg)`: `u` $(\ax{B}, \ax{C})$ are centre vectors, `v_pos` $(\ax{B}, \ax{C})$ are vectors of true neighbours, `v_neg` $(\ax{B}, K, \ax{C})$ are vectors of random words. Return the mean over the batch of

$$-\log\sigma(u\cdot v^{+}) - \sum_{k} \log\sigma(-\,u\cdot v^{-}_k)$$

- `analogy(E, a, b, c)`: `E` is $(\ax{V}, \ax{C})$. Return the id whose vector has the highest **cosine** with $E_b - E_a + E_c$, never `a`, `b` or `c` themselves.

--- goals
- Replace a softmax over the whole vocabulary by a few yes or no questions
- Read directions in an embedding space

--- starter
import torch
import torch.nn.functional as F

def pairs(ids, window):
    raise NotImplementedError

def sgns_loss(u, v_pos, v_neg):
    raise NotImplementedError

def analogy(E, a, b, c):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def pairs(ids, window):
    out = []
    for i, w in enumerate(ids):
        for j in range(max(0, i - window), min(len(ids), i + window + 1)):
            if j != i:
                out.append((w, ids[j]))
    return torch.tensor(out, dtype=torch.long)

def sgns_loss(u, v_pos, v_neg):
    pos = (u * v_pos).sum(-1)                           # (B,)
    neg = torch.einsum('bc,bkc->bk', u, v_neg)          # (B, K)
    return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).mean()

def analogy(E, a, b, c):
    E = F.normalize(E, dim=-1)
    q = E[b] - E[a] + E[c]
    score = E @ q
    score[[a, b, c]] = float('-inf')
    return int(score.argmax())

--- tests
def test_pairs():
    got = sorted(map(tuple, pairs([7, 8, 9], 1).tolist()))
    eq(got, [(7, 8), (8, 7), (8, 9), (9, 8)], 'pairs with window 1')

def test_loss_with_zero_vectors():
    z = torch.zeros(3, 4)
    close(sgns_loss(z, z, torch.zeros(3, 5, 4)), 6 * 0.693147, msg='six coin flips')

def test_direction_of_the_loss():
    u = torch.tensor([[3., 0.]])
    good = sgns_loss(u, u, -u[:, None])
    bad = sgns_loss(u, -u, u[:, None])
    true(good < 0.01 and bad > 10, 'Real neighbours should be pulled together and random words pushed apart. Check the signs.', 'sign')

def hidden_values():
    u, p, n = torch.randn(4, 6), torch.randn(4, 6), torch.randn(4, 3, 6)
    close(sgns_loss(u, p, n), ref.sgns_loss(u, p, n))

def hidden_stable():
    u = torch.full((1, 2), 30.)
    close(sgns_loss(u, -u, u[:, None]), 3600., msg='very wrong and very sure')

def hidden_analogy():
    E = torch.tensor([[1., 0., 0.], [1., 1., 0.], [0., 0., 1.], [0., 1., 1.], [5., 0., 5.]])
    eq(analogy(E, 0, 1, 2), 3, 'the row that completes the parallelogram')

--- hints
- A pair of words is a yes or no question: "do these two occur together?" The logit is the dot product.
- For negatives the right answer is "no", with probability $1 - \sigma(z) = \sigma(-z)$.
- `F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)`, negated, then averaged over the batch only.

--- why
The full softmax over $\ax{V}$ words costs a sum over the vocabulary for each pair. Negative sampling replaces it by $1 + K$ logistic regressions. At the optimum $u\cdot v$ equals the pointwise mutual information of the two words, minus $\log K$, so the vectors factorise a co-occurrence matrix.

--- walkthrough
Two tables are used in training, one for centres and one for contexts. Without that split a word would be pushed to resemble itself. `F.logsigmoid` stays finite where `log(sigmoid(z))` underflows.

--- mistakes
- [sign] Using `logsigmoid(neg)`, which pulls random words closer. All vectors then collapse into one direction.
- [numerics] `torch.sigmoid(z).log()` gives `-inf` for large negative `z`.
- [index] Letting `analogy` answer with `b` or `c`, which are nearly always the closest vectors.

--- further
- Draw negatives in proportion to word frequency to the power 0.75. Why not in proportion to frequency itself?

--- wrong sign
import torch
import torch.nn.functional as F
def pairs(ids, window):
    return torch.tensor([(w, ids[j]) for i, w in enumerate(ids) for j in range(max(0, i - window), min(len(ids), i + window + 1)) if j != i])
def sgns_loss(u, v_pos, v_neg):
    pos = (u * v_pos).sum(-1)
    neg = torch.einsum('bc,bkc->bk', u, v_neg)
    return -(F.logsigmoid(pos) + F.logsigmoid(neg).sum(-1)).mean()
def analogy(E, a, b, c):
    q = F.normalize(E, dim=-1)
    s = q @ (q[b] - q[a] + q[c]); s[[a, b, c]] = float('-inf')
    return int(s.argmax())
