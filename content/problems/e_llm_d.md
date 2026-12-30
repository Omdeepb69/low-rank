=== problem moe-layer
title: A layer of specialists
node: gate.llm
also: gate.tfm score.nets
stage: torch
load: 4/3
minutes: 20
tags: index shape math
paper: paper-switch

--- brief
Build `MoE(C, hidden, E, k)`, a sparse replacement for the feed-forward net.

- `router`: `nn.Linear(C, E, bias=False)`. `experts`: an `nn.ModuleList` of `E` nets, each `nn.Sequential(nn.Linear(C, hidden), nn.SiLU(), nn.Linear(hidden, C))`.
- For every token take the `k` highest router logits and softmax **those k** into weights. The output is the weighted sum of these `k` experts. An expert may only be run on the tokens that chose it.
- `forward(x)` with `x` $(\ax{B}, \ax{T}, \ax{C})$ returns `(y, aux)`.

The balancing loss uses the softmax $P$ over **all** experts:

$$\mathrm{aux} = E\sum_{e} f_e\,\bar P_e$$

Here $f_e$ is the share of all $k\ax{B}\ax{T}$ assignments that went to expert $e$, and $\bar P_e$ is the mean of $P_e$ over the tokens.

--- goals
- Route tokens with indices instead of running everything
- Give the router a reason to spread the load

--- starter
import torch
import torch.nn as nn

class MoE(nn.Module):
    def __init__(self, C, hidden, E, k):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class MoE(nn.Module):
    def __init__(self, C, hidden, E, k):
        super().__init__()
        self.E, self.k = E, k
        self.router = nn.Linear(C, E, bias=False)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(C, hidden), nn.SiLU(), nn.Linear(hidden, C)) for _ in range(E)])

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1))                         # (N, C) with N = B * T
        z = self.router(flat)                                    # (N, E)
        top, chosen = z.topk(self.k, dim=-1)                     # (N, k)
        w = top.softmax(-1)
        y = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = (chosen == e).nonzero(as_tuple=True)   # who chose expert e, and as which choice
            if len(token):
                y = y.index_add(0, token, w[token, slot, None] * expert(flat[token]))
        f = torch.bincount(chosen.flatten(), minlength=self.E).float() / chosen.numel()
        aux = self.E * (f * z.softmax(-1).mean(0)).sum()
        return y.view_as(x), aux

--- tests
def pair(E=4, k=2):
    m, r = MoE(8, 16, E, k), ref.MoE(8, 16, E, k)
    m.load_state_dict(r.state_dict())
    return m, r

def test_values():
    m, r = pair()
    x = torch.randn(2, 5, 8)
    y, aux = m(x)
    shape(y, (2, 5, 8), 'output')
    close(y, r(x)[0], msg='output'); close(aux, r(x)[1], msg='balancing loss')

def test_uniform_router():
    m, _ = pair(4, 4)
    nn.init.zeros_(m.router.weight)
    x = torch.randn(1, 6, 8)
    y, aux = m(x)
    close(y, torch.stack([e(x) for e in m.experts]).mean(0), msg='mean of all experts')
    close(aux, 1.0, msg='balancing loss of a perfectly balanced router')

def hidden_experts_see_only_their_tokens():
    m, _ = pair(4, 1)
    seen = []
    for e in m.experts:
        e.register_forward_hook(lambda mod, i, o: seen.append(i[0].reshape(-1, 8).size(0)))
    m(torch.randn(2, 10, 8))
    true(sum(seen) == 20, f'The experts processed {sum(seen)} tokens in total. With k=1 and 20 tokens it should be 20.', 'perf')

def hidden_balancing_reaches_the_router():
    m, _ = pair()
    m(torch.randn(1, 6, 8))[1].backward()
    true(m.router.weight.grad is not None and m.router.weight.grad.abs().sum() > 0, 'The balancing loss gives the router no gradient.', 'grad')

--- hints
- Flatten batch and time first. The router does not care which sentence a token comes from.
- Loop over experts, not over tokens. `(chosen == e).nonzero(as_tuple=True)` returns token numbers and the slot in which `e` was chosen.
- `y.index_add(0, token, update)` adds rows to the given positions.

--- why
The counts $f_e$ are integers and have no gradient. The gradient flows through $\bar P_e$ and is large for overloaded experts, so minimising aux moves probability away from them. A balanced router with uniform probabilities gives

$$E\cdot E\cdot \frac1E\cdot\frac1E = 1$$

and a router that sends everything to one expert with certainty gives $E$.

--- walkthrough
The loop runs $E$ times whatever the length of the text. Each expert does one matrix product on its own tokens. That is what makes the layer cheap: the weights of $E$ experts are stored, the FLOPs of only $k$ are paid.

--- mistakes
- [math] A softmax over all experts, then top-k without renormalising: the weights add up to less than 1. (Some models do this on purpose.)
- [index] Flattening the output in another order than the input.
- [perf] Running all experts on all tokens and multiplying by zero.

--- further
- Set the weight of `aux` to zero, train, and print the share of tokens per expert.

--- wrong perf
import torch
import torch.nn as nn
class MoE(nn.Module):
    def __init__(self, C, hidden, E, k):
        super().__init__()
        self.E, self.k = E, k
        self.router = nn.Linear(C, E, bias=False)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(C, hidden), nn.SiLU(), nn.Linear(hidden, C)) for _ in range(E)])
    def forward(self, x):
        z = self.router(x)
        t, c = z.topk(self.k, -1)
        w = torch.zeros_like(z).scatter(-1, c, t.softmax(-1))
        y = sum(w[..., i:i + 1] * e(x) for i, e in enumerate(self.experts))
        f = torch.bincount(c.flatten(), minlength=self.E).float() / c.numel()
        return y, self.E * (f * z.softmax(-1).mean((0, 1))).sum()

=== problem moe-dispatch
title: Stop routing one token at a time
node: gate.llm
also: view.gpu
stage: optimize
load: 2/2
minutes: 11
tags: perf index

--- brief
`dispatch(x, choice, weights)` applies one linear expert per token: `x` is $(N, \ax{C})$, `choice` is int64 $(N,)$ with expert numbers, and `weights` is $(E, \ax{C}, \ax{C})$. The starter is correct, and makes $N$ tiny matrix products.

Make the number of torch operations independent of $N$. You may loop over the $E$ experts, or use no loop at all. The rows of the result must be in the original order.

--- goals
- Group work by the matrix it needs
- Restore the order afterwards

--- starter
import torch

def dispatch(x, choice, weights):
    out = []
    for i in range(x.size(0)):
        out.append(x[i] @ weights[choice[i]])
    return torch.stack(out)

--- solution
import torch

def dispatch(x, choice, weights):
    order = choice.argsort()                                             # tokens of one expert become neighbours
    sizes = torch.bincount(choice, minlength=weights.size(0)).tolist()
    parts = [p @ w for p, w in zip(x[order].split(sizes), weights)]      # one product per expert
    out = torch.empty_like(x)
    out[order] = torch.cat(parts)                                        # undo the sort
    return out

--- tests
def data(N=40, E=4, C=6):
    return torch.randn(N, C), torch.randint(E, (N,)), torch.randn(E, C, C)

def test_values():
    x, c, w = data()
    close(dispatch(x, c, w), ref.dispatch(x, c, w), msg='output')

def test_order():
    x = torch.arange(4.).view(4, 1); w = torch.tensor([10., 1.]).view(2, 1, 1)
    close(dispatch(x, torch.tensor([1, 0, 1, 0]), w), torch.tensor([[0.], [10.], [2.], [30.]]), msg='rows in the original order')

def hidden_idle_expert():
    x, _, w = data(5)
    close(dispatch(x, torch.full((5,), 2), w), x @ w[2], msg='all tokens choose expert 2')

def hidden_few_operations():
    a, b = data(64), data(512)
    dispatch(*a)
    n1, n2 = ops(lambda: dispatch(*a)), ops(lambda: dispatch(*b))
    true(n2 < n1 + 40, f'{n1} operations for 64 tokens, {n2} for 512. The count should not grow with the number of tokens.', 'perf')

--- hints
- Which tokens share a matrix? They could share one product.
- Either loop over experts with a boolean mask, or sort the tokens by expert and split.
- After sorting, `out[order] = result` puts every row back.

--- why
$N$ products of a vector with a matrix and one product of an $(n_e, \ax{C})$ matrix with the same weights do the same arithmetic. The batched one reads the weights once, keeps them in the cache and uses vector instructions. On a GPU the difference is several orders of magnitude, because every small call must be launched separately.

--- walkthrough
`argsort` followed by `split` is how large mixture models prepare an all-to-all exchange: tokens for the same expert must lie next to each other before they can be sent to its GPU.

--- mistakes
- [index] Returning the sorted rows. Shapes and values look right, the order does not.
- [perf] `torch.einsum('nc,ncd->nd', x, weights[choice])` has no loop, but copies a full matrix per token.

--- further
- Measure the einsum version and the sorted version in the Bench for N = 10000 and C = 64.

--- wrong index
import torch
def dispatch(x, choice, weights):
    order = choice.argsort()
    n = torch.bincount(choice, minlength=len(weights)).tolist()
    return torch.cat([p @ w for p, w in zip(x[order].split(n), weights)])

=== problem switch-capacity
title: Full experts turn tokens away
node: gate.llm
also: skip.tfm
stage: component
load: 3/3
minutes: 15
tags: index math
paper: paper-switch

--- brief
Switch Transformers route every token to **one** expert. For fixed tensor sizes each expert accepts at most `cap` tokens, first come first served. The rest are dropped: they skip the layer and survive on the residual path.

- `capacity(N, E, factor)`: $\lceil \mathrm{factor}\cdot N/E\rceil$ as an int.
- `route(logits, cap)`: `logits` is $(N, E)$. Return `(expert, keep, p)`: the chosen expert of each token, a bool that is `False` for dropped tokens, and the router probability of the chosen expert (with gradient), each $(N,)$.
- `balance(logits, expert)`: the loss $E\sum_e f_e \bar P_e$, where $f_e$ is the share of tokens that chose expert $e$ (before dropping).

No loop over tokens.

--- goals
- Count within groups using a cumulative sum
- Understand what the capacity factor buys and what it costs

--- starter
import math
import torch
import torch.nn.functional as F

def capacity(N, E, factor):
    raise NotImplementedError

def route(logits, cap):
    raise NotImplementedError

def balance(logits, expert):
    raise NotImplementedError

--- solution
import math
import torch
import torch.nn.functional as F

def capacity(N, E, factor):
    return math.ceil(factor * N / E)

def route(logits, cap):
    p, expert = logits.softmax(-1).max(-1)                       # (N,), (N,)
    one = F.one_hot(expert, logits.size(-1))                     # (N, E)
    arrival = (one.cumsum(0) * one).sum(-1)                      # 1 for the first token of an expert, 2 for the second
    return expert, arrival <= cap, p

def balance(logits, expert):
    E = logits.size(-1)
    f = F.one_hot(expert, E).float().mean(0)
    return E * (f * logits.softmax(-1).mean(0)).sum()

--- tests
Z = 5 * F.one_hot(torch.tensor([0, 1, 0, 0, 2, 0]), 3).float()

def test_capacity():
    eq(capacity(6, 3, 1.0), 2, 'factor 1'); eq(capacity(6, 3, 1.25), 3, 'factor 1.25')

def test_route():
    e, keep, p = route(Z, 2)
    eq(e, torch.tensor([0, 1, 0, 0, 2, 0]), 'chosen expert')
    true(keep.tolist() == [True, True, True, False, True, False], f'keep is {keep.tolist()}. Tokens 3 and 5 arrive when expert 0 is full.', 'index')
    shape(p, (6,), 'p')

def test_balance():
    close(balance(torch.zeros(4, 2), torch.tensor([0, 1, 0, 1])), 1.0, msg='a balanced router')
    close(balance(Z, Z.argmax(-1)), ref.balance(Z, Z.argmax(-1)), msg='an unbalanced router')

def hidden_random():
    z = torch.randn(50, 4)
    a, b = route(z, 10), ref.route(z, 10)
    eq(a[1].tolist(), b[1].tolist(), 'keep'); close(a[2], b[2], msg='p')

def hidden_probability_has_a_gradient():
    z = torch.randn(6, 3, requires_grad=True)
    route(z, 2)[2].sum().backward()
    true(z.grad.abs().sum() > 0, 'The router probability carries no gradient, so the router cannot learn.', 'grad')

--- hints
- `max(-1)` on the softmax returns the probability and the index together.
- For each expert, count how many tokens have chosen it so far. A cumulative sum over a one-hot matrix does this for all experts at once.
- Multiply the cumulative sum by the one-hot matrix again, so that only the column of the chosen expert remains.

--- why
The choice of an expert is an argmax and has no gradient. So the output of the expert is multiplied by its probability $p$: if the expert helped, raising $p$ lowers the loss, and the router learns.

With $f_e = 1/E$ for all experts, a factor of 1.0 just fits. Real routing is uneven, so the paper uses factors between 1.0 and 2.0. A larger one drops fewer tokens and wastes more empty slots.

--- walkthrough
A dropped token is not lost: $x + 0 = x$. It passes this layer unchanged. The residual stream makes the whole trick possible.

--- mistakes
- [index] `arrival < cap` rejects the last token that would still fit.
- [math] Computing $f$ after dropping hides exactly the overload you want to punish.

--- further
- With 64 experts and random routing, which factor keeps the share of dropped tokens under 1% for 4096 tokens? Simulate it.

--- wrong index
import math
import torch
import torch.nn.functional as F
def capacity(N, E, factor): return math.ceil(factor * N / E)
def route(logits, cap):
    p, e = logits.softmax(-1).max(-1)
    o = F.one_hot(e, logits.size(-1))
    return e, (o.cumsum(0) * o).sum(-1) < cap, p
def balance(logits, expert):
    E = logits.size(-1)
    return E * (F.one_hot(expert, E).float().mean(0) * logits.softmax(-1).mean(0)).sum()

=== problem stretch-rope
title: Stretch positions for a longer context
node: place.llm
also: place.tfm
stage: component
load: 2/2
minutes: 11
tags: math index
paper: paper-rope

--- brief
A model with RoPE was trained on short texts. You want `f` times the length. Return the $(\ax{T}, D/2)$ rotation angles for three strategies, with $\theta_i = \mathrm{base}^{-2i/D}$.

`angles(T, D, f=1.0, how='plain', base=10000.0)`:

- `'plain'`: $t\,\theta_i$, and `f` is ignored.
- `'linear'` (position interpolation): $\frac{t}{f}\,\theta_i$.
- `'ntk'`: plain angles, but with the base replaced by $\mathrm{base}\cdot f^{\,D/(D-2)}$.

Raise a `ValueError` for any other name.

--- goals
- Trade resolution between near tokens against reach
- See why the exponent $D/(D-2)$ appears

--- starter
import torch

def angles(T, D, f=1.0, how='plain', base=10000.0):
    raise NotImplementedError

--- solution
import torch

def angles(T, D, f=1.0, how='plain', base=10000.0):
    t = torch.arange(T, dtype=torch.float32)
    if how == 'linear':
        t = t / f
    elif how == 'ntk':
        base = base * f ** (D / (D - 2))
    elif how != 'plain':
        raise ValueError(f'unknown strategy {how!r}')
    theta = base ** (-torch.arange(0, D, 2, dtype=torch.float32) / D)
    return t[:, None] * theta

--- tests
def test_plain():
    a = angles(5, 8)
    shape(a, (5, 4), 'angles')
    close(a[:, 0], torch.arange(5.), msg='the fastest pair turns by 1 per token')

def test_linear_shrinks_every_pair():
    close(angles(9, 8, 4.0, 'linear')[8], angles(9, 8)[2], msg='position 8 stretched by 4 should look like position 2')

def test_ntk_keeps_the_fastest_pair():
    a, p = angles(9, 8, 4.0, 'ntk'), angles(9, 8)
    close(a[:, 0], p[:, 0], msg='fastest pair')
    close(a[1:, -1] / p[1:, -1], torch.full((8,), 0.25), msg='slowest pair, relative to plain')

def hidden_values():
    for how in ('plain', 'linear', 'ntk'):
        close(angles(50, 16, 8.0, how, 500.0), ref.angles(50, 16, 8.0, how, 500.0), msg=how)

def hidden_unknown_name():
    raises(lambda: angles(3, 8, 2.0, 'magic'), ValueError, 'An unknown strategy should raise a ValueError.')

--- hints
- `'linear'` changes the positions, `'ntk'` changes the frequencies. The rest of the function is shared.
- $\theta_i$ falls from 1 for the first pair to $\mathrm{base}^{-(D-2)/D}$ for the last.

--- why
The slowest pair has $\theta = \mathrm{base}^{-(D-2)/D}$. Insert the new base:

$$\big(\mathrm{base}\cdot f^{D/(D-2)}\big)^{-(D-2)/D} = \frac{\theta}{f}$$

So the slowest pair is stretched by exactly $f$, the fastest not at all, and the rest lie in between.

--- walkthrough
Linear interpolation keeps all angles inside the range seen in training, but it also moves neighbouring tokens closer together: with $f=8$ the next token is only an eighth of a step away. The fast pairs resolve word order, so blurring them hurts. NTK-aware scaling protects them. YaRN refines the idea by treating fast, middle and slow pairs separately.

--- mistakes
- [math] Dividing the base by $f$ makes all pairs turn faster, the opposite of what you want.
- [index] Rounding stretched positions to integers. Fractions are fine, because an angle is a real number.

--- further
- A short fine-tune on long texts usually follows the change. Why does it need so few steps?

--- wrong
import torch
def angles(T, D, f=1.0, how='plain', base=10000.0):
    if how not in ('plain', 'linear', 'ntk'): raise ValueError
    t = torch.arange(T).float()
    if how == 'linear': t = t / f
    if how == 'ntk': base = base * f
    return t[:, None] * base ** (-torch.arange(0, D, 2).float() / D)

=== problem ngram-contamination
title: Has the model seen the test?
node: hold.llm
also: hold.nets
stage: component
load: 1/2
minutes: 8
tags: leak logic

--- brief
Before you believe a benchmark score, look for the test inside the training data.

- `ngrams(ids, n)`: the **set** of all tuples of `n` neighbouring ids. Empty if the list is too short.
- `overlap(item, train, n)`: the share of the item's distinct n-grams that occur in at least one training document. `train` is a list of id lists. An n-gram must not span two documents. Return `0.0` for an item shorter than `n`.
- `clean(items, train, n, limit)`: the indices of the items whose overlap is **at most** `limit`. Build the training set once, not once per item.

--- goals
- Measure leakage instead of assuming there is none
- Use sets for fast membership tests

--- starter
def ngrams(ids, n):
    raise NotImplementedError

def overlap(item, train, n):
    raise NotImplementedError

def clean(items, train, n, limit):
    raise NotImplementedError

--- solution
def ngrams(ids, n):
    return {tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)}

def share(grams, seen):
    return len(grams & seen) / len(grams) if grams else 0.0

def pool(train, n):
    return set().union(*(ngrams(d, n) for d in train))

def overlap(item, train, n):
    return share(ngrams(item, n), pool(train, n))

def clean(items, train, n, limit):
    seen = pool(train, n)
    return [i for i, x in enumerate(items) if share(ngrams(x, n), seen) <= limit]

--- tests
TRAIN = [[1, 2, 3, 4, 5], [9, 8, 7]]

def test_ngrams():
    eq(ngrams([1, 2, 1, 2], 2), {(1, 2), (2, 1)}, 'distinct pairs')
    eq(ngrams([1], 2), set(), 'too short')

def test_overlap():
    close(overlap([2, 3, 4, 6], TRAIN, 2), 2 / 3, msg='(2,3) and (3,4) were seen, (4,6) was not')

def test_documents_stay_apart():
    true(overlap([5, 9], TRAIN, 2) == 0.0, '(5, 9) exists only if two documents are glued together.', 'leak')

def hidden_clean():
    eq(clean([[1, 2, 3], [6, 6, 6], [2, 3, 6]], TRAIN, 2, 0.5), [1, 2], 'indices of clean items')

def hidden_short_item():
    eq(overlap([1], TRAIN, 3), 0.0, 'an item shorter than n')

--- hints
- `range(len(ids) - n + 1)` is empty when the list is too short, so no special case is needed.
- Collect n-grams per document and take the union of the sets.
- Compute the training set outside the loop over items.

--- why
A long n-gram is almost never repeated by chance. With 1000 likely words the number of 13-grams is astronomically large, so a shared 13-gram means a shared source. The GPT-3 authors used 13-grams for this reason.

--- walkthrough
Report the score on all items **and** on the clean ones. If the two agree, contamination did not matter much. If the clean score is far lower, the benchmark measured memory.

--- mistakes
- [leak] Joining all documents into one list creates n-grams that nobody wrote.
- [logic] Paraphrased or translated test items pass this filter. A clean result is evidence, not proof.

--- faster
For terabytes, store hashes of n-grams in a Bloom filter: it uses little memory, and false alarms are rare and harmless.

--- wrong leak
def ngrams(ids, n): return {tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)}
def overlap(item, train, n):
    g = ngrams(item, n); seen = ngrams([i for d in train for i in d], n)
    return len(g & seen) / len(g) if g else 0.0
def clean(items, train, n, limit):
    return [i for i, x in enumerate(items) if overlap(x, train, n) <= limit]

=== problem paired-bootstrap
title: Is model B really better?
node: hold.llm
also: hold.math measure.research
stage: component
load: 3/2
minutes: 11
tags: math index

--- brief
Two models answered the same `N` questions. `a` and `b` are $(N,)$ tensors of 0 and 1 (correct or not).

`paired_bootstrap(a, b, rounds=2000)` returns `(diff, low, high)` as floats:

- `diff`: the accuracy of B minus the accuracy of A.
- `low`, `high`: the 2.5% and 97.5% quantiles of the difference over `rounds` resamples. Each resample draws `N` **questions** with replacement and uses the same questions for both models.

No Python loop over the rounds.

--- goals
- Report an interval, not a bare number
- Use the pairing, which removes the difficulty of the questions

--- starter
import torch

def paired_bootstrap(a, b, rounds=2000):
    raise NotImplementedError

--- solution
import torch

def paired_bootstrap(a, b, rounds=2000):
    d = (b.float() - a.float())                          # one difference per question
    N = d.numel()
    at = torch.randint(N, (rounds, N))                   # (rounds, N)
    means = d[at].mean(1)                                # (rounds,)
    low, high = torch.quantile(means, torch.tensor([0.025, 0.975])).tolist()
    return d.mean().item(), low, high

--- tests
def test_difference():
    a = torch.tensor([1, 0, 0, 1, 0]); b = torch.tensor([1, 1, 0, 1, 1])
    d, lo, hi = paired_bootstrap(a, b)
    close(d, 0.4, msg='difference'); true(lo <= d <= hi, 'The interval should contain the measured difference.', 'math')

def test_identical_models():
    a = (torch.rand(300) < 0.6).long()
    d, lo, hi = paired_bootstrap(a, a)
    true(lo == 0 and hi == 0, f'Two identical answer sheets give the interval [{lo:.3f}, {hi:.3f}]. Did you resample the two models separately?', 'math')

def hidden_width():
    a = (torch.rand(1000) < 0.5).float(); flip = torch.rand(1000) < 0.1
    b = torch.where(flip, 1 - a, a)
    _, lo, hi = paired_bootstrap(a, b, 4000)
    want = 2 * 1.96 * (b - a).std().item() / 1000 ** 0.5
    true(abs((hi - lo) - want) < 0.15 * want, f'The interval is {hi - lo:.4f} wide, expected about {want:.4f}.', 'math')

def hidden_vectorised():
    a, b = torch.randint(2, (50,)), torch.randint(2, (50,))
    true(ops(lambda: paired_bootstrap(a, b, 500)) < 400, 'There is a loop over the rounds.', 'perf')

--- hints
- Since both models are judged on the same resampled questions, only the difference per question matters.
- Draw one big index matrix of shape `(rounds, N)`.
- `torch.quantile(means, torch.tensor([0.025, 0.975]))`.

--- why
The variance of the difference is

$$\frac{1}{N}\big(\sigma_A^2 + \sigma_B^2 - 2\,\mathrm{cov}(A, B)\big)$$

Hard questions are hard for both models, so the covariance is large and positive. The paired interval is therefore much narrower than what you get from two separate error bars.

--- walkthrough
On 500 questions with an accuracy near 70%, one accuracy has a standard error of 2 points. A leaderboard gap of one point between two models then means nothing, unless you can compare the answers question by question.

--- mistakes
- [math] Resampling the two models independently throws the pairing away.
- [math] Choosing the best of 20 checkpoints on this test set and then reporting its interval. The interval does not know about the 20 tries.

--- further
- How many questions do you need to detect a gain of 1 point if the models disagree on 10% of them?

--- wrong math
import torch
def paired_bootstrap(a, b, rounds=2000):
    a, b, N = a.float(), b.float(), len(a)
    m = b[torch.randint(N, (rounds, N))].mean(1) - a[torch.randint(N, (rounds, N))].mean(1)
    lo, hi = torch.quantile(m, torch.tensor([0.025, 0.975])).tolist()
    return (b.mean() - a.mean()).item(), lo, hi

=== problem multiple-choice
title: Score answers the model never wrote
node: hold.llm
also: score.llm surprise.llm
stage: component
load: 3/2
minutes: 12
tags: index math

--- brief
Many benchmarks do not ask the model to write. They compare how likely it finds each given option.

`model(ids)` maps $(1, \ax{T})$ ids to $(1, \ax{T}, \ax{V})$ logits. `choose(model, question, options, how)` gets lists of ids. For each option, run `question + option` through the model and add up the log-probabilities of the **option tokens only**. Return the index of the best option, where the score is

- `how='sum'`: the total log-probability.
- `how='mean'`: the total divided by the number of option tokens.

--- goals
- Read an evaluation protocol as code
- See that a detail of scoring can change the winner

--- starter
import torch

def choose(model, question, options, how='sum'):
    raise NotImplementedError

--- solution
import torch

@torch.no_grad()
def choose(model, question, options, how='sum'):
    scores = []
    for opt in options:
        ids = torch.tensor([question + opt])
        logp = model(ids)[0].log_softmax(-1)                       # (T, V)
        at = torch.arange(len(question) - 1, ids.size(1) - 1)      # the positions that predict the option
        s = logp[at, torch.tensor(opt)].sum()
        scores.append(s / len(opt) if how == 'mean' else s)
    return int(torch.stack(scores).argmax())

--- tests
def bigram(table):
    return lambda ids: table[ids].log()

P = torch.tensor([[.1, .5, .3, .1], [.1, .1, .1, .7], [.25, .25, .25, .25], [.1, .1, .1, .7]])

def test_single_tokens():
    eq(choose(bigram(P), [0], [[3], [1], [2]]), 1, 'after token 0 the most likely token is 1')

def test_length_changes_the_winner():
    opts = [[2], [1, 3, 3]]                          # 0.3 against 0.5 * 0.7 * 0.7
    eq(choose(bigram(P), [2, 0], opts, 'sum'), 0, 'winner by total log-probability')
    eq(choose(bigram(P), [2, 0], opts, 'mean'), 1, 'winner by mean log-probability')

def hidden_matches():
    T = torch.rand(8, 8).softmax(-1) ** 3; T = T / T.sum(-1, keepdim=True)
    for _ in range(20):
        q = torch.randint(8, (3,)).tolist(); o = [torch.randint(8, (int(n),)).tolist() for n in torch.randint(1, 5, (4,))]
        for how in ('sum', 'mean'):
            eq(choose(bigram(T), q, o, how), ref.choose(bigram(T), q, o, how), how)

--- hints
- The first token of the option is predicted at the *last* position of the question.
- The predicting positions run from `len(question) - 1` to `T - 2`.
- `logp[at, torch.tensor(opt)]` picks one log-probability per position.

--- why
The sum is the log of the probability of the option, so it punishes length: every further token multiplies by a number below 1. The mean is the log of a geometric mean and forgives length, but then a long option full of easy tokens can win. Neither is wrong. They are different tests.

--- walkthrough
In the test above $0.5\cdot 0.7\cdot 0.7 = 0.245 < 0.3$, so the short option wins by probability. Per token the long one reaches $0.245^{1/3} \approx 0.63 > 0.3$. Harnesses that choose differently report different scores for the same model and the same benchmark.

--- mistakes
- [index] Including question tokens in the score. They are equal for all options in the sum, but not in the mean.
- [logic] Tokenising question and option separately when the original text joins them. The merge at the seam can differ.

--- further
- A third way subtracts the log-probability of the option without the question. Which bias does this remove?

--- wrong
import torch
def choose(model, question, options, how='sum'):
    s = []
    for o in options:
        lp = model(torch.tensor([question + o]))[0].log_softmax(-1)
        v = lp[torch.arange(len(question), len(question) + len(o)), torch.tensor(o)].sum()
        s.append(v / len(o) if how == 'mean' else v)
    return int(torch.stack(s).argmax())
