=== problem int8-affine
title: Real numbers on 256 steps
node: digits.infer
also: digits.torch
stage: scratch
load: 2/2
minutes: 12
tags: numerics dtype math

--- brief
Store a float tensor in 8 bits with a scale and a zero point:

$$q = \mathrm{clamp}\big(\mathrm{round}(x/s) + z,\ 0,\ 255\big) \qquad \hat x = (q - z)\, s$$

- `calibrate(x)`: return `(s, z)`, a float and an int, from the smallest and largest value of `x`. First extend the range so that it contains 0. The real number 0 must be represented **exactly**. If all values are 0, return `(1.0, 0)`.
- `quantize(x, s, z)`: a `uint8` tensor.
- `dequantize(q, s, z)`: a float tensor.

--- goals
- Map a float range onto integers and back
- Know the largest possible rounding error

--- starter
import torch

def calibrate(x):
    raise NotImplementedError

def quantize(x, s, z):
    raise NotImplementedError

def dequantize(q, s, z):
    raise NotImplementedError

--- solution
import torch

def calibrate(x):
    low, high = min(x.min().item(), 0.0), max(x.max().item(), 0.0)
    if low == high:
        return 1.0, 0
    s = (high - low) / 255
    return s, int(round(-low / s))                          # the integer that stands for 0.0

def quantize(x, s, z):
    return (torch.round(x / s) + z).clamp(0, 255).to(torch.uint8)

def dequantize(q, s, z):
    return (q.float() - z) * s

--- tests
def test_range():
    s, z = calibrate(torch.tensor([-1.0, 0.5, 1.55]))
    close(s, 0.01, msg='scale'); eq(z, 100, 'zero point')

def test_round_trip():
    x = torch.randn(1000)
    s, z = calibrate(x); q = quantize(x, s, z)
    eq(q.dtype, torch.uint8, 'dtype')
    err = (dequantize(q, s, z) - x).abs().max().item()
    true(err <= 0.51 * s + 1e-6, f'The largest error is {err / s:.2f} steps. Rounding should cost half a step at most, plus a little at the ends.', 'numerics')

def test_zero_is_exact():
    x = torch.tensor([-0.37, 0.0, 1.9]); s, z = calibrate(x)
    eq(dequantize(quantize(x, s, z), s, z)[1].item(), 0.0, 'the value 0.0 after a round trip')

def hidden_positive_only():
    s, z = calibrate(torch.tensor([3.0, 5.0]))
    eq(z, 0, 'zero point for positive data'); close(s, 5 / 255, msg='scale for positive data')

def hidden_out_of_range_values_saturate():
    q = quantize(torch.tensor([-99.0, 99.0]), 0.01, 100)
    eq(q.tolist(), [0, 255], 'values outside the calibrated range')

def hidden_constant_zero():
    eq(calibrate(torch.zeros(4)), (1.0, 0), 'a tensor of zeros')

--- hints
- 256 levels have 255 gaps between them.
- The zero point answers the question: which integer does 0.0 land on? That is `round(-low / s)`.
- Clamp while the numbers are still floats. Convert to `uint8` last.

--- why
Rounding moves a value by at most half a step, so the error is at most $s/2$. If errors are spread evenly over the step, their standard deviation is $s/\sqrt{12}$. The step is the range divided by 255, so one outlier that doubles the range doubles the error of every other value.

Zero must be exact because it is special: padding, dropped units and ReLU outputs are zeros, and a small constant error in all of them adds up.

--- walkthrough
The zero point itself is rounded, which shifts the grid by up to half a step. That is why a value at the very end of the range may lose slightly more than half a step.

--- mistakes
- [dtype] Converting to `uint8` before clamping: 256 becomes 0, so the largest values turn into the smallest.
- [math] Dividing by 256.

--- further
- Clip the range at the 99.9% quantile instead of the maximum. The few clipped values get worse and all others better. When does this pay?

--- wrong
import torch
def calibrate(x):
    lo, hi = min(x.min().item(), 0.), max(x.max().item(), 0.)
    if lo == hi: return 1.0, 0
    s = (hi - lo) / 255
    return s, int(round(-lo / s))
def quantize(x, s, z):
    return (torch.round(x / s) + z).to(torch.int64).remainder(256).to(torch.uint8)
def dequantize(q, s, z): return (q.float() - z) * s

=== problem int8-linear
title: A linear layer on integers
node: digits.infer
also: mix.nets
stage: component
load: 3/2
minutes: 14
tags: dtype shape numerics

--- brief
Run $y = xW^{\top}$ with 8-bit integers in the inner loop.

- `quantize_weight(W)`: `W` is `(out, in)`. Symmetric, **one scale per output row**: `s = max|row| / 127`, `q = round(W / s)`. Return `(q, s)` with `q` int8 and `s` float of shape `(out, 1)`. Rows of zeros must not give `nan`.
- `int_linear(x, q, s)`: `x` is $(N, \mathrm{in})$ float. Quantise it symmetrically with a single scale `a = max|x| / 127`. Multiply the integers in **int32**, then rescale to float. Return $(N, \mathrm{out})$.

--- goals
- Keep integer arithmetic exact by widening the accumulator
- Give each row its own scale without extra cost at run time

--- starter
import torch

def quantize_weight(W):
    raise NotImplementedError

def int_linear(x, q, s):
    raise NotImplementedError

--- solution
import torch

def quantize_weight(W):
    s = W.abs().max(dim=1, keepdim=True).values.clamp_min(1e-12) / 127     # (out, 1)
    return torch.round(W / s).to(torch.int8), s

def int_linear(x, q, s):
    a = x.abs().max().clamp_min(1e-12) / 127
    xi = torch.round(x / a).to(torch.int8)
    acc = xi.to(torch.int32) @ q.to(torch.int32).T                         # exact, (N, out)
    return acc.float() * a * s.T                                           # one scale per column

--- tests
def test_weight():
    q, s = quantize_weight(torch.tensor([[1.27, -0.5], [0.0, 0.0127]]))
    eq(q.dtype, torch.int8, 'dtype'); shape(s, (2, 1), 'scales')
    eq(q.long(), torch.tensor([[127, -50], [0, 127]]), 'integers')

def test_close_to_float():
    W, x = torch.randn(8, 64), torch.randn(5, 64)
    y = int_linear(x, *quantize_weight(W))
    shape(y, (5, 8), 'output')
    err = ((y - x @ W.T).norm() / (x @ W.T).norm()).item()
    true(err < 0.03, f'The relative error is {err:.3f}. About 0.01 is normal for 8 bits.', 'numerics')

def test_rows_do_not_disturb_each_other():
    W = torch.randn(3, 64); W[0] *= 1000
    x = torch.randn(4, 64); y = int_linear(x, *quantize_weight(W))
    err = ((y - x @ W.T)[:, 1:].norm() / (x @ W.T)[:, 1:].norm()).item()
    true(err < 0.05, f'Row 0 has large weights and ruins the other rows (error {err:.2f}). Use one scale per row.', 'numerics')

def hidden_no_overflow():
    W, x = torch.ones(1, 1000), torch.ones(1, 1000)
    close(int_linear(x, *quantize_weight(W)), torch.tensor([[1000.]]), tol=1e-3, msg='1000 products of 127 x 127')

def hidden_zero_row():
    W = torch.randn(2, 8); W[1] = 0
    close(int_linear(torch.randn(3, 8), *quantize_weight(W))[:, 1], torch.zeros(3), msg='a row of zeros')

--- hints
- `W.abs().max(dim=1, keepdim=True).values` is the largest value per row, shaped `(out, 1)`.
- One product of two int8 numbers needs up to 14 bits plus sign. How many can you add before 32 bits overflow?
- The result has one column per output, so the weight scales must be turned: `s.T` is `(1, out)`.

--- why
Scales factor out of the sum:

$$y_{ni} = \sum_j a\,x^q_{nj}\, s_i\, w^q_{ij} = a\, s_i \sum_j x^q_{nj} w^q_{ij}$$

The inner sum uses integers only. That works because $s_i$ does not depend on $j$. A scale per *input* column could not be pulled out.

--- walkthrough
$127^2 = 16129$, so an int32 accumulator holds more than 130 000 products. A row of `W` rarely has more entries than that. Accumulating in int8 or int16 would wrap around silently.

--- mistakes
- [dtype] Multiplying int8 tensors directly. The result stays int8 and overflows.
- [shape] `acc * s` broadcasts wrongly or fails. Rows of `W` became columns of the output.

--- further
- One outlier in `x` ruins the single scale `a`. LLM.int8() keeps the few outlier columns in 16 bits. Try it with one column multiplied by 50.

--- wrong numerics
import torch
def quantize_weight(W):
    s = (W.abs().max().clamp_min(1e-12) / 127).expand(W.size(0), 1)
    return torch.round(W / s).to(torch.int8), s
def int_linear(x, q, s):
    a = x.abs().max().clamp_min(1e-12) / 127
    return (torch.round(x / a).int() @ q.int().T).float() * a * s.T

=== problem speculative-accept
title: Accept or replace
node: sample.infer
also: score.infer sample.math
stage: scratch
load: 3/2
minutes: 14
tags: math index numerics
paper: paper-speculative

--- brief
A small model drafted `K` tokens. The large model has scored all of them in one pass. Now decide which to keep, so that the output is distributed **exactly** as if the large model had written it.

`p` and `q` are $(K, \ax{V})$: the target's and the draft's probabilities at each drafted position. `draft` is int64 $(K,)$, sampled from `q`. `u` is $(K,)$, uniform random numbers in $[0, 1)$.

- `accept(p, q, draft, u)`: go from left to right. Keep token $x$ at position $i$ if $u_i < p_i(x)/q_i(x)$. Stop at the first rejection. Return the number of kept tokens as an int.
- `residual(p, q)`: one position, both $(\ax{V},)$. Return the distribution from which the replacement for a rejected token is drawn: $\max(0, p - q)$, normalised. If it is zero everywhere, return `p`.

--- goals
- Implement a rejection rule that preserves a distribution
- Prove it by adding up both ways to produce a token

--- starter
import torch

def accept(p, q, draft, u):
    raise NotImplementedError

def residual(p, q):
    raise NotImplementedError

--- solution
import torch

def accept(p, q, draft, u):
    i = torch.arange(len(draft))
    ok = u * q[i, draft] < p[i, draft]                 # no division, so q = 0 is harmless
    return int(ok.long().cumprod(0).sum())             # length of the leading run of successes

def residual(p, q):
    r = (p - q).clamp_min(0)
    total = r.sum()
    return r / total if total > 0 else p

--- tests
def test_stops_at_the_first_rejection():
    p = torch.tensor([[.5, .5], [.1, .9], [.5, .5]]); q = torch.tensor([[.5, .5], [.9, .1], [.5, .5]])
    n = accept(p, q, torch.tensor([0, 0, 1]), torch.tensor([.9, .5, .1]))
    eq(n, 1, 'accepted tokens (position 1 fails, position 2 no longer counts)')

def test_residual():
    close(residual(torch.tensor([.5, .3, .2]), torch.tensor([.2, .6, .2])), torch.tensor([1., 0., 0.]), msg='only token 0 is under-represented in the draft')

def test_output_follows_the_target():
    p, q = torch.rand(6), torch.rand(6); p, q = p / p.sum(), q / q.sum()
    kept = torch.zeros(6); grid = (torch.arange(2000) + 0.5) / 2000
    for x in range(6):                                     # chance that x is drafted and kept
        kept[x] = q[x] * sum(accept(p[None], q[None], torch.tensor([x]), u[None]) for u in grid[::10]) / 200
    out = kept + (1 - kept.sum()) * residual(p, q)
    true((out - p).abs().max() < 0.01, 'Kept drafts plus replacements do not add up to the target distribution.', 'math')

def hidden_equal_models_keep_everything():
    p = torch.rand(5, 7); p = p / p.sum(1, keepdim=True)
    eq(accept(p, p, torch.randint(7, (5,)), torch.rand(5)), 5, 'accepted tokens when both models agree')
    close(residual(p[0], p[0]), p[0], msg='residual of equal distributions')

def hidden_nothing_kept():
    p = torch.tensor([[0., 1.]]); q = torch.tensor([[1., 0.]])
    eq(accept(p, q, torch.tensor([0]), torch.tensor([0.])), 0, 'a token that is impossible for the target')

--- hints
- Look up the two probabilities of each drafted token: `p[i, draft]` and `q[i, draft]`.
- "The number of successes before the first failure" is the sum of a cumulative product of zeros and ones.
- The replacement must favour tokens the draft proposes too rarely: those with $p > q$.

--- why
Token $x$ can appear in two ways:

$$q(x)\min\!\Big(1, \tfrac{p(x)}{q(x)}\Big) = \min(p, q)$$

or, after a rejection, from the residual. A rejection has the probability $1-\sum\min(p,q)$, which equals $\sum\max(0,p-q)$, so the second way adds exactly $\max(0, p-q)$. Together: $\min(p,q) + \max(0,p-q) = p(x)$.

--- walkthrough
The mean acceptance rate is $\sum_x \min(p, q)$: the overlap of the two distributions. So a draft model is good if it *agrees* with the target. How well it writes on its own does not matter.

--- mistakes
- [math] After a rejection, sampling from `p` instead of the residual. The result looks fine and is biased towards tokens the draft likes.
- [index] Counting all successes, also those behind the first rejection. Later drafts were conditioned on a token that no longer exists.

--- further
- With greedy decoding both distributions are one-hot. What does the rule reduce to?

--- wrong math
import torch
def accept(p, q, draft, u):
    i = torch.arange(len(draft))
    return int((u * q[i, draft] < p[i, draft]).long().cumprod(0).sum())
def residual(p, q):
    return p

=== problem speculative-step
title: One round of guess and check
node: sample.infer
also: next.infer trade.infer
stage: combine
load: 4/3
minutes: 20
tags: index logic
paper: paper-speculative

--- brief
`target` and `draft` are functions that map a 1-D id tensor of length $t$ to $(t, \ax{V})$ next-token **probabilities**, row `i` predicting token `i + 1`. `accept` and `residual` are given.

`step(target, draft, ids, K)` performs one round and returns the longer 1-D tensor:

- Let the draft model write `K` tokens one after the other, sampling with `torch.multinomial`. Remember its distributions.
- Call `target` **once** on `ids` plus all drafts.
- Keep the accepted tokens. If one was rejected, append a token from the residual at that position. If all were accepted, append a free token from the target's prediction after the last draft.

So each round adds between 1 and `K + 1` tokens.

--- goals
- Line up predictions and drafts without an off-by-one error
- Get several tokens out of one call of the large model

--- starter
import torch

def accept(p, q, draft, u):
    i = torch.arange(len(draft))
    return int((u * q[i, draft] < p[i, draft]).long().cumprod(0).sum())

def residual(p, q):
    r = (p - q).clamp_min(0)
    return r / r.sum() if r.sum() > 0 else p

def step(target, draft, ids, K):
    raise NotImplementedError

--- solution
import torch

def accept(p, q, draft, u):
    i = torch.arange(len(draft))
    return int((u * q[i, draft] < p[i, draft]).long().cumprod(0).sum())

def residual(p, q):
    r = (p - q).clamp_min(0)
    return r / r.sum() if r.sum() > 0 else p

def step(target, draft, ids, K):
    t, seq, q = len(ids), ids, []
    for _ in range(K):
        q.append(draft(seq)[-1])
        seq = torch.cat([seq, torch.multinomial(q[-1], 1)])
    q, guess = torch.stack(q), seq[t:]                         # (K, V), (K,)
    p = target(seq)[t - 1:]                                    # (K + 1, V): rows that predict the guesses, plus one
    n = accept(p[:K], q, guess, torch.rand(K))
    last = p[K] if n == K else residual(p[n], q[n])
    return torch.cat([ids, guess[:n], torch.multinomial(last, 1)])

--- tests
def table(P, calls=None):
    def f(ids):
        if calls is not None: calls.append(len(ids))
        return P[ids]
    return f

def dist(V, sharp=1.0):
    P = torch.rand(V, V) ** sharp
    return P / P.sum(1, keepdim=True)

def test_length_and_calls():
    P, Q = dist(5), dist(5); calls = []
    out = step(table(P, calls), table(Q), torch.tensor([1, 2]), 4)
    true(3 <= len(out) <= 7, f'The result has {len(out)} tokens. Two plus 1 to 5 new ones are possible.', 'index')
    eq(out[:2].tolist(), [1, 2], 'the prompt'); eq(len(calls), 1, 'calls of the large model')

def test_perfect_draft():
    P = dist(5)
    eq(len(step(table(P), table(P), torch.tensor([0]), 4)), 6, 'a draft equal to the target earns K + 1 tokens')

def test_certain_target():
    P = torch.eye(6)[(torch.arange(6) + 1) % 6]                 # always counts up
    out = step(table(P), table(dist(6)), torch.tensor([0]), 3)
    eq(out.tolist(), [i % 6 for i in range(len(out))], 'a target that is certain must be followed exactly')

def hidden_distribution():
    P, Q = dist(4, 2.0), dist(4, 2.0)
    first, second = torch.zeros(4), torch.zeros(4, 4)
    for _ in range(3000):
        o = step(table(P), table(Q), torch.tensor([2]), 2)
        first[o[1]] += 1
        if len(o) > 2: second[o[1], o[2]] += 1
    true((first / 3000 - P[2]).abs().max() < 0.04, 'The first new token does not follow the target distribution.', 'math')

--- hints
- The prediction for the first draft stands in row `t - 1` of the target's output, where `t = len(ids)`.
- `target(seq)[t - 1:]` has `K + 1` rows. The last one is a bonus: a prediction after all drafts.
- With `n` accepted tokens, the replacement belongs to position `n`: use `residual(p[n], q[n])`.

--- why
Suppose each draft is accepted with probability $\alpha$, independently. The expected number of tokens per round is

$$1 + \alpha + \dots + \alpha^K = \frac{1-\alpha^{K+1}}{1-\alpha}$$

For $\alpha=0.8$ and $K=4$ that is 3.4 tokens for one large call and four small ones.

--- walkthrough
A single pass over `K` extra tokens costs a GPU barely more than a pass over one, because decoding one token is limited by reading the weights from memory. Speculation spends idle arithmetic to save memory traffic.

--- mistakes
- [index] `target(seq)[t:]` compares every draft with the prediction for the token after it.
- [logic] Not adding a token after a full acceptance throws away a prediction you have already paid for.

--- faster
With KV caches, both models must roll back their caches to the accepted length after each round.

--- further
- Measure tokens per round for drafts of different quality, and compare with the formula.

--- wrong
import torch
def accept(p, q, draft, u):
    i = torch.arange(len(draft))
    return int((u * q[i, draft] < p[i, draft]).long().cumprod(0).sum())
def step(target, draft, ids, K):
    t, seq, q = len(ids), ids, []
    for _ in range(K):
        q.append(draft(seq)[-1]); seq = torch.cat([seq, torch.multinomial(q[-1], 1)])
    q, g = torch.stack(q), seq[t:]
    p = target(torch.cat([seq, seq[-1:]]))[t:]
    n = accept(p[:K], q, g, torch.rand(K))
    return torch.cat([ids, g[:n], torch.multinomial(p[min(n, K)], 1)])

=== problem block-allocator
title: Virtual memory for a KV cache
node: lookup.infer
also: trade.infer
stage: scratch
load: 3/4
minutes: 24
tags: logic index

--- brief
Paged attention stores the cache in blocks of `size` tokens that may lie anywhere. Each sequence has a table of block numbers. Write the bookkeeping, no tensors.

`Pager(n_blocks, size)`:

- `add(seq, n)`: a new sequence with `n >= 1` tokens. Allocates $\lceil n/\mathrm{size}\rceil$ blocks.
- `append(seq)`: one more token. Allocates a block only if the last one is full. If the last block is not full but **shared** with another sequence, the sequence first gets its own copy: record `(old, new)` in the list `copies`.
- `fork(parent, child)`: the child shares all blocks of the parent. No allocation.
- `free(seq)`: gives up the sequence. A block returns to the pool when nobody uses it.
- `table(seq)`: list of block numbers. `available()`: number of free blocks.

Always hand out the **lowest** free block number, in order. If there are too few free blocks, raise `MemoryError` and change nothing.

--- goals
- Manage shared memory with reference counts
- Copy only when someone writes

--- starter
import heapq

class Pager:
    def __init__(self, n_blocks, size):
        self.size = size
        self.copies = []

    def add(self, seq, n):
        raise NotImplementedError

    def append(self, seq):
        raise NotImplementedError

    def fork(self, parent, child):
        raise NotImplementedError

    def free(self, seq):
        raise NotImplementedError

    def table(self, seq):
        raise NotImplementedError

    def available(self):
        raise NotImplementedError

--- solution
import heapq

class Pager:
    def __init__(self, n_blocks, size):
        self.size = size
        self.copies = []
        self.pool = list(range(n_blocks))            # a sorted list is already a heap
        self.users = [0] * n_blocks                  # how many sequences use each block
        self.tables, self.length = {}, {}

    def _take(self):
        if not self.pool:
            raise MemoryError('no free block')
        b = heapq.heappop(self.pool)
        self.users[b] = 1
        return b

    def _drop(self, b):
        self.users[b] -= 1
        if self.users[b] == 0:
            heapq.heappush(self.pool, b)

    def add(self, seq, n):
        need = -(-n // self.size)
        if need > len(self.pool):
            raise MemoryError(f'need {need} blocks, {len(self.pool)} are free')
        self.tables[seq] = [self._take() for _ in range(need)]
        self.length[seq] = n

    def append(self, seq):
        t = self.tables[seq]
        if self.length[seq] == len(t) * self.size:   # the last block is full
            t.append(self._take())
        elif self.users[t[-1]] > 1:                  # writing into a shared block: copy it first
            old, new = t[-1], self._take()
            self.copies.append((old, new))
            t[-1] = new
            self._drop(old)
        self.length[seq] += 1

    def fork(self, parent, child):
        self.tables[child] = list(self.tables[parent])
        self.length[child] = self.length[parent]
        for b in self.tables[child]:
            self.users[b] += 1

    def free(self, seq):
        for b in self.tables.pop(seq):
            self._drop(b)
        del self.length[seq]

    def table(self, seq):
        return list(self.tables[seq])

    def available(self):
        return len(self.pool)

--- tests
def test_add_and_append():
    p = Pager(4, 2); p.add('a', 3)
    eq(p.table('a'), [0, 1], 'table of 3 tokens in blocks of 2')
    p.append('a'); eq(p.available(), 2, 'free blocks after filling the last one')
    p.append('a'); eq(p.table('a'), [0, 1, 2], 'table after a fifth token')

def test_free_returns_blocks():
    p = Pager(4, 2); p.add('a', 4); p.add('b', 2); p.free('a')
    eq(p.available(), 3, 'free blocks'); p.add('c', 5); eq(p.table('c'), [0, 1, 3], 'reused blocks, lowest first')

def test_out_of_memory_changes_nothing():
    p = Pager(2, 2); p.add('a', 2)
    raises(lambda: p.add('b', 4), MemoryError, 'Two blocks are needed and one is free: raise MemoryError.')
    eq(p.available(), 1, 'free blocks after the failed call')

def hidden_fork_and_copy_on_write():
    p = Pager(6, 4); p.add('a', 6); p.fork('a', 'b')
    eq(p.available(), 4, 'a fork allocates nothing')
    p.append('b'); eq(p.table('b'), [0, 2], 'the child gets its own last block'); eq(p.table('a'), [0, 1], 'the parent keeps its blocks')
    eq(p.copies, [(1, 2)], 'recorded copies')
    p.append('a'); eq(p.copies, [(1, 2)], 'the parent is now the only user of block 1, no copy needed')
    p.free('a'); eq(p.available(), 4, 'block 0 is still used by the child')
    p.free('b'); eq(p.available(), 6, 'everything is free again')

def hidden_shared_full_block_needs_no_copy():
    p = Pager(4, 2); p.add('a', 2); p.fork('a', 'b'); p.append('b')
    eq(p.copies, [], 'a full block is never written again'); eq(p.table('b'), [0, 1], 'table of the child')

def hidden_failed_copy():
    p = Pager(1, 4); p.add('a', 2); p.fork('a', 'b')
    raises(lambda: p.append('b'), MemoryError, 'No block is free for the copy.')
    eq(p.table('b'), [0], 'table after the failed copy')

--- hints
- Keep four things: a heap of free blocks, a user count per block, a table per sequence, a length per sequence.
- `append` has three cases: the last block is full, it is shared, or neither. Only the first two allocate.
- Check for enough free blocks *before* you take the first one. Then a failure cannot leave half an allocation behind.

--- why
A server that reserves the maximum length for each request wastes most of the memory, because most answers are short. With blocks, only the last block of each sequence is partly empty, so the waste is less than `size` tokens per sequence.

Sharing pays when many answers start from the same prompt: parallel samples, beam search, or a long system prompt.

--- walkthrough
This is the design of an operating system: blocks are pages, tokens are bytes, sequences are processes. `fork` with copy-on-write has worked this way in Unix for decades. The vLLM authors (Kwon and others, 2023) carried it over to attention caches.

--- mistakes
- [logic] Copying on `fork`. The child may never write to the shared blocks.
- [logic] Returning a block to the pool while another sequence still uses it.

--- further
- Give each full block a key made from its tokens and all tokens before it. Two requests with the same prefix can then find each other's blocks.

--- wrong
import heapq
class Pager:
    def __init__(self, n_blocks, size):
        self.size, self.copies, self.pool, self.t, self.n = size, [], list(range(n_blocks)), {}, {}
    def add(self, seq, n):
        k = -(-n // self.size)
        if k > len(self.pool): raise MemoryError
        self.t[seq] = [heapq.heappop(self.pool) for _ in range(k)]; self.n[seq] = n
    def append(self, seq):
        if self.n[seq] == len(self.t[seq]) * self.size:
            if not self.pool: raise MemoryError
            self.t[seq].append(heapq.heappop(self.pool))
        self.n[seq] += 1
    def fork(self, a, b): self.t[b] = list(self.t[a]); self.n[b] = self.n[a]
    def free(self, seq):
        for b in self.t.pop(seq): heapq.heappush(self.pool, b)
    def table(self, seq): return list(self.t[seq])
    def available(self): return len(self.pool)

=== problem continuous-batching
title: Never wait for the slowest
node: split.infer
also: lookup.infer next.infer
stage: scratch
load: 3/3
minutes: 18
tags: logic index

--- brief
Simulate two schedulers of a language model server. A request is a pair `(arrival, length)`: it may start at step `arrival` or later and needs `length` decode steps. Requests are sorted by arrival. The server has `slots` places, and each step advances every active request by one token.

`simulate(requests, slots, continuous)` returns the list of finish times. A request that runs during steps 3, 4, 5 finishes at 6.

At the beginning of each step, waiting requests that have arrived are admitted in order:

- `continuous=True`: into any free slot.
- `continuous=False`: only when **all** slots are empty, and then up to `slots` at once.

Also write `utilisation(requests, finish, slots)`: total tokens divided by `slots * max(finish)`.

--- goals
- See where throughput gets lost in a static batch
- Write a small discrete-event simulation

--- starter
def simulate(requests, slots, continuous=True):
    raise NotImplementedError

def utilisation(requests, finish, slots):
    raise NotImplementedError

--- solution
def simulate(requests, slots, continuous=True):
    finish, active, waiting, t = [0] * len(requests), {}, 0, 0       # active: request -> tokens left
    while waiting < len(requests) or active:
        if continuous or not active:
            while waiting < len(requests) and len(active) < slots and requests[waiting][0] <= t:
                active[waiting] = requests[waiting][1]
                waiting += 1
        t += 1                                                       # one step for everyone who is active
        for r in list(active):
            active[r] -= 1
            if active[r] == 0:
                finish[r] = t
                del active[r]
    return finish

def utilisation(requests, finish, slots):
    return sum(n for _, n in requests) / (slots * max(finish))

--- tests
R = [(0, 2), (0, 8), (0, 3), (0, 3)]

def test_continuous():
    eq(simulate(R, 2, True), [2, 8, 5, 8], 'finish times, continuous')

def test_static():
    eq(simulate(R, 2, False), [2, 8, 11, 11], 'finish times, static')

def test_utilisation():
    close(utilisation(R, [2, 8, 5, 8], 2), 1.0, msg='continuous'); close(utilisation(R, [2, 8, 11, 11], 2), 16 / 22, msg='static')

def hidden_late_arrival():
    eq(simulate([(0, 1), (5, 2)], 4, True), [1, 7], 'a request that arrives at step 5')
    eq(simulate([(0, 4), (1, 1)], 2, True), [4, 2], 'joining a running batch')
    eq(simulate([(0, 4), (1, 1)], 2, False), [4, 5], 'waiting for the running batch')

def hidden_random():
    import random
    rq = sorted((random.randint(0, 30), random.randint(1, 20)) for _ in range(40))
    for c in (True, False):
        eq(simulate(rq, 4, c), ref.simulate(rq, 4, c), 'continuous' if c else 'static')

--- hints
- One loop iteration is one step: first admit, then advance everyone by one token, then remove the finished.
- The two schedulers differ in a single condition: when may you admit?
- Keep looping while someone waits **or** someone is active. An idle server still lets time pass.

--- why
In a static batch every slot is blocked for as long as the longest answer in the batch. With lengths between 10 and 1000 most slots are idle most of the time. Admitting at each step keeps them busy, so the same GPU serves several times more requests. Yu and others introduced this iteration-level scheduling in Orca (2022).

--- walkthrough
In the example static batching needs 11 steps for 16 tokens in 2 slots, and continuous batching needs 8, which is the best possible. The third request also finishes at 5 instead of 11: both throughput and latency improve.

--- mistakes
- [logic] Admitting before removing finished requests costs one step per change of guest.
- [index] Recording the last step instead of the time after it.

--- further
- Real servers also have to prefill a new prompt, which delays all running answers. Add a cost of `prompt / 512` steps for each admission. What would you do about a very long prompt?

--- wrong
def simulate(requests, slots, continuous=True):
    out, t = [0] * len(requests), 0
    for i in range(0, len(requests), slots):
        g = requests[i:i + slots]
        t = max(t, g[0][0])
        for j, (_, n) in enumerate(g): out[i + j] = t + n
        t = max(out[i:i + slots])
    return out
def utilisation(requests, finish, slots):
    return sum(n for _, n in requests) / (slots * max(finish))

=== problem distillation-loss
title: Learn from the whole answer
node: surprise.infer
also: surprise.nets score.math
stage: component
load: 2/2
minutes: 10
tags: math grad sign

--- brief
A teacher does not only say "cat". It says "cat, a bit like a fox, nothing like a truck". The student should match the whole distribution, softened by a temperature $\tau$.

`distill(student, teacher, labels, tau=2.0, alpha=0.5)`, logits $(\ax{B}, \ax{V})$ and labels $(\ax{B},)$:

$$L = \alpha\,\tau^2\, \mathrm{KL}\big(p^{\tau}_{T}\,\|\,p^{\tau}_{S}\big) + (1-\alpha)\,\mathrm{CE}(\text{labels}, p_S)$$

$p^{\tau}$ is the softmax of the logits divided by $\tau$. The KL is summed over classes and averaged over the batch. The cross-entropy uses the student at temperature 1. The teacher gets no gradient.

--- goals
- Use soft targets, and know what the factor $\tau^2$ is for
- Call `F.kl_div` with its unusual conventions, or avoid it

--- starter
import torch
import torch.nn.functional as F

def distill(student, teacher, labels, tau=2.0, alpha=0.5):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def distill(student, teacher, labels, tau=2.0, alpha=0.5):
    log_s = (student / tau).log_softmax(-1)
    log_t = (teacher.detach() / tau).log_softmax(-1)
    kl = (log_t.exp() * (log_t - log_s)).sum(-1).mean()
    return alpha * tau ** 2 * kl + (1 - alpha) * F.cross_entropy(student, labels)

--- tests
def data(B=6, V=5):
    return 2 * torch.randn(B, V), 2 * torch.randn(B, V), torch.randint(V, (B,))

def test_perfect_student():
    _, t, y = data()
    close(distill(t, t, y, alpha=1.0), 0.0, msg='KL part when student and teacher agree')

def test_labels_only():
    s, t, y = data()
    close(distill(s, t, y, alpha=0.0), F.cross_entropy(s, y), msg='alpha = 0')

def test_values():
    s, t, y = data()
    close(distill(s, t, y, 4.0, 0.7), ref.distill(s, t, y, 4.0, 0.7), msg='tau = 4, alpha = 0.7')

def hidden_direction_of_the_kl():
    s, t, y = data()
    want = F.kl_div(s.log_softmax(-1), t.softmax(-1), reduction='batchmean')
    close(distill(s, t, y, 1.0, 1.0), want, msg='KL(teacher || student) at tau = 1')

def hidden_teacher_is_frozen():
    s, t, y = data(); s.requires_grad_(True); t.requires_grad_(True)
    distill(s, t, y).backward()
    true(t.grad is None and s.grad is not None, 'The gradient should reach the student only.', 'grad')

--- hints
- Compute both log-softmax values at temperature $\tau$. The KL is $\sum p_T(\log p_T - \log p_S)$.
- Sum over the classes, then take the mean over the batch. `.mean()` over everything divides by $\ax{V}$ as well.

--- why
The slope of the KL with respect to a student logit is $\frac{1}{\tau}(p_S^{\tau} - p_T^{\tau})$. For large $\tau$ the difference of the softened probabilities is itself about $\frac{1}{\tau}$ times a difference of logits. So the gradient shrinks like $1/\tau^2$, and multiplying by $\tau^2$ keeps the balance between the two terms when you change $\tau$.

--- walkthrough
Wrong classes carry the information. If the teacher gives "fox" 5% and "truck" 0.001%, the student learns something about cats and foxes from an image that shows only a cat. A high temperature makes these small numbers visible.

--- mistakes
- [math] `F.kl_div(..., reduction='mean')` divides by the number of classes as well. Use `'batchmean'`.
- [sign] Passing probabilities where `F.kl_div` wants log-probabilities as its first argument.
- [math] Leaving out $\tau^2$: the soft part becomes negligible at high temperature.

--- further
- Distil a big digit classifier into one with 8 hidden units, and compare with training the small one on labels alone.

--- wrong
import torch
import torch.nn.functional as F
def distill(student, teacher, labels, tau=2.0, alpha=0.5):
    kl = F.kl_div((student / tau).log_softmax(-1), (teacher.detach() / tau).softmax(-1), reduction='batchmean')
    return alpha * kl + (1 - alpha) * F.cross_entropy(student, labels)

=== problem magnitude-pruning
title: Delete the smallest weights
node: surprise.infer
also: compose.torch
stage: component
load: 2/2
minutes: 11
tags: logic index grad

--- brief
Remove the weights that matter least, judged by their size.

- `make_masks(model, sparsity)`: consider all parameters with two or more axes **together**. Return a dict from parameter name to a bool tensor of the same shape, `False` for the share `sparsity` of entries with the smallest absolute value across the whole model. Remove exactly `int(sparsity * total)` entries. On ties any choice is fine.
- `apply_masks(model, masks)`: set the removed weights to zero in place, without autograd noticing. Biases and other 1-D parameters stay as they are.

--- goals
- Compare weights across layers with one global ranking
- Edit parameters safely

--- starter
import torch
import torch.nn as nn

def make_masks(model, sparsity):
    raise NotImplementedError

def apply_masks(model, masks):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

def make_masks(model, sparsity):
    named = [(n, p.detach()) for n, p in model.named_parameters() if p.dim() >= 2]
    sizes = torch.cat([p.abs().flatten() for _, p in named])
    keep = torch.ones(sizes.numel(), dtype=torch.bool)
    keep[sizes.argsort()[:int(sparsity * sizes.numel())]] = False
    parts = keep.split([p.numel() for _, p in named])
    return {n: k.view_as(p) for (n, p), k in zip(named, parts)}

@torch.no_grad()
def apply_masks(model, masks):
    for n, p in model.named_parameters():
        if n in masks:
            p.mul_(masks[n])

--- tests
def net():
    return nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))

def test_exact_share():
    m = net(); k = make_masks(m, 0.4)
    eq(sorted(k), ['0.weight', '2.weight'], 'masked parameters')
    eq(sum(int((~v).sum()) for v in k.values()), 120, 'removed weights out of 300')

def test_one_ranking_for_all_layers():
    m = net()
    with torch.no_grad(): m[2].weight.fill_(5.0)
    k = make_masks(m, 0.5)
    true(k['2.weight'].all(), 'The weights of layer 2 are all large, so none of them should go. Rank all layers together.', 'logic')

def test_apply():
    m = net(); k = make_masks(m, 0.5); b = m[0].bias.clone(); w = m[0].weight.clone()
    apply_masks(m, k)
    close(m[0].weight, w * k['0.weight'], msg='pruned weight'); close(m[0].bias, b, msg='bias')

def hidden_smallest_go_first():
    m = net(); k = make_masks(m, 0.3); a = torch.cat([p.abs().flatten() for p in (m[0].weight, m[2].weight)]); f = torch.cat([k['0.weight'].flatten(), k['2.weight'].flatten()])
    true(a[~f].max() <= a[f].min(), 'A removed weight is larger than one that was kept.', 'logic')

def hidden_still_trainable():
    m = net(); apply_masks(m, make_masks(m, 0.5))
    m(torch.randn(2, 10)).sum().backward()
    true(m[0].weight.requires_grad and m[0].weight.is_leaf and m[0].weight.grad is not None, 'The parameters can no longer be trained.', 'grad')

--- hints
- Join the absolute values of all matrices into one long vector and sort that.
- `split` cuts the long mask back into pieces with the sizes of the parameters.
- Multiply in place under `torch.no_grad()`.

--- why
Setting $w_i$ to zero changes the loss by about $-g_i w_i + \tfrac12 h_i w_i^2$. After training the slope $g_i$ is near zero. If the curvatures $h_i$ are similar, the smallest $|w_i|$ costs least. That is the whole justification, and also its limit: curvatures are not all similar.

--- walkthrough
Pruned models are fine-tuned afterwards. The optimiser would bring the zeros back to life, so apply the masks again after each step. The gain is smaller than it seems: a matrix with 50% scattered zeros takes the same time to multiply. Removing whole heads, channels or layers really does speed things up.

--- mistakes
- [logic] A separate threshold per layer removes the same share everywhere, also from layers that cannot spare it.
- [grad] Replacing `m.weight` by a new tensor. The optimiser still holds the old one.

--- further
- Train a digit classifier, prune 50%, 80%, 95%, and plot the accuracy with and without 50 steps of fine-tuning.

--- wrong logic
import torch
import torch.nn as nn
def make_masks(model, sparsity):
    out = {}
    for n, p in model.named_parameters():
        if p.dim() < 2: continue
        k = torch.ones(p.numel()).bool(); k[p.detach().abs().flatten().argsort()[:int(sparsity * p.numel())]] = False
        out[n] = k.view_as(p)
    return out
@torch.no_grad()
def apply_masks(model, masks):
    for n, p in model.named_parameters():
        if n in masks: p.mul_(masks[n])

=== problem cosine-search
title: Search by meaning, quickly
node: embed.infer
also: embed.math mix.math
stage: optimize
load: 2/2
minutes: 9
tags: perf numerics index

--- brief
`search(queries, docs, k)` finds the `k` most similar documents for each query by cosine similarity. `queries` is $(Q, \ax{C})$ and `docs` is $(N, \ax{C})$. Return `(scores, idx)`, both $(Q, k)$, best first.

The starter is correct and compares one pair at a time. Rewrite it without Python loops. A document vector of zeros must get the score 0, not `nan`.

--- goals
- Turn a double loop into one matrix product
- Normalise once instead of per pair

--- starter
import torch

def search(queries, docs, k):
    scores = torch.zeros(len(queries), len(docs))
    for i, q in enumerate(queries):
        for j, d in enumerate(docs):
            n = q.norm() * d.norm()
            scores[i, j] = q @ d / n if n > 0 else 0.0
    top = scores.topk(k, dim=1)
    return top.values, top.indices

--- solution
import torch
import torch.nn.functional as F

def search(queries, docs, k):
    q, d = F.normalize(queries, dim=1), F.normalize(docs, dim=1)     # length 1, zeros stay zeros
    return tuple((q @ d.T).topk(k, dim=1))                           # (Q, N) -> (Q, k)

--- tests
def test_values():
    q, d = torch.randn(3, 8), torch.randn(10, 8)
    s, i = search(q, d, 4); a, b = ref.search(q, d, 4)
    shape(s, (3, 4), 'scores'); close(s, a, msg='scores'); eq(i, b, 'indices')

def test_length_does_not_matter():
    d = torch.tensor([[1., 0.], [0., 100.]])
    _, i = search(torch.tensor([[1., .5]]), d, 1)
    eq(i.item(), 0, 'the long vector points the wrong way')

def hidden_fast():
    q, d = torch.randn(8, 16), torch.randn(64, 16)
    n = ops(lambda: search(q, d, 3))
    true(n < 120, f'{n} torch operations for 8 queries and 64 documents. One matrix product is enough.', 'perf')

def hidden_empty_document():
    d = torch.randn(5, 4); d[2] = 0
    s, _ = search(torch.randn(2, 4), d, 5)
    true(torch.isfinite(s).all(), 'A document vector of zeros produced nan.', 'numerics')

--- hints
- If all vectors have length 1, the cosine is a plain dot product.
- All dot products between two sets of vectors are one matrix product.
- `F.normalize` divides by the length but never by zero.

--- why
$$\cos(q, d) = \frac{q}{\|q\|}\cdot\frac{d}{\|d\|}$$

Documents change rarely, so their lengths are divided out once, when the index is built. Each query then costs one product with an $(N, \ax{C})$ matrix.

--- walkthrough
This exact search handles a million documents of 384 features in a fraction of a second on a GPU. Approximate indexes such as HNSW or IVF become interesting beyond that. They inspect only a part of the documents and may miss a hit.

--- mistakes
- [numerics] `d / d.norm(dim=1, keepdim=True)` gives `nan` for an empty document, and `nan` may even win `topk`.
- [index] Normalising along axis 0 rescales features instead of documents.

--- further
- Store the documents in int8 and measure how many of the top 10 change.

--- wrong
import torch
def search(queries, docs, k):
    return tuple((queries @ docs.T).topk(k, dim=1))

=== problem fuse-rankings
title: Two searches are better than one
node: embed.infer
also: hold.llm
stage: component
load: 2/2
minutes: 10
tags: logic math

--- brief
Embeddings find paraphrases, keyword search finds names and numbers. **Reciprocal rank fusion** combines their result lists without comparing their scores.

- `fuse(rankings, c=60)`: `rankings` is a list of lists of document ids, best first. A document at rank $r$ (starting at 1) in a list earns $1/(c + r)$ from this list. Return all ids sorted by total, highest first. On ties the smaller id comes first.
- `recall_at_k(found, relevant, k)`: the share of the ids in the set `relevant` that appear in the first `k` of `found`. Return `0.0` if `relevant` is empty.

--- goals
- Combine evidence whose scales cannot be compared
- Measure retrieval before you blame the language model

--- starter
def fuse(rankings, c=60):
    raise NotImplementedError

def recall_at_k(found, relevant, k):
    raise NotImplementedError

--- solution
from collections import defaultdict

def fuse(rankings, c=60):
    total = defaultdict(float)
    for ranking in rankings:
        for r, doc in enumerate(ranking, start=1):
            total[doc] += 1 / (c + r)
    return sorted(total, key=lambda d: (-total[d], d))

def recall_at_k(found, relevant, k):
    if not relevant:
        return 0.0
    return len(set(found[:k]) & set(relevant)) / len(relevant)

--- tests
def test_agreement_wins():
    eq(fuse([[1, 2, 3], [4, 2, 5]]), [2, 1, 4, 3, 5], 'document 2 is second in both lists')

def test_recall():
    close(recall_at_k([5, 3, 9, 1], {3, 1, 7}, 3), 1 / 3, msg='recall at 3')
    close(recall_at_k([5, 3, 9, 1], {3, 1, 7}, 4), 2 / 3, msg='recall at 4')

def hidden_small_constant():
    eq(fuse([[1, 2, 3], [4, 2, 5]], c=0), [1, 2, 4, 3, 5], 'c = 0')

def hidden_one_list():
    eq(fuse([[3, 1, 2]]), [3, 1, 2], 'a single list'); eq(fuse([]), [], 'no lists')

def hidden_nothing_relevant():
    eq(recall_at_k([1, 2], set(), 2), 0.0, 'no relevant documents')

--- hints
- `enumerate(ranking, start=1)` yields the ranks.
- Sort with a key of two parts: the negative total, then the id.

--- why
A cosine of 0.7 and a keyword score of 14.2 have no common unit, but "third place" means the same in both lists. The constant $c$ flattens the curve: with $c=60$ rank 1 is worth only slightly more than rank 2, so agreement between the lists counts more than one top position. With $c = 0$ a single first place is worth 1, twice as much as a second place.

--- walkthrough
If the passage with the answer is not among the retrieved ones, no prompt can repair the answer. Measure recall first. Only when it is high does it make sense to work on the prompt or the model.

--- mistakes
- [math] Counting ranks from 0. Harmless for $c = 60$, a division by zero for $c = 0$.
- [logic] Dividing the hits by `k` gives precision, not recall.

--- further
- Precision suffers when you raise `k`. Why does that matter to a language model that has to read all `k` passages?

--- wrong
def fuse(rankings, c=60):
    out = []
    for r in zip(*rankings):
        for d in r:
            if d not in out: out.append(d)
    return out
def recall_at_k(found, relevant, k):
    return len(set(found[:k]) & set(relevant)) / k
