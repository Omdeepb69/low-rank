=== problem unequal-shards
title: Data parallel, slightly wrong
node: split.dist
also: chain.train descend.torch
stage: debug
load: 3/2
minutes: 14
tags: grad math

--- brief
This function simulates one step of data parallel training. Every rank holds the same model and its own shard of the batch, computes the **mean** loss on its shard, and the gradients are combined with an all-reduce.

`parallel_grads(model, loss_fn, shards)`: `shards` is a list of `(x, y)`, one per rank. `loss_fn(pred, y)` returns the mean over its examples. The function returns a list of gradients, one per parameter, that must equal the gradient of the mean loss over the **whole** batch.

The result is wrong with equal shards, and wrong in a second way with unequal ones. Find both faults. Shards may have different sizes.

--- goals
- Prove to yourself that data parallelism changes nothing in the mathematics
- Know when an average of averages is wrong

--- starter
import torch

def parallel_grads(model, loss_fn, shards):
    per_rank = []
    for x, y in shards:                               # each turn plays one rank
        loss_fn(model(x), y).backward()
        per_rank.append([p.grad.clone() for p in model.parameters()])
    model.zero_grad()
    # all-reduce: average over ranks
    return [sum(gs) / len(shards) for gs in zip(*per_rank)]

--- solution
import torch

def parallel_grads(model, loss_fn, shards):
    total = sum(len(x) for x, _ in shards)
    per_rank = []
    for x, y in shards:                               # each turn plays one rank
        model.zero_grad()                             # a rank starts without anyone else's gradient
        loss_fn(model(x), y).backward()
        per_rank.append([p.grad * (len(x) / total) for p in model.parameters()])
    model.zero_grad()
    return [sum(gs) for gs in zip(*per_rank)]         # all-reduce with a sum

--- tests
import torch.nn as nn
import torch.nn.functional as F

def setup(sizes):
    m = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3))
    x, y = torch.randn(sum(sizes), 4), torch.randint(0, 3, (sum(sizes),))
    F.cross_entropy(m(x), y).backward()
    want = [p.grad.clone() for p in m.parameters()]
    m.zero_grad()
    return m, list(zip(x.split(sizes), y.split(sizes))), want

def test_equal_shards():
    m, shards, want = setup([4, 4, 4])
    for g, w in zip(parallel_grads(m, F.cross_entropy, shards), want):
        true(torch.allclose(g, w, atol=1e-5), 'With equal shards the result differs from the full batch. Do ranks see each other\'s gradients?', 'grad')

def test_one_rank():
    m, shards, want = setup([6])
    for g, w in zip(parallel_grads(m, F.cross_entropy, shards), want):
        close(g, w, msg='a single rank')

def hidden_unequal_shards():
    m, shards, want = setup([8, 3, 1])
    for g, w in zip(parallel_grads(m, F.cross_entropy, shards), want):
        true(torch.allclose(g, w, atol=1e-5), 'With shards of 8, 3 and 1 examples every rank got the same say. Weight each rank by its share of the examples.', 'math')

--- hints
- The loop plays several ranks with one model object. What does `.grad` contain when the second rank starts?
- The mean of three means is the full mean only if all three groups have the same size.
- Rank $r$ needs the weight $n_r / n$, and then the ranks are summed.

--- why
$$\nabla\!\left(\frac{1}{n}\sum_i \ell_i\right) = \sum_r \frac{n_r}{n}\;\nabla\!\left(\frac{1}{n_r}\sum_{i\in r}\ell_i\right)$$

The gradient is linear, so it can be computed in pieces. With equal shards, $n_r/n = 1/N$ and a plain average is exact.

--- walkthrough
The first fault is an artefact of the simulation, but it has a real twin: gradients left over from the previous step. The second one is real. PyTorch's DDP divides by the number of ranks, always. For language models with padding, "size" means the number of tokens that count in the loss, and this differs between ranks almost always.

--- mistakes
- [math] Averaging the averages.
- [grad] Forgetting that `backward()` adds to `.grad`.

--- faster
In a real DDP script keep the plain backward pass and correct the loss: multiply the sum of token losses by `world_size / total_tokens`, with `total_tokens` from one small all-reduce.

--- further
- Gradient accumulation has exactly the same problem. Rewrite `parallel_grads` as accumulation over micro-batches. What changes?

--- wrong math
import torch
def parallel_grads(model, loss_fn, shards):
    per_rank = []
    for x, y in shards:
        model.zero_grad()
        loss_fn(model(x), y).backward()
        per_rank.append([p.grad.clone() for p in model.parameters()])
    return [sum(gs) / len(shards) for gs in zip(*per_rank)]

=== problem four-collectives
title: Four collectives with a list of tensors
node: share.dist
also: view.py
stage: component
load: 2/2
minutes: 12
tags: index shape

--- brief
Simulate the operations that connect GPUs. `xs` is a list of $N$ tensors and `xs[r]` belongs to rank `r`. Every function returns a **new list** with one result per rank and does not change its inputs.

- `all_gather(xs)`: each rank ends up with all pieces concatenated along axis 0, in rank order.
- `reduce_scatter(xs)`: each `xs[r]` has shape $(N\cdot n, \dots)$. Rank `r` ends up with chunk `r` of the **sum** over ranks.
- `all_reduce(xs)`: each rank ends up with the full sum. Build it from the two functions above, without any other sum.
- `all_to_all(xs)`: rank `r` sends its chunk `s` to rank `s`. Rank `s` concatenates what it receives, in order of the sender.

--- goals
- Know the four operations by what each rank holds before and after
- See that all-reduce is reduce-scatter followed by all-gather

--- starter
import torch

def all_gather(xs):
    raise NotImplementedError

def reduce_scatter(xs):
    raise NotImplementedError

def all_reduce(xs):
    raise NotImplementedError

def all_to_all(xs):
    raise NotImplementedError

--- solution
import torch

def all_gather(xs):
    return [torch.cat(xs) for _ in xs]

def reduce_scatter(xs):
    N = len(xs)
    parts = [x.chunk(N) for x in xs]                       # parts[sender][chunk]
    return [sum(parts[s][r] for s in range(N)) for r in range(N)]

def all_reduce(xs):
    return all_gather(reduce_scatter(xs))

def all_to_all(xs):
    N = len(xs)
    parts = [x.chunk(N) for x in xs]
    return [torch.cat([parts[s][r] for s in range(N)]) for r in range(N)]

--- tests
def ranks(N=3, n=2):
    return [torch.arange(N * n) + 100. * r for r in range(N)]

def test_all_gather():
    got = all_gather([torch.tensor([1., 2.]), torch.tensor([3., 4.])])
    eq(len(got), 2, 'number of ranks')
    for g in got:
        close(g, torch.tensor([1., 2., 3., 4.]), msg='all_gather')

def test_reduce_scatter():
    got = reduce_scatter(ranks())
    for r in range(3):
        close(got[r], sum(ranks())[2 * r:2 * r + 2], msg='reduce_scatter, rank %d' % r)

def test_all_to_all():
    got = all_to_all(ranks())
    close(got[1], torch.tensor([2., 3., 102., 103., 202., 203.]), msg='all_to_all, rank 1')

def hidden_all_reduce():
    xs = [torch.randn(6, 2) for _ in range(3)]
    for g in all_reduce(xs):
        close(g, sum(xs), msg='all_reduce')

def hidden_all_to_all_twice():
    xs = [torch.randn(8, 3) for _ in range(4)]
    for g, x in zip(all_to_all(all_to_all(xs)), xs):
        close(g, x, msg='all_to_all applied twice gives back the input')

def hidden_inputs_unchanged():
    xs = ranks(); keep = [x.clone() for x in xs]
    all_reduce(xs); all_to_all(xs); reduce_scatter(xs)
    for x, k in zip(xs, keep):
        close(x, k, msg='your function changed its input')

--- hints
- `x.chunk(N)` cuts a tensor into `N` pieces along axis 0. Build the table `parts[sender][chunk]` first.
- `reduce_scatter` and `all_to_all` read the same column of that table. One adds it up, the other concatenates it.
- `all_reduce(xs)` is one line that calls two of your functions.

--- why
Think of a table with one row per sender and one column per chunk. All-to-all is its **transpose**. Reduce-scatter sums each column. The gradient of an all-gather is a reduce-scatter, just as the gradient of a copy is a sum.

--- walkthrough
Each function answers the question "what does rank `r` hold at the end?". That is also how to read any sharding scheme: write down who holds what before and after, then name the collective that connects the two.

--- mistakes
- [index] Mixing up `parts[r][s]` and `parts[s][r]`. The receiver index picks the chunk.
- [shape] Using `torch.stack` where the pieces should be concatenated.

--- further
- With bandwidth `w` and tensors of `S` bytes, how long does each operation take at best? Three of them need about `S / w`, one needs twice that.

--- wrong index
import torch
def all_gather(xs): return [torch.cat(xs) for _ in xs]
def reduce_scatter(xs):
    parts = [x.chunk(len(xs)) for x in xs]
    return [sum(parts[s][len(xs) - 1 - r] for s in range(len(xs))) for r in range(len(xs))]
def all_reduce(xs): return all_gather(reduce_scatter(xs))
def all_to_all(xs): return [x.clone() for x in xs]

=== problem ring-all-reduce
title: All-reduce with neighbours only
node: share.dist
also: split.dist
stage: scratch
load: 4/4
minutes: 25
tags: index perf logic

--- brief
Every rank has a vector. All ranks need the sum. Each rank may only talk to its right neighbour, and nobody may become a bottleneck.

Implement `ring_all_reduce(xs, wire)`. `xs` is a list of $N$ vectors of equal length. Return a list of $N$ summed vectors and leave the inputs unchanged.

Every transfer must go through `wire.send(src, dst, tensor)`, which returns what arrives at `dst`. It rejects ranks that are not right neighbours and counts the numbers sent by each rank.

Cut each vector into $N$ chunks (lengths may differ by one). Then:

- **Reduce phase**, $N - 1$ steps: in step `s` rank `r` sends chunk `(r - s) % N` to the right, and the receiver **adds** it to its own chunk.
- **Gather phase**, $N - 1$ steps: rank `r` sends chunk `(r + 1 - s) % N`, and the receiver **overwrites** its own.

All sends of one step happen at the same time. Each rank may send at most $2(N-1)$ chunks.

--- goals
- Build the algorithm behind most multi-GPU training
- See why the traffic per GPU hardly depends on the number of GPUs

--- starter
import torch

class Wire:
    def __init__(self, N):
        self.N, self.sent = N, [0] * N

    def send(self, src, dst, tensor):
        assert dst == (src + 1) % self.N, 'rank %d may only send to its right neighbour' % src
        self.sent[src] += tensor.numel()
        return tensor.clone()

def ring_all_reduce(xs, wire):
    N = len(xs)
    raise NotImplementedError

--- solution
import torch

class Wire:
    def __init__(self, N):
        self.N, self.sent = N, [0] * N

    def send(self, src, dst, tensor):
        assert dst == (src + 1) % self.N, 'rank %d may only send to its right neighbour' % src
        self.sent[src] += tensor.numel()
        return tensor.clone()

def ring_all_reduce(xs, wire):
    N = len(xs)
    data = [[c.clone() for c in torch.tensor_split(x, N)] for x in xs]   # data[rank][chunk]

    def step(shift, add):
        arriving = []
        for r in range(N):                                               # everybody sends first
            c = (r + shift) % N
            arriving.append(((r + 1) % N, c, wire.send(r, (r + 1) % N, data[r][c])))
        for dst, c, t in arriving:                                       # then everybody receives
            data[dst][c] = data[dst][c] + t if add else t

    for s in range(N - 1):
        step(-s, add=True)
    for s in range(N - 1):
        step(1 - s, add=False)
    return [torch.cat(chunks) for chunks in data]

--- tests
def test_three_ranks():
    xs = [torch.tensor([1., 2., 3.]), torch.tensor([10., 20., 30.]), torch.tensor([100., 200., 300.])]
    for r, y in enumerate(ring_all_reduce(xs, Wire(3))):
        close(y, torch.tensor([111., 222., 333.]), msg='rank %d' % r)

def test_traffic():
    N, w = 4, Wire(4)
    ring_all_reduce([torch.randn(16) for _ in range(N)], w)
    true(max(w.sent) <= 24, 'A rank sent %d numbers. With chunks of 4 it needs only 2 * 3 * 4 = 24. Send chunks, not whole vectors.' % max(w.sent), 'perf')
    true(min(w.sent) > 0, 'Every transfer has to go through wire.send.', 'api')

def hidden_uneven_length():
    xs = [torch.randn(11) for _ in range(4)]
    for r, y in enumerate(ring_all_reduce(xs, Wire(4))):
        close(y, sum(xs), msg='length 11 on 4 ranks, rank %d' % r)

def hidden_many_ranks():
    for N in (2, 5, 8):
        xs = [torch.randn(3 * N) for _ in range(N)]
        keep = [x.clone() for x in xs]
        w = Wire(N)
        for y in ring_all_reduce(xs, w):
            close(y, sum(keep), msg='%d ranks' % N)
        for x, k in zip(xs, keep):
            close(x, k, msg='the inputs must not change')
        eq(max(w.sent), 2 * (N - 1) * 3, 'numbers sent per rank for N = %d' % N)

--- hints
- `torch.tensor_split(x, N)` allows chunks of unequal length. Keep a table `data[rank][chunk]`.
- Collect all messages of a step first, then apply them. Otherwise rank 1 passes on what it received in the same step.
- After the reduce phase rank `r` holds the finished chunk `(r + 1) % N`. That is why the second phase starts with this one.

--- why
Each rank sends $2(N-1)$ chunks of $S/N$ numbers:

$$2\,\frac{N-1}{N}\,S \;<\; 2S$$

For 8 GPUs, that is $1.75\,S$, and for 1000 GPUs almost exactly $2S$. A central server would have to receive $(N-1)S$. What does grow with $N$ is the number of steps, so for small tensors latency dominates, and libraries switch to tree algorithms.

--- walkthrough
Follow one chunk through the reduce phase. It leaves its start rank, and every rank it visits adds its own share. After $N-1$ hops it is complete. The gather phase sends the finished chunks round once more. The first phase alone is a reduce-scatter, the second an all-gather.

--- mistakes
- [index] An off-by-one in the chunk of the gather phase. Then an unfinished chunk overwrites a finished one.
- [logic] Applying a message before all others of that step are sent.
- [perf] Sending the whole vector around the ring. Correct, and $N/2$ times as much traffic.

--- further
- Step through the same algorithm in the parallel lab and compare the chunk numbers.
- If one link is half as fast as the others, how much slower is the whole operation?

--- wrong perf
import torch
class Wire:
    def __init__(self, N): self.N, self.sent = N, [0] * N
    def send(self, src, dst, tensor):
        self.sent[src] += tensor.numel(); return tensor.clone()
def ring_all_reduce(xs, wire):
    N = len(xs); total = [x.clone() for x in xs]; moving = [x.clone() for x in xs]
    for s in range(N - 1):
        moving = [wire.send((r - 1) % N, r, moving[(r - 1) % N]) for r in range(N)]
        total = [t + m for t, m in zip(total, moving)]
    return total

=== problem sharded-adam
title: Adam that owns only a slice (ZeRO stage 1)
node: trade.dist
also: share.dist average.train
stage: combine
load: 4/4
minutes: 25
tags: index shape logic

--- brief
Adam keeps two extra numbers per weight. In plain data parallelism all $N$ ranks store identical copies. ZeRO's first idea: every rank keeps the state of one slice and updates only that slice.

Build `ShardedAdam(params, N, lr, betas, eps)`, a simulation of all ranks in one object:

- View all parameters as one flat vector, padded with zeros to a multiple of $N$. Rank `r` owns slice `r`.
- `self.m[r]` and `self.v[r]` hold **only** rank `r`'s slice.
- `step(grads)`: `grads[r]` is rank `r`'s list of gradients, one per parameter.
  - reduce-scatter: rank `r` gets its slice of the gradient **averaged** over ranks
  - rank `r` updates its slice of the weights with bias-corrected Adam
  - all-gather: join the slices and copy the result back into `params`

The result must equal `torch.optim.Adam` on the averaged gradient.

--- goals
- See that sharding the optimiser is bookkeeping, not an approximation
- Combine flat buffers, collectives and Adam

--- starter
import torch

class ShardedAdam:
    def __init__(self, params, N, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.N, self.lr, self.betas, self.eps, self.t = list(params), N, lr, betas, eps, 0
        # length of one slice, then self.m and self.v as lists with one tensor per rank

    def flat(self, tensors):
        """One vector, padded with zeros to a multiple of N."""
        raise NotImplementedError

    @torch.no_grad()
    def step(self, grads):
        raise NotImplementedError

--- solution
import torch

class ShardedAdam:
    def __init__(self, params, N, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.N, self.lr, self.betas, self.eps, self.t = list(params), N, lr, betas, eps, 0
        self.total = sum(p.numel() for p in self.params)
        self.n = (self.total + N - 1) // N                       # rounded up
        self.m = [torch.zeros(self.n) for _ in range(N)]
        self.v = [torch.zeros(self.n) for _ in range(N)]

    def flat(self, tensors):
        """One vector, padded with zeros to a multiple of N."""
        x = torch.cat([t.detach().reshape(-1) for t in tensors])
        return torch.cat([x, x.new_zeros(self.n * self.N - x.numel())])

    @torch.no_grad()
    def step(self, grads):
        self.t += 1
        b1, b2 = self.betas
        flat_grads = [self.flat(g) for g in grads]               # one full gradient per rank
        weights = self.flat(self.params)
        slices = []
        for r in range(self.N):
            own = slice(r * self.n, (r + 1) * self.n)
            g = sum(f[own] for f in flat_grads) / self.N         # reduce-scatter
            self.m[r].mul_(b1).add_(g, alpha=1 - b1)
            self.v[r].mul_(b2).addcmul_(g, g, value=1 - b2)
            mhat, vhat = self.m[r] / (1 - b1 ** self.t), self.v[r] / (1 - b2 ** self.t)
            slices.append(weights[own] - self.lr * mhat / (vhat.sqrt() + self.eps))
        new, at = torch.cat(slices), 0                           # all-gather
        for p in self.params:
            p.copy_(new[at:at + p.numel()].view_as(p))
            at += p.numel()

--- tests
def make():
    torch.manual_seed(2)
    return [torch.randn(3, 5).requires_grad_(), torch.randn(7).requires_grad_(), torch.randn(2, 2).requires_grad_()]

def run(N, steps=4):
    a, b = make(), make()
    mine, theirs = ShardedAdam(a, N, lr=0.05), torch.optim.Adam(b, lr=0.05)
    for _ in range(steps):
        grads = [[torch.randn_like(p) for p in a] for _ in range(N)]
        mine.step(grads)
        for i, p in enumerate(b):
            p.grad = sum(g[i] for g in grads) / N
        theirs.step()
    return a, b, mine

def test_equals_adam():
    a, b, _ = run(2)
    for i, (p, q) in enumerate(zip(a, b)):
        close(p, q, msg='parameter %d on 2 ranks' % i)

def test_state_is_sharded():
    _, _, opt = run(4, steps=1)
    eq(len(opt.m), 4, 'one state tensor per rank')
    true(all(m.numel() == 7 for m in opt.m + opt.v), 'A rank should hold the state of 7 weights: 26 weights padded to 28, cut into 4.', 'shape')

def hidden_padding():
    for N in (1, 3, 5, 8):
        a, b, _ = run(N)
        for i, (p, q) in enumerate(zip(a, b)):
            close(p, q, msg='parameter %d on %d ranks' % (i, N))

def hidden_small_gradients():
    a, b = make(), make()
    mine, theirs = ShardedAdam(a, 4, lr=0.1, eps=1e-2), torch.optim.Adam(b, lr=0.1, eps=1e-2)
    grads = [[torch.full_like(p, 0.01) for p in a] for _ in range(4)]
    mine.step(grads)
    for p in b:
        p.grad = torch.full_like(p, 0.01)
    theirs.step()
    true(torch.allclose(a[0], b[0], atol=1e-5), 'With a large eps the size of the gradient matters. Average over ranks, do not sum.', 'math')

--- hints
- Slice length: `(total + N - 1) // N`. With 26 weights and 4 ranks that is 7, and 2 zeros are padding.
- Rank `r` owns `slice(r * n, (r + 1) * n)` of the flat weights, of the flat gradients, and of nothing else.
- After `torch.cat(slices)` walk through the parameters with a running offset and `copy_` each part back. The padding is simply never read.

--- why
Adam acts on each number separately. So the update of slice $r$ needs only the weights, gradients and state of slice $r$. Mixed precision training with Adam stores 16 bytes per weight: 2 for the weight, 2 for the gradient, 4 for an fp32 copy and 8 for $m$ and $v$. Stage 1 shards the last 12:

$$4 + \frac{12}{N}\ \ \mathrm{bytes\ per\ weight}$$

Traffic does not grow, because reduce-scatter plus all-gather **is** an all-reduce.

--- walkthrough
The flat vector removes any trouble with shapes: a slice may start in the middle of a weight matrix. Padding makes all slices equal, which the collectives need. An optimiser that looks at a whole matrix, such as Muon or Shampoo, does not split this easily.

--- mistakes
- [math] Summing over ranks instead of averaging. Adam nearly hides this, because $m/\sqrt{v}$ does not change with the scale of the gradient. Only `eps` and clipping give it away.
- [index] Cutting the unpadded vector, so the last rank gets a shorter slice.

--- further
- Stage 2 also frees the gradient of all other slices as soon as it has been reduced. Which line would do that?
- Stage 3 shards the weights themselves. Where would the extra all-gather go?

--- wrong logic
import torch
class ShardedAdam:
    def __init__(self, params, N, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.N, self.lr, self.betas, self.eps, self.t = list(params), N, lr, betas, eps, 0
        self.n = (sum(p.numel() for p in self.params) + N - 1) // N
        self.m = [torch.zeros(self.n) for _ in range(N)]; self.v = [torch.zeros(self.n) for _ in range(N)]
    def flat(self, ts):
        x = torch.cat([t.detach().reshape(-1) for t in ts])
        return torch.cat([x, x.new_zeros(self.n * self.N - x.numel())])
    @torch.no_grad()
    def step(self, grads):
        self.t += 1; b1, b2 = self.betas; w = self.flat(self.params); out = []
        for r in range(self.N):
            own = slice(r * self.n, (r + 1) * self.n); g = self.flat(grads[r])[own]
            self.m[r].mul_(b1).add_(g, alpha=1 - b1); self.v[r].mul_(b2).addcmul_(g, g, value=1 - b2)
            out.append(w[own] - self.lr * self.m[r] / (1 - b1 ** self.t) / ((self.v[r] / (1 - b2 ** self.t)).sqrt() + self.eps))
        new, at = torch.cat(out), 0
        for p in self.params:
            p.copy_(new[at:at + p.numel()].view_as(p)); at += p.numel()

=== problem zero-ledger
title: Bytes per GPU for every ZeRO stage
node: trade.dist
also: trade.train
stage: component
load: 3/2
minutes: 12
tags: math concept

--- brief
Write the ledger that tells you whether a model fits, before you rent a cluster. Training uses bf16 weights and gradients (2 bytes each) and AdamW with an fp32 master copy plus $m$ and $v$ (4 bytes each).

- `state_bytes(P, N, stage)`: bytes per GPU for `P` parameters on `N` GPUs.
  - stage 0: everything replicated
  - stage 1: optimiser state (master copy, $m$, $v$) sharded
  - stage 2: gradients sharded as well
  - stage 3: weights sharded as well
- `sent(P, N, stage)`: numbers each GPU **sends** per training step. An all-gather or a reduce-scatter of a vector of length $P$ costs $P(N-1)/N$, and an all-reduce costs both. Stages 0 to 2 need one all-reduce of the gradients, or its two halves. Stage 3 needs an all-gather of the weights for the forward pass, another one for the backward pass, and a reduce-scatter of the gradients.
- `largest_model(budget, N, stage)`: the most parameters (float) whose state fits into `budget` bytes per GPU.

--- goals
- Remember one formula, 16 bytes per weight, and derive the rest
- See what stage 3 costs in traffic

--- starter
import torch

def state_bytes(P, N, stage):
    raise NotImplementedError

def sent(P, N, stage):
    raise NotImplementedError

def largest_model(budget, N, stage):
    raise NotImplementedError

--- solution
import torch

def state_bytes(P, N, stage):
    weights, grads, optimiser = 2 * P, 2 * P, 12 * P
    if stage >= 1:
        optimiser /= N
    if stage >= 2:
        grads /= N
    if stage >= 3:
        weights /= N
    return weights + grads + optimiser

def sent(P, N, stage):
    once = P * (N - 1) / N
    return once * (3 if stage == 3 else 2)

def largest_model(budget, N, stage):
    return budget / state_bytes(1, N, stage)

--- tests
def test_one_gpu():
    for s in range(4):
        close(state_bytes(7e9, 1, s) / 1e9, 112., msg='7 billion weights on one GPU, stage %d, in GB' % s)

def test_eight_gpus():
    close(torch.tensor([state_bytes(7e9, 8, s) / 1e9 for s in range(4)]), torch.tensor([112., 38.5, 26.25, 14.]), msg='GB per GPU for stages 0 to 3')

def hidden_sent():
    close(torch.tensor([sent(8e9, 8, s) / 1e9 for s in range(4)]), torch.tensor([14., 14., 14., 21.]), msg='billions of numbers sent for stages 0 to 3')

def hidden_largest():
    for s in range(4):
        close(largest_model(80e9, 64, s) / 1e9, ref.largest_model(80e9, 64, s) / 1e9, msg='largest model in billions, stage %d' % s)

--- hints
- Start with the ledger for one weight: 2 + 2 + 4 + 4 + 4 bytes.
- Each stage divides one more entry of the ledger by `N`.
- `state_bytes` is proportional to `P`, so `largest_model` is a division by the cost of one weight.

--- why
$$16P \;\to\; \left(4+\tfrac{12}{N}\right)P \;\to\; \left(2+\tfrac{14}{N}\right)P \;\to\; \tfrac{16}{N}P$$

Stage 1 and 2 have a floor that does not depend on the number of GPUs. Only stage 3 lets the model grow with the cluster, at 1.5 times the traffic.

--- walkthrough
For 80 GB per GPU and 64 GPUs, stage 0 stops at 5 billion parameters, stage 3 at 320 billion. The ledger leaves out activations and buffers, so the real limits are lower. Activations depend on the batch and on checkpointing, not on ZeRO.

--- mistakes
- [math] Forgetting the fp32 master copy. A bf16 weight cannot absorb a small update, so the optimiser needs it.
- [concept] Believing that ZeRO shrinks activations. It does not.

--- further
- Add activations: $\ax{B}\ax{T}\ax{C}$ times the number of layers, times a constant you measure. When do they dominate?
- Some models train without a master copy, in pure bf16. How do the four numbers change?

--- wrong logic
import torch
def state_bytes(P, N, stage):
    o = 12 * P / (N if stage else 1)
    return 4 * P + o
def sent(P, N, stage): return 2 * P * (N - 1) / N
def largest_model(budget, N, stage): return budget / state_bytes(1, N, stage)
