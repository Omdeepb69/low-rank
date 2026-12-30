=== problem split-linear
title: Cut a linear layer by columns, then by rows
node: shape.dist
also: mix.math share.dist
stage: scratch
load: 4/3
minutes: 20
tags: shape math

--- brief
Build the two parallel layers of Megatron-LM, simulated with lists (one entry per rank). `W` has PyTorch's layout $(\mathrm{out}, \mathrm{in})$, and $y = xW^{\top} + b$.

- **Column parallel**: cut the *output* features. `column_linear(x, Ws, bs)`: each rank has the full `x`, its slice `Ws[r]` of shape $(\mathrm{out}/N, \mathrm{in})$ and its slice of the bias. Return a list of partial outputs. No communication.
- **Row parallel**: cut the *input* features. `row_linear(xs, Ws, b)`: rank `r` has only its slice `xs[r]` of the features and `Ws[r]` of shape $(\mathrm{out}, \mathrm{in}/N)$. Return the full output as **one** tensor. The sum over ranks is the all-reduce.
- `shard(W, b, N, kind)`: return `(Ws, bs)` for `kind='column'` and `(Ws, b)` for `kind='row'`.
- `parallel_mlp(x, layer1, layer2, N)`: $\mathrm{layer2}(\mathrm{gelu}(\mathrm{layer1}(x)))$ for two `nn.Linear`, with only **one** all-reduce.

--- goals
- Derive both cuts from "which index is summed over?"
- Chain them so that the expensive gather in the middle disappears

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

def shard(W, b, N, kind):
    raise NotImplementedError

def column_linear(x, Ws, bs):
    raise NotImplementedError

def row_linear(xs, Ws, b):
    raise NotImplementedError

def parallel_mlp(x, layer1, layer2, N):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

def shard(W, b, N, kind):
    if kind == 'column':
        return list(W.chunk(N, dim=0)), list(b.chunk(N))     # output features are the rows of W
    return list(W.chunk(N, dim=1)), b                        # input features are its columns

def column_linear(x, Ws, bs):
    return [x @ W.T + b for W, b in zip(Ws, bs)]

def row_linear(xs, Ws, b):
    return sum(x @ W.T for x, W in zip(xs, Ws)) + b          # all-reduce, then the bias once

def parallel_mlp(x, layer1, layer2, N):
    hidden = column_linear(x, *shard(layer1.weight, layer1.bias, N, 'column'))
    hidden = [F.gelu(h) for h in hidden]                     # elementwise, so each rank works alone
    return row_linear(hidden, *shard(layer2.weight, layer2.bias, N, 'row'))

--- tests
def test_shard_shapes():
    l = nn.Linear(6, 8)
    Ws, bs = shard(l.weight, l.bias, 2, 'column')
    shape(Ws[0], (4, 6), 'column shard'); shape(bs[1], (4,), 'bias of a column shard')
    Ws, b = shard(l.weight, l.bias, 2, 'row')
    shape(Ws[0], (8, 3), 'row shard'); shape(b, (8,), 'bias of the row version')

def test_column():
    l, x = nn.Linear(6, 8), torch.randn(3, 6)
    ys = column_linear(x, *shard(l.weight, l.bias, 4, 'column'))
    eq(len(ys), 4, 'number of partial outputs')
    close(torch.cat(ys, -1), l(x), msg='column parallel')

def test_row():
    l, x = nn.Linear(6, 8), torch.randn(3, 6)
    close(row_linear(list(x.chunk(3, -1)), *shard(l.weight, l.bias, 3, 'row')), l(x), msg='row parallel')

def hidden_mlp():
    a, b, x = nn.Linear(6, 24), nn.Linear(24, 6), torch.randn(2, 5, 6)
    close(parallel_mlp(x, a, b, 4), b(F.gelu(a(x))), msg='MLP on 4 ranks')

def hidden_gradients_match():
    a, b, x = nn.Linear(4, 8), nn.Linear(8, 4), torch.randn(3, 4)
    parallel_mlp(x, a, b, 2).pow(2).sum().backward()
    g = a.weight.grad.clone(); a.zero_grad()
    b(F.gelu(a(x))).pow(2).sum().backward()
    close(g, a.weight.grad, msg='gradient of the first layer')

--- hints
- $y_k = \sum_j W_{kj}x_j$. Cutting $k$ gives independent pieces of the output. Cutting $j$ gives partial sums.
- `chunk` along `dim=0` of `W` cuts output features, along `dim=1` input features.
- The partial outputs of the first layer are exactly the inputs that a row-parallel layer wants. GELU acts on each number alone, so nothing needs to be gathered.

--- why
$$y_k = \sum_{r}\ \sum_{j\in r} W_{kj}\,x_j$$

Cutting an index that survives gives concatenation. Cutting an index that is summed gives a sum over ranks. This is the same rule you know from einsum, with ranks in place of loops.

--- walkthrough
"Column" and "row" refer to the matrix $A$ in the paper's $Y = XA$, which is the transpose of PyTorch's weight. That is why column parallel cuts `dim=0` here. The attention layer splits the same way: queries, keys and values are column parallel by heads, and the output projection is row parallel. So a block needs two all-reduces in the forward pass.

--- mistakes
- [math] Adding the bias on every rank before the sum, so it counts $N$ times.
- [shape] Cutting `dim=1` for the column-parallel layer because of its name.

--- further
- What is the backward pass of "every rank gets a copy of `x`"? Write it down as a collective.
- LayerNorm acts across the features. Can you place it between the two layers without communication?

--- wrong logic
import torch
import torch.nn as nn
import torch.nn.functional as F
def shard(W, b, N, kind):
    if kind == 'column': return list(W.chunk(N, 0)), list(b.chunk(N))
    return list(W.chunk(N, 1)), b
def column_linear(x, Ws, bs): return [x @ W.T + b for W, b in zip(Ws, bs)]
def row_linear(xs, Ws, b): return sum(x @ W.T + b for x, W in zip(xs, Ws)) * 0.5
def parallel_mlp(x, l1, l2, N):
    return row_linear([F.gelu(h) for h in column_linear(x, *shard(l1.weight, l1.bias, N, 'column'))], *shard(l2.weight, l2.bias, N, 'row'))

=== problem pipeline-timetable
title: The timetable of a pipeline
node: compose.dist
stage: scratch
load: 3/3
minutes: 18
tags: logic math index

--- brief
A model is cut into $p$ stages on $p$ devices. The batch is cut into $M$ micro-batches. Simulate the schedule.

`simulate(fwd, bwd, M)`: `fwd[s]` and `bwd[s]` are the seconds that stage `s` needs for one micro-batch. Return `(total, idle)`: the time when everything is done, and the fraction of all device time that is idle.

Rules (the GPipe schedule):

- Each device does one thing at a time: first all its forward passes in the order $0,\dots,M-1$, then all its backward passes in the same order.
- Forward of micro-batch $m$ on stage $s$ needs the forward of $m$ on stage $s-1$.
- Backward of $m$ on stage $s$ needs the backward of $m$ on stage $s+1$. On the **last** stage it only needs that stage's own forwards to be done.
- Everything starts as early as possible. Transfers are free.

`micro_batches_for(p, target)`: the smallest $M$ for which the idle fraction of $p$ equal stages is at most `target`.

--- goals
- Turn dependencies into start times
- See where the pipeline bubble comes from and how to shrink it

--- starter
def simulate(fwd, bwd, M):
    p = len(fwd)
    raise NotImplementedError

def micro_batches_for(p, target):
    raise NotImplementedError

--- solution
def simulate(fwd, bwd, M):
    p = len(fwd)
    free = [0.0] * p                         # when each device is available again
    ready = [0.0] * M                        # when each micro-batch leaves the previous stage
    for s in range(p):
        for m in range(M):
            free[s] = ready[m] = max(free[s], ready[m]) + fwd[s]
    ready = [0.0] * M                        # on the last stage only its own work matters
    for s in reversed(range(p)):
        for m in range(M):
            free[s] = ready[m] = max(free[s], ready[m]) + bwd[s]
    total = max(free)
    work = M * (sum(fwd) + sum(bwd))
    return total, 1 - work / (p * total)

def micro_batches_for(p, target):
    M = 1
    while (p - 1) / (M + p - 1) > target:
        M += 1
    return M

--- tests
def test_one_micro_batch():
    total, idle = simulate([1, 1, 1, 1], [1, 1, 1, 1], 1)
    close(total, 8., msg='total time')
    close(idle, 0.75, msg='with one micro-batch only one of four devices works at a time')

def test_eight_micro_batches():
    total, idle = simulate([1] * 4, [1] * 4, 8)
    close(total, 22., msg='total time')
    close(idle, 3 / 11, msg='idle fraction')

def hidden_slow_stage():
    total, _ = simulate([1, 3, 1], [1, 3, 1], 4)
    close(total, ref.simulate([1, 3, 1], [1, 3, 1], 4)[0], msg='the slowest stage sets the pace')

def hidden_uneven():
    f, b = [2, 1, 1.5], [4, 2.5, 3]
    got, want = simulate(f, b, 5), ref.simulate(f, b, 5)
    close(got[0], want[0], msg='total time'); close(got[1], want[1], msg='idle fraction')

def hidden_micro_batches():
    eq(micro_batches_for(4, 0.1), 27, 'four stages, at most 10% idle')
    eq(micro_batches_for(8, 0.5), 7, 'eight stages, at most 50% idle')
    eq(micro_batches_for(1, 0.0), 1, 'a single stage never waits')

--- hints
- Two things can delay a task: its device is busy, or its input is not there. Start time is the `max` of the two.
- One number per device ("free at") and one per micro-batch ("ready at") are enough. Update both after each task.
- For equal stages the forward part takes $M + p - 1$ slots, of which each device uses $M$.

--- why
With equal stages each half takes $M + p - 1$ slots, so

$$\mathrm{idle} = \frac{p-1}{M+p-1}$$

For $p = 4$ and $M = 8$ that is 27%, and for $M = 27$ it is 10%. More micro-batches shrink the bubble, but each one gets smaller, uses the GPU less well, and all their activations wait in memory.

--- walkthrough
The line `free[s] = ready[m] = max(...) + t` is the entire simulation. The loop over stages goes forwards, then backwards. In the backward half `ready` starts at zero, because the last stage waits only for itself, and `free` already knows when its forwards ended.

--- mistakes
- [logic] Computing the total as the sum over stages of $M$ times the stage time, which is what one device would need.
- [math] Dividing the work by the total instead of by $p$ times the total.

--- further
- Change the order to 1F1B: after a warm-up each device alternates between forward and backward. The bubble stays, but how many micro-batches wait in memory?
- Where would you put the embedding and the output layer, which are cheap in compute but large in memory?

--- wrong logic
def simulate(fwd, bwd, M):
    p = len(fwd)
    total = float(M * (sum(fwd) + sum(bwd)))
    return total, 1 - 1 / p
def micro_batches_for(p, target):
    return p

=== problem ring-attention
title: Attention around a ring
node: place.dist
also: lookup.gpu share.dist next.tfm
stage: combine
load: 5/4
minutes: 28
tags: mask index numerics

--- brief
A context is too long for one device. Split the **time** axis: rank `r` holds a slice of the queries, keys and values. The queries stay at home. The key-value slices travel around a ring until everyone has seen them all.

`ring_attention(qs, ks, vs, causal=False)` returns `(outs, sent)`.

- `qs[r]`, `ks[r]`, `vs[r]` are $(\ax{T}_r, D)$. Slices may have different lengths. Rank 0 holds the earliest positions.
- There are $N$ rounds. In each round every rank attends to the slice it currently holds and updates its running softmax state. **Between** rounds everyone passes its key-value slice to the right neighbour.
- The mask needs **global** positions, so the start position of a slice must travel with it.
- `outs[r]` is rank `r`'s part of the exact attention output, $(\ax{T}_r, D)$.
- `sent[r]` is how many numbers of keys and values rank `r` sent. No rank may ever hold more than one foreign slice.

--- goals
- Reuse the streaming softmax with chunks that arrive from other machines
- Keep positions correct when data moves

--- starter
import torch

def ring_attention(qs, ks, vs, causal=False):
    N = len(qs)
    raise NotImplementedError

--- solution
import torch

def ring_attention(qs, ks, vs, causal=False):
    N, D = len(qs), qs[0].size(1)
    first = [sum(q.size(0) for q in qs[:r]) for r in range(N)]              # global start of each slice
    m = [q.new_full((q.size(0), 1), -1e30) for q in qs]
    l = [q.new_zeros(q.size(0), 1) for q in qs]
    o = [q.new_zeros(q.size(0), D) for q in qs]
    held = [(ks[r], vs[r], first[r]) for r in range(N)]
    sent = [0] * N
    for step in range(N):
        for r in range(N):                                                  # all ranks at the same time
            k, v, at = held[r]
            S = qs[r] @ k.T / D ** 0.5                                      # (T_r, T_s)
            if causal:
                rows = first[r] + torch.arange(qs[r].size(0))
                cols = at + torch.arange(k.size(0))
                S = S.masked_fill(cols[None, :] > rows[:, None], float('-inf'))
            new = torch.maximum(m[r], S.max(1, keepdim=True).values)
            p, fix = (S - new).exp(), (m[r] - new).exp()
            l[r], o[r], m[r] = fix * l[r] + p.sum(1, keepdim=True), fix * o[r] + p @ v, new
        if step < N - 1:
            for r in range(N):
                sent[r] += held[r][0].numel() + held[r][1].numel()
            held = [held[(r - 1) % N] for r in range(N)]                    # everyone passes to the right
    return [a / b for a, b in zip(o, l)], sent

--- tests
import torch.nn.functional as F

def data(sizes, D=4):
    T = sum(sizes)
    q, k, v = torch.randn(T, D), torch.randn(T, D), torch.randn(T, D)
    return (q, k, v), [list(t.split(sizes)) for t in (q, k, v)]

def test_full():
    (q, k, v), parts = data([3, 3, 3])
    outs, _ = ring_attention(*parts)
    eq(len(outs), 3, 'one output per rank')
    close(torch.cat(outs), F.scaled_dot_product_attention(q, k, v), msg='without a mask')

def test_traffic():
    _, parts = data([3, 3, 3])
    eq(list(ring_attention(*parts)[1]), [48, 48, 48], '2 transfers of 2 * 3 * 4 numbers')

def hidden_causal():
    (q, k, v), parts = data([3, 3, 3])
    outs, _ = ring_attention(*parts, causal=True)
    true(torch.allclose(torch.cat(outs), F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5),
         'The causal result is wrong. Do the masks use positions within the slice instead of global ones?', 'mask')

def hidden_uneven_slices():
    (q, k, v), parts = data([2, 5, 1, 4])
    for causal in (False, True):
        outs, sent = ring_attention(*parts, causal=causal)
        close(torch.cat(outs), F.scaled_dot_product_attention(q, k, v, is_causal=causal), msg='slices of 2, 5, 1, 4 with causal=%s' % causal)
    eq(list(sent), ref.ring_attention(*parts)[1], 'numbers sent with uneven slices')

--- hints
- Each rank runs `online-softmax`, and its chunks are the slices that come by. Keep `m`, `l`, `o` for every rank.
- Let the travelling package be a tuple `(k, v, start)`. Then the mask is `start + column > first[r] + row`.
- With a causal mask, rank 0 meets slices that are completely masked. The finite start value `-1e30` for the maximum makes that harmless.

--- why
The streaming softmax does not care in which order the chunks arrive, nor where they come from:

$$o_t = \frac{\sum_{s}\ \sum_{j\in s} e^{q_t\cdot k_j}\,v_j}{\sum_{s}\ \sum_{j\in s} e^{q_t\cdot k_j}}$$

Both sums run over slices $s$. Every rank sends $N-1$ slices, so in total each rank sees all keys but never stores more than one foreign slice.

--- walkthrough
Memory per rank is linear in $\ax{T}/N$, and the compute per rank is $\ax{T}^2/N$. While a rank computes on one slice, the next one can already travel, so on real hardware the transfer is often hidden behind the compute. With a causal mask the work is unbalanced: rank 0 needs one slice and the last rank needs all of them.

--- mistakes
- [mask] Applying a triangular mask to every slice.
- [logic] Averaging the outputs of different slices, without weighting them by their share of the normaliser.
- [index] Sending after the last round as well, which moves everything once more for nothing.

--- further
- Give each rank every $N$-th token instead of a contiguous slice ("striped"). How does that balance the causal work?

--- wrong mask
import torch
def ring_attention(qs, ks, vs, causal=False):
    N, D = len(qs), qs[0].size(1); outs = []
    for r in range(N):
        S = torch.cat([(qs[r] @ k.T / D ** 0.5).masked_fill(torch.ones(qs[r].size(0), k.size(0)).triu(1).bool() & causal, float('-inf')) for k in ks], 1)
        outs.append(S.softmax(1) @ torch.cat(vs))
    return outs, [2 * sum(k.numel() for i, k in enumerate(ks) if i != (r + 1) % N) for r in range(N)]

=== problem expert-exchange
title: Send tokens to their experts and back
node: gate.dist
also: gate.llm share.dist
stage: combine
load: 4/4
minutes: 25
tags: index perf shape

--- brief
In a mixture of experts each token goes to one expert, and the experts live on different ranks. Expert `e` lives on rank `e // per_rank`. Simulate the exchange.

`exchange(xs, ids, experts, per_rank)`:

- `xs[r]` is $(n_r, \ax{C})$, the tokens of rank `r`. `ids[r]` is $(n_r,)$, the expert of each token.
- `experts` is a list of functions $(n, \ax{C}) \to (n, \ax{C})$. There are $N\cdot \mathrm{per\_rank}$ of them.
- Return `(outs, counts)`: `outs[r]` has the shape and the **token order** of `xs[r]`. `counts[r][s]` is the number of tokens rank `r` sent to rank `s`.

Move tensors between ranks only through the given `all_to_all`. Call every expert **at most once**, with all its tokens from all ranks. Some ranks or experts may receive nothing.

--- goals
- Sort, exchange, compute, exchange back, undo the sort
- See that the traffic depends on what the router decides

--- starter
import torch

def all_to_all(parts):
    """parts[sender][receiver] is a tensor. Returns got[receiver][sender]."""
    N = len(parts)
    return [[parts[s][r] for s in range(N)] for r in range(N)]

def exchange(xs, ids, experts, per_rank):
    N = len(xs)
    raise NotImplementedError

--- solution
import torch

def all_to_all(parts):
    """parts[sender][receiver] is a tensor. Returns got[receiver][sender]."""
    N = len(parts)
    return [[parts[s][r] for s in range(N)] for r in range(N)]

def exchange(xs, ids, experts, per_rank):
    N = len(xs)
    homes = [i // per_rank for i in ids]                                     # rank of each token's expert
    where = [[(h == s).nonzero().flatten() for s in range(N)] for h in homes]  # where[r][s]: rows of rank r for s
    counts = [[w.numel() for w in row] for row in where]
    tokens = all_to_all([[xs[r][w] for w in where[r]] for r in range(N)])
    labels = all_to_all([[ids[r][w] for w in where[r]] for r in range(N)])
    replies = []
    for r in range(N):                                                       # rank r serves its experts
        x, e = torch.cat(tokens[r]), torch.cat(labels[r])
        y = torch.zeros_like(x)
        for k in range(r * per_rank, (r + 1) * per_rank):
            mine = e == k
            if mine.any():
                y[mine] = experts[k](x[mine])
        replies.append(list(y.split([t.size(0) for t in tokens[r]])))        # cut by original sender
    back = all_to_all(replies)
    outs = []
    for r in range(N):
        out = torch.zeros_like(xs[r])
        for s in range(N):
            out[where[r][s]] = back[r][s]                                    # undo the sort
        outs.append(out)
    return outs, counts

--- tests
def setup(sizes, E, seed=0):
    torch.manual_seed(seed)
    xs = [torch.randn(n, 3) for n in sizes]
    ids = [torch.randint(0, E, (n,)) for n in sizes]
    calls = [0] * E
    def expert(k):
        def f(x):
            calls[k] += 1
            return x * (k + 1) + k
        return f
    return xs, ids, [expert(k) for k in range(E)], calls

def check(xs, ids, outs, msg):
    for r, (x, i, o) in enumerate(zip(xs, ids, outs)):
        shape(o, x.shape, '%s, rank %d' % (msg, r))
    if torch.allclose(torch.cat(outs).sum(0), sum((x * (i[:, None] + 1) + i[:, None]).sum(0) for x, i in zip(xs, ids)), atol=1e-3):
        true(all(torch.allclose(o, x * (i[:, None] + 1) + i[:, None], atol=1e-4) for x, i, o in zip(xs, ids, outs)),
             'The right values came back to the wrong tokens. Undo the sort on the rank that sent them.', 'index')
    for r, (x, i, o) in enumerate(zip(xs, ids, outs)):
        close(o, x * (i[:, None] + 1) + i[:, None], msg='%s, rank %d' % (msg, r))

def test_two_ranks():
    xs, ids, experts, _ = setup([5, 4], 4)
    outs, _ = exchange(xs, ids, experts, 2)
    check(xs, ids, outs, 'two ranks with two experts each')

def test_counts():
    xs = [torch.ones(3, 2), torch.ones(2, 2)]
    ids = [torch.tensor([0, 1, 1]), torch.tensor([1, 1])]
    _, counts = exchange(xs, ids, [lambda x: x, lambda x: x], 1)
    eq([list(map(int, c)) for c in counts], [[1, 2], [0, 2]], 'tokens sent from rank r to rank s')

def hidden_experts_run_once():
    xs, ids, experts, calls = setup([30, 20, 10], 6)
    outs, _ = exchange(xs, ids, experts, 2)
    check(xs, ids, outs, 'three ranks')
    true(max(calls) <= 1, 'An expert ran %d times. Collect its tokens from all ranks, then call it once.' % max(calls), 'perf')

def hidden_idle_rank():
    xs, _, experts, _ = setup([4, 3], 2)
    ids = [torch.zeros(4, dtype=torch.long), torch.zeros(3, dtype=torch.long)]
    outs, counts = exchange(xs, ids, experts, 1)
    check(xs, ids, outs, 'all tokens want expert 0')

--- hints
- For rank `r` and target `s` keep the row numbers: `(ids[r] // per_rank == s).nonzero().flatten()`. You need them twice.
- Send the tokens and their expert ids with two exchanges that use the same row numbers.
- The reply of rank `r` is one tensor in the order of arrival. Cut it with `split([number from sender 0, ...])`, exchange again, and write with `out[rows] = reply`.

--- why
The exchange is a permutation of tokens across machines, and the way back is its inverse. If $P$ sorts tokens by expert, then

$$Y = P^{-1}\, f(P X)$$

Per layer and rank about $n\,\ax{C}\,(N-1)/N$ numbers travel out, and the same back, provided the router spreads tokens evenly.

--- walkthrough
Row numbers never leave their rank. Only tokens and expert ids travel, so the sender alone knows how to put the answers back. Real systems first exchange the counts, since a rank must know how much memory to prepare. `dist.all_to_all_single` takes these counts as split sizes.

--- mistakes
- [index] Returning the tokens in the order of arrival. Shapes match and the values belong to other tokens.
- [perf] Calling an expert once per sender. GPUs want one large batch.

--- further
- Print `counts` for a router that loves one expert. The slowest rank sets the pace. Which loss term fights this?

--- wrong index
import torch
def exchange(xs, ids, experts, per_rank):
    N = len(xs); x, e = torch.cat(xs), torch.cat(ids); parts, order = [], []
    for k, f in enumerate(experts):
        w = (e == k).nonzero().flatten()
        if len(w): parts.append(f(x[w]))
    y = torch.cat(parts)
    counts = [[int((i // per_rank == s).sum()) for s in range(N)] for i in ids]
    return list(y.split([len(t) for t in xs])), counts

=== problem choose-a-plan
title: Choose a parallel plan
node: measure.dist
also: trade.dist shape.dist compose.dist
stage: combine
load: 4/3
minutes: 22
tags: math logic concept

--- brief
Write the planner you would want before renting GPUs. A plan is `(dp, tp, pp)`: data, tensor and pipeline parallel degrees.

`plans(model, cluster)` returns all **valid** plans as dictionaries with keys `dp, tp, pp, memory, time`, sorted by time. Models and clusters are dictionaries, see the starter. For each plan:

- `dp * tp * pp == gpus`, `tp <= per_node`, `tp` divides `heads`, `pp` divides `layers`, and `dp` divides `batch`.
- `memory` $= (16\,P + A\cdot \mathrm{batch}/dp)\,/\,(tp\cdot pp)$, where $A$ is `act_bytes` per example. Must be at most `gpu_bytes`.
- `time` = compute + tensor + data, in seconds:
  - compute $= F\cdot\mathrm{batch}\,/\,(\mathrm{gpus}\cdot\mathrm{flops})\cdot(M+pp-1)/M$, with `F = flops_per_example` and `M = micro` micro-batches
  - tensor $= 0$ if `tp == 1`, else $8\cdot(\mathrm{layers}/pp)\cdot \mathrm{wire}\cdot (\mathrm{batch}/dp)\,(tp-1)/tp\,/\,\mathrm{fast}$, where `wire` is the bytes of one layer's activation per example
  - data $= 2\cdot 2P/(tp\cdot pp)\,(dp-1)/dp\,/\,\mathrm{slow}$

The model is crude on purpose. Its ranking is what counts.

--- goals
- Combine the three cuts under one budget
- See which term rules out which plan

--- starter
MODEL = dict(P=7e9, layers=32, heads=32, batch=64, act_bytes=4e9, flops_per_example=3.4e14, wire=6.7e7)
CLUSTER = dict(gpus=16, per_node=8, gpu_bytes=80e9, flops=4e14, fast=4e11, slow=5e10, micro=8)

def plans(model, cluster):
    raise NotImplementedError

--- solution
MODEL = dict(P=7e9, layers=32, heads=32, batch=64, act_bytes=4e9, flops_per_example=3.4e14, wire=6.7e7)
CLUSTER = dict(gpus=16, per_node=8, gpu_bytes=80e9, flops=4e14, fast=4e11, slow=5e10, micro=8)

def plans(model, cluster):
    m, c, out = model, cluster, []
    n = c['gpus']
    for tp in range(1, n + 1):
        for pp in range(1, n // tp + 1):
            if n % (tp * pp):
                continue
            dp = n // (tp * pp)
            if tp > c['per_node'] or m['heads'] % tp or m['layers'] % pp or m['batch'] % dp:
                continue
            local = m['batch'] / dp                                  # examples per model copy
            memory = (16 * m['P'] + m['act_bytes'] * local) / (tp * pp)
            if memory > c['gpu_bytes']:
                continue
            compute = m['flops_per_example'] * m['batch'] / (n * c['flops']) * (c['micro'] + pp - 1) / c['micro']
            tensor = 8 * m['layers'] / pp * m['wire'] * local * (tp - 1) / tp / c['fast']   # 0 for tp = 1
            data = 4 * m['P'] / (tp * pp) * (dp - 1) / dp / c['slow']
            out.append(dict(dp=dp, tp=tp, pp=pp, memory=memory, time=compute + tensor + data))
    return sorted(out, key=lambda x: x['time'])

--- tests
import torch
MODEL, CLUSTER = ref.MODEL, ref.CLUSTER

def key(p):
    return (p['dp'], p['tp'], p['pp'])

def test_example_plans():
    got = plans(MODEL, CLUSTER)
    true(len(got) > 0, 'There should be at least one valid plan for the example.')
    eq(sorted(map(key, got)), sorted(map(key, ref.plans(MODEL, CLUSTER))), 'the set of valid (dp, tp, pp)')

def test_sorted_and_fitting():
    got = plans(MODEL, CLUSTER)
    true(all(a['time'] <= b['time'] for a, b in zip(got, got[1:])), 'Sort by time, fastest first.')
    true(all(p['memory'] <= 80e9 for p in got), 'A returned plan does not fit into memory.')

def hidden_numbers():
    got = {key(p): p for p in plans(MODEL, CLUSTER)}
    for p in ref.plans(MODEL, CLUSTER):
        q = got.get(key(p))
        true(q is not None, 'The plan %s is missing.' % (key(p),))
        close(q['memory'] / 1e9, p['memory'] / 1e9, msg='memory of %s in GB' % (key(p),))
        close(q['time'], p['time'], msg='time of %s' % (key(p),))

def hidden_small_model_prefers_data():
    small = dict(MODEL, P=1e8, act_bytes=1e8)
    eq(key(plans(small, CLUSTER)[0]), key(ref.plans(small, CLUSTER)[0]), 'best plan for a small model')

def hidden_nothing_fits():
    eq(plans(dict(MODEL, P=1e12), CLUSTER), [], 'a model that is far too large')

--- hints
- Loop over `tp` and `pp`. `dp` follows from the number of GPUs.
- `local = batch / dp` is the number of examples one model copy sees. It enters memory and tensor time.
- `(tp - 1) / tp` is 0 for `tp = 1` and `(dp - 1) / dp` is 0 for `dp = 1`, so you need no special cases.

--- why
Each cut has its own price. Data parallelism copies the model and so costs memory. Tensor parallelism communicates in every layer, and therefore needs the fast links inside a node. Pipelines pay with the bubble:

$$\frac{M + pp - 1}{M}$$

The best plan uses the cheapest cut first and turns to the next one only when memory forces it to.

--- walkthrough
For the example, plain data parallelism needs 112 GB of state alone and drops out. Print the list and look at the fastest survivors: they cut the model just enough to fit. Real planners add ZeRO, checkpointing and overlapping communication, but the structure stays the same.

--- mistakes
- [math] Splitting the batch by `gpus` instead of by `dp`. The ranks of one model copy work on the same examples.
- [concept] Allowing `tp` to cross nodes. The slow network would carry traffic for every layer.

--- further
- Add a flag for activation checkpointing: activations divided by 8, compute times 4/3. When is it chosen?
- Halve `slow`. Does the best plan change?

--- wrong logic
def plans(model, cluster):
    m, c, out = model, cluster, []; n = c['gpus']
    for tp in range(1, n + 1):
        for pp in range(1, n // tp + 1):
            if n % (tp * pp): continue
            dp = n // (tp * pp)
            local = m['batch'] / n
            memory = (16 * m['P'] + m['act_bytes'] * local) / (tp * pp)
            if memory > c['gpu_bytes']: continue
            t = m['flops_per_example'] * m['batch'] / (n * c['flops'])
            out.append(dict(dp=dp, tp=tp, pp=pp, memory=memory, time=t))
    return sorted(out, key=lambda x: x['time'])
