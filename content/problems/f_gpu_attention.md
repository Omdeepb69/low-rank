=== problem online-softmax
title: A softmax that never sees the whole row
node: lookup.gpu
also: digits.math score.math
stage: scratch
load: 3/3
minutes: 18
tags: numerics math shape

--- brief
A row of attention scores arrives in chunks and does not fit into fast memory. Compute the blended values anyway, exactly.

`stream_blend(chunks)` receives an iterable of pairs `(S, V)`:

- `S` is $(\ax{T}, s)$: scores of all queries against the next `s` keys
- `V` is $(s, \ax{C})$: the values of those keys

Return $\mathrm{softmax}(S_{\mathrm{all}})\,V_{\mathrm{all}}$ with shape $(\ax{T}, \ax{C})$, where "all" means every chunk glued together along the keys.

- Look at each chunk once. Do not collect the chunks.
- Scores may be as large as 1000, so $e^{s}$ alone overflows.
- Scores may be `-inf` (masked). For some rows a **whole chunk** may be masked, even the first one.

--- goals
- Carry a normaliser along and correct it later
- Meet the one idea that makes FlashAttention possible

--- starter
import torch

def stream_blend(chunks):
    # per query, remember: the largest score so far, the sum so far, the blend so far
    raise NotImplementedError

--- solution
import torch

def stream_blend(chunks):
    m = l = o = None
    for S, V in chunks:
        if m is None:
            T, C = S.size(0), V.size(1)
            m = S.new_full((T, 1), -1e30)            # "no score yet", but finite
            l, o = S.new_zeros(T, 1), S.new_zeros(T, C)
        new = torch.maximum(m, S.max(dim=1, keepdim=True).values)
        p = (S - new).exp()                          # (T, s), every entry at most 1
        fix = (m - new).exp()                        # what the old maximum is worth now
        l = fix * l + p.sum(dim=1, keepdim=True)
        o = fix * o + p @ V
        m = new
    return o / l

--- tests
def split(S, V, k):
    return list(zip(S.split(k, dim=1), V.split(k, dim=0)))

def test_matches_softmax():
    S, V = torch.randn(4, 10), torch.randn(10, 3)
    close(stream_blend(split(S, V, 4)), S.softmax(1) @ V, msg='chunks of 4')

def test_growing_scores():
    S, V = torch.arange(12.).repeat(2, 1), torch.randn(12, 3)
    close(stream_blend(split(S, V, 3)), S.softmax(1) @ V, msg='the maximum moves in every chunk')

def hidden_large_scores():
    S, V = torch.randn(4, 9) * 5 + 1000, torch.randn(9, 3)
    close(stream_blend(split(S, V, 2)), S.softmax(1) @ V, tol=1e-3, msg='scores near 1000')

def hidden_masked_chunks():
    S, V = torch.randn(3, 8), torch.randn(8, 2)
    S[0, :4] = float('-inf')
    S[1, 4:] = float('-inf')
    close(stream_blend(split(S, V, 4)), S.softmax(1) @ V, msg='rows with a fully masked chunk')

def hidden_one_pass():
    S, V = torch.randn(2, 6), torch.randn(6, 2)
    close(stream_blend(iter(split(S, V, 2))), S.softmax(1) @ V, msg='chunks from a generator')

--- hints
- Suppose the largest score so far is $m$ and you stored $\sum e^{s - m}$. A larger score $m'$ appears. By which factor must the stored sum change?
- $e^{s-m'} = e^{s-m}\cdot e^{m-m'}$. The same factor fixes the running blend.
- For "nothing seen yet" use a very negative finite number such as `-1e30`. Two infinities would give `-inf - (-inf) = nan`.

--- why
Softmax does not change if you subtract a constant from all scores. Choose the running maximum $m$ and store

$$\ell = \sum_{j} e^{s_j - m}, \qquad o = \sum_j e^{s_j - m}\, v_j$$

When the maximum grows from $m$ to $m'$, both sums only need the factor $e^{m - m'}$. The answer $o/\ell$ does not depend on $m$ at all. The maximum is there only to keep every number at most 1.

--- walkthrough
The state is one maximum, one sum and one blended vector per query: $\ax{T}(\ax{C}+2)$ numbers, however many keys arrive. The weights $p$ live only for one chunk. The division happens once, at the very end.

--- mistakes
- [numerics] Taking `exp` of the raw scores.
- [math] Applying a softmax inside each chunk and averaging the results. Every chunk would get the same say.
- [math] Rescaling the sum but not the blend.

--- further
- Also return $\log\sum_j e^{s_j}$. You have everything you need.
- This is why ring attention works too: the chunks may come from other machines.

--- wrong numerics
import torch
def stream_blend(chunks):
    l = o = 0
    for S, V in chunks:
        p = S.exp()
        l = l + p.sum(1, keepdim=True); o = o + p @ V
    return o / l

=== problem tiled-attention
title: FlashAttention in tiles
node: lookup.gpu
also: view.gpu lookup.tfm next.tfm
stage: combine
load: 5/4
minutes: 28
tags: index mask numerics
paper: paper-flashattention

--- brief
Combine tiling with the running softmax. Simulated on the CPU, the logic is that of the GPU kernel.

`flash_attention(q, k, v, bq, bk, causal=False)` returns `(out, evaluated)`.

- `q`, `k`, `v` are $(\ax{B}, \ax{H}, \ax{T}, D)$ with $D$ features per head. `out` has the shape of `q`.
- Cut the queries into blocks of `bq` rows and the keys into blocks of `bk`. Sizes need not divide $\ax{T}$.
- Never form a score tensor larger than $(\ax{B}, \ax{H}, bq, bk)$.
- With `causal=True`, mask the future **inside** a tile, and **skip** tiles that lie entirely in the future without computing them.
- `evaluated` is the number of query-key pairs in the tiles you computed, for one head of one example.

The result must equal `F.scaled_dot_product_attention` up to rounding.

--- goals
- Keep global positions straight while working in local tiles
- Get exact attention with memory that grows linearly in length

--- starter
import torch
import torch.nn.functional as F

def flash_attention(q, k, v, bq, bk, causal=False):
    B, H, T, D = q.shape
    out, evaluated = torch.empty_like(q), 0
    for i in range(0, T, bq):
        qi = q[:, :, i:i + bq]
        # running maximum, sum and blend for these queries
        for j in range(0, T, bk):
            raise NotImplementedError
        # finish the block and write it into out
    return out, evaluated

--- solution
import torch
import torch.nn.functional as F

def flash_attention(q, k, v, bq, bk, causal=False):
    B, H, T, D = q.shape
    out, evaluated = torch.empty_like(q), 0
    for i in range(0, T, bq):
        qi = q[:, :, i:i + bq]                              # (B, H, n, D)
        n = qi.size(2)
        m = q.new_full((B, H, n, 1), -1e30)
        l, o = q.new_zeros(B, H, n, 1), q.new_zeros(B, H, n, D)
        rows = torch.arange(i, i + n)
        for j in range(0, T, bk):
            if causal and j > i + n - 1:                    # even the last query cannot see key j
                break
            kj, vj = k[:, :, j:j + bk], v[:, :, j:j + bk]
            S = qi @ kj.transpose(-2, -1) / D ** 0.5        # (B, H, n, s)
            evaluated += n * kj.size(2)
            if causal:
                cols = torch.arange(j, j + kj.size(2))
                S = S.masked_fill(cols[None, :] > rows[:, None], float('-inf'))
            new = torch.maximum(m, S.max(-1, keepdim=True).values)
            p, fix = (S - new).exp(), (m - new).exp()
            l, o, m = fix * l + p.sum(-1, keepdim=True), fix * o + p @ vj, new
        out[:, :, i:i + n] = o / l
    return out, evaluated

--- tests
def data(T=12, D=4, seed=0):
    torch.manual_seed(seed)
    return [torch.randn(2, 3, T, D) for _ in range(3)]

def test_full_attention():
    q, k, v = data()
    out, n = flash_attention(q, k, v, 4, 3)
    close(out, F.scaled_dot_product_attention(q, k, v), msg='without a mask')
    eq(n, 144, 'pairs evaluated without a mask')

def test_causal():
    q, k, v = data()
    out, n = flash_attention(q, k, v, 4, 4, causal=True)
    close(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), msg='causal')
    eq(n, 96, '6 of 9 tiles are needed, 16 pairs each')

def hidden_uneven_tiles():
    q, k, v = data(T=11)
    for bq, bk in ((4, 3), (3, 5), (1, 11), (20, 20)):
        out, n = flash_attention(q, k, v, bq, bk, causal=True)
        close(out, F.scaled_dot_product_attention(q, k, v, is_causal=True), msg='tiles of %d x %d for T = 11' % (bq, bk))
        eq(n, ref.flash_attention(q, k, v, bq, bk, causal=True)[1], 'pairs evaluated with tiles of %d x %d' % (bq, bk))

def hidden_sharp_scores():
    q, k, v = data()
    out, _ = flash_attention(q * 40, k * 40, v, 4, 4)
    close(out, F.scaled_dot_product_attention(q * 40, k * 40, v), tol=1e-3, msg='scores in the thousands')

def hidden_gradients_flow():
    q, k, v = data()
    q.requires_grad_()
    flash_attention(q, k, v, 5, 4, causal=True)[0].pow(2).sum().backward()
    g = q.grad.clone(); q.grad = None
    F.scaled_dot_product_attention(q, k, v, is_causal=True).pow(2).sum().backward()
    close(g, q.grad, tol=1e-3, msg='gradient of q')

--- hints
- Solve `online-softmax` first. The inner loop here is that function, with batch and head axes in front.
- Query row `r` of the block has the global position `i + r`, and column `c` has `j + c`. Mask where `j + c > i + r`.
- A tile lies in the future if its first key `j` comes after the last query `i + n - 1`. All later tiles do too.

--- why
The scores matrix has $\ax{T}^2$ entries, but only $bq\cdot bk$ of them exist at any moment. The state per query is a maximum, a sum and $D$ numbers. So the extra memory is linear in $\ax{T}$ and nothing is approximated.

On a GPU the saving in *traffic* matters most: the $\ax{T}\times\ax{T}$ matrix is never written to main memory and read back three times.

--- walkthrough
The outer loop fixes a block of queries, whose state stays in fast memory while the keys stream past. `break` instead of `continue` is safe, because the tiles come in order. The test for `causal` counts 96 of 144 pairs: diagonal tiles are computed in full, although half of each is masked.

--- mistakes
- [mask] Using `torch.ones(n, s).triu(1)` in every tile. That is right only on the diagonal and with square tiles.
- [index] Assuming that the last block has `bq` rows.
- [numerics] Starting the maximum at `-inf`.

--- faster
Real kernels run the query blocks in parallel on different SMs. Only the loop over keys is sequential.

--- further
- Count the pairs for T = 4096 and tiles of 64. How close is the ratio to one half?
- Add a block-sparse mask: a boolean per tile that says whether to compute it. The paper calls this block-sparse FlashAttention.

--- wrong logic
import torch
import torch.nn.functional as F
def flash_attention(q, k, v, bq, bk, causal=False):
    B, H, T, D = q.shape
    out, evaluated = torch.empty_like(q), 0
    for i in range(0, T, bq):
        qi = q[:, :, i:i + bq]; n = qi.size(2)
        m = q.new_full((B, H, n, 1), -1e30)
        l, o = q.new_zeros(B, H, n, 1), q.new_zeros(B, H, n, D)
        for j in range(0, T, bk):
            kj, vj = k[:, :, j:j + bk], v[:, :, j:j + bk]
            S = qi @ kj.transpose(-2, -1) / D ** 0.5
            evaluated += n * kj.size(2)
            if causal:
                S = S.masked_fill(torch.ones(n, kj.size(2)).triu(1).bool(), float('-inf'))
            new = torch.maximum(m, S.max(-1, keepdim=True).values)
            p, fix = (S - new).exp(), (m - new).exp()
            l, o, m = fix * l + p.sum(-1, keepdim=True), fix * o + p @ vj, new
        out[:, :, i:i + n] = o / l
    return out, evaluated

=== problem attention-traffic
title: Count what attention sends to memory
node: lookup.gpu
also: trade.gpu mix.gpu
stage: component
load: 3/2
minutes: 14
tags: math concept
paper: paper-flashattention

--- brief
Model the memory traffic of one attention head in **numbers moved**, for $N$ tokens, $d$ features per head, and a fast memory that holds $M$ numbers.

- `standard(N, d)`: each step reads its inputs from slow memory and writes its result back.
  - scores: read $Q$, $K$, write $S$
  - softmax: read $S$, write $P$
  - blend: read $P$, $V$, write $O$
- `flash(N, d, M)`: blocks of $b = \lfloor M / 4d \rfloor$ rows. You may assume $b$ divides $N$. For every key block: read $K_j, V_j$ once. Then for every query block: read $Q_i$, read and later write the state $O_i$ ($b\times d$), $m_i$ and $\ell_i$ ($b$ numbers each).
- `flops(N, d)`: scores and blend, 2 FLOPs per multiply-add. Both methods need these.

--- goals
- Derive the main theorem of the paper by counting loads and stores
- See why fewer FLOPs would have been the wrong goal

--- starter
def standard(N, d):
    raise NotImplementedError

def flash(N, d, M):
    raise NotImplementedError

def flops(N, d):
    raise NotImplementedError

--- solution
def standard(N, d):
    scores = 2 * N * d + N * N
    softmax = N * N + N * N
    blend = N * N + N * d + N * d
    return scores + softmax + blend

def flash(N, d, M):
    b = M // (4 * d)
    blocks = N // b
    keys_and_values = 2 * b * d
    state = b * d + 2 * b
    return blocks * (keys_and_values + blocks * (b * d + 2 * state))

def flops(N, d):
    return 2 * N * d * N + 2 * N * N * d

--- tests
def test_standard():
    eq(standard(8, 2), 4 * 64 + 4 * 16, 'N = 8, d = 2')

def test_flash_small():
    eq(flash(8, 2, 32), 2 * (16 + 2 * (8 + 2 * 16)), 'two blocks of four rows')

def hidden_flash():
    for N, d, M in ((1024, 64, 16384), (4096, 64, 32768)):
        eq(flash(N, d, M), ref.flash(N, d, M), 'N=%d d=%d M=%d' % (N, d, M))

def hidden_flops():
    eq(flops(1024, 64), 4 * 1024 * 1024 * 64, 'FLOPs')

--- hints
- `standard`: write down the size of each matrix. $Q, K, V, O$ have $Nd$ numbers, $S$ and $P$ have $N^2$.
- `flash`: there are $N/b$ key blocks and, for each of them, $N/b$ query blocks.
- Inside the inner loop you read $bd$ numbers of $Q_i$ and move the state $bd + 2b$ twice, in and out.

--- why
Standard attention moves $4Nd + 4N^2$ numbers. For the tiled version the inner loop dominates:

$$\left(\frac{N}{b}\right)^{2}\cdot 3bd = \frac{3N^2 d}{b} = \frac{12\,N^2 d^2}{M}$$

This is the paper's $\Theta(N^2 d^2 M^{-1})$. It beats $N^2$ as soon as $M$ is clearly larger than $d^2$. With $d = 64$, $d^2$ is 4096, and a fast memory holds many times that.

--- walkthrough
Both versions do the same FLOPs. The paper measures a few more for its method (75.2 against 66.6 GFLOPs in its GPT-2 example, because parts are recomputed in the backward pass) and still runs 5.7 times faster, since memory was the limit.

--- mistakes
- [math] Counting the state only once per tile. It is read and written.
- [concept] Expecting a speedup from FLOPs. There is none to be had here.

--- further
- Plot `standard / flash` against `M`. What happens when `M` falls below $d^2$?
- Large $d$ hurts the tiled version quadratically. Why are many small heads convenient?

--- wrong logic
def standard(N, d):
    return 2 * (4 * N * d + 4 * N * N)
def flash(N, d, M):
    b = M // (4 * d); k = N // b
    return k * (2 * b * d + k * (2 * b * d + 2 * b))
def flops(N, d):
    return 4 * N * N * d

=== problem checkpoint-by-hand
title: Write activation checkpointing
node: chain.gpu
also: trade.torch chain.torch
stage: scratch
load: 4/4
minutes: 25
tags: grad api logic

--- brief
Write `checkpoint(fn, *args)` as a custom `torch.autograd.Function`. It behaves like `fn(*args)` for the outside world: same output, same gradients for the tensor arguments **and** for parameters used inside `fn`. But the forward pass must not keep the activations inside `fn`.

- Forward: run `fn` without recording a graph. Remember the arguments and the state of the random number generator.
- Backward: run `fn` again **with** a graph, starting from detached arguments and the same random state, then push the incoming gradient through it.
- `fn` takes tensors and returns one tensor. Arguments that do not require a gradient get `None`.

Do not call `torch.utils.checkpoint`. You may assume that at least one argument requires a gradient.

--- goals
- Trade a second forward pass for activation memory
- Understand why dropout needs special care

--- starter
import torch

class Checkpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fn, *args):
        raise NotImplementedError

    @staticmethod
    def backward(ctx, grad):
        # one return value per forward argument, and fn itself has no gradient
        raise NotImplementedError

def checkpoint(fn, *args):
    return Checkpoint.apply(fn, *args)

--- solution
import torch

class Checkpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fn, *args):
        ctx.fn, ctx.rng = fn, torch.get_rng_state()
        ctx.save_for_backward(*args)
        with torch.no_grad():
            return fn(*args)

    @staticmethod
    def backward(ctx, grad):
        args = [a.detach().requires_grad_(a.requires_grad) for a in ctx.saved_tensors]
        with torch.random.fork_rng(devices=[]):        # leave the global generator as we found it
            torch.set_rng_state(ctx.rng)               # the same dropout mask as in the forward pass
            with torch.enable_grad():
                out = ctx.fn(*args)
        torch.autograd.backward(out, grad)             # also fills .grad of parameters inside fn
        return (None,) + tuple(a.grad for a in args)

def checkpoint(fn, *args):
    return Checkpoint.apply(fn, *args)

--- tests
import torch.nn as nn

def net(p=0.0):
    torch.manual_seed(3)
    return nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Dropout(p), nn.Linear(12, 6))

def grads(run, p=0.0):
    f, x = net(p), torch.ones(4, 6, requires_grad=True)
    torch.manual_seed(5)
    out = run(f, x)
    out.pow(2).sum().backward()
    return out.detach(), x.grad, [q.grad for q in f.parameters()]

def test_same_output_and_gradients():
    a, b = grads(lambda f, x: checkpoint(f, x)), grads(lambda f, x: f(x))
    close(a[0], b[0], msg='output')
    close(a[1], b[1], msg='gradient of the input')
    for i, (g, h) in enumerate(zip(a[2], b[2])):
        true(g is not None, 'A parameter inside fn got no gradient.', 'grad')
        close(g, h, msg='gradient of parameter %d' % i)

def test_runs_twice():
    calls = []
    def fn(x):
        calls.append(torch.is_grad_enabled())
        return x * 2
    x = torch.ones(3, requires_grad=True)
    y = checkpoint(fn, x)
    eq(calls, [False], 'grad mode during the forward pass')
    y.sum().backward()
    eq(calls, [False, True], 'grad mode in the forward pass and in the recomputation')

def hidden_dropout_mask_is_repeated():
    a, b = grads(lambda f, x: checkpoint(f, x), p=0.5), grads(lambda f, x: f(x), p=0.5)
    true(torch.allclose(a[1], b[1], atol=1e-5), 'With dropout the gradient belongs to a different mask than the output. Restore the random state.', 'grad')

def hidden_generator_left_alone():
    x = torch.ones(4, requires_grad=True)
    y = checkpoint(lambda t: torch.dropout(t, 0.5, True), x)
    torch.manual_seed(9); want = torch.rand(1)
    torch.manual_seed(9); y.sum().backward(); got = torch.rand(1)
    close(got, want, msg='random numbers drawn after backward')

def hidden_mixed_arguments():
    x, w = torch.randn(3, 4, requires_grad=True), torch.randn(3, 4)
    checkpoint(lambda a, b: a * b, x, w).sum().backward()
    close(x.grad, w, msg='gradient with a constant second argument')
    true(w.grad is None, 'w does not require a gradient.', 'grad')

--- hints
- In `forward`: `ctx.save_for_backward(*args)`, `torch.get_rng_state()`, then `with torch.no_grad(): return fn(*args)`.
- In `backward` grad mode is off. You need `torch.enable_grad()` to record a graph again.
- `a.detach().requires_grad_(a.requires_grad)` gives a fresh leaf, so its `.grad` is exactly the gradient you must return. `torch.autograd.backward(out, grad)` fills it.

--- why
The chain rule needs the activations only at the moment when the gradient passes through them. Between the forward and the backward pass they just occupy memory. If each of $L$ layers stores $a$ bytes, segments of length $\sqrt{L}$ need

$$a\left(\sqrt{L} + \sqrt{L}\right)$$

instead of $aL$: the input of each segment, plus one segment that is currently being recomputed. The price is one more forward pass, about a third more compute, as a backward pass costs about two forward passes.

--- walkthrough
Detached arguments cut the new graph off from the old one. `autograd.backward` on this small graph adds gradients to parameters inside `fn` as a side effect and leaves the input gradients on our leaves. `fork_rng` protects the global generator, so code after `backward()` sees the numbers it would have seen without checkpointing.

--- mistakes
- [grad] Forgetting the random state. The code runs, and the gradient belongs to another network.
- [grad] Returning one value too few. `fn` counts as an argument and needs a `None`.
- [api] Using `torch.autograd.grad` for the inputs only, which skips the parameters.

--- faster
`torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)` in current PyTorch works with hooks on saved tensors, supports keyword arguments and does not need an input that requires a gradient.

--- further
- What happens if none of the inputs requires a gradient, but the parameters do? Test it and explain the result.

--- wrong grad
import torch
class Checkpoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fn, *args):
        ctx.fn = fn; ctx.save_for_backward(*args)
        with torch.no_grad(): return fn(*args)
    @staticmethod
    def backward(ctx, grad):
        args = [a.detach().requires_grad_(a.requires_grad) for a in ctx.saved_tensors]
        with torch.enable_grad(): out = ctx.fn(*args)
        torch.autograd.backward(out, grad)
        return (None,) + tuple(a.grad for a in args)
def checkpoint(fn, *args): return Checkpoint.apply(fn, *args)

=== problem segment-memory
title: How many segments should you checkpoint?
node: chain.gpu
also: trade.train
stage: complete
load: 2/2
minutes: 9
tags: math index

--- brief
A chain of layers stores activations of the sizes in the list `sizes` (in MB). Cut the chain into segments. `starts` lists the index of the first layer of each segment, for example `[0, 3, 6]`, and always begins with 0.

With checkpointing you keep **one** input per segment, each of size `boundary`, and recompute one segment at a time during the backward pass.

- Complete `peak(sizes, starts, boundary)`: all kept inputs plus the most expensive segment.
- Complete `even_starts(L, k)`: starts of `k` segments whose lengths differ by at most 1, longer ones first.
- Complete `best_k(L)`: the number of even segments with the lowest peak, when every activation and every boundary has size 1. On a tie take the smaller `k`.

--- goals
- Turn "square root of the depth" from a slogan into something you computed
- Notice that uneven layers want uneven segments

--- starter
def peak(sizes, starts, boundary=1):
    ends = starts[1:] + [len(sizes)]
    segments = [___ for a, b in zip(starts, ends)]     # memory while one segment is recomputed
    return ___

def even_starts(L, k):
    q, r = divmod(L, k)
    starts, at = [], 0
    for i in range(k):
        starts.append(at)
        at += ___
    return starts

def best_k(L):
    return min(range(1, L + 1), key=lambda k: ___)

--- solution
def peak(sizes, starts, boundary=1):
    ends = starts[1:] + [len(sizes)]
    segments = [sum(sizes[a:b]) for a, b in zip(starts, ends)]
    return len(starts) * boundary + max(segments)

def even_starts(L, k):
    q, r = divmod(L, k)
    starts, at = [], 0
    for i in range(k):
        starts.append(at)
        at += q + (1 if i < r else 0)
    return starts

def best_k(L):
    return min(range(1, L + 1), key=lambda k: peak([1] * L, even_starts(L, k)))

--- tests
def test_peak():
    eq(peak([1] * 9, [0, 3, 6]), 6, 'nine equal layers in three segments')
    eq(peak([1, 1, 8, 1], [0, 2]), 11, 'the expensive segment decides')

def test_even_starts():
    eq(even_starts(9, 3), [0, 3, 6], '9 layers, 3 segments')
    eq(even_starts(10, 4), [0, 3, 6, 8], '10 layers, 4 segments')

def hidden_boundary():
    eq(peak([4, 4, 4, 4], [0, 2], boundary=3), 14, 'boundary of size 3')

def hidden_best():
    for L in (1, 9, 16, 48, 100):
        eq(best_k(L), ref.best_k(L), 'best number of segments for %d layers' % L)

--- hints
- A segment runs from `a` up to, but not including, `b`. While it is recomputed, all its activations exist.
- The first `r` segments get one extra layer.
- `min(..., key=...)` returns the first minimum, so ties already go to the smaller `k`.

--- why
For $L$ equal layers and $k$ segments the peak is about $k + L/k$. The derivative $1 - L/k^2$ is zero at

$$k = \sqrt{L}$$

and the peak is $2\sqrt{L}$ instead of $L$. For 100 layers, that is 20 units instead of 100.

--- walkthrough
`max` is right because only one segment is alive at a time. The kept inputs exist all the way through, so they add up. In practice most people checkpoint every block, with $k = L$. That stores the small block inputs and recomputes the large tensors inside.

--- mistakes
- [math] Adding up all segments. Then checkpointing would save nothing.
- [index] Giving the remainder to the last segment, which makes one segment much larger than the others.

--- further
- In a transformer block the input has size $\ax{B}\ax{T}\ax{C}$ and the inside stores roughly ten times that. What is the best `k` then?
