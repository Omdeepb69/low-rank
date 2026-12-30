=== problem predict-the-limit
title: Waiting for maths or for memory?
node: trade.gpu
also: mix.gpu
stage: predict
load: 2/1
minutes: 6
tags: concept math

--- brief
A device can do **1000 GFLOP/s** and read or write **100 GB/s**. All arrays are `float32`, so 4 bytes per number. Every kernel reads its inputs from main memory and writes its result back.

Decide on paper, then fill in `predict()` with `'compute'` or `'memory'` for each kernel:

- `add`: `z = x + y` on long vectors, 1 FLOP per element.
- `heavy`: one kernel that reads `x`, does 200 FLOPs per element, writes `y`.
- `heavy_split`: the same 200 FLOPs, done by 20 kernels of 10 FLOPs each. Every kernel reads and writes the whole vector.
- `matmul_32`: a $32\times 32$ matrix product, $2n^3$ FLOPs.
- `matmul_4096`: a $4096\times 4096$ matrix product.
- `matvec`: a $4096\times 4096$ matrix times a vector, $2n^2$ FLOPs.

Also return the device's balance point in FLOPs per byte from `balance()`.

--- goals
- Find the limit of a kernel from two counts, before running anything
- See that the size and the grouping of the work decide, not the operation's name

--- starter
def balance():
    return None    # FLOPs the device can do in the time it takes to move one byte

def predict():
    return {
        'add': None,
        'heavy': None,
        'heavy_split': None,
        'matmul_32': None,
        'matmul_4096': None,
        'matvec': None,
    }

--- solution
def balance():
    return 1000 / 100

def predict():
    return {
        'add': 'memory',           # 1 / 12
        'heavy': 'compute',        # 200 / 8 = 25
        'heavy_split': 'memory',   # 10 / 8
        'matmul_32': 'memory',     # n / 6 = 5.3
        'matmul_4096': 'compute',  # n / 6 = 683
        'matvec': 'memory',        # about 1 / 2
    }

--- tests
def test_balance():
    close(balance(), 10., msg='balance point')

def test_answers_are_words():
    got = predict()
    for k, v in ref.predict().items():
        true(got.get(k) in ('compute', 'memory'), "%s needs 'compute' or 'memory'." % k, 'api')

def hidden_elementwise():
    got = predict()
    true(got['add'] == 'memory', 'add moves 12 bytes for 1 FLOP. That is far below 10 FLOPs per byte.', 'concept')
    true(got['heavy'] == 'compute', 'heavy does 200 FLOPs for 8 bytes, so 25 FLOPs per byte.', 'concept')
    true(got['heavy_split'] == 'memory', 'Each small kernel does 10 FLOPs for 8 bytes. Splitting did not add maths, it added trips to memory.', 'concept')

def hidden_matrix():
    got = predict()
    true(got['matmul_32'] == 'memory', 'n = 32 gives 2n^3 / 12n^2 = n/6, about 5 FLOPs per byte.', 'math')
    true(got['matmul_4096'] == 'compute', 'The FLOPs grow with n^3 and the bytes with n^2, so large products are limited by compute.', 'math')
    true(got['matvec'] == 'memory', 'Every matrix entry is read once and used once: 2 FLOPs for 4 bytes.', 'concept')

--- hints
- Divide: FLOPs per element over bytes per element. Compare with 1000 / 100 = 10.
- An $n\times n$ product reads two matrices and writes one, so it moves $12 n^2$ bytes for $2n^3$ FLOPs.
- In `matvec` the matrix has $4n^2$ bytes, and the vectors hardly count.

--- why
The time for a kernel is at least the time for its maths and at least the time for its traffic:

$$t = \max\!\left(\frac{\mathrm{FLOPs}}{\mathrm{peak}},\ \frac{\mathrm{bytes}}{\mathrm{bandwidth}}\right)$$

The two are equal when FLOPs per byte equals peak over bandwidth. That ratio is the balance point. Below it the arithmetic units sit idle and wait.

--- walkthrough
A matrix product reuses each number $n$ times, so its intensity $n/6$ grows with size. A matrix-vector product uses each matrix entry once, whatever the size. That is why decoding one token at a time is limited by memory while training is limited by compute.

--- mistakes
- [concept] Judging by the name: "a matmul is always compute bound" fails for small matrices.
- [math] Counting only the bytes read. Results have to be written too.

--- further
- For which $n$ does the matrix product cross the balance point on this device?
- An A100 has a balance near 150 FLOPs per byte for bf16. Which answers change?

--- wrong concept
def balance():
    return 10.
def predict():
    return {'add': 'compute', 'heavy': 'compute', 'heavy_split': 'compute', 'matmul_32': 'compute', 'matmul_4096': 'compute', 'matvec': 'memory'}

=== problem roofline-model
title: A roofline in three functions
node: trade.gpu
also: compose.gpu
stage: component
load: 2/2
minutes: 10
tags: math concept

--- brief
Build the small performance model that tells you what to optimise. `peak` is in FLOP/s, `bw` in bytes/s.

- `attainable(intensity, peak, bw)`: the best possible FLOP/s for a tensor of intensities (FLOPs per byte). Same shape as `intensity`.
- `kernel_time(flops, nbytes, peak, bw)`: seconds for one kernel. Arithmetic and memory traffic overlap perfectly.
- `chain_time(n, flops_per_element, peak, bw, fused)`: a chain of elementwise operations on a `float32` vector of length `n`. `flops_per_element` is a list, one entry per operation.
  - `fused=False`: every operation is its own kernel, reads `n` numbers and writes `n` numbers.
  - `fused=True`: one kernel reads the input once, does all the maths, and writes the final output once.

--- goals
- Turn "compute bound" and "memory bound" into one line of code
- Predict what fusing kernels will and will not save

--- starter
import torch

def attainable(intensity, peak, bw):
    raise NotImplementedError

def kernel_time(flops, nbytes, peak, bw):
    raise NotImplementedError

def chain_time(n, flops_per_element, peak, bw, fused):
    raise NotImplementedError

--- solution
import torch

def attainable(intensity, peak, bw):
    return (intensity * bw).clamp(max=peak)

def kernel_time(flops, nbytes, peak, bw):
    return max(flops / peak, nbytes / bw)

def chain_time(n, flops_per_element, peak, bw, fused):
    if fused:
        return kernel_time(n * sum(flops_per_element), 2 * 4 * n, peak, bw)
    return sum(kernel_time(n * f, 2 * 4 * n, peak, bw) for f in flops_per_element)

--- tests
def test_attainable():
    i = torch.tensor([0.5, 5., 10., 40.])
    close(attainable(i, 1000., 100.), torch.tensor([50., 500., 1000., 1000.]), msg='attainable rate')

def test_kernel_time():
    close(kernel_time(2e9, 1e9, 1e12, 1e11), 0.01, msg='a memory-bound kernel')
    close(kernel_time(5e11, 1e9, 1e12, 1e11), 0.5, msg='a compute-bound kernel')

def test_fusing_light_operations():
    a = chain_time(10**6, [1] * 8, 1e12, 1e11, fused=False)
    b = chain_time(10**6, [1] * 8, 1e12, 1e11, fused=True)
    close(a / b, 8., msg='speedup from fusing 8 light operations')

def hidden_fusing_heavy_operations():
    a = chain_time(10**6, [500, 500], 1e12, 1e11, fused=False)
    b = chain_time(10**6, [500, 500], 1e12, 1e11, fused=True)
    close(a / b, 1., msg='speedup from fusing two compute-bound operations')

def hidden_mixed_chain():
    ops_ = [1, 300, 4, 60]
    for f in (False, True):
        close(chain_time(1000, ops_, 1e12, 1e11, f) * 1e9, ref.chain_time(1000, ops_, 1e12, 1e11, f) * 1e9, msg='mixed chain, in ns')

--- hints
- `intensity * bw` has the unit FLOP/s. It cannot exceed `peak`.
- When two things happen at the same time, the total is the larger one, not the sum.
- Fused: one call to `kernel_time` with all the FLOPs and `8 * n` bytes.

--- why
$$\mathrm{rate} = \min(\mathrm{peak},\ I\cdot \mathrm{bw})$$

with $I$ in FLOPs per byte. Drawn on log axes it is a slope that hits a flat roof. Fusion adds up the FLOPs and keeps the bytes of one kernel, so it moves a kernel to the right along the slope. Once it is under the flat part, more fusion gains nothing.

--- walkthrough
`chain_time` calls `kernel_time` once or many times. The `max` sits inside the sum for separate kernels and outside for the fused one, and that is the entire difference between the two formulas.

--- mistakes
- [math] Adding compute time and memory time. The hardware moves data and computes at the same time.
- [concept] Counting only reads. Each kernel in the chain also writes its result.

--- further
- Add a fixed launch cost of 5 microseconds per kernel. For which `n` does that dominate?
- Extend `chain_time` with a limit on how many operations fit in one kernel.

--- wrong logic
import torch
def attainable(intensity, peak, bw):
    return (intensity * bw).clamp(max=peak)
def kernel_time(flops, nbytes, peak, bw):
    return flops / peak + nbytes / bw
def chain_time(n, flops_per_element, peak, bw, fused):
    if fused:
        return kernel_time(n * sum(flops_per_element), 8 * n, peak, bw)
    return sum(kernel_time(n * f, 8 * n, peak, bw) for f in flops_per_element)

=== problem warp-cycles
title: What a branch costs a warp
node: split.gpu
stage: component
load: 3/2
minutes: 14
tags: concept shape logic

--- brief
Simulate the timing of a GPU, not its results. Threads run in **warps** of `w` neighbours. A warp issues one instruction at a time for all of its threads.

- `branch_cycles(cond, a, b, w=32)`: `cond` is a bool tensor $(n,)$. Threads with `True` need the path that costs `a` cycles, the others the path that costs `b`. A warp must walk through **every path that at least one of its threads takes**. Return the total cycles over all warps, as a Python number.
- `loop_cycles(iters, w=32)`: `iters` is an integer tensor $(n,)$, the number of loop turns each thread needs, 1 cycle per turn. A warp runs until its slowest thread is done. Return the total.
- `regroup(cond)`: an index tensor `p` so that `cond[p]` has all `True` threads first. Keep the original order inside each group.

If `n` is not a multiple of `w`, the last warp is partly empty. It still costs full time. Do not loop over single threads.

--- goals
- Explain divergence with a number instead of a warning
- See why sorting work by path or by length can pay for itself

--- starter
import torch

def branch_cycles(cond, a, b, w=32):
    raise NotImplementedError

def loop_cycles(iters, w=32):
    raise NotImplementedError

def regroup(cond):
    raise NotImplementedError

--- solution
import torch

def branch_cycles(cond, a, b, w=32):
    total = 0
    for warp in cond.split(w):                       # the last one may be shorter
        total += a * int(warp.any()) + b * int((~warp).any())
    return total

def loop_cycles(iters, w=32):
    return sum(int(warp.max()) for warp in iters.split(w))

def regroup(cond):
    return torch.cat([cond.nonzero().flatten(), (~cond).nonzero().flatten()])

--- tests
def test_no_divergence():
    eq(branch_cycles(torch.ones(64, dtype=torch.bool), 10, 100), 20, 'two warps, every thread takes the short path')

def test_one_thread_is_enough():
    c = torch.ones(64, dtype=torch.bool)
    c[3] = False
    eq(branch_cycles(c, 10, 100), 120, 'one thread of warp 0 takes the long path')

def test_loop():
    eq(loop_cycles(torch.tensor([1, 1, 9, 1, 2, 2, 2, 2]), w=4), 11, 'warps of 4')

def hidden_partial_warp():
    c = torch.zeros(33, dtype=torch.bool)
    eq(branch_cycles(c, 10, 100), 200, 'the 33rd thread needs a warp of its own')
    eq(loop_cycles(torch.tensor([3, 1, 5]), w=2), 8, 'three threads in warps of 2')

def hidden_regroup():
    c = torch.rand(1000) < 0.5
    p = regroup(c)
    shape(p, (1000,), 'permutation')
    k = int(c.sum())
    true(c[p][:k].all() and not c[p][k:].any(), 'After regrouping, all True threads must come first.', 'index')
    true((p[:k][1:] > p[:k][:-1]).all() and (p[k:][1:] > p[k:][:-1]).all(), 'Keep the original order inside each group.', 'index')
    true(branch_cycles(c[p], 10, 100) < 0.6 * branch_cycles(c, 10, 100), 'Regrouping should save almost half the cycles here.', 'logic')

--- hints
- `cond.split(w)` gives the warps, with a shorter last one.
- A path costs its full price if `warp.any()` is true, no matter how many threads need it.
- `cond.nonzero().flatten()` lists the positions that are `True`, in order.

--- why
If threads take the long path independently with probability $p$, a warp avoids it only with probability $(1-p)^{w}$. For $p = 0.05$ and $w = 32$:

$$0.95^{32} \approx 0.19$$

So 5% of the threads make 81% of the warps pay for both paths.

--- walkthrough
A warp has one instruction stream. On a branch the hardware runs one side with the other threads switched off, then the other side. `any()` expresses exactly that: the price of a path is all or nothing. For loops the same rule turns into a maximum.

--- mistakes
- [concept] Averaging: `cond.mean() * a + (1 - cond.mean()) * b` is what independent CPU cores would cost.
- [shape] `cond.view(-1, w)` fails when `n` is not a multiple of `w`.

--- faster
Pad to a multiple of `w`, reshape to `(warps, w)`, and take `any(dim=1)`. Then even the loop over warps disappears.

--- further
- Plot the cost against the fraction of `True` for random and for regrouped threads.
- Padding a batch of sentences to the longest one is the same maximum. Compute its waste with `loop_cycles`.

--- wrong logic
import torch
def branch_cycles(cond, a, b, w=32):
    k = int(cond.sum())
    return (a * k + b * (len(cond) - k)) / w
def loop_cycles(iters, w=32):
    return float(iters.sum()) / w
def regroup(cond):
    return torch.cat([cond.nonzero().flatten(), (~cond).nonzero().flatten()])

=== problem cache-misses
title: Count the misses of a loop order
node: view.gpu
also: trade.gpu
stage: component
load: 3/2
minutes: 14
tags: index logic concept

--- brief
Memory hands out whole **lines**, not single numbers. Write a tiny cache simulator and use it to compare loop orders. An array of shape `(R, C)` is stored row by row, so element `(i, j)` has address `i * C + j`.

- `by_rows(R, C)`: list of addresses when the inner loop runs over `j`.
- `by_cols(R, C)`: list of addresses when the inner loop runs over `i`.
- `misses(addresses, line=8, slots=4)`: how many accesses are **not** served from the cache. An address belongs to line `address // line`. The cache holds `slots` lines. When it is full, throw out the line that was **used** least recently.

--- goals
- See why the same loop in another order can cost several times more traffic
- Learn what "least recently used" means by building it

--- starter
def by_rows(R, C):
    raise NotImplementedError

def by_cols(R, C):
    raise NotImplementedError

def misses(addresses, line=8, slots=4):
    raise NotImplementedError

--- solution
from collections import OrderedDict

def by_rows(R, C):
    return [i * C + j for i in range(R) for j in range(C)]

def by_cols(R, C):
    return [i * C + j for j in range(C) for i in range(R)]

def misses(addresses, line=8, slots=4):
    cache, count = OrderedDict(), 0
    for a in addresses:
        key = a // line
        if key in cache:
            cache.move_to_end(key)          # it was just used, so it is the youngest again
        else:
            count += 1
            cache[key] = True
            if len(cache) > slots:
                cache.popitem(last=False)   # the oldest one leaves
    return count

--- tests
def test_orders():
    eq(by_rows(2, 3), [0, 1, 2, 3, 4, 5], 'by rows')
    eq(by_cols(2, 3), [0, 3, 1, 4, 2, 5], 'by columns')

def test_rows_miss_once_per_line():
    eq(misses(by_rows(16, 16)), 32, '256 numbers in lines of 8')

def test_columns_miss_every_time():
    eq(misses(by_cols(16, 16)), 256, '16 rows do not fit into 4 slots')

def hidden_columns_are_fine_when_they_fit():
    eq(misses(by_cols(4, 16)), 8, '4 rows fit into 4 slots')

def hidden_recent_use_counts():
    eq(misses([0, 8, 0, 16, 0], line=8, slots=2), 3, 'line 0 is used all the time and must stay')

--- hints
- Only the line matters. `[0, 5, 7]` with `line=8` is one miss and two hits.
- Keep the lines in a list ordered by last use. On a hit, move the line to the young end.
- `OrderedDict.move_to_end(key)` and `popitem(last=False)` do exactly that.

--- why
Reading $R\,C$ numbers in storage order costs $RC/8$ misses. Reading down the columns touches a new line each time. If the $R$ lines of one column do not fit in the cache, they are gone before the next column needs them, and every access misses: 8 times the traffic for the same sum.

--- walkthrough
The simulator is only a set with an order. The test with `[0, 8, 0, 16, 0]` separates "used least recently" from "arrived first": line 0 arrived first but is always in use.

--- mistakes
- [logic] Removing the line that arrived first, and never updating the order on a hit.
- [index] Using `address % line`, which is the position inside the line.

--- further
- Read a 16 by 16 array in blocks of 4 by 4. How many misses, and for which operations would you want that order?
- Real GPUs fetch 32 to 128 bytes at once. How many `float32` is that?

--- wrong logic
def by_rows(R, C): return [i * C + j for i in range(R) for j in range(C)]
def by_cols(R, C): return [i * C + j for j in range(C) for i in range(R)]
def misses(addresses, line=8, slots=4):
    cache, count = [], 0
    for a in addresses:
        if a // line not in cache:
            count += 1
            cache.append(a // line)
            if len(cache) > slots:
                cache.pop(0)
    return count

=== problem tiled-matmul
title: Multiply in tiles and count the traffic
node: view.gpu
also: mix.gpu lookup.gpu
stage: scratch
load: 3/3
minutes: 18
tags: index shape math

--- brief
Fast memory is small. Multiply two large matrices so that only three small tiles are ever needed at once.

`tiled_matmul(A, B, b)` with `A` $(m, k)$ and `B` $(k, n)$ returns `(C, moved)`.

- Cut rows, columns and the shared axis into pieces of at most `b`. Sizes need not be multiples of `b`.
- For each output tile $(i, j)$: start a zero tile in fast memory, add $A_{ip} B_{pj}$ for every $p$, then write the tile out once.
- `moved` counts numbers that cross between slow and fast memory: every tile of `A` and `B` each time you load it, plus every output tile once.

You may use `@` on tiles. Do not multiply the full matrices.

--- goals
- Write the blocked loop that sits under every fast matrix library, and under FlashAttention
- See that the tile size changes the traffic but not the FLOPs

--- starter
import torch

def tiled_matmul(A, B, b):
    m, k = A.shape
    n = B.shape[1]
    C = torch.zeros(m, n)
    moved = 0
    # three loops over tile starts: i, j, and p on the shared axis
    raise NotImplementedError

--- solution
import torch

def tiled_matmul(A, B, b):
    m, k = A.shape
    n = B.shape[1]
    C = torch.zeros(m, n, dtype=A.dtype)
    moved = 0
    for i in range(0, m, b):
        for j in range(0, n, b):
            tile = torch.zeros(min(b, m - i), min(b, n - j), dtype=A.dtype)   # lives in fast memory
            for p in range(0, k, b):
                Aip, Bpj = A[i:i + b, p:p + b], B[p:p + b, j:j + b]
                moved += Aip.numel() + Bpj.numel()
                tile += Aip @ Bpj
            C[i:i + b, j:j + b] = tile
            moved += tile.numel()
    return C, moved

--- tests
def test_values():
    A, B = torch.randn(8, 8), torch.randn(8, 8)
    close(tiled_matmul(A, B, 4)[0], A @ B, msg='product')

def test_traffic():
    A, B = torch.randn(8, 8), torch.randn(8, 8)
    eq(tiled_matmul(A, B, 2)[1], 2 * 8**3 // 2 + 64, 'numbers moved with b = 2')
    eq(tiled_matmul(A, B, 4)[1], 2 * 8**3 // 4 + 64, 'numbers moved with b = 4')

def hidden_uneven():
    A, B = torch.randn(7, 5), torch.randn(5, 9)
    C, moved = tiled_matmul(A, B, 4)
    close(C, A @ B, msg='sizes that are not multiples of b')
    eq(moved, ref.tiled_matmul(A, B, 4)[1], 'numbers moved')

def hidden_no_full_product():
    big = []
    real = torch.Tensor.__matmul__
    def spy(x, y):
        big.append(max(x.numel(), y.numel()))
        return real(x, y)
    A, B = torch.randn(12, 12), torch.randn(12, 12)
    torch.Tensor.__matmul__ = spy
    try:
        tiled_matmul(A, B, 3)
    finally:
        torch.Tensor.__matmul__ = real
    true(not big or max(big) <= 9, 'A product with more than b x b numbers was formed.', 'perf')

--- hints
- `for i in range(0, m, b)` gives the tile starts, and slicing past the end is allowed: `A[i:i + b]` simply gets shorter.
- `A` is cut by `i` and `p`, `B` by `p` and `j`. The shared axis is the innermost loop.
- Per output tile: `moved += Aip.numel() + Bpj.numel()` inside the loop over `p`, and `moved += tile.numel()` after it.

--- why
For square matrices there are $(n/b)^3$ tile products, each loading $2b^2$ numbers:

$$\mathrm{moved} = \frac{2n^3}{b} + n^2$$

The FLOPs stay at $2n^3$. Tripling the tile edge cuts the first term to a third, until three tiles no longer fit in fast memory. So traffic falls like $1/\sqrt{M}$ for a fast memory of size $M$.

--- walkthrough
The running tile stays in fast memory for the whole inner loop, so the output is written once and not $n/b$ times. FlashAttention uses the same trick with one addition: its running tile also carries what the softmax needs.

--- mistakes
- [shape] Allocating a `(b, b)` tile at the edge, where only a smaller one fits.
- [index] Writing `C[...] = Aip @ Bpj` inside the loop, which keeps only the last piece of the sum.

--- further
- With `b = 1`, compare the traffic with the plain triple loop.
- Order the loops so that `Aip` is reused for all `j`. What changes in `moved`?

--- wrong shape
import torch
def tiled_matmul(A, B, b):
    m, k = A.shape; n = B.shape[1]
    C = torch.zeros(m, n); moved = 0
    for i in range(0, m, b):
        for j in range(0, n, b):
            tile = torch.zeros(b, b)
            for p in range(0, k, b):
                x, y = A[i:i + b, p:p + b], B[p:p + b, j:j + b]
                moved += x.numel() + y.numel()
                tile += x @ y
            C[i:i + b, j:j + b] = tile
            moved += tile.numel()
    return C, moved

=== problem transformer-flops
title: Price a transformer before you run it
node: mix.gpu
also: trade.gpu shape.tfm
stage: component
load: 3/2
minutes: 14
tags: math shape

--- brief
A product $(m, k)\times(k, n)$ costs $2mkn$ FLOPs: one multiplication and one addition per term. Use only this rule.

- `matmul_flops(m, k, n)`.
- `block_flops(B, T, C, H, mult=4)`: a dictionary for one transformer block with full (not causal-skipping) attention:
  - `'qkv'`: the three input projections together
  - `'scores'`: $QK^{\top}$ over all heads
  - `'blend'`: weights times $V$ over all heads
  - `'proj'`: the output projection
  - `'ffn'`: $C \to \mathrm{mult}\cdot C \to C$, two layers, no gate
- `crossover(C, mult=4)`: the length $\ax{T}$ at which the two quadratic parts (`scores` and `blend`) together cost as much as the rest of the block.

Ignore biases, norms, activations and softmax.

--- goals
- Count FLOPs from shapes alone
- Know when attention starts to dominate the feed-forward block

--- starter
def matmul_flops(m, k, n):
    raise NotImplementedError

def block_flops(B, T, C, H, mult=4):
    raise NotImplementedError

def crossover(C, mult=4):
    raise NotImplementedError

--- solution
def matmul_flops(m, k, n):
    return 2 * m * k * n

def block_flops(B, T, C, H, mult=4):
    D = C // H
    return {
        'qkv': 3 * matmul_flops(B * T, C, C),
        'scores': B * H * matmul_flops(T, D, T),
        'blend': B * H * matmul_flops(T, T, D),
        'proj': matmul_flops(B * T, C, C),
        'ffn': 2 * matmul_flops(B * T, C, mult * C),
    }

def crossover(C, mult=4):
    # 4 T^2 C = (8 + 4 mult) T C^2
    return (2 + mult) * C

--- tests
def test_matmul():
    eq(matmul_flops(2, 3, 5), 60, '2 x 3 times 3 x 5')

def test_block():
    got = block_flops(2, 16, 32, 4)
    for k, v in ref.block_flops(2, 16, 32, 4).items():
        eq(got.get(k), v, k)

def test_heads_are_free():
    eq(sum(block_flops(1, 64, 96, 1).values()), sum(block_flops(1, 64, 96, 12).values()), 'total for 1 head and for 12 heads')

def hidden_other_width():
    got = block_flops(3, 10, 24, 3, mult=2)
    for k, v in ref.block_flops(3, 10, 24, 3, mult=2).items():
        eq(got.get(k), v, k)

def hidden_crossover():
    for C, mult in ((768, 4), (512, 2)):
        eq(int(crossover(C, mult)), ref.crossover(C, mult), 'crossover length for C=%d' % C)

--- hints
- Fold every axis that just comes along into the row count: a projection is $(\ax{B}\ax{T}, C)\times(C, C)$.
- For the scores each head multiplies $(T, C/H)$ by $(C/H, T)$. Then multiply by the number of heads and batches.
- Set $4\ax{T}^2\ax{C}$ equal to $(8 + 4\,\mathrm{mult})\,\ax{T}\ax{C}^2$ and solve for $\ax{T}$.

--- why
Per token of a block with $\mathrm{mult}=4$:

$$8C^2 + 16C^2 + 4TC = 24C^2 + 4TC$$

The first two terms are the attention projections and the feed-forward block. A block has $12C^2$ weights, so away from very long contexts the forward pass costs **2 FLOPs per weight per token**. The backward pass costs about twice as much, which gives the rule of thumb of 6 FLOPs per weight per token for training.

--- walkthrough
The number of heads cancels: $H$ heads of width $C/H$ do the same number of multiplications as one head of width $C$. For $C = 768$ the crossover is at 4608 tokens. Below that, making attention cheaper in FLOPs barely changes the total.

--- mistakes
- [math] Forgetting the factor 2. Papers mix FLOPs and MACs (multiply-adds), so always check which is meant.
- [math] Multiplying the scores by $C$ and by $H$. Each head only has $C/H$ features.

--- further
- A causal mask makes half of the scores useless. What happens to the crossover if a kernel skips them?
- Compute the FLOPs for one training step of a GPT-2 small (12 blocks, C = 768) with B = 32 and T = 1024.

--- wrong logic
def matmul_flops(m, k, n): return 2 * m * k * n
def block_flops(B, T, C, H, mult=4):
    return {'qkv': 3 * matmul_flops(B * T, C, C), 'scores': B * H * matmul_flops(T, C, T), 'blend': B * H * matmul_flops(T, T, C),
            'proj': matmul_flops(B * T, C, C), 'ffn': 2 * matmul_flops(B * T, C, mult * C)}
def crossover(C, mult=4): return (2 + mult) * C
