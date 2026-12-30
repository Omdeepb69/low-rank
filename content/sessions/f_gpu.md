=== session warps-and-waiting
title: Ten thousand threads, mostly waiting
teaches: split.gpu trade.gpu
minutes: 24
hook: A GPU core is slower than the one in your phone. It wins by never letting anyone wait alone. Two pictures explain most GPU advice.

--- predict
q: A CPU core and a GPU both add two numbers. How is the GPU a thousand times faster at training?
- [ ] Each of its cores runs at a much higher clock rate :: It is the other way round. GPU clocks are around 1 to 2 GHz, below those of a laptop. | concept
- [ ] It has better algorithms for matrix products :: Both use essentially the same algorithm, cut into tiles. | concept
- [x] It runs thousands of simple threads and spends its transistors on arithmetic instead of on guessing what comes next :: Yes. A CPU spends much of its area on making **one** thread fast. A GPU accepts that a single thread is slow.

--- text
A function that runs on the GPU is a **kernel**. You launch it for a grid of threads, and the hardware groups them:

- A **warp** is 32 threads that execute the *same instruction at the same time* on different data.
- A **block** is a group of warps that can share a small, fast scratch memory.
- A **streaming multiprocessor (SM)** runs many warps and switches between them at no cost. When one warp waits for memory, another one computes.

An H100 has 132 SMs. Slow memory does not hurt as long as enough other warps have something to do.

--- number
q: In one warp, 31 threads take a branch that costs 10 cycles and a single thread takes the other side, which costs 100 cycles. How many cycles does the warp need?
answer: 110
unit: cycles
why: There is one instruction stream for all 32. The warp runs one side with one thread switched off, and then the other side with 31 switched off. This is **divergence**.

--- code title="How often does one slow thread spoil the warp?"
import torch
torch.manual_seed(0)
n, w = 32 * 2000, 32                                     # simulated: 2000 warps
for p in (0.001, 0.01, 0.05, 0.2):
    slow = torch.rand(n) < p
    hit = slow.view(-1, w).any(dim=1).float().mean()     # warps with at least one slow thread
    grouped = slow.sort(descending=True).values.view(-1, w).any(dim=1).float().mean()
    print(f'{p:6.1%} slow threads   {hit:6.1%} of warps pay   grouped by path {grouped:6.1%}')

--- problem warp-cycles

--- text
Now the second picture. Data travels a long way, and each level is larger and slower. For an H100:

- registers: 256 KB per SM
- L1 and scratch memory: 256 KB per SM
- L2 cache: 50 MB, shared
- main memory (HBM): 80 GB at 3.35 TB/s
- host memory, over PCIe 5: about 0.06 TB/s

The arithmetic units can do about 990 TFLOP/s in bf16. Every number they need has to come from somewhere.

--- number
q: At 990 TFLOP/s and 3.35 TB/s, how many FLOPs must a kernel do per byte it moves, so that the arithmetic units are not left waiting?
answer: 990 / 3.35
tol: 6
unit: FLOPs per byte
why: Peak over bandwidth. Adding two bf16 vectors does 1 FLOP for 6 bytes, which is about 1800 times too few. For such a kernel the machine is a memory copier with a very expensive calculator attached.

--- lab roofline
Place an addition, a softmax and a large matrix product. Say for each which limit binds. Then double the compute peak. Which of the three gets faster? Finally fuse the light operations and watch the point move to the right.

--- predict
q: Your model spends most of its time in LayerNorm, GELU and additions. Your company offers GPUs with twice the FLOPs and the same memory bandwidth. What happens to the training time?
- [ ] It halves, because everything is computed twice as fast :: Only for work under the flat part of the roof. | concept
- [x] It hardly changes, because these operations wait for memory :: Right. They sit on the slope of the roofline, and the slope is the bandwidth. More compute raises only the flat part.
- [ ] It gets worse, because more units compete for memory :: The bandwidth is shared, but the total amount of traffic stays the same. | concept

--- problem predict-the-limit

--- reflect
q: Someone says "my GPU shows 100% utilisation, so it cannot go any faster". Use both pictures to answer.
model: Utilisation only says that some kernel was running. That kernel may have been waiting for memory with its arithmetic units idle, or its warps may have diverged with most threads switched off. Compare the achieved FLOPs per second with the peak, and the bytes moved with the bandwidth, to find out which limit binds.

--- problem roofline-model

=== session count-then-read
title: The price of a matrix product
teaches: mix.gpu view.gpu
minutes: 24
hook: You can price a model on paper to within a few percent. Then the order in which you touch memory decides whether you get what you paid for.

--- number
q: Multiply a $2\times 3$ matrix by a $3\times 4$ matrix. Count every multiplication and every addition, where a sum of 3 terms costs 3 additions (the first one is added to zero). How many FLOPs?
answer: 48
why: The result has 8 entries. Each one needs 3 multiplications and 3 additions. In general $(m, k)\times(k, n)$ costs $2mkn$.

--- fill
q: Price the parts of a transformer block with this one rule. Axes that come along just multiply the row count.
why: A projection has $\ax{B}\ax{T}$ rows. For the scores, each head is a $(T, D)\times(D, T)$ product, and $\ax{H}\cdot D = \ax{C}$ makes the number of heads cancel.
B, T, C, H = 4, 1024, 768, 12
D = C // H
mm = lambda m, k, n: 2 * m * k * n
qkv    = 3 * mm(B * T, C, [[C]])
scores = B * H * mm(T, [[D||C // H||C//H]], T)
ffn    = mm(B * T, C, 4 * C) + mm(B * T, [[4 * C||4*C||C * 4]], C)
print(f'qkv {qkv/1e9:.1f}  scores {scores/1e9:.1f}  ffn {ffn/1e9:.1f}  GFLOP')

--- lab block
Set T = 1024 and look at the FLOPs of attention and of the feed-forward part. Double T again and again until attention costs more. Compare the crossover with your own estimate, and check that the number of heads does not matter.

--- problem transformer-flops

--- text
FLOPs are the bill. **Locality** decides how much you overpay.

Memory never delivers one number. It delivers a whole line of neighbours, 64 bytes on a typical CPU and 32 to 128 on a GPU. If you use all of them, the line was cheap. If you jump to the next line after one number, you paid for 16 `float32` and used 1.

--- predict
q: `x` has shape (4000, 4000) and is stored row by row. Which of these forces the machine to jump through memory?

```python
a = x[0:4]          # four rows
b = x.T             # transpose
c = x.T.contiguous()   # transpose, then store in order
d = x + 1
```
- [ ] `a`, because slicing copies :: It is only a view, and even reading it is perfectly in order. | view
- [ ] `b`, because it reorders everything :: `x.T` only swaps two strides. No number is read at all. | view
- [x] `c`, because writing rows of the result means reading columns of `x` :: Yes. The view was free. The bill comes with the first operation that needs the data in the new order.
- [ ] `d`, because it touches all 16 million numbers :: It touches them all, in storage order, and that is the best case. | concept

--- code title="Same numbers, two reading orders"
import time, torch
torch.set_num_threads(1)
x = torch.randn(4096, 4096)
def ms(f, k=3):
    f(); best = 1e9
    for _ in range(k):
        t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
    return best * 1000
rows = ms(lambda: x.clone())
cols = ms(lambda: x.T.contiguous())
print(f'copy in storage order  {rows:6.1f} ms')
print(f'copy across the rows   {cols:6.1f} ms   ({cols / rows:.1f} times as long)')

--- text
The same numbers moved, and on most machines a clear difference in time. The cure for "I need both orders" is **tiling**: work on a small square that fits into fast memory as a whole. Inside it, any order is cheap.

A matrix product needs rows of $A$ and columns of $B$, so every fast implementation is tiled.

--- number
q: Tiled multiplication moves about $2n^3/b$ numbers with tiles of edge $b$. Three tiles must fit in fast memory. By which factor does the traffic fall if fast memory becomes 4 times as large?
answer: 2
why: The edge $b$ grows with the square root of the memory: $3b^2 = M$. Four times the memory gives twice the edge and half the traffic. The FLOPs do not change at all.

--- problem cache-misses

--- reflect
q: A colleague reduced the FLOPs of a model by 30% by replacing large matrix products with many small elementwise steps. It became slower. Explain.
model: Large matrix products reuse each number many times, so they run near peak compute. Elementwise steps do one or a few operations per number and wait for memory. The FLOPs went down, but the bytes moved went up, and bytes were the limit. Price both before changing an architecture.

--- problem tiled-matmul

=== session profile-then-fuse
title: Measure first, then merge
teaches: measure.gpu compose.gpu
minutes: 28
hook: Most optimisation effort goes into code that was not the problem. Learn to read a profile, then learn what a compiler can fix for you.

--- bug
q: This is supposed to time a layer on a GPU. It reports a tenth of a millisecond for anything. Tap the line that makes the number meaningless.
fix: y = model(x); torch.cuda.synchronize() if torch.cuda.is_available() else None
why: A GPU call only puts the kernel into a queue and returns at once. Without waiting for the queue to drain, you time the launch and not the work. Synchronise before starting the clock **and** before stopping it.
tag: perf
import time, torch
model, x = torch.nn.Linear(512, 512), torch.randn(64, 512)
if torch.cuda.is_available(): torch.cuda.synchronize()
start = time.perf_counter()
y = model(x)  #!
print(f'{(time.perf_counter() - start) * 1000:.3f} ms')

--- text
The queue is a feature. While the GPU works, Python prepares the next kernels. As long as the queue is never empty, slow Python costs nothing.

Anything that needs a **value** empties it: `loss.item()`, `print(tensor)`, `if (x > 0).any()`, a copy to the CPU. The GPU then runs dry and waits for you.

--- compare
| What the trace shows | Likely cause | First thing to try |
|---|---|---|
| Gaps between steps | data loading | more workers, `pin_memory` |
| Gaps inside a step | `.item()`, printing | log every 50 steps |
| Dense, thousands of tiny kernels | elementwise code | `torch.compile` |
| Dense, a few large matmuls | real work | lower precision, better kernels |

--- code title="A profile on this device"
import torch, torch.nn as nn, torch.nn.functional as F, lab
torch.set_num_threads(1)
B, T, C = 8, 128, 256
f1, f2, norm = nn.Linear(C, 4 * C), nn.Linear(4 * C, C), nn.LayerNorm(C)
x = torch.randn(B, T, C)

def my_gelu(z):                                   # as in many research repositories
    return 0.5 * z * (1 + torch.tanh((2 / 3.14159) ** 0.5 * (z + 0.044715 * z * z * z)))

@torch.no_grad()
def step():
    return x + f2(my_gelu(f1(norm(x))))
lab.profile(step)

--- predict
q: In that profile the hand-written GELU appears as several `mul`, `add` and `tanh` entries. The FLOPs of the two linear layers are about 100 times larger. Why do the small operations still show up so prominently?
- [ ] The profiler exaggerates small operations :: It adds a little overhead for each one, but not on this scale. | concept
- [x] Each of them reads and writes the full tensor of 4C features :: Yes. About ten passes over a large tensor, with almost no arithmetic per pass. That is a memory bill, not a compute bill.
- [ ] `tanh` runs on a single thread :: In this test everything runs on one thread. | concept

--- text
**Fusion** turns those passes into one: read $z$ once, do all the arithmetic in registers, write once. On a GPU you have three ways to get there:

- `torch.compile` traces your Python, finds chains of elementwise operations and generates one kernel for each.
- **Triton** lets you write such a kernel in Python, block by block.
- **CUDA** gives you every thread, in C++.

--- code title="torch.compile: what helps it and what breaks it" run="no"
import torch

@torch.compile                          # traced at the first call, then reused
def good(x, w):
    y = x @ w                           # a heavy operation: stays its own kernel
    return torch.tanh(y * 2 + 1) * y    # four light ones: become one kernel

@torch.compile
def bad(x, w):
    y = x @ w
    if y.max() > 10:                    # Python needs a value: the graph breaks here
        print('large')                  # and the GPU has to be drained
    return torch.tanh(y * 2 + 1) * y

# torch._dynamo.explain(bad)(x, w) lists every graph break and its reason.
# A new input shape can trigger a new compilation: pad to a few fixed lengths,
# or mark the axis as dynamic with torch.compile(f, dynamic=True).

--- code title="The same fused kernel in Triton" run="no"
import torch, triton, triton.language as tl

@triton.jit
def fused(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                 # which block am I?
    offs = pid * BLOCK + tl.arange(0, BLOCK)    # the addresses of my elements
    mask = offs < n                             # the last block may stick out
    y = tl.load(x_ptr + offs, mask=mask)        # one trip to memory
    z = 2 * y + 1
    e = tl.exp(-2 * tl.abs(z))
    t = (1 - e) / (1 + e)                       # tanh(|z|), stays in registers
    out = tl.where(z < 0, -t, t) * y
    tl.store(out_ptr + offs, out, mask=mask)    # one trip back

def run(x):
    out = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), 1024),)      # how many blocks to launch
    fused[grid](x, out, x.numel(), BLOCK=1024)
    return out

--- predict
q: Read the Triton kernel. What goes wrong without `mask` when `n = 1500` and `BLOCK = 1024`?
- [ ] Nothing, Triton pads the tensor by itself :: It does not know where your tensor ends. | concept
- [x] The second block reads and writes 548 elements beyond the end of the tensor :: Right. Two blocks cover 2048 addresses. The rest belongs to someone else, so you get silent corruption or a crash.
- [ ] The first 476 elements are computed twice :: Blocks do not overlap: block 1 starts at address 1024. | index

--- problem fuse-the-graph node="compose.gpu"

--- problem read-the-timeline

--- reflect
q: Your training step takes 200 ms. You may do exactly one measurement before you change anything. Which one, and what would each outcome tell you?
model: A trace of a few steps after warm-up, with CPU and GPU on one time axis. If the GPU has gaps, the input pipeline or a synchronisation is to blame, and faster kernels are worthless. If it is dense with tiny kernels, fuse or compile. If it is dense with large matmuls, the arithmetic is the limit, and precision, batch shape or the architecture are the levers.

--- problem one-buffer-adam

=== session fewer-bits-fewer-tensors
title: Two ways to make it fit
teaches: digits.gpu chain.gpu
minutes: 24
hook: Out of memory. You can store every number in fewer bits, or store fewer numbers and compute them again. Both are safe if you know what you give up.

--- predict
q: `float16` and `bfloat16` both use 16 bits. You add 0.001 to a weight of 1.0. What do you get back?
- [ ] 1.001 in both formats :: bf16 has only 7 fraction bits. The next number after 1 is 1.0078, so 1.001 rounds back to 1. | numerics
- [x] About 1.001 in fp16 and exactly 1.0 in bf16 :: Yes. Near 1, fp16 numbers are about 0.001 apart and bf16 numbers about 0.008. The update vanishes without a trace in bf16.
- [ ] Exactly 1.0 in both formats :: fp16 has 10 fraction bits, so its spacing near 1 is $2^{-10} \approx 0.00098$. That is just enough. | numerics

--- lab floats
Set fp16 to its largest number, then flip bits to reach the next one: you get infinity. Do the same in bf16. Then compare the spacing next to 1.0. You are looking at the only trade there is: range against resolution.

--- compare
| Format | Exponent, fraction bits | Largest | Spacing at 1 |
|---|---|---|---|
| fp32 | 8, 23 | $3\cdot10^{38}$ | $10^{-7}$ |
| bf16 | 8, 7 | $3\cdot10^{38}$ | 0.0078 |
| fp16 | 5, 10 | 65504 | 0.00098 |
| fp8 E4M3 | 4, 3 | 448 | 0.125 |

--- code title="Where each format fails"
import torch
g = torch.tensor([1e-8, 1e-4, 1.0, 300.0])            # gradients and activations of many sizes
for name, t in (('fp16', torch.float16), ('bf16', torch.bfloat16)):
    print(name, 'stored  ', [f'{v:.3g}' for v in g.to(t).float().tolist()])
    print(name, 'squared ', [f'{v:.3g}' for v in (g.to(t).float() ** 2).to(t).float().tolist()])

w = torch.tensor(1.0, dtype=torch.bfloat16)
master = torch.tensor(1.0)
for _ in range(1000):
    w = (w.float() + 1e-3).to(torch.bfloat16)          # what the hardware does: add exactly, then round
    master = master + 1e-3
print('after 1000 updates of 0.001:  bf16', w.item(), '  fp32', round(master.item(), 3))

--- reflect
q: Look at the output. Why does mixed precision training keep an fp32 "master" copy of the weights, and why does fp16 need loss scaling while bf16 does not?
model: Single updates are often smaller than half the spacing of the weight in bf16, so they would be rounded away one by one. The fp32 copy collects them. fp16 fails differently: its smallest numbers are around 6e-8, so small gradients become zero and squares of 300 overflow. Scaling the loss moves gradients into its range. bf16 has the range of fp32, so nothing needs moving.

--- problem round-by-hand

--- text
Now the other way. The largest item in training memory is usually not the weights but the **activations**: every layer keeps its inputs, because the backward pass will ask for them.

You can throw them away and compute them again when needed. Keep a few checkpoints, and restart the forward pass from the nearest one.

--- number node="chain.gpu"
q: A chain has 64 equal layers, each storing 1 GB of activations. You keep the input of every 8th layer (also 1 GB each) and recompute one segment at a time. What is the peak in GB?
answer: 16
unit: GB
why: 8 kept inputs plus one segment of 8 layers. That is $2\sqrt{L}$ instead of $L = 64$. The price is one more forward pass, about a third more compute, as the backward pass costs about two forward passes.

--- code title="Same gradients, fewer stored activations"
import torch, torch.nn as nn
from torch.utils.checkpoint import checkpoint
torch.manual_seed(0)
blocks = nn.ModuleList([nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 64)) for _ in range(6)])
calls = [0]
for b in blocks:
    b.register_forward_hook(lambda *a: calls.__setitem__(0, calls[0] + 1))

def grads(use_checkpoint):
    calls[0] = 0
    blocks.zero_grad()
    x = torch.ones(32, 64, requires_grad=True)
    h = x
    for b in blocks:
        h = h + (checkpoint(b, h) if use_checkpoint else b(h))   # new PyTorch: use_reentrant=False
    h.pow(2).mean().backward()
    return blocks[0][0].weight.grad.clone(), calls[0]

(a, n), (b, m) = grads(False), grads(True)
print('largest difference between gradients', (a - b).abs().max().item())
print('block calls: plain', n, '  checkpointed', m)

--- lab memory
Pick a model with 7 billion weights and AdamW. Find the largest batch that fits into 80 GB. Then switch on checkpointing, and separately change the precision. Which bars shrink in each case, and which stay as they are?

--- predict node="chain.gpu"
q: A block contains dropout. You checkpoint it without saving the state of the random generator. What happens?
- [ ] The backward pass crashes, because the shapes differ :: The shapes are the same. Nothing warns you. | concept
- [x] The gradient belongs to a different dropout mask than the loss :: Right. The recomputed forward pass draws new random numbers. PyTorch therefore stores and restores the generator by default.
- [ ] Nothing, as dropout is random anyway :: The gradient must match the network that produced the loss, and that network had one particular mask. | grad

--- problem segment-memory

--- problem checkpoint-by-hand

--- problem broken-loss-scaler

=== session flash-tiles
title: Attention without the big matrix
teaches: lookup.gpu view.gpu
minutes: 22
hook: For years people approximated attention to save FLOPs, and it got no faster. Then one paper kept every FLOP, moved less memory, and won.

--- number
q: One attention head, 8192 tokens, bf16. How many MB does the full score matrix need?
answer: 134.2
tol: 3
unit: MB
why: $8192^2\cdot 2$ bytes. With 32 heads that is 4.3 GB for a single layer and a single example. It is written once, then read and written by the softmax, then read again.

--- predict
q: You want to work on a small tile of scores at a time and never store the matrix. Which step of attention stands in the way?
- [ ] The product $QK^{\top}$ :: A matrix product splits into tiles without any trouble. | concept
- [x] The softmax, because its denominator needs the whole row :: Exactly. When the first tile arrives, you do not know the sum yet, nor the maximum that keeps the exponentials in range.
- [ ] The product with $V$ :: It is a sum over keys, and a sum can be built up piece by piece. | concept

--- text
You need not know the denominator. You need to be able to **correct** it later.

For the scores seen so far, keep their maximum $m$, the sum $\ell = \sum e^{s_j - m}$ and the blend $o = \sum e^{s_j - m}v_j$. If a new tile brings a larger maximum $m'$, multiply $\ell$ and $o$ by $e^{m - m'}$ and go on. At the very end, divide:

$$\mathrm{out} = o\,/\,\ell$$

Nothing is approximated.

--- number
q: So far the scores were 0 and 0, so $m = 0$ and $\ell = 2$. Now the score $\ln 4$ arrives. What is the new $\ell$, measured from the new maximum?
answer: 1.5
why: The factor is $e^{0 - \ln 4} = 1/4$, so the old part becomes $2/4 = 0.5$. The new score contributes $e^0 = 1$. Check: the true weights are $1/6, 1/6, 4/6$, and the last one is $1/1.5$.

--- parsons
q: Put the update for one tile of scores `S` and values `V` in order.
why: The factor `fix` must be computed from the old maximum, so the maximum itself is replaced last.
import torch
S, V = torch.randn(4, 8), torch.randn(8, 16)
m, l, o = torch.zeros(4, 1), torch.ones(4, 1), torch.zeros(4, 16)
new = torch.maximum(m, S.max(dim=1, keepdim=True).values)
fix = (m - new).exp()
p = (S - new).exp()
l = fix * l + p.sum(dim=1, keepdim=True)
o = fix * o + p @ V
m = new
#x m = S.max()

--- problem online-softmax

--- code title="Tiles in any size, the same answer"
import torch, torch.nn.functional as F
T, D = 1024, 64
q, k, v = [torch.randn(T, D) for _ in range(3)]
full = (q @ k.T / D ** .5).softmax(-1) @ v

for tile in (1024, 256, 64):
    out = torch.empty(T, D)
    for i in range(0, T, tile):
        m, l, o = torch.full((tile, 1), -1e30), torch.zeros(tile, 1), torch.zeros(tile, D)
        for j in range(0, T, tile):
            S = q[i:i + tile] @ k[j:j + tile].T / D ** .5
            new = torch.maximum(m, S.max(1, keepdim=True).values)
            p, fix = (S - new).exp(), (m - new).exp()
            l, o, m = fix * l + p.sum(1, keepdim=True), fix * o + p @ v[j:j + tile], new
        out[i:i + tile] = o / l
    print(f'tile {tile:5d}   scores held at once {tile * tile:8d}   largest error {(out - full).abs().max():.1e}')

--- problem attention-traffic

--- predict
q: You call `F.scaled_dot_product_attention` on a GPU and also want to plot the attention weights. What should you expect?
- [ ] Ask the fused kernel to return them :: It never has them all at once. Each tile of weights is overwritten by the next one. | api
- [x] You must compute them separately, and pay for the full matrix :: Yes. Do it for one short example outside the training loop.
- [ ] The weights are approximate, so plotting them is misleading :: The fused kernel is exact. It is just not in the habit of keeping notes. | concept

--- reflect
q: FlashAttention does slightly more FLOPs than the standard version and is several times faster. State the general lesson in two sentences.
model: The time of a kernel is set by its scarcest resource, and for attention that was memory traffic, not arithmetic. So count bytes as well as FLOPs, and look for ways to finish with a piece of data while it is still in fast memory.

--- problem tiled-attention
