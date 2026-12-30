=== paper paper-flashattention
title: FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
authors: Dao et al.
year: 2022
url: https://arxiv.org/abs/2205.14135
teaches: lookup.gpu view.gpu trade.gpu
minutes: 60
hook: A paper about attention that changes nothing about attention. It asks where the bytes go, and gets several times faster without dropping a single score.

--- predict
q: First pass. Dozens of earlier papers approximate attention to make it linear in length. This abstract says that many of them bring no real speedup, and blames a quantity they all ignored. Which one?
- [ ] The number of parameters :: Attention itself has none, and the projections are the same for all these methods. | concept
- [x] The traffic between levels of memory :: Yes. They counted FLOPs. On a GPU a softmax over a large matrix is slow because of the reading and writing.
- [ ] The time to compute the exponential function :: It is a few FLOPs per score, and the GPU has FLOPs to spare. | concept

--- text
**Contribution in one line.** Compute exact attention tile by tile inside fast on-chip memory, and never write the $N\times N$ matrix to main memory.

**Known before:** tiled matrix products are decades old. Splitting a softmax with a running normaliser was known as well.

**New here:** the combination for attention, a proof of how little traffic is needed, a backward pass that recomputes the tiles instead of storing them, and a GPU kernel that shows it matters.

--- number
q: The paper measures one attention layer of GPT-2 medium. Standard: 66.6 GFLOP, 40.3 GB of memory traffic, 41.7 ms. FlashAttention: 75.2 GFLOP, 4.4 GB, 7.3 ms. How many GB per second does the *standard* version move?
answer: 40.3 / 0.0417
tol: 15
unit: GB/s
why: About 970 GB/s, more than half of the peak bandwidth of an A100 with 40 GB. In the same time it reaches only 1.6 TFLOP/s, far below the peak. So it sat on the slope of the roofline. The new version does **more** FLOPs and finishes 5.7 times sooner.

--- text
**The equations.** With $x = [x^{(1)}, x^{(2)}]$ split into two parts, let $m$ be the maximum of a part and $\ell$ the sum of $e^{x - m}$. Then

$$m = \max(m_1, m_2)$$

$$\ell = e^{m_1 - m}\,\ell_1 + e^{m_2 - m}\,\ell_2$$

The blend of the values follows the same rule as $\ell$. For one query block of $b$ rows with $d$ features, the state is $m$ and $\ell$ with shape $(b, 1)$ and the blend with shape $(b, d)$.

--- predict
q: Tile edge $b = M/(4d)$, and $M$ is the size of fast memory. Why does $d$ appear in the denominator?
- [ ] Because of the square root of $d$ in the scores :: That is one division by a constant and needs no memory. | concept
- [x] Because the tiles of $Q$, $K$, $V$ and the output must fit together, and each holds $b\cdot d$ numbers :: Right: four tiles of $b\,d$ numbers. The $b\times b$ scores fit as well as long as $b$ is not much larger than $d$.
- [ ] Because larger $d$ needs more heads :: The number of heads is chosen separately. Each head is computed on its own. | concept

--- problem attention-traffic

--- problem tiled-attention

--- text
**Reproduce the claim in miniature.** We have no GPU, but a CPU has the same problem: a small fast cache in front of a large slow memory. The claim predicts a valley. Very small tiles waste time on overhead, very large ones do not fit in the cache.

There is a second ingredient to separate: the tiled code also reuses its buffers. A single tile of the full size shows what that alone is worth. Guess the best tile before you run it.

--- code title="Mini reproduction: the tile size as ablation"
import torch, time, lab
torch.set_num_threads(1)
T, D = 3072, 64
q, k, v = [torch.randn(T, D) for _ in range(3)]

def standard():
    S = q @ k.T / D ** .5
    P = S.softmax(-1)
    return P @ v

def tiled(b):
    out = torch.empty(T, D)
    for i in range(0, T, b):
        qi = q[i:i + b] / D ** .5
        n = qi.size(0)
        m, l, o = torch.full((n, 1), -1e30), torch.zeros(n, 1), torch.zeros(n, D)
        for j in range(0, T, b):
            S = qi @ k[j:j + b].T
            new = torch.maximum(m, S.max(1, keepdim=True).values)
            p, fix = S.sub_(new).exp_(), (m - new).exp()
            l, o, m = fix * l + p.sum(1, keepdim=True), torch.addmm(fix * o, p, v[j:j + b]), new
        out[i:i + b] = o / l
    return out

def ms(f):
    best = 1e9
    for _ in range(3):
        t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
    return 1000 * best

full = standard()
base = ms(standard)
print(f'standard          {base:6.1f} ms   scores in memory {T * T:9d}')
for b in (32, 128, 256, 512, 1024, T):
    t = ms(lambda: tiled(b))
    err = (tiled(b) - full).abs().max().item()
    print(f'tile {b:5d}        {t:6.1f} ms   scores in memory {b * b:9d}   error {err:.0e}')
    lab.log(b, tiled_ms=t, standard_ms=base)

--- reflect
q: Compare your curve with the claim. What does it support, and which part of the speedup on this device does *not* come from tiling?
model: The error stays at rounding level for every tile size, so "exact" holds. Medium tiles beat both extremes, as predicted by a cache of limited size, and they hold a tiny fraction of the scores. The version with one full-size tile is already different from the standard one, although nothing is tiled there. That part comes from reusing buffers. The gain is smaller than the paper's 5.7, because a CPU has far less compute relative to its bandwidth than a GPU.

--- predict
q: Diagnosis. On a GPU you call `scaled_dot_product_attention`, and it is no faster than your old code. What do you check first?
- [ ] Whether the softmax is numerically stable :: It would give wrong numbers, not slow ones. | concept
- [x] Whether a fused kernel is used at all :: Yes. An unusual mask, fp32 inputs or an odd layout can make PyTorch fall back to the plain path without a word. With `torch.nn.attention.sdpa_kernel` you can allow only the fused backend and get an error with the reason.
- [ ] Whether the sequence is long enough, at least 10 000 tokens :: The paper reports gains from a few hundred tokens on. | concept

--- text
**Limits.** The compute is still quadratic, so at a million tokens the FLOPs come back as the limit. The kernel is tied to the hardware: sizes of fast memory, number formats and new GPU generations each needed new versions. And you cannot look at the weights any more.

--- reflect
q: Transfer the idea. Name another operation in deep learning that writes a large intermediate tensor only to shrink it again, and say how you would test whether tiling it helps.
model: The loss of a language model is one: logits of shape (B, T, V) are written to memory and reduced to one number per token. Computing logits and loss for a few hundred tokens at a time keeps the peak small. Test: compare peak memory and time for chunk sizes from 64 to all tokens, with identical gradients as the invariant. Kill it if the time rises by more than 5% at the chunk size that halves the peak.

=== paper paper-mamba
title: Mamba: Linear-Time Sequence Modeling with Selective State Spaces
authors: Gu and Dao
year: 2023
url: https://arxiv.org/abs/2312.00752
teaches: gate.research
minutes: 65
hook: State space models were fast and could not decide what matters. This paper hands them that decision and then has to win back the speed it cost.

--- predict
q: First pass. Earlier state space models computed the whole sequence as one long convolution with FFTs. This paper gives that up on purpose. Why is it *forced* to?
- [ ] Because an FFT is inexact in 16 bits :: A nuisance, but not a reason to redesign the model. | concept
- [x] Because a convolution uses the same weights at every position, and "selective" means that they depend on the token :: Yes. This is the tension of the paper: input-dependent parameters destroy the fast algorithm. The second half of the work is a new fast algorithm.
- [ ] Because convolutions cannot be causal :: They can, with padding on one side. | concept

--- text
**Contribution in one line.** Let the step size $\Delta$ and the matrices $B$ and $C$ be functions of the current input, and compute the resulting recurrence with a hardware-aware scan.

**Known before:** S4 and its relatives, with fixed parameters. Gated RNNs, with a choice at each step but a slow loop.

**New here:** selection inside a *linear* recurrence, plus a block that replaces both attention and the feed-forward layer.

--- text
**The equations with their axes.** $E$ is the inner width, twice the model width. $N = 16$ is the state per channel.

$$\Delta: (\ax{B},\ax{T},E) \qquad B, C: (\ax{B},\ax{T},N) \qquad A: (E, N)$$

$$\bar{A} = e^{\Delta A}, \qquad \bar{B} = \Delta B$$

$$h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t, \qquad y_t = C_t h_t$$

Only $A$ is an ordinary parameter. The text derives a more exact form of $\bar{B}$, while the released code uses the simple one above. Such a detail costs you a day if you do not look for it.

--- number
q: How many numbers per example does $\bar{A}$ take if you store it for all steps? Take $\ax{T} = 2048$, $E = 2048$, $N = 16$ and give the answer in millions.
answer: 2048 * 2048 * 16 / 1e6
tol: 0.5
unit: million
why: 67 million numbers for one example and one layer, 16 times the size of the activations themselves. That is why the authors' kernel computes $\bar{A}$ inside the loop and never writes it to main memory. It is the lesson of FlashAttention again, by one of the same authors.

--- problem selective-ssm

--- problem parallel-scan

--- predict
q: The paper switches the three input-dependent parts on one at a time. Perplexity without selection is 10.93. Which single part helps most?
- [ ] $B$, what is written into the state :: It reaches 10.15. Helpful, but it cannot make the state forget. | concept
- [ ] $C$, what is read from the state :: It reaches 9.98. | concept
- [x] $\Delta$, how much is kept and how much is taken in :: It reaches 9.81 alone, and all three together 8.71. $\Delta$ is the only one that touches the decay, so it is the only one that can forget on purpose.

--- text
**Reproduce this ablation in miniature.** The task: each position shows a random symbol, and some positions are marked. After the last position, name the symbol of the **last marked** one. An early mark must therefore be overwritten by a later one, while unmarked symbols must be ignored.

Four models differ only in what may depend on the input. Predict the order before you run it.

--- code title="Mini reproduction: which part has to be selective?"
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
V, T = 6, 16
def batch(n, T=T):
    s, mark = torch.randint(V, (n, T)), torch.rand(n, T) < 0.2
    mark[:, 0] = True
    last = (mark.float() * torch.arange(1, T + 1)).argmax(1)
    return torch.cat([F.one_hot(s, V).float(), mark[..., None].float()], -1), s[torch.arange(n), last]

def scan(a, b):                                              # h_t = a_t h_{t-1} + b_t in log2(T) rounds
    d = 1
    while d < b.size(1):
        b = torch.cat([b[:, :d], a[:, d:] * b[:, :-d] + b[:, d:]], 1)
        a = torch.cat([a[:, :d], a[:, d:] * a[:, :-d]], 1); d *= 2
    return b

class SSM(nn.Module):
    def __init__(self, sel_delta, sel_bc, E=16, N=2):
        super().__init__()
        self.sel_delta, self.sel_bc = sel_delta, sel_bc
        self.inp, self.out, self.dt = nn.Linear(V + 1, E), nn.Linear(E, V), nn.Linear(E, E)
        self.B, self.C = nn.Linear(E, N), nn.Linear(E, N)
        self.A_log = nn.Parameter(torch.log(torch.arange(1., N + 1)).repeat(E, 1))
        nn.init.constant_(self.dt.bias, -2.0)                # start with a small step
    def forward(self, x):
        x = F.silu(self.inp(x))
        off = torch.zeros_like(x)                            # a switched-off part sees only its bias
        d = F.softplus(self.dt(x if self.sel_delta else off))[..., None]
        s = x if self.sel_bc else off
        h = scan(torch.exp(-d * self.A_log.exp()), d * self.B(s)[:, :, None] * x[..., None])
        return self.out((h * self.C(s)[:, :, None]).sum(-1)[:, -1])

def score(sel_delta, sel_bc, steps=130):
    torch.manual_seed(0)
    m = SSM(sel_delta, sel_bc)
    opt = torch.optim.Adam(m.parameters(), lr=2e-2)
    for _ in range(steps):
        x, y = batch(32)
        opt.zero_grad(); F.cross_entropy(m(x), y).backward(); opt.step()
    with torch.no_grad():
        return [(m(x).argmax(1) == y).float().mean().item() for x, y in (batch(1000), batch(1000, 4 * T))]

print('accuracy at length      16      64')
for name, sd, sbc in (('nothing selective', 0, 0), ('B and C', 0, 1), ('delta', 1, 0), ('all three', 1, 1)):
    short, long = score(sd, sbc)
    print(f'{name:18s}   {short:7.3f} {long:7.3f}')

--- reflect
q: The fixed model is far better than guessing (1 in 6). How does it get that far without choosing anything, and why does it then stop improving?
model: With a fast fixed decay, recent inputs simply weigh much more than old ones, and the layer before the state can shrink unmarked symbols. So the last mark usually dominates. The likely failures are marks that follow each other closely, because the older one has not faded enough. A step size that depends on the token wipes the state exactly when a mark arrives, whatever the distance.

--- predict
q: Diagnosis. Your own Mamba learns, but its state explodes on inputs longer than those in training. What is the most likely cause?
- [ ] The state size $N$ is too small :: Then it forgets too much. It would not explode. | concept
- [x] $A$ is not forced to be negative, so $e^{\Delta A}$ can exceed 1 :: Yes. The code stores $\log(-A)$ for this reason. With $A < 0$ and $\Delta > 0$ the decay always lies between 0 and 1.
- [ ] The scan has rounding errors :: They grow slowly and stay small, as long as every factor is below 1. | numerics

--- text
**Limits.** A fixed state cannot recall an arbitrary earlier token exactly. The method depends on a custom GPU kernel, so a plain PyTorch version is correct and slow. The largest models in the paper have about 3 billion parameters. It could not tell what happens far beyond that.

--- reflect
q: State the claim of the paper so that it could be wrong, and design one test that takes an afternoon.
model: Claim: at equal parameters and training tokens a selective state space model matches a transformer in perplexity. Test: train both at three sizes on the Shakespeare text, with the same tuning budget and three seeds each, and compare the curves. Then add a task the claim does not cover: repeat an arbitrary earlier line on demand. If the state space model matches in perplexity and fails at recall, perplexity alone is the wrong measure.

=== paper paper-lion
title: Symbolic Discovery of Optimization Algorithms
authors: Chen et al.
year: 2023
url: https://arxiv.org/abs/2302.06675
teaches: average.research hold.research descend.research
minutes: 75
hook: Capstone. You get a title, a claim and three equations. No walkthrough, no hints. Plan it, build it, reproduce it, break it, and judge it.

--- text
**The claim.** A program search over optimisers found a rule that is simpler than AdamW, stores half as much state, and trains large models as well or better. The authors add two remarks: its learning rate should be 3 to 10 times smaller than AdamW's, and its advantage **grows with the batch size**.

**The equations**, for weight $\theta$, gradient $g$ and state $m$, with $\beta_1 = 0.9$ and $\beta_2 = 0.99$:

$$u_t = \mathrm{sign}(\beta_1 m_{t-1} + (1-\beta_1) g_t)$$

$$\theta_t = \theta_{t-1} - \eta(u_t + \lambda\theta_{t-1})$$

$$m_t = \beta_2 m_{t-1} + (1-\beta_2) g_t$$

--- reflect
q: Before any code, write your plan. Which statements can be checked **exactly**, which only by experiment, and what is the smallest experiment for each?
model: Exact: every weight moves by exactly the learning rate per step (without decay), the update ignores the scale of the gradient, and the state is one tensor per weight. Unit tests cover these in seconds. By experiment: comparable quality at a learning rate 3 to 10 times smaller, which needs a sweep for both optimisers, and an advantage that grows with batch size, which needs at least two batch sizes. Fair means equal steps, equal seeds and equal tuning effort.

--- problem lion-from-equations

--- number node="average.research"
q: A layer has 10 000 weights, and $\eta = 10^{-3}$. How long is one Lion step, as the Euclidean norm of the change, without weight decay?
answer: 0.1
tol: 0.001
why: Each weight moves by $\eta$, so the length is $\eta\sqrt{10\,000}$. Adam's step has this length only at the start or when all gradients agree. When gradients are noisy, $m/\sqrt{v}$ is well below 1. That explains the advice about the smaller learning rate, without any experiment.

--- predict
q: You compare Lion and AdamW at one learning rate, $10^{-3}$ for both, and Lion loses. What have you shown?
- [ ] That the claim is wrong :: The authors told you that the two need different learning rates. | concept
- [ ] That Lion needs more steps :: Possible, but this experiment cannot tell. | concept
- [x] Nothing about the claim :: Right. Each optimiser must be compared at *its own* best setting, found with the same effort. Most failed reproductions of optimiser papers die here.

--- code title="Reproduction: two optimisers, two batch sizes, one budget"
import torch, torch.nn as nn, torch.nn.functional as F, lab
torch.set_num_threads(1)
x, y = lab.digits(); x = x.flatten(1)
class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr, betas=(.9, .99), weight_decay=0.1):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g['betas']
            for p in g['params']:
                m = self.state[p].setdefault('m', torch.zeros_like(p))
                u = (b1 * m + (1 - b1) * p.grad).sign()
                p.mul_(1 - g['lr'] * g['weight_decay']).add_(u, alpha=-g['lr'])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
def run(make, B, seed, steps=150):
    torch.manual_seed(seed)                              # same start and same batches for both
    m = nn.Sequential(nn.Linear(64, 48), nn.ReLU(), nn.Linear(48, 10))
    opt = make(m.parameters())
    for _ in range(steps):
        j = torch.randint(1500, (B,))
        opt.zero_grad(); F.cross_entropy(m(x[j]), y[j]).backward(); opt.step()
    with torch.no_grad():
        return F.cross_entropy(m(x), y).item()           # training loss: this is about optimisation
adamw = lambda lr: lambda ps: torch.optim.AdamW(ps, lr=lr, weight_decay=0.01)
lion = lambda lr: lambda ps: Lion(ps, lr=lr)
lrs = (0.03, 0.01, 0.003)
print('mean training loss, 2 seeds      lr ' + '    '.join(f'{lr:<5}' for lr in lrs))
for B in (16, 512):
    for name, opt in (('AdamW', adamw), ('Lion', lion)):
        row = [sum(run(opt(lr), B, s) for s in range(2)) / 2 for lr in lrs]
        print(f'batch {B:3d}  {name:6s}                    ' + '    '.join(f'{v:.3f}' for v in row))

--- reflect
q: Which parts of the claim does your table support, which does it contradict, and which does it leave open?
model: With small batches AdamW reaches a lower loss at its best setting. With large batches Lion does. That is the direction of the batch-size claim. For small batches Lion also prefers a smaller learning rate, as advised. Two seeds and three learning rates say nothing about small differences, the largest rate may not be large enough for AdamW, and nothing here speaks about large models or test accuracy.

--- text
**Ablate it.** The rule has two unusual parts: the sign, and two different betas. Change one at a time. Before you run it, say which replacement leaves the length of the step unchanged, and why that makes the comparison fair.

--- code title="Ablation: is it the sign or the two betas?"
import torch, torch.nn as nn, torch.nn.functional as F, lab
torch.set_num_threads(1)
x, y = lab.digits(); x = x.flatten(1)
def run(lr, B, seed, betas=(.9, .99), use_sign=True, steps=150):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 48), nn.ReLU(), nn.Linear(48, 10))
    ps = list(model.parameters()); ms = [torch.zeros_like(p) for p in ps]
    for _ in range(steps):
        j = torch.randint(1500, (B,))
        grads = torch.autograd.grad(F.cross_entropy(model(x[j]), y[j]), ps)
        with torch.no_grad():
            for p, m, g in zip(ps, ms, grads):
                u = betas[0] * m + (1 - betas[0]) * g
                u = u.sign() if use_sign else u * u.numel() ** .5 / (u.norm() + 1e-12)   # same length, no sign
                p.mul_(1 - lr * 0.1).sub_(lr * u)
                m.mul_(betas[1]).add_(g, alpha=1 - betas[1])
    with torch.no_grad():
        return F.cross_entropy(model(x), y).item()
print('best training loss over 3 learning rates, 2 seeds')
for name, kw in (('Lion', {}), ('one beta (0.99, 0.99)', dict(betas=(.99, .99))), ('no sign, same length', dict(use_sign=False))):
    row = [min(sum(run(lr, B, s, **kw) for s in range(2)) / 2 for lr in (.03, .01, .003)) for B in (16, 512)]
    print(f'{name:24s} batch 16: {row[0]:.3f}    batch 512: {row[1]:.3f}')

--- predict node="hold.research"
q: Suppose the version without the sign does as well as Lion in your table. What is the most careful conclusion?
- [ ] The sign is useless, and the paper is wrong :: A small network on digits is not the setting of the paper. | concept
- [x] In this setting the fixed step length explains the result, and the sign itself is not needed :: Yes. The ablation separates two things the sign does at once: it fixes the length of the step, and it treats all weights in a layer alike. Whether the second one matters in a transformer, with its very uneven gradients, is the next experiment.
- [ ] The implementation must be wrong :: You have unit tests for that. Do not doubt the code only because the result surprises you. | concept

--- reflect
q: Critique. Name two reasons why the paper's headline results might not carry over to your next project.
model: The rule was found by a search on particular tasks and then tested on related ones, so it may fit their recipes: large batches, strong baselines from vision and language, long schedules. The authors report themselves that the gain shrinks with small batches and strong augmentation. And the step never gets shorter by itself, so results depend heavily on the learning-rate schedule. A project with small batches and a short schedule sits in the weakest region.

--- reflect node="descend.research"
q: Last step. Write an idea card that grows out of what you saw: failure, cause, claim, second prediction, kill criterion.
model: Example. Failure: with small batches Lion's loss stalls above AdamW's. Cause: the sign gives noisy weights full-length steps. Claim: setting the update to zero where the two averages with betas 0.9 and 0.99 disagree in sign halves the gap at batch 16. Second prediction: the share of zeroed weights falls as the batch grows, and at batch 512 the change makes no difference. Kill criterion: if the gap at batch 16 closes by less than a quarter over ten paired seeds, stop.

--- problem keep-or-kill
