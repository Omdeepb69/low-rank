=== problem selective-ssm
title: Blind: a state space model that listens
node: gate.research
also: shape.research gate.seq
stage: blind
load: 5/3
minutes: 28
tags: shape math sign
paper: paper-mamba

--- brief
Only the equations. Implement `ssm(x, p)` for $x$ of shape $(\ax{B}, \ax{T}, E)$. The output has the same shape.

For each time step, with $x_t$ a row vector:

$$\Delta_t = \mathrm{softplus}(x_t U W + b) \qquad B_t = x_t W_B \qquad C_t = x_t W_C$$

$$\bar{A}_t = \exp(\Delta_t \otimes A) \qquad \bar{B}_t = \Delta_t \otimes B_t$$

$$h_t = \bar{A}_t \odot h_{t-1} + \bar{B}_t \odot x_t \qquad y_t = h_t\, C_t + D \odot x_t$$

Legend:

- $h_t$ is $(E, N)$: every one of the $E$ channels has its own $N$ state numbers. $h_0 = 0$.
- $A$ is $(E, N)$ and always negative. It is stored as `A_log`, with `A = -exp(A_log)`.
- $\bar{A}_t$ and $\bar{B}_t$ are $(E, N)$. $\bar{B}_t \odot x_t$ multiplies row $e$ by channel $e$ of $x_t$.
- $h_t C_t$ sums over the $N$ states. $D$ is $(E,)$.
- `p` is a dictionary with `U` $(E, R)$, `W` $(R, E)$, `b` $(E,)$, `WB` and `WC` $(E, N)$, `A_log` $(E, N)$, `D` $(E,)$.

All of this happens for each example in the batch.

--- goals
- Translate a dense block of notation without a reference implementation
- See which quantities depend on the input: that is what "selective" means

--- starter
import torch
import torch.nn.functional as F

def ssm(x, p):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def ssm(x, p):
    B, T, E = x.shape
    A = -torch.exp(p['A_log'])                                   # (E, N)
    delta = F.softplus(x @ p['U'] @ p['W'] + p['b'])             # (B, T, E)
    Bt, Ct = x @ p['WB'], x @ p['WC']                            # (B, T, N)
    Abar = torch.exp(delta[..., None] * A)                       # (B, T, E, N), between 0 and 1
    drive = delta[..., None] * Bt[:, :, None, :] * x[..., None]  # (B, T, E, N)
    h, out = x.new_zeros(B, E, A.size(1)), []
    for t in range(T):
        h = Abar[:, t] * h + drive[:, t]
        out.append(torch.einsum('ben,bn->be', h, Ct[:, t]))
    return torch.stack(out, dim=1) + p['D'] * x

--- tests
def params(E=4, N=3, R=2):
    return dict(U=torch.randn(E, R), W=torch.randn(R, E), b=torch.randn(E), WB=torch.randn(E, N), WC=torch.randn(E, N),
                A_log=torch.log(torch.arange(1., N + 1)).repeat(E, 1), D=torch.randn(E))

def test_shape():
    shape(ssm(torch.randn(2, 5, 4), params()), (2, 5, 4), 'output')

def test_values():
    p, x = params(), torch.randn(2, 5, 4)
    close(ssm(x, p), ref.ssm(x, p), msg='output')

def hidden_one_step_by_hand():
    p = dict(U=torch.zeros(1, 1), W=torch.zeros(1, 1), b=torch.zeros(1), WB=torch.ones(1, 1), WC=torch.ones(1, 1), A_log=torch.zeros(1, 1), D=torch.zeros(1))
    d = torch.log(torch.tensor(2.))                               # softplus(0)
    x = torch.tensor([[[2.], [1.]]])
    h1 = d * 2 * 2; h2 = torch.exp(-d) * h1 + d
    close(ssm(x, p), torch.stack([h1 * 2, h2 * 1]).view(1, 2, 1), msg='a scalar example worked out by hand')

def hidden_forgets():
    p, x = params(), torch.randn(1, 40, 4)
    p['U'].zero_(); p['b'].fill_(3.)
    y = x.clone(); y[:, 0] += 5
    true((ssm(x, p)[:, -1] - ssm(y, p)[:, -1]).abs().max() < 1e-4, 'With a large step the first token should be forgotten after 40 steps. Is A negative?', 'sign')

def hidden_causal():
    p, x = params(), torch.randn(1, 6, 4)
    y = x.clone(); y[:, 4:] += 1
    close(ssm(x, p)[:, :4], ssm(y, p)[:, :4], msg='earlier outputs after a change of later tokens')

--- hints
- Annotate first. $\Delta_t$ is $(\ax{B}, E)$ and $A$ is $(E, N)$, so $\Delta_t\otimes A$ needs `delta[..., None] * A`.
- $\Delta_t \otimes B_t$ joins $(\ax{B}, E)$ and $(\ax{B}, N)$ into $(\ax{B}, E, N)$: `delta[..., None] * Bt[..., None, :]`.
- Everything except $h_t$ can be computed for all time steps at once. Only the state needs a loop.
- $y_t$: `einsum('ben,bn->be', h, C_t)`.

--- why
The recurrence comes from a differential equation $h' = Ah + Bx$, held for a step of length $\Delta$:

$$h(t+\Delta) \approx e^{\Delta A}\,h(t) + \Delta\,B\,x$$

A large $\Delta_t$ makes $e^{\Delta A}$ small: forget the past, take in the present. A tiny $\Delta_t$ gives $h_t \approx h_{t-1}$: ignore this token. So $\Delta$ acts as the forget and input gate of an LSTM in one number, and the input chooses it.

--- walkthrough
`Abar` lies between 0 and 1 because $A$ is negative, so the state can never explode. $B_t$ and $C_t$ choose what is written and what is read. With constant $\Delta$, $B$ and $C$ the layer would be a fixed long convolution. The exact discretisation of $B$ has another form, and the simple $\Delta B$ used here is what the authors' code does.

--- mistakes
- [sign] Forgetting the minus in $A = -\exp(\cdot)$. The state then grows exponentially.
- [shape] Using `x @ WB` with $E$ in place of $N$, which works only if the two are equal.

--- faster
The loop over time is the bottleneck. The next problem removes it.

--- further
- Print `delta` for a trained model on text. For which characters is it large?

--- wrong sign
import torch
import torch.nn.functional as F
def ssm(x, p):
    B, T, E = x.shape; A = torch.exp(p['A_log'])
    d = F.softplus(x @ p['U'] @ p['W'] + p['b']); Bt, Ct = x @ p['WB'], x @ p['WC']
    h, out = x.new_zeros(B, E, A.size(1)), []
    for t in range(T):
        h = torch.exp(d[:, t, :, None] * A) * h + d[:, t, :, None] * Bt[:, t, None, :] * x[:, t, :, None]
        out.append((h * Ct[:, t, None, :]).sum(-1))
    return torch.stack(out, 1) + p['D'] * x

=== problem parallel-scan
title: A recurrence without a loop over time
node: gate.research
also: compose.gpu share.seq
stage: optimize
load: 5/3
minutes: 25
tags: perf index math
paper: paper-mamba

--- brief
A recurrence looks hopelessly sequential:

$$h_t = a_t\, h_{t-1} + b_t, \qquad h_{-1} = 0$$

`scan(a, b)` takes two tensors of shape $(\ax{B}, \ax{T}, E)$ and returns all $h_t$ in the same shape. The starter is correct and needs about $\ax{T}$ steps, one after the other.

Rewrite it so that the number of operations grows like $\log_2 \ax{T}$. For $\ax{T} = 1024$ the test allows 600 operations. $\ax{T}$ need not be a power of two. Do not modify `a` and `b`, and keep the function differentiable.

A division by cumulative products (`cumprod`) is no solution: it underflows, and the test checks this.

--- goals
- Find the associative operation inside a sequential loop
- Understand how state space models train in parallel on a GPU

--- starter
import torch

def scan(a, b):
    h, out = torch.zeros_like(b[:, 0]), []
    for t in range(b.size(1)):
        h = a[:, t] * h + b[:, t]
        out.append(h)
    return torch.stack(out, dim=1)

--- solution
import torch

def scan(a, b):
    T, d = b.size(1), 1
    while d < T:
        # entry t describes the steps t-d+1 ... t. Join it with the d steps before.
        b = torch.cat([b[:, :d], a[:, d:] * b[:, :-d] + b[:, d:]], dim=1)
        a = torch.cat([a[:, :d], a[:, d:] * a[:, :-d]], dim=1)
        d *= 2
    return b

--- tests
def loop(a, b):
    h, out = torch.zeros_like(b[:, 0]), []
    for t in range(b.size(1)):
        h = a[:, t] * h + b[:, t]; out.append(h)
    return torch.stack(out, 1)

def test_values():
    a, b = torch.rand(2, 8, 3), torch.randn(2, 8, 3)
    close(scan(a, b), loop(a, b), msg='T = 8')

def test_few_operations():
    a, b = torch.rand(1, 1024, 4), torch.randn(1, 1024, 4)
    n = ops(lambda: scan(a, b))
    true(n <= 600, 'scan dispatched %d operations for T = 1024. There is still a loop over time.' % n, 'perf')

def hidden_any_length():
    for T in (1, 2, 5, 13, 100):
        a, b = torch.rand(2, T, 3), torch.randn(2, T, 3)
        close(scan(a, b), loop(a, b), msg='T = %d' % T)

def hidden_strong_forgetting():
    a, b = torch.rand(1, 500, 2) * 0.2, torch.randn(1, 500, 2)
    close(scan(a, b), loop(a, b), msg='small a for 500 steps')

def hidden_gradient_and_inputs():
    a, b = torch.rand(1, 9, 2, requires_grad=True), torch.randn(1, 9, 2)
    keep = b.clone()
    scan(a, b)[:, -1].sum().backward()
    g = a.grad.clone(); a.grad = None
    loop(a, b)[:, -1].sum().backward()
    close(g, a.grad, msg='gradient of a')
    close(b, keep, msg='b must not change')

--- hints
- Two steps in a row are again one step of the same kind. Work out $a_2(a_1h + b_1) + b_2$ and read off the joint `a` and `b`.
- Let entry `t` summarise the last $d$ steps. Joining it with the entry at `t - d` gives the last $2d$ steps.
- For `t < d` the entry already reaches back to the beginning. Leave it alone: keep `[:, :d]` and update `[:, d:]`.

--- why
Composition of two steps is

$$(a_2, b_2)\circ(a_1, b_1) = (a_2a_1,\ a_2b_1 + b_2)$$

This operation is associative, so brackets may be moved, and a prefix over $\ax{T}$ elements can be computed in $\lceil\log_2\ax{T}\rceil$ rounds. The total work rises from $\ax{T}$ to $\ax{T}\log_2\ax{T}$, but each round is one parallel operation.

--- walkthrough
After the first round every entry covers 2 steps, then 4, then 8. As $h_{-1} = 0$, the `b` part of a complete prefix is exactly $h_t$. Both lines must read the **old** `a`, so `b` is updated first.

--- mistakes
- [index] Updating `a` before `b`.
- [numerics] Writing $h_t = P_t\sum_s b_s / P_s$ with cumulative products $P$. Correct on paper, and zero divided by zero after a few hundred steps.

--- faster
Work-efficient scans need only about $2\ax{T}$ operations in $2\log_2\ax{T}$ rounds. The Mamba authors wrote a GPU kernel that runs the plain loop over time in parallel over channels, without storing intermediate states in main memory.

--- further
- Which of these are associative: `max`, matrix product, `a - b`, merging two online-softmax states?

--- wrong perf
import torch
def scan(a, b):
    out = [b[:, 0]]
    for t in range(1, b.size(1)):
        out.append(torch.addcmul(b[:, t], a[:, t], out[-1]))
    return torch.stack(out, dim=1)

=== problem width-transfer
title: Hyperparameters that survive a change of width
node: scale.research
also: scale.nets average.train
stage: torch
load: 4/3
minutes: 22
tags: init math api

--- brief
Tune at a small width, train at a large one, with the same learning rate. Implement the muP rules for an MLP trained with **Adam**. `base` is the width at which you tuned.

`MuMLP(d_in, width, d_out, base)`, without biases:

- `inp`: `nn.Linear(d_in, width)`, weights with std $1/\sqrt{d_{in}}$
- `hid`: `nn.Linear(width, width)`, weights with std $1/\sqrt{\mathrm{width}}$
- `out`: `nn.Linear(width, d_out)`, weights with std $1/\sqrt{\mathrm{base}}$
- `forward`: $\mathrm{out}(\mathrm{relu}(\mathrm{hid}(\mathrm{relu}(\mathrm{inp}(x)))))\cdot \mathrm{base}/\mathrm{width}$

`groups(model, lr)`: parameter groups for `torch.optim.Adam`. The hidden matrix gets `lr * base / width`, the other two get `lr`.

At `width == base` everything must be an ordinary network with one learning rate.

--- goals
- Know the three kinds of weights: one side grows, both sides grow, one side grows at the output
- Check a scaling rule by measuring, not by believing

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class MuMLP(nn.Module):
    def __init__(self, d_in, width, d_out, base):
        super().__init__()
        self.inp = nn.Linear(d_in, width, bias=False)
        self.hid = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, d_out, bias=False)
        # initialise the three matrices

    def forward(self, x):
        raise NotImplementedError

def groups(model, lr):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class MuMLP(nn.Module):
    def __init__(self, d_in, width, d_out, base):
        super().__init__()
        self.inp = nn.Linear(d_in, width, bias=False)
        self.hid = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, d_out, bias=False)
        self.ratio = base / width
        nn.init.normal_(self.inp.weight, std=d_in ** -0.5)
        nn.init.normal_(self.hid.weight, std=width ** -0.5)
        nn.init.normal_(self.out.weight, std=base ** -0.5)

    def forward(self, x):
        return self.out(F.relu(self.hid(F.relu(self.inp(x))))) * self.ratio

def groups(model, lr):
    return [
        {'params': [model.inp.weight, model.out.weight], 'lr': lr},
        {'params': [model.hid.weight], 'lr': lr * model.ratio},
    ]

--- tests
def test_initial_scale():
    m = MuMLP(100, 512, 40, base=64)
    for name, w, want in (('inp', m.inp.weight, 0.1), ('hid', m.hid.weight, 512 ** -0.5), ('out', m.out.weight, 0.125)):
        true(abs(w.std().item() / want - 1) < 0.05, 'std of %s is %.4f, expected about %.4f.' % (name, w.std(), want), 'init')

def test_learning_rates():
    m = MuMLP(10, 512, 4, base=64)
    lr = {id(p): g['lr'] for g in groups(m, 0.01) for p in g['params']}
    eq(len(lr), 3, 'number of parameters in the groups')
    close(lr[id(m.hid.weight)], 0.00125, msg='learning rate of the hidden matrix')
    close(lr[id(m.inp.weight)], 0.01, msg='learning rate of the input matrix')
    close(lr[id(m.out.weight)], 0.01, msg='learning rate of the output matrix')

def hidden_forward():
    m = MuMLP(10, 128, 4, base=32); x = torch.randn(5, 10)
    close(m(x), F.relu(F.relu(x @ m.inp.weight.T) @ m.hid.weight.T) @ m.out.weight.T / 4, msg='forward pass')

def hidden_the_function_moves_equally_far():
    x, y, moved = torch.randn(64, 10), torch.randn(64, 1), []
    for width in (64, 1024):
        total = 0
        for seed in range(3):
            torch.manual_seed(seed)
            m = MuMLP(10, width, 1, base=64)
            opt = torch.optim.Adam(groups(m, 0.003))
            before = m(x).detach()
            for _ in range(3):
                opt.zero_grad(); F.mse_loss(m(x), y).backward(); opt.step()
            total += (m(x).detach() - before).pow(2).mean().sqrt().item()
        moved.append(total)
    true(0.4 < moved[1] / moved[0] < 2.5, 'After 3 steps the output at width 1024 moved %.1f times as far as at width 64. It should move about equally far.' % (moved[1] / moved[0]), 'math')

--- hints
- `nn.init.normal_(w, std=...)` for each matrix. Only `hid` depends on `width`.
- Store `base / width` once and use it twice: in the forward pass and in the learning rate of `hid`.
- Groups are dictionaries with `'params'` and `'lr'`.

--- why
Adam changes every weight by about $\eta$, whatever its size. A hidden unit adds up `width` inputs, and the updates all point in a useful direction, so its change adds up coherently:

$$\Delta h \sim \mathrm{width}\cdot \eta$$

To keep $\Delta h$ fixed, $\eta$ must fall like $1/\mathrm{width}$. The input matrix sums over $d_{in}$ features, which do not grow, and the output matrix is handled by the multiplier in front.

--- walkthrough
With the usual initialisation and a single learning rate, the initial network is fine at every width: random terms add up like $\sqrt{\mathrm{width}}$. The *updates* are not random, and grow like the width itself. That is why the best learning rate usually falls as models get wider, and why it need not under muP.

--- mistakes
- [math] Scaling the learning rate of all three matrices.
- [init] Using $1/\sqrt{\mathrm{width}}$ for the output **and** the multiplier, which makes the output too small twice.

--- further
- Plot loss against learning rate for widths 64, 256, 1024, once with one learning rate and once with these groups. Do the minima line up?
- What changes for SGD, where the update contains the size of the gradient?

--- wrong math
import torch
import torch.nn as nn
import torch.nn.functional as F
class MuMLP(nn.Module):
    def __init__(self, d_in, width, d_out, base):
        super().__init__()
        self.inp, self.hid, self.out = nn.Linear(d_in, width, bias=False), nn.Linear(width, width, bias=False), nn.Linear(width, d_out, bias=False)
        nn.init.normal_(self.inp.weight, std=d_in ** -0.5); nn.init.normal_(self.hid.weight, std=width ** -0.5); nn.init.normal_(self.out.weight, std=width ** -0.5)
    def forward(self, x): return self.out(F.relu(self.hid(F.relu(self.inp(x)))))
def groups(model, lr): return [{'params': list(model.parameters()), 'lr': lr}]

=== problem newton-schulz
title: Blind: make every direction equally strong
node: average.research
also: rank.math
stage: blind
load: 4/2
minutes: 18
tags: math shape numerics

--- brief
This is the heart of the Muon optimiser. Given a gradient matrix $G$ of shape $(m, n)$, compute

$$X_0 = \frac{G}{\|G\|_F + \varepsilon}$$

$$X_{i+1} = a\,X_i + b\,(X_iX_i^{\top})X_i + c\,(X_iX_i^{\top})^2X_i$$

for $i = 0, \dots, 4$ with $a = 3.4445$, $b = -4.7750$, $c = 2.0315$ and $\varepsilon = 10^{-7}$.

- `orthogonalise(G, steps=5)` returns $X_5$ with the shape of $G$.
- $m$ and $n$ may differ a lot. Never build a matrix larger than $\min(m,n)\times\min(m,n)$ besides $X$ itself.
- `muon_step(W, G, buf, lr, momentum=0.95)`: update `buf` **in place** with $\mathrm{buf} \leftarrow \mu\,\mathrm{buf} + G$, then return the new weight

$$W - \eta\,\sqrt{\max(1, m/n)}\;\mathrm{orthogonalise}(G + \mu\,\mathrm{buf})$$

--- goals
- Implement an iteration from its formula and check it with its purpose
- See how a polynomial can act on singular values without an SVD

--- starter
import torch

def orthogonalise(G, steps=5):
    raise NotImplementedError

def muon_step(W, G, buf, lr, momentum=0.95):
    raise NotImplementedError

--- solution
import torch

def orthogonalise(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    tall = X.size(0) > X.size(1)
    if tall:
        X = X.T                                   # work on the side with the small Gram matrix
    for _ in range(steps):
        S = X @ X.T                               # (k, k) with k = min(m, n)
        X = a * X + (b * S + c * S @ S) @ X
    return X.T if tall else X

def muon_step(W, G, buf, lr, momentum=0.95):
    buf.mul_(momentum).add_(G)
    m, n = W.shape
    return W - lr * max(1, m / n) ** 0.5 * orthogonalise(G + momentum * buf)

--- tests
def test_values():
    G = torch.randn(6, 9)
    close(orthogonalise(G), ref.orthogonalise(G), tol=1e-3, msg='after 5 steps')

def test_singular_values_become_similar():
    G = torch.randn(16, 16)
    s = torch.linalg.svd(orthogonalise(G))[1]
    true(s.max() < 1.3, 'The largest singular value is %.2f. It should end up near 1.' % s.max(), 'math')
    true(s.median() > 0.6, 'The median singular value is %.2f. Most directions should end up near 1.' % s.median(), 'math')

def hidden_tall():
    G = torch.randn(40, 5)
    X = orthogonalise(G)
    shape(X, (40, 5), 'a tall matrix')
    close(X, ref.orthogonalise(G), tol=1e-3, msg='a tall matrix')

def hidden_small_products_only():
    sizes, real = [], torch.Tensor.__matmul__
    def spy(x, y):
        out = real(x, y); sizes.append(out.numel()); return out
    torch.Tensor.__matmul__ = spy
    try:
        orthogonalise(torch.randn(300, 3)); orthogonalise(torch.randn(3, 300))
    finally:
        torch.Tensor.__matmul__ = real
    true(not sizes or max(sizes) <= 900, 'You built a matrix with %d entries. Transpose first when the matrix is tall.' % max(sizes or [0]), 'perf')

def hidden_scale_of_the_gradient_is_ignored():
    G = torch.randn(5, 7)
    close(orthogonalise(G * 1000), orthogonalise(G), tol=1e-3, msg='a gradient that is 1000 times larger')

def hidden_step():
    W, G, buf = torch.randn(8, 2), torch.randn(8, 2), torch.randn(8, 2)
    b2 = buf.clone()
    close(muon_step(W, G, buf, 0.1), ref.muon_step(W, G, b2, 0.1), tol=1e-3, msg='new weight')
    close(buf, b2, msg='momentum buffer')

--- hints
- $XX^{\top}$ is $(m, m)$. For a tall matrix transpose first and transpose back at the end.
- $bSX + cS^2X = (bS + cS^2)X$ needs one large product instead of two.
- In `muon_step` the buffer is updated first, and the look-ahead uses the new buffer.

--- why
Write $X = U\Sigma V^{\top}$. Then $(XX^{\top})X = U\Sigma^3V^{\top}$, so each step applies a polynomial to every singular value and leaves the directions alone:

$$\sigma \to a\sigma + b\sigma^3 + c\sigma^5$$

Near zero it multiplies by 3.44, so small values grow quickly. Values around 1 stay in a band of roughly 0.7 to 1.2. The iteration does not converge to exactly 1, and in practice it need not.

--- walkthrough
Dividing by the Frobenius norm guarantees that all singular values start at 1 or below, where the polynomial is well behaved. After it, all directions of the update have similar strength. Adam does something similar per *number*, Muon per *direction*, which is why rare directions of a gradient of low rank get a voice.

--- mistakes
- [math] Elementwise cubes, `X ** 3`. That treats entries, not singular values.
- [perf] Building $(m, m)$ for a tall matrix. For an embedding with 50 000 rows this alone runs out of memory.

--- further
- Print the singular values after each step for a matrix with values 1, 0.1 and 0.001. How many steps does the smallest one need?

--- wrong math
import torch
def orthogonalise(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + 1e-7)
    for _ in range(steps):
        X = a * X + b * X ** 3 + c * X ** 5
    return X
def muon_step(W, G, buf, lr, momentum=0.95):
    buf.mul_(momentum).add_(G)
    return W - lr * orthogonalise(G + momentum * buf)

=== problem lion-from-equations
title: Blind: an optimiser in three lines
node: average.research
also: average.train
stage: blind
load: 3/3
minutes: 18
tags: math logic api
paper: paper-lion

--- brief
A program search found this update rule. For each weight tensor $\theta$ with gradient $g_t$ and state $m$:

$$u_t = \mathrm{sign}\!\left(\beta_1 m_{t-1} + (1-\beta_1)\,g_t\right)$$

$$\theta_t = \theta_{t-1} - \eta\,(u_t + \lambda\,\theta_{t-1})$$

$$m_t = \beta_2 m_{t-1} + (1-\beta_2)\,g_t, \qquad m_0 = 0$$

Implement it as `Lion(params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0)`, a proper subclass of `torch.optim.Optimizer`:

- it supports parameter groups with different settings,
- it skips parameters whose gradient is `None`,
- `step()` runs without recording gradients and changes the weights in place,
- the state of `p` is stored under `self.state[p]['m']`, and nothing else is stored per weight.

There is no loss closure and no bias correction.

--- goals
- Turn three equations into a drop-in optimiser
- Keep apart what is used now and what is remembered

--- starter
import torch

class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError

--- solution
import torch

class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (b1, b2), wd = group['lr'], group['betas'], group['weight_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if 'm' not in state:
                    state['m'] = torch.zeros_like(p)
                m = state['m']
                u = (b1 * m + (1 - b1) * p.grad).sign_()       # uses the old m
                p.mul_(1 - lr * wd).add_(u, alpha=-lr)         # decay acts on the old weight
                m.mul_(b2).add_(p.grad, alpha=1 - b2)          # remembered for the next step

--- tests
def run(cls, steps=6, **kw):
    torch.manual_seed(4)
    p = torch.randn(3, 4).requires_grad_()
    opt = cls([p], **kw)
    for _ in range(steps):
        p.grad = torch.randn(3, 4)
        opt.step()
    return p, opt

def test_first_step_is_a_sign():
    p = torch.zeros(3).requires_grad_()
    opt = Lion([p], lr=0.1)
    p.grad = torch.tensor([1e-6, -500., 0.])
    opt.step()
    close(p, torch.tensor([-0.1, 0.1, 0.]), msg='every weight moves by lr, or not at all')

def test_several_steps():
    close(run(Lion, lr=0.01)[0], run(ref.Lion, lr=0.01)[0], msg='weights after 6 steps')

def hidden_weight_decay():
    close(run(Lion, lr=0.05, weight_decay=0.3)[0], run(ref.Lion, lr=0.05, weight_decay=0.3)[0], msg='with weight decay')

def hidden_two_betas():
    p, opt = run(Lion, lr=0.01, betas=(0.5, 0.9))
    q, r = run(ref.Lion, lr=0.01, betas=(0.5, 0.9))
    close(opt.state[p]['m'], r.state[q]['m'], msg='the remembered average')
    close(p, q, msg='weights with other betas')

def hidden_groups_and_missing_gradients():
    a, b, c = [torch.ones(2).requires_grad_() for _ in range(3)]
    opt = Lion([{'params': [a], 'lr': 0.1}, {'params': [b, c]}], lr=0.5)
    a.grad, b.grad = torch.ones(2), torch.ones(2)
    opt.step()
    close(torch.stack([a, b, c])[:, 0], torch.tensor([0.9, 0.5, 1.0]), msg='two groups and one parameter without a gradient')

--- hints
- `super().__init__(params, defaults)` with a dictionary of defaults builds `self.param_groups` for you.
- The mix inside the sign uses the *old* average and $\beta_1$. The stored average is updated afterwards with $\beta_2$.
- `p.mul_(1 - lr * wd)` followed by `p.add_(u, alpha=-lr)` is the second equation.

--- why
With $\beta_1 < \beta_2$ the current gradient weighs 10% in the decision but only 1% in the memory. The mix is a look-ahead: the slow average, corrected by the latest news. The sign then throws the size away:

$$|\Delta\theta_i| = \eta \quad \text{whenever } u_i \ne 0$$

So the learning rate *is* the step length of each weight, and the length of the full step is $\eta\sqrt{d}$.

--- walkthrough
Adam stores two numbers per weight, Lion one. Adam's step shrinks when the gradient is noisy, as $m/\sqrt{v}$ gets small. Lion's step never shrinks. Only the learning-rate schedule can end the dance around a minimum.

--- mistakes
- [logic] Updating $m$ first and taking the sign of the new average. It trains, and it is another optimiser: signed momentum with one beta.
- [math] Adding the weight decay to the gradient. Inside a sign it all but disappears.

--- further
- Compare the length of the first Adam step with that of Lion. What does this say about the learning rate?

--- wrong logic
import torch
class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None: continue
                m = self.state[p].setdefault('m', torch.zeros_like(p))
                m.mul_(g['betas'][1]).add_(p.grad, alpha=1 - g['betas'][1])
                p.mul_(1 - g['lr'] * g['weight_decay']).add_(m.sign(), alpha=-g['lr'])

=== problem shampoo-step
title: Precondition both sides of a gradient
node: average.research
also: rank.math descend.math
stage: component
load: 4/2
minutes: 16
tags: math shape numerics

--- brief
Adam scales each number. Shampoo scales whole directions, on both sides of the matrix. For a weight $W$ and gradient $G$, both $(m, n)$:

$$L \leftarrow L + GG^{\top} \qquad R \leftarrow R + G^{\top}G$$

$$W \leftarrow W - \eta\; L^{-1/4}\,G\,R^{-1/4}$$

- `inverse_root(S, power, eps=1e-6)`: for a symmetric matrix with eigenvalues $\ge 0$ return $S^{-1/\mathrm{power}}$. Clamp eigenvalues from below at `eps`. Use `torch.linalg.eigh`.
- `shampoo_step(W, G, L, R, lr)`: update `L` and `R` in place and return the new weight.

--- goals
- Apply a function to a matrix through its eigenvalues
- Compare the shapes of what Adam, Shampoo and Muon keep in memory

--- starter
import torch

def inverse_root(S, power, eps=1e-6):
    raise NotImplementedError

def shampoo_step(W, G, L, R, lr):
    raise NotImplementedError

--- solution
import torch

def inverse_root(S, power, eps=1e-6):
    w, Q = torch.linalg.eigh(S)                          # S = Q diag(w) Q^T
    return (Q * w.clamp(min=eps) ** (-1 / power)) @ Q.T  # scale the columns of Q

def shampoo_step(W, G, L, R, lr):
    L += G @ G.T
    R += G.T @ G
    return W - lr * inverse_root(L, 4) @ G @ inverse_root(R, 4)

--- tests
def test_inverse_root():
    S = torch.diag(torch.tensor([1., 16., 81.]))
    close(inverse_root(S, 4), torch.diag(torch.tensor([1., 1 / 2, 1 / 3])), msg='a diagonal matrix')

def test_undoes_the_matrix():
    A = torch.randn(4, 6); S = A @ A.T
    P = inverse_root(S, 2)
    close(P @ S @ P, torch.eye(4), tol=1e-2, msg='S^(-1/2) S S^(-1/2)')

def hidden_step():
    W, G = torch.randn(3, 5), torch.randn(3, 5)
    L, R = torch.eye(3) * 0.1, torch.eye(5) * 0.1
    L2, R2 = L.clone(), R.clone()
    close(shampoo_step(W, G, L, R, 0.1), ref.shampoo_step(W, G, L2, R2, 0.1), tol=1e-3, msg='new weight')
    close(L, L2, msg='L after the step'); close(R, R2, msg='R after the step')

def hidden_first_step_is_orthogonal():
    G = torch.randn(4, 4)
    D = -shampoo_step(torch.zeros(4, 4), G, torch.zeros(4, 4), torch.zeros(4, 4), 1.0)
    close(torch.linalg.svd(D)[1], torch.ones(4), tol=0.05, msg='singular values of the first update')

--- hints
- A function of a symmetric matrix acts on its eigenvalues: $f(S) = Q\,\mathrm{diag}(f(w))\,Q^{\top}$.
- `Q * v` multiplies column `i` of `Q` by `v[i]`. That is $Q\,\mathrm{diag}(v)$ without building the diagonal.
- $L$ is $(m, m)$ and multiplies from the left, $R$ is $(n, n)$ and multiplies from the right.

--- why
On the first step, with $G = U\Sigma V^{\top}$, the statistics are $L = U\Sigma^2U^{\top}$ and $R = V\Sigma^2V^{\top}$, so

$$L^{-1/4}GR^{-1/4} = U\,\Sigma^{-1/2}\,\Sigma\,\Sigma^{-1/2}\,V^{\top} = UV^{\top}$$

All singular values become 1. That is exactly what Muon computes. Muon is Shampoo without memory in the preconditioner, and with momentum in its place.

--- walkthrough
Two square matrices replace the $m\times n$ numbers of Adam's second average. The eigendecomposition is far too slow for each step, so real implementations refresh it every few dozen steps, split large matrices into blocks and use a fading average instead of a sum.

--- mistakes
- [math] Using the power $-1/2$ on both sides, which flattens twice and turns large directions into small ones.
- [shape] Swapping $L$ and $R$, which a square test matrix would not reveal.

--- further
- Compute the memory of Adam, Muon and Shampoo for a weight of $4096\times 4096$ and one of $50000\times 1024$.

--- wrong shape
import torch
def inverse_root(S, power, eps=1e-6):
    w, Q = torch.linalg.eigh(S)
    return (Q * w.clamp(min=eps) ** (-1 / power)) @ Q.T
def shampoo_step(W, G, L, R, lr):
    L += G @ G.T; R += G.T @ G
    return W - lr * inverse_root(R, 4) @ G @ inverse_root(L, 4)
