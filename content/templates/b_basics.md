=== template einsum-patterns
title: Einsum patterns
group: Tensors
node: mix.math

--- code
import torch

def dot_rows(a, b):            # one dot product per pair of matching rows
    return torch.einsum('nc,nc->n', a, b)

def all_pairs(a, b):           # every row of a with every row of b
    return torch.einsum('nc,mc->nm', a, b)

def outer(a, b):               # batched outer product
    return torch.einsum('bi,bj->bij', a, b)

def quadratic(x, A):           # x^T A x for each row
    return torch.einsum('bi,ij,bj->b', x, A, x)

def attention_scores(q, k):    # heads kept, features summed
    return torch.einsum('bhtd,bhsd->bhts', q, k)

def blend(weights, values):    # weighted sum over positions s
    return torch.einsum('bhts,bhsd->bhtd', weights, values)

--- use
B, H, T, D = 2, 4, 5, 8
q = k = v = torch.randn(B, H, T, D)
s = attention_scores(q, k)
print(s.shape, blend(s.softmax(-1), v).shape)
a, b = torch.randn(6, 3), torch.randn(4, 3)
print(all_pairs(a, b).shape, torch.allclose(all_pairs(a, b), a @ b.T))
print(torch.allclose(dot_rows(a, a), all_pairs(a, a).diag()))

--- what
Six contractions that cover most of deep learning, written so that the axes are visible in the code.

--- why
`transpose(-2, -1)` says what happens to memory. `'bhtd,bhsd->bhts'` says what is computed. The second is far easier to review against a paper.

--- how
Name every axis with one letter. A letter that is missing after the arrow is summed. A letter that appears in several inputs is matched. All other letters are batch or output axes.

--- when
Three or more axes, or whenever you would need a transpose before `@`. For plain `(B, C) @ (C, D)` the matrix product is just as clear.

--- params
- Equation: one group of letters per input, then `->` and the letters to keep.
- Operands: any number, combined from left to right in older versions.

--- mistakes
- [shape] Using the same letter for two different axes that happen to have equal length. It takes the diagonal without any warning.
- [index] Leaving out `->`. The output axes are then sorted alphabetically, which is rarely what you mean.
- [perf] Three operands in a bad order. Contract the smallest pair first, by hand if necessary.

--- performance
An einsum with one contraction is turned into a batched matrix product and runs at the same speed. With several operands the order decides the cost, sometimes by a factor of a thousand.

--- alternatives
`@` and `torch.matmul` for simple products. `einops.einsum` allows whole words as axis names. Current PyTorch optimises the order by itself if `opt_einsum` is installed.

=== template indexing-patterns
title: Indexing patterns
group: Tensors
node: view.py

--- code
import torch

def pick(x, idx):              # one entry per row: x (B, C), idx (B,)
    return x[torch.arange(len(idx)), idx]

def last_valid(x, lengths):    # x (B, T, C): the last real step of each sequence
    return x[torch.arange(len(x)), lengths - 1]

def topk_mask(x, k):           # True for the k largest entries in each row
    top = x.topk(k, dim=-1).indices
    return torch.zeros_like(x, dtype=torch.bool).scatter(-1, top, True)

def length_mask(lengths, T):   # (B, T), True on real tokens
    return torch.arange(T, device=lengths.device) < lengths[:, None]

def windows(x, size, step=1):  # all windows of a sequence, as a view
    return x.unfold(0, size, step)

def one_hot(y, V):             # by looking up rows of the identity matrix
    return torch.eye(V)[y]

--- use
x = torch.tensor([[1., 9., 4.], [7., 2., 8.]])
print(pick(x, torch.tensor([1, 2])))
print(topk_mask(x, 2))
print(length_mask(torch.tensor([1, 3]), 4))
print(windows(torch.arange(6), 3))
seq = torch.arange(24.).view(2, 4, 3)
print(last_valid(seq, torch.tensor([2, 4])))

--- what
Selections that come up in losses, masks, sampling and data loading, without a loop.

--- why
Each one replaces a Python loop over the batch. They are also the places where off-by-one errors and silent shape errors like to hide.

--- how
Slices and `:` give views. Integer arrays look up and copy. Two integer arrays in one index are walked through together, so `x[rows, cols]` returns one entry per pair. Boolean arrays keep the places that are True.

--- when
`pick` for losses, `last_valid` for classification with padding, `topk_mask` for top-k sampling and sparsity, `length_mask` for attention and averages over padded data.

--- params
- `idx`, `lengths`, `y`: integer tensors of type `int64`.
- `V`, `T`: sizes that cannot be read from the index tensor safely.

--- mistakes
- [shape] `x[:, idx]` selects these columns for *every* row. Use `x[rows, idx]` for one entry per row.
- [index] Forgetting the `- 1` in `last_valid`.
- [view] Writing into a slice changes the original tensor. Writing into the result of an integer index does not.

--- performance
Views cost nothing. Integer indexing copies and jumps around in memory, which is slow for large tables on any device. If only a contiguous range is needed, slice.

--- alternatives
`gather` and `scatter` do the same along one axis and accept a full index tensor. `torch.take_along_dim` (newer versions) reads better than `gather`. `F.one_hot` returns integers instead of floats.

=== template broadcasting-recipes
title: Broadcasting recipes
group: Tensors
node: shape.py

--- code
import torch

def center(x, dim):                    # subtract the mean along one axis
    return x - x.mean(dim, keepdim=True)

def pairwise_diff(a, b):               # (N, C), (M, C) -> (N, M, C)
    return a[:, None, :] - b[None, :, :]

def per_channel(x, scale, shift):      # x (B, C, h, w), scale and shift (C,)
    return x * scale[:, None, None] + shift[:, None, None]

def per_example(x, w):                 # x (B, ...), w (B,): any number of axes
    return x * w.view(-1, *[1] * (x.dim() - 1))

def masked_mean(x, mask):              # x (B, T, C), mask (B, T) -> (B, C)
    m = mask[..., None].to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp_min(1)

def causal_mask(T):                    # (T, T), True where looking is allowed
    t = torch.arange(T)
    return t[:, None] >= t

--- use
x = torch.randn(2, 3, 4, 4)
print(per_channel(x, torch.ones(3), torch.zeros(3)).shape)
print(per_example(x, torch.tensor([0., 1.]))[0].abs().sum())
print(pairwise_diff(torch.randn(5, 2), torch.randn(7, 2)).shape)
print(causal_mask(4).int())
y = torch.tensor([[[1.], [3.], [100.]]])
print(masked_mean(y, torch.tensor([[True, True, False]])))

--- what
The standard moves for combining tensors with different axes: insert axes of length 1 where the other tensor has something to say.

--- why
Broadcasting replaces loops and copies. Written carelessly it also produces wrong results of a plausible shape, so it pays to use fixed patterns.

--- how
Shapes are aligned from the right. `None` inserts an axis of length 1. `keepdim=True` leaves one behind after a reduction. The stretched axis is read again and again, not copied.

--- when
`per_example` for noise levels and sample weights. `per_channel` for normalisation of images. `masked_mean` for pooling over padded sequences.

--- params
- `dim`: the axis that is averaged away, not the one that is kept.
- `mask`: boolean, True on real data.

--- mistakes
- [shape] $(B)$ against $(B, C)$: the 1D tensor lines up with `C`. Write `w[:, None]`.
- [shape] $(B, 1)$ minus $(B)$ gives $(B, B)$. Check the shapes of predictions and targets before computing a loss.
- [numerics] A row with no real tokens divides by 0. Hence the `clamp_min(1)`.

--- performance
Stretching is free, results are not. `pairwise_diff` stores $N M C$ numbers. For squared distances expand the square instead, or use `torch.cdist`.

--- alternatives
`x.unsqueeze(dim)` does the same as `None`. `einops.rearrange(w, 'b -> b 1 1 1')` states the intention. `expand` makes the stretched view explicit.

=== template gradient-check
title: Check a gradient you derived by hand
group: Research
node: slope.math

--- code
import torch

def numerical_grad(f, x, h=1e-5):
    """Two-sided difference for a function that returns one number. x is float64."""
    flat, g = x.detach().reshape(-1).clone(), torch.zeros(x.numel(), dtype=x.dtype)
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + h
        up = f(flat.view(x.shape)).item()
        flat[i] = old - h
        g[i] = (up - f(flat.view(x.shape)).item()) / (2 * h)
        flat[i] = old
    return g.view(x.shape)

def check_vjp(forward, backward, x, seed=0):
    """backward(x, v) should return v^T J. Compares it with nudges; returns the relative error."""
    x = x.detach().double()
    g = torch.Generator().manual_seed(seed)
    y = forward(x)
    v = torch.randn(y.shape, generator=g, dtype=y.dtype)     # a random mix of all outputs
    num = numerical_grad(lambda t: (forward(t) * v).sum(), x)
    ana = backward(x, v)
    return ((num - ana).norm() / (num.norm() + ana.norm()).clamp_min(1e-12)).item()

--- use
f = lambda x: x.softmax(-1)
def right(x, v):
    p = x.softmax(-1)
    return p * (v - (p * v).sum(-1, keepdim=True))
wrong = lambda x, v: v * x.softmax(-1) * (1 - x.softmax(-1))
x = torch.randn(3, 5)
print('right:', check_vjp(f, right, x) < 1e-7)
print('wrong:', check_vjp(f, wrong, x) > 1e-2)

--- what
Compares a hand-written backward pass with a numerical one and returns a relative error between 0 and 1.

--- why
A wrong gradient rarely crashes. It trains, only worse. This check takes a minute and settles the question before you spend a day on tuning.

--- how
Multiplying the output by a random vector $v$ turns any function into one with a single output. Its gradient is $v^{\top}J$, exactly what a backward pass returns. Nudging each input to both sides measures it.

--- when
Whenever you write `torch.autograd.Function`, derive a loss by hand, or implement a paper with a custom gradient.

--- params
- `h`: `1e-5` suits `float64` and functions of moderate size.
- `v`: random, so that errors in different outputs cannot cancel by accident.

--- mistakes
- [numerics] Checking in `float32`. The noise is larger than most mistakes.
- [math] Testing at a kink, such as ReLU at 0. Use random inputs.
- [logic] Leaving dropout or other randomness on. Both evaluations must see the same function.

--- performance
Two evaluations per input entry. Use tiny inputs, with two or three entries per axis and different sizes, so that transposes are caught.

--- alternatives
`torch.autograd.gradcheck(fn, inputs)` covers complex numbers and several outputs, and `gradgradcheck` tests second derivatives. Both expect `float64` inputs with `requires_grad=True`.

=== template stable-numerics
title: Stable versions of fragile formulas
group: Precision
node: digits.math

--- code
import math
import torch
import torch.nn.functional as F

def log1mexp(x):
    """log(1 - exp(x)) for x < 0, accurate at both ends."""
    return torch.where(x > -math.log(2), torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))

def safe_norm(x, dim=-1, eps=1e-12):
    """Length with a finite gradient at x = 0."""
    return (x.pow(2).sum(dim) + eps).sqrt()

def bce_logits(z, y):
    """Binary cross-entropy without ever forming a probability."""
    return z.clamp_min(0) - z * y + torch.log1p(torch.exp(-z.abs()))

def log_mean_exp(x, dim):
    return torch.logsumexp(x, dim) - math.log(x.shape[dim])

def entropy_from_logits(z):
    logp = z.log_softmax(-1)
    return -(logp.exp() * logp).sum(-1)

def safe_log(p):
    """0 * log(0) = 0 in the forward pass, and no nan in the backward pass."""
    ok = p > 0
    return torch.where(ok, torch.where(ok, p, torch.ones_like(p)).log(), torch.zeros_like(p))

--- use
print(log1mexp(torch.tensor([-1e-6, -30.])))
print(bce_logits(torch.tensor([-200., 200.]), torch.tensor([1., 1.])))
print(entropy_from_logits(torch.tensor([[1000., 0.], [3., 3.]])))
x = torch.zeros(3, requires_grad=True)
safe_norm(x).backward()
print(x.grad)
p = torch.tensor([1., 0.], requires_grad=True)
(p * safe_log(p)).sum().backward()
print(torch.isfinite(p.grad).all())

--- what
Drop-in versions of formulas that are right on paper and fail in `float32`.

--- why
A single `inf` or `nan` spreads through every weight within one step. Rewriting the formula costs nothing. Finding the cause after the fact takes hours.

--- how
Three moves. Stay in log space and shift by the maximum. Replace a difference of nearly equal numbers by `log1p` and `expm1`. Put the small constant where the *slope* would blow up, so inside the root.

--- when
Any `log`, `exp`, division or square root whose input comes from a network.

--- params
- `eps`: small compared with typical values squared. Around `1e-12` for `float32`, `1e-6` for `float16`.

--- mistakes
- [grad] `torch.where(p > 0, p.log(), 0)` hides the `nan` in the forward pass only. The gradient still goes through `log(0)`. Make the input safe first, as in `safe_log`.
- [numerics] Clamping probabilities. The loss looks fine and the gradient is 0 for the worst examples.
- [numerics] An `eps` of `1e-8` in `float16` is rounded to 0.

--- performance
All of them cost a few entrywise operations. `log_softmax` is no slower than `softmax` followed by `log`.

--- alternatives
Built in: `F.cross_entropy`, `F.binary_cross_entropy_with_logits`, `F.logsigmoid`, `F.softplus`, `torch.logsumexp`, `torch.log1p`, `torch.expm1`, `torch.xlogy`.

=== template seeding
title: Seeds and repeatable runs
group: Data
node: sample.py

--- code
import os
import random
import numpy as np
import torch

def seed_everything(seed, strict=False):
    """Call once at the start of a run, never inside the training loop."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                      # CPU and all GPUs
    if strict:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)

def make_generator(seed, *names):
    """An independent stream for each purpose, for example ('split',) or ('worker', 3)."""
    text = '/'.join(map(str, (seed,) + names))
    number = 0
    for ch in text:                              # hash() of a str changes between runs, this does not
        number = (number * 1000003 + ord(ch)) % 2 ** 31
    return torch.Generator().manual_seed(number)

def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}

def set_rng_state(s):
    random.setstate(s['python']); np.random.set_state(s['numpy']); torch.set_rng_state(s['torch'])

--- use
seed_everything(0)
state = rng_state()
a = torch.rand(2)
set_rng_state(state)
print('continues exactly:', torch.equal(a, torch.rand(2)))
split = torch.randperm(8, generator=make_generator(0, 'split'))
again = torch.randperm(8, generator=make_generator(0, 'split'))
noise = torch.randperm(8, generator=make_generator(0, 'noise'))
print('same purpose, same stream:', torch.equal(split, again))
print('other purpose, other stream:', not torch.equal(split, noise))

--- what
Seeds every source of randomness, gives each purpose its own stream, and saves the state so that a resumed run continues where it stopped.

--- why
A result you cannot repeat is a result you cannot debug. With separate streams, a change to the augmentation does not also change the data split.

--- how
Every library has its own global generator, so each needs a seed. A `torch.Generator` is private: only code that receives it can move it.

--- when
At the start of every experiment, and in every checkpoint. Use `strict` while hunting a bug. It is slower, and some operations have no deterministic version.

--- params
- `seed`: report it. For a claim, repeat with several seeds and give the spread.
- `names`: anything that identifies the purpose.

--- mistakes
- [logic] Seeding inside the loop. Each step then sees the same noise.
- [leak] One seed for both the split and the training. "Five seeds" then also means five different validation sets.
- [logic] NumPy in several loader workers: older versions of PyTorch give all of them the same stream.

--- performance
Seeding costs nothing. Deterministic kernels can be noticeably slower on a GPU.

--- alternatives
`torch.random.fork_rng()` protects the global state for the length of a block. `DataLoader(generator=g, worker_init_fn=f)` controls shuffling and workers. Equal seeds do not promise equal results across versions or devices.

=== template bootstrap-interval
title: Bootstrap confidence interval
group: Evaluation
node: hold.math

--- code
import torch

def bootstrap(values, stat=lambda x: x.mean(-1), draws=5000, level=0.95, seed=0, chunk=500):
    """values (n,): one number per independent unit. stat reduces the last axis."""
    g = torch.Generator().manual_seed(seed)
    n, out = len(values), []
    for start in range(0, draws, chunk):                     # keeps the index table small
        k = min(chunk, draws - start)
        out.append(stat(values[torch.randint(n, (k, n), generator=g)]))
    out = torch.cat(out)
    tail = (1 - level) / 2
    return stat(values).item(), out.quantile(tail).item(), out.quantile(1 - tail).item()

def compare(a, b, **kw):
    """Paired difference b - a on the same examples."""
    return bootstrap((b - a).float(), **kw)

--- use
torch.manual_seed(0)
hard = torch.rand(500)                                       # both models see the same questions
a = (hard < 0.80).float()
b = (hard < 0.84).float()
print('model a           %.3f  (%.3f to %.3f)' % bootstrap(a))
print('model b           %.3f  (%.3f to %.3f)' % bootstrap(b))
print('b - a, in pairs   %.3f  (%.3f to %.3f)' % compare(a, b))

--- what
An interval for any statistic, computed by drawing new samples from the sample you have.

--- why
A score without an error bar cannot be compared with another score. The bootstrap needs no formula, so it also works for medians, F1 or perplexity.

--- how
Draw $n$ units with replacement, compute the statistic, repeat a few thousand times, and read off the quantiles. For two models, resample the per-example differences, so that the shared difficulty of the questions cancels.

--- when
Test sets up to a few hundred thousand examples, and every claim of the form "ours is better".

--- params
- `values`: one entry per *independent* unit. If one document yields ten questions, use one value per document.
- `draws`: 1000 for a look, 10 000 for a paper.
- `chunk`: lower it if memory is short.

--- mistakes
- [logic] Comparing two separate intervals and looking for overlap. Two models can overlap and still differ clearly in pairs.
- [math] Using it with fewer than about 20 units. The sample is then too poor a picture of the world.
- [logic] Reading it as the spread over training seeds. It only covers the choice of test examples.

--- performance
Time and memory grow with `draws * n`. For a plain mean, the standard error $\sigma/\sqrt n$ gives nearly the same interval for free.

--- alternatives
`scipy.stats.bootstrap` offers corrected intervals. A permutation test answers "could this difference be chance?" directly.
