=== problem images-to-batch
title: Four photos become one batch
node: shape.torch
stage: component
load: 1/1
minutes: 6
tags: shape dtype

--- brief
A camera library hands you a Python list of numpy arrays. Each one is `(h, w, 3)`, `uint8`, with values from 0 to 255. A PyTorch vision model wants one tensor:

- shape `(B, 3, h, w)`, channels before height and width,
- `float32`, scaled to the range 0 to 1.

Write `to_batch(images)`. All images have the same size. Do not modify the arrays you were given.

--- goals
- Move from numpy to PyTorch without surprises
- Permute axes by meaning, never by reshaping until the size fits

--- starter
import numpy as np
import torch

def to_batch(images):
    raise NotImplementedError

--- solution
import numpy as np
import torch

def to_batch(images):
    x = torch.from_numpy(np.stack(images))        # (B, h, w, 3) uint8
    return x.permute(0, 3, 1, 2).float() / 255    # (B, 3, h, w) float32

--- tests
def _images(n=4, h=5, w=7):
    return [np.random.randint(0, 256, (h, w, 3)).astype('uint8') for _ in range(n)]

def test_shape_and_type():
    x = to_batch(_images())
    shape(x, (4, 3, 5, 7), 'batch')
    true(x.dtype == torch.float32, 'dtype is %s, a model wants torch.float32.' % x.dtype, 'dtype')

def test_pixels_in_place():
    im = _images()
    x = to_batch(im)
    for b, c, i, j in ((0, 0, 0, 0), (1, 2, 3, 6), (3, 1, 4, 2)):
        want, got = im[b][i, j, c] / 255, x[b, c, i, j].item()
        true(abs(got - want) < 1e-4, 'Image %d, channel %d, row %d, column %d should be %.3f, got %.3f. Pixels were moved. Did you reshape instead of permute?' % (b, c, i, j, want, got), 'index')

def hidden_range():
    im = [np.full((2, 2, 3), 255, 'uint8'), np.zeros((2, 2, 3), 'uint8')]
    x = to_batch(im)
    close(x.max(), 1.0, msg='255 should become 1')
    close(x.min(), 0.0, msg='0 should become 0')

def hidden_input_untouched():
    im = _images()
    keep = [a.copy() for a in im]
    to_batch(im)
    true(all((a == b).all() for a, b in zip(im, keep)), 'The original arrays were changed.', 'view')

--- hints
- `np.stack(images)` adds the batch axis in front. `torch.from_numpy` keeps the dtype.
- `permute` lists the old axes in their new order. The old channel axis is number 3.
- Convert to float *before* dividing.

--- why
`permute(0, 3, 1, 2)` keeps every pixel's meaning and only changes the order in which the axes are named. `reshape(B, 3, h, w)` would give the same shape and deal the bytes out anew: the "red channel" would hold a mix of red, green and blue.

--- walkthrough
Stack, wrap, permute, convert. `from_numpy` shares memory with the stacked array and copies nothing. `.float()` makes the first real copy, now in the new axis order.

--- mistakes
- [shape] `reshape` or `view` instead of `permute`. The shape is right and the picture is noise.
- [dtype] Leaving `float64`, for example by dividing in numpy first. Model weights are `float32` and the first layer will refuse.

--- faster
Send `uint8` to the GPU and convert there. That is a quarter of the bytes over the bus.

--- further
- Subtract a mean per channel with a tensor of shape `(3, 1, 1)`. Why that shape?

--- wrong index
import numpy as np
import torch
def to_batch(images):
    h, w, _ = images[0].shape
    return torch.from_numpy(np.stack(images)).reshape(len(images), 3, h, w).float() / 255

=== problem who-shares-memory
title: Who shares memory with x?
node: view.torch
stage: predict
load: 2/1
minutes: 6
tags: view concept

--- brief
Do not run it. Given

`x = torch.arange(6.).view(2, 3)`

answer `True` if writing into the result would change `x`, and `False` if it would not.

- `transpose`: `x.T`
- `column`: `x[:, 1]`
- `fancy`: `x[[0, 1]]`
- `flat`: `x.reshape(6)`
- `flat_t`: `x.T.reshape(6)`
- `sum`: `x + 0`
- `expand`: `x[:1].expand(4, 3)`

Then two numbers: `stride_t`, the stride of `x.T` as a tuple, and `corner`, the value of `x[1, 0]` after `x.T[0, 1] = 99`.

--- goals
- Tell views from copies without running anything
- Read strides as "how far to jump in memory"

--- starter
ANSWERS = dict(
    transpose=None,
    column=None,
    fancy=None,
    flat=None,
    flat_t=None,
    sum=None,
    expand=None,
    stride_t=None,
    corner=None,
)

--- solution
ANSWERS = dict(
    transpose=True,
    column=True,
    fancy=False,
    flat=True,
    flat_t=False,
    sum=False,
    expand=True,
    stride_t=(1, 3),
    corner=99,
)

--- tests
def _truth():
    import torch
    x = torch.arange(6.).view(2, 3)
    same = lambda y: y.storage().data_ptr() == x.storage().data_ptr()
    t = dict(transpose=same(x.T), column=same(x[:, 1]), fancy=same(x[[0, 1]]), flat=same(x.reshape(6)),
             flat_t=same(x.T.reshape(6)), sum=same(x + 0), expand=same(x[:1].expand(4, 3)), stride_t=tuple(x.T.stride()))
    x.T[0, 1] = 99
    t['corner'] = x[1, 0].item()
    return t

def _ask(k, why):
    got, want = ANSWERS[k], _truth()[k]
    true(got is not None, k + ': make a prediction first.', 'api')
    true(got == want, '%s: %s' % (k, why), 'view')

def test_transpose():
    _ask('transpose', 'x.T swaps two strides and touches no data, so it is a view.')

def test_column():
    _ask('column', 'A slice is a start and a stride. No copy is needed.')

def test_fancy():
    _ask('fancy', 'A list of indices has no fixed stride, so indexing with one always copies.')

def test_flat():
    _ask('flat', 'x is stored in reading order, so reshape can return a view.')

def test_strides():
    _ask('stride_t', 'x has stride (3, 1): 3 numbers to the next row, 1 to the next column. The transpose swaps them.')

def hidden_flat_t():
    _ask('flat_t', 'Reading x.T row by row jumps 0, 3, 1, 4, 2, 5. No single stride does that, so reshape copies.')

def hidden_sum():
    _ask('sum', 'Arithmetic always writes to new memory, even when adding 0.')

def hidden_expand():
    _ask('expand', 'expand uses stride 0: all four rows are the same memory.')

def hidden_corner():
    _ask('corner', 'x.T[0, 1] is the same number in memory as x[1, 0].')

--- hints
- A view must be describable by a start, a shape and one fixed stride per axis.
- Write the six numbers in memory order: 0 1 2 3 4 5. For each expression ask in which order they are read.
- Only two answers of the first six are copies because of indexing or order, one because of arithmetic.

--- why
Entry $(i, j)$ lives at address $\text{start} + i\cdot s_0 + j\cdot s_1$. Transposing swaps $s_0$ and $s_1$. Slicing changes the start or multiplies a stride. Everything that fits this formula is free. Everything else must copy.

--- walkthrough
`x.T` has shape `(3, 2)` and stride `(1, 3)`. Flattening it would need steps of 3, then $-2$, then 3. One stride cannot say that, so `view(6)` raises an error and `reshape(6)` quietly copies.

--- mistakes
- [view] Assuming `reshape` always copies or never copies. It returns a view when it can.
- [view] Editing a slice in place and being surprised that the original changed.

=== problem windows-without-copies
title: A thousand windows, no copies
node: view.torch
also: sample.torch
stage: component
load: 3/2
minutes: 12
tags: view index

--- brief
Training rows for a language model are overlapping slices of one long tensor. You can have all of them at once without copying a single number.

- `windows(x, size, step)`: `x` is 1-D with $n$ entries and contiguous. Return a **view** of shape `(count, size)`. Row `i` starts at `x[i * step]`. Include only complete windows.
- `diagonal_view(M)`: `M` is a square, contiguous matrix. Return its diagonal as a view, so that `diagonal_view(M).zero_()` clears the diagonal of `M`.

Build both with `Tensor.as_strided(size, stride)`. The strides count numbers, not bytes. No loops.

--- goals
- Describe an access pattern by shape and stride
- Compute how many windows fit

--- starter
import torch

def windows(x, size, step=1):
    raise NotImplementedError

def diagonal_view(M):
    raise NotImplementedError

--- solution
import torch

def windows(x, size, step=1):
    count = (len(x) - size) // step + 1
    return x.as_strided((count, size), (step, 1))     # next row: step ahead, next column: 1 ahead

def diagonal_view(M):
    n = len(M)
    return M.as_strided((n,), (n + 1,))               # one row down and one column right

--- tests
def test_small():
    x = torch.arange(7.)
    close(windows(x, 3, 2), torch.tensor([[0., 1., 2.], [2., 3., 4.], [4., 5., 6.]]), msg='size 3, step 2')

def test_shares_memory():
    x = torch.arange(100.)
    w = windows(x, 10)
    true(w.storage().data_ptr() == x.storage().data_ptr(), 'The windows were copied. They should be a view of x.', 'view')

def test_diagonal():
    M = torch.arange(9.).view(3, 3)
    close(diagonal_view(M), torch.tensor([0., 4., 8.]), msg='diagonal')

def hidden_drops_incomplete():
    for n, size, step in ((10, 3, 3), (10, 4, 3), (5, 5, 1), (11, 2, 4)):
        want = torch.stack([torch.arange(n)[i:i + size] for i in range(0, n - size + 1, step)])
        close(windows(torch.arange(n), size, step), want, msg='n=%d size=%d step=%d' % (n, size, step))

def hidden_write_through():
    M = torch.ones(4, 4)
    diagonal_view(M).zero_()
    close(M, 1 - torch.eye(4), msg='after clearing the diagonal view')

--- hints
- The last window may start at `n - size`. How many multiples of `step` are there from 0 up to and including that?
- For `windows`, moving one row down means moving `step` numbers ahead. Moving one column right means 1.
- In an `(n, n)` matrix in row order, the next diagonal entry is `n + 1` numbers away.

--- why
$$\text{address}(i, j) = i\cdot \text{step} + j$$

Two rows may use the same memory, since nothing in this formula forbids it. The number of windows is $\lfloor (n - \text{size})/\text{step}\rfloor + 1$. You will meet this formula again as the output size of a convolution.

--- walkthrough
A million windows of 1024 tokens would take gigabytes as copies. As a view they cost a shape and a stride. Only `windows(...)[idx]` copies, and it copies just the rows you train on.

--- mistakes
- [index] Forgetting the `+ 1`, which loses the last window.
- [view] Writing into overlapping windows. One assignment then changes several rows.

--- faster
`x.unfold(0, size, step)` returns the same view and checks the bounds for you. `as_strided` does not. A wrong size reads memory that does not belong to `x`.

--- further
- Express a 2-D sliding window over an image as one `as_strided` call with four axes. A convolution is then one einsum.

--- wrong shape
import torch
def windows(x, size, step=1):
    return x.as_strided(((len(x) - size) // step, size), (step, 1))
def diagonal_view(M):
    return M.as_strided((len(M),), (len(M) + 1,))

--- wrong view
import torch
def windows(x, size, step=1):
    return torch.stack([x[i:i + size] for i in range(0, len(x) - size + 1, step)])
def diagonal_view(M):
    return M.as_strided((len(M),), (len(M) + 1,))

=== problem channel-scramble
title: The statistics that made no sense
node: view.torch
also: shape.torch
stage: debug
load: 2/1
minutes: 7
tags: view shape

--- brief
A sensor batch `x` has shape $(\ax{B}, \ax{C}, \ax{T})$: batch, channels, time. Channel 0 is a temperature near 20, channel 1 a pressure near 1000. `standardise(x)` should give every channel mean 0 and standard deviation 1 over all examples and all times (`unbiased=False`), and keep the shape.

It runs without an error. The result is wrong. Repair it, and keep the plan of flattening to one row per channel.

--- goals
- Recognise a `view` that mixes axes
- Undo a permutation in the right order

--- starter
import torch

def standardise(x):
    B, C, T = x.shape
    rows = x.reshape(C, B * T)                     # one row per channel
    mean = rows.mean(1, keepdim=True)
    std = rows.std(1, unbiased=False, keepdim=True)
    rows = (rows - mean) / std
    return rows.view(B, C, T)

--- solution
import torch

def standardise(x):
    B, C, T = x.shape
    rows = x.transpose(0, 1).reshape(C, B * T)     # move C to the front, then flatten
    mean = rows.mean(1, keepdim=True)
    std = rows.std(1, unbiased=False, keepdim=True)
    rows = (rows - mean) / std
    return rows.view(C, B, T).transpose(0, 1)      # undo both steps in reverse order

--- tests
def _x(B=4, T=6):
    return torch.stack([20 + torch.randn(B, T), 1000 + 30 * torch.randn(B, T), torch.randn(B, T)], 1)

def test_each_channel_is_standard():
    y = standardise(_x())
    shape(y, (4, 3, 6), 'output')
    m, s = y.mean((0, 2)), y.std((0, 2), unbiased=False)
    true(m.abs().max() < 1e-3 and (s - 1).abs().max() < 1e-3, 'Channel means are %s and standard deviations %s. The rows did not hold one channel each.' % (
        [round(v, 2) for v in m.tolist()], [round(v, 2) for v in s.tolist()]), 'view')

def test_values():
    x = _x()
    m, s = x.mean((0, 2), keepdim=True), x.std((0, 2), unbiased=False, keepdim=True)
    close(standardise(x), (x - m) / s, tol=1e-3, msg='output')

def hidden_equal_sizes():
    x = torch.randn(3, 3, 3) * torch.tensor([1., 10., 100.])[None, :, None]
    m, s = x.mean((0, 2), keepdim=True), x.std((0, 2), unbiased=False, keepdim=True)
    close(standardise(x), (x - m) / s, tol=1e-3, msg='B = C = T')

--- hints
- `reshape` deals out numbers in memory order. In which order are the axes of `x` stored?
- To get one row per channel, the channel axis has to be the first axis *before* you flatten.
- On the way back do the opposite steps in the opposite order: `view(C, B, T)`, then `transpose(0, 1)`.

--- why
`reshape` never moves a number. It cuts the same sequence into new rows. The sequence of a $(\ax{B}, \ax{C}, \ax{T})$ tensor is example 0 with all its channels, then example 1, and so on. A row of length $\ax{B}\ax{T}$ therefore collects whatever comes next, not one channel.

--- walkthrough
Rule of thumb: `reshape` may merge or split *neighbouring* axes. If the axes you want to merge are not neighbours, transpose first.

--- mistakes
- [view] Repairing only the first line. `rows.view(B, C, T)` scrambles the data on the way back.
- [view] `x.transpose(0, 1).view(C, B * T)` raises an error, because the memory is no longer in reading order. Use `reshape`.

--- faster
`x.mean((0, 2), keepdim=True)` needs no reshaping at all. This is exactly what batch normalisation computes.

--- wrong view
import torch
def standardise(x):
    B, C, T = x.shape
    rows = x.transpose(0, 1).reshape(C, B * T)
    rows = (rows - rows.mean(1, keepdim=True)) / rows.std(1, unbiased=False, keepdim=True)
    return rows.view(B, C, T)

=== problem contraction-order
title: Same answer, a thousand times less work
node: mix.torch
also: mix.math trade.py
stage: optimize
load: 3/2
minutes: 12
tags: perf shape

--- brief
Three correct functions that waste work. Rewrite them with `@`, `torch.bmm` or `torch.einsum`.

- `chain(A, B, v)`: `A` is `(n, k)`, `B` is `(k, n)`, `v` is `(n,)`. Return $A B v$. Never build an `(n, n)` matrix.
- `grouped(x, W)`: `x` is $(\ax{B}, G, \ax{C})$, `W` is `(G, D, C)`. Group `g` has its own matrix `W[g]`. Return `(B, G, D)`. No loops.
- `cross_scores(x, y)`: both are $(\ax{B}, \ax{T}, \ax{C})$. Return the dot product of every position in `x` with every position in `y` of the **same** example, shape `(B, T, T)`. No loops.

--- goals
- Choose the order of a product by the size of what it creates
- Pick the spelling that fits: `@`, `bmm` or `einsum`

--- starter
import torch

def chain(A, B, v):
    return (A @ B) @ v

def grouped(x, W):
    out = torch.zeros(x.shape[0], W.shape[0], W.shape[1])
    for b in range(x.shape[0]):
        for g in range(W.shape[0]):
            out[b, g] = W[g] @ x[b, g]
    return out

def cross_scores(x, y):
    B, T, C = x.shape
    out = torch.zeros(B, T, T)
    for b in range(B):
        for t in range(T):
            out[b, t] = y[b] @ x[b, t]
    return out

--- solution
import torch

def chain(A, B, v):
    return A @ (B @ v)                              # n*k twice instead of n*n*k

def grouped(x, W):
    return torch.einsum('bgc,gdc->bgd', x, W)       # g stays on both sides: one matrix per group

def cross_scores(x, y):
    return torch.bmm(x, y.transpose(1, 2))          # (B, T, C) @ (B, C, T)

--- tests
def _shapes(fn):
    import torch.autograd.profiler as pr
    with pr.profile(record_shapes=True) as p:
        fn()
    return [s for e in p.function_events for s in (e.input_shapes or [])]

def test_chain():
    A, B, v = torch.randn(50, 3), torch.randn(3, 50), torch.randn(50)
    close(chain(A, B, v), ref.chain(A, B, v), msg='chain')
    true([50, 50] not in _shapes(lambda: chain(A, B, v)), 'You built the (n, n) matrix A @ B. Multiply in the other order.', 'perf')

def test_grouped():
    x, W = torch.randn(6, 4, 5), torch.randn(4, 7, 5)
    close(grouped(x, W), ref.grouped(x, W), msg='grouped')
    n = ops(lambda: grouped(x, W))
    true(n < 25, 'grouped used %d torch operations. One contraction is enough.' % n, 'perf')

def test_cross_scores():
    x, y = torch.randn(6, 5, 4), torch.randn(6, 5, 4)
    close(cross_scores(x, y), ref.cross_scores(x, y), msg='cross_scores')
    n = ops(lambda: cross_scores(x, y))
    true(n < 25, 'cross_scores used %d torch operations. One contraction is enough.' % n, 'perf')

def hidden_equal_sizes():
    x, W = torch.randn(4, 4, 4), torch.randn(4, 4, 4)
    close(grouped(x, W), ref.grouped(x, W), msg='grouped with all sizes equal')
    close(cross_scores(x, W), ref.cross_scores(x, W), msg='cross_scores with all sizes equal')

--- hints
- $AB$ has $n^2$ entries and is thrown away at once. $Bv$ has only $k$.
- In `grouped`, the group letter appears in both inputs *and* in the output. Which letter is summed?
- `cross_scores` is one matrix product per example. `bmm` wants `(B, T, C)` and `(B, C, T)`.

--- why
Multiplication order never changes the result, only the cost:

$$(AB)v:\; n^2k + n^2 \qquad A(Bv):\; 2nk$$

For $n = 4096$ and $k = 8$ that is 151 million against 65 thousand multiplications. LoRA is fast for exactly this reason.

--- walkthrough
`@` treats the last two axes as matrices and broadcasts the axes in front. `bmm` does the same for exactly three axes and refuses to broadcast, so it catches mistakes earlier. `einsum` is the clearest choice when an axis such as `g` is shared but not summed.

--- mistakes
- [shape] Dropping `g` on one side of the einsum. Every group then uses the sum of all matrices.
- [perf] Trusting `einsum` with three inputs to find the best order. In plain PyTorch it goes from left to right, unless the package `opt_einsum` is installed.

--- faster
`grouped` can also be written as `(W @ x[..., None])[..., 0]`. All of these end in the same batched matrix product.

--- further
- For five matrices with sizes 10, 1000, 5, 1000, 10, 1000: which order is cheapest?

--- wrong perf
import torch
def chain(A, B, v): return torch.einsum('ij,j->i', A @ B, v)
def grouped(x, W): return torch.einsum('bgc,gdc->bgd', x, W)
def cross_scores(x, y): return x @ y.transpose(1, 2)

--- wrong logic
import torch
def chain(A, B, v): return A @ (B @ v)
def grouped(x, W): return torch.einsum('bgc,hdc->bgd', x, W)
def cross_scores(x, y): return x @ y.transpose(1, 2)

=== problem what-is-in-grad
title: What is in .grad?
node: slope.torch
stage: predict
load: 2/1
minutes: 5
tags: grad concept

--- brief
Trace it in your head. The program runs from top to bottom.

`w = torch.tensor(3., requires_grad=True)`
`(w * w).backward()`

- `first`: the value of `w.grad` now.

`(w * w).backward()`

- `second`: the value of `w.grad` now.

`with torch.no_grad(): w -= 0.5 * w.grad`

- `w_new`: the value of `w` now.
- `still_leaf`: is `w` still a leaf that requires a gradient? `True` or `False`.

`w.grad = None`
`v = torch.tensor(5., requires_grad=True)`
`(v.detach() * v).backward()`

- `detached`: the value of `v.grad`.

`u = v * 2`

- `u_leaf`: is `u` a leaf? `True` or `False`.

--- goals
- Know that gradients add up until you clear them
- Know what `no_grad` and `detach` do to the graph

--- starter
ANSWERS = dict(
    first=None,
    second=None,
    w_new=None,
    still_leaf=None,
    detached=None,
    u_leaf=None,
)

--- solution
ANSWERS = dict(
    first=6,
    second=12,
    w_new=-3,
    still_leaf=True,
    detached=5,
    u_leaf=False,
)

--- tests
def _truth():
    import torch
    t = {}
    w = torch.tensor(3., requires_grad=True)
    (w * w).backward(); t['first'] = w.grad.item()
    (w * w).backward(); t['second'] = w.grad.item()
    with torch.no_grad():
        w -= 0.5 * w.grad
    t['w_new'], t['still_leaf'] = w.item(), w.is_leaf and w.requires_grad
    v = torch.tensor(5., requires_grad=True)
    (v.detach() * v).backward(); t['detached'] = v.grad.item()
    t['u_leaf'] = (v * 2).is_leaf
    return t

def _ask(k, why):
    true(ANSWERS[k] is not None, k + ': make a prediction first.', 'api')
    true(ANSWERS[k] == _truth()[k], '%s: %s' % (k, why), 'grad')

def test_first():
    _ask('first', 'The slope of w squared is 2w, at w = 3.')

def test_second():
    _ask('second', 'backward() adds to .grad. It never overwrites.')

def test_w_new():
    _ask('w_new', 'The step uses the accumulated gradient: 3 - 0.5 * 12.')

def hidden_still_leaf():
    _ask('still_leaf', 'An in-place update under no_grad is not recorded, so w stays a leaf.')

def hidden_detached():
    _ask('detached', 'v.detach() counts as a constant 5, so the product has slope 5 and not 10.')

def hidden_u_leaf():
    _ask('u_leaf', 'u was computed from v, so it has a history. Only tensors you create yourself are leaves.')

--- hints
- `backward()` *adds* to `.grad`.
- `detach()` returns the same number without its history. For the chain rule it is a constant.
- A leaf is a tensor that no recorded operation produced.

--- why
If $w$ is used in two places, both paths contribute and the chain rule says to add them. PyTorch uses the same addition for separate `backward()` calls. That is useful for gradient accumulation and it is the reason for `zero_grad()`.

--- walkthrough
First $2\cdot 3 = 6$. The second call adds another 6. The update subtracts $0.5\cdot 12 = 6$ from 3. For $v$: $\frac{d}{dv}(5\cdot v) = 5$.

--- mistakes
- [grad] Thinking that `backward()` replaces the old gradient.
- [grad] Expecting `u.grad` to be filled. PyTorch keeps gradients only for leaves, unless you call `u.retain_grad()`.

=== problem trust-but-verify
title: Check a gradient without trusting anyone
node: slope.torch
also: digits.math measure.py
stage: scratch
load: 2/2
minutes: 12
tags: numerics grad index

--- brief
A gradient you derived by hand is a claim. Finite differences can test it.

- `numeric_grad(f, x, eps=1e-4)`: `f` maps a tensor to a scalar tensor. Return a tensor shaped like `x` whose entries are central differences $\frac{f(x + \varepsilon e_i) - f(x - \varepsilon e_i)}{2\varepsilon}$. `x` can have any shape. It must be unchanged afterwards.
- `gradient_error(f, x)`: return a float, the relative distance between autograd's gradient $a$ and the numeric one $n$:

$$\frac{\|a - n\|}{\|a\| + \|n\| + 10^{-12}}$$

Work in `float64` inside both functions, whatever dtype `x` has. A loop over the entries of `x` is fine.

--- goals
- Use `requires_grad` and `torch.autograd.grad` deliberately
- See why the check needs double precision and a central difference

--- starter
import torch

def numeric_grad(f, x, eps=1e-4):
    raise NotImplementedError

def gradient_error(f, x):
    raise NotImplementedError

--- solution
import torch

@torch.no_grad()
def numeric_grad(f, x, eps=1e-4):
    x = x.detach().double().clone()              # our own copy, so the caller's x stays as it was
    flat = x.view(-1)                            # a view: writing here writes into x
    out = torch.zeros_like(flat)
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + eps
        up = f(x).item()
        flat[i] = old - eps
        down = f(x).item()
        flat[i] = old
        out[i] = (up - down) / (2 * eps)
    return out.view_as(x)

def gradient_error(f, x):
    leaf = x.detach().double().clone().requires_grad_()
    a, = torch.autograd.grad(f(leaf), leaf)
    n = numeric_grad(f, x)
    return ((a - n).norm() / (a.norm() + n.norm() + 1e-12)).item()

--- tests
def test_quadratic():
    x = torch.randn(3, 4)
    close(numeric_grad(lambda t: (t ** 2).sum(), x), 2 * x, msg='gradient of the sum of squares')

def test_x_is_unchanged():
    x = torch.randn(5)
    keep = x.clone()
    numeric_grad(lambda t: t.exp().sum(), x)
    close(x, keep, tol=1e-12, msg='x after the check')

def test_good_gradient_passes():
    e = gradient_error(lambda t: (t.tanh() * t).sum(), torch.randn(6))
    true(e < 1e-6, 'The relative error for a correct gradient is %.2g. In float64 it should be below 1e-6.' % e, 'numerics')

def hidden_bad_gradient_is_caught():
    class Wrong(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            ctx.save_for_backward(t)
            return t ** 3
        @staticmethod
        def backward(ctx, g):
            return g * 2 * ctx.saved_tensors[0] ** 2
    e = gradient_error(lambda t: Wrong.apply(t).sum(), torch.randn(6))
    true(e > 0.05, 'A wrong backward got the error %.2g. The check should notice it.' % e)

def hidden_central_not_one_sided():
    x = torch.tensor([1.0])
    close(numeric_grad(lambda t: (t ** 3).sum(), x, eps=0.1), torch.tensor([3.01]), tol=1e-6, msg='eps = 0.1 on t cubed, central difference')

def hidden_zero_dim():
    close(numeric_grad(lambda t: t.sin(), torch.tensor(0.5)), torch.tensor(0.5).cos(), msg='a scalar x')

--- hints
- Make a `float64` copy of `x` first. Then you can nudge entries freely.
- `flat = x.view(-1)` shares memory with `x`. Changing `flat[i]` is visible to `f(x)`.
- For the second function, `torch.autograd.grad(f(leaf), leaf)` returns a tuple with one gradient.

--- why
Taylor expansion shows why the central difference is better:

$$\frac{f(x+\varepsilon) - f(x-\varepsilon)}{2\varepsilon} = f'(x) + \tfrac{\varepsilon^2}{6} f'''(x) + \dots$$

The error shrinks with $\varepsilon^2$, against $\varepsilon$ for a one-sided difference. But rounding adds an error of about $10^{-16}/\varepsilon$ in `float64`. With `float32` it would be $10^{-7}/\varepsilon$, and no choice of $\varepsilon$ is good.

--- walkthrough
The check costs two evaluations of `f` per entry, so it is for tests with tiny inputs and never for training. Backpropagation gets all entries for the price of a few evaluations.

--- mistakes
- [numerics] Checking in `float32`. A correct gradient then looks wrong.
- [view] Forgetting to restore the entry before moving to the next.
- [math] Checking at a kink, such as ReLU at 0. The two sides disagree and neither is a bug.

--- faster
`torch.autograd.gradcheck` does the same and checks full Jacobians.

--- further
- For a function with millions of inputs, compare along one random direction $v$: $g\cdot v$ against a single central difference.

--- wrong numerics
import torch
def numeric_grad(f, x, eps=1e-4):
    x = x.detach().clone().float(); out = torch.zeros_like(x).view(-1); v = x.view(-1)
    for i in range(len(out)):
        o = v[i].item(); v[i] = o + eps; a = f(x).item(); v[i] = o - eps; b = f(x).item(); v[i] = o
        out[i] = (a - b) / (2 * eps)
    return out.view_as(x)
def gradient_error(f, x):
    l = x.detach().clone().requires_grad_()
    a, = torch.autograd.grad(f(l), l); n = numeric_grad(f, x)
    return ((a - n).norm() / (a.norm() + n.norm() + 1e-12)).item()

=== problem scalar-autograd
title: Write autograd in fifty lines
node: chain.torch
also: chain.math slope.torch
stage: scratch
load: 4/4
minutes: 35
tags: grad logic math

--- brief
Build a class `Value` that wraps one Python number, records how it was made and can push gradients back.

- `Value(data)` has `.data` and `.grad`, which starts at `0.0`.
- Operators between Values and plain numbers, on either side: `+`, `-`, `*`, `/`, and `** k` for a constant number `k`. Unary minus.
- Methods `.exp()`, `.tanh()`, `.relu()`.
- `.backward()` sets `.grad` of every Value that took part. Gradients **add up**: a Value used twice receives both contributions, and calling `backward()` on a second result adds to what is there.

No torch is needed inside the class.

--- goals
- See that a graph, a local rule per operation and one ordering are all there is
- Understand why gradients are accumulated and not assigned

--- starter
import math

class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self._parents = parents
        self._backward = lambda g: None     # receives d(result)/d(self), passes it on to the parents

    def __add__(self, other):
        raise NotImplementedError

    def backward(self):
        raise NotImplementedError

--- solution
import math

class Value:
    def __init__(self, data, parents=()):
        self.data = data
        self.grad = 0.0
        self._parents = parents              # pairs (parent, local slope)

    def __add__(self, other):
        o = other if isinstance(other, Value) else Value(other)
        return Value(self.data + o.data, ((self, 1.0), (o, 1.0)))

    def __mul__(self, other):
        o = other if isinstance(other, Value) else Value(other)
        return Value(self.data * o.data, ((self, o.data), (o, self.data)))

    def __pow__(self, k):
        return Value(self.data ** k, ((self, k * self.data ** (k - 1)),))

    def exp(self):
        e = math.exp(self.data)
        return Value(e, ((self, e),))

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, ((self, 1 - t * t),))

    def relu(self):
        return Value(max(0.0, self.data), ((self, float(self.data > 0)),))

    __radd__ = __add__
    __rmul__ = __mul__
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return (-self) + other
    def __truediv__(self, other): return self * other ** -1
    def __rtruediv__(self, other): return self ** -1 * other

    def backward(self):
        order, seen, stack = [], set(), [(self, False)]
        while stack:                          # depth first, without recursion
            v, done = stack.pop()
            if done:
                order.append(v)               # all parents are already in the list
            elif id(v) not in seen:
                seen.add(id(v))
                stack.append((v, True))
                stack.extend((p, False) for p, _ in v._parents)
        flow = {id(self): 1.0}                # gradient of this result only
        for v in reversed(order):             # a node comes after everything that uses it
            g = flow[id(v)]
            v.grad += g
            for p, slope in v._parents:
                flow[id(p)] = flow.get(id(p), 0.0) + g * slope

--- tests
def _torch(f, *xs):
    import torch
    ts = [torch.tensor(float(x), dtype=torch.float64, requires_grad=True) for x in xs]
    y = f(*ts)
    y.backward()
    return y.item(), [t.grad.item() for t in ts]

def _same(f, *xs):
    vs = [Value(float(x)) for x in xs]
    y = f(*vs)
    y.backward()
    want, grads = _torch(f, *xs)
    close(y.data, want, msg='value')
    for i, (v, g) in enumerate(zip(vs, grads)):
        close(v.grad, g, msg='gradient of input %d' % i)

def test_add_and_multiply():
    _same(lambda a, b, c: a * b + c * a, 2, -3, 4)

def test_plain_numbers_on_both_sides():
    _same(lambda a: 3 * a + 1 - (2 - a) / 4, 5)

def test_value_used_twice():
    a = Value(3.0)
    y = a + a
    y.backward()
    true(a.grad == 2.0, 'y = a + a has slope 2, you got %s. The second path overwrote the first.' % a.grad, 'grad')

def test_functions():
    _same(lambda a, b: (a * b).tanh() + (a / b).exp() + (a - b).relu() + b ** 3, .7, 1.3)

def hidden_diamond():
    # b is used by c and by d; it must collect both gradients before it passes anything on
    _same(lambda a: (lambda b: (b * b).tanh() * (b + 1) + b)(a * 2), .3)

def hidden_deep_reuse():
    def f(a):
        for _ in range(14):
            a = a + a * 0.1
        return a
    _same(f, 1.0)

def hidden_one_over():
    _same(lambda a: 1 / a - a / 2, 2.5)

def hidden_second_backward_adds():
    a = Value(2.0)
    (a * 3).backward()
    (a * 4).backward()
    close(a.grad, 7.0, msg='after two separate results')

--- hints
- Every operation creates a new `Value` that remembers its parents and the slope with respect to each of them. For `a * b` the slopes are `b.data` and `a.data`.
- A node may pass its gradient on only when it is complete, that is, after every node that uses it. A depth-first search that appends a node *after* its parents gives a list. Read it backwards.
- Build subtraction and division from what you have: `a - b = a + (-1 * b)`, `a / b = a * b ** -1`. `__radd__` and `__rmul__` handle `3 * a`.

--- why
For a node $v$ with users $u_1, u_2, \dots$ the chain rule is a sum over all paths out of $v$:

$$\bar v = \sum_i \bar u_i\,\frac{\partial u_i}{\partial v}$$

The sum explains `+=`. The dependence on $\bar u_i$ explains the order: all users come first.

--- walkthrough
This solution stores plain pairs (parent, slope). For scalars the slope is one number. PyTorch works with tensors, where the full slope would be a huge Jacobian. So it stores a *function* that multiplies a vector by that Jacobian, and saves the tensors the function needs.

The dictionary `flow` holds the gradient of this one result, so old values in `.grad` are never pushed a second time.

--- mistakes
- [grad] `parent.grad = ...` instead of `+=`.
- [logic] Recursing straight into the parents. In a diamond a shared node is then visited before its gradient is complete, and long chains visit nodes exponentially often.
- [math] Using the *new* value in the slope of a power. It is $k x^{k-1}$ with the old $x$.

--- faster
One Python object per number is about a million times slower than a tensor library. The structure is the same: PyTorch records one node per tensor operation, not per number.

--- further
- Build a neuron, a layer and a small network from `Value` and train it on 20 points of `lab.moons()`.
- Make `backward` itself produce Values. You then have second derivatives.

--- wrong grad
import math
class Value:
    def __init__(self, data, parents=()):
        self.data, self.grad, self._p = data, 0.0, parents
    def _w(o): return o if isinstance(o, Value) else Value(o)
    def __add__(self, o): o = Value._w(o); return Value(self.data + o.data, ((self, 1.), (o, 1.)))
    def __mul__(self, o): o = Value._w(o); return Value(self.data * o.data, ((self, o.data), (o, self.data)))
    def __pow__(self, k): return Value(self.data ** k, ((self, k * self.data ** (k - 1)),))
    def exp(self): e = math.exp(self.data); return Value(e, ((self, e),))
    def tanh(self): t = math.tanh(self.data); return Value(t, ((self, 1 - t * t),))
    def relu(self): return Value(max(0., self.data), ((self, float(self.data > 0)),))
    __radd__ = __add__; __rmul__ = __mul__
    def __neg__(self): return self * -1
    def __sub__(self, o): return self + (-o)
    def __rsub__(self, o): return (-self) + o
    def __truediv__(self, o): return self * o ** -1
    def __rtruediv__(self, o): return self ** -1 * o
    def backward(self, first=True):
        if first: self.grad = 1.0
        for p, s in self._p:
            p.grad = self.grad * s
            p.backward(False)

=== problem your-own-function
title: Teach autograd a better formula
node: chain.torch
also: digits.math surprise.nets
stage: torch
load: 3/2
minutes: 14
tags: numerics grad api

--- brief
`torch.log(torch.sigmoid(x))` returns $-\infty$ for $x = -200$, and its gradient is `nan`. Write the operation yourself, with your own forward and your own backward.

Create a subclass of `torch.autograd.Function` named `LogSigmoid` and a function `log_sigmoid(x)` that applies it.

$$\log\sigma(x) = \min(x, 0) - \log(1 + e^{-|x|})$$

- The gradient is $\sigma(-x)$, times whatever arrives from above.
- Forward and backward must be finite for $|x| \le 1000$.
- Do not call `F.logsigmoid` or `F.softplus`.

--- goals
- Write a vector-Jacobian product by hand
- Replace an unstable formula at one place without touching the model

--- starter
import torch

class LogSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        raise NotImplementedError

    @staticmethod
    def backward(ctx, g):
        raise NotImplementedError

def log_sigmoid(x):
    return LogSigmoid.apply(x)

--- solution
import torch

class LogSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp(max=0) - torch.log1p(torch.exp(-x.abs()))

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return g * torch.sigmoid(-x)

def log_sigmoid(x):
    return LogSigmoid.apply(x)

--- tests
def test_values():
    x = torch.linspace(-5, 5, 21)
    close(log_sigmoid(x), torch.sigmoid(x).log(), msg='moderate inputs')

def test_gradient():
    x = torch.randn(6, dtype=torch.float64, requires_grad=True)
    log_sigmoid(x).sum().backward()
    close(x.grad, torch.sigmoid(-x.detach()), msg='gradient')

def test_uses_the_incoming_gradient():
    x = torch.randn(6, requires_grad=True)
    (3 * log_sigmoid(x)).sum().backward()
    close(x.grad, 3 * torch.sigmoid(-x.detach()), msg='gradient of 3 * log_sigmoid(x)')

def hidden_extreme_inputs():
    x = torch.tensor([-1000., -200., 0., 200., 1000.], requires_grad=True)
    y = log_sigmoid(x)
    close(y, torch.tensor([-1000., -200., -0.693147, 0., 0.]), msg='values')
    y.sum().backward()
    close(x.grad, torch.tensor([1., 1., .5, 0., 0.]), msg='gradients')

def hidden_gradcheck():
    x = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    true(torch.autograd.gradcheck(log_sigmoid, (x,)), 'Finite differences disagree with your backward.', 'grad')

def hidden_is_your_function():
    y = log_sigmoid(torch.randn(2, requires_grad=True))
    true('LogSigmoid' in type(y.grad_fn).__name__, 'The graph does not contain your LogSigmoid. Call it through .apply().', 'api')

--- hints
- `ctx.save_for_backward(x)` stores a tensor in `forward`. `x, = ctx.saved_tensors` gets it back.
- `torch.log1p(t)` computes $\log(1 + t)$ without losing small `t`.
- `backward` receives the gradient of the loss with respect to the output and returns `g * torch.sigmoid(-x)`.

--- why
For $x \ge 0$: $\log\sigma(x) = -\log(1 + e^{-x})$. For $x < 0$ multiply above and below by $e^{x}$: $x - \log(1 + e^{x})$. In both cases the exponent is $-|x|$, so nothing overflows.

$$\frac{d}{dx}\log\sigma(x) = 1 - \sigma(x) = \sigma(-x)$$

--- walkthrough
Inside `forward` nothing is recorded. Autograd sees one node with your `backward` attached. That node has to answer a single question: given $\partial L/\partial y$, what is $\partial L/\partial x$?

--- mistakes
- [grad] Returning only `sigmoid(-x)` and dropping `g`. It passes a test with `.sum()` and fails inside any real model.
- [numerics] Computing `1 - sigmoid(x)`. For large $x$ it rounds to exactly 0 too early.
- [api] Calling `LogSigmoid.forward` directly.

--- further
- What would you save instead of `x` if memory were tight?
- Use it to write a binary cross-entropy on logits in one line.

--- wrong math
import torch
class LogSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp(max=0) - torch.log1p(torch.exp(-x.abs()))
    @staticmethod
    def backward(ctx, g):
        return torch.sigmoid(-ctx.saved_tensors[0])
def log_sigmoid(x): return LogSigmoid.apply(x)

=== problem straight-through
title: Learn through a step
node: chain.torch
also: digits.infer
stage: torch
load: 3/2
minutes: 12
tags: grad math

--- brief
Rounding has slope 0 almost everywhere, so no gradient passes. The **straight-through estimator** uses the rounded value going forward and pretends the operation was the identity going backward.

1. `round_ste(x)`: returns `x.round()`. The gradient passes unchanged. Write it in one line with `detach()`.
2. `sign_ste(x)`: returns $+1$ where $x \ge 0$ and $-1$ elsewhere. The gradient passes only where $|x| \le 1$ and is 0 elsewhere. Write it as a `torch.autograd.Function` called `Sign`.
3. `quantize(x, scale)`: returns `round_ste(x / scale) * scale`. Gradients must reach both `x` and `scale`.

--- goals
- Choose a gradient that is wrong on purpose and useful in practice
- Use both tools: the detach trick and a custom Function

--- starter
import torch

def round_ste(x):
    raise NotImplementedError

class Sign(torch.autograd.Function):
    pass

def sign_ste(x):
    raise NotImplementedError

def quantize(x, scale):
    raise NotImplementedError

--- solution
import torch

def round_ste(x):
    return x + (x.round() - x).detach()        # value: round(x). gradient: that of x

class Sign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return g * (x.abs() <= 1)

def sign_ste(x):
    return Sign.apply(x)

def quantize(x, scale):
    return round_ste(x / scale) * scale

--- tests
def test_round():
    x = torch.tensor([-1.2, .4, .6, 2.], requires_grad=True)
    y = round_ste(x)
    close(y, torch.tensor([-1., 0., 1., 2.]), msg='rounded values')
    (y * torch.tensor([1., 2., 3., 4.])).sum().backward()
    true(x.grad is not None and x.grad.abs().sum() > 0, 'No gradient passes through the rounding.', 'grad')
    close(x.grad, torch.tensor([1., 2., 3., 4.]), msg='gradient through round')

def test_sign():
    x = torch.tensor([-3., -.5, 0., .5, 3.], requires_grad=True)
    y = sign_ste(x)
    close(y, torch.tensor([-1., -1., 1., 1., 1.]), msg='signs')
    y.sum().backward()
    close(x.grad, torch.tensor([0., 1., 1., 1., 0.]), msg='gradient, blocked outside [-1, 1]')

def test_quantize():
    x = torch.tensor([.12, .38, -.26])
    close(quantize(x, torch.tensor(.25)), torch.tensor([0., .5, -.25]), msg='grid of 0.25')

def hidden_scale_gets_a_gradient():
    x, s = torch.tensor([.3, 1.1], requires_grad=True), torch.tensor(.5, requires_grad=True)
    quantize(x, s).sum().backward()
    # d/ds of round(x/s) * s with the straight-through rule is round(x/s) - x/s
    close(s.grad, (torch.tensor([1., 2.]) - torch.tensor([.6, 2.2])).sum(), msg='gradient of the scale')
    close(x.grad, torch.ones(2), msg='gradient of x')

def hidden_sign_learns():
    w = torch.tensor([.3, -.2, .1], requires_grad=True)
    X = torch.randn(200, 3)
    y = X @ torch.tensor([-1., 1., 1.])
    for _ in range(100):
        loss = (X @ sign_ste(w) - y).pow(2).mean()
        g, = torch.autograd.grad(loss, w)
        w = (w - .05 * g).detach().requires_grad_()
    close(sign_ste(w), torch.tensor([-1., 1., 1.]), msg='signs found by training')

--- hints
- You want a sum whose value is `round(x)` and whose gradient is that of `x`. Start from `x` and add a constant.
- `x + (something).detach()`: what must `something` be?
- In `Sign.backward`, `g * (x.abs() <= 1)`.

--- why
The true gradient of rounding is 0 or undefined, and with it nothing learns. The straight-through rule replaces the step by a line of slope 1. The update is biased, but on average it points in a useful direction: raising $x$ does raise $\mathrm{round}(x)$ sooner or later.

For the scale, the product rule gives

$$\frac{\partial}{\partial s}\left(s\cdot\mathrm{round}(x/s)\right) \approx \mathrm{round}(x/s) - x/s$$

--- walkthrough
`detach()` turns the rounding error into a constant. The value is `x + (round(x) - x)`, which is `round(x)` up to float rounding. The window $|x| \le 1$ in `Sign` stops weights from running away once their sign is settled.

--- mistakes
- [grad] `x.round().detach() + x`, which adds instead of replacing.
- [grad] Using `torch.sign`. It returns 0 at 0, a third value that a binary network does not have.

--- further
- Train the digit classifier with weights quantised to 3 bits by `quantize` and compare with quantising after training.

--- wrong grad
import torch
def round_ste(x): return x.round()
class Sign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
    @staticmethod
    def backward(ctx, g): return g * (ctx.saved_tensors[0].abs() <= 1)
def sign_ste(x): return Sign.apply(x)
def quantize(x, scale): return round_ste(x / scale) * scale

=== problem lost-gradient
title: One loud bug, one silent bug
node: chain.torch
also: slope.torch
stage: debug
load: 3/2
minutes: 10
tags: grad

--- brief
A small regression model normalises its weight vector and caps its predictions:

$$\hat y = \min\!\left(e^{\,x\cdot w/\|w\| + b},\; 10\right), \qquad L = \mathrm{mean}\,(\hat y - y)^2$$

`loss_fn(w, b, x, y)` should return this loss so that `backward()` gives the exact gradient for `w` and `b`. Where the cap is active, the gradient is 0.

The code has two bugs. One raises an error as soon as you call `backward()`. The other raises nothing, and is more dangerous. The loss *value* is already right.

--- goals
- Read an autograd error about an in-place change
- Find a place where the graph was cut without a warning

--- starter
import torch

def loss_fn(w, b, x, y):
    length = w.norm().item()
    pred = (x @ (w / length) + b).exp()
    pred[pred > 10] = 10
    return ((pred - y) ** 2).mean()

--- solution
import torch

def loss_fn(w, b, x, y):
    length = w.norm()                       # stays in the graph
    pred = (x @ (w / length) + b).exp()
    pred = pred.clamp(max=10)               # a new tensor; exp keeps its saved output
    return ((pred - y) ** 2).mean()

--- tests
def _data():
    w = torch.tensor([1.5, -1., .5], requires_grad=True)
    b = torch.tensor(.8, requires_grad=True)
    return w, b, torch.randn(12, 3) * 2, torch.rand(12) * 3

def _numeric(w, b, x, y):
    f = lambda w: ref.loss_fn(w, b.detach().double(), x.double(), y.double())
    w = w.detach().double(); g = torch.zeros(3).double()
    for i in range(3):
        e = torch.zeros(3).double(); e[i] = 1e-5
        g[i] = (f(w + e) - f(w - e)) / 2e-5
    return g

def test_value():
    w, b, x, y = _data()
    p = (x @ (w / w.norm()) + b).exp().clamp(max=10)
    close(loss_fn(w, b, x, y), ((p - y) ** 2).mean(), msg='loss')

def test_backward_runs():
    w, b, x, y = _data()
    loss_fn(w, b, x, y).backward()
    true(b.grad is not None, 'b has no gradient.', 'grad')

def test_gradient_of_w():
    w, b, x, y = _data()
    loss_fn(w, b, x, y).backward()
    true(torch.allclose(w.grad.double(), _numeric(w, b, x, y), rtol=1e-3, atol=1e-3),
         'The gradient of w disagrees with finite differences. Some path from w to the loss is missing from the graph.', 'grad')

def hidden_scale_does_not_matter():
    # the prediction depends only on the direction of w, so the gradient has no part along w
    w, b, x, y = _data()
    loss_fn(w, b, x, y).backward()
    true(abs((w.grad @ w.detach()).item()) < 1e-3, 'The gradient points partly along w, although the length of w has no effect on the loss.', 'grad')

--- hints
- `exp` saves its *output* for the backward pass, since the slope of $e^x$ is $e^x$. What happens to that output in the next line?
- `.item()` returns a Python number. A Python number has no history.
- Use `w.norm()` without `.item()`, and `pred = pred.clamp(max=10)`.

--- why
$L$ depends on $w$ along two paths: through the numerator and through $\|w\|$. With `.item()` the second path is gone and

$$\frac{\partial}{\partial w}\frac{w}{\|w\|} = \frac{1}{\|w\|}\left(I - \frac{w w^{\top}}{\|w\|^2}\right)$$

loses its second term. The gradient then has a part along $w$, and the length of $w$ drifts for no reason.

--- walkthrough
Every tensor carries a version counter. An in-place edit increases it. When `backward` finds a saved tensor with a newer version than it stored, it stops instead of using wrong numbers. So the loud bug is PyTorch protecting you. The silent one cannot be detected, because cutting the graph is sometimes exactly what you want.

--- mistakes
- [grad] Silencing the error with `pred = pred.clone()` after `exp`. That works, but `clamp` says what you mean.
- [grad] `float(x)`, `.item()`, `.tolist()`, `.numpy()` and `torch.tensor(x)` all cut the graph.

--- further
- Find three operations that save their output and three that save their input. Which of them tolerate an in-place edit of the result?

--- wrong grad
import torch
def loss_fn(w, b, x, y):
    pred = (x @ (w / w.norm().item()) + b).exp()
    return ((pred.clamp(max=10) - y) ** 2).mean()

=== problem graph-leak
title: Memory that grows with every step
node: trade.torch
also: descend.torch
stage: debug
load: 2/1
minutes: 7
tags: grad perf

--- brief
Training works, but memory use climbs a little with each step until the process is killed after an hour.

`train(model, x, y, steps, lr)` returns `(smooth, history)`:

- `smooth`: an exponential average of the loss, `0.9 * smooth + 0.1 * loss`, starting from the first loss,
- `history`: a list with the loss of each step.

Repair the leak. Both results must be plain Python floats and must keep their values.

--- goals
- Recognise when a Python variable keeps a whole graph alive
- Know where to leave the graph

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

def train(model, x, y, steps=20, lr=0.1):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    smooth, history = None, []
    for _ in range(steps):
        loss = F.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward(retain_graph=True)     # "fixes" an error that came up earlier
        opt.step()
        smooth = loss if smooth is None else 0.9 * smooth + 0.1 * loss
        history.append(loss)
    return smooth, history

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

def train(model, x, y, steps=20, lr=0.1):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    smooth, history = None, []
    for _ in range(steps):
        loss = F.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()                      # frees the saved activations
        opt.step()
        value = loss.item()                  # a number, without a history
        smooth = value if smooth is None else 0.9 * smooth + 0.1 * value
        history.append(value)
    return smooth, history

--- tests
def _run(steps=8):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 1))
    return m, torch.randn(16, 3), torch.randn(16, 1), steps

def test_plain_floats():
    s, h = train(*_run())
    true(type(s) is float, 'smooth is a %s. As a tensor it links to the graphs of all previous steps.' % type(s).__name__, 'grad')
    true(all(type(v) is float for v in h), 'history holds tensors. Each one keeps the graph of its step alive.', 'grad')

def test_values():
    _, h = train(*_run())
    w = torch.nn.functional.mse_loss
    m, x, y, _ = _run()
    close(h[0], w(m(x), y), msg='first loss')
    eq(len(h), 8, 'number of losses')

def hidden_no_graph_survives():
    import gc, weakref
    m, x, y, _ = _run()
    seen = []
    hook = m[1].register_forward_hook(lambda mod, i, o: seen.append(weakref.ref(o)))
    out = train(m, x, y, 6)
    hook.remove(); gc.collect()
    alive = sum(r() is not None for r in seen)
    true(alive == 0, '%d of 6 activation tensors are still in memory after training.' % alive, 'grad')

def hidden_average():
    s, h = train(*_run())
    want = h[0]
    for v in h[1:]:
        want = .9 * want + .1 * v
    close(s, want, msg='smooth')

--- hints
- What does `smooth` point to after step 2? Follow its `grad_fn` backwards.
- `loss.item()` copies the number out of the graph.
- `retain_graph=True` is almost never needed in a training loop. Remove it.

--- why
A tensor with a `grad_fn` keeps its graph alive, and the graph keeps every saved activation. The average

$$s_t = 0.9\,s_{t-1} + 0.1\,L_t$$

links step $t$ to all earlier steps, so memory grows linearly with time.

--- walkthrough
Without `retain_graph=True`, `backward()` frees the saved activations of its own step, and the leak shrinks to the graph nodes themselves. It is still a leak. Leaving the graph with `.item()` removes both. On a GPU, `.item()` waits for the device, so log every few steps or collect `loss.detach()` instead.

--- mistakes
- [grad] `retain_graph=True` as a cure for "backward through the graph a second time". That error usually means that a tensor from an earlier step is still part of the loss.

--- wrong grad
import torch
import torch.nn as nn
import torch.nn.functional as F
def train(model, x, y, steps=20, lr=0.1):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    s, h = None, []
    for _ in range(steps):
        loss = F.mse_loss(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        s = loss if s is None else .9 * s + .1 * loss
        h.append(loss.item())
    return s.item(), [torch.tensor(v) for v in h]

=== problem activation-memory
title: Weigh the hidden activations
node: trade.torch
also: measure.torch trade.train
stage: torch
load: 3/3
minutes: 18
tags: view logic api

--- brief
Between forward and backward, autograd keeps tensors alive. Measure how many bytes that is.

`saved_bytes(model, x)` runs `model(x)` once and returns an int. Count for each submodule:

- `nn.Linear` and `nn.LayerNorm`: the **input**,
- `nn.ReLU`, `nn.Tanh`, `nn.Sigmoid`: the **output**.

A tensor that is needed twice is stored once, so count it once. The output of a ReLU, for example, is also the input of the next linear layer. All other modules count nothing.

Do not count parameters. Leave no hooks on the model.

--- goals
- Watch a forward pass from outside with hooks
- Tell "the same memory" from "a tensor of equal size"

--- starter
import torch
import torch.nn as nn

KEEPS_INPUT = (nn.Linear, nn.LayerNorm)
KEEPS_OUTPUT = (nn.ReLU, nn.Tanh, nn.Sigmoid)

def saved_bytes(model, x):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

KEEPS_INPUT = (nn.Linear, nn.LayerNorm)
KEEPS_OUTPUT = (nn.ReLU, nn.Tanh, nn.Sigmoid)

def saved_bytes(model, x):
    kept = {}                                        # address -> tensor

    def hook(module, inputs, output):
        t = inputs[0] if isinstance(module, KEEPS_INPUT) else output
        kept[t.data_ptr()] = t                       # holding t also keeps its address in use

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, KEEPS_INPUT + KEEPS_OUTPUT)]
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in handles:
            h.remove()
    return sum(t.numel() * t.element_size() for t in kept.values())

--- tests
def test_one_layer():
    eq(saved_bytes(nn.Linear(10, 5), torch.randn(32, 10)), 32 * 10 * 4, 'one linear layer keeps its input')

def test_shared_tensor_counts_once():
    net = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))
    eq(saved_bytes(net, torch.randn(32, 10)), 32 * (10 + 20) * 4, 'the ReLU output is also the input of the second layer')

def hidden_deep():
    net = nn.Sequential(*[m for _ in range(6) for m in (nn.Linear(16, 16), nn.Tanh())])
    eq(saved_bytes(net, torch.randn(8, 16)), 8 * 16 * 7 * 4, 'six layers: the input and six activations')

def hidden_dtype():
    eq(saved_bytes(nn.Linear(4, 4).double(), torch.randn(2, 4).double()), 2 * 4 * 8, 'float64 takes 8 bytes')

def hidden_nested_module():
    class Two(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(6, 6), nn.Linear(6, 6)
        def forward(self, x):
            return self.a(x) + self.b(x)
    eq(saved_bytes(Two(), torch.randn(3, 6)), 3 * 6 * 4, 'two layers reading the same input')

def hidden_no_hooks_left():
    net = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
    saved_bytes(net, torch.randn(2, 4))
    true(not any(m._forward_hooks for m in net.modules()), 'A hook is still registered. Call handle.remove().', 'api')

--- hints
- `module.register_forward_hook(fn)` calls `fn(module, inputs, output)` after each forward. `inputs` is a tuple.
- Two tensors share memory when `t.data_ptr()` is equal. Use it as a dictionary key.
- Store the tensor itself in the dictionary. If you keep only the address, PyTorch frees the tensor and gives the same address to a later one.

--- why
The gradient of a linear layer's weight is $\bar y^{\top}x$, so $x$ has to survive until the backward pass. The slope of tanh is $1 - y^2$, so the output is enough. For a network of $L$ layers the kept activations take

$$\text{bytes} \approx L\cdot \ax{B}\cdot\ax{C}\cdot 4$$

This grows with the batch. The weights do not.

--- walkthrough
The trap is address reuse. Under `no_grad` a tensor is freed as soon as nobody needs it, and the allocator hands the same address to the next tensor. A set of addresses would then count six different activations as two. Holding references prevents that, which is exactly what autograd does.

--- mistakes
- [view] Storing `data_ptr()` alone.
- [api] Leaving the hooks in place, so that the next call counts twice.

--- faster
Newer PyTorch can observe the real thing with `torch.autograd.graph.saved_tensors_hooks`, and on a GPU `torch.cuda.max_memory_allocated()` measures the peak.

--- further
- Compare the result with the size of the weights for batch sizes 1, 32 and 1024. When do activations take over?

--- wrong logic
import torch
import torch.nn as nn
KI = (nn.Linear, nn.LayerNorm); KO = (nn.ReLU, nn.Tanh, nn.Sigmoid)
def saved_bytes(model, x):
    total = [0]
    def hook(m, i, o):
        t = i[0] if isinstance(m, KI) else o
        total[0] += t.numel() * t.element_size()
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, KI + KO)]
    model(x)
    for h in hs: h.remove()
    return total[0]
