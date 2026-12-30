=== problem conv-output-size
title: Predict the size before you run it
node: shape.vision
stage: component
load: 1/2
minutes: 7
tags: math index

--- brief
Most crashes in a vision model are size arithmetic. Write the two functions that prevent them. Use integers only.

- `out_size(n, k, s=1, p=0, d=1)`: the length of one spatial axis after a convolution or pooling layer with kernel `k`, stride `s`, padding `p` on **both** sides and dilation `d`.

$$n' = \left\lfloor \frac{n + 2p - d(k-1) - 1}{s} \right\rfloor + 1$$

- `trace(h, w, layers)`: `layers` is a list of `(k, s, p)` tuples. Return a list with the `(h, w)` tuple after every layer. Raise `ValueError` as soon as an axis would become smaller than 1.

--- goals
- Read a stack of layers as size arithmetic
- Fail early with a clear error instead of deep inside a model

--- starter
def out_size(n, k, s=1, p=0, d=1):
    raise NotImplementedError

def trace(h, w, layers):
    raise NotImplementedError

--- solution
def out_size(n, k, s=1, p=0, d=1):
    span = d * (k - 1) + 1            # pixels covered by one placement of the kernel
    return (n + 2 * p - span) // s + 1

def trace(h, w, layers):
    sizes = []
    for i, (k, s, p) in enumerate(layers):
        h, w = out_size(h, k, s, p), out_size(w, k, s, p)
        if h < 1 or w < 1:
            raise ValueError('layer %d: kernel %d does not fit the image' % (i, k))
        sizes.append((h, w))
    return sizes

--- tests
def test_known_layers():
    eq(out_size(32, 3), 30, 'no padding, kernel 3')
    eq(out_size(32, 3, p=1), 32, 'padding 1 keeps the size')
    eq(out_size(224, 7, s=2, p=3), 112, 'the first layer of ResNet')

def test_trace():
    eq(trace(28, 32, [(5, 1, 0), (2, 2, 0)]), [(24, 28), (12, 14)], 'conv 5, then pool 2')

def hidden_against_torch():
    import torch
    import torch.nn as nn
    for n in (7, 16, 33):
        for k in (1, 2, 3, 5):
            for s in (1, 2, 3):
                for p in (0, 1, 2):
                    for d in (1, 2):
                        if n + 2 * p < d * (k - 1) + 1:
                            continue
                        want = nn.Conv1d(1, 1, k, s, p, d)(torch.zeros(1, 1, n)).shape[-1]
                        eq(out_size(n, k, s, p, d), want, 'n=%d k=%d s=%d p=%d d=%d' % (n, k, s, p, d))

def hidden_too_small():
    raises(lambda: trace(8, 8, [(2, 2, 0), (2, 2, 0), (5, 1, 0)]), ValueError, 'A kernel of 5 cannot fit into a 2 x 2 map. Raise ValueError.')

--- hints
- Imagine the kernel at its first position. How many pixels does it cover when `d = 2` and `k = 3`? Five, not three.
- After the first position, each further output costs `s` more pixels. Count how many steps of `s` fit into what is left.
- `(n + 2*p - (d*(k-1) + 1)) // s + 1`. The `+ 1` is the first position.

--- why
A kernel with dilation $d$ spans $d(k-1)+1$ pixels. Place it at the left edge: that is one output. The free room is $n + 2p - \text{span}$, and every $s$ pixels of it give one more output. The floor means that a leftover strip at the right edge is ignored without warning.

--- walkthrough
Python's `//` rounds down, also for negative numbers, so an impossible kernel gives 0 or less and the check in `trace` catches it. Height and width never interact, so one function serves both.

--- mistakes
- [math] Adding `p` once instead of twice. PyTorch pads both sides.
- [math] Forgetting the final `+ 1`, the first position of the kernel.
- [math] Rounding with `/` and `round`. A half step is not a step.

--- further
- For which odd `k` does `p = (k - 1) // 2` keep the size at stride 1? What goes wrong for even `k`?
- Two different input sizes can give the same output size at stride 2. That is why `nn.ConvTranspose2d` needs `output_padding`.

--- wrong logic
def out_size(n, k, s=1, p=0, d=1):
    return (n + 2 * p - k) // s + 1

def trace(h, w, layers):
    sizes = []
    for k, s, p in layers:
        h, w = out_size(h, k, s, p), out_size(w, k, s, p)
        if h < 1 or w < 1:
            raise ValueError('too small')
        sizes.append((h, w))
    return sizes

=== problem conv2d-loops
title: Convolution, one position at a time
node: share.vision
also: shape.vision mix.vision
stage: scratch
load: 3/3
minutes: 18
tags: shape index math

--- brief
Implement what `nn.Conv2d` does, with loops over output positions only.

`conv2d(x, w, b=None, stride=1, padding=0)`

- `x`: $(\ax{B}, C_{in}, h, w)$ images.
- `w`: $(C_{out}, C_{in}, k_h, k_w)$ kernels.
- `b`: $(C_{out},)$ or `None`.
- Return $(\ax{B}, C_{out}, h', w')$.

$$y_{b,o,i,j} = \beta_o + \sum_{c,u,v} x_{b,c,\,si+u,\,sj+v}\; w_{o,c,u,v}$$

You may loop over `i` and `j`. Do not loop over batch, channels or kernel entries, and do not call a library convolution. Gradients must flow to `x`, `w` and `b`.

--- goals
- See a convolution as one matrix product per position
- Handle channels, stride and padding without special cases

--- starter
import torch

def conv2d(x, w, b=None, stride=1, padding=0):
    # 1. pad   2. size of the output   3. one contraction per position
    raise NotImplementedError

--- solution
import torch

def conv2d(x, w, b=None, stride=1, padding=0):
    B, C, h, wd = x.shape
    O, _, kh, kw = w.shape
    padded = x.new_zeros(B, C, h + 2 * padding, wd + 2 * padding)
    padded[:, :, padding:padding + h, padding:padding + wd] = x
    H = (h + 2 * padding - kh) // stride + 1
    W = (wd + 2 * padding - kw) // stride + 1
    rows = []
    for i in range(H):
        for j in range(W):
            r, c = i * stride, j * stride
            window = padded[:, :, r:r + kh, c:c + kw]                # (B, C, kh, kw)
            rows.append(torch.einsum('bcuv,ocuv->bo', window, w))    # (B, O)
    y = torch.stack(rows, dim=-1).view(B, O, H, W)
    return y if b is None else y + b.view(1, -1, 1, 1)

--- tests
def test_edge_detector_by_hand():
    x = torch.tensor([[0., 0., 1., 1.]]).expand(3, 4).view(1, 1, 3, 4)
    w = torch.tensor([[-1., 0., 1.]]).expand(3, 3).view(1, 1, 3, 3)
    close(conv2d(x, w), torch.tensor([[[[3., 3.]]]]), msg='a vertical edge')

def test_channels_and_bias():
    import torch.nn.functional as F
    x, w, b = torch.randn(2, 3, 6, 7), torch.randn(4, 3, 3, 3), torch.randn(4)
    close(conv2d(x, w, b), F.conv2d(x, w, b), msg='3 channels in, 4 out')

def hidden_stride_and_padding():
    import torch.nn.functional as F
    x, w = torch.randn(2, 2, 7, 9), torch.randn(3, 2, 3, 2)
    for s in (1, 2, 3):
        for p in (0, 1, 2):
            close(conv2d(x, w, None, s, p), F.conv2d(x, w, None, s, p), msg='stride %d, padding %d' % (s, p))

def hidden_gradients():
    import torch.nn.functional as F
    x = torch.randn(1, 2, 5, 5, requires_grad=True)
    w = torch.randn(2, 2, 3, 3, requires_grad=True)
    got = torch.autograd.grad(conv2d(x, w, None, 2, 1).pow(2).sum(), [x, w])
    want = torch.autograd.grad(F.conv2d(x, w, None, 2, 1).pow(2).sum(), [x, w])
    close(got[0], want[0], tol=1e-3, msg='gradient for x')
    close(got[1], want[1], tol=1e-3, msg='gradient for w')

def hidden_no_loop_over_batch_or_channels():
    n = ops(lambda: conv2d(torch.randn(16, 8, 5, 5), torch.randn(32, 8, 3, 3)))
    true(n < 800, 'This dispatched %d torch operations for 9 output positions. Loop over positions only.' % n, 'perf')

--- hints
- At one position you hold a window $(\ax{B}, C_{in}, k_h, k_w)$ and all kernels $(C_{out}, C_{in}, k_h, k_w)$. Which letters does the result keep?
- The contraction is `einsum('bcuv,ocuv->bo', window, w)`. Channel, row and column of the window are summed together.
- Collect the `(B, O)` results in a list, `torch.stack(..., dim=-1)`, then view as `(B, O, H, W)`. The loop order (rows outside, columns inside) makes that view correct.

--- why
The window and the kernel are flattened and multiplied: $\mathrm{window}\,(\ax{B}, C_{in}k_hk_w)$ times $\mathrm{kernels}\,(C_{in}k_hk_w, C_{out})$. So a convolution is one linear layer, applied at every position with the same weights. The name in signal processing is cross-correlation. A true convolution flips the kernel first, which makes no difference when the kernel is learned.

--- walkthrough
Writing `x` into a zero tensor is padding, and autograd tracks it as a copy. `H` and `W` come from the usual size formula. The bias is one number per output channel, so it needs the shape `(1, O, 1, 1)` to line up with axis 1 and not with the width.

--- mistakes
- [shape] Adding `b` without a view. `(O,)` lines up with the last axis, the width.
- [index] Using `i` instead of `i * stride` as the corner of the window.
- [math] Flipping the kernel. Deep-learning libraries do not.

--- faster
Collect all windows with `F.unfold` and do a single matrix product. That is the next problem.

--- further
- Add `groups`. Split the channels, call yourself, and concatenate.
- Count the multiplications for a $224\times224$ image, 64 kernels of size 3.

--- wrong shape
import torch
def conv2d(x, w, b=None, stride=1, padding=0):
    import torch.nn.functional as F
    y = F.conv2d(x, w, None, stride, padding)
    return y if b is None else y + b

--- wrong sign
import torch
def conv2d(x, w, b=None, stride=1, padding=0):
    import torch.nn.functional as F
    return F.conv2d(x, w.flip(-1, -2), b, stride, padding)

=== problem conv2d-unfold
title: Replace the position loop by one matmul
node: share.vision
also: mix.vision view.vision
stage: optimize
load: 3/2
minutes: 14
tags: perf shape view

--- brief
The starter is correct and far too slow: it dispatches several operations for **every** output pixel. Rewrite it so that the number of operations does not depend on the image size.

`conv2d(x, w, stride=1, padding=0)` with `x` $(\ax{B}, C_{in}, h, w)$ and `w` $(C_{out}, C_{in}, k_h, k_w)$.

Use `F.unfold(x, (kh, kw), padding=padding, stride=stride)`. It returns $(\ax{B},\; C_{in}k_hk_w,\; L)$: every window is one **column**, and there are $L = h'w'$ of them.

Do not call `F.conv2d`.

--- goals
- See that a convolution is a single matrix product on rearranged pixels
- Remove a loop by building all of its inputs at once

--- starter
import torch
import torch.nn.functional as F

def conv2d(x, w, stride=1, padding=0):
    B, C, h, wd = x.shape
    O, _, kh, kw = w.shape
    x = F.pad(x, (padding,) * 4)
    H = (h + 2 * padding - kh) // stride + 1
    W = (wd + 2 * padding - kw) // stride + 1
    y = torch.zeros(B, O, H, W)
    for i in range(H):
        for j in range(W):
            r, c = i * stride, j * stride
            window = x[:, :, r:r + kh, c:c + kw]
            y[:, :, i, j] = torch.einsum('bcuv,ocuv->bo', window, w)
    return y

--- solution
import torch
import torch.nn.functional as F

def conv2d(x, w, stride=1, padding=0):
    B, C, h, wd = x.shape
    O, _, kh, kw = w.shape
    H = (h + 2 * padding - kh) // stride + 1
    W = (wd + 2 * padding - kw) // stride + 1
    windows = F.unfold(x, (kh, kw), padding=padding, stride=stride)   # (B, C*kh*kw, L)
    y = w.reshape(O, -1) @ windows                                    # (O, D) @ (B, D, L) -> (B, O, L)
    return y.view(B, O, H, W)

--- tests
def test_same_answer():
    x, w = torch.randn(2, 3, 8, 6), torch.randn(4, 3, 3, 3)
    close(conv2d(x, w), F.conv2d(x, w))

def test_few_operations():
    x, w = torch.randn(1, 3, 24, 24), torch.randn(8, 3, 3, 3)
    n = ops(lambda: conv2d(x, w, padding=1))
    true(n < 60, 'Still %d operations for a 24 x 24 image. The count must not grow with the image.' % n, 'perf')

def hidden_stride_padding_and_rectangles():
    x, w = torch.randn(2, 3, 9, 7), torch.randn(5, 3, 3, 2)
    for s in (1, 2):
        for p in (0, 1):
            close(conv2d(x, w, s, p), F.conv2d(x, w, None, s, p), msg='stride %d, padding %d' % (s, p))

--- hints
- `unfold` puts each window into a column of length $D = C_{in}k_hk_w$. Which reshape of `w` gives rows of the same length, in the same order?
- `w.reshape(O, -1)` is $(C_{out}, D)$. Multiply it from the left with $(\ax{B}, D, L)$. The batch axis broadcasts.
- The result $(\ax{B}, C_{out}, L)$ only needs `view(B, O, H, W)`, because `unfold` walks along rows first.

--- why
$$y = \underbrace{W}_{(C_{out},\,D)}\;\underbrace{X_{\mathrm{win}}}_{(\ax{B},\,D,\,L)}$$

You trade memory for speed. Every pixel is copied up to $k_hk_w$ times, but the product becomes one call to a tuned matmul. Early Caffe worked exactly this way and called it im2col.

--- walkthrough
Both `unfold` and `w.reshape(O, -1)` order their entries as channel, row, column, so the vectors match entry by entry. The product keeps the $L$ positions as a batch of columns.

--- mistakes
- [shape] `windows @ w` without a transpose. The windows are columns here, not rows.
- [view] Viewing as `(B, H, W, O)`. The channel axis comes first in the product.
- [perf] Looping over the output channels. One matmul handles them all.

--- faster
Real libraries avoid the copy. They block the loops to fit caches, or use Winograd's trick for $3\times3$ kernels.

--- further
- Compare `lab.profile` for the loop, the unfold version and `F.conv2d`.
- How many bytes does `windows` need for a batch of 32 images of $3\times224\times224$ with $k = 3$?

--- wrong index
import torch
import torch.nn.functional as F

def conv2d(x, w, stride=1, padding=0):
    B, C, h, wd = x.shape
    O, _, kh, kw = w.shape
    H = (h + 2 * padding - kh) // stride + 1
    W = (wd + 2 * padding - kw) // stride + 1
    windows = F.unfold(x, (kh, kw), padding=padding, stride=stride)
    y = windows.transpose(1, 2) @ w.reshape(O, -1).T
    return y.reshape(B, O, H, W)

=== problem receptive-field
title: How far can one unit see?
node: place.vision
also: shape.vision
stage: component
load: 2/2
minutes: 12
tags: math concept

--- brief
`layers` is a list of `(k, s, d)`: kernel, stride and dilation of each layer, first layer first.

- `receptive(layers)` returns `(r, j)`. `r` is the number of input pixels, along one axis, that can influence one output unit. `j` is the **jump**: how many input pixels lie between two neighbouring output units.
- `layers_needed(target, k=3)` returns how many stride-1, dilation-1 layers of kernel `k` are needed until `r >= target`.
- `measure(net, n)` returns the receptive field of a real module, by experiment. `net` maps $(1, 1, n)$ to $(1, 1, m)$. Take the gradient of the **middle** output with respect to the input and count the inputs from the first to the last nonzero gradient.

--- goals
- Track how context grows through strides and dilations
- Check a formula with autograd instead of trusting it

--- starter
import torch

def receptive(layers):
    r, j = 1, 1
    raise NotImplementedError

def layers_needed(target, k=3):
    raise NotImplementedError

def measure(net, n):
    raise NotImplementedError

--- solution
import torch

def receptive(layers):
    r, j = 1, 1
    for k, s, d in layers:
        r += (k - 1) * d * j      # each extra tap reaches d*j input pixels further
        j *= s                    # later layers take larger steps
    return r, j

def layers_needed(target, k=3):
    return max(0, -(-(target - 1) // (k - 1)))

def measure(net, n):
    x = torch.randn(1, 1, n, requires_grad=True)
    y = net(x)
    g, = torch.autograd.grad(y[0, 0, y.shape[-1] // 2], x)
    at = g[0, 0].nonzero().flatten()
    return int(at[-1] - at[0]) + 1

--- tests
def test_small_stacks():
    eq(receptive([(3, 1, 1)]), (3, 1), 'one 3-wide kernel')
    eq(receptive([(3, 1, 1), (3, 1, 1)]), (5, 1), 'two in a row')
    eq(receptive([(3, 2, 1), (3, 1, 1)]), (7, 2), 'stride 2 first')

def test_dilation():
    eq(receptive([(3, 1, 1), (3, 1, 2), (3, 1, 4)]), (15, 1), 'dilations 1, 2, 4')

def test_measure():
    import torch.nn as nn
    net = nn.Sequential(nn.Conv1d(1, 1, 3), nn.Conv1d(1, 1, 5))
    eq(measure(net, 40), 7, 'a 3-wide and a 5-wide kernel')

def hidden_layers_needed():
    eq(layers_needed(224), 112, 'to see 224 pixels with kernel 3')
    eq(layers_needed(1), 0, 'a target of 1')
    eq(layers_needed(6), 3, 'a target of 6')
    eq(layers_needed(13, 7), 2, 'kernel 7')

def hidden_formula_matches_experiment():
    import torch.nn as nn
    spec = [(3, 2, 1), (3, 1, 2), (2, 2, 1), (3, 1, 1)]
    net = nn.Sequential(*[nn.Conv1d(1, 1, k, s, dilation=d) for k, s, d in spec])
    eq(receptive(spec)[0], measure(net, 90), 'the formula against autograd')

def hidden_stride_of_the_last_layer():
    eq(receptive([(2, 2, 1)]), (2, 2), 'its own stride must not widen a layer')

--- hints
- Start at the input with `r = 1` and `j = 1`. A kernel with `k` taps reaches `k - 1` steps further. How long is a step, in input pixels?
- A step in the current layer is `d * j` input pixels. Update `r` first. The stride changes `j` only for the layers after it.
- For `measure`: `torch.autograd.grad(y[0, 0, m // 2], x)` gives a gradient that is nonzero exactly where the input matters.

--- why
$$r_\ell = r_{\ell-1} + (k_\ell - 1)\,d_\ell\, j_{\ell-1}, \qquad j_\ell = j_{\ell-1}\, s_\ell$$

Without strides, context grows by a constant per layer, so seeing 224 pixels takes 112 layers of kernel 3. With strides or doubling dilations it grows exponentially. This is the real reason for downsampling.

--- walkthrough
The order of the two updates matters: a layer's own stride does not widen what *it* sees. `measure` uses random weights, so no gradient cancels exactly except with probability zero.

--- mistakes
- [math] Multiplying `j` before updating `r`, which counts the stride one layer too early.
- [math] Using `k` instead of `k - 1`. The first tap covers a pixel you already had.
- [concept] Believing the whole field matters equally. In trained networks most influence comes from the centre.

--- further
- Plot the size of the gradient, not only its support, for ten random layers. What shape do you see?
- Compute the field of a ResNet-50. It is larger than the 224-pixel image.

--- wrong logic
import torch

def receptive(layers):
    r, j = 1, 1
    for k, s, d in layers:
        j *= s
        r += (k - 1) * d * j
    return r, j

def layers_needed(target, k=3):
    return max(0, -(-(target - 1) // (k - 1)))

def measure(net, n):
    x = torch.randn(1, 1, n, requires_grad=True)
    y = net(x)
    g, = torch.autograd.grad(y[0, 0, y.shape[-1] // 2], x)
    at = g[0, 0].nonzero().flatten()
    return int(at[-1] - at[0]) + 1

=== problem max-pool-where
title: Max pooling that remembers where
node: place.vision
also: shape.vision view.vision
stage: complete
load: 2/2
minutes: 12
tags: shape view index

--- brief
Pooling throws position away. Segmentation networks want it back. Fill the gaps.

`max_pool(x, k)` splits each $(h, w)$ map into non-overlapping $k\times k$ cells. `h` and `w` are multiples of `k`. It returns

- `y`: $(\ax{B}, \ax{C}, h/k, w/k)$, the largest value of each cell.
- `idx`: the same shape, int64. The position of that value **in the flattened** $h\cdot w$ **map**, counted row by row.

`max_unpool(y, idx, h, w)` returns a $(\ax{B}, \ax{C}, h, w)$ map that is zero except at those positions.

--- goals
- Cut an image into cells with view and permute
- Turn a position inside a cell into a position in the image

--- starter
import torch

def max_pool(x, k):
    B, C, h, w = x.shape
    H, W = h // k, w // k
    cells = x.view(B, C, H, k, W, k)          # name these six axes before you go on
    cells = ...                               # (B, C, H, W, k*k), one row per cell
    y, best = cells.max(dim=-1)               # best: 0 .. k*k-1, position inside the cell
    row = ...                                 # row in the image, (B, C, H, W)
    col = ...                                 # column in the image
    return y, row * w + col

def max_unpool(y, idx, h, w):
    B, C = y.shape[:2]
    out = torch.zeros(B, C, h * w)
    ...                                       # write y at the positions idx
    return out.view(B, C, h, w)

--- solution
import torch

def max_pool(x, k):
    B, C, h, w = x.shape
    H, W = h // k, w // k
    cells = x.view(B, C, H, k, W, k)
    cells = cells.permute(0, 1, 2, 4, 3, 5).reshape(B, C, H, W, k * k)
    y, best = cells.max(dim=-1)
    row = torch.arange(H).view(H, 1) * k + best // k
    col = torch.arange(W).view(1, W) * k + best % k
    return y, row * w + col

def max_unpool(y, idx, h, w):
    B, C = y.shape[:2]
    out = torch.zeros(B, C, h * w)
    out.scatter_(2, idx.flatten(2), y.flatten(2))
    return out.view(B, C, h, w)

--- tests
def test_by_hand():
    x = torch.tensor([[1., 2., 0., 0.], [3., 0., 0., 9.]]).view(1, 1, 2, 4)
    y, idx = max_pool(x, 2)
    close(y, torch.tensor([[[[3., 9.]]]]), msg='values')
    close(idx, torch.tensor([[[[4, 7]]]]), msg='positions')

def test_against_torch():
    import torch.nn.functional as F
    x = torch.randn(2, 3, 6, 9)
    y, idx = max_pool(x, 3)
    a, b = F.max_pool2d(x, 3, return_indices=True)
    close(y, a, msg='values')
    close(idx, b, msg='positions')

def test_unpool():
    import torch.nn.functional as F
    x = torch.randn(2, 3, 4, 8)
    y, idx = F.max_pool2d(x, 2, return_indices=True)
    close(max_unpool(y, idx, 4, 8), F.max_unpool2d(y, idx, 2), msg='unpooled map')

def hidden_gradient_goes_to_the_winner():
    x = torch.randn(1, 1, 4, 4, requires_grad=True)
    max_pool(x, 2)[0].sum().backward()
    close(x.grad.sum(), 4., msg='sum of the gradient')
    close(x.grad.max(), 1., msg='gradient of a winner')

--- hints
- The six axes are batch, channel, cell row, row in cell, cell column, column in cell. Which two must become neighbours before you flatten?
- `permute(0, 1, 2, 4, 3, 5)`, then `reshape(B, C, H, W, k * k)`. Inside a cell, `best // k` is the row and `best % k` the column.
- Cell `i` starts at image row `i * k`. Use `torch.arange(H).view(H, 1) * k` so that it broadcasts. For unpooling use `out.scatter_(2, idx.flatten(2), y.flatten(2))`.

--- why
A flat index is $\text{row}\cdot w + \text{column}$. With cell size $k$: $\text{row} = ik + \lfloor b/k \rfloor$ and $\text{column} = jk + (b \bmod k)$.

Backward, the max is a switch. The winner receives the whole gradient and the others receive nothing, which is what unpooling writes down explicitly.

--- walkthrough
The view is safe because it only splits axes. The permute brings the two inner axes together, and then the memory is no longer in order, so `reshape` must copy. The two `arange` vectors broadcast along the cell rows and the cell columns.

--- mistakes
- [view] Flattening without the permute. The rows of different cells get mixed, and the shape still looks right.
- [index] Multiplying the row by `h`. The step from one row to the next is the width.

--- further
- Handle overlapping windows with `F.unfold`.
- Modern networks downsample with a strided convolution instead. What does pooling have that it lacks?

--- wrong logic
import torch

def max_pool(x, k):
    B, C, h, w = x.shape
    H, W = h // k, w // k
    cells = x.reshape(B, C, H, W, k * k)
    y, best = cells.max(dim=-1)
    row = torch.arange(H).view(H, 1) * k + best // k
    col = torch.arange(W).view(1, W) * k + best % k
    return y, row * w + col

def max_unpool(y, idx, h, w):
    B, C = y.shape[:2]
    out = torch.zeros(B, C, h * w)
    out.scatter_(2, idx.flatten(2), y.flatten(2))
    return out.view(B, C, h, w)

=== problem depthwise-separable
title: Split space from channels
node: mix.vision
also: share.vision
stage: component
load: 2/2
minutes: 12
tags: api math shape

--- brief
A normal convolution mixes neighbours and channels in one step. MobileNet does it in two.

- `Separable(C, D, k=3, stride=1)`: a module with a depthwise convolution `self.space` ($k\times k$, one filter per channel, "same" padding for odd `k`, the stride goes here) followed by a pointwise convolution `self.mix` ($1\times1$, from `C` to `D`). No biases, no activation.
- `cost(C, D, k, h, w, separable)`: return `(weights, macs)`, integers without bias, for an output map of size $h\times w$ at stride 1. One MAC is one multiplication plus one addition.

--- goals
- Use `groups` with intent
- Know where the weights and the multiplications of a CNN live

--- starter
import torch
import torch.nn as nn

class Separable(nn.Module):
    def __init__(self, C, D, k=3, stride=1):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError

def cost(C, D, k, h, w, separable):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class Separable(nn.Module):
    def __init__(self, C, D, k=3, stride=1):
        super().__init__()
        self.space = nn.Conv2d(C, C, k, stride, padding=k // 2, groups=C, bias=False)
        self.mix = nn.Conv2d(C, D, 1, bias=False)

    def forward(self, x):
        return self.mix(self.space(x))

def cost(C, D, k, h, w, separable):
    weights = C * k * k + C * D if separable else C * D * k * k
    return weights, weights * h * w

--- tests
def test_shapes():
    shape(Separable(8, 16)(torch.randn(2, 8, 10, 12)), (2, 16, 10, 12), 'stride 1')
    shape(Separable(8, 16, k=5, stride=2)(torch.randn(2, 8, 10, 12)), (2, 16, 5, 6), 'stride 2')

def test_weights_match_the_count():
    m = Separable(8, 16)
    n = sum(p.numel() for p in m.parameters())
    eq(cost(8, 16, 3, 1, 1, True)[0], 200, 'weights for C=8, D=16, k=3')
    eq(n, 200, 'weights in your module')

def test_macs():
    eq(cost(4, 4, 3, 10, 10, False), (144, 14400), 'a normal convolution')

def hidden_space_does_not_mix_channels():
    m = Separable(4, 4)
    x = torch.zeros(1, 4, 7, 7)
    x[0, 2] = torch.randn(7, 7)
    y = m.space(x)
    true(y[0, [0, 1, 3]].abs().sum() == 0, 'Channel 2 leaked into other channels. Set groups to the number of channels.', 'math')

def hidden_mix_does_not_move():
    m = Separable(4, 4)
    x = torch.zeros(1, 4, 7, 7)
    x[0, :, 3, 3] = 1.
    y = m.mix(x).abs().sum(1)[0]
    eq(int((y > 0).sum()), 1, 'pixels reached by the pointwise layer')

--- hints
- `groups=g` splits the channels into `g` sets that never see each other. What is the largest useful `g`?
- With `groups=C` the kernel tensor has shape `(C, 1, k, k)`: one filter for each channel, `C * k * k` weights.
- Every weight is used once per output position, so MACs are weights times `h * w`, in both designs.

--- why
$$\frac{Ck^2 + CD}{CDk^2} = \frac{1}{D} + \frac{1}{k^2}$$

For $k = 3$ and hundreds of channels the ratio is close to $1/9$. Nearly all of what remains is in the $1\times1$ layer, so mixing channels is the expensive part. Mixing space is almost free, and that is why ConvNeXt can afford $7\times7$ kernels.

--- walkthrough
A pointwise convolution is `nn.Linear(C, D)` applied at each pixel. The composition can only represent kernels of the form $w_{ocuv} = p_{oc}\, s_{cuv}$, so you give up some freedom and buy speed.

--- mistakes
- [api] Leaving out `groups`. The shapes stay the same and the savings are gone.
- [math] Counting the kernel once for every pair of channels in the depthwise part.

--- further
- On a GPU a separable layer is often slower than its MAC count suggests. Depthwise layers wait for memory, not for arithmetic.
- Put an activation between the two layers. Does it help on the digits?

--- wrong logic
import torch
import torch.nn as nn

class Separable(nn.Module):
    def __init__(self, C, D, k=3, stride=1):
        super().__init__()
        self.space = nn.Conv2d(C, C, k, stride, padding=k // 2, bias=False)
        self.mix = nn.Conv2d(C, D, 1, bias=False)
    def forward(self, x):
        return self.mix(self.space(x))

def cost(C, D, k, h, w, separable):
    weights = C * k * k + C * D if separable else C * D * k * k
    return weights, weights * h * w
