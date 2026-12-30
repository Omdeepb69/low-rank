=== problem ema-for-sampling
title: Sample from the average, not the last step
node: average.gen
also: average.math
stage: component
load: 2/2
minutes: 14
tags: grad logic api

--- brief
Generative models are trained with one set of weights and sampled with another: a running average.

`EMA(model, decay=0.999)`

- `self.shadow`: a dict from name to tensor. It starts as a copy of every entry of `model.state_dict()`.
- `update(model)`: count the calls in `self.n`, starting at 1 for the first. With $d = \min\!\left(\text{decay}, \frac{1+n}{10+n}\right)$ set each **floating-point** entry to $d \cdot \text{shadow} + (1-d)\cdot\text{value}$. Entries of other types (counters) are copied.
- `use(model)`: a context manager. Inside, `model` runs with the averaged weights. After it, also after an error, the original weights are back.

The shadow must never require grad or share memory with the model.

--- goals
- Average a model while it trains
- Swap weights safely for evaluation

--- starter
import torch
import torch.nn as nn
from contextlib import contextmanager

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay, self.n = decay, 0
        self.shadow = None

    def update(self, model):
        raise NotImplementedError

    @contextmanager
    def use(self, model):
        raise NotImplementedError
        yield model

--- solution
import torch
import torch.nn as nn
from contextlib import contextmanager

class EMA:
    def __init__(self, model, decay=0.999):
        self.decay, self.n = decay, 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].lerp_(v, 1 - d)
            else:
                self.shadow[k].copy_(v)

    @contextmanager
    def use(self, model):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield model
        finally:
            model.load_state_dict(backup)

--- tests
def _fill(m, value):
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(value)

def test_first_update():
    m = nn.Linear(2, 2); _fill(m, 0.)
    e = EMA(m, 0.999)
    _fill(m, 1.)
    e.update(m)
    close(e.shadow['weight'], torch.full((2, 2), 1 - 2 / 11), msg='after one update, d = 2/11')

def test_long_run_uses_decay():
    m = nn.Linear(1, 1); _fill(m, 0.)
    e = EMA(m, 0.5)
    e.n = 100000
    _fill(m, 1.)
    e.update(m); e.update(m)
    close(e.shadow['bias'], torch.tensor([.75]), msg='two updates with decay 0.5')

def test_swap_and_restore():
    m = nn.Linear(2, 2); _fill(m, 1.)
    e = EMA(m); _fill(m, 5.)
    with e.use(m):
        close(m.weight, torch.ones(2, 2), msg='inside: averaged weights')
    close(m.weight, torch.full((2, 2), 5.), msg='outside: training weights')

def hidden_shadow_is_independent():
    m = nn.Linear(2, 2); _fill(m, 1.)
    e = EMA(m); _fill(m, 5.)
    close(e.shadow['weight'], torch.ones(2, 2), msg='the shadow changed together with the model, so it shares memory')
    true(not any(v.requires_grad for v in e.shadow.values()), 'The shadow requires grad.', 'grad')
    with e.use(m):
        _fill(m, 9.)
    close(e.shadow['weight'], torch.ones(2, 2), msg='writing to the model inside use() changed the shadow')

def hidden_buffers():
    m = nn.BatchNorm1d(3)
    e = EMA(m)
    for _ in range(4):
        m(torch.randn(8, 3) + 5)
        e.update(m)
    eq(int(e.shadow['num_batches_tracked']), 4, 'integer counter')
    true(e.shadow['running_mean'].abs().sum() > 0, 'Batch-norm statistics are buffers. They must be averaged too.', 'logic')

def hidden_restores_after_an_error():
    m = nn.Linear(1, 1); _fill(m, 1.)
    e = EMA(m); _fill(m, 5.)
    try:
        with e.use(m):
            raise RuntimeError('sampling failed')
    except RuntimeError:
        pass
    close(m.weight, torch.full((1, 1), 5.), msg='weights after an error inside use()')

--- hints
- `state_dict()` returns tensors that **share memory** with the model. A copy needs `.detach().clone()`.
- `shadow.lerp_(value, 1 - d)` computes `d * shadow + (1 - d) * value` in place. `v.is_floating_point()` separates weights from counters.
- `try: yield model` and `finally: model.load_state_dict(backup)`. The `finally` part runs even after an error.

--- why
A decay of $d$ averages over about $1/(1-d)$ recent steps: 1000 for 0.999. Late in training SGD circles around a good point, and the average sits closer to the centre than any single step. In diffusion the loss hardly shows the difference, and the samples clearly do.

The ramp $\frac{1+n}{10+n}$ lets the average forget the random initial weights quickly.

--- walkthrough
The average does not influence training at all. It is written and never read by the optimiser. `load_state_dict` copies values into the existing parameters, so the optimiser's references stay valid after the swap.

--- mistakes
- [grad] Updating without `no_grad`, so the shadow drags a growing graph along.
- [logic] Averaging `parameters()` only. Buffers then keep their first values.
- [api] Assigning `param.data = shadow` in the swap, which ties the two together.

--- further
- Keep two averages, 0.99 and 0.9999. Which one is better early, and which late?

--- wrong logic
import torch
import torch.nn as nn
from contextlib import contextmanager
class EMA:
    def __init__(self, model, decay=0.999):
        self.decay, self.n = decay, 0
        self.shadow = {k: v.detach() for k, v in model.state_dict().items()}
    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            self.shadow[k] = d * self.shadow[k] + (1 - d) * v
    @contextmanager
    def use(self, model):
        model.load_state_dict(self.shadow)
        yield model

=== problem masked-convolution
title: A convolution that cannot see the future
node: next.gen
also: share.vision next.seq
stage: component
load: 3/2
minutes: 14
tags: mask index

--- brief
PixelCNN generates an image pixel by pixel in reading order. A pixel may depend only on the rows above it and on pixels to its left.

- `causal_mask(k, kind)`: `k` is odd. Return a $(k, k)$ float tensor with 1 where the kernel may look. All rows above the centre are open, and so is the part of the centre row left of the centre. The centre itself is closed for `kind='A'` (first layer) and open for `kind='B'` (later layers).
- `MaskedConv2d(C, D, k, kind)`: a subclass of `nn.Conv2d` with same padding, whose weights are multiplied by the mask in **every** forward pass. The mask is a buffer called `mask`.
- `sees_future(net, h, w)`: return `True` if any output pixel of `net` (which maps $(1, 1, h, w)$ to $(1, \ax{C}, h, w)$) depends on itself or on a later pixel. Test the output at the centre with autograd.

--- goals
- Bring the causal mask from sequences to images
- Test a promise about information flow

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

def causal_mask(k, kind):
    raise NotImplementedError

class MaskedConv2d(nn.Conv2d):
    def __init__(self, C, D, k, kind):
        super().__init__(C, D, k, padding=k // 2)

    def forward(self, x):
        raise NotImplementedError

def sees_future(net, h, w):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

def causal_mask(k, kind):
    m = torch.ones(k * k)
    centre = k * k // 2
    m[centre + (kind == 'B'):] = 0                 # reading order: everything from here on is the future
    return m.view(k, k)

class MaskedConv2d(nn.Conv2d):
    def __init__(self, C, D, k, kind):
        super().__init__(C, D, k, padding=k // 2)
        self.register_buffer('mask', causal_mask(k, kind))

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, padding=self.padding)

def sees_future(net, h, w):
    x = torch.randn(1, 1, h, w, requires_grad=True)
    y = net(x)[0, :, h // 2, w // 2].pow(2).sum()
    g, = torch.autograd.grad(y, x)
    at = (h // 2) * w + w // 2
    return bool((g.flatten()[at:] != 0).any())

--- tests
def test_masks():
    close(causal_mask(3, 'A'), torch.tensor([[1., 1., 1.], [1., 0., 0.], [0., 0., 0.]]), msg='kind A')
    close(causal_mask(3, 'B'), torch.tensor([[1., 1., 1.], [1., 1., 0.], [0., 0., 0.]]), msg='kind B')

def test_stack_is_causal():
    net = nn.Sequential(MaskedConv2d(1, 8, 5, 'A'), nn.ReLU(), MaskedConv2d(8, 4, 3, 'B'))
    x = torch.randn(1, 1, 7, 7)
    y = x.clone(); y[0, 0, 3, 3:] += 9; y[0, 0, 4:] += 9
    a, b = net(x)[0, :, 3, 3], net(y)[0, :, 3, 3]
    true(torch.allclose(a, b, atol=1e-5), 'Changing pixel (3, 3) and everything after it changed the output at (3, 3).', 'mask')

def test_detector():
    true(sees_future(nn.Conv2d(1, 2, 3, padding=1), 7, 7) is True, 'A plain convolution sees the future.', 'logic')
    true(sees_future(MaskedConv2d(1, 2, 3, 'B'), 7, 7) is True, 'Kind B alone sees the pixel it should predict.', 'logic')
    true(sees_future(MaskedConv2d(1, 2, 3, 'A'), 7, 7) is False, 'Kind A sees only the past.', 'logic')

def hidden_mask_holds_during_training():
    m = MaskedConv2d(1, 2, 3, 'A')
    opt = torch.optim.SGD(m.parameters(), lr=1.0, momentum=0.9)
    for _ in range(3):
        opt.zero_grad(); m(torch.randn(2, 1, 6, 6)).pow(2).mean().backward(); opt.step()
        with torch.no_grad():
            m.weight.add_(0.1)
    true(not sees_future(m, 7, 7), 'After an update the kernel sees the future. Apply the mask in forward, not only once in the constructor.', 'mask')

def hidden_uses_the_past():
    x = torch.randn(1, 1, 7, 7, requires_grad=True)
    MaskedConv2d(1, 1, 5, 'A')(x)[0, 0, 3, 3].backward()
    eq(int((x.grad != 0).sum()), 12, 'number of past pixels a 5 x 5 kernel uses')

--- hints
- Read the kernel in reading order as a flat list of $k^2$ entries. The centre has index `k * k // 2`.
- Zero the flat list from the centre on (kind A) or from the entry after it (kind B), then view it as $(k, k)$.
- `F.conv2d(x, self.weight * self.mask, ...)` broadcasts the mask over both channel axes, and masked weights get no gradient.

--- why
$$p(x) = \prod_{i=1}^{hw} p(x_i \mid x_{<i})$$

This is the language-modelling factorisation with pixels in reading order. Only the first layer sees raw pixels, so only there the centre must be hidden. In deeper layers the centre holds features that already depend on the past alone.

--- walkthrough
Masking the weight instead of the output works for any batch size and keeps training parallel: one forward pass predicts all pixels. Sampling remains sequential, with one pass per pixel.

--- mistakes
- [mask] Using kind B in the first layer. The model copies the pixel, and the loss goes to zero.
- [mask] Masking the weight only once. Weight decay and momentum can move it later.

--- further
- Stacks of these masks have a blind spot: some past pixels to the upper right are never seen. Find them with the gradient.

--- wrong mask
import torch
import torch.nn as nn
import torch.nn.functional as F
def causal_mask(k, kind):
    m = torch.ones(k * k); m[k * k // 2 + (kind == 'B'):] = 0
    return m.view(k, k)
class MaskedConv2d(nn.Conv2d):
    def __init__(self, C, D, k, kind):
        super().__init__(C, D, k, padding=k // 2)
        self.register_buffer('mask', causal_mask(k, kind))
        self.weight.data *= self.mask
def sees_future(net, h, w):
    x = torch.randn(1, 1, h, w, requires_grad=True)
    g, = torch.autograd.grad(net(x)[0, :, h // 2, w // 2].pow(2).sum(), x)
    return bool((g.flatten()[(h // 2) * w + w // 2:] != 0).any())

=== problem vector-quantiser
title: Turn features into tokens, and pretend it is smooth
node: next.gen
also: embed.gen chain.torch
stage: scratch
load: 4/3
minutes: 22
tags: grad shape index

--- brief
`Quantiser(V, C, beta=0.25)` holds a codebook `self.codes`, an `nn.Embedding(V, C)`.

`forward(z)` takes $(\ax{B}, \ax{T}, \ax{C})$ and returns `(q, ids, loss)`:

- `ids` $(\ax{B}, \ax{T})$: index of the closest code by squared distance. No loops, and do not build a $(\ax{B}, \ax{T}, \ax{V}, \ax{C})$ tensor.
- `q` $(\ax{B}, \ax{T}, \ax{C})$: the chosen codes. **Straight-through**: backward, the gradient of `q` goes to `z` unchanged, as if `q = z`. No gradient of `q` reaches the codebook.
- `loss`: a scalar, using means over all entries. `sg` stops the gradient:

$$\lVert \mathrm{sg}(z) - e \rVert^2 + \beta\,\lVert z - \mathrm{sg}(e) \rVert^2$$

`usage(ids, V)`: return $\exp$ of the entropy of the code frequencies, the effective number of codes in use, as a float.

--- goals
- Pass a gradient through an argmin that has none
- Give each term of a loss to exactly one owner

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class Quantiser(nn.Module):
    def __init__(self, V, C, beta=0.25):
        super().__init__()
        self.codes, self.beta = nn.Embedding(V, C), beta

    def forward(self, z):
        raise NotImplementedError

def usage(ids, V):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class Quantiser(nn.Module):
    def __init__(self, V, C, beta=0.25):
        super().__init__()
        self.codes, self.beta = nn.Embedding(V, C), beta

    def forward(self, z):
        E = self.codes.weight                                              # (V, C)
        dist = z.pow(2).sum(-1, keepdim=True) - 2 * z @ E.T + E.pow(2).sum(-1)   # (B, T, V)
        ids = dist.argmin(-1)
        e = self.codes(ids)                                                # (B, T, C)
        loss = F.mse_loss(e, z.detach()) + self.beta * F.mse_loss(z, e.detach())
        q = z + (e - z).detach()                                           # value e, slope of z
        return q, ids, loss

def usage(ids, V):
    p = torch.bincount(ids.flatten(), minlength=V).float() / ids.numel()
    p = p[p > 0]
    return float((-(p * p.log()).sum()).exp())

--- tests
def _q():
    m = Quantiser(4, 2)
    with torch.no_grad():
        m.codes.weight.copy_(torch.tensor([[0., 0.], [1., 0.], [0., 1.], [5., 5.]]))
    return m

def test_nearest_code():
    q, ids, _ = _q()(torch.tensor([[[.9, .1], [.1, .2], [3., 4.]]]))
    close(ids, torch.tensor([[1, 0, 3]]), msg='ids')
    close(q, torch.tensor([[[1., 0.], [0., 0.], [5., 5.]]]), msg='quantised vectors')

def test_straight_through():
    m = _q()
    z = torch.randn(2, 3, 2, requires_grad=True)
    w = torch.randn(2, 3, 2)
    (m(z)[0] * w).sum().backward()
    true(z.grad is not None, 'No gradient reaches z. argmin blocks it, so build q as z plus a detached difference.', 'grad')
    close(z.grad, w, msg='gradient at z')
    true(m.codes.weight.grad is None or m.codes.weight.grad.abs().sum() == 0, 'The codebook receives gradient from q. Only the loss term should train it.', 'grad')

def test_loss_owners():
    m = _q()
    z = torch.tensor([[[.8, 0.]]], requires_grad=True)
    _, _, loss = m(z)
    loss.backward()
    close(loss, (0.04 + 0.25 * 0.04) / 2, msg='loss')
    close(z.grad, torch.tensor([[[-.05, 0.]]]), msg='the encoder feels only the beta term')
    close(m.codes.weight.grad[1], torch.tensor([.2, 0.]), msg='the code feels only the first term')

def hidden_many_codes():
    m, z = Quantiser(64, 32), torch.randn(4, 50, 32)
    ids = m(z)[1]
    shape(ids, (4, 50), 'ids')
    close(ids, torch.cdist(z.reshape(-1, 32), m.codes.weight).argmin(-1).view(4, 50), msg='ids against cdist')

def hidden_usage():
    close(usage(torch.tensor([[0, 1], [2, 3]]), 8), 4.0, msg='four codes, equally often')
    close(usage(torch.zeros(3, 3).long(), 8), 1.0, msg='a collapsed codebook')

--- hints
- $\lVert z - e\rVert^2 = \lVert z\rVert^2 - 2 z\cdot e + \lVert e\rVert^2$. Each term is cheap for all pairs.
- You want a tensor whose **value** is $e$ and whose **derivative** with respect to $z$ is 1. Add something to $z$ that has the right value and no gradient.
- `q = z + (e - z).detach()`. The first loss term uses `z.detach()`, the second `e.detach()`.

--- why
The argmin is piecewise constant, so its true gradient is 0 almost everywhere. Straight-through replaces it by the identity. That is a biased guess, and a good one as long as $z$ and $e$ are close, which is precisely what the $\beta$ term ensures.

--- walkthrough
Codes are pulled towards the features that chose them, like the means in k-means. Features are pulled gently towards their code, so they do not run away. The decoder's error reaches the encoder through `q`, past the codebook.

--- mistakes
- [grad] Returning `e` directly. The encoder then learns only from the $\beta$ term and never from the reconstruction.
- [sign] `z.detach() + (e - z)`: right value, wrong gradients.
- [concept] Ignoring `usage`. Codebooks often collapse to a few codes while the loss still looks fine.

--- further
- Replace the first loss term by a running average of the features assigned to each code. It is more stable, and it is the average you know from optimisers.

--- wrong grad
import torch
import torch.nn as nn
import torch.nn.functional as F
class Quantiser(nn.Module):
    def __init__(self, V, C, beta=0.25):
        super().__init__()
        self.codes, self.beta = nn.Embedding(V, C), beta
    def forward(self, z):
        ids = torch.cdist(z.reshape(-1, z.size(-1)), self.codes.weight).argmin(-1).view(z.shape[:2])
        e = self.codes(ids)
        return e, ids, F.mse_loss(e, z.detach()) + self.beta * F.mse_loss(z, e.detach())
def usage(ids, V):
    p = torch.bincount(ids.flatten(), minlength=V).float() / ids.numel()
    p = p[p > 0]
    return float((-(p * p.log()).sum()).exp())

=== problem ddim-skip
title: Fifty steps instead of a thousand
node: noise.research
also: noise.gen
stage: component
load: 3/2
minutes: 16
tags: math index logic

--- brief
DDIM removes the randomness, and then steps may be long.

- `ddim_step(xt, eps, a_now, a_next)`: `a_now` and `a_next` are values of $\bar\alpha$ (floats). First recover the clean estimate, then noise it to the new level with the **same** $\epsilon$:

$$\hat{x}_0 = \frac{x_t - \sqrt{1-a}\,\epsilon}{\sqrt{a}}, \qquad x' = \sqrt{a'}\,\hat{x}_0 + \sqrt{1-a'}\,\epsilon$$

- `timesteps(N, S)`: `S` evenly spaced integer times from `N - 1` down to 0, both included, as a list. Use `torch.linspace` and `.round()`. `S >= 2`.
- `ddim_sample(model, x, abar, S)`: visit those times. Call `model(x, t)` with `t` an int64 tensor $(\ax{B},)$. After the last time go to $\bar\alpha = 1$. No gradients and no randomness.

--- goals
- See sampling as following a path that is fixed by the starting noise
- Skip steps correctly

--- starter
import torch

def ddim_step(xt, eps, a_now, a_next):
    raise NotImplementedError

def timesteps(N, S):
    raise NotImplementedError

def ddim_sample(model, x, abar, S):
    raise NotImplementedError

--- solution
import torch

def ddim_step(xt, eps, a_now, a_next):
    x0 = (xt - (1 - a_now) ** 0.5 * eps) / a_now ** 0.5
    return a_next ** 0.5 * x0 + (1 - a_next) ** 0.5 * eps

def timesteps(N, S):
    return torch.linspace(N - 1, 0, S).round().long().tolist()

@torch.no_grad()
def ddim_sample(model, x, abar, S):
    ts = timesteps(len(abar), S)
    for i, t in enumerate(ts):
        eps = model(x, torch.full((len(x),), t, dtype=torch.long))
        a_next = float(abar[ts[i + 1]]) if i + 1 < S else 1.0
        x = ddim_step(x, eps, float(abar[t]), a_next)
    return x

--- tests
_abar = (1 - torch.linspace(1e-4, 0.02, 1000)).cumprod(0)

def _oracle(mean, std):
    def model(x, t):
        a = _abar[t][:, None]
        return (1 - a).sqrt() * (x - a.sqrt() * mean) / (a * std ** 2 + 1 - a)
    return model

def test_step_with_the_true_noise():
    x0, eps = torch.randn(4, 3), torch.randn(4, 3)
    xt = .5 ** .5 * x0 + .5 ** .5 * eps
    close(ddim_step(xt, eps, .5, .9), .9 ** .5 * x0 + .1 ** .5 * eps, msg='from abar 0.5 to 0.9')
    close(ddim_step(xt, eps, .5, 1.), x0, msg='all the way to clean data')

def test_timesteps():
    eq(timesteps(1000, 5), [999, 749, 500, 250, 0], 'five of a thousand')
    eq(timesteps(4, 4), [3, 2, 1, 0], 'all of them')

def test_deterministic():
    x = torch.randn(5, 2)
    f = _oracle(1., .5)
    true(torch.equal(ddim_sample(f, x, _abar, 10), ddim_sample(f, x, _abar, 10)), 'Two runs from the same noise differ.', 'logic')

def hidden_few_steps_keep_the_distribution():
    x = torch.randn(4000, 1)
    y = ddim_sample(_oracle(3., .5), x, _abar, 50)
    close(y.mean(), 3., tol=0.02, msg='mean after 50 steps')
    close(y.std(), .5, tol=0.06, msg='standard deviation after 50 steps')

def hidden_values():
    x = torch.randn(3, 2)
    close(ddim_sample(_oracle(1., .3), x, _abar, 7), ref.ddim_sample(_oracle(1., .3), x, _abar, 7), msg='7 steps')

--- hints
- Use the forward formula twice: once solved for $x_0$, once as it stands, at the new level.
- The step needs the **next visited** time, not `t - 1`.
- After the last visited time the target is $\bar\alpha = 1$: no noise at all.

--- why
Any process with the same noise level at each time was trained by the same loss, so the network does not care which one you sample with. DDIM picks the deterministic one. As the steps shrink it becomes an ordinary differential equation, and samplers are then numerical solvers.

--- walkthrough
The $\epsilon$ in the second term is the predicted noise, not fresh noise. This makes the map from starting noise to image a fixed function, so you can interpolate in noise space and get smooth changes in the image.

--- mistakes
- [index] Jumping by `t - 1` while the times skip. The sample keeps more noise than the network is told.
- [logic] Drawing new noise in the second term.

--- further
- Compare 5, 10, 50 and 1000 steps with the same starting noise. When does the picture stop changing?

--- wrong logic
import torch
def ddim_step(xt, eps, a_now, a_next):
    x0 = (xt - (1 - a_now) ** 0.5 * eps) / a_now ** 0.5
    return a_next ** 0.5 * x0 + (1 - a_next) ** 0.5 * eps
def timesteps(N, S): return torch.linspace(N - 1, 0, S).round().long().tolist()
@torch.no_grad()
def ddim_sample(model, x, abar, S):
    for t in timesteps(len(abar), S):
        eps = model(x, torch.full((len(x),), t).long())
        x = ddim_step(x, eps, float(abar[t]), float(abar[t - 1]) if t > 0 else 1.0)
    return x

=== problem flow-matching
title: Regress a velocity, then follow it
node: noise.research
also: noise.gen descend.torch
stage: scratch
load: 3/3
minutes: 20
tags: sign math shape
paper: paper-flow-matching

--- brief
Draw a straight line from noise $x_0$ (time 0) to data $x_1$ (time 1): $x_t = (1-t)\,x_0 + t\,x_1$. Its velocity is constant.

- `fm_loss(model, x1, x0, t)`: `x0`, `x1` are $(\ax{B}, \ax{C})$, `t` is $(\ax{B},)$ in $[0, 1]$. Mean squared error between `model(x_t, t)` and the velocity.
- `euler(model, x, steps)`: integrate from $t = 0$ to 1 with equal steps, using the velocity at the **start** of each step.
- `midpoint(model, x, steps)`: take half an Euler step, read the velocity there, and use it for the whole step from the original point.

The samplers call `model(x, t)` with `t` a float tensor $(\ax{B},)$ and compute no gradients.

--- goals
- Replace the noise schedule by a straight line
- Trade network calls against accuracy

--- starter
import torch
import torch.nn.functional as F

def fm_loss(model, x1, x0, t):
    raise NotImplementedError

def euler(model, x, steps):
    raise NotImplementedError

def midpoint(model, x, steps):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def fm_loss(model, x1, x0, t):
    s = t[:, None]
    xt = (1 - s) * x0 + s * x1
    return F.mse_loss(model(xt, t), x1 - x0)

@torch.no_grad()
def euler(model, x, steps):
    h = 1 / steps
    for i in range(steps):
        t = torch.full((len(x),), i * h)
        x = x + h * model(x, t)
    return x

@torch.no_grad()
def midpoint(model, x, steps):
    h = 1 / steps
    for i in range(steps):
        t = torch.full((len(x),), i * h)
        mid = x + 0.5 * h * model(x, t)
        x = x + h * model(mid, t + 0.5 * h)
    return x

--- tests
def _exact(mean, std):
    """The best possible velocity when the data is one Gaussian and x0 is standard normal."""
    def v(x, t):
        t = t[:, None]
        var = (1 - t) ** 2 + (t * std) ** 2
        gain = (t * std ** 2 - (1 - t)) / var
        return mean + gain * (x - t * mean)
    return v

def test_loss_target():
    x1, x0, t = torch.randn(5, 2), torch.randn(5, 2), torch.rand(5)
    true(fm_loss(lambda x, t: x0 - x1, x1, x0, t) > .1, 'The arrow points from noise to data: x1 - x0.', 'sign')
    close(fm_loss(lambda x, t: x1 - x0, x1, x0, t), 0., msg='a model that returns the velocity')

def test_model_input():
    seen = []
    x1, x0, t = torch.randn(3, 2), torch.randn(3, 2), torch.tensor([0., 1., .25])
    fm_loss(lambda x, t: (seen.append(x), x)[1], x1, x0, t)
    close(seen[0], torch.stack([x0[0], x1[1], .75 * x0[2] + .25 * x1[2]]), msg='points at t = 0, 1 and 0.25')

def test_constant_velocity_needs_one_step():
    x = torch.randn(4, 2)
    f = lambda x, t: torch.ones_like(x) * 2
    close(euler(f, x, 1), x + 2, msg='euler, one step')
    close(midpoint(f, x, 1), x + 2, msg='midpoint, one step')

def hidden_time_dependent_velocity():
    f = lambda x, t: t[:, None] * torch.ones_like(x)
    close(euler(f, torch.zeros(2, 1), 4), torch.full((2, 1), .375), msg='euler on v = t, 4 steps')
    close(midpoint(f, torch.zeros(2, 1), 4), torch.full((2, 1), .5), msg='midpoint on v = t is exact')

def hidden_reaches_the_data():
    x = torch.randn(4000, 1)
    y = midpoint(_exact(3., .5), x, 30)
    close(y.mean(), 3., tol=.02, msg='mean of the samples')
    close(y.std(), .5, tol=.05, msg='standard deviation of the samples')

def hidden_no_graph():
    w = torch.ones(1, requires_grad=True)
    true(not euler(lambda x, t: x * w, torch.randn(2, 1), 2).requires_grad, 'Sampling builds a graph. Use no_grad.', 'grad')

--- hints
- Differentiate $x_t = (1-t)x_0 + t x_1$ with respect to $t$.
- Euler: `x = x + h * model(x, t)` with `t = i * h`, so the last time you visit is `1 - h`, not 1.
- Midpoint calls the model twice per step: at `(x, t)`, then at `(x + h/2 * v, t + h/2)`.

--- why
The regression target $x_1 - x_0$ is random for a given $x_t$, because many lines cross there. The best prediction is their average:

$$v(x, t) = \mathbb{E}[\,x_1 - x_0 \mid x_t = x\,]$$

Following this average field moves the noise distribution exactly onto the data distribution. The single lines are straight, the paths of the averaged field in general are not, and so one Euler step is not enough.

--- walkthrough
Compared with diffusion, only the path and the target changed. The loss is still a mean squared error on a mixed input. Euler's error falls like $1/S$, the midpoint method's like $1/S^2$ at twice the calls per step.

--- mistakes
- [sign] Regressing $x_0 - x_1$. Sampling then runs away from the data.
- [math] Conventions differ: some papers put the data at time 0. Check before you mix code from two sources.

--- further
- Reflow: generate pairs (noise, sample) with the trained model and train again on them. The new paths are straighter. Why?

--- wrong sign
import torch
import torch.nn.functional as F
def fm_loss(model, x1, x0, t):
    s = t[:, None]
    return F.mse_loss(model((1 - s) * x0 + s * x1, t), x0 - x1)
@torch.no_grad()
def euler(model, x, steps):
    for i in range(steps):
        x = x + model(x, torch.full((len(x),), i / steps)) / steps
    return x
@torch.no_grad()
def midpoint(model, x, steps):
    h = 1 / steps
    for i in range(steps):
        t = torch.full((len(x),), i * h)
        x = x + h * model(x + .5 * h * model(x, t), t + .5 * h)
    return x
