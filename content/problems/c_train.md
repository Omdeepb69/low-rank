=== problem sgd-with-momentum
title: Give the step a memory
node: average.train
also: average.math descend.torch
stage: scratch
load: 2/2
minutes: 12
tags: math grad logic

--- brief
Write the class `SGD(params, lr, momentum=0.0, weight_decay=0.0)` with the methods `step()` and `zero_grad()`. It must give exactly the same updates as `torch.optim.SGD`.

For each parameter $p$ with gradient $g$:

$$g \leftarrow g + \lambda p, \qquad v \leftarrow \mu v + g, \qquad p \leftarrow p - \eta v$$

- $\eta$ is `lr`, $\mu$ is `momentum`, $\lambda$ is `weight_decay`. The buffer $v$ starts at zero.
- `params` may be a generator. Parameters without a gradient are skipped.
- Do not modify `p.grad` in `step()`.
- `zero_grad()` sets every gradient to `None`.

--- goals
- Keep one piece of state per parameter
- Update leaves in place without recording the update

--- starter
import torch

class SGD:
    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError

    def zero_grad(self):
        raise NotImplementedError

--- solution
import torch

class SGD:
    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0):
        self.params = list(params)                 # a generator can be read only once
        self.lr, self.momentum, self.weight_decay = lr, momentum, weight_decay
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self):
        for p, v in zip(self.params, self.v):
            if p.grad is None:
                continue
            g = p.grad + self.weight_decay * p     # a new tensor, p.grad stays clean
            v.mul_(self.momentum).add_(g)
            p.sub_(self.lr * v)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

--- tests
import torch.nn as nn

def _race(steps=6, **kw):
    a = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
    import copy
    b = copy.deepcopy(a)
    x, y = torch.randn(32, 4), torch.randn(32, 1)
    oa, ob = SGD(a.parameters(), **kw), torch.optim.SGD(b.parameters(), **kw)
    for _ in range(steps):
        for m, o in ((a, oa), (b, ob)):
            o.zero_grad()
            ((m(x) - y) ** 2).mean().backward()
            o.step()
    return torch.cat([p.detach().reshape(-1) for p in a.parameters()]), torch.cat([p.detach().reshape(-1) for p in b.parameters()])

def test_plain():
    close(*_race(lr=.1), msg='without momentum')

def test_first_step_has_full_size():
    p = torch.ones(1, requires_grad=True)
    p.sum().backward()
    SGD([p], lr=.1, momentum=.9).step()
    true(abs(p.item() - .9) < 1e-6, 'With gradient 1 and lr 0.1 the first step should move p from 1 to 0.9, you got %.3f. The buffer starts at 0 and the new gradient enters in full.' % p.item(), 'math')

def test_momentum():
    close(*_race(lr=.05, momentum=.9), msg='momentum 0.9, six steps')

def test_weight_decay():
    close(*_race(lr=.05, momentum=.9, weight_decay=.1), msg='with weight decay')

def hidden_skips_missing_gradients():
    p, q = torch.ones(2, requires_grad=True), torch.ones(2, requires_grad=True)
    o = SGD([p, q], lr=.1, weight_decay=.5)
    p.sum().backward(); o.step()
    close(q, torch.ones(2), msg='a parameter without a gradient must not move')

def hidden_grad_is_not_changed():
    p = torch.ones(3, requires_grad=True)
    (p * 2).sum().backward()
    SGD([p], lr=.1, momentum=.9, weight_decay=.5).step()
    true(torch.equal(p.grad, torch.full((3,), 2.)), 'step() changed p.grad.', 'grad')

def hidden_still_a_leaf():
    p = torch.ones(3, requires_grad=True)
    (p * 2).sum().backward()
    SGD([p], lr=.1).step()
    true(p.is_leaf and p.requires_grad, 'The parameter lost its leaf status. Update it in place under no_grad.', 'grad')

--- hints
- Store `list(params)` and one zero tensor per parameter.
- `@torch.no_grad()` on `step` allows in-place changes to leaves.
- `v.mul_(mu).add_(g)`, then `p.sub_(lr * v)`. Build `g` as a new tensor so that `p.grad` stays as it is.

--- why
With a constant gradient $g$ the buffer converges to a geometric sum:

$$v = g\,(1 + \mu + \mu^2 + \dots) = \frac{g}{1-\mu}$$

So $\mu = 0.9$ makes the steady step ten times larger. If you switch momentum on, lower the learning rate accordingly. Directions whose sign keeps changing cancel out in the sum instead.

--- walkthrough
This is an exponential average without the factor $(1-\mu)$ in front of the new gradient. PyTorch and most papers on vision use this form. Adam uses the form with the factor. Keep the difference in mind when you carry a learning rate from one to the other.

--- mistakes
- [math] Writing `v = mu * v + (1 - mu) * g`. The steps are then ten times smaller than in PyTorch for $\mu = 0.9$.
- [grad] `p = p - lr * v` creates a new tensor and leaves the model unchanged.
- [api] Not turning the generator into a list. The second pass over it finds nothing.

--- faster
Production optimisers apply one operation to the whole list of tensors at once, to start fewer kernels.

--- further
- Add Nesterov momentum: step along $g + \mu v$ instead of $v$.

--- wrong math
import torch
class SGD:
    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0):
        self.p = list(params); self.lr, self.m, self.wd = lr, momentum, weight_decay
        self.v = [torch.zeros_like(p) for p in self.p]
    @torch.no_grad()
    def step(self):
        for p, v in zip(self.p, self.v):
            if p.grad is None: continue
            v.mul_(self.m).add_(p.grad + self.wd * p, alpha=1 - self.m); p.sub_(self.lr * v)
    def zero_grad(self):
        for p in self.p: p.grad = None

=== problem warmup-then-cosine
title: Warm up, then cool down
node: descend.train
stage: component
load: 2/1
minutes: 8
tags: math index

--- brief
Write `lr_at(step, total, warmup, peak, floor=0.0)`. It returns the learning rate as a float for update number `step`, counted from 0 to `total - 1`.

- **Warmup**, for `step < warmup`: rise in a straight line. The first update uses `peak / warmup`, and update number `warmup - 1` uses exactly `peak`.
- **Cosine**, for `step >= warmup`: fall from `peak` towards `floor` along half a cosine wave. The very last update, `total - 1`, uses exactly `floor`. Update `warmup` is the first one below the peak.
- `warmup = 0` is allowed. Then update 0 already lies on the cosine, one step below the peak.

Then write `make_scheduler(opt, total, warmup, floor_ratio)` with `torch.optim.lr_scheduler.LambdaLR`. The peak is the learning rate already stored in the optimiser, and the floor is `floor_ratio` times the peak.

--- goals
- Get the end points exactly right
- Know that LambdaLR wants a factor and not a rate

--- starter
import math
import torch

def lr_at(step, total, warmup, peak, floor=0.0):
    raise NotImplementedError

def make_scheduler(opt, total, warmup, floor_ratio=0.0):
    raise NotImplementedError

--- solution
import math
import torch

def lr_at(step, total, warmup, peak, floor=0.0):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup + 1) / max(1, total - warmup)        # reaches 1 at the last update
    progress = min(1.0, progress)
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * progress))

def make_scheduler(opt, total, warmup, floor_ratio=0.0):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, warmup, 1.0, floor_ratio))

--- tests
def test_warmup():
    close([lr_at(s, 100, 4, 1.0) for s in range(4)], [.25, .5, .75, 1.], msg='first four updates')

def test_end_points():
    close(lr_at(99, 100, 10, 3e-3, 1e-4), 1e-4, tol=1e-9, msg='the last update')
    true(lr_at(10, 100, 10, 1.0) < 1.0, 'Update number warmup should already lie below the peak.', 'index')

def test_middle():
    # 90 cooling updates; after 45 of them the cosine is half way down
    close(lr_at(54, 100, 10, 1.0, 0.2), 0.6, msg='half way down')

def hidden_scheduler():
    p = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([p], lr=0.5)
    sched = make_scheduler(opt, 20, 5, 0.1)
    used = []
    for _ in range(20):
        used.append(opt.param_groups[0]['lr'])
        opt.step(); sched.step()
    close(used, [lr_at(s, 20, 5, 0.5, 0.05) for s in range(20)], msg='rates used by the optimiser')

def hidden_no_warmup():
    close(lr_at(0, 10, 0, 1.0), 0.5 * (1 + math.cos(math.pi / 10)), msg='warmup = 0')

def hidden_never_rises_again():
    v = [lr_at(s, 60, 10, 1.0) for s in range(80)]
    true(all(a >= b - 1e-9 for a, b in zip(v[10:], v[11:])), 'The rate rises again after the end. Clamp the progress at 1.', 'math')

--- hints
- Count cooling updates: there are `total - warmup` of them, and the last one must have progress exactly 1.
- Half a cosine wave from 1 to 0 is $\frac12(1 + \cos(\pi t))$ for $t$ from 0 to 1.
- LambdaLR multiplies the initial rate by what your function returns. Call `lr_at` with `peak=1.0`.

--- why
$$\eta(t) = \eta_{min} + (\eta_{max} - \eta_{min})\,\tfrac12\,(1 + \cos \pi t)$$

Warmup protects the first steps, when Adam's averages are built from few samples and the network's curvature is often at its highest. Cooling down removes the noise that a constant rate leaves behind: near a minimum, the size of the random walk is proportional to $\eta$.

--- walkthrough
Off-by-one errors in schedules rarely crash. They show up as a first step of size 0, or as a last step that never reaches the floor. Fix the end points in words first, then derive the fraction.

--- mistakes
- [math] `step / warmup`, which wastes the first update with a rate of 0.
- [index] Letting the cosine start at `t = 0`, so that the peak is used twice.
- [api] Returning a rate from the lambda. The optimiser then uses rate times rate.

--- faster
`OneCycleLR` offers a similar shape. For large models a hand-written function is more common, because it depends only on the step number and is easy to resume.

--- wrong math
import math
import torch
def lr_at(step, total, warmup, peak, floor=0.0):
    if step < warmup: return peak * (step + 1) / warmup
    t = (step - warmup + 1) / max(1, total - warmup)
    return floor + (peak - floor) * .5 * (1 + math.cos(math.pi * t))
def make_scheduler(opt, total, warmup, floor_ratio=0.0):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, warmup, 1.0, floor_ratio))

=== problem one-norm-five-names
title: Five normalisations, one function
node: scale.train
also: shape.torch
stage: component
load: 2/2
minutes: 12
tags: shape math

--- brief
Batch, layer, instance, group and RMS normalisation do the same thing to different sets of numbers. Write `normalize(x, kind, groups=1, eps=1e-5)` for `x` of shape $(\ax{B}, \ax{C}, \ax{T})$. Return the same shape, without learned scale or shift.

Which numbers share one mean and one variance:

- `'batch'`: each channel, over all examples and positions,
- `'instance'`: each channel of each example, over positions,
- `'layer'`: each example, over all channels and positions,
- `'group'`: like `'layer'`, but separately for each of `groups` equal blocks of neighbouring channels,
- `'rms'`: each position of each example, over channels. **No mean is subtracted.** Divide by $\sqrt{\mathrm{mean}(x^2) + \varepsilon}$.

The first four return $(x - \mu)/\sqrt{\sigma^2 + \varepsilon}$ with the variance divided by $n$, not $n - 1$.

--- goals
- Reduce five names to one question: which axes?
- Use `keepdim` so that broadcasting does the rest

--- starter
import torch

def normalize(x, kind, groups=1, eps=1e-5):
    raise NotImplementedError

--- solution
import torch

def _standard(x, axes, eps):
    mean = x.mean(axes, keepdim=True)
    var = x.var(axes, unbiased=False, keepdim=True)
    return (x - mean) / (var + eps).sqrt()

def normalize(x, kind, groups=1, eps=1e-5):
    B, C, T = x.shape
    if kind == 'rms':
        return x / (x.pow(2).mean(1, keepdim=True) + eps).sqrt()
    if kind == 'group':
        blocks = x.reshape(B, groups, C // groups, T)       # neighbours stay together
        return _standard(blocks, (2, 3), eps).reshape(B, C, T)
    axes = {'batch': (0, 2), 'instance': (2,), 'layer': (1, 2)}[kind]
    return _standard(x, axes, eps)

--- tests
import torch.nn.functional as TF

def _x():
    return torch.randn(4, 6, 5) * 3 + 2

def test_batch():
    x = _x()
    close(normalize(x, 'batch'), TF.batch_norm(x, None, None, training=True), tol=1e-3, msg='batch')

def test_layer():
    x = _x()
    close(normalize(x, 'layer'), TF.layer_norm(x, (6, 5)), tol=1e-3, msg='layer')

def test_instance():
    x = _x()
    close(normalize(x, 'instance'), TF.instance_norm(x), tol=1e-3, msg='instance')

def test_group():
    x = _x()
    close(normalize(x, 'group', groups=3), TF.group_norm(x, 3), tol=1e-3, msg='group with 3 groups')

def test_rms():
    x = _x()
    close(normalize(x, 'rms'), x / x.pow(2).mean(1, keepdim=True).add(1e-5).sqrt(), msg='rms')

def hidden_group_extremes():
    x = _x()
    close(normalize(x, 'group', groups=1), normalize(x, 'layer'), msg='one group is layer norm')
    close(normalize(x, 'group', groups=6), normalize(x, 'instance'), msg='one group per channel is instance norm')

def hidden_only_batch_mixes_examples():
    x = _x(); y = x.clone(); y[1:] += torch.randn(3, 6, 5) * 9
    for k in ('instance', 'layer', 'group', 'rms'):
        close(normalize(x, k, 2)[0], normalize(y, k, 2)[0], msg=k + ': example 0 must not depend on the other examples')
    true((normalize(x, 'batch')[0] - normalize(y, 'batch')[0]).abs().max() > .1, 'batch: example 0 should depend on the other examples.')

--- hints
- "Which numbers share a mean" are exactly the axes you reduce over. Everything else is kept.
- For batch norm the statistics have shape `(1, C, 1)`. Which axes were reduced?
- For groups, reshape to `(B, groups, C // groups, T)`, normalise over the last two axes, and reshape back.

--- why
$$\hat x = \frac{x - \mu_S}{\sqrt{\sigma_S^2 + \varepsilon}}$$

Only the set $S$ differs. If $S$ contains the batch axis, the output for one example depends on the others, so training and inference must behave differently. If it does not, the layer works the same for any batch size, even for one.

--- walkthrough
In this problem `'layer'` pools over channels *and* positions, as `F.layer_norm(x, (C, T))` does. Transformers normalise each position separately, over the feature axis only. That is the axis choice of `'rms'` here. When a paper says "layer norm", check which axes it means.

--- mistakes
- [shape] Leaving out `keepdim=True`. Shapes `(B, C)` and `(B, C, T)` do not broadcast, or do so wrongly.
- [math] Using the default `var`, which divides by $n - 1$.

--- faster
RMS norm skips the mean and the subtraction. In large language models that costs no quality, and it saves a pass over memory.

--- further
- Give each variant its learned scale and shift. What shape do they have in each case?

--- wrong math
import torch
def normalize(x, kind, groups=1, eps=1e-5):
    B, C, T = x.shape
    if kind == 'rms': return x / (x.pow(2).mean(1, keepdim=True) + eps).sqrt()
    y = x.reshape(B, groups, -1, T) if kind == 'group' else x
    ax = {'batch': (0, 2), 'instance': (2,), 'layer': (1, 2), 'group': (2, 3)}[kind]
    return ((y - y.mean(ax, keepdim=True)) / (y.var(ax, keepdim=True) + eps).sqrt()).reshape(B, C, T)

=== problem signal-and-noise
title: How big should the batch be?
node: sample.train
also: sample.math hold.math
stage: component
load: 3/2
minutes: 14
tags: math concept

--- brief
You have the gradients of $n$ single examples as a matrix `G` of shape `(n, P)`. The gradient of a batch is the mean of $\ax{B}$ random rows.

- `signal_noise(G)`: return two floats.
  - `noise`: the total variance of a single-example gradient: the sum over all $P$ entries of the unbiased variance (divide by $n - 1$).
  - `signal`: the squared length of the *true* mean gradient. The squared length of the sample mean is too large by `noise / n` on average, so subtract that. Never return less than 0.
  - Return `(signal, noise)`.
- `batch_error(noise, B)`: the expected squared distance between a batch gradient and the true mean gradient.
- `critical_batch(signal, noise)`: the smallest integer batch size at which this error is no larger than the signal.

--- goals
- Predict gradient noise for any batch size from one measurement
- See where larger batches stop helping

--- starter
import math
import torch

def signal_noise(G):
    raise NotImplementedError

def batch_error(noise, B):
    raise NotImplementedError

def critical_batch(signal, noise):
    raise NotImplementedError

--- solution
import math
import torch

def signal_noise(G):
    n = len(G)
    noise = G.var(0, unbiased=True).sum().item()
    signal = G.mean(0).pow(2).sum().item() - noise / n
    return max(0.0, signal), noise

def batch_error(noise, B):
    return noise / B                     # the variance of a mean of B independent terms

def critical_batch(signal, noise):
    return max(1, math.ceil(noise / signal))

--- tests
def _G(n=400, P=30, s=3.):
    mu = torch.randn(P) * .5
    return mu, mu + s * torch.randn(n, P)

def test_noise():
    _, G = _G()
    close(signal_noise(G)[1], ((G - G.mean(0)) ** 2).sum() / 399, tol=1e-3, msg='noise')

def test_batch_error_matches_an_experiment():
    _, G = _G(4000)
    _, noise = signal_noise(G)
    seen = torch.stack([(G[torch.randint(4000, (50,))].mean(0) - G.mean(0)).pow(2).sum() for _ in range(400)]).mean().item()
    got = batch_error(noise, 50)
    true(abs(got / seen - 1) < .1, 'For batches of 50 your formula says %.3f, the experiment says %.3f.' % (got, seen), 'math')

def test_critical_batch():
    eq(critical_batch(2.0, 100.0), 50, 'signal 2, noise 100')
    eq(critical_batch(3.0, 100.0), 34, 'signal 3, noise 100: rounded up')

def hidden_signal_is_unbiased():
    # small samples, many repetitions: the average estimate should hit the true value
    mu = torch.ones(10) * .5
    est = [signal_noise(mu + torch.randn(20, 10) * 2)[0] for _ in range(600)]
    m = sum(est) / len(est)
    true(abs(m - 2.5) < .35, 'The true signal is 2.5, your estimate is %.2f on average. Averaging noise leaves noise / n in the squared length.' % m, 'math')

def hidden_never_negative():
    true(min(signal_noise(torch.randn(8, 50))[0] for _ in range(20)) >= 0, 'signal is a squared length and cannot be negative.', 'math')

def hidden_at_least_one():
    eq(critical_batch(100.0, 1.0), 1, 'hardly any noise')

--- hints
- `G.var(0)` gives one variance per parameter. Add them up.
- The mean of $\ax{B}$ independent terms has $1/\ax{B}$ of the variance of one term.
- The sample mean is $\mu + e$ with $\mathbb{E}\|e\|^2 = \text{noise}/n$, so its squared length is $\|\mu\|^2 + \text{noise}/n$ on average.

--- why
$$\mathbb{E}\,\|g_B - \mu\|^2 = \frac{\mathrm{tr}\,\Sigma}{\ax{B}}$$

Doubling the batch halves the error in square and shrinks the error itself by only $\sqrt 2$. Below the critical size $\mathrm{tr}\,\Sigma/\|\mu\|^2$, noise dominates and a larger batch pays off almost fully. Above it, the gradient is already accurate and you mostly pay for repeats.

--- walkthrough
The critical size grows during training, because the signal shrinks while the noise stays. That is one reason why large batches help more at the end than at the start, and why cooling the learning rate has a similar effect to raising the batch size.

--- mistakes
- [math] Dividing by $\sqrt{\ax{B}}$. That is the standard deviation, not the variance.
- [concept] Reading $\|\bar g\|^2$ as the signal. With few examples most of it can be noise.

--- further
- Measure the critical batch size for the digits network at step 10 and at step 500.

--- wrong math
import math
import torch
def signal_noise(G):
    return G.mean(0).pow(2).sum().item(), G.var(0).sum().item()
def batch_error(noise, B): return noise / B ** .5
def critical_batch(signal, noise): return max(1, math.ceil(noise / signal))

=== problem clip-by-global-norm
title: Shorten the step, keep the direction
node: chain.train
also: slope.torch
stage: component
load: 2/2
minutes: 8
tags: math grad numerics

--- brief
Write `clip_(params, max_norm)`, which limits the length of the whole gradient, seen as one long vector across all parameters.

- Compute the Euclidean norm over **all** gradients together.
- If it is larger than `max_norm`, scale every gradient **in place** by the same factor, so that the total norm becomes `max_norm`. Otherwise leave the gradients exactly as they are.
- If the norm is `nan` or infinite, set every gradient to zero in place, so that the step does no harm.
- Return the norm from before clipping as a float.
- `params` may be a generator, and some parameters may have no gradient. If none has one, return `0.0`.

Do not use `torch.nn.utils`.

--- goals
- Treat all gradients as one vector
- Decide what should happen when a gradient is broken

--- starter
import torch

def clip_(params, max_norm):
    raise NotImplementedError

--- solution
import math
import torch

@torch.no_grad()
def clip_(params, max_norm):
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    total = torch.stack([g.norm() for g in grads]).norm().item()   # norm of norms = norm of everything
    if not math.isfinite(total):
        for g in grads:
            g.zero_()
    elif total > max_norm:
        for g in grads:
            g.mul_(max_norm / total)
    return total

--- tests
def _params(*grads):
    out = []
    for g in grads:
        p = torch.zeros_like(g, requires_grad=True); p.grad = g.clone(); out.append(p)
    return out

def test_three_four_five():
    ps = _params(torch.tensor([3.]), torch.tensor([[4.]]))
    close(clip_(ps, 1.0), 5.0, msg='norm before clipping')
    close(torch.stack([p.grad.reshape(()) for p in ps]), torch.tensor([.6, .8]), msg='gradients 3 and 4 clipped to length 1')

def test_small_gradients_stay():
    ps = _params(torch.tensor([.3]), torch.tensor([.4]))
    clip_(ps, 1.0)
    close(ps[0].grad, torch.tensor([.3]), msg='a gradient below the limit')

def test_direction_is_kept():
    g = [torch.randn(4, 3) * 10, torch.randn(5)]
    ps = _params(*g); clip_(ps, 2.0)
    a, b = torch.cat([x.reshape(-1) for x in g]), torch.cat([p.grad.reshape(-1) for p in ps])
    true(torch.cosine_similarity(a, b, dim=0) > .9999, 'The direction of the gradient changed. Use one common factor for all parameters.', 'math')

def hidden_matches_torch():
    g = [torch.randn(4, 3), torch.randn(5), torch.randn(2, 2, 2)]
    a, b = _params(*g), _params(*g)
    n, m = clip_(a, .7), torch.nn.utils.clip_grad_norm_(b, .7)
    close(n, m, msg='returned norm')
    for p, q in zip(a, b):
        close(p.grad, q.grad, msg='gradients')

def hidden_generator_and_missing():
    ps = _params(torch.tensor([6., 8.])) + [torch.zeros(3, requires_grad=True)]
    close(clip_((p for p in ps), 5.), 10., msg='a generator, with one parameter that has no gradient')
    close(ps[0].grad, torch.tensor([3., 4.]), msg='gradient')
    eq(clip_([torch.zeros(3, requires_grad=True)], 1.), 0.0, 'no gradients at all')

def hidden_broken_gradient():
    ps = _params(torch.tensor([1., float('inf')]), torch.tensor([2.]))
    clip_(ps, 1.0)
    true(all((p.grad == 0).all() for p in ps), 'An infinite gradient should become a zero step, not nan.', 'numerics')

--- hints
- Squares add up: the norm of everything is the norm of the vector of norms.
- `g.mul_(factor)` changes the gradient in place. `g = g * factor` does not reach the parameter.
- `math.isfinite(total)` is false for `nan` and for infinity.

--- why
$$g \leftarrow g\cdot\min\!\left(1,\; \frac{c}{\|g\|}\right)$$

Clipping each entry on its own would change the direction. Clipping the global norm only shortens the step. Loss surfaces have cliffs where the gradient suddenly becomes huge. The direction there is still useful, but the length is not.

--- walkthrough
With $\infty$ in the gradient the factor would be $c/\infty = 0$ and $0\cdot\infty = $ `nan`. So the bad case needs its own branch. PyTorch's function does not have it by default and passes `nan` on to the weights.

--- mistakes
- [math] Clipping each parameter to `max_norm` separately. A model with 200 tensors may then take a step 14 times longer than intended.
- [grad] Clipping before `backward()`, or after `step()`.

--- faster
Log the returned norm. Its curve warns you of trouble before the loss does.

--- wrong math
import torch
@torch.no_grad()
def clip_(params, max_norm):
    gs = [p.grad for p in params if p.grad is not None]
    if not gs: return 0.
    ns = [g.norm().item() for g in gs]
    for g, n in zip(gs, ns):
        if n > max_norm: g.mul_(max_norm / n)
    return sum(n * n for n in ns) ** .5

=== problem accumulate-exactly
title: Four small batches that equal one big one
node: chain.train
also: descend.torch surprise.torch
stage: torch
load: 3/2
minutes: 14
tags: math grad

--- brief
The batch you want does not fit into memory, so you split it. Write

`accumulated_step(model, opt, micro_batches, max_norm=None)`.

`micro_batches` is a list of pairs `(x, y)` of **different** sizes. Some labels are `-100` and do not count. Do exactly **one** optimiser step, with the same gradient as a single batch holding all the data and the mean cross-entropy over all counted labels.

- Clear old gradients first.
- Only one micro-batch may be in the graph at a time: call `backward()` for each.
- If `max_norm` is given, clip the global norm once, at the right moment.
- Return the mean loss over all counted labels as a float.

`torch.nn.utils.clip_grad_norm_` is allowed. The model returns logits `(N, V)`.

--- goals
- Get the weights of unequal micro-batches right
- Put clipping in the right place

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

def accumulated_step(model, opt, micro_batches, max_norm=None):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

def accumulated_step(model, opt, micro_batches, max_norm=None):
    counted = sum((y != -100).sum().item() for _, y in micro_batches)
    opt.zero_grad()
    total = 0.0
    for x, y in micro_batches:
        loss = F.cross_entropy(model(x), y, reduction='sum') / counted    # this part of the big mean
        loss.backward()                                                   # adds to .grad, frees the graph
        total += loss.item()
    if max_norm is not None:
        nn.utils.clip_grad_norm_(model.parameters(), max_norm)            # once, on the complete gradient
    opt.step()
    return total

--- tests
import copy

def _case():
    m = nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 4))
    x, y = torch.randn(14, 5) * 2, torch.randint(4, (14,))
    y[[1, 2, 3, 9]] = -100
    return m, x, y, list(zip(x.split([6, 5, 3]), y.split([6, 5, 3])))

def _big(m, x, y, max_norm=None, lr=.5):
    o = torch.optim.SGD(m.parameters(), lr=lr)
    l = F.cross_entropy(m(x), y); o.zero_grad(); l.backward()
    if max_norm: nn.utils.clip_grad_norm_(m.parameters(), max_norm)
    o.step()
    return l.item()

def _flat(m):
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])

def test_same_as_one_big_batch():
    a, x, y, mb = _case(); b = copy.deepcopy(a)
    la = accumulated_step(a, torch.optim.SGD(a.parameters(), lr=.5), mb)
    lb = _big(b, x, y)
    close(la, lb, msg='returned loss')
    true(torch.allclose(_flat(a), _flat(b), atol=1e-5), 'The step differs from one big batch. How much should a micro-batch with 2 counted labels weigh against one with 5?', 'math')

def test_with_clipping():
    a, x, y, mb = _case(); b = copy.deepcopy(a)
    accumulated_step(a, torch.optim.SGD(a.parameters(), lr=.5), mb, max_norm=.05)
    _big(b, x, y, max_norm=.05)
    true(torch.allclose(_flat(a), _flat(b), atol=1e-5), 'With clipping the step differs from one big batch. Clip the finished sum, not its parts.', 'math')

def hidden_old_gradients_are_cleared():
    a, x, y, mb = _case(); b = copy.deepcopy(a)
    (a(x) * 100).sum().backward()
    accumulated_step(a, torch.optim.SGD(a.parameters(), lr=.5), mb); _big(b, x, y)
    true(torch.allclose(_flat(a), _flat(b), atol=1e-5), 'Gradients from before the call leaked into the step.', 'grad')

def hidden_one_step_only():
    a, x, y, mb = _case()
    o = torch.optim.SGD(a.parameters(), lr=.1); n = [0]; step = o.step
    o.step = lambda *k: (n.__setitem__(0, n[0] + 1), step(*k))
    accumulated_step(a, o, mb)
    eq(n[0], 1, 'optimiser steps')

--- hints
- The big mean is (sum of all losses) / (number of all counted labels). You can know the denominator before you start.
- Use `reduction='sum'` and divide each micro-batch by the *total* count.
- Order: zero, then forward and backward for each micro-batch, then clip, then step.

--- why
$$\frac{1}{N}\sum_{i=1}^{N}\ell_i = \sum_k \frac{1}{N}\sum_{i\in k}\ell_i$$

Gradients of a sum are sums of gradients, so accumulation is exact, not an approximation. The common recipe "divide the mean loss by the number of micro-batches" is right only if every micro-batch counts equally many labels.

--- walkthrough
Memory holds one micro-batch of activations plus one set of gradients. Time stays about the same as for the big batch. What does change is batch normalisation: its statistics come from each micro-batch, so with it the equality is lost.

--- mistakes
- [math] `loss / len(micro_batches)` with unequal counts.
- [grad] Clipping after each `backward()`. Early parts are then clipped again and again.
- [perf] Adding up the losses first and calling `backward()` once. All graphs stay in memory, and nothing is saved.

--- further
- What must be shared between GPUs to make this exact in data-parallel training?

--- wrong math
import torch
import torch.nn as nn
import torch.nn.functional as F
def accumulated_step(model, opt, micro_batches, max_norm=None):
    opt.zero_grad(); t = 0.
    for x, y in micro_batches:
        l = F.cross_entropy(model(x), y) / len(micro_batches); l.backward(); t += l.item()
    if max_norm: nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    opt.step()
    return t

=== problem dropout-with-shared-masks
title: Drop units, or drop whole paths
node: gate.train
also: gate.nets sample.py
stage: component
load: 2/2
minutes: 10
tags: math shape logic

--- brief
Write `dropout(x, p, training=True, shared=())`.

- In training, set entries to 0 with probability `p`, independently, and multiply the survivors so that the **expected value** of every entry stays the same.
- `shared` is a tuple of axes along which the decision is shared. With `x` of shape $(\ax{B}, \ax{T}, \ax{C})$ and `shared=(1,)`, a feature is dropped at all time steps of an example or at none.
- With `training=False`, or with `p == 0`, return `x` itself.
- `p == 1` returns zeros, not `nan`.

Then write `drop_path(x, p, training=True)` by calling `dropout`: it removes the whole contribution of an example or keeps all of it. `x` can have any number of axes, the batch comes first.

Do not call `F.dropout`.

--- goals
- Rescale during training, so that inference needs no special case
- Control what a random mask shares through its shape

--- starter
import torch

def dropout(x, p, training=True, shared=()):
    raise NotImplementedError

def drop_path(x, p, training=True):
    raise NotImplementedError

--- solution
import torch

def dropout(x, p, training=True, shared=()):
    if not training or p == 0:
        return x
    if p == 1:
        return x * 0
    size = [1 if i in shared else n for i, n in enumerate(x.shape)]
    keep = (torch.rand(size, device=x.device) >= p).to(x.dtype)     # broadcasts along shared axes
    return x * keep / (1 - p)

def drop_path(x, p, training=True):
    return dropout(x, p, training, shared=tuple(range(1, x.dim())))

--- tests
def test_mean_is_kept():
    x = torch.full((200, 500), 2.)
    y = dropout(x, .3)
    true(abs(y.mean().item() - 2) < .03, 'The mean went from 2 to %.2f. Survivors have to be scaled up by 1 / (1 - p).' % y.mean().item(), 'math')
    true(abs((y == 0).float().mean().item() - .3) < .01, 'A share of %.2f was dropped, expected 0.30.' % (y == 0).float().mean().item(), 'math')

def test_evaluation_changes_nothing():
    x = torch.randn(4, 4)
    close(dropout(x, .5, training=False), x, msg='training=False')

def test_shared_axis():
    y = dropout(torch.ones(8, 6, 32), .5, shared=(1,))
    true((y == y[:, :1]).all(), 'The mask differs between time steps, although axis 1 is shared.', 'shape')
    true((y[0] != y[1]).any(), 'Two examples got the same mask. Only axis 1 is shared.', 'shape')

def test_drop_path():
    y = drop_path(torch.ones(1000, 3, 4), .2)
    per = y.reshape(1000, -1)
    true((per == per[:, :1]).all(), 'An example was dropped only in part.', 'shape')
    true(abs(y.mean().item() - 1) < .06, 'The mean of drop_path is %.2f, expected about 1.' % y.mean().item(), 'math')

def hidden_drop_everything():
    y = dropout(torch.randn(5, 5), 1.0)
    close(y, torch.zeros(5, 5), msg='p = 1')

def hidden_gradient_uses_the_same_mask():
    x = torch.randn(50, requires_grad=True)
    y = dropout(x, .5)
    y.sum().backward()
    close(x.grad, (y != 0).float() * 2, msg='gradient: 2 where kept, 0 where dropped')

--- hints
- `torch.rand(size) >= p` is true with probability $1 - p$.
- A mask axis of size 1 is broadcast, so all entries along it share one decision.
- For `drop_path`, every axis except the batch is shared.

--- why
Let $m$ be 1 with probability $1-p$ and 0 otherwise. Then

$$\mathbb{E}\left[\frac{m\,x}{1-p}\right] = x$$

The expected input of the next layer is the same in training and in evaluation. The variance is not: it grows by $\frac{p}{1-p}x^2$. That is why dropout directly before a batch norm confuses its running statistics.

--- walkthrough
Drop path applied to the branch of a residual block, $x + \mathrm{drop\_path}(f(x))$, trains networks of random depth. In evaluation the full depth is used. This is the usual regulariser of vision transformers.

--- mistakes
- [math] Dropping without rescaling. The network then sees larger activations in evaluation than it was trained on.
- [api] Calling `F.dropout(x, p)` in a model without `training=self.training`. It stays active for ever.

--- faster
`F.dropout` fuses the mask and the scaling into one step.

--- wrong math
import torch
def dropout(x, p, training=True, shared=()):
    if not training or p == 0: return x
    size = [1 if i in shared else n for i, n in enumerate(x.shape)]
    return x * (torch.rand(size) >= p).to(x.dtype)
def drop_path(x, p, training=True): return dropout(x, p, training, tuple(range(1, x.dim())))

=== problem who-gets-decayed
title: Decay the matrices, spare the rest
node: hold.train
also: average.train compose.torch
stage: torch
load: 2/2
minutes: 10
tags: api logic

--- brief
Weight decay pulls weights towards zero. For matrices that limits the function. For biases, norm scales and embeddings it does harm or nothing useful. Write

`param_groups(model, decay, no_decay_names=())`

and return a list of two dicts for an optimiser: the first with `'weight_decay': decay`, the second with `'weight_decay': 0.0`, each with a list under `'params'`.

- Tensors with two or more axes are decayed, all others are not.
- Weights of `nn.Embedding` are not decayed, although they have two axes.
- A parameter whose full name contains any string from `no_decay_names` is not decayed.
- Frozen parameters appear in neither group. A parameter shared by two modules appears once. If a shared weight belongs to an embedding, the embedding rule wins.

--- goals
- Give different parameters different optimiser settings
- Handle shared and frozen parameters without special luck

--- starter
import torch
import torch.nn as nn

def param_groups(model, decay, no_decay_names=()):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

def param_groups(model, decay, no_decay_names=()):
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    yes, no = [], []
    for name, p in model.named_parameters():          # yields a shared parameter only once
        if not p.requires_grad:
            continue
        spare = p.dim() < 2 or id(p) in embeddings or any(s in name for s in no_decay_names)
        (no if spare else yes).append(p)
    return [{'params': yes, 'weight_decay': decay}, {'params': no, 'weight_decay': 0.0}]

--- tests
class _Net(nn.Module):
    def __init__(self, tie=False):
        super().__init__()
        self.emb = nn.Embedding(20, 8)
        self.fc, self.norm = nn.Linear(8, 8), nn.LayerNorm(8)
        self.head = nn.Linear(8, 20, bias=False)
        if tie:
            self.head.weight = self.emb.weight

def _names(model, group):
    ids = {id(p): n for n, p in model.named_parameters()}
    return sorted(ids[id(p)] for p in group['params'])

def test_groups():
    m = _Net()
    a, b = param_groups(m, .1)
    eq(_names(m, a), ['fc.weight', 'head.weight'], 'decayed parameters')
    eq(_names(m, b), ['emb.weight', 'fc.bias', 'norm.bias', 'norm.weight'], 'spared parameters')
    eq((a['weight_decay'], b['weight_decay']), (.1, 0.0), 'weight decay of the two groups')

def test_works_in_an_optimizer():
    m = _Net()
    opt = torch.optim.AdamW(param_groups(m, .1), lr=1e-2)
    eq(sum(len(g['params']) for g in opt.param_groups), 6, 'parameters in the optimiser')

def hidden_frozen():
    m = _Net(); m.fc.weight.requires_grad_(False)
    a, b = param_groups(m, .1)
    true(not any(p is m.fc.weight for p in a['params'] + b['params']), 'A frozen parameter is still handed to the optimiser.', 'grad')

def hidden_tied_weight():
    m = _Net(tie=True)
    a, b = param_groups(m, .1)
    eq(sum(p is m.emb.weight for p in a['params']), 0, 'decayed copies of the tied embedding')
    eq(sum(p is m.emb.weight for p in b['params']), 1, 'spared copies of the tied embedding')

def hidden_by_name():
    m = _Net()
    a, _ = param_groups(m, .1, no_decay_names=('head',))
    eq(_names(m, a), ['fc.weight'], 'decayed parameters with head excluded')

def hidden_tied_the_other_way():
    class Rev(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(8, 20, bias=False)       # registered before the embedding
            self.emb = nn.Embedding(20, 8)
            self.emb.weight = self.head.weight
    m = Rev()
    eq(len(param_groups(m, .1)[0]['params']), 0, 'decayed parameters when the head is registered first')

--- hints
- `p.dim() >= 2` separates matrices from biases and norm scales.
- Names are unreliable for tied weights. Collect the `id` of every embedding weight first.
- `named_parameters()` already skips duplicates.

--- why
Decay adds $-\eta\lambda w$ to each update. For a matrix that is a preference for small, smooth functions. The scale of a normalisation layer is different: decaying it shrinks the signal and buys no simplicity. And in a table of embeddings, rare rows would be pulled to zero at every step although they receive a gradient only now and then.

--- walkthrough
Checking identity with `id(p)` handles tied weights however the modules are named or ordered. The list of two dicts works for every PyTorch optimiser. You can add a third group with its own learning rate in the same way.

--- mistakes
- [api] Testing for `'bias' in name` only. Norm scales are called `weight`.
- [logic] Deciding by the name `emb`. With tied weights the parameter may be listed as `head.weight`.

--- wrong logic
import torch
import torch.nn as nn
def param_groups(model, decay, no_decay_names=()):
    y, n = [], []
    for k, p in model.named_parameters():
        if not p.requires_grad: continue
        (n if p.dim() < 2 or 'emb' in k or any(s in k for s in no_decay_names) else y).append(p)
    return [{'params': y, 'weight_decay': decay}, {'params': n, 'weight_decay': 0.0}]

=== problem humble-targets
title: Never ask for certainty
node: hold.train
also: surprise.nets surprise.torch
stage: component
load: 2/2
minutes: 10
tags: math shape

--- brief
With one-hot targets, a classifier can always lower its loss by making its logits larger. **Label smoothing** asks for a little less than certainty: the target is $1-\varepsilon$ on the correct class plus $\varepsilon/\ax{V}$ on **every** class, including the correct one.

- `smooth_ce(logits, y, eps)`: mean cross-entropy against the smoothed targets. `logits` is $(\ax{B}, \ax{V})$. Do not build the target matrix.
- `lowest_loss(V, eps)`: the smallest value this loss can take, as a float. For `eps = 0` it is 0.
- `best_gap(V, eps)`: the difference between the correct logit and the others at that minimum, as a float, for `eps > 0`.

`F.log_softmax` is allowed.

--- goals
- Rewrite a sum over classes so that nothing large has to be built
- Read a smoothed loss curve without panic: its floor is not zero

--- starter
import math
import torch
import torch.nn.functional as F

def smooth_ce(logits, y, eps):
    raise NotImplementedError

def lowest_loss(V, eps):
    raise NotImplementedError

def best_gap(V, eps):
    raise NotImplementedError

--- solution
import math
import torch
import torch.nn.functional as F

def smooth_ce(logits, y, eps):
    logp = F.log_softmax(logits, dim=-1)
    right = -logp.gather(1, y[:, None])[:, 0]          # ordinary cross-entropy
    spread = -logp.mean(dim=-1)                        # cross-entropy against a uniform target
    return ((1 - eps) * right + eps * spread).mean()

def _targets(V, eps):
    return 1 - eps + eps / V, eps / V                  # correct class, every other class

def lowest_loss(V, eps):
    a, b = _targets(V, eps)
    return -a * math.log(a) - ((V - 1) * b * math.log(b) if b > 0 else 0.0)

def best_gap(V, eps):
    a, b = _targets(V, eps)
    return math.log(a / b)

--- tests
def _slow(z, y, eps):
    V = z.shape[-1]
    t = torch.eye(V)[y] * (1 - eps) + eps / V
    return -(t * z.log_softmax(-1)).sum(-1).mean()

def test_against_the_definition():
    z, y = torch.randn(6, 5), torch.randint(5, (6,))
    for eps in (0.0, 0.1, 0.5):
        close(smooth_ce(z, y, eps), _slow(z, y, eps), msg='eps = %g' % eps)

def test_lowest_loss():
    close(lowest_loss(10, 0.1), 0.500288, msg='10 classes, eps = 0.1')
    close(lowest_loss(10, 0.0), 0.0, msg='eps = 0')

def hidden_floor_is_reached():
    V, eps = 7, .2
    z = torch.zeros(1, V); z[0, 3] = best_gap(V, eps)
    close(_slow(z, torch.tensor([3]), eps), lowest_loss(V, eps), msg='loss at the best gap')

def hidden_overconfidence_costs():
    y = torch.tensor([0])
    loss = lambda g: smooth_ce(torch.tensor([[g, 0., 0., 0.]]), y, .1).item()
    g = best_gap(4, .1)
    true(loss(g) < loss(g + 2) and loss(g) < loss(g - 2), 'The loss at best_gap is not the smallest one.', 'math')

--- hints
- Split the target into two parts: $(1-\varepsilon)\cdot$ one-hot and $\varepsilon\cdot$ uniform. Cross-entropy is linear in the target.
- Cross-entropy against a uniform target is `-logp.mean(-1)`.
- Cross-entropy is smallest when the prediction equals the target. Its value is then the entropy of the target. The logit gap is the logarithm of the ratio of the two target probabilities.

--- why
$$L = (1-\varepsilon)\,(-\log p_y) + \varepsilon\,\Big(-\frac{1}{\ax{V}}\sum_v \log p_v\Big)$$

At the minimum $p$ equals the target, so the best gap between logits is finite: $\log\frac{1-\varepsilon+\varepsilon/\ax{V}}{\varepsilon/\ax{V}}$. For 10 classes and $\varepsilon = 0.1$ it is about 4.5. Without smoothing it is infinite.

--- walkthrough
A smoothed training loss that settles at 0.5 for ten classes is perfect, not stuck. Report plain cross-entropy for validation, so that numbers stay comparable between runs with different $\varepsilon$.

--- mistakes
- [math] Spreading $\varepsilon$ over the *other* classes only. That is a different convention. PyTorch's `label_smoothing` includes the correct class.
- [math] Expecting the loss to reach 0.

--- faster
Current PyTorch has `F.cross_entropy(z, y, label_smoothing=0.1)`.

--- further
- Compare how well calibrated the digit classifier is with and without smoothing.

--- wrong logic
import math
import torch
import torch.nn.functional as F
def smooth_ce(logits, y, eps):
    lp = F.log_softmax(logits, -1); V = lp.shape[1]
    r = lp.gather(1, y[:, None])[:, 0]
    out = -((1 - eps) * r + eps / (V - 1) * (lp.sum(-1) - r)).mean()
    return out
def lowest_loss(V, eps):
    return -(1 - eps) * math.log(1 - eps) - (eps * math.log(eps / (V - 1)) if eps else 0.)
def best_gap(V, eps): return math.log((1 - eps) / (eps / (V - 1)))

=== problem stop-in-time
title: Keep the best model, not the last
node: hold.train
also: hold.nets compose.torch view.torch
stage: component
load: 2/2
minutes: 10
tags: view logic

--- brief
Validation loss falls, reaches a minimum and rises. Write a class that notices and goes back.

`EarlyStopping(patience, min_delta=0.0)`

- `update(loss, model)`: call it after each validation. If `loss` is lower than the best so far by **more than** `min_delta`, remember it together with a copy of the model's state. Return `True` when `patience` calls in a row brought no such improvement, else `False`.
- `best`: the best loss so far as a float, `inf` at the start.
- `restore(model)`: load the best state back into the model.

A loss that is `nan` counts as no improvement. The saved copy must not change when training goes on.

--- goals
- Turn "stop when it gets worse" into a rule that tolerates noise
- Notice that `state_dict()` returns references

--- starter
import torch

class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        raise NotImplementedError

    def update(self, loss, model):
        raise NotImplementedError

    def restore(self, model):
        raise NotImplementedError

--- solution
import torch

class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.bad, self.state = float('inf'), 0, None

    def update(self, loss, model):
        loss = float(loss)
        if loss < self.best - self.min_delta:              # False for nan
            self.best, self.bad = loss, 0
            self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            self.bad += 1
        return self.bad >= self.patience

    def restore(self, model):
        model.load_state_dict(self.state)

--- tests
import torch.nn as nn

def _set(m, v):
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(v)

def test_stops_after_patience():
    s, m = EarlyStopping(2), nn.Linear(2, 2)
    eq([s.update(l, m) for l in (3., 2., 2.5, 1.9, 2., 2.1)], [False, False, False, False, False, True], 'answers of update')

def test_restores_the_best():
    s, m = EarlyStopping(5), nn.Linear(2, 2)
    for v, l in ((1., 3.), (2., 1.), (3., 2.)):
        _set(m, v); s.update(l, m)
    s.restore(m)
    true(m.weight[0, 0].item() == 2., 'restore gave weights from step %g, the best was step 2. state_dict() holds references to the live tensors, so copy them.' % m.weight[0, 0].item(), 'view')

def hidden_min_delta():
    s, m = EarlyStopping(2, min_delta=.1), nn.Linear(2, 2)
    eq([s.update(l, m) for l in (1., .95, .92)], [False, False, True], 'improvements smaller than min_delta')
    close(s.best, 1.0, msg='best')

def hidden_nan():
    s, m = EarlyStopping(2), nn.Linear(2, 2)
    eq([s.update(l, m) for l in (float('nan'), 1., float('nan'), float('nan'))], [False, False, False, True], 'nan losses')
    close(s.best, 1.0, msg='best after nan')

def hidden_buffers_too():
    m = nn.BatchNorm1d(3); s = EarlyStopping(3)
    s.update(1., m)
    m(torch.randn(8, 3) + 5)
    s.restore(m)
    close(m.running_mean, torch.zeros(3), msg='running statistics must be restored as well')

--- hints
- Count the updates without improvement. Reset the counter whenever a new best is found.
- `model.state_dict()` contains the live tensors. The optimiser changes them in place a moment later.
- Copy with `v.detach().clone()`, or with `copy.deepcopy(model.state_dict())`.

--- why
Early stopping limits how far the weights can travel from their start. For a quadratic loss, stopping after $t$ steps with rate $\eta$ acts much like weight decay with strength about $1/(\eta t)$: directions with weak evidence have not had time to move. It costs nothing except a validation run.

--- walkthrough
`loss < best - min_delta` is false for `nan`, so broken losses count as failures without extra code. Saving the state includes buffers, for example the running statistics of batch norm. Copying only `parameters()` would lose them.

--- mistakes
- [view] `self.state = model.state_dict()`. At the end the "best" state equals the last state.
- [logic] Counting total failures instead of failures in a row.

--- further
- The best of 50 validation scores is a little too good. Why? Which data set gives you an honest final number?

--- wrong view
import torch
class EarlyStopping:
    def __init__(self, patience, min_delta=0.0):
        self.p, self.d, self.best, self.bad = patience, min_delta, float('inf'), 0
    def update(self, loss, model):
        if loss < self.best - self.d: self.best, self.bad, self.s = float(loss), 0, model.state_dict()
        else: self.bad += 1
        return self.bad >= self.p
    def restore(self, model): model.load_state_dict(self.s)
