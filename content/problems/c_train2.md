=== problem loss-scaler
title: Rescue the gradients that round to zero
node: digits.train
also: digits.torch chain.train
stage: scratch
load: 4/3
minutes: 22
tags: numerics logic grad

--- brief
In `fp16` the smallest number is about $6\cdot 10^{-8}$. Much smaller gradients become 0. A **loss scaler** multiplies the loss by a large $S$, so that all gradients grow with it, and divides them by $S$ before the step. If $S$ is too large, gradients overflow to `inf`. Then the step is skipped and $S$ is lowered.

Write `LossScaler(init=2.**16, growth=2.0, backoff=0.5, interval=2000)`:

- attribute `scale`, a float,
- `scale_loss(loss)`: return `loss * scale`,
- `unscale_(opt)`: divide all gradients of the optimiser's parameters by `scale`, in place. A second call before `update()` does nothing,
- `step(opt)`: unscale if that has not happened. Call `opt.step()` only if every gradient is finite. Return `True` if the step was taken,
- `update()`: call once after each `step`. After a skipped step multiply `scale` by `backoff`. After `interval` good steps in a row multiply it by `growth`. Then forget whether gradients were unscaled.

Parameters without a gradient are ignored.

--- goals
- Understand what `GradScaler` does, line by line
- Know why clipping must come after unscaling

--- starter
import torch

class LossScaler:
    def __init__(self, init=2.**16, growth=2.0, backoff=0.5, interval=2000):
        raise NotImplementedError

    def scale_loss(self, loss):
        raise NotImplementedError

    def unscale_(self, opt):
        raise NotImplementedError

    def step(self, opt):
        raise NotImplementedError

    def update(self):
        raise NotImplementedError

--- solution
import torch

class LossScaler:
    def __init__(self, init=2.**16, growth=2.0, backoff=0.5, interval=2000):
        self.scale, self.growth, self.backoff, self.interval = float(init), growth, backoff, interval
        self.good = 0                       # good steps in a row
        self.unscaled, self.finite = False, True

    def scale_loss(self, loss):
        return loss * self.scale

    @torch.no_grad()
    def unscale_(self, opt):
        if self.unscaled:
            return
        grads = [p.grad for g in opt.param_groups for p in g['params'] if p.grad is not None]
        for g in grads:
            g.div_(self.scale)
        self.finite = all(torch.isfinite(g).all().item() for g in grads)
        self.unscaled = True

    def step(self, opt):
        self.unscale_(opt)
        if self.finite:
            opt.step()
        return self.finite

    def update(self):
        if not self.finite:
            self.scale *= self.backoff
            self.good = 0
        else:
            self.good += 1
            if self.good == self.interval:
                self.scale *= self.growth
                self.good = 0
        self.unscaled, self.finite = False, True

--- tests
class _HalfGrad(torch.autograd.Function):
    """Passes values unchanged and rounds the gradient to fp16, as a half-precision layer would."""
    @staticmethod
    def forward(ctx, x): return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return g.half().float()

def _p(v=1.):
    return torch.full((3,), v, requires_grad=True)

def test_small_gradients_survive():
    p = _p(); opt = torch.optim.SGD([p], lr=1.)
    loss = (_HalfGrad.apply(p) * 1e-8).sum()
    loss.backward()
    true((p.grad == 0).all(), 'test setup')
    opt.zero_grad()
    s = LossScaler()
    s.scale_loss((_HalfGrad.apply(p) * 1e-8).sum()).backward()
    s.unscale_(opt)
    true(torch.allclose(p.grad, torch.full((3,), 1e-8), rtol=1e-2, atol=0.), 'The gradient should come back as 1e-8, got %.3g.' % p.grad[0].item(), 'numerics')

def test_step_is_skipped_on_overflow():
    p = _p(); opt = torch.optim.Adam([p], lr=.1); s = LossScaler(init=8.)
    p.grad = torch.tensor([1., float('inf'), 1.])
    true(s.step(opt) is False, 'step() should return False when a gradient is infinite.', 'numerics')
    true((p == 1).all(), 'The weights moved although a gradient was infinite.', 'numerics')
    true(len(opt.state) == 0, 'The state of Adam was touched. Do not call opt.step() at all.', 'numerics')
    s.update()
    close(s.scale, 4., msg='scale after a skipped step')

def test_growth():
    p = _p(); opt = torch.optim.SGD([p], lr=.1); s = LossScaler(init=4., interval=3)
    seen = []
    for _ in range(7):
        p.grad = torch.ones(3); s.step(opt); s.update(); seen.append(s.scale)
    eq(seen, [4., 4., 8., 8., 8., 16., 16.], 'scale after each of seven good steps with interval 3')

def hidden_unscale_only_once():
    p = _p(); opt = torch.optim.SGD([p], lr=1.); s = LossScaler(init=10.)
    p.grad = torch.full((3,), 10.)
    s.unscale_(opt); s.step(opt)
    close(p, torch.zeros(3), msg='unscale_ followed by step must divide once, not twice')

def hidden_unscales_again_in_the_next_step():
    p = _p(); opt = torch.optim.SGD([p], lr=1.); s = LossScaler(init=10.)
    for _ in range(2):
        p.grad = torch.full((3,), 10.); s.step(opt); s.update()
    close(p, torch.full((3,), -1.), msg='after two steps of size 1')

def hidden_overflow_resets_the_count():
    p = _p(); opt = torch.optim.SGD([p], lr=.1); s = LossScaler(init=4., interval=2)
    for v in (1., float('nan'), 1., 1.):
        p.grad = torch.full((3,), v); s.step(opt); s.update()
    close(s.scale, 4., msg='good, bad, good, good with interval 2: down once, up once')

--- hints
- You need three pieces of memory between calls: the number of good steps in a row, whether this step is already unscaled, and whether it was finite.
- `opt.param_groups` is a list of dicts. All parameters: `for g in opt.param_groups for p in g['params']`.
- `step` = `unscale_`, then `opt.step()` only if finite. All changes of `scale` happen in `update`.

--- why
Gradients are linear in the loss:

$$\nabla(S\,L) = S\,\nabla L$$

So scaling changes no direction. It moves all gradients to a part of the number line where `fp16` has room. $S = 2^k$ is chosen as a power of two because multiplying by it only changes the exponent and loses no digits.

--- walkthrough
A skipped step now and then is normal. It is how the scaler finds the largest usable $S$. If steps are skipped again and again while $S$ keeps falling, the gradients are really infinite or `nan`, and the cause is in the model.

Clip after `unscale_`. Before it, the norm is $S$ times too large and every gradient would be cut.

--- mistakes
- [numerics] Setting infinite gradients to 0 and stepping anyway. Adam would then fold wrong zeros into its averages.
- [logic] Unscaling twice when the user calls `unscale_` before clipping.

--- faster
`bf16` has the exponent range of `fp32`, so it needs no scaler. On hardware that supports it, that is the simpler choice.

--- wrong math
import torch
class LossScaler:
    def __init__(self, init=2.**16, growth=2.0, backoff=0.5, interval=2000):
        self.scale, self.g, self.b, self.i, self.n, self.ok = float(init), growth, backoff, interval, 0, True
    def scale_loss(self, loss): return loss * self.scale
    def unscale_(self, opt):
        for g in opt.param_groups:
            for p in g['params']:
                if p.grad is not None:
                    p.grad.div_(self.scale); self.ok = self.ok and torch.isfinite(p.grad).all().item()
    def step(self, opt):
        self.unscale_(opt)
        if self.ok: opt.step()
        return self.ok
    def update(self):
        if not self.ok: self.scale *= self.b; self.n = 0
        else:
            self.n += 1
            if self.n == self.i: self.scale *= self.g; self.n = 0
        self.ok = True

=== problem memory-budget
title: Will this training run fit?
node: trade.train
also: average.train digits.train
stage: component
load: 3/2
minutes: 12
tags: math logic

--- brief
Predict the memory of a training step in bytes, before renting the machine.

`training_bytes(n, acts, B, optimizer='adam', precision='fp32', trainable=None)`

- `n`: number of parameters. `trainable`: how many of them are trained, all by default.
- `acts`: how many activation *numbers* autograd keeps per example. `B`: batch size.
- `optimizer`: `'sgd'` keeps no state, `'momentum'` one number per trained parameter, `'adam'` two.
- `precision`: `'fp32'` stores everything in 4 bytes. `'amp'` keeps weights, gradients and optimiser state in 4 bytes and activations in 2. `'half'` stores everything in 2 bytes.

Return a dict of ints with the keys `'weights'`, `'grads'`, `'state'`, `'acts'`, `'total'`. Only trained parameters have gradients and state.

`largest_batch(budget, n, acts, **options)`: the largest batch that fits into `budget` bytes, or 0 if not even one example does. The options are passed on.

--- goals
- Split training memory into a part that grows with the batch and one that does not
- See which lever acts on which part

--- starter
def training_bytes(n, acts, B, optimizer='adam', precision='fp32', trainable=None):
    raise NotImplementedError

def largest_batch(budget, n, acts, **options):
    raise NotImplementedError

--- solution
COPIES = {'sgd': 0, 'momentum': 1, 'adam': 2}
BYTES = {'fp32': (4, 4), 'amp': (4, 2), 'half': (2, 2)}          # (parameters, activations)

def training_bytes(n, acts, B, optimizer='adam', precision='fp32', trainable=None):
    trained = n if trainable is None else trainable
    per_weight, per_act = BYTES[precision]
    out = {'weights': n * per_weight,
           'grads': trained * per_weight,
           'state': trained * per_weight * COPIES[optimizer],
           'acts': acts * B * per_act}
    out['total'] = sum(out.values())
    return out

def largest_batch(budget, n, acts, **options):
    fixed = training_bytes(n, acts, 0, **options)['total']
    one = training_bytes(n, acts, 1, **options)['total'] - fixed
    return max(0, (budget - fixed) // one)

--- tests
def test_adam_fp32():
    r = training_bytes(1000, 50, 8)
    eq(r, {'weights': 4000, 'grads': 4000, 'state': 8000, 'acts': 1600, 'total': 17600}, '1000 parameters, 50 activations, batch 8')

def test_amp_only_shrinks_activations():
    a, b = training_bytes(1000, 50, 8), training_bytes(1000, 50, 8, precision='amp')
    eq(b['weights'], a['weights'], 'weights under amp')
    eq(b['acts'] * 2, a['acts'], 'activations under amp')

def test_seven_billion():
    r = training_bytes(7 * 10**9, 0, 1)
    eq(r['total'], 112 * 10**9, '7 billion parameters with Adam in fp32, no activations')

def hidden_frozen_weights():
    r = training_bytes(1000, 0, 1, trainable=10)
    eq((r['weights'], r['grads'], r['state']), (4000, 40, 80), 'only 10 of 1000 parameters trained')

def hidden_largest_batch():
    for kw in ({}, {'precision': 'amp'}, {'optimizer': 'sgd', 'precision': 'half'}):
        b = largest_batch(10**6, 20000, 700, **kw)
        true(training_bytes(20000, 700, b, **kw)['total'] <= 10**6 < training_bytes(20000, 700, b + 1, **kw)['total'], 'Batch %d is not the largest that fits, with options %s.' % (b, kw))

def hidden_does_not_fit():
    eq(largest_batch(1000, 20000, 700), 0, 'the weights alone are too large')

--- hints
- Weights are always stored. Gradients and optimiser state exist only for trained parameters.
- Only `acts * B` depends on the batch. Everything else is a fixed cost.
- `largest_batch` is `(budget - fixed) // cost_of_one_example`, but never below 0.

--- why
$$M = \underbrace{4n(1 + 1 + 2)}_{\text{fixed, Adam}} + \underbrace{4\,a\,\ax{B}}_{\text{grows}}$$

Adam in `fp32` needs 16 bytes per parameter before the first example arrives. A 7 billion model therefore needs 112 GB of fixed memory, although its weights alone take 28 GB.

--- walkthrough
Each lever acts on one part. Smaller batches, accumulation, mixed precision and checkpointing reduce activations. Freezing weights, LoRA and sharded optimisers reduce the fixed part. Before you pull a lever, find out which part is the large one.

--- mistakes
- [math] Counting optimiser state for frozen weights.
- [logic] Expecting mixed precision to halve everything. Weights and Adam's averages stay in `fp32`.

--- further
- Real peaks are higher: temporary buffers, memory fragmentation and the CUDA context. Add 10 to 20 percent when you plan.

--- wrong logic
def training_bytes(n, acts, B, optimizer='adam', precision='fp32', trainable=None):
    t = n if trainable is None else trainable
    w = 4 if precision == 'fp32' else 2
    o = {'weights': n * w, 'grads': t * w, 'state': t * w * {'sgd': 0, 'momentum': 1, 'adam': 2}[optimizer], 'acts': acts * B * w}
    o['total'] = sum(o.values()); return o
def largest_batch(budget, n, acts, **k):
    f = training_bytes(n, acts, 0, **k)['total']; one = training_bytes(n, acts, 1, **k)['total'] - f
    return max(0, (budget - f) // one)

=== problem learning-rate-range-test
title: Find the cliff before you train
node: measure.train
also: descend.train compose.torch
stage: torch
load: 3/3
minutes: 16
tags: logic view numerics

--- brief
The most useful single experiment costs one minute: raise the learning rate until training explodes, and note where.

`range_test(model, x, y, lo, hi, steps)`

- Use plain SGD and cross-entropy on the full batch `(x, y)`.
- At step $i$, counted from 0, the rate grows geometrically from exactly `lo` to exactly `hi` at the last step.
- In each step compute the loss and record rate and loss. If the loss is not finite, or is larger than 4 times the smallest loss so far, stop at once, without another update. Otherwise update the weights.
- At the end, also after an early stop, the model must have its **original** weights and buffers.
- Return `(rates, losses)`, two lists of floats of equal length.

`suggest(rates, losses)`: one tenth of the rate at which the smallest loss was recorded.

--- goals
- Automate the first thing an experienced person would try
- Leave an object exactly as you found it

--- starter
import math
import torch
import torch.nn.functional as F

def range_test(model, x, y, lo, hi, steps):
    raise NotImplementedError

def suggest(rates, losses):
    raise NotImplementedError

--- solution
import copy
import math
import torch
import torch.nn.functional as F

def range_test(model, x, y, lo, hi, steps):
    before = copy.deepcopy(model.state_dict())
    opt = torch.optim.SGD(model.parameters(), lr=lo)
    rates, losses = [], []
    for i in range(steps):
        lr = lo * (hi / lo) ** (i / (steps - 1))
        opt.param_groups[0]['lr'] = lr
        loss = F.cross_entropy(model(x), y)
        rates.append(lr)
        losses.append(loss.item())
        if not math.isfinite(losses[-1]) or losses[-1] > 4 * min(losses):
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.load_state_dict(before)
    return rates, losses

def suggest(rates, losses):
    good = [(l, r) for l, r in zip(losses, rates) if math.isfinite(l)]
    return min(good)[1] / 10

--- tests
import torch.nn as nn

def _setup():
    import lab
    x, y = lab.moons(200)
    return nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2)), x, y

def test_rates():
    m, x, y = _setup()
    r, l = range_test(m, x, y, 1e-4, 1e-2, 5)
    close(r, [1e-4, 10 ** -3.5, 1e-3, 10 ** -2.5, 1e-2], tol=1e-7, msg='five rates between 1e-4 and 1e-2')
    eq(len(l), 5, 'number of losses')

def test_model_is_restored():
    m, x, y = _setup()
    keep = [p.detach().clone() for p in m.parameters()]
    range_test(m, x, y, 1e-3, 1., 20)
    true(all(torch.equal(p, k) for p, k in zip(m.parameters(), keep)), 'The model has different weights after the test. Copy the state, do not just keep a reference to it.', 'view')

def test_finds_the_cliff():
    m, x, y = _setup()
    r, l = range_test(m, x, y, 1e-3, 1e5, 60)
    true(len(r) < 60, 'With rates up to 100000 the loss must explode, but the test did not stop early.')
    true(l[-1] > 4 * min(l) or not math.isfinite(l[-1]), 'The last recorded loss should be the one that caused the stop.')

def hidden_same_as_reference():
    m, x, y = _setup()
    a, b = range_test(m, x, y, 1e-3, 1e2, 40), ref.range_test(m, x, y, 1e-3, 1e2, 40)
    close(a[1], b[1], tol=1e-3, msg='losses')

def hidden_suggest():
    close(suggest([1e-3, 1e-2, 1e-1, 1.], [2., 1., .4, float('nan')]), 1e-2, tol=1e-7, msg='smallest loss at rate 0.1')

def hidden_buffers():
    m = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.Linear(4, 2)); _, x, y = _setup()
    range_test(m, x, y, 1e-3, 1e-1, 5)
    close(m[1].running_mean, torch.zeros(4), msg='running statistics after the test')

--- hints
- Geometric means equal *ratios*: `lr = lo * (hi / lo) ** (i / (steps - 1))`.
- `copy.deepcopy(model.state_dict())` before the loop and `load_state_dict` after it.
- In `suggest`, a comparison with `nan` is always false, so `min` can return it. Remove values that are not finite first.

--- why
On a quadratic with largest curvature $\lambda_{max}$, gradient descent diverges as soon as $\eta > 2/\lambda_{max}$. Nobody knows $\lambda_{max}$ of a network, but the loss tells you when you have passed it. Rates are compared on a logarithmic axis because their effect is multiplicative.

--- walkthrough
The test wanders through weight space while the rate changes, so the numbers are rough. Dividing by ten is a safety margin. Use the result as the *peak* of a schedule with warmup, then try three values around it.

--- mistakes
- [view] `before = model.state_dict()` without a copy. Loading it back then does nothing.
- [numerics] Forgetting `nan`. `nan > 4 * min(losses)` is false, and the loop goes on.

--- further
- Average the losses exponentially before you compare. When is that necessary?

--- wrong view
import math
import torch
import torch.nn.functional as F
def range_test(model, x, y, lo, hi, steps):
    before = model.state_dict()
    opt = torch.optim.SGD(model.parameters(), lr=lo); R, L = [], []
    for i in range(steps):
        lr = lo * (hi / lo) ** (i / (steps - 1)); opt.param_groups[0]['lr'] = lr
        loss = F.cross_entropy(model(x), y); R.append(lr); L.append(loss.item())
        if not math.isfinite(L[-1]) or L[-1] > 4 * min(L): break
        opt.zero_grad(); loss.backward(); opt.step()
    model.load_state_dict(before)
    return R, L
def suggest(rates, losses): return min((l, r) for l, r in zip(losses, rates) if math.isfinite(l))[1] / 10

=== problem five-quiet-faults
title: It runs, it learns, it is wrong five times
node: measure.train
also: descend.train chain.train gate.train hold.train
stage: debug
load: 4/3
minutes: 22
tags: logic grad api view

--- brief
This training function raises no error, and the loss goes down. It still contains **five** faults. Find and repair them without changing the design.

`train(model, batches, val, epochs, lr, max_norm)`

- `batches` is a list of `(x, y)` pairs, `val` is one pair. Plain SGD.
- The rate falls from `lr` along a cosine, a little after **each update**, over the whole run (`T_max` = number of updates).
- Before each update the global gradient norm is clipped to `max_norm`.
- After every epoch the validation loss is measured in evaluation mode. Training continues in training mode.
- At the end the model holds the weights with the lowest validation loss.
- Return `(best, rates)`: the lowest validation loss as a float, and the list of learning rates used, one per update.

--- goals
- Check a loop against its specification, line by line
- Know the usual suspects by heart

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

def train(model, batches, val, epochs, lr=0.1, max_norm=1.0):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(batches))
    best, best_state, rates = float('inf'), None, []
    model.train()
    for epoch in range(epochs):
        for x, y in batches:
            loss = F.cross_entropy(model(x), y)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            loss.backward()
            rates.append(opt.param_groups[0]['lr'])
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            v = F.cross_entropy(model(val[0]), val[1]).item()
        if v < best:
            best, best_state = v, model.state_dict()
    model.load_state_dict(best_state)
    return best, rates

--- solution
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

def train(model, batches, val, epochs, lr=0.1, max_norm=1.0):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(batches))
    best, best_state, rates = float('inf'), None, []
    for epoch in range(epochs):
        model.train()                                                  # 1: back to training mode every epoch
        for x, y in batches:
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()                                            # 2: forget old gradients
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm)     # 3: clip after backward
            rates.append(opt.param_groups[0]['lr'])
            opt.step()
            sched.step()                                               # 4: per update, not per epoch
        model.eval()
        with torch.no_grad():
            v = F.cross_entropy(model(val[0]), val[1]).item()
        if v < best:
            best, best_state = v, copy.deepcopy(model.state_dict())    # 5: a copy, not references
    model.load_state_dict(best_state)
    return best, rates

--- tests
class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.drop, self.b = nn.Linear(4, 32), nn.Dropout(.2), nn.Linear(32, 3)
        self.modes = []
    def forward(self, x):
        self.modes.append(self.training)
        return self.b(self.drop(torch.relu(self.a(x))))

def _data(n=4, scale=1.):
    b = [(torch.randn(8, 4) * scale, torch.randint(3, (8,))) for _ in range(n)]
    return b, (torch.randn(30, 4), torch.randint(3, (30,)))

def test_rate_changes_with_every_update():
    b, v = _data()
    r = train(_Net(), b, v, epochs=3, lr=.1)[1]
    want = [.05 * (1 + torch.cos(torch.tensor(3.14159265 * i / 12)).item()) for i in range(12)]
    true(len(r) == 12 and max(abs(p - q) for p, q in zip(r, want)) < 1e-5, 'The rates were %s. They should follow a cosine over all 12 updates.' % [round(q, 3) for q in r], 'logic')

def test_modes():
    m = _Net(); b, v = _data(2)
    train(m, b, v, epochs=2)
    eq(m.modes, [True, True, False] * 2, 'training flag in each forward pass (2 updates, then validation, twice)')

def test_first_update_is_clipped():
    m = _Net(); b, v = _data(1, scale=100.)
    old = torch.cat([p.detach().reshape(-1).clone() for p in m.parameters()])
    train(m, b, v, epochs=1, lr=.1, max_norm=.5)
    d = (torch.cat([p.detach().reshape(-1) for p in m.parameters()]) - old).norm().item()
    true(d < .0501, 'The first update has length %.3f. With lr 0.1 and max_norm 0.5 it can be at most 0.05.' % d, 'grad')

def test_best_weights_are_restored():
    m = _Net(); b, v = _data(4, scale=3.)
    best, _ = train(m, b, v, epochs=12, lr=.5, max_norm=5.)
    m.eval()
    now = F.cross_entropy(m(v[0]), v[1]).item()
    true(abs(now - best) < 1e-5, 'The best validation loss was %.4f, but the returned model has %.4f. Its weights are those of the last epoch.' % (best, now), 'view')

def hidden_old_gradients():
    import copy
    a = _Net(); a.drop.p = 0.; b = copy.deepcopy(a)
    d, v = _data(3)
    x, _ = train(a, d, v, 2, .1, 100.), ref.train(b, d, v, 2, .1, 100.)
    true(torch.allclose(a.a.weight, b.a.weight, atol=1e-5), 'The weights differ from correct SGD. Do gradients from earlier updates still take part?', 'grad')

--- hints
- Go through the specification sentence by sentence and point at the line that fulfils it. One sentence has no line at all.
- Two faults are about order (clipping, scheduler). One is about something missing at the start of the inner loop.
- After the first validation, in which mode is the model? And what does `state_dict()` return: a copy or references?

--- why
None of these faults stops learning, and that is the danger. Each costs a little quality, and together they look like a mediocre idea. Before you believe a negative result, check the loop.

--- walkthrough
Clipping before `backward()` cuts the gradients of the *previous* step. The scheduler per epoch uses only 3 of 12 points of the cosine. Without `model.train()`, dropout is off from epoch two onwards. Without a copy, "best" always means "last".

--- mistakes
- [logic] Fixing the schedule by setting `T_max=epochs`. That runs, but the rate then moves in steps and not after each update.
- [view] `best_state = dict(model.state_dict())`. It copies the dictionary and not the tensors.

--- further
- Write one small test for each fault, so that the next loop you write cannot have it.

--- wrong view
import torch
import torch.nn as nn
import torch.nn.functional as F
def train(model, batches, val, epochs, lr=0.1, max_norm=1.0):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    s = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(batches))
    best, st, R = float('inf'), None, []
    for e in range(epochs):
        model.train()
        for x, y in batches:
            l = F.cross_entropy(model(x), y); opt.zero_grad(); l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            R.append(opt.param_groups[0]['lr']); opt.step(); s.step()
        model.eval()
        with torch.no_grad(): v = F.cross_entropy(model(val[0]), val[1]).item()
        if v < best: best, st = v, dict(model.state_dict())
    model.load_state_dict(st)
    return best, R

=== problem resume-exactly
title: As if the power had never failed
node: descend.torch
also: average.train sample.torch sample.py
stage: combine
load: 5/3
minutes: 25
tags: api logic

--- brief
A run was killed at step 10. A good checkpoint continues it so exactly that nobody can tell: the same losses and the same final weights, bit for bit.

`Run(seed)` is a complete small training run with dropout, batch norm, AdamW, a schedule and shuffled data. `run.train(n)` performs `n` updates and returns their losses. Do not change these parts.

Write the methods

- `save(self, file)`: write everything that is needed with `torch.save(..., file)`,
- `load(self, file)`: restore it into a **new** `Run`, which may have been created with another seed, after somebody else has used the global random generator.

`file` can be a path or an open binary buffer.

--- goals
- List every piece of state that influences the next step
- Include the two that people forget: randomness and the position in the data

--- starter
import torch
import torch.nn as nn

class Run:
    def __init__(self, seed):
        data = torch.Generator().manual_seed(123)
        self.x = torch.randn(64, 4, generator=data)
        self.y = self.x[:, :1].sin() + self.x[:, 1:2] ** 2
        torch.manual_seed(seed)
        self.model = nn.Sequential(nn.Linear(4, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 1))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=40)
        self.shuffle = torch.Generator().manual_seed(seed)      # decides the order of the data
        self.queue = []                                         # batches left in this epoch
        self.step = 0

    def train(self, n):
        losses = []
        for _ in range(n):
            if not self.queue:
                self.queue = list(torch.randperm(64, generator=self.shuffle).split(16))
            idx = self.queue.pop(0)
            loss = ((self.model(self.x[idx]) - self.y[idx]) ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.sched.step()
            self.step += 1
            losses.append(loss.item())
        return losses

    def save(self, file):
        torch.save({'model': self.model.state_dict()}, file)

    def load(self, file):
        self.model.load_state_dict(torch.load(file)['model'])

--- solution
import torch
import torch.nn as nn

class Run:
    def __init__(self, seed):
        data = torch.Generator().manual_seed(123)
        self.x = torch.randn(64, 4, generator=data)
        self.y = self.x[:, :1].sin() + self.x[:, 1:2] ** 2
        torch.manual_seed(seed)
        self.model = nn.Sequential(nn.Linear(4, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 1))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=40)
        self.shuffle = torch.Generator().manual_seed(seed)
        self.queue = []
        self.step = 0

    def train(self, n):
        losses = []
        for _ in range(n):
            if not self.queue:
                self.queue = list(torch.randperm(64, generator=self.shuffle).split(16))
            idx = self.queue.pop(0)
            loss = ((self.model(self.x[idx]) - self.y[idx]) ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self.sched.step()
            self.step += 1
            losses.append(loss.item())
        return losses

    def save(self, file):
        torch.save({
            'model': self.model.state_dict(),            # weights and batch norm buffers
            'opt': self.opt.state_dict(),                # both running averages and the step count
            'sched': self.sched.state_dict(),
            'step': self.step,
            'shuffle': self.shuffle.get_state(),         # order of all future epochs
            'queue': self.queue,                         # what is left of this one
            'rng': torch.get_rng_state(),                # dropout
        }, file)

    def load(self, file):
        s = torch.load(file)
        self.model.load_state_dict(s['model'])
        self.opt.load_state_dict(s['opt'])
        self.sched.load_state_dict(s['sched'])
        self.step, self.queue = s['step'], s['queue']
        self.shuffle.set_state(s['shuffle'])
        torch.set_rng_state(s['rng'])                    # last, so that nothing above disturbs it

--- tests
import io

def _split(first=10, second=13):
    whole = Run(0)
    want = whole.train(first + second)[first:]
    a = Run(0); a.train(first)
    f = io.BytesIO(); a.save(f); f.seek(0)
    b = Run(99); torch.manual_seed(7); torch.rand(5)
    b.load(f)
    return whole, want, b, (b.train(second) if second else [])

def test_weights_and_buffers():
    a = Run(0); a.train(5)
    f = io.BytesIO(); a.save(f); f.seek(0)
    b = Run(1); b.load(f)
    for (k, p), q in zip(a.model.state_dict().items(), b.model.state_dict().values()):
        close(p.float(), q.float(), msg=k)

def test_optimizer_and_schedule():
    a = Run(0); a.train(5)
    f = io.BytesIO(); a.save(f); f.seek(0)
    b = Run(1); b.load(f)
    close(b.opt.param_groups[0]['lr'], a.opt.param_groups[0]['lr'], tol=1e-9, msg='learning rate after loading')
    true(len(b.opt.state) == len(a.opt.state), 'The optimiser was restored without its running averages.', 'api')
    eq(b.sched.last_epoch, 5, 'position of the schedule')
    eq(b.step, 5, 'step counter')

def test_the_same_batches_follow():
    a = Run(0); a.train(6)
    f = io.BytesIO(); a.save(f); f.seek(0)
    b = Run(1); b.load(f)
    eq([q.tolist() for q in b.queue], [q.tolist() for q in a.queue], 'batches left in the epoch')
    true(torch.equal(torch.randperm(64, generator=a.shuffle), torch.randperm(64, generator=b.shuffle)), 'The next epoch will be shuffled differently.', 'logic')

def hidden_losses_continue():
    _, want, _, got = _split()
    true(all(abs(p - q) < 1e-6 for p, q in zip(got, want)), 'After loading the losses are %s, without interruption they are %s. Think of dropout: where do its random numbers come from?' % ([round(v, 4) for v in got[:3]], [round(v, 4) for v in want[:3]]), 'logic')

def hidden_identical_weights():
    whole, _, b, _ = _split()
    true(all(torch.equal(p, q) for p, q in zip(whole.model.state_dict().values(), b.model.state_dict().values())), 'The final weights are not bitwise equal.', 'logic')

def hidden_at_an_epoch_boundary():
    _, want, _, got = _split(8, 6)
    true(all(abs(p - q) < 1e-6 for p, q in zip(got, want)), 'Resuming exactly between two epochs gives other losses.', 'logic')

--- hints
- Read `train` line by line and ask of each name: does the next step depend on its present value?
- Objects with state offer `state_dict()`. A `torch.Generator` offers `get_state()` and `set_state()`.
- Dropout uses the global generator: `torch.get_rng_state()` and `torch.set_rng_state()`. Restore it last.

--- why
Training is a deterministic function of its state:

$$s_{t+1} = f(s_t)$$

A checkpoint is complete exactly when it contains all of $s_t$: weights, buffers, optimiser averages and step counts, schedule position, data position and random generators. If one part is missing, the loss usually shows a small jump after resuming. Such jumps are easy to blame on something else.

--- walkthrough
Adam without its averages starts again with bias correction at step 1, so its first steps are about as large as `lr` in every coordinate. That is the typical bump after a careless restart. The missing data position is quieter: some examples are seen twice and others never.

--- mistakes
- [api] Saving the model only.
- [logic] Restoring the random state and then creating a new model, whose initialisation uses up random numbers.

--- faster
Write to a temporary file and rename it. A crash during saving then cannot destroy the last good checkpoint.

--- further
- On a GPU you also need `torch.cuda.get_rng_state_all()`, and with mixed precision the state of the scaler.

--- wrong logic
import torch
import torch.nn as nn
class Run:
    def __init__(self, seed):
        data = torch.Generator().manual_seed(123)
        self.x = torch.randn(64, 4, generator=data); self.y = self.x[:, :1].sin() + self.x[:, 1:2] ** 2
        torch.manual_seed(seed)
        self.model = nn.Sequential(nn.Linear(4, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 1))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-2)
        self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=40)
        self.shuffle = torch.Generator().manual_seed(seed); self.queue = []; self.step = 0
    def train(self, n):
        out = []
        for _ in range(n):
            if not self.queue: self.queue = list(torch.randperm(64, generator=self.shuffle).split(16))
            i = self.queue.pop(0)
            loss = ((self.model(self.x[i]) - self.y[i]) ** 2).mean()
            self.opt.zero_grad(); loss.backward(); self.opt.step(); self.sched.step(); self.step += 1; out.append(loss.item())
        return out
    def save(self, file):
        torch.save({'m': self.model.state_dict(), 'o': self.opt.state_dict(), 's': self.sched.state_dict(), 'n': self.step}, file)
    def load(self, file):
        s = torch.load(file)
        self.model.load_state_dict(s['m']); self.opt.load_state_dict(s['o']); self.sched.load_state_dict(s['s']); self.step = s['n']

=== problem whole-trainer
title: Everything, from an empty page
node: chain.train
also: average.train descend.train hold.train descend.torch
stage: blind
load: 5/5
minutes: 45
tags: logic math grad api

--- brief
Write `train(model, x, y, cfg)` and return `(history, ema)`. `cfg` is a dict with `steps, batch, accum, lr, warmup, decay, max_norm, ema, seed`.

- **Data**: a `torch.Generator` seeded with `seed` makes one `randperm` per epoch. Split it into batches of `batch` and drop an incomplete last one.
- **Accumulation**: each update uses one batch, cut into `accum` equal parts. The gradient is that of the mean cross-entropy over the batch.
- **AdamW** with its default betas. `decay` applies only to tensors with two or more axes, others get 0.
- **Rate** for update $i$ from 0: `lr * (i + 1) / warmup` while `i < warmup`. Then a half cosine that would be at the peak at update `warmup - 1` and reaches 0 at update `steps - 1`.
- **Clipping** of the global norm to `max_norm`.
- **EMA**: a copy of the model. After update $i$, every parameter moves by $a \leftarrow d\,a + (1-d)\,p$ with $d = \min(\text{ema}, \frac{1+i}{10+i})$. Buffers are copied. Return it in evaluation mode, without gradients.
- `history`: one dict per update with floats `loss` (batch mean), `lr`, and `norm` (before clipping).

The model is trained in training mode.

--- goals
- Combine seven parts that you have built one by one
- Get their order right without a template

--- starter
# Write train(model, x, y, cfg) here.

--- solution
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def _rate(i, cfg):
    if i < cfg['warmup']:
        return cfg['lr'] * (i + 1) / cfg['warmup']
    t = (i - cfg['warmup'] + 1) / (cfg['steps'] - cfg['warmup'])
    return cfg['lr'] * 0.5 * (1 + math.cos(math.pi * t))

def _batches(n, size, seed):
    g = torch.Generator().manual_seed(seed)
    while True:
        order = torch.randperm(n, generator=g)
        for k in range(n // size):
            yield order[k * size:(k + 1) * size]

def train(model, x, y, cfg):
    params = list(model.parameters())
    opt = torch.optim.AdamW([
        {'params': [p for p in params if p.dim() >= 2], 'weight_decay': cfg['decay']},
        {'params': [p for p in params if p.dim() < 2], 'weight_decay': 0.0}], lr=cfg['lr'])
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    data, history = _batches(len(x), cfg['batch'], cfg['seed']), []
    model.train()
    for i in range(cfg['steps']):
        lr = _rate(i, cfg)
        for group in opt.param_groups:
            group['lr'] = lr
        opt.zero_grad()
        total = 0.0
        for part in next(data).chunk(cfg['accum']):
            loss = F.cross_entropy(model(x[part]), y[part]) / cfg['accum']     # equal parts, equal weights
            loss.backward()
            total += loss.item()
        norm = nn.utils.clip_grad_norm_(params, cfg['max_norm'])
        opt.step()
        d = min(cfg['ema'], (1 + i) / (10 + i))
        with torch.no_grad():
            for a, p in zip(ema.parameters(), params):
                a.mul_(d).add_(p, alpha=1 - d)
            for a, b in zip(ema.buffers(), model.buffers()):
                a.copy_(b)
        history.append({'loss': total, 'lr': lr, 'norm': float(norm)})
    return history, ema

--- tests
import copy, math, torch
import torch.nn as nn
import torch.nn.functional as F

CFG = dict(steps=12, batch=12, accum=3, lr=1e-2, warmup=4, decay=.1, max_norm=.5, ema=.9, seed=3)

def _model(norm=False):
    return nn.Sequential(nn.Linear(4, 16), nn.BatchNorm1d(16) if norm else nn.Tanh(), nn.Linear(16, 3))

def _pair(norm=False, **over):
    a = _model(norm); b = copy.deepcopy(a)
    x, y = torch.randn(40, 4) * 2, torch.randint(3, (40,))
    c = dict(CFG, **over)
    return a, train(a, x, y, dict(c)), b, ref.train(b, x, y, dict(c)), x, y

def _col(h, k):
    return [e[k] for e in h]

def test_rates():
    _, (h, _), *_ = _pair()
    want = [ref._rate(i, CFG) for i in range(12)]
    eq(len(h), 12, 'entries in the history')
    close(_col(h, 'lr'), want, tol=1e-6, msg='learning rates')

def test_first_update():
    a, (h, _), b, (g, _), *_ = _pair()
    close(h[0]['loss'], g[0]['loss'], msg='loss of the first batch. Check the order of the data')
    close(h[0]['norm'], g[0]['norm'], msg='gradient norm of the first batch. Check the weights of the parts')

def test_final_weights():
    a, _, b, _, *_ = _pair()
    close(a[0].weight, b[0].weight, msg='weight of the first layer after 12 updates')

def test_ema():
    _, (_, e), _, (_, f), *_ = _pair()
    true(not e.training, 'The averaged model should be in evaluation mode.', 'api')
    close(e[0].weight, f[0].weight, msg='averaged weight')

def hidden_no_accumulation():
    a, (h, _), b, (g, _), *_ = _pair(accum=1)
    close(_col(h, 'loss'), _col(g, 'loss'), msg='losses with accum = 1')

def hidden_accumulation_is_exact():
    torch.manual_seed(5); a, *_ = _pair(accum=1)
    torch.manual_seed(5); b, *_ = _pair(accum=4)
    close(a[2].weight, b[2].weight, tol=1e-3, msg='accum = 1 against accum = 4')

def hidden_bias_is_not_decayed():
    a, _, b, _, *_ = _pair(decay=5.)
    close(a[0].bias, b[0].bias, msg='bias with a strong weight decay')
    close(a[0].weight, b[0].weight, msg='weight with a strong weight decay')

def hidden_buffers_are_copied():
    a, (_, e), *_ = _pair(norm=True)
    close(e[1].running_mean, a[1].running_mean, msg='batch norm statistics of the averaged model')

def hidden_ema_is_frozen():
    _, (_, e), *_ = _pair()
    true(not any(p.requires_grad for p in e.parameters()), 'The averaged model should not require gradients.', 'grad')

def hidden_plain_floats():
    _, (h, _), *_ = _pair()
    true(all(type(v) is float for r in h for v in r.values()), 'History should hold plain floats.', 'api')

--- hints
- Write four small pieces first: a function for the rate, an endless generator of index batches, the parameter groups, the averaging. The loop is then short.
- Order inside one update: set the rate, zero, forward and backward for each part, clip, step, average.
- With equal parts, divide each part's mean loss by `accum`. The cosine's progress is `(i - warmup + 1) / (steps - warmup)`.

--- why
No piece is new. The difficulty lies in the dependencies: clipping needs the complete gradient, the average needs the new weights, the rate must be set before the step. Drawing these arrows once is worth more than remembering a template.

--- walkthrough
The factor $\frac{1+i}{10+i}$ starts at 0.1 and grows. The average therefore forgets the random initial weights quickly and reaches its full memory of about $1/(1-\text{ema})$ updates only later. It plays the same role as Adam's bias correction.

--- mistakes
- [math] Averaging the losses of the parts and calling `backward()` on each without the factor `1 / accum`.
- [logic] Applying the decay to all parameters.
- [grad] Averaging without `no_grad()`, which builds a graph through all updates.

--- further
- Add resuming to this trainer, and test it with bitwise equality.
