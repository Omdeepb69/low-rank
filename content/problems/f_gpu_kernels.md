=== problem round-by-hand
title: Round a number the way the chip does
node: digits.gpu
also: digits.math
stage: scratch
load: 4/3
minutes: 20
tags: numerics math

--- brief
Implement `to_format(x, e, m)`: round a `float64` tensor to the nearest number that a format with `e` exponent bits and `m` stored fraction bits can hold. Return `float64`.

- `fp16` is `e=5, m=10`. `bf16` is `e=8, m=7`.
- The largest exponent is $E = 2^{e-1} - 1$ and the smallest normal one is $1 - E$.
- A number with exponent $k$ (so $2^k \le |x| < 2^{k+1}$) lies on a grid with spacing $2^{k-m}$.
- Below $2^{1-E}$ the grid stops getting finer. Its spacing stays at $2^{1-E-m}$ (subnormal numbers).
- Ties go to the even neighbour. `torch.round` already does that.
- What rounds to something larger than $(2 - 2^{-m})\,2^{E}$ becomes `inf` with its sign.

Zero stays zero. Do not cast to `torch.half` or `torch.bfloat16`. Then add `gap(x, e, m)`: the grid spacing at `x`.

--- goals
- Reduce every floating-point format to one idea: a grid whose spacing follows the exponent
- Know why bf16 rounds 1.001 away and fp16 overflows at 70 000

--- starter
import torch

def gap(x, e, m):
    raise NotImplementedError

def to_format(x, e, m):
    raise NotImplementedError

--- solution
import torch

def gap(x, e, m):
    E = 2 ** (e - 1) - 1
    k = torch.floor(torch.log2(x.abs().clamp(min=1e-300)))   # the exponent
    k = k.clamp(min=1 - E)                                   # subnormals share the finest grid
    return torch.pow(torch.tensor(2., dtype=torch.float64), k - m)

def to_format(x, e, m):
    E = 2 ** (e - 1) - 1
    g = gap(x, e, m)
    y = torch.round(x / g) * g
    big = (2 - 2.0 ** -m) * 2.0 ** E
    return torch.where(y.abs() > big, torch.sign(x) * float('inf'), y)

--- tests
def test_spacing_at_one():
    one = torch.tensor([1., 2., 1000.], dtype=torch.float64)
    close(gap(one, 5, 10), torch.tensor([2**-10, 2**-9, 0.5], dtype=torch.float64), tol=1e-9, msg='fp16 spacing')
    close(gap(one, 8, 7), torch.tensor([2**-7, 2**-6, 4.], dtype=torch.float64), tol=1e-9, msg='bf16 spacing')

def test_fp16():
    x = torch.randn(2000, dtype=torch.float64) * 100
    close(to_format(x, 5, 10), x.half().double(), tol=1e-9, msg='fp16')

def test_bf16():
    x = (torch.randn(2000) * 100)
    close(to_format(x.double(), 8, 7), x.bfloat16().double(), tol=1e-9, msg='bf16')

def hidden_tiny_values():
    x = torch.tensor([3e-8, 5e-8, 1e-6, 4.1e-5, 0., -2e-7], dtype=torch.float64)
    got, want = to_format(x, 5, 10), x.half().double()
    true(torch.equal(got, want), 'Tiny fp16 values differ. Below the smallest normal number the spacing must stop shrinking.', 'numerics')

def hidden_overflow():
    x = torch.tensor([65504., 65519., 65520., -1e6], dtype=torch.float64)
    got = to_format(x, 5, 10)
    true(got[0] == 65504 and got[1] == 65504, '65519 still rounds down to the largest fp16 number, 65504.', 'numerics')
    true(got[2] == float('inf') and got[3] == -float('inf'), 'Values that round past 65504 must become inf with the right sign.', 'numerics')

def hidden_ties_go_to_even():
    x = torch.tensor([1 + 2**-11, 1 + 3 * 2**-11], dtype=torch.float64)
    close((to_format(x, 5, 10) - 1) * 2**10, torch.tensor([0., 2.]), msg='ties, in units of the spacing')

--- hints
- The exponent is `floor(log2(|x|))`. Avoid `log2(0)` with a clamp.
- Once you have the spacing `g`, rounding is `round(x / g) * g`.
- Clamp the exponent from below at `1 - E`. That one line handles all subnormal numbers.

--- why
Relative error is at most half a spacing over the value:

$$\frac{|\mathrm{fl}(x) - x|}{|x|} \le 2^{-(m+1)}$$

For bf16 that is 1/256, about 0.4%. For fp16 it is 1/2048. The exponent bits decide the *range*, the fraction bits the *resolution*. bf16 has the exponent of fp32 and therefore its range, but fewer than three decimal digits.

--- walkthrough
Work in units of the spacing, round to an integer, go back. Overflow is checked after rounding, because 65519 is beyond the largest number, yet still closer to 65504 than to the next grid point 65536.

--- mistakes
- [numerics] Checking overflow before rounding.
- [numerics] Letting the exponent go below $1 - E$, which invents numbers fp16 does not have.
- [math] Truncating with `floor`. That doubles the worst error and gives it a direction, so it does not average out.

--- further
- fp8 comes in two kinds. Try `e=5, m=2` and `e=4, m=3`. The real E4M3 format gives up `inf` to reach 448, so its top end differs from this function.
- Sum 0.001 ten thousand times and round to bf16 after each step. Where does it stop growing?

--- wrong numerics
import torch
def gap(x, e, m):
    k = torch.floor(torch.log2(x.abs().clamp(min=1e-300)))
    return torch.pow(torch.tensor(2., dtype=torch.float64), k - m)
def to_format(x, e, m):
    g = gap(x, e, m)
    return torch.round(x / g) * g

=== problem broken-loss-scaler
title: The loss scaler that ruins the weights
node: digits.gpu
also: digits.train chain.train
stage: debug
load: 3/3
minutes: 16
tags: numerics logic grad

--- brief
fp16 cannot hold gradients below about $6\cdot10^{-8}$, so they are computed from a loss multiplied by a large scale. A colleague wrote this dynamic scaler. Training runs, then the weights turn into `nan`.

What it should do:

- `scale(loss)` returns `loss * self.s`.
- `step(opt, params, max_norm=None)`:
  - divide all gradients by `self.s`
  - if any gradient is not finite: **skip** the optimiser step, multiply the scale by `backoff`, restart the counter of good steps, return `False`
  - otherwise clip to `max_norm` if given, step, count one good step, and after `interval` good steps in a row multiply the scale by `growth` and restart the counter. Return `True`.

Find and repair the three faults. Parameters whose `.grad` is `None` may occur.

--- goals
- Keep the order: unscale, check, clip, step
- Understand why a skipped step is cheaper than a poisoned weight

--- starter
import torch

class LossScaler:
    def __init__(self, init=2.0 ** 16, growth=2.0, backoff=0.5, interval=2000):
        self.s, self.growth, self.backoff, self.interval = init, growth, backoff, interval
        self.good = 0

    def scale(self, loss):
        return loss * self.s

    def step(self, opt, params, max_norm=None):
        grads = [p.grad for p in params if p.grad is not None]
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(params, max_norm)
        for g in grads:
            g.div_(self.s)
        finite = all(not torch.isnan(g).any() for g in grads)
        if not finite:
            self.s *= self.backoff
            return False
        opt.step()
        self.good += 1
        if self.good == self.interval:
            self.s *= self.growth
            self.good = 0
        return True

--- solution
import torch

class LossScaler:
    def __init__(self, init=2.0 ** 16, growth=2.0, backoff=0.5, interval=2000):
        self.s, self.growth, self.backoff, self.interval = init, growth, backoff, interval
        self.good = 0

    def scale(self, loss):
        return loss * self.s

    def step(self, opt, params, max_norm=None):
        grads = [p.grad for p in params if p.grad is not None]
        for g in grads:
            g.div_(self.s)                                    # 1. unscale, so norms mean something
        if not all(torch.isfinite(g).all() for g in grads):   # 2. inf counts as well as nan
            self.s *= self.backoff
            self.good = 0                                     # 3. "in a row" starts again
            return False
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(params, max_norm)
        opt.step()
        self.good += 1
        if self.good == self.interval:
            self.s *= self.growth
            self.good = 0
        return True

--- tests
def make(grad, **kw):
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor(grad)
    return p, torch.optim.SGD([p], lr=1.0), LossScaler(**kw)

def test_plain_step():
    p, opt, s = make([8., 16.], init=8.)
    true(s.step(opt, [p]) is True, 'A finite gradient should give a step and return True.')
    close(p, torch.tensor([-1., -2.]), msg='weights after one step')

def test_inf_is_skipped():
    p, opt, s = make([float('inf'), 1.], init=8.)
    true(s.step(opt, [p]) is False, 'An infinite gradient went into the weights. isnan does not catch inf.', 'numerics')
    close(p, torch.zeros(2), msg='weights must not move')
    eq(s.s, 4., 'scale after an overflow')

def hidden_clip_after_unscaling():
    p, opt, s = make([300., 400.], init=1000.)
    s.step(opt, [p], max_norm=1.0)
    true(p.abs().max() > 0.1, 'The step is far too small. The norm was measured on scaled gradients.', 'grad')
    close(p, torch.tensor([-0.3, -0.4]), msg='a gradient of norm 0.5 needs no clipping')

def hidden_good_steps_in_a_row():
    p, opt, s = make([1., 1.], init=8., interval=2)
    s.step(opt, [p])
    p.grad = torch.tensor([float('inf'), 0.]); s.step(opt, [p])
    p.grad = torch.tensor([1., 1.]); s.step(opt, [p])
    eq(s.s, 4., 'scale after good, overflow, good with interval 2')
    p.grad = torch.tensor([1., 1.]); s.step(opt, [p])
    eq(s.s, 8., 'scale after two good steps in a row')

def hidden_missing_grads():
    p, opt, s = make([2., 2.], init=2.)
    q = torch.nn.Parameter(torch.ones(3))
    true(s.step(opt, [p, q]), 'A parameter without a gradient should simply be ignored.')

--- hints
- Run the visible test with `inf` in the gradient and look at what the check asks. `torch.isnan(inf)` is `False`.
- Which gradients does `clip_grad_norm_` see, scaled or unscaled ones?
- Read "in a row" again. What should happen to the counter after a skipped step?

--- why
Overflow in fp16 gives `inf` first. `nan` appears only one operation later, for example from `inf - inf`. So `isnan` arrives too late.

Clipping compares the norm with a threshold. Scaled gradients have a norm $s$ times too large, so everything gets clipped down to a length of $\mathrm{max\_norm}$, and dividing by $s$ afterwards leaves a step that is $s$ times too small.

--- walkthrough
The order is the whole algorithm: unscale, check, clip, step, update the scale. PyTorch's `GradScaler` follows it, which is why you must call `scaler.unscale_(opt)` before you clip.

--- mistakes
- [numerics] Checking for `nan` only.
- [grad] Clipping before unscaling.
- [logic] Growing the scale although overflows keep happening, because the counter was never restarted.

--- further
- With bf16 you rarely need any of this. Which property of the format makes the difference?
- What happens to Adam's running averages when a step is skipped, compared with a step on a zero gradient?

--- wrong grad
import torch
class LossScaler:
    def __init__(self, init=2.0 ** 16, growth=2.0, backoff=0.5, interval=2000):
        self.s, self.growth, self.backoff, self.interval = init, growth, backoff, interval
        self.good = 0
    def scale(self, loss): return loss * self.s
    def step(self, opt, params, max_norm=None):
        if max_norm is not None:
            torch.nn.utils.clip_grad_norm_(params, max_norm)
        grads = [p.grad for p in params if p.grad is not None]
        for g in grads: g.div_(self.s)
        if not all(torch.isfinite(g).all() for g in grads):
            self.s *= self.backoff; self.good = 0
            return False
        opt.step()
        self.good += 1
        if self.good == self.interval:
            self.s *= self.growth; self.good = 0
        return True

=== problem fuse-the-graph
title: Write a small fusion pass
node: compose.gpu
also: trade.gpu
stage: scratch
load: 4/3
minutes: 22
tags: logic concept

--- brief
A compiler such as `torch.compile` reads a program and merges operations into fewer kernels. Build a tiny one.

A program is a list of `(name, kind, inputs)` in execution order. `kind` is `'map'` (elementwise) or `'heavy'` (a matrix product, a sort). `inputs` are names of earlier operations or of external arrays. All arrays have the same size.

- `fuse(prog)` returns a list of groups, each a list of names. Go through the program once. A `'map'` joins the **latest** group if that group holds only `'map'` operations **and** shares data with it: the operation reads a result made in the group, or reads an array the group already reads. Everything else starts a new group.
- `traffic(prog, groups, outputs)`: how many arrays move between memory and chip. For each group count every distinct array it reads that was made outside the group, plus every result that a later group reads or that is listed in `outputs`.

--- goals
- Understand fusion as bookkeeping: which arrays never need to touch memory?
- Predict the gain of a compiler from the graph

--- starter
def fuse(prog):
    raise NotImplementedError

def traffic(prog, groups, outputs):
    raise NotImplementedError

--- solution
def fuse(prog):
    kind = {n: k for n, k, _ in prog}
    groups, reads = [], set()
    for name, k, inputs in prog:
        last = groups[-1] if groups else []
        fits = k == 'map' and last and all(kind[n] == 'map' for n in last)
        if fits and any(i in last or i in reads for i in inputs):
            last.append(name)
            reads |= set(inputs)
        else:
            groups.append([name])
            reads = set(inputs)
    return groups

def traffic(prog, groups, outputs):
    inputs = {n: set(i) for n, _, i in prog}
    total = 0
    for g in groups:
        inside = set(g)
        total += len(set().union(*(inputs[n] for n in g)) - inside)      # reads from memory
        needed = set(outputs).union(*(inputs[n] for n in inputs if n not in inside))
        total += len(inside & needed)                                    # writes to memory
    return total

--- tests
CHAIN = [('a', 'map', ['x']), ('b', 'map', ['a']), ('c', 'map', ['b', 'x'])]
MIX = [('h', 'heavy', ['x', 'w']), ('u', 'map', ['h']), ('v', 'map', ['h', 'u']), ('o', 'heavy', ['v', 'w2']), ('r', 'map', ['o', 'x'])]

def test_chain_becomes_one_kernel():
    eq(fuse(CHAIN), [['a', 'b', 'c']], 'groups')
    eq(traffic(CHAIN, [['a'], ['b'], ['c']], ['c']), 7, 'arrays moved without fusion')
    eq(traffic(CHAIN, fuse(CHAIN), ['c']), 2, 'arrays moved with fusion')

def test_heavy_operations_split():
    eq(fuse(MIX), [['h'], ['u', 'v'], ['o'], ['r']], 'groups')

def hidden_mixed_traffic():
    eq(traffic(MIX, fuse(MIX), ['r']), 11, 'arrays moved in the mixed program')

def hidden_shared_input():
    p = [('a', 'map', ['x']), ('b', 'map', ['x']), ('c', 'map', ['y'])]
    eq(fuse(p), [['a', 'b'], ['c']], 'two operations that read x can share one read, c has nothing in common')
    eq(traffic(p, fuse(p), ['a', 'b', 'c']), 5, 'arrays moved')

def hidden_intermediate_output():
    eq(traffic(CHAIN, [['a', 'b', 'c']], ['a', 'c']), 3, 'a is requested as an output, so it must be written')

--- hints
- Keep two things for the open group: its names, and the set of arrays it reads.
- For the reads of a group: the union of all inputs of its members, minus the names made inside.
- For the writes: a member counts if it is in `outputs` or among the inputs of any operation outside the group.

--- why
Each unfused elementwise kernel does very little arithmetic per byte, so its time is its traffic. Fusing a chain of $k$ one-input operations goes from $2k$ array transfers to 2. The intermediate results live in registers for a few cycles and never reach memory.

The arithmetic is unchanged. Only the grouping is.

--- walkthrough
`fuse` is greedy and looks only at the latest group, so one matrix product between two maps separates them. Real compilers reorder operations and also attach maps to the end of a reduction. `traffic` never looks at `kind`: once the groups are given, the cost follows from the data flow alone.

--- mistakes
- [logic] Counting an array twice because two members of a group read it. One load serves both.
- [logic] Forgetting results that are both used inside the group and requested outside.

--- further
- Reorder `MIX` by hand so that more operations fuse. Is that always legal?
- Printing a tensor in the middle of a compiled function forces it into memory. Which part of `traffic` models that?

--- wrong logic
def fuse(prog):
    groups = []
    for name, k, inputs in prog:
        if k == 'map' and groups and any(i in groups[-1] for i in inputs):
            groups[-1].append(name)
        else:
            groups.append([name])
    return groups
def traffic(prog, groups, outputs):
    inputs = {n: i for n, _, i in prog}
    return sum(sum(len([i for i in inputs[n] if i not in g]) for n in g) + 1 for g in groups)

=== problem one-buffer-adam
title: Two hundred tiny kernels, or one
node: compose.gpu
also: average.train view.torch
stage: optimize
load: 3/3
minutes: 18
tags: perf view

--- brief
Launching a GPU kernel costs a few microseconds, even if it only touches 10 numbers. This Adam step launches about eight kernels **per parameter tensor**. With hundreds of tensors the launches take longer than the maths.

Rewrite `FlatAdam` so that all parameters live in **one** buffer and a step is a handful of operations, whatever the number of tensors.

- `FlatAdam(params, lr, betas, eps)`: `params` is a list of leaf tensors with `requires_grad=True`. Keep the same tensor objects, but make each of them a view into one flat buffer.
- `step()`: same result as Adam with bias correction. Gradients must also be views into one flat buffer, so that `backward()` fills it.
- `zero_grad()`: one operation. It must keep the views alive.

The starter is correct but slow. The test allows 40 operations for a step with 100 tensors.

--- goals
- Trade many small kernels for one large one
- Use views so that no copying is needed between the two worlds

--- starter
import torch

class FlatAdam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.betas, self.eps, self.t = list(params), lr, betas, eps, 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        for p in self.params:
            p.grad = torch.zeros_like(p)

    def zero_grad(self):
        for p in self.params:
            p.grad.zero_()

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        for p, m, v in zip(self.params, self.m, self.v):
            m.mul_(b1).add_(p.grad, alpha=1 - b1)
            v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            mhat, vhat = m / (1 - b1 ** self.t), v / (1 - b2 ** self.t)
            p.sub_(self.lr * mhat / (vhat.sqrt() + self.eps))

--- solution
import torch

class FlatAdam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.betas, self.eps, self.t = list(params), lr, betas, eps, 0
        self.w = torch.cat([p.detach().reshape(-1) for p in self.params])   # one buffer for all weights
        self.g = torch.zeros_like(self.w)
        self.m, self.v = torch.zeros_like(self.w), torch.zeros_like(self.w)
        at = 0
        for p in self.params:
            n = p.numel()
            p.data = self.w[at:at + n].view(p.shape)     # same tensor object, new storage
            p.grad = self.g[at:at + n].view(p.shape)     # backward() adds into the buffer
            at += n

    def zero_grad(self):
        self.g.zero_()

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        self.m.mul_(b1).add_(self.g, alpha=1 - b1)
        self.v.mul_(b2).addcmul_(self.g, self.g, value=1 - b2)
        denom = (self.v / (1 - b2 ** self.t)).sqrt_().add_(self.eps)
        self.w.addcdiv_(self.m, denom, value=-self.lr / (1 - b1 ** self.t))

--- tests
def make(k=4):
    torch.manual_seed(1)
    return [torch.randn(3, i % 5 + 1).requires_grad_() for i in range(k)]

def loss_of(ps):
    return sum(((p - 1) ** 2).sum() * (i % 3 + 1) for i, p in enumerate(ps))

def test_same_result_as_torch():
    a, b = make(), make()
    mine, theirs = FlatAdam(a, lr=0.05), torch.optim.Adam(b, lr=0.05)
    for _ in range(5):
        mine.zero_grad(); loss_of(a).backward(); mine.step()
        theirs.zero_grad(); loss_of(b).backward(); theirs.step()
    for i, (p, q) in enumerate(zip(a, b)):
        close(p, q, tol=1e-4, msg='tensor %d after 5 steps' % i)

def test_few_operations():
    ps = make(100)
    opt = FlatAdam(ps)
    loss_of(ps).backward()
    n = ops(opt.step)
    true(n <= 40, 'One step dispatched %d operations for 100 tensors. The count must not grow with the number of tensors.' % n, 'perf')

def hidden_parameters_share_one_buffer():
    ps = make(6)
    ids = [id(p) for p in ps]
    opt = FlatAdam(ps)
    true([id(p) for p in opt.params] == ids, 'Keep the same tensor objects. The model still points to them.', 'view')
    true(ps[1].data_ptr() - ps[0].data_ptr() == ps[0].numel() * 4, 'Neighbouring parameters should be neighbours in one buffer.', 'view')

def hidden_zero_grad_keeps_the_views():
    ps = make(50)
    opt = FlatAdam(ps)
    loss_of(ps).backward()
    n = ops(opt.zero_grad)
    true(n <= 3, 'zero_grad dispatched %d operations.' % n, 'perf')
    loss_of(ps).backward()
    before = ps[7].detach().clone()
    opt.step()
    true((ps[7] - before).abs().max() > 0, 'After zero_grad the optimiser no longer sees new gradients.', 'view')

--- hints
- `torch.cat` of all flattened parameters gives the buffer. Then every parameter needs to look into it.
- `p.data = flat[a:b].view(p.shape)` swaps the storage under a tensor and keeps the object.
- If `p.grad` already exists, `backward()` adds into it in place. So give every parameter a gradient that is a view of a flat zero buffer.

--- why
Time per step is roughly launches times launch cost, plus bytes over bandwidth:

$$t \approx k\,t_0 + \frac{\mathrm{bytes}}{\mathrm{bw}}$$

The bytes are the same in both versions. Going from $k = 800$ to $k = 8$ removes the first term.

--- walkthrough
Views do all the work. The model reads and writes its usual tensors, autograd adds into the usual `.grad`, and the optimiser sees one long vector. ZeRO uses the same flat buffer, because a flat vector is easy to cut into equal shards.

--- mistakes
- [view] Setting gradients to `None`. The next backward pass then allocates new tensors outside the buffer.
- [view] Replacing the parameters by new objects, so the model and the optimiser no longer share them.
- [perf] Flattening the gradients with `torch.cat` in each step. Correct, but it copies everything again.

--- faster
`torch.optim.AdamW(params, fused=True)` in current PyTorch runs all tensors in fused kernels, without any flat buffer.

--- further
- Different weight decay for biases and weights now needs a mask or two buffers. Which would you choose?

=== problem read-the-timeline
title: Find the bottleneck in a trace
node: measure.gpu
also: split.gpu
stage: component
load: 3/3
minutes: 18
tags: logic math

--- brief
A profiler gives you events. Turn them into a verdict. Each event is a tuple `(stream, name, start, end)`. `stream` is `'cpu'` or `'gpu'`, and times are in milliseconds. Events on one stream **may overlap or be nested**.

- `busy(events, stream)`: total time during which at least one event runs on that stream. Overlapping time counts once.
- `utilisation(events)`: GPU busy time divided by the span from the earliest start to the latest end over **all** events.
- `verdict(events)`: if utilisation is at least 0.9, return `'gpu'`. Otherwise return the name of the CPU event that ran for the longest time **while the GPU was idle**, added up over all events with that name. If no CPU event overlaps idle time, return `None`.

--- goals
- Separate "the GPU is slow" from "the GPU is waiting"
- Blame the code that runs while the GPU idles, not the code that merely runs long

--- starter
def busy(events, stream):
    raise NotImplementedError

def utilisation(events):
    raise NotImplementedError

def verdict(events):
    raise NotImplementedError

--- solution
def merged(events, stream):
    out = []
    for a, b in sorted((s, e) for st, _, s, e in events if st == stream):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out

def busy(events, stream):
    return sum(b - a for a, b in merged(events, stream))

def utilisation(events):
    span = max(e[3] for e in events) - min(e[2] for e in events)
    return busy(events, 'gpu') / span

def verdict(events):
    if utilisation(events) >= 0.9:
        return 'gpu'
    gpu, blame = merged(events, 'gpu'), {}
    for st, name, s, e in events:
        if st == 'cpu':
            covered = sum(max(0, min(e, b) - max(s, a)) for a, b in gpu)
            blame[name] = blame.get(name, 0) + (e - s) - covered
    blame = {n: t for n, t in blame.items() if t > 0}
    return max(blame, key=blame.get) if blame else None

--- tests
SLOW_DATA = [('cpu', 'load batch', 0, 60), ('cpu', 'launch', 60, 65), ('gpu', 'forward', 62, 85), ('gpu', 'backward', 85, 120),
             ('cpu', 'load batch', 65, 170), ('cpu', 'launch', 170, 175), ('gpu', 'forward', 172, 200)]

def test_busy():
    eq(busy(SLOW_DATA, 'gpu'), 86, 'GPU busy time')
    close(utilisation(SLOW_DATA), 0.43, msg='utilisation')

def test_overlap_counts_once():
    eq(busy([('gpu', 'a', 0, 10), ('gpu', 'b', 5, 12), ('gpu', 'c', 6, 7)], 'gpu'), 12, 'overlapping kernels')

def test_verdict_names_the_loader():
    eq(verdict(SLOW_DATA), 'load batch', 'verdict')

def hidden_busy_gpu():
    ev = [('cpu', 'load batch', 0, 99), ('gpu', 'step', 2, 100)]
    eq(verdict(ev), 'gpu', 'the loader runs all the time, but the GPU never waits for it')

def hidden_blame_idle_time_only():
    ev = [('cpu', 'log', 0, 50), ('gpu', 'step', 0, 50), ('cpu', 'item', 50, 80), ('gpu', 'step', 80, 100)]
    eq(verdict(ev), 'item', 'log runs longer, but never while the GPU is idle')

def hidden_nothing_to_blame():
    eq(verdict([('gpu', 'a', 0, 10), ('gpu', 'b', 50, 60)]), None, 'no CPU events')

--- hints
- Sort the intervals by start. Merge the next one into the last if it begins before the last one ends.
- For the verdict, take each CPU event and subtract the part that lies inside a merged GPU interval.
- The overlap of `[s, e]` and `[a, b]` is `max(0, min(e, b) - max(s, a))`.

--- why
Amdahl's law sets the priority. If the GPU is busy for a fraction $u$ of the time, a perfect kernel that takes no time at all still leaves $1 - u$:

$$\mathrm{speedup} \le \frac{1}{1-u}$$

At $u = 0.43$ no kernel work can give more than a factor of 1.75.

--- walkthrough
In the example the loader works 165 ms in total, and 110 of those fall into GPU idle time. The launch events are short but also fall into idle time, and they lose clearly. Merging first matters, because nested events are normal in traces: `backward` contains hundreds of kernels.

--- mistakes
- [math] Adding all durations. Overlapping kernels then give a utilisation above 1.
- [logic] Blaming the longest CPU event. A long event that overlaps GPU work costs nothing.

--- further
- `nvidia-smi` shows "GPU utilisation 100%" when at least one kernel runs, however small. Which function here has the same weakness?

--- wrong logic
def busy(events, stream):
    return sum(e - s for st, _, s, e in events if st == stream)
def utilisation(events):
    return busy(events, 'gpu') / (max(e[3] for e in events) - min(e[2] for e in events))
def verdict(events):
    if utilisation(events) >= 0.9: return 'gpu'
    t = {}
    for st, n, s, e in events:
        if st == 'cpu': t[n] = t.get(n, 0) + e - s
    return max(t, key=t.get) if t else None
