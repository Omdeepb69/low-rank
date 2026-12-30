=== problem adam-moments
title: Two averages and an honest start
node: average.train
also: average.math
stage: component
load: 2/2
minutes: 10
tags: math index
paper: paper-adam

--- brief
Stage 1 of the Adam paper: the two estimates, without an optimiser.

`corrected_moments(grads, b1=0.9, b2=0.999)`: `grads` has shape `(steps, P)`, one gradient per step. Return `(m_hat, v_hat)`, both `(steps, P)`: the bias-corrected averages **after** each step.

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2$$
$$\hat m_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat v_t = \frac{v_t}{1-\beta_2^t}$$

with $m_0 = v_0 = 0$ and $t$ counted from 1. A loop over steps is fine.

`first_step_ratio(b1, b2)`: without the two corrections, the very first update would be larger or smaller than the corrected one. Return the factor $\frac{\text{uncorrected}}{\text{corrected}}$ as a float, ignoring $\varepsilon$.

--- goals
- Implement the recursion with the right step count
- Predict what happens if the correction is left out

--- starter
import torch

def corrected_moments(grads, b1=0.9, b2=0.999):
    raise NotImplementedError

def first_step_ratio(b1, b2):
    raise NotImplementedError

--- solution
import torch

def corrected_moments(grads, b1=0.9, b2=0.999):
    m, v = torch.zeros_like(grads[0]), torch.zeros_like(grads[0])
    ms, vs = [], []
    for t, g in enumerate(grads, start=1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        ms.append(m / (1 - b1 ** t))
        vs.append(v / (1 - b2 ** t))
    return torch.stack(ms), torch.stack(vs)

def first_step_ratio(b1, b2):
    # uncorrected: (1 - b1) g / sqrt((1 - b2) g^2).  corrected: g / |g|
    return (1 - b1) / (1 - b2) ** 0.5

--- tests
def test_first_step_is_the_gradient():
    g = torch.randn(1, 5)
    m, v = corrected_moments(g)
    close(m[0], g[0], msg='m_hat after one step')
    close(v[0], g[0] ** 2, tol=1e-4, msg='v_hat after one step')

def test_constant_gradient():
    m, v = corrected_moments(torch.full((20, 3), 4.))
    true(torch.allclose(m, torch.full((20, 3), 4.), atol=1e-3), 'For a constant gradient of 4 every m_hat should be 4. Check that t starts at 1.', 'math')
    close(v, torch.full((20, 3), 16.), tol=1e-3, msg='v_hat for a constant gradient')

def hidden_random():
    g = torch.randn(30, 4)
    a, b = corrected_moments(g, .8, .95), ref.corrected_moments(g, .8, .95)
    close(a[0], b[0], msg='m_hat'); close(a[1], b[1], msg='v_hat')

def hidden_ratio():
    close(first_step_ratio(.9, .999), 3.162278, tol=1e-3, msg='default betas')
    close(first_step_ratio(.9, .99), 1.0, tol=1e-3, msg='b2 = 0.99')

--- hints
- Keep `m` and `v` uncorrected in the recursion. Correct only the copy that you return.
- `enumerate(grads, start=1)` gives the right `t`.
- For the ratio, write down $m_1/\sqrt{v_1}$ with $m_1 = (1-\beta_1)g$ and $v_1 = (1-\beta_2)g^2$.

--- why
Unroll the recursion for a constant gradient:

$$m_t = (1-\beta_1)\,g\sum_{i=0}^{t-1}\beta_1^i = (1-\beta_1^t)\,g$$

The average starts at 0 and is too small by exactly the factor $1-\beta_1^t$. Dividing removes the bias. For $v$ this matters far longer: with $\beta_2 = 0.999$, the factor is still only 0.63 after 1000 steps.

--- walkthrough
With the default betas the uncorrected first step is about 3.2 times too large, not too small. Both averages are too small, but $v$ is much further from its target than $m$, and it sits in the denominator.

--- mistakes
- [math] Feeding the corrected value back into the recursion.
- [index] Counting `t` from 0. The first correction then divides by 0.

--- wrong math
import torch
def corrected_moments(grads, b1=0.9, b2=0.999):
    m, v = torch.zeros_like(grads[0]), torch.zeros_like(grads[0]); M, V = [], []
    for t, g in enumerate(grads, 1):
        m = (b1 * m + (1 - b1) * g) / (1 - b1 ** t); v = (b2 * v + (1 - b2) * g ** 2) / (1 - b2 ** t)
        M.append(m); V.append(v)
    return torch.stack(M), torch.stack(V)
def first_step_ratio(b1, b2): return (1 - b1) / (1 - b2) ** .5

=== problem adam-from-the-algorithm
title: Algorithm 1, line by line
node: average.train
also: descend.torch
stage: scratch
load: 3/3
minutes: 16
tags: math numerics logic
paper: paper-adam

--- brief
Stage 2 of the Adam paper: the optimiser. Write

`Adam(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8)` with `step()` and `zero_grad()`.

$$\theta_t = \theta_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \varepsilon}$$

- It must follow `torch.optim.Adam` exactly.
- Each parameter has its **own** step count. It increases only when the parameter has a gradient. Parameters without one are skipped.
- Update parameters and state in place.

--- goals
- Turn an algorithm box into code that matches a reference
- Place the epsilon where it belongs

--- starter
import torch

class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError

    def zero_grad(self):
        raise NotImplementedError

--- solution
import torch

class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr, self.betas, self.eps = lr, betas, eps
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = [0] * len(self.params)

    @torch.no_grad()
    def step(self):
        b1, b2 = self.betas
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g, m, v = p.grad, self.m[i], self.v[i]
            self.t[i] += 1
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            m_hat = m / (1 - b1 ** self.t[i])
            v_hat = v / (1 - b2 ** self.t[i])
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))

    def zero_grad(self):
        for p in self.params:
            p.grad = None

--- tests
import copy
import torch.nn as nn

def _race(steps, **kw):
    a = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1)); b = copy.deepcopy(a)
    x, y = torch.randn(32, 4), torch.randn(32, 1)
    oa, ob = Adam(a.parameters(), **kw), torch.optim.Adam(b.parameters(), **kw)
    for _ in range(steps):
        for m, o in ((a, oa), (b, ob)):
            o.zero_grad(); ((m(x) - y) ** 2).mean().backward(); o.step()
    f = lambda m: torch.cat([p.detach().reshape(-1) for p in m.parameters()])
    return f(a), f(b)

def test_one_step():
    close(*_race(1, lr=.01), msg='parameters after one step')

def test_many_steps():
    close(*_race(40, lr=.01), msg='parameters after 40 steps')

def test_first_step_has_size_lr():
    p = torch.zeros(3, requires_grad=True)
    (p * torch.tensor([1e-3, 1., 1000.])).sum().backward()
    Adam([p], lr=.1).step()
    true(torch.allclose(p, torch.full((3,), -.1), atol=1e-5), 'The first step should be -lr in every coordinate, whatever the size of the gradient. Got %s.' % [round(v, 4) for v in p.tolist()], 'math')

def hidden_other_settings():
    close(*_race(15, lr=.02, betas=(.8, .95), eps=1e-3), msg='betas (0.8, 0.95) and eps 1e-3')

def hidden_missing_gradient():
    p, q = torch.ones(2, requires_grad=True), torch.ones(2, requires_grad=True)
    o = Adam([p, q], lr=.1)
    for _ in range(3):
        o.zero_grad(); p.sum().backward(); o.step()
    close(q, torch.ones(2), msg='a parameter without a gradient')
    o.zero_grad(); q.sum().backward(); o.step()
    true(abs(q[0].item() - .9) < 1e-4, 'The first real step of q should have size lr. Its step count must start when its first gradient arrives.', 'math')

def hidden_zero_gradient():
    p = torch.ones(2, requires_grad=True); (p * 0).sum().backward()
    Adam([p], lr=.1).step()
    close(p, torch.ones(2), msg='a gradient of exactly 0')

--- hints
- Start from your momentum class. You need two buffers and one counter per parameter.
- `v.addcmul_(g, g, value=1 - b2)` adds $(1-\beta_2)g^2$ in place.
- Take the root of $\hat v$ first, then add `eps`.

--- why
On the first step $\hat m = g$ and $\hat v = g^2$, so the update is $\eta\,g/|g|$: the sign of the gradient times the learning rate. This explains why a rate of 0.001 works for so many models. It is a statement about how far a weight may move, independent of the scale of the loss.

--- walkthrough
The state lives in tensors created once with `zeros_like`, so it has the parameter's dtype and device. PyTorch folds the two corrections into the step size to save work. The result is the same up to rounding.

--- mistakes
- [numerics] `sqrt(v_hat + eps)`. For small gradients this behaves very differently, because $\sqrt{10^{-8}} = 10^{-4}$.
- [math] One shared step count. A layer that gets its first gradient late is then corrected as if it were old.

--- faster
`torch.optim.Adam(..., fused=True)` in current PyTorch updates everything in one GPU kernel.

--- wrong math
import torch
class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.p = list(params); self.lr, self.b, self.e = lr, betas, eps
        self.m = [torch.zeros_like(p) for p in self.p]; self.v = [torch.zeros_like(p) for p in self.p]
    @torch.no_grad()
    def step(self):
        b1, b2 = self.b
        for p, m, v in zip(self.p, self.m, self.v):
            if p.grad is None: continue
            m.mul_(b1).add_(p.grad, alpha=1 - b1); v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
            p.sub_(self.lr * m / (v.sqrt() + self.e))
    def zero_grad(self):
        for p in self.p: p.grad = None

=== problem adamw-as-optimizer
title: Decay outside the average
node: average.train
also: hold.train compose.torch
stage: torch
load: 3/3
minutes: 18
tags: math api logic
paper: paper-adam

--- brief
Stage 3: the variant that everybody uses today, as a proper PyTorch optimiser.

With an L2 penalty the decay term $\lambda\theta$ becomes part of the gradient and is divided by $\sqrt{\hat v}$ like everything else. **AdamW** takes it out of the averages:

$$\theta \leftarrow (1 - \eta\lambda)\,\theta \;-\; \eta\,\frac{\hat m}{\sqrt{\hat v} + \varepsilon}$$

Write `AdamW(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)` as a subclass of `torch.optim.Optimizer`.

- Support parameter groups, each with its own settings.
- Keep the state in `self.state[p]`, created at the first step of `p`. Then `state_dict()` and `load_state_dict()` work without extra code.
- `step()` must agree with `torch.optim.AdamW`.

--- goals
- Use the machinery of `torch.optim.Optimizer`
- See the difference between a penalty and a decay

--- starter
import torch

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        raise NotImplementedError

--- solution
import torch

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (b1, b2) = group['lr'], group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                s = self.state[p]
                if not s:
                    s['step'], s['m'], s['v'] = 0, torch.zeros_like(p), torch.zeros_like(p)
                s['step'] += 1
                t = s['step']
                p.mul_(1 - lr * group['weight_decay'])                      # decay: only lr and lambda
                s['m'].mul_(b1).add_(p.grad, alpha=1 - b1)
                s['v'].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                denom = (s['v'] / (1 - b2 ** t)).sqrt_().add_(group['eps'])
                p.addcdiv_(s['m'], denom, value=-lr / (1 - b1 ** t))

--- tests
import copy
import torch.nn as nn

def _net():
    return nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))

def _train(m, o, x, y, steps):
    for _ in range(steps):
        o.zero_grad(); ((m(x) - y) ** 2).mean().backward(); o.step()

def _flat(m):
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])

def _groups(m):
    return [{'params': [m[0].weight, m[2].weight], 'weight_decay': .3}, {'params': [m[0].bias, m[2].bias], 'weight_decay': 0., 'lr': .003}]

def test_against_torch():
    a = _net(); b = copy.deepcopy(a); x, y = torch.randn(32, 4), torch.randn(32, 1)
    _train(a, AdamW(a.parameters(), lr=.01, weight_decay=.2), x, y, 25)
    _train(b, torch.optim.AdamW(b.parameters(), lr=.01, weight_decay=.2), x, y, 25)
    close(_flat(a), _flat(b), msg='parameters after 25 steps')

def test_decay_is_independent_of_the_gradient():
    p = torch.tensor([1., 1.], requires_grad=True)
    p.grad = torch.tensor([0., 0.])
    AdamW([p], lr=.1, weight_decay=.5).step()
    true(torch.allclose(p, torch.full((2,), .95)), 'With zero gradient the weight should shrink by the factor 1 - lr * decay = 0.95, got %.4f. The decay went through the averages.' % p[0].item(), 'math')

def test_groups():
    a = _net(); b = copy.deepcopy(a); x, y = torch.randn(32, 4), torch.randn(32, 1)
    _train(a, AdamW(_groups(a), lr=.01), x, y, 10)
    _train(b, torch.optim.AdamW(_groups(b), lr=.01), x, y, 10)
    close(_flat(a), _flat(b), msg='two groups with different settings')

def hidden_state_can_be_saved():
    a = _net(); x, y = torch.randn(32, 4), torch.randn(32, 1)
    oa = AdamW(a.parameters(), lr=.01); _train(a, oa, x, y, 5)
    b = copy.deepcopy(a); ob = AdamW(b.parameters(), lr=.01)
    true(len(oa.state_dict()['state']) == 4, 'state_dict() holds no averages. Keep them in self.state[p].', 'api')
    ob.load_state_dict(copy.deepcopy(oa.state_dict()))
    _train(a, oa, x, y, 5); _train(b, ob, x, y, 5)
    close(_flat(a), _flat(b), msg='training continued from a saved state')

def hidden_skips_missing_gradients():
    p = torch.ones(2, requires_grad=True)
    AdamW([p], lr=.1, weight_decay=.5).step()
    close(p, torch.ones(2), msg='a parameter without a gradient')

--- hints
- `self.param_groups` is a list of dicts that already contain your defaults. Loop over groups, then over `group['params']`.
- `self.state[p]` is an empty dict the first time. Fill it when `not s`.
- First `p.mul_(1 - lr * weight_decay)`, then the Adam step with averages that know nothing about the decay.

--- why
With an L2 penalty the gradient is $g + \lambda\theta$ and the decay part of the step is roughly

$$\eta\,\frac{\lambda\,\theta}{\sqrt{\hat v}}$$

Weights with large gradients are then regularised *less*. That is an accident and not a design. AdamW shrinks every weight by the same factor $1-\eta\lambda$. For plain SGD the two versions are identical, which is why nobody noticed for years.

--- walkthrough
The base class handles groups, `zero_grad` and saving. You only write the arithmetic. `addcdiv_` computes `p += value * m / denom` in one call. The decay uses the *current* learning rate, so a schedule cools it down as well.

--- mistakes
- [math] Adding `weight_decay * p` to the gradient. That is Adam with L2.
- [api] Storing state in a list by position. Loading a checkpoint then loses it.

--- further
- Train a model with both variants at $\lambda = 0.1$ and compare the norm of weights that get large gradients with that of weights that get small ones.

--- wrong math
import torch
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g['betas']
            for p in g['params']:
                if p.grad is None: continue
                s = self.state[p]
                if not s: s['t'], s['m'], s['v'] = 0, torch.zeros_like(p), torch.zeros_like(p)
                s['t'] += 1; d = p.grad + g['weight_decay'] * p
                s['m'].mul_(b1).add_(d, alpha=1 - b1); s['v'].mul_(b2).addcmul_(d, d, value=1 - b2)
                p.sub_(g['lr'] * s['m'] / (1 - b1 ** s['t']) / ((s['v'] / (1 - b2 ** s['t'])).sqrt() + g['eps']))

=== problem batchnorm-two-lives
title: One layer, two behaviours
node: scale.train
also: compose.torch average.math
stage: torch
load: 3/2
minutes: 15
tags: math api shape
paper: paper-batchnorm

--- brief
Stage 1 of the batch normalisation paper. Write `BatchNorm(C, eps=1e-5, momentum=0.1)` as an `nn.Module` for inputs of shape $(\ax{B}, \ax{C})$. It must agree with `nn.BatchNorm1d`.

**In training:** normalise each feature with the mean and the variance of the batch (divide by $\ax{B}$), then apply the learned `weight` (start 1) and `bias` (start 0):

$$y = \gamma\,\frac{x - \mu_B}{\sqrt{\sigma_B^2 + \varepsilon}} + \beta$$

Also update the buffers `running_mean` (start 0) and `running_var` (start 1):

`running = (1 - momentum) * running + momentum * new`

For `running_var` the new value is the **unbiased** batch variance (divide by $\ax{B}-1$).

**In evaluation:** use the running statistics and change nothing.

--- goals
- Tell parameters, buffers and batch statistics apart
- Let `self.training` choose the behaviour

--- starter
import torch
import torch.nn as nn

class BatchNorm(nn.Module):
    def __init__(self, C, eps=1e-5, momentum=0.1):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class BatchNorm(nn.Module):
    def __init__(self, C, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight, self.bias = nn.Parameter(torch.ones(C)), nn.Parameter(torch.zeros(C))
        self.register_buffer('running_mean', torch.zeros(C))
        self.register_buffer('running_var', torch.ones(C))

    def forward(self, x):
        if self.training:
            mean, var = x.mean(0), x.var(0, unbiased=False)
            with torch.no_grad():                                  # statistics are not trained
                B = x.shape[0]
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(var * B / (B - 1), self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        return self.weight * (x - mean) / (var + self.eps).sqrt() + self.bias

--- tests
def _pair(C=5):
    a, b = BatchNorm(C), nn.BatchNorm1d(C)
    with torch.no_grad():
        w, s = torch.randn(C), torch.randn(C)
        a.weight.copy_(w); b.weight.copy_(w); a.bias.copy_(s); b.bias.copy_(s)
    return a, b

def test_training_output():
    a, b = _pair(); x = torch.randn(16, 5) * 3 + 1
    close(a(x), b(x), msg='output in training mode')

def test_running_statistics():
    a, b = _pair()
    for _ in range(3):
        x = torch.randn(4, 5) * 3 + 1; a(x); b(x)
    close(a.running_mean, b.running_mean, msg='running_mean after 3 batches')
    close(a.running_var, b.running_var, msg='running_var after 3 batches of 4')

def test_evaluation():
    a, b = _pair()
    x = torch.randn(16, 5) * 3 + 1; a(x); b(x); a.eval(); b.eval()
    z = torch.randn(1, 5)
    close(a(z), b(z), msg='one example in evaluation mode')
    before = a.running_mean.clone(); a(x)
    true(torch.equal(before, a.running_mean), 'Evaluation changed the running statistics.', 'api')

def hidden_state():
    m = BatchNorm(3)
    eq(sorted(n for n, _ in m.named_parameters()), ['bias', 'weight'], 'parameters')
    eq(sorted(n for n, _ in m.named_buffers()), ['running_mean', 'running_var'], 'buffers')

def hidden_gradient_flows_through_the_statistics():
    a, b = _pair()
    x = torch.randn(8, 5); u, v = x.clone().requires_grad_(), x.clone().requires_grad_()
    t = torch.randn(8, 5)
    (a(u) * t).sum().backward(); (b(v) * t).sum().backward()
    true(torch.allclose(u.grad, v.grad, atol=1e-4), 'The input gradient is wrong. The batch mean and variance depend on x and must stay in the graph.', 'grad')

def hidden_no_graph_in_buffers():
    a, _ = _pair(); a(torch.randn(8, 5, requires_grad=True))
    true(not a.running_mean.requires_grad and not a.running_var.requires_grad, 'The running statistics carry a graph. Update them under no_grad.', 'grad')

--- hints
- Two parameters, two buffers. `register_buffer` puts a tensor into the state without training it.
- `buffer.lerp_(new, momentum)` is `(1 - momentum) * buffer + momentum * new`, in place.
- Only the *update of the buffers* belongs under `no_grad`. The batch mean and variance themselves take part in the gradient.

--- why
In training each example is judged relative to its batch. In deployment there may be only one example, and its output must not depend on its neighbours. So the layer remembers an average of the statistics it has seen. The learned $\gamma$ and $\beta$ allow it to undo the normalisation, so the layer can still represent what the network could do before.

--- walkthrough
The momentum convention is the reverse of an optimiser's: 0.1 is the weight of the *new* value. The unbiased variance is used for the buffer because it estimates the variance of the whole data set. The biased one normalises the batch at hand exactly.

--- mistakes
- [grad] Detaching mean and variance. The paper stresses that gradients must flow through them, otherwise the optimiser and the normalisation work against each other.
- [math] Using the same variance in both places.

--- further
- Evaluate a trained model in training mode with batch size 2. What happens to the accuracy?

--- wrong grad
import torch
import torch.nn as nn
class BatchNorm(nn.Module):
    def __init__(self, C, eps=1e-5, momentum=0.1):
        super().__init__()
        self.e, self.m = eps, momentum
        self.weight, self.bias = nn.Parameter(torch.ones(C)), nn.Parameter(torch.zeros(C))
        self.register_buffer('running_mean', torch.zeros(C)); self.register_buffer('running_var', torch.ones(C))
    def forward(self, x):
        if self.training:
            d = x.detach(); mu, va = d.mean(0), d.var(0, unbiased=False)
            self.running_mean.lerp_(mu, self.m); self.running_var.lerp_(d.var(0), self.m)
        else: mu, va = self.running_mean, self.running_var
        return self.weight * (x - mu) / (va + self.e).sqrt() + self.bias

=== problem batchnorm-backward
title: The gradient through the batch
node: scale.train
also: chain.nets chain.math
stage: scratch
load: 4/3
minutes: 22
tags: math grad shape
paper: paper-batchnorm

--- brief
Stage 2 of the batch normalisation paper: the backward pass in section 3.

Forward, for $x$ of shape $(\ax{B}, \ax{C})$, with mean $\mu$ and variance $\sigma^2$ over the batch (divide by $\ax{B}$):

$$\hat x = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}}, \qquad y = \gamma\,\hat x + \beta$$

Write

- `forward(x, gamma, beta, eps=1e-5)`: return `(y, cache)`. You decide what `cache` holds.
- `backward(g, cache)`: `g` is $\partial L/\partial y$. Return `(dx, dgamma, dbeta)` with shapes `(B, C)`, `(C,)`, `(C,)`.

No autograd. Every $x_b$ influences every $y$ of its column, through $\mu$ and $\sigma^2$.

--- goals
- Handle a layer in which examples are coupled
- Simplify a long derivation into two readable lines

--- starter
import torch

def forward(x, gamma, beta, eps=1e-5):
    raise NotImplementedError

def backward(g, cache):
    raise NotImplementedError

--- solution
import torch

def forward(x, gamma, beta, eps=1e-5):
    centred = x - x.mean(0)
    std = (centred.pow(2).mean(0) + eps).sqrt()
    x_hat = centred / std
    return gamma * x_hat + beta, (x_hat, std, gamma)

def backward(g, cache):
    x_hat, std, gamma = cache
    dgamma, dbeta = (g * x_hat).sum(0), g.sum(0)
    d = g * gamma                                        # gradient with respect to x_hat
    # remove the part that a shift, and the part that a stretch, of the whole column would explain
    dx = (d - d.mean(0) - x_hat * (d * x_hat).mean(0)) / std
    return dx, dgamma, dbeta

--- tests
def _data(B=6, C=4):
    return torch.randn(B, C) * 2 + 1, torch.randn(C), torch.randn(C), torch.randn(B, C)

def _auto(x, a, b, g):
    x, a, b = (t.clone().double().requires_grad_() for t in (x, a, b))
    y = a * (x - x.mean(0)) / (x.var(0, unbiased=False) + 1e-5).sqrt() + b
    y.backward(g.double())
    return y.detach(), x.grad, a.grad, b.grad

def test_forward():
    x, a, b, g = _data()
    close(forward(x, a, b)[0], _auto(x, a, b, g)[0], msg='y')

def test_scale_and_shift():
    x, a, b, g = _data()
    _, da, db = backward(g, forward(x, a, b)[1])
    want = _auto(x, a, b, g)
    close(da, want[2], msg='dgamma'); close(db, want[3], msg='dbeta')

def test_input_gradient():
    x, a, b, g = _data()
    dx = backward(g, forward(x, a, b)[1])[0]
    true(torch.allclose(dx.double(), _auto(x, a, b, g)[1], atol=1e-4), 'dx is wrong. Did you count the paths through the mean and through the variance?', 'grad')

def hidden_shift_has_no_effect():
    x, a, b, g = _data()
    close(backward(g, forward(x, a, b)[1])[0].sum(0), torch.zeros(4), msg='sum of dx over the batch. Adding a constant to a column changes nothing')

def hidden_other_sizes():
    x, a, b, g = _data(32, 2)
    close(backward(g, forward(x, a, b)[1])[0], _auto(x, a, b, g)[1], tol=1e-3, msg='dx for a batch of 32')

--- hints
- Three paths lead from $x_b$ to the loss: directly through its own $\hat x_b$, through $\mu$, and through $\sigma^2$.
- With $d = \bar y\,\gamma$ and $s = \sqrt{\sigma^2+\varepsilon}$: the direct path gives $d/s$ and the path through $\mu$ gives $-\mathrm{mean}(d)/s$.
- The path through $\sigma^2$ gives $-\hat x\,\mathrm{mean}(d\,\hat x)/s$. Add the three.

--- why
With $s = \sqrt{\sigma^2 + \varepsilon}$ and $\partial s/\partial x_b = (x_b - \mu)/(\ax{B}\,s) = \hat x_b/\ax{B}$:

$$\bar x_b = \frac{1}{s}\Big(d_b - \frac1{\ax{B}}\sum_i d_i - \hat x_b\,\frac1{\ax{B}}\sum_i d_i \hat x_i\Big)$$

The two subtracted terms remove from $d$ everything that points along a common shift and along a common stretch. The layer cancels such changes, so they cannot lower the loss, and no gradient should ask for them.

--- walkthrough
The paper lists six equations. Substituted into each other, they shrink to this one line. The mean over the batch appears where gradients of different examples mix. That is why batch norm couples the examples in training.

--- mistakes
- [grad] Treating $\mu$ and $\sigma$ as constants: `dx = g * gamma / std`.
- [math] A path through $\mu$ inside $\sigma^2$ seems to be missing. It is zero, because the centred values add up to 0.

--- faster
Fusing forward and backward like this needs one cached tensor instead of the seven that a naive graph stores.

--- further
- Derive the same line for layer normalisation. What changes?

--- wrong grad
import torch
def forward(x, gamma, beta, eps=1e-5):
    s = (x.var(0, unbiased=False) + eps).sqrt(); h = (x - x.mean(0)) / s
    return gamma * h + beta, (h, s, gamma)
def backward(g, cache):
    h, s, a = cache
    return g * a / s, (g * h).sum(0), g.sum(0)
