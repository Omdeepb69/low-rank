=== problem forward-noising
title: Jump to any noise level in one step
node: noise.gen
also: noise.math scale.math
stage: component
load: 2/2
minutes: 14
tags: math shape index
paper: paper-ddpm

--- brief
The forward process mixes data with noise, a little per step: $x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon$. Gaussians stay Gaussian, so the whole chain collapses into one formula:

$$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon, \qquad \bar\alpha_t = \prod_{s\le t}(1-\beta_s)$$

- `linear_betas(N, lo=1e-4, hi=0.02)`: `N` evenly spaced values.
- `alpha_bar(betas)`: the cumulative product, $(N,)$.
- `q_sample(x0, t, eps, abar)`: `x0` $(\ax{B}, \dots)$ with **any** trailing axes, `t` $(\ax{B},)$ int64 indices into `abar`, `eps` like `x0`.
- `snr(abar)`: signal variance divided by noise variance, $(N,)$.

--- goals
- Replace a loop over noise steps by a closed form
- Pick one coefficient per example and broadcast it

--- starter
import torch

def linear_betas(N, lo=1e-4, hi=0.02):
    raise NotImplementedError

def alpha_bar(betas):
    raise NotImplementedError

def q_sample(x0, t, eps, abar):
    raise NotImplementedError

def snr(abar):
    raise NotImplementedError

--- solution
import torch

def linear_betas(N, lo=1e-4, hi=0.02):
    return torch.linspace(lo, hi, N)

def alpha_bar(betas):
    return (1 - betas).cumprod(dim=0)

def q_sample(x0, t, eps, abar):
    a = abar[t].view(-1, *[1] * (x0.dim() - 1))          # (B, 1, 1, ...)
    return a.sqrt() * x0 + (1 - a).sqrt() * eps

def snr(abar):
    return abar / (1 - abar)

--- tests
def test_schedule():
    b = linear_betas(1000)
    close(b[[0, -1]], torch.tensor([1e-4, 0.02]), tol=1e-7, msg='first and last beta')
    a = alpha_bar(torch.tensor([.1, .2, .5]))
    close(a, torch.tensor([.9, .72, .36]), msg='alpha_bar')

def test_by_hand():
    got = q_sample(torch.tensor([[10.]]), torch.tensor([1]), torch.tensor([[1.]]), torch.tensor([.9, .64]))
    close(got, torch.tensor([[8.6]]), msg='0.8 * 10 + 0.6 * 1')

def test_images_with_different_times():
    abar = alpha_bar(linear_betas(100))
    x, e, t = torch.randn(3, 2, 4, 4), torch.randn(3, 2, 4, 4), torch.tensor([0, 50, 99])
    got = q_sample(x, t, e, abar)
    shape(got, (3, 2, 4, 4), 'noisy images')
    for i in range(3):
        close(got[i], abar[t[i]].sqrt() * x[i] + (1 - abar[t[i]]).sqrt() * e[i], msg='image %d' % i)

def hidden_matches_the_chain():
    betas = torch.tensor([.1, .2, .3])
    x = torch.full((200000,), 2.)
    for b in betas:
        x = (1 - b).sqrt() * x + b.sqrt() * torch.randn_like(x)
    y = q_sample(torch.full((200000, 1), 2.), torch.full((200000,), 2, dtype=torch.long), torch.randn(200000, 1), alpha_bar(betas))
    close(y.mean(), x.mean(), tol=0.01, msg='mean after three steps')
    close(y.std(), x.std(), tol=0.01, msg='standard deviation after three steps')

def hidden_variance_is_kept():
    a = alpha_bar(linear_betas(1000))
    x, e = torch.randn(1000, 500), torch.randn(1000, 500)
    v = q_sample(x, torch.arange(1000), e, a).var(1)
    true((v.mean() - 1).abs() < 0.02, 'Unit-variance data should keep variance 1 at every noise level.', 'math')

def hidden_snr():
    close(snr(torch.tensor([.5, .9])), torch.tensor([1., 9.]), msg='signal-to-noise ratio')

--- hints
- `cumprod` along time. Entry `t` already contains the factor of step `t`.
- `abar[t]` is $(\ax{B},)$. For images it must become $(\ax{B}, 1, 1, 1)$, and for vectors $(\ax{B}, 1)$.
- `abar[t].view(-1, *[1] * (x0.dim() - 1))` works for every shape.

--- why
Two steps in a row give $x_2 = \sqrt{\alpha_1\alpha_2}\,x_0 + \sqrt{\alpha_2\beta_1}\,\epsilon_1 + \sqrt{\beta_2}\,\epsilon_2$, with $\alpha = 1-\beta$. Independent Gaussians add their **variances**:

$$\alpha_2\beta_1 + \beta_2 = \alpha_2(1-\alpha_1) + 1 - \alpha_2 = 1 - \alpha_1\alpha_2$$

By induction the noise variance is always $1-\bar\alpha_t$.

--- walkthrough
The squares of the two coefficients add up to 1, so data with variance 1 keeps variance 1. The network sees inputs of the same size at every noise level. Training draws random `t` and never runs the chain.

--- mistakes
- [math] Forgetting the square roots. Variances mix linearly, amplitudes do not.
- [shape] Multiplying $(\ax{B},)$ with $(\ax{B}, \ax{C}, h, w)$ without a view. If the batch happens to equal the width, it runs and scales columns instead of images.

--- further
- Plot `snr` in logarithmic scale for the linear schedule. How many of the 1000 steps are nearly pure noise?
- Implement the cosine schedule $\bar\alpha_t = \cos^2(\frac{\pi}{2}\cdot\frac{t/N + 0.008}{1.008})$.

--- wrong math
import torch
def linear_betas(N, lo=1e-4, hi=0.02): return torch.linspace(lo, hi, N)
def alpha_bar(betas): return (1 - betas).cumprod(0)
def q_sample(x0, t, eps, abar):
    a = abar[t].view(-1, *[1] * (x0.dim() - 1))
    return a * x0 + (1 - a) * eps
def snr(abar): return abar / (1 - abar)

=== problem diffusion-loss
title: Train a network to name the noise
node: noise.gen
also: place.gen sample.train
stage: torch
load: 3/2
minutes: 14
tags: math shape logic
paper: paper-ddpm

--- brief
- `diffusion_loss(model, x0, abar, g=None)`: draw one `t` per example, uniform over all noise levels, and noise `eps`. Build $x_t$, call `model(x_t, t)`, and return the mean squared error to `eps`. Pass the generator `g` to both random calls: **first** `torch.randint`, **then** `torch.randn`.
- `x0_from_eps(xt, t, eps, abar)`: solve the forward formula for $x_0$.
- `eps_from_x0(xt, t, x0, abar)`: solve it for $\epsilon$.

Inputs have shape $(\ax{B}, \dots)$ with any trailing axes.

--- goals
- Turn a generative model into plain regression
- Convert between predicting the noise and predicting the image

--- starter
import torch
import torch.nn.functional as F

def diffusion_loss(model, x0, abar, g=None):
    raise NotImplementedError

def x0_from_eps(xt, t, eps, abar):
    raise NotImplementedError

def eps_from_x0(xt, t, x0, abar):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def _at(abar, t, like):
    return abar[t].view(-1, *[1] * (like.dim() - 1))

def diffusion_loss(model, x0, abar, g=None):
    t = torch.randint(0, len(abar), (len(x0),), generator=g)
    eps = torch.randn(x0.shape, generator=g)
    a = _at(abar, t, x0)
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
    return F.mse_loss(model(xt, t), eps)

def x0_from_eps(xt, t, eps, abar):
    a = _at(abar, t, xt)
    return (xt - (1 - a).sqrt() * eps) / a.sqrt()

def eps_from_x0(xt, t, x0, abar):
    a = _at(abar, t, xt)
    return (xt - a.sqrt() * x0) / (1 - a).sqrt()

--- tests
_abar = (1 - torch.linspace(1e-3, 0.2, 50)).cumprod(0)

def test_a_model_that_says_nothing():
    x = torch.randn(4000, 2)
    got = diffusion_loss(lambda x, t: torch.zeros_like(x), x, _abar)
    close(got, 1.0, tol=0.05, msg='predicting zero costs the variance of the noise')

def test_each_example_gets_its_own_time():
    seen = {}
    def spy(x, t):
        seen['x'], seen['t'] = x, t
        return torch.zeros_like(x)
    diffusion_loss(spy, torch.randn(64, 1, 4, 4), _abar)
    shape(seen['t'], (64,), 't')
    true(len(seen['t'].unique()) > 10, 'All examples share almost the same time. Draw one per example.', 'logic')
    true(seen['t'].max() >= 45 and seen['t'].min() <= 5, 'The times do not cover the whole schedule.', 'logic')

def test_conversions():
    x0, eps, t = torch.randn(5, 3), torch.randn(5, 3), torch.randint(0, 50, (5,))
    a = _abar[t][:, None]
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
    close(x0_from_eps(xt, t, eps, _abar), x0, tol=1e-3, msg='x0')
    close(eps_from_x0(xt, t, x0, _abar), eps, tol=1e-3, msg='eps')

def hidden_exact_loss():
    x = torch.randn(6, 1, 4, 4)
    f = lambda x, t: 0.3 * x + t.view(-1, 1, 1, 1) / 50
    close(diffusion_loss(f, x, _abar, torch.Generator().manual_seed(3)), ref.diffusion_loss(f, x, _abar, torch.Generator().manual_seed(3)), msg='loss with a fixed generator')

def hidden_perfect_model():
    x = torch.zeros(500, 2)
    f = lambda x, t: x / (1 - _abar[t][:, None]).sqrt()
    close(diffusion_loss(f, x, _abar), 0.0, tol=1e-6, msg='for data that is always zero, the noise can be read off')

--- hints
- Four lines: draw `t`, draw `eps`, mix, compare. No loop over time.
- `torch.randint(0, len(abar), (B,), generator=g)`, then `torch.randn(x0.shape, generator=g)`.
- For the conversions treat $x_t = \sqrt{\bar\alpha}\,x_0 + \sqrt{1-\bar\alpha}\,\epsilon$ as an equation with one unknown.

--- why
The exact variational bound is a weighted sum of these squared errors. DDPM drops the weights, which puts less emphasis on the nearly clean levels and more on the hard ones. Samples get better, although the bound gets slightly worse.

Given $x_t$, the best prediction is the **average** noise that could have produced it. That average is the score up to a factor:

$$\nabla_{x}\log p_t(x) = -\frac{\mathbb{E}[\epsilon \mid x_t = x]}{\sqrt{1-\bar\alpha_t}}$$

--- walkthrough
Each batch contains all noise levels, so one step trains the network a little at each of them. Predicting $x_0$ or $\epsilon$ is the same information, but the errors are weighted differently: near pure noise a tiny error in $\epsilon$ becomes a huge error in $x_0$.

--- mistakes
- [logic] One `t` for the whole batch. It is unbiased and very noisy.
- [math] Comparing the output with `x0` while sampling as if it were noise.

--- further
- Record the loss for each `t` separately. At which end is it close to 1, and at which close to 0? Which one is hard?

--- wrong logic
import torch
import torch.nn.functional as F
def _at(abar, t, like): return abar[t].view(-1, *[1] * (like.dim() - 1))
def diffusion_loss(model, x0, abar, g=None):
    t = torch.randint(0, len(abar), (1,), generator=g).expand(len(x0))
    eps = torch.randn(x0.shape, generator=g)
    a = _at(abar, t, x0)
    return F.mse_loss(model(a.sqrt() * x0 + (1 - a).sqrt() * eps, t), eps)
def x0_from_eps(xt, t, eps, abar):
    a = _at(abar, t, xt)
    return (xt - (1 - a).sqrt() * eps) / a.sqrt()
def eps_from_x0(xt, t, x0, abar):
    a = _at(abar, t, xt)
    return (xt - a.sqrt() * x0) / (1 - a).sqrt()

=== problem ddpm-reverse-step
title: One step back towards the data
node: noise.gen
also: noise.math sample.gen
stage: scratch
load: 4/3
minutes: 22
tags: math index numerics
paper: paper-ddpm

--- brief
Write the DDPM sampler. Times run from 0 (least noise) to $N-1$. Here $\alpha_t = 1-\beta_t$.

- `reverse_mean(xt, eps, t, betas)`: `t` is one int, for the whole batch.

$$\mu = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon\right)$$

- `posterior_var(t, betas)`: $\tilde\beta_t = \dfrac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t$ with $\bar\alpha_{-1} = 1$. Return a float.
- `sample(model, shape, betas, g)`: start from noise and walk from $t = N-1$ to 0. At each step call `model(x, t)` with `t` as an int64 tensor $(\ax{B},)$, and add $\sqrt{\tilde\beta_t}\,z$ with fresh noise, except at $t = 0$. All noise comes from the generator `g`. No gradients.

--- goals
- Turn a noise predictor into a sampler
- Get both ends of the loop right

--- starter
import torch

def reverse_mean(xt, eps, t, betas):
    raise NotImplementedError

def posterior_var(t, betas):
    raise NotImplementedError

def sample(model, shape, betas, g):
    raise NotImplementedError

--- solution
import torch

def reverse_mean(xt, eps, t, betas):
    abar = (1 - betas).cumprod(0)
    return (xt - betas[t] / (1 - abar[t]).sqrt() * eps) / (1 - betas[t]).sqrt()

def posterior_var(t, betas):
    abar = (1 - betas).cumprod(0)
    before = abar[t - 1] if t > 0 else torch.tensor(1.)
    return float((1 - before) / (1 - abar[t]) * betas[t])

@torch.no_grad()
def sample(model, shape, betas, g):
    x = torch.randn(shape, generator=g)
    for t in reversed(range(len(betas))):
        eps = model(x, torch.full((shape[0],), t, dtype=torch.long))
        x = reverse_mean(x, eps, t, betas)
        if t > 0:
            x = x + posterior_var(t, betas) ** 0.5 * torch.randn(shape, generator=g)
    return x

--- tests
_betas = torch.linspace(1e-3, 0.2, 40)

def _oracle(mean, std):
    """The exact noise prediction when the data is one Gaussian blob."""
    abar = (1 - _betas).cumprod(0)
    def model(x, t):
        a = abar[t][:, None]
        return (1 - a).sqrt() * (x - a.sqrt() * mean) / (a * std ** 2 + 1 - a)
    return model

def test_variance_ends():
    close(posterior_var(0, _betas), 0.0, msg='no noise at the last step')
    b = torch.tensor([.1, .2])
    close(posterior_var(1, b), 0.1 / 0.28 * 0.2, msg='two-step schedule')

def test_mean_by_hand():
    b = torch.tensor([.19])
    got = reverse_mean(torch.tensor([[1.]]), torch.tensor([[.5]]), 0, b)
    close(got, torch.tensor([[(1 - .19 / .19 ** .5 * .5) / .9]]), msg='one step')

def test_true_noise_leads_to_the_true_mean():
    abar = (1 - _betas).cumprod(0)
    x0, eps, t = torch.randn(3, 2), torch.randn(3, 2), 7
    a, ap, b = abar[t], abar[t - 1], _betas[t]
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
    want = ap.sqrt() * b / (1 - a) * x0 + (1 - b).sqrt() * (1 - ap) / (1 - a) * xt
    close(reverse_mean(xt, eps, t, _betas), want, msg='mean of q(x_{t-1} | x_t, x_0)')

def hidden_samples_have_the_right_distribution():
    x = sample(_oracle(3.0, 0.5), (4000, 1), _betas, torch.Generator().manual_seed(0))
    close(x.mean(), 3.0, tol=0.02, msg='mean of the samples')
    close(x.std(), 0.5, tol=0.1, msg='standard deviation of the samples')

def hidden_deterministic_given_g():
    f = _oracle(0., 1.)
    a = sample(f, (5, 2), _betas, torch.Generator().manual_seed(1))
    b = sample(f, (5, 2), _betas, torch.Generator().manual_seed(1))
    true(torch.equal(a, b), 'Two runs with the same generator differ. Some noise does not come from g.', 'logic')
    close(a, ref.sample(f, (5, 2), _betas, torch.Generator().manual_seed(1)), tol=1e-3, msg='samples')

def hidden_time_argument():
    seen = []
    def f(x, t):
        seen.append((tuple(t.shape), t.dtype, int(t[0])))
        return torch.zeros_like(x)
    sample(f, (3, 2), _betas[:4], torch.Generator().manual_seed(0))
    eq([s[2] for s in seen], [3, 2, 1, 0], 'order of the times')
    eq(seen[0][0], (3,), 'shape of t')
    eq(seen[0][1], torch.int64, 'dtype of t')

--- hints
- `betas[t]` is the noise of one step, `abar[t]` belongs to the whole way. The formula uses both.
- `abar[t - 1]` with `t = 0` reads the **last** entry and raises no error. Handle that case.
- Loop with `for t in reversed(range(N))`, add noise only `if t > 0`, and wrap the function in `torch.no_grad()`.

--- why
Bayes gives the reverse step when the clean image is known: $q(x_{t-1}\mid x_t, x_0)$ is a Gaussian with mean

$$\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,x_0 + \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t$$

Substitute $x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon)/\sqrt{\bar\alpha_t}$ and it simplifies to the $\mu$ in the task. The network supplies the $\epsilon$ that nobody knows.

--- walkthrough
Why add noise while removing noise? The network predicts an average. Without the fresh noise, samples drift to the middle of the distribution and lose variety. At $t=0$ nothing follows that could remove it, so none is added.

--- mistakes
- [math] $\sqrt{\bar\alpha_t}$ in the denominator instead of $\sqrt{\alpha_t}$. This jumps instead of stepping, and values explode.
- [index] `abar[t-1]` at `t = 0`.
- [logic] Noise in the last step, which leaves a visible grain.

--- faster
Precompute all coefficients once as tables. A real sampler calls the network 1000 times, so everything else is negligible.

--- further
- Use only every fifth time with the same formula. Why does it fail, and what does DDIM do differently?

--- wrong logic
import torch
def reverse_mean(xt, eps, t, betas):
    abar = (1 - betas).cumprod(0)
    return (xt - betas[t] / (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()
def posterior_var(t, betas):
    abar = (1 - betas).cumprod(0)
    before = abar[t - 1] if t > 0 else torch.tensor(1.)
    return float((1 - before) / (1 - abar[t]) * betas[t])
@torch.no_grad()
def sample(model, shape, betas, g):
    x = torch.randn(shape, generator=g)
    for t in reversed(range(len(betas))):
        x = reverse_mean(x, model(x, torch.full((shape[0],), t).long()), t, betas)
        if t > 0:
            x = x + posterior_var(t, betas) ** 0.5 * torch.randn(shape, generator=g)
    return x

=== problem time-embedding
title: Tell the network how noisy its input is
node: place.gen
also: place.tfm
stage: scratch
load: 2/2
minutes: 12
tags: shape math api

--- brief
- `time_embedding(t, C, period=10000.0)`: `t` $(\ax{B},)$, ints or floats. `C` is even. Return $(\ax{B}, \ax{C})$, cosines in the first half and sines in the second:

$$\omega_i = \text{period}^{-i/(\ax{C}/2)}, \quad i = 0, \dots, \ax{C}/2 - 1$$

- `FiLM(C, D)`: conditions feature maps on an embedding. `forward(x, e)` with `x` $(\ax{B}, \ax{C}, h, w)$ and `e` $(\ax{B}, D)$ computes $x \cdot (1 + s) + b$. `s` and `b`, one number per channel each, come from **one** linear layer `self.proj` applied to `F.silu(e)`. That layer starts at zero.

--- goals
- Reuse the positional code for a number that is not a position in a sequence
- Condition a whole network on a vector

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

def time_embedding(t, C, period=10000.0):
    raise NotImplementedError

class FiLM(nn.Module):
    def __init__(self, C, D):
        super().__init__()

    def forward(self, x, e):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

def time_embedding(t, C, period=10000.0):
    half = C // 2
    freq = period ** (-torch.arange(half, dtype=torch.float32) / half)
    angle = t.float()[:, None] * freq                       # (B, C/2)
    return torch.cat([angle.cos(), angle.sin()], dim=-1)

class FiLM(nn.Module):
    def __init__(self, C, D):
        super().__init__()
        self.proj = nn.Linear(D, 2 * C)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, e):
        s, b = self.proj(F.silu(e))[:, :, None, None].chunk(2, dim=1)     # (B, C, 1, 1) each
        return x * (1 + s) + b

--- tests
def test_time_zero():
    close(time_embedding(torch.tensor([0]), 6), torch.tensor([[1., 1., 1., 0., 0., 0.]]), msg='t = 0')

def test_frequencies():
    e = time_embedding(torch.tensor([1.]), 4, period=100.0)
    a, b = torch.tensor(1.), torch.tensor(.1)
    close(e, torch.stack([a.cos(), b.cos(), a.sin(), b.sin()])[None], msg='t = 1, period 100')

def test_film_starts_neutral():
    x = torch.randn(2, 4, 5, 5)
    close(FiLM(4, 8)(x, torch.randn(2, 8)), x, msg='output before training')

def hidden_film_values():
    m = FiLM(3, 4)
    with torch.no_grad():
        m.proj.weight.normal_(); m.proj.bias.normal_()
    x, e = torch.randn(2, 3, 4, 5), torch.randn(2, 4)
    s, b = m.proj(F.silu(e)).chunk(2, -1)
    want = x * (1 + s.view(2, 3, 1, 1)) + b.view(2, 3, 1, 1)
    close(m(x, e), want, msg='scale first, shift second')

def hidden_neighbours_are_similar():
    e = F.normalize(time_embedding(torch.arange(1000), 64), dim=-1)
    true((e[500] @ e[501]) > (e[500] @ e[600]), 'Close times should have similar embeddings.', 'math')
    true(e.unique(dim=0).size(0) == 1000, 'Some times share the same embedding.', 'math')

--- hints
- One column of times against one row of frequencies gives a $(\ax{B}, \ax{C}/2)$ table of angles.
- `period ** (-torch.arange(half) / half)`: from 1 down to nearly `1 / period`.
- The linear layer returns $(\ax{B}, 2\ax{C})$. Add two axes for `h` and `w`, then `chunk(2, dim=1)`.

--- why
A single number is a poor input: 500 and 501 differ by 0.2%. The sinusoids spread the time over many frequencies, so both coarse stage and fine detail can be read by a linear layer. It is the transformer's positional code, with the noise level in place of the position.

--- walkthrough
FiLM can switch channels on and off depending on the noise level: at high noise the network cares about layout, at low noise about edges. Starting at zero means that conditioning first does nothing and is phased in by training.

--- mistakes
- [api] Naming the layer `self.to`. `nn.Module` already has a method of that name, and the method wins.
- [shape] Forgetting the image axes on `s` and `b`.

--- further
- Class labels use the same road: add `nn.Embedding(V, D)(y)` to the time embedding.

--- wrong math
import torch
import torch.nn as nn
import torch.nn.functional as F
def time_embedding(t, C, period=10000.0):
    half = C // 2
    a = t.float()[:, None] * period ** (-torch.arange(half).float() / half)
    return torch.cat([a.cos(), a.sin()], -1)
class FiLM(nn.Module):
    def __init__(self, C, D):
        super().__init__()
        self.proj = nn.Linear(D, 2 * C)
        nn.init.zeros_(self.proj.weight); nn.init.zeros_(self.proj.bias)
    def forward(self, x, e):
        s, b = self.proj(F.silu(e))[:, :, None, None].chunk(2, 1)
        return x * s + b

=== problem unet-shapes
title: Predict every shape in a U-Net
node: skip.gen
also: shape.vision
stage: predict
load: 2/1
minutes: 7
tags: shape concept

--- brief
Do not run anything. Read this U-Net and write down the shape after each marked line, for an input $x$ of shape $(4, 3, 32, 32)$. All convolutions are $3\times3$ with padding 1.

- `a = conv(3, 64)(x)`
- `b = conv(64, 128, stride=2)(a)`
- `c = conv(128, 256, stride=2)(b)`
- `d = upsample(c, factor 2)` (nearest neighbour)
- `e = cat([d, b], dim=1)`
- `f = conv(384, 128)(e)`
- `g = cat([upsample(f, factor 2), a], dim=1)`
- `out = conv(192, 3)(g)`

Return them from `shapes()` as a dict from letter to tuple. Then return from `skip_share()` the fraction of the channels in `g` that arrived over the skip connection, as a float.

--- goals
- Follow size and channels through down, up and across
- See that a U-Net skip **concatenates**, while a ResNet skip adds

--- starter
def shapes():
    return {
        'a': (4, 64, 32, 32),
        'b': None,
        'c': None,
        'd': None,
        'e': None,
        'f': None,
        'g': None,
        'out': None,
    }

def skip_share():
    return None

--- solution
def shapes():
    return {
        'a': (4, 64, 32, 32),
        'b': (4, 128, 16, 16),
        'c': (4, 256, 8, 8),
        'd': (4, 256, 16, 16),
        'e': (4, 384, 16, 16),
        'f': (4, 128, 16, 16),
        'g': (4, 192, 32, 32),
        'out': (4, 3, 32, 32),
    }

def skip_share():
    return 64 / 192

--- tests
def test_way_down():
    s = shapes()
    eq(s['b'], (4, 128, 16, 16), 'b')
    eq(s['c'], (4, 256, 8, 8), 'c')

def test_way_up():
    s = shapes()
    eq(s['d'], (4, 256, 16, 16), 'd: upsampling changes the size, never the channels')
    eq(s['e'], (4, 384, 16, 16), 'e: concatenation adds the channels')

def hidden_rest():
    s = shapes()
    eq(s['f'], (4, 128, 16, 16), 'f')
    eq(s['g'], (4, 192, 32, 32), 'g')
    eq(s['out'], (4, 3, 32, 32), 'out: a noise predictor must return the shape of its input')

def hidden_share():
    close(skip_share(), 1 / 3, msg='channels from the skip')

--- hints
- Stride 2 halves both image axes. Upsampling doubles them. Only convolutions and concatenations change the channels.
- `e` has 256 channels from below and 128 from the side. The input channels of the next convolution confirm it.

--- why
At the bottom, `c` sees a large part of the image but has only $8\times8$ positions. Fine detail, such as the exact noise in each pixel, does not fit through it. The skips carry that detail around the bottleneck, and the way through the bottleneck adds the layout.

--- walkthrough
Read the convolution arguments as assertions: `conv(384, 128)` tells you that `e` must have 384 channels. This is the quickest way to read unfamiliar architectures.

--- mistakes
- [shape] Adding up sizes instead of channels in the concatenation.
- [concept] Assuming upsampling reduces the channels. Only `ConvTranspose2d` does both at once.

--- further
- Remove the skips. What will the output of a noise predictor look like at small noise levels?

--- wrong logic
def shapes():
    return {'a': (4, 64, 32, 32), 'b': (4, 128, 16, 16), 'c': (4, 256, 8, 8), 'd': (4, 128, 16, 16),
            'e': (4, 128, 16, 16), 'f': (4, 128, 16, 16), 'g': (4, 192, 32, 32), 'out': (4, 3, 32, 32)}
def skip_share(): return 0.5

=== problem tiny-unet
title: Build a denoiser with a shortcut around the bottleneck
node: skip.gen
also: place.gen skip.vision
stage: combine
load: 4/4
minutes: 30
tags: shape logic init

--- brief
Build a two-level U-Net that predicts noise.

`ResBlock(C, D, E)`: `forward(x, e)`

- `norm1`, SiLU, `conv1` (`C` to `D`), then add `self.emb(silu(e))` $(\ax{B}, D)$ to every pixel, then `norm2`, SiLU, `conv2` (`D` to `D`, weight and bias start at **zero**).
- Add a shortcut: identity, or a $1\times1$ convolution when `C != D`.
- Convolutions are $3\times3$, padding 1. Norms are `nn.GroupNorm(4, ...)`.

`UNet(C_in, C=32, E=64)`: `forward(x, t)`

1. Embed `t` with the given `time_embedding`, then `self.time`: linear, SiLU, linear, all of width `E`.
2. `x` to `C` channels, one block: this is the skip `a`. Then a stride-2 convolution to `2C`, one block.
3. Upsample by 2 (nearest), concatenate `a`, one block from `3C` to `C`.
4. `norm`, SiLU, $3\times3$ convolution to `C_in`.

The output has the shape of `x`, for even image sizes.

--- goals
- Combine residual blocks, conditioning, down, up and concatenation
- Keep a graph of tensors organised in code

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

def time_embedding(t, C, period=10000.0):
    half = C // 2
    a = t.float()[:, None] * period ** (-torch.arange(half, dtype=torch.float32) / half)
    return torch.cat([a.cos(), a.sin()], dim=-1)

class ResBlock(nn.Module):
    def __init__(self, C, D, E):
        super().__init__()

    def forward(self, x, e):
        raise NotImplementedError

class UNet(nn.Module):
    def __init__(self, C_in, C=32, E=64):
        super().__init__()

    def forward(self, x, t):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

def time_embedding(t, C, period=10000.0):
    half = C // 2
    a = t.float()[:, None] * period ** (-torch.arange(half, dtype=torch.float32) / half)
    return torch.cat([a.cos(), a.sin()], dim=-1)

class ResBlock(nn.Module):
    def __init__(self, C, D, E):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(4, C), nn.Conv2d(C, D, 3, padding=1)
        self.emb = nn.Linear(E, D)
        self.norm2, self.conv2 = nn.GroupNorm(4, D), nn.Conv2d(D, D, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.shortcut = nn.Identity() if C == D else nn.Conv2d(C, D, 1)

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(e))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return self.shortcut(x) + h

class UNet(nn.Module):
    def __init__(self, C_in, C=32, E=64):
        super().__init__()
        self.E = E
        self.time = nn.Sequential(nn.Linear(E, E), nn.SiLU(), nn.Linear(E, E))
        self.stem = nn.Conv2d(C_in, C, 3, padding=1)
        self.enter = ResBlock(C, C, E)
        self.down = nn.Conv2d(C, 2 * C, 3, stride=2, padding=1)
        self.middle = ResBlock(2 * C, 2 * C, E)
        self.leave = ResBlock(3 * C, C, E)
        self.norm, self.out = nn.GroupNorm(4, C), nn.Conv2d(C, C_in, 3, padding=1)

    def forward(self, x, t):
        e = self.time(time_embedding(t, self.E))
        a = self.enter(self.stem(x), e)                    # (B, C, h, w), kept for later
        m = self.middle(self.down(a), e)                   # (B, 2C, h/2, w/2)
        m = F.interpolate(m, scale_factor=2, mode='nearest')
        y = self.leave(torch.cat([m, a], dim=1), e)        # 3C channels in
        return self.out(F.silu(self.norm(y)))

--- tests
def test_shape():
    m = UNet(1, C=16, E=32)
    shape(m(torch.randn(3, 1, 8, 8), torch.tensor([0, 5, 9])), (3, 1, 8, 8), 'output')
    shape(m(torch.randn(2, 1, 8, 12), torch.tensor([0, 5])), (2, 1, 8, 12), 'a rectangular image')

def test_block_starts_as_shortcut():
    b = ResBlock(8, 8, 16)
    x = torch.randn(2, 8, 6, 6)
    true(torch.allclose(b(x, torch.randn(2, 16)), x), 'A fresh ResBlock with equal channels should return its input. Zero both weight and bias of conv2.', 'init')

def test_time_matters():
    m = UNet(1, C=16, E=32)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    x = torch.randn(1, 1, 8, 8)
    true((m(x, torch.tensor([0])) - m(x, torch.tensor([400]))).abs().max() > 1e-4, 'The output does not depend on t.', 'logic')

def hidden_skip_is_used():
    m = UNet(1, C=16, E=32)
    with torch.no_grad():
        for p in m.middle.parameters():
            p.zero_()
        m.middle.shortcut = nn.Identity()
        m.down.weight.zero_(); m.down.bias.zero_()
    x = torch.randn(1, 1, 8, 8, requires_grad=True)
    m(x, torch.tensor([3])).pow(2).sum().backward()
    true(x.grad.abs().sum() > 0, 'With the lower path switched off nothing reaches the output, so the skip connection is missing.', 'logic')

def hidden_it_denoises():
    import lab
    x = lab.digits()[0] * 2 - 1
    abar = (1 - torch.linspace(1e-3, .2, 50)).cumprod(0)
    m = UNet(1, C=16, E=32)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    last = []
    for i in range(120):
        x0 = x[torch.randint(0, 1500, (64,))]
        t, eps = torch.randint(0, 50, (64,)), torch.randn(64, 1, 8, 8)
        a = abar[t].view(-1, 1, 1, 1)
        loss = F.mse_loss(m(a.sqrt() * x0 + (1 - a).sqrt() * eps, t), eps)
        opt.zero_grad(); loss.backward(); opt.step()
        last.append(loss.item())
    end = sum(last[-20:]) / 20
    true(end < 0.45, 'After 120 steps the noise prediction loss is %.2f. It should be below 0.45, and doing nothing costs 1.' % end, 'logic')

--- hints
- Write the channel count next to every arrow first: `C`, `C`, `2C`, `2C`, then `2C + C = 3C` into the last block.
- The embedding must be $(\ax{B}, D, 1, 1)$ to be added to a feature map: `self.emb(F.silu(e))[:, :, None, None]`.
- Keep the output of the first block in a variable. Concatenate it after `F.interpolate(m, scale_factor=2, mode='nearest')` along axis 1.

--- why
Predicting noise is a job at two scales. To decide **what** is there, the network needs a wide view, which the lower level gives. To say **which pixel** carries which noise, it needs full resolution, which comes through the skip. The residual blocks inside each level are the ones you know.

--- walkthrough
The input is normalised before each convolution, so all blocks start as clean shortcuts. The time embedding is computed once and handed to every block. The concatenation doubles as a promise: the last block sees raw detail and wide context side by side and learns how to weigh them.

--- mistakes
- [shape] Adding the skip instead of concatenating. The channels `2C` and `C` do not match.
- [init] Zeroing `conv1` as well. Then the first layers get no gradient.
- [logic] Computing the time embedding and never passing it to the blocks.

--- further
- Add self-attention at the low level, where there are only 16 positions.
- Count the parameters per level. Where do they sit?

--- wrong logic
import torch
import torch.nn as nn
import torch.nn.functional as F
class ResBlock(nn.Module):
    def __init__(self, C, D, E):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(4, C), nn.Conv2d(C, D, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(4, D), nn.Conv2d(D, D, 3, padding=1)
        nn.init.zeros_(self.conv2.weight); nn.init.zeros_(self.conv2.bias)
        self.shortcut = nn.Identity() if C == D else nn.Conv2d(C, D, 1)
    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        return self.shortcut(x) + self.conv2(F.silu(self.norm2(h)))
class UNet(nn.Module):
    def __init__(self, C_in, C=32, E=64):
        super().__init__()
        self.stem, self.enter = nn.Conv2d(C_in, C, 3, padding=1), ResBlock(C, C, E)
        self.down, self.middle = nn.Conv2d(C, 2 * C, 3, 2, 1), ResBlock(2 * C, 2 * C, E)
        self.leave = ResBlock(3 * C, C, E)
        self.norm, self.out = nn.GroupNorm(4, C), nn.Conv2d(C, C_in, 3, padding=1)
    def forward(self, x, t):
        a = self.enter(self.stem(x), None)
        m = F.interpolate(self.middle(self.down(a), None), scale_factor=2)
        return self.out(F.silu(self.norm(self.leave(torch.cat([m, a], 1), None))))
