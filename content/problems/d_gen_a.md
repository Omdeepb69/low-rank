=== problem latent-walk
title: Walk from one code to another
node: embed.gen
also: embed.math
stage: component
load: 2/2
minutes: 12
tags: math shape numerics

--- brief
Decoding points **between** two latent codes shows whether a space is well organised. In high dimensions the straight line has a problem: its middle is too short.

- `lerp(a, b, n)`: `a`, `b` have shape $(\ax{C},)$. Return $(n, \ax{C})$, the straight line from `a` to `b`, both ends included.
- `slerp(a, b, n)`: move along the arc instead. With $\omega$ the angle between `a` and `b`:

$$z(t) = \frac{\sin((1-t)\,\omega)}{\sin\omega}\,a + \frac{\sin(t\,\omega)}{\sin\omega}\,b$$

When $\sin\omega$ is below $10^{-4}$, fall back to `lerp`.

- `typical_norm(d)`: the length that a vector of `d` independent standard normal numbers has, approximately, as a float.

--- goals
- See why Gaussian codes live on a shell and not near the origin
- Interpolate without leaving that shell

--- starter
import torch

def lerp(a, b, n):
    raise NotImplementedError

def slerp(a, b, n):
    raise NotImplementedError

def typical_norm(d):
    raise NotImplementedError

--- solution
import torch

def lerp(a, b, n):
    t = torch.linspace(0, 1, n)[:, None]                 # (n, 1) against (C,)
    return (1 - t) * a + t * b

def slerp(a, b, n):
    cos = (a @ b) / (a.norm() * b.norm())
    omega = torch.acos(cos.clamp(-1, 1))
    if torch.sin(omega) < 1e-4:
        return lerp(a, b, n)
    t = torch.linspace(0, 1, n)[:, None]
    return (torch.sin((1 - t) * omega) * a + torch.sin(t * omega) * b) / torch.sin(omega)

def typical_norm(d):
    return d ** 0.5

--- tests
def test_ends():
    a, b = torch.randn(8), torch.randn(8)
    for f, name in ((lerp, 'lerp'), (slerp, 'slerp')):
        z = f(a, b, 5)
        shape(z, (5, 8), name)
        close(z[0], a, msg=name + ' start')
        close(z[-1], b, msg=name + ' end')

def test_quarter_circle():
    z = slerp(torch.tensor([1., 0.]), torch.tensor([0., 1.]), 3)
    close(z[1], torch.tensor([.70711, .70711]), msg='middle of a quarter circle')

def test_typical_norm():
    d = 400
    measured = torch.randn(2000, d).norm(dim=1).mean().item()
    close(typical_norm(d), measured, tol=0.01, msg='length of a random vector with 400 entries')

def hidden_slerp_stays_on_the_shell():
    a, b = torch.randn(512), torch.randn(512)
    n = slerp(a, b, 9).norm(dim=1)
    true(n.min() > 0.95 * min(a.norm(), b.norm()), 'The middle of the walk is shorter than both ends, so it leaves the shell.', 'math')

def hidden_same_direction():
    a = torch.randn(6)
    close(slerp(a, 2 * a, 4), lerp(a, 2 * a, 4), msg='parallel vectors')

--- hints
- The $n$ values of $t$ form a column, so that each row of the answer is one point on the walk.
- `cos = a @ b / (|a| |b|)`. Clamp it to $[-1, 1]$ before `acos`, or rounding can produce `nan`.
- The squared length is a sum of $d$ terms with mean 1.

--- why
Two independent Gaussian codes in high dimension are nearly orthogonal and have length about $\sqrt{d}$. The middle of the straight line has length

$$\left\lVert \tfrac{a+b}{2} \right\rVert \approx \frac{\sqrt{2d}}{2} \approx 0.71\,\sqrt{d}$$

A decoder trained on codes of length $\sqrt{d}$ has almost never seen such a point.

--- walkthrough
Both functions broadcast an $(n, 1)$ column against a $(\ax{C},)$ vector. The angle uses normalised vectors, but the blend uses the originals, so different lengths at the two ends are handled smoothly.

--- mistakes
- [numerics] `acos` of 1.0000001 is `nan`.
- [math] Dividing by $\omega$ instead of $\sin\omega$. For small angles the two are nearly equal, so a careless test does not notice.

--- further
- Interpolate raw pixels of two digits, then latent codes. Which middle looks like a digit?

--- wrong math
import torch
def lerp(a, b, n):
    t = torch.linspace(0, 1, n)[:, None]
    return (1 - t) * a + t * b
def slerp(a, b, n): return lerp(a, b, n)
def typical_norm(d): return d ** 0.5

=== problem two-gradient-estimators
title: Two ways through a random node
node: sample.gen
also: sample.math chain.torch
stage: component
load: 3/2
minutes: 16
tags: grad math shape

--- brief
You want $\nabla_\mu\, \mathbb{E}_{z\sim\mathcal{N}(\mu,\sigma^2)}[f(z)]$, but the expectation is over a distribution that depends on $\mu$.

- `sample(mu, logvar, eps)`: the reparameterised sample $z = \mu + e^{\text{logvar}/2}\,\epsilon$. Any shape.
- `pathwise(f, mu, logvar, eps)`: `mu` and `logvar` are scalars that require grad, `eps` is $(n,)$. Estimate $(\partial_\mu, \partial_{\text{logvar}})$ of the mean of $f(z)$ with autograd **through** `z`.
- `score_function(f, mu, logvar, eps)`: the same two numbers **without** differentiating `f`. Use $f(z)\,\nabla\log p(z)$, averaged, where $z$ is a constant.

`f` acts elementwise. Return tuples of two scalar tensors.

--- goals
- Move the randomness out of the way of the gradient
- Know the alternative, and what it costs

--- starter
import torch

def sample(mu, logvar, eps):
    raise NotImplementedError

def pathwise(f, mu, logvar, eps):
    raise NotImplementedError

def score_function(f, mu, logvar, eps):
    raise NotImplementedError

--- solution
import torch

def sample(mu, logvar, eps):
    return mu + (0.5 * logvar).exp() * eps

def pathwise(f, mu, logvar, eps):
    return torch.autograd.grad(f(sample(mu, logvar, eps)).mean(), (mu, logvar))

def score_function(f, mu, logvar, eps):
    with torch.no_grad():
        z = sample(mu, logvar, eps)                       # just numbers now
        reward = f(z)
    logp = -0.5 * (logvar + (z - mu) ** 2 / logvar.exp())  # the constant log(2 pi) has no gradient
    return torch.autograd.grad((reward * logp).mean(), (mu, logvar))

--- tests
def _setup(n):
    return torch.tensor(1.5, requires_grad=True), torch.tensor(-0.4, requires_grad=True), torch.randn(n)

def test_sample():
    close(sample(torch.tensor(1.), torch.tensor(2.) * 0.6931472, torch.tensor([0., 1., -1.])), torch.tensor([1., 3., -1.]), msg='mean 1, standard deviation 2')

def test_pathwise_on_a_square():
    mu, lv, eps = _setup(200000)
    a, b = pathwise(lambda z: z ** 2, mu, lv, eps)
    close(a, 3.0, tol=0.02, msg='gradient for mu of mu^2 + sigma^2')
    close(b, 0.6703, tol=0.02, msg='gradient for logvar of mu^2 + sigma^2')

def test_score_function_agrees():
    mu, lv, eps = _setup(400000)
    a, b = score_function(lambda z: z ** 2, mu, lv, eps)
    close(a, 3.0, tol=0.03, msg='gradient for mu')
    close(b, 0.6703, tol=0.05, msg='gradient for logvar')

def hidden_score_function_needs_no_slope():
    mu, lv, eps = _setup(400000)
    step = lambda z: (z > 1.5).float()                    # flat everywhere, so the pathwise gradient is useless
    a, _ = score_function(step, mu, lv, eps)
    close(a, 0.3989 / 0.8187, tol=0.02, msg='gradient for mu of P(z > 1.5)')

def hidden_exact_values():
    mu, lv, eps = _setup(7)
    f = lambda z: torch.sin(z)
    close(torch.stack(pathwise(f, mu, lv, eps)), torch.stack(ref.pathwise(f, mu, lv, eps)), msg='pathwise, 7 samples')
    close(torch.stack(score_function(f, mu, lv, eps)), torch.stack(ref.score_function(f, mu, lv, eps)), msg='score function, 7 samples')

--- hints
- `eps` does not depend on `mu`. Once `z` is written as a function of `mu` and `eps`, ordinary autograd does the rest.
- For the score function compute `z` and `f(z)` under `no_grad`. The only thing that carries a gradient is $\log p(z)$.
- $\log p(z) = -\frac12\left(\text{logvar} + (z-\mu)^2/e^{\text{logvar}}\right) + \text{const}$. Take the gradient of `(f(z) * logp).mean()`.

--- why
$$\nabla_\mu \mathbb{E}[f(\mu+\sigma\epsilon)] = \mathbb{E}[f'(z)] \qquad \text{(pathwise)}$$
$$\nabla_\mu \mathbb{E}[f(z)] = \mathbb{E}\!\left[f(z)\,\frac{z-\mu}{\sigma^2}\right] \qquad \text{(score function)}$$

Both are unbiased. The first uses the slope of $f$ and has low variance. The second only uses values of $f$ and is noisy. It is the only choice when $f$ cannot be differentiated, as in reinforcement learning.

--- walkthrough
A sampling call is a wall for autograd. Reparameterising moves the wall to the side: the random number becomes an input, and `z` an ordinary function. In the second estimator `z` must be a constant, or autograd would add the pathwise gradient on top.

--- mistakes
- [math] `logvar.exp()` as standard deviation. The factor $\frac12$ in the exponent is the square root.
- [grad] Leaving `z` attached in the score-function version.

--- further
- Measure the variance of both estimators for $f(z) = z^2$ and 100 samples, many times. How large is the ratio?
- Subtract the mean of $f$ from the reward. Why does the answer stay right while the noise falls?

--- wrong grad
import torch
def sample(mu, logvar, eps): return mu + (0.5 * logvar).exp() * eps
def pathwise(f, mu, logvar, eps):
    z = sample(mu, logvar, eps).detach()
    return torch.autograd.grad(f(z).mean(), (mu, logvar))
def score_function(f, mu, logvar, eps): return pathwise(f, mu, logvar, eps)

=== problem gaussian-kl
title: The two terms of the ELBO
node: surprise.gen
also: surprise.math noise.math
stage: scratch
load: 3/2
minutes: 15
tags: math shape sign numerics
paper: paper-vae

--- brief
- `kl_standard(mu, logvar)`: $\mathrm{KL}\big(\mathcal{N}(\mu, \sigma^2)\,\|\,\mathcal{N}(0, 1)\big)$ for diagonal Gaussians. Input $(\ax{B}, \ax{C})$, **sum** over features, return $(\ax{B},)$.

$$\frac12 \sum_c \left(\mu_c^2 + \sigma_c^2 - \log\sigma_c^2 - 1\right)$$

- `kl(mu1, logvar1, mu2, logvar2)`: the same between two arbitrary diagonal Gaussians.
- `negative_elbo(x, logits, mu, logvar, beta=1.0)`: `x` holds values in $[0, 1]$ and `logits` the Bernoulli logits, both $(\ax{B}, \dots)$ with any trailing axes. Return the scalar reconstruction term (binary cross-entropy, **summed** over all pixels) plus `beta` times the KL, averaged over the batch.

--- goals
- Derive a KL from two log densities
- Reduce both terms on the same scale

--- starter
import torch
import torch.nn.functional as F

def kl_standard(mu, logvar):
    raise NotImplementedError

def kl(mu1, logvar1, mu2, logvar2):
    raise NotImplementedError

def negative_elbo(x, logits, mu, logvar, beta=1.0):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def kl_standard(mu, logvar):
    return 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(-1)

def kl(mu1, logvar1, mu2, logvar2):
    d = logvar1 - logvar2                                      # log of the variance ratio
    return 0.5 * (d.exp() + (mu1 - mu2) ** 2 * (-logvar2).exp() - d - 1).sum(-1)

def negative_elbo(x, logits, mu, logvar, beta=1.0):
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction='none').flatten(1).sum(1)   # (B,)
    return (rec + beta * kl_standard(mu, logvar)).mean()

--- tests
def test_zero_when_equal():
    z = torch.zeros(2, 3)
    close(kl_standard(z, z), torch.zeros(2), msg='KL of the standard normal to itself')

def test_shift_by_one():
    got = kl_standard(torch.ones(1, 4), torch.zeros(1, 4))
    close(got, torch.tensor([2.]), msg='mean 1 in four features, half a nat each')

def test_against_distributions():
    from torch.distributions import Normal, kl_divergence
    a, b, c, d = (torch.randn(3, 5) for _ in range(4))
    want = kl_divergence(Normal(a, (b / 2).exp()), Normal(c, (d / 2).exp())).sum(-1)
    close(kl(a, b, c, d), want, msg='two arbitrary Gaussians')

def test_elbo_scale():
    x = torch.rand(4, 1, 8, 8)
    got = negative_elbo(x, torch.zeros(4, 1, 8, 8), torch.zeros(4, 2), torch.zeros(4, 2))
    if got is not None:
        true(abs(float(got) - 0.693147) > 1e-3, 'The reconstruction term is a mean over pixels. The KL is a sum over features, so the balance is off by a factor of 64.', 'math')
    close(got, 64 * 0.693147, msg='64 coin flips and no KL')

def hidden_elbo_values():
    x, l, m, v = torch.rand(3, 1, 4, 4), torch.randn(3, 1, 4, 4), torch.randn(3, 2), torch.randn(3, 2)
    close(negative_elbo(x, l, m, v, beta=0.5), ref.negative_elbo(x, l, m, v, beta=0.5), msg='beta = 0.5')

def hidden_nearly_equal():
    a = torch.zeros(1, 1)
    true(kl(a + 1e-3, a, a, a) >= 0, 'A KL divergence is never negative.', 'sign')

--- hints
- Write $\log q(z) - \log p(z)$ for one feature. The constants $\log 2\pi$ cancel. Then take the expectation under $q$: $\mathbb{E}[(z-\mu)^2] = \sigma^2$ and $\mathbb{E}[z^2] = \mu^2 + \sigma^2$.
- For two Gaussians every term contains either the variance ratio or the squared distance measured in units of the second variance.
- `F.binary_cross_entropy_with_logits(logits, x, reduction='none').flatten(1).sum(1)` gives $(\ax{B},)$, which you can add to the KL.

--- why
$$-\log p(x) \;\le\; \underbrace{\mathbb{E}_{q}[-\log p(x\mid z)]}_{\text{reconstruction}} + \underbrace{\mathrm{KL}(q(z\mid x)\,\|\,p(z))}_{\text{price of the code}}$$

Both terms are measured in nats **per image**. Averaging one of them over pixels secretly multiplies `beta` by the number of pixels.

--- walkthrough
`logvar` instead of `sigma` keeps the variance positive without constraints, and the logarithm is available for free. Both KL functions are written with $e^d - d - 1$, which is never negative because $e^d \ge 1 + d$.

--- mistakes
- [math] Mean over pixels, sum over latents. The usual result is a posterior that ignores the input.
- [sign] The common form $-\frac12\sum(1 + \log\sigma^2 - \mu^2 - \sigma^2)$ invites a lost minus.
- [shape] Summing over the batch as well, so that the loss grows with the batch size.

--- further
- With a Gaussian decoder of fixed variance $s^2$ the reconstruction term becomes a squared error divided by $2s^2$. What role does $s$ play next to `beta`?

--- wrong math
import torch
import torch.nn.functional as F
def kl_standard(mu, logvar): return 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(-1)
def kl(mu1, logvar1, mu2, logvar2):
    d = logvar1 - logvar2
    return 0.5 * (d.exp() + (mu1 - mu2) ** 2 * (-logvar2).exp() - d - 1).sum(-1)
def negative_elbo(x, logits, mu, logvar, beta=1.0):
    return F.binary_cross_entropy_with_logits(logits, x) + beta * kl_standard(mu, logvar).mean()

=== problem vae-assembly
title: A variational autoencoder, end to end
node: surprise.gen
also: sample.gen embed.gen compose.torch
stage: combine
load: 4/3
minutes: 25
tags: math grad shape
paper: paper-vae

--- brief
Build `VAE(D, hidden, Z)` for flat inputs $(\ax{B}, D)$ in $[0, 1]$.

- `encode(x)` returns `(mu, logvar)`, each $(\ax{B}, Z)$: one hidden layer with tanh, then one linear layer whose output is split in two.
- `decode(z)` returns Bernoulli **logits** $(\ax{B}, D)$: one hidden layer with tanh, then linear.
- `forward(x)` returns `(logits, mu, logvar)`. In training mode `z` is a reparameterised sample. In evaluation mode `z = mu`.
- `loss(x, beta=1.0)` returns the negative ELBO per image, averaged over the batch.
- `generate(n)` returns `n` images as **probabilities**, from $z \sim \mathcal{N}(0, I)$, without gradients.

--- goals
- Assemble encoder, noise, decoder and both loss terms
- Separate training behaviour from evaluation behaviour

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, D, hidden, Z):
        super().__init__()

    def encode(self, x):
        raise NotImplementedError

    def decode(self, z):
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError

    def loss(self, x, beta=1.0):
        raise NotImplementedError

    def generate(self, n):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, D, hidden, Z):
        super().__init__()
        self.Z = Z
        self.enc = nn.Sequential(nn.Linear(D, hidden), nn.Tanh(), nn.Linear(hidden, 2 * Z))
        self.dec = nn.Sequential(nn.Linear(Z, hidden), nn.Tanh(), nn.Linear(hidden, D))

    def encode(self, x):
        return self.enc(x).chunk(2, dim=-1)

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu
        if self.training:
            z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        return self.decode(z), mu, logvar

    def loss(self, x, beta=1.0):
        logits, mu, logvar = self(x)
        rec = F.binary_cross_entropy_with_logits(logits, x, reduction='none').sum(-1)
        kl = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(-1)
        return (rec + beta * kl).mean()

    @torch.no_grad()
    def generate(self, n):
        return self.decode(torch.randn(n, self.Z)).sigmoid()

--- tests
def test_shapes():
    m, x = VAE(20, 16, 3), torch.rand(5, 20)
    logits, mu, logvar = m(x)
    shape(logits, (5, 20), 'logits'); shape(mu, (5, 3), 'mu'); shape(logvar, (5, 3), 'logvar')
    g = m.generate(4)
    shape(g, (4, 20), 'generated images')
    true(0 <= g.min() and g.max() <= 1, 'generate must return probabilities.', 'numerics')

def test_noise_only_in_training():
    m, x = VAE(20, 16, 3), torch.rand(5, 20)
    true(not torch.equal(m(x)[0], m(x)[0]), 'Two training passes agree, so no noise is injected.', 'logic')
    m.eval()
    true(torch.equal(m(x)[0], m(x)[0]), 'In evaluation mode the output must not be random.', 'logic')

def test_both_heads_get_gradient():
    m, x = VAE(20, 16, 3), torch.rand(8, 20)
    logits, mu, logvar = m(x)
    mu.retain_grad(); logvar.retain_grad()
    logits.pow(2).sum().backward()
    true(mu.grad is not None and mu.grad.abs().sum() > 0 and logvar.grad is not None and logvar.grad.abs().sum() > 0,
         'The reconstruction sends no gradient to the encoder. Sample with mu + sigma * eps.', 'grad')

def hidden_loss_is_per_image():
    m, x = VAE(20, 16, 3).eval(), torch.rand(6, 20)
    logits, mu, lv = m(x)
    want = F.binary_cross_entropy_with_logits(logits, x, reduction='sum') / 6 + 2 * 0.5 * (mu ** 2 + lv.exp() - lv - 1).sum() / 6
    close(m.loss(x, beta=2.0), want, msg='loss in evaluation mode, beta 2')

def hidden_it_learns_digits():
    import lab
    x = lab.digits()[0].flatten(1)
    m = VAE(64, 64, 4)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    start = m.loss(x).item()
    for _ in range(200):
        loss = m.loss(x[torch.randint(0, 1500, (128,))])
        opt.zero_grad(); loss.backward(); opt.step()
    end = m.loss(x).item()
    true(end < 27, 'The negative ELBO went from %.1f to %.1f nats per image. It should fall below 27.' % (start, end), 'math')

--- hints
- One linear layer with `2 * Z` outputs and `chunk(2, dim=-1)` gives both heads.
- `torch.randn_like(mu)` inside `forward`, only when `self.training`. The noise needs no gradient, but `mu` and `logvar` do.
- Sum both loss terms over their last axis, add them, then average over the batch.

--- why
The encoder does not output a code. It outputs a small cloud. Because every point of the cloud must decode to the same image, neighbouring codes are forced to look alike, and the KL term keeps all clouds near the origin. Together this leaves no holes for `generate` to fall into.

--- walkthrough
`logvar` starts near 0, so clouds start with standard deviation 1. The decoder returns logits, because `binary_cross_entropy_with_logits` is stable and the sigmoid is needed only for looking at images.

--- mistakes
- [grad] `torch.normal(mu, sigma)`: the sample is drawn, and the gradient that comes back is zero.
- [math] `reduction='mean'` for the pixels, which weakens the reconstruction by a factor of `D`.
- [logic] Returning the raw `mu` for `generate`. New images need codes from the prior.

--- further
- Set `Z = 2` and draw a grid of decoded points. Where are the borders between the digits?
- Print the KL per latent feature. Some features may be unused: KL near 0.

--- wrong grad
import torch
import torch.nn as nn
import torch.nn.functional as F
class VAE(nn.Module):
    def __init__(self, D, hidden, Z):
        super().__init__()
        self.Z = Z
        self.enc = nn.Sequential(nn.Linear(D, hidden), nn.Tanh(), nn.Linear(hidden, 2 * Z))
        self.dec = nn.Sequential(nn.Linear(Z, hidden), nn.Tanh(), nn.Linear(hidden, D))
    def encode(self, x): return self.enc(x).chunk(2, -1)
    def decode(self, z): return self.dec(z)
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = torch.normal(mu, (0.5 * logvar).exp()) if self.training else mu
        return self.decode(z), mu, logvar
    def loss(self, x, beta=1.0):
        logits, mu, logvar = self(x)
        rec = F.binary_cross_entropy_with_logits(logits, x, reduction='none').sum(-1)
        return (rec + beta * 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(-1)).mean()
    @torch.no_grad()
    def generate(self, n): return self.decode(torch.randn(n, self.Z)).sigmoid()

=== problem gan-objectives
title: Two losses that pull against each other
node: descend.gen
also: surprise.nets
stage: component
load: 3/1
minutes: 12
tags: sign math numerics

--- brief
A discriminator returns one logit per sample. Large means "real".

- `d_loss(real, fake)`: binary cross-entropy with real samples labelled 1 and fake ones 0. Average each group, then **add** the two.
- `g_loss(fake)`: the non-saturating loss $-\log D(G(z))$, averaged.
- `g_loss_saturating(fake)`: the original minimax form $\log(1 - D(G(z)))$, averaged.
- `best_d(p, q)`: the probability that the optimal discriminator assigns to "real" at points where the data density is `p` and the generator density is `q`.

Inputs are logits. Results must stay finite for logits of $\pm 200$.

--- goals
- Write both players' losses from logits
- See why the original generator loss stalls

--- starter
import torch
import torch.nn.functional as F

def d_loss(real, fake):
    raise NotImplementedError

def g_loss(fake):
    raise NotImplementedError

def g_loss_saturating(fake):
    raise NotImplementedError

def best_d(p, q):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def d_loss(real, fake):
    return F.softplus(-real).mean() + F.softplus(fake).mean()

def g_loss(fake):
    return F.softplus(-fake).mean()                 # -log sigmoid(s) = softplus(-s)

def g_loss_saturating(fake):
    return -F.softplus(fake).mean()                 # log(1 - sigmoid(s)) = -softplus(s)

def best_d(p, q):
    return p / (p + q)

--- tests
def test_undecided_discriminator():
    z = torch.zeros(4)
    close(d_loss(z, z), 2 * 0.693147, msg='two coin flips')
    close(g_loss(z), 0.693147, msg='generator')
    close(g_loss_saturating(z), -0.693147, msg='saturating form')

def test_who_wants_what():
    lo, hi = torch.full((3,), -4.), torch.full((3,), 4.)
    true(d_loss(hi, lo) < d_loss(lo, hi), 'The discriminator should be rewarded for high logits on real samples.', 'sign')
    true(g_loss(hi) < g_loss(lo), 'The generator should be rewarded when its samples look real.', 'sign')
    true(g_loss_saturating(hi) < g_loss_saturating(lo), 'The saturating loss must also fall when the samples look real.', 'sign')

def test_gradient_when_losing():
    s = torch.tensor([-8.], requires_grad=True)
    a, = torch.autograd.grad(g_loss(s), s)
    b, = torch.autograd.grad(g_loss_saturating(s), s)
    close(a, torch.tensor([-0.99966]), msg='slope of the non-saturating loss at logit -8')
    true(b.abs() < 1e-3, 'At logit -8 the saturating loss should have almost no slope.', 'math')

def hidden_extreme_logits():
    big = torch.tensor([200., -200.])
    for v in (d_loss(big, big), g_loss(big), g_loss_saturating(big)):
        true(torch.isfinite(v), 'Infinite loss for logits of 200. Work from the logits, not from log(sigmoid).', 'numerics')
    close(g_loss(big), 100., msg='generator, logits 200 and -200')

def hidden_best_d():
    close(best_d(torch.tensor([.3, .2, 0.]), torch.tensor([.1, .2, .5])), torch.tensor([.75, .5, 0.]), msg='optimal discriminator')

--- hints
- $-\log\sigma(s) = \mathrm{softplus}(-s)$ and $-\log(1-\sigma(s)) = \mathrm{softplus}(s)$. All three losses follow.
- The generator wants its fake samples to be labelled **real**.
- For `best_d`, minimise $-p\log D - q\log(1-D)$ over $D$: set the derivative to zero.

--- why
$$-\frac{p}{D} + \frac{q}{1-D} = 0 \;\Rightarrow\; D^{*} = \frac{p}{p+q}$$

If the generator matches the data, $p = q$ and $D^* = \frac12$ everywhere. The discriminator loss is then $2\log 2 \approx 1.386$. A loss near 1.386 can mean perfect samples, or a discriminator that has learned nothing.

--- walkthrough
Early in training fakes are easy to spot, so logits are very negative. There $\log(1-\sigma(s))$ is flat and $-\log\sigma(s)$ has slope $-1$. Both have the same goal, but only the second one pushes when the generator is losing.

--- mistakes
- [sign] Giving the generator the discriminator's loss. It would then learn to be recognised.
- [numerics] `torch.log(torch.sigmoid(s))` underflows at about $-104$.

--- further
- Write the hinge loss for the discriminator: $\max(0, 1 - s_r) + \max(0, 1 + s_f)$. When does a sample stop giving a gradient?

--- wrong numerics
import torch
def d_loss(real, fake): return -(real.sigmoid().log().mean() + (1 - fake.sigmoid()).log().mean())
def g_loss(fake): return -fake.sigmoid().log().mean()
def g_loss_saturating(fake): return (1 - fake.sigmoid()).log().mean()
def best_d(p, q): return p / (p + q)

=== problem gan-step-bug
title: A GAN step with crossed wires
node: descend.gen
also: descend.torch chain.torch
stage: debug
load: 4/2
minutes: 16
tags: grad logic sign

--- brief
This GAN never produces anything. The step below has **three** faults. Fix them.

`gan_step(G, D, opt_g, opt_d, real, z)` must

1. update **only** the discriminator, on real samples and on fakes that carry no graph back into `G`,
2. then update **only** the generator, with the non-saturating loss, judged by the **updated** discriminator,
3. leave no stale gradient behind that could leak into the next step of the other player,
4. return `(d_loss, g_loss)` as floats.

Run `G` only once.

--- goals
- Control which parameters each loss may reach
- Order two optimisers correctly

--- starter
import torch
import torch.nn.functional as F

def gan_step(G, D, opt_g, opt_d, real, z):
    fake = G(z)

    d_loss = F.softplus(-D(real)).mean() + F.softplus(D(fake)).mean()
    d_loss.backward(retain_graph=True)
    opt_d.step()

    g_loss = F.softplus(D(fake.detach())).mean()
    opt_g.zero_grad()
    g_loss.backward()
    opt_g.step()
    return d_loss.item(), g_loss.item()

--- solution
import torch
import torch.nn.functional as F

def gan_step(G, D, opt_g, opt_d, real, z):
    fake = G(z)

    d_loss = F.softplus(-D(real)).mean() + F.softplus(D(fake.detach())).mean()
    opt_d.zero_grad()                       # also removes what the last generator step left in D
    d_loss.backward()
    opt_d.step()

    g_loss = F.softplus(-D(fake)).mean()    # gradient flows through D into G
    opt_g.zero_grad()
    g_loss.backward()
    opt_g.step()
    return d_loss.item(), g_loss.item()

--- tests
import torch.nn as nn

def _setup(lr_g=0.1, lr_d=0.1):
    G, D = nn.Linear(2, 3), nn.Linear(3, 1)
    return G, D, torch.optim.SGD(G.parameters(), lr_g), torch.optim.SGD(D.parameters(), lr_d), torch.randn(8, 3) + 2, torch.randn(8, 2)

def test_generator_moves():
    G, D, og, od, real, z = _setup()
    before = G.weight.clone()
    gan_step(G, D, og, od, real, z)
    true(not torch.equal(G.weight, before), 'The generator did not move. Is its sample detached in its own loss?', 'grad')

def test_generator_improves():
    G, D, og, od, real, z = _setup(lr_g=0.5, lr_d=0.0)
    before = D(G(z)).mean().item()
    gan_step(G, D, og, od, real, z)
    true(D(G(z)).mean().item() > before, 'With a fixed discriminator the fakes look less real after the step. The generator loss has the wrong sign.', 'sign')

def test_d_loss_does_not_touch_g():
    G, D, og, od, real, z = _setup(lr_g=0.0)
    seen = []
    step = od.step
    od.step = lambda: (seen.append([p.grad for p in G.parameters()]), step())
    gan_step(G, D, og, od, real, z)
    true(all(g is None or g.abs().sum() == 0 for g in seen[0]), 'The discriminator loss sent a gradient into the generator. Detach the fakes there.', 'grad')

def hidden_no_leak_between_steps():
    G, D, og, od, real, z = _setup()
    G2, D2 = nn.Linear(2, 3), nn.Linear(3, 1)
    G2.load_state_dict(G.state_dict()); D2.load_state_dict(D.state_dict())
    og2, od2 = torch.optim.SGD(G2.parameters(), 0.1), torch.optim.SGD(D2.parameters(), 0.1)
    for _ in range(3):
        a = gan_step(G, D, og, od, real, z)
        b = ref.gan_step(G2, D2, og2, od2, real, z)
    true(torch.allclose(D.weight, D2.weight, atol=1e-5), 'The discriminator drifts from the reference after three steps. Gradients from the generator step are still in D when D is updated.', 'grad')
    close(G.weight, G2.weight, msg='generator after three steps')
    close(torch.tensor(a), torch.tensor(b), msg='losses in step 3')

--- hints
- Draw which arrows each loss needs. The discriminator loss must stop **at** the fakes. The generator loss must go **through** the discriminator.
- `detach()` belongs in exactly one of the two losses. Which one is it in now?
- `g_loss.backward()` also fills the `.grad` of `D`. Who clears it before the next `opt_d.step()`?

--- why
$$\theta_D \leftarrow \theta_D - \eta\nabla_{\theta_D} L_D, \qquad \theta_G \leftarrow \theta_G - \eta\nabla_{\theta_G} L_G$$

These are two different losses, so this is not descent on one landscape. It is a game, and even with perfect gradients the two players can circle around the solution instead of reaching it.

--- walkthrough
`fake.detach()` gives the discriminator the numbers without the history, so its backward pass stops there and the graph of `G` is still intact for the second loss. No `retain_graph` is needed. `opt_g.step()` touches only `G`, although `D` also received gradients. Clearing them at the start of each player's own turn is enough.

--- mistakes
- [grad] Detaching in the generator's loss. The loss still looks healthy, and `G` never moves.
- [sign] Using `softplus(+D(fake))` for the generator: it learns to look **fake**.
- [grad] No `opt_d.zero_grad()`, so old gradients pile up.

--- further
- Give `D` two steps for each step of `G`. What changes in the losses?

--- wrong grad
import torch
import torch.nn.functional as F
def gan_step(G, D, opt_g, opt_d, real, z):
    fake = G(z)
    d_loss = F.softplus(-D(real)).mean() + F.softplus(D(fake.detach())).mean()
    d_loss.backward(); opt_d.step()
    g_loss = F.softplus(-D(fake)).mean()
    opt_g.zero_grad(); g_loss.backward(); opt_g.step()
    return d_loss.item(), g_loss.item()

=== problem affine-coupling
title: An invertible layer with a free determinant
node: chain.gen
also: chain.math noise.math
stage: scratch
load: 4/3
minutes: 24
tags: math sign shape

--- brief
A coupling layer changes one half of the features, using numbers computed from the other half.

`Coupling(C, hidden, flip=False)`, with `C` even, for $x$ of shape $(\ax{B}, \ax{C})$:

- Split $x$ in halves $a, b$. With `flip=True` swap their roles.
- `self.net` maps $a$ to $2 \cdot \ax{C}/2$ numbers, split into raw scale and shift $t$. Use one hidden tanh layer, and set the **last** linear layer to zero. The log scale is $s = \tanh(\text{raw})$.
- `forward(x)` returns `(y, logdet)` with $a' = a$, $b' = b \odot e^{s} + t$, and $\text{logdet} = \log|\det \partial y/\partial x|$, shape $(\ax{B},)$. Put the halves back where they came from.
- `inverse(y)` returns $x$.

`log_prob(layers, x)`: push $x$ through a list of layers and return its log density $(\ax{B},)$ when the final output is standard normal.

--- goals
- Build a function that can be inverted exactly, whatever the network inside
- Use the change-of-variables formula

--- starter
import math
import torch
import torch.nn as nn

class Coupling(nn.Module):
    def __init__(self, C, hidden, flip=False):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError

    def inverse(self, y):
        raise NotImplementedError

def log_prob(layers, x):
    raise NotImplementedError

--- solution
import math
import torch
import torch.nn as nn

class Coupling(nn.Module):
    def __init__(self, C, hidden, flip=False):
        super().__init__()
        self.flip = flip
        self.net = nn.Sequential(nn.Linear(C // 2, hidden), nn.Tanh(), nn.Linear(hidden, C))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def split(self, x):
        a, b = x.chunk(2, dim=-1)
        return (b, a) if self.flip else (a, b)

    def join(self, a, b):
        return torch.cat([b, a] if self.flip else [a, b], dim=-1)

    def params(self, a):
        raw, t = self.net(a).chunk(2, dim=-1)
        return raw.tanh(), t

    def forward(self, x):
        a, b = self.split(x)
        s, t = self.params(a)
        return self.join(a, b * s.exp() + t), s.sum(-1)

    def inverse(self, y):
        a, b = self.split(y)
        s, t = self.params(a)                       # a passed through unchanged, so s and t are the same
        return self.join(a, (b - t) * (-s).exp())

def log_prob(layers, x):
    total = x.new_zeros(len(x))
    for layer in layers:
        x, logdet = layer(x)
        total = total + logdet
    return total - 0.5 * (x ** 2 + math.log(2 * math.pi)).sum(-1)

--- tests
def _wake(layer):
    with torch.no_grad():
        for p in layer.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    return layer

def test_starts_as_identity():
    x = torch.randn(3, 4)
    y, ld = Coupling(4, 8)(x)
    close(y, x, msg='output before training')
    close(ld, torch.zeros(3), msg='log determinant before training')

def test_inverse():
    x = torch.randn(5, 6)
    for flip in (False, True):
        m = _wake(Coupling(6, 16, flip))
        y, _ = m(x)
        true((y - x).abs().max() > 1e-3, 'The layer still does nothing after its weights changed.', 'logic')
        close(m.inverse(y), x, msg='inverse(forward(x)), flip=%s' % flip)

def test_logdet():
    m, x = _wake(Coupling(4, 8)), torch.randn(3, 4)
    _, ld = m(x)
    J = torch.stack([torch.autograd.functional.jacobian(lambda v: m(v[None])[0][0], x[i]) for i in range(3)])
    close(ld, torch.linalg.slogdet(J)[1], tol=1e-3, msg='log |det J| from the full Jacobian')

def hidden_flip_changes_the_other_half():
    x = torch.randn(3, 4)
    a, _ = _wake(Coupling(4, 8, False))(x)
    b, _ = _wake(Coupling(4, 8, True))(x)
    close(a[:, :2], x[:, :2], msg='first half without flip')
    close(b[:, 2:], x[:, 2:], msg='second half with flip')

def hidden_density_integrates_to_one():
    layers = [_wake(Coupling(2, 8, i % 2 == 1)) for i in range(2)]
    g = torch.linspace(-9, 9, 361)
    grid = torch.stack(torch.meshgrid(g, g), -1).view(-1, 2)
    with torch.no_grad():
        mass = float(log_prob(layers, grid).exp().sum() * 0.05 ** 2)
    true(abs(mass - 1) < 0.03, 'The density integrates to %.3f instead of 1. Check the sign of the log determinant.' % mass, 'sign')

--- hints
- In `inverse` you know $a' = a$. So you can compute the same $s$ and $t$ again and undo the affine map.
- The Jacobian is triangular: ones for the unchanged half, $e^{s}$ on the diagonal for the other. The log of the product is the sum of $s$.
- `log_prob` adds up the log determinants of all layers and the log density of the final output under $\mathcal{N}(0, I)$.

--- why
$$\log p_X(x) = \log p_Z(f(x)) + \log\left|\det\frac{\partial f}{\partial x}\right|$$

$$\frac{\partial y}{\partial x} = \begin{pmatrix} I & 0 \\ \ast & \mathrm{diag}(e^{s}) \end{pmatrix}, \qquad \log|\det| = \sum_c s_c$$

The block marked $\ast$ contains the slopes of the network and does not matter for the determinant. That is why the network may be anything.

--- walkthrough
Where $f$ stretches space, the density in $x$ must be higher than the density at $f(x)$, so the log determinant is **added**. The tanh bounds the log scale and prevents overflow. A single layer leaves half of the features alone, and the next one flips the roles.

--- mistakes
- [sign] Subtracting the log determinant in `log_prob`. The loss can then be lowered without limit by stretching.
- [math] Computing $s$ and $t$ from the changed half, which cannot be recovered in the inverse.
- [math] $e^{s}$ in the determinant sum instead of $s$.

--- faster
Coupling costs the same in both directions. Autoregressive flows are more flexible per layer and slow in one direction.

--- further
- Train six layers on `lab.moons` by minimising `-log_prob(layers, x).mean()`, then sample by running the inverses in reverse order.

--- wrong sign
import math
import torch
import torch.nn as nn
class Coupling(nn.Module):
    def __init__(self, C, hidden, flip=False):
        super().__init__()
        self.flip = flip
        self.net = nn.Sequential(nn.Linear(C // 2, hidden), nn.Tanh(), nn.Linear(hidden, C))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def run(self, x, inv):
        a, b = x.chunk(2, -1)
        if self.flip: a, b = b, a
        s, t = self.net(a).chunk(2, -1); s = s.tanh()
        b = (b - t) * (-s).exp() if inv else b * s.exp() + t
        return torch.cat([b, a] if self.flip else [a, b], -1), s.sum(-1)
    def forward(self, x): return self.run(x, False)
    def inverse(self, y): return self.run(y, True)[0]
def log_prob(layers, x):
    total = 0
    for l in layers:
        x, d = l(x); total = total - d
    return total - 0.5 * (x ** 2 + math.log(2 * math.pi)).sum(-1)
