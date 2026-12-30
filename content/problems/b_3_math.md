=== problem two-loaded-dice
title: The sum of two loaded dice
node: sample.math
also: compose.py
stage: component
load: 2/2
minutes: 11
tags: math index

--- brief
A distribution over the numbers $0, 1, \dots, n-1$ is a tensor `p` of shape $(n)$: `p[i]` is the probability of `i`.

- `moments(p)`: returns `(mean, variance)` of such a number
- `add_dice(p, q)`: two independent numbers are drawn, one from `p` with shape $(n)$ and one from `q` with shape $(m)$. Return the distribution of their **sum**, shape $(n + m - 1)$.

A loop over one of the two dice is fine.

--- goals
- Compute an expectation as a weighted sum
- Build the distribution of a sum
- Check that means and variances add

--- starter
import torch

def moments(p):
    raise NotImplementedError

def add_dice(p, q):
    raise NotImplementedError

--- solution
import torch

def moments(p):
    x = torch.arange(len(p), dtype=p.dtype)
    mean = (p * x).sum()
    return mean, (p * (x - mean) ** 2).sum()

def add_dice(p, q):
    out = torch.zeros(len(p) + len(q) - 1, dtype=p.dtype)
    for i in range(len(p)):
        out[i:i + len(q)] += p[i] * q          # first die shows i, so shift q by i
    return out

--- tests
def test_moments():
    m, v = moments(torch.tensor([.5, 0., .5]))
    close(m, torch.tensor(1.), msg='mean of 0 or 2 with equal chance')
    close(v, torch.tensor(1.), msg='variance of 0 or 2 with equal chance')

def test_two_coins():
    c = torch.tensor([.5, .5])
    close(add_dice(c, c), torch.tensor([.25, .5, .25]), msg='number of heads in two throws')

def hidden_loaded():
    p, q = torch.rand(4), torch.rand(6)
    p, q = p / p.sum(), q / q.sum()
    s = add_dice(p, q)
    shape(s, (9,), 'add_dice')
    close(s.sum(), torch.tensor(1.), msg='all probabilities together')
    close(s, ref.add_dice(p, q), msg='add_dice')

def hidden_moments_add():
    p, q = torch.rand(5), torch.rand(3)
    p, q = p / p.sum(), q / q.sum()
    (mp, vp), (mq, vq), (ms, vs) = moments(p), moments(q), moments(ref.add_dice(p, q))
    close(ms, mp + mq, msg='mean of the sum')
    close(vs, vp + vq, msg='variance of the sum')

--- hints
- The values are `torch.arange(len(p))`. The mean is the probability-weighted sum of the values.
- Fix the first die at `i`. Then the sum is `i` plus the second die: the distribution `q`, shifted by `i` and weighted with `p[i]`.
- `out[i:i + len(q)] += p[i] * q`

--- why
$$P(S = s) = \sum_i p_i\, q_{s - i}$$

All ways to reach $s$ are added up. For independent numbers $\mathbb E[S]$ and $\mathrm{Var}(S)$ are the sums of the two means and the two variances, whatever the distributions look like.

--- walkthrough
The formula slides one array over the other and sums the products. That is a **convolution**, the operation behind image networks. Repeat it with the same die a dozen times and the bell curve appears.

--- mistakes
- [math] `p + q` or `p * q`. Adding random numbers is not adding their distributions.
- [index] A result of length $n + m$. The largest sum is $(n-1) + (m-1)$, so there are $n + m - 1$ values.

--- further
- Compute the distribution of the sum of 10 fair dice and draw it with `lab.show`.

--- wrong logic
import torch
def moments(p):
    x = torch.arange(len(p), dtype=p.dtype) + 1
    mean = (p * x).sum()
    return mean, (p * (x - mean) ** 2).sum()
def add_dice(p, q):
    out = torch.zeros(len(p) + len(q) - 1, dtype=p.dtype)
    for i in range(len(p)):
        out[i:i + len(q)] += p[i] * q.flip(0)
    return out

=== problem estimate-with-error-bar
title: Never report a number without its error bar
node: sample.math
also: hold.math sample.py
stage: component
load: 2/2
minutes: 11
tags: math logic

--- brief
You want the average of a function over the interval from 0 to 1, but you can only evaluate it at single points. Evaluate it at `n` random points and average.

- `estimate(f, n, seed)`: draws `n` even random numbers in $[0, 1)$ with a private generator, calls `f` **once** on the whole tensor, and returns `(mean, se)` as floats. `se` is the standard error of the mean, estimated from the same points: their standard deviation divided by $\sqrt n$.
- `points_needed(se, n, target)`: you got the error `se` with `n` points. How many points in total bring it down to `target`? Round up to an int.

--- goals
- Replace a sum over everything by a random sample
- Attach an honest uncertainty to it

--- starter
import torch

def estimate(f, n, seed):
    raise NotImplementedError

def points_needed(se, n, target):
    raise NotImplementedError

--- solution
import math
import torch

def estimate(f, n, seed):
    g = torch.Generator().manual_seed(seed)
    y = f(torch.rand(n, generator=g))
    return y.mean().item(), (y.std() / n ** 0.5).item()

def points_needed(se, n, target):
    return math.ceil(n * (se / target) ** 2)

--- tests
def test_square():
    m, se = estimate(lambda x: x ** 2, 10000, seed=0)
    true(abs(m - 1 / 3) < 0.015, 'The average of x^2 on [0, 1] is 1/3. You got %.3f.' % m, 'math')
    true(0.0025 < se < 0.0035, 'The error bar for 10000 points should be close to 0.003. You got %.4f.' % se, 'math')

def test_points_needed():
    k = points_needed(0.1, 100, 0.05)
    true(abs(k - 400) <= 1, 'Half the error needs 4 times as many points, about 400. You got %r.' % (k,), 'math')
    true(isinstance(k, int), 'Return a whole number.', 'dtype')

def hidden_error_bar_is_honest():
    hits = 0
    for s in range(300):
        m, se = estimate(lambda x: x.exp(), 200, seed=s)
        hits += abs(m - 1.7182818) < 2 * se
    true(0.9 < hits / 300 < 0.99, 'About 95%% of the estimates should lie within 2 error bars of the truth. Yours: %.0f%%.' % (hits / 3), 'math')

def hidden_reproducible_and_private():
    a = estimate(torch.sin, 50, seed=5)
    torch.manual_seed(1); x = torch.rand(1)
    torch.manual_seed(1); b = estimate(torch.sin, 50, seed=5); y = torch.rand(1)
    eq(a, b, 'the same seed twice')
    true(torch.equal(x, y), 'Your function changed the global random state.')

def hidden_one_call():
    calls = []
    estimate(lambda x: calls.append(1) or x, 100, seed=0)
    eq(len(calls), 1, 'number of calls of f')

--- hints
- `y = f(torch.rand(n, generator=g))` evaluates all points in one go.
- `y.std()` is the spread of single values. The mean of `n` of them is $\sqrt n$ times steadier.
- The error shrinks with $1/\sqrt n$. To make it $k$ times smaller you need $k^2$ times as many points.

--- why
$$\mathbb E[f] \approx \frac1n\sum_i f(x_i), \qquad \mathrm{SE} = \frac{\sigma_f}{\sqrt n}$$

The error depends on the spread of $f$ and on $n$. It does not depend on the number of dimensions. That is why sampling survives where grids fail: a grid with 10 points per axis in 100 dimensions has $10^{100}$ points.

--- walkthrough
A training step is an estimate of this kind. The true gradient is an average over the whole data set, and the batch is the random sample. Large batches have a smaller error bar, but only by the square root.

--- mistakes
- [math] Returning `y.std()` as the error of the mean. That is the spread of single values.
- [math] Dividing by $n$ instead of $\sqrt n$, which makes the result look far too certain.

--- wrong math
import torch
def estimate(f, n, seed):
    y = f(torch.rand(n, generator=torch.Generator().manual_seed(seed)))
    return y.mean().item(), y.std().item()
def points_needed(se, n, target):
    return int(n * se / target)

=== problem spread-in-your-head
title: Predict the spread
node: scale.math
also: sample.math noise.math
stage: predict
load: 2/1
minutes: 7
tags: math

--- brief
All random numbers here are independent, with mean 0. Give the **standard deviation** of each quantity as a number, without running anything.

- `a`: `3 * x`, where `x` has standard deviation 1
- `b`: the sum of 25 numbers with standard deviation 1
- `c`: the average of 25 numbers with standard deviation 1
- `d`: `x - y`, where `x` has standard deviation 3 and `y` has 4
- `e`: `x + x`, the same number twice, with standard deviation 1
- `f`: the dot product of two vectors with 100 entries, each entry with standard deviation 2

The tests run the real experiment and compare.

--- goals
- Add variances, never standard deviations
- Notice when numbers are not independent

--- starter
def spreads():
    return {'a': None, 'b': None, 'c': None, 'd': None, 'e': None, 'f': None}

--- solution
def spreads():
    return {'a': 3, 'b': 5, 'c': 0.2, 'd': 5, 'e': 2, 'f': 40}

--- tests
import torch

def near(name, x, hint):
    got = spreads()[name]
    true(got is not None, '%s: still empty.' % name, 'api')
    s = x.std().item()
    true(abs(got - s) < 0.06 * s, '%s: the experiment disagrees with %g. %s' % (name, got, hint), 'math')

def r(*shape):
    return torch.randn(*shape)

def test_scaling_and_sums():
    near('a', 3 * r(20000), 'A factor multiplies the standard deviation directly.')
    near('b', r(20000, 25).sum(1), 'Variances add. Take the root at the end.')

def test_average():
    near('c', r(20000, 25).mean(1), 'An average is the sum divided by 25. You know the spread of the sum.')

def hidden_difference_and_copy():
    near('d', 3 * r(20000) - 4 * r(20000), 'Subtracting noise does not remove noise: -y varies just as much as y.')
    near('e', 2 * r(20000), 'x and x are not independent. There is nothing that could cancel.')

def hidden_dot_product():
    near('f', (2 * r(20000, 100) * 2 * r(20000, 100)).sum(1), 'First the variance of one product, then a hundred of them.')

--- hints
- Work in variances: a factor $a$ multiplies the variance by $a^2$, and independent terms add.
- For `f`: one product has the variance $4 \cdot 4 = 16$. Add a hundred, then take the root.

--- why
$$\mathrm{Var}(aX) = a^2\,\mathrm{Var}(X), \qquad \mathrm{Var}(X \pm Y) = \mathrm{Var}(X) + \mathrm{Var}(Y)$$

The second rule needs independence. For $X + X = 2X$ the first rule applies and gives the variance 4 instead of 2.

--- walkthrough
`d` is a right triangle: $\sqrt{3^2 + 4^2} = 5$. Independent noises add like perpendicular vectors, and the standard deviation is the length. `f` explains attention's scale: $\sqrt{100}\cdot 2 \cdot 2 = 40$.

--- mistakes
- [math] Adding standard deviations: 7 for `d`, 25 for `b`.
- [math] Subtracting variances for a difference.

--- wrong math
def spreads():
    return {'a': 3, 'b': 25, 'c': 1, 'd': 1, 'e': 1.4, 'f': 20}

=== problem keep-the-signal-alive
title: Twenty layers without fading
node: scale.math
also: sample.math mix.math
stage: scratch
load: 3/2
minutes: 16
tags: init math

--- brief
A deep network computes $z^{(1)} = W^{(1)}x$, then $z^{(k+1)} = W^{(k+1)}\,\phi(z^{(k)})$ with a bend $\phi$. If each layer changes the size of the signal by only a little, twenty layers change it by a lot. Find the weights that keep every $z$ at standard deviation 1.

- `gain(phi)`: a float $g = 1 / \sqrt{\mathbb E[\phi(z)^2]}$ for $z \sim \mathcal N(0, 1)$. Estimate it from at least 100 000 random values. `phi` works on tensors.
- `make_weights(sizes, phi)`: a list of random matrices. `sizes = [64, 256, 256]` gives shapes $(256, 64)$ and $(256, 256)$. The first matrix receives the raw input with variance 1, every later one receives $\phi(z)$.
- `forward(x, weights, phi)`: `x` has shape $(\ax{B},\ \text{sizes}[0])$. Return the **list** of all $z$, each of shape $(\ax{B},\ \text{size})$. No bias.

--- goals
- Derive an initialisation from the variance of a sum
- Measure what an activation does to the size of a signal

--- starter
import torch

def gain(phi):
    raise NotImplementedError

def make_weights(sizes, phi):
    raise NotImplementedError

def forward(x, weights, phi):
    raise NotImplementedError

--- solution
import torch

def gain(phi):
    z = torch.randn(400000)
    return (1 / phi(z).pow(2).mean().sqrt()).item()

def make_weights(sizes, phi):
    g = gain(phi)
    out = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        std = (1.0 if i == 0 else g) / n_in ** 0.5
        out.append(torch.randn(n_out, n_in) * std)
    return out

def forward(x, weights, phi):
    zs = []
    for i, W in enumerate(weights):
        x = x if i == 0 else phi(x)
        x = x @ W.T
        zs.append(x)
    return zs

--- tests
def test_gain():
    close(gain(lambda z: z), 1.0, tol=.02, msg='gain of the identity')
    close(gain(torch.relu), 2 ** .5, tol=.02, msg='gain of ReLU')

def test_shapes():
    ws = make_weights([8, 32, 16], torch.relu)
    eq([tuple(w.shape) for w in ws], [(32, 8), (16, 32)], 'weight shapes')
    zs = forward(torch.randn(5, 8), ws, torch.relu)
    eq([tuple(z.shape) for z in zs], [(5, 32), (5, 16)], 'shapes of the signals')

def hidden_twenty_layers():
    for name, phi in (('ReLU', torch.relu), ('tanh', torch.tanh)):
        zs = forward(torch.randn(64, 256), make_weights([256] * 21, phi), phi)
        s = zs[-1].std().item()
        true(.6 < s < 1.6, 'With %s the standard deviation is %.3g after 20 layers. It should stay near 1.' % (name, s), 'init')

def hidden_uneven_widths():
    zs = forward(torch.randn(200, 50), make_weights([50, 400, 100, 300], torch.relu), torch.relu)
    s = [z.std().item() for z in zs]
    true(all(.7 < v < 1.4 for v in s), 'The spreads are %s. Which width belongs into the square root, the input or the output of the layer?' % [round(v, 2) for v in s], 'init')

--- hints
- One output adds `n_in` terms $W_{ij}a_j$, so its variance is $n_{in}\cdot\mathrm{Var}(W)\cdot\mathbb E[a^2]$.
- Set this to 1 and solve for the standard deviation of $W$: `g / n_in ** 0.5`.
- ReLU throws away the negative half, so $\mathbb E[\phi^2] = \frac12$ and the gain is $\sqrt 2$. The first layer sees raw input, with gain 1.

--- why
$$\mathrm{Var}(z_i) = \sum_{j=1}^{n_{in}}\mathrm{Var}(W_{ij})\,\mathbb E[a_j^2] = 1 \;\Rightarrow\; \sigma_W = \frac{g}{\sqrt{n_{in}}}$$

It is $\mathbb E[a^2]$ and not the variance of $a$: after ReLU the mean is not 0, and the mean contributes to the size of the sum too.

--- walkthrough
With ReLU and gain 1, every layer halves the variance. Twenty layers leave a millionth. This derivation is Kaiming initialisation, `nn.init.kaiming_normal_`. Measuring the gain instead of looking it up works for any new activation function.

--- mistakes
- [init] Using the output width in the square root. In square layers nobody notices.
- [math] Using `phi(z).std()`, which subtracts the mean. For ReLU the gain then comes out as 1.71.

--- wrong init
import torch
def gain(phi):
    z = torch.randn(400000)
    return (1 / phi(z).pow(2).mean().sqrt()).item()
def make_weights(sizes, phi):
    return [torch.randn(b, a) / a ** .5 for a, b in zip(sizes[:-1], sizes[1:])]
def forward(x, weights, phi):
    zs = []
    for i, W in enumerate(weights):
        x = (x if i == 0 else phi(x)) @ W.T
        zs.append(x)
    return zs

=== problem gaussian-log-density
title: How likely is this point?
node: noise.math
also: digits.math compose.math
stage: component
load: 3/2
minutes: 12
tags: numerics math shape

--- brief
`log_normal(x, mean, log_var)` returns the logarithm of the Gaussian density

$$p(x) = \frac{1}{\sigma\sqrt{2\pi}}\;e^{-\frac{(x-\mu)^2}{2\sigma^2}}$$

- The three inputs broadcast against each other. Their last axis is $\ax{C}$: independent coordinates.
- The probability of a whole vector is the product over its coordinates. Its logarithm is therefore a **sum over the last axis**, which disappears.
- The spread arrives as $\log\sigma^2$, because a network can output any number there and the variance stays positive.

A point 100 standard deviations away must give a large negative number, not `-inf`. Do not use `torch.distributions`.

--- goals
- Simplify on paper before you write code
- Work with logarithms from start to end

--- starter
import torch

def log_normal(x, mean, log_var):
    raise NotImplementedError

--- solution
import math
import torch

def log_normal(x, mean, log_var):
    sq = (x - mean) ** 2 * torch.exp(-log_var)
    return -0.5 * (math.log(2 * math.pi) + log_var + sq).sum(-1)

--- tests
def test_standard():
    got = log_normal(torch.zeros(2, 1), torch.zeros(1), torch.zeros(1))
    close(got, torch.full((2,), -0.9189385), msg='the density of N(0, 1) at 0 is 0.3989, its logarithm is -0.919')

def test_against_library():
    x, m, lv = torch.randn(5, 3), torch.randn(5, 3), torch.randn(5, 3)
    want = torch.distributions.Normal(m, (lv / 2).exp()).log_prob(x).sum(-1)
    close(log_normal(x, m, lv), want, msg='random inputs')

def hidden_far_away():
    got = log_normal(torch.tensor([[100.]]), torch.zeros(1), torch.zeros(1))
    close(got, torch.tensor([-5000.9189]), msg='100 standard deviations from the mean')

def hidden_many_coordinates():
    x = torch.zeros(1, 2000)
    close(log_normal(x, torch.zeros(2000), torch.zeros(2000)), torch.tensor([-1837.877]), tol=1e-3, msg='2000 coordinates')

def hidden_broadcast():
    x, m, lv = torch.randn(4, 6, 3), torch.randn(3), torch.randn(1, 3)
    shape(log_normal(x, m, lv), (4, 6), 'x of shape (4, 6, 3) with one mean for all')

--- hints
- Take the logarithm on paper: $-\log\sigma - \frac12\log 2\pi - \frac{(x-\mu)^2}{2\sigma^2}$.
- $\log\sigma = \frac12\log\sigma^2$ and $\frac{1}{\sigma^2} = e^{-\log\sigma^2}$.
- Collect the three terms inside one bracket with $-\frac12$ in front, then sum over the last axis.

--- why
$$\log p(x) = -\frac12\sum_c\left[\log 2\pi + \log\sigma_c^2 + \frac{(x_c-\mu_c)^2}{\sigma_c^2}\right]$$

With a fixed $\sigma$, everything except $(x-\mu)^2$ is constant. So minimising the squared error **is** maximising a Gaussian likelihood. If the network also predicts $\sigma$, it may admit uncertainty, but the term $\log\sigma^2$ makes it pay.

--- walkthrough
Computing $p$ first and taking the logarithm later fails twice: $e^{-5000}$ rounds to 0, and a product of 2000 densities of 0.4 underflows although every factor is harmless.

--- mistakes
- [numerics] `log(exp(...))` in the code. Cancel it on paper.
- [math] Using `log_var` as if it were $\log\sigma$. The error is a factor of 2 in one term.
- [shape] Averaging over the coordinates instead of summing.

--- wrong numerics
import math
import torch
def log_normal(x, mean, log_var):
    var = log_var.exp()
    p = torch.exp(-(x - mean) ** 2 / (2 * var)) / torch.sqrt(2 * math.pi * var)
    return p.log().sum(-1)

--- wrong math
import math
import torch
def log_normal(x, mean, log_var):
    sq = (x - mean) ** 2 * torch.exp(-log_var)
    return -0.5 * (math.log(2 * math.pi) + log_var + sq).mean(-1) * 1.0

=== problem one-jump-of-noise
title: A thousand steps of noise in one jump
node: noise.math
also: scale.math view.py
stage: optimize
load: 3/2
minutes: 15
tags: math perf shape

--- brief
A diffusion model destroys data step by step. Step $s$ shrinks the signal a little and adds fresh noise with variance $\beta_s$:

$$x \leftarrow \sqrt{1 - \beta_s}\;x + \sqrt{\beta_s}\;\varepsilon$$

`noisy(x0, betas, t)` takes a batch `x0` of shape $(\ax{B}, \dots)$ with **any** number of further axes, `betas` of shape $(S)$, and `t` of shape $(\ax{B})$ with whole numbers from 0 to $S$: example `b` should go through its first `t[b]` steps. With `t = 0` it stays untouched.

The starter walks. Replace the walk by a single draw of noise per entry that has exactly the same distribution.

--- goals
- Merge many Gaussian steps into one
- Give each example its own noise level by broadcasting

--- starter
import torch

def noisy(x0, betas, t):
    out = []
    for b in range(len(x0)):
        x = x0[b]
        for s in range(int(t[b])):
            x = (1 - betas[s]).sqrt() * x + betas[s].sqrt() * torch.randn_like(x)
        out.append(x)
    return torch.stack(out)

--- solution
import torch

def noisy(x0, betas, t):
    keep = torch.cat([torch.ones(1), torch.cumprod(1 - betas, 0)])     # keep[t]: signal variance after t steps
    a = keep[t].view(-1, *[1] * (x0.dim() - 1))                        # (B, 1, 1, ...)
    return a.sqrt() * x0 + (1 - a).sqrt() * torch.randn_like(x0)

--- tests
def stats(t, betas):
    x = noisy(torch.full((1, 40000), 2.), betas, torch.tensor([t]))
    return x.mean().item(), x.std().item()

def test_shape_and_zero_steps():
    x0 = torch.randn(3, 2, 4, 4)
    x = noisy(x0, torch.full((10,), .1), torch.tensor([0, 5, 10]))
    shape(x, (3, 2, 4, 4), 'noisy')
    close(x[0], x0[0], msg='t = 0 must leave the example untouched')

def test_no_walk():
    x0, betas = torch.randn(8, 3), torch.full((50,), .02)
    n = ops(lambda: noisy(x0, betas, torch.full((8,), 50)))
    true(n < 60, 'This uses %d tensor operations. Jump directly to step t.' % n, 'perf')

def test_one_step():
    m, s = stats(1, torch.tensor([.36, .5]))
    true(abs(m - 1.6) < .02, 'After one step with beta 0.36 the signal 2 should shrink to 0.8 * 2 = 1.6. Your mean is %.2f.' % m, 'math')
    true(abs(s - .6) < .02, 'After one step with beta 0.36 the noise should have the standard deviation 0.6. Yours is %.2f.' % s, 'math')

def hidden_many_steps():
    betas = torch.linspace(.01, .2, 12)
    a = torch.prod(1 - betas[:7]).item()
    m, s = stats(7, betas)
    true(abs(m - 2 * a ** .5) < .02, 'After 7 steps the mean should be %.3f, yours is %.3f.' % (2 * a ** .5, m), 'math')
    true(abs(s - (1 - a) ** .5) < .02, 'After 7 steps the noise should be %.3f, yours is %.3f.' % ((1 - a) ** .5, s), 'math')

def hidden_each_example_its_own_t():
    betas = torch.full((20,), .1)
    x = noisy(torch.zeros(2, 20000), betas, torch.tensor([1, 20]))
    s = x.std(1)
    close(s, torch.tensor([.1 ** .5, (1 - .9 ** 20) ** .5]), tol=.03, msg='spread of the two examples')

--- hints
- Do two steps on paper. The signal is multiplied by $\sqrt{1-\beta_1}\sqrt{1-\beta_2}$. The two noises are independent Gaussians. What is the variance of their sum?
- With $\bar a_t = \prod_{s \le t}(1 - \beta_s)$, the signal keeps the factor $\sqrt{\bar a_t}$ and the noise has the variance $1 - \bar a_t$.
- Put a 1 in front of the cumulative product, so that `keep[0]` stands for "no step". Index with `t`, then reshape to $(B, 1, 1, \dots)$.

--- why
If $x_{t-1}$ carries noise of variance $1 - \bar a_{t-1}$, one more step gives

$$(1-\beta_t)(1-\bar a_{t-1}) + \beta_t = 1 - (1-\beta_t)\bar a_{t-1} = 1 - \bar a_t$$

So the pattern repeats itself, and independent Gaussians merge into a single one:

$$x_t = \sqrt{\bar a_t}\,x_0 + \sqrt{1-\bar a_t}\,\varepsilon$$

--- walkthrough
Without this formula, training a diffusion model would need up to a thousand steps of noise per image. With it, each image in the batch jumps to its own random level in one line. The signal and noise variances always add up to 1, so the size of the input stays steady.

--- mistakes
- [math] Forgetting the square roots. The factors of the *variances* are $\bar a$ and $1 - \bar a$.
- [index] `cumprod` at index `t` already contains `t + 1` steps.
- [shape] A factor of shape $(B)$ lines up with the *last* axis of an image batch.

--- wrong math
import torch
def noisy(x0, betas, t):
    keep = torch.cat([torch.ones(1), torch.cumprod(1 - betas, 0)])
    a = keep[t].view(-1, *[1] * (x0.dim() - 1))
    return a * x0 + (1 - a) * torch.randn_like(x0)

=== problem softmax-with-temperature
title: Softmax with a thermostat
node: score.math
also: digits.math
stage: component
load: 2/1
minutes: 9
tags: numerics shape

--- brief
`softmax(z, temperature=1.0, dim=-1)` divides the scores by the temperature and turns them into probabilities along the axis `dim`.

- Scores of 1000 or -1000 must not produce `nan`.
- Temperature 0 means "always take the best": probability 1 for the largest score, 0 for the others. If several are equally large, the first one wins.
- `z` can have any number of axes. The result has the same shape.

Do not call `torch.softmax` or `log_softmax`.

--- goals
- Use the freedom to shift all scores
- Treat a limit as its own case

--- starter
import torch

def softmax(z, temperature=1.0, dim=-1):
    raise NotImplementedError

--- solution
import torch

def softmax(z, temperature=1.0, dim=-1):
    if temperature == 0:
        best = z.argmax(dim=dim, keepdim=True)
        return torch.zeros_like(z).scatter(dim, best, 1.0)
    z = z / temperature
    e = (z - z.max(dim=dim, keepdim=True).values).exp()
    return e / e.sum(dim=dim, keepdim=True)

--- tests
def test_values():
    z = torch.randn(4, 5)
    close(softmax(z), z.softmax(-1), msg='softmax(z)')

def test_temperature():
    z = torch.randn(3, 6)
    close(softmax(z, 0.5), (z / 0.5).softmax(-1), msg='temperature 0.5')
    close(softmax(z, 3.0), (z / 3.0).softmax(-1), msg='temperature 3')

def hidden_large_scores():
    z = torch.tensor([[1000., 999., -1000.]])
    close(softmax(z), z.softmax(-1), msg='scores around 1000')

def hidden_other_axis():
    z = torch.randn(3, 3, 3)
    close(softmax(z, dim=1), z.softmax(1), msg='dim=1')

def hidden_zero():
    z = torch.tensor([[1., 5., 5.], [2., 0., 1.]])
    close(softmax(z, 0), torch.tensor([[0., 1., 0.], [1., 0., 0.]]), msg='temperature 0')

--- hints
- Subtracting the largest score from all of them does not change the result.
- Take the maximum and the sum with `keepdim=True`, along the same `dim`.
- For temperature 0: `argmax`, then put a 1 there with `scatter`.

--- why
$$\frac{e^{z_i/\tau}}{\sum_j e^{z_j/\tau}} = \frac{e^{(z_i - m)/\tau}}{\sum_j e^{(z_j - m)/\tau}}$$

For $\tau \to 0$ every gap becomes infinite, and only the largest score survives. For $\tau \to \infty$ all gaps vanish, and every class gets the same share.

--- walkthrough
After the shift the largest exponent is 0, so $e^0 = 1$ appears in every sum. The denominator is at least 1: no overflow, and no division by zero. Very small scores turn into 0, which is harmless here.

--- mistakes
- [numerics] Dividing by a temperature of 0, or adding a tiny number to it. Then $10/10^{-8}$ is large, but ties are still shared.
- [shape] Leaving out `keepdim`. With a square input it normalises the wrong axis in silence.

--- wrong numerics
import torch
def softmax(z, temperature=1.0, dim=-1):
    e = (z / temperature).exp()
    return e / e.sum(dim=dim, keepdim=True)

=== problem softmax-backwards
title: The slope of softmax
node: score.math
also: chain.math surprise.math
stage: scratch
load: 4/2
minutes: 18
tags: grad math perf

--- brief
Each probability depends on **every** score, because the sum in the denominator contains them all. So the slope of softmax is a full matrix.

- `jacobian(z)`: `z` has shape $(\ax{V})$. Return $(\ax{V}, \ax{V})$, where entry $(i, j)$ is $\partial p_i / \partial z_j$.
- `vjp(z, v)`: `z` and `v` have shape $(\ax{B}, \ax{V})$. For each row return $v^{\top}J$, **without** building any $(\ax{V}, \ax{V})$ matrix.
- `nll_grad(z, y)`: the loss is $-\log p_{y}$ for each row, and `y` has shape $(\ax{B})$. Return the gradient with respect to `z`, shape $(\ax{B}, \ax{V})$. It becomes surprisingly simple.

You may use `torch.softmax`. No autograd.

--- goals
- Differentiate a function where every input affects every output
- Discover why softmax and cross-entropy belong together

--- starter
import torch

def jacobian(z):
    p = z.softmax(-1)
    raise NotImplementedError

def vjp(z, v):
    raise NotImplementedError

def nll_grad(z, y):
    raise NotImplementedError

--- solution
import torch

def jacobian(z):
    p = z.softmax(-1)
    return torch.diag(p) - torch.outer(p, p)

def vjp(z, v):
    p = z.softmax(-1)
    return p * (v - (p * v).sum(-1, keepdim=True))

def nll_grad(z, y):
    g = z.softmax(-1)
    g[torch.arange(len(y)), y] -= 1
    return g

--- tests
def test_jacobian():
    z = torch.randn(5)
    close(jacobian(z), torch.autograd.functional.jacobian(lambda t: t.softmax(-1), z), msg='jacobian')

def test_vjp():
    z, v = torch.randn(4, 6), torch.randn(4, 6)
    want = torch.stack([v[b] @ ref.jacobian(z[b]) for b in range(4)])
    close(vjp(z, v), want, msg='vjp')

def test_nll_grad():
    z, y = torch.randn(4, 6, requires_grad=True), torch.tensor([0, 5, 2, 2])
    F.cross_entropy(z, y, reduction='sum').backward()
    close(nll_grad(z.detach(), y), z.grad, msg='nll_grad')

def hidden_rows_sum_to_zero():
    z = torch.randn(3, 5)
    close(nll_grad(z, torch.tensor([1, 1, 4])).sum(1), torch.zeros(3), msg='the sum of each gradient row')

def hidden_no_square_matrix():
    z, v = torch.randn(2, 307), torch.randn(2, 307)
    with torch.autograd.profiler.profile(record_shapes=True) as p:
        vjp(z, v)
    big = any(list(s).count(307) > 1 for e in p.function_events for s in e.input_shapes)
    true(not big, 'A 307 x 307 matrix appears. Multiply the formula out first.', 'perf')

def hidden_sure_and_wrong():
    g = nll_grad(torch.tensor([[200., 0.]]), torch.tensor([1]))
    close(g, torch.tensor([[1., -1.]]), msg='completely sure of the wrong class')

import torch.nn.functional as F

--- hints
- Differentiate $\log p_i = z_i - \log\sum_k e^{z_k}$ first: $\partial \log p_i/\partial z_j$ is 1 if $i = j$, minus $p_j$. Then $\partial p_i = p_i\;\partial\log p_i$.
- $v^{\top}(\mathrm{diag}(p) - pp^{\top}) = v \odot p - (v\cdot p)\,p$.
- For $-\log p_y$, put the result of the first hint to use: the gradient is $p$, minus 1 at the true class.

--- why
$$\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j), \qquad \frac{\partial(-\log p_y)}{\partial z_j} = p_j - \delta_{jy}$$

$\delta_{ij}$ is 1 if $i = j$ and 0 otherwise. The logarithm cancels the factor $p_i$ that makes gradients vanish. What remains is *prediction minus truth*, which stays large as long as the model is wrong.

--- walkthrough
`vjp` subtracts the average of `v` under `p`, so a `v` that is the same for all classes gives 0. That is the shift freedom again: moving all scores together changes nothing. With squared error on probabilities, the factor $p$ would remain, and a confidently wrong model would learn nothing.

--- mistakes
- [math] Using only the diagonal `p * (1 - p)`. This ignores that classes compete.
- [perf] A $(V, V)$ matrix per token. For 50 000 classes that is 10 GB.

--- wrong logic
import torch
def jacobian(z):
    p = z.softmax(-1)
    return torch.diag(p * (1 - p))
def vjp(z, v):
    p = z.softmax(-1)
    return v * p * (1 - p)
def nll_grad(z, y):
    p = z.softmax(-1)
    g = torch.zeros_like(p)
    g[torch.arange(len(y)), y] = p[torch.arange(len(y)), y] - 1
    return g

=== problem entropy-cross-kl
title: Three kinds of surprise
node: surprise.math
also: score.math digits.math
stage: component
load: 3/2
minutes: 12
tags: numerics math

--- brief
`p` and `q` hold probabilities along the last axis. They have equal shapes, and that axis disappears in the result. Use the natural logarithm.

- `entropy(p)`: $-\sum p\log p$
- `cross_entropy(p, q)`: $-\sum p\log q$
- `kl(p, q)`: $\sum p\log\frac{p}{q}$

Probabilities can be exactly 0. An event that never happens causes no surprise, so terms with $p = 0$ count as 0, whatever $q$ is. If $p > 0$ and $q = 0$, the result is infinite, and `inf` is the correct answer.

--- goals
- Implement three formulas and see how they connect
- Handle $0\log 0$ on purpose instead of with a small constant

--- starter
import torch

def entropy(p):
    raise NotImplementedError

def cross_entropy(p, q):
    raise NotImplementedError

def kl(p, q):
    raise NotImplementedError

--- solution
import torch

def cross_entropy(p, q):
    terms = -p * q.log()
    return torch.where(p > 0, terms, torch.zeros_like(p)).sum(-1)

def entropy(p):
    return cross_entropy(p, p)

def kl(p, q):
    terms = p * (p.log() - q.log())
    return torch.where(p > 0, terms, torch.zeros_like(p)).sum(-1)

--- tests
def dist(*s):
    return torch.randn(*s).softmax(-1)

def test_entropy():
    close(entropy(torch.full((8,), 1 / 8)), torch.tensor(8.).log(), msg='8 equally likely classes')
    close(entropy(torch.tensor([.5, .25, .25])), torch.tensor(1.0397208), msg='entropy of (1/2, 1/4, 1/4)')

def test_they_fit_together():
    p, q = dist(3, 5), dist(3, 5)
    close(kl(p, q), ref.kl(p, q), msg='kl')
    close(cross_entropy(p, q), entropy(p) + kl(p, q), msg='cross-entropy = entropy + KL')

def hidden_impossible_events():
    p = torch.tensor([1., 0., 0.])
    close(entropy(p), torch.tensor(0.), msg='entropy of a certain event')
    close(kl(p, torch.tensor([.5, .5, 0.])), torch.tensor(2.).log(), msg='KL when both have the same zero')

def hidden_believed_impossible():
    p, q = torch.tensor([.5, .5]), torch.tensor([1., 0.])
    true(torch.isinf(cross_entropy(p, q)) and torch.isinf(kl(p, q)), 'It happened although q says never. The surprise is infinite.', 'numerics')

def hidden_direction():
    p, q = torch.tensor([.9, .1]), torch.tensor([.5, .5])
    close(kl(p, q), torch.tensor(0.3680642), msg='KL(p, q). KL(q, p) would be a different number')

--- hints
- `0 * log(0)` is `0 * -inf`, which is `nan` in floats. Replace those terms *after* computing them.
- `torch.where(p > 0, terms, torch.zeros_like(p))` keeps the wanted terms.
- The entropy is the cross-entropy of `p` with itself.

--- why
$$\mathrm{KL}(p\Vert q) = H(p, q) - H(p) \ge 0$$

Both are average surprises under $p$: once with the wrong belief $q$ and once with the right one. The gap cannot be negative, since nobody can be less surprised than someone who knows the truth.

The rule $0\log 0 = 0$ is the limit: $x\log x \to 0$ as $x \to 0$.

--- walkthrough
A small constant inside the logarithm also removes the `nan`, but it turns the infinite answers into some moderate number and hides a real problem. If you need gradients as well, choose a safe input before the logarithm, because `where` lets the `nan` through in the backward pass.

--- mistakes
- [numerics] `(p * p.log()).sum()` gives `nan` as soon as one probability is 0.
- [math] Swapping `p` and `q`. KL is not symmetric. $\mathrm{KL}(p\Vert q)$ punishes a $q$ that misses parts of $p$.

--- wrong numerics
import torch
def entropy(p): return -(p * p.log()).sum(-1)
def cross_entropy(p, q): return -(p * q.log()).sum(-1)
def kl(p, q): return (p * (p / q).log()).sum(-1)

=== problem loss-from-logits
title: The loss that trains everything
node: surprise.math
also: digits.math view.py
stage: scratch
load: 3/2
minutes: 14
tags: numerics index mask

--- brief
Write `nll(z, y, ignore=-100)`, the loss behind classifiers and language models.

- `z` has shape $(\dots, \ax{V})$: logits, with any number of axes in front
- `y` has shape $(\dots)$: the true class ids
- the result is one number: the average of $-\log p_{\text{true}}$ over all positions
- positions where `y` equals `ignore` do **not** count, neither in the sum nor in the average. If all are ignored, return 0.

Logits of 1000 must work. Do not call `cross_entropy`, `nll_loss` or `log_softmax`. `torch.logsumexp` is allowed.

--- goals
- Go from logits to a loss without visiting probabilities
- Average over the right number of positions

--- starter
import torch

def nll(z, y, ignore=-100):
    raise NotImplementedError

--- solution
import torch

def nll(z, y, ignore=-100):
    z, y = z.reshape(-1, z.shape[-1]), y.reshape(-1)      # (N, V), (N,)
    keep = y != ignore
    z, y = z[keep], y[keep]
    if len(y) == 0:
        return z.sum()                                     # 0, and still part of the graph
    true_score = z[torch.arange(len(y)), y]
    return (z.logsumexp(dim=-1) - true_score).mean()

--- tests
import torch.nn.functional as F

def test_batch():
    z, y = torch.randn(6, 5), torch.randint(5, (6,))
    close(nll(z, y), F.cross_entropy(z, y), msg='a simple batch')

def test_sequence():
    z, y = torch.randn(2, 7, 5), torch.randint(5, (2, 7))
    close(nll(z, y), F.cross_entropy(z.view(-1, 5), y.view(-1)), msg='logits (B, T, V)')

def hidden_ignored():
    z, y = torch.randn(2, 4, 5), torch.randint(5, (2, 4))
    y[0, 2:] = -100
    got, want = nll(z, y), F.cross_entropy(z.view(-1, 5), y.view(-1))
    true(abs(got.item() * 8 - want.item() * 6) > 1e-3, 'You divide by all 8 positions, but only 6 of them count.', 'mask')
    close(got, want, msg='two ignored positions')

def hidden_large_logits():
    z = torch.tensor([[1000., 0.], [0., 1000.]])
    close(nll(z, torch.tensor([1, 1])), torch.tensor(500.), msg='completely wrong once, completely right once')

def hidden_all_ignored():
    close(nll(torch.randn(3, 4), torch.full((3,), -100)), torch.tensor(0.), msg='everything ignored')

def hidden_gradient():
    z = (torch.randn(4, 3) * 50).requires_grad_()
    y = torch.tensor([0, 1, 2, 0])
    nll(z, y).backward()
    p = z.detach().softmax(-1)
    close(z.grad, (p - F.one_hot(y, 3)) / 4, msg='gradient with respect to the logits')

--- hints
- On paper: $-\log p_y = \log\sum_j e^{z_j} - z_y$. No probability in sight.
- Flatten the leading axes with `z.reshape(-1, V)`, then keep only the rows you need.
- Pick the true score with `z[torch.arange(N), y]`.

--- why
$$-\log\frac{e^{z_y}}{\sum_j e^{z_j}} = \log\sum_j e^{z_j} - z_y$$

Read it as a gap: the smooth maximum of all scores, minus the score of the true class. It approaches 0 only if the true class leads by a wide margin.

--- walkthrough
Removing the ignored positions first is the safest order. An index of -100 would otherwise pick a wrong entry or raise an error. Multiplying by a mask later works as well, but then the divisor must be `mask.sum()` and not the number of positions.

--- mistakes
- [mask] Dividing by all positions. The loss then depends on how much padding a batch happens to contain.
- [numerics] `z.softmax(-1).log()` gives `-inf` for a hopeless class.

--- wrong numerics
import torch
def nll(z, y, ignore=-100):
    z, y = z.reshape(-1, z.shape[-1]), y.reshape(-1)
    k = y != ignore
    z, y = z[k], y[k]
    if len(y) == 0: return z.sum()
    return -z.softmax(-1).log()[torch.arange(len(y)), y].mean()

--- wrong mask
import torch
def nll(z, y, ignore=-100):
    z, y = z.reshape(-1, z.shape[-1]), y.reshape(-1)
    keep = y != ignore
    s = z.logsumexp(-1) - z[torch.arange(len(y)), y.clamp_min(0)]
    return (s * keep).sum() / len(y)

=== problem kl-between-bells
title: The distance between two bells
node: surprise.math
also: noise.math
stage: scratch
load: 4/2
minutes: 16
tags: math sign

--- brief
Two Gaussians with independent coordinates, given by means and **log variances**. Compute $\mathrm{KL}(p\Vert q)$ in closed form.

- `kl_normal(m1, lv1, m2, lv2)`: $p = \mathcal N(m_1, e^{lv_1})$ and $q = \mathcal N(m_2, e^{lv_2})$. All have shape $(\dots, \ax{C})$. Sum over the last axis.
- `kl_to_standard(m, lv)`: the special case $q = \mathcal N(0, 1)$. This is the penalty in every variational autoencoder.

Derive the formula yourself. You need the average under $p$ of $\log p(x) - \log q(x)$, and two facts: $\mathbb E_p[(x - m_1)^2] = \sigma_1^2$ and $\mathbb E_p[(x - m_2)^2] = \sigma_1^2 + (m_1 - m_2)^2$.

Do not use `torch.distributions`.

--- goals
- Derive a closed form from expectations
- Check it against cases where you know the answer

--- starter
import torch

def kl_normal(m1, lv1, m2, lv2):
    raise NotImplementedError

def kl_to_standard(m, lv):
    raise NotImplementedError

--- solution
import torch

def kl_normal(m1, lv1, m2, lv2):
    ratio = (lv1 - lv2).exp()                          # var1 / var2
    shift = (m1 - m2) ** 2 * (-lv2).exp()
    return 0.5 * (lv2 - lv1 + ratio + shift - 1).sum(-1)

def kl_to_standard(m, lv):
    return 0.5 * (lv.exp() + m ** 2 - 1 - lv).sum(-1)

--- tests
def pair(*s):
    return [torch.randn(*s) for _ in range(4)]

def library(m1, lv1, m2, lv2):
    N = torch.distributions.Normal
    return torch.distributions.kl_divergence(N(m1, (lv1 / 2).exp()), N(m2, (lv2 / 2).exp())).sum(-1)

def test_same_is_zero():
    m, lv, _, _ = pair(3, 4)
    close(kl_normal(m, lv, m, lv), torch.zeros(3), msg='KL of a distribution with itself')

def test_shifted():
    z = torch.zeros(1, 1)
    close(kl_normal(z + 3, z, z, z), torch.tensor([4.5]), msg='N(3, 1) against N(0, 1): half the squared shift')

def hidden_general():
    a = pair(5, 3)
    close(kl_normal(*a), library(*a), msg='kl_normal')

def hidden_standard():
    m, lv, _, _ = pair(6, 4)
    close(kl_to_standard(m, lv), library(m, lv, 0 * m, 0 * lv), msg='kl_to_standard')

def hidden_never_negative():
    a = pair(500, 2)
    true(kl_normal(*a).min() >= -1e-5, 'A KL divergence can never be negative.', 'sign')

--- hints
- Write $\log p(x) - \log q(x)$ with the Gaussian formula. The $2\pi$ cancels.
- The average of $\frac{(x-m_1)^2}{\sigma_1^2}$ under $p$ is exactly 1. That is where the $-1$ comes from.
- Per coordinate: $\frac12\left[\log\frac{\sigma_2^2}{\sigma_1^2} + \frac{\sigma_1^2 + (m_1-m_2)^2}{\sigma_2^2} - 1\right]$

--- why
$$\mathrm{KL} = \frac12\sum_c\left[\log\frac{\sigma_2^2}{\sigma_1^2} + \frac{\sigma_1^2 + (m_1 - m_2)^2}{\sigma_2^2} - 1\right]$$

A shift costs the squared distance, measured in units of $\sigma_2$. A wrong width costs $\frac12(r - 1 - \log r)$ with $r = \sigma_1^2/\sigma_2^2$. This is 0 only for $r = 1$.

--- walkthrough
If $q$ is much narrower than $p$, the division by $\sigma_2^2$ makes the result huge: $q$ calls places impossible that $p$ visits all the time. The other way round costs far less, since the logarithm grows slowly. With equal variances the KL is a squared error, and this is how the loss of diffusion models becomes so simple.

--- mistakes
- [math] Forgetting the $-1$. The KL of a distribution with itself is then not 0.
- [sign] Turning the logarithm around. The result becomes negative for some widths.

--- wrong math
import torch
def kl_normal(m1, lv1, m2, lv2):
    return 0.5 * (lv2 - lv1 + (lv1 - lv2).exp() + (m1 - m2) ** 2 * (-lv2).exp()).sum(-1)
def kl_to_standard(m, lv):
    return 0.5 * (lv.exp() + m ** 2 - lv).sum(-1)

=== problem blind-digit-classifier
title: From memory: a classifier with no framework
node: surprise.math
also: chain.math descend.math score.math mix.math
stage: blind
load: 4/3
minutes: 25
tags: grad shape numerics

--- brief
No structure and no autograd, only what you know. Train a linear classifier for $\ax{V}$ classes with softmax and cross-entropy.

- `loss_and_grads(X, y, W, b)`: `X` is $(\ax{B}, \ax{C})$, `y` is $(\ax{B})$, `W` is $(\ax{C}, \ax{V})$, `b` is $(\ax{V})$. The logits are `X @ W + b`, the loss is the **mean** over the batch. Return `(loss, dW, db)`.
- `train(X, y, V, steps, lr)`: gradient descent on the full batch, starting from zeros. Return `(W, b)`.
- `predict(X, W, b)`: class ids, shape $(\ax{B})$.

The hidden tests train on real handwritten digits.

--- goals
- Connect loss, gradient and update without looking anything up

--- starter
import torch

--- solution
import torch

def loss_and_grads(X, y, W, b):
    z = X @ W + b                                   # (B, V)
    rows = torch.arange(len(y))
    log_p = z - z.logsumexp(1, keepdim=True)
    loss = -log_p[rows, y].mean()
    g = log_p.exp()                                 # prediction ...
    g[rows, y] -= 1                                 # ... minus truth
    g = g / len(y)
    return loss, X.T @ g, g.sum(0)

def train(X, y, V, steps, lr):
    W, b = torch.zeros(X.shape[1], V), torch.zeros(V)
    for _ in range(steps):
        _, dW, db = loss_and_grads(X, y, W, b)
        W, b = W - lr * dW, b - lr * db
    return W, b

def predict(X, W, b):
    return (X @ W + b).argmax(1)

--- tests
import lab
import torch.nn.functional as F

def test_gradients():
    X, y = torch.randn(7, 4), torch.randint(3, (7,))
    W, b = torch.randn(4, 3, requires_grad=True), torch.randn(3, requires_grad=True)
    L = F.cross_entropy(X @ W + b, y)
    L.backward()
    loss, dW, db = loss_and_grads(X, y, W.detach(), b.detach())
    close(loss, L, msg='loss')
    close(dW, W.grad, msg='dW')
    close(db, b.grad, msg='db')

def test_first_loss():
    X, y = torch.randn(5, 4), torch.randint(10, (5,))
    loss = loss_and_grads(X, y, torch.zeros(4, 10), torch.zeros(10))[0]
    close(loss, torch.tensor(10.).log(), msg='with zero weights every class is equally likely')

def hidden_large_logits():
    X, y = torch.ones(1, 1), torch.tensor([1])
    loss, dW, db = loss_and_grads(X, y, torch.tensor([[500., 0.]]), torch.zeros(2))
    close(loss, torch.tensor(500.), msg='a confident mistake')
    close(db, torch.tensor([1., -1.]), msg='db for a confident mistake')

def hidden_digits():
    x, y = lab.digits()
    xt, yt = lab.digits('test')
    W, b = train(x.flatten(1), y, 10, steps=200, lr=0.5)
    acc = (predict(xt.flatten(1), W, b) == yt).float().mean().item()
    true(acc > 0.85, 'Accuracy on unseen digits is %.2f after 200 steps. More than 0.85 is expected.' % acc, 'grad')

--- hints
- Loss: smooth maximum of the logits minus the true logit, averaged.
- The gradient with respect to the logits is *prediction minus truth*, divided by the batch size. From there you need one matrix product and one sum.

--- why
$$\frac{\partial L}{\partial z} = \frac1B(P - Y), \qquad \frac{\partial L}{\partial W} = X^{\top}\frac{\partial L}{\partial z}$$

$Y$ is the one-hot table of the true classes.

--- walkthrough
Everything from the mathematics column meets here: a matrix product forward, its transpose backward, softmax in log space, the average surprise and a step against the gradient. A deep network adds layers between `X` and `z`, and leaves the ends as they are.

--- mistakes
- [math] Forgetting to divide the gradient by the batch size although the loss is a mean.
- [numerics] Computing the probabilities first and the logarithm afterwards.
- [grad] Averaging the gradient of the bias over the batch once more.

--- further
- Look at a column of `W` as an $8\times8$ picture with `lab.show`. What does the classifier look for in a 0?

--- wrong math
import torch
def loss_and_grads(X, y, W, b):
    z = X @ W + b
    r = torch.arange(len(y))
    lp = z - z.logsumexp(1, keepdim=True)
    g = lp.exp()
    g[r, y] -= 1
    return -lp[r, y].mean(), X.T @ g, g.sum(0)
def train(X, y, V, steps, lr):
    W, b = torch.zeros(X.shape[1], V), torch.zeros(V)
    for _ in range(steps):
        _, dW, db = loss_and_grads(X, y, W, b)
        W, b = W - lr * dW, b - lr * db
    return W, b
def predict(X, W, b): return (X @ W + b).argmax(1)

=== problem log-sum-exp
title: Add numbers you only know as logarithms
node: digits.math
also: score.math
stage: scratch
load: 3/2
minutes: 13
tags: numerics shape grad

--- brief
Write `log_sum_exp(x, dim, keepdim=False)`, which computes $\log\sum_j e^{x_j}$ along one axis, safely:

- entries of 1000 or -1000 give finite, correct results
- $-\infty$ is a legal entry. It stands for "probability 0". If **all** entries along the axis are $-\infty$, the result is $-\infty$, not `nan`.
- the gradient must be right too: it is the softmax of `x`

Then use it for `log_mean_exp(x, dim)`: the logarithm of the *average* of the $e^{x_j}$.

Do not call `torch.logsumexp`, `softmax` or `log_softmax`.

--- goals
- Move the calculation into a safe range and back
- Handle the edge where the shift itself is infinite

--- starter
import torch

def log_sum_exp(x, dim, keepdim=False):
    raise NotImplementedError

def log_mean_exp(x, dim):
    raise NotImplementedError

--- solution
import math
import torch

def log_sum_exp(x, dim, keepdim=False):
    m = x.detach().max(dim=dim, keepdim=True).values
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))      # inf - inf would be nan
    out = m + (x - m).exp().sum(dim=dim, keepdim=True).log()
    return out if keepdim else out.squeeze(dim)

def log_mean_exp(x, dim):
    return log_sum_exp(x, dim) - math.log(x.shape[dim])

--- tests
INF = float('inf')

def test_moderate():
    x = torch.randn(3, 4)
    close(log_sum_exp(x, 1), x.exp().sum(1).log(), msg='moderate numbers, dim=1')
    shape(log_sum_exp(x, 0, keepdim=True), (1, 4), 'keepdim=True')

def test_large():
    x = torch.tensor([[1000., 1000.], [-1000., -1000.]])
    close(log_sum_exp(x, 1), torch.tensor([1000.6931, -999.3069]), msg='1000 and -1000')

def test_mean():
    x = torch.randn(5, 3)
    close(log_mean_exp(x, 0), x.exp().mean(0).log(), msg='log_mean_exp')

def hidden_probability_zero():
    x = torch.tensor([[-INF, 2.], [-INF, -INF]])
    out = log_sum_exp(x, 1)
    close(out[0], torch.tensor(2.), msg='one entry with probability 0')
    true(out[1].item() == -INF, 'All entries are -inf, so the sum is 0 and its logarithm -inf. You got %r.' % out[1].item(), 'numerics')

def hidden_gradient():
    x = torch.tensor([500., 499., 0.], requires_grad=True)
    log_sum_exp(x, 0).backward()
    close(x.grad, x.detach().softmax(0), msg='the gradient, which should be the softmax')

def hidden_inner_axis():
    x = torch.randn(2, 3, 4) * 100
    close(log_sum_exp(x, 1), x.logsumexp(1), msg='dim=1 of three axes')

--- hints
- Pull out the largest entry: $\sum_j e^{x_j} = e^{m}\sum_j e^{x_j - m}$.
- Keep the axis while you compute, so that `x - m` broadcasts, and squeeze it only at the end.
- If the maximum is $-\infty$, then $x - m$ is $-\infty + \infty$, which is `nan`. In that case shift by 0 instead.

--- why
$$\log\sum_j e^{x_j} = m + \log\sum_j e^{x_j - m}$$

This holds for every $m$. With $m = \max_j x_j$, all exponents are at most 0 and one of them is exactly 0. So the inner sum lies between 1 and $n$, where the logarithm is harmless.

--- walkthrough
The shift is a constant that cancels, so `detach` changes no gradient and saves work. Log-sum-exp is a smooth maximum: it lies between $m$ and $m + \log n$. It appears in cross-entropy, in mixtures, in beam search and in importance-weighted bounds.

--- mistakes
- [numerics] Adding a small constant inside the logarithm. It prevents `-inf` and returns wrong numbers instead.
- [shape] Subtracting a maximum without `keepdim`.

--- wrong numerics
import math
import torch
def log_sum_exp(x, dim, keepdim=False):
    m = x.max(dim=dim, keepdim=True).values
    out = m + (x - m).exp().sum(dim=dim, keepdim=True).log()
    return out if keepdim else out.squeeze(dim)
def log_mean_exp(x, dim):
    return log_sum_exp(x, dim) - math.log(x.shape[dim])

=== problem bce-that-survives
title: The loss that stops teaching
node: digits.math
also: surprise.math slope.math
stage: debug
load: 3/2
minutes: 13
tags: numerics grad math

--- brief
`bce(z, y)` is the binary cross-entropy for logits `z` and labels `y` between 0 and 1, both of shape $(N)$:

$$-\left[y\log p + (1 - y)\log(1 - p)\right], \quad p = \sigma(z)$$

averaged over $N$. Somebody saw `nan` in training and added a clamp. The `nan` is gone. But now the loss of a badly wrong example is capped at 16, and its gradient is **exactly 0**: the worst mistakes are the only ones that the model never corrects.

Repair the function for logits of any size, without `binary_cross_entropy_with_logits`. `F.softplus` and `torch.log1p` are allowed.

--- goals
- See that hiding a `nan` is not the same as fixing it
- Derive a form without probabilities

--- starter
import torch
import torch.nn.functional as F

def bce(z, y):
    p = torch.sigmoid(z).clamp(1e-7, 1 - 1e-7)
    return -(y * p.log() + (1 - y) * (1 - p).log()).mean()

--- solution
import torch
import torch.nn.functional as F

def bce(z, y):
    # -log(sigmoid(z)) = softplus(-z)   and   -log(1 - sigmoid(z)) = softplus(z)
    return (y * F.softplus(-z) + (1 - y) * F.softplus(z)).mean()

--- tests
def test_moderate():
    z, y = torch.randn(20), torch.randint(2, (20,)).float()
    close(bce(z, y), F.binary_cross_entropy_with_logits(z, y), msg='moderate logits')

def test_badly_wrong():
    close(bce(torch.tensor([-200.]), torch.tensor([1.])), torch.tensor(200.), msg='logit -200, label 1')
    close(bce(torch.tensor([90.]), torch.tensor([0.])), torch.tensor(90.), msg='logit 90, label 0')

def test_gradient_of_the_worst():
    z = torch.tensor([-60., 60.], requires_grad=True)
    bce(z, torch.tensor([1., 0.])).backward()
    true(z.grad.abs().min() > 0, 'The gradient of a badly wrong example is 0. It will never be corrected.', 'grad')
    close(z.grad, torch.tensor([-.5, .5]), msg='gradient, sigmoid(z) - y divided by N')

def hidden_soft_labels():
    z, y = torch.randn(10) * 30, torch.rand(10)
    close(bce(z, y), F.binary_cross_entropy_with_logits(z, y), msg='labels between 0 and 1')

def hidden_right_and_sure():
    z = torch.tensor([50., -50.], requires_grad=True)
    loss = bce(z, torch.tensor([1., 0.]))
    loss.backward()
    true(0 <= loss.item() < 1e-6 and torch.isfinite(z.grad).all(), 'Sure and right should cost almost nothing.', 'numerics')

--- hints
- The clamp treats the symptom. The disease is the way from $z$ to $p$ and back to $\log p$.
- $-\log\sigma(z) = \log(1 + e^{-z})$, which is softplus of $-z$.
- $1 - \sigma(z) = \sigma(-z)$. So the second term is softplus of $+z$.

--- why
$$L = y\,\mathrm{sp}(-z) + (1-y)\,\mathrm{sp}(z), \quad \mathrm{sp}(x) = \log(1+e^x)$$

Since the slope of softplus is $\sigma$, you get $\frac{\partial L}{\partial z} = \sigma(z) - y$. For a wrong and very sure model this is close to $\pm1$, never 0.

--- walkthrough
`clamp` has the slope 0 outside its range, so the chain rule multiplies everything behind it by 0. `F.softplus` handles large inputs internally: for large $x$ it returns $x$ itself. In `float32`, $\sigma(z)$ is rounded to exactly 1 from about $z = 17$, so this matters for quite ordinary logits.

--- mistakes
- [grad] Clamping probabilities. The loss looks fine, and the gradient is gone.
- [math] Moving the clamp to the logits. That has the same zero slope outside the range.

--- wrong grad
import torch
import torch.nn.functional as F
def bce(z, y):
    z = z.clamp(-50, 50)
    return (y * F.softplus(-z) + (1 - y) * F.softplus(z)).mean()

=== problem variance-on-the-fly
title: Mean and variance of a stream
node: digits.math
also: average.math compose.py
stage: scratch
load: 4/3
minutes: 20
tags: numerics math

--- brief
A hundred million rows do not fit in memory. You see them batch by batch and need mean and variance at the end. Write the class `Stats`:

- `Stats(C)` creates empty statistics for $\ax{C}$ features
- `update(X)`: `X` is $(N, \ax{C})$, and $N$ may be different every time. Do not store the rows.
- `mean()` and `var()`: shape $(\ax{C})$, over everything seen so far. `var` divides by the number of rows.
- `merge(other)`: adds the statistics that another worker has collected. `other` stays as it is.

Stay in `float32`. The data has a mean near 10 000 and a variance near 1, so $\mathbb E[x^2] - \mathbb E[x]^2$ is useless here.

--- goals
- Combine two partial results exactly
- Choose which quantities to carry so that nothing cancels

--- starter
import torch

class Stats:
    def __init__(self, C):
        self.n = 0
        self.m = torch.zeros(C)        # mean so far
        self.s = torch.zeros(C)        # sum of squared distances from that mean

    def update(self, X):
        raise NotImplementedError

    def merge(self, other):
        raise NotImplementedError

    def mean(self):
        raise NotImplementedError

    def var(self):
        raise NotImplementedError

--- solution
import torch

class Stats:
    def __init__(self, C):
        self.n = 0
        self.m = torch.zeros(C)        # mean so far
        self.s = torch.zeros(C)        # sum of squared distances from that mean

    def _add(self, n, m, s):
        if n == 0:
            return
        total = self.n + n
        d = m - self.m
        self.m = self.m + d * (n / total)
        self.s = self.s + s + d ** 2 * (self.n * n / total)
        self.n = total

    def update(self, X):
        if len(X):
            m = X.mean(0)
            self._add(len(X), m, ((X - m) ** 2).sum(0))

    def merge(self, other):
        self._add(other.n, other.m, other.s)

    def mean(self):
        return self.m

    def var(self):
        return self.s / self.n

--- tests
def feed(X, sizes):
    st = Stats(X.shape[1])
    for part in X.split(sizes):
        st.update(part)
    return st

def test_one_batch():
    X = torch.randn(50, 3)
    st = feed(X, [50])
    close(st.mean(), X.mean(0), msg='mean')
    close(st.var(), X.var(0, unbiased=False), msg='var')

def test_uneven_batches():
    X = torch.randn(60, 2) * 3 + 1
    st = feed(X, [1, 7, 40, 12])
    close(st.mean(), X.mean(0), msg='mean of batches of different size')
    close(st.var(), X.var(0, unbiased=False), msg='var of batches of different size')

def hidden_large_offset():
    X = torch.randn(5000, 2) + 10000
    st = feed(X, [100] * 50)
    want = X.double().var(0, unbiased=False).float()
    true(torch.allclose(st.var(), want, rtol=.02), 'The variance should be near %.2f, you got %.2f. Subtract the mean before you square.' % (want[0], st.var()[0]), 'numerics')

def hidden_drifting_data():
    X = torch.randn(300, 2) + torch.arange(300.)[:, None] / 30
    close(feed(X, [100] * 3).var(), X.var(0, unbiased=False), tol=1e-3, msg='batches whose means differ')

def hidden_merge():
    X = torch.randn(90, 4) * 2 - 5
    a, b = feed(X[:20], [20]), feed(X[20:], [30, 40])
    before = b.mean().clone()
    a.merge(b)
    close(a.mean(), X.mean(0), msg='mean after merge')
    close(a.var(), X.var(0, unbiased=False), tol=1e-3, msg='var after merge')
    close(b.mean(), before, msg='merge must not change the other object')

def hidden_merge_empty():
    X = torch.randn(10, 2)
    a = feed(X, [10])
    a.merge(Stats(2))
    close(a.var(), X.var(0, unbiased=False), msg='after merging empty statistics')

--- hints
- `update` and `merge` are the same operation. First reduce the batch to three things: its count, its mean and its sum of squared distances.
- The new mean moves from the old one towards the mean of the batch, by the fraction `n / total`.
- The squared distances add up, plus a correction because the two means differ: `d ** 2 * self.n * n / total`.

--- why
With $d = m_b - m_a$ and $n = n_a + n_b$:

$$m = m_a + \frac{n_b}{n}\,d, \qquad S = S_a + S_b + \frac{n_a n_b}{n}\,d^2$$

Every quantity that is added is a squared distance, so all terms are positive and nothing cancels.

--- walkthrough
For batches of one row this becomes **Welford's algorithm**. Averaging the variances of the batches would forget the last term, the spread *between* the batches. Batch normalisation across several GPUs merges its statistics with these formulas.

--- mistakes
- [math] Averaging batch variances. If the data drifts, the result is much too small.
- [numerics] Carrying the sum of squares. Near 10 000, `float32` cannot separate $10^8$ from $10^8 + 1$.
- [math] Weighting all batches equally although their sizes differ.

--- wrong numerics
import torch
class Stats:
    def __init__(self, C):
        self.n, self.a, self.b = 0, torch.zeros(C), torch.zeros(C)
    def update(self, X):
        self.n += len(X); self.a = self.a + X.sum(0); self.b = self.b + (X ** 2).sum(0)
    def merge(self, o):
        self.n += o.n; self.a = self.a + o.a; self.b = self.b + o.b
    def mean(self): return self.a / self.n
    def var(self): return self.b / self.n - self.mean() ** 2

=== problem bootstrap-the-difference
title: Is the new model really better?
node: hold.math
also: sample.math view.py
stage: component
load: 3/2
minutes: 15
tags: logic math perf

--- brief
Two models answered the **same** $n$ questions. `a` and `b` have shape $(n)$ and hold a score per question, for example 1 for right and 0 for wrong.

`diff_interval(a, b, draws=2000, level=0.95, seed=0)` returns `(low, high)`: a bootstrap interval for the average of `b - a`.

- draw `draws` new sets of $n$ questions, with replacement
- compute the mean difference for each
- return the values that cut off `(1 - level) / 2` at either end, as floats

Keep the pairs together: a hard question is hard for both. Use a private generator and no Python loop. `torch.quantile` helps.

--- goals
- Resample the right unit
- Turn a cloud of results into an interval

--- starter
import torch

def diff_interval(a, b, draws=2000, level=0.95, seed=0):
    raise NotImplementedError

--- solution
import torch

def diff_interval(a, b, draws=2000, level=0.95, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = (b - a).float()                                       # one number per question
    n = len(d)
    idx = torch.randint(n, (draws, n), generator=g)           # each row is a new test set
    means = d[idx].mean(1)
    tail = (1 - level) / 2
    return means.quantile(tail).item(), means.quantile(1 - tail).item()

--- tests
def test_identical_models():
    a = (torch.rand(200) < .7).float()
    lo, hi = diff_interval(a, a)
    true(lo == 0 and hi == 0, 'Both models gave the same answer to every question, so the difference is exactly 0. You got (%.3f, %.3f). Resample questions, not models.' % (lo, hi), 'logic')

def test_width():
    a, b = torch.zeros(400), torch.randn(400)
    lo, hi = diff_interval(a, b)
    want = 2 * 1.96 * b.std().item() / 20
    true(abs((hi - lo) / want - 1) < .15, 'The interval has the width %.3f, about %.3f was expected.' % (hi - lo, want), 'math')

def hidden_centre():
    a, b = torch.rand(300), torch.rand(300) + .5
    lo, hi = diff_interval(a, b)
    m = (b - a).mean().item()
    true(lo < m < hi, 'The interval (%.3f, %.3f) should contain the observed difference b - a = %.3f.' % (lo, hi, m), 'sign')

def hidden_level():
    a, b = torch.rand(200), torch.rand(200)
    w = [hi - lo for lo, hi in (diff_interval(a, b, level=.5), diff_interval(a, b, level=.95), diff_interval(a, b, level=.99))]
    true(w[0] < w[1] < w[2], 'More certainty needs a wider interval. Yours: %s.' % [round(x, 3) for x in w], 'math')

def hidden_repeatable():
    a, b = torch.rand(50), torch.rand(50)
    eq(diff_interval(a, b, seed=3), diff_interval(a, b, seed=3), 'the same seed twice')

def hidden_no_loop():
    a, b = torch.rand(50), torch.rand(50)
    n = ops(lambda: diff_interval(a, b, draws=300))
    true(n < 400, 'This uses %d tensor operations for 300 draws.' % n, 'perf')

--- hints
- First reduce each question to a single number, `d = b - a`. After that there is only one list to resample.
- `idx = torch.randint(n, (draws, n))` holds all new test sets at once, and `d[idx]` has the same shape.
- `means.quantile(0.025)` and `means.quantile(0.975)` for a level of 0.95.

--- why
Your sample is the best available picture of the world, so drawing from the sample imitates drawing from the world. The spread of the resampled means approximates the spread that new test sets would show.

$$\mathrm{Var}(b - a) = \mathrm{Var}(a) + \mathrm{Var}(b) - 2\,\mathrm{Cov}(a, b)$$

Pairing keeps the last term. Two similar models agree on most questions, so it is large, and the interval shrinks.

--- walkthrough
If the interval contains 0, the data does not show which model is better. That is no proof that they are equal. If the questions come in groups, such as ten per document, resample whole documents, because questions of one document are not independent.

--- mistakes
- [logic] Resampling `a` and `b` separately. It is valid, but it throws the pairing away and gives a far wider interval.
- [math] Drawing without replacement. Each new set is then the old one in another order, and the width is 0.

--- faster
For large $n$ and `draws`, process the draws in chunks. The index table alone holds `draws * n` integers of 8 bytes.

--- wrong logic
import torch
def diff_interval(a, b, draws=2000, level=0.95, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = len(a)
    ma = a[torch.randint(n, (draws, n), generator=g)].mean(1)
    mb = b[torch.randint(n, (draws, n), generator=g)].mean(1)
    t = (1 - level) / 2
    return (mb - ma).quantile(t).item(), (mb - ma).quantile(1 - t).item()

=== problem bias-and-variance
title: When a wrong estimator wins
node: hold.math
also: sample.math scale.math
stage: combine
load: 4/2
minutes: 18
tags: math logic

--- brief
The plain average of a sample is right on average. It is still not always the best guess. Shrinking it a little towards 0 adds bias and removes variance.

- `judge(guesses, truth)`: `guesses` has shape $(S)$, one guess from each of $S$ repeated experiments. Return `(bias2, variance, mse)`. The variance divides by $S$, so that `bias2 + variance == mse`.
- `shrunk(X, c)`: `X` is $(S, n)$, one experiment per row. Return `c` times the average of each row, shape $(S)$.
- `best_c(mu, sigma, n)`: the factor that minimises the expected squared error of `c * average` as a guess for `mu`, when the data has mean `mu` and standard deviation `sigma`. Derive the formula: write bias² and variance as functions of `c`, and set the slope to 0.

--- goals
- Measure bias and variance from repeated experiments
- Find the best compromise between them with a derivative

--- starter
import torch

def judge(guesses, truth):
    raise NotImplementedError

def shrunk(X, c):
    raise NotImplementedError

def best_c(mu, sigma, n):
    raise NotImplementedError

--- solution
import torch

def judge(guesses, truth):
    centre = guesses.mean()
    bias2 = (centre - truth) ** 2
    variance = ((guesses - centre) ** 2).mean()
    return bias2, variance, ((guesses - truth) ** 2).mean()

def shrunk(X, c):
    return c * X.mean(1)

def best_c(mu, sigma, n):
    return mu ** 2 / (mu ** 2 + sigma ** 2 / n)

--- tests
def test_judge():
    b, v, m = judge(torch.tensor([1., 3.]), 0.)
    close(torch.stack([b, v, m]), torch.tensor([4., 1., 5.]), msg='guesses 1 and 3 for the truth 0: bias^2, variance, mse')

def test_shrunk():
    close(shrunk(torch.tensor([[2., 4.], [0., 6.]]), .5), torch.tensor([1.5, 1.5]), msg='shrunk')

def test_adds_up():
    b, v, m = judge(torch.randn(100) + .3, 1.)
    close(b + v, m, msg='bias^2 + variance')

def hidden_best_c():
    close(best_c(1., 2., 4), .5, msg='mu = 1, sigma = 2, n = 4')
    close(best_c(2., 1., 100), 4 / 4.01, msg='plenty of data: hardly any shrinking')

def hidden_best_c_wins():
    mu, sigma, n = 1., 3., 5
    X = torch.randn(40000, n) * sigma + mu
    c = best_c(mu, sigma, n)
    errs = {k: judge(shrunk(X, k), mu)[2].item() for k in (c, 1., c * .7, c * 1.4)}
    true(min(errs, key=errs.get) == c, 'Another factor has a smaller squared error than your c = %.3f.' % c, 'math')

--- hints
- The average of $n$ values has the mean $\mu$ and the variance $\sigma^2/n$. What do they become after multiplying by $c$?
- The bias is $c\mu - \mu$ and the variance is $c^2\sigma^2/n$.
- Set the slope of $(c-1)^2\mu^2 + c^2\sigma^2/n$ to 0: $2(c-1)\mu^2 + 2c\,\sigma^2/n = 0$.

--- why
$$c^{*} = \frac{\mu^2}{\mu^2 + \sigma^2/n}$$

This is signal over signal plus noise. With much data the noise vanishes and $c^* \to 1$. With little data it pays to be modest.

--- walkthrough
You need the unknown $\mu$ to compute $c^*$, so this is not a recipe for practice. It is a proof that *some* shrinking always helps. Weight decay is that idea for networks: it pulls all weights towards 0, accepts a bias, and gets a smaller variance in return. The strength is then chosen on validation data.

--- mistakes
- [math] Using $\sigma^2$ in place of $\sigma^2/n$. The noise of the average is what counts.
- [math] Dividing by $S - 1$ in the variance. Then the two parts do not add up to the squared error.

--- wrong math
import torch
def judge(guesses, truth):
    return (guesses.mean() - truth) ** 2, guesses.var(), ((guesses - truth) ** 2).mean()
def shrunk(X, c): return c * X.mean(1)
def best_c(mu, sigma, n): return mu ** 2 / (mu ** 2 + sigma ** 2)
