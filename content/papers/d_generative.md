=== paper paper-vae
title: Auto-Encoding Variational Bayes
authors: Kingma, Welling
year: 2013
url: https://arxiv.org/abs/1312.6114
teaches: surprise.gen sample.gen
minutes: 45
hook: The formula for a good generative model was known for decades. It contained an integral that nobody could compute, and a gradient that nobody could take.

--- predict
q: First pass. You want a model $p(x) = \int p(x\mid z)\,p(z)\,dz$ of images, with a neural network as $p(x \mid z)$. Why not simply draw many $z$ and average $p(x\mid z)$?
- [ ] The average is biased :: It is unbiased. The trouble is its variance. | math
- [x] For a given image nearly every random $z$ gives almost zero :: You would draw millions of codes that have nothing to do with this image. You need somebody who proposes **plausible** codes for this $x$. That is the encoder.
- [ ] Neural networks cannot output probabilities :: They can, with a softmax or as the parameters of a distribution. | concept

--- text
**Contribution in one line.** Train a network $q(z\mid x)$ that proposes codes, together with the generator, by gradient descent on one bound.

**Known before:** variational inference, but with formulas derived by hand for every model, or with gradient estimates too noisy to use.

**New here:** the **reparameterised** sample, which gives a gradient with low variance, and one encoder for all images instead of an optimisation for each.

--- text
The bound. Multiply and divide by $q$ inside the logarithm, then use that the logarithm of an average is at least the average of the logarithms:

$$\log p(x) \ge \mathbb{E}_{q(z\mid x)}\big[\log p(x\mid z)\big] - \mathrm{KL}\big(q(z\mid x)\,\|\,p(z)\big)$$

The missing piece is exactly $\mathrm{KL}(q(z\mid x)\,\|\,p(z\mid x))$: the better the encoder, the tighter the bound.

--- problem gaussian-kl

--- predict
q: The paper has two estimators. Version A samples both terms. Version B computes the KL with a formula and samples only the reconstruction. Why is B usually better?
- [ ] It is unbiased, and A is biased :: Both are unbiased. | math
- [x] What you compute exactly adds no noise :: The KL between two Gaussians has a closed form. Every part that you take out of the sampling lowers the variance of the gradient.
- [ ] It needs no encoder :: Both need $\mu$ and $\sigma$ from the encoder. | concept

--- problem vae-assembly

--- predict
q: The paper varies the number of latent features. For an ordinary autoencoder more latents mean less compression and, at some point, overfitting. What happens to the test bound of a VAE when you give it far too many?
- [ ] It gets much worse, by overfitting :: That was the common expectation, and the paper reports the opposite. | concept
- [x] Almost nothing, it does not use them :: Each used latent feature costs KL. If it does not improve the reconstruction by more than that, the best choice is $\mu = 0, \sigma = 1$, and the feature stays silent.
- [ ] It improves steadily :: Only until the useful information is encoded. | concept

--- code title="Mini reproduction: superfluous latents"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, xt = lab.digits()[0].flatten(1), lab.digits('test')[0].flatten(1)

class VAE(nn.Module):
    def __init__(self, Z, H=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(64, H), nn.Tanh(), nn.Linear(H, 2 * Z))
        self.dec = nn.Sequential(nn.Linear(Z, H), nn.Tanh(), nn.Linear(H, 64))
    def terms(self, x):
        mu, logvar = self.enc(x).chunk(2, 1)
        z = mu + (logvar / 2).exp() * torch.randn_like(mu)
        rec = F.binary_cross_entropy_with_logits(self.dec(z), x, reduction='none').sum(1)
        kl = .5 * (mu ** 2 + logvar.exp() - logvar - 1)          # one number per latent feature
        return rec, kl

print(' Z   train    test    KL   latents in use')
for Z in (1, 2, 4, 8, 32):
    torch.manual_seed(0)
    net = VAE(Z)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for step in range(500):
        rec, kl = net.terms(x[torch.randint(0, 1500, (128,))])
        loss = (rec + kl.sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        a = [torch.stack([(r + k.sum(1)).mean() for r, k in [net.terms(d) for _ in range(5)]]).mean().item() for d in (x, xt)]
        per = net.terms(xt)[1].mean(0)
    print(f'{Z:>2} {a[0]:>7.2f} {a[1]:>7.2f} {per.sum().item():>6.2f}   {int((per > .05).sum())} of {Z}')

--- reflect
q: Numbers are nats per image, lower is better. Does the claim survive, and how do you explain the last column?
model: It survives. From 1 to 4 latents the test loss improves, and with 32 it is only a few tenths of a nat worse than with 4, not the collapse one would expect from overfitting. The last column shows the mechanism: of 32 features only a few carry a KL above 0.05 nats. The model turns off what does not pay. The small remaining loss is probably an effect of the optimisation: the unused features inject noise that the decoder must first learn to ignore.

--- predict
q: Your VAE has a reconstruction loss of 0.3 and a KL of 0.00001. The paper reports about 100 nats per MNIST image. What do you check first?
- [ ] The number of latents :: It does not change the scale of the loss by a factor of 300. | concept
- [x] Whether the reconstruction is averaged over pixels :: 0.3 per pixel times 784 pixels is about 235 nats per image. With the mean, the KL term weighs 784 times too much, and the encoder is switched off. This is the most frequent VAE bug.
- [ ] The learning rate :: It would not make the KL vanish so completely. | concept

--- reflect
q: Name a limit of the method, and an idea to test in an afternoon.
model: The encoder may only output a Gaussian with independent features. The true posterior can be curved or have several peaks, and then the bound stays loose. A test: with a 2D latent space evaluate the true posterior on a grid for some images, and compare it with the encoder's Gaussian. Then put one or two coupling layers after the encoder, and measure how much the bound improves.

=== paper paper-ddpm
title: Denoising Diffusion Probabilistic Models
authors: Ho, Jain, Abbeel
year: 2020
url: https://arxiv.org/abs/2006.11239
teaches: noise.gen place.gen
minutes: 50
hook: The idea had been published in 2015 and hardly noticed. Five years later, a different target and a simpler loss made it the best image generator.

--- predict
q: First pass. The paper trains with a loss that is **not** the variational bound: it drops the correct weights. Samples get better, the likelihood gets worse. How can that be?
- [ ] The bound was derived wrongly :: The bound is right. The question is what it rewards. | math
- [x] The bound spends most of its weight on tiny noise that no eye can see :: Describing the last invisible bits of every pixel is expensive in nats. Dropping the weights moves the effort to larger noise levels, where layout and shape are decided.
- [ ] Likelihood and quality have nothing to do with each other :: They are related, but they are different goals. This paper shows how far they can drift apart. | concept

--- text
**Contribution in one line.** Predict the *noise*, with an unweighted squared error, using one U-Net shared over all noise levels.

**Known before:** the chain of small noising steps and its reversal (Sohl-Dickstein, 2015), and learning gradients of the log density at many noise levels (Song, 2019).

**New here:** both are the same thing, seen through the noise prediction, and they work at the level of the best GANs.

--- text
Annotate before you code. $x_0$ is $(\ax{B}, \ax{C}, h, w)$, $t$ is $(\ax{B},)$, and $\bar\alpha_t$ must be viewed as $(\ax{B}, 1, 1, 1)$:

$$L_{\text{simple}} = \mathbb{E}\left\lVert \epsilon - \epsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\; t\big)\right\rVert^2$$

The schedule: $\beta$ grows linearly from 0.0001 to 0.02 over 1000 steps.

--- number
q: With that schedule $\log\bar\alpha_{1000} \approx -\sum\beta_t = -10.05$. About what fraction of the original **amplitude** is left at the end?
answer: 0.0066
tol: 0.0006
why: The amplitude is $\sqrt{\bar\alpha} = e^{-5.03} = 0.0066$. The last step must be practically pure noise, because sampling starts from pure noise. With 100 steps and the same $\beta$ values you would keep 60% of the signal, and sampling would start from the wrong place.

--- problem forward-noising

--- problem diffusion-loss

--- problem ddpm-reverse-step

--- predict
q: Now an ablation. You leave out the fresh noise while sampling and only subtract the prediction, with the same formula. What happens?
- [ ] Samples get cleaner, there is less noise :: That is the obvious guess. The formula is built for a random step, and without the noise the variance comes out too small at every step. | concept
- [x] The points contract and miss the data completely :: Each step shrinks a little too much, and nothing makes up for it. Deterministic sampling is possible, but it needs a different formula: DDIM.
- [ ] Nothing changes :: Only for a single step. The effect adds up. | concept

--- code title="Mini reproduction with three ablations"
import torch, torch.nn as nn, torch.nn.functional as F, lab
data, _ = lab.moons(2000, noise=0.08)
data = (data - data.mean(0)) / data.std(0)

def run(N, target='noise', fresh=True, steps=800):
    torch.manual_seed(0)
    beta = torch.linspace(1e-4, .02, 1000)
    abar = (1 - beta).cumprod(0)[torch.linspace(0, 999, N).long()]       # N levels taken from the paper's schedule
    alpha = abar / torch.cat([torch.ones(1), abar[:-1]])                 # the matching single steps
    wave = torch.arange(N)[:, None] / N * torch.tensor([1., 2., 4., 8.]) * 3.14
    wave = torch.cat([wave.sin(), wave.cos()], 1)
    net = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
    opt = torch.optim.Adam(net.parameters())
    for i in range(steps):
        opt.param_groups[0]['lr'] = 1e-2 * (1 - i / steps)
        x0, t, eps = data[torch.randint(0, 2000, (256,))], torch.randint(0, N, (256,)), torch.randn(256, 2)
        a = abar[t, None]
        out = net(torch.cat([a.sqrt() * x0 + (1 - a).sqrt() * eps, wave[t]], 1))
        loss = F.mse_loss(out, eps if target == 'noise' else x0)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x = torch.randn(500, 2)
        for t in reversed(range(N)):
            out = net(torch.cat([x, wave[t].expand(500, 8)], 1))
            a, before = abar[t], abar[t - 1] if t else torch.tensor(1.)
            eps = out if target == 'noise' else (x - a.sqrt() * out) / (1 - a).sqrt()
            x = (x - (1 - alpha[t]) / (1 - a).sqrt() * eps) / alpha[t].sqrt()
            if t and fresh:
                x = x + ((1 - before) / (1 - a) * (1 - alpha[t])).sqrt() * torch.randn_like(x)
    d = torch.cdist(x, data)
    return d.min(1).values.lt(.1).float().mean().item(), d.min(0).values.lt(.2).float().mean().item()

print('levels  target       fresh noise   on the data   data covered')
for N, target, fresh in ((5, 'noise', True), (20, 'noise', True), (100, 'noise', True), (100, 'clean data', True), (100, 'noise', False)):
    a, b = run(N, target, fresh)
    print(f'{N:>4}    {target:<12} {str(fresh):<12} {a:>8.2f} {b:>13.2f}')

--- reflect
q: "On the data" asks for quality, "covered" for variety. Compare the last three rows with the paper, which prefers the noise as target.
model: Without fresh noise nothing lands on the data, as predicted. Few levels are clearly worse, and 20 are nearly as good as 100 on this easy problem. The surprise is the target: here predicting the clean data gives more points on the moons than predicting the noise, but covers less of them. The paper found the noise target better for images. In two dimensions, clean points on a thin curve are easy to predict directly. In images with thousands of dimensions the balance is different. So the ablation reproduces the method and not this particular preference.

--- predict
q: Your samples look like washed-out grey noise, although the training loss is low. What do you check first?
- [ ] Train longer :: The loss is already low, so the network can name the noise. | concept
- [x] That training and sampling use the same schedule, the same time indices and the same data range :: The three classics: $t$ from 1 to $N$ in one place and from 0 in the other, images in $[0, 1]$ instead of $[-1, 1]$, and $\bar\alpha$ where $\alpha$ belongs. Test with a known $\epsilon$ first.
- [ ] A larger U-Net :: It would lower the loss a little and leave the bug in place. | concept

--- reflect
q: Name the main limit of the paper, and an idea to test.
model: It takes 1000 network calls for one batch of images, against one call for a GAN. Most of the later work attacks this: DDIM, better solvers, distillation, flow matching. A small test: keep the trained model and choose 20 of the 100 levels, evenly in time in one case and evenly in log signal-to-noise ratio in the other. If quality depends on where the steps are spent, the two should differ at equal cost.

=== paper paper-flow-matching
title: Flow Matching for Generative Modeling
authors: Lipman, Chen, Ben-Hamu, Nickel, Le
year: 2022
url: https://arxiv.org/abs/2210.02747
teaches: noise.research
minutes: 40
hook: Diffusion came with stochastic processes, schedules and a reversal in time. This paper shows that a regression on arrows is enough.

--- predict
q: First pass. You want a velocity field that carries noise to data. The obvious loss compares your field with the true one, $u_t(x)$, which nobody knows. What is the way out?
- [ ] Simulate the flow during training and compare the end points :: This is how continuous flows were trained before. It works, and it is very slow. | concept
- [x] Regress on the velocity towards **one** data point, which is trivial, and let the average do the rest :: The conditional loss differs from the impossible one only by a constant. So both have the same gradient. This is the theorem of the paper.
- [ ] Use a discriminator :: That would be a GAN, with all its instabilities. | concept

--- text
**Contribution in one line.** Choose any path $x_t = \sigma_t x_0 + \alpha_t x_1$ between noise and data, regress its velocity, and you have a generator.

**Known before:** diffusion and its deterministic sampler, continuous normalising flows.

**New here:** the path is a free choice. Diffusion is one of them. The simplest is a straight line at constant speed.

--- text
Why the trick works, in one line. A squared error is minimised by the conditional mean:

$$v^{*}(x, t) = \mathbb{E}\big[\,\dot{x}_t \mid x_t = x\,\big]$$

And this mean is precisely the field that moves the whole noise distribution onto the data distribution. You used the same fact for the noise prediction in DDPM.

--- problem flow-matching

--- predict
q: The paper argues that straight paths need fewer solver steps. On which kind of data would you expect this to **fail**?
- [ ] On images, they are complicated :: There it was shown to help. | concept
- [x] On data that is already as spread out as the noise :: Look at the middle of the line, $t = \frac12$. Two independent variables of variance 1 average to variance $\frac12$. So the cloud must first shrink and then grow again. A diffusion path keeps the variance at 1 and has less to do.
- [ ] It cannot fail, a line is the shortest path :: The single lines are short. The field you follow is their average, and it need not be straight. | concept

--- code title="Straight against curved, on two kinds of data"
import math, torch, torch.nn as nn, torch.nn.functional as F, lab
digits = lab.digits()[0].flatten(1) * 2 - 1                  # 64 numbers from -1 to 1
moons, _ = lab.moons(2000, noise=0.08)
moons = (moons - moons.mean(0)) / moons.std(0)               # 2 numbers, as wide as the noise

def path(kind, x0, x1, t):                                   # a point between noise and data, and its velocity
    if kind == 'straight':
        return (1 - t) * x0 + t * x1, x1 - x0
    a = t * math.pi / 2                                      # like diffusion: the variances add up to 1
    return a.cos() * x0 + a.sin() * x1, math.pi / 2 * (a.cos() * x1 - a.sin() * x0)

class Net(nn.Module):
    def __init__(self, D, H=192):
        super().__init__()
        self.enter, self.time = nn.Linear(D, H), nn.Linear(9, H)
        self.body = nn.Sequential(nn.SiLU(), nn.Linear(H, H), nn.SiLU(), nn.Linear(H, D))
    def forward(self, x, t):
        w = torch.cat([t] + [f(t * k) for k in (2., 4., 8., 16.) for f in (torch.sin, torch.cos)], 1)
        return self.body(self.enter(x) + self.time(w))

def train(data, kind, steps=500):
    torch.manual_seed(0)
    net = Net(data.shape[1])
    opt = torch.optim.Adam(net.parameters())
    for i in range(steps):
        opt.param_groups[0]['lr'] = 4e-3 * (1 - i / steps)
        x1 = data[torch.randint(0, len(data), (128,))]
        t = torch.rand(128, 1)
        xt, v = path(kind, torch.randn_like(x1), x1, t)
        loss = F.mse_loss(net(xt, t), v)
        opt.zero_grad(); loss.backward(); opt.step()
    return net

@torch.no_grad()
def walk(net, x, n):                                         # n Euler steps
    for i in range(n):
        x = x + net(x, torch.full((len(x), 1), i / n)) / n
    return x

calls = (1, 2, 4, 8, 16)
print('how far a short walk ends from a walk with 100 steps')
print(' ' * 14 + 'calls:' + ''.join(f'{n:>6}' for n in calls) + '   to nearest real point')
for name, data in (('digits', digits), ('moons', moons)):
    for kind in ('straight', 'curved'):
        net = train(data, kind)
        torch.manual_seed(1)
        start = torch.randn(400, data.shape[1])
        goal = walk(net, start, 100)
        gap = [(walk(net, start, n) - goal).pow(2).mean().sqrt().item() for n in calls]
        print(f'{name:<8}{kind:<12}' + ''.join(f'{g:>6.2f}' for g in gap) + f'{torch.cdist(goal, data).min(1).values.mean().item():>12.2f}')

--- reflect
q: Where does the paper's claim hold, where not, and what decides it?
model: On digits the straight path is clearly better with a single call, slightly better with two, and no better from four calls on. It also ends a little closer to real digits. On the moons the diffusion path wins by a wide margin at every budget. The moons were scaled to the variance of the noise, so with straight lines the cloud shrinks and grows again. Most of the 64 directions of the digits hardly vary, so there the flow only has to contract. So "straighter" is a property of the path and the data together.

--- number
q: Check the explanation. Noise and data both have variance 1 and are independent. What is the variance of $x_t = (1-t)x_0 + t\,x_1$ at $t = 0.5$?
answer: 0.5
why: $(1-t)^2 + t^2 = 0.25 + 0.25 = 0.5$. The cloud shrinks to 71% of its width in the middle of the way. With $\cos$ and $\sin$ as factors the variance would be 1 all the time.

--- predict
q: You load the weights of a flow-matching model from another code base, and the samples are pure noise. What is the most likely reason?
- [ ] The network is broken :: Test that last. Conventions are more often to blame. | concept
- [x] In that code base $t = 0$ is the data, or the velocity has the opposite sign :: Both conventions are common. Take one real image, build $x_t$ by hand, and see which sign brings you closer to the image.
- [ ] Too few steps :: With too few steps you would get blurry images, not noise. | concept

--- problem ddim-skip

--- reflect
q: Propose an experiment that follows from your own table.
model: The table suggests that the best path depends on the spread of the data. So make the spread the variable: scale the digits to several sizes, train both paths at each, and plot the error at 2 calls against the scale. If the explanation is right, the curves cross where the data becomes about as wide as the noise. This would also explain why large models tune the scale of their latent space.
