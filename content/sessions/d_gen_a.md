=== session codes-you-can-walk
title: From compressing digits to inventing them
teaches: embed.gen sample.gen surprise.gen
minutes: 32
hook: An autoencoder can rebuild any image it has seen. Ask it for a new one and you get mush. Two small changes fix this.

--- predict
q: You trained an autoencoder on digits: 64 pixels to 6 numbers and back. Now you pick 6 random numbers and decode them. What comes out?
- [ ] A random but proper digit :: Only if every point of the code space were taught to be a digit. The decoder was trained on 1500 points and nowhere else. | concept
- [x] Often a blurry mixture that is no digit :: Between and around the known codes nobody told the decoder what to do. The space has **holes**.
- [ ] An exact copy of a training image :: You would have to hit the code of that image by luck. | concept

--- text
You want a **latent space** you can walk through: every point decodes to something sensible, and nearby points decode alike. Two changes to the autoencoder give you that:

- The encoder returns not a point but a small **cloud**: a mean $\mu$ and a spread $\sigma$. You decode a random point from it. So the whole neighbourhood of a code must decode to the same image.
- A penalty pulls all clouds towards one standard normal cloud. So there is no empty space between them, and you know where to look for new images.

--- predict node="sample.gen"
q: The new step is "draw $z$ from a normal distribution with mean $\mu$ and spread $\sigma$". How should the gradient get from $z$ back to $\mu$?
- [ ] Through `torch.normal(mu, sigma)`, autograd handles it :: The call runs, and the gradient that comes back is exactly zero. A draw is not a function with a slope. | grad
- [x] Write $z = \mu + \sigma\epsilon$ with $\epsilon$ drawn from a fixed normal :: Now $z$ is an ordinary function of $\mu$ and $\sigma$, and the randomness is just an input. This is the **reparameterisation trick**.
- [ ] It cannot, so the encoder has to be trained separately :: This was a serious obstacle until 2013, and the trick removes it. | concept

--- fill node="sample.gen"
q: The network outputs `logvar`, the logarithm of the variance, because a logarithm may be negative. Write the sample, then check both slopes.
why: $\sigma = e^{\text{logvar}/2}$, since the square root halves the exponent. The slope with respect to $\mu$ is 1 and with respect to $\sigma$ it is $\epsilon$: an unlucky draw far from the centre gives a strong hint about the spread.
import torch
mu = torch.tensor([1., 2.], requires_grad=True)
logvar = torch.tensor([0., 1.], requires_grad=True)
eps = torch.randn(2)
z = mu + torch.exp([[0.5||1 / 2]] * logvar) * [[eps]]
z.sum().backward()
print('slope for mu    ', mu.grad)
print('slope for logvar', logvar.grad, 'expected', (0.5 * torch.exp(0.5 * logvar) * eps).detach())

--- number node="surprise.gen"
q: The penalty is the KL divergence from the cloud to the standard normal: $\frac12(\mu^2 + \sigma^2 - \log\sigma^2 - 1)$ per latent feature. What does a cloud with $\mu = 1$ and $\sigma = 1$ pay, in nats?
answer: 0.5
tol: 0.001
why: $\frac12(1 + 1 - 0 - 1) = 0.5$. With $\mu = 0$ and $\sigma = 1$ it pays nothing, and then the code says nothing about the image. The KL is the price of information.

--- text
Both terms together:

$$L = \underbrace{-\log p(x \mid z)}_{\text{rebuild the image}} + \;\beta\cdot\underbrace{\mathrm{KL}(q(z \mid x)\,\|\,\mathcal{N}(0,1))}_{\text{keep the codes in order}}$$

With $\beta = 1$ this is an upper bound on the surprise $-\log p(x)$ of a real image. Turned around it is a lower bound on the log likelihood, the "evidence lower bound" or **ELBO**. So a VAE is trained by the same principle as a classifier: be less surprised by the data.

--- lab latent
Walk through the plane with a KL weight of zero and look for holes. Then raise the weight and walk the same way again. At the end raise it to the maximum, and describe what the decoder does then.

--- predict node="surprise.gen"
q: You raise $\beta$ to 30. What will the encoder do?
- [ ] Learn better codes, because the space is tidier :: Tidier, yes. But the cheapest code is now one that says nothing. | concept
- [x] Output $\mu = 0$, $\sigma = 1$ for every image :: The KL is then zero, and the decoder receives pure noise. It answers with the average image. This is **posterior collapse**.
- [ ] Output $\sigma = 0$ to be precise :: Precision is expensive: $-\log\sigma^2$ grows without limit. | math

--- code title="Three weights for the order term" node="surprise.gen"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x = lab.digits()[0].flatten(1)                              # (1500, 64), values 0 to 1

def train(beta, Z=6, steps=400):
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(64, 96), nn.ReLU(), nn.Linear(96, 2 * Z))
    dec = nn.Sequential(nn.Linear(Z, 96), nn.ReLU(), nn.Linear(96, 64))
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=3e-3)
    for _ in range(steps):
        b = x[torch.randint(0, 1500, (128,))]
        mu, logvar = enc(b).chunk(2, 1)
        z = mu + (logvar / 2).exp() * torch.randn_like(mu) if beta else mu
        rec = F.binary_cross_entropy_with_logits(dec(z), b, reduction='none').sum(1)
        kl = .5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(1)
        loss = (rec + beta * kl).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return enc, dec, rec.mean().item(), kl.mean().item()

print('beta   reconstruction   KL   spread of codes   new images to nearest digit')
for beta in (0, 1, 30):

    enc, dec, rec, kl = train(beta)
    with torch.no_grad():
        mu = enc(x)[:, :6]
        new = dec(torch.randn(300, 6)).sigmoid()            # codes from the prior
        gap = torch.cdist(new, x).min(1).values.mean().item()
    print(f'{beta:<6}{rec:>12.1f}{kl if beta else 0:>9.1f}{mu.std():>14.2f}{gap:>20.2f}')
    lab.show(new[:16].view(4, 4, 8, 8).permute(0, 2, 1, 3).reshape(32, 32), f'new images, beta {beta}')
real = torch.cdist(x[:300], x[300:]).min(1).values.mean().item()
print(f'real digits are {real:.2f} away from their nearest neighbour')

--- reflect node="surprise.gen"
q: Read the table row by row. Which row would you use to invent digits, and what does it cost?
model: With beta 0 the images are rebuilt best, but new codes land in holes and decode to things clearly further from any real digit than real digits are from each other. With beta 1 the rebuilding gets a little worse, and new images are about as close to a real digit as real digits are to each other. With beta 30 the KL and the spread of the codes are zero: every image gets the same code, and the decoder can only draw the average. The middle row pays about 3 nats per image and gets a space it can sample from.

--- text
Closeness to a real digit is not the same as quality. Look at the pictures: VAE samples are soft. The decoder must give one answer for a whole cloud of similar images, and the best single answer is their average, which is blurred.

Today VAEs are rarely used to draw the final image. They supply the **latent space** in which a diffusion model works: Stable Diffusion compresses $512\times512\times3$ pixels to $64\times64\times4$ numbers first.

--- number node="embed.gen"
q: By which factor does that compression shrink the number of values?
answer: 48
why: $512\cdot512\cdot3 = 786\,432$ and $64\cdot64\cdot4 = 16\,384$. The ratio is 48. All of the expensive work happens in the small space.

--- problem two-gradient-estimators

--- problem latent-walk

--- problem vae-assembly

=== session gan-and-flow
title: A forger, and a map without folds
teaches: descend.gen chain.gen
minutes: 30
hook: Two ways to generate without the blur. One gives up on probabilities entirely. The other computes them exactly.

--- text
**The first way is a game.** A generator $G$ turns random numbers into samples. A discriminator $D$ sees real and generated samples and must tell them apart. $D$ is an ordinary classifier. $G$ is trained to fool it.

Nobody writes down what a good sample is. The discriminator **is** the loss function, and it is learned.

--- number node="descend.gen"
q: The forger has become perfect, so $D$ can only answer $\frac12$ every time. Its loss is $-\log D(\text{real}) - \log(1 - D(\text{fake}))$. What value does it show?
answer: 1.3863
tol: 0.01
why: $-2\log\frac12 = 2\log 2 = 1.386$. Remember this number. A discriminator loss near 1.39 means "cannot tell". Whether that is because the forger is good or because the inspector is lazy, the number does not say.

--- predict node="descend.gen"
q: At the start the fakes are terrible and $D$ is sure: $D(G(z)) \approx 0.001$. The original loss for $G$ was $\log(1 - D(G(z)))$. What is the problem?
- [ ] It has the wrong sign :: It falls when $D$ is fooled, so the direction is right. | sign
- [x] Its slope with respect to the logit is nearly zero :: With logit $s$ the slope is $-\sigma(s) \approx -0.001$. The generator learns least when it needs it most. Use $-\log D(G(z))$, whose slope there is about $-1$.
- [ ] The logarithm overflows :: $\log(0.999)$ is harmless. | numerics

--- bug node="descend.gen"
q: One step for the discriminator. Afterwards the generator has been changed as well, in the wrong direction. Which line lets that happen?
fix: fake = G(torch.randn(16, 2)).detach()
why: Without `detach` the discriminator's loss flows back through the fakes into $G$. If any optimiser that holds the weights of $G$ steps later, it helps $D$ to recognise fakes.
tag: grad
import torch, torch.nn as nn, torch.nn.functional as F
G, D = nn.Linear(2, 1), nn.Linear(1, 1)
real = torch.randn(16, 1) + 4
fake = G(torch.randn(16, 2))  #!
loss = F.softplus(-D(real)).mean() + F.softplus(D(fake)).mean()
loss.backward()
print('gradient in G:', G.weight.grad)

--- code title="Forge numbers with mean 4 and spread 0.5" node="descend.gen"
import torch, torch.nn as nn, torch.nn.functional as F, lab
torch.manual_seed(1)
G = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 1))
D = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 1))
og, od = torch.optim.Adam(G.parameters(), 3e-3, (.5, .9)), torch.optim.Adam(D.parameters(), 3e-3, (.5, .9))
for step in range(601):
    real, fake = 4 + .5 * torch.randn(128, 1), G(torch.randn(128, 2))      # the data: mean 4, spread 0.5
    d_loss = F.softplus(-D(real)).mean() + F.softplus(D(fake.detach())).mean()
    od.zero_grad(); d_loss.backward(); od.step()
    g_loss = F.softplus(-D(fake)).mean()                                   # -log D(G(z))
    og.zero_grad(); g_loss.backward(); og.step()
    lab.log(step, D=d_loss.item(), G=g_loss.item())
    if step % 100 == 0:
        print(f'{step:>4}   D loss {d_loss.item():.2f}   samples: mean {fake.mean().item():5.2f}  spread {fake.std().item():.2f}')

--- reflect node="descend.gen"
q: From step 200 on the discriminator loss sits at 1.39. Is the generator done?
model: No. The mean is right, but the spread of the samples has shrunk to about half of the true 0.5. The generator found a narrow range that passes and stays there. This is a mild form of mode collapse. The loss does not show it, because a weak discriminator and a perfect generator give the same number. You have to measure the samples themselves.

--- lab gan node="descend.gen"
Train on three humps with one D step per G step and read the share of each hump. Then set three D steps, press "New weights" and watch the hump in the middle. Repeat it a few times: a game does not end the same way twice.

--- text
**The second way is a map.** Take a bijection $f$ that carries data $x$ to noise $z$. Run it backwards and you have a generator. But when a map stretches space, it thins out the probability. In one dimension:

$$p_X(x) = p_Z(f(x))\cdot |f'(x)|$$

In more dimensions the slope becomes the determinant of the Jacobian. With its logarithm the surprise of each data point is **exact**: no bound, and no opponent.

--- number node="chain.gen"
q: $z$ is standard normal with density 0.3989 at 0. Set $x = 2z$, so $f(x) = x/2$. What is the density of $x$ at 0?
answer: 0.19947
tol: 0.001
why: $0.3989\cdot\frac12 = 0.199$. The values are spread over twice the width, so the density must be half as high. Otherwise the area would no longer be 1.

--- predict node="chain.gen"
q: A determinant of a $1000\times1000$ matrix costs about $10^9$ operations per image, for every layer. How do flows avoid this?
- [ ] They ignore the determinant :: Then the loss is wrong. The model could lower it for free by squeezing all data into one point. | math
- [x] They choose layers whose Jacobian is triangular :: Then the determinant is just the product of the diagonal. Keep one half of the features, and scale and shift the other half by numbers computed from the first.
- [ ] They use the GPU :: A cubic cost stays a cubic cost. | perf

--- parsons node="chain.gen"
q: Build that **coupling layer** and undo it. One line would make it impossible to invert.
why: The half `a` passes unchanged, so the inverse can compute the same `s` and `t` from it. The network itself never has to be inverted and can be anything.
import torch, torch.nn as nn
net = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 4))
x = torch.randn(5, 4)
a, b = x.chunk(2, dim=1)
s, t = net(a).chunk(2, dim=1)
b2 = b * s.exp() + t
logdet = s.sum(dim=1)
s2, t2 = net(a).chunk(2, dim=1)
back = (b2 - t2) * (-s2).exp()
print(torch.allclose(back, b, atol=1e-5), logdet.shape)
#x a = a + net(b)[:, :2]

--- code title="Untangle two moons" node="chain.gen"
import math, torch, torch.nn as nn, lab
torch.manual_seed(0)
x, _ = lab.moons(2000, noise=0.08)
x = (x - x.mean(0)) / x.std(0)

nets = nn.ModuleList([nn.Sequential(nn.Linear(1, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 2)) for _ in range(6)])

def forward(x):                                     # data -> noise, with the log determinant
    a, b, logdet = x[:, :1], x[:, 1:], 0.
    for net in nets:
        s, t = net(a).chunk(2, 1)
        s = 2 * torch.tanh(s)
        a, b = b * s.exp() + t, a                   # change one half, then swap the roles
        logdet = logdet + s[:, 0]
    return torch.cat([a, b], 1), logdet

def inverse(z):                                     # noise -> data
    a, b = z[:, :1], z[:, 1:]
    for net in reversed(nets):
        s, t = net(b).chunk(2, 1)
        s = 2 * torch.tanh(s)
        a, b = b, (a - t) * (-s).exp()
    return torch.cat([a, b], 1)

def nll(x):
    z, logdet = forward(x)
    return (.5 * z.pow(2).sum(1) + math.log(2 * math.pi) - logdet).mean()

opt = torch.optim.Adam(nets.parameters(), lr=3e-3)
for step in range(601):
    loss = nll(x[torch.randint(0, 2000, (256,))])
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0:
        print(f'step {step:<4} surprise per point {loss.item():.2f} nats')
with torch.no_grad():
    z, _ = forward(x)
    print('round trip error', f'{(inverse(z) - x).abs().max().item():.6f}')
    print(f'a single Gaussian needs {math.log(2 * math.pi) + 1:.2f} nats')
    new = inverse(torch.randn(3000, 2)).clamp(-2.4, 2.4)
    cell = ((new + 2.5) / 5 * 32).long()
    lab.show(torch.bincount(cell[:, 1] * 32 + cell[:, 0], minlength=1024).view(32, 32).flip(0).float(), 'samples')

--- compare
| | VAE | GAN | Flow |
|---|---|---|---|
| Likelihood | a bound | none | exact |
| Training | stable | a game | stable |
| Samples | soft | sharp, may lack variety | good, needs large models |
| Restriction | noisy code | none | invertible, same size |

--- reflect
q: You need to flag unusual sensor readings. Which of the three would you try first, and why not the others?
model: A flow, because it returns an exact log density for each reading, and a low density is a natural alarm. A GAN gives no density at all. A VAE gives a bound, which can work, but its tightness varies from point to point. I would compare with a plain Gaussian first, and I would test on real faults, since high-dimensional densities can be high for odd inputs too.

--- problem gan-step-bug

--- problem affine-coupling

=== session name-the-noise
title: Learn to remove a little noise
teaches: noise.gen place.gen
minutes: 32
hook: Drawing a face from nothing is hard. Making a slightly noisy face slightly cleaner is easy. Do the easy thing fifty times.

--- lab diffusion
Add noise step by step until the shape is gone. Then run it backwards. Reduce the number of steps to 5 and compare. Before you read on, guess: which quantity would a network have to know in order to take one step back?

--- predict
q: You destroy an image by adding a little Gaussian noise 1000 times, and shrinking it slightly each time. How do you compute the image after step 700, for training?
- [ ] Run the loop 700 times :: That works, and it makes every training step hundreds of times slower than necessary. | perf
- [x] In one step, because sums of Gaussians are Gaussian :: 700 small noises add up to a single large one. You only need to know how much signal and how much noise is left.
- [ ] You cannot, the noise is random :: Each path is random, but the distribution at step 700 is known exactly. | concept

--- text
The amount of signal left at time $t$ is one number, $\bar\alpha_t$, falling from 1 to about 0:

$$x_t = \sqrt{\bar\alpha_t}\;x_0 + \sqrt{1-\bar\alpha_t}\;\epsilon$$

The square roots keep the variance at 1: the two *variances* $\bar\alpha_t$ and $1-\bar\alpha_t$ add up to 1. This is the rule for sums of random numbers that you know from initialisation.

--- number
q: At some $t$, $\bar\alpha_t = 0.64$. A pixel has the value 1 and the drawn noise is $\epsilon = -0.5$. What is the noisy pixel?
answer: 0.5
tol: 0.001
why: $\sqrt{0.64}\cdot1 + \sqrt{0.36}\cdot(-0.5) = 0.8 - 0.3 = 0.5$.

--- text
Training is now plain regression. Take an image, draw a random level $t$, add the noise in one step, and ask the network: **which noise did I add?**

$$L = \left\lVert\, \epsilon - \epsilon_\theta(x_t, t) \,\right\rVert^2$$

Whoever can name the noise can subtract it. There is no opponent, no bound to watch, no collapse. That stability is the reason why diffusion replaced GANs.

--- parsons
q: Assemble one training step. One line belongs to sampling and not to training.
why: Every example gets its own time, so each batch covers all noise levels. The target is the noise that you drew yourself. There is no loop over time in training.
import torch, torch.nn as nn, torch.nn.functional as F
abar = (1 - torch.linspace(1e-3, 0.2, 50)).cumprod(0)
net = nn.Linear(3, 2)
x0 = torch.randn(64, 2)
t = torch.randint(0, 50, (64,))
eps = torch.randn_like(x0)
xt = abar[t, None].sqrt() * x0 + (1 - abar[t, None]).sqrt() * eps
pred = net(torch.cat([xt, t[:, None] / 50.], dim=1))
loss = F.mse_loss(pred, eps)
loss.backward()
print(loss.item())
#x for t in reversed(range(50)): xt = xt - pred

--- predict node="place.gen"
q: The network also receives $t$. What if it does not?
- [ ] It fails completely, nothing can be learned :: The input itself gives hints: strong noise looks like strong noise. | concept
- [x] It has to guess the noise level from the input, and it sometimes guesses wrong :: A point far out may be data with much noise or data with little. The right answer differs, and the network can only give the average.
- [ ] Nothing changes, noise is noise :: At high noise nearly all of $x_t$ is noise, at low noise nearly none. The same input needs different answers. | concept

--- text
How do you hand over a number like $t = 437$? As a single input it is too coarse. Use what you know from transformers: a vector of **sinusoids** with different frequencies. Fast ones tell 437 from 438, slow ones tell early from late.

The network projects this vector and adds it to its features in every block, or uses it to scale them. Class labels and text prompts come in by the same door.

--- code title="The whole of diffusion on two moons" node="place.gen"
import torch, torch.nn as nn, torch.nn.functional as F, lab
data, _ = lab.moons(2000, noise=0.08)
data = (data - data.mean(0)) / data.std(0)
N = 50
beta = torch.linspace(1e-3, 0.2, N)
abar = (1 - beta).cumprod(0)

def features(t):                                            # the noise level as waves
    a = t.float()[:, None] / N * torch.tensor([1., 2., 4., 8.]) * 3.14
    return torch.cat([a.sin(), a.cos()], 1)

def train_and_sample(tell_time, steps=1000):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
    model = lambda x, t: net(torch.cat([x, features(t) * tell_time], 1))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for i in range(steps):
        opt.param_groups[0]['lr'] = 1e-2 * (1 - i / steps)
        x0, t, eps = data[torch.randint(0, 2000, (256,))], torch.randint(0, N, (256,)), torch.randn(256, 2)
        a = abar[t][:, None]
        loss = F.mse_loss(model(a.sqrt() * x0 + (1 - a).sqrt() * eps, t), eps)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x = torch.randn(1000, 2)
        for t in reversed(range(N)):
            eps = model(x, torch.full((1000,), t))
            x = (x - beta[t] / (1 - abar[t]).sqrt() * eps) / (1 - beta[t]).sqrt()
            if t > 0:
                x = x + (beta[t] * (1 - abar[t - 1]) / (1 - abar[t])).sqrt() * torch.randn(1000, 2)
    return x, loss.item()

def picture(x, name):
    c = ((x.clamp(-2.4, 2.4) + 2.5) / 5 * 32).long()
    lab.show(torch.bincount(c[:, 1] * 32 + c[:, 0], minlength=1024).view(32, 32).flip(0).float(), name)

near = lambda a, b: torch.cdist(a, b).min(1).values.lt(.1).float().mean().item()
print('share of points that lie on the data (within 0.1)')
print(f'  other real points   {near(data[:1000], data[1000:]):.2f}')
print(f'  pure noise          {near(torch.randn(1000, 2), data):.2f}')
for tell in (1., 0.):
    x, loss = train_and_sample(tell)
    print(f"  {'told the time' if tell else 'not told the time':<18}  {near(x, data):.2f}   (loss {loss:.2f})")
    picture(x, 'told the time' if tell else 'not told')
picture(data[:1000], 'data')

--- reflect node="place.gen"
q: Compare the shares and the two pictures. What did the time input buy, and what remains imperfect?
model: Starting from noise, of which about half lies near the data by chance, the model that knows the time brings about four fifths of the points onto the moons. Without the time it is clearly fewer, and its loss is higher. Real points reach 0.96, so the model still leaves some points between the moons. A larger network and more training steps would close much of this gap.

--- predict
q: While sampling, each step removes the predicted noise and then **adds** a little fresh noise. Why?
- [x] The prediction is an average, and without fresh noise the samples drift to the middle :: Yes. The new noise restores the variety that averaging removes. In the last step none is added.
- [ ] To make training harder :: This happens in sampling. Training never runs this loop. | concept
- [ ] It is a bug in the original paper :: It follows from the exact reverse process. There are deterministic samplers too, and they use a different formula. | concept

--- problem forward-noising

--- problem time-embedding

--- problem ddpm-reverse-step
