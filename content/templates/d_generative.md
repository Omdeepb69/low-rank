=== template unet
title: U-Net with time conditioning
group: Generative
node: skip.gen

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    """Two convolutions. The condition shifts and scales the features in between."""
    def __init__(self, C, D, E, groups=8):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(groups, C), nn.Conv2d(C, D, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(groups, D), nn.Conv2d(D, D, 3, padding=1)
        self.cond = nn.Linear(E, 2 * D)
        self.short = nn.Identity() if C == D else nn.Conv2d(C, D, 1)
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)

    def forward(self, x, e):
        y = self.c1(F.silu(self.n1(x)))
        scale, shift = self.cond(e)[:, :, None, None].chunk(2, dim=1)
        y = self.c2(F.silu(self.n2(y) * (1 + scale) + shift))
        return self.short(x) + y

class UNet(nn.Module):
    def __init__(self, C_in=3, widths=(64, 128, 256), E=256):
        super().__init__()
        self.freq = nn.Parameter(torch.exp(torch.linspace(0, 6.9, 32)), requires_grad=False)
        self.time = nn.Sequential(nn.Linear(64, E), nn.SiLU(), nn.Linear(E, E))
        self.enter = nn.Conv2d(C_in, widths[0], 3, padding=1)
        self.down, self.shrink = nn.ModuleList(), nn.ModuleList()
        self.grow, self.up = nn.ModuleList(), nn.ModuleList()
        for a, b in zip(widths[:-1], widths[1:]):
            self.down.append(ResBlock(a, a, E))
            self.shrink.append(nn.Conv2d(a, b, 3, stride=2, padding=1))
            self.grow.insert(0, nn.Conv2d(b, a, 3, padding=1))
            self.up.insert(0, ResBlock(2 * a, a, E))                    # 2a: features plus skip
        self.mid = ResBlock(widths[-1], widths[-1], E)
        self.leave = nn.Sequential(nn.GroupNorm(8, widths[0]), nn.SiLU(), nn.Conv2d(widths[0], C_in, 3, padding=1))

    def forward(self, x, t):                                           # t: (B,) in [0, 1]
        a = t[:, None] * self.freq
        e = self.time(torch.cat([a.sin(), a.cos()], dim=1))
        x, skips = self.enter(x), []
        for block, shrink in zip(self.down, self.shrink):
            x = block(x, e)
            skips.append(x)
            x = shrink(x)
        x = self.mid(x, e)
        for grow, block in zip(self.grow, self.up):
            x = grow(F.interpolate(x, scale_factor=2.0, mode='nearest'))
            x = block(torch.cat([x, skips.pop()], dim=1), e)
        return self.leave(x)

--- use
net = UNet(C_in=1, widths=(16, 32, 64), E=64)
x, t = torch.randn(2, 1, 32, 32), torch.rand(2)
print(net(x, t).shape)
print(sum(p.numel() for p in net.parameters()), 'parameters')

--- what
Maps a noisy image and a time to an output of the same size. Works on several resolutions, with shortcuts between equal sizes.

--- why
A denoiser needs the whole picture and every single pixel. The way down gives context, the skips keep detail.

--- how
Skips are pushed on the way down and popped on the way up, so the last one saved is used first. The time becomes a scale and a shift for each channel. Upsampling is "nearest, then convolution", which avoids checkerboards.

--- when
Denoising, segmentation, depth, super-resolution. For segmentation remove the time input and change the last layer to the number of classes.

--- params
- `widths`: channels at each resolution. Multiples of 8 because of the group norm.
- `E`: size of the time embedding.
- `freq`: covers rates from 1 to about 1000, for `t` in $[0, 1]$.

--- mistakes
- [shape] Input sides that are not divisible by $2^{\text{levels}}$. Skip and features then differ in size.
- [logic] Passing integer steps up to 1000 where the network expects $[0, 1]$.
- [shape] Forgetting that `cat` doubles the channels.

--- performance
Most of the time and memory goes to the highest resolution. Work in the latent space of an autoencoder, and add attention only at the small sizes.

--- alternatives
A diffusion transformer (DiT) for large models. `UNet2DModel` and `UNet2DConditionModel` in `diffusers` have attention and text conditioning.

=== template vae
title: Variational autoencoder
group: Generative
node: surprise.gen

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class VAE(nn.Module):
    def __init__(self, D, Z=16, H=256):
        super().__init__()
        self.Z = Z
        self.encoder = nn.Sequential(nn.Linear(D, H), nn.SiLU(), nn.Linear(H, 2 * Z))
        self.decoder = nn.Sequential(nn.Linear(Z, H), nn.SiLU(), nn.Linear(H, D))

    def encode(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=-1)
        return mu, logvar.clamp(-20, 10)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)          # gradient flows to mu and logvar
        return self.decoder(z), mu, logvar

    @torch.no_grad()
    def sample(self, n):
        z = torch.randn(n, self.Z, device=next(self.parameters()).device)
        return torch.sigmoid(self.decoder(z))

def vae_loss(logits, x, mu, logvar, beta=1.0):
    """Nats per example: sum over features, mean over the batch. x in [0, 1]."""
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction='none').flatten(1).sum(1)
    kl = 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).flatten(1).sum(1)
    return (rec + beta * kl).mean(), rec.mean().item(), kl.mean().item()

--- use
import lab
torch.manual_seed(0)
x = lab.digits()[0].flatten(1)
net = VAE(64, Z=6, H=128)
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for step in range(300):
    batch = x[torch.randint(0, len(x), (128,))]
    beta = min(1.0, step / 100)                                          # warm-up
    logits, mu, logvar = net(batch)
    loss, rec, kl = vae_loss(logits, batch, mu, logvar, beta)
    opt.zero_grad(); loss.backward(); opt.step()
print(f'reconstruction {rec:.1f}   KL {kl:.1f} nats per image')
lab.show(net.sample(8).view(8, 8, 8).permute(1, 0, 2).reshape(8, 64), 'new digits')

--- what
An autoencoder whose codes follow a standard normal distribution, so that random codes decode to plausible data.

--- why
It gives a compact space with few holes: for sampling, for interpolation, and as the first stage of latent diffusion.

--- how
The encoder returns mean and log variance. The random part comes in from outside, so gradients pass. The loss is the reconstruction in nats plus the KL to the standard normal.

--- when
Compression into a smooth space, or a small and stable generator. For sharp images combine it with a diffusion model in its latent space.

--- params
- `Z`: number of latent features. Superfluous ones switch themselves off.
- `beta`: weight of the KL. Small values give better reconstructions and more holes.

--- mistakes
- [math] Averaging the reconstruction over pixels. The KL then outweighs it and the codes go silent.
- [sign] `logvar` treated as a standard deviation. Use `exp(0.5 * logvar)`.
- [logic] Sampling the code at evaluation when you want one fixed answer. Use `mu`.

--- performance
Cheap: one pass per sample. For images replace the linear layers by convolutions, and log both loss terms separately.

--- alternatives
`torch.distributions.kl_divergence` for other distributions. Large image autoencoders use a tiny `beta` plus perceptual and adversarial losses: `AutoencoderKL` in `diffusers`.

=== template diffusion
title: Diffusion: training and both samplers
group: Generative
node: noise.gen

--- code
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Diffusion(nn.Module):
    """Wraps a network eps = net(x_t, t) with t in [0, 1]. Data should lie in about [-1, 1]."""
    def __init__(self, net, N=1000):
        super().__init__()
        self.net, self.N = net, N
        u = torch.linspace(0, 1, N + 1, dtype=torch.float64)
        f = torch.cos((u + 0.008) / 1.008 * math.pi / 2) ** 2             # cosine schedule
        beta = (1 - f[1:] / f[:-1]).clamp(max=0.999)
        self.register_buffer('abar', torch.cat([torch.ones(1).double(), (1 - beta).cumprod(0)]).float())   # abar[0] = 1

    def loss(self, x0):
        n = torch.randint(1, self.N + 1, (len(x0),), device=x0.device)
        a = self.abar[n].view(-1, *[1] * (x0.dim() - 1))
        eps = torch.randn_like(x0)
        x = a.sqrt() * x0 + (1 - a).sqrt() * eps
        return F.mse_loss(self.net(x, n / self.N), eps)

    @torch.no_grad()
    def sample(self, shape, steps=50, eta=0.0, clip=None):
        """eta = 0 is deterministic (DDIM). eta = 1 adds noise as DDPM does."""
        x = torch.randn(shape, device=self.abar.device)
        levels = torch.linspace(self.N, 0, steps + 1).round().long().tolist()
        for now, then in zip(levels[:-1], levels[1:]):
            a, b = self.abar[now], self.abar[then]
            eps = self.net(x, torch.full((shape[0],), now / self.N, device=x.device))
            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()                    # the current guess of the clean data
            if clip is not None:
                x0 = x0.clamp(-clip, clip)
                eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
            sigma = eta * ((1 - b) / (1 - a) * (1 - a / b)).sqrt()
            x = b.sqrt() * x0 + (1 - b - sigma ** 2).clamp(min=0).sqrt() * eps + sigma * torch.randn_like(x)
        return x

--- use
import lab
torch.manual_seed(0)
data, _ = lab.moons(2000, noise=0.08)
data = (data - data.mean(0)) / data.std(0)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(10, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))
    def forward(self, x, t):
        w = t[:, None] * torch.tensor([1., 2., 4., 8.]) * 3.14
        return self.f(torch.cat([x, w.sin(), w.cos()], 1))

model = Diffusion(Net())
opt = torch.optim.Adam(model.parameters(), lr=5e-3)
for step in range(800):
    loss = model.loss(data[torch.randint(0, 2000, (256,))])
    opt.zero_grad(); loss.backward(); opt.step()
for eta in (0.0, 1.0):
    x = model.sample((500, 2), steps=50, eta=eta, clip=2.5)
    print(f'eta {eta}: median distance to the data {torch.cdist(x, data).min(1).values.median():.3f}')

--- what
The complete method around any noise-predicting network: schedule, loss, and a sampler with a free number of steps.

--- why
The network can be any architecture. All the arithmetic that people get wrong sits in one tested place.

--- how
Level 0 means clean, level `N` means pure noise. Each sampling step estimates the clean data, then mixes it again with the right amount of noise for the next level. That formula allows skipping levels.

--- when
Images, audio, molecules and any continuous data. For text, use a language model.

--- params
- `N`: training levels, 1000 by tradition.
- `steps`: network calls when sampling, usually 20 to 50.
- `eta`: 0 for repeatable samples, 1 for more randomness with many steps.
- `clip`: largest value the data can take.

--- mistakes
- [logic] Data in $[0, 255]$ or $[0, 1]$. The schedule assumes a spread of about 1.
- [view] `abar[n]` without the extra axes. For batches of equal side lengths it broadcasts silently.
- [logic] Sampling with the raw weights. Use an average of the weights.

--- performance
Sampling costs `steps` network calls. Use `torch.inference_mode()`, half precision, and a latent space for large images.

--- alternatives
`diffusers` has tested schedulers (DDIM, DPM-Solver, Euler). Predicting $v$ in place of the noise is more stable at high noise. Flow matching has the simpler formulas.

=== template flow-matching
title: Flow matching: training and sampling
group: Generative
node: noise.research

--- code
import torch
import torch.nn.functional as F

def flow_loss(net, x1, cond=None):
    """net(x, t, cond) predicts the velocity from noise (t = 0) to data (t = 1)."""
    x0 = torch.randn_like(x1)
    t = torch.sigmoid(torch.randn(len(x1), device=x1.device))             # more samples in the middle
    s = t.view(-1, *[1] * (x1.dim() - 1))
    return F.mse_loss(net((1 - s) * x0 + s * x1, t, cond), x1 - x0)

@torch.no_grad()
def flow_sample(net, x, steps=20, cond=None, empty=None, w=1.0):
    """Midpoint rule: two network calls per step, four with guidance (w != 1)."""
    def v(x, t):
        t = torch.full((len(x),), t, device=x.device)
        out = net(x, t, cond)
        if w != 1.0:
            base = net(x, t, empty)
            out = base + w * (out - base)
        return out
    h = 1 / steps
    for i in range(steps):
        half = x + h / 2 * v(x, i * h)
        x = x + h * v(half, (i + 0.5) * h)
    return x

--- use
import torch.nn as nn, lab
torch.manual_seed(0)
data, side = lab.moons(2000, noise=0.08)                                  # side: 0 or 1, 2 means "not told"

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.side = nn.Embedding(3, 8)
        self.f = nn.Sequential(nn.Linear(18, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 2))
    def forward(self, x, t, c):
        wave = t[:, None] * torch.tensor([1., 2., 4., 8.]) * 3.14
        return self.f(torch.cat([x, wave.sin(), wave.cos(), self.side(c)], 1))

net = Net()
opt = torch.optim.Adam(net.parameters(), lr=4e-3)
for step in range(700):
    j = torch.randint(0, 2000, (256,))
    c = torch.where(torch.rand(256) < 0.1, torch.full((256,), 2), side[j])      # sometimes hide the condition
    loss = flow_loss(net, data[j], c)
    opt.zero_grad(); loss.backward(); opt.step()
ones, none = torch.ones(400).long(), torch.full((400,), 2)
x = flow_sample(net, torch.randn(400, 2), steps=10, cond=ones, empty=none, w=1.5)
near = torch.cdist(x, data).min(1)
print(f'median distance to the data {near.values.median():.3f}')
print(f'on the requested moon {(side[near.indices] == 1).float().mean():.2f}')

--- what
A generator trained by regression on the direction from noise to data, with optional guidance.

--- why
The same quality as diffusion with less to get wrong: no schedule, no special cases at the ends, any ODE solver.

--- how
Training picks a point on the straight line between a noise and a data sample, and regresses the difference of the two. Sampling follows the predicted velocity from $t = 0$ to $t = 1$.

--- when
The default for new generative models on continuous data. Stay with diffusion when you build on existing weights.

--- params
- `steps`: 10 to 30 are usually enough.
- `w`: guidance strength. 1 is the plain conditional model.
- `t` from a sigmoid of a normal: spends training on the middle, where the prediction is hardest. Uniform works too.

--- mistakes
- [sign] Mixing the convention ($t = 0$ is noise here) with code that runs the other way.
- [logic] Using guidance with a model that never saw the empty condition.
- [logic] Data much wider or narrower than the noise. Rescale it to a spread of about 1.

--- performance
Compare samplers by network calls, not by steps. With guidance, run both predictions as one batch of double size.

--- alternatives
`torchdiffeq` for adaptive solvers, `FlowMatchEulerDiscreteScheduler` in `diffusers`. Reflow or distillation reduce sampling to 1 to 4 calls.

=== template gan-step
title: One GAN training step
group: Generative
node: descend.gen

--- code
import torch
import torch.nn.functional as F

def gan_step(G, D, opt_g, opt_d, real, Z, r1=0.0):
    """One update of D, then one of G. D returns logits of shape (B,) or (B, 1)."""
    B, dev = len(real), real.device

    # 1. discriminator: real up, fake down
    with torch.no_grad():
        fake = G(torch.randn(B, Z, device=dev))
    real = real.detach().requires_grad_(r1 > 0)
    on_real, on_fake = D(real), D(fake)
    loss_d = F.softplus(-on_real).mean() + F.softplus(on_fake).mean()
    total = loss_d
    if r1 > 0:                                                            # punish steep slopes at real data
        g, = torch.autograd.grad(on_real.sum(), real, create_graph=True)
        total = total + r1 / 2 * g.pow(2).flatten(1).sum(1).mean()
    opt_d.zero_grad(set_to_none=True); total.backward(); opt_d.step()

    # 2. generator: make D say "real"
    D.requires_grad_(False)
    loss_g = F.softplus(-D(G(torch.randn(B, Z, device=dev)))).mean()
    opt_g.zero_grad(set_to_none=True); loss_g.backward(); opt_g.step()
    D.requires_grad_(True)
    return loss_d.item(), loss_g.item()

--- use
import torch.nn as nn, lab
torch.manual_seed(0)
data, _ = lab.moons(2000, noise=0.08)
mlp = lambda a, b: nn.Sequential(nn.Linear(a, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, b))
G, D = mlp(4, 2), mlp(2, 1)
opt_g = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.0, 0.99))
opt_d = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.0, 0.99))
for step in range(800):
    ld, lg = gan_step(G, D, opt_g, opt_d, data[torch.randint(0, 2000, (128,))], Z=4, r1=0.1)
x = G(torch.randn(500, 4)).detach()
gap = torch.cdist(x, data)
print(f'loss D {ld:.2f} (1.39 means it can only guess)')
print(f'median distance to the data {gap.min(1).values.median():.3f}   data covered {(gap.min(0).values < .1).float().mean():.2f}')

--- what
Alternating updates of a discriminator and a generator with the non-saturating loss and an optional gradient penalty.

--- why
The order of `detach`, `zero_grad` and `step` is easy to get wrong, and the mistakes look like ordinary GAN instability.

--- how
`softplus(-s)` is the cross-entropy for the label "real", `softplus(s)` for "fake". Fakes for the discriminator are made without a graph. The generator step needs gradients **through** the discriminator, but not for its weights.

--- when
When sampling must take one single pass, or as an additional loss that makes autoencoders and distilled models sharp.

--- params
- `r1`: penalty on real data. The best value depends on the data scale, from 0.1 to 10 for images.
- Adam with a first beta of 0 or 0.5. High momentum makes the game swing.

--- mistakes
- [grad] Fakes without `detach` in the discriminator step. Harmless for the numbers if you clear the gradients, and a waste of a backward pass.
- [sign] Minimising $\log(1 - D)$ for the generator. Its gradient vanishes when the discriminator wins.
- [logic] Judging progress by the losses. Look at samples and at coverage.

--- performance
The penalty needs a second backward pass. Apply it only every 16 steps with 16 times the weight.

--- alternatives
Hinge or Wasserstein losses, spectral normalisation in `torch.nn.utils`. Without the need for one-step sampling, choose flow matching: it is far more stable.
