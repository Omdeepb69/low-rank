=== session denoiser-anatomy
title: What a noise predictor has to look like
teaches: skip.gen average.gen
minutes: 26
hook: The loss is one line. The quality of the images comes from the network, and from a copy of it that is never trained.

--- predict
q: A noise predictor maps a noisy $32\times32$ image to the noise, also $32\times32$. To see the whole picture you shrink the features to $4\times4$ and grow them back. What will the network do badly?
- [ ] Decide what the image shows :: That is what the small, wide middle is good at. | concept
- [x] Say which **pixel** carries which noise :: The noise is different in every pixel. That is 1024 independent numbers per channel, and they do not fit through a $4\times4$ bottleneck.
- [ ] Nothing, the decoder can invent the detail :: For a pretty picture inventing would be fine. The noise must be named exactly. | concept

--- text
The **U-Net** keeps both. The way down collects context, the way up restores size, and at each size a shortcut carries the fine features across the gap.

You know two uses of the identity path: gradients through depth (ResNet) and memory through time (LSTM). This is a third: detail around a bottleneck. One difference matters for your code. A ResNet **adds** the shortcut, a U-Net **concatenates** it, so channels grow and sizes must match.

--- shapes
q: One level of a U-Net. Follow the channels at the concatenation.
why: Upsampling restores the size, never the channels. After `cat` there are $128 + 64 = 192$ channels, and the next convolution must expect exactly that.
x = torch.randn(4, 3, 32, 32)
a = nn.Conv2d(3, 64, 3, padding=1)(x) -> 4, 64, 32, 32
b = nn.Conv2d(64, 128, 3, stride=2, padding=1)(a) -> 4, 128, 16, 16
u = F.interpolate(b, scale_factor=2) -> 4, 128, 32, 32
c = torch.cat([u, a], dim=1) -> 4, 192, 32, 32
out = nn.Conv2d(192, 3, 3, padding=1)(c) -> 4, 3, 32, 32

--- code title="Cut the shortcut and look where it hurts"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x = lab.digits()[0] * 2 - 1                                   # images from -1 to 1
N = 50
abar = (1 - torch.linspace(1e-3, .2, N)).cumprod(0)

class Net(nn.Module):
    def __init__(self, skip, C=16):
        super().__init__()
        self.skip, self.time = skip, nn.Embedding(N, 2 * C)
        self.a = nn.Sequential(nn.Conv2d(1, C, 3, padding=1), nn.SiLU())
        self.b = nn.Sequential(nn.Conv2d(C, 2 * C, 3, 2, 1), nn.SiLU(), nn.Conv2d(2 * C, 2 * C, 3, 2, 1))     # 8 -> 4 -> 2
        self.c = nn.Sequential(nn.SiLU(), nn.Conv2d(2 * C, 2 * C, 3, padding=1), nn.SiLU())
        self.d = nn.Sequential(nn.Conv2d(3 * C, C, 3, padding=1), nn.SiLU(), nn.Conv2d(C, 1, 3, padding=1))
    def forward(self, x, t):
        a = self.a(x)                                         # full resolution
        m = self.c(self.b(a) + self.time(t)[:, :, None, None])    # small and wide
        m = F.interpolate(m, scale_factor=4)
        return self.d(torch.cat([m, a if self.skip else torch.zeros_like(a)], 1))

for skip in (True, False):
    torch.manual_seed(0)
    net = Net(skip)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    err = torch.zeros(2, 2)
    for step in range(200):
        x0, t = x[torch.randint(0, 1500, (48,))], torch.randint(0, N, (48,))
        eps, a = torch.randn_like(x0), abar[t].view(-1, 1, 1, 1)
        each = (net(a.sqrt() * x0 + (1 - a).sqrt() * eps, t) - eps).pow(2).mean((1, 2, 3))
        opt.zero_grad(); each.mean().backward(); opt.step()
        if step >= 120:
            late = (t >= N // 2).long()
            err[0].index_add_(0, late, each.detach()); err[1].index_add_(0, late, torch.ones(48))
    lo, hi = (err[0] / err[1]).tolist()
    print(f'skip {str(skip):<5}   error at low noise {lo:.2f}   at high noise {hi:.2f}')

--- reflect
q: An error of 1 is what you get by always answering zero. What do the four numbers say about the job of the skip connection?
model: At high noise the input is almost pure noise, so naming the noise means copying the input. With the skip that is easy and the error is close to 0. Without it the copy has to pass through a 2 by 2 bottleneck, and most of it is lost. At low noise the task is harder for both networks, because the noise is hidden under the image, and here too the network without the shortcut is much worse.

--- text
Since 2023 most large models replace the U-Net by a transformer: cut the noisy latent into patches, run ordinary blocks, turn the tokens back into an image. This is the **DiT**. No sizes change, so no shortcuts across levels are needed.

How does it learn the time and the prompt? By **adaptive layer norm**: a small network turns the condition into a scale, a shift and a gate for each block:

$$x \leftarrow x + g \odot f\big((1+s)\odot \mathrm{LN}(x) + b\big)$$

--- predict
q: The network that produces $s$, $b$ and $g$ starts with zero weights ("adaLN-Zero"). What does a DiT with 28 blocks compute at the start?
- [ ] Zero everywhere :: The gate kills the block's contribution but not the residual stream. | concept
- [x] The identity in each block :: $g = 0$, so $x \leftarrow x$. You know this trick from the zeroed batch-norm scale in ResNet, and it has the same purpose.
- [ ] Random features :: Random weights inside $f$ do not matter as long as $g = 0$. | init

--- predict node="average.gen"
q: Late in training the loss jitters around a level. You save the weights after every step. Which weights would you use to draw images?
- [ ] Those of the last step :: The last step is one random point on a restless path. | concept
- [ ] Those with the lowest batch loss :: The batch loss mostly tells you which noise levels were drawn. You would select luck. | concept
- [x] A running average of all recent weights :: The path circles around a good place, and its average lies nearer to the centre than most of its points.

--- code title="The network and its slow shadow" node="average.gen"
import copy, torch, torch.nn as nn, torch.nn.functional as F, lab
x, _ = lab.moons(4000, noise=0.08)
x = (x - x.mean(0)) / x.std(0)
abar = (1 - torch.linspace(1e-3, 0.25, 40)).cumprod(0)

def noisy(x0, g):                                            # a batch for the noise prediction loss
    t = torch.randint(0, 40, (len(x0),), generator=g)
    eps, a = torch.randn(x0.shape, generator=g), abar[t][:, None]
    return torch.cat([a.sqrt() * x0 + (1 - a).sqrt() * eps, a, a.sqrt(), (1 - a).sqrt()], 1), eps

torch.manual_seed(0)
g = torch.Generator().manual_seed(0)
net = nn.Sequential(nn.Linear(5, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 2))
slow = copy.deepcopy(net)                                    # the running average of the weights
opt = torch.optim.Adam(net.parameters(), lr=1e-2)            # large steps, small batches: restless weights
test_in, test_out = noisy(x[3000:].repeat(8, 1), g)
score = lambda m: F.mse_loss(m(test_in), test_out).item()

for step in range(1, 1001):
    a, b = noisy(x[torch.randint(0, 3000, (32,), generator=g)], g)
    loss = F.mse_loss(net(a), b)
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        for m, p in zip(slow.parameters(), net.parameters()):
            m.lerp_(p, 0.01)                                 # decay 0.99
        if step % 100 == 0:
            now, avg = score(net), score(slow)
            lab.log(step, last=now, averaged=avg)
            print(f'step {step:<5} test loss: last weights {now:.3f}   averaged weights {avg:.3f}')

--- reflect node="average.gen"
q: Why is the average worse at step 100 and better later on? And what follows for the decay?
model: At step 100 the average still contains much of the random initial weights, because a decay of 0.99 remembers about the last 100 steps. Later the weights hardly drift, and the average removes their jitter, so it is better in every row. So start with a small decay and let it grow with the step count, for example the minimum of the decay and (1 + n) / (10 + n).

--- number node="average.gen"
q: Large image models use a decay of 0.9999. Over roughly how many recent steps is that an average?
answer: 10000
tol: 100
why: $1/(1-d) = 1/0.0001 = 10\,000$ steps. A short run of 5000 steps with this decay would still contain a good part of the random start.

--- problem unet-shapes

--- problem tiny-unet

--- problem ema-for-sampling

=== session pictures-as-tokens
title: Write a picture like a sentence
teaches: next.gen
minutes: 20
hook: You have a machine that predicts the next token. Why not let it paint?

--- number
q: Take a $256\times256$ colour image and predict it value by value, as a language model predicts words. How many steps does it take to generate one image?
answer: 196608
why: $256\cdot256\cdot3 = 196\,608$ steps, one after the other. That is longer than most books, for one small picture. And attention would have to look back over all of them.

--- predict
q: The factorisation $p(x) = \prod_i p(x_i \mid x_{<i})$ needs an order. Text has one. What about pixels?
- [ ] Images have no order, so the method is wrong :: The chain rule of probability holds for **any** order. | math
- [x] Choose any order and keep to it, usually row by row :: The rule is exact for every order. The order only affects how easy the single predictions are.
- [ ] The network finds the best order by itself :: It has to know what "previous" means before training starts, because the mask depends on it. | concept

--- text
Early models did exactly this at pixel level, with masked convolutions. The modern version first makes the sequence short. An encoder turns the image into a small grid of vectors, and each vector is replaced by the closest entry of a **codebook** with, say, 1024 entries.

Then the picture is a list of integers: tokens. This is **vector quantisation**, VQ for short. From here on, everything you know about language models applies.

--- number
q: An encoder shrinks each side by 16. A $256\times256$ image becomes a grid of tokens from a codebook of 1024 entries. How many **bits** describe the image?
answer: 2560
why: $16\times16 = 256$ tokens, each worth $\log_2 1024 = 10$ bits: 2560 bits, or 320 bytes. The raw image has 1 572 864 bits. The decoder has to know a lot about images to fill in the rest.

--- fill
q: Find the closest code for each vector, and replace it.
why: `cdist` gives a table with one row per vector and one column per code. `argmin` picks a column. Indexing with the result turns ids back into vectors, exactly like an embedding table.
import torch
torch.manual_seed(0)
codes = torch.randn(512, 16)                 # (V, C)
z = torch.randn(8, 256, 16)                  # (B, T, C) features of 8 images
dist = torch.cdist(z.reshape(-1, 16), codes) # (B*T, V)
ids = dist.[[argmin]](dim=[[1||-1]]).view(8, 256)
q = codes[[[ids]]]
print(ids.shape, q.shape)

--- predict
q: `argmin` is flat: move $z$ a little and the chosen code stays the same. Which gradient does the encoder get from the reconstruction?
- [ ] A small one :: The slope is exactly zero wherever it exists. | grad
- [x] None, unless you cheat :: So cheat. Forward use the code $e$, backward act as if $z$ had passed unchanged. In one line: `q = z + (e - z).detach()`.
- [ ] A random one :: The value jumps at the borders between codes, but the slope is zero in between. | math

--- code title="What the straight-through line is worth"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x = lab.digits()[0]

def train(straight_through, V=32, C=8, steps=400):
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Conv2d(1, 32, 4, stride=2, padding=1), nn.ReLU(), nn.Conv2d(32, C, 2, stride=2))    # 8x8 -> 2x2
    dec = nn.Sequential(nn.ConvTranspose2d(C, 32, 2, stride=2), nn.ReLU(), nn.ConvTranspose2d(32, 1, 2, stride=2))
    with torch.no_grad():                                        # start the codes at real features
        f = enc(x[:64]).permute(0, 2, 3, 1).reshape(-1, C)
    codes = nn.Parameter(f[torch.randperm(len(f))[:V]].clone())
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters(), codes], lr=3e-3)
    for _ in range(steps):
        b = x[torch.randint(0, 1500, (64,))]
        z = enc(b).permute(0, 2, 3, 1)                           # (B, 2, 2, C)
        ids = torch.cdist(z.reshape(-1, C), codes).argmin(1).view(z.shape[:3])
        e = codes[ids]
        q = z + (e - z).detach() if straight_through else e.detach()
        rec = F.mse_loss(dec(q.permute(0, 3, 1, 2)), b)
        loss = rec + F.mse_loss(e, z.detach()) + .25 * F.mse_loss(z, e.detach())
        opt.zero_grad(); loss.backward(); opt.step()
    p = torch.bincount(ids.flatten(), minlength=V).float() / ids.numel()
    used = (-(p * p.clamp(min=1e-9).log()).sum()).exp().item()
    return rec.item(), used, ids, b, dec(q.permute(0, 3, 1, 2)).detach()

print('error of a grey image:', round(x.var().item(), 4))
for st in (False, True):
    rec, used, ids, b, out = train(st)
    print(f"{'straight-through' if st else 'gradient blocked':<18} error {rec:.4f}   codes in use {used:.0f} of 32")
print('three digits as tokens:', ids[:3].flatten(1).tolist())
lab.show(torch.cat([b[:6], out[:6]]).view(2, 6, 8, 8).permute(0, 2, 1, 3).reshape(16, 48), 'originals above, rebuilt from 4 tokens below')

--- reflect
q: Without the straight-through gradient the error still falls to roughly half of that of a grey image. How is that possible, and what is missing?
model: The decoder and the codebook still learn. A random encoder passes on some information, and the decoder makes the best of it. What is missing is an encoder that learns what is worth writing into the four tokens. With the straight-through gradient it does, and the error falls again by more than half.

--- lab bpe
Merge pairs until the text is about half as long. Both methods make sequences shorter with a vocabulary. Find one difference: what does BPE guarantee that a VQ codebook does not?

--- reflect
q: What can text tokens guarantee that image tokens cannot, and why does it matter for a model that writes both?
model: Text tokens are lossless: decoding returns exactly the original text. A codebook is lossy: small print, faces and thin lines may be gone before the generator has even started. So the quality of the tokeniser is an upper limit for every model trained on its tokens.

--- problem masked-convolution

--- problem vector-quantiser

=== session straight-paths
title: Take the straight road from noise to data
teaches: noise.research
minutes: 24
hook: Diffusion walks from noise to data on a curved path, in many small steps. What if you simply draw a line?

--- predict
q: You drive along a curved road, but you may only steer 10 times. Between two corrections the car goes straight. What decides how far you end up from the goal?
- [ ] The length of the road :: A long straight road is no problem even with one correction. | concept
- [x] The curvature of the road :: On a straight road one step would be enough. Sampling is the same: every evaluation of the network is a correction, and it is the expensive part.
- [ ] The speed of the car :: Speed only sets how long a step is. | concept

--- text
Drop the schedule. Take a noise point $x_0$ and a data point $x_1$, and connect them:

$$x_t = (1-t)\,x_0 + t\,x_1, \qquad \frac{dx_t}{dt} = x_1 - x_0$$

Train a network to predict this **velocity** from $x_t$ and $t$. To sample, start in the noise and follow the arrows. This is **flow matching** with straight paths, also called rectified flow. Mind the direction: here $t = 0$ is noise and $t = 1$ is data, the other way round than in DDPM.

--- compare
| | DDPM | Flow matching |
|---|---|---|
| mixing | square roots of a schedule | $(1-t)$ and $t$ |
| target | the noise | data minus noise |
| sampling | random steps | an ODE, any solver |
| training loop | the same | the same |

--- fill
q: Complete the training step.
why: The input is a point on the line, the target is the direction of the line. Compared with diffusion only these two expressions changed.
import torch, torch.nn as nn, torch.nn.functional as F
net = nn.Linear(3, 2)
x1 = torch.randn(64, 2) + 3               # data
x0 = torch.randn(64, 2)                   # noise
t = torch.rand(64, 1)
xt = (1 - t) * x0 + [[t]] * x1
target = [[x1 - x0]]
loss = F.mse_loss(net(torch.cat([xt, t], 1)), target)
print(round(loss.item(), 2))

--- predict
q: Two training lines cross at a point, one going up and the other going down. What does the trained network answer there?
- [ ] Up or down, at random :: A network is a function: one input, one output. | concept
- [x] The average of both, here roughly straight on :: The squared error is lowest at the mean. So real sampling paths **never cross**, and they bend where many lines cross.
- [ ] The more frequent of the two :: Squared error leads to the mean and not to the most frequent value. | math

--- code title="How many steps do you need?"
import torch, torch.nn as nn, torch.nn.functional as F, lab
data, _ = lab.moons(2000, noise=0.08)
data = (data - data.mean(0)) / data.std(0)
wave = lambda t: torch.cat([torch.sin(t[:, None] * k) for k in (1., 2., 4., 8.)] + [torch.cos(t[:, None] * k) for k in (1., 2., 4., 8.)], 1)

torch.manual_seed(0)
net = nn.Sequential(nn.Linear(10, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
v = lambda x, t: net(torch.cat([x, wave(t)], 1))
opt = torch.optim.Adam(net.parameters())
for i in range(1000):
    opt.param_groups[0]['lr'] = 1e-2 * (1 - i / 1000)
    x1, x0, t = data[torch.randint(0, 2000, (256,))], torch.randn(256, 2), torch.rand(256)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1             # a point on the line from noise to data
    loss = F.mse_loss(v(xt, t), x1 - x0)                     # its velocity
    opt.zero_grad(); loss.backward(); opt.step()

near = lambda x: torch.cdist(x, data).min(1).values.lt(.1).float().mean().item()
start = torch.randn(500, 2)
print(f'noise    on target {near(start):.2f}')
with torch.no_grad():
    for steps in (1, 2, 4, 8, 16, 48):
        x = start
        for i in range(steps):
            x = x + v(x, torch.full((500,), i / steps)) / steps
        print(f'{steps:>3} steps  on target {near(x):.2f}')

--- reflect
q: The training lines are straight. So why is one step so bad, and where does the gain level off?
model: The lines are straight, but the network has learned their average at each point, and following the averages gives curved paths. At time 0 the average over all data is the same mean for every noise point, so a single step sends everything to the middle, where there is no data. Four steps are already usable, and beyond 16 there is hardly any gain. What remains then is the error of the network, which no solver can remove.

--- lab diffusion
This is a curved diffusion path. Sample with 50 steps, then 20, 10 and 5, always from noise. Find the smallest number that still gives the shape, and compare it with the table above.

--- number
q: Euler's method calls the network once per step, the midpoint method twice. You can afford 16 calls. How many midpoint steps is that?
answer: 8
why: Compare samplers at equal numbers of **calls**, never at equal numbers of steps. With smooth paths 8 midpoint steps usually beat 16 Euler steps, because their error falls with the square of the step size.

--- text
Three roads lead to fewer steps:

- **Better solvers** for the same model: DDIM, midpoint, DPM-Solver. No training, typically 20 to 50 calls.
- **Straighter paths**: draw samples, use each noise and sample as a new *pair*, and train again. These pairs no longer cross.
- **Distillation**: a student learns to do several teacher steps in one. This reaches 1 to 4 calls, often with some loss of variety.

--- predict
q: Why does training again on pairs (noise, own sample) make the paths straighter?
- [x] The pairs come from paths that do not cross, so there is less to average :: At each point the lines now agree about the direction. Then the average **is** the line.
- [ ] The network has seen more data :: The new pairs contain no new information about the data. They can even lose some. | concept
- [ ] The noise becomes smaller :: The starting noise is the same normal distribution. | concept

--- problem flow-matching

--- problem ddim-skip
