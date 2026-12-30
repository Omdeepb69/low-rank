=== template weight-decay-groups
title: Parameter groups for weight decay
group: Optimisers
node: hold.train

--- code
import torch
import torch.nn as nn

def make_groups(model, lr, weight_decay, head=None, head_lr=None):
    """Decays matrices only. Optionally gives the parameters of `head` their own rate."""
    tables = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    head_ids = {id(p) for p in head.parameters()} if head is not None else set()
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        decay = weight_decay if p.dim() >= 2 and id(p) not in tables else 0.0
        rate = head_lr if id(p) in head_ids and head_lr is not None else lr
        g = groups.setdefault((rate, decay), {'params': [], 'lr': rate, 'weight_decay': decay, 'names': []})
        g['params'].append(p)
        g['names'].append(name)
    return list(groups.values())

--- use
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.fc, self.norm, self.head = nn.Embedding(50, 8), nn.Linear(8, 8), nn.LayerNorm(8), nn.Linear(8, 3)
net = Net()
opt = torch.optim.AdamW(make_groups(net, lr=1e-4, weight_decay=0.05, head=net.head, head_lr=1e-3))
for g in opt.param_groups:
    print('lr', g['lr'], ' decay', g['weight_decay'], ' ', ', '.join(g['names']))

--- what
Sorts parameters into groups that differ in weight decay and learning rate.

--- why
Decay is meant for matrices. On biases and norm scales it only disturbs the signal. A new head on a pretrained body needs a larger rate than the body.

--- how
The number of axes separates matrices from the rest, and object identity finds embeddings, even if their weight is tied to an output layer. Equal settings end up in the same group.

--- when
In every serious run with AdamW. Separate rates are useful when you fine-tune.

--- params
- `weight_decay`: 0.01 to 0.1 are common for AdamW.
- `head_lr`: often 10 times the rate of the body.

--- mistakes
- [api] Passing `model.parameters()` in addition to groups. PyTorch refuses parameters that appear twice.
- [logic] Recognising biases by name only. The scale of a norm is called `weight`.

--- performance
Keep the number of groups small. Each group is processed separately, and a hundred groups slow the optimiser down.

--- alternatives
Layer-wise decay of the learning rate gives each block its own rate, lower near the input. It is popular for fine-tuning vision transformers.

=== template adamw-readable
title: AdamW as a custom optimiser
group: Optimisers
node: average.train

--- code
import torch

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if lr < 0 or not all(0 <= b < 1 for b in betas):
            raise ValueError('need lr >= 0 and betas in [0, 1)')
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (b1, b2), eps = group['lr'], group['betas'], group['eps']
            for p in group['params']:
                if p.grad is None:
                    continue
                s = self.state[p]
                if not s:
                    s['step'] = 0
                    s['m'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    s['v'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                s['step'] += 1
                m, v, t = s['m'], s['v'], s['step']
                p.mul_(1 - lr * group['weight_decay'])          # decay outside the averages
                m.lerp_(p.grad, 1 - b1)
                v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                denom = (v / (1 - b2 ** t)).sqrt_().add_(eps)
                p.addcdiv_(m, denom, value=-lr / (1 - b1 ** t))
        return loss

--- use
import copy, torch.nn as nn
torch.manual_seed(0)
a = nn.Linear(6, 3); b = copy.deepcopy(a)
x, y = torch.randn(32, 6), torch.randn(32, 3)
mine, theirs = AdamW(a.parameters(), lr=0.01), torch.optim.AdamW(b.parameters(), lr=0.01)
for _ in range(100):
    for m, o in ((a, mine), (b, theirs)):
        o.zero_grad(); ((m(x) - y) ** 2).mean().backward(); o.step()
print('largest difference after 100 steps:', f'{(a.weight - b.weight).abs().max().item():.0e}')

--- what
The standard optimiser, written so that every line of the algorithm is visible. A starting point for your own variants.

--- why
New optimiser ideas are usually changes of one or two lines in this file. With the base class you get parameter groups, schedulers and checkpoints for free.

--- how
State is created the first time a parameter has a gradient. Two in-place updates move the averages. The bias corrections are folded into the denominator and the step size.

--- when
To learn and to experiment. For normal training use the built-in version.

--- params
- `betas`: memory of about 10 and 1000 steps. For transformers 0.95 as second value also occurs.
- `eps`: raise it to 1e-6 or more if you compute in 16 bits.

--- mistakes
- [math] Adding the decay to the gradient. That is Adam with an L2 penalty.
- [api] Keeping state outside `self.state`. It is then missing from checkpoints.
- [grad] Forgetting `no_grad()` on `step`.

--- performance
One Python loop turn per tensor. The built-in `foreach` and `fused` versions treat all tensors at once, and are much faster for models with many small tensors.

--- alternatives
Lion uses only the sign of an average and needs half the state. Muon orthogonalises the update of matrices. Adafactor stores one row and one column instead of a full second average.

=== template losses-in-one-place
title: Losses and their contracts
group: Losses
node: surprise.torch

--- code
import torch
import torch.nn.functional as F

def multiclass(logits, y, weight=None):
    """One of V classes. logits (B, V, ...), y int64 (B, ...). Label -100 is ignored."""
    return F.cross_entropy(logits, y, weight=weight, ignore_index=-100)

def multilabel(logits, y, pos_weight=None):
    """Any number of labels at once. logits and y (B, V), y float in [0, 1]."""
    return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)

def regression(pred, y, delta=1.0):
    """Quadratic near 0, linear far away. Both (B, ...), same shape."""
    if pred.shape != y.shape:
        raise ValueError('shapes %s and %s would broadcast' % (tuple(pred.shape), tuple(y.shape)))
    return F.smooth_l1_loss(pred, y, beta=delta)

def distill(student, teacher, T=2.0):
    """Match a teacher's distribution. Both are logits (B, V)."""
    p = (teacher.detach() / T).softmax(-1)
    return F.kl_div((student / T).log_softmax(-1), p, reduction='batchmean') * T * T

--- use
torch.manual_seed(0)
z = torch.randn(4, 3)
print('multiclass', multiclass(z, torch.tensor([0, 2, -100, 1])).item())
print('multilabel', multilabel(z, torch.tensor([[1., 0, 1]] * 4)).item())
print('regression', regression(torch.tensor([0., 10.]), torch.tensor([.5, 0.])).item())
print('distill to itself', distill(z, z).item())
try:
    regression(torch.randn(4, 1), torch.randn(4))
except ValueError as e:
    print('caught:', e)

--- what
Four losses that cover most tasks, each with its expected shapes and types.

--- why
Losses fail silently. A wrong shape broadcasts, a missing softmax or a second one still trains, a label of the wrong type may be accepted. A small wrapper turns silence into an error.

--- how
All of them take raw scores. The stable log-softmax or log-sigmoid is inside. `kl_div` expects *log* probabilities first and probabilities second.

--- when
`multiclass` if classes exclude each other, `multilabel` if they do not, `regression` for numbers, `distill` to train a small model on a large one's outputs.

--- params
- `pos_weight`: greater than 1 makes missed positives more expensive.
- `delta`: errors below it count quadratically.
- `T`: a higher temperature shows more of what the teacher thinks about wrong classes.

--- mistakes
- [shape] `F.mse_loss` on `(B, 1)` and `(B,)`. It compares all pairs and only warns.
- [numerics] `log(softmax(x))` by hand.
- [math] `kl_div` with its default reduction, which divides by the number of entries.

--- performance
Losses cost little. With large vocabularies, however, the logits themselves can be the largest tensor. Compute them in chunks.

--- alternatives
Focal loss for extreme imbalance, `F.cosine_embedding_loss` and contrastive losses for embeddings. In current PyTorch, `F.huber_loss` and `label_smoothing=`.

=== template label-smoothing-loss
title: Cross-entropy with smoothing and focus
group: Losses
node: hold.train

--- code
import torch
import torch.nn as nn

class SoftCrossEntropy(nn.Module):
    """Cross-entropy with label smoothing and an optional focal factor."""
    def __init__(self, smoothing=0.0, gamma=0.0, ignore_index=-100):
        super().__init__()
        self.smoothing, self.gamma, self.ignore_index = smoothing, gamma, ignore_index

    def forward(self, logits, y):                       # (..., V) and (...)
        keep = y != self.ignore_index
        logp = logits[keep].log_softmax(-1)             # (N, V)
        right = logp.gather(-1, y[keep][:, None])[:, 0]
        loss = -(1 - self.smoothing) * right - self.smoothing * logp.mean(-1)
        if self.gamma:
            loss = loss * (1 - right.exp()) ** self.gamma      # easy examples count less
        return loss.sum() / keep.sum().clamp(min=1)

--- use
import torch.nn.functional as F
torch.manual_seed(0)
z, y = torch.randn(2, 5, 7), torch.randint(7, (2, 5)); y[0, 3:] = -100
print('plain   ', SoftCrossEntropy()(z, y).item(), F.cross_entropy(z.flatten(0, 1), y.flatten()).item())
print('smoothed', SoftCrossEntropy(0.1)(z, y).item())
easy = torch.tensor([[6., 0., 0.]]); hard = torch.tensor([[0., 1., 0.]]); t = torch.tensor([0])
for g in (0., 2.):
    f = SoftCrossEntropy(gamma=g)
    print(f'gamma {g}: easy example {f(easy, t).item():.1e}   hard example {f(hard, t).item():.2f}')

--- what
Cross-entropy with two options: targets that are a little less than certain, and less weight for examples that are already solved.

--- why
Smoothing stops logits from growing without limit and usually improves calibration. The focal factor helps when easy examples of one class outnumber everything else.

--- how
Smoothing is a blend of two losses: against the label, and against a uniform distribution. The focal factor $(1-p)^{\gamma}$ is close to 0 where the model is already right.

--- when
Smoothing around 0.1 for image classification and translation. The focal factor for detection and other extremely unbalanced tasks.

--- params
- `smoothing`: 0 to 0.2.
- `gamma`: 0 switches the factor off, 2 is the common value.

--- mistakes
- [concept] Comparing a smoothed loss with a plain one. Its smallest possible value is above 0.
- [concept] Smoothing a teacher whose outputs will be distilled. It erases what the teacher knows about similar classes.

--- performance
Costs one extra mean over the classes. For very large vocabularies this is a second pass over the logits.

--- alternatives
In current PyTorch, `F.cross_entropy(..., label_smoothing=0.1)`. Class weights or a balanced sampler are simpler remedies for imbalance.

=== template activations-table
title: Activation functions at a glance
group: Activations
node: slope.nets

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    """Gated feed-forward layer with about the cost of a plain C -> 4C -> C layer."""
    def __init__(self, C, multiple=64):
        super().__init__()
        hidden = multiple * -(-8 * C // (3 * multiple))        # 8C/3, rounded up
        self.gate, self.value = nn.Linear(C, hidden, bias=False), nn.Linear(C, hidden, bias=False)
        self.out = nn.Linear(hidden, C, bias=False)

    def forward(self, x):
        return self.out(F.silu(self.gate(x)) * self.value(x))

ACTIVATIONS = {
    'relu': F.relu,                                  # the default: cheap, exact zeros
    'leaky': lambda x: F.leaky_relu(x, 0.1),         # units cannot die
    'gelu': F.gelu,                                  # smooth, classic transformers
    'silu': F.silu,                                  # smooth, vision and gated layers
    'tanh': torch.tanh,                              # bounded, zero-centred outputs
}

--- use
x = torch.tensor([-6., -1., 0., 1., 6.], requires_grad=True)
print('         value at -6 -1 0 1 6              slope')
for name, f in ACTIVATIONS.items():
    y = f(x)
    g, = torch.autograd.grad(y.sum(), x)
    print(f'{name:6}', ' '.join(f'{v:6.2f}' for v in y.tolist()), '   ', ' '.join(f'{v:5.2f}' for v in g.tolist()))
layer = SwiGLU(192)
print(sum(p.numel() for p in layer.parameters()), 'weights, plain layer has', 8 * 192 ** 2)

--- what
The bends in common use, with values and slopes, and a gated layer.

--- why
Without a bend all layers collapse into one matrix. Which bend you take decides where gradients pass and whether units can die.

--- how
ReLU passes or blocks. GELU and SiLU do the same with a soft edge and a small dip below zero. SwiGLU multiplies one projection by a gate that is computed from another.

--- when
ReLU for a first version and for CNNs. GELU or SwiGLU in transformers. Tanh or sigmoid when an output has to stay in a range. None in front of a softmax loss.

--- params
- `multiple`: rounds the width to a size that suits the hardware.
- Slope of leaky ReLU: 0.01 to 0.2.

--- mistakes
- [logic] An activation after the last layer. A ReLU there forbids negative outputs.
- [init] Changing the activation and keeping the old initial scale.

--- performance
`inplace=True` in `nn.ReLU` saves memory. It fails if the layer in front needs its own output for the backward pass.

--- alternatives
`F.gelu(x, approximate='tanh')` in current PyTorch matches older checkpoints such as GPT-2. PReLU learns the slope on the negative side.

=== template norm-layers
title: Normalisation layers
group: Normalisation
node: scale.train

--- code
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    """Divides by the root mean square over the features. No mean, no bias."""
    def __init__(self, C, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(C))

    def forward(self, x):                                   # (..., C)
        y = x.float()                                       # squares overflow early in fp16
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.type_as(x) * self.weight

class ChannelLayerNorm(nn.Module):
    """Layer norm over the channels of an image, at every pixel."""
    def __init__(self, C, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(C, eps=eps)

    def forward(self, x):                                   # (B, C, h, w)
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

def make_norm(kind, C):
    return {'batch': lambda: nn.BatchNorm2d(C), 'group': lambda: nn.GroupNorm(min(32, C), C),
            'layer': lambda: ChannelLayerNorm(C)}[kind]()

--- use
torch.manual_seed(0)
x = torch.randn(8, 32, 6, 6) * 5 + 3
for kind in ('batch', 'group', 'layer'):
    a = make_norm(kind, 32)(x)
    b = make_norm(kind, 32)(torch.cat([x[:1], x[1:] * 100]))
    print(f'{kind:6} std {a.std().item():.2f}   example 0 depends on the others: {not torch.allclose(a[0], b[0], atol=1e-4)}')
t = torch.randn(2, 5, 64) * 9
print('rms    std', round(RMSNorm(64)(t).std().item(), 2))

--- what
Layers that bring the signal to a standard size, measured over different sets of numbers.

--- why
They make training stable over a wide range of learning rates and initial scales, and allow much deeper networks.

--- how
Compute a mean and a variance (or only a mean square) over the chosen axes, divide, then apply a learned scale. Batch norm uses averages from training when it evaluates. The others work the same in both modes.

--- when
Batch norm for CNNs with 16 or more images per device. Group norm for small batches. Layer or RMS norm for transformers, placed at the start of each residual branch.

--- params
- `eps`: 1e-6 to 1e-5. With 16-bit floats very small values vanish.
- Number of groups: 32 is customary, or 16 channels per group.

--- mistakes
- [shape] `nn.LayerNorm(C)` on `(B, C, h, w)`. It normalises the last axis, which is the width.
- [api] Batch norm in evaluation without `model.eval()`.
- [logic] Weight decay on the scales of the norm.

--- performance
Batch norm can be folded into the convolution in front of it for inference. RMS norm saves the pass that computes the mean.

--- alternatives
`nn.RMSNorm` is part of current PyTorch. `SyncBatchNorm` shares statistics between GPUs. Weight standardisation with group norm replaces batch norm in some vision models.

=== template init-weights
title: Initialise a model
group: Layers
node: scale.nets

--- code
import torch
import torch.nn as nn

def init_weights(model, *, depth=None, std=None):
    """Kaiming for ReLU networks. With std (for example 0.02): transformer style.

    Layers that write into a residual stream should be marked with `layer.writes_residual = True`.
    Their std is divided by sqrt(2 * depth), so that the sum of all blocks keeps its size.
    """
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            if std is None:
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            else:
                shrink = (2 * depth) ** 0.5 if depth and getattr(m, 'writes_residual', False) else 1.0
                nn.init.normal_(m.weight, 0.0, std / shrink)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, std or 0.02)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return model

--- use
torch.manual_seed(0)
def mlp(depth=20, C=256):
    return nn.Sequential(*[l for _ in range(depth) for l in (nn.Linear(C, C), nn.ReLU())])
x = torch.randn(64, 256)
with torch.no_grad():
    print(f'default init: signal after 20 layers {mlp()(x).std().item():.1e}')
    print(f'kaiming init: signal after 20 layers {init_weights(mlp())(x).std().item():.1e}')

--- what
Sets the starting weights of all layers in one place.

--- why
The right scale lets signal and gradient pass through a deep network from the first step. A wrong one costs many steps, or the whole run.

--- how
Kaiming uses $\sqrt{2/\text{fan-in}}$. Transformers use a small fixed value and shrink the layers that write into the residual stream, because every block adds to the same sum.

--- when
Always for networks without normalisation. With norms and residuals the choice matters less, but still affects the first steps.

--- params
- `std`: None for Kaiming, 0.02 for GPT-style models.
- `depth`: number of blocks, each with two layers that write to the stream.

--- mistakes
- [init] Zero weights in a hidden layer. All units then stay equal for ever.
- [init] Reinitialising a pretrained model by accident, because `init_weights` is called after loading.

--- performance
For very large models create the layers on the `meta` device and initialise only once, on the final device.

--- alternatives
`nn.init.orthogonal_` for recurrent networks, zero initialisation of the last layer in each residual branch, or a scale measured on one batch of data.

=== template residual-mlp
title: Residual MLP
group: Layers
node: skip.nets

--- code
import torch
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, C, expand=2, dropout=0.0):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, expand * C), nn.GELU(),
                               nn.Dropout(dropout), nn.Linear(expand * C, C))
        nn.init.zeros_(self.f[-1].weight)               # each block starts as the identity
        nn.init.zeros_(self.f[-1].bias)

    def forward(self, x):
        return x + self.f(x)

class ResidualMLP(nn.Module):
    """A strong baseline for tables, embeddings and other flat features."""
    def __init__(self, c_in, c_out, C=128, depth=4, dropout=0.1):
        super().__init__()
        self.stem = nn.Linear(c_in, C)
        self.blocks = nn.Sequential(*[Block(C, dropout=dropout) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, c_out))

    def forward(self, x):                               # (B, c_in) -> (B, c_out)
        return self.head(self.blocks(self.stem(x)))

--- use
import lab
torch.manual_seed(0)
x, y = lab.moons(400, noise=0.2)
for depth in (1, 16):
    net = ResidualMLP(2, 2, C=32, depth=depth)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(80):
        loss = nn.functional.cross_entropy(net(x), y); opt.zero_grad(); loss.backward(); opt.step()
    print(f'depth {depth:2}: loss {loss.item():.3f}')

--- what
A deep network for flat feature vectors, built from residual blocks with normalisation.

--- why
Plain MLPs get harder to train with each layer. With residuals and norms you can choose the depth freely.

--- how
A stem maps the input to width `C`. Every block adds a correction to the stream. The last layer of each block starts at zero, so the network begins as a linear model and grows into its depth.

--- when
Tabular data, features from a frozen encoder, small policies, physics models. For few rows and mixed columns, gradient-boosted trees are often hard to beat.

--- params
- `C`: width, 64 to 512.
- `depth`: 2 to 8 blocks for most tables.
- `dropout`: raise it when validation loss turns early.

--- mistakes
- [logic] An activation after the addition. It clips the stream.
- [logic] Feeding raw columns with very different units. Standardise with training statistics.

--- performance
Cheap. Most of the time goes into data loading if the table is large, so keep it as tensors in memory.

--- alternatives
Scale each branch by a small learned number (LayerScale, ReZero) instead of zero initialisation. Use a transformer over columns for tables with many categories.

=== template autoencoder
title: Autoencoder with a bottleneck
group: Layers
node: rank.nets

--- code
import torch
import torch.nn as nn

class Autoencoder(nn.Module):
    """Compresses (B, C) to (B, k) and rebuilds it."""
    def __init__(self, C, k, hidden=128):
        super().__init__()
        self.register_buffer('mean', torch.zeros(C))
        self.encoder = nn.Sequential(nn.Linear(C, hidden), nn.ReLU(), nn.Linear(hidden, k))
        self.decoder = nn.Sequential(nn.Linear(k, hidden), nn.ReLU(), nn.Linear(hidden, C))

    def encode(self, x):
        return self.encoder(x - self.mean)

    def decode(self, z):
        return self.decoder(z) + self.mean

    def forward(self, x):
        return self.decode(self.encode(x))

    def error(self, x):                                 # one number per example: an anomaly score
        return (self(x) - x).pow(2).mean(-1)

--- use
import lab
torch.manual_seed(0)
x = lab.digits()[0].flatten(1); xt = lab.digits('test')[0].flatten(1)
net = Autoencoder(64, k=8); net.mean.copy_(x.mean(0))
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
for _ in range(400):
    b = x[torch.randint(1500, (128,))]
    loss = net.error(b).mean(); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    print('code', tuple(net.encode(xt).shape))
    print(f'error on digits {net.error(xt).mean():.4f}   on noise {net.error(torch.rand(200, 64)).mean():.4f}')

--- what
Learns a short code for each input and a way back from the code to the input.

--- why
The code keeps what the training data has in common. That is useful for compression, for visualisation, for finding unusual examples and as the first stage of latent diffusion.

--- how
The bottleneck of `k` numbers forces a choice. Input and target are the same tensor. Unusual inputs are rebuilt badly, so the error serves as an alarm.

--- when
Plenty of unlabelled data of one kind. For labels, a supervised or contrastive model usually gives better features.

--- params
- `k`: size of the code. Start where PCA explains about 90 percent of the variance.
- `hidden`: capacity of both halves.

--- mistakes
- [concept] Making `k` as large as the input. The network can then copy, and the code means nothing.
- [concept] Sampling random codes and expecting good outputs. Nothing forces the codes to fill the space. That needs a VAE.

--- performance
Compare with PCA first. It takes milliseconds and is optimal among linear codes.

--- alternatives
Variational autoencoders for generation, VQ-VAE for discrete codes, masked autoencoders for learning image features.

=== template custom-function
title: Custom gradient with autograd.Function
group: Layers
node: chain.torch

--- code
import torch

class RoundSTE(torch.autograd.Function):
    """round() forward, identity backward."""
    @staticmethod
    def forward(ctx, x):
        return x.round()

    @staticmethod
    def backward(ctx, g):
        return g

class ScaleGrad(torch.autograd.Function):
    """Identity forward, gradient times `factor` backward. factor = -1 reverses it."""
    @staticmethod
    def forward(ctx, x, factor):
        ctx.factor = factor
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.factor, None                     # one return value per input

def fake_quantize(x, bits=8):
    """Rounds to a symmetric grid while training can still see through it."""
    top = 2 ** (bits - 1) - 1
    scale = x.detach().abs().max().clamp(min=1e-8) / top
    return RoundSTE.apply(x / scale) * scale

--- use
w = torch.tensor([0.10, -0.42, 0.77], requires_grad=True)
q = fake_quantize(w, bits=3)
print('on a 3-bit grid', [round(v, 3) for v in q.tolist()])
(q ** 2).sum().backward()
print('gradient passes', [round(v, 3) for v in w.grad.tolist()])
w.grad = None
ScaleGrad.apply(w, -1.0).sum().backward()
print('reversed       ', w.grad.tolist())

--- what
Defines an operation whose backward pass you write yourself.

--- why
Some useful operations have no useful gradient, for example rounding. Others have a derivative that is unstable if autograd puts it together from small steps.

--- how
`forward` runs without recording. `ctx.save_for_backward` stores tensors, plain attributes of `ctx` store numbers. `backward` receives the gradient of the output and returns one gradient per input, `None` for those that need none.

--- when
Quantisation, binary masks, gradient reversal for domain adaptation, fused formulas.

--- params
- `factor`: scales only the gradient. 0 blocks it, like `detach()`.
- `bits`: number of levels is $2^{\text{bits}} - 1$ on a symmetric grid.

--- mistakes
- [grad] Forgetting to multiply by the incoming `g`.
- [api] Storing tensors as `ctx.x = x`. Use `save_for_backward`, which avoids leaks and detects in-place changes.
- [api] Returning the wrong number of gradients.

--- performance
A fused backward can store fewer tensors than autograd would. Check it with `torch.autograd.gradcheck` in `float64`.

--- alternatives
For a straight-through gradient, `x + (x.round() - x).detach()` is enough. To change gradients only, `tensor.register_hook` is simpler. In current PyTorch, a separate `setup_context` method makes a Function work with `torch.func`.

=== template activation-statistics
title: Activation and gradient statistics
group: Profiling
node: measure.torch

--- code
import torch
import torch.nn as nn

class Watch:
    """with Watch(model) as w: ... then w.table() shows signal and gradient per layer."""
    def __init__(self, model, types=(nn.Linear, nn.Conv2d)):
        self.model, self.types, self.rows, self.handles = model, types, {}, []

    def _hook(self, name):
        def hook(module, inputs, out):
            o = out.detach()
            row = self.rows[name] = {'mean': o.mean().item(), 'std': o.std().item(), 'grad': float('nan')}
            if out.requires_grad:
                out.register_hook(lambda g: row.update(grad=g.norm().item()))
        return hook

    def __enter__(self):
        self.handles = [m.register_forward_hook(self._hook(n))
                        for n, m in self.model.named_modules() if isinstance(m, self.types)]
        return self

    def __exit__(self, *error):
        for h in self.handles:
            h.remove()
        self.handles = []

    def table(self):
        return '\n'.join(['layer        mean       std   grad norm'] +
                         [f'{n:8} {r["mean"]:9.3f} {r["std"]:9.3f} {r["grad"]:11.2e}' for n, r in self.rows.items()])

--- use
torch.manual_seed(0)
net = nn.Sequential(*[l for _ in range(5) for l in (nn.Linear(64, 64), nn.Sigmoid())], nn.Linear(64, 10))
x, y = torch.randn(32, 64), torch.randint(10, (32,))
with Watch(net) as w:
    nn.functional.cross_entropy(net(x), y).backward()
print(w.table())

--- what
Records mean and spread of each layer's output and the size of the gradient that arrives there.

--- why
A loss curve tells you that something is wrong. This table tells you where: the layer at which the spread collapses or the gradient dies.

--- how
A forward hook sees the output of each layer. A second hook on the output tensor runs when its gradient is ready. The context manager removes all hooks, also after an error.

--- when
At the first step of a new model, and every few hundred steps in a long run. Also to compare two initialisations.

--- params
- `types`: which modules to watch.
- `rows`: a dict of plain numbers, ready for your logger.

--- mistakes
- [perf] Storing whole activations. Memory then grows with every step.
- [logic] Creating the hook as a lambda inside the loop without binding the name.
- [api] Leaving hooks registered. They run in every later forward pass.

--- performance
Each `.item()` waits for the GPU. Watch one step out of a hundred, not all.

--- alternatives
Forward pre-hooks see inputs, `register_full_backward_hook` sees the gradients of a module. Libraries such as `torchinfo` print shapes, and trackers can log histograms.

=== template dataset-and-loader
title: Dataset, collate and DataLoader
group: Data
node: sample.torch

--- code
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

class TextRows(Dataset):
    """Token lists of different length with one label each."""
    def __init__(self, rows, labels, max_len=512):
        self.rows, self.labels, self.max_len = rows, labels, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return torch.tensor(self.rows[i][:self.max_len]), self.labels[i]

def pad_batch(items, pad=0):
    """[(ids, label), ...] -> ids (B, T), mask (B, T), labels (B,)"""
    ids, labels = zip(*items)
    T = max(len(i) for i in ids)
    out = torch.full((len(ids), T), pad, dtype=torch.long)
    for row, i in zip(out, ids):
        row[:len(i)] = i
    lengths = torch.tensor([len(i) for i in ids])
    return out, torch.arange(T) < lengths[:, None], torch.tensor(labels)

def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32                  # different in each worker and each epoch
    np.random.seed(s); random.seed(s)

def make_loader(ds, batch_size, train, workers=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, drop_last=train, collate_fn=pad_batch,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0, worker_init_fn=seed_worker, generator=g)

--- use
rows = [[5, 6], [7], [1, 2, 3, 4], [9, 9, 9], [8, 8]]
loader = make_loader(TextRows(rows, [0, 1, 0, 1, 1]), batch_size=2, train=True)
for ids, mask, y in loader:
    print(ids.tolist(), mask.sum(1).tolist(), y.tolist())
print('batches in training', len(loader), ' in evaluation', len(make_loader(TextRows(rows, [0] * 5), 2, train=False)))

--- what
Turns raw examples into padded batches, shuffled for training and in fixed order for evaluation.

--- why
Everything specific to your data lives in `__getitem__` and `collate_fn`. The training loop stays the same for each project.

--- how
Workers call the dataset for single indices. `pad_batch` fills a rectangle and returns a mask that marks real tokens. Each worker process gets its own seed, otherwise all of them would create the same augmentations.

--- when
Any data set with random access. For streams that do not fit on disk use `IterableDataset`.

--- params
- `workers`: start with 4 per GPU, raise it until the GPU is never idle.
- `drop_last`: useful in training, wrong in evaluation.
- `pin_memory`: speeds up copies to the GPU.

--- mistakes
- [leak] Fitting statistics or vocabularies on all data before splitting.
- [perf] Opening a file in `__init__` and sharing the handle between workers. Open it on first use instead.
- [logic] Shuffling evaluation data, then comparing single predictions between runs.

--- performance
Sort or bucket by length to waste less padding. Decode images on the workers. Store small data sets as one tensor and index it directly: that is faster than any loader.

--- alternatives
Hugging Face `datasets` for memory-mapped tables, WebDataset for shards of images, `torch.nn.utils.rnn.pad_sequence` for simple padding.

=== template functional-model
title: The same training step in JAX and Flax
group: Research
node: share.torch
runs: no
needs: JAX, Flax and Optax, which are not part of this app

--- code
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

class MLP(nn.Module):
    hidden: int = 128
    classes: int = 10

    @nn.compact
    def __call__(self, x, train: bool):
        x = nn.relu(nn.Dense(self.hidden)(x))
        x = nn.Dropout(0.1, deterministic=not train)(x)
        return nn.Dense(self.classes)(x)

def make_step(model, tx):
    def loss_fn(params, x, y, key):
        logits = model.apply({'params': params}, x, train=True, rngs={'dropout': key})
        return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

    @jax.jit
    def step(params, opt_state, key, x, y):
        key, sub = jax.random.split(key)
        loss, grads = jax.value_and_grad(loss_fn)(params, x, y, sub)
        updates, opt_state = tx.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, key, loss
    return step

--- use
model, tx = MLP(), optax.adamw(1e-3)
key = jax.random.PRNGKey(0)
x, y = jnp.ones((32, 64)), jnp.zeros(32, dtype=jnp.int32)
params = model.init(key, x, train=False)['params']
opt_state = tx.init(params)
step = make_step(model, tx)
for _ in range(10):
    params, opt_state, key, loss = step(params, opt_state, key, x, y)
print(loss)

--- what
A complete training step as a pure function: parameters, optimiser state and random key go in, new ones come out.

--- why
JAX can only transform and compile functions without hidden state. In return you get compiled code, gradients per example and parallelism over many devices from the same few lines.

--- how
`model.init` creates a nested dict of weights. `model.apply` runs the model with a given dict. `value_and_grad` turns the loss function into one that also returns gradients. `jit` compiles the whole step once per input shape.

--- when
Research that needs `vmap`, higher derivatives or TPUs, and teams that already work with JAX.

--- params
- `tx`: an Optax optimiser, built from small transformations that can be chained.
- `key`: split it before each use, never use one twice.

--- mistakes
- [logic] Forgetting to assign the returned `params`. Nothing changes in place.
- [logic] Using the same key for every dropout layer or step.
- [perf] Changing input shapes. Each new shape triggers a new compilation.

--- performance
The first call is slow, because it compiles. Measure from the second call on, and call `.block_until_ready()` before you stop the clock.

--- alternatives
Flax NNX offers mutable modules on top of JAX. In PyTorch, `torch.func.functional_call`, `grad` and `vmap` give the same style.

=== template attention-masks
title: Masks for scaled_dot_product_attention
group: Attention
node: lookup.torch

--- code
import torch
import torch.nn.functional as F

def key_mask(lengths, T):
    """True for real tokens. (B, 1, 1, T): the same keys for all heads and queries."""
    return (torch.arange(T, device=lengths.device) < lengths[:, None])[:, None, None, :]

def causal_mask(T, S=None, device=None):
    """True where key s is not later than query t. With a cache S > T: queries are the last T of S positions."""
    S = S or T
    return torch.ones(T, S, dtype=torch.bool, device=device).tril(S - T)

def attend(q, k, v, *, lengths=None, causal=False, dropout=0.0):
    """q (B, H, T, C), k and v (B, H, S, C)."""
    T, S = q.shape[-2], k.shape[-2]
    if lengths is None:
        mask, flag = (None, True) if causal and T == S else (causal_mask(T, S, q.device) if causal else None, False)
    else:
        mask, flag = key_mask(lengths, S), False
        if causal:
            mask = mask & causal_mask(T, S, q.device)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=flag, dropout_p=dropout)

--- use
torch.manual_seed(0)
q = k = v = torch.randn(2, 1, 5, 8)
full = attend(q, k, v, causal=True)
last = attend(q[:, :, -1:], k, v, causal=True)            # one new query against a cache of 5 keys
print('cached step agrees:', torch.allclose(full[:, :, -1:], last, atol=1e-6))
print(causal_mask(2, 5).int().tolist())
print(key_mask(torch.tensor([5, 2]), 5)[:, 0, 0].int().tolist())

--- what
Builds the three masks you need in practice, for padding, for causality and for a cache, and passes them on correctly.

--- why
A wrong mask raises no error. It leaks the future or attends to padding, and the loss looks a little too good or a little too bad.

--- how
Boolean masks mean "may take part". Padding is a property of keys and sits on the last axis. With a cache, query number `t` is really position `S - T + t`, so the triangle is shifted.

--- when
Batches with padding, incremental decoding, encoder-decoder models. For equal lengths without a cache use `is_causal=True` alone.

--- params
- `lengths`: number of real tokens per example, at least 1.
- `causal`: hides later positions.
- `dropout`: pass 0 in evaluation. The call does not know the mode of your model.

--- mistakes
- [mask] Using the convention of `nn.MultiheadAttention`, where True means "ignore".
- [numerics] A query without a single allowed key returns `nan`.
- [mask] `is_causal=True` with one query and a cache. The triangle is then aligned to the wrong end.

--- performance
A mask can keep the call from using FlashAttention. With right padding and a causal model you can leave the padding unmasked and ignore those positions in the loss.

--- alternatives
Packing several documents into one row avoids padding altogether. FlexAttention in current PyTorch compiles a mask that you give as a small function.
