=== problem batchnorm2d-scratch
title: Batch norm for images, both modes
node: average.vision
also: shape.vision
stage: scratch
load: 3/3
minutes: 18
tags: shape api math

--- brief
Write `BatchNorm2d(C, eps=1e-5, momentum=0.1)` for inputs $(\ax{B}, \ax{C}, h, w)$. It must agree with `nn.BatchNorm2d` in both modes.

- Parameters `weight` (ones) and `bias` (zeros), each $(\ax{C},)$.
- **Buffers** `running_mean` (zeros) and `running_var` (ones), each $(\ax{C},)$.
- Training: normalise with the statistics of this batch, one mean and one variance per channel. Then update the buffers:

$$\hat\mu \leftarrow (1-m)\,\hat\mu + m\,\mu_{\mathrm{batch}}$$

- Evaluation: normalise with the buffers and change nothing.

PyTorch normalises with the **biased** variance (divide by $n$) and stores the **unbiased** one (divide by $n-1$). Match that. Do not call any library batch norm.

--- goals
- Choose the axes that share statistics
- Keep state that belongs to the module but is not trained

--- starter
import torch
import torch.nn as nn

class BatchNorm2d(nn.Module):
    def __init__(self, C, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum

    def forward(self, x):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class BatchNorm2d(nn.Module):
    def __init__(self, C, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(C))
        self.bias = nn.Parameter(torch.zeros(C))
        self.register_buffer('running_mean', torch.zeros(C))
        self.register_buffer('running_var', torch.ones(C))

    def forward(self, x):
        if self.training:
            mean = x.mean(dim=(0, 2, 3))
            var = x.var(dim=(0, 2, 3), unbiased=False)
            n = x.numel() / x.size(1)
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(var * n / (n - 1), self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        per_channel = (1, -1, 1, 1)
        x = (x - mean.view(per_channel)) / (var.view(per_channel) + self.eps).sqrt()
        return x * self.weight.view(per_channel) + self.bias.view(per_channel)

--- tests
def test_training_output():
    x = torch.randn(4, 3, 5, 6) * 3 + 2
    close(BatchNorm2d(3)(x), nn.BatchNorm2d(3)(x), msg='training mode')

def test_state():
    m = BatchNorm2d(3)
    eq(sorted(n for n, _ in m.named_parameters()), ['bias', 'weight'], 'parameters')
    eq(sorted(n for n, _ in m.named_buffers()), ['running_mean', 'running_var'], 'buffers')

def test_running_statistics():
    a, b = BatchNorm2d(3), nn.BatchNorm2d(3)
    for _ in range(3):
        x = torch.randn(4, 3, 5, 6) * 3 + 2
        a(x), b(x)
    close(a.running_mean, b.running_mean, msg='running_mean')
    close(a.running_var, b.running_var, msg='running_var')

def hidden_evaluation():
    a, b = BatchNorm2d(3), nn.BatchNorm2d(3)
    for _ in range(3):
        x = torch.randn(4, 3, 5, 6) * 3 + 2
        a(x), b(x)
    a.eval(), b.eval()
    before = a.running_mean.clone()
    x = torch.randn(1, 3, 2, 2)
    close(a(x), b(x), msg='evaluation mode')
    close(a.running_mean, before, msg='running_mean must not move in evaluation')

def hidden_gradient_flows_through_the_statistics():
    a, b = BatchNorm2d(2), nn.BatchNorm2d(2)
    x = torch.randn(4, 2, 3, 3)
    p, q = x.clone().requires_grad_(), x.clone().requires_grad_()
    t = torch.randn(4, 2, 3, 3)
    (a(p) * t).sum().backward()
    (b(q) * t).sum().backward()
    close(p.grad, q.grad, msg='gradient for the input')

--- hints
- The same detector produced every value in a channel, whatever the image and the position. So which axes should be averaged away?
- `x.mean(dim=(0, 2, 3))` has shape `(C,)`. To subtract it from `x`, view it as `(1, C, 1, 1)`.
- Update the buffers under `torch.no_grad()`, with `lerp_(batch_value, momentum)`. Convert the variance with `n / (n - 1)`, where `n = B * h * w`.

--- why
$$y = \gamma\,\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta$$

The running values are the fading average you know, with one trap: PyTorch's `momentum` is the weight of the **new** value. A momentum of 0.1 corresponds to $\beta = 0.9$ in an optimiser.

--- walkthrough
Buffers are saved with `state_dict` and move with `.to(device)`, but no optimiser sees them. The batch mean and variance must stay in the graph, because in training the output depends on `x` through them as well. Only the buffer update is detached.

--- mistakes
- [shape] Averaging over the batch axis only, which gives a separate mean for each pixel.
- [grad] Computing the mean under `no_grad`. The forward pass looks right and the gradients are wrong.
- [api] Storing the running values as plain tensors. They then vanish from checkpoints.

--- further
- Set the batch to one image of size $1\times1$. What does the unbiased variance do?
- Change one line to turn this into instance norm. Which one?

--- wrong shape
import torch
import torch.nn as nn

class BatchNorm2d(nn.Module):
    def __init__(self, C, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(C))
        self.bias = nn.Parameter(torch.zeros(C))
        self.running_mean = torch.zeros(C)
        self.running_var = torch.ones(C)
    def forward(self, x):
        if self.training:
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            self.running_mean = 0.9 * self.running_mean + 0.1 * mean
            self.running_var = 0.9 * self.running_var + 0.1 * var
            return (x - mean) / (var + self.eps).sqrt()
        return x

=== problem fold-batchnorm
title: Make batch norm disappear
node: average.vision
also: share.vision
stage: torch
load: 4/2
minutes: 15
tags: math shape api

--- brief
In evaluation mode batch norm is a fixed scale and shift per channel. A convolution can absorb both, so deployed models have no batch norm at all.

Write `fold(conv, bn)`. `conv` is any `nn.Conv2d`, with or without bias, stride, padding, dilation or groups. `bn` is the `nn.BatchNorm2d` that follows it. Return **one new** `nn.Conv2d` with a bias that computes the same function as `bn(conv(x))` in evaluation mode. Leave the two inputs unchanged.

--- goals
- Read a layer as algebra: two linear steps in a row are one
- Copy weights between modules safely

--- starter
import torch
import torch.nn as nn

@torch.no_grad()
def fold(conv, bn):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

@torch.no_grad()
def fold(conv, bn):
    scale = bn.weight / (bn.running_var + bn.eps).sqrt()        # one number per output channel
    out = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                    conv.padding, conv.dilation, conv.groups, bias=True)
    out.weight.copy_(conv.weight * scale.view(-1, 1, 1, 1))
    old = conv.bias if conv.bias is not None else torch.zeros_like(scale)
    out.bias.copy_((old - bn.running_mean) * scale + bn.bias)
    return out

--- tests
def _pair(*args, **kw):
    conv = nn.Conv2d(*args, **kw)
    bn = nn.BatchNorm2d(conv.out_channels)
    with torch.no_grad():
        bn.weight.copy_(torch.rand(conv.out_channels) + 0.5)
        bn.bias.copy_(torch.randn(conv.out_channels))
    for _ in range(5):
        bn(conv(torch.randn(8, conv.in_channels, 9, 9) * 2 + 1))
    return conv.eval(), bn.eval()

def test_without_bias():
    conv, bn = _pair(3, 6, 3, padding=1, bias=False)
    x = torch.randn(2, 3, 8, 8)
    close(fold(conv, bn)(x), bn(conv(x)), msg='folded layer')

def test_result_is_a_plain_conv():
    conv, bn = _pair(3, 6, 3)
    out = fold(conv, bn)
    true(type(out) is nn.Conv2d, 'Return a plain nn.Conv2d.', 'api')
    true(out is not conv, 'Build a new layer. The original must stay usable.', 'api')

def hidden_with_bias_stride_groups():
    conv, bn = _pair(4, 8, 3, stride=2, padding=1, groups=4)
    x = torch.randn(2, 4, 9, 9)
    close(fold(conv, bn)(x), bn(conv(x)), msg='stride 2, 4 groups, with bias')

def hidden_inputs_untouched():
    conv, bn = _pair(3, 6, 3)
    w, m = conv.weight.clone(), bn.running_mean.clone()
    fold(conv, bn)
    close(conv.weight, w, msg='the weight of the original')
    close(bn.running_mean, m, msg='running_mean')

--- hints
- Write the two steps for one output channel: $z = w \ast x + b$, then $y = \gamma (z - \mu)/\sqrt{\sigma^2 + \epsilon} + \beta$. Multiply out.
- Put $s = \gamma/\sqrt{\sigma^2+\epsilon}$. Then $y = (s w)\ast x + s(b-\mu) + \beta$.
- `conv.weight` is `(out, in/groups, k, k)`, and `s` belongs to the output channels: `s.view(-1, 1, 1, 1)`.

--- why
$$y = \underbrace{s\,w}_{\text{new weight}} \ast\, x + \underbrace{s\,(b-\mu) + \beta}_{\text{new bias}}$$

This works because the statistics are constants in evaluation mode. In training they depend on the batch, and then no fixed weight could imitate them.

--- walkthrough
Passing `kernel_size`, `stride` and the rest through makes the function valid for any convolution. The output channel is axis 0 of the weight, also for grouped layers, so the same broadcast covers every case. `conv.bias` may be `None`, and then the old bias counts as zero.

--- mistakes
- [math] Scaling the weight but not the bias: the mean must be scaled too.
- [math] Leaving out `eps`. The error is tiny for normal channels and huge for nearly dead ones.
- [shape] `scale.view(1, -1, 1, 1)` scales the input channels.

--- faster
Folding removes one read and one write of every activation. In current PyTorch the same function is `torch.nn.utils.fusion.fuse_conv_bn_eval`.

--- further
- Fold a whole ResNet block and compare the outputs before and after.
- Why can layer norm not be folded away like this?

--- wrong logic
import torch
import torch.nn as nn

@torch.no_grad()
def fold(conv, bn):
    scale = bn.weight / (bn.running_var + bn.eps).sqrt()
    out = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                    conv.padding, conv.dilation, conv.groups, bias=True)
    out.weight.copy_(conv.weight * scale.view(-1, 1, 1, 1))
    old = conv.bias if conv.bias is not None else torch.zeros_like(scale)
    out.bias.copy_(old * scale + bn.bias)
    return out

=== problem basic-block
title: A residual block that starts as the identity
node: skip.vision
also: average.vision compose.vision
stage: torch
load: 3/3
minutes: 18
tags: shape init api
paper: paper-resnet

--- brief
Build the block of ResNet-18 and ResNet-34.

`BasicBlock(C, D, stride=1)`:

- `body`: conv $3\times3$ (`C` to `D`, with `stride`), batch norm, ReLU, conv $3\times3$ (`D` to `D`), batch norm. Convolutions have padding 1 and no bias.
- `shortcut`: `nn.Identity()` when `stride == 1` and `C == D`. Otherwise a $1\times1$ convolution without bias (`C` to `D`, with `stride`), followed by batch norm.
- Output: $\mathrm{ReLU}(\text{shortcut}(x) + \text{body}(x))$.
- Set the `weight` of the **last** batch norm in the body to zero.

Expose the two parts as `self.body` and `self.shortcut`. Make `body` an `nn.Sequential`.

--- goals
- Make both roads end in the same shape
- Start deep networks from the identity function

--- starter
import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    def __init__(self, C, D, stride=1):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    def __init__(self, C, D, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(C, D, 3, stride, padding=1, bias=False), nn.BatchNorm2d(D), nn.ReLU(),
            nn.Conv2d(D, D, 3, padding=1, bias=False), nn.BatchNorm2d(D))
        nn.init.zeros_(self.body[-1].weight)
        if stride == 1 and C == D:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(nn.Conv2d(C, D, 1, stride, bias=False), nn.BatchNorm2d(D))

    def forward(self, x):
        return (self.shortcut(x) + self.body(x)).relu()

--- tests
def test_shapes():
    x = torch.randn(2, 8, 12, 12)
    shape(BasicBlock(8, 8)(x), (2, 8, 12, 12), 'same size')
    shape(BasicBlock(8, 16, stride=2)(x), (2, 16, 6, 6), 'half the size, twice the channels')

def test_starts_as_identity():
    x = torch.randn(4, 8, 6, 6)
    y = BasicBlock(8, 8)(x)
    true(torch.allclose(y, x.relu(), atol=1e-4), 'Before training the block should return x.relu(). Is the last batch-norm weight zero?', 'init')

def test_parameter_count():
    n = sum(p.numel() for p in BasicBlock(8, 8).parameters())
    eq(n, 2 * 8 * 8 * 9 + 4 * 8, 'parameters of BasicBlock(8, 8)')

def hidden_shortcut_kind():
    true(isinstance(BasicBlock(8, 8).shortcut, nn.Identity), 'With equal shapes the shortcut must be nn.Identity().', 'api')
    n = sum(p.numel() for p in BasicBlock(8, 8, stride=2).shortcut.parameters())
    eq(n, 64 + 16, 'parameters of the shortcut when only the stride changes')

def hidden_it_can_learn():
    m = BasicBlock(4, 4)
    m(torch.randn(8, 4, 6, 6)).pow(2).sum().backward()
    true(m.body[-1].weight.grad.abs().sum() > 0, 'The zeroed scale receives no gradient, so the body can never wake up.', 'grad')

def hidden_no_early_relu():
    m = BasicBlock(4, 4)
    nn.init.ones_(m.body[-1].weight)
    y = m.body(torch.randn(8, 4, 6, 6))
    true((y < 0).any(), 'The body ends in a ReLU, so it can only add and never subtract.', 'logic')

--- hints
- The addition needs equal shapes. Which two arguments of the block can break that?
- Only the first convolution of the body gets the stride. The shortcut repeats the same `C`, `D` and `stride` with a kernel of 1.
- `nn.init.zeros_(self.body[-1].weight)` acts on the batch-norm scale, not on the convolution.

--- why
With $\gamma = 0$ the body outputs zero, so every block starts as the identity and a stack of fifty starts as one shallow network. The gradient for $\gamma$ itself is not zero, because it depends on the normalised activations and not on $\gamma$:

$$\frac{\partial L}{\partial \gamma_c} = \sum_{b,i,j} \frac{\partial L}{\partial y_{bcij}}\,\hat{x}_{bcij}$$

--- walkthrough
The second ReLU comes after the addition. If the body ended in one, each block could only add positive amounts and the stream would drift upwards. No convolution has a bias, because the batch norm that follows subtracts the mean and has its own bias.

--- mistakes
- [shape] Checking only the channels. A stride of 2 changes the size even when `C == D`.
- [init] Zeroing the convolution **and** the scale. Then neither gets a gradient.
- [logic] Adding a ReLU at the end of the body.

--- further
- Rewrite it as a pre-activation block: norm, ReLU, conv, twice, with nothing after the addition.
- Replace the $1\times1$ shortcut by average pooling followed by a $1\times1$ convolution. Why does no pixel get ignored then?

--- wrong init
import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    def __init__(self, C, D, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(C, D, 3, stride, padding=1, bias=False), nn.BatchNorm2d(D), nn.ReLU(),
            nn.Conv2d(D, D, 3, padding=1, bias=False), nn.BatchNorm2d(D))
        self.shortcut = nn.Identity() if C == D else nn.Conv2d(C, D, 1, stride)
    def forward(self, x):
        return (self.shortcut(x) + self.body(x)).relu()

=== problem convnext-block
title: One transformer idea, written as a CNN
node: compose.vision
also: mix.vision skip.vision
stage: complete
load: 3/2
minutes: 14
tags: shape api view

--- brief
ConvNeXt changed a ResNet step by step until it copied the layout of a transformer block. Fill in the gaps.

`ConvNeXtBlock(C, expand=4, scale=1e-6)` keeps the shape $(\ax{B}, \ax{C}, h, w)$ and does:

1. depthwise $7\times7$ convolution, same padding, with bias
2. move channels last, then `LayerNorm(C)`
3. linear `C` to `expand * C`, GELU, linear back to `C`
4. multiply by `self.gamma`, a learned vector $(\ax{C},)$ that starts at `scale`
5. move channels back and add the input

Name the layers `space`, `norm`, `up`, `down`.

--- goals
- Recognise attention's role (mix space) and the MLP's role (mix channels) in a CNN
- Move between channels-first and channels-last safely

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNeXtBlock(nn.Module):
    def __init__(self, C, expand=4, scale=1e-6):
        super().__init__()
        self.space = nn.Conv2d(C, C, 7)                 # two arguments are missing
        self.norm = nn.LayerNorm(C)
        self.up = nn.Linear(C, expand * C)
        self.down = nn.Linear(expand * C, C)
        self.gamma = ...

    def forward(self, x):
        y = self.space(x)
        y = ...                                         # (B, h, w, C)
        y = self.down(F.gelu(self.up(self.norm(y))))
        y = ...                                         # scale each channel, back to (B, C, h, w)
        return y                                        # something is missing here too

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNeXtBlock(nn.Module):
    def __init__(self, C, expand=4, scale=1e-6):
        super().__init__()
        self.space = nn.Conv2d(C, C, 7, padding=3, groups=C)
        self.norm = nn.LayerNorm(C)
        self.up = nn.Linear(C, expand * C)
        self.down = nn.Linear(expand * C, C)
        self.gamma = nn.Parameter(torch.full((C,), scale))

    def forward(self, x):
        y = self.space(x)
        y = y.permute(0, 2, 3, 1)                       # (B, h, w, C)
        y = self.down(F.gelu(self.up(self.norm(y))))
        y = (self.gamma * y).permute(0, 3, 1, 2)        # (B, C, h, w)
        return x + y

--- tests
def test_shape():
    shape(ConvNeXtBlock(8)(torch.randn(2, 8, 9, 10)), (2, 8, 9, 10), 'output')

def test_parameter_count():
    C = 8
    want = (C * 49 + C) + 2 * C + (C * 4 * C + 4 * C) + (4 * C * C + C) + C
    eq(sum(p.numel() for p in ConvNeXtBlock(C).parameters()), want, 'parameters for C = 8')

def test_starts_near_identity():
    x = torch.randn(2, 8, 9, 9)
    close(ConvNeXtBlock(8)(x), x, tol=1e-3, msg='output before training')

def hidden_values():
    a, b = ConvNeXtBlock(6, expand=2, scale=0.7), ref.ConvNeXtBlock(6, expand=2, scale=0.7)
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 6, 8, 5)
    close(a(x), b(x), msg='with a large gamma')

def hidden_reach_is_seven_pixels():
    m = ConvNeXtBlock(4, scale=1.0)
    x = torch.randn(1, 4, 15, 15)
    z = x.clone()
    z[0, :, 0, 0] += 5
    far = (m(z) - m(x))[0, :, 4:, 4:].abs().max()
    true(far < 1e-5, 'Changing the corner pixel changed pixels more than 3 steps away. The axes were relabelled with view instead of moved with permute.', 'view')

def hidden_gamma_is_trained():
    names = [n for n, _ in ConvNeXtBlock(4).named_parameters()]
    true('gamma' in names, 'gamma must be an nn.Parameter, or no optimiser will ever see it.', 'grad')

--- hints
- A $7\times7$ kernel loses 3 pixels on each side. And depthwise means one group per channel.
- `permute` takes the new order of the **old** axes. From `(B, C, h, w)` to `(B, h, w, C)` is `permute(0, 2, 3, 1)`.
- Going back is `permute(0, 3, 1, 2)`. Multiply by `gamma` while channels are last, so that `(C,)` lines up without a view.

--- why
The block is two sentences: *look around* (one filter per channel) and *think* (an MLP per pixel). A transformer block says the same with attention in the first sentence. The difference is that a kernel has the same weights at every position, while attention computes its weights from the content.

--- walkthrough
`LayerNorm(C)` normalises the last axis, so channels must be last: each pixel is normalised by its own features. `nn.Linear` on `(B, h, w, C)` is exactly a $1\times1$ convolution.

--- mistakes
- [view] Using `view(B, h, w, C)` instead of `permute`. The shape is right and the pixels are scrambled.
- [api] Leaving out `groups=C`. Then the first layer has $\ax{C}$ times more weights.

--- further
- Count MACs: which of the three layers dominates at $\ax{C} = 96$?
- Swap the depthwise layer for average pooling. The result still trains surprisingly well.

--- wrong view
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNeXtBlock(nn.Module):
    def __init__(self, C, expand=4, scale=1e-6):
        super().__init__()
        self.space = nn.Conv2d(C, C, 7, padding=3, groups=C)
        self.norm = nn.LayerNorm(C)
        self.up = nn.Linear(C, expand * C)
        self.down = nn.Linear(expand * C, C)
        self.gamma = nn.Parameter(torch.full((C,), scale))
    def forward(self, x):
        B, C, h, w = x.shape
        y = self.space(x).view(B, h, w, C)
        y = self.down(F.gelu(self.up(self.norm(y))))
        return x + (self.gamma * y).view(B, C, h, w)

=== problem frozen-backbone
title: The frozen backbone that keeps changing
node: embed.vision
also: average.vision
stage: debug
load: 3/2
minutes: 15
tags: grad api logic

--- brief
A teammate fine-tunes a new head on a pretrained network. The features are supposed to be frozen, but the validation score of the **old** task drops after every epoch. There are **three** faults in the starter. Find and fix them.

`Transfer(backbone, C, V)`

- `backbone` maps images to $(\ax{B}, \ax{C})$ features and may contain batch norm.
- `forward(x)` returns logits $(\ax{B}, \ax{V})$ from a fresh `self.head`.
- Training must not change **anything** in the backbone: no parameter and no buffer, also after `model.train()`.
- `trainable()` returns a list with only the parameters that should be optimised.

--- goals
- Tell apart three kinds of "frozen": no gradient, not in the optimiser, no state updates
- Override `train()` when a part must stay in evaluation mode

--- starter
import torch
import torch.nn as nn

class Transfer(nn.Module):
    def __init__(self, backbone, C, V):
        super().__init__()
        self.backbone = backbone.eval()
        for p in self.backbone.parameters():
            p.require_grad = False
        self.head = nn.Linear(C, V)

    def forward(self, x):
        with torch.no_grad():
            z = self.backbone(x)
        return self.head(z).softmax(dim=-1)

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]

--- solution
import torch
import torch.nn as nn

class Transfer(nn.Module):
    def __init__(self, backbone, C, V):
        super().__init__()
        self.backbone = backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.head = nn.Linear(C, V)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()          # batch norm must not learn from the new data
        return self

    def forward(self, x):
        with torch.no_grad():
            z = self.backbone(x)
        return self.head(z)

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]

--- tests
def _net():
    return nn.Sequential(nn.Conv2d(1, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 36, 5))

def test_only_the_head_is_trainable():
    m = Transfer(_net(), 5, 3)
    eq(sorted(tuple(p.shape) for p in m.trainable()), [(3,), (3, 5)], 'shapes of the trainable parameters')

def test_returns_logits():
    m = Transfer(_net(), 5, 3)
    y = m(torch.randn(4, 1, 8, 8))
    true((y.sum(-1) - 1).abs().max() > 1e-3, 'Rows sum to 1, so these are probabilities. cross_entropy wants logits and applies softmax itself.', 'logic')

def test_backbone_state_does_not_move():
    net = _net()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    m = Transfer(net, 5, 3)
    m.train()
    opt = torch.optim.SGD(m.trainable(), lr=0.1, weight_decay=0.1)
    for _ in range(3):
        loss = nn.functional.cross_entropy(m(torch.randn(8, 1, 8, 8) + 2), torch.randint(0, 3, (8,)))
        opt.zero_grad(); loss.backward(); opt.step()
    for k, v in net.state_dict().items():
        true(torch.equal(v, before[k]), 'Backbone entry %r changed during training.' % k, 'api')

def hidden_modes():
    m = Transfer(_net(), 5, 3)
    true(m.train() is m, 'train() must return self, like nn.Module.train().', 'api')
    true(m.head.training and m.training, 'The head and the wrapper must still enter training mode.', 'api')
    true(not m.eval().training, 'eval() must still work.', 'api')

--- hints
- Python lets you assign to an attribute that does not exist. Read the freezing loop letter by letter.
- `model.train()` switches **every** submodule, including the batch norm in the backbone. It updates its running statistics in the forward pass, with or without `no_grad`.
- Override `train(self, mode=True)`: call `super().train(mode)`, then `self.backbone.eval()`, then `return self`.

--- why
Three different mechanisms change a network. Gradients change parameters. Weight decay in an optimiser changes parameters even when their gradient is zero. Forward passes in training mode change buffers. Freezing means switching off all three.

--- walkthrough
`p.require_grad = False` creates a new attribute and has no effect. `requires_grad_(False)` is a method, so a typing error would raise. The softmax in `forward` does not crash either: the loss applies a second one, and training merely becomes slow. All three faults are silent, which is why the test compares state before and after.

--- mistakes
- [api] Calling `backbone.eval()` once in the constructor and trusting it to last.
- [grad] Relying on `no_grad` alone. The parameters stay in the optimiser, and weight decay can still shrink them.

--- further
- For full fine-tuning you do want gradients in the backbone. Which of the three protections would you keep for batch norm with small batches?

--- wrong api
import torch
import torch.nn as nn

class Transfer(nn.Module):
    def __init__(self, backbone, C, V):
        super().__init__()
        self.backbone = backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.head = nn.Linear(C, V)
    def forward(self, x):
        with torch.no_grad():
            z = self.backbone(x)
        return self.head(z)
    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]

=== problem mixup
title: Train on images that do not exist
node: hold.vision
also: surprise.torch
stage: component
load: 2/2
minutes: 12
tags: math shape dtype

--- brief
Mixup blends pairs of images **and their labels**.

- `mixup(x, y, V, lam, perm)`: `x` is $(\ax{B}, \ax{C}, h, w)$, `y` holds int64 class ids $(\ax{B},)$, `lam` is one number in $[0, 1]$ and `perm` is a permutation of the batch. Return the images

$$\tilde{x}_i = \lambda x_i + (1-\lambda)\, x_{\mathrm{perm}(i)}$$

and the targets $(\ax{B}, \ax{V})$, one-hot labels blended in the same way.

- `soft_cross_entropy(logits, target)`: mean cross-entropy against **distributions** instead of class ids.

$$L = -\frac{1}{\ax{B}} \sum_i \sum_c t_{ic} \log p_{ic}$$

--- goals
- See augmentation as a statement about labels
- Write cross-entropy for soft targets

--- starter
import torch
import torch.nn.functional as F

def mixup(x, y, V, lam, perm):
    raise NotImplementedError

def soft_cross_entropy(logits, target):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def mixup(x, y, V, lam, perm):
    t = F.one_hot(y, V).float()
    return lam * x + (1 - lam) * x[perm], lam * t + (1 - lam) * t[perm]

def soft_cross_entropy(logits, target):
    return -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()

--- tests
def test_targets():
    x, y = torch.randn(2, 1, 4, 4), torch.tensor([0, 2])
    _, t = mixup(x, y, 3, 0.75, torch.tensor([1, 0]))
    close(t, torch.tensor([[.75, 0., .25], [.25, 0., .75]]), msg='targets')

def test_images():
    x, y, perm = torch.randn(4, 3, 5, 5), torch.tensor([0, 1, 2, 1]), torch.tensor([2, 0, 3, 1])
    a, _ = mixup(x, y, 3, 0.3, perm)
    close(a[0], 0.3 * x[0] + 0.7 * x[2], msg='image 0')

def test_agrees_with_hard_labels():
    logits, y = torch.randn(6, 4), torch.randint(0, 4, (6,))
    got = soft_cross_entropy(logits, F.one_hot(y, 4).float())
    true(got is None or abs(float(got) * 4 - float(F.cross_entropy(logits, y))) > 1e-4, 'Exactly 4 times too small, and there are 4 classes. Sum over classes, then average over images.', 'math')
    close(soft_cross_entropy(logits, F.one_hot(y, 4).float()), F.cross_entropy(logits, y), msg='one-hot targets')

def hidden_same_class_pairs():
    x, y = torch.randn(2, 1, 2, 2), torch.tensor([1, 1])
    close(mixup(x, y, 2, 0.4, torch.tensor([1, 0]))[1], torch.tensor([[0., 1.], [0., 1.]]), msg='both images have class 1')

def hidden_loss_splits_into_two():
    logits, y, perm = torch.randn(5, 4), torch.randint(0, 4, (5,)), torch.randperm(5)
    _, t = mixup(torch.randn(5, 1, 2, 2), y, 4, 0.2, perm)
    want = 0.2 * F.cross_entropy(logits, y) + 0.8 * F.cross_entropy(logits, y[perm])
    close(soft_cross_entropy(logits, t), want, msg='mixed targets')

def hidden_stable():
    logits = torch.tensor([[1000., 0.]])
    close(soft_cross_entropy(logits, torch.tensor([[.5, .5]])), 500., msg='large logits')

--- hints
- `x[perm]` reorders the batch. The labels must take exactly the same partner.
- You cannot blend class ids: half of class 0 and half of class 4 is not class 2. Blend one-hot rows.
- `-(target * F.log_softmax(logits, -1)).sum(-1).mean()`. The sum runs over classes, the mean over images.

--- why
Cross-entropy is linear in the target, so the mixed loss splits in two:

$$L(\lambda t_a + (1-\lambda) t_b) = \lambda L(t_a) + (1-\lambda) L(t_b)$$

Between two training images the network is asked to change its answer in a straight line. That discourages sharp, overconfident borders.

--- walkthrough
`one_hot` returns int64, so convert before multiplying by a fraction. `log_softmax` keeps the loss finite for large logits, where `softmax().log()` would give `-inf`.

--- mistakes
- [dtype] Multiplying int64 one-hot rows by `lam` without `.float()`.
- [math] `.mean()` over all entries divides by $\ax{V}$ as well.
- [logic] Mixing the images and keeping the first label.

--- faster
Using the linearity, compute the two hard-label losses and blend them. No one-hot matrix is needed.

--- further
- Sample `lam` from `torch.distributions.Beta(0.2, 0.2)`. What do most of the images look like?
- CutMix pastes a rectangle instead of blending. How should `lam` follow from its area?

--- wrong math
import torch
import torch.nn.functional as F

def mixup(x, y, V, lam, perm):
    t = F.one_hot(y, V).float()
    return lam * x + (1 - lam) * x[perm], lam * t + (1 - lam) * t[perm]

def soft_cross_entropy(logits, target):
    return -(target * F.log_softmax(logits, dim=-1)).mean()

=== problem random-shift-batch
title: A different crop for every image, without a loop
node: hold.vision
also: view.py
stage: optimize
load: 3/3
minutes: 16
tags: perf index shape

--- brief
Random crops are the cheapest useful augmentation. The starter crops each image in a Python loop. Do the whole batch with indexing.

`shift(x, dy, dx, pad)`:

- Pad `x` $(\ax{B}, \ax{C}, h, w)$ with `pad` zeros on every side.
- From padded image `i`, cut the $h\times w$ window whose top-left corner is `(dy[i], dx[i])`. Both are int64 tensors of shape $(\ax{B},)$ with values from 0 to `2 * pad`.
- Return $(\ax{B}, \ax{C}, h, w)$.

The number of torch operations must not depend on $\ax{B}$.

--- goals
- Use advanced indexing with broadcast index grids
- Replace a loop over examples by one gather

--- starter
import torch
import torch.nn.functional as F

def shift(x, dy, dx, pad):
    B, C, h, w = x.shape
    big = F.pad(x, (pad,) * 4)
    out = []
    for i in range(B):
        r, c = int(dy[i]), int(dx[i])
        out.append(big[i, :, r:r + h, c:c + w])
    return torch.stack(out)

--- solution
import torch
import torch.nn.functional as F

def shift(x, dy, dx, pad):
    B, C, h, w = x.shape
    big = F.pad(x, (pad,) * 4)
    rows = dy[:, None] + torch.arange(h)                 # (B, h)
    cols = dx[:, None] + torch.arange(w)                 # (B, w)
    b = torch.arange(B)[:, None, None]                   # (B, 1, 1)
    out = big[b, :, rows[:, :, None], cols[:, None, :]]  # (B, h, w, C)
    return out.permute(0, 3, 1, 2)

--- tests
def test_no_shift():
    x = torch.randn(3, 2, 5, 6)
    centre = torch.full((3,), 2)
    close(shift(x, centre, centre, 2), x, msg='a shift equal to pad gives the original')

def test_against_the_loop():
    x = torch.randn(6, 3, 5, 7)
    dy, dx = torch.randint(0, 5, (6,)), torch.randint(0, 5, (6,))
    big = F.pad(x, (2,) * 4)
    want = torch.stack([big[i, :, dy[i]:dy[i] + 5, dx[i]:dx[i] + 7] for i in range(6)])
    close(shift(x, dy, dx, 2), want)

def test_operations_do_not_grow():
    def run(B):
        x, z = torch.randn(B, 1, 8, 8), torch.zeros(B, dtype=torch.long)
        return ops(lambda: shift(x, z, z, 1))
    few, many = run(4), run(64)
    true(many <= few + 4, '%d operations for 4 images, %d for 64. There is still a loop over the batch.' % (few, many), 'perf')

def hidden_corners():
    x = torch.arange(4.).view(1, 1, 2, 2) + 1
    got = shift(x, torch.tensor([0]), torch.tensor([2]), 1)
    close(got, torch.tensor([[[[0., 0.], [2., 0.]]]]), msg='top right corner')

--- hints
- Which rows does image `i` need? `dy[i], dy[i]+1, ..., dy[i]+h-1`. Write that for all images as one $(\ax{B}, h)$ table.
- Index batch, rows and columns together. Give the three index tensors shapes that broadcast to $(\ax{B}, h, w)$.
- `big[b, :, rows[:, :, None], cols[:, None, :]]` with `b` of shape `(B, 1, 1)`. The slice sits between index tensors, so its axis moves to the end: the result is `(B, h, w, C)`.

--- why
Advanced indexing reads one element for each entry of the broadcast index grid:

$$\mathrm{out}_{i,r,c} = \mathrm{big}_{\,i,\; \mathrm{dy}_i + r,\; \mathrm{dx}_i + c}$$

Because $r$ and $c$ do not interact, two small tables describe all $\ax{B}hw$ positions.

--- walkthrough
`dy[:, None] + torch.arange(h)` broadcasts into the table of rows. When index tensors are separated by a slice, NumPy and PyTorch put the indexed axes first and the sliced axis last, hence the final permute.

--- mistakes
- [shape] Forgetting the permute at the end. With $\ax{C} = h = w$ it would even pass unnoticed.
- [index] Using `rows` and `cols` without the extra axes. That pairs row 0 with column 0 and yields a diagonal.

--- faster
On an accelerator, `F.grid_sample` does shifts, rotations and scaling with interpolation in one call.

--- further
- Add a random horizontal flip per image by reversing the `cols` table for some rows.
- For which data would a shift change the label?

--- wrong perf
import torch
import torch.nn.functional as F

def shift(x, dy, dx, pad):
    B, C, h, w = x.shape
    big = F.pad(x, (pad,) * 4)
    return torch.stack([big[i].narrow(1, int(dy[i]), h).narrow(2, int(dx[i]), w) for i in range(B)])
