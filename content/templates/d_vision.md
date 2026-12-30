=== template conv-block
title: Convolution, norm, activation
group: Vision
node: average.vision

--- code
import torch
import torch.nn as nn

class ConvBlock(nn.Sequential):
    """Conv2d -> BatchNorm2d -> activation. Keeps h and w at stride 1, for odd k."""
    def __init__(self, C, D, k=3, stride=1, groups=1, act=nn.ReLU):
        layers = [
            nn.Conv2d(C, D, k, stride, padding=k // 2, groups=groups, bias=False),
            nn.BatchNorm2d(D),
        ]
        if act is not None:
            layers.append(act(inplace=True))
        super().__init__(*layers)
        nn.init.kaiming_normal_(self[0].weight, mode='fan_out', nonlinearity='relu')

--- use
net = nn.Sequential(
    ConvBlock(3, 32, stride=2),
    ConvBlock(32, 32, groups=32),        # depthwise
    ConvBlock(32, 64, k=1),              # pointwise
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))
x = torch.randn(4, 3, 64, 64)
print(net(x).shape)
print(sum(p.numel() for p in net.parameters()), 'parameters')

--- what
The standard unit of a CNN: one linear mixing step, one rescaling step, one bend.

--- why
Written out each time, these three layers invite small mistakes: a wrong padding, a useless bias, a forgotten norm. One class fixes the choices in one place.

--- how
`padding = k // 2` keeps the size for odd kernels. The convolution has no bias, because batch norm subtracts the mean and adds its own shift. Subclassing `nn.Sequential` keeps the state-dict keys simple: `0.weight`, `1.weight`.

--- when
Any CNN trained with batches of about 16 images or more per device. With smaller batches swap in `nn.GroupNorm(32, D)`.

--- params
- `C`, `D`: channels in and out.
- `k`: odd kernel size.
- `groups`: `C` for a depthwise layer.
- `act`: `None` for the last layer before a residual addition.

--- mistakes
- [logic] Evaluating without `model.eval()`. The result then depends on the other images in the batch.
- [api] An even `k`. The output is one pixel larger than the input.
- [grad] `inplace=True` on a tensor that someone else still needs. Remove it when autograd complains.

--- performance
On a GPU use `x.to(memory_format=torch.channels_last)` for images and model. For deployment fold the batch norm into the convolution.

--- alternatives
`torchvision.ops.Conv2dNormActivation` does the same. Modern blocks use layer norm and GELU, with fewer norms per block.

=== template residual-bottleneck
title: Residual bottleneck block
group: Vision
node: skip.vision

--- code
import torch
import torch.nn as nn

class Bottleneck(nn.Module):
    """1x1 down, 3x3, 1x1 up, plus a shortcut. The block of ResNet-50 and deeper."""
    expansion = 4

    def __init__(self, C, width, stride=1):
        super().__init__()
        D = width * self.expansion
        self.body = nn.Sequential(
            nn.Conv2d(C, width, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, stride, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, D, 1, bias=False), nn.BatchNorm2d(D))
        nn.init.zeros_(self.body[-1].weight)              # the block starts as its shortcut
        self.shortcut = nn.Identity()
        if stride != 1 or C != D:
            self.shortcut = nn.Sequential(nn.Conv2d(C, D, 1, stride, bias=False), nn.BatchNorm2d(D))

    def forward(self, x):
        return torch.relu(self.shortcut(x) + self.body(x))

def stage(C, width, blocks, stride):
    layers = [Bottleneck(C, width, stride)]
    layers += [Bottleneck(width * 4, width) for _ in range(blocks - 1)]
    return nn.Sequential(*layers)

--- use
x = torch.randn(2, 64, 32, 32)
s = nn.Sequential(stage(64, 64, 3, stride=1), stage(256, 128, 4, stride=2))
print(s(x).shape)
print(sum(p.numel() for p in s.parameters()), 'parameters')

--- what
Adds a correction to its input. The expensive $3\times3$ convolution runs in a narrow space with a quarter of the channels.

--- why
Depth without a shortcut is hard to train. Depth with full-width $3\times3$ layers is expensive. The bottleneck solves the second problem, the addition the first.

--- how
The first layer narrows, the second mixes space, the third widens. The shortcut is an identity unless size or channels change. The zeroed last norm makes each fresh block an identity.

--- when
Mid-size and large CNNs from about 50 layers. For small images or small models take the basic block with two $3\times3$ layers.

--- params
- `C`: channels that come in.
- `width`: channels of the $3\times3$ layer. The output has `4 * width`.
- `stride`: 2 in the first block of a stage, otherwise 1.

--- mistakes
- [shape] Forgetting that the next block receives `4 * width` channels.
- [init] Applying weight decay to norm scales. They start at zero and are held there.
- [logic] A ReLU inside the body after the last norm.

--- performance
Almost all memory in training goes to activations of the first stages, where maps are large. Checkpoint these stages first.

--- alternatives
`torchvision.models.resnet50` for a tested version with weights. Pre-activation blocks move norm and ReLU in front of each convolution. ConvNeXt replaces the bottleneck by a depthwise layer and an MLP.

=== template convnext-stage
title: ConvNeXt block and stage
group: Vision
node: compose.vision

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm2d(nn.LayerNorm):
    """Layer norm over the channels of a (B, C, h, w) map."""
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

class ConvNeXtBlock(nn.Module):
    def __init__(self, C, k=7, expand=4, drop_path=0.0, scale=1e-6):
        super().__init__()
        self.space = nn.Conv2d(C, C, k, padding=k // 2, groups=C)
        self.norm = nn.LayerNorm(C, eps=1e-6)
        self.up, self.down = nn.Linear(C, expand * C), nn.Linear(expand * C, C)
        self.gamma = nn.Parameter(torch.full((C,), scale))
        self.drop_path = drop_path

    def forward(self, x):
        y = self.space(x).permute(0, 2, 3, 1)                     # (B, h, w, C)
        y = self.gamma * self.down(F.gelu(self.up(self.norm(y))))
        y = y.permute(0, 3, 1, 2)
        if self.training and self.drop_path > 0:                  # drop the whole branch for some images
            keep = 1 - self.drop_path
            y = y * torch.rand(len(y), 1, 1, 1, device=y.device).lt(keep) / keep
        return x + y

def convnext(C_in, dims, depths, V, patch=4):
    layers = [nn.Conv2d(C_in, dims[0], patch, stride=patch), LayerNorm2d(dims[0])]
    for i, (C, n) in enumerate(zip(dims, depths)):
        layers += [ConvNeXtBlock(C) for _ in range(n)]
        if i + 1 < len(dims):
            layers += [LayerNorm2d(C), nn.Conv2d(C, dims[i + 1], 2, stride=2)]
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.LayerNorm(dims[-1]), nn.Linear(dims[-1], V))

--- use
net = convnext(3, dims=(32, 64, 128), depths=(2, 2, 2), V=10)
print(net(torch.randn(2, 3, 64, 64)).shape)
print(sum(p.numel() for p in net.parameters()), 'parameters')

--- what
A CNN with the layout of a transformer: a depthwise layer mixes positions, an MLP mixes channels.

--- why
It reaches the accuracy of comparable windowed transformers with plain convolutions, and handles any image size without a position table.

--- how
Channels are moved last once per block, so norm and linear layers act on features. Resolution changes only in separate layers between stages. `gamma` starts tiny, so the network starts near the identity.

--- when
A strong default for classification, and as a backbone for detection and segmentation, above all when image sizes vary.

--- params
- `k`: kernel of the depthwise layer. 7 is the usual choice.
- `expand`: width of the MLP, as a multiple of `C`.
- `drop_path`: chance to skip the branch, commonly 0.1 to 0.5 and rising with depth.

--- mistakes
- [view] `view(B, h, w, C)` instead of `permute`.
- [logic] Training it with an old ResNet recipe. AdamW, long schedules and strong augmentation are a large part of its accuracy.

--- performance
Few MACs do not mean fast. Depthwise layers and permutes are limited by memory, so measure on your device.

--- alternatives
`torchvision.models.convnext_tiny` with weights. ConvNeXt V2 replaces `gamma` by global response normalisation. A ViT needs less code and scales better with very large data.

=== template vision-transformer
title: Vision transformer
group: Vision
node: lookup.vision

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, C, H, mlp=4):
        super().__init__()
        self.H = H
        self.n1, self.n2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.mlp = nn.Sequential(nn.Linear(C, mlp * C), nn.GELU(), nn.Linear(mlp * C, C))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v)                      # no mask
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.n2(x))

class ViT(nn.Module):
    def __init__(self, size=224, P=16, C_in=3, C=384, H=6, layers=12, V=1000):
        super().__init__()
        self.grid = size // P
        self.patch = nn.Conv2d(C_in, C, P, stride=P)
        self.pos = nn.Parameter(torch.randn(1, C, self.grid, self.grid) * 0.02)      # kept as a small image
        self.blocks = nn.Sequential(*[Block(C, H) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(C), nn.Linear(C, V)

    def features(self, x):
        x = self.patch(x)                                                # (B, C, h/P, w/P)
        pos = self.pos
        if x.shape[-2:] != pos.shape[-2:]:                               # another resolution
            pos = F.interpolate(pos, size=x.shape[-2:], mode='bicubic', align_corners=False)
        return self.norm(self.blocks((x + pos).flatten(2).transpose(1, 2)))     # (B, T, C)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=1))

--- use
m = ViT(size=32, P=4, C=64, H=4, layers=2, V=10)
print(m(torch.randn(2, 3, 32, 32)).shape)
print(m.features(torch.randn(2, 3, 48, 32)).shape, 'at a new resolution')

--- what
A transformer encoder over image patches, with one learned vector for each place in the grid.

--- why
One architecture for images, text and both together. It scales with data and compute, and its token output plugs into CLIP, detectors and language models.

--- how
A strided convolution cuts and embeds the patches. Positions are stored as a small image, so that they can be resized when the input size changes. The mean over tokens replaces a class token.

--- when
Whenever pretrained weights exist, or you have millions of images. With little data and no weights, take a CNN.

--- params
- `P`: patch size. Halving it makes four times as many tokens.
- `C`, `H`: width and heads. 64 features per head is common.
- `layers`: 12 for small and base models.

--- mistakes
- [mask] A causal mask left over from a language model.
- [shape] Loading weights at another resolution without resizing the positions.
- [logic] Weight decay on positions, norms and biases.

--- performance
Attention grows with the fourth power of the image side at fixed `P`. For large images use windows, or a hierarchical model.

--- alternatives
Add a class token as in the paper, or a few register tokens, which clean up the feature maps. 2D rotary positions handle many resolutions. `timm` has all common variants with weights.

=== template image-augmentation
title: Augmentation on whole batches
group: Vision
node: hold.vision

--- code
import math
import torch
import torch.nn.functional as F

def random_affine(x, degrees=10.0, shift=0.1, scale=0.1, flip=0.5):
    """Rotate, move, zoom and mirror every image differently, in one call. x: (B, C, h, w)."""
    B, dev = len(x), x.device
    u = lambda s: (torch.rand(B, device=dev) * 2 - 1) * s                 # uniform in [-s, s]
    a, z = u(degrees) * math.pi / 180, 1 + u(scale)
    f = torch.where(torch.rand(B, device=dev) < flip, -1.0, 1.0)
    row1 = torch.stack([f * z * a.cos(), -z * a.sin(), u(shift) * 2], 1)
    row2 = torch.stack([f * z * a.sin(), z * a.cos(), u(shift) * 2], 1)
    grid = F.affine_grid(torch.stack([row1, row2], 1), x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)

def random_erase(x, area=0.15):
    """Blank one square per image."""
    B, _, h, w = x.shape
    side = area ** 0.5
    cy, cx = torch.rand(2, B, 1, device=x.device)
    rows = (torch.arange(h, device=x.device) / h - cy).abs() < side / 2      # (B, h)
    cols = (torch.arange(w, device=x.device) / w - cx).abs() < side / 2      # (B, w)
    return x.masked_fill((rows[:, :, None] & cols[:, None, :])[:, None], 0.0)

def mixup(x, y, V, alpha=0.2):
    """Blend pairs of images and their labels. y: (B,) class ids. Returns soft targets (B, V)."""
    lam = torch.distributions.Beta(alpha, alpha).sample().item()
    perm = torch.randperm(len(x), device=x.device)
    t = F.one_hot(y, V).to(x.dtype)
    return lam * x + (1 - lam) * x[perm], lam * t + (1 - lam) * t[perm]

--- use
import lab
x, y = lab.digits()
x, y = x[:8], y[:8]
moved = random_erase(random_affine(x, flip=0.0))             # never mirror digits
mixed, target = mixup(moved, y, V=10)
print(moved.shape, mixed.shape, target.sum(1))
lab.show(torch.cat([x, moved, mixed]).view(3, 8, 8, 8).permute(0, 2, 1, 3).reshape(24, 64), 'original, moved, mixed')

--- what
Random changes that keep the label, or that change it in a known way, computed for the whole batch at once.

--- why
It is the cheapest protection against overfitting in vision. It also moves the work from slow data-loader processes to the accelerator.

--- how
One $2\times3$ matrix per image describes rotation, zoom, mirroring and shift together. `grid_sample` reads the image at the transformed positions. Erasing uses two boolean tables, one for rows and one for columns.

--- when
In training only, after moving the batch to the device. Use mixup for long runs with large models, and leave it out for small fine-tunes.

--- params
- `degrees`, `shift`, `scale`: largest change. Start small.
- `flip`: 0 whenever left and right carry meaning, as for text and digits.
- `alpha`: small values give mostly unmixed images.

--- mistakes
- [logic] Augmenting the validation set.
- [logic] Moving the image but not its boxes or masks.
- [numerics] Applying it to `uint8` images. Convert to float first.

--- performance
A batch costs about as much as one light convolution. In a loader the same work needs several CPU cores.

--- alternatives
`torchvision.transforms.v2` handles boxes and masks too. RandAugment picks operations at random with one strength. `torch.nn.CrossEntropyLoss` accepts the soft targets directly in current versions.

=== template detection-metrics
title: IoU, NMS and mean average precision
group: Evaluation
node: measure.vision

--- code
import torch

def box_iou(a, b):
    """(n, 4) and (m, 4) boxes as x1, y1, x2, y2 -> (n, m)."""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda z: (z[:, 2:] - z[:, :2]).clamp(min=0).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter).clamp(min=1e-9)

def nms(boxes, scores, labels, thr=0.5):
    """Indices of kept boxes, best first. Boxes compete only within their class."""
    clash = (box_iou(boxes, boxes) > thr) & (labels[:, None] == labels[None])
    left, keep = scores.argsort(descending=True), []
    while len(left):
        keep.append(left[0])
        left = left[1:][~clash[left[0], left[1:]]]
    return torch.stack(keep) if keep else left

def average_precision(preds, truths, label, thr=0.5):
    """preds: per image (boxes, scores, labels). truths: per image (boxes, labels)."""
    rows, n_gt = [], 0
    for (pb, ps, pl), (tb, tl) in zip(preds, truths):
        pb, ps, tb = pb[pl == label], ps[pl == label], tb[tl == label]
        n_gt += len(tb)
        free = torch.ones(len(tb), dtype=torch.bool)
        for i in ps.argsort(descending=True):                 # best detection chooses first
            hit = 0.0
            if len(tb):
                iou = box_iou(pb[i:i + 1], tb)[0] * free      # taken boxes count as no overlap
                j = iou.argmax()
                if iou[j] >= thr:
                    free[j], hit = False, 1.0
            rows.append((float(ps[i]), hit))
    if n_gt == 0:
        return float('nan')
    if not rows:
        return 0.0
    hits = torch.tensor([h for _, h in sorted(rows, key=lambda r: -r[0])])
    tp = hits.cumsum(0)
    precision = (tp / torch.arange(1, len(tp) + 1)).flip(0).cummax(0).values.flip(0)
    return float((precision * hits).sum() / n_gt)

def mean_ap(preds, truths, V, thrs=(0.5,)):
    ap = torch.tensor([[average_precision(preds, truths, c, t) for c in range(V)] for t in thrs])
    return float(ap[~torch.isnan(ap)].mean())

--- use
truth = [(torch.tensor([[0., 0., 10., 10.], [20., 20., 30., 30.]]), torch.tensor([0, 1]))]
boxes = torch.tensor([[1., 0., 10., 10.], [0., 0., 10., 9.], [21., 20., 33., 30.], [50., 50., 60., 60.]])
scores, labels = torch.tensor([.9, .8, .7, .95]), torch.tensor([0, 0, 1, 1])
keep = nms(boxes, scores, labels)
print('kept', keep.tolist())
pred = [(boxes[keep], scores[keep], labels[keep])]
print('mAP@0.5     ', round(mean_ap(pred, truth, V=2), 3))
print('mAP@0.5:0.95', round(mean_ap(pred, truth, V=2, thrs=[.5 + .05 * i for i in range(10)]), 3))

--- what
Everything needed to clean up and score the output of a detector, in plain PyTorch.

--- why
You need these numbers while developing, and a readable version shows what the official tools compute.

--- how
Detections are matched greedily per image, best score first, each true box at most once. The hits of all images are then ranked together. Precision is replaced by its best value from there on, and summed at each hit.

--- when
Small and medium validation sets, debugging, and tests. For published COCO numbers use the official evaluator.

--- params
- `thr`: smallest IoU for a hit in AP, largest overlap that survives in `nms`.
- `thrs`: a list of IoU thresholds to average over.
- `V`: number of classes. Classes without any true box are left out.

--- mistakes
- [logic] Averaging AP over images. Ranking has to run over the whole set.
- [math] Boxes as `x, y, w, h` in one place and corners in another.
- [logic] Filtering with a high score threshold before computing AP. This cuts off recall.

--- performance
The loops run over detections, so thousands of images take seconds to minutes. `box_iou` for all pairs needs memory in proportion to $n^2$.

--- alternatives
`torchvision.ops.box_iou`, `nms` and `batched_nms` are compiled and fast. `torchmetrics` and `pycocotools` give official mAP, which differs slightly: COCO samples precision at 101 recall levels.
