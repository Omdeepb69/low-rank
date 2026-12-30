=== problem patchify-roundtrip
title: Cut an image into tokens, and glue it back
node: view.vision
also: view.torch
stage: scratch
load: 3/2
minutes: 14
tags: view shape

--- brief
A transformer reads sequences. Turn an image into one.

- `patchify(x, P)`: `x` is $(\ax{B}, \ax{C}, h, w)$, where `h` and `w` are multiples of `P`. Return $(\ax{B}, \ax{T}, \ax{C}P^2)$ with $\ax{T} = hw/P^2$. Patches are numbered row by row. Inside a patch the order is channel, row, column.
- `unpatchify(t, P, h, w)`: the exact inverse.

Use only `view`, `reshape` and `permute` (or `transpose`). No loops, no `unfold`.

--- goals
- Split axes, reorder, merge: the three moves behind almost every reshape
- Undo a chain of views by running it backwards

--- starter
import torch

def patchify(x, P):
    raise NotImplementedError

def unpatchify(t, P, h, w):
    raise NotImplementedError

--- solution
import torch

def patchify(x, P):
    B, C, h, w = x.shape
    x = x.view(B, C, h // P, P, w // P, P)            # split: which patch, where inside it
    x = x.permute(0, 2, 4, 1, 3, 5)                   # (B, rows, cols, C, P, P)
    return x.reshape(B, (h // P) * (w // P), C * P * P)

def unpatchify(t, P, h, w):
    B, T, D = t.shape
    C = D // (P * P)
    t = t.view(B, h // P, w // P, C, P, P)
    t = t.permute(0, 3, 1, 4, 2, 5)                   # (B, C, rows, P, cols, P)
    return t.reshape(B, C, h, w)

--- tests
def test_shape():
    shape(patchify(torch.randn(2, 3, 8, 12), 4), (2, 6, 48), 'tokens')

def test_first_two_patches():
    x = torch.arange(16.).view(1, 1, 4, 4)
    t = patchify(x, 2)
    if t is not None and tuple(t.shape) == (1, 4, 4):
        true(t[0, 0].tolist() != [0., 1., 2., 3.], 'The first token holds the first four pixels of row 0. A token must be a square: 0, 1, 4, 5.', 'view')
    close(t[0, 0], torch.tensor([0., 1., 4., 5.]), msg='token 0')
    close(t[0, 1], torch.tensor([2., 3., 6., 7.]), msg='token 1')

def test_roundtrip():
    x = torch.randn(2, 3, 8, 12)
    close(unpatchify(patchify(x, 4), 4, 8, 12), x, msg='unpatchify(patchify(x))')

def hidden_matches_unfold():
    import torch.nn.functional as F
    x = torch.randn(2, 3, 6, 9)
    close(patchify(x, 3), F.unfold(x, 3, stride=3).transpose(1, 2), msg='all tokens')

def hidden_inverse_on_its_own():
    t = torch.randn(1, 6, 8)
    close(unpatchify(t, 2, 4, 6), ref.unpatchify(t, 2, 4, 6), msg='unpatchify')

--- hints
- First split `h` into (which patch row, row inside the patch), and `w` in the same way. You now have six axes.
- Say the target order aloud: batch, patch row, patch column, channel, row inside, column inside. That sentence **is** the permute.
- `x.view(B, C, h//P, P, w//P, P).permute(0, 2, 4, 1, 3, 5).reshape(...)`. For the inverse, view into the permuted order and use `permute(0, 3, 1, 4, 2, 5)`.

--- why
Pixel row $r$ is $r = iP + u$ with patch $i$ and offset $u$. `view(..., h // P, P, ...)` performs that division for every row at once, because memory runs over $u$ first and then over $i$.

--- walkthrough
A `view` may split one axis or merge neighbours. It never moves anything. All movement happens in `permute`. After it the memory order is broken, so the last step has to be `reshape`, which copies.

--- mistakes
- [view] `x.reshape(B, T, C*P*P)` in one step. The shape is right, and every token is a strip of one channel.
- [shape] Mixing up patch rows and patch columns. This shows only on images that are not square.

--- further
- `nn.Conv2d(C, D, P, stride=P)` cuts and projects at once. Set its weights so that it reproduces `patchify` exactly.

--- wrong view
import torch
def patchify(x, P):
    B, C, h, w = x.shape
    return x.reshape(B, h * w // P ** 2, C * P * P)
def unpatchify(t, P, h, w):
    return t.reshape(t.shape[0], -1, h, w)

=== problem patch-embed-two-ways
title: Prove that a strided convolution is a linear layer on patches
node: view.vision
also: share.vision mix.nets
stage: component
load: 3/2
minutes: 13
tags: shape view
paper: paper-vit

--- brief
The ViT paper describes a linear layer on flattened patches. Every implementation uses `nn.Conv2d(C, D, P, stride=P)`. Show that they are the same.

- `embed(conv, x)`: apply the convolution to $(\ax{B}, \ax{C}, h, w)$ and return tokens $(\ax{B}, \ax{T}, D)$, numbered row by row.
- `to_linear(conv)`: return an `nn.Linear(C * P * P, D)` that gives the same tokens when it is applied to flattened patches in the order channel, row, column.
- `grow(conv, C_new)`: return a new patch convolution for images with `C_new` channels, for example 3 to 1 or 3 to 4. Every new input channel gets the **sum** of the old channel weights divided by `C_new`. The bias is copied.

--- goals
- Move weights between two views of the same operation
- Adapt a pretrained first layer to new kinds of images

--- starter
import torch
import torch.nn as nn

def embed(conv, x):
    raise NotImplementedError

@torch.no_grad()
def to_linear(conv):
    raise NotImplementedError

@torch.no_grad()
def grow(conv, C_new):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

def embed(conv, x):
    return conv(x).flatten(2).transpose(1, 2)          # (B, D, h', w') -> (B, D, T) -> (B, T, D)

@torch.no_grad()
def to_linear(conv):
    D = conv.out_channels
    lin = nn.Linear(conv.weight[0].numel(), D)
    lin.weight.copy_(conv.weight.reshape(D, -1))       # (D, C, P, P) -> (D, C*P*P)
    lin.bias.copy_(conv.bias)
    return lin

@torch.no_grad()
def grow(conv, C_new):
    out = nn.Conv2d(C_new, conv.out_channels, conv.kernel_size, conv.stride)
    out.weight.copy_(conv.weight.sum(1, keepdim=True).expand_as(out.weight) / C_new)
    out.bias.copy_(conv.bias)
    return out

--- tests
def test_tokens():
    conv = nn.Conv2d(3, 8, 4, stride=4)
    x = torch.randn(2, 3, 8, 12)
    t = embed(conv, x)
    shape(t, (2, 6, 8), 'tokens')
    close(t[:, 1], conv(x)[:, :, 0, 1], msg='token 1')

def test_linear_twin():
    import torch.nn.functional as F
    conv = nn.Conv2d(3, 8, 4, stride=4)
    x = torch.randn(2, 3, 8, 12)
    patches = F.unfold(x, 4, stride=4).transpose(1, 2)
    close(to_linear(conv)(patches), conv(x).flatten(2).transpose(1, 2), msg='linear layer on patches')

def test_grow_shape():
    c = grow(nn.Conv2d(3, 8, 4, stride=4), 5)
    shape(c.weight, (8, 5, 4, 4), 'weight')

def hidden_grey_image_gives_the_same_tokens():
    conv = nn.Conv2d(3, 8, 4, stride=4)
    grey = torch.randn(2, 1, 8, 8)
    want = conv(grey.expand(-1, 3, -1, -1))
    close(grow(conv, 1)(grey), want, msg='one channel instead of three equal ones')
    close(grow(conv, 4)(grey.expand(-1, 4, -1, -1)), want, msg='four equal channels')

def hidden_original_untouched():
    conv = nn.Conv2d(3, 8, 4, stride=4)
    w = conv.weight.clone()
    to_linear(conv), grow(conv, 1)
    close(conv.weight, w, msg='the weight of the original')

--- hints
- `flatten(2)` merges the two image axes and keeps rows first. The features are then in the middle, so one transpose is left.
- Each output feature owns one kernel of shape $(\ax{C}, P, P)$. Flattened, it is one row of the linear weight.
- `conv.weight.sum(1, keepdim=True)` is $(D, 1, P, P)$. Expand it to the new shape and divide by `C_new`.

--- why
With stride equal to the kernel size, windows neither overlap nor skip pixels, so each window is one patch:

$$y_{d} = \beta_d + \sum_{c,u,v} w_{dcuv}\, x_{cuv} = \beta_d + \sum_{m} W_{dm}\, \mathrm{patch}_m$$

The index $m$ simply counts $(c, u, v)$ in order. Dividing by the new channel count keeps the size of the sum when all channels carry similar values.

--- walkthrough
`nn.Linear.weight` is `(out, in)` and the convolution weight is `(out, in, P, P)`, so a reshape is enough and no transpose is needed. `grow` starts new sensors, such as infrared, from features that already work.

--- mistakes
- [shape] `flatten(2)` without the transpose gives $(\ax{B}, D, \ax{T})$. A transformer would then attend over features.
- [math] Copying the weights to every new channel without dividing. The activations grow with the number of channels.

--- further
- Take a stride smaller than the patch. What happens to the number of tokens, and to the cost of attention?

--- wrong shape
import torch
import torch.nn as nn
def embed(conv, x):
    return conv(x).flatten(2)
@torch.no_grad()
def to_linear(conv):
    D = conv.out_channels
    lin = nn.Linear(conv.weight[0].numel(), D)
    lin.weight.copy_(conv.weight.reshape(D, -1))
    lin.bias.copy_(conv.bias)
    return lin
@torch.no_grad()
def grow(conv, C_new):
    out = nn.Conv2d(C_new, conv.out_channels, conv.kernel_size, conv.stride)
    out.weight.copy_(conv.weight.mean(1, keepdim=True).expand_as(out.weight))
    out.bias.copy_(conv.bias)
    return out

=== problem tiny-vit
title: A vision transformer from parts you own
node: lookup.vision
also: view.vision compose.tfm
stage: combine
load: 4/4
minutes: 30
tags: shape mask init view
paper: paper-vit

--- brief
Assemble `ViT(size, P, C_in, C, H, layers, V)` for square images `size x size`.

1. `self.patch`: strided convolution, giving $(\ax{B}, \ax{T}, \ax{C})$.
2. `self.cls`: a learned token $(1, 1, \ax{C})$, placed **in front** of the patches.
3. `self.pos`: a learned table $(1, \ax{T}+1, \ax{C})$, added.
4. `layers` pre-norm blocks: $x \leftarrow x + \mathrm{att}(\mathrm{LN}(x))$, then $x \leftarrow x + \mathrm{mlp}(\mathrm{LN}(x))$. The MLP expands 4 times and uses GELU.
5. A final `LayerNorm`, then `self.head` on the class token: $(\ax{B}, \ax{V})$.

`F.scaled_dot_product_attention` is allowed. Give `ViT` a method `tokens(x)` that returns the normalised sequence $(\ax{B}, \ax{T}+1, \ax{C})$ before the head.

--- goals
- Reuse the transformer block for images
- Decide where the mask goes (nowhere) and where the answer is read

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()

    def forward(self, x):
        raise NotImplementedError

class ViT(nn.Module):
    def __init__(self, size, P, C_in, C, H, layers, V):
        super().__init__()

    def tokens(self, x):
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.n1, self.n2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.mlp = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C))

    def att(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v)          # no mask: an image has no future
        return self.proj(y.transpose(1, 2).reshape(B, T, C))

    def forward(self, x):
        x = x + self.att(self.n1(x))
        return x + self.mlp(self.n2(x))

class ViT(nn.Module):
    def __init__(self, size, P, C_in, C, H, layers, V):
        super().__init__()
        T = (size // P) ** 2
        self.patch = nn.Conv2d(C_in, C, P, stride=P)
        self.cls = nn.Parameter(torch.randn(1, 1, C) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, T + 1, C) * 0.02)
        self.blocks = nn.Sequential(*[Block(C, H) for _ in range(layers)])
        self.norm = nn.LayerNorm(C)
        self.head = nn.Linear(C, V)

    def tokens(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)                    # (B, T, C)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], dim=1)      # (B, T+1, C)
        return self.norm(self.blocks(t + self.pos))

    def forward(self, x):
        return self.head(self.tokens(x)[:, 0])

--- tests
def _vit():
    return ViT(size=8, P=2, C_in=1, C=32, H=4, layers=2, V=10)

def test_shapes():
    m, x = _vit(), torch.randn(3, 1, 8, 8)
    shape(m.tokens(x), (3, 17, 32), 'tokens')
    shape(m(x), (3, 10), 'logits')

def test_every_patch_reaches_the_answer():
    m = _vit()
    x = torch.randn(1, 1, 8, 8, requires_grad=True)
    m(x).pow(2).sum().backward()
    dead = int((x.grad[0, 0] == 0).sum())
    true(dead == 0, '%d pixels have no influence on the logits. An image model needs no causal mask.' % dead, 'mask')

def test_positions_matter():
    m, x = _vit(), torch.randn(2, 1, 8, 8)
    y = torch.cat([x[..., 4:], x[..., :4]], dim=-1)
    true((m(x) - m(y)).abs().max() > 1e-6, 'Swapping the halves of the image changes nothing. Are the positions added?', 'logic')
    shape(m.pos, (1, 17, 32), 'pos')

def hidden_class_token_is_first():
    m, x = _vit(), torch.randn(2, 1, 8, 8)
    close(m(x), m.head(m.tokens(x)[:, 0]), msg='logits read from token 0')
    with torch.no_grad():
        m.pos.zero_()
        for b in m.modules():
            if isinstance(b, nn.Linear) and b is not m.head:
                b.weight.zero_()
                if b.bias is not None:
                    b.bias.zero_()
    t = m.tokens(x)
    true(torch.allclose(t[0, 0], t[1, 0], atol=1e-5), 'Token 0 differs between images although all blocks are switched off, so it is not the class token.', 'index')

def hidden_it_learns():
    import lab
    x, y = lab.digits()
    m = _vit()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for i in range(130):
        j = torch.randint(0, 1500, (64,))
        loss = F.cross_entropy(m(x[j]), y[j])
        opt.zero_grad(); loss.backward(); opt.step()
    true(loss < 1.9, 'After 130 steps on the digits the loss is still %.2f. Guessing gives 2.30.' % loss, 'logic')

--- hints
- Start with the shapes: $8\times8$ pixels in patches of 2 are 16 tokens, plus the class token makes 17. The position table has 17 rows.
- `self.cls.expand(B, -1, -1)` repeats the token for each image without copying memory. Then `torch.cat([cls, t], dim=1)`.
- The block is your GPT block without `is_causal`. The head reads `tokens(x)[:, 0]`.

--- why
Attention has no idea that patch 5 lies under patch 1. Whatever the model knows about the plane is in `pos` and has to be learned. A CNN has that knowledge built in, and this is why ViTs need more data or stronger augmentation.

The class token is a question that belongs to no patch: "what is in the image?" Its query collects the evidence from all patches.

--- walkthrough
`tokens` is separate from `forward` because everything later (CLIP, detectors, vision-language models) wants the sequence and not the class scores. Pre-norm keeps the residual stream clean, so one final `LayerNorm` is needed before the head.

--- mistakes
- [mask] Copying `is_causal=True` from a language model. The class token at position 0 then sees nothing but itself.
- [shape] A position table of length $\ax{T}$ instead of $\ax{T}+1$.
- [logic] Adding positions before the class token is attached, so the table and the sequence no longer line up.

--- further
- Replace the class token by the mean over all patches and compare on the digits.
- Print the attention of the class token in the last layer for one digit with `lab.show`.

--- wrong mask
import torch
import torch.nn as nn
import torch.nn.functional as F
class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.n1, self.n2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.mlp = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C))
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.n2(x))
class ViT(nn.Module):
    def __init__(self, size, P, C_in, C, H, layers, V):
        super().__init__()
        T = (size // P) ** 2
        self.patch = nn.Conv2d(C_in, C, P, stride=P)
        self.cls = nn.Parameter(torch.randn(1, 1, C) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, T + 1, C) * 0.02)
        self.blocks = nn.Sequential(*[Block(C, H) for _ in range(layers)])
        self.norm = nn.LayerNorm(C)
        self.head = nn.Linear(C, V)
    def tokens(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], dim=1)
        return self.norm(self.blocks(t + self.pos))
    def forward(self, x):
        return self.head(self.tokens(x)[:, 0])

=== problem box-iou-matrix
title: How well do two boxes agree?
node: measure.vision
stage: component
load: 2/2
minutes: 10
tags: shape numerics math

--- brief
Boxes are rows $(x_1, y_1, x_2, y_2)$ with $x_1 \le x_2$ and $y_1 \le y_2$.

`box_iou(a, b)` takes `a` $(n, 4)$ and `b` $(m, 4)$ and returns the $(n, m)$ matrix of

$$\mathrm{IoU} = \frac{|A \cap B|}{|A \cup B|}$$

No loops. Boxes that do not touch score 0. Two boxes without area score 0, not `nan`.

--- goals
- Compare all pairs with broadcasting
- Handle the empty intersection

--- starter
import torch

def box_iou(a, b):
    raise NotImplementedError

--- solution
import torch

def box_iou(a, b):
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])       # (n, m, 2) inner left top
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])       # (n, m, 2) inner right bottom
    inter = (rb - lt).clamp(min=0).prod(-1)                  # (n, m)
    area = lambda z: (z[:, 2:] - z[:, :2]).prod(-1)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return inter / union.clamp(min=1e-9)

--- tests
def test_by_hand():
    a = torch.tensor([[0., 0., 4., 4.]])
    b = torch.tensor([[0., 0., 4., 4.], [2., 2., 6., 6.], [0., 0., 4., 2.]])
    close(box_iou(a, b), torch.tensor([[1., 4 / 28, .5]]), msg='identical, corner overlap, half')

def test_shape():
    a, b = torch.rand(3, 4), torch.rand(5, 4)
    a[:, 2:] += a[:, :2]; b[:, 2:] += b[:, :2]
    shape(box_iou(a, b), (3, 5), 'one row per box in a')

def test_far_apart():
    a, b = torch.tensor([[0., 0., 1., 1.]]), torch.tensor([[5., 5., 7., 7.]])
    got = box_iou(a, b)
    true(got is not None and float(got.abs().max()) == 0, 'These boxes do not touch. Two negative side lengths multiply to a positive area, so clamp each side at 0 first.', 'math')

def hidden_no_area():
    a = torch.tensor([[1., 1., 1., 1.]])
    close(box_iou(a, a), torch.zeros(1, 1), msg='a box without area')

def hidden_symmetric():
    a, b = torch.rand(6, 4), torch.rand(4, 4)
    a[:, 2:] += a[:, :2]; b[:, 2:] += b[:, :2]
    close(box_iou(a, b), box_iou(b, a).T, msg='iou(a, b) and iou(b, a) transposed')
    close(box_iou(a, b), ref.box_iou(a, b))

--- hints
- The intersection is itself a box. Its left edge is the larger of the two left edges. What about its right edge?
- `a[:, None, :2]` is `(n, 1, 2)` and `b[None, :, :2]` is `(1, m, 2)`. Their maximum is `(n, m, 2)`: every pair at once.
- `(rb - lt).clamp(min=0).prod(-1)`. Clamp before you multiply.

--- why
$|A \cup B| = |A| + |B| - |A \cap B|$, because the overlap is counted twice in the sum of the areas. IoU does not change when both boxes are scaled, so it judges small and large objects alike.

--- walkthrough
`None` inserts an axis of size 1, and broadcasting builds all $nm$ pairs without a copy of the boxes. Clamping the union protects the case 0/0.

--- mistakes
- [math] No clamp. Boxes that are apart in both directions get a **positive** fake overlap.
- [math] Dividing by the sum of the areas. That is half of Dice, not IoU.

--- further
- Boxes that do not touch all score 0, near or far, so IoU has no gradient there. GIoU subtracts the empty part of the smallest enclosing box. Add it.

--- wrong math
import torch
def box_iou(a, b):
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).prod(-1)
    area = lambda z: (z[:, 2:] - z[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None, :] - inter).clamp(min=1e-9)

=== problem greedy-nms
title: One object, one box
node: measure.vision
stage: scratch
load: 3/3
minutes: 15
tags: logic index

--- brief
A detector fires many times on the same object. Non-maximum suppression keeps the best box and removes its near copies.

`nms(boxes, scores, thr, labels=None)`

- `boxes` is $(n, 4)$ as $(x_1, y_1, x_2, y_2)$, `scores` is $(n,)$.
- Take the highest-scoring remaining box and keep it. Remove every remaining box whose IoU with it is **greater than** `thr`. Repeat.
- With `labels` $(n,)$, boxes suppress each other only within the same class.
- Return an int64 tensor with the indices of the kept boxes, highest score first.

`box_iou(a, b)` is given.

--- goals
- Write a greedy algorithm that shrinks a list of candidates
- Notice why this step is not differentiable

--- starter
import torch

def box_iou(a, b):
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda z: (z[:, 2:] - z[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter).clamp(min=1e-9)

def nms(boxes, scores, thr, labels=None):
    raise NotImplementedError

--- solution
import torch

def box_iou(a, b):
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda z: (z[:, 2:] - z[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter).clamp(min=1e-9)

def nms(boxes, scores, thr, labels=None):
    clash = box_iou(boxes, boxes) > thr                       # (n, n)
    if labels is not None:
        clash &= labels[:, None] == labels[None, :]
    left = scores.argsort(descending=True)                    # indices, best first
    keep = []
    while len(left):
        best = left[0]
        keep.append(int(best))
        left = left[1:]
        left = left[~clash[best, left]]
    return torch.tensor(keep, dtype=torch.long)

--- tests
_boxes = torch.tensor([[0., 0., 10., 10.], [1., 0., 11., 10.], [20., 20., 30., 30.], [0., 0., 10., 11.]])

def test_keeps_the_best_of_each_cluster():
    got = nms(_boxes, torch.tensor([.8, .9, .3, .7]), 0.5)
    eq(got.tolist(), [1, 2], 'kept boxes')

def test_all_apart():
    b = torch.tensor([[0., 0., 1., 1.], [2., 2., 3., 3.], [4., 4., 5., 5.]])
    eq(nms(b, torch.tensor([.1, .3, .2]), 0.5).tolist(), [1, 2, 0], 'order by score')

def hidden_removed_boxes_have_no_say():
    # a - b overlap, b - c overlap, a - c do not. a removes b, so c must survive.
    b = torch.tensor([[0., 0., 10., 1.], [4., 0., 14., 1.], [8., 0., 18., 1.]])
    eq(nms(b, torch.tensor([.9, .8, .7]), 0.3).tolist(), [0, 2], 'a chain of three boxes')

def hidden_classes():
    got = nms(_boxes, torch.tensor([.8, .9, .3, .7]), 0.5, torch.tensor([0, 1, 0, 1]))
    eq(got.tolist(), [1, 0, 2], 'boxes of different classes')

def hidden_empty():
    eq(nms(torch.zeros(0, 4), torch.zeros(0), 0.5).tolist(), [], 'no boxes at all')

--- hints
- Keep a list of candidate **indices**, sorted by score. Each round takes the first and filters the rest.
- `left = left[1:]`, then drop those that clash with `best`. A box that has been removed must never remove others.
- Compute the whole IoU matrix once. In the loop: `left = left[~clash[best, left]]`. For classes, require equal labels in `clash`.

--- why
It is greedy: each decision depends on earlier ones, so you cannot simply drop every box that overlaps a better one. In a chain $a$-$b$-$c$, box $c$ survives because its only better neighbour $b$ is already gone.

--- walkthrough
The loop runs once per **kept** box, which is few. Masking `left` by the clash row of the best box removes all of its copies in one operation. The `argsort` is the only place where scores matter.

--- mistakes
- [logic] Removing every box with a better overlapping neighbour, whether that neighbour survived or not.
- [index] Returning positions in the sorted order instead of indices into `boxes`.

--- faster
Offset the boxes of each class by a large constant times the label. Then one class-agnostic call handles all classes, which is what torchvision's `batched_nms` does.

--- further
- DETR trains with one-to-one matching, so it needs no NMS. What has to be true of its outputs?
- Two people hug. What does NMS do to the second person?

--- wrong logic
import torch
def box_iou(a, b):
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda z: (z[:, 2:] - z[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter).clamp(min=1e-9)
def nms(boxes, scores, thr, labels=None):
    clash = box_iou(boxes, boxes) > thr
    if labels is not None:
        clash &= labels[:, None] == labels[None, :]
    order = scores.argsort(descending=True)
    clash = clash[order][:, order].triu(1)
    return order[~clash.any(0)]

=== problem soft-dice
title: Dice, for objects that are three percent of the image
node: measure.vision
also: surprise.torch
stage: torch
load: 2/2
minutes: 12
tags: shape numerics math

--- brief
Two functions for binary segmentation. `logits` and `target` are $(\ax{B}, 1, h, w)$. `target` contains 0 and 1 as floats.

- `dice_score(logits, target)`: threshold the **probability** at 0.5 and return the hard Dice of each image, shape $(\ax{B},)$.

$$\mathrm{Dice} = \frac{2\,|P \cap G|}{|P| + |G|}$$

If prediction and target are both empty, the score is 1.

- `dice_loss(logits, target, smooth=1.0)`: use probabilities instead of the hard mask, per image, and average over the batch.

$$L = 1 - \frac{2\sum p\,g + s}{\sum p + \sum g + s}$$

--- goals
- Tell the metric (hard) from the loss (soft)
- Reduce over the right axes

--- starter
import torch

def dice_score(logits, target):
    raise NotImplementedError

def dice_loss(logits, target, smooth=1.0):
    raise NotImplementedError

--- solution
import torch

def dice_score(logits, target):
    p = (logits > 0).float().flatten(1)              # probability > 0.5 means logit > 0
    g = target.flatten(1)
    total = p.sum(1) + g.sum(1)
    dice = 2 * (p * g).sum(1) / total.clamp(min=1)
    return torch.where(total == 0, torch.ones_like(dice), dice)

def dice_loss(logits, target, smooth=1.0):
    p, g = logits.sigmoid().flatten(1), target.flatten(1)
    dice = (2 * (p * g).sum(1) + smooth) / (p.sum(1) + g.sum(1) + smooth)
    return 1 - dice.mean()

--- tests
def test_score_by_hand():
    logits = torch.tensor([[2., 2.], [-2., -2.]]).view(1, 1, 2, 2)
    target = torch.tensor([[1., 0.], [1., 0.]]).view(1, 1, 2, 2)
    close(dice_score(logits, target), torch.tensor([.5]), msg='one pixel in common, two in each mask')

def test_threshold_is_on_the_probability():
    logits, target = torch.full((1, 1, 2, 2), 0.3), torch.ones(1, 1, 2, 2)
    close(dice_score(logits, target), torch.ones(1), msg='logit 0.3 is probability 0.57')

def test_loss_range():
    target = (torch.rand(2, 1, 8, 8) > .7).float()
    good = dice_loss((target * 2 - 1) * 20, target)
    bad = dice_loss((1 - target * 2) * 20, target)
    true(good < 0.01, 'A perfect mask has loss %.3f. It should be near 0.' % good, 'math')
    true(bad > 0.8, 'An inverted mask has loss %.3f. It should be near 1.' % bad, 'math')

def hidden_empty_masks():
    z = torch.zeros(2, 1, 4, 4)
    close(dice_score(z - 5, z), torch.ones(2), msg='nothing predicted, nothing there')

def hidden_per_image():
    logits, target = torch.randn(3, 1, 6, 6), (torch.rand(3, 1, 6, 6) > .5).float()
    target[0] = 0
    close(dice_score(logits, target), ref.dice_score(logits, target), msg='score per image')
    close(dice_loss(logits, target), ref.dice_loss(logits, target), msg='loss')

def hidden_gradient():
    logits = torch.randn(2, 1, 4, 4, requires_grad=True)
    dice_loss(logits, torch.ones(2, 1, 4, 4)).backward()
    true(logits.grad is not None and logits.grad.abs().sum() > 0, 'No gradient. A threshold is flat almost everywhere, so the loss must use probabilities.', 'grad')

--- hints
- `flatten(1)` keeps the batch axis and merges the rest. Then sum over axis 1.
- $\sigma(z) > 0.5$ exactly when $z > 0$. You do not need the sigmoid for the hard mask.
- Use `torch.where(total == 0, ones, dice)` for the empty case, and clamp the denominator so that no `nan` is ever produced.

--- why
Background pixels do not appear in Dice at all: true negatives are in neither sum. That is why it does not get swamped when 97% of the image is background, while pixel accuracy does.

Dice and IoU rank single masks identically: $D = 2J/(1+J)$.

--- walkthrough
Summing per image first, then averaging, gives every image the same weight. Pooling all pixels of the batch would let one large object dominate. `smooth` keeps the loss finite and gives a small gradient when the target is empty.

--- mistakes
- [grad] Thresholding inside the loss.
- [math] Forgetting the factor 2, so a perfect mask scores 0.5.
- [math] Thresholding the logit at 0.5.

--- further
- Train with cross-entropy plus Dice. The first gives smooth gradients early, the second fixes the imbalance.

--- wrong grad
import torch
def dice_score(logits, target):
    p, g = (logits > 0).float().flatten(1), target.flatten(1)
    total = p.sum(1) + g.sum(1)
    return torch.where(total == 0, torch.ones_like(total), 2 * (p * g).sum(1) / total.clamp(min=1))
def dice_loss(logits, target, smooth=1.0):
    p, g = (logits > 0).float().flatten(1).requires_grad_(), target.flatten(1)
    return 1 - ((2 * (p * g).sum(1) + smooth) / (p.sum(1) + g.sum(1) + smooth)).mean()

=== problem average-precision
title: What does the AP of a detector mean?
node: measure.vision
also: hold.nets
stage: blind
load: 4/3
minutes: 22
tags: logic index math

--- brief
Compute the average precision of one class at one IoU threshold.

`average_precision(scores, image, iou, n_gt, thr=0.5)`

- `scores` $(n,)$: confidence of each detection, over all images.
- `image` $(n,)$: the image each detection belongs to.
- `iou`: a list of `n` 1-D tensors. `iou[i]` holds the IoU of detection `i` with every true box of its image, possibly none.
- `n_gt`: total number of true boxes.

Visit detections from the highest score down. A detection is a **true positive** if its best-overlapping true box has IoU at least `thr` and has not been claimed before. Otherwise it is a false positive. Then

$$P_k = \frac{TP_k}{k}, \qquad R_k = \frac{TP_k}{n_{gt}}$$

Replace each $P_k$ by the largest precision at rank $k$ or later. Return the area $\sum_k (R_k - R_{k-1})\,P_k$ as a float. No detections: return 0.0.

--- goals
- Build a metric from its definition and test it on tiny cases
- Understand which mistakes AP punishes and which it ignores

--- starter
import torch

def average_precision(scores, image, iou, n_gt, thr=0.5):
    raise NotImplementedError

--- solution
import torch

def average_precision(scores, image, iou, n_gt, thr=0.5):
    if len(scores) == 0:
        return 0.0
    claimed, hit = set(), []
    for i in scores.argsort(descending=True).tolist():
        ok = False
        if len(iou[i]):
            best = int(iou[i].argmax())
            key = (int(image[i]), best)
            if iou[i][best] >= thr and key not in claimed:
                claimed.add(key)
                ok = True
        hit.append(float(ok))
    tp = torch.tensor(hit).cumsum(0)
    precision = tp / torch.arange(1, len(hit) + 1)
    recall = tp / n_gt
    precision = precision.flip(0).cummax(0).values.flip(0)       # best precision from here on
    step = recall - torch.cat([torch.zeros(1), recall[:-1]])
    return float((step * precision).sum())

--- tests
def test_perfect():
    got = average_precision(torch.tensor([.9, .8]), torch.tensor([0, 0]),
                            [torch.tensor([.9, 0.]), torch.tensor([.1, .7])], 2)
    close(got, 1.0, msg='both objects found, nothing else')

def test_one_mistake_in_the_middle():
    got = average_precision(torch.tensor([.9, .8, .7]), torch.tensor([0, 0, 0]),
                            [torch.tensor([.9, 0.]), torch.tensor([.1, .2]), torch.tensor([0., .8])], 2)
    close(got, 0.5 * 1 + 0.5 * 2 / 3, msg='hit, miss, hit')

def test_duplicates_are_mistakes():
    got = average_precision(torch.tensor([.9, .8, .7]), torch.tensor([0, 0, 0]),
                            [torch.tensor([.9, 0.]), torch.tensor([.8, 0.]), torch.tensor([0., .8])], 2)
    close(got, 0.5 + 0.5 * 2 / 3, msg='the second box claims an object that is already taken')

def hidden_same_index_in_two_images():
    got = average_precision(torch.tensor([.9, .8]), torch.tensor([0, 1]), [torch.tensor([.9]), torch.tensor([.9])], 2)
    close(got, 1.0, msg='box 0 of image 0 and box 0 of image 1 are different objects')

def hidden_low_confidence_noise_is_free():
    s = torch.cat([torch.tensor([.9]), torch.linspace(.3, .1, 50)])
    got = average_precision(s, torch.zeros(51).long(), [torch.tensor([.9])] + [torch.tensor([.0])] * 50, 1)
    close(got, 1.0, msg='false boxes ranked after the last hit')

def hidden_missed_objects():
    close(average_precision(torch.tensor([.5]), torch.tensor([0]), [torch.tensor([.6])], 4), 0.25, msg='one of four found')
    close(average_precision(torch.zeros(0), torch.zeros(0), [], 3), 0.0, msg='no detections')
    close(average_precision(torch.tensor([.5]), torch.tensor([0]), [torch.zeros(0)], 1), 0.0, msg='an image without true boxes')

def hidden_envelope():
    got = average_precision(torch.tensor([.9, .8, .7]), torch.tensor([0, 0, 0]),
                            [torch.tensor([0., 0.]), torch.tensor([.9, 0.]), torch.tensor([0., .9])], 2)
    close(got, 2 / 3, msg='miss, hit, hit')

--- hints
- Split the job: a loop that turns ranked detections into a list of 1 and 0, then pure tensor code from that list to one number.
- A true box is identified by the pair (image, index). Keep the claimed ones in a set.
- The envelope runs from the right: `precision.flip(0).cummax(0).values.flip(0)`.

--- why
The envelope asks: "if I accept any threshold that gives at least this recall, how precise can I be?" AP is then the mean of that precision over all recall levels. Only the **ranking** matters. Doubling every score changes nothing.

mAP averages AP over classes, and COCO also averages over the IoU thresholds 0.50, 0.55, up to 0.95.

--- walkthrough
Recall rises only at hits, so `step` is $1/n_{gt}$ at hits and 0 elsewhere. The sum therefore adds the envelope precision at each hit. Objects that are never found add nothing, although they stay in the denominator.

--- mistakes
- [logic] Counting several detections of the same object as hits.
- [index] Remembering the box index but not the image.
- [math] Dividing by the number of hits instead of `n_gt`. A detector that finds one object in a hundred would look perfect.

--- further
- AP does not punish a flood of low-confidence boxes. Which metric would, if you ship the detector with one fixed threshold?

--- wrong logic
import torch
def average_precision(scores, image, iou, n_gt, thr=0.5):
    if len(scores) == 0:
        return 0.0
    order = scores.argsort(descending=True).tolist()
    tp = torch.tensor([float(len(iou[i]) > 0 and iou[i].max() >= thr) for i in order]).cumsum(0)
    precision = tp / torch.arange(1, len(order) + 1)
    recall = tp / n_gt
    precision = precision.flip(0).cummax(0).values.flip(0)
    return float(((recall - torch.cat([torch.zeros(1), recall[:-1]])) * precision).sum())
