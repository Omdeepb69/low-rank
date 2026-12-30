=== session borrow-and-invent
title: Too few labels: borrow features, invent images
teaches: embed.vision hold.vision
minutes: 24
hook: Real projects start with a few hundred labels, not a million. Two habits make up most of the difference.

--- predict
q: You have a network trained on a million photos and 50 labelled X-rays in two classes. What do you train **first**?
- [ ] A new network from scratch, X-rays are not photos :: The first layers detect edges, blobs and textures. X-rays contain those too, and 50 images cannot teach them again. | concept
- [x] Only a new last layer on the frozen features :: The cheapest experiment comes first. It takes minutes, can hardly overfit, and gives you a baseline that everything else has to beat.
- [ ] All layers with a large learning rate :: The random new head sends large, meaningless gradients into good features and damages them within a few steps. | concept

--- text
Features go from general to specific. Early layers find edges and colours, which every image task needs. Late layers find dog faces, which yours may not need. So the closer your data is to the source, and the fewer labels you have, the more you keep frozen.

Three settings, from careful to bold: **new head only**, then **everything with a small learning rate**, then **from scratch**.

--- code title="Learn digits 5 to 9 from a network that knows 0 to 4"
import copy, torch, torch.nn as nn, torch.nn.functional as F, lab
torch.manual_seed(0)
x, y = lab.digits(); xt, yt = lab.digits('test')
old, newt = y < 5, yt >= 5

def cnn():
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                         nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(128, 10))

def fit(net, x, y, params, steps, lr=3e-3):
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        j = torch.randint(0, len(x), (32,))
        loss = F.cross_entropy(net(x[j]), y[j])
        opt.zero_grad(); loss.backward(); opt.step()

acc = lambda net: (net(xt[newt]).argmax(1) == yt[newt]).float().mean().item()
source = cnn(); fit(source, x[old], y[old], source.parameters(), 250)

print('labels per class   from scratch   new head only   fine-tune all')
for n in (2, 10, 60):
    score = torch.zeros(3)
    for seed in range(2):
        torch.manual_seed(seed)
        few = torch.cat([(y == c).nonzero()[:, 0][torch.randperm(140)[:n]] for c in range(5, 10)])
        fresh, head, full = cnn(), copy.deepcopy(source), copy.deepcopy(source)
        head[-1], full[-1] = nn.Linear(128, 10), nn.Linear(128, 10)
        fit(fresh, x[few], y[few], fresh.parameters(), 60)
        fit(head, x[few], y[few], head[-1].parameters(), 60)
        fit(full, x[few], y[few], [{'params': full[:-1].parameters(), 'lr': 1e-3}, {'params': full[-1].parameters()}], 60)
        score += torch.tensor([acc(fresh), acc(head), acc(full)]) / 2
    print(f'{n:>10}' + ''.join(f'{s:>16.2f}' for s in score))

--- reflect
q: Compare the columns. When does fine-tuning everything pay, and what do you notice about the head-only column?
model: Fine-tuning everything is best or tied in every row, because the features may adapt a little, with a learning rate three times smaller than the head's. The head alone is competitive with very few labels although it trains only 1290 numbers, and it stops improving first: it can only recombine what the frozen features offer. With 60 labels per class even training from scratch has caught up with it. Two random seeds are few, so differences of a few points mean nothing.

--- fill
q: Fine-tune with a slow body and a fast head. Fill the two gaps.
why: The new head is random and needs large steps. The body is already good and needs only a nudge. A factor of 3 to 100 between the two is common.
import torch, torch.nn as nn
body = nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU())   # imagine it is pretrained
head = nn.Linear(32, 5)
opt = torch.optim.AdamW([
    {'params': body.[[parameters()]], 'lr': 1e-5},
    {'params': head.parameters(), '[[lr]]': 1e-3},
], weight_decay=0.01)
print([g['lr'] for g in opt.param_groups])

--- predict
q: You set `requires_grad_(False)` for the whole pretrained body, which contains batch norm, and call `model.train()`. What still changes in the body?
- [ ] Nothing :: Parameters are safe. But batch norm keeps something that is not a parameter. | concept
- [ ] The convolution weights, by weight decay :: Not if they are left out of the optimiser, or have no gradient. PyTorch's optimisers skip parameters whose `.grad` is `None`. | concept
- [x] The running averages of batch norm :: They are buffers, written in every forward pass in training mode. Put the frozen body into `eval()` mode, and make sure `model.train()` does not switch it back.

--- predict node="hold.vision"
q: Now invent images. You flip, shift and rotate training pictures of **handwritten digits**. Which change breaks the training set?
- [ ] Shifting by one pixel :: A shifted 3 is still a 3. This change is safe. | concept
- [ ] Making the strokes slightly darker :: The digit stays the same. Safe. | concept
- [x] Turning by 180 degrees :: A 6 becomes a 9 and keeps the label 6. You would be teaching a lie. For satellite images the same change is perfectly fine.

--- text
So an augmentation is a **claim about the world**: "this change does not alter the label". You use what you know about the task to create data. If the claim is true, the network learns to ignore the change. If it is false, you are adding noise to the labels.

--- code title="True and false claims, tested on 100 images"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); xt, yt = lab.digits('test')
x, y = x[:100], y[:100]                                   # only 100 labelled images

def shift(x):                                             # move by at most one pixel
    dy, dx = torch.randint(-1, 2, (2,)).tolist()
    return F.pad(x, (1, 1, 1, 1))[:, :, 1 + dy:9 + dy, 1 + dx:9 + dx]
ways = {'nothing': lambda x: x,
        'shift': shift,
        'mirror': lambda x: x.flip(-1) if torch.rand(1) < .5 else x,
        'upside down': lambda x: x.flip(-1).flip(-2) if torch.rand(1) < .5 else x}

for name, change in ways.items():
    scores = []
    for seed in range(3):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(512, 10))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        for _ in range(250):
            j = torch.randint(0, 100, (32,))
            loss = F.cross_entropy(net(change(x[j])), y[j])
            opt.zero_grad(); loss.backward(); opt.step()
        scores.append((net(xt).argmax(1) == yt).float().mean())
    s = torch.stack(scores)
    print(f'{name:<12} test accuracy {s.mean():.3f}  +- {s.std():.3f}')

--- predict node="hold.vision"
q: **Mixup** goes further. It averages two images, 70% cat and 30% dog. What should the label be?
- [ ] Cat, because it dominates :: Then 71% and 100% cat would get the same answer, and the network is not told about the dog at all. | concept
- [x] 0.7 for cat and 0.3 for dog :: The label is blended like the pixels. Between two training images the network is asked to change its mind gradually, which prevents overconfident borders.
- [ ] A new class "mixed" :: That class does not exist at test time. | concept

--- number node="hold.vision"
q: For that image the network says $p(\text{cat}) = 0.6$ and $p(\text{dog}) = 0.3$. What is the cross-entropy against the blended label, in nats?
answer: 0.7188
tol: 0.01
why: $-(0.7\log 0.6 + 0.3\log 0.3) = 0.358 + 0.361 = 0.719$. Every class counts with its share of the label.

--- problem mixup

--- problem frozen-backbone

=== session patches-to-tokens
title: An image is worth 196 words
teaches: view.vision lookup.vision
minutes: 24
hook: You already own a transformer. To give it eyes you need one reshape and one table of positions.

--- number
q: A $224\times224$ image is cut into patches of $16\times16$ pixels. Each patch becomes one token. How long is the sequence?
answer: 196
why: $224/16 = 14$ patches per side, $14^2 = 196$. If every pixel were a token there would be 50 176, and attention would need 2.5 billion scores in every head of every layer.

--- shapes
q: Cut a batch of images into $8\times8$ patches. First split two axes, then bring the pieces together.
why: The sentence behind the permute is the target order: batch, patch row, patch column, channel, row inside, column inside.
x = torch.randn(2, 3, 32, 32)
a = x.view(2, 3, 4, 8, 4, 8) -> 2, 3, 4, 8, 4, 8
b = a.permute(0, 2, 4, 1, 3, 5) -> 2, 4, 4, 3, 8, 8
t = b.reshape(2, 16, 192) -> 2, 16, 192

--- predict
q: `x.view(2, 16, 192)` gives the same shape in a single step. What would be in token 0?
- [ ] The first patch, all three channels :: That is what you want. Memory runs along the rows of a single channel, so you do not get it. | view
- [x] The first six pixel rows of the red channel :: 192 numbers in memory order are $6\times32$ values of channel 0. The code runs, and the loss even falls a little.
- [ ] An error is raised :: `view` only checks the number of elements: $2\cdot3\cdot32\cdot32 = 2\cdot16\cdot192$. | view

--- code title="A strided convolution does both jobs"
import torch, torch.nn as nn
torch.manual_seed(0)
P, C = 8, 64
conv = nn.Conv2d(3, C, kernel_size=P, stride=P)            # one window per patch, no overlap
x = torch.randn(2, 3, 32, 32)

by_conv = conv(x).flatten(2).transpose(1, 2)               # (B, T, C)

patches = x.view(2, 3, 4, P, 4, P).permute(0, 2, 4, 1, 3, 5).reshape(2, 16, -1)
by_matmul = patches @ conv.weight.view(C, -1).T + conv.bias
print(by_conv.shape, torch.allclose(by_conv, by_matmul, atol=1e-5))

--- text
From here on it is the transformer you know. Three differences to GPT:

- **No causal mask.** An image has no future, so every patch may look at every other patch.
- **Learned positions**, one vector for each place in the grid.
- **One answer for the whole image.** Read it from an extra class token, or from the mean over all patches.

--- predict node="lookup.vision"
q: You forget the position table and read the answer from the mean over patches. Then you shuffle the 16 patches of a test image at random. What happens to the prediction?
- [ ] It becomes random :: For that the model would have to notice the shuffle. Without positions it cannot. | concept
- [ ] It changes a little :: It is exactly the same, up to rounding. | concept
- [x] It does not change at all :: Attention treats its input as a **set**. Order exists only if you write it into the numbers.

--- code title="Check the claim about the set" node="lookup.vision"
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
C, T = 32, 16
qkv, mlp = nn.Linear(C, 3 * C), nn.Sequential(nn.Linear(C, 64), nn.GELU(), nn.Linear(64, C))
pos = torch.randn(1, T, C)

def answer(t):
    q, k, v = qkv(t).chunk(3, -1)
    t = t + F.scaled_dot_product_attention(q, k, v)
    return (t + mlp(t)).mean(1)

t, mixed = torch.randn(1, T, C), torch.randperm(T)
print('without positions, largest change:', f'{(answer(t) - answer(t[:, mixed])).abs().max():.6f}')
print('with positions,    largest change:', f'{(answer(t + pos) - answer(t[:, mixed] + pos)).abs().max():.6f}')

--- predict node="lookup.vision"
q: A CNN knows from birth that neighbouring pixels belong together. A ViT must learn it from data. Which one do you expect to win with 100 training images, and with a hundred million?
- [ ] The ViT both times, attention is more flexible :: Flexibility costs data. With 100 images there is nothing from which to learn what "neighbour" means. | concept
- [x] The CNN with 100, the ViT with a hundred million :: A built-in assumption helps while data is scarce, and limits you when there is plenty. This trade is the main result of the ViT paper.
- [ ] The CNN both times :: In the paper large ViTs overtook ResNets after pretraining on 300 million images. | concept

--- code title="Two models of equal size, few and more images" node="lookup.vision"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); xt, yt = lab.digits('test')

class ViT(nn.Module):
    def __init__(self, C=32):
        super().__init__()
        self.patch = nn.Conv2d(1, C, 2, stride=2)
        self.pos = nn.Parameter(torch.randn(16, 1, C) * .02)
        self.blocks = nn.Sequential(*[nn.TransformerEncoderLayer(C, 4, 4 * C, 0.0) for _ in range(2)])
        self.head = nn.Linear(C, 10)
    def forward(self, x):
        t = self.patch(x).flatten(2).permute(2, 0, 1)          # this layer wants (T, B, C)
        return self.head(self.blocks(t + self.pos).mean(0))

def cnn():
    return nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(),
                         nn.Conv2d(32, 48, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, 10))

for name, make in (('CNN', cnn), ('ViT', ViT)):
    acc = []
    for n in (100, 1500):
        torch.manual_seed(0)
        net = make()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
        for _ in range(200):
            j = torch.randint(0, n, (64,))
            loss = F.cross_entropy(net(x[j]), y[j])
            opt.zero_grad(); loss.backward(); opt.step()
        acc.append((net(xt).argmax(1) == yt).float().mean().item())
    print(f'{name} {sum(p.numel() for p in net.parameters())} weights   100 images: {acc[0]:.2f}   1500 images: {acc[1]:.2f}')

--- reflect node="lookup.vision"
q: What does this experiment support, and how much would you bet on the order of the two at 1500 images?
model: With 100 images the CNN is far ahead. With fifteen times more data the ViT has caught up. That is the direction the claim predicts, at a very small scale. I would not bet on the order at 1500: repeat it with other seeds and sometimes one is in front, sometimes the other. Both models also share one learning rate and a short training run, which may suit one better than the other.

--- problem patchify-roundtrip

--- problem tiny-vit

=== session boxes-and-masks
title: Where is it, and how right is almost right?
teaches: measure.vision
minutes: 22
hook: "Is there a dog?" has a yes or no answer. "Where is the dog?" needs a ruler, and the ruler decides what you optimise.

--- predict
q: A detector draws a box that contains the whole dog, but is twice as large as it should be. Did it find the dog?
- [ ] Yes, the dog is inside :: Then a box around the whole image would always be right. | concept
- [ ] No, the box is wrong :: Then every box that is one pixel off would be wrong too. | concept
- [x] It depends on how much overlap you ask for :: Exactly, so make the overlap a number. This one is called intersection over union, and here it is 0.5.

--- number
q: Box A has corners $(0, 0)$ and $(4, 4)$. Box B has corners $(2, 2)$ and $(6, 6)$. What is $|A\cap B| / |A\cup B|$?
answer: 4 / 28
tol: 0.002
why: The overlap is $2\times2 = 4$. The union is $16 + 16 - 4 = 28$, since the overlap would otherwise be counted twice. The IoU is 0.143. Overlap by half in each direction feels like a lot, and scores very little.

--- bug
q: This IoU is right for boxes that overlap. For these two, which are far apart, it reports a positive number. Tap the line.
fix: wh = (rb - lt).clamp(min=0)
why: Far apart, both sides of the "overlap" are negative, here $-3$ and $-3$, and their product is $+9$. Clamp each side at zero **before** multiplying.
tag: math
import torch
a, b = torch.tensor([0., 0., 1., 1.]), torch.tensor([4., 4., 6., 6.])
lt, rb = torch.maximum(a[:2], b[:2]), torch.minimum(a[2:], b[2:])
wh = rb - lt  #!
inter = wh.prod()
union = 1. + 4. - inter
print('IoU', (inter / union).item())

--- text
A detector outputs hundreds of boxes per image, many of them on the same object. **Non-maximum suppression** cleans up: keep the box with the highest score, delete all boxes that overlap it strongly, repeat with what is left.

**Segmentation** answers for every pixel instead: logits of shape $(\ax{B}, \ax{V}, h, w)$, one class decision per position.

--- shapes
q: Shapes for a segmentation network with 5 classes. The loss wants the classes on axis 1.
why: A segmentation head is a $1\times1$ convolution, a classifier applied at every pixel. `cross_entropy` accepts extra axes behind the class axis, and the targets are one integer per pixel.
features = torch.randn(2, 64, 32, 32)
logits = nn.Conv2d(64, 5, 1)(features) -> 2, 5, 32, 32
pred = logits.argmax(1) -> 2, 32, 32
loss = F.cross_entropy(logits, torch.zeros(2, 32, 32).long(), reduction='none') -> 2, 32, 32

--- predict
q: A tumour covers 3% of the pixels. Model A marks nothing at all, ever. What is its pixel accuracy?
- [ ] 0%, it finds nothing :: Accuracy counts correct pixels, and most pixels are background. | concept
- [ ] 50% :: That would be guessing between two equally common classes. | math
- [x] 97% :: And it is useless. When classes are unbalanced, use a measure that ignores correct background, such as IoU or Dice.

--- code title="Three rulers for two models"
import torch
torch.manual_seed(0)
truth = torch.zeros(64, 64).bool(); truth[20:31, 20:31] = True         # 121 of 4096 pixels
nothing = torch.zeros_like(truth)
rough = torch.zeros_like(truth); rough[18:32, 19:33] = True            # finds it, a bit too large

for name, p in (('marks nothing', nothing), ('a rough blob', rough)):
    both, either = (p & truth).sum().item(), (p | truth).sum().item()
    acc = (p == truth).float().mean().item()
    dice = 2 * both / (p.sum() + truth.sum()).item()
    print(f'{name:<14} accuracy {acc:.3f}   IoU {both / either:.3f}   Dice {dice:.3f}')

--- reflect
q: How far apart are the two models on each ruler? Which one would you put in a report about tumours?
model: Accuracy puts them within one or two points of each other, which hides that one of them is worthless. IoU and Dice give 0 to the empty mask and a clear score to the rough one. I would report Dice or IoU per patient, and next to it how many tumours were missed completely, because an average can hide those.

--- text
**Average precision** judges a detector over all confidence thresholds. Sort the detections by score and walk down the list. A detection is a hit if its IoU with a free true box is at least 0.5. After each one, note

- **precision**: the share of hits among the detections so far,
- **recall**: the share of true objects found so far.

AP is the area under precision against recall. **mAP** averages it over the classes.

--- number
q: There are 2 dogs in total. The detections, best first, are: hit, miss, hit. What is the AP?
answer: 0.8333
tol: 0.005
why: The first hit brings recall from 0 to 0.5 at precision 1. The second brings it from 0.5 to 1 at precision $2/3$. The area is $0.5\cdot1 + 0.5\cdot\frac23 = 0.833$.

--- predict
q: After the last hit you append 100 more false boxes with tiny scores. What happens to the AP?
- [x] Nothing :: Recall does not grow any more, so the new boxes add no area. AP judges the **ranking**. In a product with one fixed threshold those boxes would hurt a lot.
- [ ] It falls to almost zero :: Precision at the end of the list does fall. But the area is only collected where recall rises. | concept
- [ ] It falls slightly :: A false box **between** hits costs something. Behind the last hit it is free. | concept

--- problem box-iou-matrix

--- problem greedy-nms

--- problem average-precision
