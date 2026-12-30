=== paper paper-resnet
title: Deep Residual Learning for Image Recognition
authors: He, Zhang, Ren, Sun
year: 2015
url: https://arxiv.org/abs/1512.03385
teaches: skip.vision compose.vision
minutes: 45
hook: Everybody knew that deeper is better. Then a deeper network turned out worse, on the data it was trained on. The paper takes this seriously.

--- predict
q: First pass. You know the observation: on CIFAR-10 a plain 56-layer network has a higher **training** error than a 20-layer one. Which argument makes this a puzzle and not just a disappointment?
- [ ] Deeper networks need more memory :: True and beside the point. Memory does not raise the training error. | concept
- [x] The deep network could copy the shallow one and set the other layers to the identity :: So a solution that is at least as good exists **by construction**. The optimiser cannot find it. The problem lies in the search, not in the model.
- [ ] Deeper networks overfit :: Then the training error would be lower, not higher. | concept

--- text
**Contribution in one line.** Let a stack of layers learn the *change* $F(x) = H(x) - x$ instead of the wanted function $H(x)$, and add $x$ back with a connection that costs nothing.

**Known before:** highway networks used gated shortcuts, like an LSTM. Batch norm had already tamed the size of the signals.

**New here:** the shortcut has no gate and no parameters. It is always open.

--- predict
q: The authors check that vanishing gradients do **not** explain the failure of the plain network. How can they know?
- [ ] They used ReLU, so gradients cannot vanish :: ReLU helps and guarantees nothing. | concept
- [x] The networks use batch norm, and they measured healthy gradients :: So the usual suspect has an alibi. The paper leaves the cause open and suspects very slow convergence. Note this habit: exclude the obvious explanation by measuring.
- [ ] They did not check, they assumed it :: Read section 4.1. The check is there. | concept

--- text
The equation, with axes:

$$y = F(x, \{W_i\}) + W_s\,x$$

$x$ is $(\ax{B}, C_{in}, h, w)$ and $F(x)$ is $(\ax{B}, C_{out}, h', w')$. The addition is elementwise, so both must agree. $W_s$ is the identity whenever they do. Otherwise it is a $1\times1$ convolution with stride, which the paper calls option B.

--- number
q: The CIFAR networks have a stem, then three stages with $2n$ convolutions each, then one linear layer. For $n = 9$, how many layers with weights are there?
answer: 56
why: $6n + 2 = 56$. In papers "layers" means weight layers on the main road. Norms, pooling and the $1\times1$ shortcuts do not count. Check such formulas before you build.

--- problem basic-block

--- text
**Reproduce the claim in miniature.** The full experiment takes hours on a GPU. The claim itself is about *directions*: plain networks get **worse** with depth on the training set, residual ones do not. That can be tested with narrow networks on $8\times8$ digits. Commit to a guess: how will the training loss of the four networks be ordered?

--- code title="Degradation, reproduced"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); xt, yt = lab.digits('test')

class Net(nn.Module):
    def __init__(self, blocks, kind, C=12):
        super().__init__()
        self.kind = kind
        self.stem = nn.Sequential(nn.Conv2d(1, C, 3, padding=1, bias=False), nn.BatchNorm2d(C), nn.ReLU())
        self.body = nn.ModuleList([nn.Sequential(
            nn.Conv2d(C, C, 3, padding=1, bias=False), nn.BatchNorm2d(C), nn.ReLU(),
            nn.Conv2d(C, C, 3, padding=1, bias=False), nn.BatchNorm2d(C)) for _ in range(blocks)])
        self.head = nn.Linear(C, 10)
    def forward(self, x):
        x = self.stem(x)
        for b in self.body:
            x = F.relu(b(x) if self.kind == 'plain' else x + b(x))
        return self.head(x.mean((2, 3)))

for layers in (6, 20):
    for kind in ('plain', 'residual'):
        torch.manual_seed(0)
        net, seen = Net((layers - 2) // 2, kind), []
        opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
        for step in range(90):
            if step == 65:                                   # the paper also divides the rate by 10
                opt.param_groups[0]['lr'] = 0.01
            j = torch.randint(0, 1500, (48,))
            loss = F.cross_entropy(net(x[j]), y[j])
            opt.zero_grad(); loss.backward(); opt.step()
            seen.append(loss.item())
        net.eval()
        with torch.no_grad():
            acc = (net(xt).argmax(1) == yt).float().mean().item()
        print(f'{layers:>3} layers  {kind:<10} training loss {sum(seen[-20:]) / 20:.2f}   test accuracy {acc:.2f}')

--- reflect
q: Compare with the claim. What does the table support, and which objection would a careful reviewer raise?
model: The plain network with 20 layers has a much higher training loss than the one with 6, although it contains the shallow one as a special case. The residual networks do not show this. That supports the claim, and since it is the training loss, overfitting is excluded. A reviewer would say: there is one seed, and one learning rate for all four. The deep plain network might simply need a smaller rate or more steps. The paper answers this with long schedules, and the gap remained.

--- predict
q: Your own ResNet-56 on CIFAR-10 stays two points below the paper. What do you compare first?
- [ ] Other seeds :: The spread between seeds is a few tenths of a point here. Two points are systematic. | concept
- [x] The recipe: augmentation, weight decay, the learning-rate drops, the number of steps :: Most gaps in vision come from the recipe. The paper pads by 4 pixels, crops at random, flips, uses weight decay 0.0001 and divides the rate by 10 twice.
- [ ] A wider network :: This would hide the gap without explaining it, and you would no longer be reproducing the paper. | concept

--- predict
q: The paper also trains a network with 1202 layers. It reaches a training error near zero, and a **test** error worse than that of the 110-layer network. What does that say about residual connections?
- [ ] They stop working beyond 1000 layers :: The training error is near zero. The optimisation works perfectly. | concept
- [x] They solved the optimisation problem, and ordinary overfitting is what remains :: 19 million weights for 50 000 small images. Two different diseases, told apart by the training error.
- [ ] The test set is too small :: The difference is larger than its noise. | concept

--- problem convnext-block

--- reflect
q: Name one limit of the paper's explanation, and an experiment that fits into an afternoon.
model: The paper shows that residual blocks train better, but not why. Later work points at a smoother loss surface and at signals whose size stays under control. A test: scale each branch by a factor alpha between 0 and 1, train at fixed depth, and plot the training loss against alpha and learning rate. If the benefit is about signal size, small alphas should allow larger learning rates, even without batch norm.

=== paper paper-vit
title: An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
authors: Dosovitskiy et al.
year: 2020
url: https://arxiv.org/abs/2010.11929
teaches: lookup.vision view.vision
minutes: 45
hook: For thirty years vision models had the structure of images built in. This paper removes nearly all of it and asks what happens when there is enough data.

--- predict
q: First pass. Someone tells you: "a plain transformer on image patches matches the best CNNs". Which question do you ask before you believe it?
- [ ] Which optimiser did they use? :: Important for a reproduction, but it does not decide whether the claim is interesting. | concept
- [x] With how much training data? :: The core of the paper is a **crossing**. With ImageNet alone (1.3 million images) the ViT loses. After 300 million it wins. The answer to "which is better" depends on the data.
- [ ] Which patch size? :: A detail of the design, and it follows from the compute budget. | concept

--- text
**Contribution in one line.** Cut an image into patches of $16\times16$, embed each one linearly, and feed the sequence to a standard transformer encoder.

**Known before:** attention had been mixed into CNNs, or used on pixels in small windows with special code.

**New here:** nothing is special for images, except the patch cut and the positions. That lets it use everything that was built for language: code, hardware, scaling.

--- text
The four equations of the paper, with axes. $E$ projects patches, $N = hw/P^2$:

$$z_0 = [x_{\text{class}};\; x_p E] + E_{pos}$$

$z_0$ is $(\ax{B}, N{+}1, \ax{C})$. Each layer then does

$$z' = \mathrm{MSA}(\mathrm{LN}(z)) + z, \qquad z = \mathrm{MLP}(\mathrm{LN}(z')) + z'$$

and the answer is read from $\mathrm{LN}(z^0_L)$, the class token after the last layer.

--- number
q: ViT-B/16 on $224\times224$ images with a class token: how many rows does the position table have?
answer: 197
why: $14\cdot14 + 1 = 197$. For other resolutions the table does not fit. The paper resizes it like a small $14\times14$ image, a trick you will need as soon as you fine-tune.

--- problem patch-embed-two-ways

--- problem tiny-vit

--- predict
q: The paper compares no positions, a learned table that treats patches as a plain sequence (1D), and one that is built from rows and columns (2D). What do you expect?
- [ ] 2D wins clearly, images are two-dimensional :: The natural guess. The network can also learn the plane from a 1D table. | concept
- [x] Without positions it is clearly worse, and 1D and 2D are about equal :: With only 196 patches a learned table finds rows and columns by itself. The paper even shows this by plotting the similarity of the learned vectors.
- [ ] All three are equal, attention finds out by itself :: Attention sees a set. The information is simply missing. | concept

--- code title="Mini reproduction: positions and patch size"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); xt, yt = lab.digits('test')

class ViT(nn.Module):
    def __init__(self, P, where, C=32):
        super().__init__()
        n = 8 // P
        self.where, self.n = where, n
        self.patch = nn.Conv2d(1, C, P, stride=P)
        self.pos = nn.Parameter(torch.randn(n * n, C) * .02)
        self.row, self.col = nn.Parameter(torch.randn(n, 1, C) * .02), nn.Parameter(torch.randn(1, n, C) * .02)
        self.blocks = nn.Sequential(*[nn.TransformerEncoderLayer(C, 4, 4 * C, 0.0) for _ in range(2)])
        self.head = nn.Linear(C, 10)
    def forward(self, x):
        t = self.patch(x).flatten(2).permute(2, 0, 1)                    # (T, B, C)
        if self.where == '1D table': t = t + self.pos[:, None]
        if self.where == '2D table': t = t + (self.row + self.col).flatten(0, 1)[:, None]
        return self.head(self.blocks(t).mean(0))

def run(P, where, seed=0):
    torch.manual_seed(seed)
    net = ViT(P, where)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    for _ in range(200):
        j = torch.randint(0, 1500, (48,))
        loss = F.cross_entropy(net(x[j]), y[j])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return net, (net(xt).argmax(1) == yt).float().mean().item()

for P, where in ((2, 'none'), (2, '1D table'), (2, '2D table'), (4, '1D table')):
    net, acc = run(P, where)
    print(f'patch {P}   {(8 // P) ** 2:>2} tokens   positions: {where:<9} test accuracy {acc:.2f}')
    if where == '1D table' and P == 2:
        e = F.normalize(net.pos.detach(), dim=1)
        lab.show((e @ e.T)[5].view(4, 4), 'which positions resemble row 1, column 1?')

--- reflect
q: What agrees with the paper, and what is different? Then look at the small heat grid.
model: Without positions accuracy collapses, and both tables are far better and close to each other, as in the paper. The effect of positions is much larger here than in the paper: a digit is defined by where its strokes are, and its patches of four pixels say little on their own, while a patch of 16 by 16 pixels from a photo already shows texture. In the heat grid the position itself is brightest. Whether its neighbours stand out depends on training for longer than this. One seed cannot separate 1D from 2D.

--- predict
q: Your ViT on a dataset of 10 000 photos stays far behind a small ResNet. What do you do first?
- [ ] Add more layers :: This adds capacity, and capacity is not what is missing. | concept
- [x] Start from a pretrained ViT, or add strong augmentation :: The paper's own message: without built-in assumptions, the data must supply them. Later work (DeiT) made ViTs competitive on ImageNet alone, mostly through augmentation and distillation.
- [ ] Lower the learning rate :: Worth a try later. It cannot replace missing data. | concept

--- number
q: You halve the patch size from 16 to 8. By which factor do the attention scores per layer grow?
answer: 16
why: Four times as many tokens, and the scores grow with the square: $4^2 = 16$. In your table patches of 4 did about as well as patches of 2 with a sixteenth of the scores. Patch size is the main lever for the cost of a ViT.

--- reflect
q: The claim is "less built-in structure wins with enough data". Name a limit, and an idea to test.
model: The crossing point was found for classification with one private dataset of 300 million images. For dense tasks such as segmentation, designs with windows and pyramids stayed strong. An idea for a small test: replace the patch projection by two or three small convolutions, keep everything else, and plot accuracy against the number of training images for both. If the convolutions only supply an assumption about neighbours, their advantage should shrink as the data grows.
