=== session conv-one-detector
title: Convolution is a matrix product on a diet
teaches: shape.vision share.vision place.vision
minutes: 28
hook: A linear layer on a photo needs a hundred million weights. Two restrictions on the same matrix product leave a few dozen.

--- number
q: A colour photo has shape $(3, 224, 224)$. You flatten it and connect it to 1000 hidden units. How many weights, without biases?
answer: 3 * 224 * 224 * 1000
why: $3\cdot224\cdot224 = 150\,528$ inputs, times 1000. That is 150 million weights in the first layer alone. GPT-2 small has fewer in the whole model.

--- predict
q: You train that layer on photos with cats in the **left** half only. A cat appears on the right. What does the layer know about it?
- [ ] The same, a cat is a cat :: Pixels on the right go through other weights, and those have never been trained on a cat. | concept
- [x] Nothing, the weights for those pixels never saw a cat :: Yes. The layer has to learn the same detector again for every position.
- [ ] A bit less, because the edges blur :: There is no sharing at all between positions, so there is nothing that could blur. | concept

--- text
Both problems have the same cure. Restrict the matrix twice:

- **Look nearby.** One output may only use a small window of inputs. All other weights are 0.
- **Use one detector.** Every output uses the *same* few weights, shifted.

In one dimension with a window of 3:

$$W = \begin{pmatrix} a & b & c & 0 & 0\\ 0 & a & b & c & 0\\ 0 & 0 & a & b & c \end{pmatrix}$$

That is a convolution: $W x$, with three weights instead of fifteen.

--- code title="The matrix behind a convolution"
import torch
import torch.nn.functional as F
import lab
k = torch.tensor([-1., 0., 1.])                 # the detector
n = 8
W = torch.zeros(n - 2, n)
for i in range(n - 2):
    W[i, i:i + 3] = k                           # the same three numbers, one step further
lab.show(W, 'W')

x = torch.tensor([0., 0., 0., 5., 5., 5., 0., 0.])
print('matmul', (W @ x).tolist())
print('conv1d', F.conv1d(x.view(1, 1, -1), k.view(1, 1, -1)).flatten().tolist())

--- predict
q: The kernel $[-1, 0, 1]$ gave 5 where the signal rises, $-5$ where it falls and 0 elsewhere. What does it measure?
- [ ] Brightness :: Where the signal is constant at 5 the output is 0. A brightness detector would shout there. | concept
- [x] Change from left to right :: Right minus left. In an image the same idea finds edges. A trained network invents such kernels by itself.
- [ ] The average of three neighbours :: That kernel would be $[\frac13, \frac13, \frac13]$. | math

--- lab conv
Load an edge kernel and move it over the image. Then set stride 2, and look at the output size. Then raise the padding until the output has the size of the input. Write down which padding a kernel of 5 needs.

--- text
Images have shape $(\ax{B}, \ax{C}, \ax{h}, \ax{w})$: batch, channels, height, width. A 2D kernel covers **all** input channels at once, so one output channel owns $C_{in}\cdot k\cdot k$ weights and one bias.

The size of each image axis follows from counting positions:

$$n' = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1$$

--- shapes
q: Trace the shapes. Channels come from the layer, sizes from the formula.
why: Padding 1 with kernel 3 keeps the size. Stride 2 halves it. The floor silently drops a pixel row when the division leaves a rest, as in the last line: $(15 + 0 - 2)/2 = 6.5$ becomes 6, plus 1.
x = torch.randn(8, 3, 32, 32)
a = nn.Conv2d(3, 16, 3, padding=1)(x) -> 8, 16, 32, 32
b = nn.Conv2d(16, 32, 3, stride=2, padding=1)(a) -> 8, 32, 16, 16
c = nn.Conv2d(32, 32, 2)(b) -> 8, 32, 15, 15
d = nn.MaxPool2d(2)(c) -> 8, 32, 7, 7

--- number
q: How many parameters does `nn.Conv2d(3, 64, 3)` have, with biases?
answer: 64 * (3 * 3 * 3 + 1)
why: Each of the 64 detectors looks at $3\cdot3\cdot3 = 27$ numbers and has one bias. The size of the image does not appear anywhere. Compare with 150 million.

--- bug
q: These images were loaded from files as $(\ax{B}, h, w, \ax{C})$. The code runs, and the network learns badly. Which line is wrong?
fix: x = images.permute(0, 3, 1, 2)
why: `view` relabels the axes and leaves the numbers where they are, so the colours of neighbouring pixels get smeared over rows. `permute` moves the axis. The shape is the same in both cases, so nothing complains.
tag: view
import torch
images = torch.rand(8, 32, 32, 3)              # (B, h, w, C)
x = images.view(8, 3, 32, 32)  #!
y = torch.nn.Conv2d(3, 16, 3)(x)
print(y.shape)

--- predict node="place.vision"
q: A unit after one $3\times3$ convolution sees 3 pixels along each axis. You stack a second $3\times3$ convolution. How many pixels along one axis can a unit in the second layer see?
- [ ] 9 :: The windows of neighbouring units overlap, so you may not multiply. | math
- [ ] 6 :: Two of the pixels are shared by neighbouring windows. Adding counts them twice. | math
- [x] 5 :: It looks at three units, each of them 3 wide and shifted by one: $3 + 2 = 5$. Each further layer adds 2.

--- text
This width is the **receptive field** $r$. A layer with kernel $k$ adds $(k-1)$ steps. How long is a step? After a stride of 2, neighbouring units lie 2 input pixels apart, so all later steps are twice as long. Call this distance the jump $j$:

$$r \leftarrow r + (k-1)\,j, \qquad j \leftarrow j\cdot s$$

--- lab receptive node="place.vision"
Reach a receptive field of at least 32 pixels in two ways. First with $3\times3$ layers of stride 1 only. Then with as few layers as possible, using pooling. Count the layers in both cases.

--- number node="place.vision"
q: Conv 3, then max pool 2 with stride 2, then conv 3. How many pixels along one axis does a final unit see?
answer: 8
why: Conv: $r = 1 + 2 = 3$, $j = 1$. Pool: $r = 3 + 1 = 4$, and now $j = 2$. Conv: $r = 4 + 2\cdot2 = 8$. Downsampling is the cheap way to see far.

--- problem conv2d-loops

--- problem receptive-field

=== session cheap-channels
title: Where a CNN spends, and what batch norm remembers
teaches: mix.vision average.vision
minutes: 22
hook: One convolution does two jobs at once. Separate them and nine tenths of the cost disappear.

--- predict
q: A $3\times3$ convolution from 256 to 256 channels has 589 824 weights. Split it: first filter each channel **alone** with its own $3\times3$ kernel, then mix the channels at each pixel. How many weights does the pair need, compared with the original?
- [ ] About half :: The spatial part is far smaller than that. Count it: $256\cdot9$. | math
- [x] About one ninth :: $256\cdot9 + 256\cdot256 = 67\,840$, or 11.5%. And 97% of those are in the mixing part.
- [ ] About the same, the work has to be done anyway :: The full layer learns a separate $3\times3$ pattern for each of the 65 536 pairs of channels. The split version gives that up. | concept

--- text
So a convolution mixes along two axes: **space** (neighbours) and **channels** (features).

- `groups=C` gives each channel its own filter: only space. This is called **depthwise**.
- A kernel of size 1 has no neighbours: only channels. This is called **pointwise**, and it is the linear layer you know, applied to every pixel.

--- fill
q: Complete both halves. The last lines check the claim that a $1\times1$ convolution is a linear layer.
why: `groups=C` means C groups of one channel each. For the pointwise layer the weight has shape `(D, C, 1, 1)`, which is the weight of `nn.Linear(C, D)` with two extra axes.
import torch, torch.nn as nn
C, D = 8, 16
x = torch.randn(2, C, 10, 10)
space = nn.Conv2d(C, C, 3, padding=1, groups=[[C||8]], bias=False)
mix = nn.Conv2d(C, D, [[1]], bias=False)
print(space.weight.shape, mix.weight.shape)

lin = nn.Linear(C, D, bias=False)
lin.weight.data = mix.weight.data[:, :, 0, 0]
same = lin(x.permute(0, 2, 3, 1)).permute(0, [[3]], 1, 2)
print(torch.allclose(mix(x), same, atol=1e-6))

--- code title="Weights and multiplications"
def cost(name, weights, h, w):
    print(f'{name:<26}{weights:>9,} weights {weights * h * w / 1e6:>8.0f} M multiply-adds')

C, h, w = 256, 56, 56
cost('3x3 full', C * C * 9, h, w)
cost('7x7 full', C * C * 49, h, w)
cost('3x3 depthwise + 1x1', C * 9 + C * C, h, w)
cost('7x7 depthwise + 1x1', C * 49 + C * C, h, w)
cost('same as line 1, 14 x 14', C * C * 9, 14, 14)

--- reflect
q: Read the table. What does a larger kernel cost in each design, and which axis would you cut first to save multiplications?
model: In a full convolution, going from 3 to 7 costs more than five times as much. In the separated design it costs only about 15% more, because the channel mixing dominates. The image size counts quadratically: halving height and width saves three quarters, and no weight is lost.

--- predict node="average.vision"
q: `x` is $(\ax{B}, \ax{C}, h, w)$. Batch norm computes one mean and one variance per channel. Why not one per channel **and pixel**?
- [ ] It would need too much memory :: Memory is not the reason. The question is which numbers belong together. | concept
- [x] One detector produced all positions of a channel, so they share a scale :: Yes. The weights are shared over space, so the statistics are too. The mean runs over batch, height and width.
- [ ] Because the batch is too small :: More samples do help, and that is a welcome side effect. The reason is that the same kernel made all these values. | concept

--- lab normaxis node="average.vision"
Select batch norm and mark which cells share a mean. Then switch to layer norm. Say for both what would happen to the output for one image if you replaced all the *other* images in the batch.

--- code title="The company you keep changes your score"
import torch, torch.nn as nn
torch.manual_seed(0)
net = nn.Sequential(nn.Conv2d(1, 8, 3), nn.BatchNorm2d(8), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 36, 2))
for _ in range(100):
    net(torch.randn(32, 1, 8, 8))                      # the running statistics settle

me = torch.randn(1, 1, 8, 8)
dark, bright = torch.randn(15, 1, 8, 8) - 3, torch.randn(15, 1, 8, 8) + 3
with torch.no_grad():
    for mode in ('train', 'eval'):
        net.train(mode == 'train')
        a = net(torch.cat([me, dark]))[0]
        b = net(torch.cat([me, bright]))[0]
        print(f'{mode:<6}among dark images {a.numpy().round(2)}   among bright ones {b.numpy().round(2)}')

--- text
In training mode the statistics come from the current batch, so your prediction depends on your neighbours. In evaluation mode fixed **running averages** are used, collected during training:

$$\hat\mu \leftarrow (1-m)\,\hat\mu + m\,\mu_{\text{batch}}$$

This is the fading average you know from Adam. One trap: PyTorch's `momentum=0.1` is the weight of the **new** value, so it corresponds to $\beta = 0.9$.

--- number node="average.vision"
q: `running_mean` starts at 0 and `momentum=0.1`. Two batches arrive, both with mean 10. What is `running_mean` now?
answer: 1.9
tol: 0.001
why: After the first: $0.9\cdot0 + 0.1\cdot10 = 1$. After the second: $0.9\cdot1 + 0.1\cdot10 = 1.9$. After two batches it is still far from 10, so do not evaluate a model right after its first steps.

--- predict node="average.vision"
q: Validation runs under `torch.no_grad()`, but someone forgot `model.eval()`. What happens to batch norm?
- [ ] Nothing, no gradient means no learning :: The running averages are not learned by gradients. They are written in the forward pass. | grad
- [ ] It uses the running averages, because no gradients are needed :: The switch is the module's training flag. `no_grad` does not touch it. | api
- [x] It uses batch statistics, and overwrites the running averages with validation data :: Both. The score depends on the batch composition, and information leaks from the validation set into the model.

--- problem depthwise-separable

--- problem fold-batchnorm

=== session resnet-to-convnext
title: One template, a quarter century of edits
teaches: skip.vision compose.vision
minutes: 26
hook: You do not need to memorise architectures. Learn one template and the five edits that mattered.

--- predict
q: In 2015 a plain CNN with 56 layers had a higher error than one with 20 layers, on the **training** set too. Which explanation does the training error rule out?
- [ ] The gradients are badly scaled :: That is about optimisation, and it would show up as a high training error. It stays possible. | concept
- [x] Overfitting :: Right. An overfitted model has a *low* training error. The deeper model could not even fit the data it was shown.
- [ ] The deeper model is harder to optimise :: This is exactly what the evidence points to. | concept

--- text
Strange, because the deep network contains the shallow one: copy 20 layers and let the other 36 do nothing. "Do nothing" is the function $f(x) = x$, and plain layers find it hard to learn.

You know the cure from the residual row: let each block compute $x + f(x)$. Then doing nothing is the default. New for images is that a block may change the shape, so sometimes the shortcut needs a layer of its own.

--- fill
q: This block halves the image and doubles the channels. Repair the shortcut so that the addition works.
why: The body changes channels and size, so the shortcut must do the same with as little as possible: a $1\times1$ convolution with the same stride. When nothing changes, the shortcut is `nn.Identity()`.
import torch, torch.nn as nn
C, D = 16, 32
body = nn.Sequential(
    nn.Conv2d(C, D, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(D), nn.ReLU(),
    nn.Conv2d(D, D, 3, padding=1, bias=False), nn.BatchNorm2d(D))
shortcut = nn.Sequential(nn.Conv2d([[C||16]], [[D||32]], 1, stride=[[2]], bias=False), nn.BatchNorm2d(D))
x = torch.randn(4, C, 8, 8)
print((shortcut(x) + body(x)).relu().shape)

--- code title="Same layers, with and without the identity path"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits()

class Net(nn.Module):
    def __init__(self, depth, skip, C=12):
        super().__init__()
        self.skip, self.stem = skip, nn.Conv2d(1, C, 3, padding=1)
        self.convs = nn.ModuleList([nn.Conv2d(C, C, 3, padding=1) for _ in range(depth)])
        self.head = nn.Linear(C, 10)
    def forward(self, x):
        x = self.stem(x)
        for conv in self.convs:
            f = conv(x.relu())
            x = x + f if self.skip else f
        return self.head(x.mean((2, 3)))             # global average pooling

def train(depth, skip):
    torch.manual_seed(0)
    net, out = Net(depth, skip), []
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for i in range(160):
        j = torch.randint(0, 1500, (24,))
        loss = F.cross_entropy(net(x[j]), y[j])
        opt.zero_grad(); loss.backward(); opt.step()
        out.append(loss.item())
    return [sum(out[max(0, i - 9):i + 1]) / len(out[max(0, i - 9):i + 1]) for i in range(160)]

lab.sweep(train, depth=[4, 16], skip=[False, True])

--- reflect node="skip.vision"
q: These are training losses. What did depth do without the shortcut, and what with it?
model: Without the shortcut the 16-layer network stays near the loss of pure guessing, 2.3, while the 4-layer one learns. The deep one contains the shallow one and still cannot find it. With the shortcut the deep network trains at least as well as the shallow one. The parameters are the same in both cases, so the difference is in the optimisation and not in what the network could represent.

--- text
Now the template. Almost every CNN is: a **stem** that shrinks the image, four **stages** that each halve the size and double the channels, a **global average** over the positions, and one **linear head**. Architectures differ in what is inside a stage.

--- compare
| Year | Network | The edit | Why it helped |
|---|---|---|---|
| 1998 | LeNet | conv, pool, repeat, dense | shared weights |
| 2012 | AlexNet | ReLU, dropout, GPUs | size became possible |
| 2014 | VGG | only 3x3 kernels, deeper | same view, fewer weights |
| 2015 | ResNet | identity path, batch norm | depth became trainable |
| 2017 | MobileNet | depthwise plus 1x1 | about 9 times cheaper |
| 2022 | ConvNeXt | 7x7 depthwise, MLP, layer norm | a transformer's layout |

--- number node="compose.vision"
q: The VGG edit in numbers. Three stacked $3\times3$ layers see as far as one $7\times7$ layer. With $\ax{C}$ channels everywhere, how many percent of the weights do they need?
answer: 100 * 27 / 49
tol: 1
unit: %
why: $3\cdot 9\,\ax{C}^2 = 27\,\ax{C}^2$ against $49\,\ax{C}^2$, so 55%. As a bonus there are three activations instead of one.

--- predict node="compose.vision"
q: VGG argued that small kernels are better. ConvNeXt went back to $7\times7$ and won. How can both be right?
- [ ] GPUs became faster, so cost no longer matters :: Cost still matters. ConvNeXt was compared at equal compute. | concept
- [x] ConvNeXt's large kernel is depthwise, so it costs almost nothing :: In a depthwise layer the weights grow with $49\,\ax{C}$, not with $49\,\ax{C}^2$. The argument against large kernels only applied to full convolutions.
- [ ] VGG was wrong :: For full convolutions the count you just did still holds. | concept

--- parsons
q: Assemble the body of a ConvNeXt block. The order copies a transformer: look around, normalise, think, scale, add.
why: The depthwise layer plays the role of attention and the two linear layers are the MLP. Channels go last so that `LayerNorm` and `Linear` act on features. One line adds an activation that the block does not have.
import torch, torch.nn as nn
C = 8
x = torch.randn(2, C, 16, 16)
y = nn.Conv2d(C, C, 7, padding=3, groups=C)(x)
y = y.permute(0, 2, 3, 1)
y = nn.LayerNorm(C)(y)
y = nn.Linear(C, 4 * C)(y)
y = nn.GELU()(y)
y = nn.Linear(4 * C, C)(y)
y = 1e-6 * y.permute(0, 3, 1, 2)
out = x + y
#x out = nn.ReLU()(y)

--- shapes
q: Now read a small network as template. Name stem, stages, pooling and head while you go.
why: Size falls by 2 and channels rise by 2 at each stage, so each stage costs about the same. The global average removes the image axes, and the head never depends on the input size.
x = torch.randn(2, 3, 64, 64)
a = nn.Conv2d(3, 32, 4, stride=4)(x) -> 2, 32, 16, 16
b = nn.Conv2d(32, 64, 2, stride=2)(a) -> 2, 64, 8, 8
c = nn.Conv2d(64, 128, 2, stride=2)(b) -> 2, 128, 4, 4
d = c.mean((2, 3)) -> 2, 128
e = nn.Linear(128, 1000)(d) -> 2, 1000

--- problem basic-block

--- problem convnext-block
