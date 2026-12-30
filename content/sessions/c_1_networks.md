=== session bend-and-stack
title: Why a network needs a bend
teaches: mix.nets slope.nets compose.nets
minutes: 32
hook: You already know weighted sums. Stack a hundred of them and you still have one weighted sum. A tiny kink between them changes everything.

--- predict
q: Two weighted sums in a row: $h = W_1 x$, then $y = W_2 h$. Compared with a single matrix, what can the pair do that one matrix cannot?
- [ ] Separate classes with a curved line :: Tempting, because there are more weights. But $W_2(W_1x) = (W_2W_1)x$, and $W_2W_1$ is just another matrix. | concept
- [x] Nothing at all :: Right. A thousand such layers collapse into one matrix. More weights do not mean more kinds of function.
- [ ] Learn faster in every case :: Training behaves differently, but the set of functions is the same. | concept

--- text
A **linear layer** is the matrix product you know, plus one constant per output:

$$y = x W^{\top} + b$$

Each output unit owns one row of $W$. The row says how much each input counts. The **bias** $b$ moves the point where the sum crosses zero. Without it, every unit would have to give 0 for the input 0.

--- fill
q: Write the layer by hand and compare it with `nn.Linear`, which stores its weight as (outputs, inputs).
why: One row of the batch times all rows of the weight gives all outputs for that example. The bias has one entry per output and broadcasts over the batch.
import torch, torch.nn as nn
layer = nn.Linear(3, 5)
x = torch.randn(8, 3)                       # (B, C)
y = x @ layer.weight.[[T||t()]] + layer.[[bias]]
print(y.shape, torch.allclose(y, layer(x)))

--- text
Now put a bend between the two sums. **ReLU** keeps positive numbers and replaces negative ones by 0:

$$\mathrm{relu}(z) = \max(0, z)$$

One hidden unit is then a *hinge*: flat on one side, a slope on the other. The bias decides where it bends.

--- code title="Four hinges draw a wave"
import torch, lab
relu = torch.relu
def f(x):                                   # one hidden layer with 4 units
    return 2*relu(x) - 4*relu(x - 1) + 4*relu(x - 2) - 4*relu(x - 3)
for x in torch.linspace(0, 4, 41):
    lab.log(x.item(), f=f(x).item())
print([f(torch.tensor(float(x))).item() for x in range(5)])

--- predict
q: In that sum, what does the number in front of each `relu` say?
- [ ] The height of the curve at that point :: The height depends on all hinges further left. | concept
- [x] How much the slope changes at that hinge :: Yes. Slope 2, then $2-4=-2$, then $+2$, then $-2$. With enough hinges you can follow any curve.
- [ ] Where the hinge sits :: That is the bias: $x - 1$ bends at 1. | concept

--- lab playground
Choose the data where one class surrounds the other. Train with no hidden layer and look at the boundary. Add one hidden layer with 2 units, then 3, then 8. What is the smallest number that can enclose the inner class? Then switch the activation to linear and try again with 8.

--- number
q: A network goes from 2 inputs to 16 hidden units to 16 hidden units to 1 output, with biases. How many trained numbers?
answer: 3*16 + 17*16 + 17
why: Each layer holds (inputs + 1) times outputs: $3\cdot 16 + 17\cdot 16 + 17\cdot 1 = 337$. Most of them sit between the two hidden layers.

--- lab activations
Compare the *slopes* of sigmoid, tanh, ReLU and SiLU while you drag the input from 0 to 6. Which slopes are almost 0 at 6? A slope of 0 means that no correction passes.

--- code title="What depth does to a slope"
import torch
for name, act in dict(sigmoid=torch.sigmoid, tanh=torch.tanh, relu=torch.relu).items():
    x = torch.full((1,), 0.5, requires_grad=True)
    h, row = x, []
    for depth in range(1, 11):
        h = act(h)
        g, = torch.autograd.grad(h, x, retain_graph=True)
        if depth in (1, 5, 10): row.append(f'{depth:2d} deep: {g.item():.6f}')
    print(f'{name:8}', '   '.join(row))

--- reflect
q: Explain to a friend why ReLU replaced sigmoid inside deep networks, using the numbers you just printed.
model: The slope of a chain is the product of the slopes. A sigmoid has a slope of at most 1/4, so ten of them leave less than a millionth of the signal. The slope of ReLU is exactly 1 wherever the unit is active, so a product of ones stays 1. The price is that the slope is 0 where the unit is off.

--- problem weights-by-hand

=== session one-number-for-wrong
title: From the last layer to one number
teaches: shape.nets score.nets surprise.nets
minutes: 32
hook: A network returns raw scores. Training needs a single number that says how bad they are. The choice of that number decides what the network learns first.

--- number
q: A fresh network has no idea which of 10 digits it sees, so it gives each class a probability near 1/10. What is its cross-entropy loss, in nats?
answer: 2.3026
tol: 0.03
why: $-\log(1/10) = \log 10 \approx 2.30$. Remember it as a test: if the first loss of a 10-class model is 8, the initialisation is wrong. If it is 0.5, look for a leak.

--- text
You know softmax and surprise already. In a network they form the **head**: a last linear layer with one output per class. Its raw scores are called **logits**.

A batch passes through in one go. The batch axis comes along for the ride, from the input to the logits. Only the loss removes it, by averaging.

--- shapes
q: 64 images with 784 pixels go through a small classifier. Follow the axes down to the loss.
why: Every layer changes only the last axis. `gather` picks one entry per row, and `mean` finally removes the batch.
x = torch.randn(64, 784)
y = torch.randint(10, (64,))
body, head = nn.Linear(784, 128), nn.Linear(128, 10)
h = torch.relu(body(x)) -> 64, 128
z = head(h) -> 64, 10
logp = z.log_softmax(dim=-1) -> 64, 10
picked = logp.gather(1, y[:, None]) -> 64, 1
loss = -picked.mean(dim=0) -> 1

--- lab losses
Start with the correct logit far *below* the others, a confident mistake. Compare the gradient of cross-entropy with that of squared error on the probabilities. Then move the logit up until the answer is right, and compare again.

--- predict
q: The model is certain and wrong. Which loss gives it almost no reason to change?
- [ ] Cross-entropy :: Its gradient for the correct logit is $p - 1$, close to $-1$ here. That is the strongest push it can give. | concept
- [x] Squared error on softmax probabilities :: Yes. Its gradient is multiplied by the slope of the softmax, which is nearly 0 when the output is saturated. The worst mistakes teach the least.
- [ ] Both, equally :: Look at the lab again with the correct logit at the far left. | concept

--- code title="A confident mistake, two losses"
import torch
y = torch.tensor([1., 0., 0.])                       # class 0 is correct
for wrong in (0., 2., 5., 10.):
    grads = []
    for kind in ('cross-entropy', 'squared error'):
        z = torch.tensor([0., wrong, 0.], requires_grad=True)
        p = z.softmax(0)
        loss = -p[0].log() if kind == 'cross-entropy' else ((p - y) ** 2).sum()
        loss.backward()
        grads.append(z.grad[0].item())
    print(f'wrong logit {wrong:4.0f}   push on the correct logit: cross-entropy {grads[0]:7.4f}   squared error {grads[1]:8.5f}')

--- compare
| You predict | Last layer | Loss |
|---|---|---|
| one of V classes | V logits | cross-entropy |
| several labels at once | one logit per label | binary cross-entropy on logits |
| a number | 1 output, no activation | squared error |
| a number, data with outliers | 1 output | Huber |

--- predict
q: A photo can show a cat *and* a dog. You use a softmax over all labels anyway. What goes wrong?
- [ ] Nothing, two classes can both reach 0.9 :: Softmax probabilities add up to 1, so two of them cannot both be 0.9. | math
- [x] The labels compete: more cat means less dog :: Right. Use one independent sigmoid per label. A loss contains an assumption about the world.
- [ ] The loss becomes negative :: Surprise is never negative for a probability. | math

--- bug
q: Accuracy is stuck at a strange value and has the wrong shape. Tap the line at fault.
fix: pred = logits.argmax(dim=-1)
why: `dim=0` asks, for each class, which *example* scored highest. The classes are on the last axis.
tag: index
import torch
logits = torch.randn(6, 6)          # 6 examples, 6 classes
y = torch.randint(6, (6,))
pred = logits.argmax(dim=0)  #!
print((pred == y).float().mean())

--- problem cross-entropy-from-logits

=== session send-the-blame-back
title: Backpropagation with pencil and paper
teaches: chain.nets descend.nets
minutes: 42
hook: You will do one complete training step by hand, with numbers small enough for your head. Every framework does exactly this, only wider.

--- text
The smallest network with a hidden layer. One input, one hidden unit, one output:

$$h = \mathrm{relu}(w_1 x), \qquad \hat y = w_2 h, \qquad L = (\hat y - t)^2$$

Take $x = 2$, $w_1 = 1$, $w_2 = 3$ and the target $t = 4$.

--- number
q: Go forward. What is the loss?
answer: 4
why: $h = \mathrm{relu}(2) = 2$, $\hat y = 3\cdot 2 = 6$, $L = (6 - 4)^2 = 4$. Keep $h$ and $\hat y$ in mind, you need them on the way back.

--- number
q: Go back one step. What is $\partial L/\partial \hat y$?
answer: 4
why: $2(\hat y - t) = 2\cdot 2 = 4$. Raising the prediction a little raises the loss four times as much.

--- number
q: The message that arrives at the last layer is 4. What is $\partial L/\partial w_2$?
answer: 8
why: $\hat y = w_2 h$, so its slope with respect to $w_2$ is $h = 2$. Message times slope: $4\cdot 2 = 8$. The gradient of a weight is always (what came in from the front) times (what comes back from behind).

--- number
q: And $\partial L/\partial w_1$? Send the message through $w_2$, through the ReLU, and then to $w_1$.
answer: 24
why: At $h$ the message is $4\cdot w_2 = 12$. The ReLU is on, so its slope is 1. At $w_1$ multiply by the input: $12\cdot 2 = 24$. You used 12 once and never went back to the loss. That reuse is the whole trick.

--- predict
q: Suppose $w_1$ were $-1$. Everything else stays the same. What is $\partial L/\partial w_1$ now?
- [ ] $-24$ :: The sign does not simply flip. Look at what the ReLU returns for $-2$. | sign
- [x] 0 :: Yes. The unit is off, its slope is 0, and the message stops there. This example cannot repair this unit. If that happens for *every* example, the unit is dead.
- [ ] 24, the ReLU only matters going forward :: Backward uses the same gate as forward. | grad

--- code title="Check your numbers, then take the step"
import torch
x, t = torch.tensor(2.), torch.tensor(4.)
w1, w2 = torch.tensor(1., requires_grad=True), torch.tensor(3., requires_grad=True)
for step in range(4):
    h = torch.relu(w1 * x); y = w2 * h
    loss = (y - t) ** 2
    g1, g2 = torch.autograd.grad(loss, (w1, w2))
    print(f'w1 {w1.item():.3f}  w2 {w2.item():.3f}  prediction {y.item():.3f}  loss {loss.item():.4f}  gradients {g1.item():.2f} {g2.item():.2f}')
    w1, w2 = [(w - 0.01 * g).detach().requires_grad_() for w, g in ((w1, g1), (w2, g2))]

--- lab autograd
Rebuild the same network. Push the gradients back one node at a time and say each number before it appears. Then use one leaf in two places and see why messages are *added* there.

--- text
With layers instead of single units, each multiplication becomes a matrix product. The pattern stays. For $y = xW^{\top}$ with a batch in rows:

$$\bar W = \bar y^{\top} x, \qquad \bar x = \bar y\, W$$

A bar means "gradient of the loss with respect to this". You can find both formulas from shapes alone: only one product fits.

--- parsons
q: The backward pass of a two-layer classifier, in order. One line does not belong.
why: Walk back through the forward lines. The gate uses `a`, the value from the forward pass. A mask on the gradient's own sign has no meaning.
import torch
x, y = torch.randn(5, 3), torch.randint(4, (5,)); W1, W2 = torch.randn(8, 3), torch.randn(4, 8)
a = x @ W1.T
z = a.clamp(min=0) @ W2.T
dz = (z.softmax(-1) - torch.eye(4)[y]) / 5
dW2 = dz.T @ a.clamp(min=0)
dh = dz @ W2
da = dh * (a > 0)
dW1 = da.T @ x
print(dW1.shape, dW2.shape)
#x da = dh * (dh > 0)

--- reflect
q: Computing the slope of the loss for a million weights costs only about as much as two or three forward passes. Why not a million?
model: Each layer receives one message, uses it for all of its weights, and passes one message on. Nothing is computed twice, because everything behind a layer is already contained in the message that arrives. Changing each weight separately and measuring the loss would need one forward pass per weight.

--- problem two-layer-gradients

=== session keep-the-scale
title: Thirty layers without fading out
teaches: scale.nets skip.nets scale.train
minutes: 44
hook: One experiment, three inventions. You will watch a signal die in a deep network and bring it back by better starting weights, by a shortcut, and by force.

--- predict
q: A signal goes through 30 ReLU layers with 256 units. The weights are random with standard deviation 0.05 instead of the ideal 0.088. How much of the signal's size is left at the end?
- [ ] About half, since 0.05 is about half of 0.088 :: That is what one layer does. The factor is applied 30 times. | concept
- [ ] About 1/30 :: Losses in layers multiply. They do not add up. | math
- [x] Less than a millionth :: Yes. Each layer multiplies by about 0.57, and $0.57^{30}$ is about $5\cdot 10^{-8}$. Depth turns small errors into total loss.

--- number
q: You know that a sum of $n$ random terms has $n$ times the variance of one term, and ReLU removes half of the energy. With 256 inputs, which standard deviation of the weights keeps the signal's size?
answer: (2/256)**0.5
tol: 0.002
why: Keeping the size needs $\frac12\cdot 256\cdot\mathrm{Var}(w) = 1$, so $\mathrm{std} = \sqrt{2/256} \approx 0.088$. This is Kaiming initialisation.

--- lab gradflow
Set 30 layers, ReLU, plain. Move the initial scale until the signal is flat over all layers. Look at the *gradient* curve at the same time. Then change the scale by 20 percent and see how quickly it is lost. Which activation is the most forgiving?

--- text
A good start is fragile: training moves the weights, and nobody protects the balance. Two inventions make it robust.

**Residual connections** give the signal a road around each block:

$$y = x + f(x)$$

**Normalisation** measures the size of the signal and divides by it, in every step.

--- predict
q: Going backward, a block $y = x + f(x)$ multiplies the gradient by $I + f'(x)$. What happens when $f$ contributes nothing useful yet and $f'$ is tiny?
- [ ] The gradient vanishes, as in a plain network :: In a plain network the factor would be $f'$ alone. Here 1 is added. | concept
- [x] The gradient passes almost unchanged :: Yes. The worst case is the identity, not zero. A useless block does no harm.
- [ ] The gradient doubles :: That would need $f' = 1$. | math

--- code title="One table: what each invention buys"
import torch, torch.nn as nn
torch.manual_seed(0)
C, depth = 256, 30
def build(std, residual, norm):
    fc = [nn.Linear(C, C, bias=False) for _ in range(depth)]
    for l in fc: nn.init.normal_(l.weight, 0, std)
    ln = nn.LayerNorm(C, elementwise_affine=False)
    def forward(x):
        for l in fc:
            f = torch.relu(l(ln(x) if norm else x))
            x = x + f if residual else f
        return x
    return fc, forward
x = torch.randn(64, C)
print('std    residual norm   signal out   gradient in first layer')
for std in (.05, .088, .12):
    for residual, norm in ((0, 0), (1, 0), (1, 1)):
        fc, forward = build(std, residual, norm)
        out = forward(x)
        (out * torch.randn_like(out)).mean().backward()
        print(f'{std:<6} {residual:^8} {norm:^4} {out.std().item():12.2e} {fc[0].weight.grad.norm().item():16.2e}')

--- reflect
q: Read the table row by row. Which combination survives all three starting scales, and why is the residual connection alone not enough?
model: Only residual plus norm gives a similar signal and a similar gradient for all three scales. With residuals alone the signal never dies, but each block adds something in proportion to the current size, so it grows by a factor in every block and explodes with depth. The norm in front of the block makes the added part independent of that size, so the growth is slow, like adding instead of multiplying.

--- lab normaxis
Go through batch, layer, instance, group and RMS norm on the same block. For each one, finish the sentence: "these cells share a mean". Which of them would give a different answer for example 1 if you replaced example 2?

--- compare
| Norm | Averages over | Typical home |
|---|---|---|
| Batch | examples and positions, per channel | CNNs with large batches |
| Group | blocks of channels, per example | CNNs with small batches |
| Layer | the features of one example | transformers |
| RMS | the features, no mean subtracted | recent language models |

--- fill
q: RMS norm in one line. The features are on the last axis.
why: `keepdim=True` leaves an axis of size 1, so that the division broadcasts. There is no mean to subtract, only a size to divide by.
import torch
x = torch.randn(2, 5, 64) * 7                      # (B, T, C)
y = x * torch.rsqrt(x.pow(2).mean([[-1||dim=-1||2]], keepdim=[[True]]) + 1e-6)
print(x.std().item(), y.std().item())

--- problem residual-block

--- problem one-norm-five-names

=== session switches-inside
title: Switches, learned and random
teaches: gate.nets gate.train
minutes: 38
hook: ReLU looks like a curve. Look again and it is a switch. Once you see networks as banks of switches, gated layers and dropout are two small steps away.

--- code title="Freeze the switches, get a plain matrix"
import torch, torch.nn as nn
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3))
x = torch.randn(4)
on = (net[0](x) > 0).float()                         # which switches are on for this x
A = net[2].weight @ (on[:, None] * net[0].weight)    # delete the rows of the units that are off
c = net[2].weight @ (on * net[0].bias) + net[2].bias
print('switches on:', int(on.sum()), 'of 32')
print('network    ', net(x).detach())
print('one matrix ', (A @ x + c).detach())

--- predict
q: For this input, the network is one matrix. Then why can it do more than one matrix?
- [ ] Because the matrix has more entries :: `A` is 3 by 4, like any linear layer from 4 to 3. | concept
- [x] Because another input flips other switches and gets another matrix :: Yes. A ReLU network is a large collection of linear maps, and the input selects one.
- [ ] Because of the biases :: They only add a constant. A linear layer has them too. | concept

--- text
In a ReLU the value and the switch are the same number: $z$ passes if $z > 0$. A **gated linear unit** separates the two roles. One projection computes the value, another decides how much of it passes:

$$y = (x W^{\top}) \odot \sigma(x V^{\top})$$

Now a unit can carry a large *negative* value through an open gate. ReLU can never do that.

--- fill
q: Complete the gated unit.
why: The gate goes through the sigmoid, the value does not. The product is taken entry by entry, so every feature has its own gate.
import torch, torch.nn as nn
value, gate = nn.Linear(8, 16), nn.Linear(8, 16)
x = torch.randn(5, 8)
y = value(x) [[*]] torch.sigmoid([[gate(x)]])
print(y.shape, 'negative outputs:', (y < 0).float().mean().item())

--- problem gates-make-it-linear

--- text
**Dropout** adds switches that nobody computes. In every training step each unit is turned off with probability $p$, at random. No unit can rely on one particular partner, so useful features have to stand on their own.

In evaluation all units are on.

--- predict
q: With $p = 0.5$, the next layer sees about half of its usual input during training, and all of it in evaluation. How is this mismatch repaired in PyTorch?
- [ ] Outputs are halved in evaluation :: The original paper did this. It means that inference needs special treatment. | api
- [x] Survivors are multiplied by 2 during training :: Right, by $1/(1-p)$. The expected value is then the same in both modes, and evaluation does nothing at all.
- [ ] The next layer learns to handle it :: It cannot. It never sees the full input while it learns. | concept

--- number
q: A unit has the value 3 and dropout has $p = 0.25$. What value does the next layer see when the unit survives?
answer: 4
why: $3/(1 - 0.25) = 4$. It survives in 3 of 4 cases, so the average is $0.75\cdot 4 = 3$.

--- bug
q: Users complain that this deployed model gives a different answer every time. `eval()` was called. Tap the line.
fix: x = F.dropout(x, 0.5, training=self.training)
why: The function `F.dropout` does not know in which mode the module is. Its default is `training=True`. The module `nn.Dropout` checks the mode by itself.
tag: api
import torch, torch.nn as nn, torch.nn.functional as F
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)
    def forward(self, x):
        x = torch.relu(self.fc(x))
        x = F.dropout(x, 0.5)  #!
        return x
net = Net().eval()
x = torch.randn(1, 8)
print(torch.equal(net(x), net(x)))

--- reflect
q: ReLU, GLU and dropout all multiply by a gate. Who decides whether the gate is open in each case?
model: In a ReLU the value decides about itself. In a GLU a second learned projection of the input decides, and it can also open halfway. In dropout chance decides, during training only.

--- problem dropout-with-shared-masks

=== session believe-the-other-score
title: The score that matters
teaches: hold.nets hold.train
minutes: 46
hook: A network with enough weights can memorise random labels. Its training score then says nothing. Learn to keep a score you can believe, and to improve it.

--- predict
q: You replace all training labels by random ones and train a wide network for a long time. What training accuracy can it reach?
- [ ] About 10 percent for 10 classes :: That would be the *test* accuracy. In training there is something to gain from memorising. | concept
- [x] Close to 100 percent :: Yes. With enough weights it stores the table. High training accuracy proves capacity, not understanding.
- [ ] It cannot train at all, the loss is random :: The labels are random but fixed, so there is a definite table to learn. | concept

--- code title="Memorise noise"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); xt, yt = lab.digits('test'); x, xt = x.flatten(1)[:300], xt.flatten(1)
for labels in ('real', 'random'):
    torch.manual_seed(0)
    t = y[:300] if labels == 'real' else torch.randint(10, (300,))
    net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 10))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(300):
        loss = F.cross_entropy(net(x), t); opt.zero_grad(); loss.backward(); opt.step()
    acc = lambda a, b: (net(a).argmax(1) == b).float().mean().item()
    print(f'{labels:7} labels   training accuracy {acc(x, t):.2f}   test accuracy {acc(xt, yt):.2f}')

--- text
So you need data that takes no part in learning. Three sets, three jobs:

- **training**: the optimiser looks at it in every step,
- **validation**: *you* look at it, to choose rates, sizes and the moment to stop,
- **test**: opened once, at the end.

Validation wears out as well. Every decision you base on it lets a little of it into the model.

--- predict
q: You try 200 settings, keep the one with the best validation accuracy, 91.4 percent, and report that number. What would you expect on fresh data?
- [ ] About 91.4 percent, the model never trained on the validation set :: The weights did not see it, but your *choice* did. | leak
- [x] Somewhat less :: Yes. The best of 200 noisy scores is partly the luckiest. This is why the test set exists and why it is used once.
- [ ] More, because the best setting was found :: The setting is good. The number attached to it is still too optimistic. | concept

--- problem leaky-split

--- lab playground
Choose noisy data, a wide network and the smallest amount of training data. Train until the boundary grows islands around single points. Now raise the regularisation step by step. Where do the islands vanish, and where does the boundary become too simple?

--- text
Everything that narrows the gap between training and validation is called **regularisation**. Four tools, from strongest to weakest in most projects:

- **more or augmented data**: show variations that keep the label,
- **early stopping**: keep the weights from the best moment,
- **weight decay**: pull weights towards 0, unless the data objects,
- **dropout and label smoothing**: make memorising harder and certainty expensive.

--- predict
q: You will train on 300 digits, and a quarter of the labels were replaced by random ones. A good regulariser is switched on. What should happen to the accuracy on the *training* labels?
- [ ] It should go up :: Then the network would be learning the wrong labels better. | concept
- [x] It should go down, while the test accuracy goes up :: Yes. The wrong labels can only be memorised. A network that refuses to do that scores worse in training and better in the world.
- [ ] It should not change :: A regulariser works by making some fits more expensive. The training score has to show it. | concept

--- code title="Four tools against wrong labels"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); xt, yt = lab.digits('test'); xt = xt.flatten(1)
x, y = x[:300].flatten(1), y[:300].clone()
torch.manual_seed(1)
y[torch.randperm(300)[:75]] = torch.randint(10, (75,))          # a quarter of the labels is noise

def run(seed, decay=0., drop=0., smooth=0., steps=400):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Dropout(drop), nn.Linear(256, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=decay)
    for _ in range(steps):
        i = torch.randint(300, (32,))
        logp = net(x[i]).log_softmax(-1)
        loss = (1 - smooth) * F.nll_loss(logp, y[i]) - smooth * logp.mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return [(net(a).argmax(1) == b).float().mean().item() for a, b in ((x, y), (xt, yt))]

print('                     train    test   +- between seeds')
for name, kw in {'nothing': {}, 'weight decay 3': dict(decay=3.), 'dropout 0.8': dict(drop=.8),
                 'label smoothing 0.2': dict(smooth=.2), 'stop at step 100': dict(steps=100)}.items():
    r = torch.tensor([run(s, **kw) for s in range(3)])
    print(f'{name:19} {r[:, 0].mean():6.2f} {r[:, 1].mean():7.2f} {r[:, 1].std():8.2f}')

--- reflect
q: Which tools helped by more than the noise between seeds? One of them also makes training four times cheaper. Would you expect the same gains with clean labels?
model: Dropout and stopping early gain more than ten points, many times the spread between seeds. Weight decay gains less, but more than its spread. All three lower the training accuracy, as predicted. The gain from label smoothing is about as large as the noise, so this table does not prove it. Stopping at step 100 costs a quarter of the compute. With clean labels there is much less to protect against, so the same strong settings may bring nothing or do harm. Regularisation is medicine: the dose depends on the illness.

--- problem stop-in-time

=== session narrow-door
title: Squeeze data through a narrow door
teaches: rank.nets
minutes: 32
hook: Force a network to describe an image with four numbers and rebuild it from them. What survives is what the data is made of.

--- text
An **autoencoder** has two halves. The encoder turns an input with $\ax{C}$ features into a code of $k$ numbers. The decoder rebuilds the input from the code:

$$\hat x = \mathrm{dec}(\mathrm{enc}(x)), \qquad L = \|\hat x - x\|^2$$

There are no labels: the input is its own target. All the pressure comes from $k$ being small.

--- predict
q: Both halves are single linear layers, without activation. You already know a method that finds the best answer without training. Which one?
- [ ] Softmax regression :: That needs labels. | concept
- [x] PCA: keep the top $k$ singular directions :: Yes. A linear autoencoder returns a matrix of rank $k$, and the SVD gives the best one. Training can only approach it.
- [ ] Averaging neighbouring pixels :: Also a linear code, but in general not the best one. | concept

--- lab lowrank
Reconstruct the picture with rank 1, 4 and 16. At which rank do you recognise it? Compare the number of stored values with the full matrix.

--- number
q: Images have 64 pixels. An encoder of one linear layer with bias maps them to 8 numbers, a decoder of the same kind maps them back. How many trained numbers in total?
answer: 65*8 + 9*64
why: Encoder $(64+1)\cdot 8 = 520$, decoder $(8+1)\cdot 64 = 576$. Together 1096.

--- code title="When does the bend pay off?"
import torch, torch.nn as nn, lab
x = lab.digits()[0].flatten(1); xt = lab.digits('test')[0].flatten(1); mean = x.mean(0)
Vh = torch.linalg.svd(x - mean, full_matrices=False)[2]
def deep(k, C=128, steps=500):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, C), nn.ReLU(), nn.Linear(C, k), nn.Linear(k, C), nn.ReLU(), nn.Linear(C, 64))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for s in range(steps):
        b = x[torch.randint(1500, (128,))]
        loss = ((net(b) - b) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return net
print('  k   PCA error   deep autoencoder   (unseen images)')
for k in (2, 4, 16):
    pca = mean + (xt - mean) @ Vh[:k].T @ Vh[:k]
    net = deep(k)
    print(f'{k:3} {((pca - xt) ** 2).mean():10.4f} {((net(xt) - xt) ** 2).mean():14.4f}')
lab.show(torch.cat([torch.cat([xt[i].view(8, 8), net(xt[i]).detach().view(8, 8)], 1) for i in range(3)]), 'digits, and rebuilt from 16 numbers')

--- predict
q: The deep version is clearly ahead at $k = 2$ and $k = 4$, and hardly at $k = 16$. What is the best explanation?
- [ ] It has more parameters, so it always wins :: Then it should also win clearly at $k = 16$. It does not. | concept
- [x] Digits lie on a curved surface, and a few curved coordinates describe it better than a few flat ones :: Yes. With many directions PCA covers the curved surface anyway, and the advantage shrinks.
- [ ] PCA was not trained long enough :: PCA is exact. There is nothing to train. | concept

--- reflect
q: You want to find damaged machine parts, but you have photos of intact ones only. How could a bottleneck help?
model: Train an autoencoder on intact parts only. It learns to rebuild what intact parts have in common, and there is no room in the code for anything else. A damaged part is rebuilt badly, so a large reconstruction error is an alarm. The threshold has to be chosen on intact parts that were not used in training.

--- problem best-linear-autoencoder
