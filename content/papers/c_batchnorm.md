=== paper paper-batchnorm
title: Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift
authors: Ioffe and Szegedy
year: 2015
url: https://arxiv.org/abs/1502.03167
teaches: scale.train
minutes: 70
hook: The method works. The reason given in the title probably does not. A perfect paper for learning to separate a result from its explanation.

--- predict
q: First pass. Normalising each layer's input in every step makes a network with **sigmoids** trainable that otherwise stays at chance level. What does the result tell you directly?
- [ ] That changing input distributions were the problem :: That is the paper's *explanation*. The experiment shows that the change helps, not why. | concept
- [x] That normalising inside the network makes harder settings trainable :: Yes. Keep the observation and the story apart from the first page on.
- [ ] That sigmoids are better than people thought :: They are usable with normalisation. ReLU networks profited as well. | concept

--- text
**Contribution in one line.** Make normalisation a layer: inside the network, computed from the batch, with gradients flowing through it.

**Known before:** whitening the *input* speeds up training. Normalising hidden layers outside of gradient descent fails, because the optimiser pushes against it and the weights grow without effect.

**New here:** differentiate through the mean and the variance, and learn a scale and a shift.

--- shapes
q: Annotate Algorithm 1 for a fully connected layer with 32 examples and 100 features. Which axis do the statistics lose?
why: One mean and one variance per feature. The examples of a batch are pooled, so they influence each other. That is the one thing no layer before this did.
x = torch.randn(32, 100)
gamma, beta = torch.ones(100), torch.zeros(100)
mu = x.mean(0) -> 100
var = x.var(0, unbiased=False) -> 100
x_hat = (x - mu) / (var + 1e-5).sqrt() -> 32, 100
y = gamma * x_hat + beta -> 32, 100

--- predict
q: The paper removes the bias from every linear layer that is followed by batch norm. Why is nothing lost?
- [ ] Biases are always close to zero after training :: Not in general. The reason is structural. | concept
- [x] Subtracting the batch mean cancels any constant, and $\beta$ takes over its job :: Exactly. A bias in front of the layer would get a gradient of zero.
- [ ] The running mean contains it :: The running mean describes data. It is not trained. | concept

--- problem batchnorm-two-lives

--- problem batchnorm-backward

--- text
**Reproduce it in miniature.** The first experiment in the paper is a small network with three hidden sigmoid layers on MNIST. Yours has the same form, with 64 units and the 8 by 8 digits, trained by plain SGD. Two claims to test:

- the network with batch norm learns much faster,
- it tolerates learning rates that destroy the plain one.

--- code title="Mini reproduction: activation x rate x normalisation"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); xt, yt = lab.digits('test'); x, xt = x.flatten(1), xt.flatten(1)

def net(norm, act, C=64):
    layers, a = [], 64
    for _ in range(3):
        layers += [nn.Linear(a, C, bias=not norm)] + ([nn.BatchNorm1d(C)] if norm else []) + [act()]
        a = C
    return nn.Sequential(*layers, nn.Linear(C, 10))

def accuracy(norm, act, lr, steps=150):
    torch.manual_seed(0)
    m = net(norm, act); opt = torch.optim.SGD(m.parameters(), lr=lr)
    for _ in range(steps):
        i = torch.randint(1500, (60,))
        loss = F.cross_entropy(m(x[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return (m(xt).argmax(1) == yt).float().mean().item()

print('test accuracy      lr   plain  batch norm')
for act in (nn.Sigmoid, nn.ReLU):
    for lr in (.1, 1., 5.):
        print(f'{act.__name__:14} {lr:6} {accuracy(False, act, lr):7.2f} {accuracy(True, act, lr):7.2f}')

--- reflect
q: Which of the two claims does your table support? Where does batch norm fail too, and what would you need before you publish this table?
model: Both claims are supported on this small task. The plain sigmoid network stays near chance at every rate, and the normalised one learns at all three. The plain ReLU network learns only at the smallest rate, and slowly. At the largest rate the ReLU network with batch norm loses much of its accuracy too, so the tolerance is wide and not unlimited. Missing are several seeds, a finer grid of rates, and a better initialisation for the plain network, which may close part of the gap.

--- predict
q: Your plain ReLU network does worse than the one with batch norm. A colleague objects that the comparison is unfair. Which objection is the strongest?
- [ ] Batch norm has more parameters :: Two extra numbers per unit. That cannot explain the gap. | concept
- [x] The plain network was not given its own best initialisation and learning rate :: Yes. Batch norm partly repairs a bad initial scale. If you repair the scale by hand, you see what remains.
- [ ] 150 steps are too few :: Fewer steps are the point: the claim is about speed. | concept

--- text
**Test the explanation.** The title says that batch norm helps by keeping the distribution of layer inputs stable. In 2018 Santurkar and others added random, changing noise *after* each batch norm layer. The distributions then shifted more than in the plain network. If the title is right, the advantage should vanish.

Try the same idea.

--- code title="Shake the distributions on purpose"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); x = x.flatten(1)

class Shake(nn.Module):
    """A different random shift and scale for every unit in every step."""
    def forward(self, h):
        return h * (1 + .5 * torch.randn(h.shape[1])) + .5 * torch.randn(h.shape[1])

def run(kind, seed, steps=200, C=64):
    torch.manual_seed(seed)
    layers, a = [], 64
    for _ in range(3):
        layers.append(nn.Linear(a, C))
        if kind != 'plain': layers.append(nn.BatchNorm1d(C))
        if kind == 'norm + shake': layers.append(Shake())
        layers.append(nn.Sigmoid()); a = C
    m = nn.Sequential(*layers, nn.Linear(C, 10)); opt = torch.optim.SGD(m.parameters(), lr=1.)
    out = []
    for _ in range(steps):
        i = torch.randint(1500, (60,)); loss = F.cross_entropy(m(x[i]), y[i])
        opt.zero_grad(); loss.backward(); opt.step(); out.append(loss.item())
    return sum(out[-20:]) / 20

for kind in ('plain', 'norm', 'norm + shake'):
    r = torch.tensor([run(kind, s) for s in range(3)])
    print(f'{kind:13} training loss {r.mean():.2f} +- {r.std():.2f}')

--- reflect
q: What does the shaken network say about the explanation in the title? State it carefully.
model: Its layer inputs change at random in every step, and it still trains far better than the plain network. So stable input distributions are not necessary for the benefit, at least in this small setting. This speaks against the explanation and not against the method. The shaken network is worse than the quiet one, so the noise is not free. Later work points to smoother loss surfaces and to gradients that no longer depend on the scale of the weights.

--- predict
q: The method leans on the batch. In which situation would you expect it to break first?
- [ ] Very deep networks :: Depth is where it helped most. | concept
- [x] Batches of 2 or 4 images, as in detection with large pictures :: Yes. The statistics of 2 examples are mostly noise, and they differ from the running averages used in evaluation. Group norm was invented for this case.
- [ ] Networks with ReLU :: They work well together. | concept

--- reflect
q: Propose one follow-up experiment that costs less than ten minutes of compute, and say which result would change your mind.
model: Compare batch norm, layer norm and no normalisation at batch sizes 2, 8 and 64, each with its own tuned rate and three seeds. If batch norm were still as good as layer norm at batch size 2, I would give up the idea that noisy batch statistics are its main weakness.
