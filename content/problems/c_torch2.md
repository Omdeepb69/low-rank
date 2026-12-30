=== problem mlp-as-module
title: A model that knows its own parts
node: compose.torch
also: compose.nets scale.nets
stage: torch
load: 2/2
minutes: 12
tags: api init

--- brief
Write `MLP(sizes, mean, std)` as an `nn.Module`.

- `sizes = [8, 32, 32, 3]` means linear layers 8 to 32, 32 to 32 and 32 to 3, with ReLU between them and none after the last. Any length works.
- `mean` and `std` are tensors of shape `(sizes[0],)`. The model first computes `(x - mean) / std`. They are **state, not weights**: saved in `state_dict()` and moved by `.to(...)`, but never trained.
- Store the linear layers in `self.layers`, so that `model.layers[0]` is the first one.

--- goals
- Register parts so that PyTorch can find them
- Tell parameters, buffers and plain attributes apart

--- starter
import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, sizes, mean, std):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, sizes, mean, std):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.register_buffer('mean', mean.clone())
        self.register_buffer('std', std.clone())

    def forward(self, x):
        x = (x - self.mean) / self.std
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x))
        return self.layers[-1](x)

--- tests
def _m(sizes=(8, 32, 32, 3)):
    return MLP(list(sizes), torch.arange(1., sizes[0] + 1), torch.full((sizes[0],), 2.))

def test_parameters_are_found():
    n = sum(p.numel() for p in _m().parameters())
    true(n == 9 * 32 + 33 * 32 + 33 * 3, 'parameters() finds %d numbers, expected %d. A plain Python list hides its layers from PyTorch.' % (n, 9 * 32 + 33 * 32 + 33 * 3), 'api')

def test_forward():
    m, x = _m(), torch.randn(5, 8)
    h = (x - torch.arange(1., 9.)) / 2
    h = torch.relu(m.layers[1](torch.relu(m.layers[0](h))))
    close(m(x), m.layers[2](h), msg='output')

def test_statistics_are_buffers():
    m = _m()
    keys = set(m.state_dict())
    true({'mean', 'std'} <= keys, 'mean and std are not in the state_dict. A reloaded model would lose them.', 'api')
    true(not {'mean', 'std'} & {n for n, _ in m.named_parameters()}, 'mean and std must not be trained.', 'grad')

def hidden_roundtrip():
    a = _m()
    b = MLP([8, 32, 32, 3], torch.zeros(8), torch.ones(8))
    b.load_state_dict(a.state_dict())
    x = torch.randn(4, 8)
    close(a(x), b(x), msg='after loading the state of another model')

def hidden_follows_to():
    m = _m().double()
    true(m(torch.randn(2, 8).double()).dtype == torch.float64, 'After .double() part of the model stayed float32.', 'dtype')

def hidden_single_layer():
    m = _m((4, 2))
    x = torch.randn(3, 4)
    close(m(x), m.layers[0]((x - torch.arange(1., 5.)) / 2), msg='sizes = [4, 2] has no ReLU')

--- hints
- `nn.ModuleList` behaves like a list and registers what it holds.
- `self.register_buffer('mean', mean)` creates `self.mean` and puts it in the state.
- `zip(sizes, sizes[1:])` gives the pairs. Loop over `self.layers[:-1]` with ReLU and apply the last layer alone.

--- why
`nn.Module` overrides attribute assignment. Assigning an `nn.Parameter` or an `nn.Module` stores it in a registry. `parameters()`, `state_dict()`, `.to()` and `train()` all walk through that registry. What is not registered does not exist for the optimiser or for a checkpoint.

--- walkthrough
Three kinds of attribute: a *parameter* is trained and saved, a *buffer* is saved and moved but not trained, and everything else is plain Python. Preprocessing constants belong in buffers, because a checkpoint with the wrong statistics is a wrong model.

--- mistakes
- [api] `self.layers = [nn.Linear(...), ...]`. It runs, and nothing trains.
- [api] `self.mean = mean`. It works until you move the model to a GPU or reload it.

--- faster
`nn.Sequential` is enough when data simply flows through. Use `ModuleList` when `forward` needs to do something between the layers.

--- further
- Add an option `tie=True` that uses the same middle layer several times. What does `parameters()` count then?

--- wrong api
import torch
import torch.nn as nn
class MLP(nn.Module):
    def __init__(self, sizes, mean, std):
        super().__init__()
        self.layers = [nn.Linear(a, b) for a, b in zip(sizes, sizes[1:])]
        self.mean, self.std = mean, std
    def forward(self, x):
        x = (x - self.mean) / self.std
        for l in self.layers[:-1]: x = torch.relu(l(x))
        return self.layers[-1](x)

=== problem embedding-table
title: A lookup is a matrix product
node: embed.torch
also: compose.torch mix.nets
stage: component
load: 2/2
minutes: 10
tags: index grad shape

--- brief
Write `Embedding(V, C, pad=0)` as an `nn.Module` without `nn.Embedding` or `F.embedding`.

- `self.weight` is a parameter of shape `(V, C)`, drawn from a normal distribution with standard deviation `0.02`.
- `forward(ids)`: `ids` is an int64 tensor of any shape. Return `ids.shape + (C,)`. Positions where `ids == pad` give a zero vector and send no gradient to the table.
- `logits(h)`: `h` is $(\dots, \ax{C})$. Use the same table to score every token, and return $(\dots, \ax{V})$. This is **weight tying**.

--- goals
- See an embedding as rows picked by integers
- Use one table for reading in and for reading out

--- starter
import torch
import torch.nn as nn

class Embedding(nn.Module):
    def __init__(self, V, C, pad=0):
        super().__init__()
        raise NotImplementedError

    def forward(self, ids):
        raise NotImplementedError

    def logits(self, h):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class Embedding(nn.Module):
    def __init__(self, V, C, pad=0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(V, C) * 0.02)
        self.pad = pad

    def forward(self, ids):
        x = self.weight[ids]                            # ids.shape + (C,)
        return x * (ids != self.pad).unsqueeze(-1)      # silence the padding

    def logits(self, h):
        return h @ self.weight.T                        # dot product with every row

--- tests
def test_lookup():
    m = Embedding(10, 4)
    ids = torch.tensor([[3, 1], [9, 3]])
    out = m(ids)
    shape(out, (2, 2, 4), 'output')
    close(out[1, 0], m.weight[9], msg='token 9')

def test_padding_is_silent():
    m = Embedding(10, 4)
    out = m(torch.tensor([0, 5, 0]))
    close(out[0], torch.zeros(4), msg='a padding position')
    out.sum().backward()
    true(m.weight.grad[0].abs().sum() == 0, 'The padding row receives a gradient.', 'grad')

def test_logits():
    m, h = Embedding(10, 4), torch.randn(2, 3, 4)
    close(m.logits(h), torch.einsum('btc,vc->btv', h, m.weight), msg='logits')

def hidden_same_as_onehot():
    m = Embedding(7, 5, pad=6)
    ids = torch.randint(0, 6, (3, 4))
    close(m(ids), nn.functional.one_hot(ids, 7).float() @ m.weight, msg='one-hot times weight')

def hidden_repeated_tokens_add_up():
    m = Embedding(6, 2)
    m(torch.tensor([4, 4, 4, 1])).sum().backward()
    close(m.weight.grad[:, 0], torch.tensor([0., 1., 0., 0., 3., 0.]), msg='a token used three times collects three gradients')

def hidden_one_table():
    eq(len(list(Embedding(10, 4).parameters())), 1, 'number of parameter tensors')

def hidden_initial_scale():
    s = Embedding(2000, 50).weight.std().item()
    true(abs(s - .02) < .002, 'The table has standard deviation %.3f, expected 0.02.' % s, 'init')

--- hints
- Indexing with an integer tensor of any shape replaces that axis: `weight[ids]` has shape `ids.shape + (C,)`.
- Multiply by a mask of shape `ids.shape + (1,)`. A gradient that passes a factor 0 is 0.
- Scoring a vector against every row is a matrix product with `weight.T`.

--- why
If $o$ is one-hot with a 1 at position $i$, then $o\,W$ is row $i$ of $W$. So an embedding is a linear layer whose input is one-hot, computed without the multiplications by zero. For $\ax{V} = 50\,000$ that saves a factor of 50 000.

--- walkthrough
The backward pass of a lookup adds each incoming gradient to its row. Rows that no token used keep a gradient of 0. Tying saves $\ax{V}\ax{C}$ parameters, often the largest matrix of a small language model.

--- mistakes
- [grad] Setting `weight[pad] = 0` once at the start. The first update changes it.
- [shape] `mask * x` without `unsqueeze(-1)`.

--- faster
`nn.Embedding(V, C, padding_idx=0)` does the lookup and the padding rule. Tie by assigning `head.weight = emb.weight`.

--- further
- Why do many models with tied weights multiply the looked-up vectors by $\sqrt{\ax{C}}$?

--- wrong grad
import torch
import torch.nn as nn
class Embedding(nn.Module):
    def __init__(self, V, C, pad=0):
        super().__init__()
        w = torch.randn(V, C) * .02; w[pad] = 0
        self.weight = nn.Parameter(w)
    def forward(self, ids): return self.weight[ids]
    def logits(self, h): return h @ self.weight.T

=== problem sequence-loss
title: A loss for every token, an average per sentence
node: surprise.torch
also: shape.torch
stage: torch
load: 2/2
minutes: 10
tags: shape index math

--- brief
A model returns `logits` of shape $(\ax{B}, \ax{T}, \ax{V})$ for `targets` of shape $(\ax{B}, \ax{T})$. Padding positions have target `-100`.

`sequence_loss(logits, targets)` returns a pair:

1. `token_mean`: the mean loss over all real tokens of the batch, a scalar,
2. `per_example`: the mean loss over the real tokens of each example, shape $(\ax{B},)$. An example without real tokens gets 0.

Use `F.cross_entropy`. No loops.

--- goals
- Put the class axis where `F.cross_entropy` expects it
- Notice that a mean of means is not the mean

--- starter
import torch
import torch.nn.functional as F

def sequence_loss(logits, targets):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def sequence_loss(logits, targets):
    # cross_entropy wants the classes on axis 1: (B, V, T)
    nll = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=-100, reduction='none')   # (B, T)
    real = targets != -100
    token_mean = nll.sum() / real.sum()
    per_example = nll.sum(1) / real.sum(1).clamp(min=1)
    return token_mean, per_example

--- tests
def _data(B=4, T=6, V=9):
    z, y = torch.randn(B, T, V), torch.randint(V, (B, T))
    for b in range(B):
        y[b, T - b:] = -100
    return z, y

def test_token_mean():
    z, y = _data()
    close(sequence_loss(z, y)[0], F.cross_entropy(z.reshape(-1, 9), y.reshape(-1)), msg='mean over real tokens')

def test_per_example():
    z, y = _data()
    want = torch.stack([F.cross_entropy(z[b], y[b]) for b in range(4)])
    got = sequence_loss(z, y)[1]
    shape(got, (4,), 'per_example')
    close(got, want, msg='mean per example')

def hidden_time_equals_classes():
    z, y = _data(3, 5, 5)
    want = F.cross_entropy(z.reshape(-1, 5), y.reshape(-1))
    true(torch.allclose(sequence_loss(z, y)[0], want, atol=1e-4), 'With T = V the loss is wrong and no error was raised. Classes and time were mixed: move the class axis with transpose, not with view.', 'shape')

def hidden_empty_example():
    z, y = _data()
    y[2] = -100
    close(sequence_loss(z, y)[1][2], 0., msg='example without real tokens')

--- hints
- `F.cross_entropy` accepts `(B, V, T)` with targets `(B, T)`. Your classes are on the last axis.
- With `reduction='none'` you get one number per position, and 0 where the target is ignored.
- Count real tokens with `(targets != -100)`, per batch or per row. Clamp the count to at least 1.

--- why
$$L = \frac{\sum_{b,t} m_{bt}\,\ell_{bt}}{\sum_{b,t} m_{bt}} \;\ne\; \frac{1}{\ax{B}}\sum_b \frac{\sum_t m_{bt}\,\ell_{bt}}{\sum_t m_{bt}}$$

The left side weights every token equally, the right side every sentence. Language models train with the left one. For ranking or filtering examples you need the terms of the right one.

--- walkthrough
One call gives a $(\ax{B}, \ax{T})$ grid of losses. Everything else is a masked average along one or both axes.

--- mistakes
- [shape] `logits.view(B, V, T)`. The shape fits, and classes are mixed with time.
- [math] `per_example.mean()` as the training loss. Short sentences then count more per token.

--- faster
Flattening with `logits.reshape(-1, V)` gives the same token mean and is a common idiom.

--- wrong shape
import torch
import torch.nn.functional as F
def sequence_loss(logits, targets):
    B, T, V = logits.shape
    n = F.cross_entropy(logits.reshape(B, V, T), targets, reduction='none')
    r = targets != -100
    return n.sum() / r.sum(), n.sum(1) / r.sum(1).clamp(min=1)

--- wrong logic
import torch
import torch.nn.functional as F
def sequence_loss(logits, targets):
    n = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none')
    return n.mean(), n.mean(1)

=== problem softmax-twice
title: The loss that never reaches zero
node: surprise.torch
also: score.nets
stage: debug
load: 1/1
minutes: 5
tags: logic numerics

--- brief
This classifier trains, slowly. On ten examples that it should simply memorise, the loss stops near 1.5 and will not go lower.

Repair the class so that `loss(x, y)` can reach 0, and keep the two other methods meaningful:

- `forward(x)`: what `loss` needs,
- `probs(x)`: probabilities that sum to 1,
- `predict(x)`: the most likely class.

Change as little as possible.

--- goals
- Know what `F.cross_entropy` expects
- Read a floor in the loss as a symptom

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class Classifier(nn.Module):
    def __init__(self, C, V):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(C, 64), nn.ReLU(), nn.Linear(64, V))

    def forward(self, x):
        return self.net(x).softmax(dim=-1)

    def loss(self, x, y):
        return F.cross_entropy(self(x), y)

    def probs(self, x):
        return self(x)

    def predict(self, x):
        return self(x).argmax(dim=-1)

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class Classifier(nn.Module):
    def __init__(self, C, V):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(C, 64), nn.ReLU(), nn.Linear(64, V))

    def forward(self, x):
        return self.net(x)                       # raw scores; cross_entropy applies log-softmax

    def loss(self, x, y):
        return F.cross_entropy(self(x), y)

    def probs(self, x):
        return self(x).softmax(dim=-1)

    def predict(self, x):
        return self(x).argmax(dim=-1)            # softmax would not change the winner

--- tests
def test_can_memorise():
    m = Classifier(20, 10)
    x, y = torch.randn(10, 20), torch.arange(10)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(150):
        loss = m.loss(x, y)
        opt.zero_grad(); loss.backward(); opt.step()
    true(loss < 0.1, 'After memorising ten examples the loss is still %.2f. Something squeezes the scores before the loss.' % loss, 'logic')

def test_probabilities():
    m = Classifier(5, 4)
    close(m.probs(torch.randn(6, 5)).sum(-1), torch.ones(6), msg='probabilities per row')

def hidden_probs_match_net():
    m, x = Classifier(5, 4), torch.randn(6, 5)
    close(m.probs(x), m.net(x).softmax(-1), msg='probs')

def hidden_loss_value():
    m, x, y = Classifier(5, 4), torch.randn(6, 5), torch.randint(4, (6,))
    close(m.loss(x, y), -m.net(x).softmax(-1)[torch.arange(6), y].log().mean(), msg='loss')

--- hints
- What does `F.cross_entropy` do to its first argument?
- A probability lies between 0 and 1. What is the softmax of a perfect prediction such as `(1, 0, 0, ...)`?
- Return raw scores from `forward` and apply softmax only in `probs`.

--- why
With probabilities as input, the best the model can offer is a 1 for the correct class and 0 for the nine others. The loss is then

$$-\log\frac{e^{1}}{e^{1} + 9\,e^{0}} \approx 1.46$$

That is the floor you saw. Gradients shrink as well, because they pass through two softmaxes.

--- walkthrough
A strange constant in a loss curve is worth a minute of arithmetic. $\log \ax{V}$ means "knows nothing". A floor well above 0 on data that could be memorised points at the output or at the labels.

--- mistakes
- [numerics] Repairing it with `F.nll_loss(torch.log(self(x)), y)`. Correct in theory, and `-inf` as soon as a probability rounds to 0.

=== problem fit-loop
title: The loop you should be able to write asleep
node: descend.torch
also: sample.torch surprise.torch
stage: torch
load: 2/2
minutes: 12
tags: api logic grad

--- brief
Write `fit(model, x, y, epochs, batch_size, lr, seed=0)` for a classifier.

- One epoch visits every example exactly once, in a new random order. Use a `torch.Generator` seeded with `seed`, and leave the global random state alone. The last batch may be smaller.
- Loss: cross-entropy. Optimiser: `torch.optim.AdamW` with the given `lr` and its other defaults.
- Put the model into training mode before the loop.
- Return a list with one entry per epoch: the mean loss **per example** in that epoch, as a float.

--- goals
- Write the six lines in the right order from memory
- Average a loss correctly over unequal batches

--- starter
import torch
import torch.nn.functional as F

def fit(model, x, y, epochs, batch_size, lr, seed=0):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def fit(model, x, y, epochs, batch_size, lr, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    history = []
    for _ in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(x), generator=g).split(batch_size):
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)          # undo the mean of this batch
        history.append(total / len(x))
    return history

--- tests
import torch.nn as nn

class _Spy(nn.Module):
    """Records which rows it sees; the first feature is the row number."""
    def __init__(self):
        super().__init__()
        self.f, self.seen, self.modes = nn.Linear(2, 2), [], []
    def forward(self, x):
        self.seen.append(x[:, 0].tolist()); self.modes.append(self.training)
        return self.f(x * torch.tensor([0., 1.]))

def _rows(n=10):
    return torch.stack([torch.arange(float(n)), torch.randn(n)], 1), torch.randint(2, (n,))

def test_every_row_once():
    m = _Spy(); x, y = _rows()
    fit(m, x, y, epochs=1, batch_size=4, lr=1e-3)
    eq([len(b) for b in m.seen], [4, 4, 2], 'batch sizes for 10 rows')
    eq(sorted(sum(m.seen, [])), [float(i) for i in range(10)], 'rows seen in one epoch')

def test_it_learns():
    import lab
    x, y = lab.moons(256)
    m = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 2))
    h = fit(m, x, y, epochs=30, batch_size=32, lr=1e-2)
    eq(len(h), 30, 'entries in the history')
    true(h[-1] < 0.1, 'The two moons are easy, but the loss after 30 epochs is %.3f.' % h[-1])

def test_plain_floats():
    x, y = _rows()
    true(all(type(v) is float for v in fit(_Spy(), x, y, 2, 4, 1e-3)), 'Return floats, not tensors.', 'grad')

def hidden_order_changes():
    m = _Spy(); x, y = _rows()
    fit(m, x, y, epochs=2, batch_size=10, lr=1e-3)
    true(m.seen[0] != m.seen[1], 'Both epochs used the same order.')

def hidden_training_mode():
    m = _Spy().eval(); x, y = _rows()
    fit(m, x, y, 1, 5, 1e-3)
    true(all(m.modes), 'The model was still in eval mode during training.', 'api')

def hidden_mean_per_example():
    x, y = _rows()
    m = _Spy()
    h = fit(m, x, y, epochs=1, batch_size=4, lr=0.)
    close(h[0], F.cross_entropy(m(x), y), msg='with lr = 0 the epoch loss is the loss of the full data')

def hidden_global_seed_untouched():
    x, y = _rows(); m = _Spy()
    torch.manual_seed(5); a = torch.rand(1)
    torch.manual_seed(5); fit(m, x, y, 1, 4, 1e-3); b = torch.rand(1)
    close(a, b, msg='the global random state')

--- hints
- `torch.randperm(n, generator=g).split(batch_size)` gives index batches and handles the short one at the end.
- The order is: forward, loss, zero, backward, step. Zeroing may come anywhere, except between backward and step.
- `loss` is a mean over the batch. Multiply by the batch size, add up, and divide by `len(x)` once.

--- why
Averaging batch means gives a short last batch too much weight. With batches of 4, 4 and 2 each row of the last one would count double. Summing $\text{mean}\cdot\text{size}$ restores the sum over examples:

$$\frac{1}{n}\sum_{\text{batches}} |b|\, L_b = \frac1n\sum_i \ell_i$$

--- walkthrough
Read the loop as a sentence: predict, measure, forget old gradients, compute new ones, move. The history mixes losses from different moments, since the weights change during the epoch. It is a cheap progress signal, not the loss of the final model.

--- mistakes
- [grad] Calling `zero_grad()` between `backward()` and `step()`. The step then sees no gradient.
- [grad] `total += loss`, which keeps every graph alive.
- [api] Creating the optimiser inside the loop. Adam forgets its averages at every step.

--- faster
`.item()` makes a GPU wait. There, sum up `loss.detach() * len(idx)` on the device and call `.item()` once per epoch.

--- wrong logic
import torch
import torch.nn.functional as F
def fit(model, x, y, epochs, batch_size, lr, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr); model.train(); h = []
    for _ in range(epochs):
        L = []
        for i in torch.randperm(len(x), generator=g).split(batch_size):
            loss = F.cross_entropy(model(x[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step(); L.append(loss.item())
        h.append(sum(L) / len(L))
    return h

=== problem head-never-trained
title: Fine-tuning that forgets its new head
node: descend.torch
also: compose.torch
stage: debug
load: 2/1
minutes: 8
tags: grad api

--- brief
`fine_tune(model, x, y, classes, steps, lr)` replaces the head of a trained network by a new one with `classes` outputs and then trains the **whole** network with plain SGD. It returns the losses as floats.

Users report two things: the head keeps its random starting weights, and with more steps the training becomes unstable. Each report has its own cause. Repair both.

`model.head` is an `nn.Linear`.

--- goals
- Know which tensors an optimiser holds, and since when
- Recognise gradients that were never cleared

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

def fine_tune(model, x, y, classes, steps=50, lr=0.05):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    model.head = nn.Linear(model.head.in_features, classes)
    losses = []
    for _ in range(steps):
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

def fine_tune(model, x, y, classes, steps=50, lr=0.05):
    model.head = nn.Linear(model.head.in_features, classes)
    opt = torch.optim.SGD(model.parameters(), lr=lr)      # after the last change to the model
    losses = []
    for _ in range(steps):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses

--- tests
class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body, self.head = nn.Linear(4, 16), nn.Linear(16, 2)
    def forward(self, x):
        return self.head(torch.tanh(self.body(x)))

def _data():
    x = torch.randn(60, 4)
    return x, (x[:, 0] > 0).long() + (x[:, 1] > 0).long()

def test_head_is_trained():
    m = _Net(); x, y = _data()
    torch.manual_seed(3); fine_tune(m, x, y, 3, steps=0)
    torch.manual_seed(3); start = nn.Linear(16, 3).weight.detach().clone()
    torch.manual_seed(3); fine_tune(m, x, y, 3, steps=20)
    true((m.head.weight - start).abs().max() > 1e-4, 'After 20 steps the new head still has its starting weights. Does the optimiser know about it?', 'api')

def test_two_steps_are_plain_sgd():
    import copy
    m = _Net(); x, y = _data()
    n = copy.deepcopy(m)
    torch.manual_seed(1); fine_tune(m, x, y, 3, steps=3)
    torch.manual_seed(1); ref.fine_tune(n, x, y, 3, steps=3)
    true(torch.allclose(m.body.weight, n.body.weight, atol=1e-6), 'After three steps the body differs from plain SGD. Old gradients are still in the buffers.', 'grad')

def hidden_loss_falls():
    m = _Net(); x, y = _data()
    l = fine_tune(m, x, y, 3, steps=200, lr=.2)
    true(l[-1] < .55 * l[0], 'The loss went from %.2f to %.2f.' % (l[0], l[-1]))

def hidden_number_of_outputs():
    m = _Net(); x, y = _data()
    fine_tune(m, x, y, 3, steps=1)
    shape(m(x), (60, 3), 'output after fine-tuning')

--- hints
- When is `model.parameters()` read, and which head did the model have at that moment?
- `backward()` adds. Which line is missing from the loop?
- Create the head first, then the optimiser, and call `opt.zero_grad()` in every step.

--- why
An optimiser stores references to the parameter tensors that existed when it was built. The assignment `model.head = ...` puts a new tensor into the model, while the optimiser still points at the old one, which no longer takes part in the forward pass.

Without clearing, step $t$ uses $\sum_{s\le t} g_s$ instead of $g_t$. That is momentum with factor 1: it never brakes.

--- walkthrough
Both bugs are silent. A quick test catches them and similar ones: after one step, compare every parameter with its value before the step. Each trainable one should have changed.

--- mistakes
- [api] Repairing the first bug with `opt.add_param_group(...)`. It works, but the dead old head stays in the first group.

--- wrong grad
import torch
import torch.nn as nn
import torch.nn.functional as F
def fine_tune(model, x, y, classes, steps=50, lr=0.05):
    model.head = nn.Linear(model.head.in_features, classes)
    opt = torch.optim.SGD(model.parameters(), lr=lr); L = []
    for _ in range(steps):
        loss = F.cross_entropy(model(x), y); loss.backward(); opt.step(); L.append(loss.item())
    return L

=== problem honest-evaluation
title: Measure without touching
node: descend.torch
also: measure.torch hold.nets
stage: component
load: 2/2
minutes: 10
tags: grad logic api

--- brief
Write `evaluate(model, batches)`. `batches` is an iterable of pairs `(x, y)`, possibly of different sizes. Return a dict of floats:

- `'loss'`: mean cross-entropy per example over all data,
- `'acc'`: accuracy over all data.

The function must leave no trace:

- dropout and similar layers are switched to evaluation behaviour,
- no graph is built,
- afterwards the model is in the mode it was in **before**, even if a batch raises an error.

--- goals
- Separate `eval()` from `no_grad()`: they do different jobs
- Write code that is safe to call in the middle of training

--- starter
import torch
import torch.nn.functional as F

def evaluate(model, batches):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

@torch.no_grad()
def evaluate(model, batches):
    was_training = model.training
    model.eval()
    loss, right, n = 0.0, 0, 0
    try:
        for x, y in batches:
            z = model(x)
            loss += F.cross_entropy(z, y, reduction='sum').item()
            right += (z.argmax(-1) == y).sum().item()
            n += len(y)
    finally:
        model.train(was_training)
    return {'loss': loss / n, 'acc': right / n}

--- tests
import torch.nn as nn

def _net():
    return nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Dropout(.5), nn.Linear(32, 3))

def _data(n=25):
    return torch.randn(n, 4), torch.randint(3, (n,))

def test_unequal_batches():
    m = _net(); x, y = _data()
    r = evaluate(m, zip(x.split(8), y.split(8)))
    m.eval()
    close(r['loss'], F.cross_entropy(m(x), y), msg='loss over all 25 examples')
    close(r['acc'], (m(x).argmax(-1) == y).float().mean(), msg='accuracy')

def test_mode_is_restored():
    m = _net(); x, y = _data()
    m.train(); evaluate(m, [(x, y)])
    true(m.training, 'The model was training before the call and is in eval mode after it.', 'api')
    m.eval(); evaluate(m, [(x, y)])
    true(not m.training, 'The model was in eval mode before the call and is in training mode after it.', 'api')

def test_no_dropout():
    m = _net().train(); x, y = _data()
    a, b = evaluate(m, [(x, y)]), evaluate(m, [(x, y)])
    true(a == b, 'Two evaluations gave different numbers. Dropout is still active.', 'api')

def hidden_no_graph():
    flags = []
    class Spy(nn.Module):
        def __init__(self):
            super().__init__(); self.f = nn.Linear(4, 3)
        def forward(self, x):
            flags.append(torch.is_grad_enabled()); return self.f(x)
    x, y = _data()
    evaluate(Spy(), [(x, y)])
    true(not any(flags), 'Gradients are recorded during evaluation. That wastes memory.', 'grad')

def hidden_error_inside():
    m = _net().train()
    raises(lambda: evaluate(m, [(torch.randn(2, 7), torch.zeros(2).long())]), Exception)
    true(m.training, 'After an error the model stayed in eval mode. Use try / finally.', 'api')

--- hints
- `model.training` is a flag. Save it, call `model.eval()`, and restore with `model.train(flag)`.
- `reduction='sum'` adds the losses of a batch. Divide once at the end by the number of examples.
- `finally:` runs whether or not an error occurred.

--- why
`eval()` changes what layers *compute*: dropout stops, batch norm uses its running statistics. `no_grad()` changes what autograd *remembers*. Neither includes the other. Forgetting the first gives wrong numbers, forgetting the second wastes memory.

--- walkthrough
Sums and counts are the safe way to combine batches of different sizes. The same pattern works across several GPUs: add up the sums, add up the counts, divide once.

--- mistakes
- [api] Ending with `model.train()`, no matter what. If someone evaluates a model for deployment, dropout is then switched on.
- [math] Averaging the batch averages.

--- wrong api
import torch
import torch.nn.functional as F
@torch.no_grad()
def evaluate(model, batches):
    L, r, n = 0., 0, 0
    for x, y in batches:
        z = model(x)
        L += F.cross_entropy(z, y, reduction='sum').item(); r += (z.argmax(-1) == y).sum().item(); n += len(y)
    return {'loss': L / n, 'acc': r / n}

=== problem digits-from-nothing
title: An empty file and 1500 digits
node: descend.torch
also: compose.torch sample.torch hold.nets
stage: blind
load: 4/4
minutes: 30
tags: logic api leak

--- brief
No starter code, no hints in the comments. Write `solve()`. It loads the data, trains a model and returns it.

- `import lab`, then `x, y = lab.digits()` gives 1500 images `(1500, 1, 8, 8)` with labels.
- The returned `nn.Module` maps `(B, 1, 8, 8)` to logits `(B, 10)`.
- Accuracy on the **test** split must be above 0.92. Your code may not touch `lab.digits('test')`.
- At most 30 000 trained numbers.
- `solve()` must finish within a few seconds.
- The model must be ready to use: calling it twice gives the same answer.

--- goals
- Assemble model, data, loss and optimiser without a template
- Decide sizes and rates yourself, and check them on held-out training data

--- starter
# Write solve() here.

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F
import lab

class Net(nn.Module):
    def __init__(self, C=128):
        super().__init__()
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(64, C), nn.ReLU(), nn.Dropout(0.2), nn.Linear(C, C), nn.ReLU())
        self.head = nn.Linear(C, 10)

    def forward(self, x):
        return self.head(self.body(x - 0.3))         # 0.3 is roughly the mean pixel

def solve(epochs=25, batch=64, lr=3e-3):
    torch.manual_seed(0)
    x, y = lab.digits()
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    steps = epochs * -(-len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for _ in range(epochs):
        for idx in torch.randperm(len(x)).split(batch):
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()

--- tests
import lab, torch
_made = {}

def _model():
    if 'm' not in _made:
        real = lab.digits
        def guarded(split='train'):
            true(split == 'train', 'solve() reads the test split. A score on data you trained on means nothing.', 'leak')
            return real('train')
        lab.digits = guarded
        try:
            _made['m'] = solve()
        finally:
            lab.digits = real
    return _made['m']

def test_shape_of_the_output():
    shape(_model()(torch.rand(3, 1, 8, 8)), (3, 10), 'logits')

def test_accuracy():
    x, y = lab.digits('test')
    with torch.no_grad():
        acc = (_model()(x).argmax(-1) == y).float().mean().item()
    true(acc > 0.92, 'Test accuracy is %.3f, the goal is more than 0.92.' % acc)

def hidden_size():
    n = sum(p.numel() for p in _model().parameters())
    true(n <= 30000, 'The model has %d parameters, the limit is 30000.' % n)

def hidden_ready_to_use():
    x = torch.rand(8, 1, 8, 8)
    close(_model()(x), _model()(x), msg='two calls on the same input. Call model.eval() before returning')

--- hints
- Start with `Flatten`, one hidden layer of about 128 units, ReLU, and a linear head. That is about 10 000 parameters.
- Adam with a learning rate near 0.003, batches of 64 and 20 to 30 passes over the data take a second or two.
- Keep 200 training images aside while you experiment. Put them back for the final run.

--- why
Three quantities decide the outcome here: enough steps (about 500), a learning rate that falls towards the end, and mild regularisation, since 1500 examples are few. The architecture matters much less.

--- walkthrough
The reference uses a one-cycle schedule: warm up, then cool down. The final phase with a tiny rate removes most of the noise that a constant rate leaves in the weights. Weight decay and dropout close part of the gap between training and test accuracy.

--- mistakes
- [api] Returning a model in training mode while it contains dropout.
- [leak] Tuning on the test split until the number looks good.
- [shape] Forgetting to flatten `(B, 1, 8, 8)` before a linear layer.

--- further
- What accuracy do you reach with 1000 parameters?
- Look at the errors. Would you have read those digits correctly?

=== problem balanced-batches
title: Batches with every class in them
node: sample.torch
also: sample.py
stage: torch
load: 3/3
minutes: 16
tags: index api logic

--- brief
One class in a hundred is the one you care about. In a random batch of 32 it is usually missing. Build two classes that work with `DataLoader`.

`Points(x, y, transform=None)`: a `Dataset`. Item `i` is `(x[i], y[i])`, with `transform` applied to `x[i]` if it is given.

`BalancedBatches(labels, per_class, batches, seed=0)`: an object for `DataLoader(batch_sampler=...)`.

- `labels` is a 1-D int64 tensor. Iterating yields `batches` lists of integer indices.
- Every list holds exactly `per_class` indices of **each** class, drawn with replacement.
- Each pass through it gives different batches. Two objects with the same seed give the same sequence of passes.
- `len()` returns `batches`.

--- goals
- Know the contract between Dataset, sampler and DataLoader
- Keep randomness reproducible without touching the global seed

--- starter
import torch
from torch.utils.data import Dataset, DataLoader

class Points(Dataset):
    def __init__(self, x, y, transform=None):
        raise NotImplementedError

class BalancedBatches:
    def __init__(self, labels, per_class, batches, seed=0):
        raise NotImplementedError

--- solution
import torch
from torch.utils.data import Dataset, DataLoader

class Points(Dataset):
    def __init__(self, x, y, transform=None):
        self.x, self.y, self.transform = x, y, transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = self.x[i]
        return (self.transform(x) if self.transform else x), self.y[i]

class BalancedBatches:
    def __init__(self, labels, per_class, batches, seed=0):
        self.pools = [(labels == c).nonzero()[:, 0] for c in labels.unique()]
        self.per_class, self.batches = per_class, batches
        self.g = torch.Generator().manual_seed(seed)       # lives on between passes

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            picks = [p[torch.randint(len(p), (self.per_class,), generator=self.g)] for p in self.pools]
            yield torch.cat(picks).tolist()

--- tests
def _labels():
    y = torch.zeros(200).long()
    y[[3, 77]] = 1
    y[[10, 20, 30, 40]] = 2
    return y

def test_dataset():
    x, y = torch.randn(5, 3), torch.arange(5)
    d = Points(x, y, transform=lambda t: t * 2)
    eq(len(d), 5, 'len')
    close(d[3][0], x[3] * 2, msg='transformed item')
    eq(int(d[3][1]), 3, 'label')

def test_every_class_in_every_batch():
    y = _labels()
    for b in BalancedBatches(y, 4, batches=6):
        eq(torch.bincount(y[torch.tensor(b)]).tolist(), [4, 4, 4], 'examples per class in a batch')

def test_with_a_loader():
    y = _labels(); x = torch.arange(200.)[:, None]
    dl = DataLoader(Points(x, y), batch_sampler=BalancedBatches(y, 2, batches=5))
    eq(len(dl), 5, 'len of the loader')
    xb, yb = next(iter(dl))
    shape(xb, (6, 1), 'batch of x')
    close(y[xb[:, 0].long()], yb, msg='x and y belong together')

def hidden_passes_differ():
    s = BalancedBatches(_labels(), 4, 5)
    true(list(s) != list(s), 'Every pass gives the same batches.')

def hidden_reproducible():
    a, b = BalancedBatches(_labels(), 4, 5, seed=7), BalancedBatches(_labels(), 4, 5, seed=7)
    true(list(a) == list(b) and list(a) == list(b), 'Two samplers with the same seed disagree.')

def hidden_global_seed_untouched():
    torch.manual_seed(1); want = torch.rand(1)
    torch.manual_seed(1); list(BalancedBatches(_labels(), 4, 5)); got = torch.rand(1)
    close(got, want, msg='the global random state')

--- hints
- A `Dataset` needs `__len__` and `__getitem__`. A batch sampler needs `__iter__`, which yields lists of ints, and `__len__`.
- Prepare one pool of indices per class: `(labels == c).nonzero()[:, 0]`.
- Create one `torch.Generator` in `__init__` and use it in every pass. If you seed it in `__iter__`, all passes are equal.

--- why
With one percent positives, a random batch of 32 contains none of them with probability $0.99^{32} \approx 0.72$. Those batches teach nothing about the rare class. Balancing removes the problem and creates another: the model now sees a world in which classes are equally common. To correct its probabilities, add the logarithm of the true class frequencies to the logits.

--- walkthrough
The loader is a pipeline of three small roles: the *sampler* decides which indices, the *dataset* turns one index into one example, and the *collate* function glues examples together. Because they are separate, you can balance batches without changing the data.

--- mistakes
- [index] Yielding tensors instead of ints. It works for tensors and breaks for datasets built on Python lists.
- [logic] Drawing without replacement. A class with two members cannot fill four places.

--- further
- Add `set_epoch(n)`, so that a run resumed in epoch 7 sees the batches of epoch 7.

--- wrong logic
import torch
from torch.utils.data import Dataset, DataLoader
class Points(Dataset):
    def __init__(self, x, y, transform=None): self.x, self.y, self.t = x, y, transform
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return (self.t(self.x[i]) if self.t else self.x[i]), self.y[i]
class BalancedBatches:
    def __init__(self, labels, per_class, batches, seed=0):
        self.p = [(labels == c).nonzero()[:, 0] for c in labels.unique()]; self.k, self.n, self.s = per_class, batches, seed
    def __len__(self): return self.n
    def __iter__(self):
        g = torch.Generator().manual_seed(self.s)
        for _ in range(self.n): yield torch.cat([p[torch.randint(len(p), (self.k,), generator=g)] for p in self.p]).tolist()

=== problem dtype-trap
title: Dark pixels turned bright
node: digits.torch
also: shape.torch digits.py
stage: debug
load: 2/1
minutes: 7
tags: dtype numerics

--- brief
`prepare(images, labels)` receives `images` as `uint8` with shape `(B, h, w)` and values from 0 to 255, and `labels` as `float32`, because they were read from a table. It should return

- `x`: `float32`, shape `(B, h, w)`, computed as `(images - 128) / 64`,
- `y`: `int64`.

The preview shows dark pixels as the brightest ones, and `F.cross_entropy` refuses the labels. Repair the function.

--- goals
- Know that integer tensors wrap around instead of going negative
- Give each quantity the dtype its consumer expects

--- starter
import torch

def prepare(images, labels):
    x = (images - 128) / 64
    y = labels
    return x, y

--- solution
import torch

def prepare(images, labels):
    x = (images.float() - 128) / 64          # convert first, then subtract
    y = labels.long()
    return x, y

--- tests
def test_dark_stays_dark():
    x, _ = prepare(torch.tensor([[[0, 64, 128, 255]]], dtype=torch.uint8), torch.zeros(1))
    true(x[0, 0, 0] < 0, 'Pixel 0 became %.2f. In uint8, 0 - 128 wraps around to 128.' % x[0, 0, 0].item(), 'dtype')
    close(x[0, 0], torch.tensor([-2., -1., 0., 1.984375]), msg='pixels 0, 64, 128, 255')

def test_labels_work_with_cross_entropy():
    _, y = prepare(torch.zeros(3, 2, 2, dtype=torch.uint8), torch.tensor([0., 2., 1.]))
    true(y.dtype == torch.int64, 'Labels are %s. cross_entropy wants class numbers as torch.int64.' % y.dtype, 'dtype')

def hidden_float32():
    x, _ = prepare(torch.zeros(1, 2, 2, dtype=torch.uint8), torch.zeros(1))
    true(x.dtype == torch.float32, 'x is %s, expected torch.float32.' % x.dtype, 'dtype')

def hidden_input_untouched():
    im = torch.arange(4, dtype=torch.uint8).view(1, 2, 2)
    prepare(im, torch.zeros(1))
    close(im.flatten(), torch.arange(4), msg='the original images')

--- hints
- What is `torch.tensor([0], dtype=torch.uint8) - 128`?
- An operation between an integer tensor and a Python int stays in the integer type of the tensor.
- Call `.float()` on the images before the subtraction, and `.long()` on the labels.

--- why
`uint8` counts modulo 256. The value $0 - 128$ is stored as $128$, and $127 - 128$ as $255$. No error is raised, because wrapping is defined behaviour for integers. The division afterwards converts to float, too late.

--- walkthrough
PyTorch keeps the tensor's own type when the other operand is a plain Python number of the same or a lower kind. A Python float would have promoted the result: `images - 128.` is correct by accident.

--- mistakes
- [dtype] `.double()` for safety. The first layer then complains, or everything slowly runs in float64.

--- wrong dtype
import torch
def prepare(images, labels):
    return ((images - 128).float()) / 64, labels.long()

=== problem masks-that-agree
title: Padding and causality in one mask
node: lookup.torch
also: lookup.tfm shape.seq
stage: torch
load: 3/2
minutes: 14
tags: mask shape numerics

--- brief
Sentences of different length are padded on the right. Use the fused call with a mask that says both "not the future" and "not the padding".

`keep_mask(lengths, T, causal=True)`: `lengths` is an int64 tensor $(\ax{B},)$. Return a **boolean** tensor of shape $(\ax{B}, 1, \ax{T}, \ax{T})$. Entry `[b, 0, t, s]` is `True` when query `t` may look at key `s`: `s` is a real token, and `s <= t` if `causal`.

`attend(q, k, v, lengths, causal=True)`: `q`, `k`, `v` are $(\ax{B}, \ax{H}, \ax{T}, C)$. Call `F.scaled_dot_product_attention` with this mask. Outputs at padding positions must be exactly 0.

Every length is at least 1.

--- goals
- Know the convention of the call: True means "take part"
- Combine masks by broadcasting instead of loops

--- starter
import torch
import torch.nn.functional as F

def keep_mask(lengths, T, causal=True):
    raise NotImplementedError

def attend(q, k, v, lengths, causal=True):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def keep_mask(lengths, T, causal=True):
    pos = torch.arange(T, device=lengths.device)
    real = pos < lengths[:, None]                          # (B, T) which keys exist
    mask = real[:, None, None, :].expand(-1, 1, T, T)      # the same keys for every query
    if causal:
        mask = mask & (pos <= pos[:, None])                # (T, T): key s <= query t
    return mask

def attend(q, k, v, lengths, causal=True):
    T = q.shape[-2]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=keep_mask(lengths, T, causal))
    real = torch.arange(T, device=lengths.device) < lengths[:, None]
    return out * real[:, None, :, None]                    # silence padded queries

--- tests
def _qkv(B=2, H=2, T=5, C=4):
    return [torch.randn(B, H, T, C) for _ in range(3)]

def test_mask_small():
    m = keep_mask(torch.tensor([3, 2]), 3)
    shape(m, (2, 1, 3, 3), 'mask')
    true(m.dtype == torch.bool, 'The mask is %s, it should be boolean.' % m.dtype, 'dtype')
    want = torch.tensor([[[1, 0, 0], [1, 1, 0], [1, 1, 1]], [[1, 0, 0], [1, 1, 0], [1, 1, 0]]]).bool()
    true(torch.equal(m[:, 0], want), 'The mask for lengths 3 and 2 is wrong. True must mean "may look at".', 'mask')

def test_padding_has_no_influence():
    q, k, v = _qkv(); L = torch.tensor([5, 3])
    a = attend(q, k, v, L, causal=False)
    k2, v2 = k.clone(), v.clone()
    k2[1, :, 3:] += 9; v2[1, :, 3:] += 9
    true(torch.allclose(a, attend(q, k2, v2, L, causal=False), atol=1e-5), 'Changing padded keys and values changed the output.', 'mask')

def test_future_has_no_influence():
    q, k, v = _qkv(); L = torch.tensor([5, 5])
    a = attend(q, k, v, L)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 4:] += 9; v2[:, :, 4:] += 9
    true(torch.allclose(a[:, :, :4], attend(q, k2, v2, L)[:, :, :4], atol=1e-5), 'A later token changed an earlier output.', 'mask')

def hidden_same_as_no_padding():
    q, k, v = _qkv(); L = torch.tensor([5, 3])
    short = F.scaled_dot_product_attention(q[1:, :, :3], k[1:, :, :3], v[1:, :, :3], is_causal=True)
    close(attend(q, k, v, L)[1:, :, :3], short, msg='a padded sentence must give the same result as the sentence alone')

def hidden_padded_outputs_are_zero():
    q, k, v = _qkv(); L = torch.tensor([5, 3])
    out = attend(q, k, v, L)
    true(torch.isfinite(out).all(), 'nan in the output. Some query may look at no key at all.', 'numerics')
    true(out[1, :, 3:].abs().sum() == 0, 'Outputs at padding positions should be 0.', 'mask')

--- hints
- `torch.arange(T) < lengths[:, None]` gives `(B, T)`: which positions are real.
- Padding is a property of the *key*, so it belongs on the last axis: `real[:, None, None, :]`.
- The causal part is `(T, T)` with `s <= t`. Combine with `&`, and multiply the output by `real[:, None, :, None]`.

--- why
Row $t$ of the score matrix belongs to one query, column $s$ to one key. The mask must remove *columns* of padding. If you remove the padded *rows* as well, those rows contain only $-\infty$, softmax divides 0 by 0 and returns `nan`. One `nan` is enough to destroy every weight at the next backward pass.

--- walkthrough
Padded queries still compute something: a blend of real tokens that nobody needs. Multiplying by the mask at the end sets it to 0 cleanly. `is_causal=True` cannot be combined with `attn_mask`, so the causal part has to be in the mask.

--- mistakes
- [mask] The opposite convention. In `nn.MultiheadAttention`, `True` in `key_padding_mask` means "ignore". Here it means "use".
- [numerics] Masking padded rows inside the softmax.
- [shape] A mask `(B, T, T)` without the head axis. It fails, or lines up batch with heads when they are equal.

--- faster
A plain `is_causal=True` without a mask lets the GPU choose its fastest kernel. With right padding you can use it and ignore the padded positions in the loss: a causal token never sees the padding behind it.

--- wrong mask
import torch
import torch.nn.functional as F
def keep_mask(lengths, T, causal=True):
    p = torch.arange(T); m = (p >= lengths[:, None])[:, None, None, :].expand(-1, 1, T, T)
    return m | (p > p[:, None]) if causal else m
def attend(q, k, v, lengths, causal=True):
    T = q.shape[-2]
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=keep_mask(lengths, T, causal))
    return torch.nan_to_num(o) * (torch.arange(T) < lengths[:, None])[:, None, :, None]

=== problem pure-functions
title: A model without an object
node: share.torch
also: chain.torch compose.torch
stage: scratch
load: 3/3
minutes: 20
tags: logic grad api

--- brief
JAX has no `nn.Module`. A model is a function, its parameters are plain data that you pass in, and an update returns *new* data. Write PyTorch in that style. Nothing you are given may be modified.

- `init(key, sizes)`: `key` is a `torch.Generator`. Return a list with one dict per layer: `'w'` of shape `(in, out)`, normal with standard deviation $1/\sqrt{\text{in}}$, and `'b'`, zeros of shape `(out,)`. Create the layers in order, and use only `key` for randomness.
- `apply(params, x)`: `x @ w + b` for each layer, tanh between layers, none at the end.
- `tree_map(f, *trees)`: apply `f` to matching tensors of nested lists and dicts. Return the same structure.
- `value_and_grad(loss_fn)`: return a function `g(params, *args)` that gives `(loss, grads)`. `loss` is detached and `grads` has the structure of `params`.
- `sgd(params, grads, lr)`: return new parameters.

--- goals
- Separate state from computation
- See what `grad` in JAX does, by building it

--- starter
import torch

def init(key, sizes):
    raise NotImplementedError

def apply(params, x):
    raise NotImplementedError

def tree_map(f, *trees):
    raise NotImplementedError

def value_and_grad(loss_fn):
    raise NotImplementedError

def sgd(params, grads, lr):
    raise NotImplementedError

--- solution
import torch

def init(key, sizes):
    return [{'w': torch.randn(a, b, generator=key) / a ** 0.5, 'b': torch.zeros(b)}
            for a, b in zip(sizes, sizes[1:])]

def apply(params, x):
    for layer in params[:-1]:
        x = torch.tanh(x @ layer['w'] + layer['b'])
    return x @ params[-1]['w'] + params[-1]['b']

def tree_map(f, *trees):
    t = trees[0]
    if isinstance(t, dict):
        return {k: tree_map(f, *(s[k] for s in trees)) for k in t}
    if isinstance(t, (list, tuple)):
        return type(t)(tree_map(f, *s) for s in zip(*trees))
    return f(*trees)

def value_and_grad(loss_fn):
    def g(params, *args):
        leaves = []
        def fresh(t):                                  # our own leaf; the caller's tensor stays clean
            leaves.append(t.detach().clone().requires_grad_())
            return leaves[-1]
        tracked = tree_map(fresh, params)
        loss = loss_fn(tracked, *args)
        grads = iter(torch.autograd.grad(loss, leaves))
        return loss.detach(), tree_map(lambda _: next(grads), params)
    return g

def sgd(params, grads, lr):
    return tree_map(lambda p, g: p - lr * g, params, grads)

--- tests
def _loss(p, x, y):
    return ((apply(p, x) - y) ** 2).mean()

def _setup():
    p = init(torch.Generator().manual_seed(0), [3, 8, 8, 1])
    return p, torch.randn(16, 3), torch.randn(16, 1)

def test_init():
    p = init(torch.Generator().manual_seed(0), [3, 8, 1])
    eq([tuple(l['w'].shape) for l in p], [(3, 8), (8, 1)], 'weight shapes')
    q = init(torch.Generator().manual_seed(0), [3, 8, 1])
    close(p[0]['w'], q[0]['w'], msg='same key, same parameters')

def test_apply():
    p, x, _ = _setup()
    h = torch.tanh(torch.tanh(x @ p[0]['w']) @ p[1]['w'])
    close(apply(p, x), h @ p[2]['w'], msg='output')

def test_gradients():
    p, x, y = _setup()
    loss, g = value_and_grad(_loss)(p, x, y)
    q = [{k: v.clone().requires_grad_() for k, v in l.items()} for l in p]
    want = _loss(q, x, y); want.backward()
    close(loss, want, msg='loss')
    for i in range(3):
        close(g[i]['w'], q[i]['w'].grad, msg='gradient of w in layer %d' % i)
        close(g[i]['b'], q[i]['b'].grad, msg='gradient of b in layer %d' % i)

def test_nothing_is_modified():
    p, x, y = _setup()
    keep = [{k: v.clone() for k, v in l.items()} for l in p]
    _, g = value_and_grad(_loss)(p, x, y)
    new = sgd(p, g, 0.1)
    for l, k in zip(p, keep):
        true(torch.equal(l['w'], k['w']) and not l['w'].requires_grad, 'The old parameters were changed. A pure function returns new ones.', 'grad')
    true(new[0]['w'] is not p[0]['w'], 'sgd returned the old tensors.', 'grad')

def hidden_tree_map():
    t = {'a': [torch.ones(2), torch.zeros(1)], 'b': {'c': torch.tensor(3.)}}
    r = tree_map(lambda u, v: u + 2 * v, t, t)
    close(r['b']['c'], 9., msg='a leaf in a nested dict')
    close(r['a'][0], torch.full((2,), 3.), msg='a leaf in a list')

def hidden_training():
    p, x, _ = _setup()
    y = x[:, :1].sin()
    step = value_and_grad(_loss)
    first, _ = step(p, x, y)
    for _ in range(150):
        _, g = step(p, x, y)
        p = sgd(p, g, 0.2)
    last, _ = step(p, x, y)
    true(last < .3 * first, 'The loss went from %.3f to %.3f in 150 steps.' % (first, last))

--- hints
- `tree_map` is recursive: a dict maps over its keys, a list over its positions, a tensor is a leaf.
- `value_and_grad` returns a *function*. Inside it, make fresh leaves with `detach().clone().requires_grad_()` and keep them in a flat list.
- `torch.autograd.grad(loss, leaves)` returns gradients without touching any `.grad`. Hand them out in the same order with an iterator.

--- why
In JAX, `jax.grad` transforms one function into another:

$$f:\theta \mapsto L \qquad \mathrm{grad}(f): \theta \mapsto \partial L/\partial\theta$$

Because `apply` has no hidden state, such transformations can be stacked: a gradient, vectorised over examples, compiled as a whole. `nn.Module` hides state in attributes. That is comfortable, but a compiler cannot see it.

--- walkthrough
Parameters, gradients and optimiser state share one tree structure, so `tree_map` with several trees is the whole optimiser. JAX calls such nested containers *pytrees*. The explicit `key` replaces the global seed: the same key always gives the same numbers.

--- mistakes
- [grad] Calling `requires_grad_()` on the caller's tensors. That is a side effect.
- [logic] `p -= lr * g`, which overwrites the old parameters.

--- faster
Newer PyTorch provides `torch.func.functional_call`, `grad` and `vmap`, so that you can use this style with an existing `nn.Module`.

--- wrong grad
import torch
def init(key, sizes):
    return [{'w': torch.randn(a, b, generator=key) / a ** .5, 'b': torch.zeros(b)} for a, b in zip(sizes, sizes[1:])]
def apply(params, x):
    for l in params[:-1]: x = torch.tanh(x @ l['w'] + l['b'])
    return x @ params[-1]['w'] + params[-1]['b']
def tree_map(f, *t):
    if isinstance(t[0], dict): return {k: tree_map(f, *(s[k] for s in t)) for k in t[0]}
    if isinstance(t[0], (list, tuple)): return [tree_map(f, *s) for s in zip(*t)]
    return f(*t)
def value_and_grad(fn):
    def g(params, *a):
        tree_map(lambda p: p.requires_grad_(), params)
        loss = fn(params, *a)
        return loss.detach(), tree_map(lambda p: torch.autograd.grad(loss, p, retain_graph=True)[0], params)
    return g
def sgd(params, grads, lr): return tree_map(lambda p, g: (p - lr * g).detach(), params, grads)

=== problem gradient-size-per-example
title: How hard does each example push?
node: share.torch
also: chain.nets mix.torch
stage: optimize
load: 4/2
minutes: 16
tags: perf math grad

--- brief
`loss.backward()` gives the gradient of the *average*. For private training, for finding mislabelled data, or for measuring gradient noise you need the size of the gradient of **each example**.

`example_grad_norms(W, b, x, y)` treats a linear classifier with logits $xW + b$ and cross-entropy.

- `W` is $(\ax{C}, \ax{V})$, `b` is $(\ax{V},)$, `x` is $(\ax{B}, \ax{C})$, `y` is $(\ax{B},)$.
- Return a tensor $(\ax{B},)$: for each example the Euclidean norm of the gradient of its own loss, over `W` and `b` together.

The starter runs one backward pass per example. Do it without any loop, and without storing a $(\ax{B}, \ax{C}, \ax{V})$ tensor.

--- goals
- Use the structure of a gradient instead of computing its entries
- See what `vmap(grad(f))` has to do

--- starter
import torch
import torch.nn.functional as F

def example_grad_norms(W, b, x, y):
    W, b = W.detach().clone().requires_grad_(), b.detach().clone().requires_grad_()
    out = []
    for i in range(len(x)):
        loss = F.cross_entropy(x[i:i + 1] @ W + b, y[i:i + 1])
        gW, gb = torch.autograd.grad(loss, (W, b))
        out.append((gW.pow(2).sum() + gb.pow(2).sum()).sqrt())
    return torch.stack(out)

--- solution
import torch
import torch.nn.functional as F

def example_grad_norms(W, b, x, y):
    dz = (x @ W + b).softmax(-1)
    dz = dz - F.one_hot(y, dz.shape[-1])                 # (B, V), one row per example
    # gradient of W is the outer product x dz^T, so its norm is |x| * |dz|; the bias adds |dz|^2
    return dz.norm(dim=-1) * (x.pow(2).sum(-1) + 1).sqrt()

--- tests
def _slow(W, b, x, y):
    out = []
    for i in range(len(x)):
        p = (x[i] @ W + b).softmax(0); p[y[i]] -= 1
        out.append((torch.ger(x[i], p).pow(2).sum() + p.pow(2).sum()).sqrt())
    return torch.stack(out)

def _data(B=8, C=5, V=4):
    return torch.randn(C, V), torch.randn(V), torch.randn(B, C), torch.randint(V, (B,))

def test_values():
    d = _data()
    close(example_grad_norms(*d), _slow(*d), msg='gradient norm per example')

def test_no_loop():
    d = _data(B=100)
    n = ops(lambda: example_grad_norms(*d))
    true(n < 60, 'Used %d torch operations for 100 examples. A formula for the norm needs about 20.' % n, 'perf')

def hidden_bias_counts():
    W, b, x, y = _data()
    x = torch.zeros_like(x)
    got = example_grad_norms(W, b, x, y)
    true(torch.allclose(got, _slow(W, b, x, y), atol=1e-4), 'With x = 0 only the bias receives a gradient, and it is missing from your norm.', 'math')

def hidden_no_big_tensor():
    import torch.autograd.profiler as pr
    d = _data(B=9, C=7, V=6)
    with pr.profile(record_shapes=True) as p:
        example_grad_norms(*d)
    big = [s for e in p.function_events for s in (e.input_shapes or []) if len(s) == 3 and sorted(s) == [6, 7, 9]]
    true(not big, 'You stored a (B, C, V) tensor. The norm of an outer product does not need its entries.', 'perf')

def hidden_right_answer_pushes_less():
    W, b, x, _ = _data(B=50)
    z = x @ W + b
    good, bad = example_grad_norms(W, b, x, z.argmax(-1)), example_grad_norms(W, b, x, z.argmin(-1))
    true((good <= bad).all(), 'An example the model gets right should push less than one it gets wrong.')

--- hints
- For one example, the gradient for the logits is $\delta = p - \mathrm{onehot}(y)$. What is the gradient of `W` in terms of `x` and $\delta$?
- It is an outer product. What is $\sum_{c,v} (x_c\,\delta_v)^2$?
- That factors into $\|x\|^2\,\|\delta\|^2$. The bias adds $\|\delta\|^2$. Take the root.

--- why
$$\sum_{c,v}(x_c\,\delta_v)^2 = \|x\|^2\,\|\delta\|^2$$

so the norm over both parameters is $\|\delta\|\sqrt{\|x\|^2 + 1}$. The $1$ belongs to the bias, which acts like a feature that is always 1.

--- walkthrough
Every linear layer in every network has this property: for one example, the weight gradient is an outer product of input and incoming gradient. With hooks that catch both, you get per-example norms of a deep MLP from a single backward pass.

--- mistakes
- [math] Forgetting the bias.
- [grad] Dividing by the batch size. Each norm belongs to the loss of a single example.

--- faster
In JAX, `vmap(grad(loss), in_axes=(None, 0, 0))` creates the vectorised version automatically, but it builds the full per-example gradients. Knowing the structure is still cheaper.

--- further
- Train on digits with 5 percent wrong labels. Do the examples with the largest norms turn out to be the wrong ones?

--- wrong math
import torch
import torch.nn.functional as F
def example_grad_norms(W, b, x, y):
    d = (x @ W + b).softmax(-1) - F.one_hot(y, W.shape[1])
    return d.norm(dim=-1) * x.norm(dim=-1)

=== problem activation-probe
title: Put a stethoscope on a network
node: measure.torch
also: scale.nets compose.torch
stage: torch
load: 3/3
minutes: 20
tags: api grad logic

--- brief
Write a context manager that records what happens inside a model, without changing the model's code or its results.

`with Probe(model, nn.ReLU) as p:` watches every submodule of the given type. After a forward and a backward pass inside the block, `p.stats` is a dict from module name (as in `named_modules()`) to a dict of floats:

- `'std'`: standard deviation of the output (`unbiased=False`),
- `'dead'`: share of features (last axis) whose output is 0 for **every** example,
- `'grad'`: mean absolute gradient of the loss with respect to the output. It exists only after `backward()`.

After the block, no hook may remain, even if an error was raised inside. A second forward pass overwrites the values.

--- goals
- Use forward hooks and tensor hooks together
- Clean up reliably

--- starter
import torch
import torch.nn as nn

class Probe:
    def __init__(self, model, kind):
        raise NotImplementedError

    def __enter__(self):
        raise NotImplementedError

    def __exit__(self, *error):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class Probe:
    def __init__(self, model, kind):
        self.model, self.kind = model, kind
        self.stats, self.handles = {}, []

    def _watch(self, name):
        def hook(module, inputs, out):
            flat = out.detach().reshape(-1, out.shape[-1])
            row = self.stats[name] = {
                'std': flat.std(unbiased=False).item(),
                'dead': (flat == 0).all(0).float().mean().item()}
            if out.requires_grad:
                # a hook on the tensor itself runs when its gradient is ready
                out.register_hook(lambda g: row.update(grad=g.abs().mean().item()))
        return hook                                 # returning None from the hook changes nothing

    def __enter__(self):
        for name, m in self.model.named_modules():
            if isinstance(m, self.kind):
                self.handles.append(m.register_forward_hook(self._watch(name)))
        return self

    def __exit__(self, *error):
        for h in self.handles:
            h.remove()
        self.handles.clear()                        # returns None, so errors are passed on

--- tests
def _net():
    return nn.Sequential(nn.Linear(6, 10), nn.ReLU(), nn.Linear(10, 8), nn.ReLU(), nn.Linear(8, 2))

def test_names_and_std():
    m, x = _net(), torch.randn(20, 6)
    with Probe(m, nn.ReLU) as p:
        m(x)
    eq(sorted(p.stats), ['1', '3'], 'watched modules')
    close(p.stats['1']['std'], torch.relu(m[0](x)).std(unbiased=False), msg='std after the first ReLU')

def test_dead_units():
    m, x = _net(), torch.randn(20, 6)
    with torch.no_grad():
        m[0].bias[:3] = -1000.
        m[0].bias[3:] = 1000.
    with Probe(m, nn.ReLU) as p:
        m(x)
    close(p.stats['1']['dead'], 0.3, msg='3 of 10 units never fire')

def test_gradient():
    m, x = _net(), torch.randn(20, 6)
    with Probe(m, nn.ReLU) as p:
        m(x).sum().backward()
    h = torch.relu(m[0](x)).detach().requires_grad_()
    m[4](torch.relu(m[2](h))).sum().backward()
    true('grad' in p.stats['1'], 'No gradient was recorded.', 'grad')
    close(p.stats['1']['grad'], h.grad.abs().mean(), msg='mean absolute gradient at the first ReLU')

def test_hooks_are_removed():
    m = _net()
    with Probe(m, nn.ReLU):
        m(torch.randn(2, 6))
    true(not any(k._forward_hooks for k in m.modules()), 'A hook survived the with block.', 'api')

def hidden_removed_after_error():
    m = _net()
    def bad():
        with Probe(m, nn.ReLU):
            raise ValueError('stop')
    raises(bad, ValueError, 'The probe swallowed an error that was raised inside the block.')
    true(not any(k._forward_hooks for k in m.modules()), 'After an error a hook survived.', 'api')

def hidden_result_unchanged():
    m, x = _net(), torch.randn(5, 6)
    want = m(x)
    with Probe(m, nn.ReLU):
        close(m(x), want, msg='output while being watched')

def hidden_no_grad_mode():
    m = _net()
    with Probe(m, nn.ReLU) as p, torch.no_grad():
        m(torch.randn(5, 6))
    true('std' in p.stats['1'], 'Nothing was recorded under no_grad.', 'api')

def hidden_three_axes():
    m = nn.Sequential(nn.ReLU())
    x = torch.ones(2, 4, 5); x[..., 0] = -1; x[0, 0, 1] = -1
    with Probe(m, nn.ReLU) as p:
        m(x)
    close(p.stats['0']['dead'], 0.2, msg='one of 5 features is off in every batch and time position')

--- hints
- `module.register_forward_hook(fn)` returns a handle with `.remove()`. Keep the handles in a list.
- The hook has to know its module's name. Create it in a helper function that takes `name`, otherwise all hooks see the last name of the loop.
- For the gradient, register a hook on the output *tensor*: `out.register_hook(fn)`. It is called with the gradient during `backward()`.

--- why
A unit that outputs 0 for every example also has slope 0 for every example, so its weights receive no gradient:

$$\bar w = \sum_b \bar h_b\,[a_b > 0]\,x_b = 0$$

It stays dead unless something else moves its input. The share of dead units and the spread per layer are the first two numbers to look at when a network does not learn.

--- walkthrough
A forward hook that returns `None` only observes. If it returns a tensor, that tensor *replaces* the output. This is how activation patching works. `with` guarantees that `__exit__` runs, also after an exception.

--- mistakes
- [logic] Creating hooks as lambdas inside a `for` loop. They share the loop variable, and every entry is stored under the last name.
- [api] Returning `True` from `__exit__`, which hides errors.
- [perf] Storing whole activations instead of numbers. Memory then grows with each step.

--- further
- Compare the probe on a 20-layer ReLU network with default and with Kaiming initialisation.
- Turn it into a tool that stops training as soon as a value is no longer finite, and names the layer.

--- wrong logic
import torch
import torch.nn as nn
class Probe:
    def __init__(self, model, kind): self.m, self.k, self.stats, self.h = model, kind, {}, []
    def __enter__(self):
        for name, m in self.m.named_modules():
            if isinstance(m, self.k):
                def hook(mod, i, o):
                    f = o.detach().reshape(-1, o.shape[-1])
                    r = self.stats[name] = {'std': f.std(unbiased=False).item(), 'dead': (f == 0).all(0).float().mean().item()}
                    if o.requires_grad: o.register_hook(lambda g: r.update(grad=g.abs().mean().item()))
                self.h.append(m.register_forward_hook(hook))
        return self
    def __exit__(self, *e):
        for h in self.h: h.remove()
