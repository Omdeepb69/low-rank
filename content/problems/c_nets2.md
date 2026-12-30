=== problem kaiming-from-variance
title: Initialise so that signals survive
node: scale.nets
stage: component
load: 2/2
minutes: 10
tags: init math

--- brief
Write two functions.

- `gain(nonlinearity)`: the factor that repairs what the activation does to the signal. Return $\sqrt 2$ for `'relu'`, `1.0` for `'linear'`, and for `'leaky_relu'` with slope `a` (second argument, default `0.01`) the value $\sqrt{2/(1+a^2)}$.
- `init_linear_(layer, nonlinearity='relu')`: fill the weight of an `nn.Linear` **in place** from a normal distribution with standard deviation $\mathrm{gain}/\sqrt{\text{fan-in}}$, and set the bias to zero if there is one. Return the layer.

Fan-in is the number of inputs of the layer. Do not call `nn.init.kaiming_*`.

--- goals
- Derive the initial scale from the variance of a sum
- Know which axis of `weight` is the fan-in

--- starter
import torch
import torch.nn as nn

def gain(nonlinearity, a=0.01):
    raise NotImplementedError

def init_linear_(layer, nonlinearity='relu'):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

def gain(nonlinearity, a=0.01):
    if nonlinearity == 'linear':
        return 1.0
    if nonlinearity == 'relu':
        a = 0.0
    return (2 / (1 + a ** 2)) ** 0.5

@torch.no_grad()
def init_linear_(layer, nonlinearity='relu'):
    fan_in = layer.weight.shape[1]                  # weight is (out, in)
    layer.weight.normal_(0, gain(nonlinearity) / fan_in ** 0.5)
    if layer.bias is not None:
        layer.bias.zero_()
    return layer

--- tests
def test_gain():
    close(gain('relu'), 1.414214, msg='relu')
    close(gain('linear'), 1.0, msg='linear')
    close(gain('leaky_relu', 0.2), 1.386750, msg='leaky_relu with slope 0.2')

def test_std_uses_fan_in():
    m = init_linear_(nn.Linear(500, 200))
    s = m.weight.std().item()
    true(abs(s - (2 / 500) ** .5) < .002, 'Weight std is %.4f, expected about %.4f for 500 inputs.' % (s, (2 / 500) ** .5), 'init')
    true(m.bias.abs().sum() == 0, 'The bias should start at zero.', 'init')

def test_returns_the_layer():
    m = nn.Linear(4, 4)
    true(init_linear_(m) is m, 'Return the layer you were given.', 'api')

def hidden_signal_survives_30_layers():
    x = torch.randn(256, 300)
    start = x.pow(2).mean().item()
    with torch.no_grad():
        for _ in range(30):
            x = torch.relu(init_linear_(nn.Linear(300, 300))(x))
    end = x.pow(2).mean().item()
    true(0.1 < end / start < 5, 'After 30 ReLU layers the mean square went from %.2f to %.3g.' % (start, end), 'init')

def hidden_no_bias():
    m = init_linear_(nn.Linear(8, 8, bias=False), 'linear')
    true(m.bias is None, 'A layer without bias must stay that way.', 'api')

def hidden_still_trainable():
    m = init_linear_(nn.Linear(8, 8))
    true(m.weight.requires_grad and m.weight.is_leaf, 'The weight must stay a trainable leaf. Fill it in place under no_grad.', 'grad')

--- hints
- A leaf that needs a gradient may only be changed in place under `torch.no_grad()`.
- `nn.Linear(500, 200).weight` has shape `(200, 500)`. Fan-in is the second axis.
- `layer.weight.normal_(0, std)` with `std = gain / fan_in ** 0.5`.

--- why
With independent zero-mean weights, one output is a sum of $n$ terms:

$$\mathrm{Var}(y) = n\,\mathrm{Var}(w)\,\mathbb{E}[x^2]$$

ReLU sets half of a symmetric signal to zero, so $\mathbb{E}[\mathrm{relu}(y)^2] = \frac12 \mathrm{Var}(y)$. For the signal to keep its size we need $\frac12 n\,\mathrm{Var}(w) = 1$, which gives $\mathrm{std}(w) = \sqrt{2/n}$.

--- walkthrough
Leaky ReLU keeps a fraction $a^2$ of the energy on the negative side, so the factor $\frac12$ becomes $\frac12(1 + a^2)$. ReLU is the case $a = 0$ and a linear layer the case $a = 1$. One formula covers all three.

--- mistakes
- [init] Using `shape[0]`, the number of outputs. In a square layer you will not notice. In a widening one the signal explodes.
- [grad] `layer.weight = nn.Parameter(...)` works, but breaks any tie to another layer that shares the weight.

--- faster
`nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')` is the same thing.

--- further
- PyTorch's default for `nn.Linear` gives $\mathrm{Var}(w) = 1/(3n)$. How fast does a signal shrink in a deep ReLU network with it?

--- wrong init
import torch
import torch.nn as nn
def gain(nonlinearity, a=0.01):
    if nonlinearity == 'linear': return 1.0
    return (2 / (1 + (0 if nonlinearity == 'relu' else a) ** 2)) ** .5
@torch.no_grad()
def init_linear_(layer, nonlinearity='relu'):
    layer.weight.normal_(0, gain(nonlinearity) / layer.weight.shape[0] ** .5)
    if layer.bias is not None: layer.bias.zero_()
    return layer

=== problem init-from-data
title: Let one batch choose the scales
node: scale.nets
also: compose.torch measure.torch
stage: combine
load: 4/3
minutes: 20
tags: init logic grad

--- brief
Formulas for initial scales assume simple layers. For an arbitrary network you can *measure* instead.

Write `calibrate_(net, x)` for an `nn.Sequential` whose modules may be `nn.Linear` or anything without parameters. Go through it from front to back. For every `nn.Linear`:

1. compute its output on the batch as it arrives from the already corrected layers in front,
2. shift the bias so that every output unit has mean 0 over the batch,
3. scale so that the output has standard deviation 1 over all entries (`unbiased=False`), with the mean still at 0.

Change the network **in place** and return the list of standard deviations you measured before correcting, one float per linear layer. Every linear layer has a bias.

--- goals
- Use the linearity of a layer to repair it in one step
- Respect the order: later layers depend on earlier corrections

--- starter
import torch
import torch.nn as nn

def calibrate_(net, x):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

@torch.no_grad()
def calibrate_(net, x):
    found = []
    for m in net:
        y = m(x)
        if isinstance(m, nn.Linear):
            y = y - y.mean(0)
            s = y.std(unbiased=False)
            m.bias -= m(x).mean(0)          # centre every unit
            m.weight /= s                   # then shrink or stretch weight and bias together
            m.bias /= s
            found.append(s.item())
            y = y / s                       # what the corrected layer now returns
        x = y
    return found

--- tests
def _net():
    layers = []
    for a, b in ((8, 64), (64, 64), (64, 64), (64, 5)):
        l = nn.Linear(a, b)
        nn.init.normal_(l.weight, 0, 0.3)
        nn.init.constant_(l.bias, 0.7)
        layers += [l, nn.ReLU()]
    return nn.Sequential(*layers[:-1])

def _outputs(net, x):
    out = []
    with torch.no_grad():
        for m in net:
            x = m(x)
            if isinstance(m, nn.Linear):
                out.append(x)
    return out

def test_every_layer_is_standard():
    net, x = _net(), torch.randn(200, 8) * 5 + 2
    calibrate_(net, x)
    for i, y in enumerate(_outputs(net, x)):
        close(y.std(unbiased=False), 1.0, tol=1e-3, msg='standard deviation after linear layer %d' % i)
        close(y.mean(0), torch.zeros(y.shape[1]), tol=1e-3, msg='unit means after linear layer %d' % i)

def test_returns_measurements():
    net, x = _net(), torch.randn(100, 8)
    y = net[0](x); want = (y - y.mean(0)).std(unbiased=False)
    s = calibrate_(net, x)
    eq(len(s), 4, 'number of measurements')
    close(s[0], want, tol=1e-3, msg='first measurement, taken after removing the unit means')

def hidden_same_function_up_to_scale():
    net, x = nn.Sequential(nn.Linear(4, 3)), torch.randn(50, 4)
    y = net(x).detach()
    calibrate_(net, x)
    z = y - y.mean(0)
    close(net(x), z / z.std(unbiased=False), tol=1e-3, msg='one layer')

def hidden_parameters_still_train():
    net, x = _net(), torch.randn(50, 8)
    calibrate_(net, x)
    net(x).pow(2).sum().backward()
    true(net[0].weight.grad is not None, 'The first weight gets no gradient. It must remain a leaf parameter.', 'grad')

--- hints
- If $y = Wx + b$, then subtracting the mean $\mu$ from $b$ centres the output, and dividing both $W$ and $b$ by $s$ divides the output by $s$.
- Keep a running `x`. After correcting a layer, pass its *corrected* output on to the next module.
- Do everything under `torch.no_grad()` with in-place operations on `m.weight` and `m.bias`.

--- why
A linear layer followed by a shift and a scale is still a linear layer:

$$\frac{Wx + b - \mu}{s} = \frac{W}{s}\,x + \frac{b - \mu}{s}$$

So the statistics of any batch can be folded into the weights. Batch normalisation does the same at every step of training. This does it once, before training.

--- walkthrough
Centre first, then measure the spread. The order matters because one overall standard deviation of an uncentred output also contains the differences between unit means. The next module must receive the corrected output, or its own correction is computed for a signal that never occurs.

--- mistakes
- [logic] Measuring all layers in one forward pass and correcting them afterwards. The first correction makes all later measurements stale.
- [init] Rescaling the weight but not the bias.

--- further
- Compare the first 50 training steps of a 10-layer tanh network with default initialisation and with this one.

--- wrong logic
import torch
import torch.nn as nn
@torch.no_grad()
def calibrate_(net, x):
    found, todo = [], []
    for m in net:
        y = m(x)
        if isinstance(m, nn.Linear):
            mu = y.mean(0); s = (y - mu).std(unbiased=False)
            todo.append((m, mu, s)); found.append(s.item())
        x = y
    for m, mu, s in todo:
        m.bias -= mu; m.bias /= s; m.weight /= s
    return found

=== problem residual-block
title: A block that starts as the identity
node: skip.nets
also: scale.nets compose.torch
stage: component
load: 2/2
minutes: 10
tags: init logic grad

--- brief
Implement `ResidualBlock(C, hidden)`:

$$x + W_2\,\mathrm{relu}(W_1\,\mathrm{norm}(x))$$

- Submodules named `norm` (`nn.LayerNorm`), `fc1` and `fc2` (`nn.Linear`, with bias).
- When freshly created, the block must return its input unchanged. Reach that by the initial value of the **last** layer only.
- Nothing may touch the identity path: no activation, no normalisation after the addition.

--- goals
- Build the pattern used in ResNets and transformers
- Start a deep network as a shallow one

--- starter
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, C, hidden):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, C, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(C)
        self.fc1 = nn.Linear(C, hidden)
        self.fc2 = nn.Linear(hidden, C)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(self.norm(x))))

--- tests
def _wake(m):
    with torch.no_grad():
        for p in m.fc2.parameters():
            p.normal_()
    return m

def test_starts_as_identity():
    m, x = ResidualBlock(8, 16), torch.randn(4, 8)
    close(m(x), x, msg='a new block')

def test_formula():
    m, x = _wake(ResidualBlock(8, 16)), torch.randn(4, 8)
    close(m(x), x + m.fc2(torch.relu(m.fc1(m.norm(x)))), msg='after changing fc2')

def test_only_the_last_layer_is_zero():
    m = ResidualBlock(8, 16)
    true(m.fc1.weight.abs().sum() > 0, 'fc1 is zero too. Then no gradient ever reaches either layer.', 'init')

def hidden_it_can_learn():
    m = ResidualBlock(8, 16)
    m(torch.randn(4, 8)).pow(2).sum().backward()
    true(m.fc2.weight.grad.abs().sum() > 0, 'fc2 receives no gradient, so the block would stay an identity for ever.', 'grad')

def hidden_forty_blocks_keep_the_gradient():
    net = nn.Sequential(*[ResidualBlock(8, 16) for _ in range(40)])
    x = torch.randn(4, 8, requires_grad=True)
    net(x).sum().backward()
    close(x.grad, torch.ones(4, 8), msg='gradient at the input of 40 new blocks')

--- hints
- The zero belongs in the last layer of the branch. Then the branch outputs 0, but its input side is alive.
- `nn.init.zeros_(self.fc2.weight)` and the same for the bias.
- The forward pass is one line: `return x + self.fc2(torch.relu(self.fc1(self.norm(x))))`.

--- why
$$y = x + f(x) \quad\Rightarrow\quad \frac{\partial y}{\partial x} = I + f'(x)$$

Through $n$ blocks the gradient is a product of such factors. Multiplied out, one term is $I$: a path that no layer can shrink. With the last layer at zero, that is the only term at the start, so the first update sees a clean gradient at any depth.

--- walkthrough
Normalising *inside* the branch (pre-norm) keeps the input to `fc1` at a known scale and leaves the main road free. The original ResNet put the activation after the addition. Later work moved everything into the branch, because deep stacks trained better that way.

--- mistakes
- [logic] `torch.relu(x + f(x))` clips the identity path. Negative values can never pass.
- [init] Setting both layers to zero. The gradient of `fc2` contains the output of `fc1`, and the gradient of `fc1` contains `fc2`.

--- further
- With zero initialisation, which parameters move in step one and which in step two?

--- wrong logic
import torch
import torch.nn as nn
class ResidualBlock(nn.Module):
    def __init__(self, C, hidden):
        super().__init__()
        self.norm, self.fc1, self.fc2 = nn.LayerNorm(C), nn.Linear(C, hidden), nn.Linear(hidden, C)
        nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)
    def forward(self, x):
        return torch.relu(x + self.fc2(torch.relu(self.fc1(self.norm(x)))))

--- wrong init
import torch
import torch.nn as nn
class ResidualBlock(nn.Module):
    def __init__(self, C, hidden):
        super().__init__()
        self.norm, self.fc1, self.fc2 = nn.LayerNorm(C), nn.Linear(C, hidden), nn.Linear(hidden, C)
        for l in (self.fc1, self.fc2):
            nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(self.norm(x))))

=== problem gates-make-it-linear
title: Which matrix is this network right now?
node: gate.nets
also: slope.nets chain.nets
stage: component
load: 3/2
minutes: 14
tags: shape logic math

--- brief
A ReLU multiplies each value by 0 or 1. Once you know which gates are open for an input $x$, the whole network is one linear function near $x$:

$$\mathrm{net}(x) = A\,x + c$$

Write `effective_linear(Ws, bs, x)` for a network with ReLU after every layer except the last.

- `Ws[k]` is `(outputs, inputs)`, `bs[k]` is `(outputs,)`, `x` is one input of shape `(C,)`.
- Return `(A, c)` with shapes `(V, C)` and `(V,)`. A gate is open when its input is greater than 0.

Then write `glu(x, W, V)` for a batch `x` of shape `(B, C)`: values $x W^{\top}$, multiplied by the sigmoid of a **learned** gate $x V^{\top}$.

No autograd.

--- goals
- See ReLU as a switch and not as a curve
- Compose linear layers and closed gates into a single matrix

--- starter
import torch

def effective_linear(Ws, bs, x):
    raise NotImplementedError

def glu(x, W, V):
    raise NotImplementedError

--- solution
import torch

def effective_linear(Ws, bs, x):
    A, c = torch.eye(len(x)), torch.zeros(len(x))       # start as the identity: h = A x + c
    for k, (W, b) in enumerate(zip(Ws, bs)):
        A, c = W @ A, W @ c + b
        if k < len(Ws) - 1:
            gate = (A @ x + c > 0).to(x.dtype)          # which units are on for this x
            A, c = gate[:, None] * A, gate * c          # a closed gate removes a whole row
    return A, c

def glu(x, W, V):
    return (x @ W.T) * torch.sigmoid(x @ V.T)

--- tests
def _net(sizes=(3, 16, 16, 2)):
    return [torch.randn(b, a) for a, b in zip(sizes, sizes[1:])], [torch.randn(b) for b in sizes[1:]]

def _run(Ws, bs, x):
    for k, (W, b) in enumerate(zip(Ws, bs)):
        x = W @ x + b
        if k < len(Ws) - 1:
            x = x.clamp(min=0)
    return x

def test_same_output():
    Ws, bs = _net()
    x = torch.randn(3)
    A, c = effective_linear(Ws, bs, x)
    shape(A, (2, 3), 'A'); shape(c, (2,), 'c')
    close(A @ x + c, _run(Ws, bs, x), msg='A x + c')

def test_holds_in_the_neighbourhood():
    Ws, bs = _net()
    x = torch.randn(3)
    A, c = effective_linear(Ws, bs, x)
    y = x + 1e-4 * torch.randn(3)
    close(A @ y + c, _run(Ws, bs, y), msg='a point close to x, through the same gates')

def test_glu():
    x, W, V = torch.randn(4, 3), torch.randn(5, 3), torch.randn(5, 3)
    close(glu(x, W, V), (x @ W.T) * (x @ V.T).sigmoid(), msg='glu')

def hidden_a_is_the_jacobian():
    Ws, bs = _net()
    x = torch.randn(3)
    J = torch.autograd.functional.jacobian(lambda t: _run(Ws, bs, t), x)
    close(effective_linear(Ws, bs, x)[0], J, tol=1e-3, msg='A should be the derivative of the output with respect to x')

def hidden_other_region_other_matrix():
    Ws, bs = _net()
    A1, _ = effective_linear(Ws, bs, torch.tensor([3., 3., 3.]))
    A2, _ = effective_linear(Ws, bs, torch.tensor([-3., -3., -3.]))
    true((A1 - A2).abs().max() > .1, 'Two far apart inputs gave the same matrix. The gates must depend on x.')

--- hints
- Keep the invariant "the current hidden vector is $Ax + c$". It holds at the start with $A = I$ and $c = 0$.
- A linear layer turns $(A, c)$ into $(WA,\; Wc + b)$.
- A closed gate sets one hidden unit to 0, so it clears a row of $A$ and the matching entry of $c$: multiply by `gate[:, None]` and by `gate`.

--- why
With $D_k$ the diagonal matrix of open gates in layer $k$:

$$A = W_3\, D_2\, W_2\, D_1\, W_1$$

$A$ is also the Jacobian of the network at $x$. Forward and backward go through the same gates. A unit whose gate is closed for *every* input gets no gradient at all: a dead unit.

--- walkthrough
The network is a patchwork of linear pieces. The input chooses the piece. A GLU goes one step further: its gate is computed by a separate matrix and takes any value between 0 and 1, so the layer multiplies two functions of the input.

--- mistakes
- [shape] `gate * A` without the extra axis scales the columns of `A`, or fails.
- [logic] Computing the gates from `W @ x` without the constant part $c$.

--- faster
This costs a matrix product per layer. To apply the network to one input, the plain forward pass is far cheaper. $A$ is for understanding, not for speed.

--- further
- Walk along a line through the input space of a trained network and count how often the gate pattern changes.

--- wrong logic
import torch
def effective_linear(Ws, bs, x):
    A, c = torch.eye(len(x)), torch.zeros(len(x))
    for k, (W, b) in enumerate(zip(Ws, bs)):
        A, c = W @ A, W @ c + b
        if k < len(Ws) - 1:
            gate = (A @ x > 0).to(x.dtype)
            A, c = gate[:, None] * A, gate * c
    return A, c
def glu(x, W, V): return (x @ W.T) * torch.sigmoid(x @ V.T)

=== problem leaky-split
title: The validation score was too good
node: hold.nets
also: sample.torch
stage: debug
load: 3/2
minutes: 14
tags: leak index

--- brief
A team predicts a diagnosis from scans. Several scans belong to the same patient. Validation accuracy is 97 percent. On patients from a new clinic it is 71 percent.

`make_split(X, patient, val_frac, seed)` prepares the data. `X` is `(N, C)`, `patient` is an int64 tensor of shape `(N,)`. It returns a dict with

- `'train'`, `'val'`: index tensors that together contain every row exactly once,
- `'X_train'`, `'X_val'`: the standardised features of those rows.

The code contains **two** leaks. Find and repair both. About `val_frac` of the *patients* should end up in validation, at least one. Both sets are standardised per feature with the same mean and standard deviation.

--- goals
- Ask what the model could know about the validation rows
- Split by the unit you want to generalise to

--- starter
import torch

def make_split(X, patient, val_frac=0.25, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = (X - X.mean(0)) / X.std(0)
    order = torch.randperm(len(X), generator=g)
    n_val = max(1, int(round(len(X) * val_frac)))
    val, train = order[:n_val], order[n_val:]
    return {'train': train, 'val': val, 'X_train': X[train], 'X_val': X[val]}

--- solution
import torch

def make_split(X, patient, val_frac=0.25, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = patient.unique()
    ids = ids[torch.randperm(len(ids), generator=g)]
    n_val = max(1, int(round(len(ids) * val_frac)))
    in_val = (patient[:, None] == ids[:n_val]).any(-1)      # (N,) one flag per row
    val, train = in_val.nonzero()[:, 0], (~in_val).nonzero()[:, 0]
    mean, std = X[train].mean(0), X[train].std(0)           # statistics from training rows only
    return {'train': train, 'val': val,
            'X_train': (X[train] - mean) / std, 'X_val': (X[val] - mean) / std}

--- tests
def _data(n_patients=12, per=5):
    patient = torch.arange(n_patients).repeat_interleave(per)
    patient = patient[torch.randperm(len(patient))]
    return torch.randn(len(patient), 3) * 2 + patient[:, None].float(), patient

def test_every_row_once():
    X, p = _data()
    s = make_split(X, p)
    eq(sorted(s['train'].tolist() + s['val'].tolist()), list(range(len(X))), 'rows in train and val together')

def test_no_patient_on_both_sides():
    X, p = _data()
    s = make_split(X, p)
    both = set(p[s['train']].tolist()) & set(p[s['val']].tolist())
    true(not both, '%d patients appear in training and in validation. The model can recognise them.' % len(both), 'leak')

def test_statistics_come_from_training_rows():
    X, p = _data()
    s = make_split(X, p)
    m = s['X_train'].mean(0).abs().max().item()
    true(m < 1e-4, 'The training features have mean %.3f after standardising. Validation rows took part in the statistics.' % m, 'leak')

def hidden_val_uses_the_same_transform():
    X, p = _data()
    s = make_split(X, p)
    t = X[s['train']]
    close(s['X_val'], (X[s['val']] - t.mean(0)) / t.std(0), msg='X_val must use the training mean and std')

def hidden_share_of_patients():
    X, p = _data(20, 3)
    eq(len(set(p[make_split(X, p, 0.25)['val']].tolist())), 5, 'patients in validation out of 20')

def hidden_seed_matters():
    X, p = _data(20, 3)
    a, b = make_split(X, p, seed=1), make_split(X, p, seed=2)
    true(a['val'].tolist() != b['val'].tolist(), 'Two seeds gave the same split.')

--- hints
- Leak one: which rows were used to compute the mean and the standard deviation?
- Leak two: two scans of one patient look alike. Where may they end up when *rows* are shuffled?
- Shuffle `patient.unique()`, choose validation patients, and derive the rows from them. Only then compute statistics, on the training rows.

--- why
Validation estimates the risk on new data. That only works if the validation rows are as unknown to the model as new data will be. A second scan of a known patient is not. Neither is a row whose value has already entered the mean you subtract.

--- walkthrough
`patient[:, None] == ids[:n_val]` compares every row with every validation patient, and `any` turns that into a flag per row. Standardising the validation set with training statistics leaves its mean slightly away from 0. That is correct: new data will look the same way.

--- mistakes
- [leak] Standardising each set with its own statistics. No leak from validation into training, but the model sees two differently shifted worlds.
- [leak] Repairing only the statistics. The patient leak is the larger one here.

--- further
- Time series need another split. Which unit do you want to generalise to there?
- Name three more leaks: duplicated files, features recorded after the event, choosing the epoch on the test set.

--- wrong leak
import torch
def make_split(X, patient, val_frac=0.25, seed=0):
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(X), generator=g)
    n = max(1, int(round(len(X) * val_frac)))
    val, train = order[:n], order[n:]
    m, s = X[train].mean(0), X[train].std(0)
    return {'train': train, 'val': val, 'X_train': (X[train] - m) / s, 'X_val': (X[val] - m) / s}

=== problem best-linear-autoencoder
title: The bottleneck that needs no training
node: rank.nets
also: rank.math mix.nets
stage: combine
load: 4/2
minutes: 18
tags: math shape

--- brief
A linear autoencoder squeezes $\ax{C}$ features through $k$ numbers and rebuilds them. Its best weights are known in closed form.

Write

- `solve(X, k)`: `X` is $(\ax{B}, \ax{C})$. Return an `nn.Sequential(nn.Linear(C, k), nn.Linear(k, C))` with weights **and biases** set so that the mean squared reconstruction error on `X` is as small as any linear autoencoder can make it.
- `floor(X, k)`: that smallest possible error, computed from singular values alone, as a float. Use the mean over all $\ax{B}\cdot\ax{C}$ entries.

`torch.linalg.svd(A, full_matrices=False)` returns `U, S, Vh`.

--- goals
- Recognise PCA as the optimal linear bottleneck
- Turn a formula with a mean into weights and biases

--- starter
import torch
import torch.nn as nn

def solve(X, k):
    raise NotImplementedError

def floor(X, k):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

@torch.no_grad()
def solve(X, k):
    mean = X.mean(0)
    _, _, Vh = torch.linalg.svd(X - mean, full_matrices=False)
    V = Vh[:k]                                  # (k, C), the k strongest directions as rows
    enc, dec = nn.Linear(X.shape[1], k), nn.Linear(k, X.shape[1])
    enc.weight.copy_(V)                         # code = V (x - mean)
    enc.bias.copy_(-V @ mean)
    dec.weight.copy_(V.T)                       # x_hat = V^T code + mean
    dec.bias.copy_(mean)
    return nn.Sequential(enc, dec)

def floor(X, k):
    S = torch.linalg.svd(X - X.mean(0), full_matrices=False)[1]
    return (S[k:] ** 2).sum().item() / X.numel()

--- tests
def _X(n=80, C=10):
    return torch.randn(n, C) @ torch.randn(C, C) * 0.5 + torch.randn(C) * 3

def test_shapes():
    m = solve(_X(), 3)
    shape(m[0](_X()), (80, 3), 'code')
    shape(m(_X()), (80, 10), 'reconstruction')

def test_error_reaches_the_floor():
    X = _X()
    for k in (1, 3, 6):
        err = (solve(X, k)(X) - X).pow(2).mean()
        close(err, ref.floor(X, k), tol=1e-3, msg='reconstruction error with k = %d' % k)

def test_floor():
    X = _X()
    close(floor(X, 2), ref.floor(X, 2), tol=1e-3, msg='floor with k = 2')

def hidden_all_directions_rebuild_everything():
    X = _X()
    close(solve(X, 10)(X), X, tol=1e-3, msg='k = C')

def hidden_training_cannot_beat_it():
    X = _X(60, 6)
    m = solve(X, 2)
    before = (m(X) - X).pow(2).mean().item()
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(100):
        loss = (m(X) - X).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    after = (m(X) - X).pow(2).mean().item()
    true(after > before - 1e-3, 'Training improved the error from %.4f to %.4f, so your weights were not optimal.' % (before, after), 'math')

--- hints
- Centre the data first. The mean costs no code dimension, because the decoder bias can add it back.
- The rows of `Vh` are directions in feature space, strongest first. The code is the projection on the first `k`.
- `enc(x) = V(x - mean) = Vx - V mean`. That tells you the encoder's bias. The decoder is `V.T` with bias `mean`.

--- why
Any linear autoencoder returns a matrix of rank at most $k$ plus a constant row. The best such approximation keeps the $k$ largest singular directions of the centred data. What is lost is the energy in the others:

$$\mathrm{err} = \frac{1}{\ax{B}\,\ax{C}}\sum_{i > k}\sigma_i^2$$

--- walkthrough
Encoder and decoder share one matrix. That is not a restriction: for the best subspace, projecting and rebuilding use the same directions. Many other weight pairs give the same error, since any invertible $k\times k$ matrix can be slipped in between. So trained codes usually do not line up with principal components.

--- mistakes
- [math] Leaving out the mean. The first direction is then wasted on pointing at the centre of the data.
- [shape] `U` holds one row per example. The directions in feature space are in `Vh`.

--- further
- Put a ReLU layer on both sides of the bottleneck and train on the digits. How far below this floor do you get at `k = 4`?

--- wrong math
import torch
import torch.nn as nn
@torch.no_grad()
def solve(X, k):
    V = torch.linalg.svd(X, full_matrices=False)[2][:k]
    e, d = nn.Linear(X.shape[1], k), nn.Linear(k, X.shape[1])
    e.weight.copy_(V); d.weight.copy_(V.T); e.bias.zero_(); d.bias.zero_()
    return nn.Sequential(e, d)
def floor(X, k):
    return (torch.linalg.svd(X, full_matrices=False)[1][k:] ** 2).sum().item() / X.numel()
