=== problem linear-both-ways
title: A linear layer, forwards and backwards
node: mix.nets
also: chain.nets
stage: scratch
load: 2/2
minutes: 12
tags: shape math

--- brief
Build the layer that makes up most of every network, without autograd.

`Linear(W, b)` stores a weight of shape `(C_out, C_in)` and a bias of shape `(C_out,)`, the same layout as `nn.Linear`.

- `forward(x)`: `x` is $(\ax{B}, C_{in})$. Return $(\ax{B}, C_{out})$. Remember what you need for later.
- `backward(g)`: `g` is $\partial L/\partial y$, the same shape as the output. Store `self.dW` and `self.db`, and return $\partial L/\partial x$.

Do not divide by the batch size. If the loss is a mean, `g` already contains that factor.

No loops over examples.

--- goals
- See that the backward pass is two matrix products and a sum
- Get the shapes right by reasoning instead of by trial

--- starter
import torch

class Linear:
    def __init__(self, W, b):
        self.W, self.b = W, b

    def forward(self, x):
        raise NotImplementedError

    def backward(self, g):
        raise NotImplementedError

--- solution
import torch

class Linear:
    def __init__(self, W, b):
        self.W, self.b = W, b

    def forward(self, x):
        self.x = x                      # the weight gradient will need it
        return x @ self.W.T + self.b    # (B, C_out)

    def backward(self, g):
        self.dW = g.T @ self.x          # (C_out, B) @ (B, C_in)
        self.db = g.sum(0)              # one bias served every example
        return g @ self.W               # (B, C_in)

--- tests
def _autograd(W, b, x, g):
    W, b, x = (t.clone().requires_grad_() for t in (W, b, x))
    y = x @ W.T + b
    y.backward(g)
    return y.detach(), W.grad, b.grad, x.grad

def test_forward():
    W, b, x = torch.randn(4, 3), torch.randn(4), torch.randn(5, 3)
    close(Linear(W, b).forward(x), x @ W.T + b, msg='output')

def test_weight_gradient():
    W, b, x, g = torch.randn(4, 3), torch.randn(4), torch.randn(5, 3), torch.randn(5, 4)
    m = Linear(W, b); m.forward(x); m.backward(g)
    shape(m.dW, (4, 3), 'dW must have the shape of W')
    close(m.dW, _autograd(W, b, x, g)[1], msg='dW')

def test_bias_gradient():
    W, b, x, g = torch.randn(4, 3), torch.randn(4), torch.randn(5, 3), torch.randn(5, 4)
    m = Linear(W, b); m.forward(x); m.backward(g)
    close(m.db, _autograd(W, b, x, g)[2], msg='db')

def hidden_input_gradient():
    W, b, x, g = torch.randn(4, 4), torch.randn(4), torch.randn(6, 4), torch.randn(6, 4)
    m = Linear(W, b); m.forward(x)
    close(m.backward(g), _autograd(W, b, x, g)[3], msg='gradient with respect to x')

def hidden_single_example():
    W, b, x, g = torch.randn(2, 3), torch.randn(2), torch.randn(1, 3), torch.randn(1, 2)
    m = Linear(W, b); m.forward(x); m.backward(g)
    close(m.dW, torch.ger(g[0], x[0]), msg='dW for one example is an outer product')

--- hints
- A gradient always has the shape of the thing it belongs to. `dW` is `(C_out, C_in)`. You have `g` with `(B, C_out)` and `x` with `(B, C_in)`. Which product fits?
- The same bias was added to every example, so its gradient collects a contribution from each of them.
- `dW = g.T @ x`, `db = g.sum(0)`, and the gradient for `x` is `g @ W`.

--- why
For one example, $y_i = \sum_j W_{ij}x_j + b_i$, so

$$\frac{\partial L}{\partial W_{ij}} = g_i\, x_j, \qquad \frac{\partial L}{\partial x_j} = \sum_i g_i W_{ij}$$

The first is an outer product, the second a matrix product with $W$ the other way round. Over a batch the outer products add up, and $\sum_b g_{bi}x_{bj}$ is exactly `g.T @ x`.

--- walkthrough
Forward multiplies by $W^{\top}$ on the right because examples are rows. Backward multiplies by $W$, which sends each output's blame back to the inputs that fed it. The layer has to keep `x` in memory between the two passes. That is where most training memory goes.

--- mistakes
- [shape] `x.T @ g` is the right set of numbers in transposed order.
- [math] Averaging over the batch here. The loss already decided whether to average.
- [api] Not storing `x` in `forward`, so `backward` has nothing to work with.

--- faster
Forward and backward together cost three matrix products of the same size: one forward, one for `dW`, one for `dx`. This is why a training step costs about three times an inference step.

--- further
- Support inputs of shape `(B, T, C_in)` by flattening the leading axes in `backward`.
- Skip the input gradient for the first layer. How much time does that save in a two-layer network?

--- wrong math
import torch
class Linear:
    def __init__(self, W, b): self.W, self.b = W, b
    def forward(self, x):
        self.x = x
        return x @ self.W.T + self.b
    def backward(self, g):
        self.dW = g.T @ self.x / len(g)
        self.db = g.mean(0)
        return g @ self.W

--- wrong shape
import torch
class Linear:
    def __init__(self, W, b): self.W, self.b = W, b
    def forward(self, x):
        self.x = x
        return x @ self.W.T + self.b
    def backward(self, g):
        self.dW = self.x.T @ g
        self.db = g.sum(0)
        return g @ self.W

=== problem count-before-you-build
title: Count before you build
node: compose.nets
also: mix.nets shape.nets
stage: predict
load: 1/1
minutes: 4
tags: shape concept

--- brief
No code to run. Read this network and replace every `None` by your prediction.

`net = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 4))`

- `params`: how many numbers are trained, biases included?
- `relu_params`: how many of them belong to the two ReLUs?
- `out_shape`: shape of `net(x)` for a batch of 64 inputs, as a tuple.
- `params_batch_128`: how many trained numbers if the batch is 128 instead?
- `params_wide`: how many if both hidden layers get 64 units instead of 32?

--- goals
- Count parameters from the layer sizes alone
- Know what the batch size does and does not change

--- starter
ANSWERS = dict(
    params=None,
    relu_params=None,
    out_shape=None,
    params_batch_128=None,
    params_wide=None,
)

--- solution
ANSWERS = dict(
    params=(10 + 1) * 32 + (32 + 1) * 32 + (32 + 1) * 4,
    relu_params=0,
    out_shape=(64, 4),
    params_batch_128=1540,
    params_wide=(10 + 1) * 64 + (64 + 1) * 64 + (64 + 1) * 4,
)

--- tests
def _count(sizes):
    return sum((a + 1) * b for a, b in zip(sizes, sizes[1:]))

def test_params():
    eq(ANSWERS['params'], _count([10, 32, 32, 4]), 'params')

def test_relu():
    eq(ANSWERS['relu_params'], 0, 'relu_params')

def test_out_shape():
    eq(ANSWERS['out_shape'], (64, 4), 'out_shape')

def hidden_batch():
    eq(ANSWERS['params_batch_128'], _count([10, 32, 32, 4]), 'params_batch_128')

def hidden_wide():
    eq(ANSWERS['params_wide'], _count([10, 64, 64, 4]), 'params_wide')

--- hints
- `nn.Linear(a, b)` holds a weight for every pair of input and output, plus one bias per output.
- That makes `(a + 1) * b`. Add the three layers.
- Weights belong to the network, not to the data. The batch only decides how many rows go through.

--- why
A layer from $a$ to $b$ units holds $(a + 1)\,b$ numbers. Doubling the width of the hidden layers doubles both sides of the middle layer, so its count grows by almost four. In wide networks nearly all parameters sit between hidden layers.

--- walkthrough
$11\cdot 32 + 33\cdot 32 + 33\cdot 4 = 352 + 1056 + 132 = 1540$. With 64 units: $11\cdot 64 + 65\cdot 64 + 65\cdot 4 = 704 + 4160 + 260 = 5124$.

--- mistakes
- [concept] Multiplying by the batch size. All examples share the same weights.
- [math] Forgetting the biases, one per output unit.

=== problem activation-slopes
title: Four bends and their slopes
node: slope.nets
stage: component
load: 1/2
minutes: 8
tags: grad numerics math

--- brief
Write `bend(name, x)`. It returns the pair `(value, slope)` for each entry of `x`, both with the shape of `x`. The slope is your own formula. Do not call autograd.

Support four names:

- `'relu'`: $\max(0, x)$. Use slope 0 at exactly 0.
- `'sigmoid'`: $1/(1 + e^{-x})$
- `'tanh'`
- `'silu'`: $x\cdot\mathrm{sigmoid}(x)$

Values and slopes must stay finite for inputs as large as $\pm 1000$.

--- goals
- Express slopes through the values you already have
- See which functions stop passing gradient, and where

--- starter
import torch

def bend(name, x):
    raise NotImplementedError

--- solution
import torch

def bend(name, x):
    if name == 'relu':
        return x.clamp(min=0), (x > 0).to(x.dtype)
    if name == 'tanh':
        y = x.tanh()
        return y, 1 - y ** 2
    s = x.sigmoid()
    if name == 'sigmoid':
        return s, s * (1 - s)
    if name == 'silu':
        return x * s, s + x * s * (1 - s)      # product rule
    raise ValueError(name)

--- tests
def _check(name, fn):
    x = torch.linspace(-4, 4, 40).requires_grad_()
    y = fn(x)
    y.sum().backward()
    v, s = bend(name, x.detach())
    close(v, y, msg=name + ' value')
    close(s, x.grad, msg=name + ' slope')

def test_relu():
    _check('relu', torch.relu)

def test_sigmoid():
    _check('sigmoid', torch.sigmoid)

def test_tanh():
    _check('tanh', torch.tanh)

def test_silu():
    _check('silu', lambda x: x * torch.sigmoid(x))

def hidden_large_inputs():
    x = torch.tensor([-1000., -100., 100., 1000.])
    for name in ('relu', 'sigmoid', 'tanh', 'silu'):
        v, s = bend(name, x)
        true(torch.isfinite(v).all() and torch.isfinite(s).all(), name + ' gives nan or inf for large inputs.', 'numerics')

def hidden_relu_at_zero():
    close(bend('relu', torch.zeros(3))[1], torch.zeros(3), msg='relu slope at 0')

--- hints
- For sigmoid and tanh the slope can be written with the output alone.
- `torch.sigmoid` is written to survive large inputs. A hand-written `exp(x) / (1 + exp(x))` is not.
- SiLU is a product, so its slope is $s + x\cdot s(1 - s)$.

--- why
$$\sigma' = \sigma(1-\sigma), \qquad \tanh' = 1 - \tanh^2$$

The sigmoid slope is at most $1/4$, reached at 0. Ten sigmoid layers therefore multiply the gradient by at most $4^{-10}$, about one millionth. ReLU has slope exactly 1 wherever it is on. That single fact made deep networks much easier to train.

--- walkthrough
Each branch computes the value first and reuses it for the slope. Frameworks do the same: the backward of `tanh` stores the output and never looks at the input again.

--- mistakes
- [numerics] Computing $e^x/(1+e^x)$. It becomes inf / inf for $x$ near 100 in float32.
- [math] Forgetting the product rule for SiLU.
- [dtype] Returning a boolean mask as the ReLU slope.

--- further
- Add GELU. Its slope needs the density and the cumulative function of a Gaussian.
- SiLU has a negative slope for some inputs. Find where its minimum lies.

--- wrong numerics
import torch
def bend(name, x):
    if name == 'relu': return x.clamp(min=0), (x > 0).to(x.dtype)
    if name == 'tanh':
        y = x.tanh(); return y, 1 - y ** 2
    s = x.exp() / (1 + x.exp())
    if name == 'sigmoid': return s, s * (1 - s)
    return x * s, s + x * s * (1 - s)

=== problem weights-by-hand
title: Be the optimiser for once
node: compose.nets
also: slope.nets
stage: component
load: 2/1
minutes: 12
tags: logic concept

--- brief
Choose the weights of two tiny ReLU networks by thinking instead of by training. Each function returns `(W1, b1, W2, b2)` as float tensors, and the network computes

$$\mathrm{relu}(x W_1^{\top} + b_1)\,W_2^{\top} + b_2$$

- `xor_net()`: 2 inputs, **2** hidden units, 1 output. It must return exactly 0, 1, 1, 0 for `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`.
- `hat_net()`: 1 input, **3** hidden units, 1 output. It must be 0 for $x\le 0$ and for $x \ge 1$, and rise in a straight line to 1 at $x = 0.5$, then fall in a straight line.

Weights have shape `(outputs, inputs)`.

--- goals
- See that a hidden ReLU layer adds up hinges
- Understand why one hidden layer can draw any curve

--- starter
import torch

def net(x, W1, b1, W2, b2):
    return torch.relu(x @ W1.T + b1) @ W2.T + b2

def xor_net():
    raise NotImplementedError

def hat_net():
    raise NotImplementedError

--- solution
import torch

def net(x, W1, b1, W2, b2):
    return torch.relu(x @ W1.T + b1) @ W2.T + b2

def xor_net():
    # h1 = relu(a + b) counts the ones, h2 = relu(a + b - 1) fires only for (1, 1)
    W1 = torch.tensor([[1., 1.], [1., 1.]])
    b1 = torch.tensor([0., -1.])
    return W1, b1, torch.tensor([[1., -2.]]), torch.zeros(1)

def hat_net():
    # a hinge at 0, one at 0.5 and one at 1; the output weights are changes of slope
    W1 = torch.ones(3, 1)
    b1 = torch.tensor([0., -0.5, -1.])
    return W1, b1, torch.tensor([[2., -4., 2.]]), torch.zeros(1)

--- tests
def _net(x, p):
    W1, b1, W2, b2 = p
    return torch.relu(x @ W1.T + b1) @ W2.T + b2

def test_xor():
    x = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    close(_net(x, xor_net()), torch.tensor([[0.], [1.], [1.], [0.]]), msg='xor')

def test_hat_at_five_points():
    x = torch.tensor([[-1.], [0.], [.5], [1.], [2.]])
    close(_net(x, hat_net()), torch.tensor([[0.], [0.], [1.], [0.], [0.]]), msg='hat')

def hidden_hat_is_straight_between():
    x = torch.linspace(-2, 3, 101)[:, None]
    close(_net(x, hat_net()), (1 - (x - .5).abs() * 2).clamp(min=0), msg='hat on a fine grid')

def hidden_sizes():
    shape(xor_net()[0], (2, 2), 'xor W1')
    shape(hat_net()[0], (3, 1), 'hat W1')

--- hints
- One hidden unit $\mathrm{relu}(x - c)$ is a hinge: flat up to $c$, then a line. Its output weight is the change of slope at $c$.
- The hat needs slope $+2$ from 0, slope $-2$ from 0.5 and slope 0 from 1. What are the three changes?
- For XOR, count the ones with $h_1 = \mathrm{relu}(a + b)$. That gives 0, 1, 1, 2. Which second hinge can pull only the last value down to 0?

--- why
The output of a one-hidden-layer ReLU network is a sum of hinges:

$$f(x) = \sum_i w_i\,\mathrm{relu}(x - c_i)$$

Any continuous curve can be approximated by short straight pieces, and every corner costs one unit. That is universal approximation. It says a solution exists. It says nothing about whether training finds it.

--- walkthrough
The hat's slope changes are $+2$, $-4$ and $+2$, at 0, 0.5 and 1. XOR uses the same trick along the direction $a+b$: slope $+1$ from 0, then a change of $-2$ at 1, so the value at 2 falls back to 0.

--- mistakes
- [logic] Setting the slope change at 0.5 to $-2$. That only cancels the first slope, and the curve stays flat at 1.
- [sign] Writing the hinge position as a positive bias. A hinge at $c$ needs $b = -c$.

--- further
- Approximate $\sin(x)$ on $[0, 2\pi]$ with 10 hinges placed by hand, then let gradient descent move them.
- A second hidden layer can fold a hat onto itself. How many teeth can two layers of 3 units draw?

--- wrong logic
import torch
def xor_net():
    return torch.tensor([[1., 1.], [1., 1.]]), torch.tensor([0., -1.]), torch.tensor([[1., -1.]]), torch.zeros(1)
def hat_net():
    return torch.ones(3, 1), torch.tensor([0., -.5, -1.]), torch.tensor([[2., -2., 0.]]), torch.zeros(1)

=== problem one-batch-not-n
title: Two hundred trips or one
node: shape.nets
also: compose.nets
stage: optimize
load: 1/2
minutes: 6
tags: perf shape

--- brief
`classify(X, Ws, bs)` runs a ReLU network on every row of `X` and returns the class with the highest score for each row, as an int64 tensor of shape $(\ax{B},)$.

- `X` is $(\ax{B}, \ax{C})$.
- `Ws[k]` is `(outputs, inputs)`, `bs[k]` is `(outputs,)`. ReLU follows every layer except the last.

The code is correct but sends one example at a time through the network. Rewrite it so that the whole batch goes through each layer at once. A loop over *layers* is fine. A loop over *examples* is not.

--- goals
- Treat the batch as just another axis that comes along for the ride
- Spot loops over data that a matrix product already contains

--- starter
import torch

def classify(X, Ws, bs):
    out = []
    for x in X:                                # one example at a time
        for k, (W, b) in enumerate(zip(Ws, bs)):
            x = W @ x + b
            if k < len(Ws) - 1:
                x = torch.relu(x)
        out.append(x.argmax())
    return torch.stack(out)

--- solution
import torch

def classify(X, Ws, bs):
    for k, (W, b) in enumerate(zip(Ws, bs)):
        X = X @ W.T + b                        # (B, C_in) -> (B, C_out)
        if k < len(Ws) - 1:
            X = torch.relu(X)
    return X.argmax(dim=-1)                    # one class per row

--- tests
def _net():
    sizes = [6, 16, 16, 5]
    return [torch.randn(b, a) for a, b in zip(sizes, sizes[1:])], [torch.randn(b) for b in sizes[1:]]

def test_same_answers():
    Ws, bs = _net()
    X = torch.randn(40, 6)
    got = classify(X, Ws, bs)
    shape(got, (40,), 'one class per example')
    close(got, ref.classify(X, Ws, bs), msg='predicted classes')

def test_no_loop_over_examples():
    Ws, bs = _net()
    n = ops(lambda: classify(torch.randn(200, 6), Ws, bs))
    true(n < 80, 'Used %d torch operations for 200 examples. A batched version needs about 15.' % n, 'perf')

def hidden_batch_of_one():
    Ws, bs = _net()
    X = torch.randn(1, 6)
    close(classify(X, Ws, bs), ref.classify(X, Ws, bs), msg='batch of one')

--- hints
- Replace the column vector `x` by the matrix of rows `X`. What must happen to `W`?
- `W @ x` for one column becomes `X @ W.T` for many rows.
- After the last layer, `argmax` has to run over the class axis only: `dim=-1`.

--- why
$y_b = W x_b + b$ for every $b$ is the single product $Y = XW^{\top} + b$. The multiplications are the same. What disappears is the overhead: hundreds of Python calls, and a memory system that never gets a long run of work.

--- walkthrough
The bias has shape `(outputs,)` and broadcasts over the rows. ReLU works on each entry, so it does not care about the batch. Only `argmax` has to be told which axis holds the classes.

--- mistakes
- [shape] `W @ X` fails, or silently pairs examples with features when the sizes happen to match.
- [index] `argmax()` without `dim` returns one number for the whole batch.

--- faster
On a phone the gain is around a factor of ten or more. On a GPU, where starting an operation costs far more than doing it, it is often a factor of hundreds.

--- further
- Let `X` have shape `(B, T, C)`. Which line has to change?

=== problem head-report
title: What did the classifier say?
node: score.nets
also: shape.nets
stage: component
load: 2/1
minutes: 8
tags: index shape

--- brief
A network returned `logits` of shape $(\ax{B}, \ax{V})$ and the correct classes are `y` of shape $(\ax{B},)$. Write `head_report(logits, y, k=5)` and return a dict of plain Python floats:

- `'acc'`: share of examples whose highest logit is the correct class.
- `'topk'`: share of examples whose correct class is among the `k` highest logits.
- `'p_true'`: mean probability the model gave to the correct class.

No loops over examples.

--- goals
- Read predictions, rankings and probabilities from the same logits
- Pick one entry per row with integer indexing

--- starter
import torch

def head_report(logits, y, k=5):
    raise NotImplementedError

--- solution
import torch

def head_report(logits, y, k=5):
    rows = torch.arange(len(y))
    top = logits.topk(k, dim=-1).indices                    # (B, k)
    return {
        'acc': (logits.argmax(-1) == y).float().mean().item(),
        'topk': (top == y[:, None]).any(-1).float().mean().item(),
        'p_true': logits.softmax(-1)[rows, y].mean().item(),
    }

--- tests
def test_small_example():
    logits = torch.tensor([[3., 2., 0., 0.], [0., 1., 4., 3.], [1., 2., 3., 4.]])
    y = torch.tensor([0, 3, 0])
    r = head_report(logits, y, k=2)
    close(r['acc'], 1 / 3, msg='acc')
    close(r['topk'], 2 / 3, msg='topk')

def test_probability_of_the_right_class():
    logits, y = torch.randn(8, 5), torch.randint(5, (8,))
    want = sum(logits[i].softmax(0)[y[i]].item() for i in range(8)) / 8
    close(head_report(logits, y, k=2)['p_true'], want, msg='p_true')

def hidden_plain_floats():
    r = head_report(torch.randn(4, 6), torch.randint(6, (4,)), k=3)
    true(all(type(v) is float for v in r.values()), 'Return Python floats. Use .item().', 'api')

def hidden_top_one_is_accuracy():
    logits, y = torch.randn(50, 7), torch.randint(7, (50,))
    r = head_report(logits, y, k=1)
    close(r['topk'], r['acc'], msg='top-1 must equal accuracy')

def hidden_top_all_is_one():
    logits, y = torch.randn(50, 7), torch.randint(7, (50,))
    close(head_report(logits, y, k=7)['topk'], 1.0, msg='top-V')

--- hints
- `argmax` does not need probabilities. Softmax keeps the order.
- `topk(...).indices` is `(B, k)` and `y` is `(B,)`. Give `y` an axis of size 1 so that it broadcasts.
- `probs[torch.arange(B), y]` takes one entry from every row.

--- why
Softmax is increasing in each logit relative to the others, so it never changes the ranking. Accuracy and top-k can be read from raw logits. The probability of the correct class needs the softmax. Its negative logarithm is the loss.

--- walkthrough
`(top == y[:, None])` compares each correct class with its own `k` candidates. At most one of them matches, so `any` and `sum` agree.

--- mistakes
- [index] `probs[:, y]` returns a `(B, B)` matrix: every example against every label.
- [shape] `top == y` tries to line up `k` with `B`. It fails, or compares the wrong things when they are equal.

--- further
- Return the ten most confident mistakes. They are the fastest way to find wrong labels.

--- wrong logic
import torch
def head_report(logits, y, k=5):
    p = logits.softmax(-1)
    return {'acc': (p.argmax(-1) == y).float().mean().item(),
            'topk': (logits.topk(k, -1).indices == y[:, None]).float().mean().item(),
            'p_true': p[:, y].mean().item()}

=== problem cross-entropy-from-logits
title: Cross-entropy that survives real logits
node: surprise.nets
also: surprise.torch score.nets
stage: scratch
load: 3/2
minutes: 14
tags: numerics index math

--- brief
Write the loss used by nearly every classifier and language model.

`cross_entropy(logits, y, ignore_index=-100)`

- `logits` is $(\ax{B}, \ax{V})$, `y` is $(\ax{B},)$ with integer classes.
- For each kept example the loss is $-\log \mathrm{softmax}(z)_y$.
- Rows whose label equals `ignore_index` count neither in the sum nor in the average.
- Return the mean over the **kept** rows. If no row is kept, return 0.

Logits can be as large as 1000. Allowed: `exp`, `log`, `max`, sums, indexing. Not allowed: `F.cross_entropy`, `log_softmax`, `logsumexp`.

--- goals
- Never compute a probability only to take its logarithm
- Average over what counts, not over the batch size

--- starter
import torch

def cross_entropy(logits, y, ignore_index=-100):
    raise NotImplementedError

--- solution
import torch

def cross_entropy(logits, y, ignore_index=-100):
    keep = y != ignore_index
    logits, y = logits[keep], y[keep]
    if len(y) == 0:
        return logits.sum() * 0.                             # 0, still attached to the graph
    z = logits - logits.max(dim=-1, keepdim=True).values     # the largest entry is now 0
    log_norm = z.exp().sum(dim=-1).log()
    return (log_norm - z[torch.arange(len(y)), y]).mean()

--- tests
def test_two_classes():
    # logits 0 and 0: probability one half, loss log 2
    close(cross_entropy(torch.zeros(1, 2), torch.tensor([1])), 0.693147, msg='two equal logits')

def test_matches_torch():
    import torch.nn.functional as TF
    z, y = torch.randn(6, 5), torch.randint(5, (6,))
    close(cross_entropy(z, y), TF.cross_entropy(z, y), msg='random logits')

def test_ignored_rows():
    z = torch.randn(6, 5)
    y = torch.tensor([1, -100, 2, -100, -100, 0])
    close(cross_entropy(z, y), cross_entropy(z[[0, 2, 5]], y[[0, 2, 5]]), msg='ignored rows must not change the average')

def hidden_huge_logits():
    z = torch.tensor([[1000., 0.], [0., 1000.], [-1000., -1001.]])
    close(cross_entropy(z, torch.tensor([0, 0, 0])), (0. + 1000. + 0.313262) / 3, tol=1e-3, msg='logits of size 1000')

def hidden_gradient():
    z = torch.randn(4, 3, requires_grad=True)
    y = torch.tensor([2, -100, 0, 1])
    cross_entropy(z, y).backward()
    want = z.detach().softmax(-1)
    want[torch.arange(4), y.clamp(min=0)] -= 1
    want[1] = 0
    close(z.grad, want / 3, msg='gradient, softmax minus one-hot over kept rows')

def hidden_nothing_kept():
    close(cross_entropy(torch.randn(2, 3), torch.tensor([-100, -100])), 0., msg='no row kept')

--- hints
- Write $\log\mathrm{softmax}(z)_y = z_y - \log\sum_j e^{z_j}$. The only dangerous part is the sum of exponentials.
- Subtracting the same number from every logit does not change the softmax. Which number makes every exponent at most 0?
- Select the kept rows first: `keep = y != ignore_index`. The mean is then automatically over the right count.

--- why
$$L = -z_y + \log\sum_j e^{z_j}$$

With $m = \max_j z_j$, the sum becomes $m + \log\sum_j e^{z_j - m}$. Every exponent is now at most 0, so nothing overflows, and one term equals 1, so the log never sees 0.

The gradient is $\mathrm{softmax}(z) - \mathrm{onehot}(y)$. It is bounded, however wrong the model is.

--- walkthrough
Filtering first keeps the rest of the function free of special cases. `z[arange, y]` picks one shifted logit per row. The loss is the gap between the soft maximum and the logit of the correct class.

--- mistakes
- [numerics] `softmax(...).log()`. A probability below about $10^{-45}$ becomes 0 and its log $-\infty$.
- [math] Dividing by the batch size although some rows are ignored. The loss then shrinks as you add padding.
- [index] Indexing with the label $-100$ before filtering.

--- faster
`F.cross_entropy(logits, y)` does all this in one fused operation, and `ignore_index=-100` is its default.

--- further
- Add `label_smoothing`: the target becomes $(1-\varepsilon)$ on the correct class plus $\varepsilon/\ax{V}$ everywhere.

--- wrong numerics
import torch
def cross_entropy(logits, y, ignore_index=-100):
    keep = y != ignore_index
    logits, y = logits[keep], y[keep]
    if len(y) == 0: return torch.tensor(0.)
    p = logits.exp() / logits.exp().sum(-1, keepdim=True)
    return -p[torch.arange(len(y)), y].log().mean()

--- wrong math
import torch
def cross_entropy(logits, y, ignore_index=-100):
    keep = y != ignore_index
    n = len(y)
    logits, y = logits[keep], y[keep]
    z = logits - logits.max(-1, keepdim=True).values
    return (z.exp().sum(-1).log() - z[torch.arange(len(y)), y]).sum() / n

=== problem two-layer-gradients
title: Every gradient of a two-layer network
node: chain.nets
also: surprise.nets slope.nets
stage: scratch
load: 4/3
minutes: 22
tags: shape math grad

--- brief
A classifier with one hidden layer, examples in rows:

$$h = \mathrm{relu}(x W_1^{\top} + b_1), \qquad z = h W_2^{\top} + b_2$$

The loss is the **mean** cross-entropy over the batch.

Write `gradients(x, y, W1, b1, W2, b2)`. Return `(loss, grads)`, where `grads` is a dict with the keys `'W1'`, `'b1'`, `'W2'`, `'b2'`.

- `x` is $(\ax{B}, C_{in})$, `y` is $(\ax{B},)$.
- `W1` is `(C_hidden, C_in)`, `W2` is `(V, C_hidden)`.

Do not use autograd. `log_softmax` is allowed.

--- goals
- Walk back through a network one line at a time
- Turn each forward line into one backward line

--- starter
import torch

def gradients(x, y, W1, b1, W2, b2):
    B = len(x)
    # forward: keep every intermediate value you will need again

    # backward: start with the gradient of the loss with respect to z
    raise NotImplementedError

--- solution
import torch

def gradients(x, y, W1, b1, W2, b2):
    B = len(x)
    rows = torch.arange(B)
    # forward
    a = x @ W1.T + b1                       # (B, C_hidden)
    h = a.clamp(min=0)
    z = h @ W2.T + b2                       # (B, V)
    logp = z.log_softmax(-1)
    loss = -logp[rows, y].mean()
    # backward, last line first
    dz = logp.exp()                         # softmax minus one-hot
    dz[rows, y] -= 1
    dz = dz / B                             # the loss is a mean
    dW2, db2 = dz.T @ h, dz.sum(0)
    dh = dz @ W2                            # (B, C_hidden)
    da = dh * (a > 0)                       # the gate that was open lets the gradient through
    dW1, db1 = da.T @ x, da.sum(0)
    return loss, {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}

--- tests
def _setup(B=6, C=4, H=8, V=3):
    P = {'W1': torch.randn(H, C), 'b1': torch.randn(H), 'W2': torch.randn(V, H), 'b2': torch.randn(V)}
    return torch.randn(B, C), torch.randint(V, (B,)), P

def _auto(x, y, P):
    import torch.nn.functional as TF
    P = {k: v.clone().requires_grad_() for k, v in P.items()}
    h = (x @ P['W1'].T + P['b1']).relu()
    loss = TF.cross_entropy(h @ P['W2'].T + P['b2'], y)
    loss.backward()
    return loss.detach(), {k: v.grad for k, v in P.items()}

def test_loss():
    x, y, P = _setup()
    close(gradients(x, y, **P)[0], _auto(x, y, P)[0], msg='loss')

def test_last_layer():
    x, y, P = _setup()
    g, w = gradients(x, y, **P)[1], _auto(x, y, P)[1]
    close(g['b2'], w['b2'], msg='b2')
    close(g['W2'], w['W2'], msg='W2')

def test_first_layer():
    x, y, P = _setup()
    g, w = gradients(x, y, **P)[1], _auto(x, y, P)[1]
    close(g['b1'], w['b1'], msg='b1')
    close(g['W1'], w['W1'], msg='W1')

def hidden_square_sizes():
    x, y, P = _setup(4, 4, 4, 4)
    g, w = gradients(x, y, **P)[1], _auto(x, y, P)[1]
    for k in w:
        close(g[k], w[k], msg=k + ' when all sizes are equal')

def hidden_inputs_untouched():
    x, y, P = _setup()
    before = {k: v.clone() for k, v in P.items()}
    gradients(x, y, **P)
    for k in P:
        close(P[k], before[k], msg=k + ' must not be modified')

--- hints
- The gradient of the mean cross-entropy with respect to the logits is $(\mathrm{softmax}(z) - \mathrm{onehot}(y))/B$.
- You already know the backward pass of a linear layer: `g.T @ input` for the weight, `g.sum(0)` for the bias, `g @ W` for the input.
- ReLU passes the gradient where its input was positive: `da = dh * (a > 0)`. Then the first layer is the same linear rule again, with `x` as input.

--- why
Name the gradient of the loss with respect to a value $v$ as $\bar v$. Each forward line gives one backward line:

$$\bar z = (p - \mathrm{onehot}(y))/B$$
$$\bar W_2 = \bar z^{\top} h, \qquad \bar h = \bar z\, W_2$$
$$\bar a = \bar h \odot [a > 0], \qquad \bar W_1 = \bar a^{\top} x$$

--- walkthrough
Read the backward half from top to bottom next to the forward half from bottom to top. Each line uses only the gradient that just arrived and a value saved on the way forward: `h`, `a`, `x`. That is all backpropagation is, in any framework.

--- mistakes
- [math] Forgetting `/ B`. Every gradient is then too large by the batch size.
- [grad] Applying the ReLU mask to `h`'s sign after a bug has made it negative, or masking with `dh > 0`. The gate depends on the *forward* value.
- [shape] With equal sizes a transposed gradient has the right shape and the wrong meaning. One hidden test checks this.

--- faster
The backward pass costs roughly twice the forward pass: each linear layer needs one product for its weight and one for its input.

--- further
- Verify one entry of `W1` with a finite difference.
- Replace ReLU by tanh. Exactly one line changes. Which value do you then need to keep?

--- wrong math
import torch
def gradients(x, y, W1, b1, W2, b2):
    r = torch.arange(len(x))
    a = x @ W1.T + b1; h = a.clamp(min=0); z = h @ W2.T + b2
    lp = z.log_softmax(-1); loss = -lp[r, y].mean()
    dz = lp.exp(); dz[r, y] -= 1
    da = (dz @ W2) * (a > 0)
    return loss, {'W1': da.T @ x, 'b1': da.sum(0), 'W2': dz.T @ h, 'b2': dz.sum(0)}

--- wrong logic
import torch
def gradients(x, y, W1, b1, W2, b2):
    B = len(x); r = torch.arange(B)
    a = x @ W1.T + b1; h = a.clamp(min=0); z = h @ W2.T + b2
    lp = z.log_softmax(-1); loss = -lp[r, y].mean()
    dz = lp.exp(); dz[r, y] -= 1; dz = dz / B
    da = dz @ W2
    return loss, {'W1': da.T @ x, 'b1': da.sum(0), 'W2': dz.T @ h, 'b2': dz.sum(0)}

=== problem layer-stack
title: A tiny framework with real layers
node: chain.nets
also: compose.nets descend.nets
stage: combine
load: 4/4
minutes: 30
tags: grad shape api

--- brief
Turn backpropagation into a system. Every layer has `forward(x)`, `backward(g)` and a list `params` of `[value, grad]` pairs.

Implement:

- `Linear(c_in, c_out)`: weight `(c_out, c_in)` drawn from a normal distribution with standard deviation $\sqrt{2/c_{in}}$, bias zero. `params` holds two pairs, weight first.
- `ReLU()` and `Tanh()`: `params` is empty.
- `Net(layers)`: `forward`, `backward`, and `params`, the pairs of all layers in order.
- `softmax_loss(z, y)`: return `(loss, dz)`, the mean cross-entropy and its gradient with respect to `z`.
- `sgd(net, lr)`: update every value **in place**.

`backward` overwrites gradients from the previous call. No autograd anywhere.

--- goals
- Give every layer the same small interface, so that any depth works
- See what `nn.Module` and `loss.backward()` do for you

--- starter
import torch

class Linear:
    def __init__(self, c_in, c_out):
        raise NotImplementedError
    def forward(self, x):
        raise NotImplementedError
    def backward(self, g):
        raise NotImplementedError

class ReLU:
    pass

class Tanh:
    pass

class Net:
    def __init__(self, layers):
        self.layers = layers

def softmax_loss(z, y):
    raise NotImplementedError

def sgd(net, lr):
    raise NotImplementedError

--- solution
import torch

class Linear:
    def __init__(self, c_in, c_out):
        W = torch.randn(c_out, c_in) * (2 / c_in) ** 0.5
        b = torch.zeros(c_out)
        self.params = [[W, torch.zeros_like(W)], [b, torch.zeros_like(b)]]
    def forward(self, x):
        self.x = x
        (W, _), (b, _) = self.params
        return x @ W.T + b
    def backward(self, g):
        w, b = self.params
        w[1] = g.T @ self.x
        b[1] = g.sum(0)
        return g @ w[0]

class ReLU:
    params = []
    def forward(self, x):
        self.on = x > 0
        return x * self.on
    def backward(self, g):
        return g * self.on

class Tanh:
    params = []
    def forward(self, x):
        self.y = x.tanh()
        return self.y
    def backward(self, g):
        return g * (1 - self.y ** 2)

class Net:
    def __init__(self, layers):
        self.layers = layers
    @property
    def params(self):
        return [p for l in self.layers for p in l.params]
    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x
    def backward(self, g):
        for l in reversed(self.layers):
            g = l.backward(g)
        return g

def softmax_loss(z, y):
    rows = torch.arange(len(y))
    logp = z.log_softmax(-1)
    dz = logp.exp()
    dz[rows, y] -= 1
    return -logp[rows, y].mean(), dz / len(y)

def sgd(net, lr):
    for p in net.params:
        p[0] -= lr * p[1]

--- tests
def _net():
    return Net([Linear(3, 8), Tanh(), Linear(8, 8), ReLU(), Linear(8, 4)])

def _auto(net, x, y):
    import torch.nn.functional as TF
    ps = [p[0].clone().requires_grad_() for p in net.params]
    x = x.clone().requires_grad_()
    h = (x @ ps[0].T + ps[1]).tanh()
    h = (h @ ps[2].T + ps[3]).relu()
    loss = TF.cross_entropy(h @ ps[4].T + ps[5], y)
    loss.backward()
    return loss.detach(), [p.grad for p in ps], x.grad

def test_parameter_list():
    net = _net()
    eq([tuple(p[0].shape) for p in net.params], [(8, 3), (8,), (8, 8), (8,), (4, 8), (4,)], 'parameter shapes')

def test_loss_and_its_gradient():
    z, y = torch.randn(5, 4), torch.randint(4, (5,))
    loss, dz = softmax_loss(z, y)
    p = z.softmax(-1); p[torch.arange(5), y] -= 1
    close(dz, p / 5, msg='dz')

def test_gradients_match_autograd():
    net, x, y = _net(), torch.randn(6, 3), torch.randint(4, (6,))
    loss, dz = softmax_loss(net.forward(x), y)
    net.backward(dz)
    want_loss, want, _ = _auto(net, x, y)
    close(loss, want_loss, msg='loss')
    for i, (p, w) in enumerate(zip(net.params, want)):
        close(p[1], w, msg='gradient of parameter %d' % i)

def test_it_learns():
    torch.manual_seed(1)
    net = Net([Linear(2, 32), ReLU(), Linear(32, 2)])
    x = torch.randn(200, 2)
    y = (x[:, 0] * x[:, 1] > 0).long()
    for _ in range(200):
        loss, dz = softmax_loss(net.forward(x), y)
        net.backward(dz)
        sgd(net, 0.5)
    true(loss < 0.25, 'After 200 steps on the four-quadrant problem the loss is %.3f. It should be below 0.25.' % loss)

def hidden_input_gradient():
    net, x, y = _net(), torch.randn(6, 3), torch.randint(4, (6,))
    _, dz = softmax_loss(net.forward(x), y)
    close(net.backward(dz), _auto(net, x, y)[2], msg='gradient with respect to the input')

def hidden_gradients_do_not_pile_up():
    net, x, y = _net(), torch.randn(6, 3), torch.randint(4, (6,))
    _, dz = softmax_loss(net.forward(x), y)
    net.backward(dz); first = net.params[0][1].clone()
    net.backward(dz)
    true(torch.allclose(net.params[0][1], first), 'A second backward changed the gradient. Overwrite the old gradient instead of adding to it.', 'grad')

def hidden_initial_scale():
    s = Linear(400, 300).params[0][0].std().item()
    true(abs(s - (2 / 400) ** .5) < .003, 'The weight has standard deviation %.4f, expected about %.4f. The scale depends on the number of inputs.' % (s, (2 / 400) ** .5), 'init')

--- hints
- Each layer saves exactly one tensor in `forward`: the input for `Linear`, the mask for `ReLU`, the output for `Tanh`.
- `Net.backward` is `forward` with the order reversed and `g` in the role of `x`.
- For `sgd`, `p[0] -= lr * p[1]` changes the tensor itself. `W = W - ...` would only make a new local name.

--- why
A network is $f_n\circ\dots\circ f_1$. Its gradient is the product of the local slopes, multiplied from the loss backwards:

$$\bar x = \bar z\, J_n\, J_{n-1}\cdots J_1$$

No layer ever builds its Jacobian. It only needs to multiply a row vector by it, and for each layer type that is a cheap line of code.

--- walkthrough
The loss is the only place that knows about labels and about averaging. The layers know nothing about each other. Because of this separation you can add a layer type without touching anything else.

--- mistakes
- [grad] Running `backward` over the layers in forward order.
- [api] Sharing one `params = []` list between layers and then appending to it. All layers of that class would see the same list.
- [math] Using the derivative $1 - x^2$ for tanh. It is $1 - \tanh(x)^2$, written with the *output*.

--- faster
Real frameworks add three things: a graph recorded at run time, gradients that add up when a value is used twice, and kernels that fuse several steps.

--- further
- Add a `Residual(layers)` container whose backward adds two gradients.
- Add dropout. What must `forward` remember?

--- wrong grad
import torch
class Linear(object):
    def __init__(self, i, o):
        self.params = [[torch.randn(o, i) * (2 / i) ** .5, torch.zeros(o, i)], [torch.zeros(o), torch.zeros(o)]]
    def forward(self, x):
        self.x = x; return x @ self.params[0][0].T + self.params[1][0]
    def backward(self, g):
        self.params[0][1] += g.T @ self.x; self.params[1][1] += g.sum(0)
        return g @ self.params[0][0]
class ReLU:
    params = []
    def forward(self, x): self.on = x > 0; return x * self.on
    def backward(self, g): return g * self.on
class Tanh:
    params = []
    def forward(self, x): self.y = x.tanh(); return self.y
    def backward(self, g): return g * (1 - self.y ** 2)
class Net:
    def __init__(self, layers): self.layers = layers
    @property
    def params(self): return [p for l in self.layers for p in l.params]
    def forward(self, x):
        for l in self.layers: x = l.forward(x)
        return x
    def backward(self, g):
        for l in reversed(self.layers): g = l.backward(g)
        return g
def softmax_loss(z, y):
    r = torch.arange(len(y)); lp = z.log_softmax(-1); d = lp.exp(); d[r, y] -= 1
    return -lp[r, y].mean(), d / len(y)
def sgd(net, lr):
    for p in net.params: p[0] -= lr * p[1]

=== problem softmax-regression-gaps
title: Learn digits with one matrix
node: descend.nets
also: surprise.nets shape.nets
stage: complete
load: 2/2
minutes: 10
tags: sign math logic

--- brief
A single linear layer can already read digits. Fill the four gaps marked `...` so that `train(x, y, steps, lr)` learns a weight `W` of shape `(C, V)` and a bias `b` by plain gradient descent on the whole batch, with no autograd.

- `x` is $(\ax{B}, \ax{C})$, `y` holds classes from 0 to `V - 1`.
- Start from zeros. Return `(W, b, losses)`, where `losses` holds the mean cross-entropy **before** each update.

Note that here `W` is `(C, V)`, so scores are `x @ W`.

--- goals
- See the whole learning loop without any framework
- Connect "softmax minus one-hot" to what an update does to a class

--- starter
import torch

def train(x, y, V=10, steps=100, lr=1.0):
    B, C = x.shape
    W, b = torch.zeros(C, V), torch.zeros(V)
    onehot = torch.eye(V)[y]                    # (B, V)
    losses = []
    for _ in range(steps):
        logp = (x @ W + b).log_softmax(-1)      # (B, V)
        losses.append(...)                      # mean surprise of the correct class, a float
        dz = ...                                # gradient of the mean loss for the logits
        W -= ...
        b -= ...
    return W, b, losses

--- solution
import torch

def train(x, y, V=10, steps=100, lr=1.0):
    B, C = x.shape
    W, b = torch.zeros(C, V), torch.zeros(V)
    onehot = torch.eye(V)[y]                    # (B, V)
    losses = []
    for _ in range(steps):
        logp = (x @ W + b).log_softmax(-1)      # (B, V)
        losses.append(-(onehot * logp).sum(-1).mean().item())
        dz = (logp.exp() - onehot) / B
        W -= lr * x.T @ dz
        b -= lr * dz.sum(0)
    return W, b, losses

--- tests
def test_first_loss_is_log_v():
    x, y = torch.randn(20, 5), torch.randint(4, (20,))
    close(train(x, y, V=4, steps=1)[2][0], 1.386294, msg='with zero weights every class gets 1/4, so the loss is log 4')

def test_one_step():
    x, y = torch.randn(20, 5), torch.randint(4, (20,))
    W, b, _ = train(x, y, V=4, steps=1, lr=0.5)
    w2, b2, _ = ref.train(x, y, V=4, steps=1, lr=0.5)
    close(W, w2, msg='W after one step')
    close(b, b2, msg='b after one step')

def test_reads_digits():
    import lab
    x, y = lab.digits()
    W, b, losses = train(x.flatten(1), y, steps=100, lr=1.0)
    xt, yt = lab.digits('test')
    acc = ((xt.flatten(1) @ W + b).argmax(-1) == yt).float().mean().item()
    true(acc > 0.85, 'Only %.2f of the test digits are right. One matrix should reach more than 0.85.' % acc)

def hidden_loss_goes_down():
    x, y = torch.randn(50, 5), torch.randint(3, (50,))
    l = train(x, y, V=3, steps=30, lr=0.5)[2]
    eq(len(l), 30, 'number of recorded losses')
    true(all(p >= q for p, q in zip(l, l[1:])), 'The loss went up. Check the sign of the update.', 'sign')

--- hints
- The surprise of the correct class is one entry of `-logp` per row. `onehot * logp` keeps exactly that entry.
- The gradient for the logits is predicted probability minus target, divided by `B`.
- `W` is `(C, V)`. You have `x` as `(B, C)` and `dz` as `(B, V)`, so the product is `x.T @ dz`.

--- why
$$\bar W = x^{\top}(p - \mathrm{onehot}(y))/B$$

For the correct class $p - 1$ is negative, so the update *adds* a bit of the image to that class's column. For wrong classes it subtracts a bit, in proportion to how strongly the model believed them. Once $p$ matches the labels, nothing moves.

--- walkthrough
Each column of `W` is a template for one digit, and a score is the dot product of the image with that template. Use `lab.show(W[:, 3].view(8, 8))` to see what the model thinks a three looks like.

--- mistakes
- [sign] Adding the gradient climbs the loss.
- [math] Leaving out `/ B`, so the step size depends on how much data you have.

--- further
- Zero is a fine start here but not for a deeper network. Why?

--- wrong sign
import torch
def train(x, y, V=10, steps=100, lr=1.0):
    B, C = x.shape
    W, b = torch.zeros(C, V), torch.zeros(V)
    o = torch.eye(V)[y]; L = []
    for _ in range(steps):
        lp = (x @ W + b).log_softmax(-1)
        L.append(-(o * lp).sum(-1).mean().item())
        d = (o - lp.exp()) / B
        W -= lr * x.T @ d; b -= lr * d.sum(0)
    return W, b, L
