=== problem rnn-unrolled
title: One cell, every step
node: share.seq
also: compose.torch
stage: torch
load: 3/2
minutes: 14
tags: shape logic api

--- brief
Build a recurrent network that matches `nn.RNN(C, D, batch_first=True)`.

$$h_t = \tanh(W x_t + U h_{t-1} + b)$$

- `RNN(C, D)` has `self.W = nn.Linear(C, D)` (with bias) and `self.U = nn.Linear(D, D, bias=False)`.
- `forward(x, h=None, mask=None)`: `x` is $(\ax{B}, \ax{T}, \ax{C})$, `h` is $(\ax{B}, D)$, zeros when missing. Return `(out, h)` with all states $(\ax{B}, \ax{T}, D)$ and the final state $(\ax{B}, D)$.
- With `mask` $(\ax{B}, \ax{T})$, bool: where it is `False` the state is **carried over unchanged**, so the returned `h` is the state after the last real token.
- `load(rnn)` copies the weights of an `nn.RNN` with one layer. It has `weight_ih_l0`, `weight_hh_l0`, `bias_ih_l0` and `bias_hh_l0`.

--- goals
- Reuse the same weights at every position in time
- Handle padding inside a recurrence

--- starter
import torch
import torch.nn as nn

class RNN(nn.Module):
    def __init__(self, C, D):
        super().__init__()
        self.W = nn.Linear(C, D)
        self.U = nn.Linear(D, D, bias=False)

    def forward(self, x, h=None, mask=None):
        raise NotImplementedError

    @torch.no_grad()
    def load(self, rnn):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class RNN(nn.Module):
    def __init__(self, C, D):
        super().__init__()
        self.W = nn.Linear(C, D)
        self.U = nn.Linear(D, D, bias=False)

    def forward(self, x, h=None, mask=None):
        B, T, _ = x.shape
        if h is None:
            h = x.new_zeros(B, self.U.in_features)
        wx = self.W(x)                                  # (B, T, D): does not depend on time order
        out = []
        for t in range(T):
            new = torch.tanh(wx[:, t] + self.U(h))
            h = new if mask is None else torch.where(mask[:, t, None], new, h)
            out.append(h)
        return torch.stack(out, dim=1), h

    @torch.no_grad()
    def load(self, rnn):
        self.W.weight.copy_(rnn.weight_ih_l0)
        self.W.bias.copy_(rnn.bias_ih_l0 + rnn.bias_hh_l0)     # torch keeps two biases that are only ever added
        self.U.weight.copy_(rnn.weight_hh_l0)

--- tests
def test_matches_torch():
    t = nn.RNN(5, 7, batch_first=True)
    m = RNN(5, 7); m.load(t)
    x = torch.randn(3, 6, 5)
    out, h = m(x)
    a, b = t(x)
    close(out, a, msg='all states')
    close(h, b[0], msg='final state')

def test_continues_from_a_state():
    m, x = RNN(4, 6), torch.randn(2, 8, 4)
    whole, _ = m(x)
    first, h = m(x[:, :3])
    second, _ = m(x[:, 3:], h)
    close(torch.cat([first, second], 1), whole, msg='two halves against the whole')

def test_padding_carries_the_state():
    m, x = RNN(4, 6), torch.randn(2, 5, 4)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]]).bool()
    _, h = m(x, mask=mask)
    _, short = m(x[1:, :2])
    true(torch.allclose(h[1], short[0], atol=1e-5), 'Padding changed the final state of the short sequence.', 'mask')

def hidden_parameter_count_ignores_time():
    m = RNN(4, 6)
    m(torch.randn(1, 50, 4))
    eq(sum(p.numel() for p in m.parameters()), 4 * 6 + 6 + 36, 'parameters')

def hidden_gradient_reaches_the_first_step():
    m, x = RNN(4, 6), torch.randn(1, 5, 4, requires_grad=True)
    m(x)[1].sum().backward()
    true(x.grad[0, 0].abs().sum() > 0, 'The first input receives no gradient. Do not detach the state inside the loop.', 'grad')

--- hints
- Time is a plain Python loop. Collect the states in a list and `torch.stack(..., dim=1)` them.
- `nn.RNN` stores two biases for one sum. How can one bias do the same job?
- For the mask: `torch.where(mask[:, t, None], new, h)`. The extra axis broadcasts over the features.

--- why
A convolution shares weights over space, a recurrence shares them over time. In both cases the number of weights does not depend on the size of the input. The price is that step $t$ must wait for step $t-1$, so the loop cannot be parallelised.

--- walkthrough
`W(x)` can be computed for all steps at once, because it does not involve the state. Only `U(h)` is sequential. Carrying the state over padding means the final state needs no extra indexing by length.

--- mistakes
- [shape] Stacking along axis 0, which returns $(\ax{T}, \ax{B}, D)$. This is torch's default layout, and a common source of silent bugs.
- [mask] Writing zeros at padded steps. That erases the summary of every short sequence.

--- further
- Run the loop backwards over `x` and concatenate both state sequences. What can a bidirectional model not be used for?

--- wrong mask
import torch
import torch.nn as nn
class RNN(nn.Module):
    def __init__(self, C, D):
        super().__init__()
        self.W, self.U = nn.Linear(C, D), nn.Linear(D, D, bias=False)
    def forward(self, x, h=None, mask=None):
        h = x.new_zeros(len(x), self.U.in_features) if h is None else h
        out = []
        for t in range(x.size(1)):
            h = torch.tanh(self.W(x[:, t]) + self.U(h))
            if mask is not None:
                h = h * mask[:, t, None]
            out.append(h)
        return torch.stack(out, 1), h
    @torch.no_grad()
    def load(self, rnn):
        self.W.weight.copy_(rnn.weight_ih_l0); self.U.weight.copy_(rnn.weight_hh_l0)
        self.W.bias.copy_(rnn.bias_ih_l0 + rnn.bias_hh_l0)

=== problem bptt-jacobians
title: Multiply the Jacobians yourself
node: chain.seq
also: chain.math
stage: component
load: 4/2
minutes: 18
tags: math shape grad

--- brief
How much does the state at step 1 still influence the state at step $\ax{T}$? For $h_t = \tanh(W x_t + U h_{t-1})$ the answer is a product of matrices.

- `step_jacobian(h, U)`: `h` is the **new** state $h_t$, shape $(D,)$. Return $\partial h_t/\partial h_{t-1}$, shape $(D, D)$. Use $\tanh'(a) = 1 - \tanh^2(a)$.
- `influence(states, U)`: `states` is $(\ax{T}, D)$, the states $h_1 \dots h_T$. Return $\partial h_T/\partial h_1$.
- `reach(states, U)`: return a list of $\ax{T}$ floats. Entry $i$ is the largest singular value of $\partial h_T/\partial h_{i+1}$. The last entry is 1.0. Use $O(\ax{T})$ matrix products, not $O(\ax{T}^2)$.

--- goals
- Write backpropagation through time as a matrix product
- Measure vanishing instead of talking about it

--- starter
import torch

def step_jacobian(h, U):
    raise NotImplementedError

def influence(states, U):
    raise NotImplementedError

def reach(states, U):
    raise NotImplementedError

--- solution
import torch

def step_jacobian(h, U):
    return (1 - h ** 2)[:, None] * U                    # diag(1 - h^2) @ U

def influence(states, U):
    J = torch.eye(len(U))
    for h in states[1:]:
        J = step_jacobian(h, U) @ J                     # later steps multiply from the left
    return J

def reach(states, U):
    J = torch.eye(len(U))
    out = [1.0]
    for h in states[1:].flip(0):
        J = J @ step_jacobian(h, U)                     # walking backwards: earlier steps on the right
        out.append(float(torch.linalg.svd(J)[1][0]))
    return out[::-1]

--- tests
def _run(D=4, T=5, gain=0.9):
    W, U, x = torch.randn(D, 3), gain * torch.randn(D, D) / D ** 0.5, torch.randn(T, 3)
    hs = [torch.zeros(D)]
    for t in range(T):
        hs.append(torch.tanh(W @ x[t] + U @ hs[-1]))
    return W, U, x, torch.stack(hs[1:])

def test_one_step():
    W, U, x, hs = _run()
    want = torch.autograd.functional.jacobian(lambda h: torch.tanh(W @ x[1] + U @ h), hs[0])
    close(step_jacobian(hs[1], U), want, msg='d h2 / d h1')

def test_many_steps():
    W, U, x, hs = _run()
    def rest(h):
        for t in range(1, 5):
            h = torch.tanh(W @ x[t] + U @ h)
        return h
    want = torch.autograd.functional.jacobian(rest, hs[0])
    close(influence(hs, U), want, msg='d h5 / d h1')

def hidden_reach():
    _, U, _, hs = _run()
    got = reach(hs, U)
    eq(len(got), 5, 'length')
    close(got[-1], 1.0, msg='last entry')
    close(torch.tensor(got), torch.tensor(ref.reach(hs, U)), msg='norms')
    close(got[0], torch.linalg.svd(ref.influence(hs, U))[1][0], msg='first entry')

def hidden_linear_cost():
    U, hs = torch.randn(4, 4) * 0.3, torch.rand(60, 4) * 0.5
    n = ops(lambda: reach(hs, U))
    true(n < 7000, 'reach uses %d operations for 60 steps. Extend one running product instead of starting again for each step.' % n, 'perf')

--- hints
- Entry $(i, j)$ is $\partial h_{t,i}/\partial h_{t-1,j}$. The outer slope depends only on $i$, so which axis of $U$ does it scale?
- `(1 - h**2)[:, None] * U` scales the **rows**. Here `h` is already the output of the tanh.
- Going forward, a new Jacobian multiplies from the left. Going backward, from the right. `reach` walks backward and keeps the running product.

--- why
$$\frac{\partial h_T}{\partial h_1} = \prod_{t=T}^{2} \mathrm{diag}(1 - h_t^2)\; U$$

Every factor contains the same $U$. If its largest singular value is $\sigma$, the norm is at most $\sigma^{\,T-1}$, so $\sigma < 1$ guarantees vanishing. $\sigma > 1$ makes explosion possible, unless the tanh saturates and its slope pulls the product down again.

--- walkthrough
A deep feed-forward net multiplies different matrices, and their sizes can partly cancel. An RNN multiplies the same matrix again and again, so any deviation from 1 is amplified exponentially.

--- mistakes
- [shape] `(1 - h**2) * U` scales the columns.
- [math] Applying tanh to `h` once more. The state is already an output.
- [math] Multiplying in the wrong order. Matrix products do not commute.

--- further
- Initialise $U$ as an orthogonal matrix. What does `reach` show at the start, and what does the tanh do to it?

--- wrong logic
import torch
def step_jacobian(h, U):
    return (1 - h ** 2) * U
def influence(states, U):
    J = torch.eye(len(U))
    for h in states[1:]:
        J = step_jacobian(h, U) @ J
    return J
def reach(states, U):
    J, out = torch.eye(len(U)), [1.0]
    for h in states[1:].flip(0):
        J = J @ step_jacobian(h, U); out.append(float(torch.linalg.svd(J)[1][0]))
    return out[::-1]

=== problem truncated-bptt-bug
title: The loop that gets slower every step
node: chain.seq
also: share.seq chain.train
stage: debug
load: 3/2
minutes: 14
tags: grad logic

--- brief
This training loop reads one long text in chunks of `K` steps. It carries the hidden state along, so the model remembers what came before. It crashes on the second chunk. A colleague "fixed" the crash with `retain_graph=True`, and now each step is slower than the last.

Fix `train_stream` so that

- the **value** of the state is passed from chunk to chunk,
- gradients stop at the chunk boundary,
- the gradient norm is clipped to 1.0 before each update,
- the function returns the list of losses, as floats, and the final state, detached.

Do not use `retain_graph`.

--- goals
- Separate "carry the state" from "carry the graph"
- Put clipping in the right place

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class CharRNN(nn.Module):
    def __init__(self, V, D):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.rnn = nn.GRU(D, D, batch_first=True)
        self.out = nn.Linear(D, V)

    def forward(self, x, h=None):
        y, h = self.rnn(self.emb(x), h)
        return self.out(y), h

def train_stream(model, ids, K, opt):
    """ids: (B, T) token ids, one long text per row."""
    h, losses = None, []
    for i in range(0, ids.size(1) - 1, K):
        x, y = ids[:, i:i + K], ids[:, i + 1:i + K + 1]
        x = x[:, :y.size(1)]
        logits, h = model(x, h)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        opt.zero_grad()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        loss.backward()
        opt.step()
        losses.append(loss)
    return losses, h

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class CharRNN(nn.Module):
    def __init__(self, V, D):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.rnn = nn.GRU(D, D, batch_first=True)
        self.out = nn.Linear(D, V)

    def forward(self, x, h=None):
        y, h = self.rnn(self.emb(x), h)
        return self.out(y), h

def train_stream(model, ids, K, opt):
    """ids: (B, T) token ids, one long text per row."""
    h, losses = None, []
    for i in range(0, ids.size(1) - 1, K):
        x, y = ids[:, i:i + K], ids[:, i + 1:i + K + 1]
        x = x[:, :y.size(1)]
        logits, h = model(x, h)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        h = h.detach()                  # keep the numbers, drop the history
        losses.append(loss.item())
    return losses, h

--- tests
def _setup(lr=0.1):
    m = CharRNN(6, 8)
    return m, torch.randint(0, 6, (2, 21)), torch.optim.SGD(m.parameters(), lr=lr)

def test_runs_over_several_chunks():
    m, ids, opt = _setup()
    losses, h = train_stream(m, ids, 5, opt)
    eq(len(losses), 4, 'number of chunks')
    true(all(isinstance(l, float) for l in losses), 'Store loss.item(). A tensor keeps its whole graph alive.', 'grad')
    true(not h.requires_grad, 'The returned state is still attached to the graph.', 'grad')

def test_state_is_carried():
    m, ids, opt = _setup(lr=0.0)
    losses, h = train_stream(m, ids, 5, opt)
    _, want = m(ids[:, :20])
    close(h, want, msg='final state, with learning rate 0')

def test_gradients_are_clipped():
    m, ids, opt = _setup()
    seen = []
    step = opt.step
    def spy():
        seen.append(torch.stack([p.grad.norm() for p in m.parameters()]).norm().item())
        step()
    opt.step = spy
    with torch.no_grad():
        m.out.weight.mul_(40)
    train_stream(m, ids, 5, opt)
    true(max(seen) <= 1.001, 'opt.step() saw a gradient norm of %.2f. Clip after backward and before step.' % max(seen), 'logic')

def hidden_same_losses_as_reference():
    a, b = CharRNN(6, 8), CharRNN(6, 8)
    b.load_state_dict(a.state_dict())
    ids = torch.randint(0, 6, (3, 31))
    got, _ = train_stream(a, ids, 10, torch.optim.SGD(a.parameters(), lr=0.5))
    want, _ = ref.train_stream(b, ids, 10, torch.optim.SGD(b.parameters(), lr=0.5))
    close(torch.tensor(got), torch.tensor(want), msg='losses')

--- hints
- After `backward()` the graph of a chunk is freed. Why does the second `backward()` want to walk through it again?
- The state `h` is both a value and the end of a graph. `h.detach()` keeps the first and drops the second.
- Order: `zero_grad`, `backward`, `clip`, `step`, then `detach`. Store `loss.item()`.

--- why
Full backpropagation through a text of a million characters needs a million stored steps. Truncation replaces the gradient by one that sees at most $K$ steps back. The **state** still carries older information forward, but the model gets no credit for having stored it, so dependencies longer than $K$ are learned only by luck.

--- walkthrough
With `retain_graph=True` each backward pass walks through all earlier chunks, so the cost of step $n$ grows with $n$ and memory never shrinks. Detaching makes each step cost the same.

--- mistakes
- [grad] Setting `h = None` for each chunk. This also stops the crash, and throws the memory away.
- [logic] Clipping before `backward`: the gradients were just cleared, so nothing is clipped.
- [grad] Collecting `loss` instead of `loss.item()`.

--- further
- Compare `K = 5` and `K = 50` at equal numbers of characters. What do you gain, and what does it cost?

--- wrong logic
import torch
import torch.nn as nn
import torch.nn.functional as F
class CharRNN(nn.Module):
    def __init__(self, V, D):
        super().__init__()
        self.emb, self.rnn, self.out = nn.Embedding(V, D), nn.GRU(D, D, batch_first=True), nn.Linear(D, V)
    def forward(self, x, h=None):
        y, h = self.rnn(self.emb(x), h)
        return self.out(y), h
def train_stream(model, ids, K, opt):
    losses = []
    for i in range(0, ids.size(1) - 1, K):
        x, y = ids[:, i:i + K], ids[:, i + 1:i + K + 1]
        logits, h = model(x[:, :y.size(1)])
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); losses.append(loss.item())
    return losses, h.detach()

=== problem lstm-cell
title: An LSTM cell that matches PyTorch
node: gate.seq
also: skip.seq share.seq
stage: scratch
load: 4/3
minutes: 20
tags: logic shape index

--- brief
Write one LSTM step and the loop around it.

$$\begin{pmatrix} i \\ f \\ g \\ o\end{pmatrix} = \begin{pmatrix}\sigma\\ \sigma\\ \tanh\\ \sigma\end{pmatrix}\big(W x_t + U h_{t-1} + b\big)$$

$$c_t = f \odot c_{t-1} + i \odot g, \qquad h_t = o \odot \tanh(c_t)$$

- `lstm_step(x, h, c, W, U, b)`: `x` $(\ax{B}, \ax{C})$, `h` and `c` $(\ax{B}, D)$, `W` $(4D, \ax{C})$, `U` $(4D, D)$, `b` $(4D,)$. The four parts are stacked in the order **i, f, g, o**, as in PyTorch. Return the new `(h, c)`.
- `lstm(x, W, U, b)`: run over $(\ax{B}, \ax{T}, \ax{C})$ from zero states. Return `(out, (h, c))` with `out` $(\ax{B}, \ax{T}, D)$.

--- goals
- Read four gates from one matrix product
- Keep the road (c) apart from what is shown (h)

--- starter
import torch

def lstm_step(x, h, c, W, U, b):
    raise NotImplementedError

def lstm(x, W, U, b):
    raise NotImplementedError

--- solution
import torch

def lstm_step(x, h, c, W, U, b):
    i, f, g, o = (x @ W.T + h @ U.T + b).chunk(4, dim=-1)       # each (B, D)
    c = f.sigmoid() * c + i.sigmoid() * g.tanh()                # erase a little, write a little
    h = o.sigmoid() * c.tanh()                                  # show a part of it
    return h, c

def lstm(x, W, U, b):
    B, T, _ = x.shape
    h = c = x.new_zeros(B, U.shape[1])
    out = []
    for t in range(T):
        h, c = lstm_step(x[:, t], h, c, W, U, b)
        out.append(h)
    return torch.stack(out, dim=1), (h, c)

--- tests
def _torch_lstm():
    import torch.nn as nn
    m = nn.LSTM(3, 5, batch_first=True)
    return m, m.weight_ih_l0.detach(), m.weight_hh_l0.detach(), (m.bias_ih_l0 + m.bias_hh_l0).detach()

def test_one_step():
    m, W, U, b = _torch_lstm()
    x, h, c = torch.randn(2, 3), torch.randn(2, 5), torch.randn(2, 5)
    _, (hn, cn) = m(x[:, None], (h[None], c[None]))
    h2, c2 = lstm_step(x, h, c, W, U, b)
    close(c2, cn[0], msg='cell state')
    close(h2, hn[0], msg='hidden state')

def test_sequence():
    m, W, U, b = _torch_lstm()
    x = torch.randn(4, 7, 3)
    out, (h, c) = lstm(x, W, U, b)
    want, (hn, cn) = m(x)
    close(out, want, msg='all hidden states')
    close(c, cn[0], msg='final cell state')

def hidden_closed_input_gate_keeps_the_cell():
    D = 4
    b = torch.cat([torch.full((D,), -30.), torch.full((D,), 30.), torch.zeros(2 * D)])
    c = torch.randn(2, D)
    _, c2 = lstm_step(torch.randn(2, 3), torch.randn(2, D), c, torch.zeros(4 * D, 3), torch.zeros(4 * D, D), b)
    true(torch.allclose(c2, c, atol=1e-4), 'With the forget gate open and the input gate shut the cell must not change. Check the order i, f, g, o.', 'index')

--- hints
- One product gives all $4D$ numbers. `chunk(4, dim=-1)` splits them into the four parts.
- Three of them are gates and get a sigmoid. The fourth, `g`, is content and gets a tanh.
- Use the **new** cell in `h = o.sigmoid() * c.tanh()`.

--- why
The slope of the new cell with respect to the old one, with the gates held fixed, is

$$\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t)$$

There is no matrix and no tanh in the way. As long as $f$ stays near 1, a gradient crosses hundreds of steps. An RNN multiplies by $U$ and a slope below 1 each time.

--- walkthrough
`x @ W.T` is $Wx$ for a batch of rows. The cell is updated by addition, so it can count and store. `h` is a filtered copy of it, and it is what the next step and the next layer get to see.

--- mistakes
- [index] Another gate order, for example f, i, o, g as printed in many papers. Everything runs, and weights from PyTorch give nonsense.
- [logic] Computing `h` from the old cell.
- [math] A sigmoid on `g`. The cell could then only grow.

--- faster
`nn.LSTM` runs the loop in C++ or in one fused GPU kernel. A Python loop is ten or more times slower.

--- further
- Fix `i = 1 - f` and drop `o` and the outer tanh. How close is the result to a GRU?

--- wrong index
import torch
def lstm_step(x, h, c, W, U, b):
    f, i, g, o = (x @ W.T + h @ U.T + b).chunk(4, dim=-1)
    c = f.sigmoid() * c + i.sigmoid() * g.tanh()
    return o.sigmoid() * c.tanh(), c
def lstm(x, W, U, b):
    h = c = x.new_zeros(len(x), U.shape[1])
    out = []
    for t in range(x.size(1)):
        h, c = lstm_step(x[:, t], h, c, W, U, b); out.append(h)
    return torch.stack(out, 1), (h, c)

=== problem gru-gaps
title: The GRU: keep or replace
node: gate.seq
stage: complete
load: 3/1
minutes: 9
tags: logic math

--- brief
A GRU has one state and two gates. Fill the three gaps so that the cell matches PyTorch.

- reset gate $r = \sigma(\cdot)$: how much of the old state the candidate may see
- update gate $z = \sigma(\cdot)$: how much of the old state is **kept**
- candidate $n = \tanh(W_n x + b_n + r \odot (U_n h + b'_n))$
- new state $h' = z \odot h + (1-z) \odot n$

`W` is $(3D, \ax{C})$ and `U` is $(3D, D)$, stacked in the order **r, z, n**. `bw` and `bu` are $(3D,)$. Note that the reset gate multiplies $U_n h + b'_n$, after the matrix product.

--- goals
- See interpolation as a gate that adds up to one
- Compare the GRU with the LSTM in one line each

--- starter
import torch

def gru_step(x, h, W, U, bw, bu):
    from_x = (x @ W.T + bw).chunk(3, dim=-1)        # r, z, n parts
    from_h = (h @ U.T + bu).chunk(3, dim=-1)
    r = (from_x[0] + from_h[0]).sigmoid()
    z = ...
    n = ...
    return ...

--- solution
import torch

def gru_step(x, h, W, U, bw, bu):
    from_x = (x @ W.T + bw).chunk(3, dim=-1)
    from_h = (h @ U.T + bu).chunk(3, dim=-1)
    r = (from_x[0] + from_h[0]).sigmoid()
    z = (from_x[1] + from_h[1]).sigmoid()
    n = (from_x[2] + r * from_h[2]).tanh()
    return z * h + (1 - z) * n

--- tests
def test_against_torch():
    import torch.nn as nn
    m = nn.GRUCell(3, 5)
    x, h = torch.randn(4, 3), torch.randn(4, 5)
    close(gru_step(x, h, m.weight_ih, m.weight_hh, m.bias_ih, m.bias_hh), m(x, h), msg='new state')

def test_update_gate_keeps():
    D = 4
    bw = torch.zeros(3 * D); bw[D:2 * D] = 30.
    x, h = torch.randn(2, 3), torch.randn(2, D)
    got = gru_step(x, h, torch.randn(3 * D, 3), torch.zeros(3 * D, D), bw, torch.zeros(3 * D))
    true(torch.allclose(got, h, atol=1e-3), 'With z near 1 the state must be kept. Here z multiplies the old state.', 'logic')

def hidden_reset_gate():
    D = 3
    bw = torch.zeros(3 * D); bw[:2 * D] = -30.          # both gates shut
    W, U = torch.randn(3 * D, 2), torch.randn(3 * D, D)
    x = torch.randn(1, 2)
    close(gru_step(x, torch.randn(1, D) * .1, W, U, bw, torch.zeros(3 * D)),
          ref.gru_step(x, torch.zeros(1, D), W, U, bw, torch.zeros(3 * D)), tol=1e-3, msg='with both gates shut the past must have no effect')

--- hints
- `z` has the same form as `r`, with index 1.
- The candidate uses `r` only on the part that comes from the state: `from_x[2] + r * from_h[2]`.
- The two weights of the final blend add up to 1: `z * h + (1 - z) * n`.

--- why
With $z$ per feature, $h' = z\odot h + (1-z)\odot n$ is a running average whose fading factor is chosen by the network at each step. You know this formula from Adam, where the factor is a constant.

--- walkthrough
Papers disagree about whether $z$ or $1-z$ keeps the state. The networks are equivalent, because a sigmoid can represent either, but trained weights are not interchangeable.

--- mistakes
- [logic] Swapping $z$ and $1-z$.
- [math] Applying `r` to `h` before the matrix product. This is the original paper's version, and not what PyTorch computes.

--- further
- Count parameters of LSTM, GRU and RNN for equal width. Compare models at equal **parameters**, not at equal width.

--- wrong logic
import torch
def gru_step(x, h, W, U, bw, bu):
    a, c = (x @ W.T + bw).chunk(3, -1), (h @ U.T + bu).chunk(3, -1)
    r, z = (a[0] + c[0]).sigmoid(), (a[1] + c[1]).sigmoid()
    n = (a[2] + r * c[2]).tanh()
    return (1 - z) * h + z * n

=== problem forget-gate-bias
title: Open the highway before training starts
node: skip.seq
also: gate.seq scale.nets
stage: component
load: 3/2
minutes: 12
tags: init index math

--- brief
Along the cell state, the gradient over many steps is the product of the forget gates. At initialisation those gates are near $\sigma(0) = 0.5$.

- `highway_gain(f)`: `f` is $(\ax{T}, D)$, the forget gates at each step. Return, for each feature, the factor by which the gradient shrinks from the last cell to the cell **before** step 1, shape $(D,)$. It must not underflow for $\ax{T}$ up to 10 000 when the true value is representable: work with logarithms.
- `half_life(bias)`: for a constant forget gate $f = \sigma(\text{bias})$, return the number of steps after which half of the gradient is left, as a float.
- `open_forget_gate(lstm, value=1.0)`: set the forget bias of every layer of an `nn.LSTM` so that the **sum** of its two bias vectors is `value` in the forget part. Leave all other biases as they are.

--- goals
- Connect a gate value to a memory length
- Change part of a parameter in place

--- starter
import math
import torch
import torch.nn as nn

def highway_gain(f):
    raise NotImplementedError

def half_life(bias):
    raise NotImplementedError

@torch.no_grad()
def open_forget_gate(lstm, value=1.0):
    raise NotImplementedError

--- solution
import math
import torch
import torch.nn as nn

def highway_gain(f):
    return f.log().sum(0).exp()

def half_life(bias):
    f = 1 / (1 + math.exp(-bias))
    return math.log(0.5) / math.log(f)

@torch.no_grad()
def open_forget_gate(lstm, value=1.0):
    D = lstm.hidden_size
    for name, p in lstm.named_parameters():
        if name.startswith('bias'):                       # bias_ih_l0, bias_hh_l0, bias_ih_l1, ...
            p[D:2 * D] = value if 'ih' in name else 0.0   # order i, f, g, o

--- tests
def test_gain():
    f = torch.tensor([[.5, 1.], [.5, .9]])
    close(highway_gain(f), torch.tensor([.25, .9]), msg='two steps')

def test_half_life():
    close(half_life(0.0), 1.0, msg='a gate of 0.5 halves the gradient at every step')
    close(half_life(5.0), 103.3, tol=1e-2, msg='bias 5')

def test_forget_part_only():
    m = nn.LSTM(3, 4)
    before = m.bias_ih_l0.clone()
    open_forget_gate(m, 1.0)
    total = m.bias_ih_l0 + m.bias_hh_l0
    true(torch.allclose(total[4:8], torch.ones(4)), 'The forget part of the summed bias is %s, not all 1. PyTorch orders the parts i, f, g, o.' % [round(v, 2) for v in total[4:8].tolist()], 'index')
    close(m.bias_ih_l0[8:], before[8:], msg='the biases after the forget part')
    close(m.bias_ih_l0[:4], before[:4], msg='the input-gate biases')

def hidden_every_layer():
    m = nn.LSTM(3, 4, num_layers=2, bidirectional=True)
    open_forget_gate(m, 2.0)
    for tail in ('l0', 'l1', 'l0_reverse', 'l1_reverse'):
        close((getattr(m, 'bias_ih_' + tail) + getattr(m, 'bias_hh_' + tail))[4:8], torch.full((4,), 2.), msg=tail)

def hidden_long_products():
    close(highway_gain(torch.full((10000, 2), 0.9999)), torch.full((2,), math.exp(10000 * math.log(0.9999))), tol=1e-2, msg='10 000 steps')

--- hints
- A product of $\ax{T}$ gates is `exp` of the sum of their logarithms.
- Solve $f^n = 1/2$ for $n$.
- Loop over `named_parameters()`. Entries `D` to `2D` of every bias belong to the forget gate, and torch adds two bias vectors.

--- why
$$\frac{\partial c_T}{\partial c_0} \approx \prod_{t=1}^{T} f_t, \qquad n_{1/2} = \frac{\log\frac12}{\log\sigma(b)}$$

A bias of 0 forgets half at each step. A bias of 1 gives $f = 0.73$, and a bias of 5 gives $f = 0.993$ and a half-life of about 100 steps. A residual connection is the limit $f = 1$, with no gate at all.

--- walkthrough
"Approximately", because the gates also depend on earlier states through $h$. The highway is the direct road, and the other roads only add to it. Setting the second bias to zero avoids a doubled value, a classic error with PyTorch's redundant biases.

--- mistakes
- [index] Writing to the first quarter, which is the input gate in PyTorch.
- [init] Setting both biases to `value`, so that the gate starts at `2 * value`.

--- further
- Train on a memory task with bias 0 and bias 3. Compare how many steps each needs until the loss first moves.

--- wrong index
import math
import torch
import torch.nn as nn
def highway_gain(f): return f.prod(0)
def half_life(bias): return math.log(0.5) / math.log(1 / (1 + math.exp(-bias)))
@torch.no_grad()
def open_forget_gate(lstm, value=1.0):
    D = lstm.hidden_size
    for n, p in lstm.named_parameters():
        if n.startswith('bias'):
            p[:D] = value if 'ih' in n else 0.0

=== problem additive-attention
title: Let the decoder look back
node: lookup.seq
also: shape.seq score.nets
stage: scratch
load: 3/3
minutes: 18
tags: shape mask numerics

--- brief
Bahdanau attention scores a decoder state $s$ against each encoder state $h_j$ with a tiny network:

$$e_j = v^{\top}\tanh(W s + U h_j)$$

`AdditiveAttention(Ds, Dh, D)` holds `W` (`Ds` to `D`), `U` (`Dh` to `D`) and `v` (`D` to 1), all `nn.Linear` without bias.

`forward(s, enc, mask)`

- `s` $(\ax{B}, D_s)$: the current decoder state
- `enc` $(\ax{B}, S, D_h)$: all encoder states
- `mask` $(\ax{B}, S)$ bool: `True` at real source tokens
- return `(context, weights)` with shapes $(\ax{B}, D_h)$ and $(\ax{B}, S)$

Weights are a softmax over source positions and are exactly 0 at padding.

--- goals
- Replace a single summary vector by a lookup
- Mask a softmax correctly

--- starter
import torch
import torch.nn as nn

class AdditiveAttention(nn.Module):
    def __init__(self, Ds, Dh, D):
        super().__init__()

    def forward(self, s, enc, mask):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class AdditiveAttention(nn.Module):
    def __init__(self, Ds, Dh, D):
        super().__init__()
        self.W = nn.Linear(Ds, D, bias=False)
        self.U = nn.Linear(Dh, D, bias=False)
        self.v = nn.Linear(D, 1, bias=False)

    def forward(self, s, enc, mask):
        q = self.W(s)[:, None]                                    # (B, 1, D)
        score = self.v(torch.tanh(q + self.U(enc))).squeeze(-1)   # (B, S)
        score = score.masked_fill(~mask, float('-inf'))
        weights = score.softmax(dim=-1)
        return torch.einsum('bs,bsd->bd', weights, enc), weights

--- tests
def _data():
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]).bool()
    return torch.randn(2, 5), torch.randn(2, 4, 6), mask

def test_shapes():
    c, w = AdditiveAttention(5, 6, 8)(*_data())
    shape(c, (2, 6), 'context')
    shape(w, (2, 4), 'weights')

def test_weights():
    s, enc, mask = _data()
    _, w = AdditiveAttention(5, 6, 8)(s, enc, mask)
    true(torch.allclose(w.sum(-1), torch.ones(2), atol=1e-5), 'The weights over the real tokens do not sum to 1. Mask the scores before the softmax, not the weights after it.', 'mask')
    true(w[1, 2:].abs().sum() == 0, 'Padding receives attention.', 'mask')

def hidden_values():
    s, enc, mask = _data()
    a, b = AdditiveAttention(5, 6, 8), ref.AdditiveAttention(5, 6, 8)
    b.load_state_dict(a.state_dict())
    close(a(s, enc, mask)[0], b(s, enc, mask)[0], msg='context')

def hidden_padding_content_is_irrelevant():
    s, enc, mask = _data()
    m = AdditiveAttention(5, 6, 8)
    other = enc.clone(); other[~mask] = 99.
    close(m(s, other, mask)[0], m(s, enc, mask)[0], msg='context after changing the padding')

def hidden_both_sides_matter():
    s, enc, mask = _data()
    m = AdditiveAttention(5, 6, 8)
    true((m(s, enc, mask)[1] - m(s + 1, enc, mask)[1]).abs().max() > 1e-5, 'The weights do not depend on the decoder state.', 'logic')

--- hints
- One decoder state must meet $S$ encoder states. Which axis has to be inserted into `W(s)`?
- `self.W(s)[:, None] + self.U(enc)` broadcasts to $(\ax{B}, S, D)$. `v` maps the last axis to 1, and `squeeze(-1)` removes it.
- Fill masked scores with `-inf` **before** the softmax. The context is `einsum('bs,bsd->bd', weights, enc)`.

--- why
A dot product can only compare vectors of the same size in a fixed way. The additive score learns the comparison, at the price of a tanh for every pair. Transformers went back to the dot product because it is one matrix multiplication, and added $1/\sqrt{\ax{C}}$ to keep it stable.

--- walkthrough
The weights sum to 1 over the source, so the context lies inside the cloud of encoder states. `U(enc)` does not depend on the decoder step. Compute it once per sentence when you decode.

--- mistakes
- [mask] Multiplying the weights by the mask after the softmax. The rows no longer sum to 1.
- [shape] `squeeze()` without an axis also removes a batch of size 1.

--- further
- Print the weights for a trained reversal model. Which pattern do you expect?

--- wrong mask
import torch
import torch.nn as nn
class AdditiveAttention(nn.Module):
    def __init__(self, Ds, Dh, D):
        super().__init__()
        self.W, self.U, self.v = nn.Linear(Ds, D, bias=False), nn.Linear(Dh, D, bias=False), nn.Linear(D, 1, bias=False)
    def forward(self, s, enc, mask):
        w = self.v(torch.tanh(self.W(s)[:, None] + self.U(enc))).squeeze(-1).softmax(-1) * mask
        return torch.einsum('bs,bsd->bd', w, enc), w
