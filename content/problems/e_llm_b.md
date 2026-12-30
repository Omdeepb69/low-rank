=== problem shifted-loss
title: Average over the right tokens
node: surprise.llm
also: surprise.torch surprise.seq
stage: component
load: 2/2
minutes: 10
tags: index math numerics

--- brief
`labels` has the same shape as the input ids, $(\ax{B}, \ax{T})$. Entries equal to `-100` must not count. The logits $(\ax{B}, \ax{T}, \ax{V})$ at position $t$ predict the label at position $t+1$, so the shift happens **inside** the loss.

- `lm_loss(logits, labels)`: return `(total, n)`, the **sum** of the losses in nats as a 0-D tensor and the number of counted tokens as an int.
- `evaluate(batches)`: `batches` is a list of `(logits, labels)` pairs. Return `(loss, perplexity)` as floats, where every counted token of the whole set has the same weight. Return `(0.0, 1.0)` if nothing counts.

You may use `F.cross_entropy`.

--- goals
- Keep sum and count apart until the very end
- Avoid the mean of means

--- starter
import math
import torch
import torch.nn.functional as F

def lm_loss(logits, labels):
    raise NotImplementedError

def evaluate(batches):
    raise NotImplementedError

--- solution
import math
import torch
import torch.nn.functional as F

def lm_loss(logits, labels):
    z = logits[:, :-1].flatten(0, 1)                    # the last position has nothing to predict
    y = labels[:, 1:].flatten()                         # the first token is never predicted
    total = F.cross_entropy(z, y, ignore_index=-100, reduction='sum')
    return total, int((y != -100).sum())

def evaluate(batches):
    total, n = 0.0, 0
    for logits, labels in batches:
        s, k = lm_loss(logits, labels)
        total += s.item()
        n += k
    loss = total / max(n, 1)
    return loss, math.exp(loss)

--- tests
def test_shift():
    z = torch.zeros(1, 3, 4)
    z[0, 0, 2] = 20.; z[0, 1, 3] = 20.                  # predicts 2, then 3
    total, n = lm_loss(z, torch.tensor([[1, 2, 3]]))
    eq(n, 2, 'counted tokens')
    true(total < 1e-3, 'The logits at t predict the label at t + 1 perfectly, yet the loss is not zero. Check the shift.', 'index')

def test_ignore():
    z = torch.randn(2, 4, 5)
    y = torch.tensor([[1, 2, -100, 3], [-100, -100, -100, 4]])
    total, n = lm_loss(z, y)
    eq(n, 3, 'counted tokens')
    close(total, ref.lm_loss(z, y)[0], msg='sum of losses')

def test_every_token_weighs_the_same():
    a = (torch.randn(1, 9, 5), torch.randint(5, (1, 9)))
    b = (10 * torch.randn(1, 2, 5), torch.randint(5, (1, 2)))
    got, want = evaluate([a, b])[0], ref.evaluate([a, b])[0]
    true(abs(got - want) < 1e-4, f'Expected {want:.4f}, got {got:.4f}. Averaging the averages gives short batches too much weight.', 'math')

def hidden_perplexity():
    z = torch.zeros(1, 6, 8)
    loss, ppl = evaluate([(z, torch.randint(8, (1, 6)))])
    close(ppl, 8.0, msg='perplexity of a uniform guess over 8 tokens')

def hidden_nothing_counts():
    z, y = torch.randn(1, 3, 5), torch.full((1, 3), -100)
    eq(evaluate([(z, y)]), (0.0, 1.0), 'no counted tokens')

--- hints
- Drop the last logit and the first label. What remains lines up.
- `F.cross_entropy(..., ignore_index=-100, reduction='sum')` gives the sum. Count the kept labels yourself.
- Add up sums and counts over all batches, and divide once.

--- why
The quantity you want is

$$\frac{\sum_{\text{tokens}} -\log p}{\text{number of tokens}}$$

A mean over batches weights each batch equally, whatever its number of tokens. A batch with one counted token then has as much say as one with a thousand. The same error creeps in when gradients are accumulated or averaged over GPUs.

--- walkthrough
`lm_loss` returns a tensor for the sum, so it can still be differentiated. For training, divide by the number of tokens of the *whole* step, across all micro-batches and devices.

--- mistakes
- [index] Shifting in the data loader **and** in the loss. The model then learns to predict two tokens ahead.
- [numerics] `reduction='mean'` over zero counted tokens is `nan`, and one `nan` ruins the run.

--- further
- Convert nats per token into bits per byte. Why is that the fair unit for comparing models with different tokenisers?

--- wrong math
import math
import torch
import torch.nn.functional as F
def lm_loss(logits, labels):
    y = labels[:, 1:].flatten()
    return F.cross_entropy(logits[:, :-1].flatten(0, 1), y, reduction='sum'), int((y != -100).sum())
def evaluate(batches):
    m = []
    for z, y in batches:
        s, k = lm_loss(z, y); m.append(s.item() / max(k, 1))
    loss = sum(m) / len(m)
    return loss, math.exp(loss)

--- wrong index
import math
import torch
import torch.nn.functional as F
def lm_loss(logits, labels):
    y = labels[:, 1:].flatten()
    return F.cross_entropy(logits[:, 1:].flatten(0, 1), y, reduction='sum'), int((y != -100).sum())
def evaluate(batches):
    t = n = 0
    for z, y in batches:
        s, k = lm_loss(z, y); t += s.item(); n += k
    loss = t / max(n, 1)
    return loss, math.exp(loss)

=== problem pad-in-the-loss
title: Loss falls when the texts get shorter
node: surprise.llm
also: shape.seq next.llm
stage: debug
load: 2/2
minutes: 9
tags: mask math

--- brief
Someone reports: "Our loss is lower on batches of short texts, although the model is no better at them." Rows are padded on the right with `pad`. The function gets inputs and already shifted targets.

`masked_loss(logits, targets, pad)`: logits $(\ax{B}, \ax{T}, \ax{V})$, targets $(\ax{B}, \ax{T})$. Return the mean loss over the targets that are not padding.

There are two bugs. Repair both.

--- goals
- Divide by the number of tokens that count
- Mask by what is predicted, not by what is read

--- starter
import torch
import torch.nn.functional as F

def masked_loss(logits, inputs, targets, pad):
    B, T, V = logits.shape
    each = F.cross_entropy(logits.view(-1, V), targets.view(-1), reduction='none').view(B, T)
    mask = (inputs != pad).float()
    return (each * mask).mean()

--- solution
import torch
import torch.nn.functional as F

def masked_loss(logits, inputs, targets, pad):
    B, T, V = logits.shape
    each = F.cross_entropy(logits.view(-1, V), targets.view(-1), reduction='none').view(B, T)
    mask = (targets != pad).float()
    return (each * mask).sum() / mask.sum().clamp_min(1)

--- tests
X = torch.tensor([[4, 5, 6, 0, 0, 0]])
Y = torch.tensor([[5, 6, 0, 0, 0, 0]])

def test_padding_changes_nothing():
    z = torch.randn(1, 6, 8)
    short = masked_loss(z[:, :2], X[:, :2], Y[:, :2], 0)
    close(masked_loss(z, X, Y, 0), short, msg='the same text with 4 columns of padding')

def test_padding_is_never_a_target():
    z = torch.zeros(1, 6, 8, requires_grad=True)
    masked_loss(z, X, Y, 0).backward()
    true(z.grad[0, 2].abs().sum() == 0, 'The last real token is trained to predict padding.', 'mask')

def hidden_values():
    z = torch.randn(3, 7, 9)
    y = torch.randint(1, 9, (3, 7)); y[0, 4:] = 0; y[2, 1:] = 0
    x = torch.randint(1, 9, (3, 7))
    close(masked_loss(z, x, y, 0), ref.masked_loss(z, x, y, 0))

def hidden_all_padding():
    z = torch.randn(1, 3, 5); p = torch.zeros(1, 3, dtype=torch.long)
    true(torch.isfinite(masked_loss(z, p, p, 0)), 'A batch of padding only should give 0, not nan.', 'numerics')

--- hints
- `mean()` divides by $\ax{B}\cdot\ax{T}$. By what should it divide?
- Look at the last real token of a row. Its input is a word, its target is padding.

--- why
Masked positions add zero to the sum but still add one to the count when you call `mean()`. The more padding, the smaller the reported loss, and the smaller the gradient. So the effective learning rate changes with the lengths in the batch.

--- walkthrough
The signature in the starter also takes `inputs`, and that is what invited the second bug. The corrected version does not need them.

--- mistakes
- [math] Fixing the mask and leaving `mean()` in place.
- [mask] Using the end-of-text id as padding and masking by id. The model then never learns to stop, because its real end tokens are masked too. Mask by length in that case.

--- further
- With `ignore_index` set to the padding id, `F.cross_entropy` does all of this in one call. What does it return for a batch of padding only?

=== problem fit-scaling-law
title: Predict the big run
node: measure.llm
also: mix.math measure.research
stage: component
load: 2/2
minutes: 12
tags: math numerics

--- brief
Small runs gave losses `y` (float tensor) for model sizes `n` (float tensor). Assume

$$y = c + a\, n^{-b}$$

with a known floor `c`, the loss no model can beat.

- `fit(n, y, c=0.0)`: return `(a, b)` as floats, by least squares on $\log(y - c) = \log a - b \log n$. No loops and no optimiser.
- `predict(n, a, b, c=0.0)`: the loss at size `n`.
- `size_for(target, a, b, c=0.0)`: the size that reaches `target`. Return `inf` if the target is at or below the floor.

--- goals
- Turn a power law into a straight line
- Solve a two-parameter regression in closed form

--- starter
import torch

def fit(n, y, c=0.0):
    raise NotImplementedError

def predict(n, a, b, c=0.0):
    raise NotImplementedError

def size_for(target, a, b, c=0.0):
    raise NotImplementedError

--- solution
import torch

def fit(n, y, c=0.0):
    u, w = n.log(), (y - c).log()
    du = u - u.mean()
    slope = (du * (w - w.mean())).sum() / du.pow(2).sum()
    log_a = w.mean() - slope * u.mean()
    return log_a.exp().item(), -slope.item()

def predict(n, a, b, c=0.0):
    return c + a * n ** -b

def size_for(target, a, b, c=0.0):
    if target <= c:
        return float('inf')
    return (a / (target - c)) ** (1 / b)

--- tests
N = torch.tensor([1e5, 3e5, 1e6, 3e6, 1e7], dtype=torch.float64)

def test_recovers_an_exact_law():
    a, b = fit(N, 20 * N ** -0.2)
    close(b, 0.2, msg='b'); close(a, 20.0, tol=1e-3, msg='a')

def test_predict_and_invert():
    close(predict(1e6, 10., 0.25), 10 / 1e6 ** 0.25, msg='predict')
    close(size_for(predict(5e8, 10., 0.25), 10., 0.25), 5e8, tol=1e-3, msg='size_for undoes predict')

def hidden_with_floor():
    a, b = fit(N, 1.5 + 30 * N ** -0.3, c=1.5)
    close(b, 0.3, msg='b with a floor'); close(a, 30.0, tol=1e-3, msg='a with a floor')

def hidden_noisy():
    y = 20 * N ** -0.2 * torch.exp(0.02 * torch.randn(5, dtype=torch.float64))
    close(torch.tensor(fit(N, y)), torch.tensor(ref.fit(N, y)), tol=1e-3, msg='fit on noisy data')

def hidden_below_the_floor():
    eq(size_for(1.2, 30., 0.3, c=1.5), float('inf'), 'a target below the floor')

--- hints
- Take logs: $\log(y-c)$ is a straight line in $\log n$ with slope $-b$.
- Slope of a least squares line: covariance of the two variables divided by the variance of the first.
- Inverting: $n = \big(a/(y-c)\big)^{1/b}$.

--- why
A power law has no scale of its own: multiplying $n$ by 10 multiplies $y-c$ by $10^{-b}$, wherever you start. That is what makes extrapolation possible, and why the exponent matters so much. With $b=0.1$ halving the excess loss needs $2^{10} \approx 1000$ times more. With $b = 0.3$ it needs about 10 times more.

--- walkthrough
Fitting in log space weights *relative* errors equally, which suits data that span several orders of magnitude. If the floor `c` is wrong, the points bend away from a line in the log-log plot. That bend is the first thing to look for before you trust a prediction.

--- mistakes
- [math] Returning the slope itself. It is negative, and `b` is its opposite.
- [numerics] A loss below the assumed floor gives the log of a negative number, so `nan`.

--- further
- Fit the first three points only and predict the last. How far are you off if the floor is wrong by 0.2?

--- wrong
import torch
def fit(n, y, c=0.0):
    u, w = n.log(), (y - c).log()
    du = u - u.mean()
    s = (du * (w - w.mean())).sum() / du.pow(2).sum()
    return (w.mean() - s * u.mean()).exp().item(), s.item()
def predict(n, a, b, c=0.0): return c + a * n ** -b
def size_for(target, a, b, c=0.0):
    return float('inf') if target <= c else (a / (target - c)) ** (1 / b)

=== problem compute-budget
title: Spend a compute budget
node: measure.llm
also: compose.tfm trade.py
stage: predict
load: 1/1
minutes: 7
tags: math

--- brief
Two rules of thumb size a pretraining run. Training `N` weights on `D` tokens costs about $6ND$ floating point operations (2 per weight for the forward pass, 4 for the backward pass). And the Chinchilla study found that a balanced run uses about 20 tokens per weight.

- `balanced(flops, ratio=20)`: return `(N, D)` with $6ND = $ `flops` and $D = $ `ratio` $\cdot N$.
- `days(N, D, gpus, peak, utilisation)`: training time in days. `peak` is the FLOP/s of one GPU, `utilisation` the share of it you really get.

--- goals
- Estimate a training run on the back of an envelope

--- starter
def balanced(flops, ratio=20):
    raise NotImplementedError

def days(N, D, gpus, peak, utilisation):
    raise NotImplementedError

--- solution
def balanced(flops, ratio=20):
    N = (flops / (6 * ratio)) ** 0.5
    return N, ratio * N

def days(N, D, gpus, peak, utilisation):
    seconds = 6 * N * D / (gpus * peak * utilisation)
    return seconds / 86400

--- tests
def test_balanced():
    N, D = balanced(1.2e22)
    close(N / 1e9, 10.0, msg='weights, in billions')
    close(D / 1e9, 200.0, msg='tokens, in billions')

def test_days():
    close(days(1e9, 2e10, 8, 1e15, 0.4), 6 * 2e19 / 3.2e15 / 86400, msg='days')

def hidden_other_ratio():
    N, D = balanced(6e20, ratio=100)
    close(6 * N * D / 6e20, 1.0, msg='the budget must be spent exactly')
    close(D / N, 100.0, msg='tokens per weight')

--- hints
- Insert $D = rN$ into $6ND$. One unknown remains.
- $N = \sqrt{\mathrm{flops}/(6r)}$.

--- why
Because both $N$ and $D$ grow, each grows only like the square root of the budget: a hundred times more compute buys a balanced model with ten times more weights.

--- walkthrough
The ratio 20 minimises the loss *for a given training budget*. If a model will answer billions of requests, serving dominates, and it pays to train a smaller model on far more tokens. Llama 3 8B saw about 15 trillion tokens, nearly 1900 per weight.

--- mistakes
- [math] Counting only the forward pass gives a third of the real cost.
- [math] Using the peak rate of the GPU. Real runs reach perhaps a third to a half of it.

--- further
- How long would GPT-3 (175 billion weights, 300 billion tokens) take on 1000 GPUs with $10^{15}$ FLOP/s at 40%?

--- wrong
def balanced(flops, ratio=20):
    N = (flops / (2 * ratio)) ** 0.5
    return N, ratio * N
def days(N, D, gpus, peak, utilisation):
    return 2 * N * D / (gpus * peak * utilisation) / 86400

=== problem sft-labels
title: Train on the answers only
node: descend.llm
also: surprise.llm shape.seq
stage: component
load: 2/2
minutes: 11
tags: mask index

--- brief
A conversation is a list of `(role, ids)` pairs, already tokenised, including any markers. The model should learn to write what the assistant says, not to imitate users.

`collate(conversations, T, pad)` returns `(ids, labels, attention)`, each $(\ax{B}, \ax{T})$:

- `ids`: the turns joined, cut to `T` tokens, padded on the right with `pad`.
- `labels`: a copy of `ids` where every token that is not part of an `'assistant'` turn, and all padding, is `-100`. Do **not** shift: the loss does that.
- `attention`: bool, `True` on real tokens.

`ids` and `labels` are int64.

--- goals
- Express "learn this, only read that" with labels
- Keep three parallel tensors in step

--- starter
import torch

def collate(conversations, T, pad):
    raise NotImplementedError

--- solution
import torch

def collate(conversations, T, pad):
    B = len(conversations)
    ids = torch.full((B, T), pad, dtype=torch.long)
    labels = torch.full((B, T), -100, dtype=torch.long)
    attention = torch.zeros(B, T, dtype=torch.bool)
    for b, turns in enumerate(conversations):
        row, lab = [], []
        for role, tokens in turns:
            row += tokens
            lab += tokens if role == 'assistant' else [-100] * len(tokens)
        n = min(len(row), T)
        ids[b, :n] = torch.tensor(row[:n], dtype=torch.long)
        labels[b, :n] = torch.tensor(lab[:n], dtype=torch.long)
        attention[b, :n] = True
    return ids, labels, attention

--- tests
C1 = [('system', [1]), ('user', [2, 3]), ('assistant', [4, 5, 6])]
C2 = [('user', [7]), ('assistant', [8, 9]), ('user', [2]), ('assistant', [3, 9])]

def test_ids():
    ids, _, att = collate([C1, C2], 7, 0)
    eq(ids, torch.tensor([[1, 2, 3, 4, 5, 6, 0], [7, 8, 9, 2, 3, 9, 0]]), 'ids')
    eq(att.long(), torch.tensor([[1] * 6 + [0]] * 2), 'attention')

def test_labels():
    _, lab, _ = collate([C1], 7, 0)
    true((lab[0, :3] == -100).all(), 'The system and user tokens have labels, so the model is trained to imitate them.', 'mask')
    true(lab[0, 6] == -100, 'Padding has a label.', 'mask')
    eq(lab[0, 3:6], torch.tensor([4, 5, 6]), 'assistant labels (do not shift them)')

def hidden_every_assistant_turn_counts():
    _, lab, _ = collate([C2], 6, 0)
    eq(lab, torch.tensor([[-100, 8, 9, -100, 3, 9]]), 'labels with two assistant turns')

def hidden_truncation():
    ids, lab, att = collate([C1, C2], 4, 0)
    eq(ids, torch.tensor([[1, 2, 3, 4], [7, 8, 9, 2]]), 'ids cut to 4')
    eq(lab, torch.tensor([[-100, -100, -100, 4], [-100, 8, 9, -100]]), 'labels cut to 4')
    true(att.all(), 'Nothing is padded here.', 'mask')

--- hints
- Build two Python lists of the same length per conversation, one for ids and one for labels.
- Create the three output tensors already filled with their padding values, then copy the first `n` entries.
- `lab += tokens if role == 'assistant' else [-100] * len(tokens)`.

--- why
The loss is $-\sum_t m_t \log p(x_t \mid x_{<t})$ with $m_t = 1$ on assistant tokens. User tokens still appear in the condition $x_{<t}$, so the model reads them. It just receives no gradient for predicting them.

--- walkthrough
Because the shift is inside the loss, the first assistant token is predicted from the last token before it, usually a role marker. The end-of-turn token must be part of the assistant ids. Without it the model never learns to stop.

--- mistakes
- [mask] Labelling only the last answer wastes the earlier ones in a long conversation.
- [index] Shifting here and again in the loss.
- [mask] Leaving out the end-of-turn token from the labels.

--- further
- Compare the number of labelled tokens with the number of processed tokens. How would packing several conversations into one row help?

--- wrong mask
import torch
def collate(conversations, T, pad):
    ids = torch.full((len(conversations), T), pad, dtype=torch.long)
    att = torch.zeros(len(conversations), T).bool()
    for b, turns in enumerate(conversations):
        row = [i for _, t in turns for i in t][:T]
        ids[b, :len(row)] = torch.tensor(row); att[b, :len(row)] = True
    return ids, ids.clone(), att

=== problem lora-inject
title: Put adapters into any model
node: rank.llm
also: compose.torch descend.llm
stage: torch
load: 2/3
minutes: 15
tags: api grad

--- brief
`LoRA` wraps one linear layer. Now apply it to a whole model without editing its source.

- `inject(model, targets, r, alpha)`: freeze **every** parameter of the model. Then replace each `nn.Linear` whose own name (the last part, such as `q_proj`) is in the set `targets` by a `LoRA` around it. Change the model in place and return the number of replaced layers.
- `adapter_state(model)`: a dict of only the `A` and `B` tensors, detached clones, keyed by their full parameter names.

--- goals
- Walk through a module tree and swap nodes
- Ship a fine-tune as a small file

--- starter
import torch
import torch.nn as nn

class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

def inject(model, targets, r, alpha):
    raise NotImplementedError

def adapter_state(model):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)

def inject(model, targets, r, alpha):
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for parent in list(model.modules()):                     # a list, because the tree changes below
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(parent, name, LoRA(child, r, alpha))
                n += 1
    return n

def adapter_state(model):
    out = {}
    for path, m in model.named_modules():
        if isinstance(m, LoRA):
            out[path + '.A'] = m.A.detach().clone()
            out[path + '.B'] = m.B.detach().clone()
    return out

--- tests
class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.v_proj, self.up = nn.Linear(8, 8), nn.Linear(8, 8), nn.Linear(8, 8)
    def forward(self, x): return self.up(torch.tanh(self.q_proj(x) * self.v_proj(x)))

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(Layer(), Layer()); self.head = nn.Linear(8, 3)
    def forward(self, x): return self.head(self.layers(x))

def test_replaces_the_right_layers():
    m = Net()
    eq(inject(m, {'q_proj', 'v_proj'}, 2, 4), 4, 'number of replaced layers')
    true(isinstance(m.layers[1].v_proj, LoRA) and isinstance(m.layers[0].up, nn.Linear), 'Wrong layers were replaced.', 'api')

def test_output_is_unchanged_at_first():
    m = Net(); x = torch.randn(4, 8); before = m(x).detach()
    inject(m, {'q_proj'}, 2, 4)
    close(m(x), before, msg='output right after injection')

def test_only_adapters_train():
    m = Net(); inject(m, {'q_proj', 'v_proj'}, 2, 4)
    names = {n.split('.')[-1] for n, p in m.named_parameters() if p.requires_grad}
    true(names == {'A', 'B'}, f'These parameters train: {sorted(names)}. Only A and B should.', 'grad')

def hidden_adapter_state():
    m = Net(); inject(m, {'v_proj'}, 2, 4)
    s = adapter_state(m)
    eq(sorted(s), ['layers.0.v_proj.A', 'layers.0.v_proj.B', 'layers.1.v_proj.A', 'layers.1.v_proj.B'], 'keys')
    true(not any(t.requires_grad for t in s.values()), 'The saved tensors should be detached.', 'grad')

def hidden_top_level_layer():
    m = Net()
    eq(inject(m, {'head'}, 1, 1), 1, 'layers named head')
    true(isinstance(m.head, LoRA), 'A target directly on the model was missed.', 'api')

--- hints
- To replace a child you need its parent: `setattr(parent, name, new)`.
- Loop over `list(model.modules())` as parents and over `list(parent.named_children())` inside. The lists protect you from changing what you iterate over.
- Freeze first, inject second. The new `A` and `B` are then the only parameters that still require gradients.

--- why
For a model with $n$ target layers of size $d\times d$ the adapter holds $2nrd$ numbers, often well below 1% of the model. So one base model can serve hundreds of tasks, each a file of a few megabytes.

--- walkthrough
`setattr` on an `nn.Module` registers the new module under the old name. The old layer lives on as `base` inside the wrapper, so its weights now have a longer path: `q_proj.base.weight`. Remember this when you load checkpoints: load the base weights before you inject.

--- mistakes
- [grad] Freezing after the injection also freezes `A` and `B`.
- [api] Building the optimiser before the injection. It then holds the old parameters.

--- further
- Write `merge_all(model)`, which folds every adapter into its base and restores plain linear layers.

--- wrong grad
import torch
import torch.nn as nn
class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)
def inject(model, targets, r, alpha):
    n = 0
    for parent in list(model.modules()):
        for name, c in list(parent.named_children()):
            if isinstance(c, nn.Linear) and name in targets:
                setattr(parent, name, LoRA(c, r, alpha)); n += 1
    return n
def adapter_state(model):
    return {k: p.detach().clone() for k, p in model.named_parameters() if k.endswith(('.A', '.B'))}

=== problem nf4-codebook
title: Sixteen well-placed values
node: rank.llm
also: digits.infer
stage: component
load: 3/2
minutes: 14
tags: index shape numerics

--- brief
QLoRA stores the frozen base in 4 bits. Weights look roughly normal, so its 16 levels are not evenly spaced: they are dense near zero. The table `NF4` is given.

- `encode(w, block=64)`: `w` is any tensor whose number of elements is a multiple of `block`. Flatten it into blocks. Divide each block by its largest absolute value `scale`, then store the index of the nearest level. Return `(idx, scale)`: `idx` is uint8 $(N, \mathrm{block})$, `scale` is float $(N, 1)$. A block of zeros must not give `nan`.
- `decode(idx, scale, shape)`: the approximate weights in the original shape.

--- goals
- Quantise with a lookup table instead of a uniform grid
- Limit the damage of an outlier to its own block

--- starter
import torch

NF4 = torch.tensor([-1.0, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.0910500, 0.0,
                    0.0795803, 0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.5626170, 0.7229568, 1.0])

def encode(w, block=64):
    raise NotImplementedError

def decode(idx, scale, shape):
    raise NotImplementedError

--- solution
import torch

NF4 = torch.tensor([-1.0, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.0910500, 0.0,
                    0.0795803, 0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.5626170, 0.7229568, 1.0])

def encode(w, block=64):
    x = w.reshape(-1, block)                                    # (N, block)
    scale = x.abs().max(dim=1, keepdim=True).values             # (N, 1)
    x = x / scale.clamp_min(1e-12)
    idx = (x[..., None] - NF4).abs().argmin(-1)                 # nearest of 16 levels
    return idx.to(torch.uint8), scale

def decode(idx, scale, shape):
    return (NF4[idx.long()] * scale).reshape(shape)

--- tests
def test_levels_survive():
    idx, s = encode(NF4 * 3, block=16)
    eq(idx[0].long(), torch.arange(16), 'indices of the levels themselves')
    close(s, torch.tensor([[3.0]]), msg='scale')

def test_round_trip_error():
    w = torch.randn(32, 64) * 0.02
    idx, s = encode(w)
    eq(idx.dtype, torch.uint8, 'dtype of the indices')
    err = (decode(idx, s, w.shape) - w).pow(2).mean().sqrt() / w.std()
    true(err < 0.12, f'The relative error is {err:.2f}. Around 0.1 is possible.', 'numerics')

def test_outlier_stays_in_its_block():
    w = torch.randn(2, 64); clean = decode(*encode(w), w.shape)
    w2 = w.clone(); w2[0, 0] = 1000.
    close(decode(*encode(w2), w.shape)[1], clean[1], msg='block 1 after an outlier in block 0')

def hidden_zero_block():
    out = decode(*encode(torch.zeros(1, 64)), (1, 64))
    close(out, torch.zeros(1, 64), msg='a block of zeros')

def hidden_values():
    w = torch.randn(4, 8, 32)
    a, b = encode(w, 32), ref.encode(w, 32)
    eq(a[0].long(), b[0].long(), 'indices'); close(a[1], b[1], msg='scales')

--- hints
- `w.reshape(-1, block)` gives one row per block. Take the largest absolute value along axis 1 and keep the axis.
- Compare each value with all 16 levels by broadcasting: `x[..., None] - NF4`.
- `argmin(-1)` of the absolute differences is the index. `NF4[idx.long()]` looks the value up again.

--- why
The best place for a level is where many values are. The levels of NF4 come from equally likely slices of a normal distribution, scaled to $[-1, 1]$, with an exact zero. So the codes are used far more evenly than with 16 evenly spaced levels, where the outer ones stay almost idle.

Storage per weight: 4 bits, plus one 32-bit scale per 64 weights, which adds half a bit.

--- walkthrough
`idx` here uses one byte per 4-bit code for clarity. Real code packs two codes into one byte. During the forward pass the block is decoded to bf16, multiplied, and thrown away. Gradients flow through the frozen base to the inputs and into the small adapters, which stay in 16 bits.

--- mistakes
- [index] Indexing with a `uint8` tensor. PyTorch reads it as a mask, not as positions.
- [numerics] One scale for the whole matrix. A single outlier then pushes all other weights into the levels near zero.

--- further
- Compare the error with 16 evenly spaced levels on normal data and on uniform data.

--- wrong
import torch
NF4 = torch.tensor([-1.0, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.0910500, 0.0,
                    0.0795803, 0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.5626170, 0.7229568, 1.0])
def encode(w, block=64):
    x = w.reshape(-1, block)
    s = x.abs().max().expand(x.size(0), 1)
    return (x[..., None] / s[..., None].clamp_min(1e-12) - NF4).abs().argmin(-1).to(torch.uint8), s
def decode(idx, scale, shape):
    return (NF4[idx.long()] * scale).reshape(shape)
