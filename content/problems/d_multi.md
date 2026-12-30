=== problem clip-loss
title: Match every image to its own caption
node: embed.multi
also: embed.math surprise.torch
stage: scratch
load: 3/2
minutes: 15
tags: shape math numerics
paper: paper-clip

--- brief
`clip_loss(img, txt, logit_scale)`

- `img`, `txt`: $(\ax{B}, \ax{C})$ features. Row `i` of both belongs to the same pair. They are not normalised yet.
- `logit_scale`: a scalar tensor $s$. Similarities are multiplied by $e^{s}$, and $e^s$ is capped at 100.
- Build the $(\ax{B}, \ax{B})$ table of scaled cosines. Each image must pick its caption among all captions, and each caption its image among all images. Return the mean of the two cross-entropies.

`retrieval_at_1(img, txt)`: the fraction of images whose most similar caption is their own, as a float.

--- goals
- Read a batch as a classification problem with $\ax{B}$ classes
- Use the same table by rows and by columns

--- starter
import torch
import torch.nn.functional as F

def clip_loss(img, txt, logit_scale):
    raise NotImplementedError

def retrieval_at_1(img, txt):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def clip_loss(img, txt, logit_scale):
    img, txt = F.normalize(img, dim=-1), F.normalize(txt, dim=-1)
    logits = logit_scale.exp().clamp(max=100) * img @ txt.T       # (B, B), rows are images
    target = torch.arange(len(img), device=img.device)            # the match is on the diagonal
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2

def retrieval_at_1(img, txt):
    sim = F.normalize(img, dim=-1) @ F.normalize(txt, dim=-1).T
    return float((sim.argmax(1) == torch.arange(len(img))).float().mean())

--- tests
def test_all_equal():
    x = torch.ones(8, 4)
    close(clip_loss(x, x, torch.tensor(0.)), 2.07944, msg='nothing to tell apart: log 8')

def test_length_does_not_matter():
    a, b, s = torch.randn(5, 6), torch.randn(5, 6), torch.tensor(1.)
    close(clip_loss(a * 7, b * .1, s), clip_loss(a, b, s), msg='after rescaling the features')

def test_perfect_pairs():
    x = torch.eye(4)
    true(clip_loss(x, x, torch.tensor(3.)) < 1e-3, 'Perfect pairs at a scale of e^3 should have nearly no loss.', 'math')

def test_both_directions():
    a, b, s = torch.randn(6, 4), torch.randn(6, 4), torch.tensor(1.)
    one = F.cross_entropy(s.exp() * F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T, torch.arange(6))
    got = clip_loss(a, b, s)
    true((got - one).abs() > 1e-4, 'Only images choose captions. Add the columns: captions must choose images too.', 'logic')
    close(got, clip_loss(b, a, s), msg='swapping images and captions')
    close(got, ref.clip_loss(a, b, s))

def hidden_scale_is_capped_and_trained():
    a, b = torch.randn(4, 3), torch.randn(4, 3)
    close(clip_loss(a, b, torch.tensor(50.)), clip_loss(a, b, torch.tensor(4.60517)), msg='scale e^50 against 100')
    s = torch.tensor(1., requires_grad=True)
    clip_loss(a, b, s).backward()
    true(s.grad is not None and s.grad.abs() > 0, 'The temperature receives no gradient.', 'grad')

def hidden_retrieval():
    img = torch.eye(4)
    txt = torch.eye(4)[[0, 1, 3, 2]] * 5
    close(retrieval_at_1(img, txt), .5, msg='two of four captions swapped')

--- hints
- After normalising, a dot product is a cosine. One matrix product gives all $\ax{B}^2$ of them.
- Row `i` is a classification with $\ax{B}$ classes. Which class is right?
- `F.cross_entropy(logits, arange)` handles the rows. The same call on `logits.T` handles the columns.

--- why
$$L_{\mathrm{img}} = -\frac{1}{\ax{B}}\sum_i \log\frac{e^{\,s_{ii}/\tau}}{\sum_j e^{\,s_{ij}/\tau}}$$

Cosines lie between $-1$ and 1. Without a temperature the best possible loss for $\ax{B} = 1000$ would still be about $\log(1 + 999\,e^{-2}) \approx 4.9$. So the scale $1/\tau$ has to be large, and it is learned.

--- walkthrough
Learning $s = \log(1/\tau)$ keeps the scale positive. The cap prevents the table from becoming so sharp that single wrong pairs dominate the gradient. Every other row in the batch serves as a negative example at no extra cost, so larger batches make the task harder and the features better.

--- mistakes
- [math] No normalisation. The model can then lower its loss by making vectors longer.
- [logic] One direction only.
- [concept] Duplicated captions in a batch. The loss punishes a correct match.

--- faster
Over several GPUs, features are gathered from all of them so that every device sees all negatives. SigLIP replaces the softmax by independent yes or no questions and avoids that.

--- further
- Write the SigLIP loss: $-\log\sigma(\pm(s_{ij}/\tau + b))$, plus on the diagonal and minus elsewhere.

--- wrong logic
import torch
import torch.nn.functional as F
def clip_loss(img, txt, logit_scale):
    logits = logit_scale.exp().clamp(max=100) * F.normalize(img, dim=-1) @ F.normalize(txt, dim=-1).T
    return F.cross_entropy(logits, torch.arange(len(img)))
def retrieval_at_1(img, txt):
    sim = F.normalize(img, dim=-1) @ F.normalize(txt, dim=-1).T
    return float((sim.argmax(1) == torch.arange(len(img))).float().mean())

=== problem zero-shot-head
title: Write a classifier in words
node: embed.multi
also: score.nets
stage: component
load: 3/2
minutes: 12
tags: shape index logic
paper: paper-clip

--- brief
A trained CLIP can classify images into classes it was never trained on. The class weights come from the **text** encoder.

- `zero_shot_weights(encode_text, classes, templates)`: `encode_text` maps a list of $n$ strings to $(n, \ax{C})$. For each class fill its name into every template with `template.format(name)`. Normalise each embedding, average over the templates, normalise again. Return $(\ax{V}, \ax{C})$.
- `classify(img, W, scale=100.0)`: `img` is $(\ax{B}, \ax{C})$, not normalised. Return class probabilities $(\ax{B}, \ax{V})$.
- `accuracy(probs, y, k=1)`: the fraction of rows whose true class is among the `k` most likely, as a float.

--- goals
- See a linear classifier as a list of prototype directions
- Average directions correctly

--- starter
import torch
import torch.nn.functional as F

def zero_shot_weights(encode_text, classes, templates):
    raise NotImplementedError

def classify(img, W, scale=100.0):
    raise NotImplementedError

def accuracy(probs, y, k=1):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

@torch.no_grad()
def zero_shot_weights(encode_text, classes, templates):
    rows = []
    for name in classes:
        e = F.normalize(encode_text([t.format(name) for t in templates]), dim=-1)     # (templates, C)
        rows.append(F.normalize(e.mean(0), dim=-1))
    return torch.stack(rows)

def classify(img, W, scale=100.0):
    return (scale * F.normalize(img, dim=-1) @ W.T).softmax(dim=-1)

def accuracy(probs, y, k=1):
    top = probs.topk(k, dim=-1).indices                                               # (B, k)
    return float((top == y[:, None]).any(-1).float().mean())

--- tests
def _encode(texts):
    """A fake text encoder: a fixed random vector per word, summed, with a length that depends on the text."""
    out = []
    for t in texts:
        v = sum(torch.randn(16, generator=torch.Generator().manual_seed(sum(map(ord, w)))) for w in t.split())
        out.append(v * (1 + len(t)))
    return torch.stack(out)

_T = ['a photo of a {}', 'a drawing of a {}', '{}']

def test_shape_and_length():
    W = zero_shot_weights(_encode, ['cat', 'dog', 'car', 'tree'], _T)
    shape(W, (4, 16), 'class weights')
    close(W.norm(dim=1), torch.ones(4), msg='length of each class vector')

def test_each_template_counts_equally():
    W = zero_shot_weights(_encode, ['cat', 'dog'], _T)
    want = ref.zero_shot_weights(_encode, ['cat', 'dog'], _T)
    raw = F.normalize(torch.stack([_encode([t.format(c) for t in _T]).mean(0) for c in ('cat', 'dog')]), dim=-1)
    true(not torch.allclose(W, raw, atol=1e-4), 'Long texts dominate the average. Normalise each embedding before you average.', 'math')
    close(W, want, msg='class weights')

def test_classify():
    W = F.normalize(torch.randn(3, 8), dim=-1)
    p = classify(W * torch.tensor([[1.], [20.], [.1]]), W)
    close(p.sum(-1), torch.ones(3), msg='rows of probabilities')
    eq(p.argmax(-1).tolist(), [0, 1, 2], 'prototypes classified as themselves')

def hidden_accuracy():
    p = torch.tensor([[.5, .3, .2], [.1, .2, .7], [.4, .35, .25]])
    y = torch.tensor([0, 1, 1])
    close(accuracy(p, y), 1 / 3, msg='top 1')
    close(accuracy(p, y, k=2), 1.0, msg='top 2')

--- hints
- `W` plays the role of the weight matrix in a linear layer without bias: one row per class.
- For each class: encode all templates in one call, normalise the rows, average over axis 0, normalise the result.
- `probs.topk(k, dim=-1).indices == y[:, None]` compares every candidate with the label. `any(-1)` turns this into one answer per row.

--- why
$$p(c \mid x) = \mathrm{softmax}_c\!\left(\frac{x \cdot w_c}{\tau}\right)$$

A trained classification head learns the directions $w_c$ from labelled images. CLIP **generates** them from a sentence, so a new class costs one line of text. Averaging several templates cancels what depends on the wording and keeps what depends on the class.

--- walkthrough
The weights are computed once and reused for every image, so classifying costs one image encoding and one small matrix product. The second normalisation is needed because the mean of unit vectors is shorter than 1, and shorter for classes whose templates disagree.

--- mistakes
- [math] Averaging the raw embeddings. Then a template's vote depends on its length.
- [logic] Using the bare class name only. In web captions single words are rare, and "crane" can be a bird or a machine.

--- further
- Initialise a real linear head with `W` and fine-tune it on a few labelled images. Why is this better than a random start?

--- wrong math
import torch
import torch.nn.functional as F
def zero_shot_weights(encode_text, classes, templates):
    return torch.stack([F.normalize(encode_text([t.format(c) for t in templates]).mean(0), dim=-1) for c in classes])
def classify(img, W, scale=100.0): return (scale * F.normalize(img, dim=-1) @ W.T).softmax(-1)
def accuracy(probs, y, k=1): return float((probs.topk(k, -1).indices == y[:, None]).any(-1).float().mean())

=== problem momentum-teacher
title: A teacher made of your own past
node: average.multi
also: average.math surprise.math
stage: combine
load: 4/3
minutes: 20
tags: grad math logic

--- brief
Self-distillation in the style of DINO: a student learns to predict what a slowly moving copy of itself says about **another view** of the same image.

- `make_teacher(student)`: an independent copy that never requires grad.
- `update_teacher(teacher, student, m)`: $\theta_T \leftarrow m\,\theta_T + (1-m)\,\theta_S$ for all parameters, in place.
- `dino_loss(s, t, centre, ts=0.1, tt=0.04)`: `s` and `t` are $(\ax{B}, \ax{C})$ outputs of student and teacher. Teacher distribution: $P = \mathrm{softmax}((t - \text{centre})/t_t)$, without gradient. Return the mean over the batch of $-\sum_c P_c \log \mathrm{softmax}(s/t_s)_c$.
- `update_centre(centre, t, m=0.9)`: return the running average of the batch mean of the teacher outputs, $(\ax{C},)$.

--- goals
- Build a target from a running average instead of from labels
- Know the two tricks that prevent collapse

--- starter
import copy
import torch
import torch.nn as nn

def make_teacher(student):
    raise NotImplementedError

def update_teacher(teacher, student, m):
    raise NotImplementedError

def dino_loss(s, t, centre, ts=0.1, tt=0.04):
    raise NotImplementedError

def update_centre(centre, t, m=0.9):
    raise NotImplementedError

--- solution
import copy
import torch
import torch.nn as nn

def make_teacher(student):
    return copy.deepcopy(student).requires_grad_(False)

@torch.no_grad()
def update_teacher(teacher, student, m):
    for a, b in zip(teacher.parameters(), student.parameters()):
        a.lerp_(b, 1 - m)

def dino_loss(s, t, centre, ts=0.1, tt=0.04):
    target = ((t - centre) / tt).softmax(dim=-1).detach()
    return -(target * (s / ts).log_softmax(dim=-1)).sum(-1).mean()

@torch.no_grad()
def update_centre(centre, t, m=0.9):
    return m * centre + (1 - m) * t.mean(0)

--- tests
def test_teacher_is_a_frozen_copy():
    s = nn.Linear(3, 2)
    t = make_teacher(s)
    close(t.weight, s.weight, msg='teacher at the start')
    true(not any(p.requires_grad for p in t.parameters()), 'The teacher must not require grad.', 'grad')
    true(all(p.requires_grad for p in s.parameters()), 'The student was frozen by accident.', 'grad')
    with torch.no_grad():
        s.weight.add_(1.)
    true((t.weight - s.weight).abs().max() > .5, 'The teacher shares memory with the student.', 'logic')

def test_update():
    s = nn.Linear(2, 2); t = make_teacher(s)
    with torch.no_grad():
        s.weight.fill_(1.); t.weight.fill_(0.)
    update_teacher(t, s, 0.9)
    close(t.weight, torch.full((2, 2), .1), msg='teacher after one update with m = 0.9')

def test_loss_value():
    s, t, c = torch.randn(4, 6), torch.randn(4, 6), torch.randn(6)
    close(dino_loss(s, t, c), ref.dino_loss(s, t, c), msg='loss')
    z = torch.zeros(2, 5)
    close(dino_loss(z, z, torch.zeros(5)), 1.60944, msg='two uniform distributions, log 5')

def hidden_gradient_only_for_the_student():
    s, t = torch.randn(4, 6, requires_grad=True), torch.randn(4, 6, requires_grad=True)
    dino_loss(s, t, torch.zeros(6)).backward()
    true(s.grad.abs().sum() > 0, 'The student receives no gradient.', 'grad')
    true(t.grad is None or t.grad.abs().sum() == 0, 'The teacher receives a gradient.', 'grad')

def hidden_centre():
    c = update_centre(torch.tensor([1., 0.]), torch.tensor([[1., 2.], [3., 4.]]), m=0.9)
    close(c, torch.tensor([1.1, .3]), msg='centre')

def hidden_centring_removes_a_shared_favourite():
    t = torch.randn(64, 5) * .02; t[:, 2] += 3.                      # every image votes for feature 2
    p = ((t - t.mean(0)) / .04).softmax(-1).mean(0)
    s = torch.zeros(64, 5); s[:, 2] = 3.
    true(dino_loss(s, t, t.mean(0)) > dino_loss(torch.zeros(64, 5), t, t.mean(0)), 'A student that always answers the same must not be rewarded once the centre is subtracted.', 'math')

--- hints
- `copy.deepcopy(student).requires_grad_(False)` freezes the copy only.
- `a.lerp_(b, 1 - m)` under `no_grad` is the running average, in place.
- Centre and sharpen the teacher: subtract, divide by `tt`, softmax, detach. The student gets `log_softmax(s / ts)`.

--- why
A network that must agree with itself has two lazy solutions: always the same class, or always the uniform distribution. **Centring** removes what all images share and prevents the first. **Sharpening** ($t_t < t_s$) demands clear answers and prevents the second. Each trick alone would push towards the other collapse.

--- walkthrough
The average of past students is usually better than the current student, as with EMA weights in diffusion. So there is always something left to learn from the teacher. The gradient only ever goes to the student.

--- mistakes
- [grad] Letting the gradient into the teacher. Both sides then meet at a trivial point.
- [math] Subtracting the centre from the student.
- [logic] Showing both networks the same view. Predicting your own output teaches nothing.

--- further
- In a real run compare a nearest-neighbour classifier on teacher features with one on student features.

--- wrong grad
import copy
import torch
import torch.nn as nn
def make_teacher(student): return copy.deepcopy(student).requires_grad_(False)
@torch.no_grad()
def update_teacher(teacher, student, m):
    for a, b in zip(teacher.parameters(), student.parameters()): a.lerp_(b, 1 - m)
def dino_loss(s, t, centre, ts=0.1, tt=0.04):
    return -(((t - centre) / tt).softmax(-1) * (s / ts).log_softmax(-1)).sum(-1).mean()
@torch.no_grad()
def update_centre(centre, t, m=0.9): return m * centre + (1 - m) * t.mean(0)

=== problem splice-image-tokens
title: Put the picture into the sentence
node: shape.multi
also: embed.torch view.vision shape.seq
stage: scratch
load: 4/3
minutes: 20
tags: index shape mask

--- brief
A vision-language model reads one stream of vectors. In the text, the special id `IMG` marks the place of an image. Replace each such token by the $N$ patch vectors of that image.

`splice(ids, table, images, IMG)`

- `ids`: a list of $\ax{B}$ lists of ints, of different lengths. Each contains `IMG` zero or more times.
- `table`: an `nn.Embedding(V, C)` for the ordinary tokens. `IMG` is **not** a row of the table.
- `images`: $(M, N, \ax{C})$, the images of the whole batch in reading order.

Return `(x, mask, is_image)`, padded on the right to the longest **expanded** row:

- `x`: $(\ax{B}, \ax{T}, \ax{C})$, zeros at padding
- `mask`: bool $(\ax{B}, \ax{T})$, `True` at real positions
- `is_image`: bool $(\ax{B}, \ax{T})$, `True` at patch positions

Raise `ValueError` when the number of `IMG` tokens is not $M$. Loops over rows and segments are fine.

--- goals
- Build one sequence from two sources
- Keep the bookkeeping that the loss will need later

--- starter
import torch
import torch.nn as nn

def splice(ids, table, images, IMG):
    raise NotImplementedError

--- solution
import torch
import torch.nn as nn

def splice(ids, table, images, IMG):
    M, N, C = images.shape
    if sum(row.count(IMG) for row in ids) != M:
        raise ValueError('%d images for %d image tokens' % (M, sum(row.count(IMG) for row in ids)))
    T = max(len(row) + row.count(IMG) * (N - 1) for row in ids)
    x = images.new_zeros(len(ids), T, C)
    mask = torch.zeros(len(ids), T, dtype=torch.bool)
    is_image = torch.zeros_like(mask)
    m = 0                                             # next image of the batch
    for b, row in enumerate(ids):
        at = 0                                        # next free position in this row
        for tok in row:
            if tok == IMG:
                x[b, at:at + N] = images[m]
                is_image[b, at:at + N] = True
                at, m = at + N, m + 1
            else:
                x[b, at] = table.weight[tok]
                at += 1
        mask[b, :at] = True
    return x, mask, is_image

--- tests
def _data():
    table = nn.Embedding(10, 4)
    return table, torch.randn(2, 3, 4)

def test_one_row():
    table, img = _data()
    x, mask, vis = splice([[1, -1, 2]], table, img[:1], -1)
    shape(x, (1, 5, 4), 'x: two words and three patches')
    close(x[0, 0], table.weight[1], msg='first word')
    close(x[0, 1:4], img[0], msg='patches')
    close(x[0, 4], table.weight[2], msg='word after the image')
    eq(vis.tolist(), [[False, True, True, True, False]], 'is_image')

def test_padding():
    table, img = _data()
    x, mask, vis = splice([[1, -1], [5], [-1, 3, 4]], table, img, -1)
    shape(x, (3, 5, 4), 'x')
    eq(mask.sum(1).tolist(), [4, 1, 5], 'real positions per row')
    true(x[1, 1:].abs().sum() == 0, 'Padding must be zero.', 'mask')
    true(not torch.allclose(x[2, :3], img[0]), 'Row 2 shows the first image again. The image counter runs over the whole batch, not over one row.', 'index')
    close(x[2, :3], img[1], msg='the third row must get the second image')

def test_wrong_number_of_images():
    table, img = _data()
    raises(lambda: splice([[1, -1, 2]], table, img, -1), ValueError, 'One image token and two images: raise ValueError.')

def hidden_two_images_in_a_row():
    table, img = _data()
    x, mask, vis = splice([[-1, 7, -1]], table, img, -1)
    close(x[0], torch.cat([img[0], table.weight[7][None], img[1]]), msg='image, word, image')

def hidden_gradients_reach_both_sources():
    table, img = _data()
    img.requires_grad_()
    splice([[1, -1], [-1, 2]], table, img, -1)[0].pow(2).sum().backward()
    true(img.grad is not None and (img.grad != 0).all(), 'The images receive no gradient, so the projector could not be trained.', 'grad')
    eq(table.weight.grad.abs().sum(1).nonzero().flatten().tolist(), [1, 2], 'table rows that receive a gradient')

--- hints
- First compute the expanded length of each row: every `IMG` contributes `N` instead of 1.
- Keep two counters: the next free position in the row, and the next image of the **batch**. Only the first is reset for each row.
- Writing into a zero tensor with `x[b, at:at+N] = images[m]` is differentiable. `table(tok)` would crash for `IMG`, so branch first.

--- why
A transformer does not know where its input vectors come from. After splicing, patches and words are simply positions in one sequence, and the ordinary causal attention lets every later word look at every patch. This is why a language model can learn to see without changing a single layer.

--- walkthrough
`is_image` is needed later: patches have no next-token target, so the loss must skip them. The length of one image, $N$, is usually hundreds of tokens, far more than the question. It dominates the cost.

--- mistakes
- [index] Resetting the image counter for each row. Every row then shows the first picture.
- [shape] Padding to the longest **original** row, which cuts sentences off.
- [api] Looking up `IMG` in the table.

--- faster
Reserve $N$ copies of the image token while tokenising. Then `x = table(ids)` followed by `x[is_image] = images.flatten(0, 1)` does everything without a loop.

--- further
- Implement that faster version. What must `V` be, so that the lookup of the image token does not fail?

--- wrong index
import torch
import torch.nn as nn
def splice(ids, table, images, IMG):
    M, N, C = images.shape
    if sum(r.count(IMG) for r in ids) != M:
        raise ValueError
    rows, vis = [], []
    for row in ids:
        m, parts, v = 0, [], []
        for t in row:
            if t == IMG:
                parts.append(images[m]); v += [True] * N; m += 1
            else:
                parts.append(table.weight[t][None]); v.append(False)
        rows.append(torch.cat(parts)); vis.append(torch.tensor(v))
    x = nn.utils.rnn.pad_sequence(rows, batch_first=True)
    n = torch.tensor([len(r) for r in rows])
    return x, torch.arange(x.size(1)) < n[:, None], nn.utils.rnn.pad_sequence(vis, batch_first=True)

=== problem cross-attention-connector
title: Let words look at patches
node: lookup.multi
also: shape.tfm skip.vision
stage: scratch
load: 4/3
minutes: 20
tags: shape mask init

--- brief
Queries come from the text, keys and values from the image.

`CrossAttention(C, D, H)`: text width `C`, image width `D`, `H` heads. Layers without bias: `q` (`C` to `C`), `kv` (`D` to `2C`), `out` (`C` to `C`), and a scalar parameter `gate` that starts at 0.

`forward(x, ctx, mask=None)`

- `x` $(\ax{B}, \ax{T}, \ax{C})$, `ctx` $(\ax{B}, S, D)$
- `mask` $(\ax{B}, S)$ bool, `True` at real image tokens. A row that is **entirely** `False` means "no image": the output for that row must equal `x` and must not be `nan`.
- return `x + tanh(gate) * attention`, $(\ax{B}, \ax{T}, \ax{C})$

`Resampler(C, n, H)`: holds `n` learned queries $(1, n, \ax{C})$ in `self.queries` and one `CrossAttention(C, C, H)` in `self.att`, whose gate starts at 1. It maps $(\ax{B}, S, \ax{C})$ to $(\ax{B}, n, \ax{C})$, for any $S$.

`F.scaled_dot_product_attention` is allowed.

--- goals
- Attend from one sequence to another of a different length and width
- Add a connector to a trained model without disturbing it

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    def __init__(self, C, D, H):
        super().__init__()

    def forward(self, x, ctx, mask=None):
        raise NotImplementedError

class Resampler(nn.Module):
    def __init__(self, C, n, H):
        super().__init__()

    def forward(self, ctx, mask=None):
        raise NotImplementedError

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    def __init__(self, C, D, H):
        super().__init__()
        self.H = H
        self.q = nn.Linear(C, C, bias=False)
        self.kv = nn.Linear(D, 2 * C, bias=False)
        self.out = nn.Linear(C, C, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, x, ctx, mask=None):
        heads = lambda t: t.view(t.size(0), t.size(1), self.H, -1).transpose(1, 2)     # (B, H, len, C/H)
        q = heads(self.q(x))
        k, v = map(heads, self.kv(ctx).chunk(2, dim=-1))
        any_image = None
        if mask is not None:
            any_image = mask.any(-1)[:, None, None]                                    # (B, 1, 1)
            mask = (mask | ~any_image[:, 0])[:, None, None]                            # (B, 1, 1, S), never all False
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = self.out(y.transpose(1, 2).reshape(x.shape))
        if any_image is not None:
            y = y * any_image
        return x + self.gate.tanh() * y

class Resampler(nn.Module):
    def __init__(self, C, n, H):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, n, C) * 0.02)
        self.att = CrossAttention(C, C, H)
        nn.init.ones_(self.att.gate)

    def forward(self, ctx, mask=None):
        return self.att(self.queries.expand(len(ctx), -1, -1), ctx, mask)

--- tests
def _open(m):
    with torch.no_grad():
        m.gate.fill_(1.)
    return m

def test_starts_neutral():
    x = torch.randn(2, 5, 8)
    close(CrossAttention(8, 6, 2)(x, torch.randn(2, 9, 6)), x, msg='output before training')

def test_shapes():
    m = _open(CrossAttention(8, 6, 2))
    shape(m(torch.randn(2, 5, 8), torch.randn(2, 9, 6)), (2, 5, 8), 'output')
    shape(Resampler(8, 4, 2)(torch.randn(3, 50, 8)), (3, 4, 8), 'resampler, 50 tokens in')
    shape(Resampler(8, 4, 2)(torch.randn(3, 7, 8)), (3, 4, 8), 'resampler, 7 tokens in')

def test_masked_tokens_are_invisible():
    m = _open(CrossAttention(8, 6, 2))
    x, ctx = torch.randn(2, 5, 8), torch.randn(2, 9, 6)
    mask = torch.ones(2, 9).bool(); mask[1, 4:] = False
    other = ctx.clone(); other[1, 4:] = 50.
    close(m(x, other, mask), m(x, ctx, mask), msg='after changing masked image tokens')

def test_no_image():
    m = _open(CrossAttention(8, 6, 2))
    x, ctx = torch.randn(2, 5, 8), torch.randn(2, 9, 6)
    mask = torch.ones(2, 9).bool(); mask[0] = False
    y = m(x, ctx, mask)
    true(torch.isfinite(y).all(), 'A row without any image gives nan: softmax over only -inf.', 'mask')
    close(y[0], x[0], msg='the row without an image')
    true((y[1] - x[1]).abs().max() > 1e-4, 'The row with an image did not change.', 'logic')

def hidden_values():
    a, b = _open(CrossAttention(8, 6, 4)), ref.CrossAttention(8, 6, 4)
    b.load_state_dict(a.state_dict())
    x, ctx = torch.randn(2, 3, 8), torch.randn(2, 7, 6)
    close(a(x, ctx), b(x, ctx), msg='against the reference')

def hidden_order_of_image_tokens_does_not_matter():
    m = _open(CrossAttention(8, 6, 2))
    x, ctx = torch.randn(1, 3, 8), torch.randn(1, 7, 6)
    close(m(x, ctx.flip(1)), m(x, ctx), msg='after reversing the image tokens')

def hidden_gate_learns():
    m = CrossAttention(8, 6, 2)
    m(torch.randn(2, 5, 8), torch.randn(2, 9, 6)).pow(2).sum().backward()
    true(m.gate.grad is not None and m.gate.grad.abs() > 0, 'The gate gets no gradient, so the connector never opens.', 'init')

--- hints
- The score table is $(\ax{T}, S)$: one row per word, one column per patch. The shared axis is the head width, so both sides are projected to `C`.
- `kv` maps width `D` to `2C`. Split it in two, then cut each into heads with its **own** length: `t.view(B, t.size(1), H, -1)`.
- For rows without an image, open the mask completely so that the softmax is finite, and multiply the result by 0 for these rows.

--- why
$$x \leftarrow x + \tanh(g)\;\mathrm{softmax}\!\left(\frac{Q_{\text{text}}K_{\text{img}}^{\top}}{\sqrt{d}}\right) V_{\text{img}}$$

With $g = 0$ the language model is exactly what it was before. The slope of $\tanh$ at 0 is 1, so $g$ gets a gradient at once and opens the road as far as it helps.

--- walkthrough
Self-attention is the special case `ctx = x`. The output always has the length of the queries. The resampler uses that: a fixed number of learned queries turns any number of patches into `n` tokens.

--- mistakes
- [shape] Viewing keys with the length of the text.
- [mask] Passing an all-`False` row to the softmax.
- [init] Zeroing `out` **and** the gate. Both gradients vanish then, as with LoRA when both matrices are zero.

--- further
- Compare the costs of two designs with 32 text tokens and 576 patches: splicing them into the stream, or cross-attention.

--- wrong mask
import torch
import torch.nn as nn
import torch.nn.functional as F
class CrossAttention(nn.Module):
    def __init__(self, C, D, H):
        super().__init__()
        self.H = H
        self.q, self.kv, self.out = nn.Linear(C, C, bias=False), nn.Linear(D, 2 * C, bias=False), nn.Linear(C, C, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))
    def forward(self, x, ctx, mask=None):
        h = lambda t: t.view(t.size(0), t.size(1), self.H, -1).transpose(1, 2)
        k, v = map(h, self.kv(ctx).chunk(2, -1))
        y = F.scaled_dot_product_attention(h(self.q(x)), k, v, attn_mask=None if mask is None else mask[:, None, None])
        return x + self.gate.tanh() * self.out(y.transpose(1, 2).reshape(x.shape))
class Resampler(nn.Module):
    def __init__(self, C, n, H):
        super().__init__()
        self.queries, self.att = nn.Parameter(torch.randn(1, n, C) * .02), CrossAttention(C, C, H)
        nn.init.ones_(self.att.gate)
    def forward(self, ctx, mask=None): return self.att(self.queries.expand(len(ctx), -1, -1), ctx, mask)

=== problem vlm-from-scratch
title: A vision-language model that answers questions about digits
node: compose.multi
also: shape.multi lookup.multi descend.llm view.vision surprise.llm
stage: blind
load: 5/5
minutes: 45
tags: shape mask index grad logic

--- brief
Assemble a tiny LLaVA. No template and few hints: this is the exam for the whole column.

`VLM(encoder, lm_width, V, H=4, layers=2, T_max=64)`

- `encoder`: a **frozen** module that maps images $(\ax{B}, 1, 8, 8)$ to patch features $(\ax{B}, N, D)$ with `encoder.N` and `encoder.D`. It must never change, in value or in mode.
- `projector`: linear `D` to `lm_width`, GELU, linear to `lm_width`.
- A causal language model of your own: token table, learned positions of length `T_max`, `layers` pre-norm blocks, final norm, a head to `V` logits.

`forward(img, ids)`: the sequence is **all patches first, then the text** `ids` $(\ax{B}, \ax{T})$. Return logits for the text positions only, $(\ax{B}, \ax{T}, \ax{V})$.

`loss(img, ids, prompt_len)`: next-token cross-entropy on the **answer** only. The first `prompt_len[b]` tokens of row $b$ are the question and are not targets. The first answer token is predicted from the last question token. Targets equal to 0 are padding and are ignored. Average over all counted tokens.

`answer(img, ids, n)`: append `n` greedy tokens to `ids` (all rows have equal length here) and return only the new ones, $(\ax{B}, n)$.

--- goals
- Combine frozen features, a projector and a causal model
- Compute the loss on the right tokens and on no others

--- starter
import torch
import torch.nn as nn
import torch.nn.functional as F

class VLM(nn.Module):
    pass

--- solution
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.n1, self.n2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.mlp = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.n2(x))

class VLM(nn.Module):
    def __init__(self, encoder, lm_width, V, H=4, layers=2, T_max=64):
        super().__init__()
        C = lm_width
        self.encoder = encoder.eval().requires_grad_(False)
        self.projector = nn.Sequential(nn.Linear(encoder.D, C), nn.GELU(), nn.Linear(C, C))
        self.table = nn.Embedding(V, C)
        self.pos = nn.Parameter(torch.randn(1, T_max, C) * 0.02)
        self.blocks = nn.Sequential(*[Block(C, H) for _ in range(layers)])
        self.norm, self.head = nn.LayerNorm(C), nn.Linear(C, V)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, img, ids):
        with torch.no_grad():
            feats = self.encoder(img)                               # (B, N, D)
        x = torch.cat([self.projector(feats), self.table(ids)], 1)  # (B, N+T, C)
        x = self.blocks(x + self.pos[:, :x.size(1)])
        return self.head(self.norm(x[:, feats.size(1):]))           # text positions only

    def loss(self, img, ids, prompt_len):
        logits = self(img, ids[:, :-1])                             # position t predicts token t+1
        target = ids[:, 1:].clone()
        at = torch.arange(1, ids.size(1))                           # index of each target in ids
        target[at < prompt_len[:, None]] = 0                        # question tokens are not targets
        return F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=0)

    @torch.no_grad()
    def answer(self, img, ids, n):
        start = ids.size(1)
        for _ in range(n):
            ids = torch.cat([ids, self(img, ids)[:, -1:].argmax(-1)], 1)
        return ids[:, start:]

--- tests
class _Enc(nn.Module):
    N, D = 16, 4
    def __init__(self):
        super().__init__()
        self.norm = nn.BatchNorm1d(4)
        self.scale = nn.Parameter(torch.ones(1))
    def forward(self, x):
        B = len(x)
        p = x.view(B, 4, 2, 4, 2).permute(0, 1, 3, 2, 4).reshape(B, 16, 4)
        return self.norm(p.transpose(1, 2)).transpose(1, 2) * self.scale

def _model(V=20):
    return VLM(_Enc(), 32, V)

def test_shape():
    shape(_model()(torch.rand(3, 1, 8, 8), torch.randint(1, 20, (3, 7))), (3, 7, 20), 'logits for the text')

def test_text_sees_the_image_but_not_the_future():
    m = _model().eval()
    img, ids = torch.rand(1, 1, 8, 8), torch.randint(1, 20, (1, 6))
    base = m(img, ids)
    true((m(1 - img, ids)[:, 0] - base[:, 0]).abs().max() > 1e-6, 'The image has no effect on the first text position.', 'logic')
    late = ids.clone(); late[0, 4] = ids[0, 4] % 19 + 1
    true(torch.allclose(m(img, late)[:, :4], base[:, :4], atol=1e-5), 'Changing token 4 changed earlier logits.', 'mask')

def test_only_the_answer_counts():
    m = _model().eval()
    img, ids = torch.rand(2, 1, 8, 8), torch.randint(1, 20, (2, 6))
    n = torch.tensor([4, 5])
    ids[0, 5] = 0
    lp = m(img, ids[:, :-1]).log_softmax(-1)
    want = -(lp[0, 3, ids[0, 4]] + lp[1, 4, ids[1, 5]]) / 2
    close(m.loss(img, ids, n), want, msg='one answer token per row, one of them followed by padding')

def hidden_encoder_is_frozen():
    enc = _Enc()
    before = {k: v.clone() for k, v in enc.state_dict().items()}
    m = VLM(enc, 32, 20)
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(2):
        loss = m.loss(torch.rand(4, 1, 8, 8) + 3, torch.randint(1, 20, (4, 6)), torch.tensor([3] * 4))
        opt.zero_grad(); loss.backward(); opt.step()
    for k, v in enc.state_dict().items():
        true(torch.equal(v, before[k]), 'Encoder entry %r changed during training.' % k, 'grad')
    true(m.projector[0].weight.grad.abs().sum() > 0, 'The projector receives no gradient.', 'grad')

def hidden_answer_is_greedy():
    m = _model().eval()
    img, ids = torch.rand(2, 1, 8, 8), torch.randint(1, 20, (2, 3))
    out = m.answer(img, ids, 3)
    shape(out, (2, 3), 'new tokens')
    whole = m(img, torch.cat([ids, out], 1)).argmax(-1)
    close(out, whole[:, 2:5], msg='each new token must be the argmax given everything before it')

def hidden_it_learns_to_name_digits():
    import lab
    x, y = lab.digits()
    keep = y < 3
    x, y = x[keep], y[keep]
    ask = torch.tensor([10, 11, 12])                               # "which digit ?"
    ids = torch.cat([ask.expand(len(y), 3), (y + 1)[:, None]], 1)
    m = _model()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3)
    for _ in range(60):
        j = torch.randint(0, len(y), (48,))
        loss = m.loss(x[j], ids[j], torch.full((48,), 3))
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    acc = (m.answer(x[:200], ids[:200, :3], 1)[:, 0] == y[:200] + 1).float().mean()
    true(acc > .7, 'After 60 steps the model names %.0f%% of three digits correctly. Guessing gives 33%%.' % (100 * acc), 'logic')

--- hints
- Draw the sequence for one row: $N$ patches, question, answer. Mark under every position which token it must predict, and cross out those that do not count.
- Run the model on `ids[:, :-1]` and compare with `ids[:, 1:]`. A target with index `i` in `ids` counts when `i >= prompt_len[b]` and `ids[b, i] != 0`.
- For the frozen encoder reuse what you know: `requires_grad_(False)`, `no_grad` in forward, and a `train()` that puts the encoder back into evaluation mode.

--- why
The projector translates: it maps the directions of the image encoder into directions that the language model already uses for words. In LLaVA it is a two-layer network, and first it is the **only** trained part. A few million weights connect two large models.

Averaging over answer tokens only matters because questions are often long and always similar. Otherwise the model would spend its effort on learning to ask.

--- walkthrough
`is_causal=True` also hides later patches from earlier ones, which costs little because all text comes after all patches. The logits are cut before the head, so no work is wasted on patch positions.

--- mistakes
- [index] Marking the first `prompt_len` **targets** instead of `prompt_len - 1`. The first answer token is then never trained, and that is often the most important one.
- [mask] Counting padding as an answer.
- [grad] An encoder whose batch-norm statistics drift.

--- further
- Let patches attend to all patches (a prefix mask). Does it help?
- Unfreeze the language model after the projector has converged, with a learning rate ten times smaller.

--- wrong logic
import torch
import torch.nn as nn
import torch.nn.functional as F
class VLM(nn.Module):
    def __init__(self, encoder, lm_width, V, H=4, layers=2, T_max=64):
        super().__init__()
        C = lm_width
        self.encoder = encoder.eval().requires_grad_(False)
        self.projector = nn.Sequential(nn.Linear(encoder.D, C), nn.GELU(), nn.Linear(C, C))
        self.table, self.pos = nn.Embedding(V, C), nn.Parameter(torch.randn(1, T_max, C) * .02)
        layer = lambda: nn.TransformerEncoderLayer(C, H, 4 * C, 0.0)
        self.blocks, self.head = nn.ModuleList([layer() for _ in range(layers)]), nn.Linear(C, V)
    def train(self, mode=True):
        super().train(mode); self.encoder.eval(); return self
    def forward(self, img, ids):
        f = self.encoder(img)
        x = torch.cat([self.projector(f), self.table(ids)], 1)
        x = (x + self.pos[:, :x.size(1)]).transpose(0, 1)
        no = torch.ones(len(x), len(x)).triu(1).bool()
        for b in self.blocks: x = b(x, src_mask=no)
        return self.head(x.transpose(0, 1)[:, f.size(1):])
    def loss(self, img, ids, prompt_len):
        t = ids[:, 1:].clone()
        t[torch.arange(ids.size(1) - 1) < prompt_len[:, None]] = 0
        return F.cross_entropy(self(img, ids[:, :-1]).flatten(0, 1), t.flatten(), ignore_index=0)
    @torch.no_grad()
    def answer(self, img, ids, n):
        k = ids.size(1)
        for _ in range(n): ids = torch.cat([ids, self(img, ids)[:, -1:].argmax(-1)], 1)
        return ids[:, k:]

=== problem classifier-free-guidance
title: Turn up the prompt
node: noise.multi
also: noise.gen score.math
stage: component
load: 2/2
minutes: 12
tags: math shape logic

--- brief
One model learns the conditional and the unconditional prediction. At sampling time you exaggerate the difference.

- `drop_labels(y, p, null, g)`: `y` holds int64 labels $(\ax{B},)$. Replace each one, independently with probability `p`, by the id `null`. Decide with `torch.rand(B, generator=g) < p`. Do not change `y` itself.
- `guided(model, x, t, y, w, null)`: return

$$\epsilon_\varnothing + w\,(\epsilon_y - \epsilon_\varnothing)$$

Call `model(x, t, y)` exactly **once**, on a batch of twice the size.

- `rescale(eps, eps_y)`: for large `w` the result grows. Scale each example of `eps` so that its standard deviation (over all axes but the batch) equals that of `eps_y`.

--- goals
- Get two models from one, by dropping the condition at random
- See guidance as walking past the conditional prediction

--- starter
import torch

def drop_labels(y, p, null, g=None):
    raise NotImplementedError

def guided(model, x, t, y, w, null):
    raise NotImplementedError

def rescale(eps, eps_y):
    raise NotImplementedError

--- solution
import torch

def drop_labels(y, p, null, g=None):
    drop = torch.rand(len(y), generator=g) < p
    return torch.where(drop, torch.full_like(y, null), y)

def guided(model, x, t, y, w, null):
    both = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, null)]))
    cond, free = both.chunk(2)
    return free + w * (cond - free)

def rescale(eps, eps_y):
    std = lambda e: e.flatten(1).std(dim=1).view(-1, *[1] * (e.dim() - 1))
    return eps * std(eps_y) / std(eps)

--- tests
def _model(calls=None):
    def f(x, t, y):
        if calls is not None:
            calls.append(len(x))
        return x * 0.1 + y.view(-1, 1).float() + t.view(-1, 1).float() * 0.01
    return f

def test_three_settings():
    x, t, y = torch.randn(3, 2), torch.tensor([1, 2, 3]), torch.tensor([4, 5, 6])
    m = _model()
    free, cond = m(x, t, torch.zeros(3)), m(x, t, y)
    zero = guided(m, x, t, y, 0., 0)
    true(not torch.allclose(zero, cond), 'With w = 0 you get the conditional prediction. Start from the unconditional one: free + w * (cond - free).', 'math')
    close(zero, free, msg='w = 0 ignores the label')
    close(guided(m, x, t, y, 1., 0), cond, msg='w = 1 is the ordinary conditional model')
    close(guided(m, x, t, y, 3., 0), free + 3 * (cond - free), msg='w = 3')

def test_one_call():
    calls = []
    guided(_model(calls), torch.randn(3, 2), torch.zeros(3).long(), torch.ones(3).long(), 2., 0)
    eq(calls, [6], 'batch sizes of the model calls')

def test_drop():
    y = torch.arange(1, 1001)
    z = drop_labels(y, 0.1, 0, torch.Generator().manual_seed(0))
    n = int((z == 0).sum())
    true(70 < n < 130, '%d of 1000 labels were dropped. About 100 were expected.' % n, 'math')
    true(torch.equal(z[z != 0], y[z != 0]), 'The labels that were kept have changed.', 'logic')
    true(int((y == 0).sum()) == 0, 'The input y was modified in place.', 'logic')

def hidden_drop_extremes():
    y = torch.arange(1, 9)
    close(drop_labels(y, 0.0, 0), y, msg='p = 0')
    close(drop_labels(y, 1.0, 0), torch.zeros(8).long(), msg='p = 1')

def hidden_rescale():
    a, b = torch.randn(3, 2, 4, 4) * torch.tensor([1., 5., 9.]).view(3, 1, 1, 1), torch.randn(3, 2, 4, 4)
    r = rescale(a, b)
    close(r.flatten(1).std(1), b.flatten(1).std(1), msg='standard deviation per example')
    close(r[1] / a[1], torch.full((2, 4, 4), float(b[1].std() / a[1].std())), msg='one factor for the whole example')

--- hints
- `w = 1` must give back the ordinary conditional prediction. Check your formula with that.
- Concatenate everything along the batch: `[x, x]`, `[t, t]`, `[y, null]`. Then `chunk(2)` the output.
- For `rescale`, flatten all but the batch axis, take `std(dim=1)` and view it back to $(\ax{B}, 1, \dots)$.

--- why
In terms of densities, guidance samples from something like

$$p(x)\,p(y \mid x)^{w}$$

because $\nabla\log p(y\mid x) = \nabla\log p(x\mid y) - \nabla\log p(x)$, and a noise prediction is a negative, scaled gradient of the log density. $w > 1$ prefers images that a classifier would label $y$ with great confidence. You get clearer images and less variety.

--- walkthrough
Dropping about 10% of the labels while training teaches the same network the unconditional case under the id `null`. One call with a double batch is simpler and usually faster than two calls. Guidance therefore doubles the compute for each step.

--- mistakes
- [math] `cond + w * (cond - free)`. Several papers use this scale, where $w = 0$ is the conditional model. Check which one your code base means.
- [logic] One coin for the whole batch instead of one for each example.

--- further
- A **negative prompt** replaces `null` by another text. What does the formula do then?

--- wrong math
import torch
def drop_labels(y, p, null, g=None):
    return torch.where(torch.rand(len(y), generator=g) < p, torch.full_like(y, null), y)
def guided(model, x, t, y, w, null):
    c, f = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, null)])).chunk(2)
    return c + w * (c - f)
def rescale(eps, eps_y):
    s = lambda e: e.flatten(1).std(1).view(-1, *[1] * (e.dim() - 1))
    return eps * s(eps_y) / s(eps)
