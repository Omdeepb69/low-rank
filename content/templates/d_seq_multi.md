=== template lstm-lm
title: LSTM language model
group: Language models
node: gate.seq

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTMLanguageModel(nn.Module):
    def __init__(self, V, C=256, layers=2, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(V, C)
        self.rnn = nn.LSTM(C, C, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(C, V)
        self.head.weight = self.emb.weight                      # tied
        nn.init.normal_(self.emb.weight, std=0.02)
        for name, p in self.rnn.named_parameters():
            if 'bias_ih' in name:
                p.data[C:2 * C] = 1.0                           # forget gate starts open

    def forward(self, ids, state=None):                         # (B, T)
        y, state = self.rnn(self.drop(self.emb(ids)), state)
        return self.head(self.drop(y)), state

    @torch.no_grad()
    def generate(self, ids, n, temperature=1.0):
        self.eval()
        logits, state = self(ids)
        out = [ids]
        for _ in range(n):
            p = (logits[:, -1] / temperature).softmax(-1)
            nxt = torch.multinomial(p, 1)
            out.append(nxt)
            logits, state = self(nxt, state)                    # one step, constant cost
        return torch.cat(out, dim=1)

def stream(ids, B, T):
    """Cut one long text into B parallel tracks and yield consecutive windows."""
    n = (len(ids) - 1) // B
    x, y = ids[:n * B].view(B, n), ids[1:n * B + 1].view(B, n)
    for i in range(0, n - T + 1, T):
        yield x[:, i:i + T], y[:, i:i + T]

def train_epoch(model, opt, ids, B=16, T=32, clip=1.0):
    model.train()
    state = None
    for x, y in stream(ids, B, T):
        if state is not None:
            state = tuple(s.detach() for s in state)            # keep the memory, cut the graph
        logits, state = model(x, state)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
    return loss.item()

--- use
import lab
torch.manual_seed(0)
text = lab.text()[:20000]
chars = sorted(set(text))
index = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([index[c] for c in text])
model = LSTMLanguageModel(len(chars), C=64, layers=1, dropout=0.0)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for epoch in range(3):
    print(f'epoch {epoch}   loss {train_epoch(model, opt, ids):.2f}')
print(''.join(chars[i] for i in model.generate(ids[None, :10], 60, temperature=0.7)[0].tolist()))

--- what
A recurrent model that reads a text token by token and predicts the next one from a memory of fixed size.

--- why
Constant memory and constant cost per generated token, with no limit on the length. It is also the baseline every new sequence model has to beat.

--- how
The text is cut into parallel tracks, so that each window continues the previous one. The state is carried over and detached. The gradient sees `T` steps, the memory reaches further back.

--- when
Small models on small devices, streaming signals, and comparisons. For strong language models use a transformer.

--- params
- `C`, `layers`: width and depth.
- `T`: how many steps the gradient goes back.
- `clip`: largest gradient norm. Needed, because recurrent gradients can explode.

--- mistakes
- [grad] No `detach` on the carried state. The second backward fails, or the graph grows without end.
- [logic] Shuffled windows together with a carried state. The memory then belongs to another text.
- [shape] Without `batch_first=True` the LSTM reads $(\ax{T}, \ax{B}, \ax{C})$.

--- performance
Time steps cannot run in parallel. On a GPU a transformer of equal size trains many times faster.

--- alternatives
`nn.GRU` with one gate fewer. State-space models such as Mamba keep the constant memory and train in parallel.

=== template clip-loss
title: Contrastive loss for image and text
group: Multimodal
node: embed.multi

--- code
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class ClipLoss(nn.Module):
    """Symmetric cross-entropy over all pairs in the batch. Inputs: (B, C) each, not normalised."""
    def __init__(self, temperature=0.07, max_scale=100.0):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / temperature)))
        self.max_log = math.log(max_scale)

    def forward(self, image, text):
        image, text = F.normalize(image.float(), dim=-1), F.normalize(text.float(), dim=-1)
        scale = self.log_scale.clamp(max=self.max_log).exp()
        logits = scale * image @ text.T                               # (B, B)
        target = torch.arange(len(logits), device=logits.device)
        loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        hit = (logits.argmax(1) == target).float().mean()
        return loss, hit.item()

@torch.no_grad()
def zero_shot_weights(encode_text, classes, templates):
    """One unit vector per class: the mean over several sentences."""
    rows = []
    for name in classes:
        v = F.normalize(encode_text([t.format(name) for t in templates]), dim=-1)
        rows.append(F.normalize(v.mean(0), dim=0))
    return torch.stack(rows)                                          # (V, C)

--- use
torch.manual_seed(0)
loss_fn = ClipLoss()
image = torch.randn(256, 64)
print('random pairs    loss %.2f   hits %.2f' % loss_fn(image, torch.randn(256, 64)))
print('matching pairs  loss %.2f   hits %.2f' % loss_fn(image, image + 0.5 * torch.randn(256, 64)))

--- what
Pulls the vectors of matching pairs together and pushes all other pairs of the batch apart.

--- why
Captions are abundant, class labels are not. The result is a shared space for search, zero-shot classification and conditioning of image generators.

--- how
Normalised vectors give a table of cosines. Each row and each column is a classification with the diagonal as the answer. A learned scale sets how sharp the softmax is.

--- when
Any two views of the same thing: image and text, audio and text, question and document.

--- params
- `temperature`: start value. The scale is its inverse.
- `max_scale`: stops the scale from running away.
- Batch size: the hidden parameter. More pairs give more and harder wrong answers.

--- mistakes
- [math] No normalisation. The model then lowers the loss by growing its vectors.
- [logic] Comparing losses between batch sizes. Chance level is $\log \ax{B}$.
- [logic] Duplicates in a batch. They count as wrong answers.
- [api] Weight decay on `log_scale`.

--- performance
With several GPUs, gather the vectors of all devices before computing the table. The table is cheap, the encoders are expensive.

--- alternatives
SigLIP replaces the softmax by an independent yes-or-no decision per pair, which needs no gathering of a common normaliser. `open_clip` has trained models.

=== template cross-attention-connector
title: Connector from image tokens to a language model
group: Multimodal
node: lookup.multi

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossBlock(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.nq, self.nx, self.nm = nn.LayerNorm(C), nn.LayerNorm(C), nn.LayerNorm(C)
        self.q, self.kv, self.out = nn.Linear(C, C), nn.Linear(C, 2 * C), nn.Linear(C, C)
        self.mlp = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C))

    def forward(self, q, x, mask=None):                       # q: (B, M, C), x: (B, N, C)
        split = lambda t: t.view(*t.shape[:2], self.H, -1).transpose(1, 2)
        k, v = self.kv(self.nx(x)).chunk(2, dim=-1)
        if mask is not None:
            mask = mask[:, None, None, :]                     # (B, N), True = may be read
        y = F.scaled_dot_product_attention(split(self.q(self.nq(q))), split(k), split(v), attn_mask=mask)
        q = q + self.out(y.transpose(1, 2).flatten(2))
        return q + self.mlp(self.nm(q))

class Connector(nn.Module):
    """Any number of image tokens in, exactly M tokens of the language model's width out."""
    def __init__(self, C_img, C_lm, M=64, C=512, H=8, layers=2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(M, C) * 0.02)
        self.enter = nn.Linear(C_img, C)
        self.blocks = nn.ModuleList([CrossBlock(C, H) for _ in range(layers)])
        self.leave = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, C_lm))

    def forward(self, x, mask=None):
        x = self.enter(x)
        q = self.queries.expand(len(x), -1, -1)
        for block in self.blocks:
            q = block(q, x, mask)
        return self.leave(q)

--- use
c = Connector(C_img=768, C_lm=1024, M=32, C=128, H=4)
small, large = torch.randn(2, 196, 768), torch.randn(2, 576, 768)
print(c(small).shape, c(large).shape)
mask = torch.arange(576)[None] < torch.tensor([[196], [576]])  # the first image is padded
large2 = large.clone(); large2[0, 196:] = 99.0                 # change only the padding
print('padding is ignored:', torch.allclose(c(large, mask), c(large2, mask), atol=1e-5))

--- what
A few learned queries read the image by cross-attention and pass a short, fixed list of tokens to a language model.

--- why
A page or a video gives thousands of patches. Feeding all of them to the language model costs time and memory in every layer.

--- how
Queries come from a learned table, keys and values from the image. The output length equals the number of queries, whatever the image size. The last layer matches the width of the language model.

--- when
Many or varying numbers of image tokens: video, several images, high resolution. For single images a two-layer MLP on all patches is simpler and often better.

--- params
- `M`: tokens per image. 32 to 256 are common.
- `C`, `H`, `layers`: size of the connector, small compared with both models.
- `mask`: True where a real patch is.

--- mistakes
- [logic] Too few queries for text in images. Small print gets lost here first.
- [mask] A mask with the opposite meaning. For this function True means "may be read".
- [init] Training it together with an unfrozen language model from the first step.

--- performance
Cost grows linearly with the number of patches. The saving comes later: every layer of the language model sees `M` tokens and not `N`.

--- alternatives
`nn.MultiheadAttention(batch_first=True)` for the attention. Merging each $2\times2$ group of patches before an MLP is a strong middle way, used by many current models.
