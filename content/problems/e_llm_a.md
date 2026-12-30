=== problem bpe-train
title: Learn a vocabulary by merging
node: embed.llm
also: shape.seq
stage: scratch
load: 2/3
minutes: 16
tags: logic index

--- brief
Train a byte-level BPE tokeniser.

`train_bpe(text, n_merges)` starts from the UTF-8 bytes of `text` (ids 0 to 255) and repeats:

- Count every pair of neighbouring ids. In `a a a` the pair `(a, a)` counts twice.
- Take the most frequent pair. On a tie take the smaller pair, compared as a tuple.
- Give it the next free id (256, 257, ...) and replace it everywhere, scanning from left to right without overlaps.

Stop early when no pair occurs at least twice. Return `(merges, ids)`: `merges` is a list of pairs in the order they were learned, `ids` is the text after all merges.

Also write the helper `merge(ids, pair, new)`, which returns a new list.

--- goals
- Build the algorithm behind most language model tokenisers
- Handle overlapping matches correctly

--- starter
def merge(ids, pair, new):
    raise NotImplementedError

def train_bpe(text, n_merges):
    ids = list(text.encode('utf-8'))
    raise NotImplementedError

--- solution
from collections import Counter

def merge(ids, pair, new):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2                                   # both ids are used up
        else:
            out.append(ids[i])
            i += 1
    return out

def train_bpe(text, n_merges):
    ids, merges = list(text.encode('utf-8')), []
    for n in range(n_merges):
        counts = Counter(zip(ids, ids[1:]))
        if not counts:
            break
        pair = min(counts, key=lambda p: (-counts[p], p))
        if counts[pair] < 2:
            break
        ids = merge(ids, pair, 256 + n)
        merges.append(pair)
    return merges, ids

--- tests
def test_merge():
    eq(merge([1, 2, 3, 1, 2], (1, 2), 9), [9, 3, 9], 'merge')
    eq(merge([5, 5, 5], (5, 5), 9), [9, 5], 'overlapping matches')

def test_first_merge():
    m, ids = train_bpe('aabab', 1)
    eq(m, [(97, 98)], 'merges of "aabab"')
    eq(ids, [97, 256, 256], 'ids of "aabab"')

def test_merges_build_on_merges():
    m, ids = train_bpe('abcabcabc', 2)
    eq(m, [(97, 98), (256, 99)], 'merges')
    eq(ids, [257, 257, 257], 'ids')

def hidden_stops_early():
    m, ids = train_bpe('abcd', 10)
    eq(m, [], 'no pair occurs twice, so there is nothing to merge')
    eq(train_bpe('', 5), ([], []), 'empty text')

def hidden_real_text():
    s = 'the cat sat on the mat. the hat was on the cat. caf\u00e9 caf\u00e9'
    eq(train_bpe(s, 20), ref.train_bpe(s, 20), 'merges and ids')

--- hints
- `zip(ids, ids[1:])` yields all neighbouring pairs, and `Counter` counts them.
- `merge` needs an index that jumps by 2 after a match and by 1 otherwise. A `for` loop cannot jump, a `while` loop can.
- For the tie rule use `min` with the key `(-count, pair)`.

--- why
Each merge replaces a frequent pair by one symbol, so a merge with count $c$ (without overlaps) shortens the text by $c$ tokens and costs one vocabulary entry. BPE is greedy: it takes the largest saving now and never revises. The result is a vocabulary in which frequent words are one token and rare words are spelled out.

--- walkthrough
Starting from bytes means that no input is ever unknown: any text in any script is a list of numbers below 256. Real tokenisers first split the text into words with a pattern, so that merges never cross a word boundary, and count words once with their frequency for speed.

--- mistakes
- [index] Replacing with a list comprehension over pairs turns `a a a` into two merged tokens.
- [logic] Counting only once at the start. The counts change after every merge.

--- faster
Recounting everything costs O(text) per merge. Fast trainers keep the counts in a heap and update only the neighbours of each merge.

--- further
- Train 200 merges on `lab.text()[:20000]` and print the longest tokens.
- Why does a tokeniser trained on English need far more tokens per word for other languages?

--- wrong
from collections import Counter
def merge(ids, pair, new):
    out = []
    for a, b in zip(ids, ids[1:] + [None]):
        if (a, b) == pair: out.append(new)
        else: out.append(a)
    return out
def train_bpe(text, n_merges):
    ids, merges = list(text.encode('utf-8')), []
    for n in range(n_merges):
        c = Counter(zip(ids, ids[1:]))
        if not c: break
        p = min(c, key=lambda p: (-c[p], p))
        if c[p] < 2: break
        ids = merge(ids, p, 256 + n); merges.append(p)
    return merges, ids

=== problem bpe-encode
title: Encode and decode with learned merges
node: embed.llm
also: next.infer
stage: component
load: 2/3
minutes: 13
tags: logic index

--- brief
`merges` is a list of pairs as training returned them: the pair at index `n` became id `256 + n`.

- `encode(text, merges)`: start from the UTF-8 bytes. While some learned pair is present, apply the one that was learned **first**, everywhere, left to right. Return a list of ids.
- `decode(ids, merges)`: return the string. Invalid UTF-8 must not raise. Use `errors='replace'`.

--- goals
- See that encoding replays training, in the same order
- Decode through a table of bytes, not of characters

--- starter
def encode(text, merges):
    raise NotImplementedError

def decode(ids, merges):
    raise NotImplementedError

--- solution
def encode(text, merges):
    rank = {pair: n for n, pair in enumerate(merges)}
    ids = list(text.encode('utf-8'))
    while len(ids) > 1:
        pair = min(zip(ids, ids[1:]), key=lambda p: rank.get(p, float('inf')))
        if pair not in rank:
            break
        out, i = [], 0
        while i < len(ids):
            if tuple(ids[i:i + 2]) == pair:
                out.append(256 + rank[pair]); i += 2
            else:
                out.append(ids[i]); i += 1
        ids = out
    return ids

def decode(ids, merges):
    table = {i: bytes([i]) for i in range(256)}
    for n, (a, b) in enumerate(merges):
        table[256 + n] = table[a] + table[b]         # earlier ids are already known
    return b''.join(table[i] for i in ids).decode('utf-8', errors='replace')

--- tests
M = [(97, 98), (256, 99), (98, 99)]                  # ab, abc, bc

def test_encode():
    eq(encode('abcab', M), [257, 256], 'encode("abcab")')
    eq(encode('xbc', M), [120, 258], 'encode("xbc")')

def test_order_of_learning_wins():
    eq(encode('abc', [(98, 99), (97, 98)]), [97, 256], 'bc was learned before ab, so it must be applied first')

def test_round_trip():
    s = 'caf\u00e9 abcabc \u4f60\u597d'
    eq(decode(encode(s, M), M), s, 'round trip')

def hidden_half_a_character():
    out = decode([0xc3], M)
    eq(out, '\ufffd', 'a lone first byte of a two-byte character')

def hidden_edge_cases():
    eq(encode('', M), [], 'empty text')
    eq(encode('a', M), [97], 'one byte')
    eq(encode('abab', []), [97, 98, 97, 98], 'no merges')

--- hints
- Build a dictionary from pair to rank. The smallest rank present in the text is applied next.
- `min(zip(ids, ids[1:]), key=lambda p: rank.get(p, inf))` finds it. If even the best pair has no rank, you are done.
- For decoding, build the bytes of every id from the two ids it was made of. Join first, decode last.

--- why
Later merges were learned on text in which earlier merges had already happened. The pair `(256, 99)` cannot appear before 256 does. Applying merges in another order, or always taking the longest token that fits, gives other ids than the model saw in training, and the model quietly gets worse.

--- walkthrough
A token is a piece of a byte string and may end in the middle of a character. So decode the joined bytes, never one token at a time. This is why chat programs that stream tokens hold back incomplete characters.

--- mistakes
- [logic] Choosing the most frequent pair of the *new* text. Frequency mattered in training only.
- [index] Decoding each token to a string and joining the strings breaks characters of several bytes.

--- further
- Tokenise `' cat'`, `'cat'` and `'Cat'` with merges from real text. Why are they different tokens, and what does that cost the model?

--- wrong
def encode(text, merges):
    table = {i: bytes([i]) for i in range(256)}
    for n, (a, b) in enumerate(merges): table[256 + n] = table[a] + table[b]
    b, out = text.encode('utf-8'), []
    while b:
        i = max((i for i in table if b.startswith(table[i])), key=lambda i: len(table[i]))
        out.append(i); b = b[len(table[i]):]
    return out
def decode(ids, merges):
    table = {i: bytes([i]) for i in range(256)}
    for n, (a, b) in enumerate(merges): table[256 + n] = table[a] + table[b]
    return b''.join(table[i] for i in ids).decode('utf-8', errors='replace')

=== problem tiny-gpt
title: The whole model
node: compose.llm
also: share.tfm next.tfm surprise.llm
stage: torch
load: 3/3
minutes: 20
tags: api shape init

--- brief
`Block(C, H)` is given: a causal pre-norm block that keeps the shape $(\ax{B}, \ax{T}, \ax{C})$. Build `GPT(V, C, H, L, T_max)` around it.

- `tok`: token embedding. `pos`: learned position embedding for `T_max` positions. `blocks`: `nn.ModuleList` of `L` blocks. `norm`: final `nn.LayerNorm(C)`. `head`: linear layer without bias, **tied** to `tok`.
- Every linear and embedding weight starts normal with standard deviation 0.02, every linear bias at zero.
- `forward(idx, targets=None)` returns `(logits, loss)`. `loss` is the mean cross-entropy over all positions, or `None` without targets.
- Raise a `ValueError` if the input is longer than `T_max`.

--- goals
- Put the pieces together into a trainable language model
- Predict the parameter count and the loss at step 0 before training

--- starter
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.norm1, self.norm2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.up, self.down = nn.Linear(C, 4 * C), nn.Linear(4 * C, C)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = [t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, -1)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.down(F.gelu(self.up(self.norm2(x))))

class GPT(nn.Module):
    def __init__(self, V, C, H, L, T_max):
        super().__init__()

    def forward(self, idx, targets=None):
        raise NotImplementedError

--- solution
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.norm1, self.norm2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.up, self.down = nn.Linear(C, 4 * C), nn.Linear(4 * C, C)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = [t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, -1)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.down(F.gelu(self.up(self.norm2(x))))

class GPT(nn.Module):
    def __init__(self, V, C, H, L, T_max):
        super().__init__()
        self.T_max = T_max
        self.tok = nn.Embedding(V, C)
        self.pos = nn.Embedding(T_max, C)
        self.blocks = nn.ModuleList([Block(C, H) for _ in range(L)])
        self.norm = nn.LayerNorm(C)
        self.head = nn.Linear(C, V, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.T_max:
            raise ValueError(f'{T} tokens, but the model has only {self.T_max} positions')
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))     # (B, T, C)
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.norm(x))                                     # (B, T, V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

--- tests
def test_shapes():
    m = GPT(65, 32, 4, 2, 16)
    logits, loss = m(torch.randint(65, (3, 10)))
    shape(logits, (3, 10, 65), 'logits')
    true(loss is None, 'Without targets the loss should be None.', 'api')

def test_parameter_count():
    V, C, L, T = 65, 32, 2, 16
    want = V * C + T * C + L * (12 * C * C + 13 * C) + 2 * C
    got = sum(p.numel() for p in GPT(V, C, 4, L, T).parameters())
    true(got != want + V * C, 'You have V x C weights too many. The head is not tied to the embedding.', 'api')
    eq(got, want, 'number of parameters')

def test_loss_at_step_zero():
    x, y = torch.randint(65, (8, 16)), torch.randint(65, (8, 16))
    loss = GPT(65, 32, 4, 2, 16)(x, y)[1].item()
    true(abs(loss - math.log(65)) < 0.15, f'Loss at step 0 is {loss:.2f}. An untrained model should be near ln(65) = 4.17. Check the initialisation.', 'init')

def hidden_position_matters():
    m = GPT(65, 32, 4, 2, 16)
    a = m(torch.tensor([[1, 2, 3, 4]]))[0][0, -1]
    b = m(torch.tensor([[2, 1, 3, 4]]))[0][0, -1]
    true(not torch.allclose(a, b, atol=1e-6), 'Swapping two earlier tokens changes nothing. Are positions added?', 'logic')

def hidden_too_long():
    raises(lambda: GPT(10, 8, 2, 1, 4)(torch.zeros(1, 5, dtype=torch.long)), ValueError, 'Input longer than T_max should raise a ValueError.')

def hidden_learns():
    m = GPT(20, 32, 4, 2, 12)
    s = torch.randint(20, (4, 13)); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(60):
        loss = m(s[:, :-1], s[:, 1:])[1]; opt.zero_grad(); loss.backward(); opt.step()
    true(loss < 0.5, f'After 60 steps on one batch the loss is still {loss:.2f}. A correct model memorises it.', 'grad')

--- hints
- The path is: ids, `tok` plus `pos`, blocks, `norm`, `head`. Both embeddings are added, not concatenated.
- `self.apply(fn)` calls `fn` on every submodule. Tie the weights first, then initialise.
- `F.cross_entropy` wants $(N, \ax{V})$ and $(N,)$: `logits.flatten(0, 1)` and `targets.flatten()`.

--- why
With small weights the logits at step 0 are close to zero, so the softmax is nearly uniform and the loss is $\ln \ax{V}$. This is a free test: a much higher value means that the model starts with strong, wrong opinions. The default initialisation of `nn.Embedding` has standard deviation 1, and with tying these large numbers reach the logits.

--- walkthrough
The count explains itself: $\ax{V}\ax{C}$ for the tied table, $\ax{T}\ax{C}$ for positions, $12\ax{C}^2 + 13\ax{C}$ per block, $2\ax{C}$ for the final norm. Put in $\ax{V}=50257$, $\ax{C}=768$, 12 blocks and 1024 positions and you get 124 439 808, which is GPT-2 small.

--- mistakes
- [api] A Python list instead of `nn.ModuleList` hides all blocks from the optimiser.
- [init] Leaving `nn.Embedding` at its default. The first loss is then far above $\ln\ax{V}$.
- [shape] Passing $(\ax{B}, \ax{T}, \ax{V})$ to `F.cross_entropy`, which expects classes on axis 1.

--- further
- Train it on `lab.text()` for 30 seconds and sample from it.
- Replace the learned positions by RoPE and compare the loss at equal steps.

--- wrong init
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.norm1, self.norm2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.up, self.down = nn.Linear(C, 4 * C), nn.Linear(4 * C, C)
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = [t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, -1)]
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.down(F.gelu(self.up(self.norm2(x))))
class GPT(nn.Module):
    def __init__(self, V, C, H, L, T_max):
        super().__init__()
        self.T_max = T_max
        self.tok, self.pos = nn.Embedding(V, C), nn.Embedding(T_max, C)
        self.blocks = nn.ModuleList([Block(C, H) for _ in range(L)])
        self.norm, self.head = nn.LayerNorm(C), nn.Linear(C, V, bias=False)
        self.head.weight = self.tok.weight
    def forward(self, idx, targets=None):
        if idx.size(1) > self.T_max: raise ValueError
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1)))
        for b in self.blocks: x = b(x)
        z = self.head(self.norm(x))
        return z, None if targets is None else F.cross_entropy(z.flatten(0, 1), targets.flatten())

=== problem gpt-blind
title: A language model from an empty page
node: compose.llm
also: compose.tfm shape.tfm place.tfm descend.torch
stage: blind
load: 5/5
minutes: 45
tags: shape mask init logic

--- brief
No scaffolding. Write everything yourself.

`GPT(V, C, H, L, T_max)` is a decoder-only language model. `forward(idx)` returns $(\ax{B}, \ax{T}, \ax{V})$ logits. Any positional scheme and any norm are fine. Do not use `nn.Transformer` or `nn.MultiheadAttention`.

`fit(model, data, T, steps, lr, B=16)` trains on random windows of the 1-D id tensor `data` and returns the list of losses.

`write(model, idx, n)` extends $(\ax{B}, \ax{T})$ ids by `n` greedy tokens. The context is cropped to the last `T_max` ids.

The tests check behaviour: causality, a sense of order, a sane loss at step 0, a budget of $(\ax{V} + \ax{T}_{max})\ax{C} + \ax{L}(12\ax{C}^2 + 13\ax{C}) + 2\ax{C}$ weights (so tie the head), learning, and generation.

--- goals
- Rebuild the model, the loop and the sampler without looking anything up
- Rely on invariants instead of a reference

--- starter
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# GPT(V, C, H, L, T_max), fit(model, data, T, steps, lr, B=16), write(model, idx, n)

--- solution
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.n1, self.n2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.ffn = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = [t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1)]
        s = q @ k.transpose(-2, -1) / (C // self.H) ** 0.5
        s = s.masked_fill(torch.ones(T, T).triu(1).bool(), float('-inf'))
        x = x + self.proj((s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, C))
        return x + self.ffn(self.n2(x))

class GPT(nn.Module):
    def __init__(self, V, C, H, L, T_max):
        super().__init__()
        self.T_max = T_max
        self.tok, self.pos = nn.Embedding(V, C), nn.Embedding(T_max, C)
        self.blocks = nn.Sequential(*[Block(C, H) for _ in range(L)])
        self.norm = nn.LayerNorm(C)
        for p in self.parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1)))
        return self.norm(self.blocks(x)) @ self.tok.weight.T

def fit(model, data, T, steps, lr, B=16):
    opt, losses = torch.optim.AdamW(model.parameters(), lr=lr), []
    for _ in range(steps):
        at = torch.randint(len(data) - T, (B,))
        w = torch.stack([data[i:i + T + 1] for i in at])
        loss = F.cross_entropy(model(w[:, :-1]).flatten(0, 1), w[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses

@torch.no_grad()
def write(model, idx, n):
    for _ in range(n):
        nxt = model(idx[:, -model.T_max:])[:, -1].argmax(-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
    return idx

--- tests
def test_shape_and_first_loss():
    m = GPT(30, 32, 4, 2, 16)
    x = torch.randint(30, (4, 16))
    z = m(x)
    shape(z, (4, 16, 30), 'logits')
    loss = F.cross_entropy(z.flatten(0, 1), torch.randint(30, (64,))).item()
    true(abs(loss - math.log(30)) < 0.2, f'Loss at step 0 is {loss:.2f}, expected about ln(30) = 3.40.', 'init')

def test_causal():
    m = GPT(30, 32, 4, 2, 16)
    x = torch.randint(30, (1, 10)); y = x.clone(); y[0, 6:] = (y[0, 6:] + 1) % 30
    true(torch.allclose(m(x)[:, :6], m(y)[:, :6], atol=1e-5), 'Later tokens change earlier predictions.', 'mask')

def test_learns_a_pattern():
    data = torch.arange(600) % 7
    m = GPT(7, 32, 4, 2, 16)
    losses = fit(m, data, 12, 60, 3e-3)
    eq(len(losses), 60, 'one loss per step')
    true(losses[-1] < 0.3, f'After 60 steps on a repeating pattern the loss is {losses[-1]:.2f}.', 'grad')
    eq(write(m, torch.tensor([[2, 3, 4]]), 5)[0].tolist(), [2, 3, 4, 5, 6, 0, 1, 2], 'greedy continuation')

def hidden_order():
    m = GPT(30, 32, 4, 2, 16)
    a, b = m(torch.tensor([[1, 2, 3]]))[0, -1], m(torch.tensor([[2, 1, 3]]))[0, -1]
    true(not torch.allclose(a, b, atol=1e-6), 'The model cannot tell the order of earlier tokens.', 'logic')

def hidden_budget():
    V, C, L, T = 30, 32, 2, 16
    n = sum(p.numel() for p in GPT(V, C, 4, L, T).parameters())
    limit = (V + T) * C + L * (12 * C * C + 13 * C) + 2 * C
    true(n <= limit, f'{n} weights, the budget is {limit}. Tie the head to the embedding.', 'api')

def hidden_long_generation():
    m = GPT(10, 16, 2, 1, 8)
    shape(write(m, torch.zeros(2, 3, dtype=torch.long), 12), (2, 15), 'generation past T_max')

--- hints
- Write the attention first and check that it is causal. Then the block, the model, the loop, the sampler. Test after each.
- Initialise all 2-D weights with standard deviation 0.02. Without it the loss at step 0 will be too high.
- For a window of `T` inputs you need `T + 1` ids. Inputs are all but the last, targets all but the first.

--- why
Everything here follows from one factorisation:

$$p(x_1, \dots, x_T) = \prod_{t} p(x_t \mid x_{<t})$$

The mask makes the network respect it, the shifted targets make the loss equal to it, and the generation loop samples from it.

--- walkthrough
The reference scores with `tok.weight.T` directly, which ties the head without a second layer. On the repeating pattern the model must combine position or content with a lookup one step back, so a falling loss already proves that attention, targets and optimiser work together.

--- mistakes
- [mask] Building the mask for `T_max` and forgetting to slice it to the current length.
- [logic] Taking the argmax over all positions instead of the last one.
- [index] Sampling window starts up to `len(data)`, so the last windows are too short.

--- further
- Do it again in a week, from memory. Aim for 20 minutes.

=== problem pack-documents
title: Pour documents into rows
node: next.llm
also: shape.seq sample.torch
stage: component
load: 1/2
minutes: 9
tags: index logic

--- brief
Pretraining wants a rectangle and documents have all lengths. Instead of padding, join everything into one long stream and cut it.

`pack(docs, T, eos)`:

- `docs` is a list of lists of ids. Append `eos` after **every** document and join them.
- Cut the stream into inputs `x` and targets `y`, both int64 of shape $(N, \ax{T})$, where `y` is the stream shifted by one.
- Rows do not overlap in `x`: row `i` of `x` starts at stream position `i * T`.
- Use as many full rows as possible and drop the rest.

Also return the share of the stream that is used as input, a float between 0 and 1.

--- goals
- Waste no computation on padding
- Get the off-by-one at the end of the stream right

--- starter
import torch

def pack(docs, T, eos):
    # return x, y, used
    raise NotImplementedError

--- solution
import torch

def pack(docs, T, eos):
    stream = torch.tensor([i for d in docs for i in d + [eos]], dtype=torch.long)
    N = (len(stream) - 1) // T                  # the last input still needs a target
    x = stream[:N * T].view(N, T)
    y = stream[1:N * T + 1].view(N, T)
    return x, y, N * T / len(stream)

--- tests
def test_small():
    x, y, used = pack([[1, 2, 3], [4, 5]], 3, 0)          # stream 1 2 3 0 4 5 0
    eq(x, torch.tensor([[1, 2, 3], [0, 4, 5]]), 'x')
    eq(y, torch.tensor([[2, 3, 0], [4, 5, 0]]), 'y')
    close(used, 6 / 7, msg='share used')

def test_last_target_must_exist():
    x, y, _ = pack([[1, 2, 3]], 2, 0)                     # stream 1 2 3 0: only one row has all its targets
    shape(x, (1, 2), 'x')
    eq(y, torch.tensor([[2, 3]]), 'y')

def hidden_matches():
    docs = [torch.randint(1, 50, (int(n),)).tolist() for n in torch.randint(1, 30, (40,))]
    a, b = pack(docs, 16, 0), ref.pack(docs, 16, 0)
    eq(a[0], b[0], 'x'); eq(a[1], b[1], 'y')

def hidden_inputs_are_not_changed():
    docs = [[1, 2], [3]]
    pack(docs, 2, 0)
    eq(docs, [[1, 2], [3]], 'docs after the call')

--- hints
- For $N\cdot\ax{T}$ inputs you need $N\cdot\ax{T}+1$ ids in the stream.
- `N = (len(stream) - 1) // T`.
- `stream[:N * T].view(N, T)` and `stream[1:N * T + 1].view(N, T)`.

--- why
With padding, a batch of documents with 100 and 1000 tokens wastes 45% of its positions. Packing wastes at most $\ax{T}$ tokens of the whole stream. For a training run that costs millions, this is one of the cheapest gains there is.

--- walkthrough
The end-of-text token does two jobs. In training it is an ordinary target, so the model learns to end a text. At a boundary it tells the model that what follows is unrelated.

--- mistakes
- [index] `len(stream) // T` rows: when the stream divides evenly, the last target does not exist.
- [logic] `d += [eos]` or `d.append(eos)` changes the caller's documents.

--- faster
At scale the stream is a file of 16-bit integers read with `np.memmap`, and rows are read at random offsets.

--- further
- Each document now appears next to a random other one. Attention can look across the boundary. Does it matter? The next problem removes it.

--- wrong index
import torch
def pack(docs, T, eos):
    s = torch.tensor([i for d in docs for i in d + [eos]])
    N = len(s) // T
    x = s[:N * T].view(N, T)
    y = torch.cat([s[1:], s[:1]])[:N * T].view(N, T)
    true_n = N * T / len(s)
    if N * T + 1 > len(s): raise IndexError('index out of range: the last target does not exist')
    return x, y, true_n

=== problem packed-mask
title: Neighbours that must not talk
node: next.llm
also: next.tfm place.tfm
stage: combine
load: 3/3
minutes: 15
tags: mask index

--- brief
A packed row holds several documents. `x` is $(\ax{B}, \ax{T})$, and each document ends with the id `eos`, which belongs to the document it closes.

- `doc_ids(x, eos)`: $(\ax{B}, \ax{T})$, the number of the document each token belongs to, starting at 0 in every row.
- `positions(x, eos)`: $(\ax{B}, \ax{T})$, the position inside the document. It restarts at 0 after each `eos`.
- `packed_mask(x, eos)`: $(\ax{B}, 1, \ax{T}, \ax{T})$ bool, `True` where a query may look: same document, and not in the future.

No Python loops.

--- goals
- Isolate documents that share a row
- Use cumulative operations to find segment starts

--- starter
import torch

def doc_ids(x, eos):
    raise NotImplementedError

def positions(x, eos):
    raise NotImplementedError

def packed_mask(x, eos):
    raise NotImplementedError

--- solution
import torch

def doc_ids(x, eos):
    end = (x == eos).long()
    return end.cumsum(1) - end                                  # the eos itself still counts as the old document

def positions(x, eos):
    B, T = x.shape
    t = torch.arange(T).expand(B, T)
    first = torch.ones_like(x, dtype=torch.bool)
    first[:, 1:] = x[:, :-1] == eos                             # a document starts after every eos
    start = torch.where(first, t, torch.zeros_like(t)).cummax(1).values
    return t - start

def packed_mask(x, eos):
    d = doc_ids(x, eos)
    same = d[:, :, None] == d[:, None, :]                       # (B, T, T)
    return (same & torch.ones_like(same[0]).tril())[:, None]

--- tests
X = torch.tensor([[5, 6, 0, 7, 8, 9, 0, 4], [0, 3, 3, 3, 0, 0, 2, 2]])

def test_doc_ids():
    eq(doc_ids(X, 0), torch.tensor([[0, 0, 0, 1, 1, 1, 1, 2], [0, 1, 1, 1, 1, 2, 3, 3]]), 'doc_ids')

def test_positions():
    eq(positions(X, 0), torch.tensor([[0, 1, 2, 0, 1, 2, 3, 0], [0, 0, 1, 2, 3, 0, 0, 1]]), 'positions')

def test_mask():
    m = packed_mask(X, 0)
    shape(m, (2, 1, 8, 8), 'mask')
    true(not m[0, 0, 3, 2], 'Token 3 starts a new document but can still see the eos of the old one.', 'mask')
    true(m[0, 0, 5, 3] and not m[0, 0, 3, 5], 'Inside a document the mask should be causal.', 'mask')

def hidden_no_loops():
    x = torch.randint(0, 5, (4, 128))
    true(ops(lambda: (packed_mask(x, 0), positions(x, 0))) < 200, 'The number of operations grows with the sequence.', 'perf')

def hidden_values():
    x = torch.randint(0, 6, (3, 40))
    eq(doc_ids(x, 0), ref.doc_ids(x, 0), 'doc_ids'); eq(positions(x, 0), ref.positions(x, 0), 'positions')
    eq(packed_mask(x, 0).long(), ref.packed_mask(x, 0).long(), 'mask')

--- hints
- `(x == eos).long().cumsum(1)` counts the ends seen so far, including the current one. Subtract the current one.
- For positions, find the index where the current document began. Write each start index at its place and zeros elsewhere, then take a running maximum.
- `d[:, :, None] == d[:, None, :]` compares all pairs of tokens. Combine it with a lower triangle.

--- why
The mask is block-diagonal: one small causal triangle per document. With it, a packed row gives exactly the same losses as if every document had been run alone, provided that positions restart too. Relative schemes such as RoPE only need the mask, because equal distances give equal scores.

--- walkthrough
The running maximum works because start indices only grow. At any position the largest start seen so far is the start of the current document.

--- mistakes
- [index] Using the plain `cumsum`: the `eos` then opens the next document instead of closing its own.
- [mask] Comparing documents and forgetting the causal triangle.

--- faster
A dense mask blocks the fastest attention kernels. FlashAttention code usually receives the document lengths instead of a mask, or ignores the leak across boundaries: long pretraining runs often do, because the model learns to read the end token.

--- further
- Verify the claim: run two documents packed and alone through a small model and compare the logits.

--- wrong mask
import torch
def doc_ids(x, eos):
    e = (x == eos).long()
    return e.cumsum(1) - e
def positions(x, eos):
    B, T = x.shape
    t = torch.arange(T).expand(B, T)
    f = torch.ones_like(x).bool(); f[:, 1:] = x[:, :-1] == eos
    return t - torch.where(f, t, 0 * t).cummax(1).values
def packed_mask(x, eos):
    T = x.size(1)
    return torch.ones(x.size(0), 1, T, T).bool().tril()
