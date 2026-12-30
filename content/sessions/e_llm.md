=== session merge-by-merge
title: Building a vocabulary by merging
teaches: embed.llm
minutes: 17
hook: A model reads integers. Which pieces of text deserve one is decided by a compression algorithm from 1994.

--- predict
q: You could give every *word* its own number. What goes wrong first?
- [ ] Words are too long for a tensor :: The model sees the number, not the letters. | concept
- [x] A new word, a name or a typo has no number :: Yes. Any fixed word list is incomplete, and with all forms of all words it becomes huge as well.
- [ ] The numbers have no order :: True for every tokeniser, and harmless. The embedding table turns each number into a vector. | concept

--- text
Characters solve that, but make texts long, and attention pays for length with $\ax{T}^2$.

**Byte pair encoding** sits in between. Start with bytes, so nothing is ever unknown. Then repeat: find the most frequent pair of neighbours and make it one new symbol. Philip Gage published it for compression in 1994. Sennrich and others brought it to translation in 2015, and GPT-2 to language models.

--- lab bpe
Type a sentence with repeated words, such as "low lower lowest slow slower". Guess the first merge before you press the button. Merge until the token count falls only slowly. Then add a word with a typo and see how it is split.

--- number
q: Train on the text `aaabaaab`. Every pair of neighbours counts, also overlapping ones. How often does the pair `(a, a)` occur?
answer: 4
why: Each run `aaa` contains two overlapping pairs, and there are two runs. When merging, the first two letters of a run are used up, so `aaa` becomes `Xa`.

--- code title="Two hundred merges, nothing but counting"
from collections import Counter
import lab
text = lab.text()[:12000]
ids, names = list(text.encode()), {i: bytes([i]) for i in range(256)}
start = len(ids)
for n in range(201):
    if n in (0, 10, 50, 100, 200):
        print(f'{n:3d} merges  {len(ids):6d} tokens  {start / len(ids):.2f} bytes per token')
        lab.log(n, bytes_per_token=start / len(ids))
    pair = Counter(zip(ids, ids[1:])).most_common(1)[0][0]
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(256 + n); i += 2
        else:
            out.append(ids[i]); i += 1
    ids, names[256 + n] = out, names[pair[0]] + names[pair[1]]
learned = [names[i].decode() for i in range(256, 456)]
print('first  :', learned[:8])
print('longest:', sorted(learned, key=len)[-4:])

--- predict
q: The first merges save the most. Why does the curve flatten?
- [ ] The algorithm gets less exact :: Every step is the same exact count. | concept
- [x] The most frequent pair is taken first, and each later one is rarer :: Yes. Counts in language fall off quickly. Real vocabularies have 32 000 to 200 000 entries for about 4 bytes of English per token.
- [ ] There are only 256 bytes :: Merges can combine merges, so the supply is unlimited. | concept

--- problem bpe-train

--- predict
q: A model fails to count the letters `r` in "strawberry". What is the most direct reason?
- [x] It never saw the letters, only two or three token numbers :: Right. Spelling must be learned indirectly, from texts that spell things out.
- [ ] Attention ignores repeated tokens :: Repeated tokens are separate positions with their own values. | concept
- [ ] The vocabulary is too small :: A smaller one would split the word into more letters, and make counting easier. | concept

--- text
Two practical details matter. Real tokenisers first cut the text at spaces and punctuation, so that merges stay inside words, and they treat a leading space as part of the word. And special tokens, such as the end of a text, are added by hand. They must never be produced from user input.

--- bug
q: The decoder crashes on some texts in Chinese or with emoji, but only when tokens are streamed one by one. Tap the cause.
fix: out = b''.join(pieces).decode('utf-8')
why: A character can take up to 4 bytes, and a token may end in the middle of it. Collect bytes first and decode them together.
tag: logic
pieces = ['é'.encode()[:1], 'é'.encode()[1:], b'!']
out = ''.join(p.decode('utf-8') for p in pieces)  #!
print(out)

--- problem bpe-encode

=== session gpt-end-to-end
title: From a text file to a writing machine
teaches: compose.llm share.tfm
minutes: 32
hook: Every part is on the table. In about a hundred lines and a few seconds of training they will write bad Shakespeare.

--- predict
q: Same block, three famous models: BERT, T5, GPT. What is the main structural difference?
- [ ] The number of heads :: That varies inside each family. | concept
- [x] Which positions may look at which :: Yes. BERT: everyone sees everyone. GPT: only the past. T5: an encoder without a mask and a causal decoder that also reads the encoder.
- [ ] The activation function :: It changed many times within each family. | concept

--- compare
| family | mask | trained to | used for |
|---|---|---|---|
| encoder (BERT) | none | fill in hidden words | embeddings, labels |
| decoder (GPT) | causal | predict the next token | writing, chat |
| encoder-decoder (T5) | both, plus cross-attention | write a target from a source | translation |

--- text
The decoder won for general use, because one simple objective covers every text, and any task can be phrased as a continuation.

One more trick before you build: the first layer maps ids to vectors with a $(\ax{V}, \ax{C})$ table, the last maps vectors to scores with another $(\ax{V}, \ax{C})$ table. **Weight tying** uses the same table for both (Press and Wolf, 2016).

--- number node="share.tfm"
q: GPT-2 small has $\ax{V} = 50257$ and $\ax{C} = 768$ and 124.4 million weights in total. How many million would it have without tying?
answer: 163.0
tol: 0.5
unit: million
why: The second table adds $50257\cdot 768 = 38.6$ million, almost a third more. The larger the model, the smaller this share becomes, which is why many big models do not tie.

--- problem tied-or-copied

--- shapes
q: One forward pass on 4 texts of 32 tokens, with $\ax{V}=61$ and $\ax{C}=64$. What does each line produce?
why: Ids become vectors, blocks keep the shape, and the tied table turns vectors into one score per vocabulary entry. For the loss, batch and time are merged.
E = torch.randn(61, 64)
idx = torch.randint(61, (4, 32))
x = E[idx] -> 4, 32, 64
z = x @ E.T -> 4, 32, 61
flat = z.flatten(0, 1) -> 128, 61
nxt = z[:, -1].softmax(-1) -> 4, 61

--- number
q: Before training, the model knows nothing about 61 characters. What loss in nats do you expect at step 0?
answer: 4.11
tol: 0.06
why: A uniform guess has the loss $\ln 61 = 4.11$. If you see 8 instead, look at the initialisation before you look at anything else.

--- code title="A GPT with RoPE, trained while you wait"
import torch, torch.nn as nn, torch.nn.functional as F, lab
torch.manual_seed(0)
text = lab.text()
chars = sorted(set(text)); V = len(chars)
data = torch.tensor([chars.index(c) for c in text])
train, val = data[:-10000], data[-10000:]
C, H, L, T = 64, 4, 1, 48                                # raise L if you have a minute
angle = torch.arange(T)[:, None] * 10000. ** (-torch.arange(0, C // H, 2) / (C // H))

def rope(x):
    a, b, g = x[..., ::2], x[..., 1::2], angle[:x.size(-2)]
    return torch.stack([a * g.cos() - b * g.sin(), a * g.sin() + b * g.cos()], -1).flatten(-2)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(C), nn.LayerNorm(C)
        self.qkv, self.proj = nn.Linear(C, 3 * C), nn.Linear(C, C)
        self.ffn = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C))
    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = [t.view(B, T, H, -1).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1)]
        y = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.ffn(self.n2(x))

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, C)
        self.blocks, self.norm = nn.Sequential(*[Block() for _ in range(L)]), nn.LayerNorm(C)
        for p in self.parameters():
            if p.dim() == 2: nn.init.normal_(p, std=0.05)
    def forward(self, idx):
        return self.norm(self.blocks(self.tok(idx))) @ self.tok.weight.T    # tied

def loss_on(d, B):
    w = torch.stack([d[i:i + T + 1] for i in torch.randint(len(d) - T, (B,))])
    return F.cross_entropy(model(w[:, :-1]).flatten(0, 1), w[:, 1:].flatten())

model = GPT()
print(sum(p.numel() for p in model.parameters()), 'weights')
opt = torch.optim.AdamW(model.parameters(), lr=8e-3)
for step in range(301):
    loss = loss_on(train, 16)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 60 == 0:
        with torch.no_grad(): held_out = loss_on(val, 32).item()
        print(f'step {step:3d}  loss {loss.item():.2f}  held out {held_out:.2f}')
        lab.log(step, train=loss, held_out=held_out)

idx = torch.tensor([[chars.index(c) for c in 'ROMEO:']])
with torch.no_grad():
    for _ in range(160):
        p = (model(idx[:, -T:])[:, -1] / 0.7).softmax(-1)
        idx = torch.cat([idx, torch.multinomial(p, 1)], 1)
print(''.join(chars[i] for i in idx[0]))

--- predict
q: The samples show names in capitals, colons, line breaks, short words. What has the model learned at this point?
- [ ] The meaning of the scenes :: 50 000 weights and a few seconds are not enough. It has no idea what it says. | concept
- [x] Local statistics: which characters follow which, and the layout :: Yes. Form comes first, because it lowers the loss most per weight. Grammar and meaning need more data, width and time, not another algorithm.
- [ ] It copied passages :: It saw each character about twice on average. That is too little to memorise with so few weights. | concept

--- parsons
q: Put one training step of a language model in order. One line would ruin it.
why: The targets are the inputs moved by one, and gradients must be cleared before the backward pass. Feeding `w` itself as input and target would teach copying.
import torch, torch.nn as nn, torch.nn.functional as F
model = nn.Sequential(nn.Embedding(9, 16), nn.Linear(16, 9))
opt = torch.optim.AdamW(model.parameters())
w = torch.randint(9, (4, 13))
x, y = w[:, :-1], w[:, 1:]
logits = model(x)
loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
opt.zero_grad()
loss.backward()
opt.step()
#x x, y = w, w

--- reflect
q: You double the training time and the held-out loss does not move, while the training loss falls. What do you change first, and why not the learning rate?
model: The gap between the two curves means overfitting: the model has more capacity than this small text can teach. More data helps most, then dropout or weight decay, then a smaller model. Another learning rate changes how fast the training loss falls, not what can be learned from 100 KB.

--- problem tiny-gpt

=== session shape-the-draw
title: One word at a time, and how to choose it
teaches: next.infer score.infer
minutes: 20
hook: The model never answers with a word. It answers with 100 000 probabilities. Someone has to pick.

--- parsons
q: Write the loop that turns a next-token model into a text generator. One line does not belong.
why: Only the prediction at the last position is new. All others predict tokens you already have.
import torch
model = lambda ids: torch.randn(ids.size(0), ids.size(1), 50)
ids = torch.tensor([[7, 3]])
for _ in range(5):
    logits = model(ids[:, -32:])
    p = logits[:, -1].softmax(-1)
    nxt = torch.multinomial(p, 1)
    ids = torch.cat([ids, nxt], dim=1)
#x     nxt = logits.argmax(-1)

--- predict
q: The obvious choice is the most probable token each time. What does a language model write then?
- [ ] The best text it can :: The most probable *next* token does not lead to the best text, and not even to the most probable one. | concept
- [x] Safe phrases that fall into loops :: Yes. Once a phrase has occurred, repeating it is likely, and nothing ever breaks the circle.
- [ ] Something different every time :: Greedy decoding contains no randomness. | concept

--- code title="The same model at four temperatures"
import torch, lab
torch.manual_seed(1)
text = lab.text(); chars = sorted(set(text)); V = len(chars)
ids = torch.tensor([chars.index(c) for c in text])
N = torch.zeros(V * V, V)                                   # count which character follows each pair
N.index_put_((ids[:-2] * V + ids[1:-1], ids[2:]), torch.ones(len(ids) - 2), accumulate=True)
logits = (N + 0.001).log()

def write(tau, n=75):
    s = [chars.index(c) for c in 'th']
    for _ in range(n):
        z = logits[s[-2] * V + s[-1]]
        s.append(int(z.argmax()) if tau == 0 else int(torch.multinomial((z / tau).softmax(-1), 1)))
    return ''.join(chars[i] for i in s).replace('\n', ' ')

for tau in (0, 0.5, 1.0, 2.0):
    print(f'{tau}: {write(tau)}')

--- text
Temperature divides the logits before the softmax. Below 1 it exaggerates differences, above 1 it levels them.

$$p_i \propto e^{z_i/\tau}$$

High temperature has a side effect. It feeds the **tail**: thousands of tokens that are each unlikely, but together likely. So people cut the tail off first.

--- number node="score.infer"
q: Two tokens have probabilities 0.8 and 0.2 at temperature 1. What is the probability of the first at temperature 0.5?
answer: 0.94
tol: 0.006
why: Halving $\tau$ squares the ratio: $4^2 = 16$ to 1, so $16/17 = 0.94$.

--- lab sampling
Set temperature 1. Find the smallest top-p that keeps three tokens. Make the distribution flatter with the temperature and look again: how many tokens does the same top-p keep now, and how many does top-k keep? Draw 20 samples with and without the cut.

--- predict node="score.infer"
q: A model must continue "2 + 2 =" and later "My favourite animal is". Which filter suits both?
- [ ] Top-k with k = 50 :: After "2 + 2 =" it lets in 49 wrong answers. | concept
- [x] Top-p with p = 0.9 :: Right. When the model is sure, one token fills the 90%. When it is not, many are kept. This is nucleus sampling (Holtzman and others, 2019).
- [ ] No filter, only a low temperature :: This protects the sum but makes the animal the same every time. | concept

--- fill node="score.infer"
q: Complete top-p. A token stays while the better tokens before it have not reached `p`.
why: `before` leaves out the token itself, so the one that crosses the line is kept, and at least one token always survives.
import torch
z, p = torch.tensor([2.0, 1.0, 0.5, -1.0]), 0.7
s, order = z.sort(descending=[[True]])
q = s.softmax(-1)
before = q.cumsum(-1) - [[q]]
z[order[before >= p]] = float([['-inf'||"-inf"]])
print(z.softmax(-1))

--- problem top-k-top-p

--- reflect
q: Choose settings for three uses: a JSON extractor, a chat assistant, a tool that proposes ten slogans. Justify each.
model: Extractor: temperature 0, because there is one right answer and variety is an error. Chat: temperature around 0.7 to 1 with top-p near 0.9, natural but without the tail. Slogans: temperature 1 or higher with top-p, and many samples, because diversity is the product and a person will choose.

--- problem generate-loop

=== session remember-the-past
title: A cache, and how to shrink it
teaches: trade.infer rank.tfm
minutes: 28
hook: To write word 1000, a naive model reads the first 999 again. The repair costs memory, and that memory now decides how models are built.

--- number
q: A prompt of 1 token, 1000 generated tokens, no tricks: every step runs the whole text again. How many token passes in total?
answer: 500500
tol: 1000
why: $1 + 2 + \dots + 1000 = 500\,500$. Only 1000 of them compute something new.

--- predict
q: Which intermediate results of old tokens can be stored and reused, and why is that safe?
- [ ] The attention weights, because they do not change :: A new token adds a new row of weights. The old rows are never needed again. | concept
- [x] Keys and values, because the mask hides the future from old tokens :: Exactly. Whatever comes later cannot change them. Without a causal mask no cache would be possible.
- [ ] Queries, because they ask the questions :: An old query has already received its answer. | concept

--- lab kvcache
Decode ten steps without the cache, then with it. Compare the work per step. Switch from MHA to GQA and to MQA and read the memory bar. Which quantity changes, and which stays the same?

--- code title="Same answer, 75 times less work"
import time, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
C, H, G = 256, 8, 2                                  # 8 query heads share 2 key-value heads
D = C // H
to_q, to_k, to_v, proj = nn.Linear(C, C), nn.Linear(C, G * D), nn.Linear(C, G * D), nn.Linear(C, C)

def attend(x, cache=None):
    B, T, _ = x.shape
    q = to_q(x).view(B, T, H, D).transpose(1, 2)
    k, v = [f(x).view(B, T, G, D).transpose(1, 2) for f in (to_k, to_v)]
    if cache: k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
    K, U = [t.repeat_interleave(H // G, 1) for t in (k, v)]
    y = F.scaled_dot_product_attention(q, K, U, is_causal=cache is None)
    return proj(y.transpose(1, 2).reshape(B, T, C)), (k, v)

start, N = torch.randn(1, 1, C), 150
with torch.no_grad():
    t0, x, passes = time.time(), start, 0
    for _ in range(N):
        y, _ = attend(x); passes += x.size(1)
        x = torch.cat([x, y[:, -1:]], 1)             # feed the output back in
    t1, out, cache = time.time(), [start], None
    for _ in range(N):
        y, cache = attend(out[-1], cache); out.append(y)
    t2 = time.time()
print('same result:', torch.allclose(torch.cat(out, 1), x, atol=1e-3))
print(f'without cache {passes:6d} token passes, {t1 - t0:.3f} s')
print(f'with cache    {N:6d} token passes, {t2 - t1:.3f} s')
print('cached numbers:', sum(t.numel() for t in cache), '  with 8 key-value heads:', 2 * H * D * N)

--- text
Now the bill. The cache holds two vectors per token, layer and key-value head:

$$2\cdot L\cdot G\cdot D\cdot \ax{T}\ \text{numbers}$$

For a 7B model with 32 full heads that is half a megabyte per token. A 4000-token chat takes 2 GB. Long before the arithmetic units are busy, the memory is full.

--- problem kv-memory

--- compare
| scheme | cached per token and layer | idea |
|---|---|---|
| MHA | $2 H D$ | every head has its own memory |
| MQA (2019) | $2 D$ | all heads share one |
| GQA (2023) | $2 G D$ | groups share, G between 1 and H |
| MLA (2024) | $R$ | store one small vector, rebuild the rest |

--- predict node="rank.tfm"
q: MLA caches $z = x W_{down}$ with $R$ numbers and computes the keys as $z W_{up}$. Which old idea is this?
- [ ] A residual connection :: Nothing is added to a straight path here. | concept
- [x] A low-rank factorisation :: Yes. $W_{down} W_{up}$ is a key matrix of rank at most $R$, cut at its narrow point. LoRA uses the same shape for weights. Here it saves cache.
- [ ] Quantisation :: The numbers keep their precision. There are just fewer of them. | concept

--- shapes node="rank.tfm"
q: Grouped-query attention with 6 query heads, 2 key-value heads and head size 8, for 1 text of 10 tokens.
why: The queries keep six heads. Keys and values are stored with two and repeated only for the product.
q = torch.randn(1, 6, 10, 8)
k = torch.randn(1, 2, 10, 8)
K = k.repeat_interleave(3, dim=1) -> 1, 6, 10, 8
s = q @ K.transpose(-2, -1) -> 1, 6, 10, 10
kv = torch.cat([k, k]) -> 2, 2, 10, 8

--- problem grouped-query-attention

--- bug
q: With a cache, this decoder produces one good token and then nonsense. Tap the line.
fix: y = F.scaled_dot_product_attention(q, k, v)
why: The causal triangle is aligned to the first key. With one query and many keys its single row allows key 0 alone. One new token may see the whole past, so it needs no mask.
tag: mask
import torch, torch.nn.functional as F
past = torch.randn(1, 9, 16)
new = torch.randn(1, 1, 16)
q, k = new, torch.cat([past, new], 1)
v = k
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  #!
print(y.shape)

--- reflect
q: Prefill (reading the prompt) and decode (writing) stress a GPU differently. Which resource limits each, and why?
model: Prefill runs many tokens at once, so the same weights are used for much arithmetic: compute is the limit. Decoding runs one token per text, so all weights are read from memory for very little arithmetic: memory bandwidth is the limit. That is why batching many users and speculative decoding help decoding so much.

--- problem kv-cache-attention

=== session the-price-of-length
title: Longer texts, two bills
teaches: trade.tfm place.llm
minutes: 24
hook: A context of 100 000 tokens needs ten billion scores per head and layer, at positions the model has never seen. Each problem has its own family of repairs.

--- number
q: You go from 4000 to 128 000 tokens of context. By which factor does the number of attention scores grow?
answer: 1024
why: The length grows by 32, and $32^2 = 1024$. The feed-forward part grows only by 32.

--- text
**First bill: the square.** The attention matrix answers "how relevant is every token to every other?". Three ways to answer less:

- **Window**: each token sees the last $W$ only. Depth carries information further, like stacked convolutions.
- **Sparse**: a window plus a few global tokens or strided positions.
- **Linear**: drop the softmax, and reorder the matrix product.

--- problem window-mask

--- predict node="trade.tfm"
q: $Q$, $K$ and $V$ have $\ax{T} = 10\,000$ rows and $\ax{C} = 100$ columns. $(QK^{\top})V$ and $Q(K^{\top}V)$ are equal. Which is cheaper, and by how much?
- [ ] The first, by a factor of 100 :: It builds a $10\,000\times 10\,000$ matrix on the way. | math
- [x] The second, by a factor of 100 :: Yes. It costs $\ax{T}\ax{C}^2$ instead of $\ax{T}^2\ax{C}$. The softmax forbids this order, because it needs every single score.
- [ ] They cost the same, since the results are equal :: Equal results do not mean equal work. Order matters whenever the shapes differ. | concept

--- code title="Reordering a product" node="trade.tfm"
import time, torch, torch.nn.functional as F
torch.manual_seed(0)
C = 64
for T in (500, 1000, 2000):
    q, k, v = [torch.randn(T, C) for _ in range(3)]
    fq, fk = F.elu(q) + 1, F.elu(k) + 1                    # positive features instead of a softmax
    t0 = time.time()
    for _ in range(5): a = (fq @ fk.T) @ v                 # T x T in the middle
    t1 = time.time()
    for _ in range(5): b = fq @ (fk.T @ v)                 # C x C in the middle
    t2 = time.time()
    print(f'T={T:<5} middle {T * T:8d} or {C * C} numbers   {1e3 * (t1 - t0) / 5:6.2f} ms or {1e3 * (t2 - t1) / 5:5.2f} ms   difference {((a - b).norm() / a.norm()).item():.0e}')

--- predict node="trade.tfm"
q: Linear attention squeezes the whole past into a $\ax{C}\times\ax{C}$ matrix. What does it lose?
- [ ] The order of the tokens :: Positions are handled as before. | concept
- [x] Exact recall of single tokens from a long past :: Right. A fixed-size state cannot hold unlimited facts apart. That is why most large models kept softmax attention and made it cheaper to compute: FlashAttention changes the memory traffic and not the result.
- [ ] Nothing, it is mathematically equal to softmax attention :: Only the two orders of the *linear* version are equal. The weights differ from softmax. | math

--- text
**Second bill: unknown positions.** A RoPE model trained on 4000 tokens has never seen its slow feature pairs turned further than 4000 steps. Position 30 000 produces angles outside its experience, and quality collapses.

Retraining is expensive. But an angle is a real number, so you can squeeze: treat position $t$ as $t/f$.

--- predict node="place.llm"
q: Position interpolation divides *all* positions by $f = 8$. What gets worse?
- [ ] Far tokens become indistinguishable from each other :: The slow pairs are now inside the range they were trained on. That part is repaired. | concept
- [x] Neighbouring tokens become hard to tell apart :: Yes. They are now an eighth of a step apart, a distance that never occurred in training. A short fine-tune is needed.
- [ ] The vectors change their length :: Rotations never do that. | math

--- code title="Which feature pairs leave their training range?" node="place.llm"
import torch
D, f, trained = 32, 8, 4096
i = torch.arange(0, D, 2)
plain = 10000. ** (-i / D)
ntk = (10000. * f ** (D / (D - 2))) ** (-i / D)
print('pair   steps per turn   turns in training   turns at 8x: plain  linear    ntk')
for j in (0, 5, 10, 13, 15):
    turn = lambda speed, t: (speed[j] * t / 6.2832).item()
    print(f'{j:4d} {1 / turn(plain, 1):16.0f} {turn(plain, trained):19.2f} {turn(plain, f * trained):20.1f} {turn(plain, trained):7.2f} {turn(ntk, f * trained):7.2f}')

--- text
Read the table by rows. Fast pairs went round many times in training, so every angle is familiar to them and they need no help. Slow pairs never completed one turn, and at 8 times the length they enter new territory.

So stretch only the slow ones. **NTK-aware scaling** does that by raising the base. **YaRN** (Peng and others, 2023) refines which pairs to stretch and also adjusts the softmax temperature.

--- problem stretch-rope

--- reflect
q: A vendor claims "1 million tokens of context". Which two questions do you ask?
model: First: how is it computed and what does it cost, full attention, windows, or something approximate? Second: how well does the model *use* it? A model that accepts a million tokens may still miss a fact in the middle. Ask for results by position and by length, on tasks that need several facts from different places, and not only for finding one odd sentence.

--- problem linear-attention
