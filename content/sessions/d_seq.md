=== session count-then-learn
title: Guess the next letter
teaches: next.seq surprise.seq embed.seq
minutes: 30
hook: Every large language model does one thing: predict the next token. Build the simplest one by counting, then let a network take over.

--- predict
q: You read `th` in an English text. Which letter comes next, and how do you know?
- [ ] You cannot know, all 26 letters are possible :: Possible, yes. Equally likely, no. A model does not need certainty, only better odds. | concept
- [x] Probably `e`, because you have seen it follow very often :: That is a language model: a memory of what usually follows what. The rest of this session makes it precise.
- [ ] Certainly `e` :: Then `that` and `this` would be impossible. A model that is certain and wrong pays an unlimited price in surprise. | concept

--- text
A **language model** gives a probability to every possible next token, given what came before. Multiply these and you have the probability of a whole text:

$$p(x_1, \dots, x_T) = \prod_t p(x_t \mid x_{<t})$$

The simplest version looks back one letter only. Count how often each letter follows each other letter, and divide by the row sum. This is a **bigram** model.

--- code title="Train by counting, then let it write"
import torch, lab
text = lab.text()
chars = sorted(set(text)); V = len(chars)
ids = torch.tensor([chars.index(c) for c in text])

N = torch.bincount(ids[:-1] * V + ids[1:], minlength=V * V).view(V, V).float() + 0.1
P = N / N.sum(1, keepdim=True)                       # each row: chances of the next letter

for a in 'qt.':
    top = P[chars.index(a)].topk(4)
    print(repr(a), '->', '  '.join(f'{chars[i]!r} {p:.2f}' for p, i in zip(*top)))
loss = -P[ids[:-1], ids[1:]].log().mean()
print(f'\n{V} letters, average surprise {loss:.2f} nats\n')

i, out = chars.index('T'), []
for _ in range(120):
    i = torch.multinomial(P[i], 1).item()
    out.append(chars[i])
print('T' + ''.join(out))

--- number node="surprise.seq"
q: A model that knows nothing gives all 61 characters the same probability. What is its average surprise, in nats?
answer: 4.1109
tol: 0.02
why: $-\log\frac{1}{61} = \log 61 = 4.11$. Every language model starts near $\log \ax{V}$. If your first loss is far above it, the initialisation is wrong.

--- text
A loss in nats is hard to feel. Take the exponential and it becomes a number of choices, the **perplexity**:

$$\mathrm{PPL} = e^{\text{average surprise}}$$

Perplexity 61 means "as unsure as if choosing among 61 equally likely letters". It turns the loss into a count.

--- predict node="surprise.seq"
q: The bigram model has an average surprise of about 2.4 nats. In terms of choices, what did counting buy?
- [ ] It is right in 1 out of 2.4 cases :: Surprise is a logarithm, not a rate. | math
- [x] From 61 equally likely letters down to about 11 :: $e^{2.4} \approx 11$. A single letter of context leaves less than a fifth of the choices.
- [ ] From 4.1 down to 2.4 choices :: Those are nats. Perplexity is the exponential of them. | math

--- fill
q: Now the same model as a network: a table of logits, trained by gradient descent. Complete it.
why: `nn.Embedding(V, V)` returns one row of V numbers for each letter, and we read that row as logits. The target is simply the text shifted by one. Cross-entropy does softmax and surprise in one step.
import torch, torch.nn as nn, torch.nn.functional as F, lab
text = lab.text(); chars = sorted(set(text)); V = len(chars)
ids = torch.tensor([chars.index(c) for c in text[:10000]])
x, y = ids[:-1], ids[[[1:]]]
torch.manual_seed(0)
model = nn.Embedding(V, [[V]])
opt = torch.optim.Adam(model.parameters(), lr=0.2)
for step in range(100):
    loss = F.cross_entropy(model(x), [[y]])
    opt.zero_grad(); loss.backward(); opt.step()
print(f'loss {loss.item():.3f}')

--- predict
q: Counting and gradient descent end at the same model. So why use a network at all?
- [ ] Gradient descent finds a better optimum for the bigram table :: There is nothing better. The counts are the exact solution. | concept
- [ ] A network trains faster :: Counting is one pass over the text and is much faster. | concept
- [x] A longer context makes the table impossible :: With 8 letters of context the table needs $61^8 \approx 2\cdot10^{14}$ rows, almost all empty. A network shares what it learns between similar contexts.

--- text
How can a network know that two contexts are similar? Give every letter a small **vector** and let the network see only the vectors. If `a` and `o` appear in the same surroundings, it pays to give them similar vectors, because then everything learned about one also helps the other.

This is the idea behind word embeddings: a word is known by the company it keeps.

--- code title="Eight letters of context"
import torch, torch.nn as nn, torch.nn.functional as F, lab
torch.manual_seed(0)
text = lab.text(); chars = sorted(set(text)); V = len(chars)
ids = torch.tensor([chars.index(c) for c in text])
K = 8
x, y = ids.unfold(0, K, 1)[:-1], ids[K:]
cut = len(x) * 9 // 10                                     # the last tenth is for validation

net = nn.Sequential(nn.Embedding(V, 10), nn.Flatten(), nn.Linear(10 * K, 128), nn.Tanh(), nn.Linear(128, V))
opt = torch.optim.AdamW(net.parameters(), lr=5e-3)
for step in range(601):
    j = torch.randint(0, cut, (128,))
    loss = F.cross_entropy(net(x[j]), y[j])
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0:
        with torch.no_grad():
            val = F.cross_entropy(net(x[cut:]), y[cut:]).item()
        print(f'step {step:<4} validation surprise {val:.2f}   perplexity {2.718 ** val:5.1f}')

--- predict node="embed.seq"
q: Describe each letter only by its company: which letters come before it and after it, in what proportion. Then compare the descriptions. Which letters will be closest to `a`?
- [ ] `b` and `c`, its neighbours in the alphabet :: The text knows nothing about the order of the alphabet. | concept
- [x] The other vowels :: Vowels stand between consonants and follow the same letters. Similar company, similar vector.
- [ ] The letters that often follow it, such as `n` and `t` :: Those are its company. Closeness here means *having the same* company, not *being* the company. | concept

--- code title="Vectors from company alone" node="embed.seq"
import torch, torch.nn.functional as F, lab
text = lab.text().lower(); chars = sorted(set(text)); V = len(chars)
at = {c: i for i, c in enumerate(chars)}
ids = torch.tensor([at[c] for c in text])
N = torch.bincount(ids[:-1] * V + ids[1:], minlength=V * V).view(V, V).float()

seen = N.sum(1) > 300                                       # skip rare characters
company = torch.cat([N, N.T], 1) + 1                        # who follows, who comes before
company = (company / company.sum(1, keepdim=True)).sqrt()
company = company - company[seen].mean(0)
U, S, _ = torch.linalg.svd(company[seen], full_matrices=False)
E = F.normalize(U[:, :6] * S[:6], dim=1)                    # six numbers for each letter

names = [c for c, s in zip(chars, seen) if s]
for c in 'aeomst':
    near = (E @ E[names.index(c)]).topk(4).indices[1:].tolist()
    print(f'closest to {c!r}:', ' '.join(repr(names[i]) for i in near))

--- reflect node="embed.seq"
q: This used counts and an SVD. Word2vec uses a network and gradient descent. Why do both arrive at similar vectors?
model: Both compress the same information, which things occur next to which, into a few numbers each. The SVD does it by finding the main directions of the table of counts. Word2vec trains vectors whose dot products predict the neighbours, which amounts to factorising a table of that kind. With words instead of letters the groups become meanings: days, colours, countries.

--- lab embedding
Use the word vectors to solve an analogy: king is to man as ? is to woman. Then switch from dot product to cosine and look for a word whose rank changes. Say why.

--- predict node="surprise.seq"
q: Your validation set has two batches. One has perplexity 10 on 1000 tokens, the other has perplexity 40 on 10 tokens. What do you report?
- [ ] 25, the mean :: Two errors: the small batch counts as much as the large one, and averages belong on the surprise, before the exponential. | math
- [x] About 10.1 :: Average the surprise over all 1010 tokens, then exponentiate: $e^{(1000\log 10 + 10\log 40)/1010} \approx 10.1$.
- [ ] 10.3, the mean of the perplexities weighted by tokens :: Better, but still averaged after the exponential. A few hard tokens then count too much. | math

--- problem bigram-by-counting

--- problem honest-perplexity

--- problem skipgram-loss

=== session vanishing-highway
title: Why memory fades, and the road that saves it
teaches: share.seq chain.seq gate.seq skip.seq
minutes: 34
hook: A recurrent network reads as long a text as you like with a fixed number of weights. Then it forgets the beginning. One plus sign repairs it.

--- predict
q: A window model with 8 letters of context cannot see letter 9. You want a model that reads one token at a time and carries a summary along. How many weights does it need for a text that is twice as long?
- [ ] Twice as many :: A window model needs that, because each position has its own weights. | concept
- [x] The same number :: The same cell is applied at every step. A convolution shares weights over space, a recurrence shares them over time.
- [ ] More, but fewer than twice :: The number of steps does not appear in the weights at all. | concept

--- text
The cell takes the new token $x_t$ and the old summary $h_{t-1}$, and writes a new summary:

$$h_t = \tanh(W x_t + U h_{t-1} + b)$$

That is the whole **recurrent neural network**. "Unrolled" over the text it is a very deep network in which every layer has the *same* weights.

--- shapes node="share.seq"
q: Trace one step by hand, then the whole loop done by PyTorch.
why: The state has no time axis: it is the summary up to now. `out` collects the states of all steps, and `last` is the final one, with an extra axis for the number of layers in front.
B, T, C, D = 4, 10, 8, 16
W, U = nn.Linear(C, D), nn.Linear(D, D, bias=False)
x, h = torch.randn(B, T, C), torch.zeros(B, D)
h1 = torch.tanh(W(x[:, 0]) + U(h)) -> 4, 16
out = nn.RNN(C, D, batch_first=True)(x)[0] -> 4, 10, 16
last = nn.RNN(C, D, batch_first=True)(x)[1] -> 1, 4, 16

--- number node="chain.seq"
q: The error at step 101 depends on a word at step 1. Backwards, the gradient passes 100 cells, and each multiplies its size by 0.9. Which fraction arrives?
answer: 2.656e-5
tol: 2e-6
why: $0.9^{100} = 0.000027$. Losing 10% per step sounds harmless. After 100 steps the first word gets practically no credit for anything.

--- code title="How far does the influence reach?" node="chain.seq"
import torch
torch.manual_seed(0)
D, T = 32, 60
Q = torch.linalg.qr(torch.randn(D, D))[0]                 # a rotation: keeps every length
for size in (0.9, 1.0, 1.1):
    for name, bend in (('linear', lambda a: a), ('tanh', torch.tanh)):
        U, h, J, sizes = size * Q, torch.randn(D) * .1, torch.eye(D), []
        for t in range(T):
            h = bend(U @ h + .3 * torch.randn(D))
            slope = 1 - h ** 2 if name == 'tanh' else torch.ones(D)
            J = slope[:, None] * U @ J                    # one more Jacobian
            sizes.append(J.norm().item() / D ** .5)
        print(f'U scaled by {size}  {name:<7} after 10 steps {sizes[9]:8.4f}   after 60 {sizes[59]:10.6f}')

--- reflect node="chain.seq"
q: Read the table. When does the product vanish, when does it explode, and what does the tanh add?
model: The linear rows are pure powers: 0.9 to the 60th vanishes, 1.1 to the 60th explodes, and only exactly 1 is stable. The tanh has a slope below 1, so it shrinks the product at every step on top of that. Even with a perfect rotation the influence fades. One matrix repeated many times has no chance of balancing itself.

--- lab gradflow
Set a depth of 50 or more. An RNN over 50 steps is such a network, with the same weights in every layer. Watch the gradient at the first layer. Then switch on the residual connections and compare.

--- text
Explosion has a crude cure that works: clip the gradient. Vanishing needs a new road. The **LSTM** adds a second state, the cell $c$, that is changed by *addition* only:

$$c_t = f_t \odot c_{t-1} + i_t \odot g_t$$

$f$ and $i$ are **gates** between 0 and 1, computed from $x_t$ and $h_{t-1}$. The forget gate decides what stays, the input gate what is added. No matrix multiplies $c$, and no tanh bends it.

--- predict node="skip.seq"
q: With the gates held fixed, what is the slope $\partial c_t/\partial c_{t-1}$?
- [ ] $U$ times the slope of tanh, as before :: That was the simple RNN. Here $c_{t-1}$ meets no matrix. | math
- [x] $f_t$ :: One number per feature, which the network controls. With $f = 0.99$ over 100 steps, 37% of the gradient arrives, instead of 0.003%.
- [ ] 0, because the gate blocks it :: Only if $f = 0$, and then the network has decided to forget. | concept

--- predict node="skip.seq"
q: Set $f_t = 1$ and $i_t = 1$. What have you invented?
- [ ] Dropout :: Dropout multiplies by random zeros and ones. Nothing here is random. | concept
- [x] A residual connection :: $c_t = c_{t-1} + g_t$ is $x + f(x)$. The LSTM had it in 1997, along time. ResNet built the same road along depth in 2015.
- [ ] Batch norm :: Nothing is normalised here. | concept

--- parsons node="gate.seq"
q: Put one LSTM step in order. One line would destroy the highway.
why: Gates first, then the cell, then the visible part of it. A tanh on the cell itself would bring back a slope below 1 at every step.
import torch, torch.nn as nn
x, h, c = torch.randn(2, 8), torch.zeros(2, 16), torch.zeros(2, 16)
gates = nn.Linear(8 + 16, 4 * 16)
i, f, g, o = gates(torch.cat([x, h], 1)).chunk(4, dim=1)
c = f.sigmoid() * c
c = c + i.sigmoid() * g.tanh()
h = o.sigmoid() * c.tanh()
print(h.shape)
#x c = c.tanh()

--- lab gates node="gate.seq"
Start with "Half open". How much of input 1 reaches the end? Now carry it to the last step at full strength and let nothing else in. Touch as few gates as you can. Then add one tap that makes the cell forget everything halfway.

--- code title="Remember the first symbol for 25 steps" node="gate.seq"
import torch, torch.nn as nn, torch.nn.functional as F, lab

def train(kind, T=25, steps=120):
    torch.manual_seed(0)
    cell = {'RNN': nn.RNN, 'LSTM': nn.LSTM, 'LSTM, open gate': nn.LSTM}[kind](8, 32, batch_first=True)
    if 'open' in kind:
        cell.bias_ih_l0.data[32:64] = 3.                    # forget gate starts near 0.95
    emb, head = nn.Embedding(8, 8), nn.Linear(32, 4)
    opt = torch.optim.Adam([*cell.parameters(), *emb.parameters(), *head.parameters()], lr=1e-2)
    curve = []
    for _ in range(steps):
        y = torch.randint(0, 4, (32,))                      # the answer is the first symbol
        noise = torch.randint(4, 8, (32, T))                # then 25 symbols that mean nothing
        x = emb(torch.cat([y[:, None], noise], 1))
        loss = F.cross_entropy(head(cell(x)[0][:, -1]), y)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(cell.parameters(), 1.0)
        opt.step(); curve.append(loss.item())
    return curve

lab.sweep(train, kind=['RNN', 'LSTM', 'LSTM, open gate'])

--- reflect node="gate.seq"
q: Guessing among four symbols costs 1.39 nats. Compare the three curves and explain the third.
model: The simple RNN and the plain LSTM are still at the level of guessing after 120 steps. With a forget gate that starts open the LSTM solves the task. At initialisation an ordinary forget gate is near 0.5, and half of the gradient lost at each of 25 steps leaves nothing to learn from. The road exists, but it has to be open when training begins.

--- compare
| | States | Gates | What keeps memory |
|---|---|---|---|
| RNN | h | none | nothing |
| GRU | h | reset, update | h blended with a candidate |
| LSTM | h and c | input, forget, output | c changed by addition |
| ResNet | the stream | none | plain addition |

--- problem rnn-unrolled

--- problem lstm-cell

--- problem forget-gate-bias

=== session look-back
title: Stop squeezing the sentence through a keyhole
teaches: shape.seq lookup.seq
minutes: 24
hook: Translate a book by reading it once and writing from memory. Now translate with the book open. The second one is attention.

--- predict node="shape.seq"
q: A batch has three sentences with 3, 7 and 5 tokens. A tensor must be a rectangle. What do you do?
- [ ] Cut all of them to 3 tokens :: You would throw away six of fifteen tokens. | concept
- [x] Fill up to 7 with a padding symbol, and remember which positions are real :: A $(3, 7)$ rectangle plus a mask of the same shape. The mask is not optional. From now on it travels with the tensor.
- [ ] Use a batch size of 1 :: Correct and very slow. You would give up all parallel work. | perf

--- fill node="shape.seq"
q: Build the mask without a loop, and use it in a mean over time.
why: Position `t` is real when it is smaller than the length. Broadcasting compares one row of positions with one column of lengths. The mean must divide by the number of real tokens.
import torch
lengths = torch.tensor([3, 7, 5])
T = 7
mask = torch.arange(T) [[<]] lengths[:, [[None]]]        # (B, T)
x = torch.randn(3, T, 4)
m = mask[..., None].float()
mean = (x * m).sum(1) / m.[[sum]](1)
print(mask.int())

--- bug node="shape.seq"
q: The model reads padded sentences from left to right, and the last state is used as the summary. Short sentences are classified badly. Which line is wrong?
fix: summary = out[torch.arange(3), lengths - 1]
why: `out[:, -1]` is the state after the padding. For a sentence of 3 tokens in a batch of length 7 the cell has read 4 meaningless symbols after the end. Take the state at the last **real** token.
tag: index
import torch, torch.nn as nn
lengths = torch.tensor([3, 7, 5])
x = torch.randn(3, 7, 8)
out, h = nn.GRU(8, 16, batch_first=True)(x)
summary = out[:, -1]  #!
print(summary.shape)

--- text
Now translation. The classic design has two recurrent networks. The **encoder** reads the source and hands over its last state. The **decoder** writes the target, starting from that state.

So the whole sentence has to fit into one vector of fixed size, whether it has 5 words or 50.

--- predict node="lookup.seq"
q: What did people observe with this design when the sentences got longer?
- [ ] Nothing, LSTMs have a highway :: The highway carries information along time. It does not make the vector at the end any larger. | concept
- [x] Quality fell sharply with length :: One vector is a keyhole. Beyond about 20 to 30 words the early models lost the thread.
- [ ] Training got slower and quality stayed :: It does get slower. But the information has to pass through one vector, and that costs quality too. | concept

--- text
The cure: keep **all** encoder states and let the decoder look at them at every step. For each output word:

- **score** each source state against the current decoder state,
- **softmax** the scores into weights,
- **average** the source states with these weights.

The first version (Bahdanau, 2014) scored with a tiny network, $v^{\top}\tanh(W s + U h_j)$. Any score works, a dot product too.

--- shapes node="lookup.seq"
q: One decoder step, with source length $S = 9$ and a dot product as score.
why: One score per source position, one weight per source position, and the source axis vanishes in the average. The context has the size of one state, no matter how long the source is.
enc = torch.randn(4, 9, 32)
s = torch.randn(4, 32)
score = torch.einsum('bd,bsd->bs', s, enc) -> 4, 9
w = score.softmax(-1) -> 4, 9
context = torch.einsum('bs,bsd->bd', w, enc) -> 4, 32

--- code title="Reverse a sequence, with the book closed and open" node="lookup.seq"
import torch, torch.nn as nn, torch.nn.functional as F, lab

class Seq2Seq(nn.Module):
    def __init__(self, look, V=12, D=40):
        super().__init__()
        self.look, self.emb = look, nn.Embedding(V + 1, D)
        self.enc, self.dec = nn.GRU(D, D, batch_first=True), nn.GRU(D, D, batch_first=True)
        self.out = nn.Linear(2 * D, V)
    def forward(self, src, tgt):
        enc, h = self.enc(self.emb(src))
        start = torch.full_like(tgt[:, :1], 12)
        s, _ = self.dec(self.emb(torch.cat([start, tgt[:, :-1]], 1)), h)       # (B, T, D)
        w = (s @ enc.transpose(1, 2) / 40 ** .5).softmax(-1)                   # (B, T, S)
        context = w @ enc if self.look else torch.zeros_like(s)
        return self.out(torch.cat([s, context], -1)), w

for look in (False, True):
    torch.manual_seed(0)
    net = Seq2Seq(look)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for step in range(200):
        src = torch.randint(0, 12, (32, 8)); tgt = src.flip(1)
        logits, w = net(src, tgt)
        loss = F.cross_entropy(logits.flatten(0, 1), tgt.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
        lab.log(step, **{'open book' if look else 'closed book': loss.item()})
    right = (logits.argmax(-1) == tgt).float().mean().item()
    print(f"{'open book' if look else 'closed book':<12} loss {loss.item():.2f}   correct tokens {right:.2f}")
lab.show(w[0], 'where each output looks')
print('position of the largest weight, output by output:', w[0].argmax(-1).tolist())

--- reflect node="lookup.seq"
q: Look at the last line and at the heat grid. What has the decoder learned, although nobody told it where to look?
model: The largest weights run backwards through the source: the first output looks at the end, the last one near the beginning. This is the alignment for reversing. It was learned only because looking at the right place lowers the loss. The closed-book model must keep all eight symbols in 40 numbers and is much worse after the same training.

--- predict node="lookup.seq"
q: The attention weights must ignore padding in the source. Where does the mask go?
- [ ] Multiply the weights by the mask after the softmax :: Then the remaining weights no longer sum to 1, and the context shrinks for short sentences. | mask
- [x] Set the scores of padding to $-\infty$ before the softmax :: $e^{-\infty} = 0$, and the other weights still sum to 1.
- [ ] Nowhere, padding has the id 0 :: Id 0 has an embedding and an encoder state like any other id, and it gets weight. | mask

--- problem pad-and-mask

--- problem additive-attention
