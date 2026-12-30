=== paper paper-attention
title: Attention Is All You Need
authors: Vaswani et al.
year: 2017
url: https://arxiv.org/abs/1706.03762
teaches: shape.tfm place.tfm share.tfm
minutes: 70
hook: In 2017 translation meant recurrent networks with attention added on top. This paper keeps the addition and throws away the network.

--- predict
q: First pass. The abstract says the model dispenses "with recurrence and convolutions entirely". What should worry a reader of 2017 most?
- [ ] That attention has too few parameters :: Attention layers have large weight matrices. Capacity is not the obvious problem. | concept
- [x] How the model can know the order of the words :: Yes. Recurrence gave order for free. Without it, attention treats a sentence as a bag of words. Whatever they do about this must be essential.
- [ ] That attention is slow to train :: The opposite is the main selling point: all positions run in parallel. | concept

--- text
**Contribution in one line.** A translation model made only of attention and small per-token networks matches or beats recurrent models, at a fraction of the training time.

**Known before:** attention between encoder and decoder (Bahdanau, 2014), residual connections, layer norm, byte pair encoding.

**New here:** attention of a sequence to *itself* as the main operation, scaled scores, several heads, computed position vectors.

--- compare
| symbol | base model | axis |
|---|---|---|
| $d_{model}$ | 512 | $\ax{C}$ |
| $h$ | 8 | $\ax{H}$ |
| $d_k = d_v$ | 64 | $\ax{C}/\ax{H}$ |
| $d_{ff}$ | 2048 | hidden features |
| $N$ | 6 + 6 | layers |

--- number
q: Estimate the weights of the base model in millions. Encoder layer: one attention and one feed-forward net. Decoder layer: two attentions and one feed-forward net. The shared vocabulary has about 37 000 entries and one tied table. Ignore biases and norms.
answer: 63
tol: 1.5
unit: million
why: An attention has $4\cdot 512^2 = 1.05$ M and a feed-forward net $2\cdot 512\cdot 2048 = 2.10$ M. So $6\cdot 3.15 + 6\cdot 4.19 = 44.0$ M, plus $37000\cdot 512 = 18.9$ M. The paper reports 65 M. An estimate this close shows that you have understood the architecture.

--- text
Annotate the second equation before you code it:

$$\mathrm{MultiHead} = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)\, W^{O}$$

The paper writes separate matrices $W_i^{Q}$ of shape $(512, 64)$ for every head. Eight of these side by side are one $(512, 512)$ matrix, which is why code has one linear layer and a reshape.

--- problem multi-head-attention

--- predict
q: The paper compares its sinusoids with learned position vectors. What do you expect?
- [ ] Sinusoids win clearly, that is why they were chosen :: The results were nearly identical. | concept
- [x] No real difference in quality :: Right. The authors chose sinusoids in the hope that they extend to longer sentences. That was a hypothesis, and they said so.
- [ ] Learned vectors fail to train :: They train without trouble and were used in GPT-2 and BERT. | concept

--- problem sinusoidal-table

--- problem three-masks

--- text
**Reproduce the claim in miniature.** The task: read six digits and write them backwards. It cannot be solved without order and without looking at the source.

Four versions: as published in structure (with pre-norm, which trains more easily when tiny), with a single head, without positions, and without the causal mask. The score is measured by *generating*, not by the loss. Guess the two worst.

--- code title="Mini transformer with an ablation"
import torch, torch.nn as nn, torch.nn.functional as F, lab
V, T, C, START = 11, 6, 32, 10

class Att(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.H = H
        self.q, self.k, self.v, self.o = [nn.Linear(C, C, bias=False) for _ in range(4)]
    def forward(self, x, m, causal=False):
        h = lambda t: t.view(t.size(0), t.size(1), self.H, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(h(self.q(x)), h(self.k(m)), h(self.v(m)), is_causal=causal)
        return self.o(y.transpose(1, 2).flatten(2))

class Transformer(nn.Module):                            # one encoder block, one decoder block
    def __init__(self, H=4, pos=True, mask=True):
        super().__init__()
        self.emb, self.mask, self.out = nn.Embedding(V, C), mask, nn.Linear(C, 10)
        t = torch.arange(T)[:, None] * 10000. ** (-torch.arange(0, C, 2) / C)
        self.P = torch.stack([t.sin(), t.cos()], -1).flatten(1) * pos
        self.enc, self.dec, self.cross = Att(H), Att(H), Att(H)
        self.f, self.g = [nn.Sequential(nn.Linear(C, 64), nn.ReLU(), nn.Linear(64, C)) for _ in range(2)]
        self.n = nn.ModuleList([nn.LayerNorm(C) for _ in range(5)])
    def forward(self, src, tgt):
        n, m = self.n, self.emb(src) + self.P
        h = n[0](m); m = m + self.enc(h, h); m = m + self.f(n[1](m))
        x = self.emb(tgt) + self.P[:tgt.size(1)]
        h = n[2](x); x = x + self.dec(h, h, causal=self.mask)
        x = x + self.cross(n[3](x), m)                   # the decoder reads the encoder
        return self.out(x + self.g(n[4](x)))

def run(steps=160, **kw):
    torch.manual_seed(0)
    m = Transformer(**kw); opt = torch.optim.Adam(m.parameters(), 5e-3)
    for _ in range(steps):
        s = torch.randint(10, (32, T)); y = s.flip(1)
        x = torch.cat([torch.full((32, 1), START), y[:, :-1]], 1)
        loss = F.cross_entropy(m(s, x).flatten(0, 1), y.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    s = torch.randint(10, (300, T)); w = torch.full((300, 1), START)
    with torch.no_grad():
        for _ in range(T): w = torch.cat([w, m(s, w)[:, -1].argmax(-1, keepdim=True)], 1)
    return loss.item(), (w[:, 1:] == s.flip(1)).float().mean().item()

for i, (name, kw) in enumerate([('as published', {}), ('one head', dict(H=1)), ('no positions', dict(pos=False)), ('no causal mask', dict(mask=False))]):
    loss, right = run(**kw)
    print(f'{name:15s} training loss {loss:.3f}   digits right when generating {right:.2f}')
    lab.log(i, right=right)

--- predict
q: "No causal mask" has a tiny training loss but generates worse. What happened?
- [ ] It needs more steps :: Its training loss is already as low as that of the correct model. | concept
- [x] In training it could read part of its answers from the input of the decoder :: Yes. The target of position $t$ is the input of position $t+1$. During generation this position does not exist yet. A low loss proved nothing.
- [ ] It overfits the training digits :: Fresh random digits are drawn at every step. | concept

--- reflect
q: One head did as well as four here. In the paper, a single head loses about one BLEU point. How do you explain the gap between your result and theirs?
model: My task needs only one relation: look at the mirror position. One head is enough for that, so the experiment cannot show the value of several heads. Translation needs many relations at the same position. The honest conclusion is that my ablation has no power for this question. A fairer test needs a task with two independent lookups per position.

--- predict
q: Which detail of the paper would *not* survive in a model you build today?
- [ ] The residual connections :: They are in every transformer. | concept
- [x] The norm after the addition :: Right. Post-norm needs careful warmup when deep. Pre-norm replaced it within a few years, together with RMSNorm, gated feed-forward nets and rotary positions.
- [ ] The division by $\sqrt{d_k}$ :: It is still standard, sometimes with normalised queries and keys in addition. | concept

--- reflect
q: State one limit of the paper and an experiment for an afternoon.
model: The cost grows with the square of the length, and the paper tests sentences only. An experiment: train the small model on sequences of 6 and test on 7 and 8, with sinusoids and with learned vectors. This checks the hope that sinusoids extend to unseen lengths, which the paper states but does not demonstrate.

=== paper paper-rope
title: RoFormer: Enhanced Transformer with Rotary Position Embedding
authors: Su et al.
year: 2021
url: https://arxiv.org/abs/2104.09864
teaches: place.tfm place.llm
minutes: 45
hook: Can a vector carry its absolute position in such a way that every comparison sees only the relative one? The answer is a rotation.

--- predict
q: First pass. You want a function $f(x, t)$ that marks vector $x$ with position $t$, so that $f(q, s)\cdot f(k, t)$ depends only on $q$, $k$ and $t - s$. Which operation has a chance?
- [ ] $f(x,t) = x + p_t$ :: The product then contains $q\cdot p_t$ and $p_s\cdot k$, which depend on absolute positions. | math
- [ ] $f(x,t) = t\,x$ :: The product becomes $s\,t\,(q\cdot k)$, so it grows with absolute position. | math
- [x] $f(x,t) = R^t x$ with a rotation $R$ :: Yes. $(R^s q)\cdot(R^t k) = q\cdot R^{t-s}k$, because the inverse of a rotation is its transpose.

--- text
**Contribution in one line.** Rotate queries and keys by an angle proportional to their position. Absolute positions go in, relative positions come out.

**Known before:** added position vectors, and relative schemes that add a learned bias or vector for every distance, which need the full score matrix.

**New here:** a multiplicative scheme without weights that is applied to `q` and `k` alone. So it works with any attention kernel and with linear attention too.

--- text
The paper derives the two-dimensional case with complex numbers. A pair of features is one number $z$, and the position acts as

$$z \to z\, e^{\,i t\theta}$$

For $D$ features there are $D/2$ pairs, each with its own speed:

$$\theta_i = 10000^{-2(i-1)/D}, \quad i = 1, \dots, D/2$$

These are the speeds of the 2017 sinusoids. There the clock was *added*, here it *turns* the vector.

--- number
q: Expand the product for one pair: $(q\,e^{is\theta})$ and $(k\,e^{it\theta})$ with $|q| = |k| = 1$ and angles 20 and 50 degrees. $\theta$ is 15 degrees, $s = 6$ and $t = 4$. What is the cosine of the angle between them?
answer: 1.0
tol: 0.01
why: $20 + 90 = 110$ and $50 + 60 = 110$ degrees, so the cosine is 1. The key was 30 degrees ahead, and standing two positions earlier took exactly 30 degrees away.

--- problem rope-rotate

--- problem rope-attention

--- text
**Reproduce the claim in miniature.** Task: at every position, name the token that stands three places back. Only the *distance* matters. Training uses positions 0 to 15. The test uses the same texts, started at a later position.

Ablation: rotate the queries only. Predict the pattern of the table before you run it.

--- code title="Does position transfer to unseen places?"
import torch, torch.nn as nn, torch.nn.functional as F, lab
V, C, H, T, BACK = 16, 32, 2, 16, 3
D = C // H

def clock(pos, n):                                          # (T, n/2) angles
    return pos[:, None] * 10000. ** (-torch.arange(0, n, 2) / n)

def rotate(x, pos):
    a, b, t = x[..., ::2], x[..., 1::2], clock(pos, D)
    return torch.stack([a * t.cos() - b * t.sin(), a * t.sin() + b * t.cos()], -1).flatten(-2)

class Net(nn.Module):                                       # a single attention layer
    def __init__(self, how):
        super().__init__()
        self.how = how
        self.tok, self.pos = nn.Embedding(V, C), nn.Embedding(64, C)
        self.qkv, self.o, self.out = nn.Linear(C, 3 * C), nn.Linear(C, C), nn.Linear(C, V)
    def forward(self, idx, start):
        pos, x = torch.arange(start, start + idx.size(1)), self.tok(idx)
        if self.how == 'learned': x = x + self.pos(pos)
        if self.how == 'sinusoid':
            t = clock(pos, C); x = x + torch.stack([t.sin(), t.cos()], -1).flatten(1)
        q, k, v = [t.view(len(x), -1, H, D).transpose(1, 2) for t in self.qkv(x).chunk(3, -1)]
        if self.how.startswith('rotary'): q = rotate(q, pos)
        if self.how == 'rotary': k = rotate(k, pos)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(x + self.o(y.transpose(1, 2).flatten(2)))

def score(m, start, B):
    s = torch.randint(V, (B, T)); z = m(s, start)[:, BACK:]; y = s[:, :-BACK]
    return F.cross_entropy(z.flatten(0, 1), y.flatten()), (z.argmax(-1) == y).float().mean().item()

print('accuracy when the text starts at position      0      8     16     40')
for how in ('none', 'learned', 'sinusoid', 'rotary', 'rotary, q only'):
    torch.manual_seed(0)
    m = Net(how); opt = torch.optim.Adam(m.parameters(), 5e-3)
    for _ in range(200):
        loss, _ = score(m, 0, 32); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): row = [score(m, s, 400)[1] for s in (0, 8, 16, 40)]
    print(f'{how:42s}', '  '.join(f'{a:5.2f}' for a in row))

--- predict
q: "Rotary, q only" is no better than having no positions at all. Why?
- [ ] It has fewer parameters :: RoPE has no parameters, with or without the keys. | concept
- [x] The keys carry no mark, so the query cannot tell which of them stands three places back :: Yes. The query knows where it is itself, but all keys look the same whatever their place. The difference $t - s$ appears only if both sides turn.
- [ ] The angles became too large :: The full version uses the same angles without any problem. | math

--- reflect
q: The paper reports faster convergence and small gains on real tasks. Your table shows perfect against chance-like results. Why is the difference so much larger here?
model: The task was built to need only relative distance and the test to use unseen absolute positions, which isolates the property. In real training texts usually start at position 0 in both training and test, so absolute schemes are rarely punished, and content matters more than distance. My experiment shows that the mechanism works, not how much it is worth in practice.

--- predict
q: Your test shifted the whole text. A user instead writes a text 4 times *longer* than any in training. What does your result say about that?
- [ ] RoPE will be perfect again :: The distances are now new, and so are the angle differences. | concept
- [x] Nothing. New absolute positions and new distances are different questions :: Exactly. RoPE guarantees the first. For the second it needs stretching, such as position interpolation or YaRN.
- [ ] RoPE will fail completely :: It degrades with distance. Nearby tokens still work as before. | concept

--- problem stretch-rope

--- reflect
q: Propose a test that measures the second question with the code above.
model: Change the task so that the needed distance varies, for example "repeat the token after the last marker", with distances up to 12 in training. Then test with distances of 16, 24 and 48, once with plain angles and once with positions divided by a factor. Report accuracy per distance over several seeds. If stretching helps, accuracy should fall later but be slightly worse at short distances.

=== paper paper-dpo
title: Direct Preference Optimization: Your Language Model is Secretly a Reward Model
authors: Rafailov et al.
year: 2023
url: https://arxiv.org/abs/2305.18290
teaches: score.llm
minutes: 50
hook: Tuning on human preferences used to need a reward network and a reinforcement learning loop. One page of algebra removes both.

--- predict
q: First pass. The title claims that a language model is "secretly a reward model". What must be true for that?
- [ ] The model was trained to predict rewards :: Then it would not be a secret. No such training takes place. | concept
- [x] Some quantity computed from its probabilities behaves like a reward :: Yes. It is the log ratio between the tuned model and the model it started from.
- [ ] High probability means high quality :: Dull and wrong texts can be very probable. The *change* in probability is what matters. | concept

--- text
**The starting point** is the usual objective: earn reward, but stay close to a reference.

$$\max_\pi\ \mathbb{E}_{y\sim\pi}[r(x,y)] - \beta\,\mathrm{KL}\big(\pi\,\|\,\pi_{ref}\big)$$

For a fixed prompt its solution is known in closed form:

$$\pi^{*}(y|x) = \frac{1}{Z(x)}\,\pi_{ref}(y|x)\, e^{\,r(x,y)/\beta}$$

$Z(x)$ sums over all possible answers. Nobody can compute it.

--- predict
q: Solve the second formula for $r$, and look at $r(x, y_1) - r(x, y_2)$ for two answers to the same prompt. What happens to $Z$?
- [ ] It must be estimated by sampling :: Older methods did that. Look at the difference again. | math
- [x] It cancels, because it depends on the prompt only :: Yes. This is the step the whole paper rests on. Preferences are about differences, and the intractable term is the same on both sides.
- [ ] It becomes 1 :: Its value is unknown. It just does not matter. | math

--- text
Insert the difference into the Bradley-Terry model of preferences and you have the loss:

$$-\log\sigma\Big(\beta\log\tfrac{\pi(y_w)}{\pi_{ref}(y_w)} - \beta\log\tfrac{\pi(y_l)}{\pi_{ref}(y_l)}\Big)$$

$y_w$ won the comparison and $y_l$ lost it. Annotate: each $\log\pi(y)$ is a sum over $\ax{T}$ answer tokens, so every term has the shape $(\ax{B},)$.

--- problem sequence-logprob

--- problem dpo-loss

--- text
**Reproduce the claim in miniature.** The reference model writes letters from pair statistics of Shakespeare. Our invented annotator prefers texts with fewer letters `e`. We sample pairs from the reference, label them, and run DPO with three values of $\beta$.

Predict: how do the number of `e` and the distance from the reference change with $\beta$? And does the probability of the *chosen* texts rise?

--- code title="Teach a letter model to avoid the letter e"
import torch, torch.nn.functional as F, lab
torch.manual_seed(0)
text = ''.join(c for c in lab.text().lower() if c.isalpha() or c == ' ')
chars = sorted(set(text)); V = len(chars)
d = torch.tensor([chars.index(c) for c in text])
N = torch.bincount(d[:-1] * V + d[1:], minlength=V * V).view(V, V).float()
ref = (N + 0.1).log().log_softmax(-1)                              # (V, V), the pretrained model
e = chars.index('e')

@torch.no_grad()
def write(logits, B, T=20):
    s = torch.zeros(B, 1, dtype=torch.long)
    for _ in range(T): s = torch.cat([s, torch.multinomial(logits[s[:, -1]].softmax(-1), 1)], 1)
    return s

logprob = lambda logits, s: logits.log_softmax(-1)[s[:, :-1], s[:, 1:]].sum(-1)
count = lambda s: (s == e).sum(1)

a, b = write(ref, 4000), write(ref, 4000)
differ = count(a) != count(b); a, b = a[differ], b[differ]
better = (count(a) < count(b))[:, None]
good, bad = torch.where(better, a, b), torch.where(better, b, a)
print(len(good), 'labelled pairs')

def report(name, z):
    s = write(z, 3000)
    kl = (logprob(z, s) - logprob(ref, s)).mean()
    moved = [(logprob(z, t) - logprob(ref, t)).mean().item() for t in (good, bad)]
    print(f'{name:9s}  e per text {count(s).float().mean():.2f}   KL {kl:4.1f}   log p of chosen {moved[0]:+6.1f}, of rejected {moved[1]:+6.1f}')
report('reference', ref)
for beta in (0.1, 0.5, 2.0):
    z = ref.clone().requires_grad_(True); opt = torch.optim.Adam([z], lr=0.03)
    for _ in range(250):
        i = torch.randint(len(good), (256,)); w, l = good[i], bad[i]
        margin = beta * ((logprob(z, w) - logprob(ref, w)) - (logprob(z, l) - logprob(ref, l)))
        loss = -F.logsigmoid(margin).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    report(f'beta {beta}', z.detach())
    print('          ', ''.join(chars[k] for k in write(z.detach(), 1, 50)[0]))

--- predict
q: Even the *chosen* texts became less likely under the tuned model. How can the loss fall all the same?
- [ ] There is a sign error in the code :: Then the letter `e` would become more frequent. | sign
- [x] The loss sees only the difference, and the rejected texts fell much further :: Yes. Where does the probability go? To texts that are in neither group. This is a known weakness of DPO: what replaces the rejected answers is not controlled by the data.
- [ ] The probabilities no longer add up to 1 :: The softmax guarantees that they do. | math

--- reflect
q: The paper finds DPO as good as or better than PPO on summaries and dialogue, and calls it robust. What does your experiment support, and what is missing?
model: It supports the mechanism: the preference is learned without a reward model, and the parameter beta trades preference against distance from the reference. It says nothing about the comparison with PPO, because I did not run one. My preference is noise-free and simple, my model has 700 weights, and the pairs come from the reference itself, which is the ideal case. Real pairs often come from other models.

--- predict
q: You want to know quickly whether a DPO run on a real model is healthy. Which numbers do you log?
- [ ] The loss only :: It falls in healthy and in degenerate runs alike. | concept
- [x] Loss, accuracy on held-out pairs, log-probability of chosen *and* rejected, and answer length :: Yes. The two log-probabilities expose the effect you have just seen, and length exposes the most common shortcut.
- [ ] The perplexity of the reference :: The reference is frozen, so this number never changes. | concept

--- reflect
q: Suggest one change to the loss that addresses the falling probability of chosen answers, and say how you would test it.
model: Add a small ordinary likelihood term on the chosen answers, so that the loss is DPO plus lambda times the negative log-probability of the winner. Test it in the setting above for lambda of 0, 0.01, 0.1 with five seeds, and plot the number of e against the KL from the reference. The change is good if it reaches the same number of e at a smaller KL.

=== paper paper-switch
title: Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity
authors: Fedus, Zoph and Shazeer
year: 2021
url: https://arxiv.org/abs/2101.03961
teaches: gate.llm
minutes: 45
hook: Mixtures of experts existed for years and were considered fragile. This paper makes them simpler, and by this makes them work.

--- predict
q: First pass. Earlier work sent each token to at least two experts, since the router was thought to need a comparison to learn. This paper uses one. What do you want to see before you believe it?
- [ ] That one expert has fewer FLOPs than two :: Trivially true. It does not show that the router still learns. | concept
- [x] An equal or lower loss at equal FLOPs, and an explanation of how a single choice can give the router a gradient :: Yes. The answer is that the output is multiplied by the router's probability.
- [ ] That a trillion parameters fit into memory :: Impressive engineering, but not evidence for the design. | concept

--- text
**Contribution in one line.** Route each token to exactly one expert, keep the load even with a simple loss, and train sparse models as large as a trillion weights stably.

**Known before:** sparsely gated mixtures (Shazeer, 2017) and GShard (2020), with top-2 routing.

**New here:** top-1 routing, a study of capacity, lower-variance initialisation, and 32-bit arithmetic for the router only.

--- text
Three formulas carry the method. With router probabilities $p(x) = \mathrm{softmax}(W_r x)$:

$$y = p_e(x)\,\mathrm{FFN}_e(x), \quad e = \mathrm{argmax}\ p(x)$$

$$\mathrm{capacity} = \frac{\text{tokens per batch}}{E}\cdot \text{factor}$$

$$L_{aux} = \alpha\, E \sum_e f_e P_e$$

$f_e$ is the share of tokens sent to expert $e$, $P_e$ its mean probability, and $\alpha = 0.01$.

--- number
q: A batch has 4096 tokens, 64 experts, and a capacity factor of 1.25. How many tokens does one expert accept?
answer: 80
why: $4096/64 = 64$, times 1.25 is 80. Token number 81 is dropped: it skips the expert and passes on the residual path.

--- predict
q: Why have a capacity at all, instead of letting each expert take what it gets?
- [ ] To save parameters :: The capacity does not touch the weights. | concept
- [x] Every expert lives on another device and needs tensors of a fixed size :: Yes. The compiled program reserves the slots in advance, and all devices wait for the fullest expert. Capacity limits that wait.
- [ ] To regularise the model :: Dropping tokens may act a little like noise, but that is not why it is there. | concept

--- problem switch-capacity

--- text
**Reproduce two claims in miniature.** Eight kinds of token each follow their own linear rule, and there are eight experts.

First claim: without the balancing loss, experts starve. Second: a tight capacity is harmless only when the load is even. We cross both settings. Predict the worst of the four cells.

--- code title="Balance and capacity, crossed"
import torch, torch.nn as nn, torch.nn.functional as F, lab
E, C, N = 8, 16, 2048

def layer(x, router, experts, factor):
    P = (x @ router).softmax(-1); p, e = P.max(-1)
    one = F.one_hot(e, E).float()
    arrival = (one.cumsum(0) * one).sum(-1)                         # place in the queue of the chosen expert
    keep = (arrival <= factor * len(x) / E).float()
    y = (p * keep)[:, None] * torch.einsum('nc,ecd,ne->nd', x, experts, one)
    return y, E * (one.mean(0) * P.mean(0)).sum(), 1 - keep.mean(), one.mean(0)

def run(coef, factor, seed):
    torch.manual_seed(seed)
    kind = torch.randint(8, (N,))
    x = 2 * torch.randn(8, C)[kind] + torch.randn(N, C)
    y = torch.einsum('nc,ncd->nd', x, (torch.randn(8, C, C) / C ** .5)[kind])
    router = nn.Parameter(.01 * torch.randn(C, E)); experts = nn.Parameter(.1 * torch.randn(E, C, C))
    opt = torch.optim.Adam([router, experts], lr=1e-2)
    for _ in range(250):
        i = torch.randint(N, (256,))
        out, aux, _, _ = layer(x[i], router, experts, factor)
        loss = F.mse_loss(out, y[i]) + coef * aux
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): out, _, dropped, share = layer(x, router, experts, factor)
    return F.mse_loss(out, y).item() / y.var().item(), dropped.item(), (share < .01).sum().item()

for coef in (0.0, 1.0):
    for factor in (1.25, 4.0):
        r = torch.tensor([run(coef, factor, s) for s in range(2)]).mean(0)
        print(f'balancing {coef}  capacity factor {factor}:  error {r[0]:.3f}   dropped {r[1]:4.0%}   idle experts {r[2]:.1f}')

--- predict
q: You used $\alpha = 1$, the paper 0.01. Is one of the two wrong?
- [ ] The paper's value is too small to matter :: It works for them, at their scale of loss and over many steps. | concept
- [x] No. The right value depends on the size and scale of the main loss :: Yes. My squared error starts near 10 and has large gradients, a language model's loss is a few nats. A coefficient does not transfer between different losses.
- [ ] Mine is too large, the main loss is ignored :: The error is lowest with it, so the main task is clearly being learned. | concept

--- reflect
q: What does your table confirm, and which claim of the paper can it not reach?
model: It confirms that the balancing loss keeps all experts in use and that a tight capacity throws tokens away when the load is uneven. It cannot say whether sparse models beat dense ones at equal FLOPs, which is the main claim, since I have no dense baseline and my data were built to have eight kinds. A fair test needs a dense net with the same active width, on real text.

--- problem moe-layer

--- reflect
q: One idea to test: the paper's loss pushes towards an equal load. When could an equal load be harmful?
model: When the kinds of token are not equally frequent. A rare language may deserve its own expert although it has 1% of the tokens. The loss then forces unrelated tokens into that expert. Test: make one of the eight kinds ten times rarer and compare its error for several coefficients. If the error of the rare kind rises with the coefficient, balance has a price.

=== paper paper-speculative
title: Fast Inference from Transformers via Speculative Decoding
authors: Leviathan, Kalman and Matias
year: 2022
url: https://arxiv.org/abs/2211.17192
teaches: sample.infer
minutes: 50
hook: A small model writes, a large one checks. The surprise is that the output is not "almost as good": it has exactly the distribution of the large model.

--- predict
q: First pass. The method promises faster decoding of an existing model without retraining and without any change of its outputs. Which claim would you attack first?
- [x] "Without any change" :: Good instinct. Most speed-ups trade quality. So look for a proof, not for a benchmark. The paper has one, and you will check it.
- [ ] "Faster" :: It needs measurements, but doing several tokens per pass makes it plausible. | concept
- [ ] "Without retraining" :: Easy to believe: only the sampling loop changes. | concept

--- text
**Contribution in one line.** Let a cheap model draft $\gamma$ tokens, score them in one parallel pass of the expensive model, and accept or replace them by a rule that preserves the target distribution.

**Why it can be faster at all:** decoding is limited by reading weights from memory. One pass over five tokens reads the weights once, just like a pass over one token.

Chen and others at DeepMind published the same idea independently a few months later.

--- text
The rule, with $p$ for the large model and $q$ for the small one. Draft $x\sim q$, then

$$\text{accept with probability } \min\!\Big(1, \frac{p(x)}{q(x)}\Big)$$

Otherwise draw from the residual

$$p'(x) = \frac{\max(0,\ p(x) - q(x))}{\sum_{x'}\max(0,\ p(x') - q(x'))}$$

All vectors have the shape $(\ax{V},)$, one pair per drafted position.

--- number
q: Check the claim by hand. $q = (0.5, 0.5)$ and $p = (0.8, 0.2)$. What is the total probability that token 0 comes out?
answer: 0.8
tol: 0.001
why: Token 0 is drafted with 0.5 and always kept, because $0.8/0.5 > 1$. Token 1 is drafted with 0.5 and rejected with $1 - 0.4 = 0.6$. The residual is $(0.3, 0)$, so the replacement is always token 0. In total $0.5 + 0.5\cdot 0.6 = 0.8 = p_0$.

--- problem speculative-accept

--- predict
q: The paper calls the acceptance rate $\alpha = \sum_x \min(p(x), q(x))$. Which draft model is best?
- [ ] The one with the lowest loss on real text :: Often similar, but not the criterion. A better writer that disagrees with the target gets rejected. | concept
- [x] The one that agrees most with the target, per unit of cost :: Yes. Even a table of letter pairs can be useful if it is nearly free.
- [ ] The largest that fits into memory :: Its cost counts in every round, $\gamma$ times. | concept

--- number
q: With acceptance $\alpha$, $\gamma$ drafts and a draft step that costs $c$ of a target pass, the speed-up is $\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}$. Compute it for $\alpha = 0.8$, $\gamma = 4$, $c = 0.1$.
answer: 2.40
tol: 0.02
why: $3.36$ tokens per round at a cost of $1.4$ passes. The paper measures speed-ups of 2 to 3 times for an 11-billion-weight T5 model.

--- problem speculative-step

--- text
**Reproduce the claims in miniature.** The large model is a smoothed table of letter triples, and the drafts are tables of single letters and of letter pairs.

Part one measures tokens per round against the formula. Part two is the ablation: replace the residual by the obvious choice $p$, and measure how far the output drifts from the target.

--- code title="Tokens per pass, and the price of a shortcut"
import torch, lab
torch.manual_seed(0)
text = lab.text(); chars = sorted(set(text)); V = len(chars)
d = torch.tensor([chars.index(c) for c in text])
c1 = torch.bincount(d, minlength=V).float() + 1
c2 = torch.bincount(d[:-1] * V + d[1:], minlength=V * V).view(V, V).float()
c3 = torch.bincount((d[:-2] * V + d[1:-1]) * V + d[2:], minlength=V ** 3).view(V * V, V).float()
single = (c1 / c1.sum()).expand(V * V, V)
pairs = ((c2 + 3 * single[:V]) / (c2.sum(1, keepdim=True) + 3)).repeat(V, 1)
target = (c3 + 3 * pairs) / (c3.sum(1, keepdim=True) + 3)            # row: the last two characters

def run(draft, K, n=1200):
    s, rounds, kept, tried = d[:2].tolist(), 0, 0, 0
    while len(s) < n:
        g, t = list(s), len(s)
        for _ in range(K):
            g.append(int(torch.multinomial(draft[g[-2] * V + g[-1]], 1)))
        rounds += 1                                                   # one parallel pass of the target
        for i in range(K + 1):
            row = g[t + i - 2] * V + g[t + i - 1]
            p, q = target[row], draft[row]
            if i == K: s.append(int(torch.multinomial(p, 1))); break  # all kept: one free token
            x = g[t + i]; tried += 1
            if torch.rand(1) * q[x] < p[x]: s.append(x); kept += 1
            else: s.append(int(torch.multinomial((p - q).clamp_min(0), 1))); break
    return (len(s) - 2) / rounds, kept / tried

for name, draft in (('single letters', single), ('letter pairs', pairs)):
    for K in (1, 4, 8):
        got, a = run(draft, K)
        print(f'{name:14s} K={K}  accepted {a:.2f}  tokens per pass {got:.2f}  formula {(1 - a ** (K + 1)) / (1 - a):.2f}')

rows = d[:-1][:5000] * V + d[1:][:5000]                               # contexts as they occur in the text
p, q = target[rows], pairs[rows]
keep = torch.min(p, q); reject = 1 - keep.sum(1, keepdim=True)
rest = (p - q).clamp_min(0); rest = rest / rest.sum(1, keepdim=True).clamp_min(1e-9)
drift = lambda out: 0.5 * (out - p).abs().sum(1).mean().item()
print(f'distance from the target:  residual {drift(keep + reject * rest):.4f}   shortcut p {drift(keep + reject * p):.4f}   draft alone {drift(q):.4f}')

--- predict
q: The shortcut "replace by a sample from $p$" gives fluent text. Why is it still wrong?
- [ ] It is slower :: The speed is the same. Only the replacement differs. | perf
- [x] Tokens the draft likes get two chances, once as a draft and once as a replacement :: Yes. They come out too often. Nobody notices by reading, and benchmark scores shift slightly. Only a test of the *distribution* finds it.
- [ ] It can produce tokens with probability zero :: Both $p$ and the kept drafts exclude those. | math

--- reflect
q: Your measured tokens per pass agree with the formula, yet on a real server the gain is often smaller. Name three reasons.
model: The formula assumes that acceptance is independent of position, while real texts have easy and hard stretches. The draft model takes time and memory, and its cache must be kept in step. And a large batch already keeps the arithmetic units busy, so checking extra tokens is no longer nearly free. My experiment counts passes and not seconds, so it shows none of these.

--- reflect
q: Suggest an improvement that you could test with the code above.
model: Choose K during the run. After a rejection draft fewer tokens, after a full acceptance more. Compare tokens per pass and wasted drafts with every fixed K, over several seeds and texts. It should help when easy and hard passages alternate, and it leaves the output distribution unchanged, because the rule for each token stays the same as long as K does not depend on tokens not yet checked.
