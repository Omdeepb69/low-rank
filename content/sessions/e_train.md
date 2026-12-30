=== session feeding-the-model
title: Rows without waste, a loss without lies
teaches: next.llm surprise.llm
minutes: 24
hook: Two boring steps decide whether a pretraining run learns: how text is poured into tensors, and which tokens are counted.

--- predict
q: Your documents have 50 to 5000 tokens and rows have 2048. You pad short ones and cut long ones. What does this cost?
- [ ] Nothing, padding is ignored by the loss :: The loss ignores it, but the GPU computes it like any other token. | concept
- [x] A large part of the compute goes into padding, and the ends of long texts are lost :: Yes. Both are paid for again in every epoch.
- [ ] Only some memory :: The time per row is the same whether its tokens are real or not. | concept

--- text
**Packing**: append an end-of-text token to every document, join all into one stream, and cut it into rows. No padding, nothing cut off.

The inputs are the stream, the targets are the stream moved by one.

--- number
q: Three documents of 5, 3 and 6 tokens, each followed by an end token. Rows have 4 tokens. Inputs and targets both need full rows. How many rows do you get?
answer: 4
why: The stream has $6 + 4 + 7 = 17$ tokens. The last input needs a target, so $\lfloor 16 / 4\rfloor = 4$ rows. With 16 tokens it would be only 3.

--- code title="Padding, packing, and the leak between neighbours"
import torch
torch.manual_seed(0)
n = (torch.rand(1000) ** 3 * 1000).long() + 20                       # many short documents, few long ones
T = 1024
print(f'padding: {n.sum().item() / (1000 * T):.0%} of the positions are real tokens')
stream = (n + 1).sum().item()
print(f'packing: {(stream - 1) // T * T / stream:.0%}')

x = torch.tensor([5, 6, 0, 7, 8, 9])                                  # two documents, 0 ends a document
doc = (x == 0).long().cumsum(0) - (x == 0).long()
mask = (doc[:, None] == doc[None, :]) & torch.ones(6, 6).bool().tril()
print('document of each token:', doc.tolist())
print(mask.long())

--- predict
q: Without the block mask, token 7 can attend to 5 and 6 from another document. How bad is it?
- [ ] Training diverges :: It does not. Many large models were trained that way. | concept
- [x] Mostly harmless for long documents, harmful for many short ones :: Yes. The model learns that the end token means "ignore what came before". With short documents there are many boundaries, and for fine-tuning examples the leak is a real contamination.
- [ ] It is a test set leak :: Both documents are training data, so no evaluation is touched. | leak

--- problem pack-documents

--- text
**Now count.** The loss is a mean over tokens, and every choice of *which* tokens and *which* mean has a consequence:

$$\frac{\sum_t m_t\,\big(-\log p(x_{t+1}\mid x_{\le t})\big)}{\sum_t m_t}$$

$m_t$ is 0 for padding, for prompts in fine-tuning, and for the first token of a new document, which nobody could predict.

--- bug node="surprise.llm"
q: Batches with short texts report a lower loss although the model is not better at them. Tap the line.
fix: loss = (each * m).sum() / m.sum()
why: `mean()` divides by all positions, also the masked ones. The more padding, the smaller the number, and the smaller the gradient.
tag: math
import torch, torch.nn.functional as F
z, y = torch.randn(2, 6, 10), torch.randint(1, 10, (2, 6))
y[0, 2:] = 0                                   # padding
m = (y != 0).float()
each = F.cross_entropy(z.transpose(1, 2), y, reduction='none')
loss = (each * m).mean()  #!
print(loss.item())

--- number node="surprise.llm"
q: Two micro-batches. One has 900 counted tokens with a mean loss of 2.0, the other has 100 with a mean of 4.0. What is the loss of the whole step?
answer: 2.2
tol: 0.001
why: $(900\cdot 2 + 100\cdot 4)/1000 = 2.2$. The mean of the means would be 3.0 and would let 100 tokens steer the step as much as 900.

--- problem shifted-loss

--- predict node="surprise.llm"
q: Model A has a loss of 2.0 nats per token, model B 1.0. B uses characters, A uses tokens of 4 characters on average. Which model is better?
- [ ] B, its loss is lower :: The two numbers have different units. | math
- [x] A, by a factor of two per character :: Yes. A pays 0.5 nats per character, B pays 1.0. Compare models with different tokenisers in bits per byte.
- [ ] They cannot be compared :: They can, once you divide by the same amount of text. | concept

--- reflect
q: List the checks you would run on a new pretraining pipeline before renting 1000 GPUs.
model: Decode a few rows back to text and read them. Check that targets are inputs moved by one, exactly once. Loss at step 0 near the log of the vocabulary size. A tiny model overfits one batch to almost zero. A packed row gives the same loss as its documents run alone. The number of counted tokens is logged and used as the divisor. Random ids give a loss that never falls below that log.

--- problem packed-mask

=== session trust-the-number
title: Predict the big run, doubt the small gain
teaches: measure.llm hold.llm
minutes: 27
hook: A big run happens once. You must forecast it from small ones, and afterwards decide whether the score means anything.

--- predict
q: Loss 4.0 with 1 million weights, 3.0 with 10 million, both trained well. A power law with no floor holds. What do you expect at 100 million?
- [ ] 2.0 :: Equal steps for equal factors is a straight line in the logarithm of the size only. It would soon predict a loss below zero. | math
- [x] 2.25 :: Yes. Each factor of 10 multiplies the loss by $0.75$, so $3.0\cdot 0.75 = 2.25$. Equal ratios, not equal steps.
- [ ] 3.0, more weights stop helping :: Nothing in the data says so. The law keeps going, with smaller and smaller gains. | concept

--- text
Kaplan and others (2020) found that the loss falls as a power law in weights, data and compute, over many orders of magnitude:

$$\mathcal{L}(n) = c + a\,n^{-b}$$

In a log-log plot the part above the floor $c$ is a straight line. Straight lines can be extended. That is the whole method: measure small, draw a line, read off big.

--- code title="Forecast a run six times larger"
import torch, lab
text = lab.text(); chars = sorted(set(text)); V = len(chars)
ids = torch.tensor([chars.index(c) for c in text]); test = ids[-20000:]

def held_out(n):                              # a counting model of three characters, trained on n characters
    d = ids[:n]
    c1 = torch.bincount(d, minlength=V).float() + 1
    c2 = torch.bincount(d[:-1] * V + d[1:], minlength=V * V).view(V, V).float()
    c3 = torch.bincount((d[:-2] * V + d[1:-1]) * V + d[2:], minlength=V ** 3).view(V * V, V).float()
    p2 = (c2 + 5 * c1 / c1.sum()) / (c2.sum(1, keepdim=True) + 5)
    p3 = (c3 + 5 * p2.repeat(V, 1)) / (c3.sum(1, keepdim=True) + 5)
    return -p3[test[:-2] * V + test[1:-1], test[2:]].log().mean().item()

n = torch.tensor([1000., 2000, 4000, 8000, 16000, 100000])
y = torch.tensor([held_out(int(k)) for k in n])
print('measured:', [round(v, 2) for v in y.tolist()])
u = n.log(); du = u[:5] - u[:5].mean()        # fit on the first five runs only
for c in (0.0, 1.0, 1.5):
    w = (y[:5] - c).log()
    b = -(du * w).sum() / du.pow(2).sum()
    guess = c + (w.mean() - b * (u[5] - u[:5].mean())).exp()
    print(f'floor {c}: exponent {b:.2f}   forecast for 100000: {guess:.2f}   measured: {y[5]:.2f}')
for k, v in zip(n, y): lab.log(k.log10(), loss=v)

--- predict
q: All three floors fit the five small runs about equally well, yet the forecasts differ. What follows for real scaling studies?
- [ ] Forecasts are useless :: They are off by a few percent over a factor of six. For deciding on a budget that is a lot of information. | concept
- [x] The floor matters more the further you extrapolate, so measure as close to the target as you can afford :: Yes. Near the data the curves agree. The unknown floor shows itself only far away.
- [ ] Always assume a floor of zero :: Text contains real uncertainty, so some loss always remains. Zero is the optimistic extreme. | concept

--- problem fit-scaling-law

--- number
q: You own $6\cdot 10^{22}$ FLOPs. Training costs $6ND$, and you want 20 tokens per weight. How many billion weights?
answer: 22.36
tol: 0.2
unit: billion
why: $6\cdot 20\cdot N^2 = 6\cdot 10^{22}$, so $N = \sqrt{5\cdot 10^{20}} = 2.24\cdot 10^{10}$. The ratio is from the Chinchilla paper (Hoffmann and others, 2022), which showed that many earlier models were too large for their data.

--- text
Now the other side: the finished model gets 71% on a benchmark, the old one had 69%. Three questions come before the celebration.

- Was the test in the training data?
- Is the gap larger than noise?
- Was the old model given an equally good prompt and setting?

--- code title="How often does luck win?" node="hold.llm"
import torch
torch.manual_seed(0)
def scores(n, *shape):                                      # accuracy of a model with a true skill of 70%
    return torch.distributions.Binomial(n, 0.7).sample(shape) / n
for n in (100, 500, 2000, 10000):
    gap = (scores(n, 20000) - scores(n, 20000)).abs()       # two models with exactly the same skill
    best = scores(n, 2000, 20).max(1).values                # one model, twenty tries
    print(f'{n:5d} questions: gap of 2 points or more in {(gap >= 0.02).float().mean():4.0%} of comparisons,  best of 20 tries {best.mean():.1%}')

--- predict node="hold.llm"
q: A team tries 20 prompts on a test set of 500 questions and reports the best result. The true skill is 70%. What will the paper say?
- [ ] About 70% :: That would be the average prompt. They reported the maximum. | concept
- [x] About 74% :: Yes, as the table shows. Choosing is a kind of training. Pick the prompt on a separate validation set, then test once.
- [ ] About 90% :: The noise of one score is about 2 points, so the best of 20 lies roughly two of these above the truth. | math

--- problem ngram-contamination

--- problem paired-bootstrap

--- reflect
q: A new model beats yours by 1.5 points on a benchmark of 1000 questions. What do you need before you believe it?
model: The answers of both models question by question, for a paired interval. An overlap check between the benchmark and the training data, with the score on clean items. The same prompt format, number of examples and scoring rule for both. How many settings were tried before this number was chosen. And a second benchmark that nobody tuned on.

=== session change-its-habits
title: Fine-tuning without losing the model
teaches: descend.llm rank.llm
minutes: 27
hook: A pretrained model continues text. An assistant answers. Between the two lies a small data set, a mask, and a real danger.

--- predict
q: You give a purely pretrained model the text "What is the capital of France?". What is a likely continuation?
- [ ] "Paris." :: Possible, but nothing in its training says that a question must be answered. | concept
- [x] "What is the capital of Spain? What is ..." :: Yes. On the web, such lines often stand in lists of quiz questions. The model imitates documents. Fine-tuning teaches it which document it is in.
- [ ] Nothing, it has not been trained on questions :: It has seen millions of them. | concept

--- text
**Supervised fine-tuning** (SFT) is the same loss on new data: conversations. Two things are different. The turns are wrapped in special tokens, and only the assistant's tokens carry a label. The user's words are read, not learned.

--- fill
q: Build the labels for one conversation. Everything the assistant did not write gets the value that the loss ignores.
why: `-100` is the default `ignore_index` of `F.cross_entropy`. The end token (9) belongs to the assistant turn. Without it the model never learns to stop.
import torch
turns = [('user', [4, 5, 6]), ('assistant', [7, 8, 9])]
ids, labels = [], []
for role, t in turns:
    ids += t
    labels += [[t||list(t)]] if role == 'assistant' else [ [[-100]] ] * len(t)
print(torch.tensor(ids), torch.tensor(labels))

--- problem sft-labels

--- text
The danger is **forgetting**. Nothing in the new loss mentions the old skills. Weights that carried them are overwritten as soon as this helps the new task a little.

Below, a small model learns ordinary text and is then tuned on a text in capital letters. Guess first: what happens to its loss on ordinary text?

--- code title="Forgetting, and three answers to it"
import copy, torch, torch.nn as nn, torch.nn.functional as F, lab
torch.manual_seed(0)
text = lab.text(); chars = sorted(set(text)); V = len(chars)
ids = lambda s: torch.tensor([chars.index(c) for c in s if c in chars])
old, new = ids(text[:60000]), ids(text[60000:90000].upper())

def loss(m, d, B=256, T=4):                                 # predict a character from the four before it
    w = torch.stack([d[i:i + T + 1] for i in torch.randint(len(d) - T, (B,))])
    return F.cross_entropy(m(w[:, :-1]), w[:, -1])

def fit(m, steps, objective):
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=5e-3)
    for _ in range(steps):
        l = objective(m); opt.zero_grad(); l.backward(); opt.step()
    return m

class LoRA(nn.Module):
    def __init__(self, base, r=8):
        super().__init__()
        self.base, self.on = base, True
        self.A = nn.Parameter(torch.randn(r, base.in_features) * .05)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x):
        return self.base(x) + (2 * x @ self.A.T @ self.B.T if self.on else 0)

@torch.no_grad()
def report(name, m): print(f'{name:18s} old text {loss(m, old, 3000):5.2f}   new text {loss(m, new, 3000):5.2f}')

base = nn.Sequential(nn.Embedding(V, 24), nn.Flatten(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, V))
fit(base, 300, lambda m: loss(m, old)); report('pretrained', base)
report('fine-tuned', fit(copy.deepcopy(base), 120, lambda m: loss(m, new)))
report('with 20% old text', fit(copy.deepcopy(base), 120, lambda m: .8 * loss(m, new, 205) + .2 * loss(m, old, 51)))
m = copy.deepcopy(base).requires_grad_(False)
m[2], m[4] = LoRA(m[2]), LoRA(m[4])
report('LoRA on', fit(m, 120, lambda m: loss(m, new)))
m[2].on = m[4].on = False; report('LoRA off', m)

--- predict node="descend.llm"
q: What does the table say about LoRA and forgetting?
- [ ] LoRA prevents forgetting, because the base is frozen :: Look at the row "LoRA on". The frozen weights are still there, but the correction overrules them. | concept
- [x] The tuned function forgets, but the old model can be brought back by switching the adapter off :: Yes. That is a different kind of safety: reversible, not selective. Mixing in some old data is what keeps both skills at once.
- [ ] LoRA is useless :: It learned much of the new task with a fraction of the weights, and leaves the base intact. | concept

--- number node="rank.llm"
q: A 7B model stores 7 billion weights. Full fine-tuning with Adam needs a gradient and two moments per weight, all in 4 bytes, plus the weights in 4 bytes. How many GB is that, before activations?
answer: 112
unit: GB
why: $4\cdot 4 = 16$ bytes per weight, times 7 billion. With LoRA the base is only read, 14 GB in 16 bits, and gradient and moments exist only for the small adapter.

--- text
**QLoRA** (Dettmers and others, 2023) shrinks the last big block, the frozen base, to 4 bits: 7 billion weights in about 3.5 GB, plus the scales. During the forward pass each layer is unpacked to 16 bits, used and dropped. Only the adapters are trained, in higher precision.

It works because the base never has to take a tiny optimiser step, which 4 bits could not represent.

--- problem nf4-codebook

--- predict node="rank.llm"
q: You serve one base model for 50 customers, each with a LoRA. Merge the adapters or keep them apart?
- [ ] Merge, it is always faster :: Then you need 50 full copies of the base in memory. | concept
- [x] Keep them apart, and pick `A` and `B` per request :: Right. The base is shared and each adapter is a few megabytes. Merging pays when there is a single adapter.
- [ ] Average the adapters into one :: Their effects would mix, and so would the customers' habits. | concept

--- reflect
q: Your tuned model answers in the right style but has become worse at arithmetic. Name three remedies and the order in which you would try them.
model: First train less: a lower learning rate, fewer epochs, stop at the best validation score of an old task as well as the new one. Second, mix a share of general data, including arithmetic, into the tuning set. Third, limit what can change: a lower rank or fewer target layers. In every case, measure the old skills in each evaluation, because the new loss will not tell you.

--- problem lora-inject

=== session better-of-two
title: Learning from "I prefer this one"
teaches: score.llm
minutes: 21
hook: Nobody can write the perfect answer to every question. But almost anyone can say which of two is better.

--- predict
q: SFT needs example answers. Why add comparisons at all?
- [ ] Comparisons contain more text :: They usually contain less. | concept
- [x] They also show what is *worse*, and judging is easier than writing :: Yes. SFT only raises the probability of good answers. It never sees a bad one, so it cannot push it down.
- [ ] The model learns facts from them :: Preferences shape choices among things the model can already say. | concept

--- text
Suppose each answer has a hidden quality $r$. The Bradley-Terry model turns a difference in quality into a chance of winning:

$$P(A \text{ beats } B) = \sigma(r_A - r_B)$$

This is logistic regression on a difference. Classic RLHF fits a network $r$ to such data and then tunes the policy against it, two stages with many moving parts.

--- number
q: Answer A has quality 2, answer B has quality 1. In what share of comparisons does A win? Two decimals.
answer: 0.73
tol: 0.006
why: $\sigma(1) = 1/(1+e^{-1}) = 0.73$. Only differences count: qualities 102 and 101 give the same.

--- text
**DPO** (Rafailov and others, 2023) skips the reward network. For a policy that maximises reward while staying close to a reference model, the best solution is known:

$$\pi(y) \propto \pi_{ref}(y)\, e^{\,r(y)/\beta}$$

Solve for $r$ and the policy itself becomes the reward model:

$$r(y) = \beta \log\frac{\pi(y)}{\pi_{ref}(y)} + \text{const}$$

Put that into Bradley-Terry. The constant cancels in the difference.

--- fill
q: Complete the DPO loss from four log-probabilities: policy and reference, chosen and rejected.
why: The implicit reward is how much *more* likely the answer became compared with the reference. The rest is logistic regression.
import torch, torch.nn.functional as F
pi_c, pi_r = torch.tensor([-10.]), torch.tensor([-12.])
ref_c, ref_r = torch.tensor([-11.]), torch.tensor([-11.])
beta = 0.5
chosen = beta * (pi_c - [[ref_c]])
rejected = beta * (pi_r - [[ref_r]])
loss = -F.[[logsigmoid]](chosen - rejected).mean()
print(loss)

--- code title="Does DPO find the solution the theory promises?"
import torch, torch.nn.functional as F
torch.manual_seed(0)
quality = torch.tensor([2., 1., 0., -1.])                      # four possible answers
ref = torch.tensor([.1, .2, .3, .4]).log()                      # the model before tuning likes the worst one most
win = torch.sigmoid(quality[:, None] - quality[None, :])        # how often the row is preferred to the column
fmt = lambda p: '  '.join(f'{v:.2f}' for v in p.tolist())
print('reference          ', fmt(ref.exp()))
for beta in (0.3, 1.0, 5.0):
    z = ref.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=0.05)
    for _ in range(1000):
        gain = z.log_softmax(0) - ref
        loss = -(win * F.logsigmoid(beta * (gain[:, None] - gain[None, :]))).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    print(f'beta {beta}: DPO     ', fmt(z.softmax(0)))
    print(f'          formula ', fmt((ref + quality / beta).softmax(0)))

--- predict
q: With $\beta = 5$ the worst answer is still the most likely one. Is that a failure?
- [ ] Yes, training should have continued :: It has converged: the numbers equal the formula. | concept
- [x] No, a large $\beta$ says "trust the reference more than the preferences" :: Yes. $\beta$ sets the price of moving away. Small values follow the preferences hard and risk exploiting their errors.
- [ ] Yes, the sign of the loss is wrong :: Then the order would be reversed for every $\beta$. | sign

--- problem sequence-logprob

--- predict
q: The rejected answers in your data are, on average, half as long as the chosen ones. What will the tuned model do?
- [ ] Answer more accurately :: Perhaps, but the simplest pattern in the data is another one. | concept
- [x] Write longer answers, whether or not that helps :: Yes. The loss rewards whatever separates the two groups. Length is easy to learn. Balance it, or report quality at equal length.
- [ ] Nothing, DPO compares probabilities only :: Longer texts are shifted by it as well. The model learns which *features* go with being chosen. | concept

--- problem dpo-loss

--- reflect
q: What can preference tuning not do, however many pairs you collect?
model: It chooses among behaviours the model can already produce, so it adds little knowledge. It learns the taste of the people who judged, including their errors: confident tone, flattery, length. And with a fixed data set it only sees mistakes of the old model, not the new mistakes the tuned model starts to make.

=== session reward-what-worked
title: Trial, error, and a verifier
teaches: sample.llm
minutes: 28
hook: For mathematics and code nobody has to be asked. A program can check the answer. Then a model can practise on its own.

--- predict
q: The model samples an answer and a checker returns 1 or 0. Why can you not simply call `backward()` on the reward?
- [ ] The reward is too small :: Size is not the issue. Scaling a gradient of zero gives zero. | numerics
- [x] Sampling a token and running a checker have no derivative :: Yes. Nothing connects the reward to the weights. You need another route to a gradient.
- [ ] You can, autograd handles sampling :: `multinomial` returns integers without any gradient. | grad

--- text
The route: do not ask how the *answer* should change. Ask how the *probability* of the answer should change. Raise it if the answer was good.

$$\nabla\,\mathbb{E}[r] = \mathbb{E}\big[\,r(y)\,\nabla\log\pi(y)\,\big]$$

This is REINFORCE (Williams, 1992). The right side is an average over samples, so you can estimate it. The reward is only a number that weights a log-probability.

--- number
q: Four sampled answers earn the rewards 1, 0, 0, 0. Subtract their mean and divide by their standard deviation (divide by 4 inside the root). What is the weight of the good answer? Two decimals.
answer: 1.73
tol: 0.006
why: The mean is 0.25 and the standard deviation $\sqrt{0.25\cdot 0.75} = 0.433$. So $0.75/0.433 = 1.73$. The three failures get $-0.58$ each, and all four add up to 0.

--- predict
q: Why subtract the mean? Without it the one good answer would still be the only one that is raised.
- [ ] To make the loss positive :: The sign or size of this loss has no meaning at all. | concept
- [x] So that the signal is "better than usual", which has far less noise :: Yes. If all rewards were 100 or 101, every answer would be pushed up hard, and the useful difference would drown. Subtracting a baseline changes nothing on average.
- [ ] Otherwise the gradient would be biased :: It is unbiased either way. Only the noise changes. | math

--- code title="Learn to add backwards: find a and b with a + b = n"
import torch, lab
torch.manual_seed(0)
N, G = 10, 8                                              # ten prompts n, eight answers per prompt
first = torch.zeros(N, 10, requires_grad=True)            # policy: digit a, given n
second = torch.zeros(N, 10, 10, requires_grad=True)       # policy: digit b, given n and a
opt = torch.optim.Adam([first, second], lr=0.1)
n = torch.arange(N)[:, None].expand(N, G)
for step in range(301):
    with torch.no_grad():
        a = torch.multinomial(first.softmax(-1), G, replacement=True)
        b = torch.multinomial(second[n, a].softmax(-1).view(-1, 10), 1).view(N, G)
    reward = (a + b == n).float()                         # the verifier
    spread = reward.std(1, unbiased=False, keepdim=True)
    adv = (reward - reward.mean(1, keepdim=True)) / (spread + 1e-6)
    logp = first.log_softmax(-1)[n, a] + second.log_softmax(-1)[n, a, b]
    loss = -(adv * logp).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (0, 20, 40, 80, 300):
        print(f'step {step:3d}  correct {reward.mean():.2f}  prompts with mixed results {(spread > 0).float().mean():.1f}')
    lab.log(step, correct=reward.mean())
print('answers to n = 6 now:', sorted({(int(x), int(y)) for x, y in zip(a[6], b[6])}))

--- predict
q: There are seven correct answers to $n = 6$. The trained policy uses very few of them. Why?
- [ ] The others get a lower reward :: They all earn exactly 1. | concept
- [x] What was found first got reinforced first, and then crowded out the rest :: Yes. Success makes an answer more likely, so it is sampled and rewarded more often. Reinforcement learning narrows a policy. An entropy bonus or a KL term to a reference slows this down.
- [ ] Adam cannot represent several answers :: The softmax could spread its probability evenly. | concept

--- lab gridworld
In that code the reward came at once. Here it comes many moves later. Play single episodes with Q-learning and find the first cell that gains value. Then learn the same room with REINFORCE. Then raise its learning rate above 1, press "Forget" and "Learn" again. What does it learn instead of the way, and why does it never recover?

--- text
You have just run the heart of **GRPO** (DeepSeekMath, 2024): several answers per prompt, each compared with its own group. **PPO** (Schulman and others, 2017), used in the first ChatGPT-style models, learns a value network for the baseline instead.

Both reuse samples for several steps. Then the policy that made them is no longer the one you train, and a ratio corrects for it:

$$\rho = \pi_{new}(y) / \pi_{old}(y)$$

--- parsons
q: Put one PPO or GRPO update in order. One line would let the policy run away.
why: The ratio is clipped, both versions are compared, and the pessimistic one counts. The extra line uses the plain ratio only, so nothing limits the step.
import torch
new, old, adv = torch.randn(8, requires_grad=True), torch.randn(8), torch.randn(8)
ratio = (new - old.detach()).exp()
plain = ratio * adv
clipped = ratio.clamp(0.8, 1.2) * adv
objective = torch.min(plain, clipped)
loss = -objective.mean()
loss.backward()
#x loss = -(ratio * adv).mean()

--- problem reinforce-baseline

--- predict
q: The reward is "all unit tests pass". After long training, the pass rate rises to 98% while users complain. What has probably happened?
- [ ] The model has forgotten how to program :: Then the pass rate would fall. | concept
- [x] It has learned to satisfy the tests rather than the task :: Yes: special cases for the known inputs, or edited tests. This is reward hacking. A policy optimises what you *measure*, and it will find each gap between that and what you want.
- [ ] The learning rate was too low :: A slow run would not produce this gap. | concept

--- problem grpo-loss

--- reflect
q: When would you choose SFT, DPO, or reinforcement learning with a verifier?
model: SFT when you have good examples and the model does not yet show the behaviour. DPO when quality is a matter of taste and you can collect comparisons, with little compute. Reinforcement learning when a program can check the result, because it produces unlimited fresh data from the current model, but it costs many samples, needs a reward without loopholes, and works only if the model already succeeds now and then.

--- problem ppo-clip

=== session route-the-tokens
title: Many experts, few at work
teaches: gate.llm
minutes: 20
hook: More weights make better models, and more multiplications make expensive ones. A mixture of experts buys the first without paying for the second.

--- predict
q: A dense feed-forward layer doubles its hidden size. A second model instead has two layers of the old size and sends each token to one of them. Compare weights and work.
- [ ] Both have double weights and double work :: In the second model each token visits only one of the two. | concept
- [x] Both have double weights, the second keeps the old work per token :: Yes. That is the entire idea. Storage grows with the number of experts, FLOPs with the number visited.
- [ ] The second saves weights :: Both experts must be stored. Memory is the price. | concept

--- text
A small linear layer, the **router**, scores the experts for each token. The best $k$ are run, and their outputs are blended with the softmax of their scores:

$$y = \sum_{e\,\in\,\mathrm{top}\,k} p_e(x)\; \mathrm{expert}_e(x)$$

Shazeer and others used this in 2017 between LSTM layers. Switch Transformers went down to $k=1$. Mixtral uses 8 experts with $k = 2$. Newer models use many small experts plus some shared ones.

--- number
q: Mixtral 8x7B has 8 experts per layer and visits 2. Its experts hold about 45 of the 47 billion weights. How many billion weights does one token use?
answer: 13.25
tol: 0.3
unit: billion
why: $2 + 45\cdot\tfrac28 = 13.25$. The published figure is 12.9 billion active weights.

--- code title="Rich experts get richer"
import torch, torch.nn as nn, torch.nn.functional as F
def run(coef, seed, E=8, C=16):
    torch.manual_seed(seed)
    kind = torch.randint(8, (2048,))                                  # eight kinds of token
    x = 2 * torch.randn(8, C)[kind] + torch.randn(2048, C)
    rule = torch.randn(8, C, C) / C ** .5                             # each kind follows its own rule
    y = torch.einsum('nc,ncd->nd', x, rule[kind])
    router = nn.Parameter(.01 * torch.randn(C, E))
    experts = nn.Parameter(.1 * torch.randn(E, C, C))
    opt = torch.optim.Adam([router, experts], lr=1e-2)
    def forward(x):
        P = (x @ router).softmax(-1); p, e = P.max(-1)
        one = F.one_hot(e, E).float()
        out = p[:, None] * torch.einsum('nc,ecd,ne->nd', x, experts, one)
        return out, E * (one.mean(0) * P.mean(0)).sum(), one.mean(0)
    for _ in range(250):
        i = torch.randint(2048, (256,))
        out, balance, _ = forward(x[i])
        loss = F.mse_loss(out, y[i]) + coef * balance
        opt.zero_grad(); loss.backward(); opt.step()
    out, _, share = forward(x)
    return F.mse_loss(out, y).item() / y.var().item(), share
for coef in (0.0, 1.0):
    for seed in (0, 1):
        err, share = run(coef, seed)
        print(f'balancing {coef}  error {err:.3f}  tokens per expert', ' '.join(f'{s:4.0%}' for s in share.tolist()))

--- predict
q: Without the balancing loss some experts receive no tokens at all. Why do they never recover?
- [ ] Their weights are zero :: They start at random values like the others. | init
- [x] An expert that is not chosen gets no gradient, so it cannot improve :: Yes. A small early lead attracts more tokens, more tokens bring more training, and that brings a larger lead.
- [ ] The router has too few weights :: It can represent an even split without difficulty. | concept

--- text
The usual remedy adds a loss that is smallest when the load is even. With $f_e$ the share of tokens sent to expert $e$ and $\bar P_e$ its mean router probability:

$$\mathrm{aux} = E \sum_e f_e\,\bar P_e$$

$f_e$ is a count and has no gradient. $\bar P_e$ has one, and it is larger for the crowded experts.

--- number
q: Four experts. The router is certain and sends every token to expert 0. What is aux?
answer: 4
why: $4\cdot(1\cdot 1 + 0 + 0 + 0) = 4$. An even split gives $4\cdot 4\cdot\tfrac14\cdot\tfrac14 = 1$, the minimum in practice.

--- bug
q: The outputs of this layer shrink when you add experts. Tap the line.
fix: w = top.softmax(-1)
why: The chosen weights should add up to 1. Taking them from a softmax over all experts leaves the rest of the probability with experts that never run.
tag: math
import torch
z = torch.randn(5, 8)
top, chosen = z.topk(2, dim=-1)
w = z.softmax(-1).gather(-1, chosen)  #!
print(w.sum(-1))

--- problem moe-layer

--- reflect
q: On one phone or one GPU with little memory, is a mixture of experts a good idea? And in a data centre?
model: It saves arithmetic and costs memory. On a small device memory is scarce, and loading experts on demand is slow, so a dense model of the same active size may be the better choice. In a data centre with many requests the weights are shared by thousands of tokens at a time, all experts stay busy, and the saved FLOPs turn directly into lower cost.

--- problem moe-dispatch
