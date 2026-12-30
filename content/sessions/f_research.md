=== session read-for-the-surprise
title: Read a paper like someone who has to build it
teaches: surprise.research shape.research compose.research
minutes: 30
hook: Beginners read a paper from the first word to the last. Experts read it three times, each time with a different question, and often stop after the first.

--- predict
q: You have five minutes for a new paper. What do you look for first?
- [ ] The related work, to understand the background :: Useful later, if you decide to stay. It does not tell you whether to stay. | concept
- [ ] The derivation, because the rest follows from it :: A derivation is only worth checking if its conclusion surprises you. | concept
- [x] The claim that you would have bet against, and the table that is supposed to prove it :: Yes. If nothing in the paper contradicts your expectations, you already know what it teaches. If something does, you know exactly what to examine.

--- text
**Three passes, three questions.**

- *Pass 1, five minutes:* title, abstract, figures, tables. What is the claim, what is new, what would I not have predicted? Most papers end here.
- *Pass 2, half an hour:* the method. Can I write the shape under every symbol? What does the text leave out?
- *Pass 3, hours:* rebuild it in your head or in code. At each design choice ask what would happen without it, and whether the paper shows that.

--- predict
q: The ResNet paper contains a small figure that made the field rethink depth. Plain networks with 56 layers did worse on test data than those with 20. Which additional observation is the surprise?
- [ ] The 56-layer network also needed more time per step :: Everyone would have predicted that. | concept
- [x] It was also worse on the *training* data :: Yes. Worse test error alone would be overfitting, and nobody would be surprised. Worse training error means that the larger network failed at something the smaller one could do. That is an optimisation problem, and it calls for a different cure.
- [ ] It had more parameters :: True, and the reason why you would expect it to fit the training data *better*. | concept

--- problem matched-budget

--- text
**Pass 2 starts with a table.** One row per symbol: name, shape, where it comes from. Do it before you read the explanation. Papers hide axes in three ways:

- the batch is never mentioned,
- vectors are columns in the text and rows in your code,
- one letter means two things, such as $d$ for the model width here and the head width there.

--- shapes node="shape.research"
q: "Additive attention: $e_{ij} = v^{\top}\tanh(W s_i + U h_j)$", with decoder states $s$, encoder states $h$, and an inner size of 32. Trace all pairs at once.
why: The formula has one $i$ and one $j$. Code wants all pairs, so each side gets an axis of size 1 where the other one has its own. The product with $v$ then removes the last axis.
s, h = torch.randn(4, 7, 16), torch.randn(4, 9, 24)
W, U, v = torch.randn(32, 16), torch.randn(32, 24), torch.randn(32)
a = (s @ W.T)[:, :, None, :] -> 4, 7, 1, 32
b = (h @ U.T)[:, None, :, :] -> 4, 1, 9, 32
e = torch.tanh(a + b) @ v -> 4, 7, 9

--- problem annotate-equations

--- number node="compose.research"
q: "Attention Is All You Need", base model: width 512, feed-forward width 2048, 6 encoder and 6 decoder layers, one shared matrix for a vocabulary of about 37 000. Attention has four $\ax{C}\times\ax{C}$ matrices, and a decoder layer has two attentions. Estimate the parameters in millions, without biases and norms.
answer: (37000*512 + 6*(4*512**2 + 2*512*2048) + 6*(8*512**2 + 2*512*2048)) / 1e6
tol: 1.5
unit: million
why: 18.9 for the vocabulary, 18.9 for the encoder, 25.2 for the decoder: 63 million. The paper's table says 65. Close enough to confirm the structure. Without sharing the embeddings you would be nearly 40 million too high, so the count alone settles that question.

--- text
**From paper to module tree.** Write the skeleton before any `forward`:

- Every box in the figure with its own weights becomes a module. Boxes without weights become lines of code.
- Give each module one sentence, its input and output shapes, and a parameter count.
- List what the text does **not** say: initialisation, biases, epsilon, dropout, the order of norm and residual. Look in the appendix, then in the code release, then choose and write down that you chose.

--- code title="The skeleton you can check before training"
import torch, torch.nn as nn, lab
class Attention(nn.Module):                       # (B, T, C), (B, S, C) -> (B, T, C)   4 C^2
    def __init__(self, C):
        super().__init__()
        self.q, self.k, self.v, self.o = [nn.Linear(C, C, bias=False) for _ in range(4)]
    def forward(self, x, y):
        return self.o((self.q(x) @ self.k(y).transpose(1, 2) / x.size(-1) ** .5).softmax(-1) @ self.v(y))
class Decoder(nn.Module):                         # one layer: 8 C^2 + 2 C F, plus three norms
    def __init__(self, C, F):
        super().__init__()
        self.self_att, self.cross_att = Attention(C), Attention(C)
        self.ff = nn.Sequential(nn.Linear(C, F, bias=False), nn.ReLU(), nn.Linear(F, C, bias=False))
        self.n1, self.n2, self.n3 = [nn.LayerNorm(C) for _ in range(3)]
    def forward(self, x, memory):
        x = self.n1(x + self.self_att(x, x))      # the original puts the norm after the sum
        x = self.n2(x + self.cross_att(x, memory))
        return self.n3(x + self.ff(x))
d = Decoder(512, 2048)
lab.model(d, torch.randn(1, 5, 512), torch.randn(1, 9, 512))
print('counted ', sum(p.numel() for p in d.parameters()))
print('expected', 8 * 512 ** 2 + 2 * 512 * 2048 + 3 * 2 * 512)

--- reflect
q: The skeleton above runs, has the right shapes and the right number of parameters. Name one thing that is still wrong, and how a test would find it.
model: The decoder's self-attention has no causal mask. Shapes and counts cannot show that. A property test can: change the last input token and check that earlier outputs stay the same. Every sentence of the method that restricts something, such as "may not attend to later positions", deserves such a test.

--- problem paper-to-modules

--- problem gated-linear-attention

=== session honest-numbers
title: Why your number is not their number
teaches: measure.research hold.research
minutes: 28
hook: You implement a method and it gains 1.5 points. Before you celebrate: how much does your *baseline* gain if you only change the seed?

--- code title="Sixteen small training runs"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); xt, yt = lab.digits('test')
x, xt = x.flatten(1), xt.flatten(1)
def run(seed, act):
    torch.manual_seed(seed)                              # same start, same batches for both methods
    m = nn.Sequential(nn.Linear(64, 32), act(), nn.Linear(32, 10))
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(200):
        i = torch.randint(200, (16,))                    # only 200 training images: a noisy setting
        opt.zero_grad(); F.cross_entropy(m(x[i]), y[i]).backward(); opt.step()
    return 100 * (m(xt).argmax(1) == yt).float().mean().item()
a = torch.tensor([run(s, nn.ReLU) for s in range(8)])
b = torch.tensor([run(s, nn.Tanh) for s in range(8)])
print('relu ', [round(v, 1) for v in a.tolist()])
print('tanh ', [round(v, 1) for v in b.tolist()])
d = b - a
print(f'paired difference {d.mean():.2f} +- {2.365 * d.std() / 8 ** .5:.2f}')
other = (b[None, :] - a[:, None])[~torch.eye(8, dtype=torch.bool)]
print(f'one run each, different seeds: relu looks better in {(other < 0).float().mean():.0%} of cases')

--- predict
q: Suppose you had run each method **once**, with different seeds. What does the last line say about that experiment?
- [ ] One run is enough, because the test set has almost 300 images :: The test set limits one source of noise. The initial weights and the batches are another one, and they moved the score by several points here. | concept
- [x] In about one case in five you would have reported the opposite conclusion :: Yes. And nothing in your table would have warned you.
- [ ] The two methods are equal :: The paired interval says otherwise. The difference is there, but smaller than the noise of a single run. | concept

--- text
Two cheap habits remove most of the noise:

- **Pair** the runs. Use the same seed for the same data order and, where the shapes agree, the same initial weights. Then compare differences.
- Report $\bar d \pm t\, s_d/\sqrt{n}$, not the best run, and say what $n$ is.

A gain that vanishes with an interval around it was never a gain.

--- number
q: The paired differences of a pilot have a standard deviation of 1.0 point. You want to detect a gain of 0.5 points reliably. With $n = (2.8\,s_d/\mathrm{gain})^2$, how many seeds do you need?
answer: 32
tol: 1
why: $(2.8 \cdot 1.0/0.5)^2 = 31.4$. For half the gain you would need four times as many. Often it is cheaper to lower the noise, with a longer average or a larger test set, than to pay for seeds.

--- problem paired-seeds

--- bug
q: This ablation study claims that removing the warmup does not matter. Tap the line that makes the table worthless.
fix: config = dict(base, **change)
why: `config = base` gives the same dictionary a second name. Every change stays in it, so the later rows test several changes at once. Build a fresh copy for each row.
tag: logic
base = dict(lr=1e-3, warmup=100, clip=1.0)
rows = []
for change in ({'clip': 0}, {'warmup': 0}, {'lr': 1e-2}):
    config = base; config.update(change)  #!
    rows.append(config)
print(rows)

--- problem ablation-runner

--- text
Now the other direction: the paper reports 82.0, and your careful implementation gets 80.6. Look for the reason in the order of cost:

- **The measurement.** Same test split, same metric, same preprocessing, best or last checkpoint?
- **The recipe.** Schedule, batch size, warmup, weight decay on which parameters, EMA, number of epochs.
- **The model.** Norm position, epsilon, initialisation, biases, activation variant.
- **Luck.** Their one seed against your one seed.

--- predict node="hold.research"
q: Your reproduction is 1.4 points below the paper. The appendix mentions that test images are resized to 256 and cropped to 224. You resize directly to 224. What now?
- [ ] Ignore it, preprocessing cannot matter this much :: On ImageNet such details move accuracy by about a point. They are among the most common reasons for a gap. | concept
- [x] Fix it first, because it needs no training :: Yes. Evaluate the model you already have in the other way. An answer in minutes beats any retraining.
- [ ] Train with a higher learning rate to make up for it :: Then two things are wrong and cancel out for a while. | concept

--- problem three-deviations

--- reflect
q: After a week the gap is still there: 0.6 points. How do you report it?
model: State the number with its interval over seeds, the exact configuration, and everything that differs from the paper or that the paper leaves open. Say which causes you ruled out and how. A reproduction with a known gap and a list of checked causes is useful to others. A number that was tuned until it matched is not.

=== session states-that-choose
title: A recurrence that chooses what to keep
teaches: gate.research
minutes: 28
hook: Attention remembers everything and pays for it with every new token. State space models keep a fixed amount, so the only question is *what* to keep.

--- text
You know the two ends of the scale. An **RNN** has a small state, but trains slowly, one step after the other. A **transformer** trains in parallel, but its cache grows with every token.

A **state space model** starts from a recurrence without any nonlinearity between the steps:

$$h_t = a\,h_{t-1} + b\,x_t, \qquad y_t = c\,h_t$$

It is linear in $h$. That looks like a weakness, and turns out to be the key to speed.

--- predict
q: With $a = 0.9$ and $b = 0.1$, the state $h_t$ is something you have met before. What?
- [ ] A softmax over the past :: The weights of the past are $0.1\cdot 0.9^{k}$. They depend on the age alone and not on any scores. | concept
- [x] An exponential moving average of the inputs :: Yes, exactly the fading memory from momentum and Adam. The number $a$ decides how long it remembers, about $1/(1-a) = 10$ steps.
- [ ] The last input only :: That would be $a = 0$ and $b = 1$. | concept

--- text
One such average is a poor memory. So the model keeps $N$ of them per channel, each with its own decay, and writes the decay with a **step size**:

$$a = e^{-\Delta\,\lambda}, \qquad b \approx \Delta$$

Large $\Delta$: forget quickly and take in the present. Tiny $\Delta$: $a \approx 1$ and $b \approx 0$, so the state passes by this token untouched.

**Mamba's** step is to compute $\Delta$ from the current token. The memory chooses.

--- code title="Remember one number through 200 distractions"
import torch
torch.manual_seed(0)
T = 200
x = torch.randn(T); x[0] = 5.0                       # the first number matters, the rest is noise
important = torch.zeros(T); important[0] = 1

def run(delta):                                      # one state, decay rate 1
    h, trace = 0.0, []
    for t in range(T):
        a = torch.exp(-delta[t])
        h = a * h + (1 - a) * x[t]
        trace.append(float(h))
    return trace

fixed_fast = run(torch.full((T,), 1.0))
fixed_slow = run(torch.full((T,), 0.01))
selective  = run(important * 8 + (1 - important) * 1e-4)     # what a trained model could learn to output
for name, tr in (('fixed, fast', fixed_fast), ('fixed, slow', fixed_slow), ('selective', selective)):
    print(f'{name:12s} after token 1: {tr[0]:5.2f}    after token {T}: {tr[-1]:5.2f}')

--- reflect
q: Explain the three rows. Why can no fixed $\Delta$ solve this task?
model: The first number has to be written strongly, which needs a large step, and then kept for 199 tokens, which needs a tiny one. A fixed step can do one or the other: the fast one takes in most of the 5 and forgets it within a few tokens, the slow one hardly writes it at all. Only a step that depends on the token can do both. An LSTM does the same with its input and forget gate.

--- problem selective-ssm

--- predict
q: The recurrence runs over time, one step after the other. How can it train in parallel on a GPU?
- [ ] It cannot, SSMs only pay off at inference :: That was the trouble with LSTMs. Here the step from $h_{t-1}$ to $h_t$ is linear. | concept
- [x] Two linear steps in a row are again a linear step, so pairs can be merged in a tree :: Yes. $a_2(a_1h + b_1) + b_2$ has the joint decay $a_2a_1$ and the joint input $a_2b_1 + b_2$. After $\log_2\ax{T}$ rounds of merging, every position has its state.
- [ ] Each position guesses its state, and the guesses are repaired later :: Such iterative methods exist for nonlinear recurrences. A linear one needs no guessing. | concept

--- fill
q: Merge neighbouring steps. `(a1, b1)` acts first, then `(a2, b2)`.
why: Substitute one into the other: $a_2(a_1h + b_1) + b_2 = (a_2a_1)h + (a_2b_1 + b_2)$. If $a_1$ had a tanh around it, no such pair would exist. That is what linearity buys.
def merge(first, second):
    (a1, b1), (a2, b2) = first, second
    return [[a2 * a1||a1 * a2]], [[a2 * b1 + b2||b2 + a2 * b1||b1 * a2 + b2]]
h = 2.0
one = 0.5 * h + 1.0
two = 0.8 * one + 3.0
a, b = merge((0.5, 1.0), (0.8, 3.0))
print(two, a * h + b)

--- problem parallel-scan

--- number
q: A model with 32 layers generates token number 100 000. A transformer layer caches keys and values for 1024 channels each. A Mamba layer keeps $N = 16$ states for each of 2048 channels, and 3 past inputs of these channels for a short convolution. How many times larger is the transformer's memory?
answer: 100000 * 2 * 1024 / (2048 * 16 + 3 * 2048)
tol: 200
why: 204.8 million numbers per layer against about 39 thousand. The second number stays the same for ever. The catch is just as clear: all of the past has to fit into it.

--- compare
| | LSTM | Transformer | Mamba |
|---|---|---|---|
| Training over $\ax{T}$ | sequential | parallel | parallel (scan) |
| Memory per new token | constant | grows with $\ax{T}$ | constant |
| Recall of any earlier token | weak | exact | only if it was kept |

--- reflect
q: Name a task on which you would bet against a pure state space model, and say why.
model: Looking up an exact detail that did not seem important when it was read, for example a phone number from a long document that is asked for at the end. A fixed state must decide while reading. Attention decides when the question arrives. That is why many recent models mix a few attention layers into a stack of state space layers.

=== session tune-small-run-large
title: Tune small, run large, step smarter
teaches: scale.research average.research
minutes: 30
hook: Nobody can afford a learning-rate sweep on the largest model. Either the best setting survives a change of width, or you are guessing with other people's money.

--- predict
q: You found the best Adam learning rate for a network of width 128. Now you make it 8 times wider, with the usual initialisation. The best learning rate will be
- [ ] the same, because Adam adapts to the size of the gradients :: That is exactly why it is *not* the same. Adam moves each weight by about $\eta$, however small its gradient is. | concept
- [x] smaller, because 8 times as many weights now push every unit in the same direction :: Yes. The initial weights are random and add up like a square root. The updates agree with each other and add up like the width.
- [ ] larger, because wider networks are smoother :: They are easier to train, but the size of the step in *function* space still grows with the width. | concept

--- code title="The same sweep at three widths"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); x = x.flatten(1)
lrs = [0.1 / 2 ** k for k in range(7, -1, -1)]
def loss_after(width, lr, mup, base=32, steps=60):
    torch.manual_seed(0)
    r = base / width if mup else 1.0
    inp, hid, out = nn.Linear(64, width, bias=False), nn.Linear(width, width, bias=False), nn.Linear(width, 10, bias=False)
    nn.init.normal_(inp.weight, std=64 ** -.5); nn.init.normal_(hid.weight, std=width ** -.5)
    nn.init.normal_(out.weight, std=(base if mup else width) ** -.5)
    opt = torch.optim.Adam([{'params': [inp.weight, out.weight], 'lr': lr}, {'params': [hid.weight], 'lr': lr * r}])
    tail = []
    for i in range(steps):
        idx = torch.randint(1500, (64,))
        loss = F.cross_entropy(out(F.relu(hid(F.relu(inp(x[idx]))))) * r, y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
        tail.append(loss.item())
    return sum(tail[-20:]) / 20
print('learning rate     ' + ' '.join(f'{lr:6.4f}' for lr in lrs))
for mup in (False, True):
    for width in (32, 128, 384):
        row = [loss_after(width, lr, mup) for lr in lrs]
        best = lrs[row.index(min(row))]
        print(f'{"muP  " if mup else "usual"} width {width:4d}  ' + ' '.join(f'{v:6.2f}' for v in row) + f'   best {best:.4f}')

--- text
**muP** gives each kind of weight its own rule, so that the function changes by the same amount per step at any width. For Adam:

- *Input weights and biases* (fan-in does not grow): learning rate unchanged.
- *Hidden matrices* (both sides grow): learning rate divided by the growth in width.
- *Output matrix*: multiply its result by $\mathrm{base}/\mathrm{width}$.

In the table, compare the last column of the two halves. The usual best rate falls by large steps. With muP it stays within a factor of about two.

--- problem width-transfer

--- text
Now the optimiser itself. Adam rescales each *number*. But a gradient matrix is not a bag of numbers. For hidden layers it is often dominated by a few **directions**: a handful of large singular values, and a long tail of small ones.

**Muon** makes all directions equally strong. It takes $G = U\Sigma V^{\top}$ and steps along $UV^{\top}$. As an SVD is slow on a GPU, it uses a polynomial in $G$, applied five times.

--- number node="average.research"
q: The simplest such polynomial is $\sigma \to 1.5\,\sigma - 0.5\,\sigma^3$. Start with $\sigma = 0.5$. What is the singular value after one step?
answer: 0.6875
tol: 0.001
why: $0.75 - 0.0625$. Repeat it and $\sigma$ approaches 1, where $1.5 - 0.5 = 1$ stays put. Muon uses a fifth-degree version that lifts small values faster and accepts anything near 1.

--- code title="What one update looks like, direction by direction"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); x = x.flatten(1)
m = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 10))
F.cross_entropy(m(x), y).backward()
G = m[2].weight.grad                                     # a hidden matrix, 32 x 32

def orthogonalise(G, steps=5):
    X = G / (G.norm() + 1e-7)
    for _ in range(steps):
        S = X @ X.T
        X = 3.4445 * X + (-4.7750 * S + 2.0315 * S @ S) @ X
    return X

sv = lambda M: (torch.linalg.svd(M)[1] / torch.linalg.svd(M)[1][0])[[0, 1, 3, 7, 15]]
adam = G / (G.abs() + 1e-8)                              # Adam's very first step: the sign of G
for name, M in (('gradient', G), ('Adam', adam), ('Muon', orthogonalise(G))):
    print(f'{name:9s} singular values 1, 2, 4, 8, 16, relative to the largest:', [round(v, 3) for v in sv(M).tolist()])

--- problem newton-schulz

--- compare
| Optimiser | What is made equal | State per $m\times n$ matrix |
|---|---|---|
| Adam | size of each number | $2mn$ |
| Lion | size of each number, exactly | $mn$ |
| Shampoo | strength of directions, from history | $m^2 + n^2$ |
| Muon | strength of directions, this step | $mn$ |

--- predict node="average.research"
q: Muon is used for the hidden matrices only. What should train the embedding table and the biases?
- [ ] Also Muon, one optimiser is simpler :: A bias is a vector: it has one direction, so there is nothing to balance. In an embedding most rows get no gradient in a given step, and mixing directions across rows makes little sense. | concept
- [x] AdamW :: Yes, that is the common recipe: two optimisers in one training loop, split by the kind of parameter.
- [ ] Nothing, they can stay at their initial values :: Then the model would work with random word vectors. | concept

--- problem shampoo-step

--- reflect
q: A new optimiser claims to beat AdamW by 10% in training time. Which three questions do you ask before you switch?
model: Was AdamW tuned as carefully as the new method, with its own learning rate, weight decay and schedule? Is the gain measured in wall-clock time, or in steps that each cost more? Does it hold for my model size and batch size, with several seeds? Most claimed gains over AdamW shrink under the first question.

=== session kill-criterion
title: From a failure you understand to a claim you can test
teaches: descend.research
minutes: 26
hook: Good ideas rarely come from thinking about ideas. They come from a failure you can reproduce, a cause you can name, and a prediction that could turn out false.

--- predict
q: Which of these is a research idea you could start on today?
- [ ] "Use attention to improve the optimiser" :: A tool that looks for a problem. What would a failure look like? | concept
- [ ] "Make training more stable" :: Everyone wants that. Nothing here can be tested. | concept
- [x] "The last weights of a run are off by the noise of the last few batches, so averaging the last half of the weights should help, and more so at high learning rates" :: Yes. There is a failure, a cause, a cure, and a prediction that can fail: the gain must *grow* with the learning rate.

--- text
Write an idea on one card with five lines:

- **Failure:** what goes wrong, and how do I reproduce it?
- **Cause:** which mechanism produces it?
- **Claim:** if I do X, Y changes by at least Z.
- **Second prediction:** if my cause is right, what *else* must be true, that nobody would expect otherwise?
- **Kill criterion:** which result makes me stop? Write it down before you run anything.

The second prediction is the strongest line. Many tricks help by accident. Few causes predict where they stop helping.

--- predict
q: The cause was "noise from the last batches". For which setting does this cause predict that averaging does **harm**?
- [ ] For very noisy labels :: More noise means more to average away, so it should help there. | concept
- [x] For a very small learning rate, when the run is still on its way :: Right. Then the older weights are not noisy versions of the final ones, they are simply worse. The average drags you back.
- [ ] For a larger test set :: It makes the measurement more precise, and changes nothing about the weights. | concept

--- code title="The cheapest experiment that could kill it"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); xt, yt = lab.digits('test'); x, xt = x.flatten(1), xt.flatten(1)
acc = lambda m: 100 * (m(xt).argmax(1) == yt).float().mean().item()
def run(seed, lr, steps=300):
    torch.manual_seed(seed)
    noisy = torch.where(torch.rand(1500) < 0.4, torch.randint(10, (1500,)), y)     # 40% random labels
    m = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
    opt, avg = torch.optim.SGD(m.parameters(), lr=lr), None
    for i in range(steps):
        j = torch.randint(1500, (16,))
        opt.zero_grad(); F.cross_entropy(m(x[j]), noisy[j]).backward(); opt.step()
        if i >= steps // 2:                                                        # average the last half
            w, k = [p.detach().clone() for p in m.parameters()], i - steps // 2 + 1
            avg = w if avg is None else [a + (b - a) / k for a, b in zip(avg, w)]
    last = acc(m)
    with torch.no_grad():
        for p, a in zip(m.parameters(), avg): p.copy_(a)
    return acc(m) - last                                                           # paired by construction
print('claim: at least +2 points at lr 0.3.  second prediction: harm at lr 0.03')
for lr in (0.03, 0.1, 0.3):
    d = torch.tensor([run(s, lr) for s in range(10)])
    print(f'lr {lr:4.2f}   average minus last: {d.mean():6.2f} +- {2.262 * d.std() / 10 ** .5:.2f}')
    lab.log(lr, gain=d.mean())

--- reflect
q: Compare the output with both predictions. What do you conclude, and what would you still not claim?
model: At the high rate averaging gains several points and the interval stays above zero. At the low rate it does clear harm, as the mechanism predicted, so the cause survives a test that could have killed it. I would not claim that it helps in general: one tiny network, one dataset, plain SGD, no learning-rate schedule. A decaying schedule also removes the noise at the end, so the next experiment must compare against that.

--- predict
q: What is the most dangerous baseline to forget in this study?
- [ ] A network with twice the width :: Interesting, but it answers another question. | concept
- [x] The same run with a learning rate that decays to zero :: Yes. It attacks the same cause with one line of code, and everybody uses it. If averaging does not beat it, there is no contribution, only a detour.
- [ ] A model trained on clean labels :: That shows the ceiling, but does not compete with the idea. | concept

--- problem keep-or-kill

--- text
How to come by ideas in the first place:

- Read the *limitations* section, and the appendix with the failed experiments.
- Move a mechanism to another place: "what here plays the role of the softmax in FlashAttention?"
- Take a rule of thumb that everybody follows, and ask in which situation it must fail.
- Reproduce a paper. The place where your number differs is often more interesting than the paper.

--- reflect
q: Fill in the five lines for an idea of your own. Use a failure that you saw yourself while working through this app.
model: Example. Failure: my small character model repeats itself at low temperature. Cause: once a phrase has appeared twice, attention copies it with rising confidence. Claim: subtracting a small penalty from recently copied tokens halves repeated 8-grams, with perplexity within 1%. Second prediction: the penalty helps only in models with at least two layers, because copying needs two. Kill criterion: if repetition in a one-layer model is just as high, my cause is wrong and I stop.
