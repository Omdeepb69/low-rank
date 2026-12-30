=== paper paper-lora
title: LoRA: Low-Rank Adaptation of Large Language Models
authors: Hu et al.
year: 2021
url: https://arxiv.org/abs/2106.09685
teaches: rank.llm descend.llm
minutes: 45
hook: Fine-tuning changes a huge matrix. The paper bets that the *change* is simple, even when the matrix is not.

--- predict
q: First pass. You see only this: "we freeze the pretrained weights and inject trainable rank decomposition matrices". Which question should the experiments answer?
- [ ] Is the pretrained model low rank? :: That is the classic misreading. The claim is about the update, not about the weights. | concept
- [x] Does a low-rank *update* reach the quality of full fine-tuning? :: Right. If yes, you save memory and lose nothing.
- [ ] Are low-rank models faster to pretrain? :: Pretraining is not touched at all. | concept

--- text
**Contribution in one line.** For a frozen weight $W$, learn $\Delta W = BA$ with an inner size $r$ far smaller than the layer.

**Known before:** adapters add extra layers and slow down inference. Prefix tuning uses up part of the context.

**New here:** the update merges into $W$, so serving costs nothing extra.

--- text
The equation to implement:

$$h = W x + \frac{\alpha}{r}\, B A x$$

Annotate it before writing code. $x$ has $d_{in}$ entries and $h$ has $d_{out}$, so $A$ must be $(r, d_{in})$ and $B$ must be $(d_{out}, r)$.

--- number
q: $W$ is $4096\times 4096$ and $r = 8$. How many numbers are trained?
answer: 65536
why: $8\cdot 4096 + 4096\cdot 8 = 65\,536$. Full fine-tuning would train 16 777 216, which is 256 times as many.

--- predict
q: The paper initialises $B = 0$ and $A$ at random. What breaks if *both* are zero?
- [ ] Nothing, the optimiser breaks the tie :: Each gradient contains the other matrix as a factor, so both are exactly zero. | init
- [x] Neither matrix ever receives a gradient :: $\partial L/\partial B$ contains $A$, and $\partial L/\partial A$ contains $B$. Both are zero for ever.
- [ ] The output is no longer the pretrained output :: With $BA = 0$ it is still the pretrained output. That part is fine. | concept

--- problem lora-linear

--- text
**Reproduce the claim in miniature.** Train a digit classifier on digits 0 to 4. Then adapt it to digits 5 to 9 in three ways: full fine-tuning, LoRA, and only the last bias. The claim predicts that a small rank recovers most of what full fine-tuning gains. Before you run it, guess the accuracy at rank 1 and at rank 8.

--- code title="Mini reproduction and rank ablation"
import copy, torch, torch.nn as nn, torch.nn.functional as F, lab
torch.manual_seed(0)
x, y = lab.digits(); xt, yt = lab.digits('test')
x, xt = x.flatten(1), xt.flatten(1)
old, new, newt = y < 5, y >= 5, yt >= 5

def fit(m, x, y, params, steps=250, lr=1e-2):
    opt = torch.optim.Adam(params, lr=lr)
    for i in range(steps):
        idx = torch.randint(len(x), (64,))
        loss = F.cross_entropy(m(x[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step()

acc = lambda m: (m(xt[newt]).argmax(1) == yt[newt]).float().mean().item()
base = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
fit(base, x[old], y[old], base.parameters())

class LoRA(nn.Module):
    def __init__(self, base, r, alpha=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * .05)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.s = alpha / r
    def forward(self, x):
        return self.base(x) + self.s * (x @ self.A.T @ self.B.T)

print(f'before adapting            accuracy {acc(base):.3f}')
full = copy.deepcopy(base); fit(full, x[new], y[new], full.parameters())
print(f'full     {sum(p.numel() for p in full.parameters()):6d} weights  accuracy {acc(full):.3f}')
for r in (1, 2, 4, 8):
    m = copy.deepcopy(base)
    m[0], m[2] = LoRA(m[0], r), LoRA(m[2], r)
    ps = [p for p in m.parameters() if p.requires_grad]
    fit(m, x[new], y[new], ps)
    print(f'LoRA r={r} {sum(p.numel() for p in ps):6d} weights  accuracy {acc(m):.3f}')
    lab.log(r, accuracy=acc(m))
m = copy.deepcopy(base).requires_grad_(False); m[2].bias.requires_grad_(True)
fit(m, x[new], y[new], [m[2].bias])
print(f'bias         10 weights  accuracy {acc(m):.3f}')

--- reflect
q: Compare with the claim. What does this small experiment support, and what can it not show?
model: A few percent of the weights recover most of the gain, and more rank helps, which supports the direction of the claim. A clear gap to full fine-tuning remains. That is plausible: five unseen classes are a large change for a tiny network, while the paper adapts big models to related tasks. One seed and one learning rate also say nothing about spread, so a fair test repeats with several seeds and tunes each method.

--- predict
q: Your reproduction is several points below the paper. What do you check first?
- [ ] Increase the rank until it matches :: This hides the bug. Match the paper's setting before you explore. | concept
- [x] That the merged and unmerged outputs agree, and that only A and B change :: Yes. Cheap invariants first. They rule out most implementation errors within a minute.
- [ ] Train three times longer :: Costly, and it tells you nothing about why. | concept

--- reflect
q: Name one limit of the method, and a change you could test in an afternoon.
model: The rank is the same for every layer although some layers need more change than others. A test: measure the singular values of the full fine-tuning update for each layer, give each layer a rank in proportion, and compare at equal parameter count.
