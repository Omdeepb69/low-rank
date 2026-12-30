=== template experiment-table
title: Config, seeds and a results table
group: Research
node: measure.research

--- code
import dataclasses
import json
import math

@dataclasses.dataclass(frozen=True)                      # frozen: nobody changes a config halfway
class Config:
    width: int = 32
    lr: float = 3e-3
    steps: int = 100
    dropout: float = 0.0

T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}

def interval(values):
    n, mean = len(values), sum(values) / len(values)
    if n < 2:
        return mean, float('nan')
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return mean, T95.get(n - 1, 2.0) * sd / math.sqrt(n)

def compare(train, base, variants, seeds, log=None):
    """train(config, seed) -> score. Every variant is paired with the base, seed by seed."""
    def score(cfg, seed):
        s = train(cfg, seed)
        if log is not None:                              # one line per run: everything needed to repeat it
            log.write(json.dumps({**dataclasses.asdict(cfg), 'seed': seed, 'score': s}) + '\n')
        return s
    ref = [score(base, s) for s in seeds]
    print(f'{"":16s} {"score":>7s}   difference to base (95%)')
    print(f'{"base":16s} {interval(ref)[0]:7.2f}')
    for name, change in variants.items():
        got = [score(dataclasses.replace(base, **change), s) for s in seeds]
        d, h = interval([g - r for g, r in zip(got, ref)])
        verdict = 'better' if d - h > 0 else 'worse' if d + h < 0 else 'unclear'
        print(f'{name:16s} {interval(got)[0]:7.2f}   {d:+.2f} +- {h:.2f}  {verdict}')

--- use
import io, torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); xt, yt = lab.digits('test'); x, xt = x.flatten(1), xt.flatten(1)

def train(cfg, seed):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(64, cfg.width), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.width, 10))
    opt = torch.optim.Adam(m.parameters(), lr=cfg.lr)
    for _ in range(cfg.steps):
        i = torch.randint(300, (32,))
        opt.zero_grad(); F.cross_entropy(m(x[i]), y[i]).backward(); opt.step()
    return 100 * (m.eval()(xt).argmax(1) == yt).float().mean().item()

log = io.StringIO()                                      # in real work: open('runs.jsonl', 'a')
compare(train, Config(), {'width 128': {'width': 128}, 'dropout 0.1': {'dropout': 0.1}, 'lr / 10': {'lr': 3e-4}}, range(5), log)
print(log.getvalue().split('\n')[0])

--- what
Runs a base configuration and its variants with the same seeds, prints paired differences with intervals, and logs every run.

--- why
Results without a spread cannot be compared, and results without a saved config cannot be repeated.

--- how
A frozen dataclass holds every setting. `dataclasses.replace` builds a variant that differs in one place. Scores are subtracted seed by seed, which removes the noise that both runs share.

--- when
From the first experiment on. Three seeds show whether something is badly off, five or more are needed for a claim.

--- params
- `variants`: a name and the fields to change.
- `seeds`: the same list for all configurations.
- `log`: any file object. One JSON line per run is easy to load later.

--- mistakes
- [logic] Changing two fields in one variant, and then explaining the result by one of them.
- [concept] Tuning the variant but not the base.
- [api] A misspelled field. `replace` raises a `TypeError`, which is one reason to prefer it to a dictionary.

--- performance
Runs with different seeds are independent, so spread them over processes or GPUs. Save the git commit with the config.

--- alternatives
Hydra for nested configs, Weights and Biases or MLflow for tracking, and Optuna for searches. The statistics stay your own job in all of them.

=== template muon-optimizer
title: Muon
group: Optimisers
node: average.research

--- code
import torch

@torch.no_grad()
def orthogonalise(G, steps=5, eps=1e-7):
    """Push all singular values of G towards 1 and keep its directions."""
    X = G / (G.norm() + eps)
    tall = X.size(0) > X.size(1)
    X = X.T if tall else X
    for _ in range(steps):
        S = X @ X.T                                      # the small Gram matrix
        X = 3.4445 * X + (-4.7750 * S + 2.0315 * S @ S) @ X
    return X.T if tall else X

class Muon(torch.optim.Optimizer):
    """For 2D weights of hidden layers. Everything else belongs to AdamW."""
    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault('momentum', torch.zeros_like(p))
                buf.mul_(g['momentum']).add_(p.grad)
                update = orthogonalise(p.grad + g['momentum'] * buf)          # look ahead (Nesterov)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.mul_(1 - g['lr'] * g['weight_decay']).add_(update, alpha=-g['lr'] * scale)

def split_params(model, skip=('emb', 'head')):
    """Hidden matrices for Muon, the rest for AdamW."""
    muon, adam = [], []
    for name, p in model.named_parameters():
        (muon if p.ndim == 2 and not any(s in name for s in skip) else adam).append(p)
    return muon, adam

--- use
import torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); x = x.flatten(1)

class Net(nn.Module):
    def __init__(self, C=64):
        super().__init__()
        self.emb, self.a, self.b, self.head = nn.Linear(64, C), nn.Linear(C, C), nn.Linear(C, C), nn.Linear(C, 10)
    def forward(self, x):
        return self.head(F.relu(self.b(F.relu(self.a(F.relu(self.emb(x)))))))

for name in ('AdamW alone', 'Muon + AdamW'):
    torch.manual_seed(0)
    net = Net()
    muon, adam = split_params(net)
    opts = [torch.optim.AdamW(net.parameters(), lr=1e-3)] if name == 'AdamW alone' else [Muon(muon, lr=0.02), torch.optim.AdamW(adam, lr=1e-3)]
    for step in range(100):
        i = torch.randint(1500, (128,))
        loss = F.cross_entropy(net(x[i]), y[i])
        for o in opts: o.zero_grad()
        loss.backward()
        for o in opts: o.step()
    print(f'{name:14s} loss on all training images {F.cross_entropy(net(x), y).item():.4f}')

--- what
An optimiser for hidden weight matrices. It turns the momentum into a nearly orthogonal matrix and steps along it.

--- why
Gradients of hidden layers are often dominated by a few directions. Muon gives all directions a similar step, which speeds up training in many published language-model runs.

--- how
Each iteration of `orthogonalise` applies an odd polynomial to the singular values and leaves the directions alone. Five steps bring most of them to roughly 0.7 to 1.2. No SVD is needed.

--- when
Hidden matrices of transformers and MLPs. Not for biases, norms, embeddings or the output layer.

--- params
- `lr`: around 0.02 with this scaling. It is *not* comparable to an Adam learning rate.
- `momentum`: 0.95.
- `steps`: 5 is the usual number.

--- mistakes
- [math] Sending 1D parameters to Muon.
- [shape] Convolution weights have four axes. Flatten all but the first one.
- [concept] Comparing against AdamW without tuning both.

--- performance
The extra matrix products depend on the size of the weight, not on the batch. With large batches they hardly count. State: one tensor per weight, half of Adam's.

--- alternatives
`torch.optim.Muon` ships with current PyTorch and has several learning-rate scalings (`adjust_lr_fn`). Shampoo and SOAP keep a history of the directions, at the price of more memory.

=== template ssm-layer
title: A minimal selective state space layer
group: Layers
node: gate.research

--- code
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def scan(a, b):
    """h_t = a_t * h_{t-1} + b_t for all t, in log2(T) rounds. Time is axis 1."""
    d = 1
    while d < b.size(1):
        b = torch.cat([b[:, :d], a[:, d:] * b[:, :-d] + b[:, d:]], dim=1)
        a = torch.cat([a[:, :d], a[:, d:] * a[:, :-d]], dim=1)
        d *= 2
    return b

class SelectiveSSM(nn.Module):
    """(B, T, C) -> (B, T, C). The core of a Mamba block in plain PyTorch."""
    def __init__(self, C, N=8, expand=2, conv=4, dt_min=1e-3, dt_max=0.1):
        super().__init__()
        E, R = expand * C, math.ceil(C / 16)
        self.inp = nn.Linear(C, 2 * E, bias=False)
        self.conv = nn.Conv1d(E, E, conv, groups=E, padding=conv - 1)
        self.to_BC = nn.Linear(E, 2 * N, bias=False)
        self.to_dt = nn.Sequential(nn.Linear(E, R, bias=False), nn.Linear(R, E))
        self.A_log = nn.Parameter(torch.log(torch.arange(1., N + 1)).repeat(E, 1))   # A = -exp(A_log) < 0
        self.D = nn.Parameter(torch.ones(E))
        self.out = nn.Linear(E, C, bias=False)
        dt = torch.exp(torch.rand(E) * math.log(dt_max / dt_min) + math.log(dt_min))
        with torch.no_grad():                            # softplus(bias) starts between dt_min and dt_max
            self.to_dt[1].bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, x):
        T = x.size(1)
        x, gate = self.inp(x).chunk(2, dim=-1)           # (B, T, E) each
        x = self.conv(x.transpose(1, 2))[..., :T].transpose(1, 2)    # cut the end: causal
        x = F.silu(x)
        dt = F.softplus(self.to_dt(x))[..., None]        # (B, T, E, 1)
        Bt, Ct = self.to_BC(x).chunk(2, dim=-1)          # (B, T, N) each
        abar = torch.exp(-dt * self.A_log.exp())         # (B, T, E, N)
        h = scan(abar, dt * Bt[:, :, None] * x[..., None])
        y = (h * Ct[:, :, None]).sum(-1) + self.D * x
        return self.out(y * F.silu(gate))

--- use
torch.manual_seed(0)
layer = SelectiveSSM(C=32)
x = torch.randn(2, 50, 32)
y = layer(x)
x2 = x.clone(); x2[:, 30:] += 1
print(y.shape, sum(p.numel() for p in layer.parameters()), 'parameters')
print('causal:', torch.allclose(y[:, :30], layer(x2)[:, :30], atol=1e-5))

--- what
A sequence layer with a state of fixed size. The input decides at each step how much of the state is kept.

--- why
Compute grows linearly with length, and generation needs constant memory per token. Attention needs a cache that keeps growing.

--- how
The step size `dt` depends on the token. A large step wipes the state and takes in the present, a tiny one skips the token. The recurrence is linear in the state, so all time steps can be computed by a parallel scan.

--- when
Long sequences such as audio, DNA or logs, and models that must generate with little memory. Mix in some attention layers if exact recall matters.

--- params
- `N`: states per channel. The paper uses 16.
- `expand`: inner width relative to `C`.
- `conv`: length of the short causal convolution before the state.

--- mistakes
- [sign] A positive `A`: the state explodes.
- [init] A default bias for `to_dt`. The steps start much too large, and the state forgets at once.
- [mask] Forgetting to cut the end of the padded convolution, which leaks the future.

--- performance
This scan stores tensors of shape (B, T, E, N), so it is correct but hungry. The official kernel walks through time without storing them.

--- alternatives
The `mamba_ssm` package on a GPU. GRU and LSTM for short sequences. Linear attention with a decay is a close relative.
