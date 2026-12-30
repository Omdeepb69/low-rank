=== template training-loop
title: Professional training loop
group: Training
node: descend.torch

--- code
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def train(model, batches, *, steps, lr, warmup=100, max_norm=1.0, decay=0.05, log_every=50, on_log=print):
    """batches: an endless iterator of (x, y). Returns the last logged metrics."""
    device = next(model.parameters()).device
    matrices = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    others = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW([{'params': matrices, 'weight_decay': decay},
                             {'params': others, 'weight_decay': 0.0}], lr=lr)
    rate = lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    model.train()
    running, count, row = torch.zeros((), device=device), 0, None
    for step in range(steps):
        x, y = next(batches)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        opt.step()
        sched.step()
        running += loss.detach()                 # stays on the device, no waiting
        count += 1
        if (step + 1) % log_every == 0:
            row = {'step': step + 1, 'loss': (running / count).item(), 'grad_norm': float(norm), 'lr': sched.get_last_lr()[0]}
            if not math.isfinite(row['loss']):
                raise RuntimeError('loss is %s at step %d' % (row['loss'], step + 1))
            on_log(row)
            running.zero_(); count = 0
    return row

--- use
import lab
x, y = lab.moons(512)
def endless(size=64):
    while True:
        for i in torch.randperm(len(x)).split(size):
            yield x[i], y[i]
net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 2))
show = lambda r: print('step {step}  loss {loss:.3f}  grad norm {grad_norm:.2f}  lr {lr:.4f}'.format(**r))
train(net, endless(), steps=200, lr=1e-2, warmup=20, on_log=show)

--- what
The complete inner loop: forward, loss, backward, clip, step, schedule, and logging that does not slow training down.

--- why
Nearly all lost days in deep learning come from small mistakes in this loop. Having one version that you trust lets you look for the problem elsewhere.

--- how
Parameters are split into decayed and spared ones. The schedule warms up, then follows a cosine. The gradient norm is measured and clipped before the step. The loss is added up on the device and read out only every `log_every` steps.

--- when
As the starting point for any supervised project on one device. Counting in steps instead of epochs makes runs comparable across data sizes.

--- params
- `batches`: an endless iterator, so that the loop does not care about epochs.
- `lr`: the peak rate. Try 1e-3 for small networks, 3e-4 for transformers.
- `max_norm`: 1.0 is a common choice for transformers. Use `float('inf')` to measure without clipping.
- `on_log`: receives a dict. Send it to your tracker.

--- mistakes
- [api] Creating the optimiser before the model is moved or its head is replaced.
- [perf] Calling `.item()` in every step. On a GPU the program then waits for the device each time.
- [grad] Zeroing gradients between `backward()` and `step()`.

--- performance
Use `set_to_none=True` (the default today), `pin_memory=True` in the loader together with `non_blocking=True`, and mixed precision. If the GPU is idle between steps, the loader is the bottleneck.

--- alternatives
Hugging Face `Trainer` and Lightning hide this loop. They save time on standard jobs and cost time when you need something unusual. In current PyTorch add `torch.compile(model)` and `AdamW(fused=True)`.

=== template accumulate-and-clip
title: Gradient accumulation with clipping
group: Training
node: chain.train

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

def update(model, opt, parts, max_norm=1.0, ignore_index=-100):
    """One optimiser step from several micro-batches [(x, y), ...]. Returns (mean loss, gradient norm)."""
    counted = sum(int((y != ignore_index).sum()) for _, y in parts)
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for x, y in parts:
        z = model(x)
        loss = F.cross_entropy(z.flatten(0, -2), y.flatten(), ignore_index=ignore_index, reduction='sum') / counted
        loss.backward()                          # gradients add up, this graph is freed
        total += loss.detach()
    norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    opt.step()
    return float(total), float(norm)

--- use
torch.manual_seed(0)
net = nn.Linear(8, 5)
opt = torch.optim.SGD(net.parameters(), lr=0.1)
x, y = torch.randn(6, 10, 8), torch.randint(5, (6, 10))       # (B, T, C) and (B, T)
y[0, 3:] = -100                                                # a short sequence
whole = F.cross_entropy(net(x).flatten(0, 1), y.flatten()).item()
loss, norm = update(net, opt, list(zip(x.split(2), y.split(2))))
print(round(whole, 5), round(loss, 5), 'gradient norm', round(norm, 3))

--- what
Processes a large batch in parts and makes one step with exactly the gradient of the whole batch.

--- why
Activations grow with the batch and often fill the memory. Accumulation trades time for memory without changing the mathematics.

--- how
Count the real targets of all parts first. Each part contributes its *sum* of losses divided by this total. `backward()` adds to `.grad` and frees the graph of the part. Clipping sees the finished gradient.

--- when
The batch you want does not fit. Also when recipes from larger machines should be reproduced on a smaller one.

--- params
- `parts`: micro-batches, which may contain different numbers of real tokens.
- `max_norm`: limit for the global norm of the complete gradient.
- `ignore_index`: label of positions that do not count.

--- mistakes
- [math] Dividing the mean loss by the number of parts when they hold different numbers of tokens.
- [grad] Clipping inside the loop.
- [logic] Advancing the learning-rate schedule once per part instead of once per update.

--- performance
Time per example stays about the same. Parts that are too small waste the GPU. Choose the largest part that fits.

--- alternatives
Mixed precision or activation checkpointing free memory without more passes. With batch norm the result differs, because statistics come from each part. In distributed training wrap all parts but the last in `model.no_sync()`.

=== template warmup-cosine-schedule
title: Learning-rate schedules
group: Training
node: descend.train

--- code
import math
import torch

def schedule(kind, total, warmup=0, floor=0.0):
    """Returns f(step) -> factor in [floor, 1], for step = 0 .. total - 1."""
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        t = min(1.0, (step - warmup) / max(1, total - 1 - warmup))
        shape = {'constant': 1.0,
                 'linear': 1 - t,
                 'cosine': 0.5 * (1 + math.cos(math.pi * t)),
                 'step': 0.1 ** min(2, int(t * 3))}[kind]      # divide by 10 twice on the way
        return floor + (1 - floor) * shape
    return f

def make_scheduler(opt, kind, total, warmup=0, floor=0.0):
    return torch.optim.lr_scheduler.LambdaLR(opt, schedule(kind, total, warmup, floor))

--- use
import lab
p = torch.nn.Parameter(torch.zeros(1))
for kind in ('constant', 'linear', 'cosine', 'step'):
    opt = torch.optim.SGD([p], lr=0.1)
    sched = make_scheduler(opt, kind, total=50, warmup=5, floor=0.01)
    rates = []
    for s in range(50):
        rates.append(opt.param_groups[0]['lr'])
        lab.log(s, **{kind + '_lr': rates[-1]})
        opt.step(); sched.step()
    print(f'{kind:9} first {rates[0]:.3f}  peak {max(rates):.3f}  last {rates[-1]:.4f}')

--- what
Changes the learning rate during training: a short rise, then a slow fall.

--- why
Large steps make fast progress and leave noise in the weights. Small steps remove the noise and make slow progress. A schedule uses each where it helps. Warmup protects the fragile first steps.

--- how
`LambdaLR` multiplies the initial rate of every parameter group by a factor. The factor depends on the step number alone, so a resumed run needs only that number.

--- when
Cosine with 1 to 5 percent warmup is a good default if you know the length of the run. Constant after warmup suits runs without a planned end.

--- params
- `total`: number of optimiser updates, not epochs.
- `warmup`: updates until the peak is reached.
- `floor`: last factor. 0.0 to 0.1 are common.

--- mistakes
- [logic] Calling `sched.step()` once per epoch while `total` counts updates.
- [api] Calling `sched.step()` before `opt.step()`. The first rate is then skipped.
- [logic] Changing `total` when you resume. The curve jumps.

--- performance
Free. Its effect on the final loss is often larger than that of a change of architecture.

--- alternatives
`OneCycleLR`, `CosineAnnealingLR`, or a chain of schedulers with `SequentialLR` in current PyTorch. For unknown run lengths, `ReduceLROnPlateau` reacts to the validation loss.

=== template ema-weights
title: Moving average of the weights
group: Training
node: average.train

--- code
import copy
import torch

class EMA:
    """Keeps a slowly moving copy of a model. Evaluate and export the copy."""
    def __init__(self, model, decay=0.999):
        self.decay, self.updates = decay, 0
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))   # forget the random start quickly
        live = model.state_dict()
        for k, v in self.model.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(live[k].detach(), alpha=1 - d)
            else:
                v.copy_(live[k])                                        # counters, for example in batch norm

    def state_dict(self):
        return {'model': self.model.state_dict(), 'updates': self.updates}

    def load_state_dict(self, state):
        self.model.load_state_dict(state['model'])
        self.updates = state['updates']

--- use
import lab, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
x, y = lab.digits(); xt, yt = lab.digits('test'); x, xt = x.flatten(1), xt.flatten(1)
net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
ema, opt = EMA(net, 0.98), torch.optim.SGD(net.parameters(), lr=1.0)
for step in range(400):
    i = torch.randint(1500, (16,))
    loss = F.cross_entropy(net(x[i]), y[i]); opt.zero_grad(); loss.backward(); opt.step(); ema.update(net)
    if step >= 360 and step % 10 == 9:
        l = lambda m: F.cross_entropy(m(xt), yt).item()
        print(f'step {step + 1}: test loss live {l(net):.3f}   averaged {l(ema.model):.3f}')

--- what
A second copy of the weights that follows the trained ones slowly, as a fading average.

--- why
With a constant or high learning rate the weights jump around a good point. Their average lies closer to it. You get much of the benefit of a lower rate without slowing the training.

--- how
After each optimiser step every tensor of the copy moves a small fraction towards the live one. The effective decay starts low, so the random initial weights are forgotten early.

--- when
Standard for diffusion models and for many vision models. Also used as a teacher in self-supervised learning.

--- params
- `decay`: 0.999 remembers about 1000 updates, 0.9999 about 10 000. Keep the memory well below the length of the run.

--- mistakes
- [logic] Evaluating the live model and saving the average, or the other way round.
- [grad] Updating without `no_grad()`.
- [logic] Leaving out the buffers. Batch norm then mixes old statistics with new weights.

--- performance
Costs one more copy of the weights. If updates are slow, average only every tenth step and use the matching decay to the tenth power.

--- alternatives
`torch.optim.swa_utils.AveragedModel` is built in. Stochastic weight averaging takes a plain mean of late checkpoints.

=== template evaluation-loop
title: Evaluation loop
group: Evaluation
node: descend.torch

--- code
import torch
import torch.nn.functional as F

@torch.inference_mode()
def evaluate(model, batches, num_classes):
    """Exact metrics over all examples. Restores the mode of the model."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    loss = torch.zeros((), device=device)
    confusion = torch.zeros(num_classes, num_classes, device=device)
    try:
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            z = model(x)
            loss += F.cross_entropy(z, y, reduction='sum')
            pairs = y * num_classes + z.argmax(-1)                 # one number per (truth, prediction)
            confusion += torch.bincount(pairs, minlength=num_classes ** 2).view(num_classes, num_classes)
    finally:
        model.train(was_training)
    n, hit = confusion.sum(), confusion.diag()
    recall = hit / confusion.sum(1).clamp(min=1)
    return {'loss': (loss / n).item(), 'acc': (hit.sum() / n).item(),
            'balanced_acc': recall.mean().item(), 'worst_class': int(recall.argmin()), 'confusion': confusion.cpu()}

--- use
import lab, torch.nn as nn
torch.manual_seed(0)
x, y = lab.digits(); xt, yt = lab.digits('test')
net = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 10))
opt = torch.optim.Adam(net.parameters(), lr=1e-2)
for i in torch.randint(1500, (200, 64)):
    F.cross_entropy(net(x[i]), y[i]).backward(); opt.step(); opt.zero_grad()
m = evaluate(net, zip(xt.split(100), yt.split(100)), 10)
print({k: round(v, 3) for k, v in m.items() if k != 'confusion'}, ' still training:', net.training)
lab.show(m['confusion'], 'rows: truth, columns: prediction')

--- what
Measures loss, accuracy and errors per class on a data set, without changing the model.

--- why
Accuracy alone hides which classes fail. The confusion matrix shows it, and every classification metric can be derived from it.

--- how
Losses are summed and divided once at the end, so unequal batches do no harm. The pair (truth, prediction) becomes one integer, and `bincount` counts all pairs of a batch in one operation.

--- when
After every epoch or every few thousand steps on validation data, and once on the test set.

--- params
- `batches`: any iterable of `(x, y)`.
- `num_classes`: size of the confusion matrix.

--- mistakes
- [api] Forgetting `model.eval()`: dropout and batch norm then behave as in training.
- [math] Averaging batch means over batches of different size.
- [leak] Choosing settings on the test set.

--- performance
Use batches two to four times larger than in training, since no activations are stored. Move the results to the CPU once, at the end.

--- alternatives
`torchmetrics` offers the same with support for several GPUs. There, sum the confusion matrices of all processes before you compute ratios.

=== template checkpoint-resume
title: Save and resume a run exactly
group: Checkpointing
node: descend.torch

--- code
import os
import random
import numpy as np
import torch

def save_checkpoint(path, *, step, model, opt, sched=None, scaler=None, ema=None, extra=None):
    state = {'step': step, 'extra': extra or {},
             'rng': {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(), 'python': random.getstate(),
                     'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
    for name, part in dict(model=model, opt=opt, sched=sched, scaler=scaler, ema=ema).items():
        if part is not None:
            state[name] = part.state_dict()
    tmp = path + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, path)                      # a crash can never leave half a file

def load_checkpoint(path, *, model, opt=None, sched=None, scaler=None, ema=None):
    state = torch.load(path, map_location='cpu')
    for name, part in dict(model=model, opt=opt, sched=sched, scaler=scaler, ema=ema).items():
        if part is not None:
            part.load_state_dict(state[name])
    rng = state['rng']
    torch.set_rng_state(rng['torch']); np.random.set_state(rng['numpy']); random.setstate(rng['python'])
    if rng['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng['cuda'])
    return state['step'], state['extra']

--- use
import tempfile, torch.nn as nn
def make():
    m = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Dropout(0.2), nn.Linear(16, 1))
    return m, torch.optim.AdamW(m.parameters(), lr=1e-2)
def steps(m, o, n):
    out = []
    for _ in range(n):
        loss = (m(torch.randn(8, 4)) ** 2).mean(); o.zero_grad(); loss.backward(); o.step(); out.append(round(loss.item(), 5))
    return out
path = os.path.join(tempfile.mkdtemp(), 'run.pt')
torch.manual_seed(0); a, oa = make(); steps(a, oa, 5)
save_checkpoint(path, step=5, model=a, opt=oa, extra={'note': 'demo'})
print('uninterrupted', steps(a, oa, 3))
b, ob = make()                                  # as after a restart
step, extra = load_checkpoint(path, model=b, opt=ob)
print('resumed      ', steps(b, ob, 3), ' from step', step)

--- what
Stores everything the next training step depends on, and restores it.

--- why
Machines fail and jobs are stopped. A checkpoint with only the weights restarts Adam from zero, repeats data and changes the dropout masks. The curve then has a jump that nobody can explain.

--- how
Every stateful object offers `state_dict()`. The random generators are saved as well. The file is written under a temporary name and then renamed, which is one indivisible operation.

--- when
Every 10 to 30 minutes in long runs. Keep the last few and the best one.

--- params
- `extra`: position in the data, the best score so far, the configuration, the git commit.
- `map_location='cpu'`: loads without needing the memory of the original GPU.

--- mistakes
- [api] Saving `model` itself instead of its `state_dict()`. The file then breaks when the code moves.
- [logic] Forgetting the position in the data loader.
- [logic] Loading the optimiser before the model was moved to its device.

--- performance
With Adam, a checkpoint takes three times the size of the weights. For large models copy to the CPU and write in a background thread.

--- alternatives
For sharing weights use `safetensors`: it cannot execute code when loaded. With `torch.load` pass `weights_only=True` for files from others. Sharded models use `torch.distributed.checkpoint`.

=== template amp-loop
title: Mixed-precision training
group: Precision
node: digits.train

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast

def amp_step(model, opt, scaler, x, y, max_norm=1.0, enabled=True):
    """One step in fp16 on a GPU. With enabled=False it is a normal step."""
    opt.zero_grad(set_to_none=True)
    with autocast(enabled=enabled):              # forward and loss only
        loss = F.cross_entropy(model(x), y)
    scaler.scale(loss).backward()                # gradients of S * loss
    scaler.unscale_(opt)                         # divide by S, so that the norm is the true one
    norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    scaler.step(opt)                             # skipped if a gradient is inf or nan
    scaler.update()                              # adapt S
    return loss.detach(), norm

--- use
use_amp = torch.cuda.is_available()              # False on this device: same code, full precision
device = 'cuda' if use_amp else 'cpu'
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 4)).to(device)
opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
scaler = GradScaler(enabled=use_amp)
x, y = torch.randn(64, 16, device=device), torch.randint(4, (64,), device=device)
for step in range(60):
    loss, norm = amp_step(net, opt, scaler, x, y, enabled=use_amp)
    if step % 20 == 19: print(step + 1, round(loss.item(), 3), 'scale', scaler.get_scale())

--- what
Runs matrix products in 16 bits, sensitive operations in 32, and protects small gradients by scaling the loss.

--- why
Activations take half the memory, and modern GPUs compute matrix products several times faster in 16 bits. Accuracy usually does not change.

--- how
`autocast` chooses the type per operation. Weights stay in `float32`. The scaler multiplies the loss before the backward pass, checks the gradients for `inf`, and skips the step if it finds one.

--- when
Nearly always on a GPU. If it supports `bfloat16`, use that: it needs no scaler.

--- params
- `enabled`: switch for debugging. If a problem disappears in full precision, it is numerical.
- `max_norm`: applied to unscaled gradients.

--- mistakes
- [numerics] Clipping before `unscale_`.
- [dtype] Calling `model.half()` for training. Small updates to the weights are then lost.
- [api] Putting `backward()` inside `autocast`.

--- performance
Look for operations that fall back to `float32`, and for casts back and forth inside small layers. Sizes that are multiples of 8 help the hardware.

--- alternatives
Current PyTorch: `torch.autocast('cuda', dtype=torch.bfloat16)` and `torch.amp.GradScaler('cuda')`. Recent GPUs also train in `fp8` with special libraries.

=== template learning-rate-finder
title: Overfit-one-batch and rate sweep
group: Research
node: measure.train

--- code
import copy
import math
import torch
import torch.nn.functional as F

def sanity_report(model, x, y, rates=(1e-4, 1e-3, 1e-2, 1e-1), steps=60, loss_fn=F.cross_entropy):
    """Answers three questions before a long run. Leaves the model untouched."""
    report = {}
    probe = copy.deepcopy(model)
    loss = loss_fn(probe(x), y)
    loss.backward()
    report['first_loss'] = loss.item()
    report['no_gradient'] = [n for n, p in probe.named_parameters()
                             if p.requires_grad and (p.grad is None or not p.grad.abs().sum() > 0)]
    report['one_batch'] = {}
    for lr in rates:
        m = copy.deepcopy(model)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        for _ in range(steps):
            loss = loss_fn(m(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
        value = loss.item()
        report['one_batch'][lr] = value if math.isfinite(value) else float('inf')
    report['best_rate'] = min(report['one_batch'], key=report['one_batch'].get)
    return report

--- use
import torch.nn as nn, lab
torch.manual_seed(0)
x, y = lab.digits(); x, y = x[:32], y[:32]
net = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
r = sanity_report(net, x, y)
print('first loss', round(r['first_loss'], 2), ' expected', round(math.log(10), 2))
print('parameters without gradient:', r['no_gradient'])
print('loss on one batch:', {k: round(v, 3) for k, v in r['one_batch'].items()}, ' best', r['best_rate'])

--- what
A check of one minute: is the first loss plausible, does every weight get a gradient, can the model memorise one batch, and at which rate?

--- why
If a model cannot memorise 32 examples, there is a bug in the model, the loss or the update. No amount of data or compute will help.

--- how
All experiments run on deep copies. The first loss is compared with $\log \ax{V}$. Then the same batch is trained repeatedly with several rates.

--- when
Before each first run of a new model, after every change to loss or data pipeline, and before asking for a larger machine.

--- params
- `rates`: a grid with factors of 10, or of 3 once you know the region.
- `steps`: enough to see the loss fall near 0.
- `loss_fn`: any function of `(output, target)`.

--- mistakes
- [logic] Leaving dropout or strong weight decay on. Memorising then becomes harder for no reason.
- [concept] Taking the best rate for one batch as the final rate. For the whole data set it is often lower.

--- performance
Costs a few hundred steps on one batch. Run it as an automatic test in your project.

--- alternatives
A range test raises the rate during one run and looks for the point of divergence. For final choices, compare short full runs on validation loss.
