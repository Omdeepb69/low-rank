=== paper paper-adam
title: Adam: A Method for Stochastic Optimization
authors: Kingma and Ba
year: 2014
url: https://arxiv.org/abs/1412.6980
teaches: average.train
minutes: 75
hook: One learning rate for every weight in every model sounds absurd. This paper made it normal, by dividing each step by a running estimate of the gradient's own size.

--- predict
q: First pass. You multiply the loss by 100 and change nothing else. By how much does the step of plain SGD change, and by how much would you like it to change?
- [ ] 100 times, and that is fine :: The unit of the loss is arbitrary: a sum instead of a mean, bits instead of nats. A good method should not care. | concept
- [x] 100 times, and it should not change at all :: Yes. This is the property to look for in the paper: the size of the step must not depend on the scale of the gradient.
- [ ] Not at all, only the direction matters to SGD :: SGD multiplies the gradient by the rate, length included. | concept

--- text
**Contribution in one line.** Keep a fading average of the gradient and one of its square. Step along the first, divided by the root of the second.

**Known before:** momentum averages gradients. AdaGrad and RMSProp divide by gradient magnitudes.

**New here:** both together, plus a correction for the fact that averages starting at zero are too small at first.

--- text
The lines to implement, one value per parameter:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1)\,g_t$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2)\,g_t^2$$
$$\theta_t = \theta_{t-1} - \eta\,\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)} + \varepsilon}$$

All of $m$, $v$, $g$, $\theta$ have the shape of the parameter. No axis is mixed with another: Adam treats every weight as if it were alone.

--- number
q: At step 1, both corrected averages come from a single gradient, $g = -0.002$. With $\eta = 0.001$ and $\varepsilon \approx 0$, by how much does the weight change?
answer: 0.001
tol: 0.00001
why: $\hat m = g$ and $\sqrt{\hat v} = |g|$, so the ratio is $-1$ and the weight moves by $+\eta$. The size of $g$ has vanished.

--- predict
q: The paper calls $\hat m/\sqrt{\hat v}$ a signal-to-noise ratio. A weight receives gradients $+1, -1, +1, -1, \dots$ for a long time. How large are its steps?
- [x] Close to 0 :: Right. The average gradient cancels to nearly 0, while the average square stays at 1. Adam hardly moves where the gradients disagree.
- [ ] About $\eta$, because every gradient has size 1 :: $\sqrt{\hat v}$ is 1, but the numerator is an average of numbers that cancel. | concept
- [ ] Very large, because $\hat v$ goes to 0 :: The squares do not cancel. $\hat v$ is 1. | math

--- problem adam-moments

--- problem adam-from-the-algorithm

--- predict
q: Now think like a reviewer. Which experiment would show that the bias correction deserves its place in the algorithm?
- [ ] Adam against SGD on several data sets :: That tests the whole method. If Adam wins, you still do not know which part did it. | concept
- [x] Adam with and without the correction, for several values of $\beta_2$ and of the learning rate :: Yes, this is what the paper does in its section 6.4. The effect should grow as $\beta_2$ comes closer to 1. Several rates are needed, because leaving out the correction also changes the effective rate.
- [ ] A proof that the corrected averages are unbiased :: True and useful, but it does not show that the bias hurts training. | concept

--- text
**Reproduce it in miniature.** A small network on the 8 by 8 digits, 200 steps. The numbers are training loss averaged over the last 20 steps.

Write down your guesses first: at which end of the table, small or large rate, will leaving out the correction do damage?

--- code title="Mini reproduction: the correction, on and off"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); x = x.flatten(1)

def train(lr, b2, correct, b1=.9, steps=200):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    ps = list(net.parameters())
    M, V, losses = [torch.zeros_like(p) for p in ps], [torch.zeros_like(p) for p in ps], []
    for t in range(1, steps + 1):
        i = torch.randint(1500, (64,))
        loss = F.cross_entropy(net(x[i]), y[i]); losses.append(loss.item())
        cm, cv = (1 - b1 ** t, 1 - b2 ** t) if correct else (1, 1)
        with torch.no_grad():
            for p, m, v, g in zip(ps, M, V, torch.autograd.grad(loss, ps)):
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                p.sub_(lr * (m / cm) / ((v / cv).sqrt() + 1e-8))
    return sum(losses[-20:]) / 20, max(losses)

print('  lr      b2     corrected  uncorrected  (worst loss without)')
for lr in (1e-3, 1e-2):
    for b2 in (.99, .999, .9999):
        a, (b, worst) = train(lr, b2, True)[0], train(lr, b2, False)
        print(f'{lr:<7} {b2:<7} {a:8.3f} {b:11.3f} {worst:14.2f}')

--- reflect
q: At the small rate the version *without* correction looks better. At the large rate with $\beta_2 = 0.9999$ it is far worse. Explain both with one mechanism.
model: Without the correction, v is far too small for a long time, so every step is too long. The first one is longer by a factor of (1 - b1) / sqrt(1 - b2), which is 10 for b2 = 0.9999. At a rate that is too small, longer steps are a gift. It is a hidden increase of the learning rate, not a better algorithm. At a rate that is already high, they throw the network off. The correction makes the rate mean the same thing for every b2.

--- predict
q: The table seems to say that at $\eta = 0.001$ you should drop the correction. What is the fair comparison?
- [ ] Use more seeds at $\eta = 0.001$ :: More seeds make the same unfair comparison more precise. | concept
- [x] Tune the learning rate separately for both versions, then compare the best of each :: Yes. Any change that alters the effective step size looks good or bad at a fixed rate. Most "better optimiser" claims fail at exactly this point.
- [ ] Compare after ten times more steps :: That helps the slower version, and still mixes two effects. | concept

--- code title="The claim you started with: scale the loss"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); x = x.flatten(1)
def final(make, scale):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = make(net.parameters())
    for _ in range(150):
        i = torch.randint(1500, (64,))
        loss = F.cross_entropy(net(x[i]), y[i])
        opt.zero_grad(); (loss * scale).backward(); opt.step()
    return F.cross_entropy(net(x), y).item()
for scale in (.01, 1, 100):
    a = final(lambda p: torch.optim.Adam(p, lr=3e-3), scale)
    s = final(lambda p: torch.optim.SGD(p, lr=.3), scale)
    print(f'loss x {scale:<5}  Adam {a:6.3f}   SGD {s:6.3f}')

--- problem adamw-as-optimizer

--- text
**What came later.** The convergence proof in the paper has a gap. Reddi and others showed in 2018 a simple convex problem on which Adam does not converge, because $v$ can forget a rare large gradient. Their fix keeps the maximum of $v$. In practice most people kept Adam and lowered the rate over time.

The other correction is the one you have just built: weight decay belongs outside the averages.

--- reflect
q: Name one assumption in Adam that may be wasteful, and an experiment for an afternoon that could test it.
model: Adam keeps two extra numbers per weight and treats each weight on its own. For a matrix, neighbouring weights in a row share an input and often have gradients of similar size. A test is to replace v by one value per row and one per column, as Adafactor does, and to compare the loss at equal steps, each version with its own tuned rate and with several seeds. If the loss is equal, half of the optimiser memory was not needed.
