=== session two-averages
title: Two averages explain every optimiser
teaches: average.train
minutes: 28
hook: Momentum, RMSProp, Adam, AdamW: four names, two running averages. You already know what a running average is, so this will be quick.

--- predict
q: You are in a long narrow valley. Across it the gradient flips its sign at every step, along it the gradient is small but always points the same way. What does a running average of the gradients keep?
- [ ] The part across the valley, since it is larger :: Large but alternating numbers cancel in an average. | concept
- [x] The part along the valley :: Yes. What agrees adds up, what disagrees cancels. This is **momentum**, and it needs nothing else.
- [ ] Both parts equally :: An average treats a steady signal and an alternating one very differently. | concept

--- lab optimizers
Take the narrow valley. Race SGD against momentum at the same rate. Then raise the rate until plain SGD diverges. Next, run RMSProp and Adam. Which ones walk straight towards the goal, and which follow the valley floor?

--- text
The first average remembers a **direction**, the second a **size**:

$$m \leftarrow \beta_1 m + (1-\beta_1)\,g$$
$$v \leftarrow \beta_2 v + (1-\beta_2)\,g^2$$

The root $\sqrt v$ says how large gradients usually are for this one weight. Dividing by it gives every weight a step of similar length, whether its gradients are tiny or huge.

--- compare
| Optimiser | Steps along | Divided by |
|---|---|---|
| SGD | $g$ | nothing |
| Momentum | average of $g$ | nothing |
| RMSProp | $g$ | root of average $g^2$ |
| Adam | average of $g$ | root of average $g^2$ |

--- code title="Same valley, four walkers"
import torch
curv = torch.tensor([1., 100.])                    # one flat and one steep direction
def run(make, steps=100):
    w = torch.tensor([5., 1.], requires_grad=True)
    opt = make([w])
    for _ in range(steps):
        loss = 0.5 * (curv * w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return w.detach()
O = torch.optim
for name, make in {'SGD       lr 0.019': lambda p: O.SGD(p, lr=.019), 'SGD       lr 0.021': lambda p: O.SGD(p, lr=.021),
                   'momentum  lr 0.019': lambda p: O.SGD(p, lr=.019, momentum=.9), 'RMSProp   lr 0.1': lambda p: O.RMSprop(p, lr=.1),
                   'Adam      lr 0.1': lambda p: O.Adam(p, lr=.1)}.items():
    w = run(make)
    print(f'{name:20} flat direction {w[0].item():9.4f}   steep direction {w[1].item():9.2e}')

--- reflect
q: Why does SGD break at 0.021 and not at 0.019? And why can Adam use a rate of 0.1 here?
model: The steep direction has curvature 100, and gradient descent is stable only below 2/100 = 0.02. Adam divides each coordinate by the size of its own gradients, so the steep direction no longer dictates the step for everybody. The price is that Adam's rate is a distance. It does not shrink by itself as you come closer to the goal, so you have to lower it over time.

--- fill
q: Complete one step of Adam. Both averages start at 0, so they have to be corrected.
why: The factor $1-\beta^t$ is the share of the average that has been filled so far. The root comes before the small constant.
import torch
g = torch.tensor([1e-3, -50.])
m, v, w, t, lr = torch.zeros(2), torch.zeros(2), torch.zeros(2), 1, 0.01
m = 0.9 * m + [[0.1||(1 - 0.9)]] * g
v = 0.999 * v + 0.001 * [[g ** 2||g * g||g.pow(2)]]
m_hat = m / (1 - 0.9 ** [[t]])
v_hat = v / (1 - 0.999 ** t)
w = w - lr * m_hat / ([[v_hat.sqrt()||v_hat ** 0.5||torch.sqrt(v_hat)]] + 1e-8)
print(w)

--- predict
q: The two gradients were 0.001 and $-50$. The first step came out as $-0.01$ and $+0.01$. What does that mean for you when you choose a learning rate?
- [ ] Small gradients should get larger rates by hand :: Adam does this by itself. That is its point. | concept
- [x] The rate says how far a weight may move in one step, whatever the scale of the loss :: Yes. That is why 0.001 is a sensible start in so many projects, and why SGD rates do not carry over to Adam.
- [ ] Adam ignores the gradients :: It ignores the size of the first one. Over many steps the *consistency* of the gradients decides how far it goes. | concept

--- number
q: With momentum $\beta = 0.9$ in PyTorch's SGD, `v = 0.9 * v + g`. The gradient stays at 1. Which value does `v` approach?
answer: 10
why: $1 + 0.9 + 0.81 + \dots = 1/(1-0.9) = 10$. PyTorch leaves out the factor $(1-\beta)$ here, so switching on momentum makes steps up to ten times longer. Lower the rate when you do it.

--- text
**Weight decay** pulls weights towards 0. If you add $\lambda w$ to the gradient, Adam divides it by $\sqrt v$ too, and weights with large gradients are decayed less than others. **AdamW** applies the decay directly to the weight, outside both averages:

$$w \leftarrow w - \eta\,\lambda\, w - \eta\,\frac{\hat m}{\sqrt{\hat v} + \varepsilon}$$

--- predict
q: You switch from `Adam(weight_decay=0.01)` to `AdamW(weight_decay=0.01)`. What should you expect?
- [ ] The same training run, only the name changed :: They are the same only for $\lambda = 0$. For plain SGD the two kinds of decay do agree. | concept
- [x] A different amount of regularisation, so $\lambda$ has to be tuned again :: Right. The same number means different things in the two formulas.
- [ ] Faster steps :: The cost is the same. | perf

--- problem sgd-with-momentum

=== session size-of-a-step
title: The size of a step
teaches: descend.train sample.train chain.train
minutes: 38
hook: After the architecture, one number decides more than all others: how far you move per step. You will learn to raise it, lower it, steady it and cut it short.

--- code title="Why cool down? A noisy bowl"
import torch, math
def final(schedule, steps=2000, runs=200):
    torch.manual_seed(0)
    w = torch.full((runs,), 5.)
    for t in range(steps):
        g = w + 3 * torch.randn(runs)              # true gradient w, plus noise
        w = w - schedule(t / steps) * g
    return w.pow(2).mean().sqrt().item()
print(f'constant 0.5     distance to the minimum {final(lambda t: .5):.3f}')
print(f'constant 0.01    distance to the minimum {final(lambda t: .01):.3f}')
print(f'cosine 0.5 to 0  distance to the minimum {final(lambda t: .25 * (1 + math.cos(math.pi * t))):.3f}')

--- predict
q: With a constant rate the distance stops shrinking, however long you train. Why?
- [ ] The gradient becomes 0 before the minimum :: The true gradient is $w$, and it is 0 only at the minimum. | concept
- [x] Each step adds fresh noise of size $\eta$ times the noise in the gradient :: Yes. Progress and noise reach a balance. Only a smaller rate lowers the floor, so start large for speed and end small for precision.
- [ ] The rate is too small to arrive :: Then the *smaller* constant rate would end further away. | concept

--- lab schedule
Compare a constant rate with warmup and cosine on the noisy quadratic. Make the warmup very long, then remove it. Where does each schedule spend most of its distance? Find the longest warmup that costs nothing.

--- text
**Why warm up?** In the first steps the weights are random, the loss surface is at its steepest and Adam's averages rest on very few gradients. A full-size step can throw the network into a region from which it recovers slowly. Rising in a straight line over the first few percent of the run is cheap insurance.

--- problem warmup-then-cosine

--- predict
q: You make the batch four times larger. By how much does the noise in the gradient shrink?
- [ ] By a factor of 4 :: The *variance* shrinks by 4. The size of the noise is its root. | math
- [x] By a factor of 2 :: Yes, $1/\sqrt{\ax{B}}$, the law you know from averages. Four times the cost for half the noise.
- [ ] Not at all, only the speed changes :: The batch gradient is an average of examples, and averages get steadier. | concept

--- code title="Measure it on a real network"
import torch, torch.nn as nn, torch.nn.functional as F, lab
torch.manual_seed(0)
x, y = lab.digits(); x = x.flatten(1)
net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
def grad(i):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(F.cross_entropy(net(x[i]), y[i]), net.parameters())])
opt = torch.optim.SGD(net.parameters(), lr=.2)
for step in range(1001):
    if step in (0, 1000):
        full = grad(torch.arange(1500))
        print(f'step {step}: length of the true gradient {full.norm():.3f}')
        for B in (4, 16, 64, 256):
            e = torch.stack([(grad(torch.randint(1500, (B,))) - full).norm() for _ in range(40)]).mean()
            print(f'   batch {B:4}: typical error {e:.3f}   error / signal {e / full.norm():5.1f}')
    i = torch.randint(1500, (64,))
    opt.zero_grad(); F.cross_entropy(net(x[i]), y[i]).backward(); opt.step()

--- reflect
q: Compare step 0 with step 1000. When is a batch of 4 good enough, and when do larger batches earn their cost?
model: At the start the true gradient is long, and with 64 examples the error is about as large as the signal. Later the true gradient has become much shorter. The noise has shrunk too, but less, so the same batch now carries more noise than signal. Larger batches, or a smaller learning rate, are worth more towards the end. Once the error is well below the signal, more examples only repeat what you know.

--- number
q: A run works well with batch 64 and an SGD rate of 0.1. You move to batch 256. The common *linear scaling rule* keeps rate divided by batch constant. Which rate do you try first?
answer: 0.4
tol: 0.001
why: Four times fewer steps per epoch, each four times longer. It is a starting point and not a law: it breaks down once the rate reaches the stability limit. For Adam, many people scale with the square root instead.

--- text
**Clipping.** Now and then one batch gives a gradient a hundred times longer than usual. Treat all gradients as one vector $g$ and shorten it if it is too long:

$$g \leftarrow g\cdot\min\left(1, \frac{c}{\|g\|}\right)$$

The direction stays, the damage is limited.

**Accumulation.** If the batch does not fit into memory, run it in parts and let the gradients add up before you step.

--- parsons
q: One update from four small parts, with clipping. One line does not belong.
why: Clip the finished sum, exactly once. Clipping inside the loop would cut the early parts several times. Dividing by 4 turns a sum of means into the mean of the whole batch.
import torch, torch.nn as nn, torch.nn.functional as F
net, x, y = nn.Linear(8, 3), torch.randn(32, 8), torch.randint(3, (32,))
opt = torch.optim.SGD(net.parameters(), lr=0.1)
opt.zero_grad()
for part in torch.arange(32).chunk(4):
    (F.cross_entropy(net(x[part]), y[part]) / 4).backward()
norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
opt.step()
print(norm)
#x     nn.utils.clip_grad_norm_(net.parameters(), 1.0)

--- predict
q: The four parts hold 5, 40, 12 and 7 real tokens, the rest is padding. You use the mean loss of each part divided by 4. What is wrong?
- [ ] Nothing, accumulation is exact :: It is exact if the weights are right. | math
- [x] A token in the part with 5 tokens counts eight times as much as one in the part with 40 :: Yes. Use the *sum* of losses in each part and divide by 64, the number of real tokens in the whole batch.
- [ ] The gradients should be averaged by the optimiser :: The optimiser takes `.grad` as it is. | api

--- problem clip-by-global-norm

=== session house-calls
title: Diagnose a sick training run
teaches: measure.torch measure.train
minutes: 42
hook: Four patients, four loss curves, four different illnesses. Beginners change settings at random. You will take a pulse, form a suspicion and run one cheap test.

--- code title="Four patients"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); x = x.flatten(1)
def train(patient, steps=150):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    lr, t = 3e-3, y
    if patient == 'A': lr = 1e-5
    if patient == 'B': lr = 0.3
    if patient == 'C': nn.init.constant_(net[0].bias, -20.)
    if patient == 'D': t = y[torch.randperm(1500)]
    opt = torch.optim.Adam(net.parameters(), lr=lr); out = []
    for _ in range(steps):
        i = torch.randint(1500, (64,)); loss = F.cross_entropy(net(x[i]), t[i])
        opt.zero_grad(); loss.backward(); opt.step(); out.append(loss.item())
    return out
for p in 'ABCD':
    c = train(p)
    for s, v in enumerate(c): lab.log(s, **{p: min(v, 4)})
    print(p, ' first', round(c[0], 2), ' highest', round(max(c), 1), ' last 20', round(sum(c[-20:]) / 20, 2))

--- predict
q: Before you look for causes: all four losses end near 2.3. What does that number tell you?
- [ ] The network has learned something, 2.3 is not infinity :: Compare it with a model that ignores its input. | concept
- [x] The network predicts about 1/10 for every class. It has learned nothing about the images :: Yes, $\log 10 \approx 2.30$. Know this number for your task before you start.
- [ ] The labels are wrong :: Possible for one of them. The number alone does not say so. | concept

--- predict
q: Patient B started normally and shot up to a huge loss in the first steps. What is the first suspect?
- [ ] Wrong labels :: Then the loss would hover around 2.3 and not explode. | concept
- [x] The learning rate is far too high :: Yes. An early peak followed by a plateau is typical: a few giant steps ruined the weights, and the network never came back.
- [ ] Too little data :: That shows up as a gap between training and validation. | concept

--- text
A, C and D look alike from outside. The loss curve says *that* something is wrong. To see *what*, look inside the model.

A **forward hook** is a function that PyTorch calls after a module has run. It gets the module, its inputs and its output. You can attach one to any layer, without changing the model's code, and remove it afterwards.

--- code title="Look inside: pulse and blood pressure"
import torch, torch.nn as nn, torch.nn.functional as F, lab
x, y = lab.digits(); x = x.flatten(1)
def examine(name, bias=None, labels=None):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
    if bias is not None: nn.init.constant_(net[0].bias, bias)
    seen = {}
    handles = [m.register_forward_hook(lambda mod, i, o, n=n: seen.update({n: (o == 0).all(0).float().mean().item()}))
               for n, m in net.named_modules() if isinstance(m, nn.ReLU)]
    F.cross_entropy(net(x[:256]), (y if labels is None else labels)[:256]).backward()
    for h in handles: h.remove()
    dead = '  '.join(f'layer {n}: {v:4.0%}' for n, v in seen.items())
    print(f'{name}   dead units  {dead}    gradient of first weight {net[0].weight.grad.norm().item():.4f}')
examine('A')
examine('C', bias=-20.)
examine('D', labels=y[torch.randperm(1500)])

--- predict
q: Which patient has the dead first layer, and why does it never recover?
- [ ] A, because its rate is too small :: A looks perfectly healthy inside. Its gradients are fine. | concept
- [x] C. No unit fires for any example, so no gradient reaches the first weights :: Yes. The bias of $-20$ keeps every unit off. More training cannot help, because the step is exactly 0.
- [ ] D, because of the labels :: Labels have no influence on the forward pass. | concept

--- text
A and D remain. Both have healthy activations and healthy gradients. One cheap test separates them, and it is the most useful test you will ever learn:

**Overfit a single batch.** Take 32 examples and train on nothing else, with a sensible rate. A correct model, loss and optimiser drive the loss to 0 within seconds. If it does not get there, the *code* is broken, and more data will not repair it.

--- predict
q: D has random labels. What does it do in the single-batch test?
- [x] It passes: 32 random labels can be memorised :: Right. So the code is fine, and the problem lies in the data. If training on one batch works and training on everything does not, look at examples and labels with your own eyes.
- [ ] It fails, random labels cannot be learned :: They cannot be *generalised*. Memorising works. | concept
- [ ] It gives nan :: There is no reason for that. The labels are valid class numbers. | numerics

--- code title="The test, as a tool"
import torch, torch.nn as nn, torch.nn.functional as F, lab
def overfit_one_batch(net, x, y, lr=1e-2, steps=150):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(net(x), y); opt.zero_grad(); loss.backward(); opt.step()
    still = [n for n, p in net.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    return loss.item(), still
x, y = lab.digits(); x, y = x[:32].flatten(1), y[:32]
def fresh():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
broken = nn.Sequential(fresh(), nn.Softmax(-1))
deaf = fresh(); nn.init.constant_(deaf[0].bias, -20.)
for name, net, t in (('healthy', fresh(), y), ('random labels', fresh(), y[torch.randperm(32)]), ('softmax twice', broken, y), ('dead layer', deaf, y)):
    loss, still = overfit_one_batch(net, x, t)
    print(f'{name:14} loss {loss:.3f}   parameters without gradient: {still}')

--- compare
| Symptom | First suspect | Cheapest test |
|---|---|---|
| first loss far above $\log \ax{V}$ | scale of the last layer | print the logits' spread |
| flat at $\log \ax{V}$ | dead units, tiny rate, labels | overfit one batch |
| `nan` after a while | rate, overflow, log of 0 | log the gradient norm |
| training falls, validation rises | memorising | more data or regularisation |

--- reflect
q: A colleague says: "The loss is stuck, I will try a bigger model." Write the three questions you ask before any compute is spent.
model: Is the first loss close to log V? Can the model overfit one batch of 32 examples? Do all parameters receive a gradient that is not zero and finite? These take a minute and separate a bug in the code from a problem with the data or the settings. A bigger model repairs none of them.

--- problem activation-probe
