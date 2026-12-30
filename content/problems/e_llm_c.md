=== problem sequence-logprob
title: Score a whole answer
node: score.llm
also: surprise.llm
stage: component
load: 2/2
minutes: 8
tags: index shape
paper: paper-dpo

--- brief
Preference methods compare complete answers, so they need one number per sequence: the log-probability of the answer given the prompt.

`sequence_logprob(logits, labels)`:

- `logits` $(\ax{B}, \ax{T}, \ax{V})$ come from the full sequence, prompt plus answer.
- `labels` $(\ax{B}, \ax{T})$ are the ids, with `-100` on the prompt and on padding. They are **not** shifted: the logits at $t$ belong to the label at $t+1$.

Return the **sum** of $\log p$ over the answer tokens, shape $(\ax{B},)$.

--- goals
- Pick one entry per row with `gather`
- Survive the marker -100, which is not a valid index

--- starter
import torch

def sequence_logprob(logits, labels):
    raise NotImplementedError

--- solution
import torch

def sequence_logprob(logits, labels):
    logp = logits[:, :-1].log_softmax(-1)                              # (B, T-1, V)
    y = labels[:, 1:]                                                  # (B, T-1)
    keep = y != -100
    picked = logp.gather(-1, y.clamp_min(0)[..., None]).squeeze(-1)    # (B, T-1)
    return (picked * keep).sum(-1)

--- tests
def test_uniform_model():
    y = torch.tensor([[-100, -100, 3, 1], [-100, 2, -100, -100]])
    close(sequence_logprob(torch.zeros(2, 4, 5), y), -torch.log(torch.tensor(5.)) * torch.tensor([2., 1.]), msg='uniform over 5 tokens')

def test_values():
    z, y = torch.randn(3, 6, 7), torch.randint(7, (3, 6)); y[:, :2] = -100
    out = sequence_logprob(z, y)
    shape(out, (3,), 'output')
    close(out, ref.sequence_logprob(z, y), msg='log-probabilities')

def hidden_shift():
    z = torch.zeros(1, 3, 4); z[0, 0, 2] = 30.; z[0, 1, 1] = 30.
    true(sequence_logprob(z, torch.tensor([[-100, 2, 1]])).abs() < 1e-3, 'These logits predict the answer perfectly one step ahead, so the result should be 0. Check the shift.', 'index')

def hidden_gradient_reaches_answers_only():
    z = torch.randn(1, 5, 4, requires_grad=True)
    sequence_logprob(z, torch.tensor([[-100, -100, 1, 2, -100]])).sum().backward()
    eq((z.grad[0].abs().sum(-1) > 0).tolist(), [False, True, True, False, False], 'positions with a gradient')

--- hints
- Cut both tensors first: `logits[:, :-1]` and `labels[:, 1:]`.
- `gather` cannot use -100 as an index. Replace it by any valid id, and remove its effect afterwards with the mask.
- `logp.gather(-1, y.clamp_min(0)[..., None]).squeeze(-1)`.

--- why
The chain rule of probability turns a sequence into a sum:

$$\log p(y \mid x) = \sum_{t} \log p(y_t \mid x, y_{<t})$$

It is the cross-entropy of the answer with the opposite sign, summed instead of averaged.

--- walkthrough
A sum, not a mean, because the product of the conditional probabilities is the probability of the answer. This makes long answers less likely than short ones. DPO only compares *differences* between two models on the same answer, so most of that effect cancels.

--- mistakes
- [index] Forgetting the shift scores every token with the prediction made after it was seen.
- [logic] Averaging over the tokens changes the meaning of the DPO loss.

--- wrong index
import torch
def sequence_logprob(logits, labels):
    keep = labels != -100
    return (logits.log_softmax(-1).gather(-1, labels.clamp_min(0)[..., None]).squeeze(-1) * keep).sum(-1)

=== problem dpo-loss
title: Direct preference optimisation
node: score.llm
also: score.nets
stage: scratch
load: 3/2
minutes: 12
tags: sign numerics grad
paper: paper-dpo

--- brief
You have four tensors of shape $(\ax{B},)$ with sequence log-probabilities: the trained policy on the chosen and on the rejected answer (`pc`, `pr`), and a frozen reference model on the same two answers (`rc`, `rr`).

$$L = -\log \sigma\Big(\beta\big[(\mathtt{pc}-\mathtt{rc}) - (\mathtt{pr}-\mathtt{rr})\big]\Big)$$

`dpo_loss(pc, pr, rc, rr, beta=0.1)` returns `(loss, accuracy)`:

- `loss`: the mean over the batch. It must stay finite for any margin.
- `accuracy`: the share of pairs where the implicit reward $\beta(\log\pi - \log\pi_{ref})$ is higher for the chosen answer, as a float without gradient.
- The reference must receive no gradient.

--- goals
- Implement a preference loss and its numerics
- Read the margin as a difference of implicit rewards

--- starter
import torch
import torch.nn.functional as F

def dpo_loss(pc, pr, rc, rr, beta=0.1):
    raise NotImplementedError

--- solution
import torch
import torch.nn.functional as F

def dpo_loss(pc, pr, rc, rr, beta=0.1):
    better = pc - rc.detach()                     # how much more the policy likes the chosen answer
    worse = pr - rr.detach()
    margin = beta * (better - worse)
    return -F.logsigmoid(margin).mean(), (margin > 0).float().mean().item()

--- tests
def test_no_change_yet():
    a, b = torch.randn(4), torch.randn(4)
    loss, _ = dpo_loss(a, b, a, b)
    close(loss, 0.693147, msg='policy equal to the reference')

def test_direction():
    pc, pr = torch.zeros(3, requires_grad=True), torch.zeros(3, requires_grad=True)
    dpo_loss(pc, pr, torch.zeros(3), torch.zeros(3), 1.0)[0].backward()
    true((pc.grad < 0).all() and (pr.grad > 0).all(), 'A gradient step should raise the chosen and lower the rejected log-probability.', 'sign')

def test_values():
    t = [5 * torch.randn(6) for _ in range(4)]
    a, b = dpo_loss(*t, beta=0.5), ref.dpo_loss(*t, beta=0.5)
    close(a[0], b[0], msg='loss'); close(a[1], b[1], msg='accuracy')

def hidden_large_margins():
    pc = torch.tensor([-5000.], requires_grad=True)
    loss, _ = dpo_loss(pc, torch.tensor([0.]), torch.tensor([0.]), torch.tensor([0.]), 1.0)
    close(loss, 5000.0, msg='a very wrong pair')
    loss.backward()
    close(pc.grad, torch.tensor([-1.0]), msg='gradient of a very wrong pair')

def hidden_reference_is_frozen():
    t = [torch.randn(3, requires_grad=True) for _ in range(4)]
    dpo_loss(*t)[0].backward()
    true(t[2].grad is None and t[3].grad is None, 'The reference model receives a gradient.', 'grad')

--- hints
- First compute two differences, policy minus reference, one for each answer.
- `torch.log(torch.sigmoid(x))` is `-inf` for very negative `x`. Which function does both steps at once?
- Return `-F.logsigmoid(margin).mean()` and the share of positive margins.

--- why
The slope with respect to the margin is $-\sigma(-m)$. A pair that is already ranked correctly by a wide margin gets almost no gradient. A pair that is wrong gets a gradient of size 1 at most. It is logistic regression, with the difference of implicit rewards as its logit.

--- walkthrough
At step 0 policy and reference are equal, so the loss is $\ln 2 = 0.693$, whatever the data. If your first logged value differs, the two models are not the same, or the labels of one of them are shifted.

--- mistakes
- [sign] Exchanging chosen and rejected gives a model that learns to be bad with great confidence.
- [numerics] `log(sigmoid(x))` in two steps.
- [math] Leaving out the reference. Nothing then holds the model near its starting point.

--- faster
The reference values never change. Compute them once for the whole data set and drop the second model from memory.

--- further
- Both log-probabilities often *fall* during DPO, the rejected one faster. Construct numbers for which the loss improves although the chosen answer becomes less likely.

--- wrong sign
import torch
import torch.nn.functional as F
def dpo_loss(pc, pr, rc, rr, beta=0.1):
    m = beta * ((pr - rr.detach()) - (pc - rc.detach()))
    return -F.logsigmoid(m).mean(), (m > 0).float().mean().item()

--- wrong numerics
import torch
import torch.nn.functional as F
def dpo_loss(pc, pr, rc, rr, beta=0.1):
    m = beta * ((pc - rc.detach()) - (pr - rr.detach()))
    return -torch.log(torch.sigmoid(m)).mean(), (m > 0).float().mean().item()

=== problem reinforce-baseline
title: Reinforce what beat the others
node: sample.llm
also: sample.math surprise.nets
stage: component
load: 3/2
minutes: 13
tags: sign grad math

--- brief
You sample `n` actions from one softmax policy and receive a reward for each. Write the surrogate loss whose gradient is the policy gradient.

`reinforce_loss(logits, actions, rewards, baseline=True)`:

- `logits` is $(\ax{V},)$ and requires grad, `actions` is int64 $(n,)$, `rewards` is float $(n,)$ and may itself carry a gradient, which must not be used.
- Without baseline: $-\frac{1}{n}\sum_i r_i \log\pi(a_i)$.
- With baseline: replace $r_i$ by $r_i - b_i$, where $b_i$ is the mean reward of the **other** `n - 1` samples.

Return a 0-D tensor.

--- goals
- Get a gradient through a random choice
- Reduce variance without adding bias

--- starter
import torch

def reinforce_loss(logits, actions, rewards, baseline=True):
    raise NotImplementedError

--- solution
import torch

def reinforce_loss(logits, actions, rewards, baseline=True):
    r = rewards.detach()
    if baseline:
        n = r.numel()
        others = (r.sum() - r) / (n - 1)               # leave-one-out mean
        r = r - others
    logp = logits.log_softmax(-1)[actions]             # (n,)
    return -(r * logp).mean()

--- tests
def grad(fn, logits, *a, **k):
    z = logits.clone().requires_grad_(True)
    fn(z, *a, **k).backward()
    return z.grad

def test_direction():
    g = grad(reinforce_loss, torch.zeros(3), torch.tensor([0, 1]), torch.tensor([1., 0.]))
    true(g[0] < 0 and g[1] > 0, 'A step against this gradient should make the rewarded action more likely.', 'sign')

def test_values():
    z, a, r = torch.randn(5), torch.randint(5, (8,)), torch.randn(8)
    close(reinforce_loss(z, a, r, baseline=False), ref.reinforce_loss(z, a, r, baseline=False), msg='without baseline')
    close(reinforce_loss(z, a, r), ref.reinforce_loss(z, a, r), msg='with baseline')

def test_a_constant_bonus_changes_nothing():
    z, a, r = torch.randn(5), torch.randint(5, (8,)), torch.randn(8)
    close(grad(reinforce_loss, z, a, r + 100), grad(reinforce_loss, z, a, r), tol=1e-3, msg='gradient after adding 100 to every reward')

def hidden_unbiased():
    z = torch.tensor([0.5, 0.0, -0.5]); R = torch.tensor([1., 0., 3.])
    p = z.softmax(-1)
    exact = -(p * (R - (p * R).sum()))                 # gradient of minus the expected reward
    g = torch.zeros(3)
    for i in range(3):                                 # every possible pair of samples, weighted by its chance
        for j in range(3):
            g += p[i] * p[j] * grad(reinforce_loss, z, torch.tensor([i, j]), R[torch.tensor([i, j])])
    close(g, exact, msg='expected gradient over all pairs of samples')

def hidden_rewards_are_constants():
    r = torch.randn(4, requires_grad=True); z = torch.zeros(3, requires_grad=True)
    reinforce_loss(z, torch.tensor([0, 1, 2, 0]), r).backward()
    true(r.grad is None, 'The gradient flows into the rewards.', 'grad')

--- hints
- The random draw has no derivative, but $\log\pi(a_i)$ has one. Weight it with the reward.
- The mean of the others is `(r.sum() - r) / (n - 1)`.
- You minimise a loss and want more reward, so there is a minus sign.

--- why
$$\nabla\, \mathbb{E}_{a\sim\pi}[r(a)] = \mathbb{E}\big[r(a)\,\nabla\log\pi(a)\big]$$

follows from $\nabla\pi = \pi\,\nabla\log\pi$. Subtracting any $b$ that does not depend on $a$ changes nothing on average, because $\mathbb{E}[\nabla\log\pi(a)] = \nabla\sum_a\pi(a) = 0$. It does change the variance, often enormously.

--- walkthrough
Why leave one out? The plain mean contains $r_i$ itself, so it depends on $a_i$. The estimate then shrinks by the factor $(n-1)/n$. That is harmless for large $n$, but the clean version costs nothing.

--- mistakes
- [sign] Forgetting the minus.
- [grad] Differentiating through the reward or the baseline.
- [math] Dividing by `n` instead of `n - 1`.

--- further
- Measure the variance of the gradient with and without baseline when all rewards lie between 100 and 101.

--- wrong math
import torch
def reinforce_loss(logits, actions, rewards, baseline=True):
    r = rewards.detach()
    if baseline: r = r - r.mean()
    return -(r * logits.log_softmax(-1)[actions]).mean()

--- wrong sign
import torch
def reinforce_loss(logits, actions, rewards, baseline=True):
    r = rewards.detach()
    if baseline: r = r - (r.sum() - r) / (r.numel() - 1)
    return (r * logits.log_softmax(-1)[actions]).mean()

=== problem gae
title: Who deserves the credit?
node: sample.llm
also: average.math
stage: scratch
load: 3/3
minutes: 16
tags: index math

--- brief
PPO judges each step by an **advantage**: how much better things went than the value function expected. Generalised advantage estimation blends short and long looks ahead:

$$\delta_t = r_t + \gamma V_{t+1} - V_t \qquad A_t = \delta_t + \gamma\lambda A_{t+1}$$

`gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95)`:

- `rewards`, `values`, `dones` are $(\ax{T}, \ax{B})$: `T` steps of `B` parallel environments or answers. `last_value` is $(\ax{B},)$, the value after the final step.
- `dones[t] == 1` means that the episode ended **with** step `t`. Nothing after it may flow back across this point.

Return `(advantages, returns)`, both $(\ax{T}, \ax{B})$, with `returns = advantages + values`. One loop over time is fine.

--- goals
- Implement a backward recursion with resets
- See the trade between bias and variance in one number

--- starter
import torch

def gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    raise NotImplementedError

--- solution
import torch

def gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    adv = torch.zeros_like(rewards)
    running, next_value = torch.zeros_like(last_value), last_value
    for t in reversed(range(len(rewards))):
        alive = 1.0 - dones[t].float()                                     # 0 cuts the future off
        delta = rewards[t] + gamma * next_value * alive - values[t]
        running = delta + gamma * lam * alive * running
        adv[t], next_value = running, values[t]
    return adv, adv + values

--- tests
def data(T=6, B=3):
    return torch.randn(T, B), torch.randn(T, B), torch.zeros(T, B), torch.randn(B)

def test_lambda_zero_is_one_step():
    r, v, d, last = data()
    nxt = torch.cat([v[1:], last[None]])
    close(gae(r, v, d, last, 0.9, 0.0)[0], r + 0.9 * nxt - v, msg='lambda = 0')

def test_lambda_one_is_the_full_return():
    r, v, d, _ = data(3, 1)
    last = torch.zeros(1)
    g = r[0] + 0.5 * r[1] + 0.25 * r[2]
    close(gae(r, v, d, last, 0.5, 1.0)[1][0], g, msg='return at step 0 with lambda = 1')

def test_values():
    r, v, d, last = data(20, 4)
    d = (torch.rand(20, 4) < 0.2).float()
    a, b = gae(r, v, d, last), ref.gae(r, v, d, last)
    close(a[0], b[0], msg='advantages'); close(a[1], b[1], msg='returns')

def hidden_episodes_do_not_mix():
    r, v, d, last = data(6, 1); d[2] = 1
    r2 = r.clone(); r2[3:] += 100
    true(torch.allclose(gae(r, v, d, last)[0][:3], gae(r2, v, d, last)[0][:3]), 'Rewards of the next episode change the advantages of the finished one.', 'leak')

--- hints
- Walk backwards. At step `t` you need only two things from the future: the next value and the running advantage.
- `alive = 1 - dones[t]` multiplies both of them.
- The next value of step `t` is `values[t + 1]`, and `last_value` for the final step.

--- why
$A_t = \sum_{k}(\gamma\lambda)^k\,\delta_{t+k}$ is a fading average of one-step surprises. With $\lambda = 0$ you trust the value function completely: low variance, but biased when it is wrong. With $\lambda = 1$ you trust only the rewards that really came: no bias, much noise.

--- walkthrough
For language models an episode is one answer and usually only the last token receives a reward. The recursion then carries this single number backwards over the tokens, corrected at each step by what the value head already expected.

--- mistakes
- [index] Using `dones[t + 1]`. The flag belongs to the step that ended the episode.
- [math] Resetting the running sum but still adding $\gamma V_{t+1}$ across the boundary.

--- further
- Compare the variance of the advantages for $\lambda = 0, 0.95, 1$ with a value function that is constantly zero.

--- wrong
import torch
def gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    adv = torch.zeros_like(rewards); run, nxt = 0 * last_value, last_value
    for t in reversed(range(len(rewards))):
        run = rewards[t] + gamma * nxt - values[t] + gamma * lam * (1 - dones[t]) * run
        adv[t], nxt = run, values[t]
    return adv, adv + values

=== problem ppo-clip
title: Take a step, but not a leap
node: sample.llm
also: score.math
stage: component
load: 3/2
minutes: 12
tags: sign math grad

--- brief
The samples came from an older policy. The ratio $\rho = \pi_{new}/\pi_{old}$ corrects for that, but a large ratio makes the estimate useless. PPO clips it:

$$L = -\mathrm{mean}\Big(\min\big(\rho A,\ \mathrm{clip}(\rho, 1-\epsilon, 1+\epsilon)\,A\big)\Big)$$

`ppo_loss(logp_new, logp_old, adv, eps=0.2)`, all inputs $(n,)$. Return `(loss, info)` where `info` is a dict of floats:

- `'clipped'`: the share of samples with $|\rho - 1| > \epsilon$.
- `'kl'`: the estimate $\mathrm{mean}\big((\rho - 1) - \log\rho\big)$ of $KL(\pi_{old}\,\|\,\pi_{new})$, which is never negative.

Only `logp_new` may receive a gradient.

--- goals
- See what the minimum does for each sign of the advantage
- Log the two numbers that tell you whether PPO is healthy

--- starter
import torch

def ppo_loss(logp_new, logp_old, adv, eps=0.2):
    raise NotImplementedError

--- solution
import torch

def ppo_loss(logp_new, logp_old, adv, eps=0.2):
    logp_old, adv = logp_old.detach(), adv.detach()
    log_ratio = logp_new - logp_old
    ratio = log_ratio.exp()
    plain = ratio * adv
    clipped = ratio.clamp(1 - eps, 1 + eps) * adv
    loss = -torch.min(plain, clipped).mean()
    with torch.no_grad():
        info = {'clipped': ((ratio - 1).abs() > eps).float().mean().item(),
                'kl': (ratio - 1 - log_ratio).mean().item()}
    return loss, info

--- tests
def slope(ratio, adv):
    new = torch.tensor([float(ratio)]).log().requires_grad_(True)
    ppo_loss(new, torch.zeros(1), torch.tensor([float(adv)]))[0].backward()
    return new.grad.item()

def test_same_policy():
    a = torch.randn(5); lp = torch.randn(5)
    loss, info = ppo_loss(lp, lp, a)
    close(loss, -a.mean(), msg='loss when nothing has changed')
    close(info['kl'], 0.0, msg='kl'); close(info['clipped'], 0.0, msg='clipped')

def test_a_good_action_stops_pulling():
    true(slope(1.1, 1) < 0, 'Inside the clip range a good action should become more likely.', 'sign')
    true(slope(1.5, 1) == 0, 'A good action that is already 50% more likely should give no gradient.', 'math')

def test_mistakes_can_be_undone():
    true(slope(1.5, -1) > 0, 'A bad action that became more likely must still be pushed down. Take the minimum of both terms.', 'math')

def hidden_values():
    n, o, a = -torch.rand(30), -torch.rand(30), torch.randn(30)
    x, y = ppo_loss(n, o, a, 0.1), ref.ppo_loss(n, o, a, 0.1)
    close(x[0], y[0], msg='loss'); close(x[1]['clipped'], y[1]['clipped'], msg='clipped'); close(x[1]['kl'], y[1]['kl'], msg='kl')

--- hints
- Compute the ratio as `(logp_new - logp_old).exp()`, never by dividing probabilities.
- Clamp the ratio, not the product with the advantage.
- `torch.min(a, b)` works elementwise on two tensors.

--- why
The minimum is a pessimistic bound. Take $A > 0$: beyond $1+\epsilon$ the objective is flat, so there is no further reward for moving away. Take $A < 0$ and a ratio that grew by accident: the plain term is the smaller one and its gradient pulls the ratio back. Clipping alone, without the minimum, would leave this mistake in place.

--- walkthrough
A clip share around 0.1 to 0.3 is usual. Near zero the steps are timid. If it climbs together with the KL, the old samples no longer describe the current policy and it is time to draw new ones.

--- mistakes
- [math] Dropping the minimum.
- [grad] Letting the advantage carry a gradient into the value network through the policy loss.
- [sign] `torch.max`, which turns the pessimistic bound into an optimistic one. (It is right if you move the minus sign inside first.)

--- further
- Plot the objective against the ratio for $A=1$ and $A=-1$.

--- wrong math
import torch
def ppo_loss(logp_new, logp_old, adv, eps=0.2):
    lr = logp_new - logp_old.detach()
    r = lr.exp()
    loss = -(r.clamp(1 - eps, 1 + eps) * adv.detach()).mean()
    return loss, {'clipped': ((r - 1).abs() > eps).float().mean().item(), 'kl': (r - 1 - lr).mean().item()}

=== problem grpo-loss
title: Grade answers on a curve
node: sample.llm
also: average.math
stage: combine
load: 4/3
minutes: 17
tags: math mask index numerics

--- brief
GRPO (DeepSeekMath, 2024) removes the value network. For each prompt it samples a group of `G` answers and compares each with its group.

- `advantage(rewards, eps=1e-6)`: `rewards` is $(\ax{B}, G)$. Subtract the group mean and divide by the group standard deviation (population form, `unbiased=False`) plus `eps`.
- `grpo_loss(logp_new, logp_old, rewards, mask, clip=0.2)`: the log-probabilities and the 0/1 `mask` are $(\ax{B}, G, \ax{T})$, one entry per answer token. Apply the clipped PPO objective to every token, using the advantage of its answer. Average over the real tokens **of each answer**, then over all answers. Return the negative.

Leave out the KL term of the paper. Gradients flow only into `logp_new`. An answer without tokens counts as 0.

--- goals
- Combine group statistics, clipping and masked means
- Keep three axes apart: prompts, answers, tokens

--- starter
import torch

def advantage(rewards, eps=1e-6):
    raise NotImplementedError

def grpo_loss(logp_new, logp_old, rewards, mask, clip=0.2):
    raise NotImplementedError

--- solution
import torch

def advantage(rewards, eps=1e-6):
    r = rewards.detach()
    return (r - r.mean(1, keepdim=True)) / (r.std(1, unbiased=False, keepdim=True) + eps)

def grpo_loss(logp_new, logp_old, rewards, mask, clip=0.2):
    a = advantage(rewards)[..., None]                                # (B, G, 1): one value per answer
    ratio = (logp_new - logp_old.detach()).exp()
    each = torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a) # (B, G, T)
    per_answer = (each * mask).sum(-1) / mask.sum(-1).clamp_min(1)   # (B, G)
    return -per_answer.mean()

--- tests
def test_advantage():
    a = advantage(torch.tensor([[1., 0., 0., 1.], [5., 5., 5., 5.]]))
    close(a, torch.tensor([[1., -1., -1., 1.], [0., 0., 0., 0.]]), tol=1e-3, msg='advantage')

def test_direction():
    new = torch.full((1, 2, 3), -1.0, requires_grad=True)
    grpo_loss(new, new.detach(), torch.tensor([[1., 0.]]), torch.ones(1, 2, 3)).backward()
    true((new.grad[0, 0] < 0).all() and (new.grad[0, 1] > 0).all(), 'Tokens of the better answer should become more likely.', 'sign')

def test_padding_does_not_matter():
    n, o, r = -torch.rand(2, 3, 5), -torch.rand(2, 3, 5), torch.rand(2, 3)
    m = torch.ones(2, 3, 5); m[..., 3:] = 0
    n2 = n.clone(); n2[..., 3:] = 7
    true(torch.allclose(grpo_loss(n, o, r, m), grpo_loss(n2, o, r, m)), 'Masked tokens change the loss.', 'mask')

def hidden_long_answers_do_not_dominate():
    n, o = -torch.rand(1, 2, 50), -torch.rand(1, 2, 50)
    m = torch.ones(1, 2, 50); m[0, 0, 2:] = 0
    r = torch.tensor([[1., 0.]])
    close(grpo_loss(n, o, r, m), ref.grpo_loss(n, o, r, m), msg='answers with 2 and 50 tokens')

def hidden_empty_answer():
    x = torch.zeros(1, 2, 3); m = torch.ones(1, 2, 3); m[0, 1] = 0
    true(torch.isfinite(grpo_loss(x, x, torch.tensor([[1., 0.]]), m)), 'An answer without tokens gives nan.', 'numerics')

--- hints
- The group axis is 1. Keep it with `keepdim=True`, so that the statistics broadcast.
- Add a token axis to the advantage: `[..., None]`.
- First `sum(-1) / mask.sum(-1)`, then `.mean()`. Averaging all tokens at once is another loss.

--- why
The group mean is the baseline: it estimates the value of the prompt from the samples themselves, which is what the value network did in PPO. If all answers of a group get the same reward the advantage is zero, and the prompt teaches nothing. So prompts that are always solved, or never, are wasted work.

--- walkthrough
Why average per answer first? Otherwise an answer of 2000 tokens would weigh a hundred times more than one of 20, only because it is long.

--- mistakes
- [index] Taking the mean over axis 0 compares answers to *different* prompts.
- [math] Averaging over all tokens at once.
- [numerics] No `eps`: a group with equal rewards divides zero by zero.

--- further
- Rewards of 0 and 1 with one success in 8: what is the advantage of the success? And with 7 successes? What does this say about rare discoveries?

--- wrong
import torch
def advantage(rewards, eps=1e-6):
    r = rewards.detach()
    return (r - r.mean(1, keepdim=True)) / (r.std(1, unbiased=False, keepdim=True) + eps)
def grpo_loss(logp_new, logp_old, rewards, mask, clip=0.2):
    a = advantage(rewards)[..., None]
    q = (logp_new - logp_old.detach()).exp()
    e = torch.min(q * a, q.clamp(1 - clip, 1 + clip) * a)
    return -(e * mask).sum() / mask.sum().clamp_min(1)
