=== session sums-of-noise
title: Why the square root of d is everywhere
teaches: sample.math scale.math noise.math
minutes: 26
hook: Attention divides by a square root. So do weight initialisation, error bars and diffusion models. It is one fact about adding random numbers.

--- predict
q: A game costs 6 coins. You win 50 coins with probability 0.1, and nothing otherwise. Should you play it all day?
- [ ] Yes, 50 is far more than 6 :: You see the 50 one time in ten. The other nine times you pay for nothing. | concept
- [x] No, on average you win 5 and pay 6 :: Right: $0.1\cdot 50 + 0.9\cdot 0 = 5$. This weighted average is the **expectation**, $\mathbb E[X]$.
- [ ] Impossible to say, it is random :: One game is random. The average over many games hardly is. All of machine learning lives on that. | concept

--- text
The expectation is a weighted sum with probabilities as weights:

$$\mathbb E[X] = \sum_x p(x)\,x$$

The **variance** says how far values stray from it: $\mathrm{Var}(X) = \mathbb E[(X - \mu)^2]$. Its square root is the **standard deviation** $\sigma$, which has the same unit as $X$. Multiply $X$ by $a$ and $\sigma$ grows by $|a|$, but the variance by $a^2$.

--- number
q: A fair coin gives $+1$ or $-1$. Its mean is 0. What is its variance?
answer: 1
why: Both outcomes lie at a distance of 1 from the mean, so the squared distance is always 1.

--- predict node="scale.math"
q: Now add 100 such coins. The sum could lie anywhere between -100 and 100. What is its typical size?
- [ ] About 0, because pluses and minuses cancel :: The *average* over many attempts is 0. A single attempt almost never cancels exactly. | concept
- [x] About 10 :: Yes, $\sqrt{100}$. They cancel mostly, but not completely.
- [ ] About 50 :: You would need 75 pluses out of 100. That practically never happens. | math

--- code title="Measure it" node="scale.math"
import torch
for d in (1, 4, 100, 2500):
    coins = torch.randint(2, (4000, d)).float() * 2 - 1     # 4000 attempts with d coins each
    total = coins.sum(1)
    same = coins[:, 0] * d                                  # one coin, counted d times
    print(f'd={d:5}   std of the sum {total.std():6.2f}   sqrt(d) {d ** 0.5:5.1f}   same coin d times {same.std():7.1f}')

--- text
Square a sum and look at the parts: $(X_1 + X_2)^2 = X_1^2 + X_2^2 + 2X_1X_2$. For **independent** variables with mean 0, the mixed term averages to 0. So variances add, and standard deviations do not:

$$\mathrm{Var}(X_1 + \dots + X_d) = d\,\sigma^2 \quad\Rightarrow\quad \text{std} = \sqrt d\,\sigma$$

If the terms move together, the mixed terms survive, and the spread grows like $d$. That was the last column.

--- number node="scale.math"
q: A dot product $q\cdot k$ adds 64 products $q_i k_i$. All entries are independent, with mean 0 and variance 1. What is the standard deviation of $q \cdot k$?
answer: 8
why: The product of two independent variables with mean 0 and variance 1 also has mean 0 and variance 1. Sixty-four of them give a variance of 64, and $\sqrt{64} = 8$. Attention divides by exactly this number.

--- predict node="scale.math"
q: A layer computes $y = \sum_{j=1}^{d} w_j x_j$ with $x_j$ of variance 1. Which spread must the random weights have so that $y$ also has variance 1?
- [ ] Standard deviation 1 :: Then $y$ has variance $d$. After ten layers of width 512 the numbers are $512^5 \approx 3.5\cdot10^{13}$ times too large. | init
- [ ] Standard deviation $1/d$ :: Then the variance is $d\cdot 1/d^2 = 1/d$, and the signal dies out layer by layer. | init
- [x] Standard deviation $1/\sqrt d$ :: Yes: $d \cdot \frac1d \cdot 1 = 1$. That is the core of weight initialisation.

--- code title="Any noise turns into the same bell" node="noise.math"
import torch, lab
print(' terms   within 1 std   within 2 std')
for d in (1, 2, 12):
    x = (torch.rand(50000, d) - 0.5).sum(1)        # flat noise, not bell-shaped at all
    x = x / x.std()
    print(f'{d:5}      {(x.abs() < 1).float().mean():.2f}           {(x.abs() < 2).float().mean():.2f}')
    hist = torch.histc(x, 30, -3, 3)
    for i, h in enumerate(hist):
        lab.log(-3 + 0.2 * i, **{f'{d} terms': h / 10000})
print('  bell      0.68           0.95')

--- text
That bell is the **Gaussian** or normal distribution, $\mathcal N(\mu, \sigma^2)$:

$$p(x) = \frac{1}{\sigma\sqrt{2\pi}}\;e^{-\frac{(x-\mu)^2}{2\sigma^2}}$$

Sums of many small independent effects end up there. And once there, they stay: adding two independent Gaussians gives a Gaussian again, with means added and variances added. Any Gaussian is a stretched and shifted standard one, $x = \mu + \sigma\varepsilon$ with $\varepsilon \sim \mathcal N(0, 1)$.

--- bug
q: This should produce noise with **variance** 9. Tap the wrong line.
fix: x = torch.randn(100000) * var ** 0.5
why: Multiplying by $a$ multiplies the variance by $a^2$. So 9 as a factor gives a variance of 81. Factors are standard deviations. Mixing the two up is the most common bug in diffusion and VAE code.
tag: math
import torch
var = 9.
x = torch.randn(100000) * var  #!
print(x.var())

--- fill node="noise.math"
q: Mix an image with noise so that the variance stays 1, whatever the share of noise. This is the one line at the heart of diffusion models.
why: The factors are $\sqrt{a}$ and $\sqrt{1 - a}$, so the variances are $a$ and $1 - a$. They add up to 1. With the factors $a$ and $1 - a$, the mix in the middle would be too weak: $0.25 + 0.25$.
import torch
image = torch.randn(100000)            # stands for data with variance 1
noise = torch.randn(100000)
for a in (1.0, 0.7, 0.2):
    x = [[a ** 0.5||a**0.5||a**.5||a ** .5]] * image + [[(1 - a) ** 0.5||(1-a)**0.5||(1-a)**.5||(1 - a) ** .5]] * noise
    print(a, round(x.var().item(), 1))

--- reflect
q: Averaging the gradients of 4 times as many examples makes the noise in the gradient smaller. By how much, and why not by 4?
model: By a factor of 2. The sum of n independent noises grows like the square root of n, and the average divides by n, so the noise shrinks like 1 over the square root of n. Four times the work buys half the noise. That is why ever larger batches stop paying off.

--- problem spread-in-your-head

--- problem one-jump-of-noise

--- problem estimate-with-error-bar

=== session surprise-in-nats
title: From scores to surprise
teaches: score.math surprise.math
minutes: 27
hook: Nearly every model you know, from digit classifiers to GPT, is trained on one number: how surprised it was by the truth.

--- predict
q: A network gives three classes the scores 2, 1 and -1. You need probabilities: positive, adding up to 1, higher score means higher probability. Which first step works for **any** scores?
- [ ] Divide each score by their sum :: Here that gives 1, 0.5 and -0.5. A negative probability. If the scores sum to 0 it breaks altogether. | math
- [ ] Cut the negative ones off at 0, then divide by the sum :: If all scores are negative, nothing is left. And a class at 0 gets no signal from which to recover. | grad
- [x] Raise $e$ to each score, then divide by the sum :: Yes. $e^z$ is always positive and grows with $z$. This is **softmax**.

--- text
$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

The raw scores $z$ are called **logits**. The exponential turns *differences* of scores into *ratios* of probabilities: $p_i / p_j = e^{z_i - z_j}$. One point more means about 2.7 times as likely.

The **logarithm** is the way back. $\log$ answers "$e$ to which power gives this?". So $\log e^x = x$, $\log 1 = 0$, and products become sums: $\log(ab) = \log a + \log b$.

--- predict
q: You add 100 to every logit. What happens to the probabilities?
- [ ] They all get closer to 1 :: They have to add up to 1, so they cannot all rise. | math
- [x] Nothing :: Right. $e^{z + 100} = e^{100}e^{z}$, and the common factor cancels. Only differences count. Every numerically stable softmax uses this freedom.
- [ ] The largest one wins even more clearly :: That happens when you *multiply* the logits. Adding leaves the gaps as they are. | concept

--- number
q: Two classes, logits $\log 3$ and $0$. What is the probability of the first?
answer: 0.75
tol: 0.005
why: The ratio is $e^{\log 3 - 0} = 3$ to 1, so $3/4$. With two classes softmax becomes the **sigmoid** of the difference, $\sigma(z_1 - z_2)$.

--- lab sampling
Lower the temperature $\tau$, which divides the logits, towards 0. Then raise it above 2. Say in one sentence what $\tau$ does to the gaps between the logits. Which class never changes its rank?

--- text
Now judge the prediction. The model gave the true class the probability $p$. Its **surprise** is

$$-\log p$$

Certain and right: $-\log 1 = 0$. The less it believed in the truth, the larger the number, without limit. Why a logarithm? Because surprises should add: two independent events have the probability $p\,q$, and $-\log(pq) = -\log p - \log q$. With the natural logarithm the unit is the **nat**.

--- predict node="surprise.math"
q: Model A gives the true class 0.5 every time. Model B gives it 0.99 nine times out of ten, and 0.0001 once. Which model has the lower average surprise?
- [ ] A, because B's one mistake is unforgivable :: It hurts, $-\log 0.0001 = 9.2$. But spread over ten examples it is 0.92. Work out both averages. | math
- [ ] B, by a wide margin, because it is right 90% of the time :: Accuracy would say so. Surprise charges heavily for the confident mistake. | concept
- [x] A, 0.69 against 0.93 :: Yes. $-\log 0.5 = 0.69$, and B pays $(9\cdot 0.01 + 9.21)/10 = 0.93$. Almost all of that is a single overconfident answer.

--- lab losses
Drag the logit of the true class far into the wrong side. Compare the slope of cross-entropy with that of the squared error. Which of them still tells a hopelessly wrong model where to go?

--- text
Let events come from $p$ while the model believes $q$. Three averages of surprise:

- **Entropy** $H(p) = -\sum p\log p$: the surprise that remains even if you know $p$. No model beats it.
- **Cross-entropy** $H(p, q) = -\sum p\log q$: the surprise of someone who believes $q$.
- **KL divergence** $\mathrm{KL}(p\Vert q) = \sum p \log\frac{p}{q}$: the difference, the price of believing the wrong thing. It is never negative, and 0 only if $q = p$.

--- code title="Three numbers for one belief" node="surprise.math"
import torch
p = torch.tensor([0.7, 0.2, 0.1])                    # how the world behaves
beliefs = {'exact': [0.7, 0.2, 0.1], 'no idea': [1/3, 1/3, 1/3], 'overconfident': [0.98, 0.01, 0.01], 'backwards': [0.1, 0.2, 0.7]}
H = -(p * p.log()).sum()
print(f'entropy of the world {H:.2f} nats')
for name, q in beliefs.items():
    q = torch.tensor(q)
    ce = -(p * q.log()).sum()
    print(f'{name:14} cross-entropy {ce:.2f}   KL(p,q) {ce - H:.2f}   KL(q,p) {(q * (q / p).log()).sum():.2f}')

--- number node="surprise.math"
q: A model has to choose among 61 characters and has learned nothing yet: every character gets $1/61$. What is its loss in nats?
answer: 4.11
tol: 0.03
why: $-\log\frac{1}{61} = \log 61 = 4.11$. If a fresh network starts far above this value, its initial logits are too large. It is confident before it has seen anything. Check this number at the beginning of every training run.

--- fill node="surprise.math"
q: Cross-entropy for a batch, straight from the definitions. Fill the gaps.
why: The true distribution puts all its weight on one class, so the sum over classes collapses to one entry per row. Average that over the batch. The entropy of such a distribution is 0, so here cross-entropy and KL are the same number.
import torch
z = torch.randn(4, 5)                      # (B, V) logits
y = torch.tensor([1, 0, 4, 2])             # (B,) true classes
p = z.exp() / z.exp().sum(dim=[[1||-1]], keepdim=True)
loss = -p[torch.arange(4), [[y]]].log().mean()
print(torch.allclose(loss, torch.nn.functional.cross_entropy(z, y)))

--- reflect node="surprise.math"
q: The training loss of a language model stops falling at 1.2 nats per character. Does that mean training has failed?
model: Not necessarily. Cross-entropy is entropy plus KL, and only the KL part can be learned away. Text is truly uncertain, so its entropy is above 0. The loss alone cannot tell you how much is left. You compare with better models or with held-out data to judge that.

--- problem softmax-with-temperature

--- problem entropy-cross-kl

--- problem loss-from-logits

=== session survive-rounding
title: Same formula, different survival rate
teaches: digits.math score.math
minutes: 22
hook: Two lines of code can be equal on paper, and one of them kills your training run at step 40 000. Learn to see which one.

--- code title="A correct formula fails"
import torch
z = torch.tensor([100., 99., 0.])
print('exp   ', z.exp())
print('naive ', z.exp() / z.exp().sum())
print('torch ', z.softmax(0))

--- predict
q: `float32` ends near $3.4\cdot10^{38}$, which is about $e^{88.7}$. The naive version computed `inf / inf`, which is `nan`. Which repair changes nothing in the mathematics?
- [ ] Cap the logits at 80 :: No more `nan`, but 100 and 99 now both become 80 and look equally likely. A wrong answer in place of a loud one. | numerics
- [ ] Add a small number to the denominator :: The denominator is `inf`. A small number does not bring it back. | numerics
- [x] Subtract the largest logit from all of them first :: Yes. Only differences matter, so the result is the same. And now the largest exponential is $e^0 = 1$, so nothing can overflow.

--- text
The most useful function in this chapter is the **log-sum-exp**, a sum whose terms you only know as logarithms:

$$\log\sum_j e^{z_j} = m + \log\sum_j e^{z_j - m}, \quad m = \max_j z_j$$

With it, the logarithm of softmax never leaves the safe range:

$$\log p_i = z_i - \log\sum_j e^{z_j}$$

--- parsons
q: Assemble a stable log-softmax. One line does not belong.
why: Subtract the maximum, then take exponentials, and end with a subtraction. Taking the log of finished probabilities is too late: a probability that has been rounded to 0 has the logarithm minus infinity.
import torch
z = torch.tensor([100., 99., 0.])
m = z.max()
shifted = z - m
log_total = shifted.exp().sum().log()
log_p = shifted - log_total
print(log_p)
#x log_p = z.softmax(0).log()

--- number
q: The logits are $1000$ and $0$, and the true class is the **second**. What is the exact loss $-\log p_2$, to the nearest whole number?
answer: 1000
tol: 0.5
why: $\log p_2 = 0 - \log(e^{1000} + e^0) \approx -1000$. The naive route rounds $p_2$ to 0 and reports `inf`, and the gradient becomes `nan`. The loss is large, but it is an ordinary number.

--- predict
q: The second disease. What does `float32` give for `(1 + 1e-8) - 1`?
- [ ] `1e-8` :: On paper. But the gap above 1 is $1.2\cdot10^{-7}$, so $1 + 10^{-8}$ is rounded back to 1. | numerics
- [x] `0` :: Yes. This is **cancellation**: subtracting two nearly equal numbers leaves only what rounding did not destroy. Here that is nothing.
- [ ] `1.2e-7`, the smallest step :: Rounding goes to the *nearest* number, and that is 1 itself. | numerics

--- code title="Cancellation in the wild"
import torch
x = torch.tensor([1e-3, 1e-5, 1e-8])
print('log(1 + x)   ', torch.log(1 + x))
print('log1p(x)     ', torch.log1p(x))

data = 10000 + torch.randn(1000)               # the true variance is about 1
print('mean of squares minus square of mean:', ((data ** 2).mean() - data.mean() ** 2).item())
print('mean of squared distances:           ', round(((data - data.mean()) ** 2).mean().item(), 2))

--- compare
| Fragile | Robust | What went wrong |
|---|---|---|
| `log(softmax(z))` | `log_softmax(z)` | a zero reached the log |
| `log(1 + x)` | `log1p(x)` | small `x` lost |
| `exp(x) - 1` | `expm1(x)` | cancellation |
| `log(sigmoid(z))` | `-softplus(-z)` | a zero reached the log |
| `mean(x**2) - mean(x)**2` | `mean((x-m)**2)` | cancellation |

--- bug
q: The forward pass is fine: the length of a zero vector is 0. The backward pass gives `nan`. Tap the line to repair.
fix: length = (x.pow(2).sum() + 1e-12).sqrt()
why: The slope of $\sqrt{s}$ is $\frac{1}{2\sqrt s}$, which is infinite at 0. The chain rule multiplies it by $2x = 0$, and `inf * 0` is `nan`. The small constant has to go **inside** the root. Outside, it would not change the slope at all.
tag: numerics
import torch
x = torch.zeros(3, requires_grad=True)
length = x.pow(2).sum().sqrt()  #!
length.backward()
print(x.grad)

--- number
q: Binary cross-entropy for a logit $z$ and a label $y$ can be written as $\max(z, 0) - z y + \log(1 + e^{-|z|})$. Work it out for $z = -200$ and $y = 1$.
answer: 200
tol: 0.01
why: $0 + 200 + \log(1 + e^{-200}) = 200$. The exponent $-|z|$ is never positive, so nothing overflows, and no probability is ever rounded to 0 or 1. PyTorch's `binary_cross_entropy_with_logits` uses this form.

--- reflect
q: You review someone's code and find a `log`, a division and a square root. What do you ask about each?
model: Can the argument reach 0, or the denominator? Can an exponential before it overflow? Is there a subtraction of two nearly equal numbers just before? And for the square root, what does its gradient do at 0? If the answer depends on "the data will never do that", rewrite the formula.

--- problem log-sum-exp

--- problem bce-that-survives

--- problem variance-on-the-fly

=== session what-a-sample-tells
title: 94% against 92%, and other illusions
teaches: hold.math sample.math
minutes: 24
hook: You will spend your career comparing two numbers and deciding whether the difference is real. Most reported improvements are smaller than their own error bar.

--- predict
q: Model A gets 92 of 100 test images right, model B gets 94. You may ship one. What do these numbers tell you?
- [ ] B is better, by two points :: Take another 100 images and the order may well flip. | concept
- [x] Hardly anything. Two images could be luck :: Yes. By the end of this session you can put a number on that luck: about 2.5 points for each score.
- [ ] Nothing at all, a test set always lies :: It does not lie, it is blurry. And you can calculate how blurry. | concept

--- text
A test set is a **sample**. The accuracy you measure is an *estimate* of the accuracy on all images in the world.

Each image is a coin flip that shows "right" with probability $p$ and has variance $p(1-p)$. You average $n$ of them. From the rule for sums, the typical error of an average is

$$\mathrm{SE} = \frac{\sigma}{\sqrt n}$$

the **standard error**. For $p = 0.93$ and $n = 100$ that is $\sqrt{0.93\cdot0.07/100} \approx 0.026$.

--- number
q: Your error bar is 2.6 points with 100 images. How many images do you need for an error bar of 0.26 points?
answer: 10000
why: Ten times narrower needs $10^2 = 100$ times as much data. Precision is expensive. This square root also explains why benchmarks with a few hundred questions cannot separate good models.

--- code title="The same model, 2000 different test sets" node="sample.math"
import torch
true_acc = 0.93
for n in (100, 1000, 10000):
    right = (torch.rand(2000, n) < true_acc).float().mean(1)     # 2000 test sets of size n
    lo, hi = right.sort().values[[50, 1949]]
    print(f'n={n:6}   95% of the scores lie between {lo:.3f} and {hi:.3f}   SE by formula {(true_acc * .07 / n) ** .5:.4f}')

--- text
An **estimator** is a recipe that turns a sample into a guess. It can fail in two ways:

- **Bias**: it is wrong on average, in the same direction every time.
- **Variance**: it changes a lot from sample to sample.

$$\text{expected squared error} = \text{bias}^2 + \text{variance}$$

More data cures variance. It does nothing about bias.

--- predict
q: You estimate a variance from 5 numbers: subtract *their* mean, square, add, divide by 5. Is that right on average?
- [ ] Yes, that is the definition of variance :: It would be, with the *true* mean. You used the mean of the same 5 numbers. | concept
- [x] No, it comes out too small :: Right. Their own mean sits in the middle of these five numbers, closer to them than the true mean does. So every distance is a little too short.
- [ ] No, it comes out too large :: The opposite. The sample mean is precisely the point with the *smallest* sum of squared distances. | math

--- code title="Divide by n or by n - 1?"
import torch
x = torch.randn(50000, 5) * 2                 # true variance 4, samples of 5
ss = ((x - x.mean(1, keepdim=True)) ** 2).sum(1)
print(f'divide by 5: {(ss / 5).mean():.1f} on average')
print(f'divide by 4: {(ss / 4).mean():.1f} on average')
print(f'torch.var default, unbiased=True: {x.var(1).mean():.1f}')

--- text
The effect in this small table is the seed of **overfitting**. Whatever you fit to the data, even a single mean, makes the data look better than it is. The more freely you fit, the worse the illusion.

Next, a real case: polynomials of growing degree, fitted to 12 noisy points of a sine curve. The experiment is repeated with 300 fresh samples, so that bias and variance can be measured separately.

--- code title="Bias and variance, measured"
import torch
torch.manual_seed(0)
D = torch.float64
f = lambda x: torch.sin(3 * x)
grid = torch.linspace(-1, 1, 50, dtype=D)
powers = lambda x, deg: torch.stack([x ** k for k in range(deg + 1)], -1)
print('degree   bias^2   variance   total   error on the 12 points')
for deg in (0, 1, 3, 5, 8):
    preds, train = [], []
    for _ in range(300):
        x = torch.rand(12, dtype=D) * 2 - 1
        y = f(x) + 0.3 * torch.randn(12, dtype=D)
        w = torch.pinverse(powers(x, deg)) @ y
        preds.append(powers(grid, deg) @ w)
        train.append(((powers(x, deg) @ w - y) ** 2).mean())
    P = torch.stack(preds).clamp(-3, 3)
    b2, v = ((P.mean(0) - f(grid)) ** 2).mean(), P.var(0).mean()
    print(f'{deg:4}    {b2:6.3f}    {v:6.3f}   {b2 + v:6.3f}    {torch.stack(train).mean():.3f}')

--- predict
q: Look at the last column and at the total. If you choose the degree by the error on the 12 points you fitted, what do you get?
- [ ] The degree with the best total :: The last column falls without end, while the total turns around in the middle. | concept
- [x] Always the most flexible model, although its total error is among the worst :: Yes. The error on fitted data cannot see variance. This is the reason for held-out data, and it is not a matter of taste.
- [ ] The simplest model :: The simplest has the *largest* error on the 12 points. | concept

--- parsons
q: No formula for the error bar? **Bootstrap**: draw new samples of the same size from your own sample, with replacement, and see how much the result moves. Put it in order. One line does not belong.
why: Each resample must have the full size $n$ and must allow repeats. A permutation contains every value exactly once, so its median never moves, and the interval would have the width 0.
import torch
x = torch.randn(80) * 3 + 10
idx = torch.randint(80, (2000, 80))
medians = x[idx].median(dim=1).values
medians = medians.sort().values
print('median', x.median(), ' 95% interval', medians[50], medians[1949])
#x idx = torch.stack([torch.randperm(80) for _ in range(2000)])

--- reflect
q: Back to 92 against 94 out of 100. Both models saw the *same* 100 images. How would you use that to get a sharper answer?
model: Compare image by image. Images that both get right or both get wrong say nothing about the difference and only add noise. Count only those where exactly one model is right. Three against one proves nothing, 300 against 100 does. Bootstrapping the per-image differences gives an honest interval.

--- problem bootstrap-the-difference

--- problem bias-and-variance
