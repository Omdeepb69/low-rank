=== session few-directions
title: Every matrix is a few directions, sorted by importance
teaches: embed.math rank.math
minutes: 28
hook: One theorem explains recommendation systems, image compression, LoRA and why embeddings work. You can see it in a multiplication table.

--- predict
q: Three word vectors: $a = (1, 2)$, $b = (10, 20)$, $c = (2, -1)$. A dot product multiplies matching entries and adds. Compute $a\cdot b$ and $a \cdot c$. What do they say?
- [ ] $b$ and $c$ are equally similar to $a$, because all are different :: $a\cdot b = 50$ and $a \cdot c = 0$. That is a very different answer. | math
- [x] $b$ points the same way as $a$, and $c$ has nothing to do with it :: Yes. $b$ is $a$ stretched by 10. $c$ stands at a right angle to $a$, and a right angle always gives 0.
- [ ] $b$ is 50 times more similar to $a$ than $c$ is :: 0 times 50 is still 0. Also, the 50 mixes two things: direction and length. | concept

--- text
The dot product has a second face:

$$a\cdot b = \lVert a\rVert\,\lVert b\rVert\,\cos\theta$$

$\lVert a\rVert$ is the length, the square root of $a\cdot a$. $\cos\theta$ is 1 for the same direction, 0 for a right angle, and -1 for opposite directions.

Divide the lengths away and you get **cosine similarity**, which compares direction only. If $u$ has length 1, then $a\cdot u$ is how far $a$ reaches along $u$, and $(a\cdot u)\,u$ is the shadow of $a$ on that line, its **projection**.

--- lab embedding
Make one vector three times longer without turning it. Which of the three measures change, and which does not? Then find a pair where the dot product and the cosine disagree about who is the nearest neighbour.

--- number node="embed.math"
q: Project $a = (3, 4)$ onto the direction $(1, 1)$. First make the direction one unit long: $u = (1, 1)/\sqrt 2$. What is the first entry of the projection $(a\cdot u)\,u$?
answer: 3.5
tol: 0.01
why: $a\cdot u = 7/\sqrt2$, and multiplying by $u$ gives $7/2$ in both entries: $(3.5, 3.5)$. What is left, $(-0.5, 0.5)$, stands at a right angle to $u$. Splitting a vector into a part along a direction and a rest is the move behind everything that follows.

--- predict node="rank.math"
q: Write the multiplication table from 1 to 9 as a $9\times 9$ matrix. Row 3 is `3, 6, 9, ...`. How many independent directions do its rows use?
- [ ] 9, one for each row :: The rows are all different, but look at how they differ: row 3 is 3 times row 1. | concept
- [x] 1, because every row is a multiple of the first :: Exactly. Its **rank** is 1. Eighty-one numbers, and all of it is one column times one row.
- [ ] 81, one for each entry :: The rank can never exceed the smaller side. Here it is far below even that. | concept

--- text
Real matrices are rarely that simple, but they are often *nearly* that simple. The **singular value decomposition** splits any matrix into rank 1 pieces, most important first:

$$A = \sigma_1 u_1 v_1^{\top} + \sigma_2 u_2 v_2^{\top} + \dots$$

Each $v_i$ is an input direction, each $u_i$ an output direction, all of length 1 and at right angles within their group. $\sigma_i \ge 0$ says how much $A$ stretches along that direction. In matrix form, $A = U\Sigma V^{\top}$.

Stop after $r$ pieces and you have the best rank $r$ copy of $A$ that exists.

--- code title="A table, a noisy table, and pure noise" node="rank.math"
import torch
n = torch.arange(1., 10.)
table = torch.outer(n, n)
for name, A in [('table', table), ('table + noise', table + torch.randn(9, 9)), ('noise only', torch.randn(9, 9))]:
    U, S, Vh = torch.linalg.svd(A)
    print(f'{name:14}', ' '.join(f'{s:.1f}' for s in S))

--- lab lowrank
Reduce the rank until the picture is just recognisable. Note the share of numbers you are still storing. Then try random noise at the same rank. Why does it look so much worse?

--- number node="rank.math"
q: A $512\times 512$ matrix is stored as two factors of rank 16, one of $512\times 16$ and one of $16 \times 512$. How many numbers is that?
answer: 16384
why: $2\cdot 512\cdot 16 = 16\,384$ instead of 262 144. That is one sixteenth. LoRA trains exactly such a pair.

--- text
**Eigenvectors** are the related idea for square matrices: directions that $A$ only stretches, $A v = \lambda v$, without turning them. For a symmetric matrix such as $X^{\top}X$ they stand at right angles, and they are the $v_i$ from the SVD of $X$, with $\lambda_i = \sigma_i^2$.

**PCA** uses this on data. Subtract the mean of each column, take the SVD, and keep the first few $v_i$. These are the directions along which the data varies most.

--- code title="How many directions do handwritten digits need?" node="rank.math"
import torch, lab
x, y = lab.digits()
X = x.flatten(1)                             # (1500, 64)
Z = X - X.mean(0)
U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
share = (S ** 2).cumsum(0) / (S ** 2).sum()
rand = torch.linalg.qr(torch.randn(64, 64)).Q
for r in (1, 2, 5, 10, 20, 40):
    lost = Z - Z @ rand[:, :r] @ rand[:, :r].T
    print(f'{r:2} directions   PCA keeps {share[r-1]:.0%}   random ones keep {1 - (lost**2).sum() / (Z**2).sum():.0%}')
    lab.log(r, pca=share[r-1], random=1 - (lost**2).sum() / (Z**2).sum())
lab.show(Vh[0].view(8, 8), 'first direction')

--- bug
q: This PCA should find the direction in which the points spread, which is along $(1, -1)$. It returns a direction near $(1, 1)$. Tap the wrong line.
fix: Z = X - X.mean(0)
why: Without centring, the largest "variation" is the distance of the whole cloud from the origin. The first direction then points at the mean, not along the spread.
tag: math
import torch
t = torch.randn(500, 1)
X = torch.tensor([[10., 10.]]) + t * torch.tensor([[1., -1.]]) + 0.1 * torch.randn(500, 2)
Z = X  #!
U, S, Vh = torch.linalg.svd(Z, full_matrices=False)
print(Vh[0])

--- reflect node="rank.math"
q: In the digits experiment, a handful of PCA directions kept far more than the same number of random ones. What does that tell you about images of digits, and when would PCA not help?
model: The 64 pixels are not independent. Neighbouring pixels rise and fall together, so the images live close to a much smaller space. PCA cannot help when every direction carries the same variance, like pure noise, or when the structure is curved, because it only finds straight directions.

--- problem project-and-remove

--- problem power-iteration

--- problem pca-from-svd

=== session nudge-the-input
title: Nudge the input, watch the output
teaches: compose.math slope.math
minutes: 22
hook: Training a network means asking one question a billion times: if I change this number a little, does the error go up or down?

--- number node="compose.math"
q: $f(x) = 2x$ and $g(x) = x + 3$. Compute $f(g(4))$.
answer: 14
why: Start inside: $g(4) = 7$, then $f(7) = 14$. The other order gives $g(f(4)) = 11$. The order matters, and nested notation is read from the inside out.

--- predict node="compose.math"
q: Mathematicians write $f(g(x))$ as $(f\circ g)(x)$, "f after g". Now stack 100 functions of the form $x \mapsto a x + b$, each with its own $a$ and $b$. What can the whole stack do that one of them cannot?
- [ ] Bend: a hundred lines can approximate a curve :: Put one line into another: $a_2(a_1 x + b_1) + b_2 = (a_2 a_1)x + (a_2 b_1 + b_2)$. Still a line. | concept
- [x] Nothing. The stack is again a single line :: Right. Depth is worthless without a bend between the layers. That is the entire reason activation functions exist.
- [ ] It has 200 numbers, so it can represent 200 times as much :: It has 200 numbers and only two of their combinations matter. | concept

--- code title="Nudge" node="slope.math"
f = lambda x: x ** 2
for x in (1., 3., -2.):
    for h in (1., 0.1, 0.001):
        print(f'x={x:4}  h={h:<6} change per unit = {(f(x + h) - f(x)) / h:.3f}')

--- predict
q: As $h$ shrinks, the numbers settle down. What is the slope of $x^2$ at any point $x$?
- [ ] $x$ :: At 3 the numbers approach 6, not 3. | math
- [x] $2x$ :: Yes: 2, 6 and -4. The sign carries the message. At $x = -2$ moving right makes the output *smaller*.
- [ ] $x^2$ :: At 3 that would be 9. | math

--- text
Why $2x$? Do the nudge with algebra:

$$\frac{(x+h)^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h$$

Let $h$ go to 0 and $2x$ remains. That limit is the **derivative**, written $f'(x)$ or $\frac{df}{dx}$. Use it as a forecast: $f(x + h) \approx f(x) + f'(x)\,h$. Close to a point, every smooth function is a line.

--- compare
| Function | Slope | Worth noticing |
|---|---|---|
| $x^n$ | $n\,x^{n-1}$ | $x^2 \to 2x$ |
| $e^x$ | $e^x$ | its own slope |
| $\log x$ | $1/x$ | steep near 0 |
| $\sigma(x) = \frac{1}{1+e^{-x}}$ | $\sigma(1-\sigma)$ | reuses the output |
| $\tanh x$ | $1 - \tanh^2 x$ | reuses the output |

--- number
q: The sigmoid gives $\sigma(0) = 0.5$. What is the largest slope that a sigmoid can have?
answer: 0.25
why: $\sigma(1-\sigma)$ is largest at $\sigma = 0.5$, which gives $0.25$. Remember this number. Send an error back through ten sigmoids and each one shrinks it at least fourfold.

--- lab activations
Drag the input to the far right for sigmoid, tanh and ReLU. Which slopes die? Then find the place where the slope of ReLU jumps.

--- text
With many inputs, nudge one and hold the others still. That gives one slope per input, the **partial derivatives** $\frac{\partial f}{\partial x_i}$. All of them together form the **gradient** $\nabla f$, an array with the same shape as the input.

For $f(x, y) = x^2 + 3y$ the gradient is $(2x,\ 3)$. It points in the direction in which $f$ grows fastest, and its length says how fast.

--- predict
q: A loss is one number. It depends on a weight matrix $W$ of shape $(3, 5)$. What is the shape of the gradient with respect to $W$?
- [ ] $(1)$, one slope for one loss :: Every weight can be nudged on its own, and each nudge has its own effect. | shape
- [x] $(3, 5)$, one slope per weight :: Always. A gradient has the shape of the thing you are allowed to change. That is what makes $W - \eta\nabla W$ possible.
- [ ] $(5, 3)$, transposed :: Some textbooks lay it out that way. Code never does, because weight and gradient have to line up. | shape

--- code title="How small should the nudge be?"
import math, lab
f, x, true = math.sin, 1.0, math.cos(1.0)
print('log10 h   one-sided error   two-sided error')
for k in range(1, 13):
    h = 10.0 ** -k
    one = abs((f(x + h) - f(x)) / h - true)
    two = abs((f(x + h) - f(x - h)) / (2 * h) - true)
    print(f'{-k:6}     {one:.0e}             {two:.0e}')
    lab.log(-k, one_sided=math.log10(one), two_sided=math.log10(two))

--- reflect
q: Read the table from top to bottom. The error first falls and then rises again. Why? And why is the two-sided version so much better?
model: For large h the function is not yet a line, so the forecast is off. For tiny h, f(x+h) and f(x) agree in almost every digit, and subtracting leaves mostly rounding noise, which is then divided by a tiny number. Stepping to both sides cancels the error from the curvature, so a larger and safer h is accurate enough.

--- problem merge-affine

--- problem slopes-by-hand

--- problem numerical-gradient

=== session multiply-backwards
title: Who is to blame? Multiply slopes backwards
teaches: chain.math slope.math
minutes: 25
hook: A network has millions of numbers between a weight and the loss. One rule gives you the slope for every weight, for about the price of running the network twice.

--- number
q: Three gears. Turning $x$ by 1 turns $u$ by 2. Turning $u$ by 1 turns $y$ by 3. By how much does $y$ turn per turn of $x$?
answer: 6
why: Rates along a chain multiply: $\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx} = 3 \cdot 2$. This is the whole **chain rule**. The rest is bookkeeping.

--- lab autograd
Run the graph forward, then push the gradient back one node at a time. Before each step, predict the number: the gradient that arrives, times the local slope. Watch what happens at a value that is used twice.

--- number
q: Now with a fork. $a = x$ and $b = x^2$ and $f = a\,b$. At $x = 2$, add up what arrives at $x$ along both paths: $\frac{\partial f}{\partial a}\cdot 1 + \frac{\partial f}{\partial b}\cdot 2x$.
answer: 12
why: $\frac{\partial f}{\partial a} = b = 4$ and $\frac{\partial f}{\partial b} = a = 2$, so $4\cdot 1 + 2\cdot 4 = 12$. Check: $f = x^3$ has slope $3x^2 = 12$. Along a path you multiply. Where paths meet, you **add**.

--- parsons
q: Backpropagation by hand for $L = (\tanh(w x) - y)^2$. Put the forward lines first, then walk back from the loss. One line does not belong.
why: Each backward line uses the gradient from the line before it and one local slope. The order is exactly the reverse of the forward pass. The slope of tanh is $1 - a^2$, taken from the saved output.
import math
x, y, w = 0.5, 1.0, 2.0
z = w * x
a = math.tanh(z)
L = (a - y) ** 2
dL_da = 2 * (a - y)
dL_dz = dL_da * (1 - a ** 2)
dL_dw = dL_dz * x
print(dL_dw)
#x dL_dw = dL_dz * w

--- text
Layers map vectors to vectors, so one slope is not enough. Collect them all in a table: row $i$, column $j$ holds the slope of output $i$ with respect to input $j$. This is the **Jacobian**.

$$J_{ij} = \frac{\partial y_i}{\partial x_j}$$

For $y = Wx$ it is simply $W$. For a function applied to each entry separately, it is diagonal. And the chain rule becomes a matrix product: $J = J_3 J_2 J_1$, one factor per layer.

--- shapes
q: A network goes from 500 numbers to 1000, to 10, to a single loss. Multiply its Jacobians starting at the loss.
why: Starting from the loss, you always carry one row vector. Its shape matches the layer you have reached. The full tables between layers never have to be combined.
J1 = torch.randn(1000, 500)
J2 = torch.randn(10, 1000)
J3 = torch.randn(1, 10)
g2 = J3 @ J2 -> 1, 1000
g1 = g2 @ J1 -> 1, 500

--- number
q: From the loss backwards that costs $1\cdot 10 \cdot 1000 + 1\cdot 1000 \cdot 500$ multiplications. From the input forwards, $(J_2 J_1)$ first, it costs $10\cdot 1000\cdot 500 + 1\cdot 10 \cdot 500$. How many times more expensive is that? Round to a whole number.
answer: 10
tol: 0.6
why: 5 005 000 against 510 000. The same answer, by the rule that brackets in a matrix product may move. With one loss and millions of weights, starting at the loss wins by the number of outputs of each layer. That is why backpropagation goes *back*.

--- text
So a layer never builds its Jacobian. It only has to answer: "given the row vector $v$ that arrives from the loss, what is $v^{\top}J$?" This is a **vector-Jacobian product**, or VJP.

- $y = Wx$: the answer is $W^{\top}v$
- $y = \tanh(x)$: the answer is $v \odot (1 - y^2)$, entry by entry

The other direction, $J u$, tells how a nudge $u$ of the input travels *forward*. It is a **JVP**.

--- code title="The table you never build"
import torch
x = torch.randn(2000)
v = torch.randn(2000)                    # arrives from the loss
y = torch.tanh(x)

J = torch.diag(1 - y ** 2)               # (2000, 2000), nearly all zeros
slow = v @ J
fast = v * (1 - y ** 2)
print('same result:', torch.allclose(slow, fast))
print(f'numbers stored: {J.numel():,} against {y.numel():,}')

--- bug
q: The backward pass of $y = Wx$. It runs without complaint, and the gradient is wrong. Tap the line.
fix: grad_x = W.T @ v
why: Forward, column $j$ of $W$ spreads $x_j$ over all outputs. Backward, $x_j$ has to collect blame from all those outputs, again along column $j$. That is a product with $W^{\top}$. Because $W$ is square here, the shapes gave no warning.
tag: grad
import torch
W = torch.randn(4, 4)
x = torch.randn(4, requires_grad=True)
v = torch.randn(4)
(v @ (W @ x)).backward()
grad_x = W @ v  #!
assert torch.allclose(grad_x, x.grad)
print('matches autograd')

--- reflect
q: Why must the forward pass keep its intermediate values, and what does that suggest about memory?
model: Local slopes depend on the values at that point: tanh needs its output, a product needs the other factor. Backward visits the layers in reverse, so everything has to be kept until the end. Training memory therefore grows with depth and batch size, while pure inference can throw each value away at once.

--- problem one-neuron-backwards

--- problem vjp-and-jvp

=== session narrow-valley
title: Downhill in a narrow valley
teaches: descend.math average.math
minutes: 25
hook: You know which way is down. How far should you step? Almost everything about optimisers follows from a valley that is steep one way and flat the other.

--- number
q: $L(x) = x^2$ has slope $2x$. You stand at $x = 3$ and step against the slope with step size $\eta = 0.1$. Where do you land? ($x \leftarrow x - \eta\cdot 2x$)
answer: 2.4
tol: 0.001
why: $3 - 0.1\cdot 6 = 2.4$. Each step multiplies $x$ by $1 - 2\eta = 0.8$, so you approach 0 and never quite arrive.

--- predict
q: Same function, but now $\eta = 1$. What happens from $x = 3$?
- [ ] You reach the bottom in one step :: That needs $\eta = 0.5$, which makes the factor $1 - 2\eta$ equal to 0. | math
- [x] You jump between 3 and -3 for ever :: Yes, the factor is $1 - 2 = -1$. Any larger step makes every jump bigger than the last, and the loss explodes.
- [ ] You move faster, but in the right direction :: The direction is right and the distance is not. You fly over the valley and land equally high on the other side. | concept

--- text
Write the bowl as $L = \frac{c}{2}x^2$. The slope is $c\,x$, and $c$ is the **curvature**: how fast the slope itself changes. One step gives

$$x \leftarrow (1 - \eta c)\,x$$

It shrinks only if $|1 - \eta c| < 1$, which means

$$\eta < \frac{2}{c}$$

The steeper the bowl bends, the smaller the step has to be.

--- code title="Two directions, one step size"
import torch
curv = torch.tensor([100., 1.])           # steep across the valley, flat along it
for lr in (0.019, 0.0201, 0.005):
    x = torch.tensor([1., 1.])
    for step in range(200):
        x = x - lr * curv * x             # the gradient of 0.5 * sum(curv * x**2)
    print(f'lr={lr:<7} steep {x[0].item():9.1e}   flat {x[1].item():9.1e}')

--- predict
q: The steep direction limits the step to $2/100$. What does that do to the flat direction?
- [ ] Nothing, each direction has its own step size :: Plain gradient descent has one $\eta$ for all. Giving every direction its own is the idea behind Adam. | concept
- [x] It crawls: each step removes at most 2% of the distance :: Exactly. The factor is $1 - 0.02\cdot 1$. The ratio of the largest to the smallest curvature, the **condition number**, decides how long you wait.
- [ ] It overshoots as well :: Overshooting needs $\eta > 2/1$ there. It is a hundred times too cautious, not too bold. | math

--- text
In many dimensions the curvatures sit in a symmetric matrix of second derivatives, the **Hessian** $H$. Its eigenvectors are the axes of the valley and its eigenvalues are the curvatures. So the limit is $\eta < 2/\lambda_{\max}$, and the condition number is $\lambda_{\max}/\lambda_{\min}$.

--- lab optimizers
Choose the narrow valley and plain SGD. Raise the rate until the path zigzags, then until it flies off. Now switch on momentum at the same rate. Which of the two directions gains from it?

--- predict node="average.math"
q: In a zigzag, the gradient across the valley flips sign every step, while the one along the valley always points the same way. What happens if you step along an *average* of recent gradients?
- [ ] Both directions slow down :: Averaging numbers that agree changes nothing. Only the ones that disagree suffer. | concept
- [x] The flipping part cancels and the steady part stays :: Yes. That is momentum, and it needs no knowledge of the valley.
- [ ] The average points uphill half of the time :: Across the valley it is close to zero. Along it, every term points down. | concept

--- text
Storing the last 100 gradients of a large model is impossible. An **exponential moving average** needs a single number per value:

$$m \leftarrow \beta\, m + (1 - \beta)\, g$$

A value from $k$ steps ago still counts with weight $(1-\beta)\beta^k$. It fades and never quite disappears. The memory is about $\frac{1}{1-\beta}$ steps long: 10 for $\beta = 0.9$, and 1000 for $\beta = 0.999$.

--- number node="average.math"
q: $m$ starts at 0, $\beta = 0.9$, and every gradient equals 5. What is $m$ after the first step?
answer: 0.5
tol: 0.001
why: $0.9\cdot 0 + 0.1\cdot 5 = 0.5$, ten times too small. The average still contains the zero it started from. After $t$ steps the weights add up to only $1 - \beta^t$, so dividing by exactly that removes the bias.

--- fill node="average.math"
q: Complete the running average with its correction.
why: After the first step $1 - \beta^1 = 0.1$, and $0.5 / 0.1 = 5$. As $t$ grows, the divisor approaches 1 and the correction fades out. These lines are half of the Adam optimiser.
beta, m = 0.9, 0.0
for t, g in enumerate([5., 5., 5.], start=1):
    m = beta * m + [[(1 - beta)||(1-beta)]] * g
    corrected = m / (1 - beta ** [[t]])
    print(t, round(m, 3), round(corrected, 3))

--- code title="Hearing a signal through noise" node="average.math"
import torch, lab
torch.manual_seed(0)
signal = torch.cat([torch.full((100,), 1.), torch.full((100,), 3.)])
noisy = signal + torch.randn(200)
for beta in (0.5, 0.9, 0.98):
    m, out = 0., []
    for t, g in enumerate(noisy.tolist(), 1):
        m = beta * m + (1 - beta) * g
        out.append(m / (1 - beta ** t))
        lab.log(t, **{f'beta={beta}': out[-1]})
    out = torch.tensor(out)
    print(f'beta={beta:<5} jitter {out[60:100].std():.2f}   value 10 steps after the jump to 3: {out[109]:.2f}')

--- reflect node="average.math"
q: Compare the three rows. What do you pay for a smoother average?
model: Delay. A large beta removes the jitter but keeps believing the old level long after it has changed. A small beta reacts at once and passes the noise on. Every running average chooses a point between the two, and 1/(1 - beta) tells you roughly how many steps it lags.

--- problem largest-stable-step

--- problem corrected-average
