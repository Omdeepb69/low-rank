=== cards compose.py
? [explain] `y = x * 3` runs, then `x` changes. Why does `y` not follow?
= `=` stores the result, not the recipe. Only a function call works it out again.
? [fix] A function prints the right number, but `a = f(2) + 1` fails with NoneType. What is missing?
= A `return`. `print` shows a value and hands nothing back, so the call gives `None`.
? [explain] Why is a layer a class and not a plain function?
= It has numbers to remember. `__init__` stores the weights on `self`, and `__call__` uses them every time.
? [fix] `def log(x, seen=[]): seen.append(x); return seen` remembers earlier calls. Why?
= The default list is created once, when the function is defined, and then shared. Use `seen=None` and build the list inside.

=== cards view.py
? [derive] How long is `x[3:10:2]` for a list of 20 items?
= 4 items: positions 3, 5, 7 and 9. The stop is left out.
? [explain] `P[:, y]` or `P[rows, y]`: which one gives a single entry per row?
= `P[rows, y]` with `rows = arange(B)`. It walks through both arrays in pairs. `P[:, y]` takes those columns from every row.
? [fix] `grid = [[0] * 3] * 2`, then `grid[0][0] = 5` changes both rows. Repair it.
= `[[0] * 3 for _ in range(2)]`. The original repeats a reference to a single row.
? [build] All windows of length `T` from `ids`, without a loop?
= `ids[torch.arange(N - T + 1)[:, None] + torch.arange(T)]`, or `ids.unfold(0, T, 1)`. Drop the last window if each needs a next token.

=== cards shape.py
? [derive] `x` is $(4, 6)$. Shapes of `x[0]`, `x[0:1]` and `x[:, 2]`?
= $(6)$, $(1, 6)$ and $(4)$. A number removes the axis, a slice keeps it.
? [derive] $(8, 1, 5)$ plus $(3, 1)$: which shape?
= $(8, 3, 5)$. Line up from the right: 5 with 1, 1 with 3, 8 with nothing.
? [fix] `pred` is $(B, 1)$ and `target` is $(B)$. The loss runs but does not learn. Why?
= The difference is $(B, B)$: every prediction minus every target. Use `pred.squeeze(1)`.

=== cards mix.py
? [explain] Loop and array version do the same multiplications. Why is the loop so much slower?
= Python pays for name lookup, type checks and a new object on every element. The array version pays once.
? [build] Accuracy in one line, from `logits` $(B, V)$ and `y`?
= `(logits.argmax(1) == y).float().mean()`. A fraction is the mean of a yes/no question.
? [fix] `x / x.sum(1)` should make rows sum to 1. For a square `x` it runs and they do not. Repair it.
= `x / x.sum(1, keepdim=True)`. Without it the sums line up with the columns.
? [derive] Squared distances between all rows of `X` and `Y` without an $(N, M, C)$ array?
= $\lVert x\rVert^2 + \lVert y\rVert^2 - 2\,x\cdot y$. Two reductions and one matrix product, then clamp at 0.

=== cards sample.py
? [explain] What exactly does a seed fix?
= The whole sequence of numbers, not one number. Each draw moves on to the next entry.
? [fix] Someone adds one harmless `torch.rand(1)` and your data split changes. How do you prevent that?
= Give the split its own `torch.Generator().manual_seed(s)` and pass `generator=g`. The global state is shared by everybody.
? [build] A random split into train and validation that cannot overlap?
= One `randperm(n)`, cut in two slices. Two separate draws would overlap.

=== cards digits.py
? [explain] Why is `0.1 + 0.2 == 0.3` False?
= None of the three has an exact form in base 2. Each is rounded, and the roundings do not cancel.
? [derive] What is the first whole number that `float32` cannot store?
= $2^{24} + 1 = 16\,777\,217$. It has 24 binary digits, so beyond $2^{24}$ the grid moves in steps of 2.
? [fix] A test uses `abs(a - b) < 1e-6` for values near 1e9. Why does it fail for correct code?
= Rounding error is relative. The gap between `float32` numbers near 1e9 is 64. Compare with a relative tolerance.

=== cards trade.py
? [derive] Input 10 times longer. How much longer do $O(n)$, $O(n^2)$ and $O(n^3)$ take?
= 10, 100 and 1000 times.
? [derive] Memory of a $(1024, 1024, 1024)$ tensor in `float32`?
= $2^{30}$ numbers of 4 bytes, so 4 GiB.
? [explain] Double all sides of a matrix product. How do work and memory grow?
= Work 8 times, memory 4 times. So large products spend relatively more time computing than loading.

=== cards split.py
? [derive] Loading takes 40 ms, computing 10 ms. Time per step with one helper working ahead, and with four?
= 40 ms with one, 10 ms with four. The slower station sets the pace.
? [explain] When do threads speed up loading, and when do you need processes?
= Threads help while waiting for disk or network. Heavy Python work needs processes, because only one thread at a time can run Python code.
? [explain] Why does a prefetch queue need a maximum size?
= If loading is faster than training, an unlimited queue fills the memory. A full queue makes the producer wait.

=== cards measure.py
? [explain] How do you test a function when you do not know the right output?
= Check facts that hold for every input (sums to 1, never negative, unchanged by a shift) on many random inputs.
? [fix] Your softmax test uses `z = [1, 2, 3]` and accepts `z / z.sum()`. Improve it.
= Use negative and large scores, a non-square batch, and test that `f(z + 3)` equals `f(z)`.
? [explain] Why test array code with axes of different lengths?
= With $B = C$, a wrong axis or a missing transpose still gives a legal shape.

=== cards shape.math
? [explain] Reshape or permute: which one can scramble an image, and why?
= Reshape. It keeps the order in memory and only cuts it at other places. Permute really changes which axis comes first.
? [derive] In an array of shape $(h, w, C)$, at which position in memory is entry $(i, j, c)$?
= $(i\,w + j)\,C + c$. The last axis moves fastest.
? [build] $(B, C, h, w)$ to one row per pixel, $(B, hw, C)$?
= `x.flatten(2).transpose(1, 2)`. Merge the neighbouring axes first, then swap.

=== cards embed.math
? [explain] Dot product or cosine: what does each one compare?
= Cosine compares direction only. The dot product also grows with both lengths.
? [derive] Project $x$ onto a direction $d$ of any length.
= $\frac{x\cdot d}{d\cdot d}\,d$. The length of $d$ cancels.
? [fix] A search by dot product always returns the same few long documents. What do you change?
= Divide every vector by its length first. The dot product is then the cosine.
? [explain] What does a dot product of 0 tell you?
= The vectors stand at a right angle. Knowing one direction says nothing about the other.

=== cards rank.math
? [explain] What do $\sigma_i$, $u_i$ and $v_i$ mean in an SVD?
= The input direction $v_i$ is sent to the output direction $u_i$ and stretched by $\sigma_i$.
? [derive] Numbers stored for an $(m, n)$ matrix of rank $r$ as two factors?
= $r(m + n)$ instead of $mn$.
? [fix] The first PCA direction just points at the mean of the data. What was forgotten?
= Centring. Subtract the column means before the SVD.
? [explain] Why does repeating $v \leftarrow A^{\top}Av$ find the top singular direction?
= Each round multiplies direction $i$ by $\sigma_i^2$, so the largest outgrows the others. Normalise to stay in range.

=== cards compose.math
? [derive] Merge $W_2(W_1x + b_1) + b_2$ into one layer.
= $W = W_2W_1$ and $b = W_2b_1 + b_2$.
? [explain] Why does a deep network without activation functions gain nothing from depth?
= A stack of affine maps is a single affine map. Only a bend between layers makes depth count.
? [derive] In $f \circ g \circ h$, which function is applied first?
= $h$, the one next to the input: $f(g(h(x)))$.

=== cards slope.math
? [derive] Slope of the sigmoid, and its largest value?
= $\sigma(1 - \sigma)$, at most $0.25$, reached at input 0.
? [explain] What does the slope forecast?
= A small step $h$ changes the output by about $f'(x)\,h$. Close up, a smooth function is a line.
? [fix] A numerical gradient with `h = 1e-9` in `float32` returns zeros. Why?
= $x + 10^{-9}$ is rounded back to $x$. Use `float64` with $h \approx 10^{-5}$ and step to both sides.
? [derive] The loss is a single number, $W$ is $(3, 5)$. Shape of the gradient?
= $(3, 5)$. A gradient always has the shape of the thing you can change.

=== cards chain.math
? [derive] $y = Wx$ and $v$ arrives from the loss at $y$. What arrives at $x$, and at $W$?
= $W^{\top}v$ at $x$, and the outer product $v\,x^{\top}$ at $W$.
? [explain] A value is used in two places. What happens to its gradient?
= The contributions of both paths are added.
? [explain] Why multiply Jacobians from the loss side for training?
= The loss is one number, so you carry a single row vector. From the input side you would carry a full matrix.
? [build] How do you test a hand-written backward pass without a reference?
= Check $v\cdot(Ju) = (v^{\top}J)\cdot u$ for random $u$ and $v$, or compare with a two-sided nudge.

=== cards descend.math
? [derive] For $L = \frac{c}{2}x^2$, which step sizes converge?
= $\eta < 2/c$. Each step multiplies $x$ by $1 - \eta c$, whose size must stay below 1.
? [explain] What does the condition number tell you about training?
= It is the largest curvature divided by the smallest. The steep direction limits the step, so the flat one crawls.
? [fix] The loss swings from side to side and grows with every step. What do you change?
= Lower the learning rate. It is above $2/\lambda_{\max}$ for the steepest direction.
? [explain] Why does standardising the inputs speed up gradient descent?
= It gives all columns the same curvature, so the condition number falls and one step size suits all.

=== cards average.math
? [derive] Roughly how many steps does an average with $\beta = 0.99$ remember?
= About $1/(1-\beta) = 100$.
? [explain] Why divide a running average by $1 - \beta^t$?
= It starts at 0, so after $t$ steps its weights add up to only $1 - \beta^t$. Dividing removes that bias.
? [explain] Why does averaging gradients help in a narrow valley?
= Across the valley they flip sign and cancel. Along it they agree and stay.

=== cards sample.math
? [derive] Variance of $aX$, if $X$ has variance $\sigma^2$?
= $a^2\sigma^2$. The standard deviation grows by $|a|$.
? [explain] Why is a gradient from a random batch a legitimate stand-in for the full gradient?
= Its expectation equals the full gradient. It is noisy, but not wrong in any preferred direction.
? [derive] You want a sampling error 10 times smaller. How many more samples?
= 100 times as many. The error falls with $1/\sqrt n$.

=== cards scale.math
? [derive] Standard deviation of a dot product of two vectors with $d$ independent unit-variance entries?
= $\sqrt d$. The $d$ products have variance 1 each, and variances add.
? [derive] Which spread should weights have so that $\sum_{j=1}^{d} w_jx_j$ keeps variance 1?
= $1/\sqrt d$, for inputs with variance 1.
? [explain] Why is the spread of $X + X$ equal to $2\sigma$ and not $\sqrt2\,\sigma$?
= The two terms are not independent. Nothing cancels, so spreads add instead of variances.
? [fix] With ReLU and weight spread $1/\sqrt d$, the signal fades over 20 layers. Repair the factor.
= Use $\sqrt{2/d}$. ReLU throws away half of the squared signal in each layer.

=== cards noise.math
? [derive] Independent $\mathcal N(1, 9)$ plus $\mathcal N(2, 16)$. What is the distribution of the sum?
= $\mathcal N(3, 25)$. Means add and variances add, so the standard deviation is 5.
? [fix] `x = mean + var * torch.randn(...)` has the wrong spread. Why?
= `randn` must be multiplied by the standard deviation, `var ** 0.5`.
? [derive] Which factors mix data and noise, both of variance 1, so that the variance stays 1?
= $\sqrt a$ and $\sqrt{1 - a}$. Squared, they add up to 1.
? [explain] Why is the squared error a Gaussian assumption in disguise?
= For fixed $\sigma$, $-\log$ of a Gaussian density is $(x-\mu)^2/2\sigma^2$ plus a constant.

=== cards score.math
? [explain] Add 5 to every logit. What happens to the softmax?
= Nothing. Only differences count, since $p_i/p_j = e^{z_i - z_j}$.
? [explain] What does a temperature below 1 do?
= It enlarges the gaps between logits. The distribution gets sharper, and the ranking stays the same.
? [derive] What is the Jacobian of softmax?
= $\mathrm{diag}(p) - p\,p^{\top}$. Every score affects every probability.
? [derive] Two classes with logits $z_1, z_2$. Write $p_1$ with a sigmoid.
= $\sigma(z_1 - z_2)$.

=== cards surprise.math
? [explain] Why is the loss $-\log p$ and not $1 - p$?
= Surprises of independent events add up, and a confident mistake costs without limit, so its gradient never dies.
? [derive] Which loss should an untrained classifier with $V$ classes show?
= About $\log V$. Much more means that its first logits are too large.
? [derive] How are cross-entropy, entropy and KL connected?
= $H(p, q) = H(p) + \mathrm{KL}(p\Vert q)$. Training can only lower the KL part.
? [derive] Gradient of $-\log p_y$ with respect to the logits?
= $p - \text{onehot}(y)$: prediction minus truth.

=== cards digits.math
? [build] $\log\sum_j e^{x_j}$ for entries near 1000?
= With $m = \max x$: $m + \log\sum_j e^{x_j - m}$. The largest exponent is then 0.
? [fix] `z.softmax(-1).log()` returns `-inf`. Repair it.
= `log_softmax(-1)`. The probability was rounded to 0 before the log saw it.
? [fix] The gradient of `x.pow(2).sum().sqrt()` is nan at zero. Where does the small constant go?
= Inside the root. The slope $1/(2\sqrt s)$ is what blows up at $s = 0$.
? [explain] Why is $\mathbb E[x^2] - \mathbb E[x]^2$ dangerous?
= For a large mean it subtracts two huge, nearly equal numbers. Only rounding noise is left. It can even be negative.

=== cards hold.math
? [derive] 90% accuracy on 400 test images. How large is the standard error?
= $\sqrt{0.9\cdot 0.1/400} = 0.015$, so 1.5 points.
? [explain] Which part of the error does more data cure: bias or variance?
= Variance. A biased recipe stays wrong in the same direction, however much data it gets.
? [explain] Why divide by $n - 1$ when estimating a variance?
= The sample mean sits closer to the sample than the true mean does, so squared distances come out too small.
? [build] How do you compare two models that were tested on the same questions?
= Take the difference per question and bootstrap those. Shared difficulty cancels, and the interval shrinks.
