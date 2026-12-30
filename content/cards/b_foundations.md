=== cards compose.py
? [explain] `y = x * 3` runs, then `x` changes. Why does `y` not follow?
= `=` stores the result, not the recipe. Only a function call works it out again.
+ `=` stored the result, not the recipe
- Python updates `y` only at the end of the program
- `y` and `x` have different types
? [fix] A function prints the right number, but `a = f(2) + 1` fails with NoneType. What is missing?
= A `return`. `print` shows a value and hands nothing back, so the call gives `None`.
+ A `return`
- A colon after `def`
- Brackets around `f(2) + 1`
? [explain] Why is a layer a class and not a plain function?
= It has numbers to remember. `__init__` stores the weights on `self`, and `__call__` uses them every time.
+ It has weights to remember between calls
- Classes run faster than functions
- A function cannot take an array as input
? [fix] `def log(x, seen=[]): seen.append(x); return seen` remembers earlier calls. Why?
= The default list is created once, when the function is defined, and then shared. Use `seen=None` and build the list inside.
+ The default list is created once and shared by all calls
- `append` makes a copy and stores it in a file
- Lists cannot be used as arguments

=== cards view.py
? [derive] How long is `x[3:10:2]` for a list of 20 items?
= 4 items: positions 3, 5, 7 and 9. The stop is left out.
+ 4
- 7
- 3
? [explain] `P[:, y]` or `P[rows, y]`: which one gives a single entry per row?
= `P[rows, y]` with `rows = arange(B)`. It walks through both arrays in pairs. `P[:, y]` takes those columns from every row.
+ `P[rows, y]` with `rows = arange(B)`
- `P[:, y]`
- Both do, the results are equal
? [fix] `grid = [[0] * 3] * 2`, then `grid[0][0] = 5` changes both rows. Repair it.
= `[[0] * 3 for _ in range(2)]`. The original repeats a reference to a single row.
+ `[[0] * 3 for _ in range(2)]`
- `[[0, 0, 0]] * 2`
- `([[0] * 3] * 2).copy()`
? [build] All windows of length `T` from `ids`, without a loop?
= `ids[torch.arange(N - T + 1)[:, None] + torch.arange(T)]`, or `ids.unfold(0, T, 1)`. Drop the last window if each needs a next token.
+ `ids[arange(N - T + 1)[:, None] + arange(T)]`
- `ids.view(-1, T)`
- `ids[arange(T)].repeat(N - T + 1)`

=== cards shape.py
? [derive] `x` is $(4, 6)$. Shapes of `x[0]`, `x[0:1]` and `x[:, 2]`?
= $(6)$, $(1, 6)$ and $(4)$. A number removes the axis, a slice keeps it.
+ $(6)$, $(1, 6)$ and $(4)$
- $(1, 6)$, $(1, 6)$ and $(4, 1)$
- $(6)$, $(6)$ and $(4)$
? [derive] $(8, 1, 5)$ plus $(3, 1)$: which shape?
= $(8, 3, 5)$. Line up from the right: 5 with 1, 1 with 3, 8 with nothing.
+ $(8, 3, 5)$
- $(8, 1, 5)$
- An error: 5 and 1 do not match
? [fix] `pred` is $(B, 1)$ and `target` is $(B)$. The loss runs but does not learn. Why?
= The difference is $(B, B)$: every prediction minus every target. Use `pred.squeeze(1)`.
+ The difference has shape $(B, B)$
- The difference has shape $(B, 1)$, so the mean is wrong
- The target is copied and loses its gradient

=== cards mix.py
? [explain] Loop and array version do the same multiplications. Why is the loop so much slower?
= Python pays for name lookup, type checks and a new object on every element. The array version pays once.
+ Python pays for lookups and type checks at every element
- The array version skips some of the multiplications
- The loop rounds every number twice
? [build] Accuracy in one line, from `logits` $(B, V)$ and `y`?
= `(logits.argmax(1) == y).float().mean()`. A fraction is the mean of a yes/no question.
+ `(logits.argmax(1) == y).float().mean()`
- `(logits.max(1) == y).sum()`
- `(logits.argmax(0) == y).float().mean()`
? [fix] `x / x.sum(1)` should make rows sum to 1. For a square `x` it runs and they do not. Repair it.
= `x / x.sum(1, keepdim=True)`. Without it the sums line up with the columns.
+ `x / x.sum(1, keepdim=True)`
- `x / x.sum(0)`
- `x / x.sum()`
? [derive] Squared distances between all rows of `X` and `Y` without an $(N, M, C)$ array?
= $\lVert x\rVert^2 + \lVert y\rVert^2 - 2\,x\cdot y$. Two reductions and one matrix product, then clamp at 0.
+ $\lVert x\rVert^2 + \lVert y\rVert^2 - 2\,x\cdot y$
- $\lVert x\rVert^2 + \lVert y\rVert^2 + 2\,x\cdot y$
- $(x\cdot y)^2 - \lVert x\rVert^2$

=== cards sample.py
? [explain] What exactly does a seed fix?
= The whole sequence of numbers, not one number. Each draw moves on to the next entry.
+ The whole sequence of numbers
- Only the first number drawn
- The mean of all numbers drawn
? [fix] Someone adds one harmless `torch.rand(1)` and your data split changes. How do you prevent that?
= Give the split its own `torch.Generator().manual_seed(s)` and pass `generator=g`. The global state is shared by everybody.
+ Give the split its own `torch.Generator`
- Set the seed once more at the end of the program
- Use `torch.randn` for the split
? [build] A random split into train and validation that cannot overlap?
= One `randperm(n)`, cut in two slices. Two separate draws would overlap.
+ One `randperm(n)`, cut into two slices
- Two calls of `randint(n)`, one for each part
- Two calls of `randperm(n)` with different seeds

=== cards digits.py
? [explain] Why is `0.1 + 0.2 == 0.3` False?
= None of the three has an exact form in base 2. Each is rounded, and the roundings do not cancel.
+ Each number is rounded in base 2, and the errors do not cancel
- Python compares the names, not the values
- `==` works only for whole numbers
? [derive] What is the first whole number that `float32` cannot store?
= $2^{24} + 1 = 16\,777\,217$. It has 24 binary digits, so beyond $2^{24}$ the grid moves in steps of 2.
+ $2^{24} + 1$
- $2^{32}$
- $2^{31} - 1$
? [fix] A test uses `abs(a - b) < 1e-6` for values near 1e9. Why does it fail for correct code?
= Rounding error is relative. The gap between `float32` numbers near 1e9 is 64. Compare with a relative tolerance.
+ Rounding error is relative: near 1e9 the gap is already 64
- `abs` returns whole numbers for large values
- 1e-6 itself is rounded to 0 in `float32`

=== cards trade.py
? [derive] Input 10 times longer. How much longer do $O(n)$, $O(n^2)$ and $O(n^3)$ take?
= 10, 100 and 1000 times.
+ 10, 100 and 1000 times
- 10, 20 and 30 times
- 1, 10 and 100 times
? [derive] Memory of a $(1024, 1024, 1024)$ tensor in `float32`?
= $2^{30}$ numbers of 4 bytes, so 4 GiB.
+ 4 GiB
- 1 GiB
- 32 GiB
? [explain] Double all sides of a matrix product. How do work and memory grow?
= Work 8 times, memory 4 times. So large products spend relatively more time computing than loading.
+ Work 8 times, memory 4 times
- Work 4 times, memory 8 times
- Both 4 times

=== cards split.py
? [derive] Loading takes 40 ms, computing 10 ms. Time per step with one helper working ahead, and with four?
= 40 ms with one, 10 ms with four. The slower station sets the pace.
+ 40 ms, then 10 ms
- 50 ms, then 20 ms
- 10 ms in both cases
? [explain] When do threads speed up loading, and when do you need processes?
= Threads help while waiting for disk or network. Heavy Python work needs processes, because only one thread at a time can run Python code.
+ Threads for waiting, processes for heavy Python work
- Threads for heavy Python work, processes for waiting
- Threads always, as long as there are enough cores
? [explain] Why does a prefetch queue need a maximum size?
= If loading is faster than training, an unlimited queue fills the memory. A full queue makes the producer wait.
+ Otherwise fast loading fills the memory
- Otherwise the batches come out in a random order
- Otherwise the processor stays idle

=== cards measure.py
? [explain] How do you test a function when you do not know the right output?
= Check facts that hold for every input (sums to 1, never negative, unchanged by a shift) on many random inputs.
+ Check facts that hold for every input, on random inputs
- Run it twice and compare the two outputs
- Print the output and look whether it seems right
? [fix] Your softmax test uses `z = [1, 2, 3]` and accepts `z / z.sum()`. Improve it.
= Use negative and large scores, a non-square batch, and test that `f(z + 3)` equals `f(z)`.
+ Use negative scores, and test that adding 3 to all changes nothing
- Use larger positive scores, and test that the output is positive
- Run the same test on a list that is ten times longer
? [explain] Why test array code with axes of different lengths?
= With $B = C$, a wrong axis or a missing transpose still gives a legal shape.
+ With equal lengths a wrong axis still gives a legal shape
- Different lengths run faster
- Arrays with equal lengths cannot be transposed

=== cards shape.math
? [explain] Reshape or permute: which one can scramble an image, and why?
= Reshape. It keeps the order in memory and only cuts it at other places. Permute really changes which axis comes first.
+ Reshape: it only cuts the same order at other places
- Permute: it changes the order of the axes
- Neither: both keep every pixel
? [derive] In an array of shape $(h, w, C)$, at which position in memory is entry $(i, j, c)$?
= $(i\,w + j)\,C + c$. The last axis moves fastest.
+ $(i\,w + j)\,C + c$
- $(j\,h + i)\,C + c$
- $c\,h\,w + i\,w + j$
? [build] $(B, C, h, w)$ to one row per pixel, $(B, hw, C)$?
= `x.flatten(2).transpose(1, 2)`. Merge the neighbouring axes first, then swap.
+ `x.flatten(2).transpose(1, 2)`
- `x.view(B, h * w, C)`
- `x.transpose(1, 2).flatten(2)`

=== cards embed.math
? [explain] Dot product or cosine: what does each one compare?
= Cosine compares direction only. The dot product also grows with both lengths.
+ Cosine only direction, the dot product also length
- Cosine only length, the dot product only direction
- Both the same, cosine is just slower
? [derive] Project $x$ onto a direction $d$ of any length.
= $\frac{x\cdot d}{d\cdot d}\,d$. The length of $d$ cancels.
+ $\frac{x\cdot d}{d\cdot d}\,d$
- $(x\cdot d)\,d$
- $\frac{x\cdot d}{x\cdot x}\,x$
? [fix] A search by dot product always returns the same few long documents. What do you change?
= Divide every vector by its length first. The dot product is then the cosine.
+ Divide every vector by its length first
- Return more results per search
- Subtract the query from every document
? [explain] What does a dot product of 0 tell you?
= The vectors stand at a right angle. Knowing one direction says nothing about the other.
+ They stand at a right angle
- They are equal
- They point in opposite directions

=== cards rank.math
? [explain] What do $\sigma_i$, $u_i$ and $v_i$ mean in an SVD?
= The input direction $v_i$ is sent to the output direction $u_i$ and stretched by $\sigma_i$.
+ $v_i$ is sent to $u_i$ and stretched by $\sigma_i$
- $u_i$ is sent to $v_i$ and stretched by $\sigma_i$
- $\sigma_i$ is the angle between $u_i$ and $v_i$
? [derive] Numbers stored for an $(m, n)$ matrix of rank $r$ as two factors?
= $r(m + n)$ instead of $mn$.
+ $r(m + n)$
- $r\,m\,n$
- $r^2 + mn$
? [fix] The first PCA direction just points at the mean of the data. What was forgotten?
= Centring. Subtract the column means before the SVD.
+ Subtracting the column means
- Sorting the rows by length
- Taking the square root of the data
? [explain] Why does repeating $v \leftarrow A^{\top}Av$ find the top singular direction?
= Each round multiplies direction $i$ by $\sigma_i^2$, so the largest outgrows the others. Normalise to stay in range.
+ Direction $i$ grows by $\sigma_i^2$ each round, so the largest wins
- Each round removes the smallest direction completely
- $A^{\top}A$ is the identity after a few rounds

=== cards compose.math
? [derive] Merge $W_2(W_1x + b_1) + b_2$ into one layer.
= $W = W_2W_1$ and $b = W_2b_1 + b_2$.
+ $W = W_2W_1$, $b = W_2b_1 + b_2$
- $W = W_1W_2$, $b = b_1 + b_2$
- $W = W_2 + W_1$, $b = b_1b_2$
? [explain] Why does a deep network without activation functions gain nothing from depth?
= A stack of affine maps is a single affine map. Only a bend between layers makes depth count.
+ A stack of affine maps is one affine map
- Its gradient is always zero
- It cannot have more weights than a single layer
? [derive] In $f \circ g \circ h$, which function is applied first?
= $h$, the one next to the input: $f(g(h(x)))$.
+ $h$
- $f$
- $g$

=== cards slope.math
? [derive] Slope of the sigmoid, and its largest value?
= $\sigma(1 - \sigma)$, at most $0.25$, reached at input 0.
+ $\sigma(1 - \sigma)$, at most $0.25$
- $\sigma(1 - \sigma)$, at most $1$
- $1 - \sigma^2$, at most $0.5$
? [explain] What does the slope forecast?
= A small step $h$ changes the output by about $f'(x)\,h$. Close up, a smooth function is a line.
+ A small step $h$ changes the output by about $f'(x)\,h$
- The output at $x + h$ is exactly $f'(x)$
- The function has its minimum at $x - f'(x)$
? [fix] A numerical gradient with `h = 1e-9` in `float32` returns zeros. Why?
= $x + 10^{-9}$ is rounded back to $x$. Use `float64` with $h \approx 10^{-5}$ and step to both sides.
+ $x + 10^{-9}$ is rounded back to $x$
- The slope really is zero there
- `float32` cannot hold negative numbers
? [derive] The loss is a single number, $W$ is $(3, 5)$. Shape of the gradient?
= $(3, 5)$. A gradient always has the shape of the thing you can change.
+ $(3, 5)$
- $(5, 3)$
- $(1)$

=== cards chain.math
? [derive] $y = Wx$ and $v$ arrives from the loss at $y$. What arrives at $x$, and at $W$?
= $W^{\top}v$ at $x$, and the outer product $v\,x^{\top}$ at $W$.
+ $W^{\top}v$ and $v\,x^{\top}$
- $Wv$ and $x\,v^{\top}$
- $W^{\top}x$ and $v\,v^{\top}$
? [explain] A value is used in two places. What happens to its gradient?
= The contributions of both paths are added.
+ The contributions of both paths are added
- The larger contribution is kept
- The contributions are multiplied
? [explain] Why multiply Jacobians from the loss side for training?
= The loss is one number, so you carry a single row vector. From the input side you would carry a full matrix.
+ The loss is one number, so one row vector is enough
- Jacobians cannot be multiplied from the other side
- It gives more exact numbers
? [build] How do you test a hand-written backward pass without a reference?
= Check $v\cdot(Ju) = (v^{\top}J)\cdot u$ for random $u$ and $v$, or compare with a two-sided nudge.
+ Check $v\cdot(Ju) = (v^{\top}J)\cdot u$ for random $u$ and $v$
- Check that the gradient is smaller than the loss
- Run it twice and compare

=== cards descend.math
? [derive] For $L = \frac{c}{2}x^2$, which step sizes converge?
= $\eta < 2/c$. Each step multiplies $x$ by $1 - \eta c$, whose size must stay below 1.
+ $\eta < 2/c$
- $\eta < c/2$
- $\eta < 1$
? [explain] What does the condition number tell you about training?
= It is the largest curvature divided by the smallest. The steep direction limits the step, so the flat one crawls.
+ How much steeper the steepest direction is than the flattest
- How many steps are needed until the loss is zero
- Whether the loss has more than one minimum
? [fix] The loss swings from side to side and grows with every step. What do you change?
= Lower the learning rate. It is above $2/\lambda_{\max}$ for the steepest direction.
+ Lower the learning rate
- Raise the learning rate
- Take more steps
? [explain] Why does standardising the inputs speed up gradient descent?
= It gives all columns the same curvature, so the condition number falls and one step size suits all.
+ All columns get the same curvature
- The gradients become smaller
- The inputs need less memory

=== cards average.math
? [derive] Roughly how many steps does an average with $\beta = 0.99$ remember?
= About $1/(1-\beta) = 100$.
+ About 100
- About 10
- About 99, then it forgets everything
? [explain] Why divide a running average by $1 - \beta^t$?
= It starts at 0, so after $t$ steps its weights add up to only $1 - \beta^t$. Dividing removes that bias.
+ It starts at 0, so early values are too small
- Its variance would grow with $t$
- It would forget the first steps too quickly
? [explain] Why does averaging gradients help in a narrow valley?
= Across the valley they flip sign and cancel. Along it they agree and stay.
+ Across the valley they cancel, along it they add up
- The average is always shorter than a single gradient
- The average points at the minimum

=== cards sample.math
? [derive] Variance of $aX$, if $X$ has variance $\sigma^2$?
= $a^2\sigma^2$. The standard deviation grows by $|a|$.
+ $a^2\sigma^2$
- $a\sigma^2$
- $\sigma^2 + a^2$
? [explain] Why is a gradient from a random batch a legitimate stand-in for the full gradient?
= Its expectation equals the full gradient. It is noisy, but not wrong in any preferred direction.
+ On average it equals the full gradient
- It has the same length as the full gradient
- It is always smaller, so it is safe
? [derive] You want a sampling error 10 times smaller. How many more samples?
= 100 times as many. The error falls with $1/\sqrt n$.
+ 100 times as many
- 10 times as many
- 20 times as many

=== cards scale.math
? [derive] Standard deviation of a dot product of two vectors with $d$ independent unit-variance entries?
= $\sqrt d$. The $d$ products have variance 1 each, and variances add.
+ $\sqrt d$
- $d$
- $1$
? [derive] Which spread should weights have so that $\sum_{j=1}^{d} w_jx_j$ keeps variance 1?
= $1/\sqrt d$, for inputs with variance 1.
+ $1/\sqrt d$
- $1/d$
- $\sqrt d$
? [explain] Why is the spread of $X + X$ equal to $2\sigma$ and not $\sqrt2\,\sigma$?
= The two terms are not independent. Nothing cancels, so spreads add instead of variances.
+ The two terms are not independent, so nothing cancels
- The mean of $X + X$ is no longer zero
- Variances add only for numbers above 0
? [fix] With ReLU and weight spread $1/\sqrt d$, the signal fades over 20 layers. Repair the factor.
= Use $\sqrt{2/d}$. ReLU throws away half of the squared signal in each layer.
+ $\sqrt{2/d}$
- $2/d$
- $1/\sqrt{2d}$

=== cards noise.math
? [derive] Independent $\mathcal N(1, 9)$ plus $\mathcal N(2, 16)$. What is the distribution of the sum?
= $\mathcal N(3, 25)$. Means add and variances add, so the standard deviation is 5.
+ $\mathcal N(3, 25)$
- $\mathcal N(3, 7)$
- $\mathcal N(3, 12)$
? [fix] `x = mean + var * torch.randn(...)` has the wrong spread. Why?
= `randn` must be multiplied by the standard deviation, `var ** 0.5`.
+ `randn` must be multiplied by `var ** 0.5`
- `mean` must be subtracted, not added
- `randn` must be divided by `var`
? [derive] Which factors mix data and noise, both of variance 1, so that the variance stays 1?
= $\sqrt a$ and $\sqrt{1 - a}$. Squared, they add up to 1.
+ $\sqrt a$ and $\sqrt{1 - a}$
- $a$ and $1 - a$
- $a$ and $\sqrt{1 - a^2}/2$
? [explain] Why is the squared error a Gaussian assumption in disguise?
= For fixed $\sigma$, $-\log$ of a Gaussian density is $(x-\mu)^2/2\sigma^2$ plus a constant.
+ $-\log$ of a Gaussian density is a squared distance
- Squares are never negative, just like a density
- The mean of many squares follows a Gaussian

=== cards score.math
? [explain] Add 5 to every logit. What happens to the softmax?
= Nothing. Only differences count, since $p_i/p_j = e^{z_i - z_j}$.
+ Nothing
- It gets sharper
- Every probability grows by the same factor
? [explain] What does a temperature below 1 do?
= It enlarges the gaps between logits. The distribution gets sharper, and the ranking stays the same.
+ It makes the distribution sharper
- It makes the distribution flatter
- It changes which class comes first
? [derive] What is the Jacobian of softmax?
= $\mathrm{diag}(p) - p\,p^{\top}$. Every score affects every probability.
+ $\mathrm{diag}(p) - p\,p^{\top}$
- $\mathrm{diag}(p\,(1 - p))$
- $p\,p^{\top}$
? [derive] Two classes with logits $z_1, z_2$. Write $p_1$ with a sigmoid.
= $\sigma(z_1 - z_2)$.
+ $\sigma(z_1 - z_2)$
- $\sigma(z_1)/\sigma(z_2)$
- $\sigma(z_1 + z_2)$

=== cards surprise.math
? [explain] Why is the loss $-\log p$ and not $1 - p$?
= Surprises of independent events add up, and a confident mistake costs without limit, so its gradient never dies.
+ A confident mistake must cost a lot and keep its gradient
- A probability must not be subtracted from 1
- It makes the loss always smaller than 1
? [derive] Which loss should an untrained classifier with $V$ classes show?
= About $\log V$. Much more means that its first logits are too large.
+ About $\log V$
- About $1/V$
- About 0
? [derive] How are cross-entropy, entropy and KL connected?
= $H(p, q) = H(p) + \mathrm{KL}(p\Vert q)$. Training can only lower the KL part.
+ $H(p, q) = H(p) + \mathrm{KL}(p\Vert q)$
- $H(p, q) = H(p) - \mathrm{KL}(p\Vert q)$
- $H(p, q) = H(p)\cdot H(q)$
? [derive] Gradient of $-\log p_y$ with respect to the logits?
= $p - \text{onehot}(y)$: prediction minus truth.
+ $p - \text{onehot}(y)$
- $\text{onehot}(y) - p$
- $-1/p_y$

=== cards digits.math
? [build] $\log\sum_j e^{x_j}$ for entries near 1000?
= With $m = \max x$: $m + \log\sum_j e^{x_j - m}$. The largest exponent is then 0.
+ $m + \log\sum_j e^{x_j - m}$ with $m = \max x$
- $m \cdot \log\sum_j e^{x_j / m}$ with $m = \max x$
- $\sum_j x_j$, since log and exp cancel
? [fix] `z.softmax(-1).log()` returns `-inf`. Repair it.
= `log_softmax(-1)`. The probability was rounded to 0 before the log saw it.
+ `z.log_softmax(-1)`
- `z.log().softmax(-1)`
- `z.softmax(-1).abs().log()`
? [fix] The gradient of `x.pow(2).sum().sqrt()` is nan at zero. Where does the small constant go?
= Inside the root. The slope $1/(2\sqrt s)$ is what blows up at $s = 0$.
+ Inside the root
- Outside, added to the finished root
- Added to the gradient afterwards
? [explain] Why is $\mathbb E[x^2] - \mathbb E[x]^2$ dangerous?
= For a large mean it subtracts two huge, nearly equal numbers. Only rounding noise is left. It can even be negative.
+ For a large mean, two huge, nearly equal numbers are subtracted
- The square of a small number becomes zero
- The two means use different samples

=== cards hold.math
? [derive] 90% accuracy on 400 test images. How large is the standard error?
= $\sqrt{0.9\cdot 0.1/400} = 0.015$, so 1.5 points.
+ 1.5 points
- 0.15 points
- 5 points
? [explain] Which part of the error does more data cure: bias or variance?
= Variance. A biased recipe stays wrong in the same direction, however much data it gets.
+ Variance
- Bias
- Both by the same amount
? [explain] Why divide by $n - 1$ when estimating a variance?
= The sample mean sits closer to the sample than the true mean does, so squared distances come out too small.
+ The sample mean lies closer to the sample than the true mean
- One data point is always wrong
- Otherwise a single value would give an infinite result
? [build] How do you compare two models that were tested on the same questions?
= Take the difference per question and bootstrap those. Shared difficulty cancels, and the interval shrinks.
+ Bootstrap the difference per question
- Compare the two scores and take the higher one
- Bootstrap each model alone and see if the intervals touch
