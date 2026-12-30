=== cards mix.nets
? [derive] `nn.Linear(300, 50)`: shape of `weight`, and number of trained values?
= Weight $(50, 300)$, outputs first. With the bias $50\cdot 301 = 15\,050$ values.
+ $(50, 300)$ and $15\,050$
- $(300, 50)$ and $15\,050$
- $(50, 300)$ and $15\,300$
? [derive] $y = xW^{\top} + b$ with a batch in rows, and `g` is the gradient for `y`. Gradients for $W$ and $b$?
= `g.T @ x` and `g.sum(0)`. No division by the batch: the loss already decided that.
+ `g.T @ x` and `g.sum(0)`
- `x.T @ g` and `g.mean(0)`
- `g @ x` and `g.sum(1)`
? [explain] What can two linear layers in a row do that a single one cannot?
= Nothing new. $W_2W_1$ is one matrix. If the middle is narrow, the pair can even do less.
+ Nothing: together they are one matrix
- They can bend the function once
- They can fit any continuous function

=== cards slope.nets
? [explain] Why did sigmoid lose its place inside deep networks?
= Its slope is at most $1/4$, so ten layers scale the gradient by less than $10^{-6}$. ReLU has slope 1 wherever it is on.
+ Its slope is at most $1/4$, so gradients shrink layer by layer
- It is too slow to compute
- Its output can be negative
? [derive] Write the slopes of sigmoid and tanh using only their outputs $y$.
= Sigmoid: $y(1-y)$. Tanh: $1 - y^2$.
+ $y(1 - y)$ and $1 - y^2$
- $1 - y^2$ and $y(1 - y)$
- $y$ and $1 - y$
? [fix] A third of the ReLU units output 0 for every example. Name the illness and two remedies.
= Dead units: slope 0, so no gradient reaches them. Lower the learning rate, repair the initial scale, or use a leaky or smooth activation.
+ Dead units: lower the learning rate or use a leaky activation
- Overfitting: add dropout or more data
- Exploding gradients: clip them or use a smaller batch

=== cards compose.nets
? [explain] What does one hidden ReLU unit add to the function of a network with one input?
= One hinge: its bias sets where the curve bends, its output weight sets by how much the slope changes.
+ One hinge, where the slope changes
- One smooth bump
- One constant step
? [derive] Doubling the width of all hidden layers changes the parameter count of a deep MLP by roughly which factor?
= Four, because weights between hidden layers grow with the square of the width.
+ 4
- 2
- 8
? [explain] Universal approximation says a wide enough network can fit any continuous function. What does it not say?
= That gradient descent finds the weights, how wide "enough" is, or that the fit generalises.
+ That gradient descent finds the weights
- That the function must be continuous
- That one hidden layer can be enough

=== cards score.nets
? [explain] For the predicted class, do you need softmax?
= No. Softmax keeps the order, so `argmax` of the logits is enough. You need it for probabilities and for the loss.
+ No, `argmax` of the logits is enough
- Yes, logits may be negative
- Yes, softmax can change the order
? [build] Pick the probability of the correct class for each row of `p` with shape $(B, V)$.
= `p[torch.arange(B), y]`, or `p.gather(1, y[:, None])[:, 0]`. `p[:, y]` would give a $(B, B)$ matrix.
+ `p[torch.arange(B), y]`
- `p[:, y]`
- `p[y]`
? [explain] When do you use V sigmoids instead of one softmax?
= When several labels can be true at once. Softmax makes the classes compete for one unit of probability.
+ When several labels can be true at once
- When there are very many classes
- When the classes are not equally frequent

=== cards surprise.nets
? [derive] A 10-class model has just been initialised. What should the first loss be, and what does 8 tell you?
= About $\log 10 \approx 2.3$. A loss of 8 means confident wrong guesses: the last layer's scale is too large.
+ About 2.3; 8 means confident wrong guesses
- About 0.1; 8 means the data are broken
- About 10; 8 means it already learned something
? [derive] Gradient of cross-entropy with respect to the logits?
= Softmax output minus one-hot target. It is bounded and largest for confident mistakes.
+ Softmax output minus one-hot target
- One-hot target divided by softmax output
- The logarithm of the softmax output
? [explain] Why not squared error on softmax outputs?
= When the model is confident and wrong, softmax is saturated and its slope is nearly 0. The worst mistakes then teach the least.
+ When it is confident and wrong, the gradient is almost 0
- Squared error cannot be differentiated there
- The loss would become negative

=== cards chain.nets
? [explain] What are the two factors in the gradient of any weight in a linear layer?
= The gradient that arrives at its output, and the input value it was multiplied by in the forward pass.
+ The gradient at its output and the input it was multiplied by
- The weight itself and the learning rate
- The gradient at its input and the bias
? [build] Forward: `a = x @ W1.T; h = relu(a); z = h @ W2.T`. Given `dz`, write `dW1`.
= `da = (dz @ W2) * (a > 0)`, then `dW1 = da.T @ x`.
+ `da = (dz @ W2) * (a > 0)`, then `da.T @ x`
- `da = dz @ W2.T`, then `x.T @ da`
- `da = (dz @ W2) * h`, then `da @ x`
? [explain] Why does backpropagation go from the loss to the input and not the other way?
= The loss is a single number, so a row vector times a Jacobian stays small at every layer. Going forward, you would need one pass per input or weight.
+ The loss is a single number, so little is carried along
- The input does not have a gradient
- The weights of the last layer matter most

=== cards descend.nets
? [build] Name the four phases of a training step in order.
= Forward, loss, backward, update.
+ Forward, loss, backward, update
- Forward, backward, loss, update
- Loss, forward, update, backward
? [fix] The training loss rises from the first step on. What are the first two suspects?
= The sign of the update, and a learning rate above the stability limit. Try a rate a hundred times smaller: if the loss still rises, it is the sign.
+ The sign of the update, and a rate that is too high
- Too little data, and too many layers
- A batch that is too large, and missing dropout
? [explain] In softmax regression, when does the gradient for the weights vanish?
= When the predicted probabilities match the targets on average, weighted by the inputs: $x^{\top}(p - y) = 0$.
+ When $x^{\top}(p - y) = 0$
- When every prediction is exactly right
- When all weights are zero

=== cards shape.nets
? [explain] Which operation in a classifier finally removes the batch axis?
= The mean in the loss. Everything before it treats the batch as an axis that comes along.
+ The mean in the loss
- The softmax
- The last linear layer
? [fix] `classify` loops over examples with `W @ x`. Write the batched line.
= `X @ W.T + b`: examples in rows, so the weight is transposed.
+ `X @ W.T + b`
- `W @ X + b`
- `X @ W + b.T`
? [explain] Does a larger batch need more parameters? More memory?
= No parameters. It needs more activations, one set per example.
+ No parameters, but more memory
- More parameters and more memory
- More parameters, the same memory

=== cards scale.nets
? [derive] Fan-in $n$, ReLU after each layer. Which weight std keeps the signal's size, and why the 2?
= $\sqrt{2/n}$. The sum multiplies the variance by $n$, and ReLU removes half of the energy.
+ $\sqrt{2/n}$, because ReLU removes half of the energy
- $2/n$, because each unit has two sides
- $\sqrt{1/(2n)}$, because ReLU doubles the energy
? [derive] Each layer scales the signal by 0.8. What is left after 30 layers?
= $0.8^{30} \approx 0.001$. Errors in scale multiply with depth.
+ About $0.001$
- About $0.24$
- About $0.03$
? [fix] All weights of a hidden layer start at the same constant. What goes wrong?
= All its units compute the same value and receive the same gradient. They stay copies of one unit for ever.
+ All its units stay copies of one unit
- The layer always returns zero
- The gradients explode at once

=== cards skip.nets
? [derive] $y = x + f(x)$. What is the Jacobian, and why does it help?
= $I + f'(x)$. Even if $f'$ is tiny, the gradient passes unchanged through the identity.
+ $I + f'(x)$: the gradient always has a free path
- $f'(x)$: the shortcut costs nothing
- $x + f'(x)$: large inputs give large gradients
? [build] How do you make a residual block start as the identity and still learn?
= Set only the *last* layer of the branch to zero. If all its layers are zero, no gradient flows.
+ Set only the last layer of the branch to zero
- Set all layers of the branch to zero
- Set the shortcut to zero
? [fix] Someone wrote `relu(x + f(x))`. What does it do to the residual stream?
= It clips the identity path: negative values can never pass. Keep activations inside the branch.
+ Negative values can no longer pass
- The gradient is counted twice
- The branch is ignored

=== cards gate.nets
? [explain] In what sense is a ReLU network linear?
= Near a given input the pattern of open units is fixed, and the network equals one matrix plus a constant. Other inputs get other matrices.
+ Near a given input it equals one matrix plus a constant
- Its output doubles when the input doubles by any amount
- All its weights lie on a straight line
? [explain] What does a GLU let the network do that ReLU does not?
= The gate is computed by its own projection. It can pass large negative values and multiply two learned features.
+ Multiply two learned features, and pass negative values
- Work without any weights
- Use only half of the memory
? [derive] How wide is a gated layer with the same weight count as $C \to 4C \to C$?
= $\frac{8}{3}C$: three matrices $C\times h$ instead of two $C\times 4C$.
+ $\frac{8}{3}C$
- $2C$
- $6C$

=== cards hold.nets
? [explain] What is each of the three splits for?
= Training: the optimiser. Validation: your decisions. Test: one final number, looked at once.
+ Optimiser, your decisions, one final number
- Optimiser, final number, spare data
- Your decisions, optimiser, bug search
? [fix] You standardised all data and then split it. What leaked, and what is the right order?
= The mean and std contain validation rows. Split first, fit statistics on training rows, apply them to both.
+ Validation rows went into the mean: split first
- Nothing leaked, standardising does not use labels
- The labels leaked: standardise them as well
? [explain] You tried 300 settings and report the best validation score. Why is it too high?
= The maximum of many noisy scores is partly luck. The choice has fitted the validation set.
+ The maximum of many noisy scores is partly luck
- The validation set gets smaller each time
- The model saw the validation labels in training

=== cards rank.nets
? [explain] What does a linear autoencoder with $k$ code units learn at best?
= The subspace of the top $k$ principal directions, the same as PCA. The codes themselves may be any invertible mix of them.
+ The top $k$ principal directions, like PCA
- The $k$ most frequent examples
- Any smooth curve through the data
? [explain] Why is the reconstruction error useful for finding unusual inputs?
= The narrow code has room only for what the training data has in common. Anything else is rebuilt badly.
+ Only what the training data share fits through the narrow code
- Unusual inputs are always larger
- The code of unusual inputs is empty
? [derive] Centred data has singular values 4, 2, 1. Which share of the energy is lost with $k = 1$?
= $(4 + 1)/(16 + 4 + 1) = 5/21$, about 24 percent.
+ About 24 percent
- About 43 percent
- About 76 percent

=== cards shape.torch
? [build] A `uint8` image batch $(B, h, w, 3)$ has to become what a PyTorch CNN wants. One line?
= `x.permute(0, 3, 1, 2).float() / 255`.
+ `x.permute(0, 3, 1, 2).float() / 255`
- `x.view(B, 3, h, w).float() / 255`
- `x.permute(0, 2, 3, 1) / 255`
? [fix] "Expected all tensors to be on the same device." How do you find the culprit quickly?
= Print `x.device` and `next(model.parameters()).device`. Usual suspects are tensors created inside `forward` without `device=x.device`.
+ Print the device of `x` and of the parameters
- Lower the batch size until the error is gone
- Call `.cpu()` on the loss
? [explain] Which dtype for class labels, which for inputs?
= `int64` for class numbers, `float32` for inputs.
+ `int64` for labels, `float32` for inputs
- `float32` for labels, `int64` for inputs
- `float32` for both

=== cards view.torch
? [derive] A $(4, 5, 6)$ tensor lies in reading order. What is its stride, and after `transpose(0, 2)`?
= $(30, 6, 1)$, then $(1, 6, 30)$. No number moved.
+ $(30, 6, 1)$, then $(1, 6, 30)$
- $(4, 5, 6)$, then $(6, 5, 4)$
- $(1, 4, 20)$, then $(20, 4, 1)$
? [fix] `x.transpose(1, 2).view(B, -1)` fails. Why, and what works?
= After the transpose no single stride describes the flat order. Use `reshape`, which copies when needed.
+ Memory no longer fits a single stride: use `reshape`
- The tensor lost elements: use `squeeze`
- `view` needs a float tensor: use `.float()`
? [explain] Which indexing returns a view and which a copy: `x[2:5]`, `x[[2, 3, 4]]`?
= The slice is a view. A list of indices always copies.
+ The slice is a view, the list copies
- Both are views
- The slice copies, the list is a view
? [fix] Merging heads with `x.view(B, T, C)` on a $(B, H, T, D)$ tensor runs but scrambles. Why?
= `view` merges neighbouring axes only. Bring `H` next to `D` first: `x.transpose(1, 2).reshape(B, T, C)`.
+ `H` and `D` are not neighbours: transpose first
- `C` must come before `T`: permute afterwards
- `view` copies the data: use `clone()`

=== cards mix.torch
? [explain] How do `bmm` and `@` differ?
= `bmm` wants exactly three axes and equal batch sizes. `@` broadcasts all axes in front of the last two.
+ `bmm` wants exactly three axes, `@` broadcasts
- `bmm` multiplies elementwise, `@` sums
- `@` wants exactly three axes, `bmm` broadcasts
? [derive] $A$ is $(n, k)$, $B$ is $(k, n)$, $v$ is $(n,)$. Cost of $(AB)v$ against $A(Bv)$?
= About $n^2k$ against $2nk$ multiplications.
+ $n^2k$ against $2nk$
- $nk^2$ against $n^2$
- Both $n^2k$
? [build] Each of G groups has its own matrix `W` $(G, D, C)$, and `x` is $(B, G, C)$. The einsum?
= `einsum('bgc,gdc->bgd', x, W)`. The group letter survives, only `c` is summed.
+ `einsum('bgc,gdc->bgd', x, W)`
- `einsum('bgc,gdc->bd', x, W)`
- `einsum('bgc,gdc->gdc', x, W)`

=== cards slope.torch
? [explain] What does `backward()` do to `.grad`?
= It adds. That is right for values used twice, and the reason for `zero_grad()`.
+ It adds to it
- It replaces it
- It sets it to zero
? [build] Get a gradient without touching any `.grad`.
= `g, = torch.autograd.grad(loss, w)`.
+ `g, = torch.autograd.grad(loss, w)`
- `g = w.grad.clone()` after `backward()`
- `g = loss.detach() / w`
? [explain] Why compare gradients in `float64`, with a central difference?
= The central difference has error $\varepsilon^2$ instead of $\varepsilon$. In `float32`, rounding divided by $\varepsilon$ hides the answer.
+ Otherwise rounding and step error hide the answer
- `float32` has no gradients
- One-sided differences are always zero

=== cards chain.torch
? [explain] Why must autograd visit a node only after all of its users?
= The node's gradient is the sum over all paths. Before the last user has reported, the sum is not complete.
+ Its gradient is the sum over all paths
- Its value is still being computed
- Its memory is freed by the first user
? [fix] "One of the variables needed for gradient computation has been modified by an inplace operation." What happened?
= A tensor that was saved for the backward pass was overwritten. Replace `y += 1` by `y = y + 1`.
+ A tensor saved for the backward pass was overwritten
- `backward()` was called before `forward()`
- The variable has no `requires_grad`
? [build] Round in the forward pass, pass the gradient through unchanged. One line?
= `x + (x.round() - x).detach()`.
+ `x + (x.round() - x).detach()`
- `x.round().detach()`
- `(x + x.round()).detach() - x`
? [fix] A parameter gets a wrong gradient, without any error, after you wrote `x / x.norm().item()`. Why?
= `.item()` turns the norm into a constant, so the path through it is missing from the graph.
+ The norm became a constant, so one path is missing
- `.item()` rounds the norm to a whole number
- Division has no gradient

=== cards compose.torch
? [explain] Parameter, buffer, plain attribute: which are trained, which are saved?
= Parameters are trained and saved. Buffers are saved and moved but not trained. Plain tensors are neither.
+ Buffers are saved but not trained, plain tensors are neither
- Buffers are trained but not saved, plain tensors are both
- All three are saved, only parameters are trained
? [fix] A model keeps its layers in a Python list. What breaks?
= `parameters()`, `state_dict()` and `.to()` do not find them. Use `nn.ModuleList`.
+ `parameters()` and `.to()` do not find them
- The layers run in the wrong order
- The list copies the weights at each call
? [build] How do you freeze a pretrained body?
= `body.requires_grad_(False)`, and `body.eval()` if it contains batch norm or dropout.
+ `body.requires_grad_(False)`
- `body.zero_grad()`
- `body.detach()`

=== cards embed.torch
? [explain] Why is an embedding lookup the same as a linear layer?
= One-hot times matrix picks one row. The lookup skips the multiplications by zero.
+ One-hot times matrix picks one row
- Both use the same random start
- An embedding has a bias of zero
? [derive] Which rows of an embedding get a gradient after one batch?
= Only rows whose token occurred, unless the table is tied to the output layer. Then every row does.
+ Only those whose token occurred
- All rows, always
- Only the row of the last token
? [build] How do you tie the output layer to the embedding?
= `head.weight = emb.weight`. Both are $(V, C)$, and `parameters()` counts the tensor once.
+ `head.weight = emb.weight`
- `head.weight.data.copy_(emb.weight)`
- `head = emb`

=== cards surprise.torch
? [fix] The loss of a 10-class model stops at about 1.46 even on ten examples. Cause?
= Softmax is applied before `F.cross_entropy`, which applies it again. The best possible loss is then $-\log\frac{e}{e+9}$.
+ Softmax is applied twice
- The learning rate is zero
- The labels start at 1
? [build] Logits are $(B, T, V)$, targets $(B, T)$. Two correct ways to call `F.cross_entropy`?
= `F.cross_entropy(z.transpose(1, 2), y)` or `F.cross_entropy(z.reshape(-1, V), y.reshape(-1))`.
+ `F.cross_entropy(z.transpose(1, 2), y)`
- `F.cross_entropy(z, y)`
- `F.cross_entropy(z.transpose(0, 1), y)`
? [explain] What does label `-100` do?
= It is the default `ignore_index`: the position adds nothing to the sum and nothing to the count.
+ The position is ignored
- The position counts as wrong
- The position gets a negative loss

=== cards descend.torch
? [build] Write the body of a training step from memory.
= `loss = F.cross_entropy(model(x), y); opt.zero_grad(); loss.backward(); opt.step()`, then `sched.step()`.
+ Loss, `zero_grad()`, `backward()`, `step()`
- Loss, `backward()`, `zero_grad()`, `step()`
- `step()`, loss, `backward()`, `zero_grad()`
? [explain] `model.eval()` and `torch.no_grad()`: what does each one change?
= `eval()` changes what layers compute (dropout, batch norm). `no_grad()` changes what is recorded. You need both.
+ `eval()` changes the layers, `no_grad()` the recording
- `eval()` stops the recording, `no_grad()` stops dropout
- Both do the same
? [fix] After replacing `model.head`, the head never trains. Why?
= The optimiser was created before and still holds the old tensors. Build it after the last change.
+ The optimiser still holds the old tensors
- New layers are frozen by default
- The head needs a second `backward()`
? [explain] What belongs in a checkpoint besides the weights?
= Optimiser state, schedule, step, position in the data, random generators, and the loss scale with `fp16`.
+ Optimiser state, step, schedule, random state
- Only the learning rate
- The gradients of the last batch

=== cards sample.torch
? [explain] Who does what: Dataset, sampler, collate function?
= Dataset: index to example. Sampler: order of indices. Collate: list of examples to batch.
+ Dataset: one example. Sampler: order. Collate: batch
- Dataset: batch. Sampler: one example. Collate: order
- Dataset: order. Sampler: batch. Collate: one example
? [fix] All worker processes create the same random crops. Why, and what helps?
= Each worker copied the same NumPy state. Seed NumPy and `random` in `worker_init_fn` from `torch.initial_seed()`.
+ They copied the same NumPy state: seed each worker
- They read the same file: shuffle the files
- They share one memory: use one worker
? [explain] When is `drop_last=True` right, and when wrong?
= Right in training, where a tiny last batch is noisy. Wrong in evaluation, where every example must count.
+ Right in training, wrong in evaluation
- Wrong in training, right in evaluation
- Right in both, if the batch is small

=== cards digits.torch
? [explain] Why is it safe to compute a matmul in `bf16` but not to store the weights in it?
= Small errors in activations average out. A small update is less than half a step of a `bf16` weight and disappears completely.
+ Small updates would vanish in stored `bf16` weights
- `bf16` weights cannot be saved to disk
- `bf16` cannot hold numbers above 1
? [fix] `(images - 128) / 64` on a `uint8` batch makes dark pixels bright. Why?
= Unsigned integers wrap around: $0 - 128$ becomes 128. Convert to float first.
+ Unsigned integers wrap around
- 64 is larger than the pixel values
- Division rounds everything up
? [explain] Which operations does autocast keep in 32 bits?
= Those that sum or exponentiate over many values: softmax, losses, norms, long sums.
+ Softmax, losses, norms, long sums
- Matrix products and convolutions
- Additions and ReLU

=== cards trade.torch
? [explain] Why does training need far more memory than inference for the same batch?
= Autograd keeps the inputs or outputs of nearly every layer until the backward pass has used them.
+ Values of nearly every layer are kept for the backward pass
- The weights are stored once per example
- Training uses 64-bit numbers
? [fix] Memory grows a little with each step. What do you search for in the code?
= Tensors with a history that outlive the step: `total += loss`, lists of losses or outputs. Use `.item()` or `.detach()`.
+ Tensors with a history, such as `total += loss`
- A learning rate that is too high
- Batches of different content
? [derive] A linear layer gets a $(64, 1000)$ `float32` input. How many bytes does autograd keep for its weight gradient?
= The input: $64\cdot 1000\cdot 4 = 256\,000$ bytes.
+ $256\,000$
- $64\,000$
- $4\,000$

=== cards lookup.torch
? [explain] What does `True` mean in a boolean `attn_mask` of `F.scaled_dot_product_attention`?
= Take part. In `nn.MultiheadAttention` it means the opposite: ignore.
+ Take part
- Ignore
- Mask after the softmax
? [fix] With a padding mask some outputs are `nan`. Why?
= A query has no allowed key, so softmax sees only $-\infty$. Mask padded *keys*, not padded queries.
+ Some query has no allowed key
- The padding tokens have large embeddings
- The mask has the wrong dtype
? [build] Shape of a padding mask for scores $(B, H, T, S)$, built from `real` with shape $(B, S)$?
= `real[:, None, None, :]`, which is $(B, 1, 1, S)$ and broadcasts over heads and queries.
+ $(B, 1, 1, S)$
- $(B, 1, S, 1)$
- $(1, B, S, S)$
? [fix] Dropout in the attention call stays active after `model.eval()`. Repair?
= Pass `dropout_p=self.p if self.training else 0.0`. The function does not know the mode.
+ Pass `dropout_p=0.0` when not training
- Call `model.eval()` twice
- Put the call under `torch.no_grad()`

=== cards share.torch
? [explain] Why does JAX pass parameters as an argument?
= Transformations such as `grad`, `vmap` and `jit` need pure functions: no hidden state that is read or changed.
+ `grad`, `vmap` and `jit` need pure functions
- Parameters are too large to be stored
- Arguments are faster than attributes
? [explain] Why has a JAX training loop no `zero_grad()`?
= `jax.grad` returns fresh gradients as values. There is no buffer in which old ones could remain.
+ `jax.grad` returns fresh gradients as values
- `jax.grad` clears the buffer by itself
- JAX trains with one batch only
? [derive] The gradient of one example for a linear layer is $x\,\delta^{\top}$. What is its norm?
= $\|x\|\cdot\|\delta\|$. You never need to build the matrix.
+ $\|x\|\cdot\|\delta\|$
- $\|x\| + \|\delta\|$
- $x\cdot\delta$

=== cards measure.torch
? [build] How do you record the output of every ReLU without changing the model?
= `m.register_forward_hook(fn)` on each, store statistics in `fn`, and call `handle.remove()` afterwards.
+ With `register_forward_hook` on each
- With `print` inside `torch.relu`
- With `state_dict()` after the forward pass
? [fix] You register hooks in a loop, and all results land under the last layer's name. Why?
= The closures share the loop variable. Bind it with a default argument or create the hook in a helper function.
+ The closures share the loop variable
- Hooks run in reverse order
- Only one hook per model is allowed
? [explain] What happens if a forward hook returns a tensor?
= It replaces the module's output. Return `None` if you only want to look.
+ It replaces the module's output
- It is added to the output
- It is ignored

=== cards average.train
? [explain] What do Adam's two averages remember?
= The first the direction of the gradient, the second its typical squared size for each weight.
+ The gradient's direction and its typical squared size
- The loss and the learning rate
- The last weight and the best weight
? [derive] What is the size of Adam's first step for a weight with gradient $10^{-4}$ and rate 0.001?
= 0.001. After bias correction the ratio is the sign of the gradient (as long as $\varepsilon$ is far smaller).
+ $0.001$
- $10^{-7}$
- $10^{-4}$
? [explain] What does AdamW change?
= Weight decay acts directly on the weight and is not divided by $\sqrt{\hat v}$. Every weight shrinks by the same factor.
+ Weight decay acts directly on the weights
- The second average is left out
- The learning rate falls by itself
? [derive] SGD with momentum 0.9 in PyTorch's form and a constant gradient. How much larger do steps become?
= Ten times: $1/(1 - 0.9)$.
+ 10 times
- 9 times
- 1.9 times

=== cards descend.train
? [explain] Why does a constant learning rate stop improving at some point?
= Each step adds noise proportional to the rate. Progress and noise balance at a distance that only a smaller rate reduces.
+ Noise and progress balance at some distance
- The gradient becomes exactly zero
- The optimiser runs out of memory
? [explain] Name two reasons for warmup.
= The surface is steepest at the start, and Adam's averages rest on very few gradients.
+ The steep start, and averages over few gradients
- Slow data loading, and cold hardware
- Too many parameters, and too little data
? [fix] The schedule was made for 10 000 steps, but the rate has barely moved at the end. What happened?
= `sched.step()` was called once per epoch and not once per update.
+ `sched.step()` was called once per epoch
- The optimiser was built twice
- The rate was already at its minimum

=== cards scale.train
? [derive] Input $(B, C, h, w)$. Over which axes do batch norm and layer norm (over C, h, w) average?
= Batch: $B, h, w$, one mean per channel. Layer: $C, h, w$, one mean per example.
+ Batch: one mean per channel. Layer: one per example
- Batch: one mean per example. Layer: one per channel
- Both: one mean for the whole batch
? [explain] Why does batch norm need running averages, and layer norm not?
= At inference there may be no batch to measure. Layer norm uses only the example itself, in both modes.
+ At inference there may be no batch to measure
- Layer norm has no parameters
- Batch norm has too many channels
? [explain] Why does the gradient have to flow through the batch mean and variance?
= Otherwise the optimiser proposes shifts and stretches that the layer cancels at once. Weights grow without effect on the loss.
+ Otherwise the optimiser proposes changes the layer cancels
- Otherwise the mean would be zero
- Otherwise the running averages stay empty
? [explain] What does RMS norm leave out?
= Subtracting the mean, and usually the bias. It only divides by the root mean square.
+ Subtracting the mean
- Dividing by the size
- The learned scale

=== cards sample.train
? [derive] The batch grows from 32 to 512. How much smaller is the typical gradient error?
= $\sqrt{16} = 4$ times.
+ 4 times
- 16 times
- 2 times
? [explain] When does a larger batch stop paying off?
= When the noise in the batch gradient is smaller than the gradient itself. More examples then repeat the same message.
+ When its noise is smaller than the gradient itself
- When it no longer fits into one epoch
- When it is larger than the number of classes
? [explain] What does the linear scaling rule say, and where does it end?
= Multiply the SGD rate by the same factor as the batch. It ends at the stability limit set by the curvature.
+ Scale the rate like the batch, up to the stability limit
- Scale the rate by the square of the batch, without limit
- Lower the rate when the batch grows

=== cards chain.train
? [explain] Why clip the global norm and not each entry?
= One common factor keeps the direction and only shortens the step. Clipping entries changes the direction.
+ It keeps the direction
- It is the only one that prevents nan
- It makes every entry equally large
? [fix] Four micro-batches hold different numbers of real tokens. How do you accumulate correctly?
= Use the summed loss of each and divide by the *total* number of real tokens.
+ Sum the losses and divide by the total number of tokens
- Average the four mean losses
- Use only the micro-batch with the most tokens
? [build] Where does clipping go in a loop with accumulation?
= After the last `backward()`, before `step()`, exactly once. With a loss scaler, after `unscale_`.
+ After the last `backward()`, before `step()`
- After every `backward()`
- After `step()`

=== cards gate.train
? [derive] Dropout with $p = 0.2$. By which factor are survivors multiplied in training, and why?
= $1/0.8 = 1.25$, so that the expected value stays the same and evaluation needs no correction.
+ 1.25, so the expected value stays the same
- 0.8, so the values do not grow
- 5, because one fifth is removed
? [fix] Predictions change from call to call after `eval()`. The model uses `F.dropout(h, 0.1)`. Repair?
= `F.dropout(h, 0.1, training=self.training)`. The functional form does not see the mode.
+ `F.dropout(h, 0.1, training=self.training)`
- `F.dropout(h, 0.0).detach()`
- `F.dropout(h, 0.1, inplace=True)`
? [explain] What does drop path remove, and where is it used?
= The whole residual branch for an example. It trains networks of random depth, mostly in vision transformers.
+ A whole residual branch
- A whole training example
- A connection between two tokens

=== cards hold.train
? [explain] Which tensors should not be decayed?
= Biases, scales of norm layers, usually embeddings. Decay is meant for matrices.
+ Biases, scales of norm layers, usually embeddings
- The matrices of the hidden layers
- Everything except the last layer
? [fix] `best = model.state_dict()` always equals the final model. Why?
= It holds references to live tensors. Use `copy.deepcopy(model.state_dict())`.
+ It holds references to live tensors
- `state_dict()` returns only the shapes
- The best model is always the last one
? [derive] With label smoothing 0.1 and 10 classes, which target does the correct class get?
= $0.9 + 0.1/10 = 0.91$. The loss can therefore never reach 0.
+ $0.91$
- $0.90$
- $0.99$
? [explain] A regulariser works. What should happen to the *training* accuracy?
= It may fall, while validation improves. It makes memorising more expensive.
+ It may fall
- It must rise
- It must stay the same

=== cards digits.train
? [explain] What does loss scaling rescue, and why is it exact?
= Gradients too small for `fp16`. They are linear in the loss, so multiplying by $S$ and dividing later changes nothing else.
+ Gradients too small for `fp16`
- Weights too large for `fp16`
- Losses that are negative
? [fix] With a loss scaler, clipping reduces every gradient to almost nothing. What is missing?
= `scaler.unscale_(opt)` before clipping. The norm was still multiplied by the scale.
+ `scaler.unscale_(opt)` before clipping
- `scaler.update()` before the forward pass
- A second `scaler.scale(loss)`
? [explain] Why does `bf16` need no loss scaler?
= It has the exponent range of `fp32`. It gives up digits, not range.
+ It has the range of `fp32`
- It has the precision of `fp32`
- It never rounds

=== cards trade.train
? [derive] Memory per trained parameter with Adam in `fp32`?
= 16 bytes: weight, gradient and two averages, 4 bytes each.
+ 16 bytes
- 8 bytes
- 4 bytes
? [explain] Out of memory at batch size 1. Which remedies are pointless?
= Smaller batches and accumulation. Reduce the fixed part, for example with LoRA, or shorten the sequence and use checkpointing if activations are the problem.
+ Smaller batches and accumulation
- LoRA and shorter sequences
- Checkpointing and shorter sequences
? [explain] Which of the four accounts does mixed precision shrink?
= Activations. Weights, gradients and optimiser state stay in 32 bits.
+ Activations
- Weights
- Optimiser state

=== cards measure.train
? [explain] What is the first test for a model that does not learn?
= Overfit one small batch. If the loss does not go to about 0, the code is broken, not the data.
+ Overfit one small batch
- Train on twice as much data
- Add a layer and compare
? [fix] The loss is flat at exactly $\log V$. Name three suspects.
= Dead units or no gradient, a rate that is far too small, labels that do not match the inputs.
+ Dead units, a tiny rate, labels that do not match
- Too much data, too many epochs, a small batch
- Overfitting, missing dropout, a large model
? [explain] Training loss falls and validation loss rises. What does that show, and what does it not show?
= Memorising has begun. It does not show a bug: the model can learn, so work on data and regularisation.
+ Memorising has begun
- There is a bug in the backward pass
- The model is too small
? [build] Which numbers do you log besides the loss?
= Gradient norm, learning rate, validation loss, and now and then the spread of activations per layer.
+ Gradient norm, learning rate, validation loss
- The number of parameters and layers
- Only the time per step
