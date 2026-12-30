=== cards mix.nets
? [derive] `nn.Linear(300, 50)`: shape of `weight`, and number of trained values?
= Weight $(50, 300)$, outputs first. With the bias $50\cdot 301 = 15\,050$ values.
? [derive] $y = xW^{\top} + b$ with a batch in rows, and `g` is the gradient for `y`. Gradients for $W$ and $b$?
= `g.T @ x` and `g.sum(0)`. No division by the batch: the loss already decided that.
? [explain] What can two linear layers in a row do that a single one cannot?
= Nothing new. $W_2W_1$ is one matrix. If the middle is narrow, the pair can even do less.

=== cards slope.nets
? [explain] Why did sigmoid lose its place inside deep networks?
= Its slope is at most $1/4$, so ten layers scale the gradient by less than $10^{-6}$. ReLU has slope 1 wherever it is on.
? [derive] Write the slopes of sigmoid and tanh using only their outputs $y$.
= Sigmoid: $y(1-y)$. Tanh: $1 - y^2$.
? [fix] A third of the ReLU units output 0 for every example. Name the illness and two remedies.
= Dead units: slope 0, so no gradient reaches them. Lower the learning rate, repair the initial scale, or use a leaky or smooth activation.

=== cards compose.nets
? [explain] What does one hidden ReLU unit add to the function of a network with one input?
= One hinge: its bias sets where the curve bends, its output weight sets by how much the slope changes.
? [derive] Doubling the width of all hidden layers changes the parameter count of a deep MLP by roughly which factor?
= Four, because weights between hidden layers grow with the square of the width.
? [explain] Universal approximation says a wide enough network can fit any continuous function. What does it not say?
= That gradient descent finds the weights, how wide "enough" is, or that the fit generalises.

=== cards score.nets
? [explain] For the predicted class, do you need softmax?
= No. Softmax keeps the order, so `argmax` of the logits is enough. You need it for probabilities and for the loss.
? [build] Pick the probability of the correct class for each row of `p` with shape $(B, V)$.
= `p[torch.arange(B), y]`, or `p.gather(1, y[:, None])[:, 0]`. `p[:, y]` would give a $(B, B)$ matrix.
? [explain] When do you use V sigmoids instead of one softmax?
= When several labels can be true at once. Softmax makes the classes compete for one unit of probability.

=== cards surprise.nets
? [derive] A 10-class model has just been initialised. What should the first loss be, and what does 8 tell you?
= About $\log 10 \approx 2.3$. A loss of 8 means confident wrong guesses: the last layer's scale is too large.
? [derive] Gradient of cross-entropy with respect to the logits?
= Softmax output minus one-hot target. It is bounded and largest for confident mistakes.
? [explain] Why not squared error on softmax outputs?
= When the model is confident and wrong, softmax is saturated and its slope is nearly 0. The worst mistakes then teach the least.

=== cards chain.nets
? [explain] What are the two factors in the gradient of any weight in a linear layer?
= The gradient that arrives at its output, and the input value it was multiplied by in the forward pass.
? [build] Forward: `a = x @ W1.T; h = relu(a); z = h @ W2.T`. Given `dz`, write `dW1`.
= `da = (dz @ W2) * (a > 0)`, then `dW1 = da.T @ x`.
? [explain] Why does backpropagation go from the loss to the input and not the other way?
= The loss is a single number, so a row vector times a Jacobian stays small at every layer. Going forward, you would need one pass per input or weight.

=== cards descend.nets
? [build] Name the four phases of a training step in order.
= Forward, loss, backward, update.
? [fix] The training loss rises from the first step on. What are the first two suspects?
= The sign of the update, and a learning rate above the stability limit. Try a rate a hundred times smaller: if the loss still rises, it is the sign.
? [explain] In softmax regression, when does the gradient for the weights vanish?
= When the predicted probabilities match the targets on average, weighted by the inputs: $x^{\top}(p - y) = 0$.

=== cards shape.nets
? [explain] Which operation in a classifier finally removes the batch axis?
= The mean in the loss. Everything before it treats the batch as an axis that comes along.
? [fix] `classify` loops over examples with `W @ x`. Write the batched line.
= `X @ W.T + b`: examples in rows, so the weight is transposed.
? [explain] Does a larger batch need more parameters? More memory?
= No parameters. It needs more activations, one set per example.

=== cards scale.nets
? [derive] Fan-in $n$, ReLU after each layer. Which weight std keeps the signal's size, and why the 2?
= $\sqrt{2/n}$. The sum multiplies the variance by $n$, and ReLU removes half of the energy.
? [derive] Each layer scales the signal by 0.8. What is left after 30 layers?
= $0.8^{30} \approx 0.001$. Errors in scale multiply with depth.
? [fix] All weights of a hidden layer start at the same constant. What goes wrong?
= All its units compute the same value and receive the same gradient. They stay copies of one unit for ever.

=== cards skip.nets
? [derive] $y = x + f(x)$. What is the Jacobian, and why does it help?
= $I + f'(x)$. Even if $f'$ is tiny, the gradient passes unchanged through the identity.
? [build] How do you make a residual block start as the identity and still learn?
= Set only the *last* layer of the branch to zero. If all its layers are zero, no gradient flows.
? [fix] Someone wrote `relu(x + f(x))`. What does it do to the residual stream?
= It clips the identity path: negative values can never pass. Keep activations inside the branch.

=== cards gate.nets
? [explain] In what sense is a ReLU network linear?
= Near a given input the pattern of open units is fixed, and the network equals one matrix plus a constant. Other inputs get other matrices.
? [explain] What does a GLU let the network do that ReLU does not?
= The gate is computed by its own projection. It can pass large negative values and multiply two learned features.
? [derive] How wide is a gated layer with the same weight count as $C \to 4C \to C$?
= $\frac{8}{3}C$: three matrices $C\times h$ instead of two $C\times 4C$.

=== cards hold.nets
? [explain] What is each of the three splits for?
= Training: the optimiser. Validation: your decisions. Test: one final number, looked at once.
? [fix] You standardised all data and then split it. What leaked, and what is the right order?
= The mean and std contain validation rows. Split first, fit statistics on training rows, apply them to both.
? [explain] You tried 300 settings and report the best validation score. Why is it too high?
= The maximum of many noisy scores is partly luck. The choice has fitted the validation set.

=== cards rank.nets
? [explain] What does a linear autoencoder with $k$ code units learn at best?
= The subspace of the top $k$ principal directions, the same as PCA. The codes themselves may be any invertible mix of them.
? [explain] Why is the reconstruction error useful for finding unusual inputs?
= The narrow code has room only for what the training data has in common. Anything else is rebuilt badly.
? [derive] Centred data has singular values 4, 2, 1. Which share of the energy is lost with $k = 1$?
= $(4 + 1)/(16 + 4 + 1) = 5/21$, about 24 percent.

=== cards shape.torch
? [build] A `uint8` image batch $(B, h, w, 3)$ has to become what a PyTorch CNN wants. One line?
= `x.permute(0, 3, 1, 2).float() / 255`.
? [fix] "Expected all tensors to be on the same device." How do you find the culprit quickly?
= Print `x.device` and `next(model.parameters()).device`. Usual suspects are tensors created inside `forward` without `device=x.device`.
? [explain] Which dtype for class labels, which for inputs?
= `int64` for class numbers, `float32` for inputs.

=== cards view.torch
? [derive] A $(4, 5, 6)$ tensor lies in reading order. What is its stride, and after `transpose(0, 2)`?
= $(30, 6, 1)$, then $(1, 6, 30)$. No number moved.
? [fix] `x.transpose(1, 2).view(B, -1)` fails. Why, and what works?
= After the transpose no single stride describes the flat order. Use `reshape`, which copies when needed.
? [explain] Which indexing returns a view and which a copy: `x[2:5]`, `x[[2, 3, 4]]`?
= The slice is a view. A list of indices always copies.
? [fix] Merging heads with `x.view(B, T, C)` on a $(B, H, T, D)$ tensor runs but scrambles. Why?
= `view` merges neighbouring axes only. Bring `H` next to `D` first: `x.transpose(1, 2).reshape(B, T, C)`.

=== cards mix.torch
? [explain] How do `bmm` and `@` differ?
= `bmm` wants exactly three axes and equal batch sizes. `@` broadcasts all axes in front of the last two.
? [derive] $A$ is $(n, k)$, $B$ is $(k, n)$, $v$ is $(n,)$. Cost of $(AB)v$ against $A(Bv)$?
= About $n^2k$ against $2nk$ multiplications.
? [build] Each of G groups has its own matrix `W` $(G, D, C)$, and `x` is $(B, G, C)$. The einsum?
= `einsum('bgc,gdc->bgd', x, W)`. The group letter survives, only `c` is summed.

=== cards slope.torch
? [explain] What does `backward()` do to `.grad`?
= It adds. That is right for values used twice, and the reason for `zero_grad()`.
? [build] Get a gradient without touching any `.grad`.
= `g, = torch.autograd.grad(loss, w)`.
? [explain] Why compare gradients in `float64`, with a central difference?
= The central difference has error $\varepsilon^2$ instead of $\varepsilon$. In `float32`, rounding divided by $\varepsilon$ hides the answer.

=== cards chain.torch
? [explain] Why must autograd visit a node only after all of its users?
= The node's gradient is the sum over all paths. Before the last user has reported, the sum is not complete.
? [fix] "One of the variables needed for gradient computation has been modified by an inplace operation." What happened?
= A tensor that was saved for the backward pass was overwritten. Replace `y += 1` by `y = y + 1`.
? [build] Round in the forward pass, pass the gradient through unchanged. One line?
= `x + (x.round() - x).detach()`.
? [fix] A parameter gets a wrong gradient, without any error, after you wrote `x / x.norm().item()`. Why?
= `.item()` turns the norm into a constant, so the path through it is missing from the graph.

=== cards compose.torch
? [explain] Parameter, buffer, plain attribute: which are trained, which are saved?
= Parameters are trained and saved. Buffers are saved and moved but not trained. Plain tensors are neither.
? [fix] A model keeps its layers in a Python list. What breaks?
= `parameters()`, `state_dict()` and `.to()` do not find them. Use `nn.ModuleList`.
? [build] How do you freeze a pretrained body?
= `body.requires_grad_(False)`, and `body.eval()` if it contains batch norm or dropout.

=== cards embed.torch
? [explain] Why is an embedding lookup the same as a linear layer?
= One-hot times matrix picks one row. The lookup skips the multiplications by zero.
? [derive] Which rows of an embedding get a gradient after one batch?
= Only rows whose token occurred, unless the table is tied to the output layer. Then every row does.
? [build] How do you tie the output layer to the embedding?
= `head.weight = emb.weight`. Both are $(V, C)$, and `parameters()` counts the tensor once.

=== cards surprise.torch
? [fix] The loss of a 10-class model stops at about 1.46 even on ten examples. Cause?
= Softmax is applied before `F.cross_entropy`, which applies it again. The best possible loss is then $-\log\frac{e}{e+9}$.
? [build] Logits are $(B, T, V)$, targets $(B, T)$. Two correct ways to call `F.cross_entropy`?
= `F.cross_entropy(z.transpose(1, 2), y)` or `F.cross_entropy(z.reshape(-1, V), y.reshape(-1))`.
? [explain] What does label `-100` do?
= It is the default `ignore_index`: the position adds nothing to the sum and nothing to the count.

=== cards descend.torch
? [build] Write the body of a training step from memory.
= `loss = F.cross_entropy(model(x), y); opt.zero_grad(); loss.backward(); opt.step()`, then `sched.step()`.
? [explain] `model.eval()` and `torch.no_grad()`: what does each one change?
= `eval()` changes what layers compute (dropout, batch norm). `no_grad()` changes what is recorded. You need both.
? [fix] After replacing `model.head`, the head never trains. Why?
= The optimiser was created before and still holds the old tensors. Build it after the last change.
? [explain] What belongs in a checkpoint besides the weights?
= Optimiser state, schedule, step, position in the data, random generators, and the loss scale with `fp16`.

=== cards sample.torch
? [explain] Who does what: Dataset, sampler, collate function?
= Dataset: index to example. Sampler: order of indices. Collate: list of examples to batch.
? [fix] All worker processes create the same random crops. Why, and what helps?
= Each worker copied the same NumPy state. Seed NumPy and `random` in `worker_init_fn` from `torch.initial_seed()`.
? [explain] When is `drop_last=True` right, and when wrong?
= Right in training, where a tiny last batch is noisy. Wrong in evaluation, where every example must count.

=== cards digits.torch
? [explain] Why is it safe to compute a matmul in `bf16` but not to store the weights in it?
= Small errors in activations average out. A small update is less than half a step of a `bf16` weight and disappears completely.
? [fix] `(images - 128) / 64` on a `uint8` batch makes dark pixels bright. Why?
= Unsigned integers wrap around: $0 - 128$ becomes 128. Convert to float first.
? [explain] Which operations does autocast keep in 32 bits?
= Those that sum or exponentiate over many values: softmax, losses, norms, long sums.

=== cards trade.torch
? [explain] Why does training need far more memory than inference for the same batch?
= Autograd keeps the inputs or outputs of nearly every layer until the backward pass has used them.
? [fix] Memory grows a little with each step. What do you search for in the code?
= Tensors with a history that outlive the step: `total += loss`, lists of losses or outputs. Use `.item()` or `.detach()`.
? [derive] A linear layer gets a $(64, 1000)$ `float32` input. How many bytes does autograd keep for its weight gradient?
= The input: $64\cdot 1000\cdot 4 = 256\,000$ bytes.

=== cards lookup.torch
? [explain] What does `True` mean in a boolean `attn_mask` of `F.scaled_dot_product_attention`?
= Take part. In `nn.MultiheadAttention` it means the opposite: ignore.
? [fix] With a padding mask some outputs are `nan`. Why?
= A query has no allowed key, so softmax sees only $-\infty$. Mask padded *keys*, not padded queries.
? [build] Shape of a padding mask for scores $(B, H, T, S)$, built from `real` with shape $(B, S)$?
= `real[:, None, None, :]`, which is $(B, 1, 1, S)$ and broadcasts over heads and queries.
? [fix] Dropout in the attention call stays active after `model.eval()`. Repair?
= Pass `dropout_p=self.p if self.training else 0.0`. The function does not know the mode.

=== cards share.torch
? [explain] Why does JAX pass parameters as an argument?
= Transformations such as `grad`, `vmap` and `jit` need pure functions: no hidden state that is read or changed.
? [explain] Why has a JAX training loop no `zero_grad()`?
= `jax.grad` returns fresh gradients as values. There is no buffer in which old ones could remain.
? [derive] The gradient of one example for a linear layer is $x\,\delta^{\top}$. What is its norm?
= $\|x\|\cdot\|\delta\|$. You never need to build the matrix.

=== cards measure.torch
? [build] How do you record the output of every ReLU without changing the model?
= `m.register_forward_hook(fn)` on each, store statistics in `fn`, and call `handle.remove()` afterwards.
? [fix] You register hooks in a loop, and all results land under the last layer's name. Why?
= The closures share the loop variable. Bind it with a default argument or create the hook in a helper function.
? [explain] What happens if a forward hook returns a tensor?
= It replaces the module's output. Return `None` if you only want to look.

=== cards average.train
? [explain] What do Adam's two averages remember?
= The first the direction of the gradient, the second its typical squared size for each weight.
? [derive] What is the size of Adam's first step for a weight with gradient $10^{-4}$ and rate 0.001?
= 0.001. After bias correction the ratio is the sign of the gradient (as long as $\varepsilon$ is far smaller).
? [explain] What does AdamW change?
= Weight decay acts directly on the weight and is not divided by $\sqrt{\hat v}$. Every weight shrinks by the same factor.
? [derive] SGD with momentum 0.9 in PyTorch's form and a constant gradient. How much larger do steps become?
= Ten times: $1/(1 - 0.9)$.

=== cards descend.train
? [explain] Why does a constant learning rate stop improving at some point?
= Each step adds noise proportional to the rate. Progress and noise balance at a distance that only a smaller rate reduces.
? [explain] Name two reasons for warmup.
= The surface is steepest at the start, and Adam's averages rest on very few gradients.
? [fix] The schedule was made for 10 000 steps, but the rate has barely moved at the end. What happened?
= `sched.step()` was called once per epoch and not once per update.

=== cards scale.train
? [derive] Input $(B, C, h, w)$. Over which axes do batch norm and layer norm (over C, h, w) average?
= Batch: $B, h, w$, one mean per channel. Layer: $C, h, w$, one mean per example.
? [explain] Why does batch norm need running averages, and layer norm not?
= At inference there may be no batch to measure. Layer norm uses only the example itself, in both modes.
? [explain] Why does the gradient have to flow through the batch mean and variance?
= Otherwise the optimiser proposes shifts and stretches that the layer cancels at once. Weights grow without effect on the loss.
? [explain] What does RMS norm leave out?
= Subtracting the mean, and usually the bias. It only divides by the root mean square.

=== cards sample.train
? [derive] The batch grows from 32 to 512. How much smaller is the typical gradient error?
= $\sqrt{16} = 4$ times.
? [explain] When does a larger batch stop paying off?
= When the noise in the batch gradient is smaller than the gradient itself. More examples then repeat the same message.
? [explain] What does the linear scaling rule say, and where does it end?
= Multiply the SGD rate by the same factor as the batch. It ends at the stability limit set by the curvature.

=== cards chain.train
? [explain] Why clip the global norm and not each entry?
= One common factor keeps the direction and only shortens the step. Clipping entries changes the direction.
? [fix] Four micro-batches hold different numbers of real tokens. How do you accumulate correctly?
= Use the summed loss of each and divide by the *total* number of real tokens.
? [build] Where does clipping go in a loop with accumulation?
= After the last `backward()`, before `step()`, exactly once. With a loss scaler, after `unscale_`.

=== cards gate.train
? [derive] Dropout with $p = 0.2$. By which factor are survivors multiplied in training, and why?
= $1/0.8 = 1.25$, so that the expected value stays the same and evaluation needs no correction.
? [fix] Predictions change from call to call after `eval()`. The model uses `F.dropout(h, 0.1)`. Repair?
= `F.dropout(h, 0.1, training=self.training)`. The functional form does not see the mode.
? [explain] What does drop path remove, and where is it used?
= The whole residual branch for an example. It trains networks of random depth, mostly in vision transformers.

=== cards hold.train
? [explain] Which tensors should not be decayed?
= Biases, scales of norm layers, usually embeddings. Decay is meant for matrices.
? [fix] `best = model.state_dict()` always equals the final model. Why?
= It holds references to live tensors. Use `copy.deepcopy(model.state_dict())`.
? [derive] With label smoothing 0.1 and 10 classes, which target does the correct class get?
= $0.9 + 0.1/10 = 0.91$. The loss can therefore never reach 0.
? [explain] A regulariser works. What should happen to the *training* accuracy?
= It may fall, while validation improves. It makes memorising more expensive.

=== cards digits.train
? [explain] What does loss scaling rescue, and why is it exact?
= Gradients too small for `fp16`. They are linear in the loss, so multiplying by $S$ and dividing later changes nothing else.
? [fix] With a loss scaler, clipping reduces every gradient to almost nothing. What is missing?
= `scaler.unscale_(opt)` before clipping. The norm was still multiplied by the scale.
? [explain] Why does `bf16` need no loss scaler?
= It has the exponent range of `fp32`. It gives up digits, not range.

=== cards trade.train
? [derive] Memory per trained parameter with Adam in `fp32`?
= 16 bytes: weight, gradient and two averages, 4 bytes each.
? [explain] Out of memory at batch size 1. Which remedies are pointless?
= Smaller batches and accumulation. Reduce the fixed part, for example with LoRA, or shorten the sequence and use checkpointing if activations are the problem.
? [explain] Which of the four accounts does mixed precision shrink?
= Activations. Weights, gradients and optimiser state stay in 32 bits.

=== cards measure.train
? [explain] What is the first test for a model that does not learn?
= Overfit one small batch. If the loss does not go to about 0, the code is broken, not the data.
? [fix] The loss is flat at exactly $\log V$. Name three suspects.
= Dead units or no gradient, a rate that is far too small, labels that do not match the inputs.
? [explain] Training loss falls and validation loss rises. What does that show, and what does it not show?
= Memorising has begun. It does not show a bug: the model can learn, so work on data and regularisation.
? [build] Which numbers do you log besides the loss?
= Gradient norm, learning rate, validation loss, and now and then the spread of activations per layer.
