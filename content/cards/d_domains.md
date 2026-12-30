=== cards shape.vision
? [explain] You batch images as $(B, C, h, w)$. Which axes does a convolution mix, and which does it leave alone?
= It mixes all channels and a small window in $h$ and $w$. The batch axis is never mixed: each image is processed alone. Only batch norm in training breaks that rule.
+ It mixes channels and a small window, never the batch
- It mixes the batch and the window, never the channels
- It mixes only height and width
? [derive] What is the output side of a convolution with input $n$, kernel $k$, padding $p$ and stride $s$?
= $\lfloor (n + 2p - k)/s \rfloor + 1$. The first window sits at 0, and the formula counts how many further steps fit. With odd $k$, $p = (k-1)/2$ and $s = 1$ the size stays the same.
+ $\lfloor (n + 2p - k)/s \rfloor + 1$
- $\lfloor (n + p - k)/s \rfloor$
- $\lfloor n/s \rfloor + k - 2p$
? [fix] `RuntimeError: expected input to have 3 channels, but got 224 channels`. What happened?
= The image arrived as $(B, h, w, C)$, as most image libraries deliver it. Use `x.permute(0, 3, 1, 2)`. A `view` would silence the error and scramble the pixels.
+ The channels are last: use `x.permute(0, 3, 1, 2)`
- The channels are last: use `x.view(B, 3, h, w)`
- The image is too large: resize it to 3 pixels

=== cards share.vision
? [explain] A dense layer on an image has millions of weights, a convolution a few hundred. Which two assumptions pay for that?
= Useful patterns are **local**, and the same pattern matters **everywhere**. So one small detector is reused at all positions. If position itself carries the meaning, the second assumption hurts.
+ Patterns are local, and they matter everywhere
- Patterns are rare, and they matter only once
- Images are square, and colours do not matter
? [derive] How many parameters has `nn.Conv2d(C, D, k)`, and does the image size matter?
= $C \cdot D \cdot k^2 + D$. The image size does not appear, because the same weights are used at every position. It does appear in the number of operations.
+ $C D k^2 + D$, whatever the image size
- $C D k^2 + D$ times the number of positions
- $(C + D)\,k^2$, whatever the image size
? [explain] You shift the input by two pixels. What happens to the output of a convolution with stride 1?
= It shifts by two pixels as well, apart from the border. This is called equivariance. Pooling over the whole map then makes the answer independent of the position.
+ It shifts by two pixels as well
- It stays exactly the same
- It shifts by two times the kernel size

=== cards mix.vision
? [explain] What does a $1\times1$ convolution do, and why is it useful?
= It is a linear layer applied to the channels of every pixel separately. It changes the number of channels and combines features without looking at neighbours.
+ A linear layer on the channels of each pixel
- A blur over the neighbours of each pixel
- Nothing, it only copies the input
? [derive] By what factor does a depthwise plus a pointwise layer reduce the cost of a $k\times k$ convolution with $D$ output channels?
= The full layer costs $CDk^2$ per position, the split one $Ck^2 + CD$. The ratio is $1/D + 1/k^2$: for $k = 3$ and many channels about 8 to 9 times cheaper.
+ $1/D + 1/k^2$
- $1/(D\,k)$
- $1/D$
? [build] How do you make a convolution depthwise in PyTorch?
= `nn.Conv2d(C, C, k, padding=k // 2, groups=C)`. Each channel gets its own filter, so nothing mixes channels. Follow it with a $1\times1$ convolution.
+ `groups=C`
- `stride=C`
- `dilation=C`

=== cards place.vision
? [derive] Three $3\times3$ convolutions with stride 1 follow each other. How large is the receptive field?
= $1 + 3\cdot 2 = 7$. Each layer adds $(k-1)$ times the product of the strides before it. So one stride of 2 early on doubles everything that later layers add.
+ 7
- 9
- 27
? [explain] Why is the *effective* receptive field smaller than the theoretical one?
= Pixels at the edge of the window reach the output through few paths, central pixels through many. The influence therefore falls off from the centre, roughly like a bell curve.
+ Central pixels reach the output through more paths
- Pixels at the edge are always padding
- The weights at the edge are set to zero
? [fix] A detector misses large objects but finds small ones. What do you check about the network?
= The receptive field at the layer that predicts. If it is smaller than the object, no unit ever sees it whole. Predict from a deeper, coarser map, or add downsampling.
+ The receptive field where the model predicts
- The number of classes
- The learning rate of the last layer

=== cards average.vision
? [explain] Over which axes does batch norm average for images, and how many means does it keep?
= Over batch, height and width: `x.mean((0, 2, 3))`. It keeps one mean and one variance for each channel, because all positions of a channel share the same filter.
+ Over batch, height and width: one mean per channel
- Over the channels: one mean per image
- Over height and width: one mean per image and channel
? [fix] Validation accuracy changes with the batch size. What was forgotten?
= `model.eval()`. In training mode batch norm uses the statistics of the current batch, so each image's result depends on its neighbours. In eval mode it uses the running averages.
+ `model.eval()`
- `torch.no_grad()`
- `optimizer.zero_grad()`
? [explain] What does global average pooling replace, and what do you gain?
= It replaces "flatten, then a huge dense layer" by one mean per channel. It has no parameters, accepts any image size, and the position no longer matters.
+ The huge dense layer after "flatten"
- The last convolution
- The softmax

=== cards skip.vision
? [explain] A plain 56-layer network has a higher **training** error than a 20-layer one. Why is that not overfitting?
= Overfitting lowers the training error. Here the optimiser fails to find a solution that exists: copy the shallow network and make the other layers the identity. A shortcut makes the identity the easy default.
+ Its training error is higher too: optimisation failed
- It has more weights, so it is overfitting
- It needs more classes to use its depth
? [derive] Why does the gradient survive many residual blocks?
= For $y = x + f(x)$ the derivative is $I + f'(x)$. The product over many blocks contains the identity as a term, so there is always one path on which nothing is multiplied away.
+ $I + f'(x)$ always leaves one free path
- $f'(x)$ is larger than 1 in every block
- The shortcut multiplies the gradient by 2
? [build] When does the shortcut of a residual block need its own layer, and which one?
= When the block changes the number of channels or the size. Then use a $1\times1$ convolution with the same stride, plus batch norm. Otherwise leave it as an identity.
+ When channels or size change: a $1\times1$ convolution
- In every block: a $3\times3$ convolution
- Only in the last block: a linear layer

=== cards compose.vision
? [explain] Which change of layout turns a ResNet block into a ConvNeXt block?
= Mixing positions and mixing channels become separate steps: a $7\times7$ depthwise convolution, then a four times wider MLP per pixel. There is one layer norm and one GELU per block, as in a transformer.
+ Mixing positions and mixing channels become separate steps
- The convolutions are replaced by attention
- The shortcuts are removed
? [explain] Why do most CNNs double the channels whenever they halve the resolution?
= Halving the side leaves a quarter of the positions. Doubling the channels multiplies the cost per position by four. So every stage costs about the same, while features grow richer.
+ So that every stage costs about the same
- So that the number of weights stays the same
- So that the image keeps its size
? [build] You have eight layers of budget and small images. Which order of parts do you start with?
= A stem, two or three stages of residual blocks with stride 2 between them, global average pooling, one linear layer. Change one thing at a time from there.
+ Stem, residual stages, global pooling, one linear layer
- Eight equal layers without strides, then softmax
- One huge dense layer, then convolutions

=== cards embed.vision
? [explain] What do you keep and what do you replace when you transfer a network to a new task?
= Keep the body, which turns images into useful features. Replace the last linear layer, whose rows stand for the old classes. With little data freeze the body first.
+ Keep the body, replace the last linear layer
- Keep the last layer, replace the body
- Keep the shapes, start all weights at random
? [fix] You freeze the backbone with `requires_grad_(False)`, yet its outputs drift during training. Why?
= Batch norm still updates its running averages in training mode. These are buffers, not parameters. Call `backbone.eval()` too, and again after each `model.train()`.
+ Batch norm still updates its running averages
- `requires_grad_` works only on the GPU
- The optimiser adds noise to frozen weights
? [explain] When is a pretrained network of little help?
= When the new images share little with the old ones: other sensors, other scales, other textures. Early layers may still transfer. Test it by comparing with a network trained from scratch.
+ When the new images share little with the old ones
- When there are few labelled images
- When the new task has fewer classes

=== cards hold.vision
? [explain] Augmentation adds no new images. What does it add?
= Knowledge: which changes do **not** alter the label. Mirroring says left and right do not matter. So a wrong augmentation teaches something false, such as mirrored digits.
+ Which changes do not alter the label
- How many classes there are
- Which images are the hardest
? [derive] Mixup blends two images with weight 0.7. What is the label, and what does the loss become?
= $0.7$ for the first class and $0.3$ for the second. The cross-entropy is linear in the target, so it equals $0.7\,\ell_1 + 0.3\,\ell_2$.
+ $0.7\,\ell_1 + 0.3\,\ell_2$
- The loss of the first class only
- $\ell_1\cdot\ell_2$, with a label between the classes
? [fix] With augmentation the training accuracy lies below the validation accuracy. Is that a bug?
= Usually not. Training images are distorted and validation images are not, so training is the harder exam. Worry only if the validation accuracy fell as well.
+ Usually not: training images are the harder exam
- Yes, validation images were used for training
- Yes, the model is too large

=== cards view.vision
? [build] Turn images $(B, C, h, w)$ into flattened patches of side $P$ with reshape and permute. What is the order of steps?
= View as $(B, C, h/P, P, w/P, P)$. Permute to $(B, h/P, w/P, C, P, P)$. Then reshape to $(B, N, CP^2)$. Without the permute you collect pixels of different patches.
+ View, then permute, then reshape
- Reshape to $(B, N, CP^2)$ directly
- Permute, then view, without a third step
? [derive] A $224\times224$ image is cut into patches of 16. How many tokens, and how many with patches of 8?
= $14^2 = 196$ and $28^2 = 784$. Half the side gives four times the tokens and 16 times the attention scores.
+ 196 and 784
- 14 and 28
- 196 and 392
? [explain] Why can a convolution with kernel $P$ and stride $P$ replace the patch cutting?
= Its windows are exactly the patches, without overlap. At each it computes the dot product with $D$ filters, which is the same as a linear layer on the flattened patch.
+ Its windows are exactly the patches
- It has no weights
- It mixes all patches with each other

=== cards lookup.vision
? [explain] What does a vision transformer know about images before training?
= Only that neighbouring pixels inside a patch belong together. It knows nothing about which patches are neighbours. The position vectors have to learn that, and this costs data.
+ Only that pixels inside a patch belong together
- Which patches are neighbours
- That objects may appear anywhere
? [explain] Why does a ViT lose to a CNN on small datasets and win on very large ones?
= The CNN has locality and sharing built in, which saves data. With enough data the ViT learns what it needs and is no longer limited by those assumptions.
+ The CNN has locality and sharing built in
- The ViT has fewer weights
- The CNN sees the whole image at once
? [fix] You fine-tune a ViT at $384\times384$ and loading fails on the position table. What do you do?
= The grid grew from $14\times14$ to $24\times24$. Reshape the table to a small image, interpolate it bicubically to the new grid, flatten it. Keep the class token's vector unchanged.
+ Interpolate the position table to the new grid
- Cut the table to its first 196 rows
- Start the whole model from scratch

=== cards measure.vision
? [derive] Two boxes of area 100 overlap in an area of 50. What is the IoU?
= Union $= 100 + 100 - 50 = 150$, so IoU $= 1/3$. Half overlap sounds good and still fails the usual threshold of 0.5.
+ $1/3$
- $1/2$
- $1/4$
? [explain] Why does a segmentation model with 98% pixel accuracy possibly find nothing?
= If the object covers 2% of the pixels, answering "background" everywhere scores 98%. Dice and IoU ignore the correct background pixels and would give 0.
+ "Background" everywhere already scores 98%
- Pixels are counted twice at the borders
- 98% is within the error of measurement
? [explain] What does non-maximum suppression do, and when does it hurt?
= It keeps the best-scored box and removes boxes that overlap it too much. It hurts in crowds, where two real objects overlap strongly and one of them gets removed.
+ It removes overlapping boxes, which hurts in crowds
- It removes small boxes, which hurts for far objects
- It merges all boxes into one, which hurts for large objects
? [explain] What does average precision reward beyond correct boxes?
= The **order**. It is the area under the precision-recall curve, so correct boxes must have higher scores than wrong ones. A confident false alarm at the top costs the most.
+ The order: correct boxes need higher scores
- The number of boxes: more is better
- The speed of the detector

=== cards shape.seq
? [explain] Sequences in a batch have different lengths. Which two things do you need so that padding does no harm?
= Padding tokens to make a rectangle, and a boolean mask that says which are real. The mask must be used everywhere something is averaged: in the loss, in pooling and in attention.
+ Padding, and a mask that marks the real tokens
- Padding, and a larger vocabulary
- Sorting, and a smaller batch
? [fix] The mean of a padded batch, `h.mean(dim=1)`, depends on how much padding the batch has. Correct it.
= `(h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)`. Sum only the real vectors, and divide by their number, not by the padded length.
+ `(h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)`
- `(h * mask[..., None]).mean(1)`
- `h.sum(1) / mask.sum(1, keepdim=True)`
? [fix] An LSTM trains without errors but learns nothing across time. Its input is $(B, T, C)$. What do you suspect?
= PyTorch's default is $(T, B, C)$. It walked over the batch as if it were time. Set `batch_first=True` or transpose.
+ The batch axis was read as time: `batch_first=True`
- The state is too small: use more units
- The sequences are too short: add padding

=== cards embed.seq
? [explain] Why do words used in similar contexts end up with similar vectors?
= The model predicts neighbours from the vector. If two words need the same predictions, the easiest solution is the same vector. Meaning enters through the company a word keeps.
+ They must predict the same neighbours
- They are spelled in a similar way
- They get neighbouring row numbers
? [explain] What does negative sampling replace in skip-gram, and why?
= The softmax over the whole vocabulary. It asks a yes-or-no question instead: real neighbour or random word? This costs a handful of dot products instead of 100 000.
+ The softmax over the whole vocabulary
- The embedding table
- The text itself
? [derive] An embedding table has 50 000 rows of 512. How many parameters, and what fraction gets a gradient from a batch with 1000 different tokens?
= 25.6 million parameters. Only the 1000 rows that were looked up get a gradient, so 2% of the table.
+ 25.6 million, and 2%
- 25.6 million, and 100%
- 50 000, and 2%

=== cards next.seq
? [explain] How does unlabelled text become a supervised problem?
= Shift it by one. The input is `ids[:-1]`, the target `ids[1:]`. Every position is an example, and the text labels itself.
+ The target is the same text, shifted by one
- People label every word by hand
- The text is compared with its translation
? [build] Write a bigram model without gradient descent.
= Count how often $b$ follows $a$ in a $(V, V)$ table, add a small number to every cell, divide each row by its sum. This is exactly the optimum that gradient descent on the bigram loss approaches.
+ Count pairs, add a little, divide each row by its sum
- Count pairs, take the largest number of each column
- Sort all words by frequency and pick the next one
? [explain] Why does a table of counts stop working for longer contexts?
= The number of possible contexts grows as $V^n$, and almost all are never seen. A network shares what it learns between similar contexts through embeddings.
+ Almost all contexts are never seen
- The counts become too large to store as integers
- The text has too few different words

=== cards surprise.seq
? [derive] The mean loss is 2.0 nats per token. What are perplexity and bits per token?
= Perplexity $e^{2} = 7.4$: as unsure as with 7.4 equally likely choices. Bits: $2.0/\ln 2 = 2.89$.
+ 7.4 and 2.89 bits
- 2.0 and 7.4 bits
- 4.0 and 2.0 bits
? [fix] Model A has perplexity 20, model B 35. They use different tokenisers. Which one is better?
= You cannot tell. Perplexity is per token, and tokens differ in length. Divide the total loss by the number of characters or bytes and compare that.
+ You cannot tell: their tokens differ in length
- A: a lower perplexity is always better
- B: a higher perplexity means more knowledge
? [fix] You average the losses of several batches of different length to get the perplexity. What is wrong?
= Short batches count too much. Sum the loss over all tokens, divide by the number of tokens, and take the exponential once at the end.
+ Short batches count too much
- The exponential must be taken for each token
- Batches must be sorted by length first

=== cards share.seq
? [explain] An RNN handles sequences of any length with a fixed number of parameters. How?
= The same weights are used at every step: $h_t = f(h_{t-1}, x_t)$. It is one layer applied $T$ times, and the state carries what is remembered.
+ The same weights are used at every step
- Every step adds a new row of weights
- Long sequences are cut to a fixed length
? [build] Write the forward loop of a plain RNN in three lines.
= `h = torch.zeros(B, C)`; `for t in range(T): h = torch.tanh(x[:, t] @ U + h @ W + b)`; collect each `h` in a list and `torch.stack(hs, 1)` at the end.
+ `h = torch.tanh(x[:, t] @ U + h @ W + b)` for each `t`
- `h = torch.tanh(x[:, t] @ U + b)` for each `t`
- `h = torch.tanh(x @ U) + h @ W` once
? [explain] What does an RNN share that a convolution also shares, and what is different?
= Both reuse weights at every position. The convolution looks at a fixed window and runs in parallel. The RNN depends on its own previous output, so it can look back further, but must run step by step.
+ Both reuse weights, but the RNN must run step by step
- Both run in parallel, but the RNN has more weights
- Both look at a fixed window, but the RNN's is larger

=== cards chain.seq
? [derive] Why does the gradient of an RNN vanish or explode over 100 steps?
= It contains a product of 100 matrices $W^\top$, scaled by slopes of tanh. With a typical factor of 0.9 per step you get $0.9^{100} \approx 3\cdot10^{-5}$, with 1.1 about 14 000.
+ The same kind of factor is multiplied 100 times
- 100 gradients are added up
- The loss is divided by 100
? [explain] Clipping the gradient helps against explosion. Why not against vanishing?
= Clipping shortens a vector that is too long. A vanished gradient has lost the information about distant steps. Making it longer only amplifies what the near steps say.
+ A vanished gradient has lost its information
- Clipping makes small gradients even smaller
- Clipping changes the direction
? [fix] Truncated backpropagation: the second window raises "trying to backward through the graph a second time". What is missing?
= The state still carries the graph of the last window. Use `h = h.detach()` between windows: the memory continues, the gradient stops.
+ `h = h.detach()` between windows
- `h = torch.zeros_like(h)` between windows
- `loss.backward()` twice per window

=== cards gate.seq
? [explain] What do the forget, input and output gates of an LSTM decide?
= Forget: how much of the old cell stays. Input: how much of the new proposal is written. Output: how much of the cell is shown to the next layer. All are numbers between 0 and 1 per feature.
+ Keep the old, write the new, show the cell
- Write the new, show the cell, keep the old
- Keep the input, drop the state, show the loss
? [build] Write the update of the LSTM cell state and the hidden state.
= $c_t = f \odot c_{t-1} + i \odot g$ and $h_t = o \odot \tanh(c_t)$. The addition is the point: memory is edited, not recomputed.
+ $c_t = f \odot c_{t-1} + i \odot g$
- $c_t = f \odot g + i \odot c_{t-1}$
- $c_t = \tanh(f \odot c_{t-1} \odot i)$
? [explain] Why do people start the forget gate's bias at 1?
= With bias 0 the gate starts near 0.5 and halves the memory at each step: after 10 steps 0.1% is left. With 1 it starts near 0.73, so distant signals survive long enough to be learned from.
+ So that memory survives long enough to learn from
- So that the first outputs are all ones
- So that the gate can never close

=== cards skip.seq
? [derive] Along the cell state, what is $\partial c_t / \partial c_{t-1}$, ignoring the paths through the gates?
= The forget gate $f$, elementwise. There is no weight matrix and no tanh slope. With $f \approx 1$ the gradient travels unchanged over many steps.
+ The forget gate $f$
- $W^{\top}$ times the slope of tanh
- Always exactly 1
? [explain] What do the LSTM cell and a residual connection have in common?
= Both update by adding: new = old + change. The derivative with respect to the old value contains the identity, once through time and once through depth.
+ Both update by adding a change to the old value
- Both skip every second layer
- Both use the same weights in each step
? [explain] Does an LSTM remove the vanishing gradient completely?
= No. With forget gates of 0.95 only 0.6% is left after 100 steps. It makes long memory *learnable*, because the network can set the gates close to 1 where it matters.
+ No, but it makes long memory learnable
- Yes, for sequences of any length
- No, it only makes it worse but faster

=== cards lookup.seq
? [explain] What was the bottleneck in the first translation models, and how did attention remove it?
= The whole sentence had to fit into one final vector. With attention the decoder looks back at all encoder states at each step and takes a weighted mean of what it needs now.
+ One final vector had to hold the whole sentence
- The decoder could not see its own output
- The vocabulary was too large for one softmax
? [build] Write additive attention for a decoder state $s$ and encoder states $h_i$.
= $e_i = v^\top\tanh(W s + U h_i)$, then $a = \mathrm{softmax}(e)$ over $i$, then the context $\sum_i a_i h_i$. Dot-product attention replaces the first formula by $s^\top h_i$.
+ $e_i = v^\top\tanh(W s + U h_i)$, then softmax over $i$
- $e_i = \tanh(s + h_i)$, then the maximum over $i$
- $e_i = v^\top\mathrm{softmax}(W s + U h_i)$, then the sum
? [fix] Attention weights on short sentences of a batch do not add up to 1 over the real words. What is wrong?
= The softmax also ran over padding. Set the scores of padding to $-\infty$ **before** the softmax. Zeroing the weights afterwards leaves the rest too small.
+ Mask the padding before the softmax
- Sort the sentences by length
- Divide the weights by the batch size

=== cards embed.gen
? [explain] Why can you not generate digits by feeding random codes to an ordinary autoencoder?
= Nothing forces the codes to fill the space evenly. Random points mostly fall into holes that the decoder never saw in training. A VAE pushes the codes towards a known distribution.
+ Random points mostly fall into holes between the codes
- The decoder can be run only once per code
- The codes are too short to hold a digit
? [explain] What does a walk between two codes tell you that a low reconstruction loss does not?
= Whether the space **between** the examples has meaning. If each point on the way decodes to something plausible, the model learned structure and not a list of images.
+ Whether the space between the examples has meaning
- Whether the model saw enough examples
- Whether the decoder is deep enough
? [explain] Why do large image generators work in the latent space of an autoencoder?
= A $512\times512\times3$ image becomes about $64\times64\times4$ numbers, 48 times fewer. The autoencoder handles texture, the generator spends its effort on content.
+ 48 times fewer numbers, and texture is taken care of
- The latent space has no noise
- The images do not need to be decoded

=== cards sample.gen
? [derive] Rewrite "sample $z \sim \mathcal{N}(\mu, \sigma^2)$" so that gradients reach $\mu$ and $\sigma$.
= $z = \mu + \sigma\epsilon$ with $\epsilon \sim \mathcal{N}(0, 1)$. The randomness is now an input. $\partial z/\partial\mu = 1$ and $\partial z/\partial\sigma = \epsilon$.
+ $z = \mu + \sigma\epsilon$
- $z = \mu + \sigma^2\epsilon$
- $z = \epsilon\,(\mu + \sigma)$
? [explain] When must you use the score-function estimator (REINFORCE) in place of reparameterisation?
= When the sample is discrete, or when you cannot differentiate the function that scores it, as with a reward from outside. It is unbiased but noisy, so subtract a baseline.
+ When the sample is discrete or the score has no gradient
- When the variance must be as small as possible
- When the network is very deep
? [fix] `z = torch.normal(mu, sigma)` gives no gradient for the encoder. Why, and what is the fix?
= Sampling is not differentiable, so the graph ends there. Write `mu + sigma * torch.randn_like(mu)`, or use `Normal(mu, sigma).rsample()`.
+ Sampling cuts the graph: use `mu + sigma * randn_like(mu)`
- `sigma` is negative: use `sigma.abs()`
- `mu` has no batch axis: use `mu[None]`

=== cards surprise.gen
? [explain] Name the two terms of the VAE loss and what each one wants.
= Reconstruction: codes should be precise and tell images apart. KL: codes should look like a standard normal, and tell as little as possible. The balance decides how many nats each image may use.
+ Precise codes, and codes close to a standard normal
- Short codes, and codes far apart
- Sharp images, and few weights
? [derive] What is the KL from $\mathcal{N}(\mu, \sigma^2)$ to $\mathcal{N}(0, 1)$, and when is it zero?
= $\frac12(\mu^2 + \sigma^2 - 1 - \ln\sigma^2)$ per feature. It is zero only for $\mu = 0$ and $\sigma = 1$, when the code says nothing about the input.
+ Zero only for $\mu = 0$, $\sigma = 1$
- Zero only for $\mu = 0$, $\sigma = 0$
- Zero only for $\mu = \sigma$
? [fix] A VAE's KL falls to zero and all reconstructions look like the mean image. What is a frequent cause?
= The reconstruction was averaged over the pixels and the KL was not, so the KL weighs hundreds of times too much. Sum both per image. If that is correct, warm up the KL weight.
+ The reconstruction is averaged over pixels, the KL is not
- The decoder has too many layers
- The latent space has too many features

=== cards descend.gen
? [explain] What does the discriminator replace in a GAN?
= The formula for the loss. Nobody can write down "looks real". So a second network learns it, and the generator descends along its gradient.
+ The formula for the loss
- The training data
- The optimiser
? [derive] Why does the generator use $-\log D(G(z))$ and not $\log(1 - D(G(z)))$?
= Early on $D(G(z)) \approx 0$. With logit $s$, the slope of the second form is $-D \approx 0$, that of the first $-(1 - D) \approx -1$. Same goal, but only one gives a signal when the generator is bad.
+ It gives a signal while the generator is bad
- It has a different goal that is easier to reach
- It keeps the discriminator from learning
? [fix] A GAN produces perfect images, but always the same three. What is this, and what do its losses show?
= Mode collapse. The losses can look normal, because each image does fool the discriminator. Measure coverage separately, and try a gradient penalty or larger batches.
+ Mode collapse; the losses can look normal
- Overfitting; the generator's loss is exactly 0
- Vanishing gradients; both losses are nan

=== cards chain.gen
? [derive] $x = 3z$ with $z$ uniform on $[0, 1]$. What is the density of $x$?
= $1/3$ on $[0, 3]$. The space is stretched by 3, so the density is divided by 3. In general $\log p(x) = \log p(z) - \log|\det \partial x/\partial z|$.
+ $1/3$ on $[0, 3]$
- $3$ on $[0, 3]$
- $1$ on $[0, 1/3]$
? [explain] Why does a coupling layer leave half of the features unchanged?
= The unchanged half computes scale and shift for the other half. So the layer can be inverted without inverting the network, and the log determinant is just the sum of the log scales.
+ So the layer can be inverted without inverting the network
- So that half of the memory is saved
- So that the density stays the same
? [explain] What can a normalising flow do that a GAN cannot, and what does it pay?
= It gives the exact probability of any data point. It pays with structure: each layer must be invertible, so no feature may be dropped and the width stays fixed.
+ Exact probabilities, but each layer must be invertible
- Sharper images, but training needs a second network
- Faster sampling, but only for small images

=== cards noise.gen
? [derive] Write the noisy image at level $t$ directly from the clean one.
= $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon$. The squares of the factors add up to 1, so the variance stays 1 when the data has variance 1.
+ $\sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon$
- $\bar\alpha_t\,x_0 + (1 - \bar\alpha_t)\,\epsilon$
- $\sqrt{1 - \bar\alpha_t}\,x_0 + \sqrt{\bar\alpha_t}\,\epsilon$
? [explain] Why is the best answer to "which noise was added?" useful for making images?
= The best prediction is the average noise given $x_t$. Subtracting it points towards likely images. Up to a factor it is the gradient of the log density.
+ Subtracting it points towards likely images
- It tells which training image was used
- Noise is easier to store than images
? [build] List the four lines of a diffusion training step.
= Draw a random level for each image. Draw noise. Mix them with the image. Compute the squared error between the network's output and the noise.
+ Random level, noise, mix, squared error
- Noise, all levels in order, mix, cross-entropy
- Random level, blur, sharpen, squared error
? [fix] Diffusion samples look grey and washed out although the loss is low. Name two likely bugs.
= Training and sampling disagree about the time index or schedule. Or the images lie in $[0, 1]$ where the schedule expects $[-1, 1]$. Test the sampler with the true noise.
+ Wrong time index, or images in $[0, 1]$ instead of $[-1, 1]$
- Too many weights, or too many training images
- Too many sampling steps, or a batch that is too large

=== cards place.gen
? [explain] Why must a denoiser be told the noise level?
= One network handles all levels. At high noise it should guess the coarse layout, at low noise only repair detail. Without the time it has to estimate the level from the image and average over its doubt.
+ High noise needs layout, low noise needs detail
- Without it the network cannot run on a GPU
- The noise level decides the size of the image
? [build] How do you turn a time $t$ into a vector for the network?
= Sines and cosines of $t$ at many frequencies from slow to fast, then a small MLP. A single number would make neighbouring levels hard to tell apart.
+ Sines and cosines at many frequencies, then an MLP
- The single number $t$, repeated for each pixel
- A one-hot vector of the batch position
? [explain] Where does the time vector enter a U-Net or DiT?
= In each block. It becomes a shift, and usually a scale, for the channels after a norm. So the same filters act differently at each noise level.
+ In each block, as a shift and scale
- Only at the input, as an extra image
- Only at the output, as a factor

=== cards skip.gen
? [explain] What do the skip connections of a U-Net carry, and why is that essential for denoising?
= Fine spatial detail from the way down to the way up at the same resolution. The noise differs at every pixel and cannot pass through the small middle.
+ Fine detail that cannot pass the small middle
- The time vector for the way up
- The gradient of the last step
? [fix] In a U-Net, `Expected 128 channels, got 192` at the first layer after upsampling. Why?
= The skip is **concatenated**, so channels add up: $128 + 64$. The next convolution must take 192 channels.
+ The skip is concatenated: $128 + 64$
- The upsampling added 64 channels of padding
- The skip should have been left out
? [explain] In adaLN-Zero, what is zero, and what does it achieve?
= The layer that produces scale, shift and gate starts with zero weights. All gates are 0, so each block is the identity at the start, and a very deep model trains calmly.
+ The gates start at 0, so each block is the identity
- The noise is 0 in the first block
- The bias is 0 in every layer

=== cards next.gen
? [explain] How do you generate an image with a language model?
= Encode images as a grid of codebook ids, read row by row. Train a transformer to predict the next id. Sample ids one by one, and let the decoder turn the grid into pixels.
+ Predict the next codebook id, then decode the grid
- Describe the image in words, then search for it
- Predict all pixels at once from the caption
? [build] Write the straight-through line of a vector quantiser and say what it does.
= `q = z + (e - z).detach()`. Forward it equals the code $e$. Backward the bracket is constant, so the gradient passes to $z$ as if nothing had been rounded.
+ `q = z + (e - z).detach()`
- `q = e + (z - e).detach()`
- `q = (z + e).detach()`
? [explain] What is codebook collapse, and what helps?
= Only a few codes are ever chosen, so the others never get updated. Restart unused codes at current encoder outputs, use fewer dimensions per code, or update by running averages.
+ Few codes are ever used: restart the unused ones
- Codes grow without limit: clip them
- All codes are used equally: add more of them

=== cards average.gen
? [explain] Why do diffusion models sample with averaged weights?
= Late in training the weights jitter around a good point, because every batch draws other noise levels. The average over thousands of steps lies closer to the centre and gives better samples.
+ The average lies closer to the centre of the jitter
- The average needs fewer sampling steps
- The average hides the training images
? [fix] Samples from the averaged weights look like noise after 2000 steps, those from the raw weights look fine. The decay is 0.9999. Why?
= The average remembers about 10 000 steps, so it still contains much of the random start. Use a decay that grows with the step, or train longer.
+ The average still contains much of the random start
- The average was computed in `fp16`
- The decay should be exactly 1

=== cards embed.multi
? [explain] Which question does CLIP answer in training, and where do the wrong answers come from?
= Which caption in this batch belongs to this image, and the reverse? All other captions in the batch are the wrong answers. So a larger batch makes the test harder.
+ Which caption belongs to which image in this batch?
- What is the next word of the caption?
- Is this image real or generated?
? [build] Write the CLIP loss for normalised features `I` and `T` and a scale `s`.
= `logits = s * I @ T.T`; `y = torch.arange(len(I))`; `(F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2`.
+ Cross-entropy of `s * I @ T.T` in both directions
- Squared distance between `I` and `T`
- Cross-entropy of `I @ I.T` and `T @ T.T`
? [explain] How do you classify with CLIP without training?
= Write one sentence per class, encode and normalise it. The vectors form the weight matrix of a linear classifier. Take the class with the largest cosine to the image.
+ Take the class whose sentence has the largest cosine
- Train a linear layer on one image per class
- Ask the text encoder to name the image
? [derive] Why must the cosines be multiplied by a large scale before the softmax?
= Cosines differ by at most 2. With 1000 candidates even a perfect score then gives the right one a tiny probability, $e/(e + 999) \approx 0.3\%$. A scale of 100 turns small differences into decisions.
+ Cosines differ too little for a sharp softmax
- Cosines may be negative, which softmax forbids
- The features were not normalised

=== cards average.multi
? [explain] What is collapse in learning without labels, and how do contrastive losses avoid it?
= The network gives every image the same vector, which satisfies "two views must agree". Wrong pairs forbid it: vectors of different images must differ.
+ All images get the same vector; wrong pairs forbid it
- The loss becomes nan; wrong pairs lower the rate
- The network forgets old images; wrong pairs repeat them
? [explain] DINO has no wrong pairs. What do centring and sharpening each prevent?
= Centring prevents one output from winning for all images. Sharpening prevents a uniform output. Each alone leads to the other collapse, together they balance.
+ Centring: one output wins. Sharpening: a uniform output
- Centring: a uniform output. Sharpening: one output wins
- Both prevent overfitting
? [explain] Who teaches the teacher in DINO?
= Nobody. Its weights are a slow running average of the student's. It gets no gradient. It is a little better and much steadier than the student at any moment.
+ Nobody: it is a slow average of the student
- The labels: it is trained first
- The student: it copies the teacher backwards

=== cards shape.multi
? [explain] Name the token shapes for an image, for 30 seconds of audio and for a sentence.
= Image: one vector per patch, such as $(576, C)$. Audio: one per short strip of the spectrogram, 1500 in Whisper. Sentence: one per token. All become $(T, C)$, and then they look alike to a transformer.
+ All become $(T, C)$
- Image $(C, h, w)$, audio $(T)$, text $(V)$
- All become one single vector
? [build] Replace one placeholder token in a text sequence by 576 image vectors. How?
= Embed the text, cut it at the placeholder, and concatenate: `torch.cat([before, image, after], dim=0)`. Do the same to the targets, with $-100$ at the image positions.
+ Cut at the placeholder and concatenate the three parts
- Add the image vectors to the placeholder's vector
- Put all image vectors at the end
? [fix] In a batch, image features land in the wrong sample's text. The code uses a boolean mask on $(B, T)$. What do you check?
= The order and the count. The mask fills row by row, so the features must be sorted by sample, and each row must hold as many placeholders as its image has tokens.
+ The order of the features and the count per row
- The size of the vocabulary
- The learning rate of the image encoder

=== cards lookup.multi
? [explain] In cross-attention from text to image, where do queries, keys and values come from?
= Queries from the text, keys and values from the image. The result has one vector per text token. The score table is $(T_{text}, T_{image})$ and needs no causal mask.
+ Queries from the text, keys and values from the image
- Queries from the image, keys and values from the text
- Queries and keys from the text, values from the image
? [explain] What do learned queries in a connector buy you?
= A fixed number of output tokens for any number of patches. The language model then pays for 64 tokens and not for thousands. The price is lost detail, small print first.
+ A fixed number of output tokens
- A higher image resolution
- An exact copy of every patch
? [derive] 24 words, 576 patches. Compare the attention scores of one joined sequence with text self-attention plus cross-attention.
= Joined: $600^2 = 360\,000$. Separate: $24^2 + 24\cdot576 = 14\,400$, which is 25 times fewer.
+ 25 times fewer
- 2 times fewer
- The same number

=== cards compose.multi
? [explain] Name the three parts of a LLaVA-style model and say which is trained first.
= A pretrained image encoder, a small projector, a pretrained language model. First only the projector, on descriptions. Then projector and language model, on conversations.
+ Encoder, projector, language model: the projector first
- Encoder, projector, language model: the encoder first
- Encoder, decoder, discriminator: all together
? [explain] Why can a model answer questions about images on a skill that was only ever trained in text?
= The projector maps the picture to vectors that act like words the language model knows. Everything it learned about those words then applies to the picture.
+ The projector maps pictures to vectors that act like words
- The image encoder was trained on the same questions
- The language model reads the file name
? [fix] A vision-language model describes objects that are not in the picture. Name two causes.
= The language model falls back on what is usual, such as a fork next to a plate. And the image features may not contain the detail at all. Test with the image removed: if the answer stays, it was never read.
+ Guessing what is usual, and detail missing in the features
- Too many image tokens, and a low temperature
- A frozen encoder, and a large vocabulary

=== cards noise.multi
? [derive] Write classifier-free guidance, and say what $w = 0$, $1$ and $5$ mean.
= $\epsilon = \epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$. 0 ignores the prompt, 1 is the plain conditional model, 5 goes far beyond the conditional prediction.
+ $\epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$
- $\epsilon_c + w(\epsilon_\varnothing - \epsilon_c)$
- $w\,\epsilon_\varnothing + (1 - w)\,\epsilon_c$
? [build] What has to change in training so that guidance is possible?
= Replace the condition by a learned "empty" one in about 10% of the examples. Then a single network can predict with and without the prompt.
+ Drop the condition in about 10% of the examples
- Train a second network without prompts
- Show every image with two prompts
? [fix] Images follow the prompt but look oversaturated and all alike. What do you change?
= Lower the guidance scale. It trades variety and natural colours for obedience. If you need it high, rescale the guided prediction to the spread of the conditional one, or use guidance only at middle noise levels.
+ Lower the guidance scale
- Raise the guidance scale
- Take fewer sampling steps

=== cards noise.research
? [derive] In flow matching with straight paths, what are the input and the target of the network?
= Input: $x_t = (1-t)x_0 + t\,x_1$ and $t$, with noise $x_0$ and data $x_1$. Target: $x_1 - x_0$. The loss is the mean squared error.
+ Input $x_t$ and $t$, target $x_1 - x_0$
- Input $x_1$ and $t$, target $x_0$
- Input $x_t$ and $t$, target $x_t - x_1$
? [explain] The training lines are straight. Why are the sampling paths curved?
= Many lines cross at each point, and the network learns their mean direction. That mean changes along the way. Training again on pairs of noise and own sample removes most crossings.
+ Many lines cross, and the network learns their mean
- The sampler takes steps that are too large
- The noise is drawn again in each step
? [explain] Why can you regress on the velocity towards a single data point, although the true field is an average over all?
= The squared error is minimised by the conditional mean, and that mean is the true field. The two losses differ only by a constant, so their gradients agree.
+ The conditional mean minimises the error, and is the true field
- A single data point is close to all others
- The network averages its weights during training
? [explain] How do you compare two samplers fairly?
= At equal numbers of network calls, not steps. Midpoint and guidance cost two calls per step. Use the same starting noise, and measure quality and coverage.
+ At equal numbers of network calls
- At equal numbers of steps
- At equal numbers of training images
