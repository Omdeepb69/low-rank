=== cards shape.vision
? [explain] You batch images as $(B, C, h, w)$. Which axes does a convolution mix, and which does it leave alone?
= It mixes all channels and a small window in $h$ and $w$. The batch axis is never mixed: each image is processed alone. Only batch norm in training breaks that rule.
? [derive] What is the output side of a convolution with input $n$, kernel $k$, padding $p$ and stride $s$?
= $\lfloor (n + 2p - k)/s \rfloor + 1$. The first window sits at 0, and the formula counts how many further steps fit. With odd $k$, $p = (k-1)/2$ and $s = 1$ the size stays the same.
? [fix] `RuntimeError: expected input to have 3 channels, but got 224 channels`. What happened?
= The image arrived as $(B, h, w, C)$, as most image libraries deliver it. Use `x.permute(0, 3, 1, 2)`. A `view` would silence the error and scramble the pixels.

=== cards share.vision
? [explain] A dense layer on an image has millions of weights, a convolution a few hundred. Which two assumptions pay for that?
= Useful patterns are **local**, and the same pattern matters **everywhere**. So one small detector is reused at all positions. If position itself carries the meaning, the second assumption hurts.
? [derive] How many parameters has `nn.Conv2d(C, D, k)`, and does the image size matter?
= $C \cdot D \cdot k^2 + D$. The image size does not appear, because the same weights are used at every position. It does appear in the number of operations.
? [explain] You shift the input by two pixels. What happens to the output of a convolution with stride 1?
= It shifts by two pixels as well, apart from the border. This is called equivariance. Pooling over the whole map then makes the answer independent of the position.

=== cards mix.vision
? [explain] What does a $1\times1$ convolution do, and why is it useful?
= It is a linear layer applied to the channels of every pixel separately. It changes the number of channels and combines features without looking at neighbours.
? [derive] By what factor does a depthwise plus a pointwise layer reduce the cost of a $k\times k$ convolution with $D$ output channels?
= The full layer costs $CDk^2$ per position, the split one $Ck^2 + CD$. The ratio is $1/D + 1/k^2$: for $k = 3$ and many channels about 8 to 9 times cheaper.
? [build] How do you make a convolution depthwise in PyTorch?
= `nn.Conv2d(C, C, k, padding=k // 2, groups=C)`. Each channel gets its own filter, so nothing mixes channels. Follow it with a $1\times1$ convolution.

=== cards place.vision
? [derive] Three $3\times3$ convolutions with stride 1 follow each other. How large is the receptive field?
= $1 + 3\cdot 2 = 7$. Each layer adds $(k-1)$ times the product of the strides before it. So one stride of 2 early on doubles everything that later layers add.
? [explain] Why is the *effective* receptive field smaller than the theoretical one?
= Pixels at the edge of the window reach the output through few paths, central pixels through many. The influence therefore falls off from the centre, roughly like a bell curve.
? [fix] A detector misses large objects but finds small ones. What do you check about the network?
= The receptive field at the layer that predicts. If it is smaller than the object, no unit ever sees it whole. Predict from a deeper, coarser map, or add downsampling.

=== cards average.vision
? [explain] Over which axes does batch norm average for images, and how many means does it keep?
= Over batch, height and width: `x.mean((0, 2, 3))`. It keeps one mean and one variance for each channel, because all positions of a channel share the same filter.
? [fix] Validation accuracy changes with the batch size. What was forgotten?
= `model.eval()`. In training mode batch norm uses the statistics of the current batch, so each image's result depends on its neighbours. In eval mode it uses the running averages.
? [explain] What does global average pooling replace, and what do you gain?
= It replaces "flatten, then a huge dense layer" by one mean per channel. It has no parameters, accepts any image size, and the position no longer matters.

=== cards skip.vision
? [explain] A plain 56-layer network has a higher **training** error than a 20-layer one. Why is that not overfitting?
= Overfitting lowers the training error. Here the optimiser fails to find a solution that exists: copy the shallow network and make the other layers the identity. A shortcut makes the identity the easy default.
? [derive] Why does the gradient survive many residual blocks?
= For $y = x + f(x)$ the derivative is $I + f'(x)$. The product over many blocks contains the identity as a term, so there is always one path on which nothing is multiplied away.
? [build] When does the shortcut of a residual block need its own layer, and which one?
= When the block changes the number of channels or the size. Then use a $1\times1$ convolution with the same stride, plus batch norm. Otherwise leave it as an identity.

=== cards compose.vision
? [explain] Which change of layout turns a ResNet block into a ConvNeXt block?
= Mixing positions and mixing channels become separate steps: a $7\times7$ depthwise convolution, then a four times wider MLP per pixel. There is one layer norm and one GELU per block, as in a transformer.
? [explain] Why do most CNNs double the channels whenever they halve the resolution?
= Halving the side leaves a quarter of the positions. Doubling the channels multiplies the cost per position by four. So every stage costs about the same, while features grow richer.
? [build] You have eight layers of budget and small images. Which order of parts do you start with?
= A stem, two or three stages of residual blocks with stride 2 between them, global average pooling, one linear layer. Change one thing at a time from there.

=== cards embed.vision
? [explain] What do you keep and what do you replace when you transfer a network to a new task?
= Keep the body, which turns images into useful features. Replace the last linear layer, whose rows stand for the old classes. With little data freeze the body first.
? [fix] You freeze the backbone with `requires_grad_(False)`, yet its outputs drift during training. Why?
= Batch norm still updates its running averages in training mode. These are buffers, not parameters. Call `backbone.eval()` too, and again after each `model.train()`.
? [explain] When is a pretrained network of little help?
= When the new images share little with the old ones: other sensors, other scales, other textures. Early layers may still transfer. Test it by comparing with a network trained from scratch.

=== cards hold.vision
? [explain] Augmentation adds no new images. What does it add?
= Knowledge: which changes do **not** alter the label. Mirroring says left and right do not matter. So a wrong augmentation teaches something false, such as mirrored digits.
? [derive] Mixup blends two images with weight 0.7. What is the label, and what does the loss become?
= $0.7$ for the first class and $0.3$ for the second. The cross-entropy is linear in the target, so it equals $0.7\,\ell_1 + 0.3\,\ell_2$.
? [fix] With augmentation the training accuracy lies below the validation accuracy. Is that a bug?
= Usually not. Training images are distorted and validation images are not, so training is the harder exam. Worry only if the validation accuracy fell as well.

=== cards view.vision
? [build] Turn images $(B, C, h, w)$ into flattened patches of side $P$ with reshape and permute. What is the order of steps?
= View as $(B, C, h/P, P, w/P, P)$. Permute to $(B, h/P, w/P, C, P, P)$. Then reshape to $(B, N, CP^2)$. Without the permute you collect pixels of different patches.
? [derive] A $224\times224$ image is cut into patches of 16. How many tokens, and how many with patches of 8?
= $14^2 = 196$ and $28^2 = 784$. Half the side gives four times the tokens and 16 times the attention scores.
? [explain] Why can a convolution with kernel $P$ and stride $P$ replace the patch cutting?
= Its windows are exactly the patches, without overlap. At each it computes the dot product with $D$ filters, which is the same as a linear layer on the flattened patch.

=== cards lookup.vision
? [explain] What does a vision transformer know about images before training?
= Only that neighbouring pixels inside a patch belong together. It knows nothing about which patches are neighbours. The position vectors have to learn that, and this costs data.
? [explain] Why does a ViT lose to a CNN on small datasets and win on very large ones?
= The CNN has locality and sharing built in, which saves data. With enough data the ViT learns what it needs and is no longer limited by those assumptions.
? [fix] You fine-tune a ViT at $384\times384$ and loading fails on the position table. What do you do?
= The grid grew from $14\times14$ to $24\times24$. Reshape the table to a small image, interpolate it bicubically to the new grid, flatten it. Keep the class token's vector unchanged.

=== cards measure.vision
? [derive] Two boxes of area 100 overlap in an area of 50. What is the IoU?
= Union $= 100 + 100 - 50 = 150$, so IoU $= 1/3$. Half overlap sounds good and still fails the usual threshold of 0.5.
? [explain] Why does a segmentation model with 98% pixel accuracy possibly find nothing?
= If the object covers 2% of the pixels, answering "background" everywhere scores 98%. Dice and IoU ignore the correct background pixels and would give 0.
? [explain] What does non-maximum suppression do, and when does it hurt?
= It keeps the best-scored box and removes boxes that overlap it too much. It hurts in crowds, where two real objects overlap strongly and one of them gets removed.
? [explain] What does average precision reward beyond correct boxes?
= The **order**. It is the area under the precision-recall curve, so correct boxes must have higher scores than wrong ones. A confident false alarm at the top costs the most.

=== cards shape.seq
? [explain] Sequences in a batch have different lengths. Which two things do you need so that padding does no harm?
= Padding tokens to make a rectangle, and a boolean mask that says which are real. The mask must be used everywhere something is averaged: in the loss, in pooling and in attention.
? [fix] The mean of a padded batch, `h.mean(dim=1)`, depends on how much padding the batch has. Correct it.
= `(h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)`. Sum only the real vectors, and divide by their number, not by the padded length.
? [fix] An LSTM trains without errors but learns nothing across time. Its input is $(B, T, C)$. What do you suspect?
= PyTorch's default is $(T, B, C)$. It walked over the batch as if it were time. Set `batch_first=True` or transpose.

=== cards embed.seq
? [explain] Why do words used in similar contexts end up with similar vectors?
= The model predicts neighbours from the vector. If two words need the same predictions, the easiest solution is the same vector. Meaning enters through the company a word keeps.
? [explain] What does negative sampling replace in skip-gram, and why?
= The softmax over the whole vocabulary. It asks a yes-or-no question instead: real neighbour or random word? This costs a handful of dot products instead of 100 000.
? [derive] An embedding table has 50 000 rows of 512. How many parameters, and what fraction gets a gradient from a batch with 1000 different tokens?
= 25.6 million parameters. Only the 1000 rows that were looked up get a gradient, so 2% of the table.

=== cards next.seq
? [explain] How does unlabelled text become a supervised problem?
= Shift it by one. The input is `ids[:-1]`, the target `ids[1:]`. Every position is an example, and the text labels itself.
? [build] Write a bigram model without gradient descent.
= Count how often $b$ follows $a$ in a $(V, V)$ table, add a small number to every cell, divide each row by its sum. This is exactly the optimum that gradient descent on the bigram loss approaches.
? [explain] Why does a table of counts stop working for longer contexts?
= The number of possible contexts grows as $V^n$, and almost all are never seen. A network shares what it learns between similar contexts through embeddings.

=== cards surprise.seq
? [derive] The mean loss is 2.0 nats per token. What are perplexity and bits per token?
= Perplexity $e^{2} = 7.4$: as unsure as with 7.4 equally likely choices. Bits: $2.0/\ln 2 = 2.89$.
? [fix] Model A has perplexity 20, model B 35. They use different tokenisers. Which one is better?
= You cannot tell. Perplexity is per token, and tokens differ in length. Divide the total loss by the number of characters or bytes and compare that.
? [fix] You average the losses of several batches of different length to get the perplexity. What is wrong?
= Short batches count too much. Sum the loss over all tokens, divide by the number of tokens, and take the exponential once at the end.

=== cards share.seq
? [explain] An RNN handles sequences of any length with a fixed number of parameters. How?
= The same weights are used at every step: $h_t = f(h_{t-1}, x_t)$. It is one layer applied $T$ times, and the state carries what is remembered.
? [build] Write the forward loop of a plain RNN in three lines.
= `h = torch.zeros(B, C)`; `for t in range(T): h = torch.tanh(x[:, t] @ U + h @ W + b)`; collect each `h` in a list and `torch.stack(hs, 1)` at the end.
? [explain] What does an RNN share that a convolution also shares, and what is different?
= Both reuse weights at every position. The convolution looks at a fixed window and runs in parallel. The RNN depends on its own previous output, so it can look back further, but must run step by step.

=== cards chain.seq
? [derive] Why does the gradient of an RNN vanish or explode over 100 steps?
= It contains a product of 100 matrices $W^\top$, scaled by slopes of tanh. With a typical factor of 0.9 per step you get $0.9^{100} \approx 3\cdot10^{-5}$, with 1.1 about 14 000.
? [explain] Clipping the gradient helps against explosion. Why not against vanishing?
= Clipping shortens a vector that is too long. A vanished gradient has lost the information about distant steps. Making it longer only amplifies what the near steps say.
? [fix] Truncated backpropagation: the second window raises "trying to backward through the graph a second time". What is missing?
= The state still carries the graph of the last window. Use `h = h.detach()` between windows: the memory continues, the gradient stops.

=== cards gate.seq
? [explain] What do the forget, input and output gates of an LSTM decide?
= Forget: how much of the old cell stays. Input: how much of the new proposal is written. Output: how much of the cell is shown to the next layer. All are numbers between 0 and 1 per feature.
? [build] Write the update of the LSTM cell state and the hidden state.
= $c_t = f \odot c_{t-1} + i \odot g$ and $h_t = o \odot \tanh(c_t)$. The addition is the point: memory is edited, not recomputed.
? [explain] Why do people start the forget gate's bias at 1?
= With bias 0 the gate starts near 0.5 and halves the memory at each step: after 10 steps 0.1% is left. With 1 it starts near 0.73, so distant signals survive long enough to be learned from.

=== cards skip.seq
? [derive] Along the cell state, what is $\partial c_t / \partial c_{t-1}$, ignoring the paths through the gates?
= The forget gate $f$, elementwise. There is no weight matrix and no tanh slope. With $f \approx 1$ the gradient travels unchanged over many steps.
? [explain] What do the LSTM cell and a residual connection have in common?
= Both update by adding: new = old + change. The derivative with respect to the old value contains the identity, once through time and once through depth.
? [explain] Does an LSTM remove the vanishing gradient completely?
= No. With forget gates of 0.95 only 0.6% is left after 100 steps. It makes long memory *learnable*, because the network can set the gates close to 1 where it matters.

=== cards lookup.seq
? [explain] What was the bottleneck in the first translation models, and how did attention remove it?
= The whole sentence had to fit into one final vector. With attention the decoder looks back at all encoder states at each step and takes a weighted mean of what it needs now.
? [build] Write additive attention for a decoder state $s$ and encoder states $h_i$.
= $e_i = v^\top\tanh(W s + U h_i)$, then $a = \mathrm{softmax}(e)$ over $i$, then the context $\sum_i a_i h_i$. Dot-product attention replaces the first formula by $s^\top h_i$.
? [fix] Attention weights on short sentences of a batch do not add up to 1 over the real words. What is wrong?
= The softmax also ran over padding. Set the scores of padding to $-\infty$ **before** the softmax. Zeroing the weights afterwards leaves the rest too small.

=== cards embed.gen
? [explain] Why can you not generate digits by feeding random codes to an ordinary autoencoder?
= Nothing forces the codes to fill the space evenly. Random points mostly fall into holes that the decoder never saw in training. A VAE pushes the codes towards a known distribution.
? [explain] What does a walk between two codes tell you that a low reconstruction loss does not?
= Whether the space **between** the examples has meaning. If each point on the way decodes to something plausible, the model learned structure and not a list of images.
? [explain] Why do large image generators work in the latent space of an autoencoder?
= A $512\times512\times3$ image becomes about $64\times64\times4$ numbers, 48 times fewer. The autoencoder handles texture, the generator spends its effort on content.

=== cards sample.gen
? [derive] Rewrite "sample $z \sim \mathcal{N}(\mu, \sigma^2)$" so that gradients reach $\mu$ and $\sigma$.
= $z = \mu + \sigma\epsilon$ with $\epsilon \sim \mathcal{N}(0, 1)$. The randomness is now an input. $\partial z/\partial\mu = 1$ and $\partial z/\partial\sigma = \epsilon$.
? [explain] When must you use the score-function estimator (REINFORCE) in place of reparameterisation?
= When the sample is discrete, or when you cannot differentiate the function that scores it, as with a reward from outside. It is unbiased but noisy, so subtract a baseline.
? [fix] `z = torch.normal(mu, sigma)` gives no gradient for the encoder. Why, and what is the fix?
= Sampling is not differentiable, so the graph ends there. Write `mu + sigma * torch.randn_like(mu)`, or use `Normal(mu, sigma).rsample()`.

=== cards surprise.gen
? [explain] Name the two terms of the VAE loss and what each one wants.
= Reconstruction: codes should be precise and tell images apart. KL: codes should look like a standard normal, and tell as little as possible. The balance decides how many nats each image may use.
? [derive] What is the KL from $\mathcal{N}(\mu, \sigma^2)$ to $\mathcal{N}(0, 1)$, and when is it zero?
= $\frac12(\mu^2 + \sigma^2 - 1 - \ln\sigma^2)$ per feature. It is zero only for $\mu = 0$ and $\sigma = 1$, when the code says nothing about the input.
? [fix] A VAE's KL falls to zero and all reconstructions look like the mean image. What is a frequent cause?
= The reconstruction was averaged over the pixels and the KL was not, so the KL weighs hundreds of times too much. Sum both per image. If that is correct, warm up the KL weight.

=== cards descend.gen
? [explain] What does the discriminator replace in a GAN?
= The formula for the loss. Nobody can write down "looks real". So a second network learns it, and the generator descends along its gradient.
? [derive] Why does the generator use $-\log D(G(z))$ and not $\log(1 - D(G(z)))$?
= Early on $D(G(z)) \approx 0$. With logit $s$, the slope of the second form is $-D \approx 0$, that of the first $-(1 - D) \approx -1$. Same goal, but only one gives a signal when the generator is bad.
? [fix] A GAN produces perfect images, but always the same three. What is this, and what do its losses show?
= Mode collapse. The losses can look normal, because each image does fool the discriminator. Measure coverage separately, and try a gradient penalty or larger batches.

=== cards chain.gen
? [derive] $x = 3z$ with $z$ uniform on $[0, 1]$. What is the density of $x$?
= $1/3$ on $[0, 3]$. The space is stretched by 3, so the density is divided by 3. In general $\log p(x) = \log p(z) - \log|\det \partial x/\partial z|$.
? [explain] Why does a coupling layer leave half of the features unchanged?
= The unchanged half computes scale and shift for the other half. So the layer can be inverted without inverting the network, and the log determinant is just the sum of the log scales.
? [explain] What can a normalising flow do that a GAN cannot, and what does it pay?
= It gives the exact probability of any data point. It pays with structure: each layer must be invertible, so no feature may be dropped and the width stays fixed.

=== cards noise.gen
? [derive] Write the noisy image at level $t$ directly from the clean one.
= $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1 - \bar\alpha_t}\,\epsilon$. The squares of the factors add up to 1, so the variance stays 1 when the data has variance 1.
? [explain] Why is the best answer to "which noise was added?" useful for making images?
= The best prediction is the average noise given $x_t$. Subtracting it points towards likely images. Up to a factor it is the gradient of the log density.
? [build] List the four lines of a diffusion training step.
= Draw a random level for each image. Draw noise. Mix them with the image. Compute the squared error between the network's output and the noise.
? [fix] Diffusion samples look grey and washed out although the loss is low. Name two likely bugs.
= Training and sampling disagree about the time index or schedule. Or the images lie in $[0, 1]$ where the schedule expects $[-1, 1]$. Test the sampler with the true noise.

=== cards place.gen
? [explain] Why must a denoiser be told the noise level?
= One network handles all levels. At high noise it should guess the coarse layout, at low noise only repair detail. Without the time it has to estimate the level from the image and average over its doubt.
? [build] How do you turn a time $t$ into a vector for the network?
= Sines and cosines of $t$ at many frequencies from slow to fast, then a small MLP. A single number would make neighbouring levels hard to tell apart.
? [explain] Where does the time vector enter a U-Net or DiT?
= In each block. It becomes a shift, and usually a scale, for the channels after a norm. So the same filters act differently at each noise level.

=== cards skip.gen
? [explain] What do the skip connections of a U-Net carry, and why is that essential for denoising?
= Fine spatial detail from the way down to the way up at the same resolution. The noise differs at every pixel and cannot pass through the small middle.
? [fix] In a U-Net, `Expected 128 channels, got 192` at the first layer after upsampling. Why?
= The skip is **concatenated**, so channels add up: $128 + 64$. The next convolution must take 192 channels.
? [explain] In adaLN-Zero, what is zero, and what does it achieve?
= The layer that produces scale, shift and gate starts with zero weights. All gates are 0, so each block is the identity at the start, and a very deep model trains calmly.

=== cards next.gen
? [explain] How do you generate an image with a language model?
= Encode images as a grid of codebook ids, read row by row. Train a transformer to predict the next id. Sample ids one by one, and let the decoder turn the grid into pixels.
? [build] Write the straight-through line of a vector quantiser and say what it does.
= `q = z + (e - z).detach()`. Forward it equals the code $e$. Backward the bracket is constant, so the gradient passes to $z$ as if nothing had been rounded.
? [explain] What is codebook collapse, and what helps?
= Only a few codes are ever chosen, so the others never get updated. Restart unused codes at current encoder outputs, use fewer dimensions per code, or update by running averages.

=== cards average.gen
? [explain] Why do diffusion models sample with averaged weights?
= Late in training the weights jitter around a good point, because every batch draws other noise levels. The average over thousands of steps lies closer to the centre and gives better samples.
? [fix] Samples from the averaged weights look like noise after 2000 steps, those from the raw weights look fine. The decay is 0.9999. Why?
= The average remembers about 10 000 steps, so it still contains much of the random start. Use a decay that grows with the step, or train longer.

=== cards embed.multi
? [explain] Which question does CLIP answer in training, and where do the wrong answers come from?
= Which caption in this batch belongs to this image, and the reverse? All other captions in the batch are the wrong answers. So a larger batch makes the test harder.
? [build] Write the CLIP loss for normalised features `I` and `T` and a scale `s`.
= `logits = s * I @ T.T`; `y = torch.arange(len(I))`; `(F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2`.
? [explain] How do you classify with CLIP without training?
= Write one sentence per class, encode and normalise it. The vectors form the weight matrix of a linear classifier. Take the class with the largest cosine to the image.
? [derive] Why must the cosines be multiplied by a large scale before the softmax?
= Cosines differ by at most 2. With 1000 candidates even a perfect score then gives the right one a tiny probability, $e/(e + 999) \approx 0.3\%$. A scale of 100 turns small differences into decisions.

=== cards average.multi
? [explain] What is collapse in learning without labels, and how do contrastive losses avoid it?
= The network gives every image the same vector, which satisfies "two views must agree". Wrong pairs forbid it: vectors of different images must differ.
? [explain] DINO has no wrong pairs. What do centring and sharpening each prevent?
= Centring prevents one output from winning for all images. Sharpening prevents a uniform output. Each alone leads to the other collapse, together they balance.
? [explain] Who teaches the teacher in DINO?
= Nobody. Its weights are a slow running average of the student's. It gets no gradient. It is a little better and much steadier than the student at any moment.

=== cards shape.multi
? [explain] Name the token shapes for an image, for 30 seconds of audio and for a sentence.
= Image: one vector per patch, such as $(576, C)$. Audio: one per short strip of the spectrogram, 1500 in Whisper. Sentence: one per token. All become $(T, C)$, and then they look alike to a transformer.
? [build] Replace one placeholder token in a text sequence by 576 image vectors. How?
= Embed the text, cut it at the placeholder, and concatenate: `torch.cat([before, image, after], dim=0)`. Do the same to the targets, with $-100$ at the image positions.
? [fix] In a batch, image features land in the wrong sample's text. The code uses a boolean mask on $(B, T)$. What do you check?
= The order and the count. The mask fills row by row, so the features must be sorted by sample, and each row must hold as many placeholders as its image has tokens.

=== cards lookup.multi
? [explain] In cross-attention from text to image, where do queries, keys and values come from?
= Queries from the text, keys and values from the image. The result has one vector per text token. The score table is $(T_{text}, T_{image})$ and needs no causal mask.
? [explain] What do learned queries in a connector buy you?
= A fixed number of output tokens for any number of patches. The language model then pays for 64 tokens and not for thousands. The price is lost detail, small print first.
? [derive] 24 words, 576 patches. Compare the attention scores of one joined sequence with text self-attention plus cross-attention.
= Joined: $600^2 = 360\,000$. Separate: $24^2 + 24\cdot576 = 14\,400$, which is 25 times fewer.

=== cards compose.multi
? [explain] Name the three parts of a LLaVA-style model and say which is trained first.
= A pretrained image encoder, a small projector, a pretrained language model. First only the projector, on descriptions. Then projector and language model, on conversations.
? [explain] Why can a model answer questions about images on a skill that was only ever trained in text?
= The projector maps the picture to vectors that act like words the language model knows. Everything it learned about those words then applies to the picture.
? [fix] A vision-language model describes objects that are not in the picture. Name two causes.
= The language model falls back on what is usual, such as a fork next to a plate. And the image features may not contain the detail at all. Test with the image removed: if the answer stays, it was never read.

=== cards noise.multi
? [derive] Write classifier-free guidance, and say what $w = 0$, $1$ and $5$ mean.
= $\epsilon = \epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$. 0 ignores the prompt, 1 is the plain conditional model, 5 goes far beyond the conditional prediction.
? [build] What has to change in training so that guidance is possible?
= Replace the condition by a learned "empty" one in about 10% of the examples. Then a single network can predict with and without the prompt.
? [fix] Images follow the prompt but look oversaturated and all alike. What do you change?
= Lower the guidance scale. It trades variety and natural colours for obedience. If you need it high, rescale the guided prediction to the spread of the conditional one, or use guidance only at middle noise levels.

=== cards noise.research
? [derive] In flow matching with straight paths, what are the input and the target of the network?
= Input: $x_t = (1-t)x_0 + t\,x_1$ and $t$, with noise $x_0$ and data $x_1$. Target: $x_1 - x_0$. The loss is the mean squared error.
? [explain] The training lines are straight. Why are the sampling paths curved?
= Many lines cross at each point, and the network learns their mean direction. That mean changes along the way. Training again on pairs of noise and own sample removes most crossings.
? [explain] Why can you regress on the velocity towards a single data point, although the true field is an average over all?
= The squared error is minimised by the conditional mean, and that mean is the true field. The two losses differ only by a constant, so their gradients agree.
? [explain] How do you compare two samplers fairly?
= At equal numbers of network calls, not steps. Midpoint and guidance cost two calls per step. Use the same starting noise, and measure quality and coverage.
