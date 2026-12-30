=== cards split.gpu
? [explain] Why can one slow thread hold up 31 others on a GPU?
= The 32 threads of a warp share one instruction stream. If they take different paths, the warp runs every path in turn.
+ The warp shares one instruction stream
- All threads share one register
- The slow thread locks the memory
? [derive] 1% of threads take a slow path at random. Roughly what share of warps pays for it?
= $1 - 0.99^{32} \approx 28\%$. Sorting the work by path brings it down to about 1%.
+ About 28%
- About 1%
- About 32%
? [explain] Why does slow memory not stop a GPU at once, as it would a single thread?
= Each SM holds many warps and switches between them for free. While some wait for memory, others compute.
+ It switches to other warps that can compute
- Its memory has no delay
- It guesses the values and corrects them later

=== cards trade.gpu
? [derive] How do you find the balance point of a device, and what does it tell you?
= Peak FLOP/s divided by bytes/s. A kernel with fewer FLOPs per byte than that waits for memory.
+ Peak FLOP/s divided by bytes/s
- Bytes/s divided by the number of cores
- Peak FLOP/s times memory size
? [explain] Why is adding two large tensors slow relative to its FLOPs?
= 1 FLOP for three numbers moved. The time is set by the bandwidth, and the arithmetic units idle.
+ Three numbers are moved for one FLOP
- Additions are slower than multiplications
- Large tensors cannot be processed in parallel
? [derive] FLOPs per byte of an $n\times n$ fp32 matrix product, with one read of each input and one write?
= $2n^3 / 12n^2 = n/6$. Large products are compute bound, small ones are not.
+ $n/6$
- $6/n$
- $2n^3$

=== cards view.gpu
? [explain] Why can `x.T + 1` be slower than `x + 1` although both do the same arithmetic?
= To give a result in the usual order, one of the two arrays must be crossed against its storage order, so each fetched line is used only in part.
+ One array must be crossed against its storage order
- `x.T` copies the array twice
- Adding 1 changes the data type
? [derive] A tiled matrix product with tile edge $b$ moves about $2n^3/b$ numbers. What does 4 times the fast memory gain?
= $b$ grows with the square root of the memory, so half the traffic.
+ Half the traffic
- A quarter of the traffic
- The same traffic
? [build] You need rows of $A$ and columns of $B$ at the same time. Which loop structure keeps both cheap?
= Tiles: load small squares of both that fit in fast memory together, finish them, and go on.
+ Tiles
- Three plain loops in the order i, j, k
- One loop over all numbers

=== cards mix.gpu
? [derive] FLOPs of a product $(m, k)\times(k, n)$?
= $2mkn$: one multiplication and one addition per term.
+ $2mkn$
- $mn$
- $2(m + k + n)$
? [derive] Rule of thumb for the FLOPs of training on one token with $P$ weights?
= About $6P$: 2 per weight forward, 4 backward. It ignores the quadratic part of attention.
+ About $6P$
- About $2P$
- About $P^2$
? [explain] Does the number of heads change the FLOPs of attention?
= No. $H$ heads of width $C/H$ do the same number of multiplications as one of width $C$.
+ No
- Yes, they grow with $H$
- Yes, they fall with $H$
? [derive] With a feed-forward factor of 4, at which length do the quadratic parts of a block cost as much as the rest?
= At $T = 6C$: set $4T^2C$ equal to $24TC^2$.
+ At $T = 6C$
- At $T = C$
- At $T = 24C$

=== cards digits.gpu
? [explain] bf16 and fp16 both have 16 bits. What does each one spend them on?
= bf16 on range (8 exponent bits, as in fp32), fp16 on resolution (10 fraction bits instead of 7).
+ `bf16` on range, `fp16` on resolution
- `bf16` on resolution, `fp16` on range
- Both on range, `bf16` is only faster
? [fix] Weights are stored in pure bf16 and training stalls at small learning rates. Why?
= Near 1 the spacing is 0.0078. Updates below half of that are rounded away. Keep an fp32 master copy.
+ Small updates are rounded away
- Small gradients become infinite
- Weights above 1 cannot be stored
? [explain] Why does fp16 need loss scaling and bf16 not?
= Gradients below about $6\cdot10^{-8}$ become zero in fp16. bf16 has the range of fp32.
+ Small gradients become zero in `fp16`
- `bf16` has more fraction bits
- `fp16` cannot store negative numbers
? [build] In which order: clip, step, unscale, check for inf?
= Unscale, check, clip, step.
+ Unscale, check, clip, step
- Clip, unscale, step, check
- Check, clip, unscale, step

=== cards compose.gpu
? [explain] What does fusing ten elementwise operations save, and what not?
= It saves the trips to memory in between. The number of FLOPs stays the same.
+ It saves memory traffic, not FLOPs
- It saves FLOPs, not memory traffic
- It saves both
? [fix] A compiled model is no faster, and the log shows many graph breaks. What do you look for?
= `print`, `.item()`, or an `if` on a tensor value inside `forward`. Each one forces a value out of the graph.
+ `print`, `.item()`, or an `if` on a tensor value
- Too many linear layers
- A batch size that is not a power of 2
? [fix] A compiled model is slow again and again during training, not only at the start. Likely cause?
= Changing input shapes that trigger new compilations. Pad to a few lengths or use `dynamic=True`.
+ Changing input shapes
- A falling learning rate
- Growing weights

=== cards lookup.gpu
? [explain] FlashAttention does not reduce FLOPs. Why is it faster?
= Attention was limited by memory traffic. The $T\times T$ matrix never leaves fast memory.
+ The $T\times T$ matrix never leaves fast memory
- It skips scores that are close to zero
- It uses fewer heads
? [derive] A running softmax has maximum $m$ and sum $\ell$. A new maximum $m'$ appears. How do you repair $\ell$?
= Multiply it by $e^{m - m'}$. The running blend gets the same factor.
+ Multiply it by $e^{m - m'}$
- Add $m' - m$ to it
- Start again from the first key
? [build] Which state per query is enough to stream over all keys?
= The maximum so far, the sum of exponentials so far, and the blend of values so far.
+ Maximum, sum of exponentials, blend of values
- All scores seen so far
- Only the largest score and its value

=== cards chain.gpu
? [derive] $L$ equal layers in $k$ checkpointed segments. Peak memory in layers, and the best $k$?
= $k + L/k$, smallest at $k = \sqrt{L}$, with $2\sqrt{L}$.
+ $k + L/k$, best at $k = \sqrt{L}$
- $k\cdot L$, best at $k = 1$
- $L/k$, best at $k = L$
? [explain] What does checkpointing cost?
= One extra forward pass, up to about a third more compute. The gradients stay the same.
+ About one extra forward pass
- Slightly wrong gradients
- Twice the memory
? [fix] A checkpointed block with dropout gives wrong gradients in a hand-written version. What was forgotten?
= The state of the random generator. The recomputation must draw the same mask.
+ The state of the random generator
- The learning rate of the block
- The gradient of the loss

=== cards measure.gpu
? [fix] `t = time(); y = model(x); print(time() - t)` says 0.1 ms on a GPU. What did it measure?
= Only the launch. GPU calls return at once. Call `torch.cuda.synchronize()` before both clock readings.
+ Only the launch of the work
- Only the first layer
- The time without the data transfer
? [explain] The GPU is busy 45% of the time. What is the most that faster kernels can gain?
= $1/(1 - 0.45) \approx 1.8$ times, even if they take no time at all.
+ About 1.8 times
- About 45 times
- About 2.2 times
? [explain] Why is "GPU utilisation 100%" in `nvidia-smi` weak evidence?
= It only says that some kernel was running. That kernel may have been waiting for memory.
+ The kernel may have been waiting for memory
- The number is always rounded up
- It counts only the memory in use
? [build] Which steps of a training run should you profile?
= A few steps after warm-up. The first ones contain allocation and compilation.
+ A few steps after warm-up
- The very first step
- All steps of the run

=== cards split.dist
? [derive] When is the average of the gradients of all ranks exactly the gradient of the full batch?
= When all ranks have equally many loss terms. Otherwise weight each rank by its share $n_r/n$.
+ When all ranks have equally many loss terms
- Always
- When the number of ranks is a power of 2
? [fix] A run on 8 GPUs learns exactly like a run on one. What do you check?
= Whether every rank reads the same data: sampler, seed, `set_epoch`.
+ Whether every rank reads the same data
- Whether the model is too small for 8 GPUs
- Whether the loss is printed only once
? [explain] Why do the copies of the model in DDP not drift apart?
= Same initial weights, same averaged gradient, same optimiser. So the same step on every rank.
+ Same start, same averaged gradient, same optimiser
- One rank sends its weights after every step
- Their data are identical

=== cards share.dist
? [derive] How much does each rank send in a ring all-reduce of $S$ bytes over $N$ ranks?
= $2\frac{N-1}{N}S$, so less than $2S$ for any $N$.
+ $2\frac{N-1}{N}S$
- $N\,S$
- $\log_2(N)\,S$
? [explain] All-reduce is two other collectives in a row. Which ones?
= Reduce-scatter, then all-gather.
+ Reduce-scatter, then all-gather
- Broadcast, then all-to-all
- All-gather, then broadcast
? [explain] Which collective is a transpose of the table (sender, chunk)?
= All-to-all.
+ All-to-all
- All-gather
- Broadcast
? [fix] A distributed job hangs without an error. The most common cause?
= Not all ranks call the same collective, for example because it stands inside `if rank == 0`.
+ Not all ranks call the same collective
- The learning rate is too high
- One rank has more memory than the others

=== cards trade.dist
? [derive] Bytes per weight for AdamW in mixed precision, and what they are?
= 16: weight 2, gradient 2, fp32 master copy 4, $m$ 4, $v$ 4.
+ 16
- 8
- 4
? [explain] Why does ZeRO stage 1 need no more traffic than plain data parallelism?
= An all-reduce is reduce-scatter plus all-gather. Between the two, each rank updates its own slice, and then weights are gathered instead of gradients.
+ Its two halves are the two halves of an all-reduce
- It compresses the gradients
- It sends nothing at all
? [derive] State per GPU of a model with $P$ weights on $N$ GPUs with FSDP, and the extra price?
= $16P/N$ bytes, for about 1.5 times the traffic.
+ $16P/N$ bytes, 1.5 times the traffic
- $16P$ bytes, half the traffic
- $4P/N$ bytes, the same traffic

=== cards shape.dist
? [explain] You cut a matrix product through the index that is summed over. What must follow?
= An all-reduce, as each GPU holds only partial sums.
+ An all-reduce
- An all-gather
- Nothing
? [build] Which two cuts let an MLP run with a single all-reduce?
= Cut the outputs of the first layer and the inputs of the second.
+ Outputs of the first, inputs of the second layer
- Inputs of the first, outputs of the second layer
- Outputs of both layers
? [fix] A row-parallel layer with bias is wrong by $(N-1)b$. Why?
= Each rank added the bias before the sum. Add it once, after the all-reduce.
+ Each rank added the bias before the sum
- The bias was cut into $N$ parts
- The bias has no gradient

=== cards compose.dist
? [derive] Idle share of a pipeline with $p$ equal stages and $M$ micro-batches?
= $(p-1)/(M + p - 1)$.
+ $(p-1)/(M + p - 1)$
- $p/M$
- $(M-1)/(M + p)$
? [explain] Why not simply use thousands of micro-batches to hide the bubble?
= Tiny micro-batches use a GPU badly, and the activations of waiting ones fill the memory.
+ They use a GPU badly and fill the memory
- The gradients become wrong
- The bubble grows with their number
? [explain] Why do pipelines suit slow links between nodes better than tensor parallelism?
= They send activations only at the few cuts, not in every layer.
+ They send only at the few cuts
- They send only weights
- They need no communication at all

=== cards place.dist
? [explain] In sequence parallelism, which part of a transformer block needs communication?
= Only attention. Norms and feed-forward layers treat each position alone.
+ Only attention
- Only the feed-forward layers
- Every part
? [fix] A model with ring attention cheats, although each slice has a triangular mask. What is wrong?
= The mask uses local positions. Slices must carry their global start position.
+ The mask uses local positions
- The softmax is computed twice
- The slices are too short
? [explain] Why does ring attention never need all keys on one device?
= The running softmax takes slices one at a time and corrects its normaliser as they arrive.
+ The running softmax takes slices one at a time
- Distant keys are left out
- Each device holds only some of the heads

=== cards gate.dist
? [explain] Why move tokens to the experts and not the experts to the tokens?
= Experts hold most of the weights. A token is one vector, and it needs only one or two experts.
+ Experts hold most of the weights, a token is one vector
- Experts cannot be copied between GPUs
- Tokens must stay in their order
? [explain] What decides the speed of a distributed expert layer?
= The busiest expert. All ranks wait for it, so routers are trained towards balance.
+ The busiest expert
- The average expert
- The number of tokens per sentence
? [build] Order of the steps for an expert layer across ranks?
= Sort tokens by target rank, all-to-all, compute, all-to-all back, undo the sort.
+ Sort, all-to-all, compute, all-to-all, undo the sort
- Compute, sort, all-reduce, undo the sort
- All-gather, compute, sort, broadcast

=== cards measure.dist
? [build] 512 GPUs, tensor degree 8, pipeline degree 4. How many data parallel copies?
= $512/(8\cdot 4) = 16$.
+ 16
- 64
- 32
? [explain] Why does tensor parallelism usually stop at the edge of a node?
= It communicates in each layer, and the next layer must wait. Only the links inside a node are fast enough.
+ Only links inside a node are fast enough
- Nodes have different operating systems
- A matrix can be cut into 8 parts at most
? [fix] A run on many nodes is much slower than planned. Where do you start measuring?
= On one GPU, then one node, then two. The step at which the speed drops names the cause.
+ On one GPU, then one node, then two
- On all nodes at once
- With a larger batch on all nodes

=== cards surprise.research
? [build] What are the three questions of the three passes over a paper?
= Is there something I would not have predicted? Can I write the shape of each symbol? What happens without each design choice?
+ Surprise? Shapes? What without each choice?
- Who wrote it? How long? How often cited?
- Is the code public? Which GPU? Which seed?
? [explain] A 56-layer plain network has a higher *training* error than one with 20 layers. Why was this more interesting than a higher test error?
= It cannot be overfitting. The deeper network can represent the shallow one, so optimisation failed.
+ It cannot be overfitting: optimisation failed
- It shows that the test set was too easy
- It proves that 20 layers are always best
? [fix] A table compares a new method at 40M parameters with a baseline at 20M. What is missing?
= The baseline at 40M. Without an equal budget the gain may just be size.
+ The baseline at 40M parameters
- The new method at 80M parameters
- The training time of both

=== cards shape.research
? [build] First step before coding an equation from a paper?
= A table with one row per symbol: name, shape, where it comes from. Then decide for each index: survives, summed, or missing.
+ A table with the name, shape and origin of each symbol
- A training loop with random data
- A copy of the authors' code
? [derive] A paper writes $Wx$ for a column vector. How does it look for a batch of rows?
= `x @ W.T`.
+ `x @ W.T`
- `W @ x`
- `x @ W`
? [explain] Why should test tensors have a different size on every axis?
= Wrong broadcasts and transposes then raise an error. With equal sizes they run and give wrong numbers.
+ Wrong broadcasts then raise an error
- Tests then run faster
- Rounding errors then cancel

=== cards compose.research
? [build] Which number should match a paper first, before any training?
= The parameter count. It checks widths, biases, sharing and the number of layers at once.
+ The parameter count
- The final accuracy
- The time per step
? [fix] Your count is too high by exactly $V\cdot C$. What did you miss?
= The paper shares the embedding with the output matrix.
+ The embedding is shared with the output matrix
- The model has one layer less
- The paper uses no biases
? [explain] Shapes and parameter count are right. Name a mistake they cannot reveal.
= A missing causal mask, or a wrong order of norm and residual. Only property tests or a comparison of outputs show them.
+ A missing causal mask
- A layer with the wrong width
- A missing bias

=== cards measure.research
? [explain] Why compare two methods with the same seeds?
= Luck in initial weights and data order hits both. In the difference it cancels, and the interval gets narrower.
+ The shared luck cancels in the difference
- The results are then always equal
- It halves the training time
? [derive] You need 8 seeds to detect an effect. How many for one half as large?
= 32. The number grows with the inverse square of the effect.
+ 32
- 16
- 4
? [fix] In an ablation, `config = base; config.update(change)`. What goes wrong?
= Both names point to one dictionary, so changes pile up from row to row.
+ Changes pile up from row to row
- `update` returns a new dictionary each time
- The base run is never executed
? [explain] Two parts each look useless when removed alone. May you drop both?
= Not yet. They may replace each other. Remove them together and measure.
+ No: remove them together and measure
- Yes: both are useless
- No: a part may never be removed

=== cards hold.research
? [build] Your result is below the paper. In which order do you search?
= Measurement, recipe, model details, luck. First what needs no new training.
+ Measurement, recipe, model details, luck
- Luck, model details, recipe, measurement
- Model details, luck, measurement, recipe
? [explain] Why is raising the learning rate until the number matches a bad idea?
= It hides the deviation behind a second one, and the result holds only by accident.
+ It hides the deviation behind a second one
- High rates always damage the weights
- The number would then be too good
? [fix] RMSNorm written with `var` instead of the mean of squares trains fine at first. Why?
= Both agree while the features have mean zero. They part once the mean drifts.
+ Both agree while the features have mean zero
- `var` is only slower
- The scale is learned at first

=== cards gate.research
? [explain] What makes a state space model "selective"?
= Step size, input and output weights depend on the current token, so it decides what to keep.
+ Its step and weights depend on the current token
- It keeps only every second token
- It chooses one of several experts
? [derive] Two linear steps $(a_1, b_1)$, then $(a_2, b_2)$. The joint step?
= $(a_2a_1,\; a_2b_1 + b_2)$. This is associative, so a parallel scan works.
+ $(a_2a_1,\; a_2b_1 + b_2)$
- $(a_1 + a_2,\; b_1 + b_2)$
- $(a_1a_2,\; a_1b_2 + b_1b_2)$
? [explain] What does a large $\Delta$ do to the state, and what a tiny one?
= Large: forget and take in the present. Tiny: keep the state and skip this token.
+ Large: forget. Tiny: keep and skip the token
- Large: keep and skip the token. Tiny: forget
- Large: slow down. Tiny: speed up
? [fix] The state of your own SSM explodes on long inputs. What do you check?
= That $A$ is negative, for example by storing $\log(-A)$, so the decay stays between 0 and 1.
+ That $A$ is negative
- That $A$ is symmetric
- That the state is large enough

=== cards scale.research
? [explain] Why must the Adam learning rate of hidden matrices fall when a network gets wider?
= Each weight moves by about $\eta$, and the moves agree in direction. A unit's change grows like the width times $\eta$.
+ Its small moves agree, so their sum grows with the width
- Wide networks have less memory for gradients
- Random weights cancel only in wide networks
? [build] muP for Adam, width grown by a factor $r$. What changes?
= Hidden matrices: learning rate divided by $r$. Output: multiplied by $1/r$. Input weights and biases: unchanged.
+ Hidden rate divided by $r$, output times $1/r$
- All rates multiplied by $r$
- Hidden rate unchanged, input rate divided by $r^2$
? [explain] Why does the initial network not reveal the problem that muP solves?
= Random weights add up like $\sqrt{\mathrm{width}}$, and the usual initialisation handles that. Updates add up like the width.
+ Random weights add like $\sqrt{\mathrm{width}}$, updates like the width
- The first loss is always $\log V$, for any width
- The initial weights are all zero

=== cards average.research
? [explain] What does Muon make equal that Adam does not?
= The strength of *directions* (singular values) of an update. Adam equalises single numbers.
+ The strength of directions
- The size of single numbers
- The learning rates of all layers
? [derive] What does $X \to 1.5X - 0.5\,XX^{\top}X$ do to a singular value $\sigma$?
= $\sigma \to 1.5\sigma - 0.5\sigma^3$, with 1 as its fixed point. Directions stay.
+ $1.5\sigma - 0.5\sigma^3$
- $1.5 - 0.5\sigma$
- $\sigma^3$
? [derive] Length of one Lion step for $d$ weights, without decay?
= $\eta\sqrt{d}$, whatever the gradient. That is why its learning rate is smaller than AdamW's.
+ $\eta\sqrt{d}$
- $\eta\,d$
- $\eta$
? [build] Which parameters do you *not* give to Muon?
= Biases, norms, embeddings and the output layer. They go to AdamW.
+ Biases, norms, embeddings, the output layer
- The hidden matrices
- Everything except the embeddings

=== cards descend.research
? [build] The five lines of an idea card?
= Failure, cause, claim with a number, a second prediction, kill criterion.
+ Failure, cause, claim, second prediction, kill criterion
- Title, authors, method, result, outlook
- Data, model, loss, optimiser, metric
? [explain] Why is a second prediction worth more than a larger gain?
= Tricks can help by accident. Only the right cause also predicts where the trick stops helping.
+ Only the right cause predicts where the trick stops helping
- Two predictions double the size of the gain
- A larger gain is always measured wrongly
? [fix] "The interval contains zero, so the idea does not work." What is wrong?
= The interval may also contain a useful gain. Kill only if its upper end is below the smallest gain you care about.
+ It may also contain a useful gain
- An interval can never contain zero
- Zero means that the seeds were equal
