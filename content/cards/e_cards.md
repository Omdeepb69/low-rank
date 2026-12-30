=== cards shape.tfm
? [build] Turn $(B, T, C)$ into heads. Which two calls, in which order?
= `x.view(B, T, H, C // H).transpose(1, 2)`. Cut the features first, then move the head axis forward.
+ `view(B, T, H, C // H)`, then `transpose(1, 2)`
- `view(B, H, T, C // H)`, nothing else
- `transpose(1, 2)`, then `view(B, H, T, C // H)`
? [fix] A model with correct shapes and a correct mask still sees the future. The merge line is `y.reshape(B, T, C)`. What is missing?
= `y.transpose(1, 2)` before the reshape. Otherwise features of different tokens are mixed.
+ `y.transpose(1, 2)` before the reshape
- `y.contiguous()` after the reshape
- A softmax over the heads
? [derive] You double the number of heads and keep $C$. What happens to the number of weights?
= Nothing. Attention has $4C^2$ weights for any $H$. Each head just gets narrower.
+ Nothing
- It doubles
- It halves

=== cards scale.tfm
? [explain] Why does the residual stream grow in a deep pre-norm model, and how fast?
= Each branch adds a piece of about the same size. Independent pieces add in variance, so the size grows like the square root of the number of branches.
+ Like the square root of the number of branches
- In proportion to the number of branches
- It doubles with every branch
? [derive] By which factor does GPT-2 shrink the initial weights that write to the stream, for $L$ blocks?
= $1/\sqrt{2L}$, because every block writes twice.
+ $1/\sqrt{2L}$
- $1/L$
- $\sqrt{L}$
? [explain] What does QK-norm guarantee that $1/\sqrt{D}$ only assumes?
= Bounded scores. The $\sqrt{D}$ rule holds while queries and keys have unit variance. Normalising enforces it during the whole run.
+ Bounded scores during the whole run
- Attention weights that are all equal
- Queries that are orthogonal to keys

=== cards next.tfm
? [explain] Why can a causal transformer learn from all $T$ positions in one pass?
= The mask hides the future, so the output at each position is a valid prediction from its own past. All of them are computed in parallel.
+ The mask gives every position only its own past
- The loss is computed only at the last position
- The positions are shuffled in every step
? [fix] The training loss of a language model falls to 0.02 on real text. Two suspects?
= The targets equal the inputs (no shift), or the mask lets a position see the next token.
+ No shift in the targets, or a leaking mask
- Too small a model, or too high a rate
- Too much dropout, or too small a batch
? [build] Inputs and targets from a window `w` of $T + 1$ ids?
= `x = w[:, :-1]` and `y = w[:, 1:]`.
+ `w[:, :-1]` and `w[:, 1:]`
- `w[:, 1:]` and `w[:, :-1]`
- `w[:, :-1]` and `w[:, :-1]`

=== cards place.tfm
? [explain] What does attention without positions do when you shuffle the earlier tokens?
= The last token's output stays the same. Keys move with their values, and a weighted sum has no order.
+ The last token's output stays the same
- The last token's output is shuffled too
- It attends to the nearest token only
? [derive] Show in one line why RoPE scores depend on distance only.
= $(R^{s}q)\cdot(R^{t}k) = q\cdot R^{t-s}k$, because the transpose of a rotation is its inverse.
+ $(R^{s}q)\cdot(R^{t}k) = q\cdot R^{t-s}k$
- $(R^{s}q)\cdot(R^{t}k) = R^{s+t}(q\cdot k)$
- $(R^{s}q)\cdot(R^{t}k) = q\cdot k$
? [explain] Why does RoPE rotate queries and keys but not values?
= Position should decide where to look. The content that is read must not depend on where it stands.
+ Position decides where to look, not what is read
- Values are too large to be rotated
- Rotating values would change their length
? [build] What does ALiBi add to the score of query $t$ and key $s$?
= $-m\,(t - s)$ for $s \le t$, with a fixed slope $m$ for each head.
+ $-m\,(t - s)$
- $+m\,(t + s)$
- $-m\,t\,s$

=== cards gate.tfm
? [build] Write SwiGLU in one line.
= `down(F.silu(gate(x)) * up(x))`
+ `down(F.silu(gate(x)) * up(x))`
- `down(F.silu(gate(x)) + up(x))`
- `F.silu(down(up(x)))`
? [derive] Why is the hidden size of a gated net about $\tfrac{8}{3}C$ instead of $4C$?
= Three matrices instead of two. $3FC = 2\cdot 4C\cdot C$ gives $F = \tfrac83 C$ at equal weight count.
+ Three matrices then hold as many weights as two
- The gate halves the number of tokens
- SiLU needs fewer units than ReLU
? [explain] Which work does the feed-forward net do that attention cannot?
= It transforms the features of one token nonlinearly. For fixed weights, attention only averages values linearly.
+ Transform the features of a single token nonlinearly
- Move information between distant tokens
- Hide the future from each token

=== cards skip.tfm
? [explain] Layer 3 writes a fact. How can layer 10 read it if layers 4 to 9 ignore it?
= Layers only add to the stream. What nobody cancels stays there.
+ Layers only add to the stream, so it stays there
- Each layer repeats what it has read
- Layer 10 looks into the weights of layer 3
? [derive] How can the logits be split into one contribution per layer?
= The final stream is a sum. Divide each part by the common scale of the final norm and multiply by the unembedding. The parts add up to the logits.
+ The final stream is a sum, so each part can be unembedded
- The softmax can be split into one per layer
- Each layer has its own output matrix
? [explain] Why do twelve messages fit into one vector without destroying each other?
= Random directions in high dimensions are nearly orthogonal, so each can be read with a dot product and little interference.
+ Random directions in high dimensions are nearly orthogonal
- Each message uses its own twelfth of the features
- The norm removes all but one message

=== cards compose.tfm
? [build] Write the two lines of a pre-norm block.
= `x = x + att(norm1(x))` and `x = x + ffn(norm2(x))`
+ `x = x + att(norm1(x))`, `x = x + ffn(norm2(x))`
- `x = norm1(x + att(x))`, `x = norm2(x + ffn(x))`
- `x = att(norm1(x))`, `x = ffn(norm2(x))`
? [derive] Weights of a classic block of width $C$, without biases and norms?
= $4C^2$ for attention and $8C^2$ for the feed-forward net, together $12C^2$.
+ $12C^2$
- $8C^2$
- $4C^2$
? [fix] A block reads `x = norm(x + att(x))` and is unstable at 48 layers. What do you change?
= Move the norm into the branch: `x + att(norm(x))`. The identity path is then free.
+ `x + att(norm(x))`
- `norm(x) + norm(att(x))`
- `att(norm(x))`
? [derive] At which context length does attention cost as much as all the matrix products of a block with $24C^2$ FLOPs per token?
= $4CT = 24C^2$, so $T = 6C$.
+ $T = 6C$
- $T = 24C$
- $T = C/6$

=== cards share.tfm
? [explain] What distinguishes encoder, decoder and encoder-decoder models structurally?
= Who may look at whom. Encoder: everyone. Decoder: only the past. Encoder-decoder: both, plus cross-attention from target to source.
+ Who may look at whom
- The number of layers
- The kind of position vectors
? [fix] After `head.weight.data.copy_(emb.weight)` the two matrices drift apart in training. Why?
= They are equal in value but separate parameters. Assign the object: `head.weight = emb.weight`.
+ They are equal in value but separate parameters
- The optimiser cannot update two matrices
- `copy_` changes only the shape
? [build] In cross-attention, which side gives the queries, and on which axis does padding go in the mask?
= The target gives the queries. Padding of the source belongs on the key axis, the last one.
+ The target gives queries; padding goes on the key axis
- The source gives queries; padding goes on the key axis
- The target gives queries; padding goes on the query axis

=== cards rank.tfm
? [derive] KV cache of one layer per token for MHA, GQA and MQA with head size $D$?
= $2HD$, $2GD$ and $2D$ numbers.
+ $2HD$, $2GD$ and $2D$
- $2HD$, $2D$ and $2GD$
- $HD$, $2HD$ and $GD$
? [fix] Converted grouped-query weights give nonsense, shapes are right. The code uses `k.repeat(1, H // G, 1, 1)`. Fix?
= `k.repeat_interleave(H // G, dim=1)`. Neighbouring query heads share a group: 0, 0, 1, 1.
+ `repeat_interleave(H // G, dim=1)`
- `k.view(1, H, 1, 1)`
- `k.repeat(1, 1, H // G, 1)`
? [explain] What does multi-head latent attention store, and why is that a low-rank idea?
= One small vector $xW_{down}$ per token. Keys are $xW_{down}W_{up}$, a projection of rank at most $R$, cut at its narrow point.
+ One small vector per token, from which keys are projected
- The keys of every second head
- The average of all keys so far

=== cards trade.tfm
? [derive] $L$ layers with a window of $W$. How far back can the last layer see?
= $L(W-1)+1$ positions, including its own.
+ $L(W-1)+1$ positions
- $W$ positions
- $W^L$ positions
? [explain] Why does removing the softmax allow linear cost?
= Then $(QK^{\top})V = Q(K^{\top}V)$, and the second order never builds a $T\times T$ matrix. Softmax needs every single score.
+ Then $K^{\top}V$ can be computed first
- Then the queries are no longer needed
- Then all weights are equal
? [explain] What does linear attention give up?
= Exact recall. The whole past is squeezed into a state of fixed size $C\times C$.
+ Exact recall
- Causal order
- Parallel training

=== cards embed.llm
? [explain] Why start BPE from bytes and not from letters?
= There are only 256 of them and every text in every script is made of them, so no input is unknown.
+ 256 bytes are enough for every text
- Bytes are shorter than letters
- Letters cannot be counted
? [build] When encoding new text, which merge do you apply first?
= The one that was learned earliest among the pairs present, not the most frequent and not the longest.
+ The one that was learned earliest
- The most frequent one in this text
- The longest one
? [fix] A chat program shows broken characters while streaming Chinese. Why?
= It decodes token by token. A token may end inside a character. Collect bytes until they form a complete one.
+ A token may end inside a character
- The model never saw Chinese
- The font has too few characters

=== cards compose.llm
? [derive] What loss do you expect at step 0 for a vocabulary of $V$ tokens?
= About $\ln V$, a uniform guess. A much higher value points to a bad initialisation.
+ About $\ln V$
- About $1/V$
- About $V/2$
? [build] Name the path from ids to logits in a GPT.
= Token embedding (plus positions), $L$ blocks, final norm, output layer that is often tied to the embedding.
+ Embedding, blocks, final norm, output layer
- Embedding, final norm, output layer, blocks
- Blocks, embedding, softmax, output layer
? [fix] Your GPT trains, but `len(list(model.parameters()))` is tiny. A likely cause?
= The blocks are in a Python list. Use `nn.ModuleList`.
+ The blocks are in a Python list
- The output layer is tied
- The vocabulary is too small

=== cards next.llm
? [derive] A stream of $n$ tokens and rows of $T$. How many full rows of inputs with targets?
= $\lfloor (n-1)/T \rfloor$. The last input needs one more token as its target.
+ $\lfloor (n-1)/T \rfloor$
- $\lfloor n/T \rfloor + 1$
- $n - T$
? [explain] Which two things must change when several documents share a row?
= The mask becomes block-diagonal, and absolute positions restart in each document. With RoPE the mask alone is enough.
+ The mask, and absolute positions
- The vocabulary, and the learning rate
- The batch size, and the loss function
? [build] Document number of each token, if `eos` closes a document?
= `e = (x == eos).long()`, then `e.cumsum(1) - e`.
+ `e = (x == eos).long()`, `e.cumsum(1) - e`
- `e = (x == eos).long()`, `e.sum(1)`
- `e = (x != eos).long()`, `e.cumsum(1)`

=== cards surprise.llm
? [fix] The loss looks lower on batches with much padding. What is wrong?
= The masked sum is divided by all positions. Divide by the number of counted tokens.
+ The sum is divided by all positions, padding included
- Padding tokens are too easy to predict
- Long sentences have a lower loss
? [explain] How do you combine the losses of micro-batches with different token counts?
= Add up the sums and the counts, and divide once. A mean of means overweights small batches.
+ Add up sums and counts, divide once
- Average the mean losses
- Take the loss of the largest micro-batch
? [derive] Model A: 2.4 nats per token, 4 bytes per token. Model B: 0.9 nats per byte. Which is better?
= A, with 0.6 nats per byte.
+ A, with 0.6 nats per byte
- B, because 0.9 is less than 2.4
- Both are equal

=== cards measure.llm
? [derive] Balanced training: cost $6ND$ and $D = 20N$. The budget grows 100 times. How does $N$ grow?
= 10 times. $N$ is proportional to the square root of the budget.
+ 10 times
- 100 times
- 5 times
? [build] How do you fit $L = c + a\,n^{-b}$ when $c$ is known?
= A straight line through $\log(L - c)$ against $\log n$. The slope is $-b$.
+ A line through $\log(L - c)$ against $\log n$
- A line through $L$ against $n$
- A line through $\log L$ against $n - c$
? [explain] Why does the floor $c$ matter more in a far extrapolation?
= Near the data all choices fit. Far away the power term vanishes and the floor is most of what remains.
+ Far away the power term vanishes and the floor remains
- Far away the floor grows with $n$
- Near the data the floor is not visible, so it is zero

=== cards descend.llm
? [build] Which tokens of a chat get a label in supervised fine-tuning?
= Only the assistant's, including the end-of-turn token. All others get -100.
+ The assistant's, with the end-of-turn token
- The user's and the assistant's
- Only the last token of the answer
? [explain] Why does fine-tuning cause forgetting?
= The new loss does not mention old skills, so weights that carry them are overwritten whenever that helps a little.
+ The new loss does not protect old skills
- The model has a limited number of steps
- New tokens replace old ones in the vocabulary
? [fix] A tuned model never stops writing. What do you check first?
= Whether the end-of-turn token had a label in training.
+ Whether the end-of-turn token had a label
- Whether the temperature is too low
- Whether the learning rate was warmed up

=== cards score.llm
? [derive] In DPO, what is the implicit reward of an answer?
= $\beta\,\log\frac{\pi(y)}{\pi_{ref}(y)}$, up to a constant that depends only on the prompt.
+ $\beta\,\log\frac{\pi(y)}{\pi_{ref}(y)}$
- $\beta\,\log\pi(y)\,\pi_{ref}(y)$
- $\frac{1}{\beta}\,(\pi(y) - \pi_{ref}(y))$
? [explain] Why is the unknown normaliser $Z(x)$ harmless in DPO?
= Preferences use the difference of two rewards for the same prompt, and $Z(x)$ cancels.
+ It cancels in the difference of two rewards
- It is always equal to 1
- It is learned by the reference model
? [fix] The first DPO loss is 0.9 instead of 0.693. What does this tell you?
= Policy and reference differ at step 0. Check the weights, dropout and the labels of both.
+ Policy and reference differ at step 0
- The preferences are labelled the wrong way round
- $\beta$ is exactly right
? [explain] What does a small $\beta$ do?
= It follows the preferences harder and lets the policy move further from the reference.
+ It lets the policy move further from the reference
- It keeps the policy close to the reference
- It makes the answers shorter

=== cards sample.llm
? [derive] Write the policy gradient for a reward $r(y)$.
= $\mathbb{E}\big[r(y)\,\nabla\log\pi(y)\big]$
+ $\mathbb{E}[r(y)\,\nabla\log\pi(y)]$
- $\mathbb{E}[\nabla r(y)\,\log\pi(y)]$
- $\nabla r(y)\cdot\mathbb{E}[\pi(y)]$
? [explain] Why may you subtract a baseline from the reward?
= $\mathbb{E}[\nabla\log\pi] = 0$, so a baseline that does not depend on the sampled answer changes the variance and not the mean.
+ $\mathbb{E}[\nabla\log\pi] = 0$, so the mean stays the same
- The baseline is always smaller than the reward
- The gradient does not depend on the reward
? [explain] What replaces the value network in GRPO?
= The mean reward of a group of answers to the same prompt.
+ The mean reward of a group of answers
- A larger reward model
- The reward of the previous step
? [explain] In PPO, why take the *minimum* of the plain and the clipped term?
= It removes the reward for large steps in a good direction, but keeps the gradient that corrects a step in a bad one.
+ It stops large good steps, yet still corrects bad ones
- It makes all steps equally long
- It ignores every answer with a negative reward

=== cards gate.llm
? [explain] Which cost grows with the number of experts, and which does not?
= Stored weights grow. FLOPs per token depend only on the number of experts visited.
+ Stored weights grow, FLOPs per token do not
- FLOPs per token grow, stored weights do not
- Both grow
? [fix] Half of the experts never receive a token. Why do they not recover, and what helps?
= An unused expert gets no gradient. Add a balancing loss on the router probabilities.
+ They get no gradient; add a balancing loss
- They are too small; double their width
- They learned too fast; lower the rate
? [derive] Value of $E\sum_e f_e P_e$ for a uniform router, and for one that always picks the same expert with certainty?
= 1 and $E$.
+ 1 and $E$
- $E$ and 1
- $1/E$ and 1

=== cards place.llm
? [explain] Why does a RoPE model fail far beyond its training length?
= Slow feature pairs reach angle differences they never saw in training.
+ Slow feature pairs reach angles never seen in training
- The rotation makes vectors longer and longer
- The table of positions has no more rows
? [explain] Position interpolation divides all positions by $f$. What does it damage?
= The resolution between neighbours: they are now $1/f$ of a step apart.
+ The resolution between neighbours
- The order of the tokens
- The length of the vectors
? [explain] What does NTK-aware scaling do differently?
= It raises the base, so the slowest pair is stretched by $f$ and the fastest not at all.
+ It stretches slow pairs, but not the fastest
- It stretches fast pairs, but not the slowest
- It stretches all pairs by the same factor

=== cards hold.llm
? [derive] Accuracy 70% on 500 questions. How large is the standard error?
= $\sqrt{0.7\cdot 0.3/500}\approx 0.02$, so 2 points.
+ 2 points
- 0.2 points
- 6 points
? [explain] Why compare two models question by question?
= Hard questions are hard for both. The paired difference removes this shared part, so the interval is much narrower.
+ The shared difficulty of the questions cancels
- It needs only half as many questions
- The scores become independent
? [fix] A team reports the best of 20 prompts on the test set. What is wrong and how is it repaired?
= Choosing on the test set inflates the score. Choose the prompt on validation data and test once.
+ They chose on the test set: use validation data
- 20 prompts are too few: try 200
- They should report the mean of all 20

=== cards next.infer
? [explain] Why is decoding slower per token than prefill?
= It produces one token per pass, so all weights are read from memory for little arithmetic. Prefill shares each read among many tokens.
+ All weights are read for one token at a time
- The softmax must be computed in each step
- Later tokens are longer than earlier ones
? [build] Which part of the logits does a generation loop use?
= `logits[:, -1]`, the prediction after the last token.
+ `logits[:, -1]`
- `logits[-1]`
- `logits[:, 0]`
? [fix] Batched generation is bad for short prompts only. They are padded on the right. Repair?
= Pad on the left and mask the padding, so that the last position is a real token in every row.
+ Pad on the left and mask the padding
- Repeat the prompt until it is long enough
- Raise the temperature for short prompts

=== cards score.infer
? [derive] Two tokens have a probability ratio of 3. What is it at temperature 0.5?
= 9. Dividing the logits by 0.5 squares every ratio.
+ 9
- 1.5
- 6
? [explain] When is top-p better than top-k?
= When confidence varies: it keeps one token if the model is sure and many if it is not.
+ When the model's confidence varies
- When the vocabulary is small
- When the answer must always be the same
? [fix] Top-p with `cumsum > p` sometimes removes every token. Correct the test.
= Drop a token only if the total of the *better* tokens has already reached `p`: `cumsum - prob >= p`.
+ `cumsum - prob >= p`
- `cumsum + prob > p`
- `prob > p`

=== cards trade.infer
? [explain] Why may keys and values of old tokens be stored?
= Causal attention hides later tokens from them, so they never change.
+ Later tokens cannot change them
- They are the same for every layer
- They are needed only once
? [derive] Size of a KV cache in numbers?
= $2\cdot L\cdot G\cdot D\cdot T$ per sequence: keys and values, layers, key-value heads, head size, tokens.
+ $2\cdot L\cdot G\cdot D\cdot T$
- $L\cdot G\cdot D\cdot T^2$
- $2\cdot L\cdot T$
? [fix] With a cache, the first new token is right and the rest is nonsense. Two suspects?
= Positions restart at 0 in every step, or `is_causal=True` lets the single query see the first key only.
+ Wrong positions, or `is_causal=True` for one query
- A batch that is too large, or `fp16`
- Too few heads, or a long prompt

=== cards digits.infer
? [derive] Largest rounding error for a range $[-a, a]$ with symmetric 8-bit integers?
= Half a step: $a/254$.
+ $a/254$
- $a/256^2$
- $2a$
? [explain] Why can weights have one scale per output row for free?
= The scale is the same for all terms of that row's sum, so it is multiplied once at the end.
+ It is multiplied once at the end of the row's sum
- Rows are always equally large
- The processor ignores scales
? [fix] A quantised layer is ruined by one huge weight. Two repairs?
= One scale per row or block, so the damage stays local. Or clip the outlier.
+ One scale per row, or clip the outlier
- More training steps, or a larger batch
- A larger scale for the whole matrix

=== cards sample.infer
? [build] When is a drafted token $x$ kept?
= With probability $\min(1, p(x)/q(x))$, where $p$ is the large and $q$ the small model.
+ With probability $\min(1, p(x)/q(x))$
- With probability $\min(1, q(x)/p(x))$
- Whenever $p(x) > 0.5$
? [derive] What is the mean acceptance rate?
= $\sum_x \min(p(x), q(x))$, the overlap of the two distributions.
+ $\sum_x \min(p(x), q(x))$
- $\sum_x p(x)\,q(x)$
- $\max_x p(x)$
? [explain] Why must the replacement come from $\max(0, p-q)$ and not from $p$?
= Drafts already deliver $\min(p,q)$. Only the missing part $p - \min(p,q)$ may be added, or tokens the draft likes appear too often.
+ Drafts already deliver $\min(p, q)$
- $p$ is unknown at that moment
- $q$ would be used twice as fast

=== cards lookup.infer
? [explain] What does paged attention borrow from operating systems?
= Fixed-size blocks anywhere in memory and a table per request that lists them in order.
+ Fixed-size blocks and a table that lists them
- Files on disk and a cache for them
- One long array that is moved when it is full
? [derive] How much cache can a request waste with blocks of 16 tokens?
= At most 15 token slots, in its last block.
+ At most 15 token slots
- At most 16 blocks
- Half of its cache
? [explain] Two requests share a prefix. When must a block be copied?
= When one of them writes into a block that is only partly filled and still used by the other.
+ When one writes into a shared, partly filled block
- Whenever two requests share anything
- When the first request ends

=== cards split.infer
? [explain] Why does a static batch get less efficient with more slots?
= Everyone waits for the longest answer, and the maximum of more draws is larger.
+ Everyone waits for the longest answer
- More slots need more weights
- Short answers are computed twice
? [explain] What changes in continuous batching?
= The scheduler acts at every step: finished requests leave and waiting ones take their slot at once.
+ Finished requests leave at every step
- All requests get the same length
- Prompts are translated in advance
? [explain] Users complain about stuttering text. Which mechanism in the server is a likely cause?
= Long prompts of others are processed between decode steps. Split them into chunks.
+ Long prompts run between decode steps: split them
- The temperature changes: keep it fixed
- The cache is too small: turn it off

=== cards surprise.infer
? [explain] What does a teacher's distribution contain that a label does not?
= How similar the wrong classes are to the right one.
+ How similar the wrong classes are to the right one
- Which examples have wrong labels
- The weights of the teacher
? [derive] Why is the distillation loss multiplied by $\tau^2$?
= Its gradient shrinks like $1/\tau^2$. The factor keeps the balance with the label loss.
+ Its gradient shrinks like $1/\tau^2$
- Its value would be negative
- The student is $\tau^2$ times smaller
? [explain] Half of the weights of a matrix are zero, scattered. How much faster is the product?
= Not at all with dense kernels. Remove whole rows, heads or layers for speed.
+ Not at all with dense kernels
- Twice as fast
- Four times as fast

=== cards embed.infer
? [build] Cosine search for queries `q` and documents `D` in one line?
= `(F.normalize(q, dim=1) @ F.normalize(D, dim=1).T).topk(k, dim=1)`
+ `(normalize(q) @ normalize(D).T).topk(k, dim=1)`
- `(q @ D.T).topk(k, dim=0)`
- `(normalize(q) - normalize(D)).topk(k, dim=1)`
? [explain] Why combine keyword search with embeddings?
= Embeddings find paraphrases and may miss rare names and numbers. Keywords do the reverse.
+ Embeddings may miss rare names and numbers
- Embeddings cannot find paraphrases
- Keyword search needs no documents
? [derive] Retrieval finds the passage in 70% of cases. What limits an answer that needs it?
= About 70%, whatever the language model. Measure recall first.
+ About 70%
- About 100%, if the language model is good
- About 30%
