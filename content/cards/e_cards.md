=== cards shape.tfm
? [build] Turn $(B, T, C)$ into heads. Which two calls, in which order?
= `x.view(B, T, H, C // H).transpose(1, 2)`. Cut the features first, then move the head axis forward.
? [fix] A model with correct shapes and a correct mask still sees the future. The merge line is `y.reshape(B, T, C)`. What is missing?
= `y.transpose(1, 2)` before the reshape. Otherwise features of different tokens are mixed.
? [derive] You double the number of heads and keep $C$. What happens to the number of weights?
= Nothing. Attention has $4C^2$ weights for any $H$. Each head just gets narrower.

=== cards scale.tfm
? [explain] Why does the residual stream grow in a deep pre-norm model, and how fast?
= Each branch adds a piece of about the same size. Independent pieces add in variance, so the size grows like the square root of the number of branches.
? [derive] By which factor does GPT-2 shrink the initial weights that write to the stream, for $L$ blocks?
= $1/\sqrt{2L}$, because every block writes twice.
? [explain] What does QK-norm guarantee that $1/\sqrt{D}$ only assumes?
= Bounded scores. The $\sqrt{D}$ rule holds while queries and keys have unit variance. Normalising enforces it during the whole run.

=== cards next.tfm
? [explain] Why can a causal transformer learn from all $T$ positions in one pass?
= The mask hides the future, so the output at each position is a valid prediction from its own past. All of them are computed in parallel.
? [fix] The training loss of a language model falls to 0.02 on real text. Two suspects?
= The targets equal the inputs (no shift), or the mask lets a position see the next token.
? [build] Inputs and targets from a window `w` of $T + 1$ ids?
= `x = w[:, :-1]` and `y = w[:, 1:]`.

=== cards place.tfm
? [explain] What does attention without positions do when you shuffle the earlier tokens?
= The last token's output stays the same. Keys move with their values, and a weighted sum has no order.
? [derive] Show in one line why RoPE scores depend on distance only.
= $(R^{s}q)\cdot(R^{t}k) = q\cdot R^{t-s}k$, because the transpose of a rotation is its inverse.
? [explain] Why does RoPE rotate queries and keys but not values?
= Position should decide where to look. The content that is read must not depend on where it stands.
? [build] What does ALiBi add to the score of query $t$ and key $s$?
= $-m\,(t - s)$ for $s \le t$, with a fixed slope $m$ for each head.

=== cards gate.tfm
? [build] Write SwiGLU in one line.
= `down(F.silu(gate(x)) * up(x))`
? [derive] Why is the hidden size of a gated net about $\tfrac{8}{3}C$ instead of $4C$?
= Three matrices instead of two. $3FC = 2\cdot 4C\cdot C$ gives $F = \tfrac83 C$ at equal weight count.
? [explain] Which work does the feed-forward net do that attention cannot?
= It transforms the features of one token nonlinearly. For fixed weights, attention only averages values linearly.

=== cards skip.tfm
? [explain] Layer 3 writes a fact. How can layer 10 read it if layers 4 to 9 ignore it?
= Layers only add to the stream. What nobody cancels stays there.
? [derive] How can the logits be split into one contribution per layer?
= The final stream is a sum. Divide each part by the common scale of the final norm and multiply by the unembedding. The parts add up to the logits.
? [explain] Why do twelve messages fit into one vector without destroying each other?
= Random directions in high dimensions are nearly orthogonal, so each can be read with a dot product and little interference.

=== cards compose.tfm
? [build] Write the two lines of a pre-norm block.
= `x = x + att(norm1(x))` and `x = x + ffn(norm2(x))`
? [derive] Weights of a classic block of width $C$, without biases and norms?
= $4C^2$ for attention and $8C^2$ for the feed-forward net, together $12C^2$.
? [fix] A block reads `x = norm(x + att(x))` and is unstable at 48 layers. What do you change?
= Move the norm into the branch: `x + att(norm(x))`. The identity path is then free.
? [derive] At which context length does attention cost as much as all the matrix products of a block with $24C^2$ FLOPs per token?
= $4CT = 24C^2$, so $T = 6C$.

=== cards share.tfm
? [explain] What distinguishes encoder, decoder and encoder-decoder models structurally?
= Who may look at whom. Encoder: everyone. Decoder: only the past. Encoder-decoder: both, plus cross-attention from target to source.
? [fix] After `head.weight.data.copy_(emb.weight)` the two matrices drift apart in training. Why?
= They are equal in value but separate parameters. Assign the object: `head.weight = emb.weight`.
? [build] In cross-attention, which side gives the queries, and on which axis does padding go in the mask?
= The target gives the queries. Padding of the source belongs on the key axis, the last one.

=== cards rank.tfm
? [derive] KV cache of one layer per token for MHA, GQA and MQA with head size $D$?
= $2HD$, $2GD$ and $2D$ numbers.
? [fix] Converted grouped-query weights give nonsense, shapes are right. The code uses `k.repeat(1, H // G, 1, 1)`. Fix?
= `k.repeat_interleave(H // G, dim=1)`. Neighbouring query heads share a group: 0, 0, 1, 1.
? [explain] What does multi-head latent attention store, and why is that a low-rank idea?
= One small vector $xW_{down}$ per token. Keys are $xW_{down}W_{up}$, a projection of rank at most $R$, cut at its narrow point.

=== cards trade.tfm
? [derive] $L$ layers with a window of $W$. How far back can the last layer see?
= $L(W-1)+1$ positions, including its own.
? [explain] Why does removing the softmax allow linear cost?
= Then $(QK^{\top})V = Q(K^{\top}V)$, and the second order never builds a $T\times T$ matrix. Softmax needs every single score.
? [explain] What does linear attention give up?
= Exact recall. The whole past is squeezed into a state of fixed size $C\times C$.

=== cards embed.llm
? [explain] Why start BPE from bytes and not from letters?
= There are only 256 of them and every text in every script is made of them, so no input is unknown.
? [build] When encoding new text, which merge do you apply first?
= The one that was learned earliest among the pairs present, not the most frequent and not the longest.
? [fix] A chat program shows broken characters while streaming Chinese. Why?
= It decodes token by token. A token may end inside a character. Collect bytes until they form a complete one.

=== cards compose.llm
? [derive] What loss do you expect at step 0 for a vocabulary of $V$ tokens?
= About $\ln V$, a uniform guess. A much higher value points to a bad initialisation.
? [build] Name the path from ids to logits in a GPT.
= Token embedding (plus positions), $L$ blocks, final norm, output layer that is often tied to the embedding.
? [fix] Your GPT trains, but `len(list(model.parameters()))` is tiny. A likely cause?
= The blocks are in a Python list. Use `nn.ModuleList`.

=== cards next.llm
? [derive] A stream of $n$ tokens and rows of $T$. How many full rows of inputs with targets?
= $\lfloor (n-1)/T \rfloor$. The last input needs one more token as its target.
? [explain] Which two things must change when several documents share a row?
= The mask becomes block-diagonal, and absolute positions restart in each document. With RoPE the mask alone is enough.
? [build] Document number of each token, if `eos` closes a document?
= `e = (x == eos).long()`, then `e.cumsum(1) - e`.

=== cards surprise.llm
? [fix] The loss looks lower on batches with much padding. What is wrong?
= The masked sum is divided by all positions. Divide by the number of counted tokens.
? [explain] How do you combine the losses of micro-batches with different token counts?
= Add up the sums and the counts, and divide once. A mean of means overweights small batches.
? [derive] Model A: 2.4 nats per token, 4 bytes per token. Model B: 0.9 nats per byte. Which is better?
= A, with 0.6 nats per byte.

=== cards measure.llm
? [derive] Balanced training: cost $6ND$ and $D = 20N$. The budget grows 100 times. How does $N$ grow?
= 10 times. $N$ is proportional to the square root of the budget.
? [build] How do you fit $L = c + a\,n^{-b}$ when $c$ is known?
= A straight line through $\log(L - c)$ against $\log n$. The slope is $-b$.
? [explain] Why does the floor $c$ matter more in a far extrapolation?
= Near the data all choices fit. Far away the power term vanishes and the floor is most of what remains.

=== cards descend.llm
? [build] Which tokens of a chat get a label in supervised fine-tuning?
= Only the assistant's, including the end-of-turn token. All others get -100.
? [explain] Why does fine-tuning cause forgetting?
= The new loss does not mention old skills, so weights that carry them are overwritten whenever that helps a little.
? [fix] A tuned model never stops writing. What do you check first?
= Whether the end-of-turn token had a label in training.

=== cards score.llm
? [derive] In DPO, what is the implicit reward of an answer?
= $\beta\,\log\frac{\pi(y)}{\pi_{ref}(y)}$, up to a constant that depends only on the prompt.
? [explain] Why is the unknown normaliser $Z(x)$ harmless in DPO?
= Preferences use the difference of two rewards for the same prompt, and $Z(x)$ cancels.
? [fix] The first DPO loss is 0.9 instead of 0.693. What does this tell you?
= Policy and reference differ at step 0. Check the weights, dropout and the labels of both.
? [explain] What does a small $\beta$ do?
= It follows the preferences harder and lets the policy move further from the reference.

=== cards sample.llm
? [derive] Write the policy gradient for a reward $r(y)$.
= $\mathbb{E}\big[r(y)\,\nabla\log\pi(y)\big]$
? [explain] Why may you subtract a baseline from the reward?
= $\mathbb{E}[\nabla\log\pi] = 0$, so a baseline that does not depend on the sampled answer changes the variance and not the mean.
? [explain] What replaces the value network in GRPO?
= The mean reward of a group of answers to the same prompt.
? [explain] In PPO, why take the *minimum* of the plain and the clipped term?
= It removes the reward for large steps in a good direction, but keeps the gradient that corrects a step in a bad one.

=== cards gate.llm
? [explain] Which cost grows with the number of experts, and which does not?
= Stored weights grow. FLOPs per token depend only on the number of experts visited.
? [fix] Half of the experts never receive a token. Why do they not recover, and what helps?
= An unused expert gets no gradient. Add a balancing loss on the router probabilities.
? [derive] Value of $E\sum_e f_e P_e$ for a uniform router, and for one that always picks the same expert with certainty?
= 1 and $E$.

=== cards place.llm
? [explain] Why does a RoPE model fail far beyond its training length?
= Slow feature pairs reach angle differences they never saw in training.
? [explain] Position interpolation divides all positions by $f$. What does it damage?
= The resolution between neighbours: they are now $1/f$ of a step apart.
? [explain] What does NTK-aware scaling do differently?
= It raises the base, so the slowest pair is stretched by $f$ and the fastest not at all.

=== cards hold.llm
? [derive] Accuracy 70% on 500 questions. How large is the standard error?
= $\sqrt{0.7\cdot 0.3/500}\approx 0.02$, so 2 points.
? [explain] Why compare two models question by question?
= Hard questions are hard for both. The paired difference removes this shared part, so the interval is much narrower.
? [fix] A team reports the best of 20 prompts on the test set. What is wrong and how is it repaired?
= Choosing on the test set inflates the score. Choose the prompt on validation data and test once.

=== cards next.infer
? [explain] Why is decoding slower per token than prefill?
= It produces one token per pass, so all weights are read from memory for little arithmetic. Prefill shares each read among many tokens.
? [build] Which part of the logits does a generation loop use?
= `logits[:, -1]`, the prediction after the last token.
? [fix] Batched generation is bad for short prompts only. They are padded on the right. Repair?
= Pad on the left and mask the padding, so that the last position is a real token in every row.

=== cards score.infer
? [derive] Two tokens have a probability ratio of 3. What is it at temperature 0.5?
= 9. Dividing the logits by 0.5 squares every ratio.
? [explain] When is top-p better than top-k?
= When confidence varies: it keeps one token if the model is sure and many if it is not.
? [fix] Top-p with `cumsum > p` sometimes removes every token. Correct the test.
= Drop a token only if the total of the *better* tokens has already reached `p`: `cumsum - prob >= p`.

=== cards trade.infer
? [explain] Why may keys and values of old tokens be stored?
= Causal attention hides later tokens from them, so they never change.
? [derive] Size of a KV cache in numbers?
= $2\cdot L\cdot G\cdot D\cdot T$ per sequence: keys and values, layers, key-value heads, head size, tokens.
? [fix] With a cache, the first new token is right and the rest is nonsense. Two suspects?
= Positions restart at 0 in every step, or `is_causal=True` lets the single query see the first key only.

=== cards digits.infer
? [derive] Largest rounding error for a range $[-a, a]$ with symmetric 8-bit integers?
= Half a step: $a/254$.
? [explain] Why can weights have one scale per output row for free?
= The scale is the same for all terms of that row's sum, so it is multiplied once at the end.
? [fix] A quantised layer is ruined by one huge weight. Two repairs?
= One scale per row or block, so the damage stays local. Or clip the outlier.

=== cards sample.infer
? [build] When is a drafted token $x$ kept?
= With probability $\min(1, p(x)/q(x))$, where $p$ is the large and $q$ the small model.
? [derive] What is the mean acceptance rate?
= $\sum_x \min(p(x), q(x))$, the overlap of the two distributions.
? [explain] Why must the replacement come from $\max(0, p-q)$ and not from $p$?
= Drafts already deliver $\min(p,q)$. Only the missing part $p - \min(p,q)$ may be added, or tokens the draft likes appear too often.

=== cards lookup.infer
? [explain] What does paged attention borrow from operating systems?
= Fixed-size blocks anywhere in memory and a table per request that lists them in order.
? [derive] How much cache can a request waste with blocks of 16 tokens?
= At most 15 token slots, in its last block.
? [explain] Two requests share a prefix. When must a block be copied?
= When one of them writes into a block that is only partly filled and still used by the other.

=== cards split.infer
? [explain] Why does a static batch get less efficient with more slots?
= Everyone waits for the longest answer, and the maximum of more draws is larger.
? [explain] What changes in continuous batching?
= The scheduler acts at every step: finished requests leave and waiting ones take their slot at once.
? [explain] Users complain about stuttering text. Which mechanism in the server is a likely cause?
= Long prompts of others are processed between decode steps. Split them into chunks.

=== cards surprise.infer
? [explain] What does a teacher's distribution contain that a label does not?
= How similar the wrong classes are to the right one.
? [derive] Why is the distillation loss multiplied by $\tau^2$?
= Its gradient shrinks like $1/\tau^2$. The factor keeps the balance with the label loss.
? [explain] Half of the weights of a matrix are zero, scattered. How much faster is the product?
= Not at all with dense kernels. Remove whole rows, heads or layers for speed.

=== cards embed.infer
? [build] Cosine search for queries `q` and documents `D` in one line?
= `(F.normalize(q, dim=1) @ F.normalize(D, dim=1).T).topk(k, dim=1)`
? [explain] Why combine keyword search with embeddings?
= Embeddings find paraphrases and may miss rare names and numbers. Keywords do the reverse.
? [derive] Retrieval finds the passage in 70% of cases. What limits an answer that needs it?
= About 70%, whatever the language model. Measure recall first.
