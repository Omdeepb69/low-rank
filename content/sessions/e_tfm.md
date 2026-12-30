=== session heads-and-scale
title: Many heads, steady signals
teaches: shape.tfm scale.tfm
minutes: 24
hook: Multi-head attention sounds like more machinery. It is the attention you know, one reshape, and the reason why a transformer needs norms.

--- predict
q: In "The keys to the cabinet **are** lost", the verb needs its subject (`keys`), and also the word just before it. With one attention head, what does the verb receive?
- [ ] Both words, each with full weight :: Weights add up to 1. Two words share one unit of attention. | concept
- [x] One mixture of the two values :: Yes. The two facts arrive averaged into a single vector. With two heads they would arrive separately.
- [ ] Only the closest word :: Attention does not know distance unless you add positions. | concept

--- text
So give the token several independent questions. Cut the $\ax{C}$ features into $\ax{H}$ slices of size $D = \ax{C}/\ax{H}$ and run attention in each slice.

No new operation is needed. A head is a batch-like axis: move it to the front and the same matrix product serves all heads at once.

--- shapes
q: Follow the queries of one batch: 2 texts, 5 tokens, 12 features, 3 heads.
why: Only $\ax{C}$ is cut. $\ax{H}$ then moves in front of $\ax{T}$, so the last two axes are again tokens by features.
x = torch.randn(2, 5, 12)
q = x.view(2, 5, 3, 4) -> 2, 5, 3, 4
q = q.transpose(1, 2) -> 2, 3, 5, 4
s = q @ q.transpose(-2, -1) -> 2, 3, 5, 5
y = s.softmax(-1) @ q -> 2, 3, 5, 4
out = y.transpose(1, 2).reshape(2, 5, 12) -> 2, 5, 12

--- predict
q: What does this print?
```python
x = torch.arange(8).view(1, 4, 2)   # 4 tokens: [0,1] [2,3] [4,5] [6,7]
print(x.view(1, 2, 4, 1)[0, 0, :, 0])
```
- [ ] `[0, 2, 4, 6]`, the first feature of every token :: That is what head 0 *should* hold. `view` never moves data, so it cannot collect every second number. | index
- [x] `[0, 1, 2, 3]`, the first two tokens mixed :: Right. The shape is correct and the content is wrong. You need `view(1, 4, 2, 1).transpose(1, 2)`.
- [ ] An error, because the sizes do not fit :: 1·2·4·1 is 8, so `view` is content. That is what makes this bug dangerous. | shape

--- number
q: Attention with $\ax{C} = 512$ has four weight matrices: `q`, `k`, `v` and `proj`. How many weights with 8 heads, without biases?
answer: 4*512*512
why: $4\cdot 512^2 = 1\,048\,576$. The number of heads does not appear. Heads divide the features, they do not add any.

--- problem split-heads

--- text
Now the second half: **keeping scale**. You know that a sum of $n$ random terms grows like $\sqrt{n}$. In attention this hit the scores, and $1/\sqrt{D}$ repaired it.

The same sum hides in the depth of the network. Every block *adds* to the stream, twice.

--- code title="What happens to the stream in a deep stack" node="scale.tfm"
import torch
torch.manual_seed(0)
C = 128
rms = lambda x: x.pow(2).mean().sqrt().item()
norm = lambda x: x / x.pow(2).mean(-1, keepdim=True).sqrt()
for L in (4, 16, 64):
    a = b = c = torch.randn(256, C)
    for _ in range(2 * L):                          # two random branches per block
        W = torch.randn(C, C) / C ** 0.5
        a = a + a @ W                               # the branch reads the raw stream
        b = b + norm(b) @ W                         # the branch reads a normalised copy
        c = c + norm(c) @ W / (2 * L) ** 0.5        # and writes less in deeper models
    print(f'{L:2d} blocks   raw {rms(a):8.2g}   pre-norm {rms(b):5.1f}   pre-norm, scaled {rms(c):4.1f}')

--- predict node="scale.tfm"
q: Why does the middle column grow like $\sqrt{\text{depth}}$ and not exponentially?
- [ ] The norm rescales the stream after every block :: The stream itself is never touched. Only the copy that enters a branch is normalised. | concept
- [x] Every branch sees an input of size 1, so it adds a piece of about size 1 :: Yes. Sizes of independent pieces add like a random walk. In the first column a branch multiplies what is already there, so growth compounds.
- [ ] Softmax limits the values :: There is no softmax in this experiment. | concept

--- text
Three recipes come from this table.

- **Pre-norm**: normalise what a branch reads, never the stream.
- **Scaled init**: GPT-2 divides the weights that write to the stream by $\sqrt{2L}$ at the start.
- **QK-norm**: normalise queries and keys as well, and the scores can no longer blow up during training.

Most recent models use RMSNorm, which drops the mean subtraction and the bias of LayerNorm.

--- fill node="scale.tfm"
q: Complete the initial size of the weights that write to the stream, for a model with `L` blocks.
why: Each block writes twice, so there are $2L$ additions. Their variances add, so each standard deviation shrinks by $\sqrt{2L}$.
L = 12
writes = [[2 * L||2*L||L * 2||L*2]]
std = 0.02 / writes ** [[0.5||(1/2)||(1 / 2)||.5]]
print(std)

--- reflect
q: What do heads and norms have in common with the rows you learned earlier? Name the older idea behind each.
model: Heads are the view idea: one block of memory read with another shape, so several attentions run as one. Norms and the depth factor are the scale idea: sums of random terms grow with the square root of their number, so divide by that root, over features in the scores and over layers in the stream.

--- problem depth-scaled-init

=== session assemble-the-block
title: Read, compute, write back
teaches: skip.tfm gate.tfm compose.tfm
minutes: 30
hook: A transformer has one main road. Everything else is a side street that reads from it and adds something to it.

--- text
Attention moves information *between* tokens. It cannot do much *with* it, because the output is a weighted average. A second part works on each token alone. Both hang on the same road:

$$x \leftarrow x + \mathrm{att}(\mathrm{norm}(x))$$
$$x \leftarrow x + \mathrm{ffn}(\mathrm{norm}(x))$$

The vector $x$ of a token is called the **residual stream**.

--- predict
q: Block 3 writes the fact "this word is plural" into the stream. Blocks 4 to 9 have nothing to do with number. How does block 10 get the fact?
- [ ] Blocks 4 to 9 must each pass it on :: That is how a plain stack works, where each layer replaces the vector. Here layers only add. | concept
- [x] It simply reads it, because nobody removed it :: Yes. Writing means adding a vector. It stays until someone writes its opposite.
- [ ] It attends to the output of block 3 :: Attention looks at other tokens, not at other layers. | concept

--- code title="A bus that carries many messages"
import torch
torch.manual_seed(0)
for C in (16, 256, 4096):
    msg = torch.randn(12, C)
    msg = msg / msg.norm(dim=1, keepdim=True)          # 12 layers, each with its own direction
    says = torch.tensor([1., -1., 1., 1., -1., -1., 1., -1., 1., 1., -1., 1.])
    stream = (says[:, None] * msg).sum(0)              # everyone writes by adding
    heard = msg @ stream                               # everyone reads with a dot product
    print(f'C={C:<5} worst reading error {(heard - says).abs().max():.2f}')

--- predict
q: Twelve messages overlap in one vector, yet they can be read back. Why does the error fall with $\ax{C}$?
- [ ] Longer vectors have larger numbers :: All directions were scaled to length 1. | math
- [x] Random directions are nearly orthogonal in high dimensions :: Right. The dot product of two random unit vectors has a size of about $1/\sqrt{\ax{C}}$. Wide streams have room for many almost separate channels.
- [ ] Each layer has its own coordinates :: It could, but here every message is spread over all coordinates. | concept

--- lab graph node="skip.tfm"
Attention is averaging over neighbours, with learned weights and everyone as a neighbour. Here the weights are fixed and the neighbours few. Find how many layers node 8 needs to hear of node 1. Go to 30 layers: what has happened to the differences? Repair it with one switch, and name the part of a transformer that does this job.

--- text
Now the side street that works on single tokens. The classic version expands to $4\ax{C}$ features, bends, and projects back. The current favourite, **SwiGLU**, lets one half decide how much of the other half passes:

$$\mathrm{down}\big(\mathrm{silu}(\mathrm{gate}(x)) \odot \mathrm{up}(x)\big)$$

You know this gate from GLU. Shazeer tested the variants inside transformers in 2020 and found small, consistent gains.

--- number node="gate.tfm"
q: The classic net has $2\cdot\ax{C}\cdot 4\ax{C}$ weights. A gated net has three matrices of size $\ax{C}\times F$. For $\ax{C} = 768$, which $F$ gives the same number of weights?
answer: 2048
why: $3F\ax{C} = 8\ax{C}^2$, so $F = \tfrac{8}{3}\cdot 768 = 2048$. That is the "two thirds of four times" in every Llama-style configuration.

--- problem swiglu

--- parsons node="compose.tfm"
q: Assemble the forward pass of a pre-norm block. Two lines do not belong.
why: Each branch reads a normalised copy and adds to the raw stream. Overwriting `x` with its norm would put a norm on the main road.
import torch, torch.nn as nn
C = 16
norm1, norm2 = nn.LayerNorm(C), nn.LayerNorm(C)
att, ffn = nn.Linear(C, C), nn.Sequential(nn.Linear(C, 64), nn.GELU(), nn.Linear(64, C))
x = torch.randn(2, 5, C)
a = att(norm1(x))
x = x + a
f = ffn(norm2(x))
x = x + f
#x x = norm1(x + a)
#x x = ffn(x)

--- lab block
Set C = 768, H = 12, 12 layers, V = 50257 and T = 1024. Find the part with the most weights and the part with the most FLOPs. Then double T and watch which FLOPs double and which grow fourfold. Finally double H. What changes?

--- predict node="compose.tfm"
q: You double the width $\ax{C}$ and keep everything else. The weights in the blocks become
- [ ] twice as many :: A matrix has two sides, and both grow. | math
- [x] four times as many :: Yes. Every block matrix is proportional to $\ax{C}^2$. Only the embedding table, $\ax{V}\ax{C}$, merely doubles.
- [ ] unchanged, the heads get wider :: Wider heads need wider matrices. | concept

--- bug node="compose.tfm"
q: This block trains, but becomes unstable when stacked 40 deep. Tap the line that breaks the main road.
fix: x = x + ffn(norm2(x))
why: `norm2(x) + ...` replaces the stream by its normalised copy. The straight path for signal and gradient is gone, and so is everything earlier blocks encoded in the length of the vector.
tag: math
import torch, torch.nn as nn
C = 16
norm1, norm2 = nn.LayerNorm(C), nn.LayerNorm(C)
att, ffn = nn.Linear(C, C), nn.Linear(C, C)
x = torch.randn(2, 5, C)
x = x + att(norm1(x))
x = norm2(x) + ffn(norm2(x))  #!
print(x.shape)

--- reflect
q: Give each of the three parts one job: attention, feed-forward net, residual stream.
model: Attention moves information between positions. The feed-forward net processes what has arrived at one position, with most of the weights. The residual stream is the shared memory that both read from and add to, and the road along which gradients return.

--- problem pre-norm-block

=== session order-into-numbers
title: Writing order into numbers
teaches: place.tfm
minutes: 26
hook: Attention cannot tell "dog bites man" from "man bites dog". Three repairs exist, and one of them is a rotation.

--- code title="Shuffle the past and look at the last token"
import torch
torch.manual_seed(0)
D = 16
x = torch.randn(6, D)                                    # six tokens, no positions
Wq, Wk, Wv = torch.randn(3, D, D) / 4

def last(x):                                             # what the last token receives
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    return (q[-1] @ k.T / D ** 0.5).softmax(-1) @ v

shuffled = x[[3, 0, 2, 1, 4, 5]]
print('largest change:', round((last(x) - last(shuffled)).abs().max().item(), 5))

--- predict
q: The earlier tokens changed places and the last token noticed nothing. Why?
- [ ] The causal mask hides the order :: There is no mask here, and a mask would not help within the past. | mask
- [x] Attention is a weighted sum, and a sum has no order :: Exactly. Keys move together with their values, so the same terms are added.
- [ ] The weights are random :: Training would not change it. No choice of weights can bring back what was never encoded. | concept

--- text
**Repair 1: add a position vector** to each token embedding. It can be learned (GPT-2, one row per position) or computed. The 2017 transformer used sines and cosines of many speeds: a clock with $\ax{C}/2$ hands.

A learned table is simple and ends abruptly: position 1025 has no row if you trained with 1024.

--- lab positions
Open the sinusoids. Pick a position and compare it with all others: similarity should depend on the distance only. Then switch to RoPE and drag the position. Watch the length of the vector. Last, look at the ALiBi bias of the steepest and the flattest head.

--- text
**Repair 2: rotate.** RoPE (Su and others, 2021) leaves the stream alone. Inside attention it turns queries and keys. Take two features as a point in the plane and turn it by an angle proportional to its position $t$:

$$q_s \to R(s\theta)\,q_s \qquad k_t \to R(t\theta)\,k_t$$

Each pair of features has its own speed $\theta_i = 10000^{-2i/D}$.

--- number
q: A query points in the direction 0 degrees and a key in the direction 30 degrees. Both have length 1. Their speed is 10 degrees per token. The query stands at position 7 and the key at position 4. What is their dot product after the rotation?
answer: 1.0
tol: 0.01
why: The query turns to 70 degrees and the key to $30 + 40 = 70$ degrees. They now point the same way, so the score is $\cos 0 = 1$. This head likes such keys exactly 3 tokens back.

--- predict
q: Move both tokens 100 positions further into the text. What happens to this score?
- [ ] It falls, because the angles are larger :: Both angles grow by the same 1000 degrees. | math
- [x] Nothing :: Yes. Only the difference of the angles matters, so RoPE encodes *relative* position, although each vector is rotated by its absolute one.
- [ ] It becomes random, the angle wraps around :: It wraps for both in the same way. | math

--- fill
q: Complete the rotation of the feature pairs (0, 1), (2, 3), ...
why: This is the rotation matrix written out. `stack` and `flatten` put the partners back next to each other.
import torch
x = torch.randn(5, 8)                                       # (T, D)
ang = torch.arange(5)[:, None] * 10000. ** (-torch.arange(0, 8, 2) / 8)
a, b = x[:, 0::2], x[:, [[1::2]]]
first = a * ang.cos() [[-]] b * ang.sin()
second = a * ang.sin() + b * ang.cos()
y = torch.stack([first, second], -1).flatten(1)
print(torch.allclose(y.norm(dim=1), x.norm(dim=1)))

--- problem rope-rotate

--- text
**Repair 3: penalise distance.** ALiBi (Press and others, 2021) uses no vectors at all. It subtracts $m\cdot(\text{distance})$ from each score, with a different slope $m$ for each head. Steep heads read the neighbourhood, flat heads read far back.

--- compare
| | where it acts | weights | beyond the training length |
|---|---|---|---|
| learned table | added to the input | $T_{max}\cdot C$ | impossible |
| sinusoids | added to the input | none | defined, works poorly |
| RoPE | rotates q and k | none | needs rescaling |
| ALiBi | added to the scores | none | degrades gently |

--- bug
q: This RoPE attention gives other results when the prompt is moved. Tap the line that breaks the relative property.
fix: q, k = turn(q), turn(k)
why: The angle difference between query and key exists only if both are rotated. With the key alone, the score depends on the absolute position of the key.
tag: math
import torch
def turn(x):
    t = torch.arange(len(x))[:, None] * 100. ** (-torch.arange(0, 8, 2) / 8)
    a, b = x[:, ::2], x[:, 1::2]
    return torch.stack([a * t.cos() - b * t.sin(), a * t.sin() + b * t.cos()], -1).flatten(1)
q = k = v = torch.randn(6, 8)
q, k = q, turn(k)  #!
out = (q @ k.T / 8 ** 0.5).softmax(-1) @ v
print(out.shape)

--- reflect
q: Why does RoPE rotate queries and keys but not values?
model: Queries and keys decide where to look, and there distance matters. Values are what gets read. If they were rotated, the content delivered by a token would depend on where it stands, and the next layers would have to undo the rotation.

--- problem alibi-bias
