=== session contraction
title: One sum behind every layer
teaches: shape.math mix.math
minutes: 16
hook: Linear layers, attention, convolution and LoRA are the same operation with different letters. Learn the operation once.

--- text
A matrix is a box with two named axes. This one holds 2 students and 3 exam scores, so its shape is $(2, 3)$.

You also have 3 **weights**, one per exam. The final grade of a student is a weighted sum: multiply each score by its weight, then add.

--- predict
q: Scores are `[80, 90, 100]` and weights are `[0.5, 0.5, 0]`. What is the final grade?
- [ ] 270 :: That is the plain sum. The weights never got a say. | concept
- [x] 85 :: Yes. $0.5\cdot 80 + 0.5\cdot 90 + 0\cdot 100$. A weight of 0 means "ignore this one".
- [ ] 90 :: That is the plain average, which gives every exam the weight 1/3. | concept

--- text
Now do it for many students and several ways of grading at once. Put the grading schemes in the columns of $W$:

$$Y_{ik} = \sum_{j} X_{ij}\, W_{jk}$$

Read it like a sentence. $i$ and $k$ survive, so they are the axes of the answer. $j$ appears twice, so it is summed over and disappears.

--- lab matmul
Step through the grid. Before each step, point at the row and the column that will be combined. Then set the shared axis to different sizes on the two sides and see why it has to match.

--- shapes
q: Give the shape after each line. Cross out the shared axis and keep the rest.
why: The two axes that touch must agree and vanish. Any axes in front just come along for the ride.
X = torch.randn(2, 3)
W = torch.randn(3, 5)
Y = X @ W -> 2, 5
G = W.T @ X.T -> 5, 2
B = torch.randn(8, 2, 3) @ W -> 8, 2, 5

--- text
`einsum` writes that sentence directly in code. Letters on the left name the axes of each input. The letters after the arrow are the ones you keep. Every letter you drop is summed.

--- code title="The same sum, three spellings"
import torch
X = torch.arange(6.).view(2, 3)
W = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])

loop = torch.zeros(2, 2)
for i in range(2):
    for k in range(2):
        for j in range(3):          # j is the axis that disappears
            loop[i, k] += X[i, j] * W[j, k]

print(loop)
print(torch.equal(loop, X @ W))
print(torch.equal(loop, torch.einsum('ij,jk->ik', X, W)))

--- fill
q: Write each operation as an einsum. Ask only one question: which letters survive?
why: Dropping a letter sums over it. Keeping a repeated letter means no sum at all, only an elementwise product along that axis.
import torch
A = torch.randn(4, 4); u = torch.randn(4); v = torch.randn(4)
dot   = torch.einsum('i,i->[[ ||]]', u, v)
outer = torch.einsum('i,j->[[ij]]', u, v)
rows  = torch.einsum('ij->[[i]]', A)          # sum of each row
diag  = torch.einsum('ii->[[i]]', A)
print(dot.shape, outer.shape, rows.shape, diag.shape)

--- predict
q: Attention computes `einsum('btc,bsc->bts', Q, K)`. Which axis is summed, and what does the result hold?
- [ ] `b`, one score per batch :: `b` survives on the right, so nothing is summed over it. | shape
- [x] `c`, a score for every pair of positions `t` and `s` :: Exactly. It is $X W$ again, with the features as the shared axis. You now know the core of a transformer.
- [ ] `t` and `s`, one score per feature :: Both letters appear after the arrow, so both survive. | shape

--- bug
q: This should score every student under every scheme. Tap the line that is wrong.
fix: Y = torch.einsum('ij,jk->ik', X, W)
why: `ij,kj` pairs the 3 exams with the 5 schemes, which do not match. The shared letter must name the axis that means the same thing in both inputs.
tag: shape
import torch
X = torch.randn(2, 3)     # students, exams
W = torch.randn(3, 5)     # exams, schemes
Y = torch.einsum('ij,kj->ik', X, W)  #!
print(Y.shape)

--- reflect
q: In your own words: how do you know, from a formula alone, what shape the answer has?
model: Letters that appear on both sides survive and become the axes of the answer. Letters that appear only on the right are summed over and vanish. Matrix multiplication is the case with one shared letter.

--- problem einsum-four-ways

=== session soft-lookup
title: Attention is a dictionary that blends
teaches: lookup.tfm next.tfm
minutes: 22
hook: You can already do weighted sums and softmax. Attention is one after the other, and nothing else.

--- predict
q: A Python dictionary returns the value whose key equals the query. What would a *soft* dictionary return when the query is close to two keys?
- [ ] The value of the closest key :: That is still a hard choice, and a hard choice has no useful gradient. | concept
- [x] A blend of both values, weighted by closeness :: Yes. Blending is a weighted sum, so gradients reach every key and every value.
- [ ] An error, because nothing matches :: A hard dictionary does that. The soft one always answers. | concept

--- text
Three steps, all familiar:

- **Compare** the query with each key by a dot product. That is a score.
- **Softmax** the scores into weights that add up to 1.
- **Blend** the values with those weights.

$$\mathrm{out} = \mathrm{softmax}\!\left(\frac{Q K^{\top}}{\sqrt{\ax{C}}}\right) V$$

--- lab attention
Drag the queries and keys and watch the weights move. Find a setting where one position takes nearly all the weight. Then switch on the causal mask and say what happens to the first row.

--- shapes
q: Trace one batch of 2 sequences, 5 tokens, 16 features.
why: Scores have one row per query position and one column per key position. The features were the shared axis, so they vanished.
B, T, C = 2, 5, 16
Q = torch.randn(B, T, C)
K = torch.randn(B, T, C)
V = torch.randn(B, T, C)
S = Q @ K.transpose(-2, -1) -> 2, 5, 5
P = S.softmax(dim=-1) -> 2, 5, 5
out = P @ V -> 2, 5, 16

--- number
q: For $\ax{T} = 5$ tokens and a causal mask, how many of the 25 scores may be used?
answer: 15
why: Row $t$ may look at positions $0$ to $t$: $1 + 2 + 3 + 4 + 5 = 15$. The rest are set to $-\infty$ before the softmax.

--- parsons
q: Put causal attention in order. One line does not belong.
why: Mask before softmax. If you zero the weights afterwards they no longer sum to 1, and the future has already influenced the normaliser.
import torch
Q = K = V = torch.randn(1, 4, 8)
scores = Q @ K.transpose(-2, -1) / 8 ** 0.5
future = torch.ones(4, 4).triu(1).bool()
scores = scores.masked_fill(future, float('-inf'))
weights = scores.softmax(dim=-1)
out = weights @ V
#x weights = weights.masked_fill(future, 0)

--- code title="What the square root is for"
import torch
torch.manual_seed(0)
for C in (4, 64, 1024):
    q, k = torch.randn(1000, C), torch.randn(1000, 8, C)
    s = torch.einsum('nc,nkc->nk', q, k)
    top = lambda z: z.softmax(-1).max(-1).values.mean().item()
    print(f'C={C:<5} score std {s.std():6.1f}   largest weight {top(s):.2f}   scaled {top(s / C**0.5):.2f}')

--- reflect
q: Explain the table you just printed. Why do unscaled scores get worse as C grows?
model: A dot product adds C random terms, so its standard deviation grows like the square root of C. Large scores make softmax nearly one-hot, and then almost no gradient flows. Dividing by the square root of C keeps the spread at 1 for any width.

--- problem causal-attention
