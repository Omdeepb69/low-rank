=== problem project-and-remove
title: Split a vector into along and across
node: embed.math
also: mix.math
stage: complete
load: 2/1
minutes: 7
tags: math shape

--- brief
`X` has shape $(N, \ax{C})$, one vector per row. `d` has shape $(\ax{C})$ and gives a direction. It may have **any** length except zero.

- `project(X, d)`: the part of each row that lies along `d`, shape $(N, \ax{C})$
- `remove(X, d)`: what is left. Every row of the result stands at a right angle to `d`.

The starter has the structure. One step is missing in each function.

--- goals
- Normalise a direction before you project
- Decompose a vector into two parts that add up to the original

--- starter
import torch

def project(X, d):
    u = d                          # something is missing here
    along = X @ u                  # (N,) how far each row reaches along u
    return along[:, None] * u      # (N, C)

def remove(X, d):
    return X

--- solution
import torch

def project(X, d):
    u = d / d.norm()
    along = X @ u                  # (N,) how far each row reaches along u
    return along[:, None] * u      # (N, C)

def remove(X, d):
    return X - project(X, d)

--- tests
def test_unit_direction():
    X = torch.tensor([[3., 4.], [1., 0.]])
    close(project(X, torch.tensor([1., 0.])), torch.tensor([[3., 0.], [1., 0.]]), msg='project onto the first axis')

def test_long_direction():
    X = torch.tensor([[3., 4.]])
    close(project(X, torch.tensor([1., 1.])), torch.tensor([[3.5, 3.5]]), msg='project (3, 4) onto (1, 1)')

def hidden_right_angle():
    X, d = torch.randn(6, 5), torch.randn(5) * 7
    close(remove(X, d) @ d, torch.zeros(6), tol=1e-3, msg='what is left, times d')

def hidden_parts_add_up():
    X, d = torch.randn(6, 5), torch.randn(5) * 7
    close(remove(X, d) + ref.project(X, d), X, msg='along + across')

def hidden_twice_is_once():
    X, d = torch.randn(4, 3), torch.randn(3)
    P = project(X, d)
    close(project(P, d), P, msg='projecting a second time')

--- hints
- The formula $(a\cdot u)\,u$ holds only if $u$ has length 1.
- `d / d.norm()` has the direction of `d` and length 1.
- What is left is the original minus its projection.

--- why
$$x_{\parallel} = \frac{x\cdot d}{d \cdot d}\, d$$

$d$ appears twice above and twice below, so its length cancels, as it must: a shadow does not depend on how long you draw the line.

--- walkthrough
`X @ u` takes one dot product per row. `along[:, None] * u` broadcasts $(N, 1)$ with $(C)$ to $(N, C)$. Projecting twice changes nothing, which is a good invariant for a test.

--- mistakes
- [math] Using `d` without normalising. The result is too large by the factor $\lVert d\rVert^2$.
- [shape] `along * u` without the extra axis.

--- further
- People remove a "refusal direction" from the activations of a language model with exactly this line. What would you expect to change, and what not?

--- wrong math
import torch
def project(X, d):
    return (X @ d)[:, None] * d
def remove(X, d):
    return X - project(X, d)

=== problem nearest-by-angle
title: A search engine in four lines
node: embed.math
also: mix.math digits.math
stage: component
load: 2/2
minutes: 12
tags: math shape numerics

--- brief
Each document and each query is a vector. Find, for every query, the documents that point most nearly in the same direction.

`nearest(Q, X, k)` with `Q` of shape $(\ax{B}, \ax{C})$ and `X` of shape $(N, \ax{C})$ returns `(scores, ids)`, both $(\ax{B}, k)$:

- `scores`: the `k` largest cosine similarities, best first
- `ids`: the rows of `X` they belong to

An empty document is a row of zeros. Its similarity must be 0, not `nan`. No loops, and do not call `F.cosine_similarity` or `F.normalize`.

--- goals
- Turn cosine similarity into one matrix product
- Keep a zero vector from poisoning the result

--- starter
import torch

def nearest(Q, X, k):
    raise NotImplementedError

--- solution
import torch

def unit(X, eps=1e-8):
    return X / X.norm(dim=-1, keepdim=True).clamp_min(eps)

def nearest(Q, X, k):
    sims = unit(Q) @ unit(X).T            # (B, N)
    top = sims.topk(k, dim=1)
    return top.values, top.indices

--- tests
def test_direction_beats_length():
    X = torch.tensor([[100., 90.], [1., 0.], [0., 5.]])
    s, i = nearest(torch.tensor([[2., 0.]]), X, 2)
    eq(i.tolist(), [[1, 0]], 'row 1 points exactly along the query, row 0 is only long')
    close(s[0, 0], torch.tensor(1.), msg='the best score')

def test_shapes():
    s, i = nearest(torch.randn(4, 8), torch.randn(20, 8), 3)
    shape(s, (4, 3), 'scores')
    shape(i, (4, 3), 'ids')

def hidden_random():
    Q, X = torch.randn(5, 6), torch.randn(30, 6)
    s, i = nearest(Q, X, 4)
    a, b = ref.nearest(Q, X, 4)
    close(s, a, msg='scores')
    eq(i.tolist(), b.tolist(), 'ids')

def hidden_empty_document():
    X = torch.tensor([[0., 0.], [-1., 0.], [1., 1.]])
    s, i = nearest(torch.tensor([[1., 0.]]), X, 3)
    true(torch.isfinite(s).all(), 'The row of zeros produced nan. Guard the division.', 'numerics')
    eq(i.tolist(), [[2, 0, 1]], 'an empty document is neutral: worse than similar, better than opposite')

--- hints
- Divide each row by its own length first. After that, a dot product *is* the cosine.
- All queries against all documents is one product: $(B, C) \times (C, N)$.
- `clamp_min(1e-8)` on the lengths, and `sims.topk(k, dim=1)`.

--- why
$$\cos(q, x) = \frac{q}{\lVert q\rVert}\cdot\frac{x}{\lVert x\rVert}$$

Each length belongs to one vector only, so you can normalise the documents once and store them. After that a search is a single matrix product.

--- walkthrough
`keepdim=True` keeps shape $(N, 1)$, so each row is divided by its own length. A zero row stays zero after the clamp, and its similarity to everything is 0. CLIP, retrieval systems and recommendation engines all contain these lines.

--- mistakes
- [math] Ranking by the plain dot product. Long vectors then win every search.
- [numerics] Dividing by a length of 0.
- [shape] `X.norm()` without `dim` gives a single length for the entire matrix. The order for one query stays, the scores are wrong.

--- further
- For unit vectors, $\lVert q - x\rVert^2 = 2 - 2\cos$. So the nearest by distance and by angle are then the same. Check it with your distance function.

--- wrong logic
import torch
def nearest(Q, X, k):
    top = (Q @ X.T).topk(k, dim=1)
    return top.values, top.indices

--- wrong numerics
import torch
def nearest(Q, X, k):
    top = ((Q / Q.norm(dim=1, keepdim=True)) @ (X / X.norm(dim=1, keepdim=True)).T).topk(k, dim=1)
    return top.values, top.indices

=== problem right-angles
title: Straighten a crooked set of axes
node: embed.math
also: rank.math digits.math
stage: scratch
load: 3/2
minutes: 15
tags: math numerics

--- brief
`A` has shape $(K, \ax{C})$ with $K \le \ax{C}$, and its rows point in $K$ independent directions. Build an **orthonormal** set of axes for the same space.

`orthonormalize(A)` returns `Q` with the shape of `A`, where

- each row has length 1
- different rows stand at right angles: `Q @ Q.T` is the identity
- row `i` of `Q` uses only rows `0..i` of `A`, and has a positive dot product with row `i` of `A`

Take the rows in order. Remove from each one its part along every axis you already have, then normalise.

The last hidden test uses three nearly parallel rows. There it matters *which* vector you project: the original row, or what is currently left of it. Do not use `torch.linalg`.

--- goals
- Build an orthonormal basis from projections
- See two formulas that are equal on paper differ in floats

--- starter
import torch

def orthonormalize(A):
    raise NotImplementedError

--- solution
import torch

def orthonormalize(A):
    Q = []
    for a in A:
        rest = a.clone()
        for q in Q:
            rest = rest - (rest @ q) * q       # project what is left, not the original
        Q.append(rest / rest.norm())
    return torch.stack(Q)

--- tests
def test_two_rows():
    Q = orthonormalize(torch.tensor([[2., 0.], [3., 5.]]))
    close(Q, torch.tensor([[1., 0.], [0., 1.]]), msg='rows (2, 0) and (3, 5)')

def test_identity():
    Q = orthonormalize(torch.randn(4, 6))
    shape(Q, (4, 6), 'Q')
    close(Q @ Q.T, torch.eye(4), msg='Q @ Q.T')

def hidden_same_space():
    A = torch.randn(3, 5)
    Q = orthonormalize(A)
    close(A @ Q.T @ Q, A, tol=1e-3, msg='projecting A onto the new axes must lose nothing')
    true((A * Q).sum(1).min() > 0, 'An axis points away from its row.', 'sign')

def hidden_input_unchanged():
    A = torch.randn(3, 4)
    before = A.clone()
    orthonormalize(A)
    true(torch.equal(A, before), 'Your function changed A.', 'view')

def hidden_nearly_parallel():
    e = 1e-4
    Q = orthonormalize(torch.tensor([[1., e, 0., 0.], [1., 0., e, 0.], [1., 0., 0., e]]))
    worst = (Q @ Q.T - torch.eye(3)).abs().max().item()
    true(worst < 1e-2, 'Two axes that should be perpendicular have the dot product %.2f. Subtract each projection from what is left, not from the original row.' % worst, 'numerics')

--- hints
- The first axis is simply the first row, divided by its length.
- For the next row: `rest = a`, then for each finished axis `q`: `rest = rest - (rest @ q) * q`.
- Normalise at the end. Do not modify `a` in place, because it is a view into `A`.

--- why
$$r \leftarrow r - (r\cdot q_j)\,q_j \qquad q_i = r / \lVert r\rVert$$

On paper $a\cdot q_j$ and $r\cdot q_j$ are equal, because the earlier axes are perpendicular to $q_j$. In floats they are only *almost* perpendicular. Using $r$ lets each step also remove the error of the steps before it.

--- walkthrough
This is the **modified Gram-Schmidt** process. The numbers $r \cdot q_j$ that you throw away are the entries of $R$ in the QR decomposition. Orthogonal weight initialisation and the Muon optimiser both rely on turning a matrix into one with perpendicular directions.

--- mistakes
- [numerics] `rest - (a @ q) * q`: the classical version. It passes every ordinary test.
- [math] Forgetting to normalise the axes before using them for projections.

--- faster
`torch.linalg.qr(A.T)` is faster and more accurate. Its signs may differ from yours.

--- wrong numerics
import torch
def orthonormalize(A):
    Q = []
    for a in A:
        rest = a.clone()
        for q in Q:
            rest = rest - (a @ q) * q
        Q.append(rest / rest.norm())
    return torch.stack(Q)

=== problem power-iteration
title: Find the strongest direction by repetition
node: rank.math
also: embed.math mix.math
stage: scratch
load: 3/2
minutes: 15
tags: math perf numerics

--- brief
Apply a matrix to a random vector again and again. The strongest direction grows fastest and soon drowns all others.

`strongest(A, steps=100)` takes any $(m, n)$ matrix and returns `(sigma, v)`:

- `v`, shape $(n)$, length 1: the input direction that `A` stretches most
- `sigma`: how much, that is $\lVert A v\rVert$

Start from a random vector. Repeat $v \leftarrow A^{\top}(A v)$ and bring $v$ back to length 1 each time. The sign of `v` does not matter.

Do not call any decomposition from `torch.linalg`, and never form $A^{\top}A$: for a wide matrix it would be enormous.

--- goals
- Understand why repetition isolates the largest singular value
- Use only matrix-vector products

--- starter
import torch

def strongest(A, steps=100):
    raise NotImplementedError

--- solution
import torch

def strongest(A, steps=100):
    v = torch.randn(A.shape[1], dtype=A.dtype)
    v = v / v.norm()
    for _ in range(steps):
        v = A.T @ (A @ v)
        v = v / v.norm()
    return (A @ v).norm(), v

--- tests
def make(m, n, sizes):
    U = torch.linalg.qr(torch.randn(m, len(sizes)))[0]
    V = torch.linalg.qr(torch.randn(n, len(sizes)))[0]
    return U @ torch.diag(torch.tensor(sizes)) @ V.T, V

def test_diagonal():
    s, v = strongest(torch.diag(torch.tensor([1., 5., 2.])))
    close(s, torch.tensor(5.), msg='sigma')
    close(v.abs(), torch.tensor([0., 1., 0.]), msg='v without its sign')

def test_rectangular():
    A, V = make(6, 4, [9., 3., 1.])
    s, v = strongest(A)
    shape(v, (4,), 'v')
    close(s, torch.tensor(9.), tol=1e-3, msg='sigma')
    close(v.norm(), torch.tensor(1.), msg='length of v')
    true((v @ V[:, 0]).abs() > 0.999, 'v does not point along the strongest direction.', 'math')

def hidden_large_values():
    A, V = make(5, 5, [3e6, 1e6])
    s, _ = strongest(A)
    true(torch.isfinite(s), 'The vector overflowed. Normalise in every step, not at the end.', 'numerics')
    close(s / 3e6, torch.tensor(1.), tol=1e-3, msg='sigma / 3e6')

def hidden_never_forms_the_square():
    A = torch.randn(3, 501)
    with torch.autograd.profiler.profile(record_shapes=True) as p:
        strongest(A, steps=3)
    big = any(list(s).count(501) > 1 for e in p.function_events for s in e.input_shapes)
    true(not big, 'A 501 x 501 matrix appears. Multiply by the vector first: A.T @ (A @ v).', 'perf')

--- hints
- One round is two matrix-vector products and one division by the length.
- The brackets in `A.T @ (A @ v)` decide between two cheap products and one huge one.
- In the end `sigma` is the length of `A @ v`.

--- why
Write the start as a mix of the singular directions, $v = \sum_i c_i v_i$. One round multiplies each part by $\sigma_i^2$. After $t$ rounds, part $i$ is smaller than part 1 by the factor

$$\left(\frac{\sigma_i}{\sigma_1}\right)^{2t}$$

A random start almost surely has $c_1 \neq 0$. The closer $\sigma_2$ is to $\sigma_1$, the longer it takes.

--- walkthrough
Normalising does not change the direction. It only keeps the numbers in range. The matrix appears only as "multiply this vector", so the method also works for matrices that you cannot store, such as a Hessian. Spectral normalisation in GANs runs a single round of this per training step.

--- mistakes
- [perf] `A.T @ A @ v` is evaluated from the left and builds the $(n, n)$ matrix.
- [numerics] Normalising only once at the end. The length grows like $\sigma_1^{2t}$ and overflows.
- [math] Returning the last length of $A^{\top}Av$, which is $\sigma^2$ and not $\sigma$.

--- further
- Find the second direction: subtract $\sigma_1 u_1 v_1^{\top}$ from `A` and run it again.

--- wrong perf
import torch
def strongest(A, steps=100):
    v = torch.randn(A.shape[1]); v = v / v.norm()
    for _ in range(steps):
        v = A.T @ A @ v
        v = v / v.norm()
    return (A @ v).norm(), v

--- wrong numerics
import torch
def strongest(A, steps=100):
    v = torch.randn(A.shape[1])
    for _ in range(steps):
        v = A.T @ (A @ v)
    v = v / v.norm()
    return (A @ v).norm(), v

=== problem pca-from-svd
title: PCA: compress, restore, explain
node: rank.math
also: embed.math shape.math
stage: component
load: 3/2
minutes: 15
tags: math shape

--- brief
Build PCA from the SVD. `X` has shape $(N, \ax{C})$.

- `fit(X, k)` returns `(mean, W, share)`. `mean` is $(\ax{C})$. `W` is $(k, \ax{C})$ and holds the top `k` directions as rows. `share` is $(k)$: the fraction of the **total variance** that each direction explains.
- `encode(X, mean, W)`: coordinates along those directions, $(N, k)$
- `decode(Z, mean, W)`: back to the original space, $(N, \ax{C})$

`U, S, Vh = torch.linalg.svd(M, full_matrices=False)` returns the singular values in descending order and the directions as the **rows** of `Vh`.

--- goals
- Centre before you decompose
- Turn singular values into variance
- Pair an encoder with a decoder

--- starter
import torch

def fit(X, k):
    raise NotImplementedError

def encode(X, mean, W):
    raise NotImplementedError

def decode(Z, mean, W):
    raise NotImplementedError

--- solution
import torch

def fit(X, k):
    mean = X.mean(0)
    U, S, Vh = torch.linalg.svd(X - mean, full_matrices=False)
    var = S ** 2                                # proportional to the variance along each direction
    return mean, Vh[:k], var[:k] / var.sum()

def encode(X, mean, W):
    return (X - mean) @ W.T                     # (N, C) @ (C, k)

def decode(Z, mean, W):
    return Z @ W + mean                         # (N, k) @ (k, C)

--- tests
def cloud():
    t = torch.randn(400, 2) * torch.tensor([5., 1.])
    axes = torch.tensor([[.6, .8, 0.], [-.8, .6, 0.]])
    return t @ axes + torch.tensor([10., -4., 7.]) + .01 * torch.randn(400, 3)

def test_first_direction():
    mean, W, share = fit(cloud(), 2)
    shape(W, (2, 3), 'W')
    true((W[0] @ torch.tensor([.6, .8, 0.])).abs() > .99, 'The first direction does not follow the widest spread. Did you subtract the mean?', 'math')

def test_shapes():
    X = torch.randn(20, 5)
    mean, W, share = fit(X, 3)
    Z = encode(X, mean, W)
    shape(share, (3,), 'share')
    shape(Z, (20, 3), 'encode')
    shape(decode(Z, mean, W), (20, 5), 'decode')

def hidden_share():
    X = cloud()
    share = fit(X, 2)[2]
    v = torch.stack([(X - X.mean(0)) @ w for w in ref.fit(X, 2)[1]]).var(1, unbiased=False)
    close(share, v / X.var(0, unbiased=False).sum(), tol=1e-3, msg='share of the total variance')

def hidden_two_directions_suffice():
    X = cloud()
    mean, W, _ = fit(X, 2)
    back = decode(encode(X, mean, W), mean, W)
    close(back, X, tol=5e-3, msg='this cloud is flat, so 2 directions restore it')

def hidden_all_directions_are_exact():
    X = torch.randn(12, 4)
    mean, W, share = fit(X, 4)
    close(decode(encode(X, mean, W), mean, W), X, msg='with k = C nothing is lost')
    close(share.sum(), torch.tensor(1.), msg='all shares together')

--- hints
- SVD of `X - mean`, not of `X`. The first `k` rows of `Vh` are your `W`.
- The variance along direction $i$ is $\sigma_i^2 / N$. In a fraction the $N$ cancels.
- Encoding takes one dot product per direction. Decoding is a weighted sum of the directions, plus the mean.

--- why
The variance along a unit vector $v$ is

$$\frac{1}{N}\lVert Z v\rVert^2 = v^{\top}\!\left(\tfrac{1}{N} Z^{\top}Z\right) v$$

It is largest for the top eigenvector of the covariance matrix $\frac{1}{N}Z^{\top}Z$, which is the first right singular vector of $Z$. Its value there is $\sigma_1^2/N$.

--- walkthrough
Going through the SVD avoids forming $Z^{\top}Z$, which squares the condition number and loses half of the digits. `encode` and `decode` are linear layers with shared weights. A linear autoencoder trained by gradient descent finds the same space.

--- mistakes
- [math] Forgetting to centre. The first direction then points at the mean.
- [math] Using $\sigma_i$ instead of $\sigma_i^2$ for the share.
- [shape] Taking columns of `Vh`. The directions are its rows.

--- wrong math
import torch
def fit(X, k):
    mean = X.mean(0)
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    return mean, Vh[:k], S[:k] ** 2 / (S ** 2).sum()
def encode(X, mean, W): return (X - mean) @ W.T
def decode(Z, mean, W): return Z @ W + mean

--- wrong logic
import torch
def fit(X, k):
    mean = X.mean(0)
    U, S, Vh = torch.linalg.svd(X - mean, full_matrices=False)
    return mean, Vh[:k], S[:k] / S.sum()
def encode(X, mean, W): return (X - mean) @ W.T
def decode(Z, mean, W): return Z @ W + mean

=== problem low-rank-copy
title: The compressor that compresses nothing
node: rank.math
also: trade.py
stage: debug
load: 3/1
minutes: 10
tags: shape math index

--- brief
`compress(A, keep)` should replace an $(m, n)$ matrix by two thin factors `L` of shape $(m, r)$ and `R` of shape $(r, n)$, so that `L @ R` is close to `A`.

It chooses the **smallest** rank `r` that keeps at least the fraction `keep` of the energy. Energy is the sum of the *squares* of all entries, and it equals the sum of the squared singular values.

The function runs on square matrices and returns nonsense. There are three mistakes. Repair them.

--- goals
- Read the output of an SVD correctly
- Translate "keep 90%" into a rank

--- starter
import torch

def compress(A, keep):
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    share = S.cumsum(0) / S.sum()
    r = int((share < keep).sum())
    L = U[:, :r] * S[:r]
    R = Vh[:, :r].T
    return L, R

--- solution
import torch

def compress(A, keep):
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    share = (S ** 2).cumsum(0) / (S ** 2).sum()
    r = min(int((share < keep).sum()) + 1, len(S))
    L = U[:, :r] * S[:r]
    R = Vh[:r]
    return L, R

--- tests
def build(sizes, m, n):
    k = len(sizes)
    U, V = torch.linalg.qr(torch.randn(m, k))[0], torch.linalg.qr(torch.randn(n, k))[0]
    return U @ torch.diag(torch.tensor(sizes)) @ V.T

def test_exact_rank():
    A = build([5., 3.], 8, 6)
    L, R = compress(A, 0.9999)
    eq((tuple(L.shape), tuple(R.shape)), ((8, 2), (2, 6)), 'shapes of the factors for a rank 2 matrix')
    close(L @ R, A, tol=1e-3, msg='L @ R')

def test_smallest_rank():
    A = build([3., 1., 1.], 6, 6)            # energies 9, 1, 1: shares .82, .91, 1
    eq([compress(A, k)[0].shape[1] for k in (.8, .9, .95)], [1, 2, 3], 'ranks for keep = 0.8, 0.9, 0.95')

def hidden_energy_is_kept():
    A = torch.randn(20, 12)
    for keep in (.3, .6, .9):
        L, R = compress(A, keep)
        got = 1 - ((A - L @ R) ** 2).sum() / (A ** 2).sum()
        true(got >= keep - 1e-4, 'keep=%.1f, but only %.2f of the energy survived.' % (keep, got), 'math')

def hidden_keep_everything():
    A = torch.randn(5, 7)
    L, R = compress(A, 1.0)
    true(L.shape[1] <= 5, 'The rank is larger than the smaller side.', 'index')
    close(L @ R, A, tol=1e-3, msg='keep = 1.0')

--- hints
- Which axis of `Vh` counts the directions? The `h` says that it is already transposed.
- Read the brief again: energy is made of squares.
- If one direction is already enough, `share < keep` is never true and `r` becomes 0. Count the ones that are not enough, then add the one that is.

--- why
The rows of $V^{\top}$ are perpendicular and have length 1, and so are the columns of $U$. Therefore

$$\lVert A\rVert^2 = \sum_i \sigma_i^2, \qquad \lVert A - A_r\rVert^2 = \sum_{i>r}\sigma_i^2$$

No other matrix of rank $r$ comes closer (the Eckart-Young theorem).

--- walkthrough
`U[:, :r] * S[:r]` scales the columns, which equals `U[:, :r] @ torch.diag(S[:r])` without building the diagonal matrix. The rounding in `share` can leave the last entry just below 1, hence the `min`.

--- mistakes
- [index] `Vh[:, :r]` takes `r` input coordinates instead of `r` directions.
- [math] A cumulative sum of $\sigma$ instead of $\sigma^2$ overestimates the rank you need.
- [index] An off-by-one in the count, so that the energy stays below the target.

--- wrong math
import torch
def compress(A, keep):
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    share = (S ** 2).cumsum(0) / (S ** 2).sum()
    r = max(1, int((share < keep).sum()))
    return U[:, :r] * S[:r], Vh[:r]

--- wrong logic
import torch
def compress(A, keep):
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    share = S.cumsum(0) / S.sum()
    r = min(int((share < keep).sum()) + 1, len(S))
    return U[:, :r] * S[:r], Vh[:r]

=== problem merge-affine
title: A hundred linear layers are one
node: compose.math
also: mix.math
stage: component
load: 2/2
minutes: 10
tags: shape math

--- brief
A layer without a bend computes $f(x) = W x + b$. Show in code that depth adds nothing.

- `merge(first, second)`: each argument is a pair `(W, b)`. Return the pair `(W, b)` of the single layer that computes `second(first(x))`.
- `merge_all(layers)`: the same for a list of any length of at least 1. `layers[0]` is applied first.

`W` has shape (out, in), `b` has shape (out), and `x` is a single vector of shape (in).

--- goals
- Compose two functions algebraically
- Keep the order of matrix products straight

--- starter
import torch

def merge(first, second):
    W1, b1 = first
    W2, b2 = second
    raise NotImplementedError

def merge_all(layers):
    raise NotImplementedError

--- solution
import torch

def merge(first, second):
    W1, b1 = first
    W2, b2 = second
    return W2 @ W1, W2 @ b1 + b2

def merge_all(layers):
    out = layers[0]
    for layer in layers[1:]:
        out = merge(out, layer)
    return out

--- tests
def layer(n_out, n_in):
    return torch.randn(n_out, n_in), torch.randn(n_out)

def test_two_layers():
    f, g = layer(4, 3), layer(2, 4)
    W, b = merge(f, g)
    shape(W, (2, 3), 'W')
    x = torch.randn(3)
    close(W @ x + b, g[0] @ (f[0] @ x + f[1]) + g[1], msg='merged layer against second(first(x))')

def test_numbers():
    f = (torch.tensor([[2.]]), torch.tensor([1.]))
    g = (torch.tensor([[3.]]), torch.tensor([5.]))
    W, b = merge(f, g)
    close(torch.stack([W[0, 0], b[0]]), torch.tensor([6., 8.]), msg='3 * (2x + 1) + 5')

def hidden_square_layers():
    f, g = layer(3, 3), layer(3, 3)
    x = torch.randn(3)
    W, b = merge(f, g)
    close(W @ x + b, g[0] @ (f[0] @ x + f[1]) + g[1], msg='square layers hide a wrong order')

def hidden_deep():
    net = [layer(5, 5) for _ in range(6)]
    x = torch.randn(5)
    y = x
    for W, b in net:
        y = W @ y + b
    W, b = merge_all(net)
    close(W @ x + b, y, tol=1e-3, msg='six layers merged')

def hidden_single():
    f = layer(2, 3)
    W, b = merge_all([f])
    close(W, f[0], msg='a list with one layer')

--- hints
- Insert: $W_2 (W_1 x + b_1) + b_2$. Multiply out.
- The matrix applied **first** stands on the right, next to $x$.
- `merge_all` folds the list: merge the result so far with the next layer.

--- why
$$W_2(W_1 x + b_1) + b_2 = (W_2 W_1)\,x + (W_2 b_1 + b_2)$$

Function composition and matrix multiplication are the same thing written differently. That is the reason for the row-times-column rule.

--- walkthrough
The bias of the first layer goes through the second matrix, because the second layer cannot tell which part of its input was a bias. Merging is useful in practice: LoRA folds its correction into the weight, and batch normalisation is folded into the convolution before a model is shipped.

--- mistakes
- [shape] `W1 @ W2`. For square layers it runs and gives a different function.
- [math] Adding the biases, `b1 + b2`, without sending `b1` through `W2`.

--- further
- Put a ReLU between the layers. Find two inputs that prove that no single layer can replace the pair.

--- wrong logic
import torch
def merge(first, second):
    return first[0] @ second[0] if first[0].shape == second[0].shape else second[0] @ first[0], second[0] @ first[1] + second[1]
def merge_all(layers):
    out = layers[0]
    for l in layers[1:]:
        out = merge(out, l)
    return out

=== problem slopes-by-hand
title: Six slopes worth knowing
node: slope.math
also: compose.math
stage: complete
load: 2/1
minutes: 9
tags: math sign

--- brief
Write the derivative of each function. The first is done. `x` is a tensor of any shape, and each function works entry by entry. Do not use autograd.

- `square`: $x^2$
- `sigmoid`: $\frac{1}{1 + e^{-x}}$
- `tanh`: $\tanh x$
- `softplus`: $\log(1 + e^{x})$
- `bell`: $e^{-x^2}$
- `relu`: $\max(0, x)$. At exactly 0, return 0.

The tests compare your answer with a two-sided nudge.

--- goals
- Apply the chain rule to one-variable functions
- Reuse the output of a function in its slope

--- starter
import torch

def d_square(x):
    return 2 * x

def d_sigmoid(x):
    s = torch.sigmoid(x)
    return s

def d_tanh(x):
    return x

def d_softplus(x):
    return x

def d_bell(x):
    return torch.exp(-x ** 2)

def d_relu(x):
    return x

--- solution
import torch

def d_square(x):
    return 2 * x

def d_sigmoid(x):
    s = torch.sigmoid(x)
    return s * (1 - s)

def d_tanh(x):
    return 1 - torch.tanh(x) ** 2

def d_softplus(x):
    return torch.sigmoid(x)

def d_bell(x):
    return -2 * x * torch.exp(-x ** 2)

def d_relu(x):
    return (x > 0).to(x.dtype)

--- tests
def nudge(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

def points():
    return torch.tensor([-3., -1.2, -.3, .4, 1., 2.5], dtype=torch.float64)

def test_square_and_sigmoid():
    x = points()
    close(d_square(x), nudge(lambda t: t ** 2, x), msg='square')
    close(d_sigmoid(x), nudge(torch.sigmoid, x), msg='sigmoid')

def test_tanh():
    close(d_tanh(points()), nudge(torch.tanh, points()), msg='tanh')

def test_softplus():
    close(d_softplus(points()), nudge(lambda t: torch.log(1 + torch.exp(t)), points()), msg='softplus')

def hidden_bell():
    close(d_bell(points()), nudge(lambda t: torch.exp(-t ** 2), points()), msg='bell')

def hidden_relu():
    close(d_relu(torch.tensor([-2., 0., 3.])), torch.tensor([0., 0., 1.]), msg='relu at -2, 0 and 3')

def hidden_far_out():
    x = torch.tensor([-200., 200.])
    close(d_softplus(x), torch.tensor([0., 1.]), msg='softplus far from zero')

--- hints
- `sigmoid`: the slope is $\sigma(1 - \sigma)$, and you already have $\sigma$ in `s`.
- `bell` is $e^u$ with $u = -x^2$. The slope is $e^u$ times the slope of $u$.
- `softplus` is $\log u$ with $u = 1 + e^x$. The slope is $\frac{e^x}{1 + e^x}$. You know that function.

--- why
For softplus:

$$\frac{d}{dx}\log(1 + e^x) = \frac{e^x}{1+e^x} = \frac{1}{1 + e^{-x}} = \sigma(x)$$

So softplus is a smooth ReLU, and its slope is a smooth step from 0 to 1. The losses for classification are built from this pair.

--- walkthrough
Two of the slopes reuse the output of the function. During backpropagation the output is stored anyway, so these slopes cost one or two multiplications. ReLU has no slope at exactly 0. Every library just picks a value, usually 0.

--- mistakes
- [sign] Losing the minus from $-x^2$ in `bell`.
- [math] Writing `s * (1 - x)` for the sigmoid.
- [numerics] Computing softplus' slope as `exp(x) / (1 + exp(x))`, which is `inf / inf` for large `x`.

--- wrong sign
import torch
def d_square(x): return 2 * x
def d_sigmoid(x): return torch.sigmoid(x) * (1 - torch.sigmoid(x))
def d_tanh(x): return 1 - torch.tanh(x) ** 2
def d_softplus(x): return torch.sigmoid(x)
def d_bell(x): return 2 * x * torch.exp(-x ** 2)
def d_relu(x): return (x > 0).float()

--- wrong numerics
import torch
def d_square(x): return 2 * x
def d_sigmoid(x): return torch.sigmoid(x) * (1 - torch.sigmoid(x))
def d_tanh(x): return 1 - torch.tanh(x) ** 2
def d_softplus(x): return x.exp() / (1 + x.exp())
def d_bell(x): return -2 * x * torch.exp(-x ** 2)
def d_relu(x): return (x > 0).float()

=== problem numerical-gradient
title: A gradient for any function, no calculus
node: slope.math
also: measure.py digits.py
stage: scratch
load: 3/2
minutes: 13
tags: index view numerics

--- brief
Write `numerical_grad(f, x, h=1e-5)`. `f` takes a tensor and returns a single number (a tensor with no axes). `x` is a `float64` tensor of **any** shape.

Return a tensor with the shape of `x`. Each entry holds the slope of `f` when only that entry is nudged, measured with a step to both sides:

$$\frac{f(x + h\,e_i) - f(x - h\,e_i)}{2h}$$

$e_i$ is 1 at entry $i$ and 0 elsewhere. The caller's `x` must be unchanged afterwards, and `x` may be a transposed view. Do not use autograd.

A loop over the entries is fine here. That this is slow is the point.

--- goals
- Build the tool that checks every gradient you derive
- Visit all entries of a tensor of unknown shape

--- starter
import torch

def numerical_grad(f, x, h=1e-5):
    raise NotImplementedError

--- solution
import torch

def numerical_grad(f, x, h=1e-5):
    grad = torch.zeros(x.numel(), dtype=x.dtype)
    flat = x.detach().reshape(-1).clone()
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + h
        up = f(flat.view(x.shape))
        up = up.item()
        flat[i] = old - h
        down = f(flat.view(x.shape)).item()
        flat[i] = old
        grad[i] = (up - down) / (2 * h)
    return grad.view(x.shape)

--- tests
D = torch.float64

def test_sum_of_squares():
    x = torch.tensor([1., -2., 3.], dtype=D)
    close(numerical_grad(lambda t: (t ** 2).sum(), x), 2 * x, msg='gradient of the sum of squares')

def test_matrix_input():
    A = torch.randn(3, 4, dtype=D)
    W = torch.randn(3, 4, dtype=D)
    close(numerical_grad(lambda t: (A * t).sum(), W), A, msg='gradient of sum(A * W) with respect to W')

def hidden_against_autograd():
    x = torch.randn(2, 3, 2, dtype=D)
    f = lambda t: (t.tanh().sum(1) ** 2).prod(1).sum()
    y = x.clone().requires_grad_(True)
    f(y).backward()
    close(numerical_grad(f, x), y.grad, tol=1e-6, msg='a tangled function')

def hidden_input_unchanged():
    x = torch.randn(4, dtype=D)
    before = x.clone()
    numerical_grad(lambda t: t.exp().sum(), x)
    true(torch.equal(x, before), 'Your function left x changed. Work on a copy.', 'view')

def hidden_transposed_view():
    base = torch.randn(3, 2, dtype=D)
    x = base.T
    c = torch.arange(6., dtype=D).view(2, 3)
    close(numerical_grad(lambda t: (c * t ** 2).sum(), x), 2 * c * x, msg='x is a transposed view')

--- hints
- Work on a flat copy: `flat = x.reshape(-1).clone()`. Give `f` the view `flat.view(x.shape)`.
- For each `i`: remember the old value, step up, evaluate, step down, evaluate, restore.
- Take `.item()` of each result at once. Otherwise a function that returns a view of its input may change behind your back.

--- why
Expand both sides: $f(x \pm h) = f \pm h f' + \frac{h^2}{2} f'' \pm \frac{h^3}{6} f'''$. Subtracting cancels $f$ and the curvature, so the error is about $\frac{h^2}{6}f'''$ instead of $\frac{h}{2}f''$.

Rounding adds roughly $\varepsilon / h$. In `float64` the two balance near $h = 10^{-5}$.

--- walkthrough
A tensor with $n$ entries needs $2n$ evaluations. For a model with a billion weights that is two billion forward passes per step. Backpropagation gets the same numbers for the price of about two or three. Keep this function for tests on small inputs.

--- mistakes
- [view] `flat = x.reshape(-1)` without `clone` shares memory with the caller.
- [index] Not restoring an entry before moving on, so that nudges pile up.
- [numerics] Using `float32`. With 7 digits, a small `h` leaves only noise.

--- wrong view
import torch
def numerical_grad(f, x, h=1e-5):
    g = torch.zeros(x.numel(), dtype=x.dtype)
    flat = x.reshape(-1)
    for i in range(flat.numel()):
        flat[i] += h
        up = f(flat.view(x.shape)).item()
        flat[i] -= 2 * h
        g[i] = (up - f(flat.view(x.shape)).item()) / (2 * h)
    return g.view(x.shape)

=== problem checker-cries-wolf
title: The gradient checker that cries wolf
node: slope.math
also: digits.math measure.py
stage: debug
load: 3/2
minutes: 13
tags: numerics math

--- brief
`grad_error(f, grad, x)` compares a gradient that somebody derived by hand with a numerical one, and returns one float: how wrong it is. Close to 0 means correct.

The current version is useless. It reports large errors for correct gradients of large functions, and it waves through a gradient that is twice too large if the numbers are small.

Repair it:

- compute in `float64`, even if `x` arrives as `float32`
- step to both sides, with a sensible `h`
- return the **relative** error $\frac{\lVert n - g\rVert}{\max(\lVert n\rVert + \lVert g\rVert,\ 10^{-12})}$, where $n$ is the numerical gradient and $g$ is `grad`

`f` returns a tensor with no axes. `x` and `grad` have the same shape.

--- goals
- Choose precision and step size with a reason
- Judge an error in relation to the size of the thing

--- starter
import torch

def grad_error(f, grad, x):
    h = 1e-9
    n = torch.zeros(x.numel())
    base = f(x)
    for i in range(x.numel()):
        e = torch.zeros(x.numel())
        e[i] = h
        n[i] = (f(x + e.view(x.shape)) - base) / h
    return (n.view(x.shape) - grad).abs().max().item()

--- solution
import torch

def grad_error(f, grad, x):
    h = 1e-5
    x, grad = x.detach().double(), grad.detach().double()
    n = torch.zeros(x.numel(), dtype=torch.float64)
    for i in range(x.numel()):
        e = torch.zeros(x.numel(), dtype=torch.float64)
        e[i] = h
        e = e.view(x.shape)
        n[i] = (f(x + e) - f(x - e)) / (2 * h)
    n = n.view(x.shape)
    return ((n - grad).norm() / (n.norm() + grad.norm()).clamp_min(1e-12)).item()

--- tests
def test_correct_gradient():
    x = torch.randn(5)
    err = grad_error(lambda t: (t ** 3).sum(), 3 * x ** 2, x)
    true(err < 1e-5, 'A correct gradient gets the error %.1e. Is there any float32 left, or is h too small?' % err, 'numerics')

def test_wrong_gradient():
    x = torch.randn(5)
    err = grad_error(lambda t: (t ** 3).sum(), 3.1 * x ** 2, x)
    true(err > 1e-2, 'A gradient that is 3%% off gets the error %.1e.' % err, 'math')

def hidden_large_values():
    x = torch.randn(4, 3)
    err = grad_error(lambda t: 1e6 * (t ** 2).sum(), 2e6 * x, x)
    true(err < 1e-5, 'Correct, only large. The error should be relative, and it is %.1e.' % err, 'math')

def hidden_small_values():
    x = torch.randn(6)
    err = grad_error(lambda t: 1e-7 * (t ** 2).sum(), 4e-7 * x, x)
    true(err > 0.1, 'This gradient is twice too large. Small numbers hid it: the error is %.1e.' % err, 'math')

def hidden_zero_gradient():
    x = torch.ones(3)
    err = grad_error(lambda t: (0 * t).sum(), torch.zeros(3), x)
    true(err == 0, 'Both gradients are 0, so the error is 0 and not %r.' % err, 'numerics')

--- hints
- In `float32`, `x + 1e-9` is just `x` for any `x` near 1. The nudge never happens.
- Convert first: `x = x.double()`. Create the nudge in `float64` too.
- Divide the distance of the two gradients by the sum of their lengths, and guard against 0 with `clamp_min(1e-12)`.

--- why
An absolute error of 0.01 is excellent for a gradient of size $10^6$ and hopeless for one of size $10^{-3}$. The relative form lies between 0 and 1 for every scale. A gradient twice too large always gives $\frac{1}{3}$.

--- walkthrough
As a rule of thumb in `float64`: below $10^{-7}$ is right, above $10^{-3}$ is wrong. In between, suspect a kink such as ReLU at 0, where the two sides have different slopes.

--- mistakes
- [numerics] Making `h` ever smaller to be more accurate. Below about $10^{-6}$ rounding wins.
- [math] Dividing by the numerical gradient only. If it is 0, you get `nan`.

--- faster
`torch.autograd.gradcheck` does this for functions written in PyTorch, and also expects `float64`.

--- wrong math
import torch
def grad_error(f, grad, x):
    x, grad = x.double(), grad.double()
    n = torch.zeros(x.numel(), dtype=torch.float64)
    for i in range(x.numel()):
        e = torch.zeros(x.numel(), dtype=torch.float64)
        e[i] = 1e-5
        e = e.view(x.shape)
        n[i] = (f(x + e) - f(x - e)) / 2e-5
    return (n.view(x.shape) - grad).abs().max().item()

=== problem one-neuron-backwards
title: Send the error through one neuron
node: chain.math
also: slope.math mix.math
stage: component
load: 3/2
minutes: 14
tags: grad math shape

--- brief
One neuron, a whole batch, no autograd.

$$z = Xw + b, \quad p = \sigma(z), \quad L = \frac{1}{B}\sum_n (p_n - y_n)^2$$

`X` is $(\ax{B}, \ax{C})$, `w` is $(\ax{C})$, `b` is a number (a tensor with no axes), and `y` is $(\ax{B})$.

`loss_and_grads(X, y, w, b)` returns `(L, dw, db)`. `dw` has the shape of `w`, `db` the shape of `b`.

Work backwards and name each step: first $\partial L/\partial p$, then $\partial L/\partial z$, then the two you need.

--- goals
- Carry a gradient backwards through three steps
- See why a weight collects blame from every example

--- starter
import torch

def loss_and_grads(X, y, w, b):
    z = X @ w + b
    p = torch.sigmoid(z)
    L = ((p - y) ** 2).mean()
    # now backwards: dp, dz, dw, db
    raise NotImplementedError

--- solution
import torch

def loss_and_grads(X, y, w, b):
    z = X @ w + b                          # (B,)
    p = torch.sigmoid(z)
    L = ((p - y) ** 2).mean()
    dp = 2 * (p - y) / len(y)              # (B,)
    dz = dp * p * (1 - p)                  # (B,)
    dw = X.T @ dz                          # (C, B) @ (B,)
    db = dz.sum()
    return L, dw, db

--- tests
def case(B, C):
    return torch.randn(B, C), torch.randint(2, (B,)).float(), torch.randn(C), torch.randn(())

def by_autograd(X, y, w, b):
    w, b = w.clone().requires_grad_(), b.clone().requires_grad_()
    L = ((torch.sigmoid(X @ w + b) - y) ** 2).mean()
    L.backward()
    return L, w.grad, b.grad

def test_one_example():
    a = case(1, 3)
    L, dw, db = loss_and_grads(*a)
    want = by_autograd(*a)
    close(L, want[0], msg='L')
    close(dw, want[1], msg='dw')
    close(db, want[2], msg='db')

def test_batch():
    a = case(8, 3)
    _, dw, db = loss_and_grads(*a)
    want = by_autograd(*a)
    close(dw, want[1], msg='dw')
    close(db, want[2], msg='db')

def hidden_no_autograd():
    X, y, w, b = case(4, 2)
    w.requires_grad_()
    with torch.no_grad():
        L, dw, db = loss_and_grads(X, y, w, b)
    close(dw, by_autograd(X, y, w.detach(), b)[1], msg='dw under no_grad')

def hidden_perfect_prediction():
    X, w, b = torch.randn(5, 2), torch.randn(2), torch.randn(())
    L, dw, db = loss_and_grads(X, torch.sigmoid(X @ w + b), w, b)
    close(dw, torch.zeros(2), msg='no error means no gradient')

--- hints
- The mean contains a factor $\frac1B$. It belongs in the very first step: `dp = 2 * (p - y) / len(y)`.
- The slope of the sigmoid is `p * (1 - p)`, entry by entry.
- $w_c$ touches every example through $X_{nc}$. Add up `dz[n] * X[n, c]` over `n`. That is `X.T @ dz`.

--- why
$$\frac{\partial L}{\partial w_c} = \sum_n \frac{\partial L}{\partial z_n}\,X_{nc}$$

There is one path from $w_c$ to the loss for each example, and paths add up. The bias has the input 1 on every path, so its gradient is a plain sum.

--- walkthrough
Each backward line mirrors one forward line and reuses a stored value: `p` for the sigmoid and `X` for the product. If a prediction is wrong and extreme, `p * (1 - p)` is almost 0 and nothing is learned. This is why classifiers use cross-entropy, where that factor cancels.

--- mistakes
- [math] Losing the $\frac1B$ of the mean. The gradient is then $B$ times too large.
- [grad] Leaving out `p * (1 - p)`.
- [shape] `X @ dz` instead of `X.T @ dz`.

--- wrong math
import torch
def loss_and_grads(X, y, w, b):
    p = torch.sigmoid(X @ w + b)
    dz = 2 * (p - y) * p * (1 - p)
    return ((p - y) ** 2).mean(), X.T @ dz, dz.sum()

--- wrong logic
import torch
def loss_and_grads(X, y, w, b):
    p = torch.sigmoid(X @ w + b)
    dz = 2 * (p - y) / len(y)
    return ((p - y) ** 2).mean(), X.T @ dz, dz.sum()

=== problem vjp-and-jvp
title: Both directions through a network, without a Jacobian
node: chain.math
also: slope.math mix.math trade.py
stage: scratch
load: 4/3
minutes: 20
tags: grad shape perf

--- brief
The function is $f(x) = W_2 \tanh(W_1 x + b)$ for one vector $x$ of shape $(\ax{C})$. `W1` is $(H, \ax{C})$, `b` is $(H)$, `W2` is $(\ax{V}, H)$. Write

- `jvp(x, u, W1, b, W2)`: a nudge `u` of shape $(\ax{C})$ enters. Return $J u$, shape $(\ax{V})$: how the output starts to move.
- `vjp(x, v, W1, b, W2)`: blame `v` of shape $(\ax{V})$ arrives at the output. Return $v^{\top} J$, shape $(\ax{C})$: the blame of each input.
- `jacobian(x, W1, b, W2)`: the full $(\ax{V}, \ax{C})$ table, built **only** from calls to `vjp` or `jvp`.

No autograd. In the first two, only matrix-vector products and entrywise operations: no matrix times matrix, no `torch.diag`.

--- goals
- Push slopes forward and pull blame backward
- Choose the cheaper direction for a full Jacobian

--- starter
import torch

def jvp(x, u, W1, b, W2):
    raise NotImplementedError

def vjp(x, v, W1, b, W2):
    raise NotImplementedError

def jacobian(x, W1, b, W2):
    raise NotImplementedError

--- solution
import torch

def jvp(x, u, W1, b, W2):
    a = torch.tanh(W1 @ x + b)
    dz = W1 @ u                       # (H,)
    da = (1 - a ** 2) * dz
    return W2 @ da                    # (V,)

def vjp(x, v, W1, b, W2):
    a = torch.tanh(W1 @ x + b)
    ga = W2.T @ v                     # (H,)
    gz = (1 - a ** 2) * ga
    return W1.T @ gz                  # (C,)

def jacobian(x, W1, b, W2):
    V, C = W2.shape[0], W1.shape[1]
    if V <= C:                        # one row per output
        return torch.stack([vjp(x, e, W1, b, W2) for e in torch.eye(V, dtype=x.dtype)])
    return torch.stack([jvp(x, e, W1, b, W2) for e in torch.eye(C, dtype=x.dtype)], dim=1)

--- tests
def net(C, H, V):
    return torch.randn(C), (torch.randn(H, C), torch.randn(H), torch.randn(V, H))

def true_jac(x, p):
    f = lambda t: p[2] @ torch.tanh(p[0] @ t + p[1])
    return torch.autograd.functional.jacobian(f, x)

def test_jvp():
    x, p = net(4, 6, 3)
    u = torch.randn(4)
    close(jvp(x, u, *p), true_jac(x, p) @ u, msg='J u')

def test_vjp():
    x, p = net(4, 6, 3)
    v = torch.randn(3)
    close(vjp(x, v, *p), v @ true_jac(x, p), msg='v J')

def hidden_square():
    x, p = net(5, 5, 5)
    u, v = torch.randn(5), torch.randn(5)
    close(vjp(x, v, *p), v @ true_jac(x, p), msg='v J with square matrices')
    close(v @ jvp(x, u, *p), vjp(x, v, *p) @ u, msg='v (J u) must equal (v J) u')

def hidden_jacobian():
    for sizes in ((4, 6, 3), (2, 5, 7)):
        x, p = net(*sizes)
        close(jacobian(x, *p), true_jac(x, p), msg='the full Jacobian for C, H, V = %s' % (sizes,))

def hidden_only_vectors():
    x, p = net(6, 7, 5)
    for name, f in (('jvp', lambda: jvp(x, torch.randn(6), *p)), ('vjp', lambda: vjp(x, torch.randn(5), *p))):
        with torch.autograd.profiler.profile() as prof:
            f()
        names = {e.name for e in prof.function_events}
        true('aten::mm' not in names and 'aten::diag' not in names, '%s multiplies two matrices or builds a diagonal one. Keep to vectors.' % name, 'perf')

--- hints
- Forward: the nudge passes the same stations as the input. After $W_1$ it is `W1 @ u`, after tanh it is multiplied by `1 - a**2`, and then comes `W2`.
- Backward: the same three stations in reverse, with the transposed matrices.
- The product of the row vector $e_i$ with $J$ is row $i$ of $J$. So one `vjp` with a unit vector yields one row.

--- why
$$J = W_2\, D\, W_1, \qquad D = \mathrm{diag}(1 - a^2)$$

$Ju$ is evaluated from the right, $v^{\top}J$ from the left. Both use only vectors. The full table costs $V$ backward or $C$ forward passes, so take the smaller number. With a scalar loss $V = 1$, and a single backward pass gives the complete gradient.

--- walkthrough
The test $v\cdot(Ju) = (v^{\top}J)\cdot u$ needs no reference solution at all. It is the best way to check a hand-written backward pass. The entrywise factor `(1 - a ** 2)` appears unchanged in both directions, because a diagonal matrix is its own transpose.

--- mistakes
- [grad] Using `W1` and `W2` without transposing them in `vjp`. Square matrices hide it.
- [perf] Building `W2 @ torch.diag(1 - a**2) @ W1` first.

--- further
- The product of the Hessian with a vector is a JVP of the gradient. Combine it with power iteration and you get the largest curvature of a network.

--- wrong perf
import torch
def J(x, W1, b, W2):
    return W2 @ torch.diag(1 - torch.tanh(W1 @ x + b) ** 2) @ W1
def jvp(x, u, W1, b, W2): return J(x, W1, b, W2) @ u
def vjp(x, v, W1, b, W2): return v @ J(x, W1, b, W2)
def jacobian(x, W1, b, W2): return J(x, W1, b, W2)

=== problem lost-on-the-way-down
title: Lost on the way down
node: descend.math
also: slope.math
stage: debug
load: 2/2
minutes: 9
tags: sign logic

--- brief
`descend(dx, dy, x, y, lr, steps)` should run gradient descent on a function of two numbers. `dx(x, y)` and `dy(x, y)` return the two partial slopes. The result is the list of points visited, **including the start**, so it has `steps + 1` entries.

It is plain Python and contains three mistakes. One sends it uphill. One leaves out a point. The third is subtle: both slopes must be measured at the *same* point before anything moves.

--- goals
- Write the update rule with the right sign
- Update all parameters at once

--- starter
def descend(dx, dy, x, y, lr, steps):
    path = []
    for _ in range(steps):
        x = x + lr * dx(x, y)
        y = y + lr * dy(x, y)
        path.append((x, y))
    return path

--- solution
def descend(dx, dy, x, y, lr, steps):
    path = [(x, y)]
    for _ in range(steps):
        gx, gy = dx(x, y), dy(x, y)      # both at the current point
        x, y = x - lr * gx, y - lr * gy
        path.append((x, y))
    return path

--- tests
def test_goes_down():
    path = descend(lambda x, y: 2 * x, lambda x, y: 2 * y, 3., -4., 0.1, 50)
    true(abs(path[-1][0]) < 1e-3 and abs(path[-1][1]) < 1e-3, 'After 50 steps on x^2 + y^2 you are at (%.3g, %.3g), not near (0, 0). Check the sign of the step.' % path[-1], 'sign')

def test_starts_at_the_start():
    path = descend(lambda x, y: 2 * x, lambda x, y: 2 * y, 3., -4., 0.1, 5)
    eq(len(path), 6, 'number of points for 5 steps')
    eq(path[0], (3., -4.), 'the first point')

def hidden_same_point_for_both():
    # f = x * y has the slopes (y, x)
    path = descend(lambda x, y: y, lambda x, y: x, 1., 2., 0.5, 1)
    eq(path[1], (0., 1.5), 'one step on x * y from (1, 2). Both slopes belong to the point (1, 2)')

def hidden_narrow_valley():
    path = descend(lambda x, y: 10 * x, lambda x, y: y, 1., 1., 0.15, 3)
    close(path[3][0], -0.125, msg='three steps in the steep direction')

--- hints
- Downhill is against the slope: `x - lr * slope`.
- After `x = x - ...`, the next line already sees the new `x`. Compute both slopes first.
- `path = [(x, y)]` before the loop records the start.

--- why
$$(x, y) \leftarrow (x, y) - \eta\,\nabla f(x, y)$$

The gradient is one vector at one point. Moving in $x$ first and then measuring in $y$ is a different algorithm (coordinate descent). It may work, but it is not what the formula says, and it changes the size of the stable steps.

--- walkthrough
PyTorch separates the two moments for you: `loss.backward()` measures all slopes, and `optimizer.step()` moves everything. This is also why GAN training needs care: two networks move in turns, and the order matters.

--- mistakes
- [sign] Adding the slope climbs the hill.
- [logic] Using the new `x` in the slope for `y`.

--- wrong logic
def descend(dx, dy, x, y, lr, steps):
    path = [(x, y)]
    for _ in range(steps):
        x = x - lr * dx(x, y)
        y = y - lr * dy(x, y)
        path.append((x, y))
    return path

=== problem largest-stable-step
title: How big a step can you take?
node: descend.math
also: rank.math
stage: component
load: 3/2
minutes: 13
tags: math

--- brief
The loss is $L(x) = \frac12 x^{\top}H x$ with a symmetric matrix `H` whose eigenvalues are all positive. Its gradient is $H x$. `rates(H)` returns three floats:

- `limit`: gradient descent converges for every step size below this value and diverges above it
- `best`: the step size with the fastest guaranteed progress
- `shrink`: with `best`, the factor by which the distance to the minimum shrinks per step in the worst case

`torch.linalg.eigvalsh(H)` gives the eigenvalues in ascending order.

For `best`: in a direction with curvature $\lambda$, one step multiplies the distance by $|1 - \eta\lambda|$. The worst case is the largest or the smallest $\lambda$. The best $\eta$ makes these two equally bad.

--- goals
- Read curvature from eigenvalues
- Derive the best step from the two extremes

--- starter
import torch

def rates(H):
    lam = torch.linalg.eigvalsh(H)
    raise NotImplementedError

--- solution
import torch

def rates(H):
    lam = torch.linalg.eigvalsh(H)
    lo, hi = lam[0].item(), lam[-1].item()
    limit = 2 / hi
    best = 2 / (hi + lo)
    shrink = (hi - lo) / (hi + lo)
    return limit, best, shrink

--- tests
def bowl(lams):
    Q = torch.linalg.qr(torch.randn(len(lams), len(lams), dtype=torch.float64))[0]
    return Q @ torch.diag(torch.tensor(lams, dtype=torch.float64)) @ Q.T, Q

def run(H, lr, steps=400):
    x = torch.ones(len(H), dtype=H.dtype)
    for _ in range(steps):
        x = x - lr * H @ x
    return x.norm().item()

def test_one_number():
    a = rates(torch.tensor([[4.]]))
    close(torch.tensor(a), torch.tensor([.5, .25, 0.]), msg='rates([[4.]])')

def test_limit_is_the_edge():
    H, _ = bowl([1., 4., 20.])
    limit = rates(H)[0]
    true(run(H, 0.98 * limit) < 1, 'Just below your limit it still diverges.', 'math')
    true(run(H, 1.02 * limit) > 100, 'Above your limit it still converges, so the limit is too low.', 'math')

def hidden_best():
    H, _ = bowl([1., 4., 9.])
    limit, best, shrink = rates(H)
    close(best, 0.2, msg='best for curvatures 1 to 9')
    close(shrink, 0.8, msg='shrink for curvatures 1 to 9')

def hidden_shrink_matches_reality():
    H, Q = bowl([2., 3., 10.])
    _, best, shrink = rates(H)
    x = Q[:, 0] + Q[:, 2]
    y = x - best * H @ x
    close((y.norm() / x.norm()).item(), shrink, msg='measured shrinkage in one step')

--- hints
- Convergence needs $|1 - \eta\lambda| < 1$ for every $\lambda$. Which $\lambda$ breaks first?
- Set $1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1$ and solve for $\eta$.
- Insert that $\eta$ into $1 - \eta\lambda_{\min}$ to get `shrink`.

--- why
$$\eta^{*} = \frac{2}{\lambda_{\max} + \lambda_{\min}}, \qquad \rho = \frac{\kappa - 1}{\kappa + 1}, \quad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}}$$

For $\kappa = 100$, $\rho \approx 0.98$: a hundred steps bring you 7 times closer. Only the ratio matters, not the absolute curvature.

--- walkthrough
`best` lies close to `limit` when the valley is narrow. In practice you do not know $H$, so you raise the learning rate until training becomes unstable and then step back a little. Normalising inputs and activations helps because it lowers $\kappa$.

--- mistakes
- [math] `1 / hi` as the limit. That is a safe step, not the edge.
- [math] Averaging the eigenvalues instead of using the two extremes.

--- further
- Momentum turns $\kappa$ into $\sqrt{\kappa}$ in the formula for $\rho$. How many steps does that save for $\kappa = 10\,000$?

--- wrong math
import torch
def rates(H):
    lam = torch.linalg.eigvalsh(H)
    lo, hi = lam[0].item(), lam[-1].item()
    return 1 / hi, 2 / (hi + lo), (hi - lo) / (hi + lo)

=== problem fit-raw-features
title: Fit a line to data nobody cleaned
node: descend.math
also: chain.math mix.py
stage: combine
load: 4/3
minutes: 22
tags: math grad numerics

--- brief
Fit $\hat y = Xw + b$ by gradient descent on the mean squared error, with your own gradients. `X` is $(N, \ax{C})$, `y` is $(N)$.

The catch: one column is of size 1000, another of size 0.01. On the raw data no step size works for both. So `fit(X, y, steps=500)` should

- standardise the columns
- choose the step size from the curvature of the problem, not by guessing
- run gradient descent from zero
- translate the result back, and return `(w, b)` that work on the **raw** `X`

Allowed: `torch.linalg.eigvalsh`. Not allowed: autograd, `torch.optim`, `lstsq`, `solve`, `pinv`.

--- goals
- Combine standardising, a hand-made gradient and a stable step
- Undo a change of variables

--- starter
import torch

def fit(X, y, steps=500):
    raise NotImplementedError

--- solution
import torch

def fit(X, y, steps=500):
    N, C = X.shape
    mean, std = X.mean(0), X.std(0, unbiased=False).clamp_min(1e-12)
    Z = (X - mean) / std
    H = 2 * Z.T @ Z / N                          # curvature of the mean squared error
    lam = torch.linalg.eigvalsh(H)
    lr = 2 / (max(lam[-1].item(), 2.) + max(lam[0].item(), 0.))    # the bias has curvature 2
    w, b = torch.zeros(C, dtype=X.dtype), torch.zeros((), dtype=X.dtype)
    for _ in range(steps):
        r = Z @ w + b - y                        # (N,)
        w = w - lr * 2 * Z.T @ r / N
        b = b - lr * 2 * r.mean()
    w_raw = w / std
    return w_raw, b - (w_raw * mean).sum()

--- tests
def data(N=200, seed_noise=0.):
    X = torch.randn(N, 3) * torch.tensor([1000., 1., .01]) + torch.tensor([5000., 0., 3.])
    w, b = torch.tensor([.002, -1., 50.]), torch.tensor(7.)
    return X, X @ w + b + seed_noise * torch.randn(N), w, b

def test_predicts():
    X, y, _, _ = data()
    w, b = fit(X, y)
    shape(w, (3,), 'w')
    err = ((X @ w + b - y) ** 2).mean().sqrt().item()
    true(err < 1e-2 * y.std().item(), 'On the raw X the typical error is %.3g, but y itself varies by %.3g. Did you translate w and b back?' % (err, y.std().item()), 'math')

def test_recovers_the_weights():
    X, y, w, _ = data()
    got = fit(X, y)[0]
    close(got / w, torch.ones(3), tol=1e-2, msg='your w divided by the true w')

def hidden_correlated_columns():
    X = torch.randn(300, 2)
    X[:, 1] = X[:, 0] * .9 + X[:, 1] * .3
    y = X @ torch.tensor([1., 2.]) - 1
    w, b = fit(X, y)
    true(torch.isfinite(w).all(), 'Training diverged. Correlated columns raise the curvature, so a fixed step is not safe.', 'numerics')
    close(w, torch.tensor([1., 2.]), tol=1e-2, msg='w')

def hidden_noise():
    X, y, _, _ = data(400, seed_noise=.5)
    w, b = fit(X, y)
    r = X @ w + b - y
    true(r.mean().abs() < 1e-2, 'At the minimum the errors average to 0. Yours average to %.3g.' % r.mean().item(), 'math')

def hidden_input_unchanged():
    X, y, _, _ = data(50)
    before = X.clone()
    fit(X, y, steps=3)
    true(torch.equal(X, before), 'fit changed X.', 'view')

--- hints
- With $r = Zw + b - y$, the gradients are $\frac{2}{N}Z^{\top}r$ and $\frac{2}{N}\sum r$.
- The curvature in $w$ is $H = \frac{2}{N}Z^{\top}Z$. For the bias it is 2. Use the largest of all.
- Translate back: $w\cdot\frac{x - \mu}{s} + b = \frac{w}{s}\cdot x + \left(b - \frac{w}{s}\cdot\mu\right)$.

--- why
For the raw data the curvature along a column grows with the square of its scale. Columns of size 1000 and 0.01 give a condition number near $(10^5)^2 = 10^{10}$. After standardising, every diagonal entry of $H$ is exactly 2, and only the correlations between columns remain.

--- walkthrough
Because the columns of `Z` have mean 0, the bias and the weights do not influence each other. That is why the curvature splits into $H$ and the single number 2. The minimum is the same as before, since standardising only renames the coordinates.

--- mistakes
- [math] Returning the weights for the standardised data.
- [math] Dividing `w` by `std` but forgetting to correct `b`.
- [numerics] A fixed step of 0.5. It works until two columns are correlated.

--- faster
A least-squares problem has the direct solution `torch.linalg.lstsq` in current versions. Gradient descent is worth it when the data does not fit in memory, or when the model is not linear.

--- wrong math
import torch
def fit(X, y, steps=500):
    N, C = X.shape
    mean, std = X.mean(0), X.std(0, unbiased=False)
    Z = (X - mean) / std
    w, b = torch.zeros(C), torch.zeros(())
    for _ in range(steps):
        r = Z @ w + b - y
        w, b = w - .4 * Z.T @ r / N, b - .4 * r.mean()
    return w, b

=== problem corrected-average
title: A running average that starts honest
node: average.math
also: compose.py
stage: component
load: 2/2
minutes: 10
tags: math view

--- brief
Write a class `Average(beta)` that keeps an exponential moving average of tensors.

- `update(x)` takes a new tensor and returns the **corrected** average as a new tensor
- the uncorrected state follows $m \leftarrow \beta m + (1 - \beta)x$ and starts at zero
- the correction divides by $1 - \beta^t$, where $t$ counts the updates so far
- `reset()` forgets everything

The shape is unknown until the first `update`. The object must not hold on to the caller's tensor: if they change `x` later, your average must not move.

--- goals
- Keep state between calls
- Correct the bias of an average that starts at zero
- Avoid sharing memory with the caller

--- starter
class Average:
    def __init__(self, beta):
        self.beta = beta

    def update(self, x):
        raise NotImplementedError

    def reset(self):
        raise NotImplementedError

--- solution
class Average:
    def __init__(self, beta):
        self.beta = beta
        self.reset()

    def update(self, x):
        self.t += 1
        self.m = self.beta * self.m + (1 - self.beta) * x      # builds a new tensor
        return self.m / (1 - self.beta ** self.t)

    def reset(self):
        self.m, self.t = 0., 0

--- tests
import torch

def test_first_value():
    a = Average(0.9)
    close(a.update(torch.tensor([5., -2.])), torch.tensor([5., -2.]), msg='after one update the average is that value')

def test_two_values():
    a = Average(0.5)
    a.update(torch.tensor(0.))
    close(a.update(torch.tensor(3.)), torch.tensor(2.), msg='beta 0.5, values 0 and then 3')

def hidden_constant():
    a = Average(0.99)
    for _ in range(5):
        out = a.update(torch.full((2, 2), 7.))
    close(out, torch.full((2, 2), 7.), msg='the average of a constant')

def hidden_no_sharing():
    a = Average(0.9)
    x = torch.ones(3)
    first = a.update(x)
    keep = first.clone()
    x += 100
    true(torch.equal(first, keep), 'Changing x afterwards changed your result.', 'view')
    second = a.update(torch.ones(3))
    close(second, torch.ones(3), msg='the average after the caller changed x')
    first += 50
    close(a.update(torch.ones(3)), torch.ones(3), msg='the average after the caller changed a returned value')

def hidden_reset():
    a = Average(0.9)
    a.update(torch.tensor(100.))
    a.reset()
    close(a.update(torch.tensor(1.)), torch.tensor(1.), msg='after reset()')

--- hints
- You need two things on `self`: the state `m` and the count `t`.
- `self.m` can start as the plain number 0. The first update turns it into a tensor by broadcasting.
- Return `self.m / (1 - self.beta ** self.t)`, and leave `self.m` itself uncorrected.

--- why
Unroll the recursion:

$$m_t = (1-\beta)\sum_{k=0}^{t-1}\beta^k x_{t-k}, \qquad (1-\beta)\sum_{k=0}^{t-1}\beta^k = 1 - \beta^t$$

The weights add up to $1 - \beta^t$ and not to 1. Dividing by that sum turns the result into a proper weighted average again.

--- walkthrough
The correction matters early and fades out: for $\beta = 0.999$ it is a factor of 1000 at the first step and about 1.6 after a thousand steps. Adam uses two such averages, one of the gradient and one of its square.

--- mistakes
- [math] Storing the corrected value back into `self.m`. The next correction is then applied twice.
- [math] Counting `t` from 0, which divides by zero at the first update.
- [view] Using in-place operations on `x` or handing out `self.m` itself.

--- wrong math
class Average:
    def __init__(self, beta):
        self.beta = beta
        self.reset()
    def update(self, x):
        self.t += 1
        self.m = (self.beta * self.m + (1 - self.beta) * x) / (1 - self.beta ** self.t)
        return self.m * 1
    def reset(self):
        self.m, self.t = 0., 0

=== problem average-without-loop
title: A running average as one matrix product
node: average.math
also: mix.math mix.py
stage: optimize
load: 3/2
minutes: 13
tags: perf index math

--- brief
The starter smooths a whole curve `x` of shape $(\ax{T})$ step by step, with the correction from before. It is correct and slow.

Rewrite `smooth(x, beta)` without a loop over time. Think of the answer as `W @ x`, where row $t$ of the $(\ax{T}, \ax{T})$ matrix $W$ holds the weight that each earlier value has in the average at time $t$.

Values from the future must have weight exactly 0. The result must stay finite for $\ax{T} = 2000$ and $\beta = 0.5$.

--- goals
- See a recursion as a weighted sum over the past
- Build a table of exponents by broadcasting

--- starter
import torch

def smooth(x, beta):
    m, out = 0., []
    for t in range(len(x)):
        m = beta * m + (1 - beta) * x[t]
        out.append(m / (1 - beta ** (t + 1)))
    return torch.stack(out)

--- solution
import torch

def smooth(x, beta):
    t = torch.arange(len(x), dtype=x.dtype)
    age = (t[:, None] - t).clamp_min(0)              # (T, T) how long ago column k was, seen from row t
    W = (beta ** age).tril()                         # the future gets weight 0
    return (W / W.sum(1, keepdim=True)) @ x

--- tests
def slow(x, beta):
    m, out = 0., []
    for t in range(len(x)):
        m = beta * m + (1 - beta) * x[t]
        out.append(m / (1 - beta ** (t + 1)))
    return torch.stack(out)

def test_values():
    x = torch.randn(12)
    close(smooth(x, 0.9), slow(x, 0.9), msg='smooth(x, 0.9)')

def test_no_loop():
    x = torch.randn(300)
    n = ops(lambda: smooth(x, 0.9))
    true(n < 60, 'This uses %d tensor operations for 300 steps.' % n, 'perf')

def hidden_no_future():
    x = torch.randn(20)
    y = x.clone()
    y[10:] = 99.
    close(smooth(x, 0.8)[:10], smooth(y, 0.8)[:10], msg='changing later values must not change earlier averages')

def hidden_long():
    x = torch.ones(2000)
    out = smooth(x, 0.5)
    true(torch.isfinite(out).all(), 'nan or inf for T = 2000. A power with a large or negative exponent went out of range.', 'numerics')
    close(out, torch.ones(2000), msg='the average of ones')

--- hints
- Row $t$ gives the value from time $k$ the weight $\beta^{t-k}$ if $k \le t$, and 0 otherwise.
- `t[:, None] - t` is the table of all $t - k$. Above the diagonal it is negative, and $0.5^{-1999}$ overflows. Clamp before taking the power.
- You need no formula for the correction: divide each row by its sum.

--- why
$$\hat m_t = \frac{\sum_{k \le t}\beta^{t-k}x_k}{\sum_{k\le t}\beta^{t-k}}$$

The factor $1 - \beta$ appears above and below, so it cancels.

--- walkthrough
A $(T, T)$ matrix with zeros above the diagonal, whose rows sum to 1, applied to values over time: attention with a causal mask has exactly this form. The difference is that here the weights depend only on age, and there on content.

The price is $T^2$ memory. The loop needs one number. For long series, a compiled filter beats both.

--- mistakes
- [numerics] Masking after the overflow. `inf` times 0 is `nan`.
- [index] The transposed table, which averages over the future.

--- wrong numerics
import torch
def smooth(x, beta):
    t = torch.arange(len(x), dtype=x.dtype)
    W = beta ** (t[:, None] - t) * torch.ones(len(x), len(x)).tril()
    return (W / W.sum(1, keepdim=True)) @ x

--- wrong logic
import torch
def smooth(x, beta):
    t = torch.arange(len(x), dtype=x.dtype)
    W = beta ** (t[:, None] - t).abs()
    return (W / W.sum(1, keepdim=True)) @ x

=== problem average-the-past
title: Let every position average its past
node: mix.math
also: shape.math view.py
stage: component
load: 2/2
minutes: 11
tags: shape mask

--- brief
`x` has shape $(\ax{B}, \ax{T}, \ax{C})$: a batch of sequences with features. Each position should receive the mean of itself and all **earlier** positions.

`past_mean(x)` returns `(out, W)`:

- `W` has shape $(\ax{T}, \ax{T})$. `W[t, s]` is the weight that position `t` gives to position `s`.
- `out = W @ x` has the shape of `x`

No loops, and no `cumsum`. The matrix product has to do the work.

Then write `mix_time(W, x)`, the same product as an `einsum`, but for weights that differ between the sequences: `W` is $(\ax{B}, \ax{T}, \ax{T})$.

--- goals
- Use a matrix product to move information along the time axis
- Encode "who may look at whom" in a triangular matrix

--- starter
import torch

def past_mean(x):
    raise NotImplementedError

def mix_time(W, x):
    raise NotImplementedError

--- solution
import torch

def past_mean(x):
    T = x.shape[1]
    W = torch.ones(T, T, dtype=x.dtype).tril()
    W = W / W.sum(1, keepdim=True)
    return W @ x, W                      # (T, T) @ (B, T, C)

def mix_time(W, x):
    return torch.einsum('bts,bsc->btc', W, x)

--- tests
def test_weights():
    W = past_mean(torch.randn(2, 3, 4))[1]
    close(W, torch.tensor([[1., 0., 0.], [.5, .5, 0.], [1/3, 1/3, 1/3]]), msg='W for T = 3')

def test_values():
    x = torch.tensor([[[2.], [4.], [9.]]])
    close(past_mean(x)[0], torch.tensor([[[2.], [3.], [5.]]]), msg='the running mean of 2, 4, 9')

def hidden_random():
    x = torch.randn(3, 6, 4)
    want = torch.stack([x[:, :t + 1].mean(1) for t in range(6)], 1)
    close(past_mean(x)[0], want, msg='out')

def hidden_mix_time():
    W, x = torch.rand(3, 5, 5), torch.randn(3, 5, 2)
    close(mix_time(W, x), torch.stack([W[b] @ x[b] for b in range(3)]), msg='mix_time')

--- hints
- `torch.ones(T, T).tril()` keeps the ones on and below the diagonal.
- Row `t` contains `t + 1` ones. Divide each row by its sum.
- In the einsum, `s` is the axis that disappears: `'bts,bsc->btc'`.

--- why
$$\mathrm{out}_{tc} = \sum_{s \le t} W_{ts}\,x_{sc}$$

A linear layer mixes **features** and multiplies on the right, `x @ W`. Here the matrix stands on the left and mixes **positions**. That one difference separates the two halves of a transformer block.

--- walkthrough
`W @ x` broadcasts the $(T, T)$ matrix over the batch. Every sequence gets the same weights, and every past position counts the same. Replace these fixed weights by ones computed from the content, and you have attention.

--- mistakes
- [mask] `triu` instead of `tril`: each position then averages its future.
- [shape] Dividing by `W.sum(0)`. For a square matrix this runs without complaint.

--- wrong logic
import torch
def past_mean(x):
    T = x.shape[1]
    W = torch.ones(T, T).triu()
    W = W / W.sum(1, keepdim=True)
    return W @ x, W
def mix_time(W, x): return torch.einsum('bts,bsc->btc', W, x)

=== problem cheapest-brackets
title: Where to put the brackets
node: mix.math
also: trade.py compose.py
stage: scratch
load: 4/3
minutes: 25
tags: logic math index

--- brief
A product of several matrices gives the same result for every way of placing brackets. The cost can differ by a factor of thousands.

`dims` lists the sizes: matrix `i` has shape `(dims[i], dims[i + 1])`. So `[10, 100, 5, 50]` stands for $(10,100)$, $(100, 5)$ and $(5, 50)$. Multiplying $(m, k)$ by $(k, n)$ costs $m\,k\,n$.

Write `cheapest(dims)`, which returns `(cost, plan)`:

- `cost`: the smallest possible number of multiplications
- `plan`: an int for a single matrix, or a pair `(left_plan, right_plan)`. For the example: `((0, 1), 2)`.

There are more than a billion ways for 20 matrices, so trying them all is hopeless. Solve short stretches first and reuse them. Plain Python.

--- goals
- Break a problem into overlapping parts and store the results
- Know why the order of a contraction matters

--- starter
def cheapest(dims):
    raise NotImplementedError

--- solution
def cheapest(dims):
    n = len(dims) - 1
    best = {(i, i): (0, i) for i in range(n)}             # one matrix costs nothing
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            options = []
            for k in range(i, j):                          # last product: (i..k) times (k+1..j)
                left, right = best[i, k], best[k + 1, j]
                cost = left[0] + right[0] + dims[i] * dims[k + 1] * dims[j + 1]
                options.append((cost, k))
            cost, k = min(options)
            best[i, j] = (cost, (best[i, k][1], best[k + 1, j][1]))
    return best[0, n - 1]

--- tests
def price(plan, dims):
    """Returns (cost, first, last) of a plan."""
    if isinstance(plan, int):
        return 0, plan, plan
    a, i, k = price(plan[0], dims)
    b, k2, j = price(plan[1], dims)
    true(k2 == k + 1, 'The plan %r does not keep the matrices in order.' % (plan,), 'index')
    return a + b + dims[i] * dims[k + 1] * dims[j + 1], i, j

def test_example():
    eq(cheapest([10, 100, 5, 50]), (7500, ((0, 1), 2)), 'cheapest([10, 100, 5, 50])')

def test_single():
    eq(cheapest([3, 4]), (0, 0), 'one matrix')

def hidden_vector_at_the_end():
    cost, plan = cheapest([1000, 1000, 1000, 1])
    eq(cost, 2000000, 'two square matrices and a vector: start with the vector')
    eq(plan, (0, (1, 2)), 'the plan')

def hidden_plan_has_the_stated_cost():
    dims = [30, 35, 15, 5, 10, 20, 25]
    cost, plan = cheapest(dims)
    eq(cost, 15125, 'six matrices')
    got, i, j = price(plan, dims)
    eq((got, i, j), (15125, 0, 5), 'cost, first and last matrix of your plan')

def hidden_long_chain():
    dims = [(7 * i * i + 3) % 50 + 1 for i in range(41)]
    eq(cheapest(dims)[0], ref.cheapest(dims)[0], '40 matrices')

--- hints
- Think about the **last** multiplication. It joins a left part `i..k` and a right part `k+1..j`. Both parts should be as cheap as possible on their own.
- The last multiplication costs `dims[i] * dims[k+1] * dims[j+1]`. Try each `k`.
- Fill a dictionary `best[i, j]` by growing length, so that the shorter parts are always ready.

--- why
$$c(i,j) = \min_{i \le k < j}\; c(i,k) + c(k{+}1,j) + d_i\,d_{k+1}\,d_{j+1}$$

There are only $n(n+1)/2$ stretches, and each needs at most $n$ comparisons, so the work grows like $n^3$ instead of exponentially.

--- walkthrough
The same subproblem appears in many bracketings, and storing its answer is what makes this fast. `min` on pairs compares the cost first. Backpropagation starts at the loss for the same reason that the vector example starts at the vector.

--- mistakes
- [index] Using `dims[k]` instead of `dims[k + 1]` for the shared size.
- [logic] Greedily taking the cheapest neighbouring product first. It is often good and not always optimal.

--- faster
`torch.linalg.multi_dot` (current versions) uses this algorithm. The package `opt_einsum` does the same for general einsums, where finding the best order is much harder.

--- wrong logic
def cheapest(dims):
    d = list(dims)
    plans = list(range(len(d) - 1))
    cost = 0
    while len(plans) > 1:
        k = min(range(len(plans) - 1), key=lambda i: d[i] * d[i + 1] * d[i + 2])
        cost += d[k] * d[k + 1] * d[k + 2]
        plans[k:k + 2] = [(plans[k], plans[k + 1])]
        del d[k + 1]
    return cost, plans[0]
