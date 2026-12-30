=== session one-block-many-readings
title: What a tensor really is
teaches: shape.torch view.torch mix.torch
minutes: 34
hook: A tensor is one long strip of numbers and a small note that says how to read it. Half of all shape bugs disappear once you can see the note.

--- predict
q: A tensor holds one million numbers. How many of them does `x.T` move?
- [ ] Almost all, only the diagonal stays :: That is how you would do it on paper. PyTorch changes the reading instructions instead. | view
- [x] None :: Right. The numbers stay where they are. Only the note changes: rows and columns swap their step sizes.
- [ ] Half of them :: Swapping pairs would do that. No number moves at all. | view

--- code title="Read the note"
import torch
x = torch.arange(6.).view(2, 3)
for name, t in {'x': x, 'x.T': x.T, 'x[:, 1]': x[:, 1], 'x[:, ::2]': x[:, ::2]}.items():
    print(f'{name:10} shape {str(tuple(t.shape)):8} stride {str(t.stride()):8} start {t.storage_offset()}  in order: {t.is_contiguous()}')
x[0, 1] = 99                      # write once
print(x.T[1, 0].item(), x[:, 1][0].item())

--- text
The **stride** says how many places to jump in memory for one step along each axis. Entry $(i, j)$ is found at

$$\text{start} + i\cdot s_0 + j\cdot s_1$$

Every operation that can be written as a new start, shape and stride is free. The result is a **view**: it shares memory with the original.

--- lab strides
Take a 3 by 4 block. Transpose it, then follow the path of the reading order through memory. Next try `reshape` after the transpose and watch what has to happen. Finally use `expand` and find the stride that is 0.

--- number
q: `x` has shape $(2, 3, 4)$ and lies in memory in reading order. What is the first number of its stride?
answer: 12
why: One step along the first axis jumps over a whole $3\times 4$ block. The full stride is $(12, 4, 1)$: each entry is the product of the axis lengths behind it.

--- bug
q: This raises "view size is not compatible". Tap the line to change.
fix: flat = x.transpose(0, 1).reshape(-1)
why: After the transpose, neighbours in reading order are no longer neighbours in memory, and no single stride can describe the flat version. `view` refuses to copy. `reshape` copies when it must.
tag: view
import torch
x = torch.arange(12).view(3, 4)
flat = x.transpose(0, 1).view(-1)  #!
print(flat)

--- predict
q: You want to merge batch and time of `x` with shape $(B, C, T)$ into rows of $C$ features. Which line keeps each row meaningful?
- [ ] `x.reshape(B * T, C)` :: The shape is right. The rows are not: they are filled in memory order, which walks along T first. | view
- [x] `x.transpose(1, 2).reshape(B * T, C)` :: Yes. First bring C to the end, then merge the two axes that are now neighbours.
- [ ] `x.view(-1, C)` :: The same scramble as `reshape`, without the copy. | view

--- text
Two more things are on the note: **dtype** and **device**. Operations want both inputs on the same device. Most layers want `float32`, class labels must be `int64`.

A habit that saves hours: print `x.shape, x.dtype, x.device` before you think about anything else.

--- shapes
q: One contraction, three spellings. `bmm` insists on exactly three axes, `@` broadcasts everything in front, `einsum` names the axes.
why: The last two axes are matrices, the rest is a batch. In the final line `h` and `b` appear on both sides, so nothing is summed over them.
q = torch.randn(8, 5, 16)
k = torch.randn(8, 7, 16)
W = torch.randn(4, 16, 16)
s = torch.bmm(q, k.transpose(1, 2)) -> 8, 5, 7
r = q @ W[0] -> 8, 5, 16
z = q[:, None] @ W -> 8, 4, 5, 16
e = torch.einsum('btc,hcd->bhtd', q, W) -> 8, 4, 5, 16

--- reflect
q: `y = x[:, :100]` and `y = x[:, :100].clone()` print the same numbers. Name one situation in which the first is a mistake, and one in which the second is.
model: The first shares memory. If x is a huge tensor and you keep only y, the whole of x stays in memory, and writing into y changes x. The second copies. If you do that in every step of a loop over large data, you spend time and memory on copies nobody needed.

--- problem who-shares-memory

--- problem contraction-order

=== session the-tape
title: How PyTorch remembers
teaches: slope.torch chain.torch
minutes: 35
hook: You can do backpropagation by hand. PyTorch does it by writing down everything you compute. Once you can read that diary, its error messages make sense.

--- code title="A diary of one computation"
import torch
w = torch.tensor(3., requires_grad=True)
b = torch.tensor(1., requires_grad=True)
y = (w * 2 + b).tanh() ** 2
node, depth = y.grad_fn, 0
while node is not None:                       # walk back along the first parent
    print('  ' * depth + type(node).__name__)
    node = node.next_functions[0][0] if node.next_functions else None
    depth += 1

--- text
Every operation on a tensor that needs a gradient creates a **node**. The node knows two things: how to turn the gradient of its output into gradients for its inputs, and which nodes come next.

`y.backward()` starts with the number 1 and walks through this graph in reverse. When it reaches a **leaf**, a tensor you created yourself, it adds the result to `leaf.grad`.

--- predict
q: You run `loss.backward()`, and then the same forward pass and `loss.backward()` again, without anything in between. What is in `w.grad`?
- [ ] The same gradient as after the first call :: That would be true if `backward` assigned. It adds. | grad
- [x] Twice the gradient :: Yes. If a tensor is used in two places, both contributions must be added. PyTorch uses the same addition across calls. That is why training loops clear gradients.
- [ ] An error :: The error appears only when you call `backward` twice on the *same* graph, whose saved values were freed. | grad

--- lab autograd
Build $L = (a\cdot b + a)^2$. Before each backward step, predict the number that arrives. Watch `a`: it is used twice. In which order must the nodes be visited, so that `a` is complete before it is read?

--- fill
q: Ask for a slope without touching `.grad`. Then take a step by hand.
why: `torch.autograd.grad` returns the gradients as values. The update must not be recorded, otherwise the graph would include the training itself.
import torch
w = torch.tensor([1., -2.], requires_grad=[[True]])
loss = (w ** 2).sum()
g, = torch.autograd.[[grad]](loss, w)
with torch.[[no_grad()]]:
    w -= 0.1 * g
print(w, w.grad)

--- predict
q: Which line cuts the graph **without** any error or warning?
- [ ] `y = x.clone()` :: `clone` copies the numbers and records the copy. Gradients flow through it. | grad
- [ ] `y = x.view(-1)` :: A view is recorded like any other operation. | view
- [x] `y = torch.tensor(x.tolist())` :: Yes. The numbers leave PyTorch and come back without a history. `.item()`, `.numpy()` and `.detach()` cut as well.

--- text
**Why saved values matter.** The backward of $y = e^x$ needs $y$. The backward of $a\cdot b$ needs $a$ and $b$. PyTorch keeps these tensors until the backward pass has used them.

If you overwrite one in place, the saved value would be wrong. PyTorch counts changes and stops with "modified by an inplace operation".

--- bug
q: This stops in `backward()`. Which line damages a value that is still needed?
fix: y = y + 1
why: The slope of `exp` is its own output, so `y` was saved. `y += 1` changes it in place. `y = y + 1` creates a new tensor and leaves the saved one alone.
tag: grad
import torch
x = torch.randn(3, requires_grad=True)
y = x.exp()
y += 1  #!
(y ** 2).sum().backward()
print(x.grad)

--- problem what-is-in-grad

--- text
You can also teach the engine a new operation. Write a `Function` with a `forward` and a `backward`. The backward gets the gradient of the output and returns the gradient of each input.

There are two good reasons to do this: a formula that is more stable than the one autograd would derive, or a gradient that you *want* to be different from the true one.

--- code title="Your own node in the graph"
import torch
class Clamp01(torch.autograd.Function):
    """Clamps to [0, 1], but lets the gradient pass everywhere."""
    @staticmethod
    def forward(ctx, x):
        return x.clamp(0, 1)
    @staticmethod
    def backward(ctx, g):
        return g
a = torch.tensor([-1., .5, 2.], requires_grad=True)
b = a.detach().clone().requires_grad_()
Clamp01.apply(a).sum().backward()
b.clamp(0, 1).sum().backward()
print('yours ', a.grad)
print('usual ', b.grad)

--- problem lost-gradient

=== session parts-that-register
title: Models that know their own parts
teaches: compose.torch embed.torch
minutes: 36
hook: An optimiser needs to find every weight, a checkpoint has to save it, and a GPU has to receive it. `nn.Module` is the list that makes this possible.

--- code title="Two models, one of them deaf"
import torch, torch.nn as nn
class A(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4) for _ in range(3)]
class B(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))
for M in (A, B):
    print(M.__name__, 'parameters found:', len(list(M().parameters())))

--- predict
q: Model A runs forward without a problem. What happens when you train it?
- [ ] An error in `optimizer.step()` :: `torch.optim` complains about an *empty* list. With one other registered layer in the model there is no message at all. | api
- [x] The three layers keep their random weights :: Yes, and nobody tells you. The loss may still fall a little, because other parts adapt.
- [ ] It trains more slowly :: The layers do not train at all. | api

--- text
Assigning an `nn.Module` or an `nn.Parameter` to `self` **registers** it. Four things then work by themselves: `parameters()` for the optimiser, `state_dict()` for checkpoints, `.to(device)` and `.train()` / `.eval()` for all submodules.

A plain list hides its contents. `nn.ModuleList` does not.

--- compare
| Attribute | Trained | Saved and moved |
|---|---|---|
| `nn.Parameter` | yes | yes |
| `register_buffer` | no | yes |
| a plain tensor | no | no |

--- fill
q: A layer that subtracts a fixed mean and multiplies by a learned scale. Give each tensor the right kind of home.
why: The mean must be in the checkpoint but must not be trained, so it is a buffer. The scale is learned, so it is a parameter.
import torch, torch.nn as nn
class Centre(nn.Module):
    def __init__(self, mean):
        super().__init__()
        self.[[register_buffer]]('mean', mean)
        self.scale = nn.[[Parameter]](torch.ones_like(mean))
    def forward(self, x):
        return (x - self.mean) * self.scale
m = Centre(torch.tensor([1., 2.]))
print(list(m.state_dict()), [n for n, _ in m.named_parameters()])

--- problem mlp-as-module

--- predict
q: Words arrive as integers. A network could turn token 7 of 50 000 into a one-hot vector and multiply it by a $50\,000\times 512$ matrix. What is the result?
- [ ] A weighted sum of all rows :: In general yes. But all weights except one are 0. | concept
- [x] Row 7 of the matrix :: Right. So skip the multiplication and read the row. That is `nn.Embedding`.
- [ ] Column 7 of the matrix :: A one-hot row vector on the left picks a row. | index

--- shapes
q: An embedding accepts integers of any shape and adds one axis. The last line uses the same table to score all tokens.
why: Lookup replaces each integer by a row of C numbers. Scoring is a dot product with every row, so C disappears and V appears.
V, C = 1000, 32
emb = nn.Embedding(V, C)
ids = torch.randint(V, (4, 10))
x = emb(ids) -> 4, 10, 32
table = emb.weight -> 1000, 32
logits = x @ emb.weight.T -> 4, 10, 1000

--- number
q: In one training step, a batch uses 300 different tokens out of 50 000. How many rows of the table get a gradient that is not zero?
answer: 300
why: Only rows that were read take part in the loss. A rare token learns rarely. If the table is also used for the output scores, *every* row gets a gradient through the softmax.

--- reflect
q: You load a checkpoint and get the message "Missing key(s): mean". What has probably happened, and why is it good that PyTorch complains?
model: The checkpoint was saved by a version of the model in which `mean` was a plain attribute or did not exist. Without the message the model would run with a default mean and give slightly wrong answers. That is much harder to notice than an error.

--- problem embedding-table

=== session six-lines
title: Six lines you should write asleep
teaches: surprise.torch descend.torch sample.torch
minutes: 35
hook: Every training run on earth, from a toy to a giant language model, is the same small loop. Get its order into your fingers, and learn what each line would break if it were gone.

--- parsons
q: Put one training step in order. Two lines do not belong.
why: Clear before `backward`, step after it. Clearing between the two would delete what you have just computed. `cross_entropy` takes raw logits, so a softmax in front would be applied twice.
import torch, torch.nn as nn, torch.nn.functional as F
model, x, y = nn.Linear(8, 3), torch.randn(16, 8), torch.randint(3, (16,))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
logits = model(x)
loss = F.cross_entropy(logits, y)
opt.zero_grad()
loss.backward()
opt.step()
print(loss.item())
#x logits = logits.softmax(-1)
#x loss = loss.detach()

--- text
`F.cross_entropy(logits, y)` contains the log-softmax, picks the right class and averages. Its contract:

- `logits`: floats, raw scores, classes on axis **1**: $(\ax{B}, \ax{V})$ or $(\ax{B}, \ax{V}, \ax{T})$,
- `y`: `int64` class numbers, $(\ax{B},)$ or $(\ax{B}, \ax{T})$,
- positions with `y == -100` are ignored.

--- predict
q: You delete `opt.zero_grad()`. What does plain SGD do now?
- [ ] It raises an error in the second step :: Adding gradients is a legal and useful operation. Nothing complains. | grad
- [x] It steps along the sum of all gradients so far :: Yes. That is momentum without a brake: the step keeps pushing in directions that were useful long ago. On an easy problem this can even look fast. It cannot settle.
- [ ] It repeats the first step for ever :: New gradients are still computed. They are added to the old ones. | grad

--- code title="Delete one line and watch"
import torch, lab
def train(clear, steps=40):
    w = torch.tensor(0., requires_grad=True)
    opt = torch.optim.SGD([w], lr=0.1)
    path = []
    for _ in range(steps):
        loss = (w - 3) ** 2                     # the best w is 3
        if clear: opt.zero_grad()
        loss.backward(); opt.step(); path.append(w.item())
    return path
curves = lab.sweep(train, clear=[True, False])
for name, c in curves.items():
    print(name, 'last ten values of w:', [round(v, 1) for v in c[-10:]])

--- problem softmax-twice

--- text
**Feeding the loop.** Three roles, each replaceable:

- a **Dataset** answers "what is example $i$?" and "how many are there?",
- a **sampler** decides the order of the indices,
- a **collate** function glues single examples into a batch.

`DataLoader` connects them and can run the first and last in worker processes.

--- number
q: 1500 examples, batch size 64, `drop_last=False`. How many steps is one epoch?
answer: 24
why: $1500/64 = 23.4$, so 23 full batches and one with 28 examples. With `drop_last=True` it is 23.

--- code title="A dataset, a loader, a short last batch"
import torch
from torch.utils.data import Dataset, DataLoader
class Squares(Dataset):
    def __len__(self): return 10
    def __getitem__(self, i): return torch.tensor([float(i)]), i * i
g = torch.Generator().manual_seed(0)
loader = DataLoader(Squares(), batch_size=4, shuffle=True, generator=g)
for epoch in range(2):
    print('epoch', epoch, [y.tolist() for x, y in loader])

--- predict
q: You average the loss of these three batches (4, 4 and 2 examples) to report the epoch loss. What is wrong?
- [ ] Nothing, a mean of means is the mean :: Only when all groups have the same size. | math
- [x] The two examples of the last batch count twice as much as the others :: Right. Add up `loss * batch size` and divide by the number of examples.
- [ ] The loss of a small batch is always larger :: It is noisier, not larger on average. | concept

--- bug
q: The evaluation gives a different accuracy each time. Which line should have been something else?
fix: model.eval()
why: Dropout stays active in training mode. `torch.no_grad()` only stops the recording. It changes no result.
tag: api
import torch, torch.nn as nn
model = nn.Sequential(nn.Linear(4, 64), nn.Dropout(0.5), nn.Linear(64, 2))
x = torch.randn(100, 4)
model.train()  #!
with torch.no_grad():
    a, b = model(x), model(x)
print((a - b).abs().max().item())

--- problem fit-loop

=== session half-the-bits
title: Training with half the bits
teaches: digits.torch digits.train
minutes: 40
hook: Sixteen bits instead of thirty-two: half the memory, and on modern GPUs much faster. The catch is small gradients that round to zero without a sound.

--- lab floats
Set `fp16`. Find the largest number and the smallest one above zero. Then do the same for `bf16`. Which of the two has more *range*, and which has finer *steps*?

--- compare
| Type | Largest | Digits | Typical use |
|---|---|---|---|
| `float32` | $3\cdot 10^{38}$ | about 7 | weights, sums, losses |
| `bfloat16` | $3\cdot 10^{38}$ | 2 to 3 | activations, on newer GPUs |
| `float16` | 65504 | 3 to 4 | activations, with loss scaling |
| `int64` | $9\cdot 10^{18}$ | exact | class labels, indices |

--- predict
q: A weight is 1.0 and the update is 0.0001. What is the new weight in `float16`?
- [ ] 1.0001 :: The nearest `float16` numbers around 1 are 0.9995 and 1.001. There is nothing in between except 1 itself. | numerics
- [x] 1.0 :: Yes. The update is smaller than half a step and vanishes. The model would stop learning although all gradients are fine. So the weights stay in `float32`.
- [ ] 0 or infinity :: Both numbers fit easily. It is their sum that has no room. | numerics

--- code title="Three ways to lose a number"
import torch
one = torch.tensor(1.).half()
print('update lost :', (one + 1e-4).item())
print('gradient lost:', torch.tensor(1e-8).half().item(), '  scaled first:', torch.tensor(1e-8 * 65536).half().item())
print('overflow     :', (torch.tensor(300.).half() * 300).item())
many = torch.full((5000,), 1.).half()
s = torch.tensor(0.).half()
for v in many: s = s + v
print('sum of 5000 ones, one at a time:', s.item())

--- text
**Mixed precision** gives each operation the type it can bear. `autocast` runs matrix products in 16 bits, where nearly all the time is spent. Softmax, losses, norms and long sums run in 32.

The weights stay in `float32`. Each step casts them to 16 bits for the forward pass and applies the update to the precise copy.

--- predict
q: Why do long *sums* need 32 bits, although each term fits into 16?
- [ ] Adding is slower in 16 bits :: It is not. The problem is what gets lost. | concept
- [x] Once the running sum is large, small terms fall below its step size :: Yes. You saw it: the sum of ones got stuck at 2048, because in `float16` the next number after 2048 is 2050.
- [ ] The terms could have different signs :: That can cost digits in any format. It is not specific to long sums. | numerics

--- text
One problem is left. The smallest `float16` number is about $6\cdot 10^{-8}$, and a gradient below half of that becomes 0. Gradients are linear in the loss, so multiply the loss by $S$ and all gradients grow by the same factor. After the backward pass divide by $S$, in `float32`.

$$\nabla L = \frac{1}{S}\,\nabla (S L)$$

--- code title="Which gradients survive?"
import torch
torch.manual_seed(0)
g = 10 ** (torch.randn(100000) * 1.5 - 7)                   # sizes as in a deep layer
print('scale      lost to zero   overflowed')
for k in (0, 8, 16, 24, 32):
    h = (g * 2. ** k).half()
    print(f'2^{k:<8} {(h == 0).float().mean().item():8.1%} {torch.isinf(h).float().mean().item():14.1%}')

--- reflect
q: How should a program choose $S$ by itself, if it can only see whether some gradient overflowed?
model: Start high. If any gradient is infinite, skip this step and halve the scale. If many steps in a row are fine, double it. The scale then stays just below the point where overflows begin, which rescues the largest possible number of small gradients. A few skipped steps cost almost nothing.

--- bug
q: Clipping is applied to scaled gradients here, and training crawls. Which line has to be different?
fix: scaler.unscale_(opt)
why: The gradients are still multiplied by the scale, so nearly every norm is above 1 and gets cut to almost nothing after unscaling. Unscale first, then clip, then step.
tag: numerics
import torch
from torch.cuda.amp import GradScaler
p = torch.nn.Parameter(torch.ones(2)); opt = torch.optim.SGD([p], lr=0.1)
scaler = GradScaler(enabled=False)                    # switched off here: no GPU on this device
scaler.scale((p ** 2).sum()).backward()
pass  #!
torch.nn.utils.clip_grad_norm_([p], 1.0)
scaler.step(opt); scaler.update()
print(p.data)

--- problem loss-scaler

=== session who-ate-the-memory
title: Who ate the memory?
teaches: trade.torch trade.train
minutes: 33
hook: "CUDA out of memory" is an accounting problem. There are four accounts. Learn to name the one that is full before you change anything.

--- predict
q: A model has 1 billion parameters, 4 GB in `float32`. You train it with Adam. How much memory is taken before the first example arrives?
- [ ] 4 GB :: That is enough to *store* the weights. Training needs more per weight. | concept
- [ ] 8 GB, weights and gradients :: Adam also keeps two averages for every weight. | concept
- [x] 16 GB :: Yes: weights, gradients and two averages, 4 GB each. The rule of thumb is 16 bytes per trained parameter.

--- text
The fourth account is different: **activations**. The gradient of a linear layer's weight is $\bar y^{\top}x$, so $x$ must be kept from the forward pass to the backward pass. The same happens in almost every layer.

Activations grow with the batch size, the sequence length and the depth. The three other accounts do not care about the batch.

--- code title="Four accounts of a small network"
import torch, torch.nn as nn
C, depth = 512, 8
layers = []
for _ in range(depth): layers += [nn.Linear(C, C), nn.ReLU()]
net = nn.Sequential(*layers)
n = sum(p.numel() for p in net.parameters())
MB = 2 ** 20
for B in (1, 64, 1024, 16384):
    kept = (depth + 1) * B * C                  # the input and every ReLU output
    print(f'batch {B:6}: weights {4*n/MB:5.1f}  gradients {4*n/MB:5.1f}  Adam {8*n/MB:5.1f}  activations {4*kept/MB:7.1f} MB')

--- lab memory
Load a model of 7 billion parameters. Find the largest account. Halve the batch, switch to mixed precision, turn on checkpointing, then use LoRA. For each one, say *before* you press it which account will shrink.

--- predict
q: You run out of memory with batch 1 while fine-tuning a large model with Adam. Which change attacks the full account?
- [ ] Gradient accumulation :: That shrinks the batch per pass. It is already 1. | concept
- [x] Train a small low-rank correction and freeze the rest :: Yes. Gradients and Adam's averages exist only for trained weights, and those three accounts are the problem here.
- [ ] Calling `torch.cuda.empty_cache()` :: It returns memory that PyTorch holds but does not use. The space you need is really in use. | concept

--- number
q: A layer receives $\ax{B} = 32$ sequences of $\ax{T} = 1024$ tokens with $\ax{C} = 1024$ features, in `bfloat16`. How many MB does its saved input take? (1 MB = $2^{20}$ bytes)
answer: 64
why: $32\cdot 1024\cdot 1024\cdot 2$ bytes $= 64$ MB. A transformer block saves several tensors of this size, and there are dozens of blocks.

--- bug
q: Memory grows with every step, although the batch size is constant. Tap the line that keeps old graphs alive.
fix: total += loss.item()
why: `total` becomes a tensor whose history contains the graph of every step so far. `.item()` takes only the number.
tag: grad
import torch, torch.nn as nn
net = nn.Linear(10, 1); opt = torch.optim.SGD(net.parameters(), lr=0.01)
total = 0
for _ in range(5):
    loss = net(torch.randn(8, 10)).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    total += loss  #!
print(total / 5)

--- text
Inside evaluation code, `torch.no_grad()` closes the activation account completely: nothing is recorded, so each activation is freed as soon as the next layer has used it.

That is why a model that needs a large GPU for training can run on a small one.

--- reflect
q: Memory is full. Describe the order in which you would investigate and act.
model: First compute the fixed accounts: 16 bytes per trained parameter with Adam in float32. If they fill the device, a smaller batch cannot help, so freeze weights, use a leaner optimiser or shard them. If they fit, the activations are the problem. Then use mixed precision, smaller batches with accumulation, and checkpointing, in this order, because the first two cost little time. If memory grows from step to step, stop: it is a leak and not a budget problem.

--- problem graph-leak

--- problem memory-budget

=== session no-objects-only-functions
title: The same model without an object
teaches: share.torch
minutes: 34
hook: JAX looks like NumPy with a strange dislike of classes. The reason is one powerful idea: if a function hides nothing, a program can transform it.

--- compare
| Question | PyTorch | JAX |
|---|---|---|
| Where are the weights? | inside the module | in a dict you pass around |
| How do you get gradients? | `loss.backward()` | `jax.grad(loss_fn)` |
| Randomness | one global seed | a key you pass in and split |
| Loops over examples | write batched code | `jax.vmap` |
| Speed | runs each line at once | `jax.jit` compiles the function |

--- code title="A Flax model, for reading only" run="no"
import jax, jax.numpy as jnp, flax.linen as nn, optax

class MLP(nn.Module):
    hidden: int
    @nn.compact
    def __call__(self, x):
        x = nn.relu(nn.Dense(self.hidden)(x))
        return nn.Dense(10)(x)

model = MLP(128)                                          # holds no weights, only the recipe
params = model.init(jax.random.PRNGKey(0), jnp.ones((1, 64)))
tx = optax.adamw(1e-3)
state = tx.init(params)

def loss_fn(params, x, y):
    logits = model.apply(params, x)
    return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

@jax.jit
def step(params, state, x, y):
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    updates, state = tx.update(grads, state, params)
    return optax.apply_updates(params, updates), state, loss

--- predict
q: Look at `step`. Which of the six lines of a PyTorch loop has no counterpart?
- [ ] The backward pass :: It is there: `value_and_grad` returns loss and gradients together. | api
- [x] `zero_grad()` :: Yes. Gradients are a fresh return value each time. There is no buffer that could contain old ones, so there is nothing to forget.
- [ ] The optimiser step :: `tx.update` and `apply_updates` do it, and return new values instead of changing old ones. | api

--- text
`jax.grad` takes a function and returns a *function*. So transformations can be stacked: `jax.jit(jax.vmap(jax.grad(f)))` is a compiled function that computes one gradient per example.

This works only if `f` is **pure**: the same inputs give the same output, and nothing outside is read or changed.

--- predict
q: Inside a function under `jax.jit` you write `print(x)`. It prints something odd once, and never again. Why?
- [ ] Printing is not supported and gets removed :: It ran once, so it was not removed. | concept
- [x] The Python code runs once, with placeholders, to record the operations :: Right. Later calls run the recording. Anything that is not an array operation on the inputs happens only during that first trace.
- [ ] The second call is served from a cache of results :: The compiled *program* is cached. The results are computed anew. | concept

--- code title="The JAX style in PyTorch"
import torch
def init(key, sizes):
    return [{'w': torch.randn(a, b, generator=key) / a ** .5, 'b': torch.zeros(b)} for a, b in zip(sizes, sizes[1:])]
def apply(params, x):
    for p in params[:-1]:
        x = torch.tanh(x @ p['w'] + p['b'])
    return x @ params[-1]['w'] + params[-1]['b']
key = torch.Generator().manual_seed(0)
params = init(key, [2, 16, 1])
x = torch.randn(4, 2)
print(torch.equal(apply(params, x), apply(params, x)))        # same input, same output
bigger = [{k: 2 * v for k, v in p.items()} for p in params]   # another model is just other data
print(apply(params, x)[0].item(), apply(bigger, x)[0].item())

--- number
q: A model function takes one example of shape $(64,)$ and returns 10 numbers. You wrap it in `vmap` and pass a batch of shape $(32, 64)$. How many numbers come out?
answer: 320
why: `vmap` maps over the first axis and returns $(32, 10)$. It does not run a loop: it pushes the new axis through every operation, so the product becomes one batched matmul.

--- predict
q: In JAX you write `noise = jax.random.normal(key, (3,))` twice with the same `key`. What do you get?
- [ ] Two different samples, as in PyTorch :: PyTorch has a hidden generator that moves on. In JAX nothing is hidden. | concept
- [x] The same numbers twice :: Yes. A key is a value, not a machine that moves on. Split it: `key, sub = jax.random.split(key)`, and use every key once.
- [ ] An error :: It is legal, and a classic source of bugs, for example identical dropout masks in every layer. | concept

--- reflect
q: Name one task for which you would choose the functional style and one for which modules are more comfortable.
model: Functional style pays off when you transform the computation: a gradient per example, a gradient of a gradient, an ensemble of 100 models trained as one batch, or compilation for a TPU. Modules are more comfortable when you explore: you can stop at any line, look at a tensor, put a hook on a layer or swap one part of a pretrained model.

--- problem pure-functions

=== session one-fused-call
title: Attention in one call
teaches: lookup.torch
minutes: 24
hook: You have written attention by hand. In production you call one function. The arithmetic is the same, the pitfalls are new, and all of them are about the mask.

--- fill
q: The hand-written version and the call. Make them agree.
why: `is_causal=True` builds the lower triangle for you. The scale $1/\sqrt{\ax{C}}$ is inside the call, so do not divide again.
import torch, torch.nn.functional as F
B, H, T, C = 2, 4, 6, 8
q, k, v = torch.randn(3, B, H, T, C)
s = q @ k.transpose(-2, -1) / [[C]] ** 0.5
s = s.masked_fill(torch.ones(T, T).triu(1).bool(), float('-inf'))
by_hand = s.softmax(-1) @ v
fused = F.scaled_dot_product_attention(q, k, v, [[is_causal]]=True)
print(torch.allclose(by_hand, fused, atol=1e-6))

--- predict
q: You pass a boolean `attn_mask`. What does `True` mean at position $(t, s)$?
- [ ] Hide key $s$ from query $t$ :: That is the convention of `nn.MultiheadAttention`. Mixing the two up is the most common attention bug in PyTorch. | mask
- [x] Query $t$ may look at key $s$ :: Yes: True means "takes part". Read it as a *keep* mask.
- [ ] It depends on `is_causal` :: `is_causal` builds a mask of its own. You cannot pass both. | mask

--- code title="The same mask, two conventions"
import torch, torch.nn.functional as F
torch.manual_seed(0)
q = k = v = torch.randn(1, 1, 4, 8)
keep = torch.ones(4, 4).tril().bool()
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
right = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
flipped = F.scaled_dot_product_attention(q, k, v, attn_mask=~keep)
additive = torch.zeros(4, 4).masked_fill(~keep, float('-inf'))
added = F.scaled_dot_product_attention(q, k, v, attn_mask=additive)
print('boolean keep mask  ', torch.allclose(ref, right))
print('float mask, added  ', torch.allclose(ref, added))
print('flipped by mistake ', torch.isnan(flipped).any(-1)[0, 0].tolist())

--- predict
q: With the flipped mask, only one row became `nan`. Which one, and why?
- [ ] The first, because it sees everything :: In the flipped mask, query 0 sees keys 1 to 3. That row is wrong but finite. | mask
- [x] The last, because no key is left for it :: Yes. A row of only $-\infty$ gives 0 divided by 0. The other rows are finite and look at the future, which is worse: nothing warns you.
- [ ] A random one, depending on the data :: The mask decides this, not the data. | mask

--- shapes
q: Masks broadcast against the scores $(\ax{B}, \ax{H}, \ax{T}, \ax{S})$. Build the padding mask for keys and combine it with the causal one.
why: Padding is a property of keys, so it sits on the last axis and gets size 1 for heads and queries.
lengths = torch.tensor([5, 3])
T = 5
real = torch.arange(T) < lengths[:, None] -> 2, 5
pad = real[:, None, None, :] -> 2, 1, 1, 5
causal = torch.ones(T, T).tril().bool() -> 5, 5
mask = pad & causal -> 2, 1, 5, 5

--- text
**Why one call?** Written by hand, attention stores a $\ax{T}\times\ax{T}$ matrix per head. The call can hand the whole recipe to a fused kernel that works in small tiles and never writes that matrix to memory.

What you give up: you cannot look at the weights. For plots, compute them by hand on one example.

--- number
q: A model with 32 heads processes one sequence of 8192 tokens. How many GB would the scores of a single layer take in `float32`, if they were stored? (1 GB = $2^{30}$ bytes)
answer: 8
why: $32\cdot 8192\cdot 8192\cdot 4$ bytes $= 2^{5+13+13+2} = 2^{33}$ bytes, which is 8 GB. And that is one layer.

--- bug
q: The validation loss jumps around although `model.eval()` was called. Tap the line.
fix: return F.scaled_dot_product_attention(x, x, x, dropout_p=self.p if self.training else 0.0)
why: `dropout_p` is applied whenever it is above 0. The function does not know the mode of your module.
tag: api
import torch, torch.nn as nn, torch.nn.functional as F
class Att(nn.Module):
    def __init__(self, p): super().__init__(); self.p = p
    def forward(self, x):
        return F.scaled_dot_product_attention(x, x, x, dropout_p=self.p)  #!
m = Att(0.2).eval(); x = torch.randn(1, 4, 8)
print(torch.equal(m(x), m(x)))

--- problem masks-that-agree
