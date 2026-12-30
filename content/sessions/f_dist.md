=== session one-model-many-copies
title: One model, many copies
teaches: split.dist share.dist
minutes: 24
hook: Two GPUs do not train a model twice as fast because they are clever. They do because a gradient is a sum, and a sum can be shared out.

--- predict
q: You split a batch of 64 over 4 GPUs. Every GPU has a copy of the model and gets 16 examples. After one step, how does the result compare with one GPU that saw all 64?
- [ ] It is an approximation, because each GPU sees less data :: Each *gradient* is noisier, but the four are averaged before anyone steps. | concept
- [x] It is the same, up to rounding :: Yes. The mean over 64 examples is the mean of four means over 16. Batch norm is the one common layer that breaks this, because it looks at the local batch.
- [ ] It is four times larger :: Only if you sum the four mean gradients and forget to divide. | math

--- code title="Data parallelism, simulated"
import copy, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3))
x, y = torch.randn(64, 10), torch.randint(0, 3, (64,))

F.cross_entropy(model(x), y).backward()                       # one GPU, all 64 examples
whole = torch.cat([p.grad.flatten() for p in model.parameters()])

local = []
for xr, yr in zip(x.chunk(4), y.chunk(4)):                    # four ranks with a copy each
    m = copy.deepcopy(model); m.zero_grad()
    F.cross_entropy(m(xr), yr).backward()
    local.append(torch.cat([p.grad.flatten() for p in m.parameters()]))
shared = sum(local) / 4                                       # the all-reduce

print('rank 0 alone, relative distance  ', round(((local[0] - whole).norm() / whole.norm()).item(), 3))
print('after the all-reduce             ', round(((shared - whole).norm() / whole.norm()).item(), 7))

--- problem unequal-shards

--- text
The step in the middle is a **collective**: an operation in which all ranks take part. Four of them carry almost all of distributed training. Read each one as "what does every rank hold before and after?"

- **all-reduce**: everyone ends with the sum.
- **all-gather**: everyone ends with all pieces.
- **reduce-scatter**: everyone ends with *its piece* of the sum.
- **all-to-all**: everyone sends a different piece to everyone else. A transpose.

--- shapes node="share.dist"
q: 4 ranks. `X[r]` is what rank `r` holds, a vector of 8 numbers. The first axis is always the rank. Give the shape of each result.
why: Gathering makes the local piece $N$ times longer, reduce-scatter makes it $N$ times shorter, and all-to-all keeps the size.
X = torch.randn(4, 8)
all_reduced = X.sum(0, keepdim=True).expand(4, 8) -> 4, 8
all_gathered = X.reshape(1, 32).expand(4, 32) -> 4, 32
reduce_scattered = X.sum(0).view(4, 2) -> 4, 2
all_to_all = X.view(4, 4, 2).transpose(0, 1).reshape(4, 8) -> 4, 8

--- problem four-collectives

--- predict node="share.dist"
q: A naive all-reduce sends all gradients to rank 0, which adds them up and sends the sum back. With 64 GPUs and a gradient of size S, how much must rank 0 receive?
- [ ] S, because the others send at the same time :: The transfers overlap in time, but they all enter through the same cable. | concept
- [x] 63 S, so its link is the bottleneck for everyone :: Right. The remaining 63 links are idle most of the time. A good algorithm keeps every link equally busy.
- [ ] S / 64, one share per rank :: That would be a scatter. Here everyone sends a full gradient. | math

--- lab parallel
Open the ring all-reduce and step through it with 4 GPUs. Follow one single chunk until it is complete, then until everyone has it. Count how many chunks each GPU sends in total, and compare with 6.

--- number node="share.dist"
q: 8 GPUs, a gradient of 28 GB, links of 50 GB/s in each direction. How many seconds does a ring all-reduce need at least?
answer: 2 * 7 / 8 * 28 / 50
tol: 0.02
unit: s
why: Each rank sends $2\frac{N-1}{N}S = 49$ GB. For 1000 GPUs it would be 56 GB, hardly more. That is why data parallelism scales so well, as long as one copy of the model fits.

--- code title="What a real script adds" run="no"
import os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

dist.init_process_group('nccl')                     # one process per GPU, started by torchrun
rank = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)

model = DDP(MyModel().cuda(), device_ids=[rank])    # copies the weights of rank 0 to everyone
loader = make_loader(seed=dist.get_rank())          # every rank must read different data
for x, y in loader:
    loss = model(x.cuda(), y.cuda())
    loss.backward()                                 # gradients are all-reduced during this call
    opt.step(); opt.zero_grad()                     # all ranks take the same step

--- predict
q: In a run on 8 GPUs every rank forgets its data seed, so all ranks read the same batches. What do you see?
- [ ] A crash at the first all-reduce :: Shapes and types agree. Collectives do not look at your data. | concept
- [ ] The loss is exactly 8 times too large :: The gradients are averaged. | math
- [x] Everything looks normal, but the run learns as if it had one GPU :: Yes. The average of eight equal gradients is that gradient. You pay for eight and get one. Log a hash of the first batch on each rank.

--- problem ring-all-reduce

=== session cut-the-matrix
title: Cutting one layer over several GPUs
teaches: shape.dist place.dist
minutes: 24
hook: When one copy of the model no longer fits, cut the matrices themselves. Einsum already told you where the scissors may go.

--- text
Take $y_k = \sum_j W_{kj}x_j$. A cut goes through an index:

- $k$ **survives**. Cut it, and each GPU computes some of the outputs completely. No talking needed.
- $j$ is **summed**. Cut it, and each GPU computes a partial sum of every output. Then they must add up: an all-reduce.

Megatron-LM calls the first *column parallel* and the second *row parallel*, because it writes the matrix the other way round. Think in indices, not in names.

--- predict
q: A feed-forward layer expands with $W_1$, applies GELU, and contracts with $W_2$. Which pair of cuts needs the least communication?
- [ ] Cut the outputs of both layers :: The second layer needs *all* hidden features as input, so you must gather a tensor that is four times wider than the model. | shape
- [x] Cut the outputs of $W_1$ and the inputs of $W_2$ :: Yes. What rank $r$ has after the first layer is exactly what it needs for the second. Only the narrow final result is summed.
- [ ] Cut the inputs of both layers :: Then the wide hidden layer consists of partial sums, and GELU of a partial sum is not a partial sum of GELUs. You must all-reduce the wide tensor. | math

--- code title="One all-reduce for two layers"
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)
C, N = 64, 4
W1, W2, x = torch.randn(4 * C, C) / 8, torch.randn(C, 4 * C) / 16, torch.randn(2, 10, C)
full = F.gelu(x @ W1.T) @ W2.T

partial = []
for r in range(N):                                    # what each GPU does on its own
    hidden = F.gelu(x @ W1.chunk(N, 0)[r].T)          # (B, T, 4C/N): complete features
    partial.append(hidden @ W2.chunk(N, 1)[r].T)      # (B, T, C): a partial sum
print('all-reduce of', tuple(partial[0].shape), ' error', f'{(sum(partial) - full).abs().max():.1e}')

wrong = sum(F.gelu(x[..., r * 16:(r + 1) * 16] @ W1.chunk(N, 1)[r].T) for r in range(N)) @ W2.T
print('GELU applied to partial sums:    error', f'{(wrong - full).abs().max():.1e}')

--- shapes
q: Multi-head attention with $\ax{C} = 64$ and $\ax{H} = 8$ on 4 GPUs. Every GPU owns 2 whole heads. What does **one** GPU hold?
why: Heads are independent until the output projection, so they are the natural place to cut. The projection is then row parallel: 16 input features on each GPU, and full-width partial sums as output.
B, T = 2, 10
x = torch.randn(B, T, 64)
Wq = torch.randn(16, 64)
q = (x @ Wq.T).view(B, T, 2, 8).transpose(1, 2) -> 2, 2, 10, 8
heads = (q @ q.transpose(-2, -1)).softmax(-1) @ q -> 2, 2, 10, 8
joined = heads.transpose(1, 2).reshape(B, T, 16) -> 2, 10, 16
Wo = torch.randn(64, 16) -> 64, 16
part = joined @ Wo.T -> 2, 10, 64

--- problem split-linear

--- number
q: Tensor parallelism needs two all-reduces per layer in the forward pass and two in the backward pass, each of size $\ax{B}\ax{T}\ax{C}$. For 32 layers, $\ax{B}\ax{T} = 16384$ tokens, $\ax{C} = 4096$ and bf16, how many GB are reduced per training step?
answer: 32 * 4 * 16384 * 4096 * 2 / 1e9
tol: 0.3
unit: GB
why: 128 all-reduces of 134 MB each. And each one is in the way: the next layer cannot start before it is done. So tensor parallelism stays inside a node, where links are fast.

--- text
There is a second axis to cut. For very long inputs the activations grow with $\ax{T}$ while the weights do not. **Sequence parallelism** gives each GPU a slice of the *time* axis.

Norms and feed-forward layers act on each position alone, so they do not notice. Only attention does: each query needs keys from everywhere.

--- predict node="place.dist"
q: Rank 2 of 4 holds the queries for positions 200 to 299. How can it attend to all keys without ever storing them all?
- [ ] It cannot, attention needs the full row for the softmax :: You solved that problem already. The softmax can be corrected as chunks arrive. | concept
- [x] It takes the key-value slices one after the other and updates a running maximum, sum and blend :: Yes. It is FlashAttention with tiles that arrive over the network. The slices travel in a ring, so every link is busy.
- [ ] It asks each rank for the finished attention output :: Another rank cannot normalise your row either, as it only sees its own keys. | concept

--- bug node="place.dist"
q: Rank `r` masks the scores between its own queries and a slice that came from rank `s`. All slices have length 4. The model cheats. Where?
fix: future = cols[None, :] > rows[:, None]
why: The local mask treats every slice as if it started at position 0. Data that moves must carry its global position. The same holds for rotary embeddings.
tag: mask
import torch
n, r, s = 4, 1, 2                          # queries 4..7, keys 8..11
rows = r * n + torch.arange(n)
cols = s * n + torch.arange(n)
future = torch.ones(n, n).triu(1).bool()  #!
print(int(future.sum()), 'of 16 pairs hidden')

--- problem ring-attention

--- reflect
q: Give the rule that decides, for any tensor operation, what a cut through one of its axes costs.
model: Look at what the operation does with that axis. If it survives untouched, each GPU works alone and only the output is distributed. If it is summed over, the partial results must be reduced. If elements along it interact in another way, as in softmax or a nonlinearity over a partial sum, you need either a gather or an algorithm that can merge partial states.

=== session shard-and-stage
title: Stop storing everything eight times
teaches: trade.dist compose.dist
minutes: 25
hook: Eight GPUs hold eight identical copies of the optimiser state. That is a strange way to spend 80 GB cards.

--- number
q: Mixed precision training with AdamW: a weight takes 2 bytes, its gradient 2, an fp32 master copy 4, and $m$ and $v$ 4 each. How many GB does a model with 7 billion weights need on **every** GPU under plain data parallelism, without activations?
answer: 112
unit: GB
why: 16 bytes per weight. It does not fit on an 80 GB card, however many cards you buy.

--- predict
q: Which of these can be split over the GPUs **without** any extra traffic compared with plain data parallelism?
- [x] Master weights, $m$ and $v$: 12 of the 16 bytes :: Yes. An all-reduce is a reduce-scatter followed by an all-gather. Between the two, each rank holds the summed gradient of its own slice, which is all that Adam needs for this slice. Then gather new *weights* instead of gradients.
- [ ] The weights :: They are needed in full in each forward and backward pass, so they have to be fetched. | concept
- [ ] Nothing, each byte saved must be sent :: The optimiser state never has to travel at all. Only its owner uses it. | concept

--- compare
| ZeRO stage | What is sharded | Bytes per weight | Traffic |
|---|---|---|---|
| 0 | nothing | 16 | 2 S |
| 1 | optimiser state | 4 + 12/N | 2 S |
| 2 | + gradients | 2 + 14/N | 2 S |
| 3 | + weights | 16/N | 3 S |

--- text
`S` is the size of the gradient, and the factor $(N-1)/N$ is left out.

Stage 3 is what PyTorch calls **FSDP**. Before a block runs, its weights are gathered. Right after it, they are thrown away. The same happens again in the backward pass. If you fetch the next block while the current one computes, the wait mostly disappears.

--- fill
q: Complete the ledger and find out from how many GPUs on the 7B model fits into 80 GB, leaving 30 GB for activations.
why: Stage 1 has a floor of 4 bytes per weight and stage 2 of 2 bytes, whatever the number of GPUs. Only stage 3 keeps falling.
P, room = 7e9, 50e9
def per_gpu(N, stage):
    w, g, o = 2 * P, 2 * P, [[12 * P||P * 12||12*P]]
    if stage >= 1: o = o / N
    if stage >= 2: [[g = g / N||g /= N||g=g/N]]
    if stage >= 3: w = w / N
    return w + g + o
for stage in (1, 2, 3):
    print('stage', stage, 'needs', next(N for N in range(1, 99) if per_gpu(N, stage) <= room), 'GPUs')

--- lab parallel
Choose a 70B model on 64 GPUs. Compare data parallelism, ZeRO stage 2 and stage 3. Then switch to a mix of tensor and pipeline parallelism. For each plan write down two numbers: memory per GPU and traffic per step.

--- problem sharded-adam

--- predict node="compose.dist"
q: The other way to split a model is by layers. GPU 0 gets layers 0 to 7, GPU 1 gets 8 to 15, and so on. You send one batch through 4 such stages. How busy are the GPUs?
- [ ] 100%, all layers are being computed :: Each one is computed, but one after the other. Stage 3 has nothing to do until stage 2 is done. | concept
- [x] 25%, only one stage works at a time :: Yes. The model fits, but you bought four GPUs to get the speed of one.
- [ ] 50%, forward and backward overlap :: For a single batch the backward pass starts only after the forward pass has passed through all stages. | concept

--- code title="The timetable of a pipeline"
def timetable(p, M):
    slots = M + p - 1
    for s in range(p):                                    # one line per GPU, forward pass only
        row = ['.'] * slots
        for m in range(M):
            row[s + m] = str(m)                           # micro-batch m reaches stage s at slot s + m
        print('GPU', s, ' ', ' '.join(row))
    print(f'idle {1 - M / slots:.0%}\n')

timetable(4, 1)
timetable(4, 4)
timetable(4, 9)

--- problem pipeline-timetable

--- reflect
q: ZeRO-3 and pipelining both let a model exceed the memory of one GPU. When would you prefer which?
model: ZeRO-3 needs no change to the model and keeps all GPUs busy, but moves all weights in every step, so it wants good bandwidth or large batches per GPU. A pipeline sends only the activations at the cuts, which is little traffic and suits slow links between nodes. It pays with idle time at the start and end, with micro-batches that wait in memory, and with the need to balance the stages.

--- problem zero-ledger

=== session route-and-plan
title: Choose a plan for a real cluster
teaches: gate.dist measure.dist
minutes: 26
hook: You know every way to cut a model. A real training run combines three or four of them, and the order in which you reach for them is not a matter of taste.

--- text
One cut is still missing. A **mixture of experts** sends each token to a few of many feed-forward networks. The experts hold most of the weights, but each token needs only one or two of them.

So do not move the experts to the tokens. Put each expert on one GPU and move the *tokens*. That is an all-to-all with sizes that depend on what the router just decided, followed by the same exchange in reverse.

--- code title="What the router does to your traffic (simulated)"
import torch
torch.manual_seed(0)
N, n = 4, 1024                                          # 4 GPUs, one expert each, 1024 tokens per GPU
def simulate(name, favour):
    logits = torch.randn(N, n, N)
    logits[..., 0] += favour                            # the router likes expert 0
    to = logits.argmax(-1)
    counts = torch.stack([(to == e).sum(1) for e in range(N)], 1)   # counts[sender][expert]
    load = counts.sum(0)
    print(name, 'tokens per expert', load.tolist(), f' slowest / average {load.max() / load.float().mean():.2f}')
simulate('balanced  ', 0.0)
simulate('favourite ', 1.5)

--- predict
q: In the second case, how long does the expert layer take compared with a balanced router?
- [ ] The same, as the total number of tokens is the same :: The total is, but the layer ends when the *last* GPU is done. | concept
- [x] About as many times longer as the "slowest / average" number says :: Yes. Everyone waits for the busiest expert. This is why routers are trained with a balancing term, and why some systems limit how many tokens an expert may take.
- [ ] Shorter, since the idle GPUs help out :: They do not have the weights of expert 0. | concept

--- problem expert-exchange

--- number node="measure.dist"
q: 512 GPUs. You decide on tensor parallelism over 8 GPUs (one node) and a pipeline of 4 stages. How many data parallel copies of the model does this leave?
answer: 16
why: The degrees multiply: $8 \cdot 4 \cdot 16 = 512$. Each GPU belongs to one group of every kind, and the three kinds of traffic run over different links.

--- text
The order in which practitioners usually reach for each cut:

- **Does one copy fit?** Then plain data parallelism. Nothing is simpler or faster.
- **Almost?** Checkpointing, then ZeRO or FSDP.
- **Still too slow or too large?** Tensor parallelism *within* a node, up to about 8.
- **Several nodes and a slow network?** A pipeline *between* nodes.
- **Context too long?** Sequence parallelism.
- **Experts?** All-to-all, within the fastest network you have.

--- lab parallel
Take a 70B model on 128 GPUs with 8 per node. Find a plan that fits in 80 GB. Then find a second one with less traffic between nodes. Write down which cut you changed, and what it cost you elsewhere.

--- code title="The same plan in Megatron-LM and in DeepSpeed" run="no"
# Megatron-LM: the degrees are flags. 512 GPUs, 8 x 4 leaves 16 data parallel copies.
#   torchrun --nnodes 64 --nproc-per-node 8 pretrain_gpt.py \
#       --tensor-model-parallel-size 8 \
#       --pipeline-model-parallel-size 4 \
#       --num-layers 80 --hidden-size 8192 --num-attention-heads 64 \
#       --micro-batch-size 1 --global-batch-size 1024 --bf16

# DeepSpeed: your own model, with ZeRO switched on in a config.
import deepspeed
config = {
    'train_micro_batch_size_per_gpu': 1,
    'gradient_accumulation_steps': 8,
    'bf16': {'enabled': True},
    'zero_optimization': {'stage': 3, 'overlap_comm': True},
}
engine, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
for batch in loader:
    loss = engine(batch)
    engine.backward(loss)       # not loss.backward(): the engine scales, reduces and shards
    engine.step()               # steps only on every 8th call

--- predict node="measure.dist"
q: In the Megatron command each data parallel copy gets 1024 / 16 = 64 examples per step, in micro-batches of 1. How many micro-batches flow through the pipeline, and how large is the bubble with 4 stages?
- [ ] 16 micro-batches, 16% idle :: 16 is the number of model copies, not of micro-batches. | math
- [x] 64 micro-batches, about 4% idle :: Yes: $3 / (64 + 3)$. Many small micro-batches make a cheap pipeline.
- [ ] 1 micro-batch, 75% idle :: The micro-batch *size* is 1. There are 64 of them per copy. | concept

--- problem choose-a-plan

--- reflect
q: Your run on 256 GPUs reaches only 40% of the speed you predicted. In which order do you look for the loss?
model: Start on one GPU: does a single copy reach the expected speed there? If not, it is a kernel or data problem and has nothing to do with the cluster. Then one node, which tests tensor parallelism and the fast links. Then two nodes, which adds the network. At each step compare compute time and communication time in a trace, and look for one slow rank, since every collective waits for the slowest. Change one degree at a time.
