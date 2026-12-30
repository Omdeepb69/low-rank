=== template logit-filters
title: Temperature, top-k, top-p and min-p
group: Inference
node: score.infer

--- code
import torch

def filter_logits(logits, temperature=1.0, top_k=None, top_p=None, min_p=None):
    """logits: (..., V). Removed tokens become -inf. The best token always survives."""
    z = logits.float() / temperature
    if top_k is not None:
        kth = z.topk(min(top_k, z.size(-1)), dim=-1).values[..., -1:]
        z = z.masked_fill(z < kth, float('-inf'))
    if min_p is not None:
        p = z.softmax(-1)
        z = z.masked_fill(p < min_p * p.max(-1, keepdim=True).values, float('-inf'))
    if top_p is not None:
        s, order = z.sort(dim=-1, descending=True)
        q = s.softmax(-1)
        drop = q.cumsum(-1) - q >= top_p                            # better tokens already reach top_p
        z = z.masked_fill(torch.zeros_like(drop).scatter(-1, order, drop), float('-inf'))
    return z

def sample(logits, **filters):
    p = filter_logits(logits, **filters).softmax(-1)
    return torch.multinomial(p.reshape(-1, p.size(-1)), 1).view(p.shape[:-1])

--- use
z = torch.tensor([[2.0, 1.5, 0.5, 0.0, -2.0]])
show = lambda name, z: print(f'{name:12s}', [round(v, 2) for v in z.softmax(-1)[0].tolist()])
show('plain', z)
show('tau 0.5', filter_logits(z, temperature=0.5))
show('top-k 2', filter_logits(z, top_k=2))
show('top-p 0.8', filter_logits(z, top_p=0.8))
show('min-p 0.2', filter_logits(z, min_p=0.2))

--- what
The usual controls between a model's logits and the random draw.

--- why
The tail of the distribution holds thousands of poor tokens. One of them, drawn once, can derail a whole text.

--- how
Temperature rescales the logits. Top-k keeps a fixed number. Top-p keeps the smallest set that reaches a given probability. Min-p keeps every token with at least a given fraction of the best token's probability.

--- when
Creative text: temperature near 1 with top-p 0.9 to 0.95 or min-p 0.05 to 0.1. Extraction and code: low temperature or greedy.

--- params
- `temperature`: must be above 0. Use `argmax` for greedy decoding.
- `top_k`, `top_p`, `min_p`: `None` switches a filter off. One of them is usually enough.

--- mistakes
- [index] Using the plain cumulative sum for top-p drops the token that crosses the line.
- [math] Changing the order of temperature and filters changes the kept set.
- [index] Applying a mask computed in sorted order to unsorted logits.

--- performance
Sorting a vocabulary of 100 000 for each token is noticeable at high throughput. Run top-k first, or use min-p, which needs no sort.

--- alternatives
Repetition penalties, constrained decoding with a grammar, contrastive or speculative decoding, beam search.

=== template lora-injection
title: Inject LoRA adapters into a model
group: Fine-tuning
node: rank.llm

--- code
import math
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.drop = nn.Dropout(dropout)
        w = base.weight
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=w.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=w.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        delta = self.drop(x).to(self.A.dtype) @ self.A.T @ self.B.T
        return self.base(x) + (self.scale * delta).to(x.dtype)

    @torch.no_grad()
    def merge(self):
        self.base.weight += (self.scale * self.B @ self.A).to(self.base.weight.dtype)
        return self.base

def inject(model, targets, **kw):
    model.requires_grad_(False)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(parent, name, LoRALinear(child, **kw))
    return model

def merge_all(model):
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, name, child.merge())
    return model

def adapter_state(model):
    return {k: v for k, v in model.state_dict().items() if k.endswith(('.A', '.B'))}

--- use
class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q, self.v, self.up = nn.Linear(256, 256), nn.Linear(256, 256), nn.Linear(256, 256)
    def forward(self, x):
        return self.up(torch.tanh(self.q(x)) * self.v(x))

model = inject(nn.Sequential(Layer(), Layer()), {'q', 'v'}, r=4, alpha=8)
train = [p for p in model.parameters() if p.requires_grad]
total = sum(p.numel() for p in model.parameters())
print(f'{sum(p.numel() for p in train)} of {total} parameters train')
x = torch.randn(3, 256)
opt = torch.optim.AdamW(train, lr=1e-2)
for _ in range(5):
    loss = model(x).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
before = model(x).detach()
print('files needed for the adapter:', list(adapter_state(model))[:2], '...')
print('merged model agrees:', torch.allclose(merge_all(model)(x), before, atol=1e-5))

--- what
Replaces chosen linear layers by a frozen copy plus a trainable low-rank correction, and folds the correction back in when training is over.

--- why
Fine-tuning then needs gradients and optimiser state for a tiny share of the weights, and every task becomes a small file.

--- how
The model is frozen first. Each target layer is wrapped, and the wrapper takes its place under the same name. `B` starts at zero, so the model is unchanged at step 0.

--- when
Tuning a pretrained model with limited memory or for many tasks. Use full fine-tuning when the new domain is very different and memory allows.

--- params
- `targets`: names of layers. Attention projections at least, often also the feed-forward layers.
- `r`: 8 to 64. `alpha`: sets the strength $\alpha/r$.
- `dropout`: 0.05 on small data sets.

--- mistakes
- [grad] Freezing the model after the injection.
- [api] Creating the optimiser before the injection.
- [math] Merging twice, or going on training after a merge.

--- performance
Two narrow products per layer during training. After merging there is no extra cost. Learning rates are usually higher than in full fine-tuning.

--- alternatives
The `peft` library, with DoRA, rsLoRA (scale $\alpha/\sqrt{r}$) and quantised bases. Prompt tuning learns input vectors only.

=== template quantised-lora-linear
title: 4-bit base with a LoRA adapter (QLoRA)
group: Quantisation
node: rank.llm

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

NF4 = torch.tensor([-1.0, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.0910500, 0.0,
                    0.0795803, 0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.5626170, 0.7229568, 1.0])

def pack(w, block=64):
    """float weights -> two 4-bit codes per byte, one scale per block"""
    x = w.reshape(-1, block)
    scale = x.abs().max(dim=1, keepdim=True).values.clamp_min(1e-12)
    code = (x / scale)[..., None].sub(NF4.to(w)).abs().argmin(-1).to(torch.uint8)
    return code[:, 0::2] * 16 + code[:, 1::2], scale

def unpack(packed, scale, shape):
    code = torch.stack([packed // 16, packed % 16], dim=-1).flatten(1).long()
    return (NF4.to(scale)[code] * scale).view(shape)

class QLoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.shape, self.scaling = base.weight.shape, alpha / r
        packed, scale = pack(base.weight.detach())
        self.register_buffer('packed', packed)
        self.register_buffer('block_scale', scale)
        self.register_buffer('bias', None if base.bias is None else base.bias.detach().clone())
        self.A = nn.Parameter(torch.randn(r, base.in_features) / r ** 0.5 * 0.02)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        W = unpack(self.packed, self.block_scale, self.shape)          # exists only during this call
        return F.linear(x, W, self.bias) + self.scaling * (x @ self.A.T @ self.B.T)

--- use
torch.manual_seed(0)
base = nn.Linear(512, 512)
m = QLoRALinear(base)
x = torch.randn(4, 512)
size = m.packed.numel() + 4 * m.block_scale.numel()
print(f'weight: {base.weight.numel() * 4} bytes as fp32, {size} bytes packed')
print(f'relative output error: {((m(x) - base(x)).norm() / base(x).norm()).item():.3f}')
m(x).sum().backward()
print('gradients for:', [n for n, p in m.named_parameters() if p.grad is not None])

--- what
A linear layer whose frozen weight is stored in 4 bits, with a trainable low-rank adapter beside it.

--- why
The frozen base is the largest block of memory in LoRA training. With its scales, a 4-bit copy needs about a seventh of fp32.

--- how
Weights are split into blocks of 64, scaled by the largest value of the block and mapped to the nearest of 16 levels that suit normally distributed data. Two codes share one byte. The forward pass unpacks, multiplies and forgets.

--- when
Tuning a model that would otherwise not fit. If the base fits in 16 bits, plain LoRA is faster.

--- params
- `block`: smaller blocks follow outliers better and cost more scales.
- `r`, `alpha`: as in LoRA.

--- mistakes
- [grad] Trying to train the packed weights. Integers have no gradient.
- [index] Using `uint8` codes directly as an index, which PyTorch reads as a mask.
- [math] Merging the adapter into 4-bit weights loses it to rounding. Merge into the 16-bit original.

--- performance
Unpacking adds time to every forward pass. The real implementation does it in a CUDA kernel and quantises the scales as well (double quantisation).

--- alternatives
`bitsandbytes` with `peft` in practice. For inference only, GPTQ, AWQ or GGUF formats are faster.

=== template sft-collator
title: Chat collator with loss mask
group: Fine-tuning
node: descend.llm

--- code
import torch

class ChatCollator:
    """Turns conversations into padded ids, labels and a mask. Only assistant tokens are learned."""
    def __init__(self, encode, bos, eot, roles, T_max, pad):
        self.encode, self.bos, self.eot, self.roles = encode, bos, eot, roles      # roles: name -> marker id
        self.T_max, self.pad = T_max, pad

    def tokens(self, conversation):
        ids, labels = [self.bos], [-100]
        for turn in conversation:
            body = self.encode(turn['content']) + [self.eot]
            learn = turn['role'] == 'assistant'
            ids += [self.roles[turn['role']]] + body
            labels += [-100] + (body if learn else [-100] * len(body))              # the marker is given, not learned
        return ids[:self.T_max], labels[:self.T_max]

    def __call__(self, batch):
        rows = [self.tokens(c) for c in batch]
        T = max(len(i) for i, _ in rows)
        fill = lambda r, v: r + [v] * (T - len(r))
        return {
            'input_ids': torch.tensor([fill(i, self.pad) for i, _ in rows]),
            'labels': torch.tensor([fill(l, -100) for _, l in rows]),
            'attention_mask': torch.tensor([fill([1] * len(i), 0) for i, _ in rows]),
        }

--- use
encode = lambda s: [ord(c) for c in s]
collate = ChatCollator(encode, bos=1, eot=2, roles={'user': 3, 'assistant': 4}, T_max=32, pad=0)
out = collate([
    [{'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Yo'}],
    [{'role': 'user', 'content': 'A'}, {'role': 'assistant', 'content': 'B'}],
])
for k, v in out.items():
    print(k); print(v)

--- what
Formats chat data for supervised fine-tuning: markers around each turn, dynamic padding, and labels that hide everything the assistant did not write.

--- why
The model should learn to answer, not to imitate users or to predict padding.

--- how
Ids and labels are built side by side, so they cannot drift apart. The end-of-turn token belongs to the body of an assistant turn and is therefore learned. The value -100 is skipped by `F.cross_entropy`.

--- when
Any chat fine-tune. For plain instruction pairs it is the same with two turns.

--- params
- `encode`: text to ids, without special tokens.
- `roles`: one marker id per role. They must match the template used at inference.
- `T_max`: longer conversations are cut at the end.

--- mistakes
- [mask] Not learning the end-of-turn token: the model never stops.
- [logic] Using another chat format in training than in serving.
- [index] Shifting labels here although the model shifts them again.

--- performance
Sort or bucket by length to reduce padding, or pack several conversations into a row with a block mask.

--- alternatives
`tokenizer.apply_chat_template` in transformers produces the format of a given model. The TRL library has collators and an `SFTTrainer`.

=== template dpo-loss
title: DPO loss
group: Fine-tuning
node: score.llm

--- code
import torch
import torch.nn.functional as F

def sequence_logprob(logits, labels):
    """logits (B, T, V), labels (B, T) with -100 on prompt and padding -> (B,)"""
    logp = logits[:, :-1].float().log_softmax(-1)
    y = labels[:, 1:]
    keep = y != -100
    return (logp.gather(-1, y.clamp_min(0)[..., None]).squeeze(-1) * keep).sum(-1)

def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=0.1, smoothing=0.0):
    """All inputs (B,). smoothing: assumed share of wrongly labelled pairs."""
    r_chosen = beta * (policy_chosen - ref_chosen.detach())
    r_rejected = beta * (policy_rejected - ref_rejected.detach())
    margin = r_chosen - r_rejected
    loss = -(1 - smoothing) * F.logsigmoid(margin) - smoothing * F.logsigmoid(-margin)
    stats = {'accuracy': (margin > 0).float().mean().item(), 'margin': margin.mean().item(),
             'reward_chosen': r_chosen.mean().item(), 'reward_rejected': r_rejected.mean().item()}
    return loss.mean(), stats

--- use
torch.manual_seed(0)
B, T, V = 4, 6, 20
policy, ref = torch.randn(2, B, T, V, requires_grad=True), torch.randn(2, B, T, V)
labels = torch.randint(V, (2, B, T)); labels[:, :, :2] = -100                    # prompt of 2 tokens
pc, pr = (sequence_logprob(z, y) for z, y in zip(policy, labels))
with torch.no_grad():
    rc, rr = (sequence_logprob(z, y) for z, y in zip(ref, labels))
loss, stats = dpo_loss(pc, pr, rc, rr)
loss.backward()
print(f'loss {loss.item():.3f}', {k: round(v, 2) for k, v in stats.items()})

--- what
Trains a language model directly on pairs of a preferred and a rejected answer.

--- why
It replaces the reward model and the reinforcement learning loop of classic RLHF by one supervised loss.

--- how
The implicit reward of an answer is how much more likely the policy makes it than the reference does. The loss is logistic regression on the difference of the two rewards.

--- when
You have comparisons, no automatic verifier, and a model that has already been through supervised fine-tuning.

--- params
- `beta`: 0.05 to 0.5. Smaller values follow the preferences more and leave the reference further behind.
- `smoothing`: 0 to 0.1 for noisy labels.

--- mistakes
- [sign] Chosen and rejected exchanged. The logged accuracy falls below one half.
- [math] Averaging the log-probabilities over tokens.
- [mask] Counting prompt tokens. They cancel only when both prompts are identical.

--- performance
Put chosen and rejected in one batch, so that one forward pass serves both. Compute the reference values once before training.

--- alternatives
IPO bounds the margin, KTO needs only good or bad labels without pairs, SimPO drops the reference. GRPO suits tasks with a checkable result. The TRL library has a `DPOTrainer`.

=== template mixture-of-experts
title: Mixture-of-experts layer
group: Transformers
node: gate.llm

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class Expert(nn.Module):
    def __init__(self, C, hidden):
        super().__init__()
        self.gate, self.up = nn.Linear(C, hidden, bias=False), nn.Linear(C, hidden, bias=False)
        self.down = nn.Linear(hidden, C, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class MoE(nn.Module):
    def __init__(self, C, hidden, E=8, k=2):
        super().__init__()
        self.E, self.k = E, k
        self.router = nn.Linear(C, E, bias=False)
        self.experts = nn.ModuleList([Expert(C, hidden) for _ in range(E)])
        self.aux = None                                          # balancing loss of the last forward pass

    def forward(self, x):
        flat = x.reshape(-1, x.size(-1))                         # (N, C)
        z = self.router(flat).float()                            # (N, E)
        top, chosen = z.topk(self.k, dim=-1)
        w = top.softmax(-1).to(x.dtype)
        y = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = (chosen == e).nonzero(as_tuple=True)
            if token.numel():
                y.index_add_(0, token, w[token, slot, None] * expert(flat[token]))
        load = torch.bincount(chosen.flatten(), minlength=self.E).float() / chosen.numel()
        self.aux = self.E * (load * z.softmax(-1).mean(0)).sum()
        return y.view_as(x)

--- use
torch.manual_seed(0)
moe = MoE(C=32, hidden=64, E=8, k=2)
x = torch.randn(4, 16, 32)
print(moe(x).shape, f'balancing loss {moe.aux.item():.2f}')
one = sum(p.numel() for p in moe.experts[0].parameters())
print(f'{8 * one} expert weights stored, {2 * one} used per token')
(moe(x).pow(2).mean() + 0.01 * moe.aux).backward()
print('router learns:', moe.router.weight.grad.abs().sum().item() > 0)

--- what
A feed-forward layer with `E` independent nets, of which each token uses the best `k`.

--- why
Capacity grows with the number of experts while the arithmetic per token stays constant.

--- how
The router scores all experts and keeps `k`. The loop runs over experts, so each one handles all of its tokens in a single product, and `index_add_` returns the results to their places. The balancing loss keeps experts from starving.

--- when
Large models trained and served on many GPUs. On small devices the memory for idle experts is wasted.

--- params
- `E`, `k`: 8 and 2 in Mixtral. Recent models use dozens to hundreds of small experts and a few that are always on.
- Weight of the balancing loss: around 0.01.

--- mistakes
- [math] Weights that do not add up to 1 after the selection.
- [grad] Forgetting to add `aux` to the loss.
- [perf] Running every expert on every token.

--- performance
Uneven loads leave GPUs waiting in distributed training. Sorting tokens by expert allows one batched exchange between devices.

--- alternatives
Top-1 routing with a capacity limit (Switch), or balancing by a bias on the router logits instead of a loss, as in DeepSeek-V3.

=== template grouped-query-attention
title: Grouped-query attention with cache
group: Attention
node: rank.tfm

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class GroupedQueryAttention(nn.Module):
    def __init__(self, C, H, G):
        super().__init__()
        assert C % H == 0 and H % G == 0
        self.H, self.G, self.D = H, G, C // H
        self.q = nn.Linear(C, H * self.D, bias=False)
        self.kv = nn.Linear(C, 2 * G * self.D, bias=False)
        self.proj = nn.Linear(H * self.D, C, bias=False)

    def expand(self, t):                                              # (B, G, S, D) -> (B, H, S, D)
        B, G, S, D = t.shape
        return t[:, :, None].expand(B, G, self.H // G, S, D).reshape(B, self.H, S, D)

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.H, self.D).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, self.G, self.D).permute(2, 0, 3, 1, 4)
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        S = k.size(2)
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)
        y = F.scaled_dot_product_attention(q, self.expand(k), self.expand(v), attn_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(B, T, C)), (k, v)

--- use
x = torch.randn(1, 100, 256)
for G in (8, 2, 1):
    att = GroupedQueryAttention(C=256, H=8, G=G)
    y, cache = att(x)
    print(f'G={G}  weights {sum(p.numel() for p in att.parameters()):6d}   cached numbers {sum(t.numel() for t in cache):6d}')

--- what
Attention in which several query heads share one key-value head.

--- why
The KV cache is the main memory cost of serving. Sharing divides it by $\ax{H}/G$ and leaves the number of attention patterns unchanged.

--- how
Keys and values are produced and cached with `G` heads, and expanded to `H` heads right before the product. Consecutive query heads belong to the same group.

--- when
Standard in models meant for deployment. Existing multi-head models can be converted by averaging the key-value heads of each group, followed by some further training.

--- params
- `G`: a divisor of `H`. `H` gives multi-head, 1 gives multi-query attention. A quarter or an eighth of `H` is common.

--- mistakes
- [index] Expanding in the order 0, 1, 0, 1 instead of 0, 0, 1, 1.
- [shape] Caching the expanded tensors, which throws the saving away.

--- performance
Decoding reads a smaller cache per token, so it gains bandwidth as well as memory. Training speed hardly changes.

--- alternatives
Multi-query attention is the smallest and loses some quality. Multi-head latent attention stores one compressed vector per token and keeps all key heads distinct.

=== template int8-quantisation
title: Int8 weights for linear layers
group: Quantisation
node: digits.infer

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class Int8Linear(nn.Module):
    """Weights in int8 with one scale per output row. Arithmetic stays in floating point."""
    def __init__(self, base):
        super().__init__()
        W = base.weight.detach()
        scale = W.abs().max(dim=1, keepdim=True).values.clamp_min(1e-12) / 127
        self.register_buffer('q', (W / scale).round().clamp(-127, 127).to(torch.int8))
        self.register_buffer('scale', scale)
        self.register_buffer('bias', None if base.bias is None else base.bias.detach().clone())

    def forward(self, x):
        return F.linear(x, self.q.to(x.dtype) * self.scale.to(x.dtype), self.bias)

def quantise(model, skip=()):
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and name not in skip:
                setattr(parent, name, Int8Linear(child))
    return model

def size_in_bytes(model):
    tensors = list(model.parameters()) + list(model.buffers())
    return sum(t.numel() * t.element_size() for t in tensors)

--- use
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 256))
x = torch.randn(8, 256)
want, before = model(x).detach(), size_in_bytes(model)
quantise(model)
print(f'{before} -> {size_in_bytes(model)} bytes')
print(f'relative error {((model(x) - want).norm() / want.norm()).item():.4f}')

--- what
Stores the weights of all linear layers in 8 bits and restores them for each multiplication.

--- why
A quarter of the memory of fp32, half of bf16, with an error that rarely matters.

--- how
Each row is divided by its own scale so that its largest weight becomes 127. Rounding to integers costs at most half a step per weight. The forward pass multiplies back.

--- when
Inference when memory or bandwidth is short. Eight bits are almost always safe. Below that, test on your own task.

--- params
- `skip`: names of layers to leave alone, often the output layer.

--- mistakes
- [numerics] One scale for a whole matrix: a single outlier destroys the precision of all others.
- [dtype] Converting to int8 before clamping.
- [grad] Expecting to train the result. Quantise after training, or use quantisation-aware training.

--- performance
On a GPU this helps where reading weights is the bottleneck. Real int8 arithmetic, with quantised activations as well, also speeds up the multiplication on CPUs and phones.

--- alternatives
The `torchao` library offers int8, int4 and quantisation-aware training. `bitsandbytes`, GPTQ and AWQ for large language models, GGUF for llama.cpp.

=== template vllm-serving
title: Serve a model with vLLM
group: Inference
node: lookup.infer
runs: no
needs: a CUDA GPU and `pip install vllm`

--- code
from vllm import LLM, SamplingParams

llm = LLM(
    model='Qwen/Qwen2.5-7B-Instruct',
    dtype='bfloat16',
    max_model_len=8192,              # longest prompt plus answer
    gpu_memory_utilization=0.90,     # weights plus as many cache blocks as fit
    enable_prefix_caching=True,      # share blocks between requests with the same beginning
    tensor_parallel_size=1,          # number of GPUs that split each layer
)

params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=256, stop=['\n\n\n'])

def answer(questions, system='Answer in two sentences.'):
    chats = [[{'role': 'system', 'content': system}, {'role': 'user', 'content': q}] for q in questions]
    outputs = llm.chat(chats, params)                      # batched continuously, results in input order
    return [o.outputs[0].text for o in outputs]

--- use
for text in answer(['What is a KV cache?', 'Why is decoding limited by memory bandwidth?']):
    print(text, '\n')

# The same as a web server with an OpenAI-compatible interface:
#   vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 8192 --gpu-memory-utilization 0.90

--- what
Runs a language model for many requests at once, with paged attention and continuous batching.

--- why
A loop around `model.generate` pads batches, waits for the slowest answer and reserves far too much cache. A serving engine removes all three losses.

--- how
After loading the weights, the remaining GPU memory is cut into cache blocks. A scheduler admits requests at every step as long as blocks are free, and pauses some when they run out.

--- when
More than one user, or offline processing of many prompts. For a single user on a laptop llama.cpp is simpler.

--- params
- `max_model_len`: lower it if the cache does not fit.
- `gpu_memory_utilization`: share of the GPU that vLLM may claim.
- `quantization`: for checkpoints in AWQ, GPTQ or FP8 format.

--- mistakes
- [api] Sending a raw prompt to a chat model without its chat template. Use `llm.chat`.
- [perf] Calling `chat` in a loop with one prompt each. Pass the whole list.
- [logic] Judging speed by one request. Throughput shows only under load.

--- performance
Watch time to first token and time per output token separately. Prefix caching helps the first, a smaller batch the second.

--- alternatives
SGLang and TensorRT-LLM are engines of the same kind. Hugging Face `generate` also has a continuous batching mode. llama.cpp and Ollama serve local use.

=== template peft-finetune
title: QLoRA fine-tuning with transformers and PEFT
group: Fine-tuning
node: descend.llm
runs: no
needs: a CUDA GPU and `pip install transformers peft bitsandbytes datasets accelerate`

--- code
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)

NAME = 'Qwen/Qwen2.5-1.5B-Instruct'
tok = AutoTokenizer.from_pretrained(NAME)

model = AutoModelForCausalLM.from_pretrained(
    NAME, device_map='auto',
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16))
model = prepare_model_for_kbit_training(model)              # also switches on gradient checkpointing
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM',
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))
model.print_trainable_parameters()

def encode(ex, T_max=1024):
    prompt = tok.apply_chat_template([{'role': 'user', 'content': ex['question']}],
                                     tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)['input_ids']
    a = tok(ex['answer'] + tok.eos_token, add_special_tokens=False)['input_ids']
    ids = (p + a)[:T_max]
    return {'input_ids': ids, 'attention_mask': [1] * len(ids),
            'labels': ([-100] * len(p) + a)[:T_max]}        # learn the answer only

data = load_dataset('openai/gsm8k', 'main', split='train')
data = data.map(encode, remove_columns=data.column_names)

args = TrainingArguments(
    output_dir='adapter', num_train_epochs=1, learning_rate=2e-4, warmup_steps=50,
    per_device_train_batch_size=4, gradient_accumulation_steps=4,
    bf16=True, logging_steps=10, save_strategy='epoch', report_to='none')

trainer = Trainer(model=model, args=args, train_dataset=data,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))

--- use
row = data[0]
print(tok.decode(row['input_ids']))                          # read one example before you train
print(tok.decode([i for i in row['labels'] if i != -100]))   # exactly the part that is learned
trainer.train()
model.save_pretrained('adapter')                             # only A and B, a few megabytes

--- what
Tunes a pretrained chat model on question and answer pairs with a 4-bit base and LoRA adapters.

--- why
It is the smallest setup that works on one consumer GPU and scales to larger models by changing one name.

--- how
The base is loaded in NF4 and frozen. Adapters are placed in the attention layers. The prompt is formatted with the model's own template and hidden from the loss. The trainer handles accumulation, mixed precision and checkpoints.

--- when
Style, format or a narrow skill, with some hundreds to some ten thousand examples.

--- params
- `r`, `lora_alpha`: capacity and strength of the adapter.
- `learning_rate`: 1e-4 to 3e-4 for LoRA, ten times lower for full tuning.
- `target_modules`: names depend on the architecture. Print the model to see them.

--- mistakes
- [mask] Labels on the prompt.
- [logic] Text without the chat template, or with the template of another model.
- [math] Merging the adapter into the 4-bit weights. Load the base in 16 bits for that.

--- performance
Memory is mostly activations. Halve the batch and double the accumulation before you shorten the texts.

--- alternatives
TRL's `SFTTrainer` wraps these steps. Axolotl and torchtune work from configuration files, Unsloth has faster kernels for single GPUs.
