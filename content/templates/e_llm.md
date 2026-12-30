=== template modern-transformer-block
title: Modern transformer block
group: Transformers
node: compose.tfm

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

def rotate(x, cos, sin):                                   # x: (B, H, T, D)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)

class Attention(nn.Module):
    def __init__(self, C, H, G):
        super().__init__()
        assert C % H == 0 and H % G == 0
        self.H, self.G, self.D = H, G, C // H
        self.q = nn.Linear(C, C, bias=False)
        self.k = nn.Linear(C, G * self.D, bias=False)
        self.v = nn.Linear(C, G * self.D, bias=False)
        self.proj = nn.Linear(C, C, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.H, self.D).transpose(1, 2)
        k = self.k(x).view(B, T, self.G, self.D).transpose(1, 2)
        v = self.v(x).view(B, T, self.G, self.D).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        k, v = (t.repeat_interleave(self.H // self.G, dim=1) for t in (k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))

class SwiGLU(nn.Module):
    def __init__(self, C, hidden):
        super().__init__()
        self.gate, self.up = nn.Linear(C, hidden, bias=False), nn.Linear(C, hidden, bias=False)
        self.down = nn.Linear(hidden, C, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

class Block(nn.Module):
    def __init__(self, C, H, G, hidden):
        super().__init__()
        self.norm1, self.att = nn.RMSNorm(C), Attention(C, H, G)
        self.norm2, self.ffn = nn.RMSNorm(C), SwiGLU(C, hidden)

    def forward(self, x, cos, sin):
        x = x + self.att(self.norm1(x), cos, sin)
        return x + self.ffn(self.norm2(x))

--- use
C, H, T = 64, 4, 10
D = C // H
ang = torch.arange(T)[:, None] * 10000.0 ** (-torch.arange(0, D, 2) / D)      # (T, D/2)
block = Block(C, H, G=2, hidden=176)
print(block(torch.randn(2, T, C), ang.cos(), ang.sin()).shape)
print(sum(p.numel() for p in block.parameters()), 'parameters')

--- what
One layer of a current decoder: pre-norm with RMSNorm, grouped-query attention with rotary positions, and a SwiGLU feed-forward net.

--- why
This combination became the common base of open language models after Llama. Each part is a small, tested improvement over the 2017 block, and all are easy to compute.

--- how
Both branches read a normalised copy of the stream and add their result to it. Angles are computed once per forward pass and shared by all layers. Keys and values use `G` heads and are repeated to match the `H` query heads.

--- when
The default for any new autoregressive model. For encoders set `is_causal=False`. For images use two-dimensional rotary angles or learned positions.

--- params
- `C`: width. `H`: query heads, with $D$ often 64 to 128.
- `G`: key-value heads. `G=H` is multi-head, `G=1` is multi-query attention.
- `hidden`: about $\tfrac{8}{3}\ax{C}$, rounded up to a multiple of 64 or 256.

--- mistakes
- [math] Putting a norm on the stream itself, which blocks the identity path.
- [index] `repeat` instead of `repeat_interleave` for groups.
- [init] Forgetting to scale the initial weights of `proj` and `down` by $1/\sqrt{2L}$ in deep models.

--- performance
Attention weights are never stored when the fused kernel is used. Most of the weights sit in the feed-forward net. In a compiled model replace `repeat_interleave` by `expand` to avoid a copy.

--- alternatives
LayerNorm and GELU work nearly as well. Multi-head latent attention shrinks the cache further. Some models normalise queries and keys, or add a second norm after each branch, for more stable training.

=== template rotary-embedding
title: Rotary position embedding (RoPE)
group: Positions
node: place.tfm

--- code
import torch
import torch.nn as nn

class Rotary(nn.Module):
    def __init__(self, D, T_max, base=10000.0):
        super().__init__()
        assert D % 2 == 0, 'the head size must be even'
        theta = base ** (-torch.arange(0, D, 2, dtype=torch.float32) / D)
        ang = torch.outer(torch.arange(T_max, dtype=torch.float32), theta)     # (T_max, D/2)
        self.register_buffer('cos', ang.cos(), persistent=False)
        self.register_buffer('sin', ang.sin(), persistent=False)

    def forward(self, x, offset=0):
        """x: (..., T, D). offset is the position of the first token."""
        T = x.size(-2)
        cos, sin = self.cos[offset:offset + T], self.sin[offset:offset + T]
        a, b = x.float()[..., 0::2], x.float()[..., 1::2]
        y = torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)
        return y.to(x.dtype)

--- use
rope = Rotary(D=16, T_max=512)
q, k = torch.randn(1, 1, 16), torch.randn(1, 1, 16)
score = lambda s, t: (rope(q, offset=s) * rope(k, offset=t)).sum().item()
print(f'{score(3, 8):.4f}  {score(203, 208):.4f}  {score(3, 9):.4f}')

--- what
Rotates pairs of features in queries and keys by an angle proportional to their position. The dot product then depends on content and on the distance between the tokens.

--- why
Relative positions without extra weights, without a table that ends, and without touching the residual stream or the values.

--- how
Each pair has its own speed, from one radian per token down to almost none. Cosines and sines are precomputed as buffers, so they move with the model but are not saved. The rotation runs in 32 bits even under mixed precision.

--- when
Decoder models of any size. Apply it inside every attention layer, after the split into heads.

--- params
- `D`: size of one head, not of the model.
- `base`: 10000 originally. Models for long contexts use larger values, for example 500000.
- `offset`: number of cached tokens during generation.

--- mistakes
- [index] Leaving `offset` at 0 while decoding with a cache.
- [index] Mixing the interleaved pairing used here with the "first half, second half" pairing of other code bases. Weights are not interchangeable without a permutation.
- [dtype] Computing angles in 16 bits, where large positions lose precision.

--- performance
Two multiplications and one addition per feature, negligible beside the attention itself. Keys can be cached after the rotation.

--- alternatives
ALiBi adds a linear penalty to the scores. Learned tables suit short, fixed lengths. For longer contexts, divide the positions (interpolation), raise the base (NTK-aware) or use YaRN.

=== template gpt-model
title: GPT language model
group: Language models
node: compose.llm

--- code
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class Config:
    V: int = 256        # vocabulary
    C: int = 64         # width
    H: int = 4          # heads
    L: int = 2          # layers
    T: int = 64         # longest context

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.H = c.H
        self.norm1, self.norm2 = nn.LayerNorm(c.C), nn.LayerNorm(c.C)
        self.qkv, self.proj = nn.Linear(c.C, 3 * c.C), nn.Linear(c.C, c.C)
        self.up, self.down = nn.Linear(c.C, 4 * c.C), nn.Linear(4 * c.C, c.C)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = (t.view(B, T, self.H, -1).transpose(1, 2) for t in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.down(F.gelu(self.up(self.norm2(x))))

class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok, self.pos = nn.Embedding(c.V, c.C), nn.Embedding(c.T, c.C)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.L)])
        self.norm = nn.LayerNorm(c.C)
        self.head = nn.Linear(c.C, c.V, bias=False)
        self.head.weight = self.tok.weight                                   # tied
        self.apply(self._init)
        for name, p in self.named_parameters():                              # layers that write to the stream
            if name.endswith(('proj.weight', 'down.weight')):
                nn.init.normal_(p, std=0.02 / (2 * c.L) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        T = idx.size(1)
        assert T <= self.c.T, f'{T} tokens exceed the context of {self.c.T}'
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        if targets is None:
            return self.head(x[:, -1:]), None                                # only the last position is needed
        logits = self.head(x)
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)

--- use
model = GPT(Config())
x = torch.randint(256, (4, 33))
logits, loss = model(x[:, :-1], x[:, 1:])
print(tuple(logits.shape), f'loss {loss.item():.2f}, ln(256) = 5.55')
print(sum(p.numel() for p in model.parameters()), 'parameters')

--- what
A complete decoder-only language model in the style of GPT-2: learned positions, pre-norm blocks, tied output layer.

--- why
It is the reference point for every variation. Small enough to read in one sitting, and close enough to GPT-2 that its published weights fit after renaming and transposing.

--- how
Ids become vectors, positions are added, blocks refine them, and the embedding table scores the result. Without targets only the last position is projected, which saves most of the output layer during generation.

--- when
Learning, small experiments, and as a baseline. For a new serious model start from the modern block with RMSNorm, RoPE and grouped queries.

--- params
- `C`, `L`, `H`: 768, 12, 12 for GPT-2 small.
- `V`: round up to a multiple of 64 for faster matrix products.
- `T`: fixed by the learned position table.

--- mistakes
- [init] Default embedding initialisation gives a first loss far above $\ln \ax{V}$.
- [api] Creating the optimiser before moving or tying the weights.
- [index] Shifting the targets both in the data loader and in the model.

--- performance
About $12\ax{C}^2$ weights per block. With mixed precision, a fused attention kernel and `torch.compile` this model trains several times faster than a naive version.

--- alternatives
`transformers.AutoModelForCausalLM` for pretrained weights. nanoGPT and its successor nanochat for a minimal training code base.

=== template bpe-tokeniser
title: Byte-level BPE tokeniser
group: Tokenisers
node: embed.llm

--- code
import re
from collections import Counter

class BPE:
    # letters with an optional leading space, digits, other symbols, white space
    SPLIT = re.compile(r" ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+|_+|\s+")

    def __init__(self, special=('<|end|>',)):
        self.merges = {}                                          # (a, b) -> new id
        self.bytes = {i: bytes([i]) for i in range(256)}
        self.special_names = special
        self.special = {}
        self.cache = {}

    @staticmethod
    def _merge(ids, pair, new):
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                out.append(new); i += 2
            else:
                out.append(ids[i]); i += 1
        return tuple(out)

    def train(self, text, vocab_size):
        words = Counter(tuple(w.encode('utf-8')) for w in self.SPLIT.findall(text))
        while 256 + len(self.merges) + len(self.special_names) < vocab_size:
            pairs = Counter()
            for w, n in words.items():                            # each distinct word is counted once
                for p in zip(w, w[1:]):
                    pairs[p] += n
            if not pairs:
                break
            pair, new = max(pairs, key=lambda p: (pairs[p], p)), 256 + len(self.merges)
            self.merges[pair] = new
            self.bytes[new] = self.bytes[pair[0]] + self.bytes[pair[1]]
            merged = Counter()
            for w, n in words.items():
                merged[self._merge(w, pair, new)] += n
            words = merged
        for s in self.special_names:
            self.special[s] = 256 + len(self.merges) + len(self.special)
        return self

    def _word(self, w):
        if w not in self.cache:
            ids = tuple(w.encode('utf-8'))
            while len(ids) > 1:
                pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, 1 << 60))
                if pair not in self.merges:
                    break
                ids = self._merge(ids, pair, self.merges[pair])
            self.cache[w] = ids
        return self.cache[w]

    def encode(self, text):
        """Special tokens in the text are treated as ordinary characters."""
        return [i for w in self.SPLIT.findall(text) for i in self._word(w)]

    def decode(self, ids):
        names = {i: s.encode() for s, i in self.special.items()}
        return b''.join(names.get(i) or self.bytes[i] for i in ids).decode('utf-8', errors='replace')

--- use
text = 'the cat sat on the mat and the hat sat on the cat. ' * 5
tok = BPE().train(text, vocab_size=280)
ids = tok.encode('the cat sat, twice')
print(ids)
print([tok.decode([i]) for i in ids])
print(tok.decode(ids + [tok.special['<|end|>']]))

--- what
Trains a vocabulary of byte sequences by repeated merging, and turns text into ids and back without loss.

--- why
Words are too many, characters too short. BPE gives frequent strings one id and spells rare ones, so no input is ever unknown.

--- how
Text is first split into word-like chunks, and merges never cross a chunk. Training counts each distinct chunk once with its frequency. Encoding applies merges in the order in which they were learned. A cache makes repeated words cheap.

--- when
To understand tokenisers, or for special data such as chemical formulas or logs. For ordinary text use the tokeniser that belongs to your pretrained model.

--- params
- `vocab_size`: includes 256 bytes and the special tokens. Typical values are 32 000 to 200 000.
- `special`: control tokens, added after training and never produced by `encode`.

--- mistakes
- [logic] Encoding user text with special tokens enabled lets users forge conversation turns.
- [index] Decoding token by token breaks characters that span several tokens.
- [logic] Training the tokeniser on other data than the model. Some tokens then never occur in training.

--- performance
This version recounts all pairs for each merge. Production trainers update only the counts around a merge and run in Rust.

--- alternatives
`tokenizers` from Hugging Face for training, `tiktoken` for fast encoding, SentencePiece for unigram models. Byte-level models drop the tokeniser altogether and pay with longer sequences.

=== template generation-loop
title: Text generation loop
group: Inference
node: next.infer

--- code
import torch

@torch.inference_mode()
def generate(model, ids, max_new, T_max, eos=None, pad=0, temperature=1.0, top_p=None, generator=None):
    """model(ids) -> (B, T, V) logits. Prompts of different length must be padded on the left."""
    done = torch.zeros(ids.size(0), dtype=torch.bool, device=ids.device)
    for _ in range(max_new):
        logits = model(ids[:, -T_max:])[:, -1].float()                  # (B, V)
        if temperature == 0:
            nxt = logits.argmax(-1)
        else:
            p, order = (logits / temperature).softmax(-1).sort(dim=-1, descending=True)
            if top_p is not None:
                p = p.masked_fill(p.cumsum(-1) - p >= top_p, 0.0)       # keep the token that crosses the line
            pick = torch.multinomial(p, 1, generator=generator)         # normalises by itself
            nxt = order.gather(-1, pick).squeeze(-1)
        nxt = nxt.masked_fill(done, pad)
        ids = torch.cat([ids, nxt[:, None]], dim=1)
        if eos is not None:
            done |= nxt == eos
            if done.all():
                break
    return ids

--- use
V = 12
step = lambda ids: 4.0 * torch.nn.functional.one_hot((ids + 1) % V, V).float()    # likes to count
torch.manual_seed(0)
prompt = torch.tensor([[1, 2, 3], [7, 8, 9]])
print(generate(step, prompt, 6, T_max=8, eos=11, temperature=0))
print(generate(step, prompt, 6, T_max=8, eos=11, temperature=1.0, top_p=0.9))

--- what
Extends a batch of prompts token by token, with temperature, nucleus sampling and early stopping per row.

--- why
A language model only returns distributions. This loop makes choices and feeds them back.

--- how
Each round predicts the next token from the last position, filters in sorted order, draws, and maps the drawn rank back to a token id. Finished rows receive padding until all are done.

--- when
Small models, tests and teaching. With more than a few hundred tokens add a KV cache, because this version runs the whole text at each step.

--- params
- `temperature`: 0 for greedy, 0.7 to 1 for text.
- `top_p`: 0.9 to 0.95 is common.
- `T_max`: the longest context the model accepts.

--- mistakes
- [index] Right-padded prompts: the last position is then padding.
- [api] Forgetting `model.eval()`, so that dropout stays active.
- [math] Applying the filter before the temperature.

--- performance
Cost grows with the square of the length without a cache. With one, the prompt is processed once and each new token costs a single step.

--- alternatives
`model.generate` in transformers, vLLM or SGLang for serving, llama.cpp for local use. Beam search for translation, constrained decoding for JSON.

=== template kv-cache
title: Preallocated KV cache
group: Inference
node: trade.infer

--- code
import torch
import torch.nn as nn
import torch.nn.functional as F

class KVCache:
    """Fixed memory for one layer. No copies while the text grows."""
    def __init__(self, B, G, T_max, D, dtype=torch.float32, device=None):
        self.k = torch.zeros(B, G, T_max, D, dtype=dtype, device=device)
        self.v = torch.zeros(B, G, T_max, D, dtype=dtype, device=device)
        self.T = 0

    def append(self, k, v):                                       # (B, G, t, D)
        end = self.T + k.size(2)
        if end > self.k.size(2):
            raise ValueError(f'the cache holds {self.k.size(2)} tokens, {end} are needed')
        self.k[:, :, self.T:end], self.v[:, :, self.T:end] = k, v
        self.T = end
        return self.k[:, :, :end], self.v[:, :, :end]             # views, not copies

    def truncate(self, T):                                        # used by speculative decoding
        self.T = min(self.T, T)

class CausalAttention(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.H = H
        self.qkv, self.proj = nn.Linear(C, 3 * C, bias=False), nn.Linear(C, C, bias=False)

    def forward(self, x, cache=None):
        B, t, C = x.shape
        q, k, v = (z.view(B, t, self.H, -1).transpose(1, 2) for z in self.qkv(x).chunk(3, dim=-1))
        if cache is not None:
            k, v = cache.append(k, v)
        S = k.size(2)
        mask = None if t == 1 else torch.ones(t, S, dtype=torch.bool, device=x.device).tril(S - t)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(B, t, C))

--- use
torch.manual_seed(0)
att, x = CausalAttention(32, 4), torch.randn(1, 12, 32)
with torch.no_grad():
    cache = KVCache(B=1, G=4, T_max=64, D=8)
    parts = [att(x[:, :8], cache)] + [att(x[:, i:i + 1], cache) for i in range(8, 12)]   # prefill, then decode
    print('equal to one full pass:', torch.allclose(torch.cat(parts, 1), att(x), atol=1e-5))
print(cache.T, 'tokens cached,', cache.k.numel() * 8, 'bytes reserved')

--- what
Stores keys and values of past tokens in memory that is allocated once, so that each new token needs only its own forward pass.

--- why
Without it, generating $N$ tokens costs about $N^2/2$ token passes. With it, $N$.

--- how
`append` writes into the next free slice and returns views of the filled part. The mask is a triangle shifted right by the number of cached tokens. A single new token needs no mask.

--- when
Every autoregressive generation. Never in training, where all positions are computed at once.

--- params
- `G`: key-value heads, fewer than the query heads in grouped attention.
- `T_max`: prompt plus the longest answer.
- `dtype`: the precision of the model. 8-bit caches exist.

--- mistakes
- [mask] `is_causal=True` with cached keys aligns the triangle to the wrong corner.
- [index] Positions must continue at `cache.T`, not restart at 0.
- [grad] Building the cache with gradients enabled keeps the graph of every step alive.

--- performance
Size: $2\,L\,G\,D\,\ax{T}$ numbers per sequence. A fixed shape also lets `torch.compile` reuse one compiled graph.

--- alternatives
Paged caches for many users (vLLM), sliding windows with a ring buffer, latent caches as in multi-head latent attention, prefix caches shared between requests.
