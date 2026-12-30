# Authoring contract

Low Rank teaches deep learning as a **low-rank matrix**: 26 ideas (rows) at work in 15 territories (columns). See `graph.txt`. A learner meets an idea deeply **once**. Every later node in that row is an *application* that takes a fraction of the time, because it starts from what they already know.

Read `sessions/a_core.md`, `problems/a_core.md`, `templates/a_core.md`, `papers/a_core.md` and `cards/a_core.md` before writing. They set the bar for quality, tone, length and format.

## Rules for teaching

1. **Every minute must count.** If a sentence neither changes what the learner predicts nor what they can build, delete it.
2. **Act first.** Open with a prediction or a puzzle whenever the learner can make a sensible guess. Explain after the attempt.
3. **Never explain an idea twice.** If the row was introduced in an earlier column, say in one line what is the same, then spend the time on what is *different*. Prerequisites are guaranteed by the graph; build on them.
4. **Vary the form.** Choose the blocks that suit the concept. Two sessions in a row must not have the same skeleton.
5. **Wrong options are diagnoses.** Each wrong answer names a real misconception, and its feedback explains why it is tempting and wrong. Never write "Incorrect".
6. **Concrete first.** Small numbers the learner can check in the head, then the formula, then the code.
7. **Evidence over claims.** After writing a code block, run `show` and read the real output. The text must match it. Never state a result the code did not produce. The device may differ in the last digits, so do not quote many decimals.
8. **Fade the help.** Within a cluster go predict, complete, component, scratch, torch, debug, optimize, combine, blind.
9. **Be honest about compute.** Everything that runs must run on a phone CPU in seconds. GPU and multi-GPU topics are taught with simulation, arithmetic and code reading, and are labelled as such.

## Rules for writing

- Plain, direct English. Short sentences. Talk to the learner as "you". No hype, no exclamation marks, no emoji, **no em dashes** (the checker rejects them).
- British spelling in prose (optimiser, normalisation, colour), American in code.
- Markdown subset in prose: paragraphs, `- ` lists, `**bold**`, `*italic*`, `` `code` ``, `$inline$`, `$$display$$`. No headings, no links, no images, no fenced code except inside `predict`.
- TeX is rendered by JLaTeXMath: standard LaTeX maths. Use `\mathrm{softmax}`, `\begin{pmatrix}`, `\frac`, `\sqrt`, `\text{}`. No `\operatorname`, no `\mathop`, no `align` environments (write several `$$` lines instead). Keep a display formula narrow enough for a phone, about 45 characters of visible maths.
- **Axis letters are colour-coded across the whole app.** Use these names in code and comments: `B` batch, `T` time (sequence length), `C` channels or features, `H` heads, `V` vocabulary or classes, `h, w` image height and width. In TeX write `\ax{T}` for an axis letter in its colour. Annotate shapes in comments as `# (B, T, C)`.

## Runtime

Python 3.8 with torch 1.8.1 and numpy 1.19.5 (this is what runs on Android). `from __future__ import annotations` is active, so `list[int]` and `X | None` are fine in annotations. No `match`, no `torch.compile`, `torch.func`, `torch.vmap`, `Tensor.scatter_reduce`, `nn.MultiheadAttention(batch_first=)`, `cross_entropy(label_smoothing=)`. Back-ported and available: `F.scaled_dot_product_attention` (with `is_causal`, `attn_mask`, `scale`), `torch.inference_mode`, `torch.concat`, `nn.RMSNorm`, `Tensor.mT`. Available natively: `F.silu`, `F.gelu` (no `approximate=`), `torch.einsum`, `torch.linalg.svd/eigh/qr/solve/norm`, `torch.fft`, `nn.functional.one_hot`, `torch.optim.AdamW`.

`import lab` gives: `lab.log(step, name=value)` live curves, `lab.show(tensor, name)` heat grid, `lab.model(model, *inputs)` module map with shapes, `lab.sweep(fn, lr=[...])` where fn returns a list of numbers, `lab.profile(fn)`, `lab.text()` 120 KB of Shakespeare (61 characters), `lab.digits(split)` 8x8 digits `(N,1,8,8)` with 1500 train and 297 test, `lab.moons(n)`.

A code block must finish in under 8 s here, preferably under 2 s, and must print or plot something. Every code block is self-contained (own imports).

## Format

One file holds many items. An item starts with `=== kind id`, then `key: value` lines, a blank line, then sections that start with `--- name`.

**session**: `title`, `teaches` (1 to 5 nodes), `minutes` (honest), `hook` (max 45 words). Then blocks in order. Limits: a `text` block has at most 130 words, never more than two passive blocks (`text`, `compare`) in a row, at least half of all blocks active. Aim for 8 to 14 blocks. Any block except text may carry `node="idea.land"` to say which node its evidence counts for; the default is the first taught node.

- `--- text`
- `--- predict`: `q:` line, then options `- [x] text :: feedback` and `- [ ] text :: feedback | tag`. Code can go in a fenced block between `q:` and the options. Do not always put the right option in the same place.
- `--- number`: `q:`, `answer:` (Python expression), optional `tol:` and `unit:`, `why:`
- `--- code title="..."`: runnable. Add `run="no"` only for code that needs a GPU or several processes.
- `--- fill`: `q:`, `why:`, then code with `[[answer||other accepted answer]]`. The first answer is the one that is executed.
- `--- parsons`: `q:`, `why:`, then 3 to 14 lines in the correct order. The line order must be the only sensible one. Distractor lines start with `#x `.
- `--- shapes`: `q:`, `why:`, optional setup lines, then rows `expression -> 2, 3`. `torch`, `nn`, `F` are already imported.
- `--- bug`: `q:`, `fix:` (the corrected line without indentation), `why:`, `tag:`, then code with exactly one line ending in `#!`. The fixed program is executed.
- `--- lab <id>`: a mission in at most 90 words. Say what to change and what to look for.
- `--- reflect`: `q:`, `model:` (a model answer the learner compares with their own)
- `--- compare`: a markdown table, at most 4 columns, short cells
- `--- problem <id>`: a coding problem as the gate. Every session should end with, or contain, at least one.

A value after `q:`, `why:`, `model:` and so on continues on following lines when they are indented by two spaces.

**paper**: like a session, plus `authors`, `year`, `url`. Structure it as real research engineering: first pass (what would you not have predicted?), the equations annotated with axes, staged implementation through `problem` blocks (each problem has `paper: <paper id>`), a miniature reproduction with an ablation, a diagnosis of the gap between your result and the paper's, limits, and an idea to test. Write in your own words. Never quote more than one short sentence.

**problem**: headers `title`, `node` (primary), `also` (others it exercises), `stage` (one of the nine above), `load: concept/code` (each 1 to 5: how many ideas must be held at once, how much code must be organised), `minutes`, `tags` (which mistakes it is likely to provoke), optional `paper`. Sections: `brief` (max 220 words: the task, signatures, shapes, constraints), `goals`, `starter`, `solution`, `tests`, `hints` (2 to 4, progressive, the last one nearly gives it away), `why` (the mathematics), `walkthrough`, `mistakes` (bullets starting with `[tag]`), optional `faster`, optional `further`, and optional `--- wrong <tag>` with a plausible wrong solution that must fail and be diagnosed with that tag. Give at least every second problem a `wrong` variant.

Tests are `def test_name():` (shown) and `def hidden_name():` (hidden), at least one of each. The learner's names are in scope, `ref.name` is your solution, `torch`, `nn`, `F` exist only if the starter imports them, so import in the starter what the tests need. Helpers: `close(got, want, tol=1e-4, msg='')` diagnoses transposes, signs, scale factors, offsets and nans by itself; `shape(x, (2, 3), msg)`; `eq(got, want, msg)`; `true(cond, msg, tag)`; `raises(fn, Exc)`; `ops(fn)` counts dispatched torch operations, which is the reliable way to test that something is vectorised. Never test wall-clock time. Seeds are reset to 0 before each test. A failing message must tell the learner what is wrong. For `debug` problems the starter is a plausible, broken implementation. For `complete` problems the starter has gaps. For `optimize` problems the starter is correct but slow, and a test with `ops` fails it.

**template** (handbook): `title`, `group`, `node`, optional `runs: no` with `needs: ...`. Sections `code`, `use` (a short example that prints), `what`, `why`, `how`, `when`, `params`, `mistakes`, `performance`, `alternatives`. Each prose section has at most 110 words. Idiomatic, current, production-grade PyTorch. When current PyTorch has a better API than 1.8.1, show code that runs here and name the modern API under `alternatives`.

**cards**: `=== cards <node>` then `? [facet] question` and `= answer`. Facets: `explain`, `derive`, `build`, `fix`. A card asks for one thing, needs thought, and is answerable in 15 seconds. 2 to 4 per node.

Groups for templates: Tensors, Layers, Activations, Losses, Optimisers, Normalisation, Training, Evaluation, Checkpointing, Vision, Attention, Transformers, Positions, Tokenisers, Language models, Generative, Multimodal, Fine-tuning, Quantisation, Precision, Distributed, Inference, Profiling, Data, Research.

Tags: shape, view, index, dtype, numerics, sign, grad, api, logic, math, concept, init, mask, perf, leak.

## Labs you can send the learner to

| id | what the learner can do there |
|---|---|
| matmul | step through a matrix product, change the three sizes, break the shared axis |
| broadcast | type two shapes, see them right-aligned, stretched or rejected |
| strides | see one block of memory read through view, transpose, slice, expand, reshape |
| autograd | edit leaf values of a small expression graph, run it forward, push gradients back node by node |
| gradflow | choose depth, activation, initial scale, residuals, norm; see signal and gradient size in every layer |
| activations | compare functions and their slopes, drag the input |
| losses | drag a logit, compare cross-entropy, squared error, hinge and their gradients |
| optimizers | race SGD, momentum, RMSProp, Adam on several landscapes, change learning rate and betas |
| playground | train a small network live on 2D data, change width, depth, activation, rate, regularisation |
| conv | edit a kernel, stride, padding, dilation; see the output and its size |
| receptive | stack conv and pool layers, see the region one output unit can see |
| embedding | drag vectors, compare dot product, cosine and distance, do analogies |
| attention | drag queries and keys, change temperature, mask and heads, see the weights and the blend |
| block | set B, T, C, H, V, layers; see every shape, parameter count and FLOP of a transformer |
| positions | sinusoids, RoPE rotation, ALiBi bias; see similarity against distance |
| bpe | type text, merge pair by pair, watch the token count fall |
| kvcache | decode step by step with and without a cache, count work and memory, compare MHA, GQA, MQA |
| diffusion | add noise step by step to 2D data, then reverse it, change steps and schedule |
| latent | walk through a 2D latent space, change the KL weight |
| lowrank | reconstruct an image or matrix from its top r singular directions, count parameters |
| quant | round weights to n bits, symmetric or not, per tensor or per channel, see the error |
| floats | flip the bits of fp32, bf16 and fp16 numbers, see range and spacing |
| memory | set a model, batch, precision, optimiser, checkpointing, LoRA; see where training memory goes |
| roofline | set bandwidth and peak compute, place operations, see which limit binds, fuse operations |
| parallel | split a transformer over GPUs by data, tensor, pipeline or ZeRO; see memory and traffic, step a ring all-reduce |
| sampling | shape a next-token distribution with temperature, top-k, top-p, then draw |
| schedule | shape warmup, cosine, step and linear schedules, see the effect on a noisy quadratic |
| gates | set the write, keep and read gates of an LSTM step by step, see the cell and the influence of each input |
| gan | train a 1D generator and discriminator live, change D steps, rate and loss, count the modes |
| graph | pass messages on a small graph, change links, depth and aggregation, see over-smoothing |
| gridworld | train a tabular agent with Q-learning or REINFORCE, change walls, exploration, discount, slip |
| normaxis | switch batch, layer, instance, group and RMS norm on one (B, C, T) block and see which cells share statistics |

## Checking

    tools/.venv38/bin/python tools/content.py check content/problems/b_python.md      # one or more files or ids
    tools/.venv38/bin/python tools/content.py show some-session-id                    # recorded outputs

Checks run every solution, starter, wrong variant, fill, parsons, bug and shape. Results are cached, so rerun freely. Only one checker runs at a time on this machine (it waits for the others), and memory is scarce, so check file by file and do not start other heavy processes.
