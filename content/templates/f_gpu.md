=== template amp-training-step
title: Mixed precision training step on a GPU
group: Precision
node: digits.gpu
runs: no
needs: a CUDA GPU

--- code
import torch

torch.backends.cuda.matmul.allow_tf32 = True            # fast fp32 matmuls where a few bits do not matter

def make_scaler(dtype):
    # only fp16 has too little range. With bf16 the scaler does nothing
    return torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)

def train_step(model, batch, loss_fn, opt, scaler, dtype=torch.bfloat16, max_norm=1.0, accumulate=1):
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for x, y in batch.chunks(accumulate):
        with torch.autocast('cuda', dtype=dtype):        # forward pass and loss only
            loss = loss_fn(model(x), y) / accumulate
        scaler.scale(loss).backward()                    # outside autocast
        total += loss.detach()
    scaler.unscale_(opt)                                 # the norm must see true gradients
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    scaler.step(opt)                                     # skipped if a gradient is inf or nan
    scaler.update()
    return total, norm                                   # tensors: call .item() only when you log

--- use
model = torch.nn.Linear(512, 512).cuda()                 # the weights stay in fp32
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
scaler = make_scaler(torch.bfloat16)

class Batch:
    def __init__(self, x, y): self.x, self.y = x, y
    def chunks(self, n): return zip(self.x.chunk(n), self.y.chunk(n))

batch = Batch(torch.randn(64, 512, device='cuda'), torch.randn(64, 512, device='cuda'))
loss, norm = train_step(model, batch, torch.nn.functional.mse_loss, opt, scaler, accumulate=4)
print(loss.item(), norm.item())

--- what
One optimiser step in 16-bit arithmetic with fp32 weights, gradient accumulation and clipping.

--- why
Matrix products run several times faster in 16 bits, and activations take half the memory. The weights stay in fp32, because small updates would be rounded away.

--- how
`autocast` picks a type for each operation: matrix products in 16 bits, losses and sums that need precision in fp32. For fp16 the scaler multiplies the loss, so that small gradients do not become zero, and divides again before the step.

--- when
By default for every training run on a recent GPU. Take bf16 if the hardware has it (Ampere or later). Use fp16 with the scaler only on older cards.

--- params
- `dtype`: `torch.bfloat16`, or `torch.float16` on older GPUs.
- `accumulate`: number of micro-batches per optimiser step.
- `max_norm`: clip the gradient norm. 1.0 is a common value.

--- mistakes
- [dtype] Calling `model.half()` for training. The weights themselves then lose small updates.
- [grad] Clipping before `unscale_`. The threshold is then compared with scaled gradients.
- [perf] Calling `loss.item()` in each step, which drains the queue of the GPU.

--- performance
Use `fused=True` in AdamW and keep tensor sizes at multiples of 8, or better 64. If a loss turns into `nan`, first run the same batch in fp32 to separate a precision problem from a bug.

--- alternatives
Pure bf16 weights save more memory, but need care with small updates. fp8 training on recent GPUs goes through NVIDIA's Transformer Engine. In PyTorch before 2.3 the names were `torch.cuda.amp.autocast` and `torch.cuda.amp.GradScaler`.

=== template torch-compile
title: torch.compile, used so that it helps
group: Profiling
node: compose.gpu
runs: no
needs: PyTorch 2.x and a CUDA GPU

--- code
import torch

def compile_blocks(model, **kw):
    """Compile each transformer block on its own: short compile time, no break in between."""
    for block in model.blocks:
        block.compile(**kw)                              # in place, so names in the state dict stay
    return model

def pad_to(x, multiple=128, value=0):
    """Few distinct lengths mean few compilations."""
    T = x.size(1)
    return torch.nn.functional.pad(x, (0, -T % multiple), value=value)

def report_breaks(fn, *args):
    e = torch._dynamo.explain(fn)(*args)
    print('graphs', e.graph_count, ' breaks', e.graph_break_count)
    for r in e.break_reasons:
        print('  ', r.reason)

--- use
class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [torch.nn.Sequential(torch.nn.Linear(256, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 256)) for _ in range(4)])
    def forward(self, x):
        for b in self.blocks:
            x = x + b(x)
        return x

model = Tiny().cuda()
x = torch.randn(8, 100, 256, device='cuda')
report_breaks(model, x)
compile_blocks(model, dynamic=False)
model(x); model(x)                                       # slow once, then fast
model(x[:, :64])                                         # a new length compiles again
ids = torch.randint(0, 100, (8, 100))
print(pad_to(ids).shape)                                 # (8, 128): pad token ids before the model

--- what
Three helpers around `torch.compile`: compile block by block, limit the number of input shapes, and list what breaks the graph.

--- why
The compiler fuses chains of elementwise operations into single kernels and removes Python overhead. It fails quietly: with many graph breaks or shapes, you pay for compilation and gain nothing.

--- how
The first call traces the Python code into a graph and generates kernels. Guards check that the assumptions still hold, such as shapes and types. If one fails, the code is compiled again.

--- when
Models with many elementwise steps and long runs with stable shapes. Skip it while debugging, and for scripts that finish in a minute.

--- params
- `dynamic`: `False` for fixed shapes, `True` for one kernel that serves many.
- `mode`: `'default'`, `'reduce-overhead'` for small batches, `'max-autotune'` for long runs.
- `fullgraph=True`: raise an error at a graph break instead of accepting it.

--- mistakes
- [perf] Timing the first calls. They contain the compilation.
- [perf] `print`, `.item()` or an `if` on a tensor value inside `forward`. Each one breaks the graph.
- [api] Saving the state dict of `torch.compile(model)`. Its keys start with `_orig_mod.`. The in-place `module.compile()` avoids this.

--- performance
Expect little if a few large matrix products dominate, since these already run in tuned kernels. The gain is largest for many light operations.

--- alternatives
`torch.export` captures a full graph for deployment. In JAX, `jit` plays the same role. For one hot function a hand-written Triton kernel can beat the compiler.

=== template triton-fused-elementwise
title: A fused elementwise kernel in Triton
group: Profiling
node: compose.gpu
runs: no
needs: a CUDA GPU and the triton package

--- code
import torch
import triton
import triton.language as tl

@triton.jit
def swiglu_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    """out = silu(a) * b, with one read of each input and one write."""
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)             # addresses of this block
    mask = offs < n                                      # the last block may stick out
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = a / (1.0 + tl.exp(-a)) * b                     # everything here stays in registers
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

def swiglu(a, b, block=1024):
    assert a.shape == b.shape and a.dtype == b.dtype
    a, b = a.contiguous(), b.contiguous()                # the kernel walks through memory in order
    out = torch.empty_like(a)
    n = a.numel()
    grid = (triton.cdiv(n, block),)                      # number of programs, rounded up
    swiglu_kernel[grid](a, b, out, n, BLOCK=block)
    return out

--- use
a = torch.randn(64, 1000, device='cuda', dtype=torch.bfloat16)
b = torch.randn_like(a)
want = (torch.nn.functional.silu(a.float()) * b.float()).to(a.dtype)
print((swiglu(a, b) - want).abs().max().item())          # rounding level

--- what
Computes `silu(a) * b` in one GPU kernel instead of two or more.

--- why
Each separate elementwise kernel reads its inputs from main memory and writes its result back. Fused, there are two reads and one write in total.

--- how
Triton launches one program per block of `BLOCK` elements. `tl.load` fetches a whole block into registers. The arithmetic is written for blocks, and the compiler maps it to warps and threads. The mask protects the memory behind the last element.

--- when
A profile shows many light kernels in a row, and `torch.compile` does not merge them. Write the plain PyTorch version first and keep it as the test.

--- params
- `BLOCK`: a power of two, fixed at compile time. Try 256 to 4096.
- `grid`: how many programs run. One axis is enough for elementwise work.

--- mistakes
- [index] Forgetting `mask`, which corrupts memory beyond the tensor.
- [view] Passing a transposed view. The kernel sees memory order, not strides.
- [grad] Expecting gradients. Wrap the kernel in a `torch.autograd.Function` with its own backward.

--- performance
The number that counts is bytes read and written per element. Computing in fp32 inside the kernel costs almost nothing, as the values are in registers already.

--- alternatives
`torch.compile` generates kernels of this kind by itself. CUDA C++ gives more control, for much more code.

=== template cuda-kernel
title: Custom CUDA kernel, called from PyTorch
group: Profiling
node: split.gpu
runs: no
needs: a CUDA GPU, the CUDA toolkit, a C++ compiler and ninja

--- code
import torch
from torch.utils.cpp_extension import load_inline

CUDA = r'''
#include <torch/extension.h>

// Runs once per thread. 256 threads form a block, 32 of them a warp.
__global__ void row_norm_kernel(const float* x, float* out, int rows, int cols) {
    int r = blockIdx.x;                          // one block per row
    if (r >= rows) return;
    __shared__ float part[256];                  // fast memory shared by the block

    float s = 0.f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {   // neighbours read neighbours
        float v = x[r * cols + c];
        s += v * v;
    }
    part[threadIdx.x] = s;
    __syncthreads();                             // wait until every thread has written

    for (int step = blockDim.x / 2; step > 0; step /= 2) {   // tree sum: 8 rounds for 256 threads
        if (threadIdx.x < step) part[threadIdx.x] += part[threadIdx.x + step];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[r] = sqrtf(part[0]);
}

torch::Tensor row_norm(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kFloat, "want a 2D float tensor on the GPU");
    x = x.contiguous();
    auto out = torch::empty({x.size(0)}, x.options());
    row_norm_kernel<<<x.size(0), 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), x.size(0), x.size(1));
    return out;
}
'''

def build():
    return load_inline(
        name='row_norm_ext',
        cpp_sources=['torch::Tensor row_norm(torch::Tensor x);'],
        cuda_sources=[CUDA],
        functions=['row_norm'],
        extra_cuda_cflags=['-O3'],
        verbose=False,
    )

--- use
ext = build()                                            # compiles for about a minute, then cached
x = torch.randn(1000, 4096, device='cuda')
print((ext.row_norm(x) - x.norm(dim=1)).abs().max().item())

--- what
A complete, small CUDA kernel: one block of threads per matrix row computes the norm of the row.

--- why
It shows all the parts you meet in real kernels: the thread grid, a memory access pattern, shared memory, a barrier and a reduction.

--- how
`<<<blocks, threads>>>` launches the grid. Each thread adds up every 256th entry of its row. The partial sums go to `__shared__` memory and are combined in a tree. `__syncthreads()` keeps threads from reading values that are not written yet.

--- when
Only if the operation is a proven bottleneck and neither `torch.compile` nor Triton gets close to the roofline.

--- params
- Threads per block: a multiple of 32, at most 1024.
- Shared memory per block: limited to tens of KB on most GPUs.

--- mistakes
- [logic] Leaving out `__syncthreads()`. The result is right on some runs.
- [index] Giving each thread a contiguous chunk of the row. On a GPU neighbouring *threads* should read neighbouring addresses.
- [perf] An `if` with long branches on data inside the kernel: the warps diverge.

--- performance
The kernel does 2 FLOPs per 4 bytes, so it is memory bound. Measure bytes per second against the bandwidth of the card. FLOPs per second would mislead you.

--- alternatives
Triton reaches similar speed for many kernels in a tenth of the code. For a package you ship, use `CUDAExtension` in a `setup.py` instead of compiling at run time.

=== template profiler-schedule
title: PyTorch profiler with a schedule
group: Profiling
node: measure.gpu
runs: no
needs: a CUDA GPU

--- code
import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

def profile_training(step_fn, batches, out='trace.json'):
    """Skip the start, warm up, then record three steps."""
    def save(prof):
        prof.export_chrome_trace(out)
        print(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=15))

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=schedule(wait=5, warmup=2, active=3, repeat=1),
        on_trace_ready=save,
        record_shapes=True,
        with_stack=False,                                # True shows source lines and slows everything down
    ) as prof:
        batches = iter(batches)
        for _ in range(10):                              # 5 + 2 + 3
            with record_function('load_batch'):
                batch = next(batches)
            with record_function('train_step'):
                step_fn(batch)
            prof.step()                                  # tells the schedule that a step is over

--- use
model = torch.nn.Sequential(torch.nn.Linear(1024, 4096), torch.nn.GELU(), torch.nn.Linear(4096, 1024)).cuda()
opt = torch.optim.AdamW(model.parameters(), fused=True)
def step(x):
    with record_function('forward'):
        loss = model(x.cuda(non_blocking=True)).pow(2).mean()
    with record_function('backward'):
        loss.backward()
    with record_function('optimizer'):
        opt.step(); opt.zero_grad()
profile_training(step, (torch.randn(256, 1024).pin_memory() for _ in range(10)))

--- what
Records a few typical training steps and writes a timeline plus a table of the most expensive operations.

--- why
The first steps are not typical: memory is being allocated and kernels are being compiled. A schedule leaves them out and keeps the trace file small.

--- how
`record_function` puts your own labels on the timeline. Open the file in Perfetto (`ui.perfetto.dev`) or at `chrome://tracing`. Look at the GPU row first. Are there gaps? What does the CPU do during them?

--- when
Before any optimisation, and once more after it. Also when a run gets slower after a harmless change.

--- params
- `wait`, `warmup`, `active`: steps to skip, to warm up and to record.
- `record_shapes`: adds tensor sizes to the table.
- `profile_memory=True`: records allocations, for a larger file.

--- mistakes
- [perf] Profiling the first steps.
- [logic] Forgetting `prof.step()`. The schedule then never reaches the active phase.
- [logic] Sorting by CPU time and reading it as GPU time. Launching a kernel is cheap, running it is not.

--- performance
Profiling costs time itself, and with stacks quite a lot. Compare shares, and take absolute times from a run without the profiler.

--- alternatives
NVIDIA Nsight Systems shows the whole machine, including the network and several ranks. For one function, a careful timer with `torch.cuda.synchronize()` is enough.

=== template memory-snapshot
title: Find out what fills the GPU memory
group: Profiling
node: measure.gpu
runs: no
needs: a CUDA GPU

--- code
import contextlib
import torch

def gb(n):
    return f'{n / 1e9:.2f} GB'

@contextlib.contextmanager
def memory_history(path='memory.pickle', max_entries=100000):
    """Record every allocation with its Python stack, and save it even after an out-of-memory error."""
    torch.cuda.memory._record_memory_history(max_entries=max_entries)
    try:
        yield
    finally:
        torch.cuda.memory._dump_snapshot(path)
        torch.cuda.memory._record_memory_history(enabled=None)
        print('drop', path, 'onto pytorch.org/memory_viz')

class PeakMeter:
    """Peak memory of one phase of the training step."""
    def __init__(self, name):
        self.name = name
    def __enter__(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.before = torch.cuda.memory_allocated()
    def __exit__(self, *exc):
        peak, now = torch.cuda.max_memory_allocated(), torch.cuda.memory_allocated()
        print(f'{self.name:10s} before {gb(self.before)}   peak {gb(peak)}   after {gb(now)}')
        return False

--- use
model = torch.nn.Sequential(*[torch.nn.Linear(4096, 4096) for _ in range(8)]).cuda()
opt = torch.optim.AdamW(model.parameters())
x = torch.randn(1024, 4096, device='cuda')
with memory_history():
    for step in range(2):                                # the second step shows the steady state
        with PeakMeter('forward'):
            loss = model(x).pow(2).mean()
        with PeakMeter('backward'):
            loss.backward()
        with PeakMeter('optimizer'):
            opt.step(); opt.zero_grad(set_to_none=True)

--- what
A recorder for the full history of allocations, and a meter for the peak of each phase.

--- why
An out-of-memory error names the last tensor that did not fit, and that one is rarely to blame. You need to see what else was alive at this moment.

--- how
The snapshot stores each allocation with the line of code that made it. The viewer draws them over time. A sawtooth is normal. A staircase that climbs from step to step is a leak.

--- when
After an out-of-memory error, when memory grows from step to step, or when you decide between checkpointing and a smaller batch.

--- params
- `max_entries`: number of events to keep. Older ones are dropped.
- `path`: the pickle file for the viewer.

--- mistakes
- [leak] `total += loss` keeps the graph of every step alive. Use `loss.detach()`.
- [concept] Trusting `nvidia-smi`. It shows what PyTorch has *reserved*, not what your tensors use.
- [concept] Judging by the first step. The optimiser state is only created there.

--- performance
Recording costs little, but the file grows with the number of steps. Two or three steps are enough.

--- alternatives
`torch.cuda.memory_summary()` prints a table. If much is reserved but unused, set `PYTORCH_ALLOC_CONF=expandable_segments:True` to reduce fragmentation (older versions call it `PYTORCH_CUDA_ALLOC_CONF`).

=== template activation-checkpointing
title: Activation checkpointing for a stack of blocks
group: Training
node: chain.gpu

--- code
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class CheckpointedStack(nn.Module):
    """Runs blocks in order and stores only the input of every `every`-th segment."""
    def __init__(self, blocks, every=1):
        super().__init__()
        self.blocks, self.every = nn.ModuleList(blocks), every

    def forward(self, x):
        if not (self.training and torch.is_grad_enabled()) or self.every == 0:
            for b in self.blocks:
                x = b(x)
            return x
        for i in range(0, len(self.blocks), self.every):
            segment = nn.Sequential(*self.blocks[i:i + self.every])
            x = checkpoint(segment, x)                   # current PyTorch: add use_reentrant=False
        return x

--- use
torch.manual_seed(0)
blocks = [nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 32)) for _ in range(6)]
x = torch.randn(8, 32, requires_grad=True)
grads = []
for every in (0, 1, 3):
    stack = CheckpointedStack(blocks, every)
    stack.zero_grad(); torch.manual_seed(1)
    stack(x).pow(2).mean().backward()
    grads.append(torch.cat([p.grad.flatten() for p in stack.parameters()]))
print('checkpoint every block:   max difference', (grads[1] - grads[0]).abs().max().item())
print('checkpoint every 3 blocks: max difference', (grads[2] - grads[0]).abs().max().item())

--- what
Runs a stack of blocks and forgets their inner activations. The backward pass computes them again, segment by segment.

--- why
Activations are often the largest item in training memory. For about a third more compute, a transformer keeps only one tensor of size $\ax{B}\ax{T}\ax{C}$ per block.

--- how
`checkpoint` runs the segment without recording a graph and keeps its input and the state of the random generator. During `backward` it runs the segment again with a graph, so dropout repeats the same mask.

--- when
The batch does not fit, or a larger batch would pay for the extra compute. First try mixed precision, which costs nothing.

--- params
- `every`: blocks per segment. 1 is the usual choice for transformers, 0 switches it off.

--- mistakes
- [grad] With the old reentrant version, an input without `requires_grad` gives no gradients at all inside the segment.
- [logic] Side effects in a block, such as a counter or batch norm statistics, happen twice.
- [perf] Checkpointing during evaluation, where nothing is stored anyway.

--- performance
Gradients are the same up to rounding. Time grows by up to one forward pass. Checkpoint only some of the blocks if you need only part of the memory.

--- alternatives
Current PyTorch wants `use_reentrant=False` stated explicitly, which also lifts the restriction on inputs. `create_selective_checkpoint_contexts` keeps the results of expensive operations and recomputes the cheap ones.

=== template micro-benchmark
title: A benchmark you can believe
group: Profiling
node: measure.gpu

--- code
import time
import torch

def benchmark(fns, warmup=3, repeat=15, device='cpu'):
    """fns: dict of name -> function without arguments. Runs are interleaved, so drift hits all alike."""
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)
    times = {n: [] for n in fns}
    for f in fns.values():
        for _ in range(warmup):                          # caches, allocator, compilation
            f()
    for _ in range(repeat):
        for name, f in fns.items():
            sync()                                       # empty the queue, then start the clock
            t = time.perf_counter()
            f()
            sync()                                       # wait for the result, then stop
            times[name].append(time.perf_counter() - t)
    rows, base = [], None
    for name, ts in times.items():
        ts = sorted(ts)
        med, lo, hi = ts[len(ts) // 2], ts[len(ts) // 4], ts[3 * len(ts) // 4]
        base = base or med
        rows.append((name, med * 1e3, lo * 1e3, hi * 1e3, base / med))
    return rows

def show(rows):
    print(f'{"":12s} {"median ms":>10s} {"middle half":>16s} {"speedup":>8s}')
    for name, med, lo, hi, s in rows:
        print(f'{name:12s} {med:10.3f} {lo:7.3f}-{hi:7.3f} {s:8.2f}')

--- use
x = torch.randn(256, 256)
def loop():
    return torch.stack([row @ x for row in x])
show(benchmark({'loop': loop, 'matmul': lambda: x @ x}))

--- what
Times several functions fairly and reports the median, the middle half of all runs and the speedup over the first one.

--- why
A single measurement mixes your code with warm-up, other processes and heat. On a GPU it may even time only the launch.

--- how
Warm-up runs come first. Then the candidates take turns, so that a phase of slowness hits all of them. The median ignores outliers, and the middle half shows how much to trust it.

--- when
Before you claim that one version is faster. If the ranges of two candidates overlap, you have no result yet.

--- params
- `fns`: a dictionary, the first entry is the baseline.
- `repeat`: timed rounds. Use more if the range is wide.
- `device`: `'cuda'` waits for the GPU before each clock reading.

--- mistakes
- [perf] No synchronisation on a GPU.
- [logic] Running all of A before all of B, on a device that heats up.
- [concept] Benchmarking tiny inputs, and then using the code on large ones. The limit may be a different one.

--- performance
Give each function at least a few hundred microseconds of work, so that the clock and the call itself do not matter.

--- alternatives
`torch.utils.benchmark.Timer` adds automatic repetition and works with GPUs. `lab.profile(fn)` shows *where* the time goes instead of how much there is.
