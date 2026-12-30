=== template torchrun-launch
title: Start and stop a distributed job
group: Distributed
node: split.dist
runs: no
needs: one or more CUDA GPUs and torchrun

--- code
# One machine, 4 GPUs:
#   torchrun --standalone --nproc-per-node 4 train.py --lr 3e-4
#
# Two machines with 8 GPUs each, the same command on both:
#   torchrun --nnodes 2 --nproc-per-node 8 --rdzv-backend c10d \
#            --rdzv-endpoint host1:29500 --rdzv-id run42 train.py --lr 3e-4
import datetime
import os
import torch
import torch.distributed as dist

def setup(timeout_minutes=10):
    """torchrun sets RANK, LOCAL_RANK and WORLD_SIZE for every process."""
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=timeout_minutes))
    torch.manual_seed(1234 + dist.get_rank())            # dropout should differ between ranks
    return dist.get_rank(), local, dist.get_world_size()

def mean_over_ranks(value):
    """Average a number over all ranks, for logging."""
    t = torch.as_tensor(float(value), device='cuda')
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return (t / dist.get_world_size()).item()

def main():
    rank, local, world = setup()
    try:
        if rank == 0:
            print(f'{world} processes')
        print(f'rank {rank} uses GPU {local} on {os.uname().nodename}')
        print('average rank', mean_over_ranks(rank))      # every rank must call this
    finally:
        dist.destroy_process_group()

if __name__ == '__main__' and 'LOCAL_RANK' in os.environ:
    main()

--- use
print('start this file with torchrun')

--- what
The frame of every distributed script: start one process per GPU, connect them, average a number, shut down.

--- why
Most first attempts fail here, not in the model: wrong GPU, a port in use, one rank that waits for ever.

--- how
`torchrun` starts the processes and tells each one who it is through environment variables. `init_process_group` lets them find each other. From then on, all ranks must call the same collectives in the same order.

--- when
Any script that uses more than one GPU, for DDP, FSDP or your own collectives.

--- params
- `--nproc-per-node`: processes per machine, normally the number of GPUs.
- `--rdzv-endpoint`: a host and port that all machines can reach.
- `timeout`: how long a collective waits before it reports an error.

--- mistakes
- [logic] Calling a collective only `if rank == 0`. The others never arrive, and the job hangs.
- [api] Using `RANK` to pick the GPU. On the second machine it starts at 8. `LOCAL_RANK` is the right one.
- [logic] Printing or saving from every rank.

--- performance
If a job hangs, set `TORCH_DISTRIBUTED_DEBUG=DETAIL`, and use `py-spy dump` to see where each process waits.

--- alternatives
On a Slurm cluster start one `torchrun` per node with `srun`. Hugging Face Accelerate and Lightning hide this frame. Learn it once anyway, because their errors come from here.

=== template ddp-training
title: DistributedDataParallel training script
group: Distributed
node: split.dist
runs: no
needs: one or more CUDA GPUs, started with torchrun

--- code
import contextlib
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

def train(model, dataset, loss_fn, epochs=3, batch=32, accumulate=1, lr=3e-4, path='ckpt.pt'):
    dist.init_process_group('nccl')
    rank, local = dist.get_rank(), int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)

    sampler = DistributedSampler(dataset, shuffle=True, drop_last=True)   # each rank gets its own part
    loader = DataLoader(dataset, batch_size=batch, sampler=sampler, num_workers=4,
                        pin_memory=True, drop_last=True, persistent_workers=True)
    model = DDP(model.cuda(), device_ids=[local])                         # rank 0's weights go to everyone
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=True)

    for epoch in range(epochs):
        sampler.set_epoch(epoch)                                          # a new shuffle, equal on all ranks
        opt.zero_grad(set_to_none=True)                                   # drop an unfinished accumulation
        for i, (x, y) in enumerate(loader):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            last = (i + 1) % accumulate == 0
            sync = contextlib.nullcontext() if last else model.no_sync()  # reduce only once per step
            with sync:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = loss_fn(model(x), y) / accumulate
                loss.backward()                                           # all-reduce happens in here
            if last:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        if rank == 0:
            torch.save({'model': model.module.state_dict(), 'opt': opt.state_dict(), 'epoch': epoch}, path)
        dist.barrier()                                                    # nobody runs ahead of the save
    dist.destroy_process_group()

--- use
# torchrun --standalone --nproc-per-node 4 train.py
if 'LOCAL_RANK' in os.environ:
    data = torch.utils.data.TensorDataset(torch.randn(4096, 32), torch.randint(0, 10, (4096,)))
    net = torch.nn.Sequential(torch.nn.Linear(32, 256), torch.nn.GELU(), torch.nn.Linear(256, 10))
    train(net, data, torch.nn.functional.cross_entropy)

--- what
Trains one model on several GPUs. Each GPU sees different data, and all of them take the same step.

--- why
It is the simplest and fastest form of parallelism, as long as one copy of the model fits on one GPU.

--- how
DDP hooks into the backward pass. As soon as a bucket of gradients is ready, it is all-reduced and averaged, while the backward pass goes on. After `backward()` all ranks hold equal gradients, so equal optimisers stay equal.

--- when
The default for more than one GPU. Move on to FSDP when weights, gradients and optimiser state take most of the memory.

--- params
- `batch`: examples per GPU. The global batch is `batch * GPUs * accumulate`.
- `accumulate`: micro-batches per step. Reduction happens only on the last one.

--- mistakes
- [logic] Forgetting `sampler.set_epoch`. Every epoch then has the same order.
- [math] Ranks with different numbers of loss tokens. DDP averages ranks, not tokens.
- [api] Saving `model.state_dict()`. The keys get the prefix `module.`.
- [grad] Parameters that take no part in the loss. DDP waits for their gradient and stops with an error.

--- performance
If the GPUs wait for data, more GPUs do not help. When you scale the batch with the number of GPUs, tune the learning rate again.

--- alternatives
FSDP shards the state as well. `nn.DataParallel` is outdated: one process, one Python thread and copies in each step.

=== template fsdp-training
title: FSDP training with fully_shard
group: Distributed
node: trade.dist
runs: no
needs: several CUDA GPUs, PyTorch 2.6 or later, started with torchrun

--- code
import os
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

def shard(build_model, mesh):
    """Create the model without memory, shard it, then allocate only the local part."""
    with torch.device('meta'):
        model = build_model()
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.blocks:                            # gather and free weights block by block
        fully_shard(block, mesh=mesh, mp_policy=policy)
    fully_shard(model, mesh=mesh, mp_policy=policy)       # whatever is left: embedding, norm, head
    model.to_empty(device='cuda')
    model.init_weights()                                  # your own function: meta tensors had no values
    return model

def train(build_model, batches, loss_fn, lr=3e-4, path='ckpt'):
    dist.init_process_group('nccl')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    mesh = init_device_mesh('cuda', (dist.get_world_size(),))
    model = shard(build_model, mesh)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)    # after sharding, so its state is sharded too
    for x, y in batches:
        loss = loss_fn(model(x.cuda()), y.cuda())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # knows about shards: a global norm
        opt.step()
        opt.zero_grad()
    m, o = get_state_dict(model, opt)
    dcp.save({'model': m, 'opt': o}, checkpoint_id=path)  # every rank writes its own part
    dist.destroy_process_group()

def resume(model, opt, path='ckpt'):
    m, o = get_state_dict(model, opt)
    dcp.load({'model': m, 'opt': o}, checkpoint_id=path)  # also works with another number of GPUs
    set_state_dict(model, opt, model_state_dict=m, optim_state_dict=o)

--- use
# torchrun --standalone --nproc-per-node 8 train.py
# build_model must return a module with `.blocks` (an nn.ModuleList) and a method `init_weights()`.
print('start this file with torchrun')

--- what
Shards weights, gradients and optimiser state over all GPUs. Each block's weights are gathered just before use and freed right after.

--- why
Under DDP every GPU holds 16 bytes per weight with AdamW in mixed precision. FSDP divides this by the number of GPUs, at about 1.5 times the traffic.

--- how
Calling `fully_shard` on each block makes the block the unit that is gathered. While one block computes, the next one is already being fetched. Parameters become `DTensor` objects, so optimiser and clipping work on shards without changes.

--- when
The model fits on one GPU for a forward pass, but not together with gradients and optimiser state. Or it does not fit at all.

--- params
- `param_dtype`: type used for compute. The sharded master copy keeps its own type, here fp32.
- `reduce_dtype`: type used for summing gradients.
- `reshard_after_forward=False`: keep the weights between forward and backward. Faster, with more memory.

--- mistakes
- [logic] Creating the optimiser before sharding. It then holds the old, full parameters.
- [init] Forgetting `init_weights()` after `to_empty`. The memory contains garbage.
- [perf] Wrapping only the root. All weights are then gathered at once.
- [logic] Saving on rank 0 only. Every rank must take part.

--- performance
Combine it with activation checkpointing, which reduces what FSDP does not touch. Small blocks mean many small transfers, so shard whole transformer blocks and not single layers.

--- alternatives
`FullyShardedDataParallel` is the older wrapper class. DeepSpeed ZeRO stage 3 does the same with a config file. For very large runs add tensor parallelism.

=== template deepspeed-config
title: DeepSpeed ZeRO with a config
group: Distributed
node: trade.dist
runs: no
needs: CUDA GPUs and the deepspeed package

--- code
import torch
import deepspeed

def zero_config(stage=2, micro_batch=4, accumulate=8, lr=3e-4, warmup=1000, total=100000, offload=False):
    zero = {
        'stage': stage,                                   # 1: optimiser, 2: + gradients, 3: + weights
        'overlap_comm': True,                             # reduce gradients during the backward pass
        'contiguous_gradients': True,                     # one buffer, less fragmentation
    }
    if stage == 3:
        zero['stage3_gather_16bit_weights_on_model_save'] = True
    if offload:
        zero['offload_optimizer'] = {'device': 'cpu', 'pin_memory': True}
    return {
        'train_micro_batch_size_per_gpu': micro_batch,
        'gradient_accumulation_steps': accumulate,
        'gradient_clipping': 1.0,
        'bf16': {'enabled': True},
        'zero_optimization': zero,
        'optimizer': {'type': 'AdamW', 'params': {'lr': lr, 'betas': [0.9, 0.95], 'weight_decay': 0.1}},
        'scheduler': {'type': 'WarmupCosineLR', 'params': {'warmup_num_steps': warmup, 'total_num_steps': total}},
        'steps_per_print': 100,
    }

def train(model, loader, loss_fn, config, out='checkpoints'):
    engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
    for step, (x, y) in enumerate(loader):
        x, y = x.to(engine.device), y.to(engine.device)
        loss = loss_fn(engine(x), y)                      # no division by the number of micro-batches
        engine.backward(loss)                             # scales, accumulates and reduces
        engine.step()                                     # optimiser, schedule, zero_grad, on every 8th call
        if step % 10000 == 9999:
            engine.save_checkpoint(out, tag=str(step))    # call this on all ranks

--- use
# deepspeed --num_gpus 8 train.py        (or torchrun)
import json
print(json.dumps(zero_config(stage=3, offload=True), indent=1))

--- what
A config builder and the matching training loop for DeepSpeed's ZeRO stages 1 to 3.

--- why
It adds sharded optimiser state, offloading and mixed precision to an existing model with a few changed lines.

--- how
`initialize` wraps the model in an engine. The engine owns the optimiser, precision, accumulation and clipping. You call `engine.backward` and `engine.step` for **every** micro-batch, and it decides when to act.

--- when
Existing projects that already use it, or models that need offloading to CPU memory. For new PyTorch code, FSDP is the closer fit.

--- params
- `stage`: begin with the smallest one that fits.
- `offload`: moves the optimiser state to CPU memory. It saves up to 12 bytes per weight on the GPU and costs PCIe traffic in every step.
- `train_micro_batch_size_per_gpu`: must match your data loader.

--- mistakes
- [grad] Calling `loss.backward()` and `optimizer.step()` yourself, which bypasses the engine.
- [math] Dividing the loss by the accumulation steps. The engine does that already.
- [logic] Calling `save_checkpoint` on rank 0 only. The job hangs.

--- performance
Stages 1 and 2 cost no extra traffic compared with plain data parallelism. Stage 3 adds two all-gathers of the weights per step.

--- alternatives
FSDP in PyTorch covers stage 3 without a second library. Megatron-LM adds tensor and pipeline parallelism for very large models.
