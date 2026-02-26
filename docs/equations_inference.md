# Calculon: Inference Equations Reference

This document covers every equation Calculon uses when modeling an
**inference-only** workload (`training = false`). Terms that exist solely
for training (backward pass, optimizer, gradient synchronization, activation
recompute) are omitted entirely.

---

## 1. Parallelism Decomposition

The cluster of `N` processors is divided into a 3D grid:

```
N = TP × PP × DP
```

| Symbol | Meaning |
|--------|---------|
| `TP` | Tensor parallelism — splits each layer across `TP` devices |
| `PP` | Pipeline parallelism — splits model depth across `PP` stages |
| `DP` | Data parallelism — replicates the TP×PP group `DP` times |

Derived quantities:

```
blocks_per_proc  = num_blocks / PP
local_batch_size = global_batch_size / DP
num_microbatches = local_batch_size / microbatch_size
blocks_per_chunk = blocks_per_proc / pipeline_interleaving
chunks_per_proc  = pipeline_interleaving
batch_seq        = microbatch_size × seq_size
activation_size  = batch_seq × hidden
```

`DP` does not affect per-device timing. It determines how many independent
requests are served in parallel, which scales throughput linearly through
`global_batch_size`.

---

## 2. Forward-Pass FLOPs

For a `Linear` layer of shape `(m, k) × (k, n)`:

```
fw_flops = 2 × m × k × n
```

The factor of 2 accounts for the multiply-accumulate structure of matrix
multiplication (one multiply and one add per element of the output).

For the full model, block-level FLOPs are summed across all layers in a
transformer block (attention projections, attention matmul, softmax, and MLP):

```
block_fw_flops = Σ fw_flops  over all layers in one block
```

---

## 3. Memory Accessed per Layer (Forward Pass)

For each layer, the forward pass reads inputs, weights, and writes outputs:

```
fw_mem_accessed = (inputs_size + output_size + weight_space) × bytes_per_element
```

`bytes_per_element` is determined by the chosen datatype:

| Datatype | Bytes |
|----------|-------|
| `float32` | 4 |
| `bfloat16` / `float16` | 2 |
| `float8` | 1 |

---

## 4. Arithmetic Intensity

```
AI = fw_flops / fw_mem_accessed    [ops/byte]
```

A high AI means the layer is compute-bound; a low AI means it is
memory-bandwidth-bound. For large batch sizes transformer layers tend to be
compute-bound; for small (single-token decode) batch sizes they become
memory-bandwidth-bound.

---

## 5. Processing Time (Roofline Model)

For each layer the roofline model picks the binding bottleneck:

```
flops_time = fw_flops / matrix_throughput(datatype)
mem_time   = fw_mem_accessed / mem1_bandwidth(access_size)

processing_time = max(flops_time, mem_time)
```

`matrix_throughput` and `mem1_bandwidth` are piecewise-linear efficiency
curves from the system spec, modeling how throughput degrades at small tile
sizes. `access_size` is the number of bytes accessed by the operation, used
to look up the corresponding bandwidth efficiency point.

Block-level processing time sums across all layers:

```
block_fw_time = Σ processing_time  over all layers in one block
```

---

## 6. Batch Scaling

Per-block, per-microbatch statistics are scaled to the full batch processed
by one PP stage:

```
mult    = blocks_per_proc × num_microbatches

fw_flops = mult × block_fw_flops
fw_time  = mult × block_fw_time
```

This is the total forward compute work for one device across the entire global
batch.

---

## 7. Tensor-Parallel Communication Time

TP communication occurs at the boundary of each layer that is split across
`TP` devices. Two communication patterns are supported:

| `tensor_par_comm_type` | Operations | Message size |
|---|---|---|
| `ar` | AllReduce | `activation_size × bytes` |
| `rs_ag` | ReduceScatter + AllGather | `activation_size / TP × bytes` |
| `p2p_rs_ag` | P2P ReduceScatter + AllGather | `activation_size / TP × bytes` |

`rs_ag` (sequence parallelism) cuts the message size by `TP`, reducing
communication volume at the cost of splitting the sequence dimension across
devices.

Each block is split into *base blocks* (interior blocks within a chunk, no PP
send at the end) and *edge blocks* (the last block in each chunk, which also
triggers a PP activation send). They carry slightly different TP communication
sizes:

```
tp_comm_time = num_microbatches × chunks_per_proc ×
               (baseblocks_per_chunk × baseblock_tp_time
              + edgeblocks_per_chunk × edgeblock_tp_time)
```

For inference, `tensor_par_overlap` is always `none` — the TP communication
is fully on the critical path. There is no backward-pass computation to
overlap with, so the full TP communication time is exposed:

```
tp_comm_exposed_time = tp_comm_time
```

---

## 8. Pipeline-Parallel Communication Time

Between consecutive PP stages, each edge block sends the activation tensor
forward via a point-to-point (P2P) message. For inference there is no
backward activation gradient to return, so only the forward P2P exists:

```
pp_comm_size  = activation_size × bytes_per_element        (ar / p2p_rs_ag)
              = activation_size / TP × bytes_per_element   (rs_ag)

chunk_pp_time = net.time('p2p', pp_comm_size, 2)    (factor 2: send + receive)

pp_comm_time  = num_microbatches × chunks_per_proc × chunk_pp_time
```

PP communication is always fully exposed (no overlap model):

```
pp_comm_exposed_time = pp_comm_time
```

---

## 9. Pipeline Bubble Time

Even in inference, a pipelined schedule has a startup and drain phase. The
first PP−1 stages sit idle while the pipeline fills, and again at the end
while it drains:

```
chunk_time  = chunk_fw_time   (inference: no backward pass)

bubble_time = (PP - 1) × chunk_time
            + extra_interleaving_bubbles × chunk_time
            - bubble_reduction_time
```

**Terms:**

- `(PP - 1) × chunk_time` — fundamental fill/drain cost of a PP-stage
  pipeline. Unavoidable for any PP > 1.
- `extra_interleaving_bubbles` — additional idle time when
  `num_microbatches` is not a multiple of `PP` under an interleaved schedule.
  Equal to `(pipeline_interleaving - 1) × microbatch_shortage`.
- `bubble_reduction_time` — a shrinkage correction applied when `num_blocks`
  is not evenly divisible by `PP`, because later stages have fewer blocks and
  therefore a shorter steady-state time.

**Effect of pipeline interleaving (`v`):**

With `pipeline_interleaving = v > 1`, each PP stage processes `v` virtual
chunks of non-consecutive layers instead of one. This reduces the effective
bubble by approximately `v` at the cost of `v×` more PP P2P communications:

```
effective_bubble ≈ (PP - 1) / v × single_chunk_time
```

The optimizer searches for the `(PP, v)` combination that minimises
`bubble_time + pp_comm_time`.

---

## 10. Memory Capacity Requirements

### Weights

```
weight_space = block_weight_space × blocks_per_proc × bytes_per_element
```

Each device holds the weights for its assigned `blocks_per_proc` transformer
blocks.

### Activations

For inference, only the *working activations* for the current block need to be
resident. There is no backward pass, so no activations need to be stored for
later reuse:

```
act_space = block_act_working_space
```

`block_act_working_space` is the peak activation memory consumed while
computing a single block's forward pass (the maximum live footprint across
all intermediate tensors within the block).

### Total Tier-1 Memory Requirement

```
mem_tier1 = weight_space + act_space
```

This must fit within the device's HBM capacity. If it does not, the
configuration is rejected by the optimizer.

---

## 11. Total Time

`total_time` is the wall-clock time for the critical-path device to process
the entire global batch:

```
total_time = fw_time
           + bubble_time
           + tp_comm_exposed_time
           + pp_comm_exposed_time
```

All other terms present in training (`bw_time`, `optim_step_time`,
`recompute_time`, `dp_comm_exposed_time`, offload overheads) are identically
zero for inference and do not appear.

---

## 12. Sample Rate

```
sample_rate = global_batch_size / total_time    [samples / second]
```

This is a **throughput** metric — how many input sequences the cluster
processes per second at steady state.

**Example** — optimal 3072-node config (TP=4, PP=8, DP=96, `ppint=16`):

```
sample_rate = 3072 / 18.36 ≈ 167 samples/sec
```

> `sample_rate` is not a latency metric. To estimate single-request latency,
> divide `total_time` by `num_microbatches`. This quantity is not currently
> reported directly by Calculon.

---

## 13. Efficiency Metrics

### Compute Efficiency

How efficiently the matrix engines are used, ignoring all communication and
scheduling overhead:

```
perfect_time       = blocks_per_proc × num_microbatches
                   × block_fw_flops / matrix_throughput(datatype)

compute_efficiency = perfect_time / fw_time
```

A value below 1.0 reflects hardware underutilisation due to small tile sizes
or other compute inefficiencies.

### System Efficiency

The fraction of wall time actually spent on forward compute:

```
system_efficiency = fw_time / total_time
```

The complement `1 - system_efficiency` is the fraction of time lost to
pipeline bubbles and communication.

### Total Efficiency

The combined effect of both:

```
total_efficiency = compute_efficiency × system_efficiency
                 = perfect_time / total_time
```

This is the single most useful metric for comparing configurations: it
captures both how well the hardware is utilised and how much time is wasted
on non-compute overhead.
