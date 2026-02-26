# Calculon: Equations Reference

This document explains every equation used by Calculon to model LLM performance,
from layer-level FLOPs through full-batch timing and efficiency metrics.
Training-only terms are clearly marked; all other equations apply to both
training and inference.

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

Derived quantities used throughout:

```
blocks_per_proc  = num_blocks / PP          (blocks assigned to each PP stage)
local_batch_size = global_batch_size / DP   (samples per DP replica)
num_microbatches = local_batch_size / microbatch_size
blocks_per_chunk = blocks_per_proc / pipeline_interleaving
chunks_per_proc  = pipeline_interleaving
batch_seq        = microbatch_size × seq_size
activation_size  = batch_seq × hidden
```

> **Inference note:** DP does not affect timing for inference because there is
> no gradient synchronization. `DP` only determines how many independent
> requests are processed in parallel, which is reflected in `global_batch_size`.

---

## 2. Layer FLOPs

Each transformer block contains attention and MLP sub-layers. FLOPs are counted
for three passes. For a `Linear` layer of shape `(m, k) × (k, n)`:

| Pass | FLOPs | Applies to |
|------|-------|-----------|
| Forward (`fw`) | `2 × m × k × n` | Training + Inference |
| Activation gradient (`agrad`) | `2 × m × k × n` | **Training only** |
| Weight gradient (`wgrad`) | `2 × m × k × n` | **Training only** |
| Optimizer step (`optim`) | `11 × weight_params` (Adam) | **Training only** |

The factor of 2 in FLOPs comes from the multiply-accumulate structure of
matrix multiplication. The factor of 11 for Adam accounts for the parameter
update, first moment, second moment, bias corrections, and weight decay
operations per weight element.

> **Inference note:** `agrad_flops`, `wgrad_flops`, and `optim_flops` are all
> zero for inference. Only `fw_flops` contributes to compute time.

---

## 3. Memory Accessed per Layer

Memory accessed drives the roofline bandwidth model. For the forward pass:

```
fw_mem_accessed = (inputs_size + output_size + weight_space) × bytes_per_element
```

For the activation gradient (backward) pass:

```
agrad_mem_accessed = (weight_space + activation_space + activation_grads)
                     × bytes_per_element
```

For the weight gradient pass:

```
wgrad_mem_accessed = (weight_space + activation_space + activation_grads)
                     × bytes_per_element
```

For the optimizer step:

```
optim_mem_accessed = optimizer_space × bytes_per_element
```

where `optimizer_space` holds Adam's `m`, `v`, `m_hat`, `v_hat`, and the
parameter itself (5 tensors × weight_space, stored in fp32).

> **Inference note:** only `fw_mem_accessed` is non-zero. No gradient or
> optimizer buffers are read or written.

---

## 4. Arithmetic Intensity and Roofline Time

Arithmetic intensity for a pass:

```
AI = flops / mem_accessed    [ops/byte]
```

The roofline model picks whichever of compute or memory bandwidth is the
bottleneck:

```
flops_time = flops / matrix_throughput(datatype)
mem_time   = mem_accessed / mem1_bandwidth(access_size)

processing_time = max(flops_time, mem_time)   [roofline model]
```

`matrix_throughput` and `mem1_bandwidth` are looked up from piecewise-linear
efficiency curves defined in the system spec (e.g., a roofline that degrades at
small tile sizes).

> **Inference note:** with no backward pass, `processing_time` per block is just
> the forward pass roofline. For large models the forward pass is typically
> compute-bound (high arithmetic intensity), so `flops_time` dominates.

---

## 5. Batch-Level Scaling

Per-block, per-microbatch statistics are scaled to the full batch processed by
one PP stage:

```
mult = blocks_per_proc × num_microbatches

fw_flops       = mult × block_fw_flops
fw_time        = mult × block_fw_time
agrad_time     = mult × block_agrad_time     (training only)
wgrad_time     = mult × block_wgrad_time     (training only)
optim_time     = blocks_per_proc × block_optim_time   (training only;
                                                        once per batch,
                                                        not per microbatch)
```

The optimizer step scales by `blocks_per_proc` only (not `num_microbatches`)
because weights are updated once per global batch, after all microbatch
gradients have been accumulated.

> **Inference note:** `fw_time = mult × block_fw_time` is the only non-zero
> compute term.

---

## 6. Tensor-Parallel Communication Time

TP communication occurs at the boundary of every layer that spans `TP` devices.
Two communication types are supported:

| `tensor_par_comm_type` | Operation | Data size per comm |
|---|---|---|
| `ar` | AllReduce | `activation_size × bytes` |
| `rs_ag` / `p2p_rs_ag` | ReduceScatter + AllGather | `seq_par_activation_size × bytes` (= activation / TP) |

Total TP communication time is summed across all layers, chunks, and
microbatches, distinguishing *base blocks* (interior blocks in a chunk) from
*edge blocks* (the last block in each chunk, which also sends a PP activation):

```
tp_comm_time = num_microbatches × chunks_per_proc ×
               (baseblocks_per_chunk × baseblock_tp_time
              + edgeblocks_per_chunk × edgeblock_tp_time)
```

**Exposed vs. link time:**
- `tp_comm_time_link` — time the network link is occupied (bandwidth cost).
- `tp_comm_time_exposed` — time that actually delays the critical path.
  With `tensor_par_overlap = none` these are equal.
  With `ring` or `pipe` overlap *(training only)*, computation is tiled and
  communication is hidden behind compute, so exposed time can be zero.

> **Inference note:** `tensor_par_overlap` is forced to `none` for inference
> (see `optimal_execution.py`). TP communication is always fully exposed.
> Both FW TP comm and BW TP comm are summed in training; for inference only
> FW TP comm exists, so `tp_comm_time_link = tp_fw_comm_time`.

---

## 7. Pipeline-Parallel Communication Time

Between consecutive PP stages, each edge block passes the activation tensor
via point-to-point (P2P) messaging:

```
pp_comm_size  = activation_size × bytes_per_element        (ar / p2p_rs_ag)
              = seq_par_activation_size × bytes_per_element (rs_ag)

chunk_pp_time = net.time('p2p', pp_comm_size, 2)   (send + receive counted)

pp_comm_time  = num_microbatches × chunks_per_proc × chunk_pp_time
              × (1 [FW] + 1 [BW, training only])
```

PP communication is always on the critical path (no overlap model), so
`pp_comm_time_exposed = pp_comm_time_link`.

> **Inference note:** there is no BW activation gradient to pass back, so:
> ```
> pp_comm_time = num_microbatches × chunks_per_proc × chunk_fw_pp_time
> ```
> The PP communication cost for inference is exactly half that of training
> (forward only, no backward P2P).

---

## 8. Pipeline Bubble Time

In a pipelined schedule the first PP−1 stages sit idle while the pipeline
fills, and again at the end while it drains. This is the *bubble*:

```
chunk_time    = chunk_fw_time + chunk_bw_time

bubble_time   = (PP - 1) × chunk_time
              + extra_interleaving_bubbles × chunk_time
              - bubble_reduction_time
```

**Terms:**

- `(PP - 1) × chunk_time` — the fundamental fill/drain overhead of a
  `PP`-stage pipeline, regardless of workload.
- `extra_interleaving_bubbles` — additional bubbles when
  `num_microbatches` is not a multiple of `PP` under an interleaved schedule.
- `bubble_reduction_time` — a correction when `num_blocks` is not evenly
  divisible by `PP`, giving later stages fewer blocks and therefore a shorter
  bubble.

**Effect of pipeline interleaving (`v`):**

With `pipeline_interleaving = v > 1`, each PP stage processes `v` non-
consecutive virtual chunks instead of one. The effective chunk time shrinks by
`v`, reducing the bubble at the cost of `v×` more PP P2P communications:

```
effective_bubble ≈ (PP - 1) / v × single_block_time
```

> **Inference note:** `chunk_bw_time = 0`, so:
> ```
> chunk_time = chunk_fw_time   (inference)
> ```
> The bubble for inference is therefore `(PP-1) × chunk_fw_time`, which is
> roughly 3× smaller than training (where `chunk_bw_time ≈ 2 × chunk_fw_time`).
> The bubble is a real overhead for both training and inference — it is not a
> training-specific concept. The model already handles this correctly.

---

## 9. Data-Parallel Communication Time *(Training only)*

After the backward pass, weight gradients are synchronized across `DP` replicas.

**Without optimizer sharding** — a single AllReduce per block:

```
block_dp_size = block_weight_space × bytes_per_element
block_dp_time = net.time('all_reduce', block_dp_size, DP)
dp_comm_time  = blocks_per_proc × block_dp_time
```

**With optimizer sharding (ZeRO-1 style)** — ReduceScatter then AllGather:

```
block_dp_time = net.time('reduce_scatter', block_dp_size, DP)
              + net.time('all_gather',     block_dp_size, DP)
```

With `data_par_overlap = true`, DP communication is pipelined with BW
computation. The exposed time depends on whether the network can finish the
AllReduce within the available overlap window; any excess is added to the total.

> **Inference note:** `dp_comm_time = 0`. No gradients exist, so no
> synchronization is required. `data_par_overlap` is also forced to `false`.

---

## 10. Activation Recompute Time *(Training only)*

With `activation_recompute = full` or `attn_only`, selected activations are
discarded after the forward pass and re-computed just before their use in the
backward pass. This trades memory for extra compute:

```
recompute_time = mult × block_re_time
```

where `block_re_time` re-runs the forward processing time of the recomputed
layers.

> **Inference note:** `recompute_time = 0`. There is no backward pass that
> needs activations, so no recomputation is ever performed.

---

## 11. Memory Capacity Requirements

### Weights

```
weight_space = block_weight_space × blocks_per_proc × bytes_per_element
```

Identical for training and inference — the model parameters must fit on each
device regardless of workload.

### Activations

**Inference:**
```
act_space = block_act_working_space   (single block, no storage needed)
```

Only the working activations for the *current* block need to be resident;
there is no backward pass requiring stored activations.

**Training (no full recompute):**
```
pp_microbatch_factor = min(num_microbatches, PP) × interleaving_factor

act_space = block_act_working_space
          + block_act_storage_space × (blocks_per_proc × pp_microbatch_factor - 1)
```

The 1F1B schedule requires keeping activations for up to `PP` in-flight
microbatches across `blocks_per_proc` layers.

**Training (full recompute):**
```
act_space           = block_act_working_space
act_checkpoint_size = blocks_per_proc × block_act_checkpoint_size
                    × mem_microbatches × interleaving_factor
```

Only the input activation checkpoint (one tensor per block) is kept; all
intermediate activations are discarded and recomputed during the backward pass.

### Gradients and Optimizer State *(Training only)*

```
weight_grad_space = block_weight_grad_space_no_sharding
                  + block_weight_grad_space × (blocks_per_proc - 1)

optimizer_space   = block_optimizer_space × blocks_per_proc
```

`optimizer_space` holds the Adam state (m, v, fp32 master weights) per block.
When optimizer sharding is enabled, each DP rank holds only `1/DP` of the
optimizer state.

> **Inference note:** `weight_grad_space = 0`, `optimizer_space = 0`.
> The memory footprint for inference is dominated by `weight_space` and a
> small `act_space`, with no gradient or optimizer buffers allocated.

---

## 12. Total Time

`total_time` is the wall-clock time for one PP stage (the critical-path
processor) to process the entire global batch:

```
total_time = fw_time
           + bw_time                  (training: agrad + wgrad; inference: 0)
           + optim_step_time          (training only; inference: 0)
           + fw_offload_overhead      (if weight/activation offloading enabled)
           + bw_offload_overhead      (training + offloading only; inference: 0)
           + recompute_time           (training only; inference: 0)
           + recomm_exposed_time      (training only; inference: 0)
           + bubble_time
           + tp_comm_exposed_time
           + pp_comm_exposed_time
           + dp_comm_exposed_time     (training only; inference: 0)
```

**For inference**, this reduces to:

```
total_time = fw_time
           + bubble_time
           + tp_comm_exposed_time
           + pp_comm_exposed_time
```

---

## 13. Sample Rate

```
sample_rate = global_batch_size / total_time    [samples / second]
```

This is a **throughput** metric — it measures how many input sequences the
entire cluster processes per second at steady state. It does not measure
per-request latency.

For inference at the optimal 3072-node configuration (TP=4, PP=8, DP=96,
`pipeline_interleaving=16`):

```
sample_rate = 3072 samples / 18.36 s ≈ 167 samples/sec
```

> To estimate single-request latency (as opposed to batch throughput), you
> would look at the time for one microbatch to traverse all PP stages:
> `latency ≈ total_time / num_microbatches`, which is not currently a
> reported metric.

---

## 14. Efficiency Metrics

### Compute Efficiency

How close the compute hardware is to its theoretical peak, ignoring all
communication and scheduling overhead:

```
useful_flops    = fw_flops (+ bw_flops + optim_flops for training)
perfect_time    = blocks_per_proc × num_microbatches
                × useful_flops / matrix_throughput(datatype)

compute_efficiency = perfect_time / compute_time
```

where `compute_time = fw_time + bw_time + optim_step_time`.

A value below 1.0 indicates the hardware is not running at peak throughput
(e.g., due to small tile sizes causing low utilization on the matrix engine).

### System Efficiency

The fraction of wall time actually spent on compute (as opposed to
communication, bubbles, and other overheads):

```
system_efficiency = compute_time / total_time
```

A low system efficiency means the system is bottlenecked by communication or
pipeline bubbles rather than compute.

### Total Efficiency

The product of the two above — how efficiently the cluster converts peak FLOP/s
into useful work:

```
total_efficiency = compute_efficiency × system_efficiency
                 = perfect_time / total_time
```

> **Inference note:** for inference `useful_flops = fw_flops` only, and
> `compute_time = fw_time` only. Both efficiency metrics are therefore computed
> on forward-pass quantities alone. A high system efficiency in inference
> indicates the pipeline bubble and TP communication are small relative to
> forward compute time.
