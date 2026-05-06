# 21 — Benchmarks

Measured chunk times across configurations. The headline metric is **steady-state seconds per chunk** (chunks 2+, after warm-up), and **frames-per-second equivalent** (`frames_in_chunk / chunk_seconds`).

For reference: a chunk produces ~32 pixel frames at 24fps (1.33 sec of video). **Real-time = ~1.33 s/chunk** = 24 FPS effective.

## Hardware reference

The Spark = NVIDIA GB10 (Grace Blackwell). Single-chip Blackwell with 128 GB unified LPDDR5X. `nvidia-smi` reports compute capability 12.1, name `NVIDIA GB10`. CUDA 13.0 toolchain, nvcc V13.0.88.

## Run log (chronological, oldest first)

### Run 1 — initial cold path (with all README single-GPU flags)

| Field | Value |
|---|---|
| Date | 2026-04-26 |
| Hardware | GB10 |
| Flags | `--fp8_kv_cache --block_offload --t5_cpu` |
| Resolution | 416×720 |
| FPS | 24 |
| Audio | 2.wav, 103.17 s |
| iter_total_num | 78 |
| Steady-state s/chunk | **27.91** |
| Effective FPS | ~1.15 |

This is the baseline that the chunk-timing UI captured (`生成完成 1/8, frames=21, 一个chunk耗时:27.9143s` was the first reading).

Conclusion: ~21× slower than real-time. Mostly PCIe traffic from `--block_offload`.

### Run 2 — drop `--block_offload` and `--t5_cpu`

| Field | Value |
|---|---|
| Date | 2026-04-27 |
| Hardware | GB10 |
| Flags | `--fp8_kv_cache` only |
| Resolution | 416×720 |
| FPS | 24 |

In progress / to be measured. Hypothesis: GB10's unified memory means the offload codepath was just shuffling tensors needlessly. Expect 3-5× speedup → ~5-10 s/chunk.

> **TODO**: fill in steady-state numbers once a long-enough run completes.

## What "steady-state" means

The first 1-2 chunks are NOT representative:
- Chunk 0 is "cold start": only 6 latent frames generated, no KV cache update logic exercised.
- Chunk 1 still triggers torch.compile autotune for any new tensor shapes.
- Chunk 2+ is steady-state.

Always quote the number from chunks 2-onward. The chunk-timing UI shows `min · max · avg` so you can see the gap.

## Reading the chunk-timing UI

After the patch in [04-patches.md#chunk-timing-in-status-card](04-patches.md#chunk-timing-in-status-card):

```
Chunk Time: last 5.20s (6.15 FPS) · avg 4.80s · min 4.10s · max 6.50s
```

| Field | Meaning |
|---|---|
| `last X.XXs` | most recent chunk's wall time |
| `(X.XX FPS)` | frames in that chunk / wall time — the directly comparable headline number |
| `avg X.XXs` | running mean across all chunks of this task |
| `min X.XXs` | fastest single chunk so far |
| `max X.XXs` | slowest |

`min` is roughly steady-state once a few chunks have passed. `max` typically = chunk 0 (autotune cost) until you've recompiled.

## Comparing to the paper

The paper claims **20 FPS on 2× H100/H200** with all FP8 paths active and sequence parallelism. That is:

- 2 GPUs × Hopper FP8 attention
- vllm FP8 GEMM (`enable_fp8_gemm`)
- xfuser ring-attention sequence parallelism
- SageAttention 3 (Hopper-tuned)

We have **1× Blackwell**, INT8 attention (SageAttention 2), no FP8 GEMM. Even fully optimised on GB10, expect 2-4× slower than the headline number — call it 5-10 FPS at best until SageAttention3 Blackwell + vllm cu13 are both wired up.

## How to extend this table

Every time you change flags or hardware, run a clean test and add a row. Template:

```markdown
### Run N — <one-line description>

| Field | Value |
|---|---|
| Date | YYYY-MM-DD |
| Hardware | <GPU> |
| Flags | `<flags>` |
| Resolution | WxH |
| FPS | N |
| Audio | <file>, <duration> s |
| iter_total_num | N |
| Steady-state s/chunk | X.XX (avg of chunks 2-N) |
| Effective FPS | X.XX |
```

Append an entry to [log.md](log.md) with `## [YYYY-MM-DD] benchmark | <one-line>`.
