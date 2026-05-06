# 11 — Streaming, KV cache, ConvKV memory, neighbor forcing

The autoregressive streaming heart of LiveAct. This is what makes hour-scale video generation in constant memory possible.

## The 14-frame KV window

Every transformer block keeps a KV cache shaped:

```
k, v: [1, 14 * frame_len, 40 heads, 128 dim]   # FP8 or BF16
```

`14 = sum(blksz_lst) = 6 + 8`. This holds:

- Slots 0-6 (6 frames worth of tokens) → "compressed neighbors" (older context, summarised by Conv1d)
- Slots 6-14 (8 frames worth of tokens) → "recent neighbors" (full-resolution latest frames)

`frame_len = (height // 16) * (width // 16)` — number of patch-tokens per latent frame. At 416×720: `frame_len = 26 × 45 = 1170`. So each k/v tensor is roughly `1 × 16,380 × 40 × 128` ≈ 168 MB at BF16, ~42 MB at FP8.

There are **40 layers × 3 timesteps × 2 (k+v) = 240** such tensors in the cache. Total ≈ 10 GB at BF16, ~2.5 GB at FP8.

## The denoising step structure

For each chunk, the model runs **3 denoising steps**:

```python
timesteps = [1000.0, 937.5, 833.33, 0.0]   # 4 values, 3 deltas
for i in range(3):
    noise_pred = wan_i2v_model([latent], t=timesteps[i], kv_cache=kv_cache[i], ...)
    dt = (timesteps[i] - timesteps[i+1]) / 1000
    latent = latent + (-noise_pred) * dt
```

Each step has its OWN KV cache (3 separate caches). This is a 3-step distilled diffusion — these timesteps are hardcoded in the model.

## Per-block forward (`WanAttentionBlock` in `model_liveact/model_memory.py:394-509`)

For one block at one timestep:

```
input x → modulation (per-block scale-shift)
  → self_attn(x)        ← reads & writes layer's KV cache (this iter's frames)
  → cross_attn(x, text) ← reads T5 context (static per session)
  → cross_attn(x, clip) ← reads CLIP context (static per session)
  → audio_cross_attn(x, audio_embs)  ← additive gate, audio injection
  → ffn(x)
  → output
```

Audio is added **additively** (not multiplicatively): `x = x + x_a`. And the audio cross-attn output is **zeroed for the first frame of each chunk**:

```python
if start_f == 0:
    x_a[:, :frame_seqlen] = 0
```

Practical implication: the first frame of every chunk is "audio-free" — gives the prompt-driven (text/CLIP) context relatively more authority over body pose at chunk boundaries.

## ConvKV Memory — the compression mechanism

After iteration 1 (`update_cache=True`), the KV cache shifts old frames into compressed slots. The compression is a depthwise `Conv1d(kernel=5, stride=5)`:

```python
self.memory_proj_k = nn.Conv1d(dim, dim, kernel_size=5, stride=5, groups=dim, bias=False)
self.memory_proj_v = nn.Conv1d(dim, dim, kernel_size=5, stride=5, groups=dim, bias=False)
nn.init.constant_(self.memory_proj_k.weight, 1.0 / 5.0)   # learnable, init as mean-pool
```

So 5 frames worth of tokens collapse into 1 compressed slot. Initialised as mean pooling but **learnable**.

The aging logic at `model_liveact/model_memory.py:271-293` (paraphrased):

```python
if update_cache:
    fs = frame_len  # short alias
    # Take frames 2-7 from cache, compress to 1 slot, write to slot 2
    k_cache[:, 2*fs:3*fs] = k_compress(k_cache[:, 2*fs:7*fs])
    # Take frames 7-12, compress, write to slot 3
    k_cache[:, 3*fs:4*fs] = k_compress(k_cache[:, 7*fs:12*fs])
    # Move latest frames 12-14 to slots 4-6
    k_cache[:, 4*fs:6*fs] = k_cache[:, 12*fs:14*fs]
```

Then this iter's new k/v get written to slots 6-14 (the 8 newest "recent" slots). On iter 0 (cold start), slots 0-6 get initialised instead (the 6-frame iter 0 produces).

**Net result**: cache size stays constant at 14 frame-slots, but it covers an ever-growing temporal window because old slots are summaries-of-summaries.

## Neighbor Forcing

Every frame the model generates can attend to:
- All ~6 compressed older frames (slots 0-6, "ancient" context)
- All 8 recent frames (slots 6-14, "neighbor" context, full resolution)

The paper calls this "Neighbor Forcing": diffusion-step-aligned **recent** latents are an inductive bias for AR diffusion. The model can produce coherent long video because it always has full-resolution recent context plus a compressed memory of further-back state.

This is structurally different from a pure causal transformer (which would attend over an unbounded prefix) and from a sliding window (which would forget completely).

## fp8_kv_cache flag

When set, KV cache is stored in `torch.float8_e4m3fn` and dequantised to BF16 on load:

```python
def _quantize_kv_tensor(self, kv):
    fp8_max = torch.finfo(torch.float8_e4m3fn).max  # ≈ 448
    scale = kv.detach().abs().amax(dim=-1, keepdim=True).to(torch.float32)
    scale = torch.clamp(scale / fp8_max, min=1e-12)
    q_kv = (kv / scale.to(dtype=kv.dtype)).to(torch.float8_e4m3fn)
    return q_kv.contiguous(), scale.contiguous()
```

Per-token scaling: max across the head-dim becomes the scale for all heads at that token. Memory savings ~50%; quality loss negligible. Orthogonal to SageAttention's FP8 attention (one is storage, the other is compute). See `model_liveact/model_memory.py:218-253`.

## block_offload mechanism

When set: only the 40 transformer blocks get offloaded; embeddings stay on GPU. A `WanBlockOffloadManager` two-slot ring buffer prefetches block N+1 on a separate stream while block N is being computed.

```python
if args.block_offload:
    for name, child in wan_i2v_model.named_children():
        if name != 'blocks':
            child.to(device)
    wan_i2v_model.enable_block_offload(onload_device=...)
```

PCIe transfer cost on consumer hardware is ~50-80 ms per block. With prefetch overlap, effective overhead ~20-40 ms × 40 blocks × 3 steps = **2.4-4.8 sec per chunk added latency**.

**On GB10 (unified memory) this is counter-productive**: there's no real CPU↔GPU boundary, but the manager still shuffles tensors via the offload codepath. We dropped this flag — see [22-optimizations.md](22-optimizations.md).

## start_idx / end_idx (the AR pointer)

Each `process_chunk` passes `start_idx`, `end_idx` to the WanModel forward. These mark where in the cache the new frames go:

```python
arg_c = {
    ...
    'start_idx': sum(blksz_lst[:f_idx]) * frame_len,        # 0 on iter 0; 6*frame_len on iter ≥1
    'end_idx':   sum(blksz_lst[:f_idx+1]) * frame_len,      # 6*frame_len on iter 0; 14*frame_len on iter ≥1
    'update_cache': iteration > 1,                           # don't update cache on warm-up iter
}
```

The model uses these to slice the new-frame region from inside the 14-slot cache.

## What `update_cache` does

- `iteration == 0`: writes new k/v to slots 0-6 (cold start, fills the "compressed" half with fresh frames). `update_cache=False`.
- `iteration == 1`: writes new k/v to slots 6-14, **but does not yet age old slots**. `update_cache=False`. This is the warm-up — gives the model one step before compression starts.
- `iteration ≥ 2`: ages old slots (Conv1d compress slots 2→3 and 7→3 into slot 4), then writes new frames to 6-14. `update_cache=True`.

This means: the first two chunks are not "real" steady-state output — they're cache initialisation. Quality stabilises from chunk 2 onward.

## Sequence parallelism (multi-GPU only)

Used only when `WORLD_SIZE > 1` (e.g. `torchrun --nproc_per_node=2`). The variant `model_liveact/model_memory_sp.py` partitions the sequence across ranks; KV cache size scales as `frame_len * 14 // world_size`. xfuser provides the ring-attention path.

Not used on single-GPU GB10. Documented here for completeness.

## Practical constraints for the gRPC integration

1. **You cannot skip iteration 0.** The first chunk fills cache slots 0-6 — without it, the model has no context.
2. **Quality stabilises at iteration 2+**. If your client requires perfect output from the very first chunk, prepend a warm-up pass (or accept that frames 0-32 may be lower quality).
3. **State must persist between RPCs**. The `kv_cache` dict, `pre_latent`, audio embedding, CLIP context, T5 context, and `y` must all live as long as the session. Eviction = end of session.
4. **Cache state is per-session**. Two concurrent sessions need two separate cache dicts. There is no sharing.
5. **Sustained prompts decay.** If you hold a prompt-edit for many chunks, the early "instruction" frames age out via Conv1d compression — by ~10 chunks the directive is significantly diluted.
