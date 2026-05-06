# 22 — Optimisations (effort/gain ranked)

How to make generation faster on this hardware.

## Summary

Best effort/gain order:

1. ✅ Drop `--block_offload` (done) — biggest win on unified-memory GB10
2. ✅ Drop `--t5_cpu` (done)
3. ⏳ Re-enable FP8 GEMM (needs vllm cu13)
4. ⏳ Build SageAttention 3 for Blackwell
5. ⚙️ Use channels-last 3D consistently (already on via env var)
6. ⚙️ Lower resolution (quality trade)
7. ❌ Reduce diffusion steps (would break the 3-step distilled model)
8. ❌ Multi-GPU sequence parallelism (we only have 1 GPU)

---

## 1. Drop `--block_offload` ✅ done

**What it did**: the offload manager moved each of the 40 transformer blocks between CPU and "GPU" memory between forward passes, with a 2-slot ring buffer and async prefetch.

**Why we had it on**: README said it's for "consumer 4090/5090 GPUs". We added it blindly.

**Why it was wrong on GB10**: the Spark has **128 GB unified memory**. There is no separate CPU and GPU memory pool. The model is ~50 GB total — fits comfortably without any offload. Yet the offload manager still went through the motions of "moving" tensors via the offload codepath, adding pure overhead.

**Expected speedup**: 3-5× on this hardware. Confirmed pending — see [21-benchmarks.md](21-benchmarks.md).

**Effort**: drop the flag from the launch command. Zero.

## 2. Drop `--t5_cpu` ✅ done

**What it did**: kept the umt5-xxl encoder weights on CPU, ran prompt encoding on CPU, transferred the result to GPU.

**Why we had it on**: README's consumer-GPU recipe.

**Why it was wrong on GB10**: same as above — T5 is ~28 GB, fits trivially in unified memory. CPU-side T5 inference is slower than GPU-side, AND the data has to be ferried into the GPU compute path anyway.

**Expected gain**: small (per-session one-off cost, not per-chunk). ~50-100 ms saved per session. Marginal but free.

**Effort**: drop the flag. Zero.

## 3. Re-enable FP8 GEMM ⏳

**What it would do**: replace each `nn.Linear` in the WanModel with `FP8Linear` (using vllm's quantization kernels). FFN matmuls are the bulk of compute time per chunk.

**Why it's currently disabled**: `fp8_gemm.py:98+` imports vllm.model_executor → vllm.platforms.cuda → `import vllm._C` (the compiled extension), which links against `libcudart.so.12`. Our system has CUDA 13 only, so this fails:

```
ImportError: libcudart.so.12: cannot open shared object file
```

We commented out `enable_fp8_gemm()` in `generate.py` and `demo.py`. The model runs in BF16 GEMM instead — correct, slower.

**Fix**: upgrade vllm to a cu13 build. From `pip index versions vllm`, latest is **0.19.1**. Likely path:

```bash
pip install vllm==0.19.1
```

Risk: vllm 0.19.1 declares `torch==2.10.0`. Will downgrade our `torch 2.11.0+cu130 → torch 2.10.0+cu130`. May break:
- Compiled SageAttention egg (built against torch 2.11) — likely needs rebuild
- Compiled local decord (built against torch 2.11) — possibly OK, possibly needs rebuild

**Mitigation strategies (pick one)**:
- (a) Test in a fresh `liveact-cu13fp8` env without disturbing the working one
- (b) Pin a specific vllm version that has cu13 wheels but doesn't downgrade torch — search PyPI for combos
- (c) Build vllm from source against torch 2.11 + cu13

**Expected speedup**: 1.5-2× on FFN (which is roughly half the model compute). Compounds with #1.

**Effort**: maybe 2-4 hours including rebuilding sageattention if needed.

After re-enabling: in `generate.py` and `demo.py`, uncomment the `enable_fp8_gemm(...)` call we disabled.

## 4. Build SageAttention 3 for Blackwell ⏳

**What it would do**: replace SageAttention 2's INT8 attention kernels with SageAttention 3's **FP8 attention kernels** specifically tuned for Blackwell. This is the path the paper uses to hit 20 FPS.

**Where the code is**: already cloned at `~/realtime/SageAttention/sageattention3_blackwell/`.

**What we have today**: SageAttention 2.2.0 with INT8 dispatch on sm120/sm121 (after our patch in [03-build-sageattention.md](03-build-sageattention.md)).

**What's missing**: actually running the build for the v3 Blackwell variant. Likely subdir has its own `setup.py`. Has not been investigated yet.

**Expected speedup**: 2-3× on attention, which is roughly half the model compute → ~1.5-2× total.

**Effort**: 2-4 hours. May require additional patches for sm121 specifically (v3 might assume sm120 only).

## 5. Channels-last 3D ✅ done

`USE_CHANNELS_LAST_3D=1` env var. Tells the VAE 3D conv path to use channels-last memory layout. Already on per the README launch script.

**Effect**: minor speedup on VAE encode/decode. Already enabled; no further action needed.

## 6. Lower resolution ⚙️

`--size 416*720` → `--size 320*512` (or smaller).

**Effect**: latent grid scales as 1/8 each axis, attention compute scales as `frame_len² × num_heads × num_layers`. 416×720 → 320×512 is ~0.6× the area, ~0.36× the attention cost.

**Trade**: visible quality loss. Quick test only.

## 7. Reduce diffusion steps ❌

The model is **3-step distilled** — the timesteps `[1000, 937.5, 833.33, 0]` are baked into the trained model. Going to 2 steps will trash quality. There's no equivalent trained 2-step model in the repo.

## 8. Multi-GPU sequence parallelism ❌

`torchrun --nproc_per_node=2` enables xfuser ring-attention with sequence parallelism. Splits the per-chunk sequence across GPUs. **Doesn't apply to GB10** (single-chip).

If you ever cluster two Sparks together via NCCL, this would activate, but that's not a single-machine optimisation.

## Combined target

If we land #1 + #3 + #4: combined ~10-15× speedup over the baseline 27.9 s/chunk.

| Stage | Steady-state s/chunk (estimate) | Effective FPS | Real-time? |
|---|---|---|---|
| Baseline (all README flags) | 27.9 | 1.1 | No (24× slower) |
| + drop offload (#1) | ~6-8 | 4-5 | No (~5× slower) |
| + FP8 GEMM (#3) | ~3-5 | 6-10 | Close |
| + SageAttention3 (#4) | ~1.5-2.5 | 13-20 | **Real-time** |

(Estimates only — until measured we don't know.)

## What an integrated production system would look like

For a live-streaming product on this hardware: aim for #1 + #3 + #4 all enabled, plus:

- Pre-load and warm up at server startup (eat the autotune cost once, not per session)
- Use the inductor cache (`~/.cache/torch/inductor`) so warm-ups are short on subsequent restarts
- Pin resolution and fps so torch.compile cache hits consistently
- Run the inductor compile as part of provisioning, not as part of user-visible latency
