# 04 — Code patches we applied

Every modification we made to the SoulX-LiveAct repo (and adjacent envs/libs) to get it running on this hardware. Each patch describes WHAT, WHERE, and WHY, so they can be re-applied or reverted if upstream changes.

## Index

1. [`sageattention/core.py` — sm121 dispatch](#sageattentioncorepy-sm121-dispatch)
2. [`lightx2v/__init__.py` — lazy pipeline import](#lightx2vinit-lazy-pipeline-import)
3. [`generate.py` and `demo.py` — disable `enable_fp8_gemm()`](#disable-enable_fp8_gemm)
4. [`wan/modules/attention.py` — SDPA fallback for missing flash_attn](#wanmodulesattentionpy-sdpa-fallback)
5. [`demo.py` + `templates/index.html` — chunk timing in status card](#chunk-timing-in-status-card)

---

## sageattention/core.py — sm121 dispatch

**Why**: GB10 reports compute capability 12.1 (sm121). SageAttention v2.2.0's Python dispatcher only knows `sm120`. Kernels are already compiled for sm120 (Blackwell), so dispatching the same code path for sm121 works.

**Files patched**:
- `~/miniconda3/envs/liveact/lib/python3.10/site-packages/sageattention-2.2.0-py3.10-linux-aarch64.egg/sageattention/core.py`
- `~/realtime/SageAttention/sageattention/core.py` (source — so a rebuild bakes it in)

**Diff** at line 152:

```diff
- elif arch == "sm120":
-     return sageattn_qk_int8_pv_fp8_cuda(q, k, v, ..., pv_accum_dtype="fp32+fp16")
+ elif arch in ("sm120", "sm121"):
+     return sageattn_qk_int8_pv_fp8_cuda(q, k, v, ..., pv_accum_dtype="fp32+fp16")
```

**Reversibility**: revert by deleting the `, "sm121"` and the kernel still works on H100/H200/4090/5090.

---

## lightx2v/__init__.py — lazy pipeline import

**Why**: SoulX-LiveAct's `generate.py:18` does:

```python
from lightx2v.models.video_encoders.hf.wan.vae import WanVAE as LightVAE
```

This triggers `lightx2v/__init__.py`, which **eagerly imports `LightX2VPipeline`**, which transitively imports every runner (LTX2, WorldMirror, HunyuanVideo). Those runners require `av` (PyAV), `flash_attn`, `qtorch`, `redis`, `aio-pika`, etc. — none of which we want for VAE-only use.

**File patched**: `~/miniconda3/envs/liveact/lib/python3.10/site-packages/lightx2v/__init__.py`

**Diff**:

```diff
import lightx2v_platform.set_ai_device
from lightx2v import common, models, utils
- from lightx2v.pipeline import LightX2VPipeline
+ try:
+     from lightx2v.pipeline import LightX2VPipeline
+ except ImportError:
+     LightX2VPipeline = None
```

**Reversibility**: trivial — drop the try/except. Will then fail unless all those server-side runner deps are installed.

---

## Disable `enable_fp8_gemm()`

**Why**: `enable_fp8_gemm()` (in `fp8_gemm.py`) wraps each `nn.Linear` with an `FP8Linear` that imports `vllm.model_executor.layers.quantization.utils.quant_utils`. Our vllm 0.11.0 was built against CUDA 12 (`libcudart.so.12`) but the system has CUDA 13 only. Result:

```
ImportError: libcudart.so.12: cannot open shared object file: No such file or directory
```

Fixing properly requires a vllm cu13 build (≥0.13). Quicker fix for now: skip the FP8 GEMM wrapping. We lose the FP8 matmul speedup but keep FP8 KV cache.

**Files patched**:
- `generate.py:200` — comment out the call before the model loads.
- `demo.py:127` — same.

```python
# Disabled: vllm 0.11.0 (CUDA 12) incompatible with system CUDA 13.
# Re-enable after upgrading vllm to a cu13 build.
# enable_fp8_gemm(wan_i2v_model, options=FP8GemmOptions())
```

**Reversibility**: uncomment, but you'll need a cu13 vllm. See [22-optimizations.md](22-optimizations.md#3-re-enable-fp8-gemm).

---

## wan/modules/attention.py — SDPA fallback

**Why**: `wan/modules/clip.py:85` calls `flash_attention(...)` with `version=2`. The original `flash_attention()` falls into `else: assert FLASH_ATTN_2_AVAILABLE` — hard fail without flash_attn installed. Building flash_attn for Blackwell aarch64 is non-trivial and we don't need it (CLIP is the only caller; runs once per session).

**File patched**: `~/realtime/SoulX-LiveAct/wan/modules/attention.py:111-127`

**Diff**: replaced the `else: assert FLASH_ATTN_2_AVAILABLE; ...` branch with `elif FLASH_ATTN_2_AVAILABLE: ...; else: <SDPA path>`. SDPA path reshapes the varlen-packed inputs `[(B*L), N, C]` back into `[B, N, L, C]` for `torch.nn.functional.scaled_dot_product_attention`, then transposes back.

```python
else:
    # SDPA fallback for systems without flash_attn (e.g. Blackwell/aarch64).
    q_b = q.unflatten(0, (b, lq)).transpose(1, 2)
    k_b = k.unflatten(0, (b, lk)).transpose(1, 2)
    v_b = v.unflatten(0, (b, lk)).transpose(1, 2)
    x = torch.nn.functional.scaled_dot_product_attention(
        q_b, k_b, v_b, attn_mask=None, is_causal=causal,
        dropout_p=dropout_p, scale=softmax_scale,
    )
    x = x.transpose(1, 2).contiguous()
```

**Reversibility**: revert if you install flash_attn — the elif path still uses flash_attn natively when available.

---

## Chunk timing in status card

**Why**: The frontend status card showed only `Chunk Progress: 5 / 7` with no per-chunk time. We need that to benchmark across hardware/configs.

**Files patched**:
- `demo.py:631-727` — added `chunk_times = []` accumulator; after each chunk, computed `last`, `avg`, `min`, `max` (in seconds) and `last_chunk_fps`, then included them in `update_task_status(...)`.
- `templates/index.html:486-512` — added a `<div><strong>Chunk Time:</strong> <span id="chunk-time">—</span></div>` row, plus JS in `renderTaskStatus(data)` to render `last X.XXs (X.XX FPS) · avg X.XXs · min X.XXs · max X.XXs`.

**Effect on UI**: status card now shows e.g.

```
Task State: generating
Chunk Progress: 5 / 7
Chunk Time: last 5.20s (6.15 FPS) · avg 4.80s · min 4.10s · max 6.50s
Stream Ready: Yes
```

**Reversibility**: trivial — drop the new fields and the new HTML row.

---

## Patches to the launch command (not code, but environment)

These aren't code patches but are needed to launch successfully:

- **`GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000`** — bypass `_dl_add_to_slotinfo: Assertion idx == 0 failed!` glibc TLS slot exhaustion when many .so files with thread-local storage get dlopened. See [05-start-server.md](05-start-server.md) and [23-troubleshooting.md](23-troubleshooting.md#tls-assertion-at-startup).

- **`USE_CHANNELS_LAST_3D=1`** — README convention, enables channels-last memory layout for 3D conv (the VAE).

- **`huggingface-cli` → `hf`** — the old CLI is deprecated in `huggingface_hub` ≥1.0; use `hf download ...` instead.
