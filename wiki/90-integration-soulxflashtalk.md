# 90 — Integration plan: add LiveAct as `model_type="live"` in SoulXFlashTalk

How to slot LiveAct into the existing gRPC inference service at `~/SoulXFlashTalk/`.

## Existing system recap

The SoulXFlashTalk architecture:
- **Python gRPC server** (`inference-service/server.py`) — owns the GPU, dispatches by `model_type`. Currently routes:
  - `lite` / `pro` → `code/flash_head/inference.py` (FlashHead 1.3B)
  - `base` → `code/flash_talk/inference.py` (FlashTalk 14B)
- **Go HTTP/WS server** (`go-server/`) — calls Python over gRPC at `unix:///tmp/soulx-inference.sock`. Validates `model_type` against `{base, pro, lite}` at `routes_model.go:18`.
- **mediamtx** — fan-out for the live MPEG-TS stream from go-server.

What LiveAct adds:
- A 4th model type: **`live`**
- A new inference module: `code/flash_live/inference.py` exposing the same interface as the existing two
- 2 new env vars: `LA_CKPT_DIR`, `LA_WAV2VEC_DIR`

## Architectural fit

LiveAct's runtime characteristics differ from FlashHead/FlashTalk:

| Aspect | FlashHead/Talk | LiveAct |
|---|---|---|
| Inference model | classic step diffusion | 3-step distilled, KV-cache AR |
| State across chunks | minimal | substantial (KV cache, pre_latent) |
| Audio module | separate model | fused into WanModel via cross-attn |
| Per-session size | small | huge (~10 GB KV cache pre-allocated) |
| Cold start cost | low | high (cache fill, autotune) |

The existing `inference.py` interface is essentially:
- `get_pipeline(...)` → builds models once
- `get_base_data(pipeline, prompt, image, seed, ...)` → returns prepared per-session data
- `get_audio_embedding(pipeline, audio, ...)` → encodes audio
- chunk hot path

LiveAct fits this contract. The bigger session state just lives inside the returned `base_data` object.

## Required changes (file list)

### Go side (1 line)

**`go-server/api/routes_model.go:18`**:
```diff
- if body.ModelType != "base" && body.ModelType != "pro" && body.ModelType != "lite" {
-     writeJSON(w, 400, map[string]any{"detail": "model_type must be 'base', 'pro', or 'lite'"})
+ if body.ModelType != "base" && body.ModelType != "pro" && body.ModelType != "lite" && body.ModelType != "live" {
+     writeJSON(w, 400, map[string]any{"detail": "model_type must be 'base', 'pro', 'lite', or 'live'"})
```

That's it for Go — the HTTP layer just needs to accept the new type.

### Proto (cosmetic)

**`proto/soulx.proto:44`**:
```diff
- string model_type = 1;  // "base", "pro", "lite"
+ string model_type = 1;  // "base", "pro", "lite", "live"
```

Comment update only — no regen needed since `model_type` is a string.

### Python `server.py` (~30 lines)

Add the env vars and dispatch branches.

**Configuration** (lines 42-46):
```python
LA_CKPT_DIR    = os.getenv("LA_CKPT_DIR",    "./models/SoulX-LiveAct/checkpoints/LiveAct")
LA_WAV2VEC_DIR = os.getenv("LA_WAV2VEC_DIR", "./models/SoulX-LiveAct/chinese-wav2vec2-base")
```

**`resolve_model_paths`** (line 61-64):
```python
def resolve_model_paths(mt):
    if mt == "base":
        return FT_CKPT_DIR, FT_WAV2VEC_DIR
    if mt == "live":
        return LA_CKPT_DIR, LA_WAV2VEC_DIR
    return FH_CKPT_DIR, FH_WAV2VEC_DIR
```

**`resolve_target_size`** (line 66-69):
```python
def resolve_target_size(mt):
    if mt == "base":
        return 768, 448
    if mt == "live":
        return 720, 416   # default for LiveAct
    return FH_HEIGHT, FH_WIDTH
```

**Inference module loader** (lines 191-214):
```python
import flash_live.inference as la_inf_mod
_la_inf = la_inf_mod
with open("flash_live/configs/infer_params.yaml") as f:
    _ip_la_raw = yaml.safe_load(f)
```

**`LoadModel` validation** (line 482):
```python
if mt not in ("base", "pro", "lite", "live"):
    return error
```

**Dispatch in chunk path** (e.g. lines 240-249):
```python
if mt == "base":
    _gp = _ft_inf.get_pipeline; _gb = _ft_inf.get_base_data; _ga = _ft_inf.get_audio_embedding
elif mt == "live":
    _gp = _la_inf.get_pipeline; _gb = _la_inf.get_base_data; _ga = _la_inf.get_audio_embedding
else:
    _gp = _fh_inf.get_pipeline; _gb = _fh_inf.get_base_data; _ga = _fh_inf.get_audio_embedding
```

Same pattern at every dispatch site (LoadModel, prepare_session, process_chunk, batch_generate).

### Python `code/flash_live/inference.py` — NEW

This is the actual integration work. Skeleton:

```python
"""SoulX-LiveAct inference module — exposes get_pipeline/get_base_data/get_audio_embedding/process_chunk."""

import torch
from PIL import Image
import torchaudio
from lightx2v.models.video_encoders.hf.wan.vae import WanVAE
from wan.modules.clip import CLIPModel
from wan.modules.t5 import T5EncoderModel
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
from model_liveact.model_memory import WanModel  # or model_memory_sp for multi-GPU
from util_liveact import (
    resample_audio, get_embedding, get_audio_emb,
    center_rescale_crop_keep_ratio, get_msk,
)

class LiveActPipeline:
    """Holds models + KV cache + per-session state."""
    wan: WanModel
    vae: WanVAE
    clip: CLIPModel
    t5: T5EncoderModel
    wav2vec: Wav2Vec2Model
    wav2vec_feat: Wav2Vec2FeatureExtractor
    kv_cache: dict   # the 3-step × 40-layer × {k, v} structure
    blksz_lst: list = [6, 8]
    timesteps: list  # [1000, 937.5, 833.33, 0]

def get_pipeline(ckpt_dir, wav2vec_dir, size, fps, world_size=1, device=0,
                 fp8_kv_cache=True, **kwargs):
    """Build all models + preallocate KV cache. Runs once at LoadModel."""
    # ... mirror generate.py:122-240 init logic
    # Return a LiveActPipeline instance.

def get_base_data(pipeline, prompt, image_path, seed, edit_prompts=None, **kwargs):
    """Per-session prep: CLIP encode, T5 encode, VAE encode of cond image. Returns dict."""
    # Mirror generate.py:260-299
    # Return: {clip_context, y, y_cut, context, edit_prompts, ref_target_masks, msk, ...}

def get_audio_embedding(pipeline, audio_path, fps, **kwargs):
    """Resample audio to 16kHz and run wav2vec over the whole clip. Returns the embedding tensor."""
    # Mirror generate.py:274-285
    # Return [T_video_frames, num_hidden_layers, 768]

def process_chunk(pipeline, base_data, audio_embedding, iteration,
                  pre_latent=None, **kwargs):
    """Run one chunk's 3 denoising steps + VAE decode. Mutates pipeline.kv_cache.
    Returns: {frames_rgb: bytes, frame_count: int, width: int, height: int, fps: int, pre_latent: tensor}.
    """
    # Mirror demo.py:645-728 minus the ffmpeg / Flask stuff.
    # The caller (server.py) is responsible for muxing frames out via gRPC.
```

The session lifecycle in the gRPC service:

```
client → LoadModel("live")
         server: get_pipeline(...) → kept in process global

client → PrepareSession(image, prompt, seed)
         server: base_data = get_base_data(pipeline, ...)
         server: store base_data keyed by session_id
         server: audio_embedding = get_audio_embedding(pipeline, audio_path, fps)
         server: store audio_embedding by session_id

(loop)
client → ProcessChunk(session_id, audio_chunk_pcm)
         server: chunk_result = process_chunk(pipeline, session_state[session_id], iteration, pre_latent)
         server: stream chunk_result.frames_rgb back

client → CloseSession(session_id)
         server: free session_state[session_id] (incl. kv_cache reset)
```

### Critical: KV cache reset between sessions

If you reuse the pipeline across sessions, **the KV cache must be wiped** between sessions, otherwise frame N of session 2 will see frames from session 1 in the compressed slots. Add an explicit reset:

```python
def reset_kv_cache(pipeline):
    for step in range(3):
        for layer in range(40):
            pipeline.kv_cache[step][layer]['k'].zero_()
            pipeline.kv_cache[step][layer]['v'].zero_()
            if pipeline.kv_cache[step][layer].get('fp8_kv_cache'):
                pipeline.kv_cache[step][layer]['k_scale'].zero_()
                pipeline.kv_cache[step][layer]['v_scale'].zero_()
```

Call this in PrepareSession or at the start of every new session_id.

## Considerations specific to LiveAct

### Concurrent sessions — challenging

The KV cache lives in the model object, not in `base_data`. Two concurrent sessions would clobber each other's caches. Options:

1. **Serialise sessions** (one at a time). Simplest. Latency-acceptable if chunks complete in seconds.
2. **Allocate N independent KV caches**, one per concurrent slot. Requires forking the cache structure — feasible but ~10 GB per slot.
3. **Pause/resume cache state** — save the cache when switching sessions, restore on resume. Slow (10 GB tensor copy).

Recommend (1) for v1.

### Audio chunk size

The existing FlashHead/Talk gRPC contract takes per-chunk PCM (`bytes pcm_f32`). LiveAct can match this — it's already designed for streaming audio (`--steam_audio` flag). The Python side needs to accumulate PCM into ~1.33s chunks (= one iteration's worth at 24fps with blksz_lst=[6,8]) and call `process_chunk` per accumulated chunk.

### Image size handling

Default `--size 416*720`. Other sizes WILL trigger torch.compile re-autotune (5-10 min). For production: pin one size, document it as the supported resolution, pre-warm the inductor cache as part of deployment.

If you must support multiple sizes: pre-warm each variant once at server startup so user-visible latency doesn't include compile cost.

### Memory budget per worker

Single LiveAct worker on GB10:
- Models: ~50 GB
- KV cache (FP8): ~2.5 GB
- Activations / scratch: ~5 GB
- **Per-process total: ~60 GB**

Two concurrent live sessions: would need either (1) two workers (impossible — need 2× the memory) or (2) sequential serving on one worker.

Realistic: 1 GB10 = 1 concurrent live session.

## Migration order

1. **Get LiveAct working standalone** ✅ (done — see [05-start-server.md](05-start-server.md))
2. **Build a minimal `flash_live/inference.py`** that exports the four functions and matches the FlashHead interface — but doesn't integrate yet (smoke test in isolation).
3. **Add the dispatch branches in `server.py`** behind a `LA_CKPT_DIR`-set guard so loading still works without LiveAct configured.
4. **Add Go validator update**.
5. **Test via gRPC** with a single concurrent session.
6. **Document the new env vars** in `~/SoulXFlashTalk/wiki/02-native-deploy.md`.
7. **Animation library exposure** — once gRPC works, add a separate API layer that takes animation names instead of raw Chinese prompts. The catalog from [30-animations-index.md](30-animations-index.md) becomes the registry.

## Animation controller layer (separate from gRPC)

The animation library work described in our chat is a **layer above** the gRPC interface, not part of it. Architecture:

```
Browser / MIDI / OSC / scripts
        │
        ▼
Animation Controller (Python or Go)
   - registry of named animations (catalog)
   - real-time triggers ("wave_right_hand for 2 chunks")
   - conflict detection (body-part overlap)
        │
        ▼
edit_prompt overrides on each chunk
        │
        ▼
gRPC ProcessChunk(prompt_override=<chinese>) ──→ LiveAct inference
```

The gRPC `ProcessChunkRequest` would gain an optional `prompt_override` field; the Python side checks it per chunk and (if set) uses it as `_context` for that iteration. This is a small proto change but enables real-time animation control without restarting the session.

## Open questions before implementation

1. **Does the existing `LoadModel` proto support large session-state?** Probably yes (it's just a `unix:///tmp/soulx-inference.sock` socket). But the 64 MB gRPC message size cap might bite if frames are returned uncompressed RGB — verify against `MAX_MSG_SIZE = 64 * 1024 * 1024` (currently 64 MB).
2. **Does the multi-rank path (`torchrun --nproc_per_node=2`) coexist cleanly with FlashHead's NCCL setup?** Both use distributed init; verify no conflict on `init_process_group`.
3. **Should we also expose `audio_cfg` and `--steam_audio` via gRPC?** Currently FlashTalk/Head don't have these knobs. LiveAct will need them to be live-tunable.

These are integration-time decisions; document the answer in this file when each is resolved.
