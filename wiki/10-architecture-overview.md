# 10 — Architecture overview

How the LiveAct system is wired end-to-end. For deeper dives see [11-streaming-kv-cache.md](11-streaming-kv-cache.md), [12-conditioning.md](12-conditioning.md), [13-output-pipeline.md](13-output-pipeline.md).

## What it is

LiveAct = **autoregressive streaming video diffusion** built on Wan2.1 (14B I2V) plus a 4B audio module. Distinct from FlashHead/FlashTalk in that it **maintains state across chunks** via a KV cache that compresses old frames as it generates — "ConvKV Memory" + "Neighbor Forcing" in the paper.

## Components & sizes

| Component | What it does | File | Approx size (BF16) |
|---|---|---|---|
| **WanModel** | The 40-block diffusion backbone | `model_liveact/model_memory.py` | ~28 GB |
| **VAE** (LightVAE) | Encode cond image; decode latent → RGB | `lightx2v/.../wan/vae.py` | ~2 GB |
| **CLIP** (open-clip-XLM-Roberta-ViT-H/14) | Encode cond image to patch features | `wan/modules/clip.py` | ~1.3 GB |
| **T5** (umt5-xxl encoder) | Encode prompt | `wan/modules/t5.py` | ~28 GB |
| **Wav2Vec2** (chinese-wav2vec2-base) | Encode audio | `src/audio_analysis/wav2vec2.py` | ~0.4 GB |
| **AudioProjModel** (the "4B audio module") | Project Wav2Vec2 hidden states to context tokens | `model_liveact/model_memory.py:557-620` | bundled in WanModel ckpt |
| **KV cache (preallocated)** | Per-block KV state across chunks | runtime | ~2-4 GB |

**Total memory at peak**: ~65-70 GB. On GB10 (128 GB unified) this fits comfortably.

## End-to-end pipeline (one chunk)

```
INPUTS (per session)
─────────────────────
audio (any sr)           cond_image (PIL RGB)        prompt (str, Chinese)
    │                          │                          │
    ▼                          ▼                          ▼
torchaudio.load          PIL.Image.open + transform   tokenize + pad to 512
torchaudio.speed         center_rescale_crop          T5EncoderModel
torchaudio.Resample(16k) Resize(224,224)+Normalize    [1, ≤512, 4096]
   * 3.0 amplitude       [1, 3, 224, 224]                    │
        │                          │                         │
        ▼                          ├──── CLIP visual ──── [1, 257, 1280]
Wav2Vec2.from_pretrained           │   (use_31_block=True,           │
[T_audio, num_layers, 768]         │    penultimate transformer      │
        │                          │    layer output)                │
        │                          │                                 │
        ▼                          ▼                                 │
AudioProjModel        VAE.encode(padded video)                       │
[B, frames, 32, 768]  [1, 16, ~13, H/8, W/8]                         │
        │                  │                                         │
        │                  ├── + first-frame mask msk                │
        │                  ▼                                         │
        │             y = [1, 16+4, frame_num, lat_h, lat_w]         │
        │                  │                                         │
        ├──────────────────┴─────────────────────────────────────────┘
        │                                          ┌────────────────┐
        │                                          │ WanModel       │
        │   audio_embs   ───────────────────────►  │  40 blocks     │
        │   y, clip_ctx  ───────────────────────►  │  3 timesteps   │
        │   text_ctx     ───────────────────────►  │  KV cache      │
        │                                          │  (compresses   │
        │                                          │   old frames)  │
        │                                          └───────┬────────┘
        │                                                  │ latent
        │                                                  ▼
        │                                       VAE.decode (with 3-frame overlap)
        │                                       [1, 3, T, H, W] in [-1, 1]
        │                                                  │
        │                                                  ▼
        │                                       (x + 1) * 127.5 → uint8 RGB
        │                                                  │
        │                                          ┌───────┴────────┐
        │                                          ▼                ▼
        │                            HLS ffmpeg (live stream)  MP4 ffmpeg
        │                                          │                │
        └─── audio remux ─────────────────────────►│                │
                                                   ▼                ▼
                                          live.m3u8 + .ts    final.mp4
                                          (HLS player)       (download)
```

## Lifecycle phases

Every operation falls into one of three timing buckets:

### Once at startup (~30s + first-call autotune ~5-10 min)

- Load all five model checkpoints (~50 GB total)
- Initialise per-block KV cache slots (40 blocks × 3 timesteps)
- `init_kvidx(frame_len, world_size)` on each block
- `torch.compile(mode="max-autotune-no-cudagraphs")` traces the model on first forward call

### Once per session (~100-300 ms)

- CLIP visual encode the cond image → kept around as `clip_context`
- T5 encode the prompt → kept as `context`
- VAE encode the cond image (padded with zeros to `frame_num=53`) → `y` latent
- Resample full audio to 16 kHz and run Wav2Vec2 over it → `audio_embedding` for whole clip

### Per chunk (~hundreds of ms on H100, seconds on GB10)

- Slice audio embedding for this chunk (with neighbor window of ±2 frames)
- Run audio through `AudioProjModel` (cross-attn-shaped output)
- Sample fresh random latent noise for this chunk
- 3 denoising steps on the full WanModel forward
- VAE decode (with 3-frame overlap from previous chunk)
- Tensor → uint8 RGB → ffmpeg stdin

## Block-iteration math

```
blksz_lst = [6, 8]
fps = 24
vae_stride = (4, 8, 8)

iteration 0: 6 latent frames → 6×4 = 24 pixel frames @ 24fps = 1.000s
iteration N: 8 latent frames → 8×4 = 32 pixel frames @ 24fps = 1.333s

iter_total_num = int(audio_len_sec / (vae_stride[0] * blksz_lst[-1] / fps)) + 1
              = int(audio_len_sec * 24 / 32) + 1
```

| Audio length | iter_total_num |
|---|---|
| 1.wav (37.76s) | 29 |
| 2.wav (103.17s) | 78 |

The first iteration is a "cold start" — only 6 frames, no cache update. From iteration 1 onward, the chunk is steady-state (8 frames, KV cache aging happens). You cannot skip iteration 0.

## State that persists across chunks within a session

| State | Type/Shape | Lifecycle |
|---|---|---|
| `kv_cache[step][layer]` | dict of `{k, v}` of shape `[1, 14*frame_len, 40, 128]` | mutated each iter; compressed via Conv1d for old frames |
| `pre_latent` | tensor `[16, 8, H/8, W/8]` | last latent of previous iter, used for 3-frame VAE overlap |
| `audio_embedding` | precomputed, `[T_audio, 1, 768]` | static (full audio precomputed at session start unless `--steam_audio`) |
| `clip_context` | `[1, 257, 1280]` | static |
| `context` (T5) | `[1, ≤512, 4096]` | static, replaced inside an `edit_prompt` window |
| `y` (image latent + mask) | `[1, 20, frame_num, lat_h, lat_w]` | static |
| iteration counter | int | drives `update_cache=True` for iter ≥ 2 |

This is what an integrated session in the gRPC service has to keep alive between `process_chunk` RPCs. See [90-integration-soulxflashtalk.md](90-integration-soulxflashtalk.md).

## Why the GB10 path is different from the README

The README's headline numbers (20 FPS, 2× H100) assume:
- 2 GPUs with NCCL sequence parallelism
- FP8 attention via SageAttention 3
- FP8 GEMM via vllm

We have:
- 1 GPU (GB10, single Blackwell chip)
- SageAttention 2.2.0 (INT8 attention)
- FP8 GEMM disabled (vllm cu13 mismatch)

So our chunk times will be slower than the paper. See [21-benchmarks.md](21-benchmarks.md) for measured numbers.
