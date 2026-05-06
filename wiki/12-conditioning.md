# 12 — Conditioning subsystems

How the four input conditions (image, audio, text, image latent) are processed and injected into the WanModel.

## Image → CLIP visual context

`wan/modules/clip.py` — open-clip-XLM-Roberta-ViT-H/14:

| Spec | Value |
|---|---|
| Vision arch | ViT-H/14, 32 layers, 16 heads |
| Image size | 224 × 224 |
| Patch | 14 × 14 → 16×16 = 256 + 1 cls = 257 tokens |
| Output dim | 1280 |
| Output shape | `[1, 257, 1280]` |
| Checkpoint | `ckpt_dir/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth` |

**Critical detail**: `clip.visual(cond_image)` is called with `use_31_block=True` at `wan/modules/clip.py:541`. This means it uses **`self.transformer[:-1](x)`** — all 32 layers EXCEPT the last. The intermediate output preserves spatial structure better than the final pooled CLIP embedding.

### Preprocessing (`generate.py:243-248`):

```python
transform = transforms.Compose([
    center_rescale_crop_keep_ratio(...),   # util_liveact.py:7-24
    transforms.ToTensor(),                  # [3, H, W] in [0, 1]
    transforms.Resize((224, 224)),
    transforms.Normalize([0.5]*3, [0.5]*3), # → [-1, 1]
])
cond_image = transform(image).unsqueeze(1).unsqueeze(0).to(device, torch.bfloat16)
# shape: [1, 3, 1, 224, 224]
```

### Lifecycle

CLIP runs **once per session**. After encoding, `clip.model.cpu()` is called to free GPU memory; only the `clip_context` tensor stays on GPU. Reused across all chunks.

**No face cropping** (unlike FlashHead's `--use_face_crop`). Whole-image conditioning only.

## Image → VAE latent (the first-frame anchor)

The cond image isn't only fed to CLIP. It's also encoded to latent space and used as the **first-frame anchor** — the model's job is to inpaint the remaining frames.

```python
# generate.py:288-296
frame_num = (sum(blksz_lst) - 1) * 4 + 1   # = 53
msk = get_msk(frame_num, cond_image, vae_stride, device)
video_frames = torch.zeros(1, cond_image.shape[1], frame_num - cond_image.shape[2], height, width)
padding_frames = torch.concat([cond_image, video_frames], dim=2)   # [1, 3, 53, H, W]
y = vae.encode(padding_frames).to(wan_i2v_model.device).unsqueeze(0)
y = torch.concat([msk, y], dim=1)   # [1, 16+4, frame_num/4+1, lat_h, lat_w]
```

The mask `msk` marks "this is the conditioning frame; the rest are zeros to be filled in" — first frame channel = 1, all others = 0. It gets concatenated with the latent so the WanModel knows which frames are anchors vs to-be-generated.

VAE used: `WanVAE` from lightx2v with `Wan2.1_VAE.pth` checkpoint. Stride `(4, 8, 8)` — 4× temporal compression, 8× spatial each axis.

## Audio → Wav2Vec2 → AudioProjModel → cross-attn

### Wav2Vec2

`Wav2Vec2Model.from_pretrained(args.wav2vec_dir)` — pointing at `chinese-wav2vec2-base`. Loaded once at startup, kept on GPU in BF16.

### Audio preprocessing (`generate.py:274-280`)

```python
audio_ori, sr_ori = torchaudio.load(audio_path)
audio, sr = resample_audio(audio_ori, sr_ori, fps)
# ↑ Internally:
#   torchaudio.functional.speed(audio, sr, factor=25/fps)
#   torchaudio.transforms.Resample(sr_orig, 16000)
#   * 3.0 amplitude scaling
audio_embedding = get_embedding(audio[0], wav2vec_feature_extractor, audio_encoder, device=device)
```

The `25/fps` speed adjustment is suspicious — likely a holdover from when 25 was the default fps. Doesn't break things but is conceptually weird.

### What `get_embedding` returns

`util_liveact.py:45-76`. Stacks **all wav2vec hidden states** (not just `last_hidden_state`):

```python
torch.stack(embeddings.hidden_states[1:], dim=1)   # [T, num_hidden_layers, 768]
```

Then linear-interpolates time dimension to match `video_length = audio_duration_sec * fps`. Final shape: `[T_video_frames, num_hidden_layers, 768]`.

### Per-chunk slicing (`util_liveact.py:27-32`)

For each chunk's frames, pick a **5-frame neighborhood** (±2):

```python
indices = (torch.arange(5) - 2) * 1   # [-2, -1, 0, 1, 2]
center_indices = torch.arange(audio_start_idx, audio_end_idx).unsqueeze(1) + indices
center_indices = torch.clamp(center_indices, min=0, max=len(audio_embedding)-1)
audio_emb = audio_embedding[center_indices][None, ...]
# shape: [1, frames_in_chunk, 5, num_hidden_layers, 768]
```

### AudioProjModel (`model_liveact/model_memory.py:557-620`)

Projects neighborhood-windowed wav2vec embeddings → context tokens for cross-attn:

```
input:  [B, F, W, hidden_layers, 768]   W=5 first chunk, 12 later
proj1: MLP
proj2: MLP
final: project to (32 tokens × 768 dim)
output: [B, F, 32, 768]   then reshape to [B*F, 32, 768] for cross-attn
```

This is **the "4B audio module"** the README mentions. It's what turns raw audio embeddings into cross-attention-shaped context tokens that the WanModel blocks can consume.

### Audio causality

Strictly causal — wav2vec is computed once per session over the whole audio, but at inference time only past audio is sliced. No future-audio lookahead. Streaming audio in real-time IS possible architecturally; needs `--steam_audio` to activate the per-chunk re-extraction path.

## Text → T5 prompt context

`wan/modules/t5.py:472-514`. umt5-xxl encoder (24 transformer layers, dim=4096, 64 heads). Multilingual; supports Chinese natively.

```python
# Loaded from ckpt_dir/models_t5_umt5-xxl-enc-bf16.pth
# Tokenizer at ckpt_dir/google/ (umt5-xxl tokenizer)
# Max sequence: 512 tokens (padded)
context = T5EncoderModel(text)   # → [1, ≤512, 4096]
```

### T5 lifecycle

- `--t5_cpu` flag: load weights to CPU, run inference on CPU. Saves ~28 GB GPU memory at the cost of latency.
- Without flag: T5 lives on GPU. Encoding is fast (~50 ms).

On GB10 unified memory, dropping `--t5_cpu` is a free perf win — see [22-optimizations.md](22-optimizations.md).

### Prompt encoding contract

- One T5 forward per unique prompt. Cached as `context = [encoded]`.
- Edit prompts (per-chunk overrides) are also pre-encoded at session start, stored in `edit_prompts: dict`.
- During the chunk loop: `_context = context` by default; if any `edit_prompt` window matches the current iteration, `_context = [v]` (replaces the whole context).

```python
# generate.py:323-328
_context = context
if edit_prompts:
    for k, v in edit_prompts.items():
        if ast.literal_eval(k)[0] <= _ <= ast.literal_eval(k)[1]:
            _context = [v]
            break
```

The `break` means **first match wins**. Overlapping windows resolve in dict order.

## Shape pipeline summary

| Input | Raw | After preprocess | After encode | Fed to WanModel |
|---|---|---|---|---|
| audio | float32 PCM, any sr | 16kHz mono, ×3.0 amp | wav2vec hidden `[T, num_layers, 768]` → AudioProjModel `[B, F, 32, 768]` | per-block audio cross-attn |
| image | PIL RGB | `[1, 3, 1, 224, 224]` BF16 in [-1, 1] | CLIP `[1, 257, 1280]` | per-block image cross-attn |
| image (anchor) | same | padded to `[1, 3, 53, H, W]` | VAE.encode → `[1, 16+4, ~13, lat_h, lat_w]` | concatenated with denoising latent (`y` channels) |
| prompt | str | tokenize to 512 ids | T5 → `[1, ≤512, 4096]` | per-block text cross-attn |

## Why all the encoding lives in `model_liveact/model_memory.py`

The four cross-attention paths (text, image-CLIP, audio, self-attn) are all inside `WanAttentionBlock.forward()`. They run sequentially per block. The model is monolithic — there's no clean separation between "image branch" and "audio branch" externally; everything fuses inside the block forward.

For integration, this means: **you don't need to separately call CLIP/T5/Wav2Vec2 per chunk**. They run once per session. Per chunk you just need:
1. The current chunk's audio_embs slice
2. The session-static `clip_context`, `text_context`, `y`
3. The KV cache (mutated)

Then call `wan_i2v_model([latent], t=ts, kv_cache=cache, **arg_c)` 3 times for the 3 denoising steps.
