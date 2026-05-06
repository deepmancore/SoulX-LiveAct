# 20 — CLI flags & env vars

Every flag understood by `generate.py` / `demo.py`, plus the env vars that affect runtime.

## Required flags

| Flag | Type | Description |
|---|---|---|
| `--ckpt_dir` | str | Path to LiveAct checkpoint dir (contains WanModel shards, VAE, CLIP, T5) |
| `--wav2vec_dir` | str | Path to chinese-wav2vec2-base dir |
| `--size` | str | `"WIDTHxHEIGHT"` with `*` separator, e.g. `416*720`. Spaces no, `x` no, `*` yes. |
| `--fps` | int | Generated video framerate. Required for generate.py; demo.py defaults from form (default 20). |
| `--input_json` | str | (generate.py only) path to JSON manifest |

## Optional flags — quality / speed

| Flag | Default | Effect |
|---|---|---|
| `--seed` | 42 | RNG seed for noise sampling. Same seed + same inputs = deterministic output. |
| `--audio_cfg` | 1.0 | Classifier-free guidance scale on audio. >1.0 enables a second null-audio cache and blends. Higher = stronger audio influence. |
| `--fp8_kv_cache` | False | Store KV cache in FP8, dequantise to BF16 on use. ~50% memory saving, negligible quality loss. ✅ Recommended. |
| `--block_offload` | False | Offload WanModel transformer blocks to CPU, ring-prefetch. Helps when VRAM is tight, hurts on unified-memory systems (GB10). ⚠️ Drop on GB10. |
| `--t5_cpu` | False | Run T5 prompt encoder on CPU. Saves 28 GB GPU memory. ⚠️ Drop on GB10. |
| `--offload_cache` | False | Place KV cache on CPU. Slow but extreme memory save. Untested by us. |
| `--mean_memory` | False | Use mean-pooling instead of Conv1d for KV cache compression. Experimental — defaults False, untested. |
| `--steam_audio` | False | (note: it's literally spelled "steam" in the code, not "stream") Re-extract wav2vec embeddings per chunk instead of once at session start. Required for true streaming audio. |
| `--dura_print` | False | Print per-block duration for profiling. |

## demo.py-only flags

| Flag | Default | Effect |
|---|---|---|
| `--port` | 5001 | Flask listen port |
| `--video_save_path` | `./generated_videos` | Where final MP4s are written |

## Environment variables that matter

| Var | Effect |
|---|---|
| `CUDA_VISIBLE_DEVICES` | Standard. `0` for single GPU; `0,1` for multi. |
| `USE_CHANNELS_LAST_3D` | Set to `1` (README convention). Channels-last memory layout for 3D conv (the VAE). |
| `RANK`, `WORLD_SIZE`, `LOCAL_RANK` | Set by `torchrun` automatically. WORLD_SIZE>1 enables sequence-parallel path. |
| `GLIBC_TUNABLES` | Set to `glibc.rtld.optional_static_tls=2000000` to bypass TLS slot exhaustion. See [23-troubleshooting.md](23-troubleshooting.md#tls-assertion-at-startup). |
| `TORCH_LOGS` | Set to `recompiles` to see torch.compile recompilation reasons. Useful for debugging slow chunks. |

## Config defaults baked into the code (NOT flags)

Some things look like they should be configurable but aren't:

| Constant | Value | Where | Notes |
|---|---|---|---|
| Number of denoising steps | 3 | `model_liveact/model_memory.py` (timesteps array) | Hardcoded as `[1000, 937.5, 833.33, 0]`. Reducing trashes quality (it's 3-step distilled). |
| `blksz_lst` | `[6, 8]` | model loading | First chunk = 6 latent frames, all others = 8. Cannot change without retraining the cache layout. |
| `frame_num` | 53 | `(sum(blksz_lst) - 1) * 4 + 1` | Number of latent frames in the y-anchor. |
| Wav2Vec2 neighborhood window | ±2 (5 total) for first chunk; 12 for later | `util_liveact.py:27-32` and `model_memory.py` | Audio cross-attn neighborhood. |
| Number of transformer blocks | 40 | `range(40)` in launch code | Hardcoded loop; reading from model.config would be cleaner. |
| KV cache slot layout | 6 + 8 = 14 | `init_kvidx(frame_len, world_size)` | `kv_idx0 = range(6 * frame_len // world_size)`, `kv_idx2 = range(14 * ...)`. |

## Recommended flag combos

### GB10 single-GPU (current best — ~5-10 s/chunk expected post-optimisation)

```bash
USE_CHANNELS_LAST_3D=1 CUDA_VISIBLE_DEVICES=0 \
GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000 \
torchrun --nproc_per_node=1 --master_port=$(shuf -n 1 -i 10000-65535) \
  demo.py --ckpt_dir ... --wav2vec_dir ... \
  --size 416*720 --fp8_kv_cache \
  --video_save_path ./generated_videos
```

Drops `--block_offload` and `--t5_cpu` because GB10 has 128 GB unified memory.

### 2× H100 / H200 (paper config)

```bash
USE_CHANNELS_LAST_3D=1 CUDA_VISIBLE_DEVICES=0,1 \
torchrun --nproc_per_node=2 --master_port=$(shuf -n 1 -i 10000-65535) \
  generate.py --size 416*720 --fps 20 \
  --ckpt_dir ... --wav2vec_dir ... \
  --input_json examples/example.json \
  --steam_audio
```

Multi-GPU sequence parallelism + FP8 throughout = ~20 FPS. Don't have this hardware locally.

### Consumer 4090 / 5090 (constrained VRAM, README's path)

```bash
USE_CHANNELS_LAST_3D=1 CUDA_VISIBLE_DEVICES=0 \
python generate.py --size 416*720 --fps 24 \
  --ckpt_dir ... --wav2vec_dir ... \
  --input_json examples/example.json \
  --fp8_kv_cache --block_offload --t5_cpu
```

This is what we initially tried because the README said so. On GB10 the offload flags backfire — see [22-optimizations.md](22-optimizations.md).

### Single-GPU eval (slowest, simplest)

```bash
USE_CHANNELS_LAST_3D=1 CUDA_VISIBLE_DEVICES=0 \
python generate.py --size 480*832 --fps 24 \
  --ckpt_dir ... --wav2vec_dir ... \
  --input_json examples/example.json \
  --audio_cfg 1.7 --t5_cpu
```

`audio_cfg 1.7` enables CFG (stronger audio influence on lip-sync). Doubles the model forward time (it has to run with and without audio for the guidance blend).
