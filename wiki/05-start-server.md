# 05 — Starting the server

How to launch `demo.py` (Flask + HLS web UI) and `generate.py` (batch CLI).

## Prereqs

Confirmed: env set up ([01](01-environment.md)), checkpoints downloaded ([02](02-models.md)), SageAttention built ([03](03-build-sageattention.md)), patches applied ([04](04-patches.md)).

## demo.py — web UI on port 5001

The current launch command (post-optimisation: drops `--block_offload` and `--t5_cpu` to use unified memory):

```bash
cd ~/realtime/SoulX-LiveAct
conda activate liveact
GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000 \
USE_CHANNELS_LAST_3D=1 CUDA_VISIBLE_DEVICES=0 \
torchrun --nproc_per_node=1 --master_port=$(shuf -n 1 -i 10000-65535) \
  demo.py \
  --ckpt_dir ./checkpoints/LiveAct \
  --wav2vec_dir ./chinese-wav2vec2-base \
  --size 416*720 \
  --fp8_kv_cache \
  --video_save_path ./generated_videos
```

**Wait for**: `访问地址: http://<ip>:5001` and the Flask `* Running on http://0.0.0.0:5001` banner. Then open the URL in a browser.

**First run**: 5–15 min of `torch.compile` autotune before the page is fully responsive. Subsequent runs reuse the inductor cache at `~/.cache/torch/inductor/` and start faster.

## Why these flags

| Flag | Why |
|---|---|
| `GLIBC_TUNABLES=...` | Bypass glibc TLS slot exhaustion at startup — see [23-troubleshooting.md](23-troubleshooting.md#tls-assertion-at-startup) |
| `USE_CHANNELS_LAST_3D=1` | README-recommended; enables channels-last memory layout for 3D conv |
| `CUDA_VISIBLE_DEVICES=0` | Single-GPU on the GB10 |
| `torchrun --nproc_per_node=1` | Single-rank distributed init (the model expects torchrun even for 1 GPU) |
| `--master_port=$(shuf ...)` | Random open port to avoid stale rendezvous |
| `--ckpt_dir` | Path to LiveAct checkpoint dir |
| `--wav2vec_dir` | Path to chinese-wav2vec2-base |
| `--size 416*720` | Width × Height (note: `*` not `x`). 416×720 = ~720p portrait |
| `--fp8_kv_cache` | Store KV cache in FP8 (BF16 dequantised on use). Free quality, saves ~50% KV memory |
| `--video_save_path` | MP4 output dir |

See [20-cli-flags.md](20-cli-flags.md) for the full list of flags.

## Stopping cleanly

```bash
# Find PIDs
ps -ef | grep -E "demo\.py|torchrun" | grep -v grep

# Polite shutdown (SIGTERM)
ps -ef | grep -E "demo\.py|torchrun" | grep -v grep | awk '{print $2}' | xargs -r kill

# If torchrun lingers as a zombie reaper, force kill
ps -ef | grep -E "torchrun" | grep -v grep | awk '{print $2}' | xargs -r kill -9

# Verify
ss -tlnp 2>/dev/null | grep 5001 || echo "port free"
```

## generate.py — batch CLI

Single-GPU, post-optimisation:

```bash
cd ~/realtime/SoulX-LiveAct
conda activate liveact
USE_CHANNELS_LAST_3D=1 CUDA_VISIBLE_DEVICES=0 \
python generate.py \
  --size 416*720 \
  --ckpt_dir ./checkpoints/LiveAct \
  --wav2vec_dir ./chinese-wav2vec2-base \
  --fps 24 \
  --input_json examples/example.json \
  --fp8_kv_cache
```

`generate.py` doesn't need `torchrun` for single-GPU (unlike `demo.py`). Output MP4s land in cwd as `tmp.mp4` then get muxed with audio to the final filename `1_1.mp4`, `1_2.mp4`, etc. (item index, generation index).

## What's in `examples/example.json` and `examples/example_edit.json`

```json
[
  {"prompt": "一个人在说话", "cond_image": "examples/image/1.png", "cond_audio": "examples/audio/1.wav"},
  {"prompt": "一个人在说话", "cond_image": "examples/image/2.png", "cond_audio": "examples/audio/2.wav"}
]
```

Each entry generates one video. Optional `edit_prompt` for time-windowed text overrides — see [31-prompting-guide.md](31-prompting-guide.md) and the per-animation pages.

Audio durations of the bundled examples:

| File | Duration | Channels |
|---|---|---|
| `1.wav` | 37.76s | mono |
| `2.wav` | 103.17s | mono |
| `3.wav` | 79.49s | stereo |
| `4.wav` | 175.00s | stereo |

At 24 fps, default block sizes, 1.wav generates ~28 chunks; 2.wav generates 78 chunks. `1_1.mp4` is the first item's output.

## Health check

```bash
curl -sI http://localhost:5001/ | head -1   # expect: HTTP/1.1 200 OK
ss -tlnp 2>/dev/null | grep 5001            # expect: LISTEN ... :5001 ...
ls -la generated_videos/                    # MP4s appear here as they finish
ls -la hls_output/<task_id>/                # HLS .ts segments appear here while streaming
```
