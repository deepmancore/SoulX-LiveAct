# SoulX-LiveAct — Local Deployment Wiki

Knowledge base for running [SoulX-LiveAct](https://github.com/Soul-AILab/SoulX-LiveAct) on the local NVIDIA GB10 (Grace Blackwell) Spark, plus an animation library and an integration plan for the SoulXFlashTalk gRPC service.

## Quick links

**Setup**
- [01 — Environment](01-environment.md)
- [02 — Models / checkpoints](02-models.md)
- [03 — Build SageAttention](03-build-sageattention.md)
- [04 — Patches we applied](04-patches.md)
- [05 — Start the server](05-start-server.md)

**Architecture**
- [10 — Overview](10-architecture-overview.md)
- [11 — Streaming + KV cache + ConvKV memory](11-streaming-kv-cache.md)
- [12 — Conditioning subsystems](12-conditioning.md)
- [13 — Output pipeline](13-output-pipeline.md)

**Inference & performance**
- [20 — CLI flags & env vars](20-cli-flags.md)
- [21 — Benchmarks](21-benchmarks.md)
- [22 — Optimizations](22-optimizations.md)
- [23 — Troubleshooting](23-troubleshooting.md)

**Animation library** — what we've discovered actually works
- [30 — Animation index](30-animations-index.md)
- [31 — Prompting guide](31-prompting-guide.md)
- [32 — Failure modes](32-failure-modes.md)
- [40 — Blow kiss (飞吻)](40-anim-blow-kiss.md)
- [41 — Touch hair (撩头发)](41-anim-touch-hair.md)
- [42 — Look left/right (向左看/向右看)](42-anim-look-left-right.md)
- [43 — Wave (挥手)](43-anim-wave.md)

**Integration**
- [90 — Plan: add as `model_type="live"` in SoulXFlashTalk](90-integration-soulxflashtalk.md)

**Meta**
- [Index of every page](index.md)
- [Change log](log.md)
- [Wiki schema (CLAUDE.md)](CLAUDE.md)

## TL;DR — what's running today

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

UI: `http://localhost:5001` (or `http://192.168.1.6:5001` on LAN). See [05-start-server.md](05-start-server.md) for what each flag does and why we dropped some from the README defaults.
