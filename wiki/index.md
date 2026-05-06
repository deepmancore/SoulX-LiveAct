# Index — every page

Catalog of all wiki pages, organised by section. Linked summary in one line. See [README.md](README.md) for grouped quick-links.

## Meta

- [README.md](README.md) — Wiki entry point and TL;DR
- [CLAUDE.md](CLAUDE.md) — Schema and maintenance instructions for the LLM
- [log.md](log.md) — Append-only change timeline

## Setup (01-09)

- [01-environment.md](01-environment.md) — conda env, system deps, version pins
- [02-models.md](02-models.md) — every checkpoint, where to put it, total disk
- [03-build-sageattention.md](03-build-sageattention.md) — building SageAttention v2.2.0 for Blackwell sm121
- [04-patches.md](04-patches.md) — every code patch we made (with file:line)
- [05-start-server.md](05-start-server.md) — launch commands for `demo.py` and `generate.py`

## Architecture (10-19)

- [10-architecture-overview.md](10-architecture-overview.md) — high-level system map; how a chunk flows
- [11-streaming-kv-cache.md](11-streaming-kv-cache.md) — KV cache layout, ConvKV memory, neighbor forcing
- [12-conditioning.md](12-conditioning.md) — CLIP, T5, Wav2Vec2, image latent encode
- [13-output-pipeline.md](13-output-pipeline.md) — VAE decode → ffmpeg → HLS / MP4

## Inference & performance (20-29)

- [20-cli-flags.md](20-cli-flags.md) — every CLI flag and env var with effect
- [21-benchmarks.md](21-benchmarks.md) — measured chunk times by hardware/flags
- [22-optimizations.md](22-optimizations.md) — speedup options ranked by effort/gain
- [23-troubleshooting.md](23-troubleshooting.md) — known errors and the fixes we applied

## Animation library (30-49)

Catalog & guides:
- [30-animations-index.md](30-animations-index.md) — every tested animation, status, link to detail page
- [31-prompting-guide.md](31-prompting-guide.md) — patterns, vocab cheatsheet, structural rules
- [32-failure-modes.md](32-failure-modes.md) — known failure attractors (single-finger-shh, action doubling)

Per-animation pages:
- [40-anim-blow-kiss.md](40-anim-blow-kiss.md) — 飞吻 — works with palm-emphasis prompt
- [41-anim-touch-hair.md](41-anim-touch-hair.md) — 撩头发 / 摸头发 — works
- [42-anim-look-left-right.md](42-anim-look-left-right.md) — 向左看 / 向右看 — works in single-chunk
- [43-anim-wave.md](43-anim-wave.md) — 挥手 — works, audio-friendly

## Integration (90-99)

- [90-integration-soulxflashtalk.md](90-integration-soulxflashtalk.md) — plan for `flash_live/inference.py` module + `model_type="live"`

---

When adding a new page, add it to this index in alphabetical/numerical order within its section, and append an entry to [log.md](log.md).
