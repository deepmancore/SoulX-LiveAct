# Change log

Append-only timeline. Each entry: `## [YYYY-MM-DD] <type> | <subject> | <one-line>`.

Types: `setup`, `patch`, `anim-test`, `benchmark`, `wiki`, `integration`, `lint`.

Filter recent entries:
```bash
grep "^## \[" log.md | tail -20
```

---

## [2026-04-27] anim-test | blow-kiss | `送飞吻！送飞吻！` works — the 送 (send) verb sells the hand-throw motion. Promoted to ✅ confirmed. Previous wiki recommendation `嘟嘴飞吻！手掌贴嘴唇！整个手心碰嘴！手掌向镜头推！` was retested and DID NOT work — demoted to ❌. Lesson: simpler 2-repetition form often beats over-specified body-part clauses.

## [2026-04-27] wiki | bootstrap | Created wiki structure: CLAUDE.md schema + README + index + 24 content pages covering setup, architecture, inference, animation library, integration plan.

## [2026-04-27] anim-test | look-left | `向左看！向左看！头做向左看的动作！` — recommended single-chunk window `[a, a]` to avoid action-doubling artifact.

## [2026-04-27] anim-test | wave | `向镜头挥手！向镜头挥手！手做挥手的动作！` — audio-friendly, multi-chunk OK (looks like enthusiastic greeting).

## [2026-04-27] anim-test | touch-hair | `撩头发！撩头发！手做撩头发的动作！` — works cleanly. 撩 (flip) > 摸 (touch) > 拨 (push aside) for visual quality.

## [2026-04-27] anim-test | blow-kiss | `飞吻镜头！飞吻镜头！手做飞吻动作！` — works but only one hand. Earlier prompt with `手指` triggered single-finger 嘘 (shh) attractor; replaced with palm-explicit version `嘟嘴飞吻！手掌贴嘴边！`.

## [2026-04-27] patch | demo.py + index.html | Added per-chunk timing to status card: `last X.Xs (X FPS) · avg X.Xs · min · max`.

## [2026-04-27] benchmark | initial 27.9s/chunk on GB10 with --block_offload --t5_cpu --fp8_kv_cache. Restarted without --block_offload --t5_cpu to use unified memory (still measuring).

## [2026-04-27] setup | restart-server | Killed and relaunched demo.py without `--block_offload` and `--t5_cpu` after recognising GB10 unified memory makes them counterproductive.

## [2026-04-26] patch | wan/modules/attention.py | Added SDPA fallback to `flash_attention()` so the CLIP visual encoder runs without flash_attn installed.

## [2026-04-26] patch | sageattention/core.py | Added `sm121` to dispatch alongside `sm120` so SageAttention v2.2.0 runs on GB10.

## [2026-04-26] patch | lightx2v/__init__.py | Wrapped `from lightx2v.pipeline import LightX2VPipeline` in try/except so importing the VAE doesn't pull in flash_attn / av / etc.

## [2026-04-26] patch | demo.py + generate.py | Disabled `enable_fp8_gemm()` call — vllm 0.11.0 uses CUDA 12 libcudart, our system has CUDA 13 only. To re-enable: upgrade vllm to a cu13 build (≥0.13).

## [2026-04-26] setup | conda env + 14 missing pip pkgs + decord (local editable from `~/Documents/SoulX-FlashHead/decord/python`) + chinese-wav2vec2-base (1.5 GB) + torchcodec.

## [2026-04-26] setup | env launch fix | Added `GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000` to bypass `_dl_add_to_slotinfo: Assertion idx == 0` TLS slot exhaustion at process start.

## [2026-04-26] setup | sageattention build | Built SageAttention v2.2.0 from source with `TORCH_CUDA_ARCH_LIST=12.0` for Blackwell. Installed as aarch64 egg.

## [2026-04-25] setup | initial install | conda env `liveact` (Py 3.10), torch 2.11+cu130, vllm 0.11.0, lightx2v 0.1.0, downloaded LiveAct checkpoints (51 GB).
