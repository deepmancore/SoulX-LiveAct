# SoulX-LiveAct Wiki — Schema & Maintenance Guide

This file tells Claude (or any LLM agent) how to maintain this wiki.

## What this wiki is

A persistent knowledge base about deploying, operating, modifying, and integrating SoulX-LiveAct on the local Spark (NVIDIA GB10) machine. It is **the** source of truth for:

- How the system was set up and what's been patched.
- How the model architecture works (down to file:line references).
- What inference flags do, how they trade off, and measured numbers.
- The animation library — every Chinese prompt that has been tested, with what worked and what didn't.
- The integration plan for adding LiveAct as a `model_type` in the SoulXFlashTalk gRPC service.

The raw repo at `~/realtime/SoulX-LiveAct/` is the immutable source. The wiki summarises, cross-references, and accumulates findings on top of it.

## Three-layer model

1. **Raw sources** — the SoulX-LiveAct repo, the SageAttention repo, the LightX2V repo, model checkpoints. Never modified.
2. **The wiki** (this directory) — markdown owned and maintained by the LLM.
3. **The schema** (this file) — how the wiki is structured.

## Directory layout

Flat structure with numeric prefixes (matches `~/SoulXFlashTalk/wiki/` convention):

```
wiki/
├── CLAUDE.md           # This file
├── README.md           # Entry point / table of contents
├── index.md            # Catalog of every page
├── log.md              # Append-only timeline of changes
│
├── 01-environment.md           # Setup: conda env, system deps
├── 02-models.md                # Setup: checkpoints to download
├── 03-build-sageattention.md   # Setup: building from source
├── 04-patches.md               # Every code patch we made + why
├── 05-start-server.md          # How to launch demo.py / generate.py
│
├── 10-architecture-overview.md # High-level system map
├── 11-streaming-kv-cache.md    # KV cache, neighbor forcing, ConvKV memory
├── 12-conditioning.md          # CLIP, T5, Wav2Vec2, image latent
├── 13-output-pipeline.md       # VAE decode → ffmpeg → HLS / MP4
│
├── 20-cli-flags.md             # Every flag and env var
├── 21-benchmarks.md            # Measured chunk times across configs
├── 22-optimizations.md         # FP8, block_offload, t5_cpu — what each does
├── 23-troubleshooting.md       # Known errors + fixes
│
├── 30-animations-index.md      # Catalog of all tested animations
├── 31-prompting-guide.md       # Patterns that work, vocab cheatsheet
├── 32-failure-modes.md         # Known failure attractors (shh-pose, doubling)
├── 40-anim-blow-kiss.md        # One page per animation
├── 41-anim-touch-hair.md
├── 42-anim-look-left-right.md
├── 43-anim-wave.md
│
└── 90-integration-soulxflashtalk.md  # Plan to add as model_type="live"
```

When a new page is added, also:
- add it to `index.md` (one-line entry, sorted into its section)
- append an entry to `log.md`

## Linking

Use **relative markdown links**: `[Setup environment](01-environment.md)`. Works in GitHub, Obsidian, plain CLI viewers.

When referencing source code, use the `path:line` format: `wan/modules/clip.py:541`. This makes click-to-navigate work in IDEs.

## Frontmatter (optional)

Pages can have YAML frontmatter for filtering, but it's optional. Useful where it pays off:

```yaml
---
type: animation                # animation | setup | architecture | benchmark | patch
status: works                   # works | partial | fails | untested
last_tested: 2026-04-27
chunk_window_default: "[a, a]"  # for animation pages only
audio_friendly: true            # for animation pages only
---
```

## Operations

### Ingest (e.g. a new animation prompt was tested)

When the user reports "I tested prompt X and it worked / kind of worked / failed":

1. Identify or create the relevant `4X-anim-*.md` page.
2. Add the prompt verbatim with the exact chunk window used.
3. Note the result: works cleanly / works with caveat / fails.
4. If it surfaced a new failure mode (e.g. "the prompt works but only on one hand"), update `32-failure-modes.md`.
5. If it surfaced a useful vocabulary item (e.g. 撩 vs 摸 difference), update `31-prompting-guide.md`.
6. Append to `log.md`: `## [YYYY-MM-DD] anim-test | <name> | <result>`.

### Ingest (e.g. a new patch was made to demo.py)

1. Add a section to `04-patches.md` describing what changed and why.
2. If it changes how the server is launched, update `05-start-server.md`.
3. If it adds new flags/env vars, update `20-cli-flags.md`.
4. Append to `log.md`: `## [YYYY-MM-DD] patch | <file> | <one-line summary>`.

### Ingest (e.g. a new benchmark was run)

1. Append a row to the table in `21-benchmarks.md` with: date, hardware, flags, last_chunk_s, avg_chunk_s, FPS, notes.
2. If the new number invalidates an old recommendation, update `22-optimizations.md`.
3. Append to `log.md`.

### Query

When the user asks a question, search the wiki first (start with `index.md`), follow links, synthesise. Cite the page (and source-code line if relevant). If the question reveals a gap, propose adding a new page.

### Lint

When asked to lint, check:
- Pages listed in `index.md` that don't exist (broken catalog).
- Pages in the directory not listed in `index.md` (orphans).
- Animation prompts in `30-animations-index.md` that don't have corresponding `4X-anim-*.md` pages.
- Source-code line references — verify the line still matches what's described (the repo evolves; line numbers drift).
- Contradictions between pages (e.g. "use `--t5_cpu`" on one page, "drop `--t5_cpu`" on another). Reconcile or annotate.

## Conventions

- **Prompts are written in Chinese** (this is what the model trained on); always include a pinyin transliteration and an English gloss for searchability.
- **Code blocks use the language tag**: ```bash, ```python, ```json.
- **Tables for lookups** (flag → effect, animation → result, error → fix). Easier to scan than prose.
- **Caveats are explicit.** If a finding is "I think but haven't verified", say so. Future-you reading the wiki should know what's solid vs hypothetical.
- **No emojis in body text** unless the user explicitly asks. Emojis are allowed in headings sparingly to denote sections (✅ ❌ ⚠️) when it improves scan-ability for status, but optional.

## Co-evolution

This schema is not fixed. As the project grows, update this file. Examples of when to revise:

- A new section type emerges (e.g. "model variants" if we start running flash variants alongside).
- A different organisation makes sense (e.g. splitting `architecture/` into a subfolder if it gets big).
- A pattern that works across animations should become a guideline, not a per-page repetition.

When you change this file, append to `log.md` so the change is traceable.
