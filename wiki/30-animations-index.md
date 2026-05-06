# 30 — Animation index

Catalog of every Chinese prompt we've tested, grouped by status.

## Status legend

| Symbol | Meaning |
|---|---|
| ✅ | Works cleanly, recommended |
| 🟡 | Works with caveat (note in detail page) |
| ❌ | Failed; documented as a failure mode |
| ⏳ | Not yet tested but plausible |

## Animations

### ✅ Working

| Action | Chinese | Recommended window | Page |
|---|---|---|---|
| Touch / flip hair | `撩头发！撩头发！手做撩头发的动作！` | `[a, b]` (multi-chunk OK) | [41-anim-touch-hair.md](41-anim-touch-hair.md) |
| Touch hair (gentler) | `拨头发！...` | multi-chunk | [41-anim-touch-hair.md](41-anim-touch-hair.md) |
| Wave at camera | `向镜头挥手！向镜头挥手！手做挥手的动作！` | `[a, b]` (2 chunks recommended) | [43-anim-wave.md](43-anim-wave.md) |
| Look left | `向左看！向左看！头做向左看的动作！` | `[a, a]` (single chunk) | [42-anim-look-left-right.md](42-anim-look-left-right.md) |
| Look right | `向右看！向右看！头做向右看的动作！` | `[a, a]` (single chunk) | [42-anim-look-left-right.md](42-anim-look-left-right.md) |
| Blow kiss | `送飞吻！送飞吻！` | `[a, a]` (single chunk; silent audio chunk is best) | [40-anim-blow-kiss.md](40-anim-blow-kiss.md) |

### 🟡 Works with caveat

| Action | Chinese | Caveat | Page |
|---|---|---|---|
| Blow kiss (3-clause classic) | `飞吻镜头！飞吻镜头！手做飞吻动作！` | Only one hand; sometimes single-finger 嘘 (shh) gesture | [40-anim-blow-kiss.md](40-anim-blow-kiss.md) |

### ❌ Known failure modes

| Pattern | Why it fails | Page |
|---|---|---|
| Any prompt containing `手指` (finger) | Triggers single-finger-up "shh" pose attractor | [32-failure-modes.md#手指-the-shh-attractor](32-failure-modes.md) |
| Multi-chunk window for discrete actions | Action restarts at iteration boundary → "do twice" | [32-failure-modes.md#discrete-action-doubling](32-failure-modes.md) |
| Mouth gestures during loud speech | Audio cross-attn dominates lip-sync, prompt ignored | [32-failure-modes.md#audio-fights-mouth-prompts](32-failure-modes.md) |

### ⏳ Plausible, not tested

| Action | Chinese | Notes |
|---|---|---|
| Heart hands | `用双手比心！手指做爱心形状！把心送给镜头！` | Big in Chinese internet — likely lots of training data |
| Bow | `向前鞠个躬！向前鞠个躬！` | (this is in repo's example_edit.json) |
| Wide eyes | `睁大眼睛！睁大眼睛！` | (in example_edit.json) |
| Wry smile | `苦笑！苦笑！` | (in example_edit.json) |
| Confused / puzzled | `疑惑表情！疑惑表情！` | (in example_edit.json) |
| Thumbs up | `给镜头竖起大拇指！` | untested |
| Nod | `点头！点头！头做点头动作！` | untested |
| Shake head | `摇头！摇头！头左右摇动！` | untested; might double-glitch like look-left/right |
| Smile | `微笑！嘴角上扬！` | untested |

When you test one, move it to ✅ or ❌ and create/update its detail page. Don't forget to update [log.md](log.md).

## How to test a new animation

1. Pick or write a candidate prompt following the patterns in [31-prompting-guide.md](31-prompting-guide.md).
2. Pick a chunk window appropriate to action type (single-chunk for discrete, multi-chunk for sustained).
3. Use a short test audio (e.g. `examples/audio/1.wav`, 37s) to keep iteration time low.
4. Run via `generate.py` with a 1-item JSON; OR via the demo.py UI.
5. Watch the chunk-time stat and the output video.
6. Record:
   - Did the action happen? (yes / partially / no)
   - Was it clean (single-take) or did it double / glitch?
   - Any unexpected gestures (e.g. shh-pose appearing)?
   - Audio interference?
7. If it works → file under ✅, write/update the detail page.
8. If it surfaced a new failure mode → add to [32-failure-modes.md](32-failure-modes.md).
9. If it confirms an existing failure mode → just append to the existing page.
10. Append to [log.md](log.md): `## [date] anim-test | <name> | <result>`.
