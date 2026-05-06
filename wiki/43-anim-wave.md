---
type: animation
status: works
last_tested: 2026-04-27
chunk_window_default: "[a, a+1]"
audio_friendly: true
---

# 43 — Wave (挥手)

Hand wave. Audio-friendly. Multi-chunk windows look natural (extended waving).

## Status: ✅ works

One of the most reliable animations. Chinese video data has many waving examples (greetings, goodbyes, livestreaming hello/bye).

## Recommended prompt

```json
"[a, a+1]": "向镜头挥手！向镜头挥手！手做挥手的动作！"
```

**xiàng jìngtóu huīshǒu! xiàng jìngtóu huīshǒu! shǒu zuò huīshǒu de dòngzuò!**
*"Wave at the camera! Wave at the camera! Hand makes the waving motion!"*

`向镜头` (toward the camera) is important — without it the wave may aim at random side angles. `挥手` is the canonical Chinese verb.

## Variants

| Goal | Chinese |
|---|---|
| Hello wave (greeting) | `挥手打招呼！挥手打招呼！手做挥手动作！` |
| Goodbye wave | `挥手再见！挥手再见！手做挥手动作！` |
| "Come here" beckoning | `招手！招手！手做招手动作！` (招手 = beckoning, palm-in) |
| Big enthusiastic wave | `用力向镜头挥手！手大幅度挥动！` |
| Subtle small wave | `轻轻挥手！手小幅度挥动！` |

## Hand specification

Default produces one-handed wave. To force a specific hand:

```json
"[a, a+1]": "用右手向镜头挥手！用右手向镜头挥手！右手做挥手动作！"
```

Two-handed waving (`用双手`) **looks like distress signaling** — usually not what you want. Stick to one hand.

## Window choice

Waves are **discrete-but-loopy** — each wave is one action, but real-world waves are 3-4 oscillations of "hand left, hand right, hand left". The doubling artifact that breaks head turns actually **looks natural** here.

| Window | Result |
|---|---|
| `"[a, a]"` (1 chunk = 1.33s) | One quick wave |
| `"[a, a+1]"` (2 chunks = 2.67s) ⭐ recommended | "Hi! Hi!" double-wave — natural greeting feel |
| `"[a, a+2]"` (3 chunks = 4s) | Extended sustained waving |
| `"[a, a+5]"` (6 chunks = ~8s) | Frantic / nervous-looking too-much-waving |

For natural greetings, **2 chunks** is the sweet spot.

## Audio interaction

✅ Fully audio-friendly. Wave is shoulder/arm motion only — zero conflict with lip-sync. Works equally well during speech or silence. No need to find a quiet chunk.

## Test recipe

```json
{
  "prompt": "一个人在说话",
  "edit_prompt": {
    "[2, 3]": "向镜头挥手打招呼！向镜头挥手！手做挥手的动作！"
  },
  "cond_image": "examples/image/1.png",
  "cond_audio": "examples/audio/1.wav"
}
```

Iterations 2-3 = video time 2.333s – 5.000s. ~2.7s of natural greeting wave.

## Caveats

- The hand may go up and stay frozen for the first few generated frames before the wave motion starts. This is the model's slight cold-start within the chunk. A 2-chunk window minimises the visual impact.
- If the cond image shows the person's hands occluded (in a pocket, behind something), the wave may not appear convincingly — the model has to "summon" a hand from offscreen.
- Vertical fps mismatch: at fps=30 vs fps=24 the wave speed scales — slower waves at higher fps. Pick fps based on output target.

## Related actions

- [Touch hair (撩头发)](41-anim-touch-hair.md) — also audio-friendly, different body part
- [Look left/right (向左看)](42-anim-look-left-right.md) — head turn, can sequence with wave: turn → wave → turn back
- 比心 (heart hands) — untested but plausible; would be `用双手比心！双手做爱心形状！把心送给镜头！`
