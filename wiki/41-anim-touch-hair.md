---
type: animation
status: works
last_tested: 2026-04-27
chunk_window_default: "[a, b]"
audio_friendly: true
---

# 41 — Touch hair (撩头发 / 摸头发)

Hand goes to hair. Audio-friendly (no mouth conflict). One of the easier animations — Chinese video data has many examples of this gesture.

## Status: ✅ works

Tested and works cleanly. Multi-chunk windows look natural (continuous hair-fidgeting).

## Recommended prompt

```json
"[a, b]": "撩头发！撩头发！手做撩头发的动作！"
```

**liāo tóufa! liāo tóufa! shǒu zuò liāo tóufa de dòngzuò!**
*"Flip hair! Flip hair! Hand makes the hair-flipping motion!"*

`撩` (flip back) is the iconic Chinese-video gesture — much better-trained than the more generic 摸 (touch).

## Variants by intensity / style

| Action | Chinese | Notes |
|---|---|---|
| Hair flip (default) | `撩头发！撩头发！手做撩头发的动作！` | Stylish hair-flick, ~1 second arc |
| Gentle hair touch | `拨头发！拨头发！手做拨头发的动作！` | Gentler push-aside |
| Adjust / arrange hair | `整理头发！整理头发！手做整理头发的动作！` | Fussy, multiple touches; looks like fixing hair |
| Tousle hair | `抓头发！抓头发！手做抓头发的动作！` | Messier grip motion |
| Run fingers through hair | `用手梳头发！手做梳头发的动作！` | Combing motion with fingers |

Hand specification:

| Want | Prepend |
|---|---|
| Right hand (default looks more natural) | `用右手` |
| Left hand | `用左手` |
| Both hands | `用双手` (looks like fixing a hairstyle, not casual — usually not what you want) |

## Window choice

**Multi-chunk OK** for hair gestures. Even 2-3 chunk windows look natural — the model fidgets through the gesture continuously.

| Window | Result |
|---|---|
| `"[a, a]"` (1 chunk = 1.33s) | Single hair-flick, brief |
| `"[a, a+1]"` (2 chunks = 2.67s) | Flip, settle, flick again — natural fidgeting |
| `"[a, a+2]"` (3 chunks = 4s) | Extended hair-touching sequence |

## Why this works well

- **Hand-near-hair training data is abundant** in Chinese talking-head video. The model has strong priors.
- **No mouth conflict** — speech and hair-touching coexist naturally.
- **Fidgety repetition is realistic** — humans actually do touch their hair multiple times in succession, so the multi-chunk doubling artifact (which breaks discrete actions) here just looks like sustained fidgeting.

## Test recipe

```json
{
  "prompt": "一个人在说话",
  "edit_prompt": {
    "[2, 4]": "撩头发！撩头发！手做撩头发的动作！"
  },
  "cond_image": "examples/image/1.png",
  "cond_audio": "examples/audio/1.wav"
}
```

Iterations 2-4 = video time 2.333s – 6.333s. ~4 seconds of natural hair-fidgeting.

## Caveats

- If the cond image has a hat / headband / very short hair, the action degrades — there's not as much hair to flip.
- The model may bring the OTHER hand toward the hair instead of the prompted one. To force a specific hand, prepend `用右手` or `用左手`.
- Hair physics (the hair actually moving) is decent but not great — it's a 2D image diffusion model, not a 3D hair simulator. Quality varies.

## Related actions

- [Wave (挥手)](43-anim-wave.md) — also audio-friendly, similar prompt structure
- [Look left/right (向左看)](42-anim-look-left-right.md) — head turn, often combines well with hair flip in same clip
