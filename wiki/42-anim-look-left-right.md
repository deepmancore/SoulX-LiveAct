---
type: animation
status: works
last_tested: 2026-04-27
chunk_window_default: "[a, a]"
audio_friendly: true
---

# 42 — Look left / right (向左看 / 向右看)

Head turn. Discrete action — **must use single-chunk window** to avoid the [doubling artifact](32-failure-modes.md#discrete-action-doubling).

## Status: ✅ works (with single-chunk window)

The doubling problem the user discovered shows up clearly here: in `[2, 3]` the head turns left, returns center, then turns left again. In `[2, 2]` it's a single clean turn.

## Recommended prompts

### Look left

```json
"[a, a]": "向左看！向左看！头做向左看的动作！"
```

**xiàng zuǒ kàn! xiàng zuǒ kàn! tóu zuò xiàng zuǒ kàn de dòngzuò!**
*"Look left! Look left! Head makes the looking-left motion!"*

### Look right

```json
"[a, a]": "向右看！向右看！头做向右看的动作！"
```

## ⚠️ Whose left/right?

Chinese works the same as English here — `向左` = the *character's* own left, which is the **viewer's right** when the character faces the camera (mirror image).

| Want viewer's perspective... | Use prompt |
|---|---|
| Character looks viewer's left (their right) | `向右看` |
| Character looks viewer's right (their left) | `向左看` |

## Variants by intensity

| Goal | Chinese |
|---|---|
| Default head turn | `向左看！向左看！头做向左看的动作！` |
| Bigger / more dramatic | `往左边看！头大幅度转向左边！` |
| Slow, smooth turn | `慢慢向左看！头慢慢转向左边！` |
| Quick snap | `迅速向左看！头快速转向左！` |
| Eyes only (no head turn) | `眼睛看左边！眼睛看向左方！` |
| Look behind | `回头看！转头看后面！` |

The default (`向左看！向左看！头做向左看的动作！`) produces a moderate, natural head turn — the user reported this looks correct.

## Window choice

**Single-chunk required**. This is a discrete action; multi-chunk windows produce double-turns:

| Window | Result |
|---|---|
| `"[a, a]"` | ✅ One clean turn |
| `"[a, a+1]"` | ❌ Turn, return, turn again (looks broken) |

The doubling happens because each iteration starts with fresh noise + applies the same prompt. The model arcs through "turn left" twice independently. See [32-failure-modes.md#discrete-action-doubling](32-failure-modes.md#discrete-action-doubling).

## What if you need extended looking-left?

If the goal is "look left for ~3 seconds", you can't just expand the window — you'd get N independent turns. Options:

1. **Use a "sustained gaze" prompt that describes the held state**:
   ```json
   "[a, a+2]": "持续向左看！眼睛一直看向左边！"
   ```
   `持续` (continuously) and `一直` (the whole time) hint to the model this is a sustained state, not a re-firing action. May or may not help — untested.

2. **Sequence: turn → hold → return**:
   ```json
   {
     "[a, a]":   "向左看！头转向左边！",
     "[a+1, a+2]": "保持向左看的姿势！头停在左边！",
     "[a+3, a+3]": "看回前方！头转回正面！"
   }
   ```
   Three windows: turn, hold, return. Untested but reasonable.

## Audio interaction

✅ Audio-friendly. Head turn doesn't conflict with lip-sync — different muscle groups. Works fine during speech.

## Test recipe

```json
{
  "prompt": "一个人在说话",
  "edit_prompt": {
    "[2, 2]": "向左看！向左看！头做向左看的动作！"
  },
  "cond_image": "examples/image/1.png",
  "cond_audio": "examples/audio/1.wav"
}
```

Iteration 2 only = video time 2.333s – 3.667s.

## Caveats

- Head turns can break the cond image's framing if turned too far. The model may "guess" what's behind the original FOV — quality of the off-camera region is variable.
- 360-degree spinning doesn't work; the model treats turns as relative to the cond image's apparent orientation.
- If the character was already partially turned in the cond image, applying `向左看` may produce a smaller incremental turn than expected.

## Related actions

- [Wave (挥手)](43-anim-wave.md) — different body part, can combine in same clip
- See `点头` (nod), `摇头` (shake head), `仰头` (tilt up), `低头` (look down) — same prompt pattern, untested
