# 31 — Prompting guide

Patterns, vocabulary, and structural rules for writing edit_prompts that the model actually obeys.

## The winning structural pattern

```
<action>！<action>！<body part> 做 <action> 的动作！
```

Three clauses, each ending in `！`. First two are the action repeated. Third specifies the body part doing the work.

**Examples that worked**:

```
飞吻镜头！飞吻镜头！手做飞吻动作！
撩头发！撩头发！手做撩头发的动作！
向左看！向左看！头做向左看的动作！
向镜头挥手！向镜头挥手！手做挥手的动作！
```

**Why this structure**: T5 is position-aware; repeating tokens reinforces. The third clause names the body part explicitly so the model has a concrete pose to draw, not just a verb.

The repo's own `example_edit.json` uses similar doubling:
- `向前鞠个躬！向前鞠个躬！` (bow forward × 2)
- `睁大眼睛！睁大眼睛！` (wide eyes × 2)
- `苦笑！苦笑！` (wry smile × 2)

## When to deviate from the pattern

- For **sustained states** (head up, smile held), use multi-chunk window and a single descriptive phrase: `抬起头！下巴向上！`
- For **multi-step actions** (kiss → bow → wave), use multiple windows in sequence, each with the 3-clause pattern.

## Chunk window math

```
fps = 24, blksz_lst = [6, 8]
chunk 0: 0.000s – 1.000s   (24 frames)
chunk N: (N-1) × 1.333 + 1   to   N × 1.333 + 1   (32 frames each)

i.e.
chunk 1: 1.000 – 2.333
chunk 2: 2.333 – 3.667
chunk 3: 3.667 – 5.000
chunk 4: 5.000 – 6.333
...
```

To target time `T` seconds: `chunk_idx = floor((T - 1.0) / 1.333) + 1` (for T ≥ 1).

JSON keys are inclusive: `"[2, 3]"` means iterations 2 AND 3 both fire the prompt.

## Single-chunk vs multi-chunk

| Action type | Window | Why |
|---|---|---|
| Discrete (one motion: kiss, head turn, bow) | `[a, a]` | Multi-chunk re-fires the prompt → action plays twice |
| Sustained state (head up, smile, wide eyes) | `[a, b]` | Want the state held over multiple chunks |
| Loopy gesture (waving, fidgeting, hair flipping) | `[a, b]` (small range) | Repeating naturally looks like extended action |

Discrete actions in multi-chunk windows produce the "doubling" artifact — see [32-failure-modes.md](32-failure-modes.md#discrete-action-doubling).

## Body part / pose vocabulary

### Hand
- `手` — generic hand (defaults to one)
- `双手` (shuāngshǒu) — both hands explicitly
- `右手` / `左手` — right / left hand specifically
- `手掌` (shǒuzhǎng) — palm
- `手心` (shǒuxīn) — palm / center of hand
- `五指` (wǔzhǐ) — five fingers (use with `张开` for "spread" or `并拢` for "together")
- ❌ **`手指` (finger, singular implied)** — triggers single-finger-up "shh" attractor. Avoid.
- `食指` — index finger (also triggers shh-pose; avoid unless you specifically want pointing)

### Head / face
- `头` (tóu) — head
- `下巴` (xiàba) — chin
- `眼睛` — eyes
- `嘴` (zuǐ) / `嘴唇` (zuǐchún) — mouth / lips
- `嘟嘴` (dūzuǐ) — pucker lips (use to disambiguate kiss from "shh")

### Direction modifiers
- `向左` / `向右` — towards left / right (character's own POV)
- `向前` / `向后` — forward / backward
- `向上` / `向下` — up / down
- `向镜头` (xiàng jìngtóu) — towards the camera

### Action-modifier intensifiers
- `用力` (yònglì) — vigorously
- `轻轻` (qīngqīng) — gently
- `慢慢` (mànman) — slowly
- `迅速` (xùnsù) / `快速` (kuàisù) — quickly
- `大幅度` (dàfúdù) — large amplitude / dramatic

## Common verb stems

### Hand actions
- `挥手` (huīshǒu) — wave
- `招手` (zhāoshǒu) — beckon ("come here")
- `飞吻` (fēiwěn) — blow kiss
- `比心` (bǐxīn) — heart-hand gesture
- `撩头发` (liāo tóufa) — flip hair
- `摸头发` (mō tóufa) — touch hair (gentler than flip)
- `拨头发` (bō tóufa) — push hair aside
- `整理头发` (zhěnglǐ tóufa) — adjust hair
- `握拳` (wòquán) — clench fist
- `竖大拇指` (shù dàmǔzhǐ) — thumbs up

### Head / facial actions
- `向左看` / `向右看` — look left / right
- `点头` (diǎntóu) — nod
- `摇头` (yáotóu) — shake head
- `仰头` (yǎngtóu) — tilt head back
- `低头` (dītóu) — bow head down
- `转头` (zhuǎntóu) — turn head
- `鞠躬` (jūgōng) — bow
- `微笑` (wēixiào) — smile
- `大笑` (dàxiào) — laugh out loud
- `苦笑` (kǔxiào) — wry smile
- `哭` (kū) — cry
- `睁大眼睛` (zhēngdà yǎnjing) — wide eyes
- `眨眼睛` (zhǎ yǎnjing) — blink / wink
- `皱眉` (zhòuméi) — frown / furrow brow

## Audio interaction rules

The model's audio cross-attention drives lip-sync. This **competes with prompts that affect the mouth**.

- **Audio-friendly** (no mouth conflict): waves, hair touches, head turns, shoulder/arm gestures, bows, eye expressions
- **Mouth-conflicting**: kisses, sticking out tongue, exaggerated smiling/laughing, eating gestures
- **Workarounds for mouth conflicts**:
  - Target a chunk where the audio has a pause / breath / silence
  - Lower `--audio_cfg` (default 1.0; try 0.5 for testing) — weakens audio influence globally
  - Use a "mouth + hand" prompt where the hand carries the action even if mouth keeps lip-syncing

## Why English doesn't work as well

The model was trained on Chinese audio and Chinese-described video data. Two problems with English prompts:
1. T5 (umt5-xxl) does encode English fine, but the action concepts the model learned are anchored on Chinese vocabulary.
2. Some actions are culturally Chinese (撩头发 hair flip, 比心 heart hands) — described in English they map to less-trained-on prompts.

If you must use English:
- Use very common gestures (wave, smile, nod) — these are universal.
- Avoid culturally Chinese actions or use Chinese for those specifically.
- Keep prompts short and direct.

## Quick test recipes

**Audio-friendly action during speech**:
```json
"[3, 3]": "撩头发！撩头发！手做撩头发的动作！"
```

**Mouth gesture during silence**: pick a chunk that aligns with a known pause in your audio.
```json
"[5, 5]": "嘟嘴飞吻！手掌贴嘴边！手向前推！"
```

**Sustained pose (held expression)**:
```json
"[2, 6]": "睁大眼睛！眼睛瞪得很大！"
```

**Combined sequence**:
```json
{
  "[1, 1]": "向左看！头转向左！",
  "[3, 4]": "用右手挥手！向镜头挥手！",
  "[6, 6]": "嘟嘴飞吻！手掌贴嘴边！"
}
```

(Iterations 0, 2, 5, 7+ use the default global prompt.)

## Tips that have come up across multiple animations

1. **Always include `向镜头` (towards camera) for camera-directed actions**. Without it, gestures may be aimed at random side-camera angles.
2. **The third clause should name the body part**, not repeat the verb. `手做X的动作！` is better than `做X！做X！做X！`.
3. **Use `双` (pair/both) when you want both limbs**; default Chinese verbs imply singular.
4. **Don't use `手指`** (finger) — see failure modes.
5. **Test single-chunk first** for discrete actions. If you want extended motion, expand to 2-chunk after confirming the basic action works.
