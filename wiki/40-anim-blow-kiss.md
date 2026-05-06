---
type: animation
status: works
last_tested: 2026-04-27
chunk_window_default: "[a, a]"
audio_friendly: false
---

# 40 — Blow kiss (飞吻)

Hand-near-mouth action. Difficult because of the [audio-fights-mouth](32-failure-modes.md#audio-fights-mouth-prompts) rule and the [shh attractor](32-failure-modes.md#手指-the-shh-attractor).

## Status: ✅ works (single-handed)

Confirmed working with `送飞吻！送飞吻！`. Single-handed by default. Best results when audio is silent at the target chunk.

## Recommended prompt

```json
"[a, a]": "送飞吻！送飞吻！"
```

**sòng fēiwěn! sòng fēiwěn!**
*"Send a blow-kiss! Send a blow-kiss!"*

Why this version:
- `送` (send) emphasises the *throwing* motion — the hand pushing outward sells the kiss visually, even when audio prevents the mouth from puckering during speech
- Two-repetition simple form. Over-specifying body parts and direction did NOT improve results in retests — see the demoted palm-emphasis variant below

## Tested variants

### ✅ Works — `送飞吻！送飞吻！`

```
送飞吻！送飞吻！
```

The 送 (send) verb is what makes this read as a kiss-throw. User-confirmed 2026-04-27.

### ❌ Did NOT work — palm-emphasis (was previously listed as ✅; demoted after retest)

```
嘟嘴飞吻！手掌贴嘴唇！整个手心碰嘴！手掌向镜头推！
```

Previously documented as the "best to date" four-clause palm-emphasis version. Retested 2026-04-27 — did not produce a recognisable kiss. Lesson: over-specifying body parts can over-constrain the model. The simpler `送飞吻！送飞吻！` outperforms it.

### 🟡 Works partially (only one hand, sometimes shh-pose)

```
飞吻镜头！飞吻镜头！手做飞吻动作！
```

The "minimum viable" three-clause version. Often produces a single hand to the mouth — sometimes with a single finger raised (the shh attractor).

### 🟡 Works for "air kiss" specifically

```
用手做飞吻！手指碰嘴唇！手向前伸！
```

Has `手指` so triggers the shh-attractor in mouth shape, but the outward hand-push motion sells "throwing a kiss" enough that it reads as kiss-adjacent. Avoid `手指` if you want a clear lip-pucker.

### ❌ Falls into shh-attractor

```
飞吻镜头！手指放嘴边！
```

`手指放嘴边` puts a single finger to the lips → the model produces the "shh" gesture, not a kiss.

## How to get both hands (hard)

The default kiss prompt produces a single-handed action. Two-handed kisses are uncommon in training data. To force both hands:

```json
"[a, a]": "嘟嘴飞吻！左手贴左嘴角！右手贴右嘴角！双手一起向镜头推！"
```

Describing each hand's role separately is the trick — see [32-failure-modes.md#hand-pose-underdetermined--only-one-hand](32-failure-modes.md#hand-pose-underdetermined--only-one-hand).

## Window choice

**Single-chunk** (`"[a, a]"`). Kiss is a discrete action; multi-chunk causes [doubling](32-failure-modes.md#discrete-action-doubling).

If you want a "bigger" kiss (more time for the model to commit to the pose), try a 2-chunk window with sustained-style prompt:

```json
"[a, a+1]": "持续做飞吻动作！手掌一直贴在嘴边！"
```

`持续` (continuously) and `一直` (the whole time) hint that this is a sustained state, not a one-shot action.

## Audio interaction

⚠️ **Mouth-conflicting**. Best practices:
1. **Find a quiet chunk in your audio**. Visualise the waveform, find a breath/pause, target that chunk.
2. **Lower `--audio_cfg`** to weaken audio influence globally (only useful for testing — affects whole session).
3. **Add explicit hand-position descriptors** so even if the mouth doesn't pucker (because audio is forcing speech shapes), the hand motion sells the kiss.

## Test recipe

```json
{
  "prompt": "一个人在说话",
  "edit_prompt": {
    "[2, 2]": "嘟嘴飞吻！手掌贴嘴唇！整个手心碰嘴！手掌向镜头推！"
  },
  "cond_image": "examples/image/1.png",
  "cond_audio": "examples/audio/1.wav"
}
```

Iteration 2 = video time 2.333s – 3.667s.

## Failure modes referenced

- [手指 — the "shh" attractor](32-failure-modes.md#手指-the-shh-attractor)
- [Audio fights mouth prompts](32-failure-modes.md#audio-fights-mouth-prompts)
- [Hand-pose underdetermined → only one hand](32-failure-modes.md#hand-pose-underdetermined--only-one-hand)
- [Discrete action doubling](32-failure-modes.md#discrete-action-doubling)
