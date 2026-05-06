# 32 — Failure modes

Known attractors and artifacts. Documenting these prevents repeated trial-and-error.

## 手指 — the "shh" attractor

**Symptom**: prompt asks for `飞吻` (blow kiss) or any hand-near-mouth gesture, but the rendered output shows a single index finger raised vertically against the mouth — the "shh / be quiet" gesture.

**Trigger**: the prompt contains `手指` (finger) or `食指` (index finger) anywhere.

**Why**: the gesture corpus the model trained on has many more examples of "single finger to lips" (a sustained "shh" gesture, very common in talking-head video) than "blow kiss". Once `手指` is in the prompt, that's the dominant statistical attractor.

**Fix**: replace `手指` with palm-emphasis vocabulary:
- `手掌` (palm)
- `手心` (palm center)
- `整个手` (whole hand)
- `五指并拢` (five fingers together — disambiguates from "single finger")

**Working blow-kiss prompt** (palm-emphasis):
```
嘟嘴飞吻！手掌贴嘴唇！整个手心碰嘴！手掌向镜头推！
```

See [40-anim-blow-kiss.md](40-anim-blow-kiss.md).

## Discrete action doubling

**Symptom**: prompt fires for chunks `[2, 3]`. The character does the action (e.g. waves), drops their hand back to a neutral position, then does the action AGAIN at the start of chunk 3.

**Trigger**: any **discrete** action (one-shot motion) used with a multi-chunk window.

**Why**: each iteration starts with fresh random noise (`latent = torch.randn(...)`) and uses the same edit_prompt. The model arcs through the action **once per iteration**, independently. With KV cache continuity but noise re-seed, this looks like the action restarting.

**Fix**: use single-chunk windows for discrete actions:
- ❌ `"[2, 3]": "向左看！..."`  →  doubles
- ✅ `"[2, 2]": "向左看！..."`  →  single clean turn

**For sustained actions** (held expression, sustained pose), multi-chunk windows are the right choice — the model arcs through the same state each chunk, which adds up to a sustained look.

| Action | Single-chunk | Multi-chunk |
|---|---|---|
| 向左看 / 向右看 (head turn) | clean single turn | head turns, returns center, turns again ❌ |
| 飞吻 / 嘟嘴 (kiss) | one kiss | kiss, neutral, kiss again ❌ |
| 鞠躬 (bow) | one bow | bow, up, bow again ❌ |
| 挥手 (wave) | brief wave | enthusiastic extended wave ✅ (looks natural) |
| 撩头发 (hair flip) | one flip | continuous fidgeting ✅ (looks natural) |
| 睁大眼睛 (wide eyes) | brief surprise | sustained wide-eyed expression ✅ |
| 微笑 (smile) | brief smile | sustained smile ✅ |

The discrete/sustained distinction is what determines whether multi-chunk is helpful or harmful.

## Audio fights mouth prompts

**Symptom**: prompt says `飞吻` (blow kiss) but the character's mouth keeps moving in lip-sync to whatever the audio says, ignoring the kiss instruction. The hand may go up correctly but the mouth doesn't pucker.

**Trigger**: any prompt that requires changing the mouth shape during a chunk where the audio has speech.

**Why**: every WanModel transformer block has an audio cross-attention layer (`SingleStreamAttention` in `model_liveact/model_memory.py:289-385`). Audio is added **additively** into the residual stream. When audio amplitude is high (speech), the audio signal dominates; when it's low (silence), the prompt has more relative authority.

**Fixes** (in order of effectiveness):

1. **Target a silent chunk**. Identify chunks where audio is quiet (breath, sentence end, pause), put the mouth-affecting prompt there.
2. **Lower `--audio_cfg`**. Default 1.0; try 0.5 for the test. ⚠️ This weakens lip-sync globally, not just in the target chunk — only useful for testing.
3. **Use hand-carries-the-action prompts**. If the action involves both hand and mouth (kiss), describe the hand motion explicitly so the model can sell the action with hand pose alone:
   ```
   嘟嘴飞吻！手掌贴嘴边！手指碰嘴唇！手向前伸！
   ```
   The model may not pucker the mouth, but the palm-near-mouth + outward push communicates "kiss" anyway.

There's a built-in bias toward prompt-priority at chunk boundaries: `model_memory.py:500` zeroes out the audio cross-attn output for the FIRST FRAME of each chunk:
```python
if start_f == 0:
    x_a[:, :frame_seqlen] = 0
```
So mouth-affecting prompts get a brief moment of audio-free authority at chunk boundaries even during speech.

## Hand-pose underdetermined → only one hand

**Symptom**: prompt says `用双手...` (use both hands) but only one hand actually moves.

**Trigger**: the prompt names a two-handed action without describing each hand's role separately.

**Why**: the model's training data has more single-handed than two-handed gestures for most poses. Without a strong constraint on each hand independently, the model gravitates to single-handed.

**Fix**: describe each hand separately in the prompt:

❌ Weak (still produces one-handed output):
```
用双手做飞吻！双手碰嘴唇！
```

✅ Stronger (each hand has its own job):
```
两只手都做飞吻！左手碰嘴唇！右手碰嘴唇！双手一起向镜头伸！
```

Even stronger: explicit pose descriptors per hand:
```
左手贴左嘴角！右手贴右嘴角！双手一起向前推送飞吻！
```

For hair touching, two-handed often looks like "fixing a hairstyle in a mirror" rather than a casual touch — sometimes single-handed is the intended natural look anyway.

## English prompts produce vague output

**Symptom**: an English edit_prompt seems to be ignored or produces a generic "moving" action without the specific gesture you described.

**Trigger**: any non-Chinese prompt for a non-trivial action.

**Why**: the model is conditioned on Chinese-described training video. T5 (umt5-xxl) handles English in token-space fine, but the **gesture↔text mapping** the model learned is anchored on Chinese vocabulary.

**Fix**: write prompts in Chinese. See [31-prompting-guide.md](31-prompting-guide.md) for vocabulary. For very common universal gestures (wave, smile, nod) English may still produce something usable but with degraded specificity.

## Camera-direction unawareness

**Symptom**: prompt asks for an action "at the camera" but the action ends up directed at random side angles.

**Trigger**: the prompt doesn't include `向镜头` (xiàng jìngtóu — toward the camera).

**Why**: the model has no explicit "camera" concept; the cond image just establishes a viewing angle. Without a directional cue, gesture orientation is underdetermined.

**Fix**: add `向镜头` whenever you want camera-directed actions:

❌ `飞吻！飞吻！` — kiss aimed somewhere
✅ `向镜头飞吻！向镜头飞吻！` — aimed at the camera

## Sustained prompts decay over many chunks

**Symptom**: a prompt held for chunks `[3, 20]` (a long sustained pose) starts strong but drifts away by chunk 10-15.

**Trigger**: edit_prompt window longer than ~10 chunks.

**Why**: KV cache compresses old frames via Conv1d (kernel=5, stride=5). The frames where the directive was strongest age into compressed slots and lose specificity. The current chunk attends to compressed summaries of summaries.

**Fix** (none clean):
- Accept the drift; sustained actions naturally decay
- Shorter sustained windows (< 10 chunks)
- Re-fire the directive periodically: `[3, 6]: "...", [10, 12]: "..."`

## Compound conflicts: two animations targeting the same body part

**Symptom**: triggering "wave with right hand" while "blow kiss with right hand" is mid-flight produces a confused / mangled gesture, not a clean transition.

**Trigger**: overlapping edit_prompt windows that affect the same body part.

**Why**: the `break` in the dispatch loop means **first match wins** — but if two windows actually overlap (same iteration falls in both), behaviour depends on dict iteration order.

**Fix**: don't overlap. Use sequential (non-overlapping) windows. For a real-time animation controller, implement conflict detection via a `body` metadata field. See [90-integration-soulxflashtalk.md](90-integration-soulxflashtalk.md).

## Resolution change → torch.compile autotune redo

**Symptom**: changing `--size 416*720` → `--size 320*512` causes the next session to spend 5-10 minutes recompiling before the first chunk completes.

**Trigger**: any input shape change.

**Why**: `torch.compile(..., dynamic=False)` traces specific shapes into the inductor cache. Different shape = cache miss = full re-autotune.

**Fix**:
- Pin a single resolution per session
- Pre-warm the inductor cache for each shape you intend to support during deployment
- Cache is at `~/.cache/torch/inductor/` — survives process restart, lost on `rm -rf`
