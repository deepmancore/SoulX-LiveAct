# 13 — Output pipeline

How latent → RGB pixels → ffmpeg → HLS / MP4. Two parallel ffmpeg processes during demo.py: one for live HLS streaming, one for final MP4 save.

## VAE decode

After 3 denoising steps, the latent for this chunk is fed through `vae.decode`:

```python
# generate.py:359-364, demo.py similar
if iteration == 0:
    _videos = vae.decode(latent.squeeze(0))
    # output: [1, 3, 6, H, W]   (6 frames for cold-start chunk)
else:
    combined_latent = torch.concat([pre_latent[:, -3:], latent], dim=1)
    _videos = vae.decode(combined_latent.squeeze(0))[:, :, 9:]
    # decode includes 3 latent frames of overlap from prev chunk;
    # discard first 9 pixel-frames (3 latent × 4 stride) of overlap
    # output: [1, 3, 32, H, W]
```

**The 3-frame overlap trick**: VAE temporal stride is 4, so the boundary between chunks would otherwise show seams. By prepending 3 latent frames of the previous chunk, the VAE has temporal context, and we discard the overlap region from the decode output.

`pre_latent` then gets updated to the current chunk's latent for the next iteration's overlap.

### VAE characteristics

| Spec | Value |
|---|---|
| Stride | (4, 8, 8) — 4× temporal, 8×8 spatial |
| Output dtype | BF16 (matches input), clamped to [-1, 1] |
| Causal | Yes (causal 3D convolutions inside) |
| Streamable | Yes — partial-prefix decode works |

## Latent → uint8 RGB

`demo.py:393-409`:

```python
def tensor_chunk_to_rgb_bytes(video_tensor):
    # input: [1, 3, T, H, W] in [-1, 1] BF16
    video_u8 = (
        ((video_tensor.squeeze(0).permute(1, 2, 3, 0) + 1.0) * 127.5)
        .clamp(0, 255)
        .to(torch.uint8)
        .cpu()
    )   # [T, H, W, 3] uint8
    return video_u8.numpy().tobytes(), video_u8.shape[0]
```

Layout transformations:
- `[3, T, H, W] → [T, H, W, 3]` (CHW → THWC)
- `[-1, 1] → [0, 255]` via `(x + 1) * 127.5`
- BF16 → uint8

Output: a flat byte buffer `T * H * W * 3` bytes, RGB-major.

## Two ffmpeg processes (in `demo.py`)

`demo.py` spawns **two ffmpeg subprocesses** at session start, both reading raw RGB bytes from stdin:

### 1. HLS encoder (live stream)

```bash
ffmpeg -y -loglevel warning \
  -f rawvideo -vcodec rawvideo -pix_fmt rgb24 \
  -s {width}x{height} -r {fps} \
  -i pipe:0 \
  [-i {audio_path} -map 0:v:0 -map 1:a:0 -af aresample=async=1:first_pts=0]   # if stream_with_audio
  -c:v libx264 -pix_fmt yuv420p -preset ultrafast -tune zerolatency \
  -g {fps} -keyint_min {fps} -sc_threshold 0 \
  -f hls -hls_time 1 -hls_list_size 5 -hls_segment_type mpegts \
  -hls_flags delete_segments+append_list+independent_segments \
  hls_output/{task_id}/live.m3u8
```

Settings explained:
- `-preset ultrafast -tune zerolatency` — minimise encoder latency
- `-g {fps} -keyint_min {fps}` — 1-second keyframe interval (so every HLS segment starts with an I-frame)
- `-hls_time 1` — 1-second segments
- `-hls_list_size 5` — keep 5 segments in playlist (~5 s of buffered video)
- `-hls_flags delete_segments+append_list+independent_segments` — auto-delete old segments, append-only manifest, segment-self-contained

### 2. MP4 encoder (final save)

```bash
ffmpeg -y -loglevel warning \
  -f rawvideo -vcodec rawvideo -pix_fmt rgb24 -s {WxH} -r {fps} \
  -i pipe:0 -i {audio_path} \
  -map 0:v:0 -map 1:a:0 \
  -c:v libx264 -pix_fmt yuv420p -preset ultrafast \
  -c:a aac -b:a 192k -af aresample=async=1:first_pts=0 \
  -shortest -movflags +faststart \
  generated_videos/{task_id}.mp4
```

`+faststart` puts moov atom at the start so progressive download / streaming MP4 playback works.

Both processes consume the same RGB byte stream — `write_chunk_bytes()` is called twice per chunk, once per process.

### ffmpeg warnings you can ignore

The user already saw these — none are bugs:

- `Thread message queue blocking; consider raising thread_queue_size` — backpressure when chunks arrive faster than encoder drains. Self-recovers.
- `[aac] Too many bits 12288 > 6144 per frame requested, clamping to max` — AAC bitrate cap hit; encoder clamps and continues.
- `[aist#1:0/pcm_s16le] Guessed Channel Layout: mono` — info, not warning.
- `404 on /stream/.../live.m3u8` — browser polled before manifest existed; next poll succeeds.

## generate.py — batch path

Different from demo.py: no live HLS, just final MP4. The chunk loop accumulates frames in a list, concatenates at the end, runs `export_to_video` (diffusers helper), then muxes audio:

```python
# generate.py:375-378
videos = (torch.concat(gen_video_list, dim=2).permute((0, 2, 3, 4, 1))[0] + 1.0) / 2
# shape: [T, H, W, 3] in [0, 1]
export_to_video(videos.float().cpu().numpy(), 'tmp.mp4', fps=fps)
add_audio_to_video('tmp.mp4', audio_path, out_path)
```

`add_audio_to_video()` (`util_liveact.py:73-90`) shells out to ffmpeg in `-c:v copy` mode (remux, no re-encode):

```bash
ffmpeg -y -i tmp.mp4 -i {audio} -map 0:v -map 1:a -c:v copy -shortest {out}.mp4
```

So the video stream is already encoded by `export_to_video` (libx264 default); `add_audio_to_video` just remuxes audio in.

## File output layout

```
~/realtime/SoulX-LiveAct/
├── generated_videos/
│   ├── {task_id}.mp4            # demo.py final output
│   └── 1_1.mp4, 1_2.mp4, ...    # generate.py outputs (item_idx_video_idx)
└── hls_output/
    └── {task_id}/
        ├── live.m3u8            # HLS playlist (rolling)
        ├── live{N}.ts           # 1-sec segments (auto-deleted as window slides)
        └── ...
```

## For a Go-based serving layer

If integrating into `~/SoulXFlashTalk/go-server/`, the natural design is:

- Inference service (Python) returns raw RGB bytes per chunk over gRPC (the proto already supports this — `bytes frames_rgb = 1; int32 frame_count = 2; int32 width = 3; int32 height = 4;`).
- Go server pipes those bytes into ffmpeg (or its own encoder). Or muxes via UDP MPEG-TS into mediamtx (the existing FlashTalk pattern).
- ffmpeg invocation logic moves out of `demo.py` and into Go.

This is conceptually clean — the Python side stops caring about HLS/MP4 and just emits frames; the Go side owns all media encoding. See [90-integration-soulxflashtalk.md](90-integration-soulxflashtalk.md).
