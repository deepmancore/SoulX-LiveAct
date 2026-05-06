# 23 — Troubleshooting

Errors we hit during setup and runtime, with the fixes that worked.

## TLS assertion at startup

**Symptom**:
```
Inconsistency detected by ld.so: dl-tls.c: 1044: _dl_add_to_slotinfo:
Assertion `idx == 0' failed!
```

Process exits with code 127 before doing anything useful.

**Cause**: glibc's dynamic linker has a fixed-size TLS (thread-local storage) slot table. PyTorch + sageattention + decord + torchcodec + nvidia libs all dlopen .so files with TLS variables, and on this system they overflow the table at process start. Known glibc bug (older glibc; <2.34 may also exhibit it).

**Fix**: bump the static-TLS reserve via the env var:

```bash
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000
```

Always include this in the launch command for `demo.py` (see [05-start-server.md](05-start-server.md)).

`generate.py` doesn't seem to need it — fewer .so loaded since no Flask/distributed init layer.

## ModuleNotFoundError: torchcodec

**Symptom**:
```
File ".../torchaudio/_torchcodec.py", line 82, in load_with_torchcodec
    from torchcodec.decoders import AudioDecoder
ModuleNotFoundError: No module named 'torchcodec'
```

Hits during `torchaudio.load(audio_path)` in `generate.py` / `demo.py`.

**Cause**: torchaudio ≥ 2.11 delegates audio decoding to a separate `torchcodec` package; not installed by default.

**Fix**:
```bash
pip install torchcodec
```

Already in our env per [01-environment.md](01-environment.md#torch-overrides-readme-pins).

## ModuleNotFoundError: av (PyAV)

**Symptom**: when importing anything from lightx2v (e.g. `from lightx2v.models.video_encoders.hf.wan.vae import WanVAE`):

```
File ".../lightx2v/utils/ltx2_media_io.py", line 7, in <module>
    import av
ModuleNotFoundError: No module named 'av'
```

**Cause**: `lightx2v/__init__.py` eagerly imports `LightX2VPipeline`, which imports the LTX2 runner, which imports `ltx2_media_io`, which needs PyAV. We don't use LTX2; we just want the VAE.

**Fix**: patch `lightx2v/__init__.py` to wrap the pipeline import in try/except. Already done — see [04-patches.md](04-patches.md#lightx2vinit-lazy-pipeline-import). Then `pip install av` to silence further chain errors.

## ModuleNotFoundError: flash_attn

**Symptom**: chain failure following the `av` fix; next runner in lightx2v's eager chain wants flash_attn:

```
File ".../lightx2v/models/networks/worldmirror/models/layers/attention.py", line 14
    from flash_attn.flash_attn_interface import flash_attn_func as flash_attn_func_v2
ModuleNotFoundError: No module named 'flash_attn'
```

**Cause**: same as above — eager pipeline import.

**Fix**: the lightx2v `__init__.py` patch handles this too (try/except around the whole pipeline import). The lightx2v.pipeline import chain is what causes the cascading errors.

## ImportError: libcudart.so.12

**Symptom**: model loads, then on first forward:

```
File ".../vllm/platforms/cuda.py", line 18, in <module>
    import vllm._C
ImportError: libcudart.so.12: cannot open shared object file: No such file or directory
```

**Cause**: vllm 0.11.0 was built against CUDA 12. Our system has CUDA 13 only. Triggered by `enable_fp8_gemm()` calling into vllm.

**Fix**: comment out the `enable_fp8_gemm()` call in both `generate.py:200` and `demo.py:127`. See [04-patches.md](04-patches.md#disable-enable_fp8_gemm).

To re-enable: upgrade vllm to ≥0.13 (cu13 build) — see [22-optimizations.md](22-optimizations.md#3-re-enable-fp8-gemm).

## AssertionError in flash_attention()

**Symptom**: during CLIP visual encode of the cond image:

```
File ".../wan/modules/attention.py", line 112, in flash_attention
    assert FLASH_ATTN_2_AVAILABLE
AssertionError
```

**Cause**: `wan/modules/clip.py:85` calls `flash_attention(q, k, v, ..., version=2)`. The original branch falls into `else: assert FLASH_ATTN_2_AVAILABLE` which fails without flash_attn installed.

**Fix**: patch `wan/modules/attention.py` to fall back to PyTorch SDPA when neither flash_attn 2 nor 3 is available. See [04-patches.md](04-patches.md#wanmodulesattentionpy-sdpa-fallback).

## ValueError: Unsupported CUDA architecture: sm121

**Symptom**: SageAttention smoke test or actual model forward:

```
File ".../sageattention/core.py", line 155, in sageattn
    raise ValueError(f"Unsupported CUDA architecture: {arch}")
ValueError: Unsupported CUDA architecture: sm121
```

**Cause**: GB10 reports compute cap 12.1 (sm121). SageAttention 2.2.0's Python dispatcher only knows up to sm120.

**Fix**: patch `sageattention/core.py:152` to accept `sm121` alongside `sm120`. See [03-build-sageattention.md#the-sm121-dispatch-patch](03-build-sageattention.md#the-sm121-dispatch-patch) and [04-patches.md#sageattentioncorepy-sm121-dispatch](04-patches.md#sageattentioncorepy-sm121-dispatch).

## sageattention import circular dependency

**Symptom**:
```
ImportError: cannot import name '_fused' from partially initialized module 'sageattention'
(most likely due to a circular import)
```

**Cause**: NOT actually circular — Python is loading `sageattention/` from the source tree at `~/realtime/SageAttention/sageattention/` instead of the installed egg. The source dir lacks the compiled C extensions.

**Fix**: `cd` out of the SageAttention source dir before running Python. The shadowing happens because cwd is in `sys.path[0]`.

```bash
cd /tmp   # or any dir that's not the SageAttention source
python -c "import sageattention; print(sageattention.__file__)"
# expected: .../sageattention-2.2.0-py3.10-linux-aarch64.egg/sageattention/__init__.py
```

If the path points to `~/realtime/SageAttention/sageattention/` you're shadowing. cd elsewhere.

## Process gets "Killed" mid-generation

**Symptom**: chunk generation runs for a while, then process exits with `Killed` and no Python traceback.

**Cause**: usually OOM-killer (Linux kernel) terminated the process. Could be:
- Memory leak across long sessions
- Other processes competing for memory
- Page-cache pressure

**Diagnosis**:
```bash
dmesg | tail -50 | grep -iE "oom|kill|memory"
```

**Fix on GB10**: shouldn't happen unless something else is eating memory. Drop `--block_offload` (we did) since the offload codepath duplicates tensors. If it persists, restart and check `free -h` before launch.

## Server starts but nothing on port 5001

**Symptom**: `torchrun ... demo.py` is running but `curl localhost:5001` connects-refused or hangs.

**Cause**: Flask hasn't started yet. demo.py runs a long warmup (model load + torch.compile autotune) before binding the port. On first run with a cold inductor cache, this is **5-15 minutes**.

**Fix**: be patient. Check the log file:
```bash
tail -f /tmp/.../bN.output
```

You're waiting for `访问地址: http://...` and `* Running on http://0.0.0.0:5001`. Until those appear, the port is not bound.

## 404 on /stream/{task_id}/live.m3u8

**Symptom**: browser requests the HLS playlist before ffmpeg has created the file:

```
HEAD /stream/task_xxx/live.m3u8 HTTP/1.1 404
```

**Cause**: HLS player polls aggressively. ffmpeg writes the manifest after the first chunk completes — there's a race window.

**Fix**: not a bug. The browser retries with backoff and the next request succeeds. Ignore.

## ffmpeg: "Thread message queue blocking"

**Symptom**:
```
[in#0/rawvideo @ 0x...] Thread message queue blocking; consider raising thread_queue_size option
```

**Cause**: ffmpeg's input buffer momentarily filled because chunks arrive faster than the encoder drains. ffmpeg auto-handles this and continues.

**Fix**: not a bug. Ignore. If genuinely problematic (e.g. dropped frames), add `-thread_queue_size 32` to the ffmpeg invocation in `demo.py`.

## ffmpeg: "Too many bits 12288 > 6144"

**Symptom**:
```
[aac @ 0x...] Too many bits 12288.000000 > 6144 per frame requested, clamping to max
```

**Cause**: AAC encoder bitrate cap hit. ffmpeg clamps bitrate to its max and continues.

**Fix**: not a bug. The audio is just being encoded at the format's max bitrate — it'll sound fine. Ignore.

## torch._dynamo recompilation warnings

**Symptom**:
```
W ... torch._dynamo.convert_frame.py: torch._dynamo hit config.recompile_limit (8)
```

**Cause**: torch.compile re-tracing because input shapes / dtypes changed (e.g. shorter chunk near end of audio, or BF16 vs Float input mismatch).

**Fix**: cosmetic warning. The model still runs, just slower for the offending chunk. To diagnose:
```bash
TORCH_LOGS="recompiles" python ...
```

Each recompile costs a few seconds; if you see lots of these mid-stream, consider pinning input shapes more aggressively.

## Steps to reproduce a clean run for debugging

```bash
# 1. Kill any stale processes
ps -ef | grep -E "demo\.py|torchrun" | grep -v grep | awk '{print $2}' | xargs -r kill -9
sleep 2

# 2. Verify port free
ss -tlnp 2>/dev/null | grep 5001 || echo "ok"

# 3. Clear inductor cache (only if torch.compile is misbehaving)
# rm -rf ~/.cache/torch/inductor

# 4. Launch with the canonical command
cd ~/realtime/SoulX-LiveAct && conda activate liveact && \
  GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000 \
  USE_CHANNELS_LAST_3D=1 CUDA_VISIBLE_DEVICES=0 \
  torchrun --nproc_per_node=1 --master_port=$(shuf -n 1 -i 10000-65535) \
  demo.py --ckpt_dir ./checkpoints/LiveAct --wav2vec_dir ./chinese-wav2vec2-base \
  --size 416*720 --fp8_kv_cache --video_save_path ./generated_videos
```
