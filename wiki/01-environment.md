# 01 — Environment

The conda env, system deps, and version pins for running LiveAct on the GB10 Spark.

## Conda env

Name: `liveact`. Python 3.10.20.

```bash
conda create -n liveact python=3.10
conda activate liveact
```

## Torch (overrides README pins)

The README pins `torch==2.8.0`. We use **torch 2.11.0+cu130** instead, because:
- The system has CUDA 13.0 (`/usr/local/cuda-13.0`).
- torch 2.8 doesn't have cu13 builds.
- Working on Blackwell (sm121) requires recent CUDA / torch.

Already installed in env:
```
torch                 2.11.0+cu130
torchaudio            2.11.0+cu130
torchvision           0.26.0+cu130
torchcodec            0.11.1
```

`torchcodec` is needed because torchaudio 2.11 delegates `torchaudio.load()` to it. Without it: `ModuleNotFoundError: No module named 'torchcodec'`.

## Pip dependencies

`requirements.txt` from the repo. We install everything except torch* (already pinned), and add a few extras the codebase pulls transitively but doesn't list:

```bash
pip install \
  diffusers==0.36.0 accelerate==1.13.0 \
  imageio==2.37.3 imageio-ffmpeg==0.6.0 \
  easydict==1.13 ftfy==6.3.1 dashscope==1.25.16 \
  scikit-image==0.25.2 loguru==0.7.3 gradio==5.29.0 \
  xfuser==0.4.5 pyloudnorm==0.2.0 scenedetect==0.6.7.1 \
  moviepy==1.0.3 av
```

Versions above match what's in the `dot` env (the user's other working project). Pinning to those known-good versions prevents resolver drift.

## decord — installed editable from local build

Decord 0.6.0 from `~/Documents/SoulX-FlashHead/decord/python` (custom build with `libdecord.so` already compiled at `~/Documents/SoulX-FlashHead/decord/build/libdecord.so`).

```bash
cd ~/Documents/SoulX-FlashHead/decord/python
pip install -e .
```

PyPI wheels for decord aren't reliable on aarch64; use the local build.

## SageAttention — see [03-build-sageattention.md](03-build-sageattention.md)

Built from source for Blackwell. Required by the model (the `core.py` arch dispatcher needs to recognise `sm121`).

## LightX2V — installed from local clone

```bash
cd ~/realtime/LightX2V
python setup_vae.py install
```

Note: `setup_vae.py` declares only the VAE-related deps. The full lightx2v has many runner submodules (LTX2, WorldMirror, HunyuanVideo) that pull av / flash-attn / qtorch / etc. We **patch** `lightx2v/__init__.py` to lazy-load `LightX2VPipeline` so those imports don't fire at import time. See [04-patches.md](04-patches.md#lightx2vinit-lazy-pipeline-import).

## System packages (not strictly required, but worth having)

```bash
sudo apt-get install -y ffmpeg libavcodec-dev libavformat-dev libavutil-dev \
  libswscale-dev libswresample-dev pkg-config python3-dev build-essential \
  libgl1 libglib2.0-0 git nasm
```

`ffmpeg` is the critical one — `demo.py` shells out to it for the HLS encoder and the final MP4 mux. Without ffmpeg the streaming UI silently produces no output.

## What we did NOT install

- **`flash_attn`** — would require building from source for Blackwell aarch64. Avoided by patching `wan/modules/attention.py` to fall back to PyTorch SDPA. See [04-patches.md](04-patches.md#wanmodulesattentionpy-sdpa-fallback).
- **`sox`** (the conda package, README step 1) — only `soxr` (pip) is installed. Hasn't caused issues in our tests.
- **vllm upgrade** — vllm 0.11.0 was installed by the original setup (cu12 build); we keep it but disable the `enable_fp8_gemm` call that uses it. To re-enable FP8 GEMM, upgrade vllm to ≥0.13 (cu13). See [22-optimizations.md](22-optimizations.md#3-re-enable-fp8-gemm).

## Verifying the env works

After every install change:

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate liveact
python -c "
import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())
import sageattention; print('sageattention OK')
import decord; print('decord:', decord.__version__)
import torchaudio; y, sr = torchaudio.load('examples/audio/1.wav'); print('torchaudio OK', y.shape, sr)
"
```
