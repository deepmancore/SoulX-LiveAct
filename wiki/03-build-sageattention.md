# 03 — Build SageAttention v2.2.0 for Blackwell (sm121)

GB10 reports compute capability 12.1. SageAttention v2.2.0 supports compute 12.0 (Blackwell) when nvcc ≥ 12.8 — we have nvcc 13.0.

## Build

```bash
cd ~/realtime/SageAttention
git checkout v2.2.0
conda activate liveact
TORCH_CUDA_ARCH_LIST="12.0" python setup.py install
```

`TORCH_CUDA_ARCH_LIST="12.0"` forces compilation for Blackwell only — without it the script reads the live GPU compute cap (12.1) and may try to dispatch to a kernel name that doesn't exist.

Build is ~5–10 min on the Spark. Result: an aarch64 egg installed at:

```
~/miniconda3/envs/liveact/lib/python3.10/site-packages/sageattention-2.2.0-py3.10-linux-aarch64.egg/
```

## The sm121 dispatch patch

After build, `import sageattention; sageattn(q, k, v)` will throw:

```
ValueError: Unsupported CUDA architecture: sm121
```

Why: kernels were compiled for sm120 (per `TORCH_CUDA_ARCH_LIST=12.0`), but Python-side `core.py:144` dispatches by name from `nvidia-smi`'s reading (`sm121`). The dispatch table only knows `sm80, sm86, sm89, sm90, sm120`.

**Fix**: extend the dispatch to accept `sm121` and route it to the same code path as `sm120`. This patch is applied to BOTH the egg's installed copy AND the source clone (so future rebuilds bake it in):

```python
# sageattention/core.py:152 (BEFORE)
elif arch == "sm120":
    return sageattn_qk_int8_pv_fp8_cuda(q, k, v, ...)

# AFTER
elif arch in ("sm120", "sm121"):
    return sageattn_qk_int8_pv_fp8_cuda(q, k, v, ...)
```

See [04-patches.md](04-patches.md#sageattentioncorepy-sm121-dispatch) for the full patch.

## Smoke test

From outside the source dir (so the source-shadow doesn't fool Python):

```bash
cd /tmp
python -c "
from sageattention import sageattn
import torch
q = torch.randn(2, 8, 128, 64, dtype=torch.float16, device='cuda')
k = torch.randn(2, 8, 128, 64, dtype=torch.float16, device='cuda')
v = torch.randn(2, 8, 128, 64, dtype=torch.float16, device='cuda')
out = sageattn(q, k, v)
print('OK', out.shape, out.dtype)
"
# expect: OK torch.Size([2, 8, 128, 64]) torch.float16
```

If you `cd ~/realtime/SageAttention && python -c "import sageattention"` you'll hit a circular-import error because the source folder shadows the installed egg. Always test from a neutral cwd.

## SageAttention 3 (Blackwell-specific) — not yet built

The `~/realtime/SageAttention/sageattention3_blackwell/` directory contains the Blackwell-native v3 kernels (FP8 attention, the README's headline 20 FPS path). We have NOT built v3 yet. Building it would be a meaningful speedup (~2× attention) — see [22-optimizations.md](22-optimizations.md#4-build-sageattention3-for-blackwell).
