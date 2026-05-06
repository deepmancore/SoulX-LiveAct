# 02 — Model checkpoints

What to download, where to put it, total disk.

## Summary

| Checkpoint | Size | Path | Source |
|---|---|---|---|
| LiveAct (Wan2.1 + audio + VAE + CLIP + T5) | **51 GB** | `./checkpoints/LiveAct/` | [Soul-AILab/LiveAct](https://huggingface.co/Soul-AILab/LiveAct) |
| chinese-wav2vec2-base | 1.5 GB | `./chinese-wav2vec2-base/` | [TencentGameMate/chinese-wav2vec2-base](https://huggingface.co/TencentGameMate/chinese-wav2vec2-base) |
| **Total** | **~53 GB** | | |

## Downloading

`huggingface-cli` was deprecated; use `hf` (huggingface_hub ≥1.0):

```bash
conda activate liveact
hf auth login   # paste HF token
```

### LiveAct

```bash
cd ~/realtime/SoulX-LiveAct
hf download Soul-AILab/LiveAct --local-dir ./checkpoints/LiveAct
```

The `LiveAct` folder will contain:

```
checkpoints/LiveAct/
├── assets/
├── config.json
├── configuration.json
├── diffusion_pytorch_model-00001-of-00004.safetensors   # WanModel (4 shards)
├── diffusion_pytorch_model-00002-of-00004.safetensors
├── diffusion_pytorch_model-00003-of-00004.safetensors
├── diffusion_pytorch_model-00004-of-00004.safetensors
├── diffusion_pytorch_model.safetensors.index.json
├── google/                                              # T5 tokenizer files
├── models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth   # CLIP
├── models_t5_umt5-xxl-enc-bf16.pth                      # T5 (~28 GB alone)
├── README.md
├── Wan2.1_VAE.pth                                       # VAE
└── xlm-roberta-large/                                   # XLM-RoBERTa tokenizer
```

### chinese-wav2vec2-base

```bash
cd ~/realtime/SoulX-LiveAct
hf download TencentGameMate/chinese-wav2vec2-base --local-dir ./chinese-wav2vec2-base
```

Should produce:

```
chinese-wav2vec2-base/
├── chinese-wav2vec2-base-fairseq-ckpt.pt   # 1.1 GB (fairseq native)
├── config.json
├── preprocessor_config.json
├── pytorch_model.bin                       # 380 MB (HF format — what we use)
├── README.md
└── .gitattributes
```

The HF `Wav2Vec2Model.from_pretrained()` call uses `pytorch_model.bin`.

## Why CHINESE wav2vec, not English?

The model was trained on Chinese audio for lip-sync. The Chinese wav2vec embeddings encode Mandarin phonemes; using English wav2vec produces visibly wrong mouth shapes.

The `--wav2vec_dir` flag must point to the Chinese checkpoint regardless of what language your input audio is. The model still works on English audio (because phoneme embeddings are roughly transferable), but lip-sync quality degrades. For best results: feed it Mandarin.

## Loaded into memory

On startup, all of these get loaded — see [10-architecture-overview.md](10-architecture-overview.md) for the full memory budget. On the GB10 Spark with 128 GB unified memory, this all fits comfortably; no offload needed.

## Disk layout sanity check

```bash
du -sh ~/realtime/SoulX-LiveAct/checkpoints/LiveAct/    # ~51 GB
du -sh ~/realtime/SoulX-LiveAct/chinese-wav2vec2-base/  # ~1.5 GB
```

If either is much smaller, the download didn't complete — re-run `hf download`.
