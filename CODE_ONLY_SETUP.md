# Code-Only Git Workflow (Portable Training)

This repo is configured to commit only lightweight code and scripts.

## What is intentionally excluded

- `resources/` (checkpoints, tokenizer files)
- `data/` (converted annotations, local datasets)
- `outputs/` (logs, checkpoints)
- `mmcv/`, `mmdetection/` (external source checkouts)

## New machine setup

1. Clone this repository.
2. Recreate mmdetection source and apply local patches:

```bash
bash scripts/bootstrap_mmdetection.sh
```

3. Prepare runtime resources and dataset paths (local to your machine):

- `MMGDINO_CKPT` -> path to `grounding_dino_swin-l_pretrain_all-56d69e78.pth`
- `TEXT_MODEL_NAME` -> path to `bert-base-uncased`
- `TRAIN_JSONL` / `VAL_JSONL` -> AndroidControl jsonl files
- `IMG_ROOT` -> AndroidControl image directory

4. Start training:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
MMGDINO_CKPT=/path/to/grounding_dino_swin-l_pretrain_all-56d69e78.pth \
TEXT_MODEL_NAME=/path/to/bert-base-uncased \
TRAIN_JSONL=/path/to/androidcontrol_train.jsonl \
VAL_JSONL=/path/to/androidcontrol_val.jsonl \
IMG_ROOT=/path/to/images \
bash scripts/run_train_mmgdino_androidcontrol.sh
```

## Notes

- Local mmdetection modifications are stored in:
  - `patches/mmdetection_local.patch`
- If you change files under `mmdetection/`, regenerate patch:

```bash
git -C mmdetection diff > patches/mmdetection_local.patch
```
