#!/usr/bin/env python3
"""
Generate an MMDetection config for AndroidControl fine-tuning from an MM-GDINO checkpoint.

The checkpoint `meta["cfg"]` is used as the architecture baseline to avoid model-structure mismatch.
"""

import argparse
import json
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate AndroidControl fine-tune config from MM-GDINO checkpoint meta cfg."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to MM-GDINO checkpoint, e.g. grounding_dino_swin-l_pretrain_all-56d69e78.pth",
    )
    parser.add_argument("--out", required=True, help="Output config path (.py)")
    parser.add_argument("--train-ann", required=True, help="AndroidControl train jsonl with tokens_positive")
    parser.add_argument("--img-root", required=True, help="Image root directory")
    parser.add_argument(
        "--work-dir",
        required=True,
        help="MMDetection work_dir for logs/checkpoints",
    )
    parser.add_argument(
        "--load-from",
        default="",
        help="Optional init checkpoint path. Default: same as --checkpoint",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Per-GPU batch size")
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps (effective batch multiplier).",
    )
    parser.add_argument(
        "--amp",
        type=int,
        default=1,
        help="Enable AMP mixed precision (0/1).",
    )
    parser.add_argument("--num-workers", type=int, default=4, help="Dataloader workers per GPU")
    parser.add_argument("--max-iters", type=int, default=20000, help="Iter-based training max_iters")
    parser.add_argument("--save-interval", type=int, default=500, help="Checkpoint save interval (iters)")
    parser.add_argument("--log-interval", type=int, default=50, help="Logger interval (iters)")
    parser.add_argument("--lr", type=float, default=5e-5, help="Base learning rate")
    parser.add_argument(
        "--backbone-lr-mult",
        type=float,
        default=0.1,
        help="LR multiplier for vision backbone",
    )
    parser.add_argument(
        "--language-lr-mult",
        type=float,
        default=0.1,
        help="LR multiplier for language_model",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--text-model-name",
        default="",
        help="HuggingFace model name or local path for GroundingDINO language model "
             "(e.g. bert-base-uncased or /path/to/grounding-dino-base).",
    )
    parser.add_argument(
        "--encoder-num-cp",
        type=int,
        default=0,
        help="GroundingDINO encoder checkpoint-wrapped layer count. "
             "Set 0 to avoid fairscale dependency.",
    )
    parser.add_argument(
        "--backbone-with-cp",
        type=int,
        default=1,
        help="Enable Swin backbone activation checkpointing (0/1).",
    )
    return parser.parse_args()


def _as_posix_path(path_like: str) -> str:
    return str(Path(path_like).expanduser().resolve())


def _load_cfg_text(checkpoint_path: str) -> str:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Unexpected checkpoint type: {type(ckpt)}")
    meta = ckpt.get("meta", {})
    cfg_text = meta.get("cfg")
    if not isinstance(cfg_text, str) or not cfg_text.strip():
        raise RuntimeError("checkpoint.meta['cfg'] is missing; cannot derive model config.")
    return cfg_text


def _build_override_text(args: argparse.Namespace) -> str:
    train_ann = _as_posix_path(args.train_ann)
    img_root = _as_posix_path(args.img_root)
    work_dir = _as_posix_path(args.work_dir)
    load_from = _as_posix_path(args.load_from) if args.load_from else _as_posix_path(args.checkpoint)
    text_model_name = args.text_model_name.strip()
    if text_model_name:
        text_model_name = _as_posix_path(text_model_name) if text_model_name.startswith("/") else text_model_name

    max_iters = int(args.max_iters)
    grad_accum_steps = int(args.grad_accum_steps)
    amp_enabled = bool(int(args.amp))
    warmup_iters = max(100, min(1000, max_iters // 20))
    milestone = max(1, int(max_iters * 0.8))
    val_interval = max_iters + 1  # disable val loop by interval trick

    override = f"""

# ==============================
# AndroidControl Fine-tune Override (auto-generated)
# ==============================
backend_args = None
load_from = {load_from!r}
resume = False
work_dir = {work_dir!r}

androidcontrol_img_root = {img_root!r}
androidcontrol_train_ann = {train_ann!r}

train_dataloader = dict(
    batch_size={int(args.batch_size)},
    num_workers={int(args.num_workers)},
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type='ODVGDataset',
        data_root='',
        data_prefix=dict(img=androidcontrol_img_root),
        ann_file=androidcontrol_train_ann,
        label_map_file=None,
        need_text=True,
        filter_cfg=dict(filter_empty_gt=False),
        return_classes=True,
        pipeline=train_pipeline,
        backend_args=backend_args,
    ),
)

# Disable val/test for first-stage fine-tuning smoke run.
val_dataloader = None
val_cfg = None
val_evaluator = None
test_dataloader = None
test_cfg = None
test_evaluator = None

train_cfg = dict(
    type='IterBasedTrainLoop',
    max_iters={max_iters},
    val_interval={val_interval},
)

optim_wrapper = dict(
    type={('AmpOptimWrapper' if amp_enabled else 'OptimWrapper')!r},
    optimizer=dict(type='AdamW', lr={float(args.lr)}, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    accumulative_counts={grad_accum_steps},
    paramwise_cfg=dict(
        custom_keys=dict(
            absolute_pos_embed=dict(decay_mult=0.0),
            backbone=dict(lr_mult={float(args.backbone_lr_mult)}),
            language_model=dict(lr_mult={float(args.language_lr_mult)}),
        )
    ),
)

param_scheduler = [
    dict(type='LinearLR', begin=0, end={warmup_iters}, by_epoch=False, start_factor=0.1),
    dict(type='MultiStepLR', begin=0, end={max_iters}, by_epoch=False, milestones=[{milestone}], gamma=0.1),
]

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval={int(args.save_interval)}, max_keep_ckpts=20),
    logger=dict(type='LoggerHook', interval={int(args.log_interval)}),
)

randomness = dict(seed={int(args.seed)}, deterministic=False)

# Avoid fairscale requirement unless user explicitly needs checkpoint_wrapper.
# Keep original model dict and only patch encoder.num_cp.
model['encoder']['num_cp'] = {int(args.encoder_num_cp)}
# Swin backbone activation checkpointing (torch.utils.checkpoint) to reduce VRAM.
model['backbone']['with_cp'] = {bool(int(args.backbone_with_cp))}
# Newer transformers versions are incompatible with GDINO's 3D sub-sentence
# attention mask path; force standard 2D mask path for stable training.
model['language_model']['use_sub_sentence_represent'] = False

# Do not require external Swin pretrained file at init time.
# We initialize from `load_from` checkpoint instead.
model['backbone']['init_cfg'] = None
"""
    if text_model_name:
        override += f"""
model['language_model']['name'] = {text_model_name!r}
lang_model_name = {text_model_name!r}

def _replace_tokenizer_name_in_obj(obj, new_name):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == 'tokenizer_name':
                obj[k] = new_name
            else:
                obj[k] = _replace_tokenizer_name_in_obj(v, new_name)
        return obj
    if isinstance(obj, list):
        return [_replace_tokenizer_name_in_obj(v, new_name) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_replace_tokenizer_name_in_obj(v, new_name) for v in obj)
    return obj

if 'train_pipeline' in globals():
    train_pipeline = _replace_tokenizer_name_in_obj(train_pipeline, {text_model_name!r})
if 'test_pipeline' in globals():
    test_pipeline = _replace_tokenizer_name_in_obj(test_pipeline, {text_model_name!r})
if 'val_pipeline' in globals():
    val_pipeline = _replace_tokenizer_name_in_obj(val_pipeline, {text_model_name!r})

if 'train_dataloader' in globals():
    train_dataloader = _replace_tokenizer_name_in_obj(train_dataloader, {text_model_name!r})
if 'val_dataloader' in globals() and val_dataloader is not None:
    val_dataloader = _replace_tokenizer_name_in_obj(val_dataloader, {text_model_name!r})
if 'test_dataloader' in globals() and test_dataloader is not None:
    test_dataloader = _replace_tokenizer_name_in_obj(test_dataloader, {text_model_name!r})
"""
    return override


def main():
    args = parse_args()
    text_model_name = args.text_model_name.strip()
    if text_model_name and text_model_name.startswith("/"):
        text_model_name = _as_posix_path(text_model_name)

    cfg_text = _load_cfg_text(args.checkpoint)
    override_text = _build_override_text(args)

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(cfg_text.rstrip() + "\n" + override_text.lstrip(), encoding="utf-8")

    print(
        json.dumps(
            {
                "checkpoint": _as_posix_path(args.checkpoint),
                "out_config": str(out_path),
                "train_ann": _as_posix_path(args.train_ann),
                "img_root": _as_posix_path(args.img_root),
                "work_dir": _as_posix_path(args.work_dir),
                "batch_size": args.batch_size,
                "grad_accum_steps": args.grad_accum_steps,
                "amp": bool(int(args.amp)),
                "max_iters": args.max_iters,
                "save_interval": args.save_interval,
                "lr": args.lr,
                "encoder_num_cp": args.encoder_num_cp,
                "backbone_with_cp": bool(int(args.backbone_with_cp)),
                "text_model_name": text_model_name if text_model_name else "(inherit from checkpoint cfg)",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
