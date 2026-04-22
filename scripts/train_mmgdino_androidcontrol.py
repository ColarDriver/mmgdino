#!/usr/bin/env python3
"""
End-to-end launcher for MM-GDINO AndroidControl fine-tuning.

Pipeline:
1) convert AndroidControl jsonl -> ODVG jsonl (with tokens_positive)
2) generate MMDetection config from checkpoint meta cfg
3) launch distributed training via MMDetection tools/train.py
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd, cwd=None, env=None):
    print("[RUN]", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _resolve(path_str: str) -> str:
    return str(Path(path_str).expanduser().resolve())


def _resolve_executable(exe: str) -> str:
    p = Path(exe).expanduser()
    # Treat values containing path separators as file paths.
    if p.is_absolute() or "/" in exe or "\\" in exe:
        return str(p.resolve())
    found = shutil.which(exe)
    if found:
        return found
    raise FileNotFoundError(f"Executable not found in PATH: {exe}")


def _infer_gpus_from_visible(default: int = 1) -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return default
    devs = [x.strip() for x in visible.split(",") if x.strip()]
    return len(devs) if devs else default


def _prepare_safe_load_from(checkpoint_path: str, tmp_data_dir: Path) -> str:
    """Create a weights_only-compatible checkpoint if needed.

    PyTorch 2.6+ defaults `torch.load(..., weights_only=True)`. Some mmengine
    checkpoints contain non-tensor objects (e.g. HistoryBuffer), which fail to
    load under that mode. For `load_from`, we only need model weights.
    """
    import torch

    checkpoint_path = _resolve(checkpoint_path)
    try:
        # Use default behavior to test compatibility with mmengine's loader.
        torch.load(checkpoint_path, map_location="cpu")
        return checkpoint_path
    except Exception as exc:  # noqa: BLE001
        if "Weights only load failed" not in str(exc):
            raise

    print(f"[INFO] checkpoint is not weights_only-compatible, sanitizing: {checkpoint_path}")
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        state_dict = raw["state_dict"]
    elif isinstance(raw, dict):
        tensor_only = True
        for v in raw.values():
            if not torch.is_tensor(v):
                tensor_only = False
                break
        if not tensor_only:
            raise RuntimeError(
                f"Unsupported checkpoint structure for sanitization: {checkpoint_path}"
            )
        state_dict = raw
    else:
        raise RuntimeError(f"Unsupported checkpoint type for sanitization: {type(raw)}")

    safe_dir = tmp_data_dir / "checkpoints"
    safe_dir.mkdir(parents=True, exist_ok=True)
    safe_path = safe_dir / f"{Path(checkpoint_path).stem}.state_dict_only.pth"
    torch.save({"state_dict": state_dict}, str(safe_path))

    # Verify saved checkpoint is loadable in default weights-only mode.
    torch.load(str(safe_path), map_location="cpu")
    print(f"[INFO] wrote safe load_from checkpoint: {safe_path}")
    return str(safe_path)


def parse_args():
    default_root = Path(__file__).resolve().parents[1]
    default_tmp = default_root / "data" / "mmgdino_data"
    default_data = default_root / "data"
    default_gdino = default_data / "gdino"

    parser = argparse.ArgumentParser(description="Train MM-GDINO on AndroidControl.")
    parser.add_argument("--python-bin", default=os.environ.get("PYTHON_BIN", sys.executable))
    parser.add_argument("--repo-root", default=os.environ.get("REPO_ROOT", str(default_root)))
    parser.add_argument("--mmdet-root", default=os.environ.get("MMDET_ROOT", str(default_root / "mmdetection")))

    parser.add_argument("--train-jsonl", default=os.environ.get("TRAIN_JSONL", str(default_gdino / "androidcontrol_train.jsonl")))
    parser.add_argument("--val-jsonl", default=os.environ.get("VAL_JSONL", str(default_gdino / "androidcontrol_val.jsonl")))
    parser.add_argument("--img-root", default=os.environ.get("IMG_ROOT", str(default_data / "AndroidControl" / "tfrecord" / "images")))
    parser.add_argument("--checkpoint", default=os.environ.get("MMGDINO_CKPT", str(default_root / "resources" / "grounding_dino_swin-l_pretrain_all-56d69e78.pth")))
    parser.add_argument(
        "--text-model-name",
        default=os.environ.get("TEXT_MODEL_NAME", str(default_root / "resources" / "bert-base-uncased")),
    )

    parser.add_argument("--tmp-data-dir", default=os.environ.get("TMP_DATA_DIR", str(default_tmp)))
    parser.add_argument("--train-jsonl-mm", default=os.environ.get("TRAIN_JSONL_MM", str(default_gdino / "androidcontrol_train_mmgdino_vg.jsonl")))
    parser.add_argument("--val-jsonl-mm", default=os.environ.get("VAL_JSONL_MM", str(default_gdino / "androidcontrol_val_mmgdino_vg.jsonl")))
    parser.add_argument("--cfg-out", default=os.environ.get("MMDET_CFG_OUT", ""))

    parser.add_argument("--work-dir", default=os.environ.get("WORK_DIR", str(default_root / "outputs" / "mmgdino_androidcontrol_swinl")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", "1")))
    parser.add_argument("--grad-accum-steps", type=int, default=int(os.environ.get("GRAD_ACCUM_STEPS", "1")))
    parser.add_argument("--amp", type=int, default=int(os.environ.get("ENABLE_AMP", "1")))
    parser.add_argument("--num-workers", type=int, default=int(os.environ.get("NUM_WORKERS", "4")))
    parser.add_argument("--max-iters", type=int, default=int(os.environ.get("MAX_ITERS", "20000")))
    parser.add_argument("--save-interval", type=int, default=int(os.environ.get("SAVE_INTERVAL", "500")))
    parser.add_argument("--log-interval", type=int, default=int(os.environ.get("LOG_INTERVAL", "50")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("LR", "5e-5")))
    parser.add_argument("--backbone-lr-mult", type=float, default=float(os.environ.get("BACKBONE_LR_MULT", "0.1")))
    parser.add_argument("--language-lr-mult", type=float, default=float(os.environ.get("LANGUAGE_LR_MULT", "0.1")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "42")))
    parser.add_argument("--encoder-num-cp", type=int, default=int(os.environ.get("ENCODER_NUM_CP", "0")))
    parser.add_argument("--backbone-with-cp", type=int, default=int(os.environ.get("BACKBONE_WITH_CP", "1")))

    parser.add_argument(
        "--gpus",
        type=int,
        default=int(os.environ.get("GPUS", str(_infer_gpus_from_visible(default=1)))),
    )
    parser.add_argument("--nnodes", type=int, default=int(os.environ.get("NNODES", "1")))
    parser.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", "0")))
    parser.add_argument("--master-addr", default=os.environ.get("MASTER_ADDR", "127.0.0.1"))
    parser.add_argument("--master-port", default=os.environ.get("MASTER_PORT", "29600"))

    parser.add_argument("--no-train", action="store_true", help="Only prepare jsonl and config, do not launch training.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gpus <= 0:
        raise ValueError(f"--gpus must be >= 1, got {args.gpus}")
    if args.grad_accum_steps <= 0:
        raise ValueError(f"--grad-accum-steps must be >= 1, got {args.grad_accum_steps}")
    if args.encoder_num_cp > 0:
        try:
            from fairscale.nn.checkpoint import checkpoint_wrapper  # noqa: F401
        except Exception:  # noqa: BLE001
            print(
                "[WARN] ENCODER_NUM_CP > 0 requires fairscale, but fairscale is not available. "
                "Falling back to ENCODER_NUM_CP=0."
            )
            args.encoder_num_cp = 0

    script_dir = Path(__file__).resolve().parent
    repo_root = Path(_resolve(args.repo_root))
    mmdet_root = Path(_resolve(args.mmdet_root))

    if not mmdet_root.joinpath("tools", "train.py").is_file():
        raise FileNotFoundError(f"MMDetection not found: {mmdet_root}/tools/train.py")

    tmp_data_dir = Path(_resolve(args.tmp_data_dir))
    tmp_data_dir.mkdir(parents=True, exist_ok=True)
    Path(_resolve(args.work_dir)).mkdir(parents=True, exist_ok=True)

    train_jsonl_mm = Path(_resolve(args.train_jsonl_mm)) if args.train_jsonl_mm else tmp_data_dir / "androidcontrol_train_mmgdino_vg.jsonl"
    val_jsonl_mm = Path(_resolve(args.val_jsonl_mm)) if args.val_jsonl_mm else tmp_data_dir / "androidcontrol_val_mmgdino_vg.jsonl"
    cfg_out = Path(_resolve(args.cfg_out)) if args.cfg_out else tmp_data_dir / "mmgdino_androidcontrol_swinl_finetune.py"

    python_bin = _resolve_executable(args.python_bin)
    safe_load_from = _prepare_safe_load_from(args.checkpoint, tmp_data_dir)

    # 1) convert jsonl
    _run(
        [
            python_bin,
            str(script_dir / "convert_androidcontrol_to_mmgdino_vg.py"),
            "--src",
            _resolve(args.train_jsonl),
            "--dst",
            str(train_jsonl_mm),
        ]
    )
    _run(
        [
            python_bin,
            str(script_dir / "convert_androidcontrol_to_mmgdino_vg.py"),
            "--src",
            _resolve(args.val_jsonl),
            "--dst",
            str(val_jsonl_mm),
        ]
    )

    # 2) generate config
    _run(
        [
            python_bin,
            str(script_dir / "gen_mmgdino_androidcontrol_config.py"),
            "--checkpoint",
            _resolve(args.checkpoint),
            "--load-from",
            safe_load_from,
            "--out",
            str(cfg_out),
            "--train-ann",
            str(train_jsonl_mm),
            "--img-root",
            _resolve(args.img_root),
            "--work-dir",
            _resolve(args.work_dir),
            "--text-model-name",
            args.text_model_name,
            "--batch-size",
            str(args.batch_size),
            "--grad-accum-steps",
            str(args.grad_accum_steps),
            "--amp",
            str(args.amp),
            "--num-workers",
            str(args.num_workers),
            "--max-iters",
            str(args.max_iters),
            "--save-interval",
            str(args.save_interval),
            "--log-interval",
            str(args.log_interval),
            "--lr",
            str(args.lr),
            "--backbone-lr-mult",
            str(args.backbone_lr_mult),
            "--language-lr-mult",
            str(args.language_lr_mult),
            "--seed",
            str(args.seed),
            "--encoder-num-cp",
            str(args.encoder_num_cp),
            "--backbone-with-cp",
            str(args.backbone_with_cp),
        ]
    )

    if args.no_train:
        print("[INFO] no-train mode, finished data/config preparation.")
        return

    # 3) launch distributed training
    run_env = os.environ.copy()
    run_env["PYTHONPATH"] = f"{mmdet_root}:{run_env.get('PYTHONPATH', '')}".rstrip(":")

    _run(
        [
            python_bin,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            str(args.gpus),
            "--nnodes",
            str(args.nnodes),
            "--node_rank",
            str(args.node_rank),
            "--master_addr",
            args.master_addr,
            "--master_port",
            args.master_port,
            "tools/train.py",
            str(cfg_out),
            "--launcher",
            "pytorch",
            "--work-dir",
            _resolve(args.work_dir),
        ],
        cwd=str(mmdet_root),
        env=run_env,
    )


if __name__ == "__main__":
    main()
