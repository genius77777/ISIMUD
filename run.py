import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from models.isimud import ISIMUD


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _parse_args(parser):
    parser.add_argument("mode", choices=["train", "evaluate"])
    parser.add_argument("--backbone", help="Override the SDAR model ID or local path")
    parser.add_argument(
        "--data", type=Path, default=Path("datasets"), help="Dataset root (default: datasets)"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("save"), help="Output directory (default: save)"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Resume training or evaluate this checkpoint"
    )
    parser.add_argument("--cttp", type=Path, help="Evaluator directory for CTTP and J-FTSD")
    parser.add_argument("--batch-size", type=int, help="Override per-device batch size")
    args = parser.parse_args()
    if args.mode == "evaluate" and not args.checkpoint:
        parser.error("evaluation requires --checkpoint")
    if args.mode == "train" and args.cttp:
        parser.error("--cttp is for evaluation only")
    return args


def _load_configs(args, parser):
    folder = Path(__file__).parent / "configs"
    config = yaml.safe_load((folder / f"{args.mode}.yaml").read_text())
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if config["batch_size"] < 1 or not config["datasets"]:
        parser.error("Set a positive batch size and at least one dataset")
    if args.mode == "evaluate" and not config["seeds"]:
        parser.error("Set at least one seed in configs/evaluate.yaml")
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    _check_input_files(args, config["datasets"], parser)
    model_config = yaml.safe_load((folder / "model.yaml").read_text())
    args.pad_length = model_config["pad_length"]
    if args.backbone is not None:
        model_config["backbone"] = args.backbone
    if args.cttp:
        _check_cttp(args.cttp, args.pad_length, parser)
    return config, model_config


def _check_input_files(args, datasets, parser):
    split = "train" if args.mode == "train" else "test"
    required = [
        args.data / name / filename
        for name in datasets
        for filename in ("all_ts.npy", f"{split}_ts_id.npy", f"{split}_captions.npy")
    ]
    if args.cttp:
        required.extend(
            args.cttp / filename
            for filename in (
                "model_configs.yaml",
                "clip_model_best.pth",
                "jftsd_mean.npy",
                "jftsd_cov.npy",
            )
        )
    for path in required:
        if not path.is_file():
            parser.error(f"Missing file: {path}. See README.md for the expected file layout.")


def _check_cttp(folder, pad_length, parser):
    evaluator = yaml.safe_load((folder / "model_configs.yaml").read_text())
    text_path = Path(evaluator["text"]["pretrain_model_path"])
    if not (text_path / "config.json").is_file():
        parser.error(f"LongCLIP not found at {text_path}. See README.md for setup.")
    if evaluator["ts"]["seq_len"] != pad_length:
        parser.error("CTTP ts.seq_len must match pad_length in configs/model.yaml")


def _setup_device(args, parser):
    args.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU with BF16 support is required")
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    available = torch.cuda.device_count()
    if local_size > available:
        parser.error(
            f"Requested {local_size} GPUs but only {available} visible. "
            f"Set GPUS={available} when running the shell script."
        )
    torch.cuda.set_device(args.local_rank)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("The selected CUDA GPU does not support native BF16")
    if world_size > 1:
        dist.init_process_group("nccl")
    return rank, world_size


def _load_checkpoint(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate ISIMUD")
    args = _parse_args(parser)
    config, model_config = _load_configs(args, parser)
    rank, world_size = _setup_device(args, parser)
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        seed_all(config["seed"] if args.mode == "train" else config["seeds"][0])
        model_config["device"] = f"cuda:{args.local_rank}"
        model = ISIMUD(model_config)
        checkpoint = _load_checkpoint(model, args.checkpoint) if args.checkpoint else None

        if args.mode == "train":
            from train.trainer import train

            train(model, config, args, rank, world_size, checkpoint)
        else:
            from evaluation.evaluator import evaluate

            del checkpoint
            evaluate(model.eval(), config, args, rank, world_size, seed_all)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
