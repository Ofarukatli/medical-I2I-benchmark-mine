import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from t1t2converter.datasets import PairedSideBySidePNGsDataset
from t1t2converter.flow_model import PairedFlowUNet
from t1t2converter.flow_utils import (
    flow_matching_batch,
    generate_flow,
    image_metrics,
    load_lpips,
    lpips_batch,
    make_generator,
    resolve_device,
    save_grayscale,
    save_triptych,
    seed_worker,
    set_seed,
    summarize_metric_rows,
    write_rows_csv,
    write_summary_csv,
)


DEFAULT_DATASET_ROOT = "/auto/data2/odalmaz/Datasets/IXI"
DEFAULT_OUTPUT_DIR = "outputs/flow_matching"
DEFAULT_CHECKPOINT_DIR = "checkpoints/flow_matching"
MODEL_NAME = PairedFlowUNet.model_name


def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in ("-", "_") else "-" for char in value)


def _build_experiment_name(args: argparse.Namespace) -> str:
    if args.experiment_name:
        return _safe_name(args.experiment_name)
    return _safe_name(f"{MODEL_NAME}_{args.task_name}_{args.start_mode}_{_now_stamp()}")


def _serializable_args(args: argparse.Namespace) -> dict:
    return {
        key: value
        for key, value in vars(args).items()
        if key != "func" and isinstance(value, (str, int, float, bool, type(None)))
    }


def _dataset(args: argparse.Namespace, split: str, augment: bool = False) -> PairedSideBySidePNGsDataset:
    return PairedSideBySidePNGsDataset(
        dataset_root=args.dataset_root,
        task_name=args.task_name,
        split=split,
        image_size=args.image_size,
        augment=augment,
    )


def _loader(
    dataset: PairedSideBySidePNGsDataset,
    args: argparse.Namespace,
    shuffle: bool,
    seed_offset: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        worker_init_fn=seed_worker,
        generator=make_generator(args.seed + seed_offset),
    )


def _build_model(args: argparse.Namespace, checkpoint: dict | None = None) -> PairedFlowUNet:
    config = {
        "image_channels": 1,
        "base_channels": args.base_channels,
        "time_dim": args.time_dim,
    }
    if checkpoint and "model_config" in checkpoint:
        config.update(checkpoint["model_config"])
    return PairedFlowUNet(**config)


def _checkpoint_payload(
    args: argparse.Namespace,
    model: PairedFlowUNet,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    best_val_loss: float,
    train_loss: float,
    val_loss: float,
) -> dict:
    return {
        "epoch": epoch,
        "model_name": MODEL_NAME,
        "model_config": model.config(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "best_val_loss": best_val_loss,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "task_name": args.task_name,
        "dataset_root": args.dataset_root,
        "image_size": args.image_size,
        "start_mode": args.start_mode,
        "generation_steps": args.generation_steps,
        "args": _serializable_args(args),
    }


def _load_checkpoint(path: str | Path, device: torch.device) -> dict:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=device)


def _train_one_epoch(
    model: PairedFlowUNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    start_mode: str,
    use_amp: bool,
) -> float:
    model.train()
    losses = []
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    progress = tqdm(loader, desc="train", leave=False)
    for batch in progress:
        source = batch["source"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            prediction, velocity = flow_matching_batch(model, source, target, start_mode=start_mode)
            loss = criterion(prediction, velocity)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        losses.append(float(loss.item()))
        progress.set_postfix(loss=f"{losses[-1]:.4f}")

    if not losses:
        raise RuntimeError("Training loader produced no batches.")
    return float(sum(losses) / len(losses))


@torch.no_grad()
def _validation_loss(
    model: PairedFlowUNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    start_mode: str,
) -> float:
    model.eval()
    losses = []
    for batch in tqdm(loader, desc="val-loss", leave=False):
        source = batch["source"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        prediction, velocity = flow_matching_batch(model, source, target, start_mode=start_mode)
        losses.append(float(criterion(prediction, velocity).item()))
    if not losses:
        raise RuntimeError("Validation loader produced no batches.")
    return float(sum(losses) / len(losses))


@torch.no_grad()
def _save_validation_preview(
    model: PairedFlowUNet,
    loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    epoch: int,
    generation_steps: int,
    start_mode: str,
) -> None:
    sample = next(iter(loader))
    source = sample["source"][:1].to(device)
    target = sample["target"][:1].to(device)
    prediction = generate_flow(model, source, steps=generation_steps, start_mode=start_mode)
    filename = Path(sample["filename"][0]).stem
    save_triptych(
        source[0],
        target[0],
        prediction[0],
        output_dir / "validation_previews" / f"epoch_{epoch:04d}_{filename}.png",
    )


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = resolve_device(args.device)
    use_amp = args.amp and device.type == "cuda"

    experiment_name = _build_experiment_name(args)
    run_output_dir = Path(args.output_dir) / MODEL_NAME / args.task_name / experiment_name
    run_checkpoint_dir = Path(args.checkpoint_dir) / MODEL_NAME / args.task_name / experiment_name
    run_output_dir.mkdir(parents=True, exist_ok=True)
    run_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    with (run_output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            _serializable_args(args) | {"experiment_name": experiment_name, "model_name": MODEL_NAME},
            handle,
            indent=2,
        )

    train_dataset = _dataset(args, "train", augment=args.augment)
    val_dataset = _dataset(args, "val", augment=False)
    train_loader = _loader(train_dataset, args, shuffle=True, seed_offset=0)
    val_loader = _loader(val_dataset, args, shuffle=False, seed_offset=1)

    model = _build_model(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
        eta_min=args.lr_min,
    )

    start_epoch = 1
    best_val_loss = float("inf")
    if args.resume:
        checkpoint = _load_checkpoint(args.resume, device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_val_loss = float(checkpoint.get("best_val_loss", best_val_loss))

    history = []
    print(f"Using device: {device}")
    print(f"Training {MODEL_NAME} on task {args.task_name}: {len(train_dataset)} train, {len(val_dataset)} val")
    started = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.time()
        train_loss = _train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            start_mode=args.start_mode,
            use_amp=use_amp,
        )
        val_loss = _validation_loss(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            start_mode=args.start_mode,
        )
        scheduler.step()

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.time() - epoch_started,
        }
        history.append(row)
        write_rows_csv(run_output_dir / "training_history.csv", history)

        payload = _checkpoint_payload(
            args=args,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_loss=best_val_loss,
            train_loss=train_loss,
            val_loss=val_loss,
        )
        torch.save(payload, run_checkpoint_dir / f"checkpoint_{experiment_name}_last.pth")
        if is_best:
            torch.save(payload, run_checkpoint_dir / f"checkpoint_{experiment_name}_best.pth")
        if args.save_every > 0 and epoch % args.save_every == 0:
            torch.save(payload, run_checkpoint_dir / f"checkpoint_{experiment_name}_epoch_{epoch:04d}.pth")
        if is_best or epoch == 1 or epoch == args.epochs:
            _save_validation_preview(
                model=model,
                loader=val_loader,
                device=device,
                output_dir=run_output_dir,
                epoch=epoch,
                generation_steps=args.generation_steps,
                start_mode=args.start_mode,
            )

        print(
            f"epoch {epoch:04d}/{args.epochs:04d} "
            f"train_loss={train_loss:.6f} val_loss={val_loss:.6f} best={best_val_loss:.6f}"
        )

    elapsed = time.time() - started
    print(f"Training complete in {elapsed / 60.0:.1f} minutes.")
    print(f"Best checkpoint: {run_checkpoint_dir / f'checkpoint_{experiment_name}_best.pth'}")
    print(f"Outputs: {run_output_dir}")


@torch.no_grad()
def evaluate(args: argparse.Namespace, command_name: str) -> None:
    set_seed(args.seed)
    device = resolve_device(args.device)
    checkpoint = _load_checkpoint(args.checkpoint_path, device)
    model = _build_model(args, checkpoint=checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    checkpoint_start_mode = checkpoint.get("start_mode")
    start_mode = args.start_mode or checkpoint_start_mode or "source"

    dataset = _dataset(args, args.split, augment=False)
    loader = _loader(dataset, args, shuffle=False, seed_offset=2)

    checkpoint_id = _safe_name(Path(args.checkpoint_path).stem)
    experiment_name = _safe_name(args.experiment_name or checkpoint_id)
    output_dir = Path(args.output_dir) / MODEL_NAME / args.task_name / args.split / experiment_name
    prediction_dir = output_dir / "prediction"
    source_dir = output_dir / "source"
    target_dir = output_dir / "target"
    triptych_dir = output_dir / "triptych"
    tensor_dir = output_dir / "tensors"
    for directory in (prediction_dir, source_dir, target_dir, triptych_dir, tensor_dir):
        directory.mkdir(parents=True, exist_ok=True)

    lpips_model = load_lpips(device) if args.lpips else None
    metric_rows = []
    print(f"Running {command_name} on {len(dataset)} samples from {args.task_name}/{args.split}")

    for batch_index, batch in enumerate(tqdm(loader, desc=command_name)):
        source = batch["source"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        prediction = generate_flow(model, source, steps=args.generation_steps, start_mode=start_mode)
        lpips_values = lpips_batch(lpips_model, prediction, target) if lpips_model else None

        for item_index, filename in enumerate(batch["filename"]):
            stem = Path(filename).stem
            pred_i = prediction[item_index].cpu()
            source_i = source[item_index].cpu()
            target_i = target[item_index].cpu()

            save_grayscale(pred_i, prediction_dir / f"{stem}.png")
            if args.save_inputs:
                save_grayscale(source_i, source_dir / f"{stem}.png")
                save_grayscale(target_i, target_dir / f"{stem}.png")
            save_triptych(source_i, target_i, pred_i, triptych_dir / f"{stem}.png")
            torch.save(
                {
                    "filename": filename,
                    "task_name": args.task_name,
                    "split": args.split,
                    "source": source_i,
                    "target": target_i,
                    "prediction": pred_i,
                    "checkpoint_path": str(args.checkpoint_path),
                    "start_mode": start_mode,
                },
                tensor_dir / f"{stem}.pt",
            )

            row = {
                "filename": filename,
                "task_name": args.task_name,
                "split": args.split,
                **image_metrics(pred_i, target_i),
            }
            if lpips_values is not None:
                row["lpips"] = lpips_values[item_index]
            metric_rows.append(row)

        if args.max_batches is not None and batch_index + 1 >= args.max_batches:
            break

    summary = summarize_metric_rows(metric_rows)
    write_rows_csv(output_dir / "metrics_per_image.csv", metric_rows)
    write_summary_csv(output_dir / "metrics_summary.csv", summary)

    print("Metric summary:")
    for key, value in summary.items():
        print(f"  {key}: {value:.6f}" if isinstance(value, float) else f"  {key}: {value}")
    print(f"Saved predictions and metrics to: {output_dir}")


def add_common_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT, help="Root containing task folders.")
    parser.add_argument("--task-name", default="PD_T2", help="Task folder name, for example PD_T2 or T1_T2.")
    parser.add_argument("--image-size", type=int, default=256, help="Source/target image size after splitting.")
    parser.add_argument("--batch-size", "--batchsize", dest="batch_size", type=int, default=6, help="Batch size.")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, cuda:0, or cpu.")
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)


def add_common_model_args(parser: argparse.ArgumentParser, default_start_mode: str | None = "source") -> None:
    parser.add_argument("--base-channels", type=int, default=64, help="Base U-Net channel count.")
    parser.add_argument("--time-dim", type=int, default=256, help="Time embedding dimension.")
    parser.add_argument(
        "--start-mode",
        choices=["source", "noise"],
        default=default_start_mode,
        help="Flow start point. Use source for paired one-to-one translation; noise for conditional generation.",
    )
    parser.add_argument("--generation-steps", type=int, default=100, help="Euler steps used for image generation.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Flow matching for paired side-by-side grayscale medical image translation."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the paired flow model.")
    add_common_dataset_args(train_parser)
    add_common_model_args(train_parser)
    train_parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    train_parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    train_parser.add_argument("--experiment-name", default=None)
    train_parser.add_argument("--lr", type=float, default=3e-4)
    train_parser.add_argument("--lr-min", type=float, default=1e-6)
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--epochs", type=int, default=300)
    train_parser.add_argument("--save-every", type=int, default=10)
    train_parser.add_argument("--resume", default=None, help="Optional checkpoint to resume training.")
    train_parser.add_argument("--augment", action="store_true", help="Apply paired horizontal flips during training.")
    train_parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    train_parser.set_defaults(func=train)

    validate_parser = subparsers.add_parser("validate", help="Evaluate a checkpoint on a split, usually val.")
    add_common_dataset_args(validate_parser)
    add_common_model_args(validate_parser, default_start_mode=None)
    validate_parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    validate_parser.add_argument("--checkpoint-path", required=True)
    validate_parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    validate_parser.add_argument("--experiment-name", default=None)
    validate_parser.add_argument("--save-inputs", action=argparse.BooleanOptionalAction, default=True)
    validate_parser.add_argument("--lpips", action="store_true", help="Also compute LPIPS if the optional package is installed.")
    validate_parser.add_argument("--max-batches", type=int, default=None)
    validate_parser.set_defaults(func=lambda args: evaluate(args, "validate"))

    infer_parser = subparsers.add_parser("infer", help="Run checkpoint inference on a split, usually test.")
    add_common_dataset_args(infer_parser)
    add_common_model_args(infer_parser, default_start_mode=None)
    infer_parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    infer_parser.add_argument("--checkpoint-path", required=True)
    infer_parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    infer_parser.add_argument("--experiment-name", default=None)
    infer_parser.add_argument("--save-inputs", action=argparse.BooleanOptionalAction, default=True)
    infer_parser.add_argument("--lpips", action="store_true", help="Also compute LPIPS if the optional package is installed.")
    infer_parser.add_argument("--max-batches", type=int, default=None)
    infer_parser.set_defaults(func=lambda args: evaluate(args, "infer"))

    return parser


def main(argv: list[str] | None = None, default_command: str | None = None) -> None:
    parser = build_parser()
    args_list = list(argv) if argv is not None else None
    if default_command:
        known_commands = {"train", "validate", "infer"}
        if args_list is None:
            import sys

            args_list = sys.argv[1:]
        if not args_list or args_list[0] not in known_commands:
            args_list = [default_command, *args_list]

    args = parser.parse_args(args_list)
    args.func(args)


if __name__ == "__main__":
    main()
