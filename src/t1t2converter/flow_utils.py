import csv
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.nn import functional as F


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    return resolved


def make_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def flow_matching_batch(
    model: torch.nn.Module,
    source: torch.Tensor,
    target: torch.Tensor,
    start_mode: str = "source",
) -> tuple[torch.Tensor, torch.Tensor]:
    if start_mode == "source":
        x_0 = source
    elif start_mode == "noise":
        x_0 = torch.randn_like(target)
    else:
        raise ValueError(f"Unsupported start_mode {start_mode!r}; expected 'source' or 'noise'.")

    batch_size = source.shape[0]
    t = torch.rand(batch_size, device=source.device, dtype=source.dtype)
    t_img = t.view(batch_size, 1, 1, 1)
    x_t = (1.0 - t_img) * x_0 + t_img * target
    velocity = target - x_0
    predicted_velocity = model(x_t, source, t)
    return predicted_velocity, velocity


@torch.no_grad()
def generate_flow(
    model: torch.nn.Module,
    source: torch.Tensor,
    steps: int = 100,
    start_mode: str = "source",
) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be positive.")
    model.eval()

    if start_mode == "source":
        x = source.clone()
    elif start_mode == "noise":
        x = torch.randn_like(source)
    else:
        raise ValueError(f"Unsupported start_mode {start_mode!r}; expected 'source' or 'noise'.")

    batch_size = source.shape[0]
    time_steps = torch.linspace(0.0, 1.0, steps + 1, device=source.device, dtype=source.dtype)
    for index in range(steps):
        t_start = time_steps[index].expand(batch_size)
        delta_t = time_steps[index + 1] - time_steps[index]
        velocity = model(x, source, t_start)
        x = x + delta_t * velocity
    return x


def tensor_to_uint8_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().float().cpu().squeeze().clamp(0.0, 1.0).numpy()
    if array.ndim != 2:
        raise ValueError(f"Expected a single grayscale image, got array shape {array.shape}.")
    array = (array * 255.0).round().astype(np.uint8)
    return Image.fromarray(array, mode="L")


def save_grayscale(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_uint8_image(tensor).save(path)


def save_triptych(source: torch.Tensor, target: torch.Tensor, prediction: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    panels = [
        ("source", tensor_to_uint8_image(source)),
        ("target", tensor_to_uint8_image(target)),
        ("prediction", tensor_to_uint8_image(prediction)),
    ]
    width, height = panels[0][1].size
    label_height = 24
    canvas = Image.new("L", (width * len(panels), height + label_height), color=0)
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(panels):
        x_offset = index * width
        canvas.paste(image, (x_offset, label_height))
        draw.text((x_offset + 6, 6), label, fill=255)
    canvas.save(path)


def image_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = prediction.detach().float().cpu().clamp(0.0, 1.0)
    gt = target.detach().float().cpu().clamp(0.0, 1.0)

    pred_np = pred.squeeze().numpy()
    gt_np = gt.squeeze().numpy()
    mse = F.mse_loss(pred, gt).item()
    mae = F.l1_loss(pred, gt).item()
    psnr = peak_signal_noise_ratio(gt_np, pred_np, data_range=1.0)
    ssim = structural_similarity(gt_np, pred_np, data_range=1.0)
    return {
        "mse": float(mse),
        "mae": float(mae),
        "psnr": float(psnr),
        "ssim": float(ssim),
    }


def summarize_metric_rows(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    rows = list(rows)
    if not rows:
        raise ValueError("Cannot summarize an empty metrics table.")

    numeric_keys = [key for key, value in rows[0].items() if isinstance(value, (float, int))]
    summary = {"num_samples": float(len(rows))}
    for key in numeric_keys:
        values = np.array([float(row[key]) for row in rows], dtype=np.float64)
        summary[f"{key}_mean"] = float(np.mean(values))
        summary[f"{key}_std"] = float(np.std(values))
    return summary


def write_rows_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write to {path}.")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, summary: dict[str, float]) -> None:
    rows = [{"metric": key, "value": value} for key, value in summary.items()]
    write_rows_csv(path, rows)


def load_lpips(device: torch.device):
    try:
        import lpips
    except ImportError as exc:
        raise RuntimeError("LPIPS requested but the optional 'lpips' package is not installed.") from exc

    model = lpips.LPIPS(net="alex").to(device)
    model.eval()
    return model


@torch.no_grad()
def lpips_batch(lpips_model, prediction: torch.Tensor, target: torch.Tensor) -> list[float]:
    pred = prediction.detach().clamp(0.0, 1.0).repeat(1, 3, 1, 1) * 2.0 - 1.0
    gt = target.detach().clamp(0.0, 1.0).repeat(1, 3, 1, 1) * 2.0 - 1.0
    values = lpips_model(pred, gt).flatten()
    return [float(value.item()) for value in values]
