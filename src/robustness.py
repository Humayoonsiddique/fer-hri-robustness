"""Robustness audit: measures how much accuracy degrades under conditions
a real robot's camera would encounter -- dim/bright room lighting, motion
blur, sensor noise, partial occlusion (e.g. a hand, or the person turning
slightly away). A model that's 95% accurate on clean, well-lit, front-on
lab photos and collapses to 40% under mild blur is not actually ready for
deployment on a robot moving through a real room -- this makes that gap
visible and measurable rather than assumed away.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class RobustnessResult:
    condition: str
    accuracy: float
    accuracy_drop_from_clean: float


def apply_brightness(images: torch.Tensor, factor: float) -> torch.Tensor:
    """factor > 1 brightens, < 1 dims -- simulates over/under-lit rooms."""
    return torch.clamp(images * factor, -1, 1)


def apply_gaussian_noise(images: torch.Tensor, std: float) -> torch.Tensor:
    """Simulates sensor noise, e.g. a cheap or low-light-struggling camera."""
    noise = torch.randn_like(images) * std
    return torch.clamp(images + noise, -1, 1)


def apply_blur(images: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    """Simulates motion blur from robot or person movement, via a simple
    average-pooling blur (fast, dependency-free approximation)."""
    padding = kernel_size // 2
    return F.avg_pool2d(images, kernel_size, stride=1, padding=padding)


def apply_occlusion(images: torch.Tensor, fraction: float = 0.25) -> torch.Tensor:
    """Zeros out a random square patch -- simulates partial occlusion
    (a hand, hair, the person turning away, another object in frame)."""
    occluded = images.clone()
    _, _, H, W = images.shape
    patch_h, patch_w = int(H * fraction), int(W * fraction)
    top = torch.randint(0, H - patch_h + 1, (1,)).item()
    left = torch.randint(0, W - patch_w + 1, (1,)).item()
    occluded[:, :, top:top + patch_h, left:left + patch_w] = 0
    return occluded


CONDITIONS = {
    "clean": lambda x: x,
    "dim_lighting": lambda x: apply_brightness(x, 0.5),
    "bright_lighting": lambda x: apply_brightness(x, 1.6),
    "sensor_noise": lambda x: apply_gaussian_noise(x, 0.15),
    "motion_blur": lambda x: apply_blur(x, kernel_size=5),
    "partial_occlusion": lambda x: apply_occlusion(x, fraction=0.3),
}


def evaluate_accuracy(model, loader, transform_fn, device="cpu") -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            perturbed = transform_fn(images)
            logits = model(perturbed)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(1, total)


def run_robustness_audit(model, val_loader, device="cpu") -> list[RobustnessResult]:
    results = []
    clean_acc = evaluate_accuracy(model, val_loader, CONDITIONS["clean"], device)

    for condition, transform_fn in CONDITIONS.items():
        acc = clean_acc if condition == "clean" else evaluate_accuracy(
            model, val_loader, transform_fn, device
        )
        results.append(RobustnessResult(
            condition=condition,
            accuracy=round(acc, 4),
            accuracy_drop_from_clean=round(clean_acc - acc, 4),
        ))
    return results
