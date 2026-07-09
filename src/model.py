"""A small CNN for real-time facial expression recognition, sized to be
fast enough for on-robot inference (this is a real constraint for
human-robot interaction — a model that takes 500ms per frame is useless
for a robot reacting to a person's expression in real time)."""

import time

import torch
import torch.nn as nn


class FastFER(nn.Module):
    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def benchmark_inference_latency(model, image_size=96, n_trials=100, device="cpu"):
    """Measures real single-frame inference latency — the number that
    actually determines whether a model is usable for real-time HRI, not
    just throughput on a big batch."""
    model.eval()
    dummy = torch.randn(1, 1, image_size, image_size).to(device)

    with torch.no_grad():
        for _ in range(10):  # warmup
            model(dummy)

        start = time.perf_counter()
        for _ in range(n_trials):
            model(dummy)
        elapsed = time.perf_counter() - start

    ms_per_frame = (elapsed / n_trials) * 1000
    fps = 1000 / ms_per_frame
    return ms_per_frame, fps
