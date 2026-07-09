"""Tests for the model architecture, latency benchmarking, and robustness
perturbation functions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.model import FastFER, benchmark_inference_latency, count_parameters
from src.robustness import (
    apply_blur, apply_brightness, apply_gaussian_noise, apply_occlusion,
    CONDITIONS,
)


def test_model_output_shape():
    model = FastFER(num_classes=6)
    images = torch.randn(4, 1, 96, 96)
    logits = model(images)
    assert logits.shape == (4, 6)


def test_model_is_small_enough_for_realtime():
    model = FastFER(num_classes=6)
    n_params = count_parameters(model)
    assert n_params < 500_000, "model should be small enough for on-device/real-time use"


def test_inference_latency_is_fast():
    model = FastFER(num_classes=6)
    ms, fps = benchmark_inference_latency(model, image_size=96, n_trials=20)
    assert ms > 0
    assert fps > 15, "should be fast enough for perceived real-time HRI response"


def test_brightness_perturbation_changes_values_and_stays_in_range():
    images = torch.rand(2, 1, 32, 32) * 2 - 1  # simulate normalized [-1, 1] range
    dimmed = apply_brightness(images, 0.5)
    brightened = apply_brightness(images, 1.6)
    assert dimmed.min() >= -1 and dimmed.max() <= 1
    assert brightened.min() >= -1 and brightened.max() <= 1
    assert not torch.allclose(dimmed, images)
    assert not torch.allclose(brightened, images)


def test_noise_perturbation_adds_variance():
    images = torch.zeros(2, 1, 32, 32)
    noisy = apply_gaussian_noise(images, std=0.15)
    assert noisy.std() > 0  # zeros + noise should no longer be all-zero


def test_blur_reduces_local_variance():
    # A checkerboard-like sharp pattern should have its local variance
    # reduced by blurring -- a real, checkable property of blur, not just
    # "the function ran without crashing."
    sharp = torch.zeros(1, 1, 16, 16)
    sharp[:, :, ::2, ::2] = 1.0  # alternating pattern
    blurred = apply_blur(sharp, kernel_size=3)
    assert blurred.var() < sharp.var()


def test_occlusion_zeros_out_a_region():
    images = torch.ones(2, 1, 32, 32)
    occluded = apply_occlusion(images, fraction=0.3)
    assert (occluded == 0).any(), "occlusion should zero out part of the image"
    assert (occluded == 1).any(), "occlusion should leave most of the image unchanged"


def test_all_conditions_are_registered():
    assert "clean" in CONDITIONS
    assert len(CONDITIONS) >= 5  # clean + at least 4 perturbation types


if __name__ == "__main__":
    test_model_output_shape()
    test_model_is_small_enough_for_realtime()
    test_inference_latency_is_fast()
    test_brightness_perturbation_changes_values_and_stays_in_range()
    test_noise_perturbation_adds_variance()
    test_blur_reduces_local_variance()
    test_occlusion_zeros_out_a_region()
    test_all_conditions_are_registered()
    print("Smoke tests passed.")
