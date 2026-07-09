"""CLI: evaluate a trained FastFER model's real-time performance (latency)
and robustness under simulated robot-deployment conditions.
"""

import argparse

import torch

from src.data import get_dataloaders
from src.model import FastFER, benchmark_inference_latency, count_parameters
from src.robustness import run_robustness_audit


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    p.add_argument("--data-dir", type=str, default="data/split")
    p.add_argument("--image-size", type=int, default=96)
    return p.parse_args()


def main():
    args = parse_args()

    _, val_loader, classes = get_dataloaders(args.data_dir, image_size=args.image_size)
    model = FastFER(num_classes=len(classes))
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))

    print(f"Model: {count_parameters(model):,} parameters")
    ms, fps = benchmark_inference_latency(model, image_size=args.image_size)
    print(f"Real-time inference: {ms:.2f}ms/frame ({fps:.1f} FPS)")
    print(f"  -> {'suitable' if fps > 15 else 'NOT suitable'} for real-time HRI "
          f"(15+ FPS threshold for perceived real-time response)")

    print("\nRobustness audit (simulated robot deployment conditions):")
    results = run_robustness_audit(model, val_loader)
    for r in results:
        print(f"  {r.condition:20s} accuracy={r.accuracy:.1%}  "
              f"drop={r.accuracy_drop_from_clean:+.1%}")


if __name__ == "__main__":
    main()
