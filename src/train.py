"""Train the FastFER model."""

import argparse
import os

import torch
import torch.nn as nn
from tqdm import tqdm

from src.data import get_dataloaders
from src.model import FastFER, benchmark_inference_latency, count_parameters


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data/split")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    return p.parse_args()


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(1, total)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    train_loader, val_loader, classes = get_dataloaders(
        args.data_dir, image_size=args.image_size, batch_size=args.batch_size
    )
    print(f"Classes: {classes}")

    model = FastFER(num_classes=len(classes)).to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    ms, fps = benchmark_inference_latency(model, image_size=args.image_size)
    print(f"Inference latency (untrained, but same architecture): "
          f"{ms:.2f}ms/frame ({fps:.1f} FPS)")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch + 1}: mean loss {epoch_loss / max(1, len(train_loader)):.4f}, "
              f"val accuracy {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(),
                       os.path.join(args.checkpoint_dir, "best_model.pth"))
            print(f"Saved new best model (val accuracy={best_acc:.4f})")

    print(f"Training complete. Best validation accuracy: {best_acc:.4f}")
    return best_acc


if __name__ == "__main__":
    train(parse_args())
