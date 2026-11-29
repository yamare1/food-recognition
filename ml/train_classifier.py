#!/usr/bin/env python3
"""Fine-tune EfficientNet-B0 on Food-101 and export weights for the API.

Uses Food-101's official split: 75,750 training images and 25,250 test images.
A validation set is held out from the training images for checkpoint selection,
and the test set is only scored once, at the end.

    pip install -r ml/requirements.txt
    python ml/train_classifier.py --data-dir data --epochs 8

Runs on a single GPU (a free Colab T4 works). Progress is saved after every epoch;
rerun with --resume to continue after a disconnect.
Writes:
    weights/efficientnet_b0_food101.pth   {"state_dict", "classes", "metrics"}; load it with CLASSIFIER=efficientnet
    weights/metrics.json                  validation history and final test accuracy
"""

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data", help="Food-101 is downloaded here (about 5 GB)")
    p.add_argument("--out-dir", default="weights")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--freeze-epochs", type=int, default=1, help="Train only the new head for this many epochs first")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="Continue from OUT_DIR/last.pt if it exists")
    p.add_argument("--smoke-test", action="store_true", help="Run on tiny random data to check the pipeline")
    return p.parse_args()


def build_transforms():
    train = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    # Must match EfficientNetClassifier in backend/app/services/classifier.py.
    test = transforms.Compose(
        [transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )
    return train, test


def load_data(args):
    train_tf, test_tf = build_transforms()
    if args.smoke_test:
        classes = [f"class_{i}" for i in range(5)]
        train_full = datasets.FakeData(64, (3, 256, 256), len(classes), transform=train_tf)
        train_eval = datasets.FakeData(64, (3, 256, 256), len(classes), transform=test_tf)
        test = datasets.FakeData(16, (3, 256, 256), len(classes), transform=test_tf, random_offset=999)
    else:
        train_full = datasets.Food101(args.data_dir, split="train", transform=train_tf, download=True)
        train_eval = datasets.Food101(args.data_dir, split="train", transform=test_tf)
        test = datasets.Food101(args.data_dir, split="test", transform=test_tf, download=True)
        classes = train_full.classes

    # Same images, different transforms: augment for training, plain for validation.
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(train_full), generator=g).tolist()
    n_val = max(1, int(len(perm) * args.val_fraction))
    train = Subset(train_full, perm[n_val:])
    val = Subset(train_eval, perm[:n_val])

    def loader(ds, shuffle):
        return DataLoader(ds, args.batch_size, shuffle=shuffle, num_workers=args.workers, pin_memory=torch.cuda.is_available())

    return loader(train, True), loader(val, False), loader(test, False), classes


def build_model(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for p in model.features.parameters():
        p.requires_grad = trainable


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    correct1 = correct5 = total = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        top5 = logits.topk(min(5, logits.shape[1]), dim=1).indices
        correct1 += (top5[:, 0] == y).sum().item()
        correct5 += (top5 == y[:, None]).any(dim=1).sum().item()
        total += y.numel()
    return {"loss": loss_sum / total, "top1": correct1 / total, "top5": correct5 / total}


def main():
    args = parse_args()
    if args.smoke_test:
        args.epochs, args.batch_size, args.workers = 2, 16, 0
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, classes = load_data(args)
    model = build_model(len(classes), pretrained=not args.smoke_test).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader)
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    history, best_top1, start_epoch = [], -1.0, 1
    best_path = out_dir / "best_state_dict.pt"
    last_path = out_dir / "last.pt"
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history, best_top1, start_epoch = state["history"], state["best_top1"], state["epoch"] + 1
        print(f"resuming after epoch {state['epoch']} (best val top-1 so far {best_top1:.3f})")

    for epoch in range(start_epoch, args.epochs + 1):
        set_backbone_trainable(model, epoch > args.freeze_epochs)
        model.train()
        start, seen, loss_sum = time.time(), 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * y.numel()
            seen += y.numel()

        val = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, **{f"val_{k}": v for k, v in val.items()}})
        print(
            f"epoch {epoch}/{args.epochs}  train_loss {loss_sum / seen:.3f}  "
            f"val_top1 {val['top1']:.3f}  val_top5 {val['top5']:.3f}  ({time.time() - start:.0f}s)"
        )
        if val["top1"] > best_top1:
            best_top1 = val["top1"]
            torch.save(model.state_dict(), best_path)
        # Everything needed to pick up from here if the session dies (e.g. a Colab disconnect).
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "best_top1": best_top1,
            },
            last_path,
        )

    # Score the best checkpoint on the untouched test split, once.
    model.load_state_dict(torch.load(best_path, map_location=device))
    test = evaluate(model, test_loader, device)
    print(f"test top-1 {test['top1']:.4f}  top-5 {test['top5']:.4f}")

    metrics = {"history": history, "best_val_top1": best_top1, "test": test, "args": vars(args)}
    torch.save(
        {"state_dict": model.cpu().state_dict(), "classes": list(classes), "metrics": metrics},
        out_dir / "efficientnet_b0_food101.pth",
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    best_path.unlink()
    last_path.unlink()
    print(f"saved {out_dir / 'efficientnet_b0_food101.pth'}")


if __name__ == "__main__":
    main()
