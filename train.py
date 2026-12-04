"""Phase 2: CNN detector written from scratch, with a manual training loop.

Anchor-free, centre-point detector: per-class centre heatmap + box size + offset.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import draw_bounding_boxes, make_grid

from dataset import MEAN, STD, make_loaders

STRIDE = 8


def conv_bn(in_ch, out_ch, stride=1):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.body = nn.Sequential(conv_bn(in_ch, out_ch, stride),
                                  nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(out_ch))
        self.skip = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                                      nn.BatchNorm2d(out_ch))

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class TinyDetector(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.stem = conv_bn(3, 32, stride=2)                       # 1/2
        self.stage1 = ResidualBlock(32, 64, stride=2)              # 1/4
        self.stage2 = nn.Sequential(ResidualBlock(64, 128, 2),     # 1/8
                                    ResidualBlock(128, 128))
        self.stage3 = nn.Sequential(ResidualBlock(128, 256, 2),    # 1/16
                                    ResidualBlock(256, 256))
        self.lateral = nn.Conv2d(128, 128, 1)
        self.reduce = nn.Conv2d(256, 128, 1)
        self.fuse = conv_bn(128, 128)
        self.heatmap = nn.Sequential(conv_bn(128, 64), nn.Conv2d(64, num_classes, 1))
        self.size = nn.Sequential(conv_bn(128, 64), nn.Conv2d(64, 2, 1))
        self.offset = nn.Sequential(conv_bn(128, 64), nn.Conv2d(64, 2, 1))
        # Start with a low foreground probability so focal loss is stable.
        nn.init.constant_(self.heatmap[-1].bias, -math.log((1 - 0.01) / 0.01))

    def forward(self, x):
        low = self.stage2(self.stage1(self.stem(x)))
        high = self.stage3(low)
        up = F.interpolate(self.reduce(high), size=low.shape[-2:], mode="nearest")
        feat = self.fuse(self.lateral(low) + up)
        return self.heatmap(feat), self.size(feat), self.offset(feat)


def build_targets(targets, num_classes, grid, device):
    batch = len(targets)
    heat = torch.zeros(batch, num_classes, grid, grid)
    size = torch.zeros(batch, 2, grid, grid)
    offset = torch.zeros(batch, 2, grid, grid)
    mask = torch.zeros(batch, 1, grid, grid)
    ys = torch.arange(grid).view(-1, 1).float()
    xs = torch.arange(grid).view(1, -1).float()
    for b, target in enumerate(targets):
        for box, label in zip(target["boxes"], target["labels"]):
            x1, y1, x2, y2 = (box / STRIDE).tolist()
            cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
            ix, iy = min(grid - 1, int(cx)), min(grid - 1, int(cy))
            sigma = max(1.0, min(w, h) / 6)
            gauss = torch.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * sigma ** 2))
            heat[b, label] = torch.maximum(heat[b, label], gauss)
            size[b, :, iy, ix] = torch.tensor([math.log(max(w, 1e-3)),
                                               math.log(max(h, 1e-3))])
            offset[b, :, iy, ix] = torch.tensor([cx - ix, cy - iy])
            mask[b, 0, iy, ix] = 1
    return tuple(t.to(device) for t in (heat, size, offset, mask))


def detection_loss(outputs, targets):
    """CenterNet penalty-reduced focal loss + L1 on box size and offset."""
    logits, size_pred, offset_pred = outputs
    heat, size, offset, mask = targets
    prob = torch.sigmoid(logits)
    positive = heat.eq(1).float()
    pos_loss = -F.logsigmoid(logits) * (1 - prob) ** 2 * positive
    neg_loss = -F.logsigmoid(-logits) * prob ** 2 * (1 - heat) ** 4 * (1 - positive)
    focal = (pos_loss.sum() + neg_loss.sum()) / positive.sum().clamp(min=1)
    n_obj = mask.sum().clamp(min=1)
    size_loss = F.l1_loss(size_pred * mask, size * mask, reduction="sum") / n_obj
    offset_loss = F.l1_loss(offset_pred * mask, offset * mask, reduction="sum") / n_obj
    return focal + 0.5 * size_loss + offset_loss, focal, size_loss, offset_loss


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def annotated_batch(images, targets, names):
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    drawn = []
    for image, target in list(zip(images, targets))[:8]:
        canvas = ((image * std + mean).clamp(0, 1) * 255).to(torch.uint8)
        if len(target["boxes"]):
            canvas = draw_bounding_boxes(
                canvas, target["boxes"], width=2,
                labels=[names[i] for i in target["labels"].tolist()])
        drawn.append(canvas)
    return make_grid(drawn, nrow=4)


def run_epoch(model, loader, num_classes, size, device, optimizer=None, clip=5.0):
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    for images, targets in loader:
        images = images.to(device)
        encoded = build_targets(targets, num_classes, size // STRIDE, device)
        with torch.set_grad_enabled(training):
            loss = detection_loss(model(images), encoded)[0]
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
        total += loss.item() * len(images)
        count += len(images)
    return total / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default="data/annotations.json")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="runs")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = make_loaders(
        args.annotations, args.images, args.size, args.batch_size, args.seed)
    names = [c["name"] for c in train_loader.dataset.categories]
    model = TinyDetector(len(names)).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={params:,} train={len(train_loader.dataset)} "
          f"val={len(val_loader.dataset)}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    out = Path(args.out)
    writer = SummaryWriter(out / "tensorboard")
    best, best_epoch, bad = float("inf"), 0, 0
    log_path = out / "train_log.jsonl"
    with log_path.open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            start = time.time()
            lr = optimizer.param_groups[0]["lr"]
            train_loss = run_epoch(model, train_loader, len(names), args.size,
                                   device, optimizer)
            val_loss = run_epoch(model, val_loader, len(names), args.size, device)
            scheduler.step()
            record = {"epoch": epoch, "train_loss": round(train_loss, 4),
                      "val_loss": round(val_loss, 4), "lr": lr,
                      "seconds": round(time.time() - start, 1)}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(record, flush=True)
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("lr", lr, epoch)
            images, targets = next(iter(train_loader))
            writer.add_image("augmented_batch", annotated_batch(images, targets, names), epoch)
            if val_loss < best - 1e-3:
                best, best_epoch, bad = val_loss, epoch, 0
                torch.save({"model": model.state_dict(), "classes": names,
                            "size": args.size, "epoch": epoch}, out / "best.pt")
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"early stopping at epoch {epoch}")
                    break
    writer.close()
    summary = {"params": params, "best_val_loss": round(best, 4),
               "best_epoch": best_epoch, "epochs_run": epoch}
    (out / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    print("summary:", summary)


if __name__ == "__main__":
    main()
