"""Decode the detector's outputs and score them on the validation split.

The reference boxes are the zero-shot labels, so this measures agreement with
Grounding DINO, not accuracy against human ground truth.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.ops import box_iou
from torchvision.utils import draw_bounding_boxes, make_grid, save_image

from dataset import MEAN, STD, CocoDetection, split_ids
from train import STRIDE, TinyDetector


def decode(outputs, top_k=50, threshold=0.05):
    """Heatmap peaks -> list of (boxes, scores, labels), one entry per image."""
    logits, size, offset = outputs
    heat = torch.sigmoid(logits)
    heat = heat * (F.max_pool2d(heat, 3, 1, 1) == heat)  # keep local maxima
    grid = heat.shape[-1]
    results = []
    for b in range(heat.shape[0]):
        scores, index = heat[b].flatten().topk(top_k)
        labels = index // (grid * grid)
        cell = index % (grid * grid)
        ys, xs = cell // grid, cell % grid
        cx = (xs + offset[b, 0, ys, xs]) * STRIDE
        cy = (ys + offset[b, 1, ys, xs]) * STRIDE
        w = size[b, 0, ys, xs].clamp(max=8).exp() * STRIDE
        h = size[b, 1, ys, xs].clamp(max=8).exp() * STRIDE
        boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)
        keep = scores >= threshold
        results.append((boxes[keep], scores[keep], labels[keep]))
    return results


def average_precision(records, total):
    """records: (score, is_true_positive). All-point interpolated AP."""
    if not total or not records:
        return 0.0
    hits = torch.tensor([float(hit) for _, hit in sorted(records, key=lambda r: -r[0])])
    tp = hits.cumsum(0)
    precision = tp / torch.arange(1, len(hits) + 1)
    precision = precision.flip(0).cummax(0).values.flip(0)
    return float((precision * hits).sum() / total)


def match(boxes, scores, truth, iou_threshold=0.5):
    """Greedy one-to-one matching in descending score order."""
    used, records = set(), []
    for i in scores.argsort(descending=True).tolist():
        hit = False
        if len(truth):
            ious = box_iou(boxes[i:i + 1], truth)[0]
            for j in ious.argsort(descending=True).tolist():
                if ious[j] < iou_threshold:
                    break
                if j not in used:
                    used.add(j)
                    hit = True
                    break
        records.append((float(scores[i]), hit))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/best.pt")
    parser.add_argument("--annotations", default="data/annotations.json")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--out", default="runs")
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    names, size = state["classes"], state["size"]
    model = TinyDetector(len(names))
    model.load_state_dict(state["model"])
    model.eval()
    _, val_ids = split_ids(args.annotations)
    data = CocoDetection(args.annotations, args.images, val_ids, size)

    records = {c: [] for c in range(len(names))}
    totals = {c: 0 for c in range(len(names))}
    pictures = []
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    for image, target in data:
        with torch.inference_mode():
            boxes, scores, labels = decode(model(image[None]))[0]
        for c in range(len(names)):
            truth = target["boxes"][target["labels"] == c]
            totals[c] += len(truth)
            records[c] += match(boxes[labels == c], scores[labels == c], truth)
        if len(pictures) < 8:
            canvas = ((image * std + mean).clamp(0, 1) * 255).to(torch.uint8)
            shown = scores >= 0.25
            for group, colour in ((target["boxes"], "lime"), (boxes[shown], "red")):
                if len(group):
                    canvas = draw_bounding_boxes(canvas, group.clamp(0, size),
                                                 colors=colour, width=2)
            pictures.append(canvas)

    ap = {names[c]: round(average_precision(records[c], totals[c]), 4) for c in records}
    report = {"val_images": len(data), "reference_boxes": sum(totals.values()),
              "AP50_per_class": ap, "mAP50": round(sum(ap.values()) / len(ap), 4),
              "note": "scored against zero-shot labels filtered by an AI review"}
    out = Path(args.out)
    (out / "eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_image(make_grid(pictures, nrow=4).float() / 255, out / "val_predictions.jpg")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
