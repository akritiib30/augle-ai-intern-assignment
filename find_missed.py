"""Propose components the first pass missed, by detecting on overlapping tiles.

The output is a list of candidates for review, not accepted labels.
"""
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.ops import box_iou, nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

DATA = Path("data")
MODEL = "IDEA-Research/grounding-dino-tiny"
PROMPT = "electrolytic capacitor. integrated circuit. connector."
PER_IMAGE = 6


def tiles(width, height, fraction=0.6):
    """Four overlapping crops (left, top, right, bottom)."""
    w, h = int(width * fraction), int(height * fraction)
    return [(x, y, x + w, y + h) for x in (0, width - w) for y in (0, height - h)]


def main():
    coco = json.loads((DATA / "annotations_original.json").read_text(encoding="utf-8"))
    off_topic = set(json.loads((DATA / "review.json").read_text())["off_topic_images"])
    seen = {}
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        seen.setdefault(ann["image_id"], []).append([x, y, x + w, y + h])

    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).eval()
    found = []
    images = [i for i in coco["images"] if i["id"] not in off_topic]
    for n, info in enumerate(images, 1):
        image = Image.open(DATA / "images" / info["file_name"]).convert("RGB")
        width, height = image.size
        boxes, scores = [], []
        for left, top, right, bottom in tiles(width, height):
            crop = image.crop((left, top, right, bottom))
            inputs = processor(images=crop, text=PROMPT, return_tensors="pt",
                               size={"shortest_edge": 600, "longest_edge": 1000})
            with torch.inference_mode():
                outputs = model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=0.25, text_threshold=0.2,
                target_sizes=[(crop.height, crop.width)])[0]
            for box, score in zip(result["boxes"].tolist(), result["scores"].tolist()):
                x1, y1, x2, y2 = box
                x1, y1 = max(0, x1) + left, max(0, y1) + top
                x2, y2 = min(crop.width, x2) + left, min(crop.height, y2) + top
                # A box touching an inner tile edge is probably a cut-off object.
                cut = ((left > 0 and x1 - left < 4) or (top > 0 and y1 - top < 4)
                       or (right < width and right - x2 < 4)
                       or (bottom < height and bottom - y2 < 4))
                area = (x2 - x1) * (y2 - y1) / (width * height)
                if not cut and min(x2 - x1, y2 - y1) >= 24 and area <= 0.2:
                    boxes.append([x1, y1, x2, y2])
                    scores.append(score)
        if boxes:
            boxes_t, scores_t = torch.tensor(boxes), torch.tensor(scores)
            keep = nms(boxes_t, scores_t, 0.4).tolist()
            old = torch.tensor(seen.get(info["id"], []), dtype=torch.float32).reshape(-1, 4)
            if len(old):
                new_only = box_iou(boxes_t[keep], old).max(dim=1).values < 0.4
                keep = [k for k, is_new in zip(keep, new_only.tolist()) if is_new]
            for k in keep[:PER_IMAGE]:
                x1, y1, x2, y2 = boxes[k]
                found.append({"id": len(found) + 1, "image_id": info["id"],
                              "bbox": [round(x1, 2), round(y1, 2),
                                       round(x2 - x1, 2), round(y2 - y1, 2)],
                              "score": round(scores[k], 4)})
        (DATA / "candidates.json").write_text(json.dumps(found), encoding="utf-8")
        print(f"[missed] {n}/{len(images)}: {len(found)} candidates", flush=True)


if __name__ == "__main__":
    main()
