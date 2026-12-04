"""Apply the box-by-box review to the zero-shot labels.

Boxes listed under "keep" survive with the reviewed class; all others are removed.
Boxes listed under "added" are accepted proposals from find_missed.py and are appended.
The review was done by an AI assistant from image crops, not by a human annotator.
Many components are still unlabelled.
"""
import json
from pathlib import Path

from collect_and_annotate import validate_coco
from dataset import split_ids

DATA = Path("data")


def add_candidates(review, off_topic, next_id):
    """Turn accepted candidate ids into COCO annotations."""
    candidates = {c["id"]: c for c in json.loads((DATA / "candidates.json").read_text())}
    accepted = {i: cls for cls, name in ((1, "capacitor"), (2, "chip"), (3, "connector"))
                for i in review["added"][name]}
    if len(accepted) != sum(len(v) for v in review["added"].values()):
        raise ValueError("a candidate id is listed twice")
    result = []
    for key in sorted(accepted):
        c = candidates[key]
        if c["image_id"] in off_topic:
            continue
        result.append({"id": next_id + len(result), "image_id": c["image_id"],
                       "category_id": accepted[key], "bbox": c["bbox"],
                       "area": round(c["bbox"][2] * c["bbox"][3], 2), "iscrowd": 0,
                       "segmentation": [], "score": c["score"]})
    return result


def main():
    original = DATA / "annotations_original.json"
    coco = json.loads(original.read_text(encoding="utf-8"))
    review = json.loads((DATA / "review.json").read_text(encoding="utf-8"))
    keep = {i: cls for cls, name in ((1, "capacitor"), (2, "chip"), (3, "connector"))
            for i in review["keep"][name]}
    if len(keep) != sum(len(v) for v in review["keep"].values()):
        raise ValueError("a box id is listed under two classes")
    off_topic = set(review["off_topic_images"])
    boxes, changed = [], 0
    for ann in coco["annotations"]:
        if ann["id"] in keep and ann["image_id"] not in off_topic:
            changed += ann["category_id"] != keep[ann["id"]]
            boxes.append({**ann, "category_id": keep[ann["id"]]})
    removed = len(coco["annotations"]) - len(boxes)
    added = add_candidates(review, off_topic, next_id=max(a["id"] for a in coco["annotations"]) + 1)
    boxes += added
    cleaned = {**coco, "images": [i for i in coco["images"] if i["id"] not in off_topic],
               "annotations": boxes}
    cleaned["info"] = {**coco["info"], "description": "PCB components, AI-reviewed labels"}
    validate_coco(cleaned)
    (DATA / "annotations.json").write_text(json.dumps(cleaned), encoding="utf-8")

    # Keep every image on the same side of the split as in the first experiment.
    train, val = split_ids(original)
    annotated = {a["image_id"] for a in boxes}
    # Images that only now have a box were in neither list; they join training.
    train += sorted(annotated - set(train) - set(val))
    split = {"train": [i for i in train if i in annotated],
             "val": [i for i in val if i in annotated]}
    (DATA / "split.json").write_text(json.dumps(split), encoding="utf-8")
    counts = {c: sum(b["category_id"] == c for b in boxes) for c in (1, 2, 3)}
    print(f"kept={len(boxes)} removed={removed} class_changed={changed} "
          f"added={len(added)} off_topic_images={len(off_topic)} per_class={counts} "
          f"train={len(split['train'])} val={len(split['val'])}")


if __name__ == "__main__":
    main()
