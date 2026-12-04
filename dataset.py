"""PyTorch Dataset/DataLoader for COCO detection with OpenCV affine augmentation."""
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_VALUE = (114, 114, 114)


def letterbox_matrix(width, height, size):
    """3x3 matrix: aspect-preserving resize into a centred size x size canvas."""
    scale = size / max(width, height)
    return np.array([[scale, 0, (size - width * scale) / 2],
                     [0, scale, (size - height * scale) / 2],
                     [0, 0, 1]], dtype=np.float64)


def random_affine_matrix(size, degrees=10, scale=0.2, translate=0.1, flip_p=0.5):
    """3x3 matrix: rotation and scale about the centre, shift, horizontal flip."""
    matrix = np.eye(3)
    matrix[:2] = cv2.getRotationMatrix2D(
        (size / 2, size / 2), random.uniform(-degrees, degrees),
        random.uniform(1 - scale, 1 + scale))
    matrix[0, 2] += random.uniform(-translate, translate) * size
    matrix[1, 2] += random.uniform(-translate, translate) * size
    if random.random() < flip_p:
        matrix = np.array([[-1, 0, size], [0, 1, 0], [0, 0, 1]], dtype=np.float64) @ matrix
    return matrix


def transform_points(points, matrix):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def transform_boxes(boxes, matrix, size, min_side=2.0, min_visible=0.25):
    """Project the four corners of xyxy boxes, re-box, clip.

    Returns (boxes, keep_mask). Boxes that mostly left the canvas are dropped.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    out = np.zeros_like(boxes)
    keep = np.zeros(len(boxes), dtype=bool)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        pts = transform_points([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], matrix)
        low, high = pts.min(axis=0), pts.max(axis=0)
        full = np.prod(high - low)
        low, high = np.clip(low, 0, size), np.clip(high, 0, size)
        out[i] = [*low, *high]
        keep[i] = (np.all(high - low >= min_side)
                   and np.prod(high - low) >= min_visible * full)
    return out[keep].astype(np.float32), keep


def transform_polygons(polygons, matrix, size):
    """Apply the same matrix to COCO polygons, clipping vertices to the canvas."""
    return [np.clip(transform_points(p, matrix), 0, size).reshape(-1).tolist()
            for p in polygons]


class CocoDetection(Dataset):
    def __init__(self, annotation_file, image_dir, image_ids=None, size=320, augment=False):
        coco = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
        self.image_dir = Path(image_dir)
        self.size, self.augment = size, augment
        self.categories = sorted(coco["categories"], key=lambda c: c["id"])
        self.label_of = {c["id"]: i for i, c in enumerate(self.categories)}
        wanted = set(image_ids) if image_ids is not None else None
        self.images = [i for i in coco["images"] if wanted is None or i["id"] in wanted]
        self.anns = {}
        for ann in coco["annotations"]:
            self.anns.setdefault(ann["image_id"], []).append(ann)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        image = cv2.imread(str(self.image_dir / info["file_name"]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(self.image_dir / info["file_name"])
        anns = self.anns.get(info["id"], [])
        boxes = [[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)]
        labels = np.array([self.label_of[a["category_id"]] for a in anns], dtype=np.int64)

        height, width = image.shape[:2]
        matrix = letterbox_matrix(width, height, self.size)
        if self.augment:
            matrix = random_affine_matrix(self.size) @ matrix
        image = cv2.warpAffine(image, matrix[:2], (self.size, self.size),
                               flags=cv2.INTER_LINEAR, borderValue=PAD_VALUE)
        boxes, keep = transform_boxes(boxes, matrix, self.size)
        labels = labels[keep]
        polygons = [transform_polygons(a.get("segmentation") or [], matrix, self.size)
                    for a, k in zip(anns, keep) if k]

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())
        target = {"boxes": torch.from_numpy(boxes), "labels": torch.from_numpy(labels),
                  "polygons": polygons, "image_id": info["id"]}
        return tensor, target


def collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def split_ids(annotation_file, val_fraction=0.15, seed=42):
    # A saved split next to the annotations wins, so experiments stay comparable.
    saved = Path(annotation_file).with_name("split.json")
    if saved.exists() and Path(annotation_file).name == "annotations.json":
        split = json.loads(saved.read_text(encoding="utf-8"))
        return split["train"], split["val"]
    coco = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
    # Images with no detections are usually missed labels, not true negatives.
    ids = sorted({a["image_id"] for a in coco["annotations"]})
    if len(ids) < 2:
        raise ValueError("need at least two annotated images to train")
    random.Random(seed).shuffle(ids)
    n_val = max(1, int(len(ids) * val_fraction))
    return ids[n_val:], ids[:n_val]


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loaders(annotation_file, image_dir, size=320, batch_size=8, seed=42, workers=0):
    train_ids, val_ids = split_ids(annotation_file, seed=seed)
    train = CocoDetection(annotation_file, image_dir, train_ids, size, augment=True)
    val = CocoDetection(annotation_file, image_dir, val_ids, size, augment=False)
    generator = torch.Generator().manual_seed(seed)
    kwargs = {"batch_size": batch_size, "collate_fn": collate,
              "num_workers": workers, "worker_init_fn": seed_worker}
    return (DataLoader(train, shuffle=True, generator=generator, **kwargs),
            DataLoader(val, shuffle=False, **kwargs))
