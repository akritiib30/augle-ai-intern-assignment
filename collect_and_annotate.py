"""Phase 1: collect PCB images with Playwright, auto-label them, export COCO JSON.

Usage:
    python collect_and_annotate.py collect  --target 170
    python collect_and_annotate.py annotate
"""
import argparse
import asyncio
import csv
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote_plus, unquote

import cv2
import numpy as np

DATA = Path("data")
IMAGES = DATA / "images"
SOURCES = DATA / "sources.csv"
COCO_PATH = DATA / "annotations.json"

QUERIES = [
    "printed circuit board", "PCB electronics board", "motherboard closeup",
    "circuit board components", "Arduino board", "Raspberry Pi board",
    "graphics card circuit board", "mainboard capacitors",
]
FIELDS = ["file_name", "query", "image_url", "sha256", "source_page"]
CLASSES = ["capacitor", "integrated circuit chip", "connector"]
# Generic client name on purpose: no personal contact details in requests.
USER_AGENT = "pcb-dataset-collector/1.0 (educational project)"


def dhash(image, size=8):
    """Difference hash, used to drop near-identical pictures."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1]).tobytes()


def hamming(a, b):
    return sum(bin(x ^ y).count("1") for x, y in zip(a, b))


def to_large_thumb(src, width=1280):
    """Turn a Wikimedia thumbnail URL into a wider one; None if not a thumbnail."""
    src = src.split("?")[0]
    if "/thumb/" not in src:
        return None
    return re.sub(r"/(?:[a-z0-9-]*-)?\d+px-([^/]+)$", rf"/{width}px-\1", src)


async def search_candidates(page, query, pages=2):
    found = []
    for page_no in range(pages):
        url = ("https://commons.wikimedia.org/w/index.php?title=Special:Search"
               f"&search={quote_plus(query)}&ns6=1&fulltext=1"
               f"&limit=100&offset={page_no * 100}")
        for attempt in range(1, 7):
            try:
                await page.goto(url, wait_until="domcontentloaded", timeout=60000)
                break
            except Exception as exc:  # network drop: wait and try again
                if attempt == 6:
                    raise
                print(f"[network] {type(exc).__name__}; retry {attempt}/5", flush=True)
                await asyncio.sleep(20 * attempt)
        found += await page.eval_on_selector_all(
            ".mw-search-results img", "els => els.map(e => e.src)")
        await asyncio.sleep(2)
    return found


async def download(context, url):
    """GET with back-off on rate limits and network errors; None if unavailable."""
    for attempt in range(1, 5):
        try:
            response = await context.request.get(url, timeout=60000)
            if response.status == 429:
                wait = response.headers.get("retry-after", "")
                wait = int(wait) if wait.isdigit() else 20 * attempt
                print(f"[rate-limit] 429, waiting {wait} s", flush=True)
                await asyncio.sleep(wait)
                continue
            return await response.body() if response.ok else None
        except Exception as exc:  # one bad download must not end the run
            print(f"[network] {type(exc).__name__}; attempt {attempt}/4", flush=True)
            await asyncio.sleep(15 * attempt)
    return None


def load_progress():
    """Rows, byte hashes and look-alike hashes from an earlier, interrupted run."""
    rows, shas, hashes = [], set(), []
    if SOURCES.exists():
        with SOURCES.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                image = cv2.imread(str(IMAGES / row["file_name"]))
                if image is not None:
                    rows.append(row)
                    shas.add(row["sha256"])
                    hashes.append(dhash(image))
    return rows, shas, hashes


async def collect(target, min_side, delay):
    from playwright.async_api import async_playwright

    IMAGES.mkdir(parents=True, exist_ok=True)
    rows, seen_sha, hashes = load_progress()
    seen_urls = {row["image_url"] for row in rows}
    if rows:
        print(f"[resume] {len(rows)} images already collected", flush=True)
    new_file = not SOURCES.exists()
    handle = SOURCES.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        context = await browser.new_context(user_agent=USER_AGENT)
        page = await context.new_page()
        for query in QUERIES:
            if len(rows) >= target:
                break
            candidates = await search_candidates(page, query)
            print(f"[search] {query!r}: {len(candidates)} candidates", flush=True)
            for src in candidates:
                if len(rows) >= target:
                    break
                url = to_large_thumb(src)
                if not url or url in seen_urls:
                    continue
                if not url.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                seen_urls.add(url)
                await asyncio.sleep(delay)  # rate limit
                body = await download(context, url)
                if body is None:
                    continue
                digest = hashlib.sha256(body).hexdigest()
                image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
                if image is None or min(image.shape[:2]) < min_side or digest in seen_sha:
                    continue
                fingerprint = dhash(image)
                if any(hamming(fingerprint, other) <= 4 for other in hashes):
                    continue
                seen_sha.add(digest)
                hashes.append(fingerprint)
                name = f"pcb_{len(rows) + 1:04d}.jpg"
                cv2.imwrite(str(IMAGES / name), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
                title = unquote(url.rsplit("/", 2)[-2])
                row = {"file_name": name, "query": query, "image_url": url, "sha256": digest,
                       "source_page": f"https://commons.wikimedia.org/wiki/File:{title}"}
                rows.append(row)
                writer.writerow(row)
                handle.flush()  # keep attribution even if the run is interrupted
                if len(rows) % 10 == 0:
                    print(f"[collect] {len(rows)}/{target}", flush=True)
        await browser.close()
    handle.close()
    print(f"[collect] saved {len(rows)} images")
    if len(rows) < 150:
        raise SystemExit("Fewer than 150 images; add more queries and rerun.")


def match_class(label):
    """Map Grounding DINO's free-text phrase to exactly one class, else None."""
    hits = [i for i, name in enumerate(CLASSES, 1)
            if any(word in label.split() for word in name.split())]
    return hits[0] if len(hits) == 1 else None


def validate_coco(coco):
    """Raise ValueError if the dictionary breaks the COCO detection schema."""
    for key in ("info", "images", "annotations", "categories"):
        if key not in coco:
            raise ValueError(f"missing key: {key}")
    images = {img["id"]: img for img in coco["images"]}
    categories = {cat["id"] for cat in coco["categories"]}
    if len(images) != len(coco["images"]):
        raise ValueError("duplicate image id")
    ids = set()
    for ann in coco["annotations"]:
        if ann["id"] in ids:
            raise ValueError(f"duplicate annotation id {ann['id']}")
        ids.add(ann["id"])
        if ann["image_id"] not in images or ann["category_id"] not in categories:
            raise ValueError(f"annotation {ann['id']}: unknown image or category")
        x, y, w, h = ann["bbox"]
        img = images[ann["image_id"]]
        if w <= 0 or h <= 0 or x < 0 or y < 0 \
                or x + w > img["width"] + 0.5 or y + h > img["height"] + 0.5:
            raise ValueError(f"annotation {ann['id']}: bbox outside image {ann['bbox']}")


def annotate(model_id, box_threshold, text_threshold, max_area_frac):
    import torch
    from PIL import Image
    from torchvision.ops import nms
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
    prompt = " ".join(f"{name}." for name in CLASSES)
    coco = {
        "info": {"description": "PCB components, zero-shot labels (not human verified)",
                 "model": model_id, "box_threshold": box_threshold},
        "images": [], "annotations": [],
        "categories": [{"id": i, "name": name} for i, name in enumerate(CLASSES, 1)],
    }
    files = sorted(IMAGES.glob("*.jpg"))
    if not files:
        raise SystemExit("No images found. Run the collect step first.")
    for image_id, path in enumerate(files, 1):
        image = Image.open(path).convert("RGB")
        width, height = image.size
        # Smaller than the default 800 px: noticeably faster on CPU.
        inputs = processor(images=image, text=prompt, return_tensors="pt",
                           size={"shortest_edge": 600, "longest_edge": 1000}).to(device)
        with torch.inference_mode():
            outputs = model(**inputs)
        result = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=box_threshold,
            text_threshold=text_threshold, target_sizes=[(height, width)])[0]
        coco["images"].append({"id": image_id, "file_name": path.name,
                               "width": width, "height": height})
        labels = result.get("text_labels", result.get("labels"))
        keep = []
        for box, score, label in zip(result["boxes"], result["scores"], labels):
            category = match_class(label)
            x1, y1, x2, y2 = box.tolist()
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(width), x2), min(float(height), y2)
            area_frac = max(0.0, x2 - x1) * max(0.0, y2 - y1) / (width * height)
            # Huge boxes are almost always "the whole board", not one component.
            if category and x2 - x1 >= 2 and y2 - y1 >= 2 and area_frac <= max_area_frac:
                keep.append(([x1, y1, x2, y2], float(score), category))
        if keep:
            order = nms(torch.tensor([k[0] for k in keep]),
                        torch.tensor([k[1] for k in keep]), 0.5)
            for index in order.tolist():
                (x1, y1, x2, y2), score, category = keep[index]
                x, y = round(x1, 2), round(y1, 2)
                w, h = round(x2 - x1, 2), round(y2 - y1, 2)
                coco["annotations"].append({
                    "id": len(coco["annotations"]) + 1, "image_id": image_id,
                    "category_id": category, "bbox": [x, y, w, h],
                    "area": round(w * h, 2), "iscrowd": 0, "segmentation": [],
                    "score": round(score, 4)})
        print(f"[annotate] {image_id}/{len(files)} {path.name}: "
              f"{len(coco['annotations'])} boxes so far", flush=True)
    validate_coco(coco)
    COCO_PATH.write_text(json.dumps(coco), encoding="utf-8")
    # A saved split belongs to the labels it was made from.
    COCO_PATH.with_name("split.json").unlink(missing_ok=True)
    print(f"[annotate] images={len(coco['images'])} "
          f"annotations={len(coco['annotations'])} -> {COCO_PATH} (schema OK)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--target", type=int, default=170)
    c.add_argument("--min-side", type=int, default=500)
    c.add_argument("--delay", type=float, default=2.5)
    a = sub.add_parser("annotate")
    a.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    a.add_argument("--box-threshold", type=float, default=0.20)
    a.add_argument("--text-threshold", type=float, default=0.20)
    a.add_argument("--max-area-frac", type=float, default=0.5)
    args = parser.parse_args()
    if args.command == "collect":
        asyncio.run(collect(args.target, args.min_side, args.delay))
    else:
        annotate(args.model, args.box_threshold, args.text_threshold, args.max_area_frac)


if __name__ == "__main__":
    main()
