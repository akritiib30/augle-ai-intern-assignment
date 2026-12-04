"""Phase 3: retrieval + tool-calling auditor for the COCO dataset and training log.

Needs the GEMINI_API_KEY environment variable.

    python llm_auditor.py "Are there suspiciously small boxes?"
    python llm_auditor.py --demo
"""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

ANNOTATIONS = Path("data/annotations.json")
TRAIN_LOG = Path("runs/train_log.jsonl")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001")


def load_coco():
    return json.loads(ANNOTATIONS.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- audit tools
# All arithmetic happens here, on the raw JSON, never inside the LLM.

def audit_small_bboxes(min_area_px: float = 256) -> dict:
    """Find boxes whose pixel area is below min_area_px."""
    coco = load_coco()
    images = {i["id"]: i for i in coco["images"]}
    flagged = []
    for ann in coco["annotations"]:
        _, _, w, h = ann["bbox"]
        if w * h < min_area_px:
            img = images[ann["image_id"]]
            flagged.append({"annotation_id": ann["id"], "file": img["file_name"],
                            "area_px": round(w * h, 1),
                            "image_area_pct": round(100 * w * h / (img["width"] * img["height"]), 4)})
    flagged.sort(key=lambda f: f["area_px"])
    return {"min_area_px": min_area_px, "total_boxes": len(coco["annotations"]),
            "flagged_count": len(flagged), "smallest": flagged[:10]}


def analyze_class_distribution() -> dict:
    """Count boxes per class and suggest inverse-frequency loss weights."""
    coco = load_coco()
    names = {c["id"]: c["name"] for c in coco["categories"]}
    counts = Counter(a["category_id"] for a in coco["annotations"])
    total, k = sum(counts.values()), len(names)
    return {"total_boxes": total, "classes": {
        name: {"count": counts[i],
               "percent": round(100 * counts[i] / total, 1) if total else 0.0,
               "suggested_weight": round(total / (k * counts[i]), 3) if counts[i] else None}
        for i, name in names.items()}}


def audit_aspect_ratios(max_ratio: float = 5.0) -> dict:
    """Find very elongated boxes (long side / short side above max_ratio)."""
    coco = load_coco()
    flagged = []
    for ann in coco["annotations"]:
        _, _, w, h = ann["bbox"]
        ratio = max(w, h) / min(w, h)
        if ratio > max_ratio:
            flagged.append({"annotation_id": ann["id"], "image_id": ann["image_id"],
                            "ratio": round(ratio, 2)})
    flagged.sort(key=lambda f: -f["ratio"])
    return {"max_ratio": max_ratio, "flagged_count": len(flagged), "worst": flagged[:10]}


def get_training_history() -> dict:
    """Every epoch of the training log, in order. Use for questions about trends."""
    if not TRAIN_LOG.exists():
        return {"error": "no training log found"}
    rows = [json.loads(line) for line in TRAIN_LOG.read_text(encoding="utf-8").splitlines()]
    best = min(rows, key=lambda r: r["val_loss"])
    return {"epochs_run": len(rows), "best_epoch": best["epoch"],
            "best_val_loss": best["val_loss"],
            "history": [{k: r[k] for k in ("epoch", "train_loss", "val_loss")} for r in rows]}


# ---------------------------------------------------------------- vector store

def build_chunks():
    """One text chunk per annotated image and one per training epoch."""
    coco = load_coco()
    names = {c["id"]: c["name"] for c in coco["categories"]}
    per_image = {}
    for ann in coco["annotations"]:
        per_image.setdefault(ann["image_id"], []).append(ann)
    chunks = []
    for img in coco["images"]:
        anns = per_image.get(img["id"], [])
        counts = Counter(names[a["category_id"]] for a in anns)
        mean_score = np.mean([a["score"] for a in anns]) if anns else 0.0
        chunks.append(f"Image {img['file_name']} (id {img['id']}, {img['width']}x{img['height']}): "
                      f"{len(anns)} boxes {dict(counts)}, mean detector score {mean_score:.2f}.")
    if TRAIN_LOG.exists():
        for line in TRAIN_LOG.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            chunks.append(f"Training epoch {r['epoch']}: train loss {r['train_loss']}, "
                          f"validation loss {r['val_loss']}, learning rate {r['lr']:.2e}.")
    return chunks


class VectorStore:
    """Small cosine-similarity store over Gemini embeddings."""

    def __init__(self, client, chunks):
        self.client, self.chunks = client, chunks
        self.vectors = np.vstack([self._embed(chunks[i:i + 50])
                                  for i in range(0, len(chunks), 50)])

    def _embed(self, texts):
        result = with_retry(lambda: self.client.models.embed_content(
            model=EMBED_MODEL, contents=texts))
        vectors = np.array([e.values for e in result.embeddings], dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, query, k=5):
        scores = self.vectors @ self._embed([query])[0]
        return [self.chunks[i] for i in np.argsort(-scores)[:k]]


def with_retry(call, attempts=4):
    for attempt in range(attempts):
        try:
            return call()
        except Exception as exc:
            transient = any(code in str(exc) for code in ("429", "500", "503", "504"))
            if not transient or attempt == attempts - 1:
                raise
            time.sleep(30 * (attempt + 1))


# ---------------------------------------------------------------- agent loop

def ask(client, store, question, max_turns=6):
    from google.genai import types

    def search_records(query: str) -> dict:
        """Retrieve image annotation summaries and training log lines about a topic."""
        return {"results": store.search(query)}

    tools = {f.__name__: f for f in (search_records, audit_small_bboxes,
                                     analyze_class_distribution, audit_aspect_ratios,
                                     get_training_history)}
    config = types.GenerateContentConfig(
        system_instruction=("You audit an object-detection dataset. Get every number from "
                            "the tools; never estimate or compute it yourself. The labels "
                            "come from a zero-shot model and are not human verified."),
        tools=list(tools.values()),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]
    print(f"\nQUESTION: {question}")
    # On the last turn tools are switched off, so the model has to answer.
    final = config.model_copy(update={"tool_config": types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(mode="NONE"))})
    for turn in range(max_turns):
        if turn == max_turns - 1:
            config = final
        response = with_retry(lambda: client.models.generate_content(
            model=MODEL, contents=contents, config=config))
        calls = response.function_calls
        if not calls:
            print(f"ANSWER: {response.text}")
            return response.text
        contents.append(response.candidates[0].content)
        parts = []
        for call in calls:
            args = dict(call.args or {})
            try:
                result = tools[call.name](**args)
            except Exception as exc:  # report bad arguments back to the model
                result = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"TOOL CALL: {call.name}({args})\nTOOL RESULT: {json.dumps(result)[:600]}")
            parts.append(types.Part(function_response=types.FunctionResponse(
                id=call.id, name=call.name, response=result)))
        contents.append(types.Content(role="user", parts=parts))
    raise RuntimeError("Model kept calling tools without answering.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if not args.demo and not args.question:
        parser.error("give a question or use --demo")
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("Set the GEMINI_API_KEY environment variable first.")
    from google import genai

    from google.genai import types

    # Without a time limit a stalled request can hang for many minutes.
    client = genai.Client(http_options=types.HttpOptions(timeout=90_000))
    store = VectorStore(client, build_chunks())
    print(f"model={MODEL} indexed_chunks={len(store.chunks)}")
    questions = [args.question] if args.question else [
        "Audit for small boxes at 256 and at 10000 square pixels. Are any likely to be label noise?",
        "Is the dataset class-imbalanced? Suggest loss weights.",
        "How did training and validation loss change over the epochs?",
        "Search the records for training epoch 2. Was its validation loss unusual?",
    ]
    for question in questions:
        ask(client, store, question)


if __name__ == "__main__":
    main()
