# Augle AI Intern Assignment

Dataset curation, a from-scratch CNN detector, and a tool-calling LLM auditor for
printed circuit board (PCB) components.

**Classes:** capacitor, integrated circuit chip, connector.

> **This branch was made after the submission deadline.** The submitted work and its
> report (mAP50 0.124) are on `main`. This branch cleans the labels and retrains.

## Status

| Part | State |
|---|---|
| Image collection (Playwright) | Same 170 images as `main` |
| Annotation | Zero-shot boxes, then reviewed by an AI assistant: 321 boxes |
| Dataset, augmentation, training | Run: 93 epochs on CPU, 512 px |
| Evaluation | Run: mAP50 0.183 on 16 images (still weak) |
| Audit tool functions | Rerun on the new labels (`logs/audit_tools.log`) |
| LLM tool-calling and retrieval (Gemini) | Run on `main` only, **not rerun on these labels** |
| Segmentation masks (SAM) | **Not implemented**, boxes only |

## Setup

Tested with Python 3.13.3 on Windows, CPU only.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
```

## Run

```bash
python collect_and_annotate.py collect --target 170
python test_pipeline.py
python train.py --epochs 150 --patience 35 --size 512
python evaluate.py
tensorboard --logdir runs/tensorboard

# needs the GEMINI_API_KEY environment variable (GEMINI_MODEL is optional)
python llm_auditor.py --demo
```

`data/annotations.json` already holds the reviewed labels. They were made with:

```bash
python collect_and_annotate.py annotate   # then copy to data/annotations_original.json
python find_missed.py                     # writes data/candidates.json
python apply_review.py                    # applies data/review.json
```

The box numbers in `data/review.json` fit only this exact set of images and
detections. `annotate` overwrites `data/annotations.json` and removes the saved
split, so do not run it if you want to keep the reviewed labels.

Images and model weights are not stored in the repository. `data/sources.csv` lists
the Wikimedia Commons page of every image, where its author and licence are given. A
new collection run can return different images.

## How it works

**Collection.** Headless Chromium searches Wikimedia Commons, with a delay between
requests, back-off on HTTP 429, a minimum side of 500 px, and duplicate removal by
SHA-256 and difference hash. Interrupted runs resume.

**Annotation.** Grounding DINO tiny, box threshold 0.20, non-maximum suppression at
IoU 0.5. Phrases matching zero or several classes are dropped, as are boxes
covering more than half the image. Output is checked against the COCO rules.

**Label review.** An AI assistant checked image crops of the boxes (not a human).

| Step | Boxes |
|---|---|
| Zero-shot boxes | 375 |
| Kept after review (59 of them with a corrected class) | 128 |
| Proposed by a second pass on image tiles (`find_missed.py`) | 561 |
| Accepted from those proposals | 193 |
| **Final** | **321** |

Ten off-topic images were removed. Many components are still unlabelled.

**Augmentation.** Resize, padding, rotation, scale, shift and flip are combined into
one matrix, so the image is resampled once. The same matrix moves the four corners
of every box, which is then re-boxed and clipped.

**Split.** 97 training and 16 validation images (`data/split.json`). The 16 are the
images from the original validation set that still have a box, so none of them was
used to train any of the three models compared below. Images without a box are left
out.

## CNN design

3,103,079 parameters, 512 x 512 input, no pretrained weights.

| Stage | Layers | Output stride | Channels |
|---|---|---|---|
| Stem | 3x3 conv, BN, ReLU | 2 | 32 |
| Stage 1 | 1 residual block | 4 | 64 |
| Stage 2 | 2 residual blocks | 8 | 128 |
| Stage 3 | 2 residual blocks | 16 | 256 |
| Fusion | 1x1 convs, upsample, add, 3x3 conv | 8 | 128 |
| Heads | centre heatmap, box size, centre offset | 8 | 3 / 2 / 2 |

- **3x3 kernels:** stacked small kernels grow the receptive field with fewer
  parameters than large ones.
- **Residual skips:** keep gradients flowing through the deeper blocks.
- **Depth:** stride 16 gives context; going deeper adds parameters that about 97
  training images cannot support.
- **Fusion at stride 8:** small components would be lost on the stride 16 map.
- **Anchor-free centre head:** no anchor sizes to tune.

**Loss:** penalty-reduced focal loss on the heatmap, 0.5 x L1 on log box size, and
L1 on centre offset.

**Training:** AdamW (lr 1e-3), cosine schedule, gradient clipping at 5, early
stopping with patience 35, TensorBoard scalars and augmented batches each epoch.

## Results

Full logs are in `logs/` and `runs/`.

```
device=cpu params=3,103,079 train=97 val=16
best epoch 58  val_loss 2.877
early stopping at epoch 93
```

All three models scored on the **same** 16 images and 41 reference boxes:

| Model | Training | capacitor | chip | connector | **mAP50** |
|---|---|---|---|---|---|
| First (submitted, `main`) | 126 images, raw labels, 320 px | 0.006 | 0.266 | 0.051 | **0.108** |
| Second | 66 images, cleaned labels, 512 px | 0.000 | 0.332 | 0.169 | **0.167** |
| This branch | 97 images, cleaned and added labels, 512 px | 0.028 | 0.402 | 0.120 | **0.183** |

The 0.124 reported on `main` used different labels and cannot be compared with this
table.

How much to trust this:

- The gain from the second model to this one is small and could be chance.
- Capacitor detection still fails (only 5 capacitor boxes in the test images).
- The same images chose the stopping epoch, so the score is probably optimistic.
- 2 of the 16 test images have a sister photo of the same board in training.
- The reference boxes were reviewed by an AI, from proposals of a zero-shot model.

![Validation predictions](runs/val_predictions.jpg)

Green: reviewed label. Red: model prediction (score 0.25 or higher). Image credits
are in `data/sources.csv`.

## Auditor

The Gemini run described here was made on `main`, with the **original 375-box labels**
and the first training log. The numbers in the table below belong to that run.

`llm_auditor.py` indexes one text chunk per image and per training epoch (200 chunks)
in an in-memory cosine-similarity store over Gemini embeddings (`gemini-embedding-001`).
The model (`gemini-3.5-flash-lite`) can call `search_records`, `audit_small_bboxes`,
`analyze_class_distribution`, `audit_aspect_ratios` and `get_training_history`.
All numbers come from Python tools that read the COCO file and training log. Tools
are switched off on the last turn so that the model has to answer.

Real run, shortened. The full output is in `logs/auditor_demo.log`.

| Question | Tools called | Result |
|---|---|---|
| Small boxes at 256 and 10000 px | `audit_small_bboxes` twice | 0 and 27 of 375 boxes |
| Class imbalance and weights | `analyze_class_distribution` | 55.5% / 29.9% / 14.7%, weights 0.60 / 1.12 / 2.27 |
| Loss over the epochs | `get_training_history` | best validation loss 3.161 at epoch 23 |
| Was epoch 2 unusual? | `search_records`, `get_training_history` | yes, a spike to 9.09 |

**Check the wording of LLM answers.** In the last answer the model said validation
loss then "steadily decreases". It does not: it rises again at some epochs (for
example 4.07 at epoch 4 and 3.90 at epoch 8). The tool values are correct.

An earlier run failed on the loss question: retrieval returns only five records, so
the model kept searching until the turn limit. `get_training_history` fixes this.

The suggested class weights are a recommendation only; training did not use them.

## Limitations

- **Labels are not human verified** and many components have no box.
- **The detector is weak.** Little data and training from scratch.
- **Very small test set**, also used for early stopping.
- **No segmentation.** The dataset code can transform polygons, but none are produced.

## Next steps

Have a person label every component, add much more data, keep a separate test set
that is split by device, and add SAM masks.
