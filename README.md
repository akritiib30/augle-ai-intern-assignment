# Augle AI Intern Assignment

Dataset curation, a from-scratch CNN detector, and a tool-calling LLM auditor for
printed circuit board (PCB) components.

**Classes:** capacitor, integrated circuit chip, connector.

## Status

| Part | State |
|---|---|
| Image collection (Playwright) | Run: 170 images |
| Zero-shot annotation (Grounding DINO tiny) | Run: 375 boxes, COCO schema check passed |
| Dataset, augmentation, training | Run: 30 epochs on CPU |
| Evaluation | Run: mAP50 0.124 (weak, see limitations) |
| Audit tool functions | Run directly, output below |
| LLM tool-calling and retrieval (Gemini) | Run: 4 of 4 demo questions answered |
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
python collect_and_annotate.py annotate
python test_pipeline.py
python train.py --epochs 30
python evaluate.py
tensorboard --logdir runs/tensorboard

# needs the GEMINI_API_KEY environment variable (GEMINI_MODEL is optional)
python llm_auditor.py --demo
```

Images are not stored in the repository. `data/sources.csv` lists the Wikimedia
Commons page of every image, where its author and licence are given. A new
collection run can return different images, so rerun `annotate` after it.

## How it works

**Collection.** Headless Chromium searches Wikimedia Commons, with a delay between
requests, back-off on HTTP 429, a minimum side of 500 px, and duplicate removal by
SHA-256 and difference hash. Interrupted runs resume.

**Annotation.** Grounding DINO tiny, box threshold 0.20, non-maximum suppression at
IoU 0.5. Phrases matching zero or several classes are dropped, as are boxes
covering more than half the image. Output is checked against the COCO rules.

**Augmentation.** Resize, padding, rotation, scale, shift and flip are combined into
one matrix, so the image is resampled once. The same matrix moves the four corners
of every box, which is then re-boxed and clipped.

**Split.** 126 training and 22 validation images (seed 42). The 22 images with no
detections are left out, since they are usually missed labels.

## CNN design

3,103,079 parameters, 320 x 320 input, no pretrained weights.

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
- **Depth:** stride 16 gives context; going deeper adds parameters that about 126
  training images cannot support.
- **Fusion at stride 8:** small components would be lost on the stride 16 map.
- **Anchor-free centre head:** no anchor sizes to tune.

**Loss:** penalty-reduced focal loss on the heatmap, 0.5 x L1 on log box size, and
L1 on centre offset.

**Training:** AdamW (lr 1e-3), cosine schedule, gradient clipping at 5, early
stopping with patience 7, TensorBoard scalars and augmented batches each epoch.

## Results

Full logs are in `logs/` and `runs/`.

```
[collect] saved 170 images
[annotate] images=170 annotations=375 (schema OK)
device=cpu params=3,103,079 train=126 val=22
epoch  1  train_loss 4.933  val_loss 5.221
epoch 23  train_loss 2.579  val_loss 3.161   <- best
epoch 30  train_loss 2.290  val_loss 3.203
```

| Class | Boxes | Share | AP50 |
|---|---|---|---|
| capacitor | 55 | 14.7% | 0.137 |
| integrated circuit chip | 208 | 55.5% | 0.163 |
| connector | 112 | 29.9% | 0.072 |
| **All** | 375 | 100% | **mAP50 0.124** |

AP50 is measured on 22 validation images (49 reference boxes) against the automatic
labels, **not** against human ground truth.

![Validation predictions](runs/val_predictions.jpg)

Green: automatic label. Red: model prediction (score 0.25 or higher). Image credits
are in `data/sources.csv`.

## Auditor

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

- **Labels are noisy.** They were not human verified. Spot checks show whole boards
  labelled as chips, parts given the wrong class, and many components missed.
- **The detector is weak.** Little data, noisy labels and training from scratch.
- **Some images are off topic** (a few drawings, diagrams and photos of people).
- **No segmentation.** The dataset code can transform polygons, but none are produced.

## Next steps

Correct the labels by hand, remove off-topic images, add data, apply class weights,
and add SAM masks.
