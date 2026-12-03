# How SomSight works

This file explains the logic of the project: what happens to the data, how
the models are trained and compared, and what the bot does with a photo.
For installation and commands, see [README.md](README.md).

## 1. The idea in one paragraph

A blind or low-vision person cannot tell Uzbek so'm banknotes apart. They
send a photo of a note to a Telegram bot. The bot runs our own CNN on the
photo and replies with the denomination as text and as an Uzbek voice
message. If the model is not confident, or the photo is not a banknote,
the bot asks for a new photo instead of guessing. A wrong answer is
worse for this user than "please retake".

## 2. The big picture

There are two separate parts. **Training** runs once on a laptop and
produces a saved model. The **app** only loads that model and uses it.

```mermaid
flowchart LR
    subgraph T["Training (done once)"]
        A[Videos and photos<br/>taken by the team] --> B[extract_frames.py<br/>video to frames]
        B --> C[make_metadata.py<br/>labels from file names]
        C --> D[preprocess.py<br/>remove blurry and duplicates,<br/>letterbox to 128 px]
        D --> E[split.py<br/>train / val / test by session]
        E --> F[baselines.py<br/>majority, k-NN, HOG+SVM]
        E --> G[train.py<br/>SomNet CNN]
        F --> H[experiments.csv]
        G --> I[evaluate.py<br/>test scores + threshold]
        I --> H
        I --> J[(models/best.pt<br/>+ best.threshold.json)]
    end
    subgraph A2["App (live demo)"]
        K[User photo in Telegram] --> L[imageops.py<br/>same preparation as training]
        L --> M[inference.py<br/>SomNet probabilities]
        J -. loaded once .-> M
        M --> N{confidence >= threshold?}
        N -- yes --> O[Reply: denomination<br/>text + voice]
        N -- no --> P[Reply: please retake]
    end
```

## 3. Data: from the camera to the splits

### 3.1 Collecting

Every image is taken by the team. Filming is faster than photographing:
a 30–40 s video in which the note is slowly moved gives 60–100 frames.

| Rule | Why |
|---|---|
| Vary light, background, angle, distance, folds, fingers | The model must work in real life, not only on a clean table |
| Photograph both sides, and both old and new designs | Old and new series of 5 000, 10 000, 50 000 and 100 000 circulate together |
| Add a `not_banknote` class (receipts, cards, dollars, coins) | Otherwise the model must name a denomination for any photo |
| One video or one sitting = one **session** | Needed for a fair split (3.4) |

### 3.2 Labels come from file names

`{label}_{side}_{member}_{session}_{number}.jpg`, for example
`50000_front_A_s03_0017.jpg`. Videos use the same name without the number;
`extract_frames.py` adds `v0000`, `v0001`, … to each frame.

`make_metadata.py` splits the name from the right (`rsplit("_", 4)`), so a
label that contains `_` (`not_banknote`) still works. A file whose label is
not in `CLASSES` (`src/config.py`) is skipped and reported. The result is
`data/metadata.csv`, one row per image, with an extra `group` column =
member + session (`A_s03`).

### 3.3 Cleaning (`preprocess.py`)

Each step is counted in `reports/cleaning_report.txt`.

1. **Unreadable files** are dropped.
2. **Blurry images** are dropped. Blur score = variance of the Laplacian
   (an edge filter) on a grey copy resized to 512 px. Sharp images have
   many strong edges, so a high score. The threshold is chosen by hand
   after `--inspect` prints the score percentiles.
3. **Near-duplicates** are dropped. Each image gets a perceptual hash (a
   64-bit fingerprint). Within the same class, an image whose hash differs
   from an already kept one by 4 bits or fewer is a duplicate. This matters
   most for video frames.
4. **Resize by letterboxing** (`imageops.letterbox`): scale so the longer
   side is 128 px, pad the rest with black. A plain resize would squash a
   long banknote into a square and distort its patterns. Phone rotation
   (EXIF) is fixed first.

Before/after examples for the report are saved to `data/examples/`.

### 3.4 Splitting by session (`split.py`)

Frames from one video, or photos from one sitting, are almost identical.
If some went to train and some to test, the model would be tested on
near-copies of its training images, and the score would look better than
it is (data leakage). So **whole sessions** go to exactly one split, using
`StratifiedGroupKFold` (groups = sessions, class shares kept similar).

- About 70% of sessions go to train, 15% to validation, 15% to test.
- The **test set is frozen** the first time it is created
  (`data/splits/test.csv`). Later data versions (v2) get new train/val
  splits but the same test set, so every row of the comparison table is
  measured on the same images.
- The script asserts that no session appears in two splits.

## 4. Models

All models predict one of 9 classes: 8 denominations + `not_banknote`.

| # | Model | Built by | Idea |
|---|---|---|---|
| 1 | Majority class | team | Always predicts the most common class: the score of "learning nothing" |
| 2 | k-NN on colour histograms | team, NumPy (`knn.py`) | HSV histogram (12×4×4 bins, black padding ignored); vote of the k nearest training images. Tests how far colour alone goes |
| 3 | HOG + linear SVM | features: team; SVM: scikit-learn | Edge-direction histogram on a 64 px grey image: shape without colour |
| 4–7 | **SomNet** CNN | team, PyTorch (`model.py`) | Learns colour and shape together, from scratch |
| 8 | MobileNetV2 fine-tuned | reused (ImageNet weights) | Reference only: how far our CNN is from a strong pretrained network |

For k-NN and SVM, `k` and `C` are chosen on the **validation** set; only the
chosen value is run on test.

### 4.1 SomNet architecture

```
input            3 × 128 × 128   (letterboxed, normalised)
block 1          [conv 3×3 → BatchNorm → ReLU] ×2 → maxpool    32 × 64 × 64
block 2          same                                          64 × 32 × 32
block 3          same                                         128 × 16 × 16
global avg pool                                               128
dropout 0.3 → linear                                            9 scores
```

About 290 000 parameters. Each block doubles the channels and halves the
resolution: early layers see colours and edges, later ones larger patterns
such as portraits and digits. Global average pooling replaces a large fully
connected layer, which keeps the model small and limits overfitting.
`--blocks 4` adds a fourth block (experiment 7).

### 4.2 Training (`train.py`)

| Setting | Value | Why |
|---|---|---|
| Loss | cross-entropy, label smoothing 0.05 | Smoothing keeps confidences honest, which helps the threshold |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4 | Standard, stable |
| Schedule | cosine over the epochs | Big steps first, fine steps at the end |
| Batch / epochs | 64 / up to 40 | Fits a laptop |
| Early stopping | 8 epochs without validation improvement | Stops before overfitting |
| Checkpoint | epoch with the best **validation macro-F1** | Selection never looks at test |
| Class weights | optional `--class-weights` | If some classes have fewer images |

**Augmentation** (training only, `--augment`): 0° or 180° rotation (a note
can be upside down), ±15° rotation, random crop of 60–100%, perspective,
brightness / contrast / saturation changes. **Not used**: horizontal flip
(a mirrored banknote does not exist) and strong hue shifts (colour is a key
difference between notes).

The checkpoint stores the weights, the architecture settings, the class
list, the normalisation values and the image size, so the app can rebuild
exactly the same model and preparation.

## 5. Evaluation and the confidence threshold (`evaluate.py`)

Every experiment appends one row to `experiments.csv`:
validation macro-F1 (for **choosing**), test accuracy and macro-F1 (for
**reporting**), milliseconds per image and model size.

**Macro-F1** is the F1 score averaged equally over the 9 classes, so a rare
class counts as much as a common one.

For the final model `--choose-threshold` does this on the **validation** set:

1. For each threshold from 0.00 to 0.99, the model "answers" only photos
   whose top probability is at least the threshold.
2. It measures the share of photos answered, the accuracy on answered
   photos, and the **dangerous-error rate**: a wrong denomination stated
   with confidence (a `not_banknote` prediction is not dangerous).
3. It keeps the **lowest** threshold whose accuracy on answered photos
   reaches the target (default 99%).
4. It reports the same numbers once on test and saves the threshold to
   `models/<name>.threshold.json`, which the app reads.

It also saves the confusion matrix, a grid of misclassified test images,
the threshold curve, and test accuracy per recorded condition (lighting,
background, phone, side) for the robustness section of the report.

## 6. The app

### 6.1 One prediction, step by step (`app/bot.py`)

1. The user sends a photo (compressed) or an image file. The bot downloads
   the largest version Telegram has.
2. It opens the image with Pillow; an unreadable or huge file gets
   "could not open the image".
3. `Predictor.predict` (`src/inference.py`) prepares it with **the same
   functions as training** (`imageops.letterbox`, same normalisation) and
   runs SomNet. This runs in a separate thread so the bot stays responsive.
4. Decision:
   - top probability below the threshold → "please retake";
   - predicted `not_banknote` → "this is not a banknote";
   - otherwise → "This is 50 000 so'm" + the voice file
     `app/audio/<lang>/<label>.ogg`, if it exists.
5. Text, stickers, voice and other files get "please send a photo". Any
   other error is logged and the user gets a short error message.

The model is loaded once at start-up and never retrained. The bot uses long
polling, so it runs on a laptop with internet and needs no server.

### 6.2 Offline backup (`app/web_demo.py`)

A local Flask page with the same `Predictor` and the same replies, for a
room without internet.

## 7. File map

| File | Role |
|---|---|
| `src/config.py` | Paths, class list, image size, normalisation, seed |
| `src/extract_frames.py` | Videos → frames named like photos |
| `src/make_metadata.py` | File names → `data/metadata.csv` |
| `src/imageops.py` | Shared image functions: load + EXIF fix, letterbox, blur score |
| `src/preprocess.py` | Cleaning pipeline and before/after examples |
| `src/split.py` | Session-based split, frozen test set |
| `src/stats.py` | Mean/std of the train split for normalisation |
| `src/data.py` | Loading splits; augmentation; PyTorch dataset |
| `src/features.py` | Colour histogram and HOG features |
| `src/knn.py` | k-NN written in NumPy |
| `src/baselines.py` | Experiments 1–3 |
| `src/model.py` | SomNet |
| `src/train.py` | Training loop, early stopping, curves |
| `src/evaluate.py` | Test metrics, threshold, error analysis |
| `src/inference.py` | Load checkpoint, `Predictor` used by the app |
| `src/reference_mobilenet.py` | Experiment 8 (reused model) |
| `src/make_table.py` | Comparison table for slides and report |
| `src/metrics.py` | Metrics and the experiment log |
| `app/bot.py` | Telegram bot |
| `app/messages.py` | Bot texts in Uzbek, Russian, English |
| `app/web_demo.py` | Offline web demo |
| `scripts/make_synthetic_data.py` | Fake images to test the code (not for results) |

## 8. Key decisions and why

- **Own data, own CNN.** The course values models and data built by the
  team; the pretrained model is kept as a labelled reference only.
- **Split by session, frozen test set.** Avoids leakage and keeps the
  comparison fair across data versions.
- **Select on validation, report on test.** Choosing by test score would
  make the reported number too optimistic.
- **Letterbox, not resize; one shared preparation function.** Keeps the
  banknote's shape, and guarantees the app feeds the model the same kind of
  input it was trained on.
- **Confidence threshold.** For a blind user, "please retake" is safer than
  a confident wrong denomination.
- **Video frames + duplicate filter.** Fast collection without flooding the
  dataset with identical images.
