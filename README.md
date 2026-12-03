# SomSight — Uzbek banknote recognizer for visually impaired people

Send a photo of an Uzbek so'm banknote to a Telegram bot and it answers with
the denomination, as text and as a voice message. If the photo is unclear, or
is not a banknote, it asks you to retake it.

Team project, Artificial Intelligence [202602-SOC4040], IUT, Fall 2026.
Team **Apex**:

| Code in file names | Member | ID | Role |
|---|---|---|---|
| A | Karimov Afzalbek (team leader) | U2310132 | data collection, labels, splits |
| B | Khikmatov Ilyos | U2310284 | cleaning pipeline, baselines |
| C | Xolmatov Jaloliddin | U2310289 | CNN, training, experiments |
| D | Mahmudov Lutfullo | U2310161 | Telegram bot, deployment |

<!-- screenshot of the bot here: docs/bot.png -->

How the project works inside (data, models, threshold, bot): see [LOGIC.md](LOGIC.md).

## Run the demo

```bash
git clone <repo-url> && cd somsight
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env          # put your bot token from @BotFather into BOT_TOKEN
python -m app.bot             # Telegram bot (needs internet)
python -m app.web_demo        # offline backup: open http://127.0.0.1:5000
```

The trained model is `models/best.pt`, and its confidence threshold is in
`models/best.threshold.json`. The app only loads the model; it never retrains it.

## Pipeline

| Step | Command | Output |
|---|---|---|
| 1. Collect photos, name them `{label}_{side}_{member}_{session}_{n}.jpg`, e.g. `50000_front_A_s01_0001.jpg` (member = A/B/C/D above, no underscores) | — | `data/raw/` |
| 1b. (faster) Film 30–40 s videos named `{label}_{side}_{member}_{session}.mp4` in `data/videos/`, then cut them into frames | `python -m src.extract_frames --fps 2.5` | `data/raw/` |
| 2. Build metadata | `python -m src.make_metadata` | `data/metadata.csv` |
| 3. Choose blur threshold | `python -m src.preprocess --inspect` | blur score percentiles |
| 4. Clean + resize | `python -m src.preprocess --blur-threshold 60` | `data/processed/`, `data/examples/`, `reports/cleaning_report.txt` |
| 5. Split by session (test set is frozen) | `python -m src.split --tag v1` | `data/splits/` |
| 6. Normalisation stats | `python -m src.stats --tag v1` → paste into `src/config.py` | |
| 7. Baselines (exp. 1–3) | `python -m src.baselines --tag v1` | `experiments.csv`, confusion matrices |
| 8. Own CNN (exp. 4–7) | `python -m src.train --tag v1 --name cnn3_aug --augment --exp-id 5 --what "+ augmentation"` | `models/`, `reports/curve_*.png` |
| 9. Reference model (exp. 8, reused) | `python -m src.reference_mobilenet --tag v2` | row in `experiments.csv` |
| 10. Final model + threshold | `python -m src.evaluate --ckpt models/<best>.pt --tag v2 --choose-threshold` then copy to `models/best.pt` and `models/best.threshold.json` | `reports/threshold_*.png`, `errors_*.jpg`, `robustness_*.csv` |
| 11. Comparison table | `python -m src.make_table` | markdown table for slides/report |

Every experiment uses the same frozen test set and the same metric
(macro-F1). The final model is **selected by validation macro-F1** and
**reported on test**.

To try the code before the real photos exist, generate fake data with
`python scripts/make_synthetic_data.py`. It is for testing only, so delete
`data/raw`, `data/processed` and `data/splits` afterwards.

## Repository layout

```
src/        data pipeline, baselines, CNN, training, evaluation
app/        Telegram bot, offline web demo, messages, voice files
data/       metadata.csv, splits, before/after cleaning examples (photos themselves: shared Drive)
models/     best.pt + best.threshold.json
reports/    plots and tables used in the report
scripts/    helper scripts (synthetic test data)
```

## Dataset

_Fill in: number of photos per class, number of sessions, phones used,
conditions covered, link to the shared Drive folder. Paste the numbers from
`reports/cleaning_report.txt`._

## What we built and what we reused

| Component | Built by the team | Reused |
|---|---|---|
| Dataset (photos, labels, metadata) | ✔ | |
| Cleaning pipeline (blur filter, de-duplication, letterbox, session split) | ✔ | OpenCV, imagehash, scikit-learn `StratifiedGroupKFold` |
| k-NN classifier | ✔ (NumPy) | |
| HOG + SVM baseline | feature pipeline | scikit-image HOG, scikit-learn LinearSVC |
| SomNet CNN (architecture, training loop, augmentation, threshold) | ✔ | PyTorch / torchvision layers and optimizers |
| MobileNetV2 reference | fine-tuning script | torchvision MobileNetV2 + ImageNet weights |
| Telegram bot, web demo, voice messages | ✔ | python-telegram-bot, Flask |
| Initial code scaffold | reviewed, adapted and extended by the team | _AI assistant (Claude): say exactly which parts it produced_ |

## Known limitations

_Fill in from your results, for example: one banknote per photo only;
accuracy drops in dim light; photos are compressed when sent through
Telegram; not tested with a phone that was not in the training data; the
Uzbek voice messages were recorded by the team._
