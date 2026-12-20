# DSSC5113 Final Project (Option A): how much does an ad classifier lose on real phone photos?

**Research question:** How much does an image classifier lose when it moves from web images of advertising to my own phone photos of real advertising in Almaty, and can it tell when it is unsure?

**Hypothesis (written before the experiments):**
1. Macro-F1 will drop clearly on my phone photos (angle, glare, distance, clutter).
2. Fine-tuned pretrained models will lose less than models trained from scratch.
3. Temperature scaling will lower the calibration error (ECE) on the phone photos.
4. Strong augmentation will reduce the drop.

## Task
Classify a photo of outdoor advertising in Almaty by the **content of the advertisement** (6 classes).

| class | meaning | phone test photos |
|---|---|---|
| `retail` | shops, clothing, electronics, marketplaces, promotions, banners with several brands | 45 |
| `food_drink` | restaurants, cafes, food, drinks, supermarkets | 31 |
| `finance` | banks, loans, installments, pawnshops | 20 |
| `restricted` | betting, casino, lottery, tobacco and similar age-restricted products | 9 |
| `other_ads` | beauty and health, education, events, real estate, repair and other services, telecom, government and social ads, holidays, charity | 68 |
| `no_ad` | signs and wayfinding, photos without a readable advertisement | 34 |

Total: 207 phone photos. The `restricted` class is small (9 photos), so its metrics are noisy; this is reported as a limitation.

## Labeling rules
- **Main offer rule:** the class is decided by the main product or service on the banner. Example (to be filled in): a phone shop banner that mainly advertises an installment plan is `finance`; if the phone itself is the main message it is `retail`.
- **Several brands on one banner** go to `retail`.
- **Not an advertisement or unreadable** (road signs, emergency exits, blurred photos) go to `no_ad`.
- Test labels were assigned by hand, first with 24 detailed categories (column `category` in `labels.csv`), then merged into the 6 classes above (the mapping is in `notebooks/01_data.ipynb`).
- TODO before the defense: add 2-3 labeled example photos per class and list the ambiguous cases I met.

## Data
| split | source | labels |
|---|---|---|
| test (207 photos) | my own phone photos in Almaty, `data/testing_almaty/` + `labels.csv` | by hand |
| train / val (80/20) | Google Images, Mapillary, dooh.ru (manual search), Roboflow, own search for betting ads | part by hand (betting), part automatic (CLIP zero-shot, see below) |

- The test set was pushed to GitHub **before any training** and is never changed afterwards (see the commit history). Repository copies are resized to 1024 px and have no EXIF/GPS. Original files with metadata are kept offline and will be shown at the defense.
- Training images are **not** stored in git. `metadata/split.csv` lists every training file with its class, split and group.
- Automatic labels: most training images came from one large folder and were sorted into classes with CLIP zero-shot (text prompts, confidence at least 0.5; the rest went to a `_check` folder and was not used). The log is in `metadata/clip_autolabels.csv`. I checked samples of every class by eye. Automatic training labels are a limitation: some are wrong.
- Sources are listed in `metadata/sources.csv` (URL, license, author for CC BY). TODO: fill in.
- Leakage control: exact duplicates (md5) are removed; near-duplicates (same ad, same GPS point in Roboflow files) form a group and always stay in one split. Test photos are my own and never come from the training sources.
- No faces, names, phone numbers or car plates in published images (blurred before commit).

## Models (3 seeds each: 1, 2, 3)
| name | what it is |
|---|---|
| `cnn_scratch` | small CNN from scratch (baseline) |
| `resnet18_scratch` | ResNet-18, random weights |
| `resnet18_ft` | ResNet-18, ImageNet weights, all layers fine-tuned |
| `efficientnet_b0_ft`, `convnext_tiny_ft`, `vit_small_ft`, `mobilenetv3_small_ft` | other fine-tuned models |

Extra experiments on ResNet-18, one change each: `resnet18_linear_probe` (only the last layer), `resnet18_ft_aug_none`, `resnet18_ft_aug_strong`, `resnet18_ft_ls01` (label smoothing 0.1).

**Training:** AdamW, cosine schedule, 15 epochs, cross-entropy loss, balanced sampling of the batches, no horizontal flip (ads contain text). Everything is chosen on validation; the phone test set is evaluated once, at the end.

## Evaluation
- Main comparison: `resnet18_ft` vs `resnet18_scratch` on the phone photos. Metric: macro-F1. Confidence interval: paired bootstrap over the same photos (2000 resamples, 95%).
- Domain drop = validation macro-F1 minus phone macro-F1, one 95% CI (validation and phone sets resampled independently).
- Calibration: reliability diagram and ECE before/after temperature scaling (temperature fitted on validation only).
- Selective prediction: coverage vs accuracy; the confidence threshold is chosen on validation.
- Failure gallery: at least 12 errors grouped by cause (light, angle, background, look-alike class, label error); Grad-CAM for the final ResNet-18.
- Results: _TODO after the runs (tables are in `results/`)._

## How to run
Everything is in Jupyter notebooks (Google Colab, GPU). Expected folder on Google Drive (`dl_ads/`):
```
data/pool/<class>/       training images, one folder per class
data/testing_almaty/     phone test photos + labels.csv
originals/               original phone photos (not in git)
notebooks/               the notebooks below
```
Run in this order:
1. `01_data.ipynb`: test photos, labels, automatic sorting, train/val split, data checks.
2. `02_train.ipynb`: all models and experiments, 3 seeds. Every run is appended to `results/experiment_log.csv`, including failed ones.
3. `03_evaluate.ipynb`: predictions, metrics with confidence intervals, calibration, failures. Run once at the end.
4. `04_demo.ipynb`: web demo (upload, camera or clipboard; `restricted` is blurred).

Saved predictions for every reported number: `results/predictions/`.

## Reproducibility
Seeds 1, 2, 3 are fixed. Library versions are pinned in `requirements.txt`; the hardware (Colab GPU) and versions are written to the experiment log. Trained weights: _TODO link_.

## Negative result
_TODO: one experiment that did not work and why._

## AI-use statement
_TODO: which tools I used (Claude chat), for what, and that I checked and understood the code. The report ends with the full statement._