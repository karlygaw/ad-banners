# DSSC5113 Final Project (Option A): how much does an ad classifier lose on real phone photos?

**Author:** Karlygash Ussen · **Course:** DSSC5113 Deep Learning · **Instructor:** Aidyn Abirov

**Research question:** How much does an image classifier lose when it moves from web images of advertising to my own phone photos of real advertising in Almaty, and can it tell when it is unsure?

| Link | What |
|---|---|
| `report.pdf` | the 1-2 page report (source: `main.tex`) |
| https://3eaa35f5f655bf46bd.gradio.live/ | Gradio web demo. **Temporary link**: it works only while the Colab notebook `04_demo.ipynb` is running. If it is down, run the notebook and use the new link it prints (see [Demo](#demo-gradio)) |
| `extension/` | AdMind browser extension (beta), see [Browser extension](#browser-extension-admind) |
| https://drive.google.com/drive/folders/1xVdXE1l9Jcpqlk9R3NOr_VVWPKhBcHr3?usp=drive_link | trained weights (Google Drive / Hugging Face; too big for git) |

---

## 1. Hypothesis (written before the experiments)

1. Macro-F1 will drop clearly on my phone photos (angle, glare, distance, clutter).
2. Fine-tuned pretrained models will lose less than models trained from scratch.
3. Temperature scaling will lower the calibration error (ECE) on the phone photos.
4. Strong augmentation will reduce the drop.

**Status after the experiments** (details in the report):

| # | Result |
|---|---|
| 1 | **Confirmed.** Every trained model loses 0.22-0.63 macro-F1 on phone photos. |
| 2 | **Partly supported** (earlier run). Fine-tuned ResNet-18 is better on phone photos (0.114 vs 0.066, paired difference +0.049, 95% CI [0.014, 0.082]), but both are very low, and its domain drop is *larger* (0.460 vs 0.311) because its validation F1 is much higher. |
| 3 | **Not supported.** ECE on phone photos: 0.446 before, 0.478 after temperature scaling (T = 0.88 fitted on validation). |
| 4 | **Not supported** (earlier run). Strong augmentation: phone F1 0.102 vs 0.114 with standard augmentation (intervals overlap). The drop is smaller (0.420) only because validation F1 is lower (0.523). |

## 2. Results (phone test set, 207 photos)

The project has two runs. The **earlier run** (`results/`, `runs/`) is the main comparison required by the task: fine-tuned vs from-scratch. The **second run** (`results_v2/`, `runs_v2/`) was added after seeing that every model was poor on phone photos: image, OCR text, fusion, CLIP probe and a keyword rule. The design of the second run was influenced by the phone results of the earlier run (stated as a limitation); the validation and test sets did not change.

### 2.1 Earlier run: fine-tuned vs from scratch (main comparison)

Mean ± std over 3 seeds; 95% CI by bootstrap over the phone photos (2000 resamples, macro-F1 averaged over the 3 seeds in each resample). Domain drop = validation F1 minus phone F1, validation and phone sets resampled independently.

| Model | Val F1 | Phone F1 | Phone 95% CI | Domain drop [95% CI] |
|---|---|---|---|---|
| `cnn_scratch` | 0.406 ± 0.014 | 0.102 ± 0.013 | [0.074, 0.127] | 0.305 [0.233, 0.373] |
| `resnet18_scratch` | 0.377 ± 0.023 | 0.066 ± 0.030 | [0.045, 0.086] | 0.311 [0.242, 0.373] |
| **`resnet18_ft`** | 0.574 ± 0.014 | 0.114 ± 0.006 | [0.082, 0.145] | 0.460 [0.381, 0.536] |
| `efficientnet_b0_ft` | 0.550 ± 0.021 | 0.131 ± 0.038 | [0.099, 0.163] | 0.418 [0.338, 0.496] |
| `convnext_tiny_ft` | 0.602 ± 0.032 | 0.138 ± 0.059 | [0.106, 0.169] | 0.464 [0.383, 0.535] |
| `vit_small_ft` (best on val) | 0.631 ± 0.035 | 0.118 ± 0.017 | [0.089, 0.148] | 0.513 [0.433, 0.585] |
| `mobilenetv3_small_ft` | 0.540 ± 0.027 | 0.130 ± 0.018 | [0.099, 0.160] | 0.410 [0.333, 0.481] |
| `resnet18_linear_probe` | 0.531 ± 0.019 | 0.128 ± 0.008 | [0.082, 0.173] | 0.404 [0.321, 0.487] |
| `resnet18_ft_aug_none` | 0.541 ± 0.022 | 0.101 ± 0.014 | [0.069, 0.133] | 0.440 [0.355, 0.522] |
| `resnet18_ft_aug_strong` | 0.523 ± 0.015 | 0.102 ± 0.017 | [0.075, 0.130] | 0.420 [0.343, 0.491] |
| `resnet18_ft_ls01` | 0.546 ± 0.007 | 0.119 ± 0.008 | [0.088, 0.151] | 0.427 [0.344, 0.501] |

**Main comparison (paired bootstrap on the same phone photos):** `resnet18_ft` minus `resnet18_scratch` = **+0.049 macro-F1, 95% CI [0.014, 0.082]**. The interval excludes 0, but the effect is small and both models are very low on phone photos. The fine-tuned model has the larger domain drop only because its validation F1 is much higher.

### 2.2 Second run: image, text and rules

Mean ± std over 3 seeds; 95% CI from bootstrap over the phone photos (2000 resamples). Domain drop = validation macro-F1 minus phone macro-F1. 95% CI from bootstrap over the phone photos (2000 resamples). Domain drop = validation macro-F1 minus phone macro-F1.

| Model | Val F1 | Phone F1 | Phone 95% CI | Domain drop [95% CI] |
|---|---|---|---|---|
| `kw_rules` (keywords in OCR text, no training) | 0.189 | 0.394 | [0.293, 0.473] | -0.205 [-0.301, -0.087] |
| **`clip_probe` (final model)** | 0.822 | 0.189 | [0.146, 0.233] | 0.633 [0.538, 0.713] |
| `xlmr_text` | 0.421 ± 0.039 | 0.141 ± 0.014 | [0.104, 0.177] | 0.280 [0.202, 0.350] |
| `kaz_text` | 0.359 ± 0.010 | 0.136 ± 0.006 | [0.095, 0.176] | 0.223 [0.146, 0.293] |
| `fusion_xlmr` | 0.585 ± 0.028 | 0.120 ± 0.029 | [0.088, 0.149] | 0.466 [0.373, 0.540] |
| `vit_small_img` | 0.559 ± 0.013 | 0.104 ± 0.008 | [0.075, 0.134] | 0.455 [0.371, 0.527] |
| `fusion_kaz` | 0.563 ± 0.021 | 0.098 ± 0.011 | [0.068, 0.128] | 0.465 [0.380, 0.539] |

The final model was selected by validation macro-F1 only. `clip_probe` and `kw_rules` have 1 seed.

Short summary: in both runs the classifier loses a lot under the shift (final model: 0.822 → 0.189), it is overconfident on phone photos (selective prediction does not help: at the validation threshold 0.67 it answers 56.5% of photos with 27.4% accuracy), and a keyword rule without training beats every trained model on phone photos.

## 3. Task and classes

Classify a photo of outdoor advertising in Almaty by the **content of the advertisement** (6 classes).

| class | meaning | train | val | phone test |
|---|---|---|---|---|
| `retail` | shops, malls, clothing, electronics, marketplaces, promotions, banners with several brands | 81 | 20 | 45 |
| `food_drink` | restaurants, cafes, delivery, food, drinks, supermarkets | 170 | 42 | 31 |
| `finance` | banks, loans, installments, insurance, pawnshops | 69 | 17 | 20 |
| `restricted` | betting, casino, lottery, tobacco and similar age-restricted products | 98 | 25 | 9 |
| `other_ads` | beauty and health, education, events, real estate, services, telecom, government and social ads, holidays, charity | 41 | 10 | 68 |
| `no_ad` | signs and wayfinding, street scenes and photos without a readable advertisement | 182 | 45 | 34 |
| **total** | | **641** | **159** | **207** |

The `restricted` test class has only 9 photos, so its metrics are very noisy. In training, `restricted` is mostly betting, in the test set it is lottery and tobacco: this is a class mismatch.

## 4. Labeling rules

- **Main offer rule:** the class is decided by the main product or service on the banner.
- **Several brands on one banner** go to `retail`.
- **Not an advertisement or unreadable** (road signs, emergency exits, blurred photos, storefronts without an ad) go to `no_ad`.
- Test labels were assigned by hand, first with 24 detailed categories (column `category` in `data/testing_almaty/labels.csv`), then merged into the 6 classes (mapping in `notebooks/01_data.ipynb`).

**Ambiguous cases and how I decided** (_TODO: fill in with real photos from the test set; 2-3 per class are also needed_):

| case | file | decision | why |
|---|---|---|---|
| phone shop banner mainly advertising an installment plan |![alt text](image.png) `IMG_3045.jpg
`_ | `finance` | the main offer is the installment |
| phone shop banner where the phone is the main message | ![alt text](image-1.png) | `retail` | the main offer is the product |
| ![alt text](image-2.png): kiosk that looks like a gambling machine_ |


## 5. Data

| split | source | labels |
|---|---|---|
| test (207 photos) | my own phone photos in Almaty (winter, dusk, indoors, angles), `data/testing_almaty/` | by hand |
| train / val (80/20) | Google Images, Mapillary, dooh.ru (manual search), Roboflow, own search for betting ads | part by hand (betting), part automatic (CLIP zero-shot) |

- **Test set history.** The test set was pushed to GitHub **before any training** and was never changed afterwards (see the commit history). Repository copies are resized to 1024 px and have no EXIF/GPS. Original files with metadata are kept offline (`originals/`, not in git) and will be shown at the defense.
- **Training images are not in git** (licenses and size). `metadata/split.csv` lists every training file with its class, split and group. Sources, licenses and authors are in `metadata/sources.csv`.
- **Automatic labels.** Most training images came from one large folder and were sorted by CLIP zero-shot (text prompts, confidence at least 0.5; the rest went to a `_check` folder and was not used). The log is in `metadata/clip_autolabels.csv`. I checked samples of every class by eye, but some automatic labels are wrong. This also favors the CLIP-based model on validation (its features agree with CLIP-made labels).
- **OCR text.** For every image the text was read with EasyOCR (ru+en) and Tesseract (kaz+rus+eng) and merged. Phone photos give longer and noisier text than web images (26.1 vs 14.9 words per image), which is a second domain shift.
- **Keyword labeling of 762 uncertain web images** (kk/ru/en dictionary on the OCR text) found at least two keywords for only 2 images, so the training set practically did not change (`other_ads`: 40 → 41).
- **Leakage control.** Exact duplicates (md5) are removed; near-duplicates (same ad, same GPS point in Roboflow files) form a group and always stay in one split; test photos are my own and never come from the training sources. The test set is not used for any choice: model, threshold and temperature are chosen on validation.
- **Privacy.** No faces, names, phone numbers or car plates in published images (blurred before commit).

## 6. Repository structure

```
README.md                 this file
requirements.txt          pinned library versions
common.py                 shared code (data loading, metrics, calibration, ...)
main.tex, report.pdf      the report
notebooks/                01_data, 02_train, 03_evaluate, 04_demo (Colab)
metadata/                 split.csv, sources.csv, clip_autolabels.csv
data/testing_almaty/      207 phone test photos + labels.csv   (in git)
results/                  earlier run: experiment_log.csv, predictions/*.npz, main_table.csv, figures/
results_v2/               second run: experiment_log.csv, predictions/, failure_causes.csv, tables
extension/                AdMind browser extension
figures/                  figures used in the report
```

Not in git (kept on Google Drive or offline): `data/pool/` (training images), `originals/` (phone photos with metadata), `runs/` and `runs_v2/` (checkpoints; weights are linked at the top), `.gradio/` and `__pycache__/` (caches).

## 7. Models and training

### Second run (image, text, rules)

| name | what it is |
|---|---|
| `vit_small_img` | ViT-Small/16, ImageNet weights, fine-tuned, image only |
| `xlmr_text`, `kaz_text` | OCR text only: XLM-RoBERTa-base, Kaz-RoBERTa-Conversational |
| `fusion_xlmr`, `fusion_kaz` | ViT-Small image features + text features in one head; modality dropout (25%), token dropout (15%) |
| `clip_probe` | frozen CLIP ViT-B/32 image features + logistic regression (regularization chosen on validation, balanced class weights) |
| `kw_rules` | no training: class with the most keywords in the OCR text (no keywords → `no_ad`) |

**Training (second run):** cross-entropy with label smoothing 0.1, AdamW (weight decay 0.05), cosine schedule, 10-12 epochs with early stopping (patience 5), separate learning rates for backbone and head, balanced sampling of batches, augmentation preset `phone`, no horizontal flip (ads contain text), best epoch by validation macro-F1, seeds 1, 2, 3.

### Earlier run (main comparison, notebook `02_train.ipynb`)

11 experiments × 3 seeds, one change at a time relative to `resnet18_ft`:

| name | what it is | lr |
|---|---|---|
| `cnn_scratch` | small CNN from scratch: 4 blocks conv-BatchNorm-ReLU-MaxPool (32, 64, 128, 256 channels), global average pooling, dropout 0.3, linear layer | 1e-3 |
| `resnet18_scratch` | ResNet-18, random weights | 1e-3 |
| `resnet18_ft` | ResNet-18, ImageNet weights, all layers fine-tuned (reference) | 3e-4 |
| `efficientnet_b0_ft`, `mobilenetv3_small_ft` | other fine-tuned CNNs | 3e-4 |
| `convnext_tiny_ft`, `vit_small_ft` | fine-tuned ConvNeXt-Tiny, ViT-Small/16 | 1e-4 |
| `resnet18_linear_probe` | only the last layer trained | 1e-3 |
| `resnet18_ft_aug_none` / `_aug_strong` | no augmentation / strong (perspective, rotation, blur, erasing) | 3e-4 |
| `resnet18_ft_ls01` | label smoothing 0.1 | 3e-4 |

Training: input 224×224, cross-entropy (no label smoothing except `_ls01`), AdamW (weight decay 0.01), cosine schedule, 15 epochs, mixed precision, balanced sampling of batches, standard augmentation (random resized crop 0.6-1, color jitter, 10% grayscale), no horizontal flip, best epoch by validation macro-F1, deterministic seeds 1, 2, 3. Every run is appended to `results/experiment_log.csv`; per-run history in `runs/<name>_s<seed>/history.csv`.

## 8. Evaluation

- **Main metric:** macro-F1 on the phone photos, 95% CI by bootstrap over the same photos (2000 resamples); differences between two models use the paired bootstrap.
- **Domain drop** = validation macro-F1 minus phone macro-F1, one 95% CI (validation and phone sets resampled independently in each iteration).
- **Calibration:** reliability diagram and ECE before and after temperature scaling (T fitted on validation logits only).
- **Selective prediction:** coverage vs accuracy; threshold 0.67 chosen on validation (lowest threshold with validation accuracy at least 0.90 and coverage at least 20%).
- **Failure gallery:** the 12 most confident errors, grouped by cause (light, angle, background, look-alike class, label error) in `results_v2/failure_causes.csv`.
- Saved predictions for every reported number: `results/predictions/` (earlier run) and `results_v2/predictions/` (second run).

## 9. How to run

### Setup
Everything runs in Google Colab (GPU). Put the project on Google Drive in `dl_ads/` with this layout:
```
data/pool/<class>/       training images, one folder per class (not in git)
data/testing_almaty/     phone test photos + labels.csv
notebooks/               the notebooks below
```
Install the libraries in the first cell: `pip install -r requirements.txt`.

### Notebooks (run in this order)
1. `01_data.ipynb`: test photos, labels, OCR, automatic sorting, train/val split, data checks.
2. `02_train.ipynb`: earlier run, all 11 experiments × 3 seeds. Every run (also failed ones) is appended to `results/experiment_log.csv`. _TODO: name of the notebook / script of the second run (OCR, text, fusion, CLIP probe) and its log `results_v2/experiment_log.csv`._
3. `03_evaluate.ipynb`: predictions, metrics with CIs, the main paired comparison, calibration, selective prediction, failures. **Run once, at the end.**
4. `04_demo.ipynb`: Gradio demo.

### Reproduce a reported number from saved predictions

Earlier run: each file `results/predictions/<model>_s<seed>_<split>.npz` holds `logits`, `y`, `paths` (split = `val` or `test`).
```python
import numpy as np

def macro_f1(y, p, k=6):                       # same function as in 03_evaluate.ipynb
    tp = np.bincount(y[y == p], minlength=k)
    total = np.bincount(y, minlength=k) + np.bincount(p, minlength=k)
    return float((2 * tp[total > 0] / total[total > 0]).mean())

def phone_f1(model):                           # mean over seeds 1, 2, 3
    out = []
    for seed in (1, 2, 3):
        d = np.load(f"results/predictions/{model}_s{seed}_test.npz")
        out.append(macro_f1(d["y"], d["logits"].argmax(1)))
    return np.mean(out)

print(phone_f1("resnet18_ft"), phone_f1("resnet18_scratch"))   # 0.114  0.066

# paired bootstrap of the difference (same resampled photos for both models)
y = np.load("results/predictions/resnet18_ft_s1_test.npz")["y"]; n = len(y)
idx = np.random.default_rng(0).integers(0, n, (2000, n))
def preds(model): return [np.load(f"results/predictions/{model}_s{s}_test.npz")["logits"].argmax(1) for s in (1, 2, 3)]
a, b = preds("resnet18_ft"), preds("resnet18_scratch")
diff = [np.mean([macro_f1(y[i], p[i]) for p in a]) - np.mean([macro_f1(y[i], p[i]) for p in b]) for i in idx]
print(np.percentile(diff, [2.5, 97.5]))                         # [0.014 0.082]
```
Second run: _TODO: add the same kind of snippet for `clip_probe` once the file names in `results_v2/predictions/` are fixed._

### Demo (Gradio)
Public link: https://3eaa35f5f655bf46bd.gradio.live/ (temporary; if it does not open, start the demo yourself).

Start it yourself: open `notebooks/04_demo.ipynb` in Colab, choose a GPU runtime, run all cells. The last cell prints a local and a public `*.gradio.live` link. Keep the notebook running while the link is used.

Use:
1. Upload a photo, take one with the camera, or paste it from the clipboard.
2. Press Submit.
3. The app finds banners and signs (zero-shot detector OWLv2) and classifies each banner. Banners of the class `restricted` are blurred. Temperature T and the confidence threshold are the ones fitted on validation.
4. Download the result (one photo, or a zip for many photos).

The final model uses images only, so OCR is not run in the demo.

### Browser extension (AdMind)
AdMind (BETA) is a Chrome extension "Advertising Scanner": a second way to use the system without Colab.

Install:
1. Open `chrome://extensions` and turn on **Developer mode**.
2. Press **Load unpacked** and select the `extension/` folder of this repository.
3. Pin the AdMind icon to the toolbar.

Use:
1. Open a web page.
2. Click the AdMind icon and press **Analyze current page**.
3. The popup shows **Detected category** and **Confidence**. If nothing is found, it says "No known technique detected"; this does not guarantee that the content is safe.

_TODO: one line on what the extension calls (a local script, the Gradio API, a server?) and what must be running for it to work._

## 10. Reproducibility

Seeds 1, 2, 3 are fixed. Library versions are pinned in `requirements.txt`; hardware (Colab GPU) and versions are written to `results/experiment_log.csv` and `results_v2/experiment_log.csv`. Trained weights: _TODO link_.

## 11. Negative result

Reading the text on the banner did not fix the shift. Fusion of image and text is not better than the image alone (0.120 and 0.098 vs 0.104 phone F1), and the best trained model (0.189) is far below a keyword rule that needs no training (0.394). Likely reasons: OCR on phone photos is noisy, the training set is small, and the models learn the source of the image instead of the content of the advertisement. In the earlier run, bigger fine-tuned models and strong augmentation did not help either: all models stay at a phone macro-F1 of 0.07-0.14.

## 12. Limitations

In the earlier run every model is near the bottom of the scale on phone photos (macro-F1 0.07-0.14), so differences between models are small; the second run was designed after seeing these phone results. Small and noisy training data; only 9 `restricted` test photos; partly automatic training labels (CLIP-made labels favor the CLIP model on validation); `restricted` means betting in training but lottery and tobacco in the test set; noisy OCR; one test set from one city and one season (winter). Validation F1 is the maximum over epochs, so the domain drop may be slightly overestimated.

## 13. AI-use statement

I used ChatGPT, Gemini and Claude (chat) to explain concepts, suggest and review code, debug errors, and draft the report and slides. No coding agents were used. I ran all experiments myself, labeled the test set by hand, and I checked the code and every number and can explain them.

