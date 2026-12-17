# Saudi dates classifier

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AliAA1444/saudi-dates-classifier/blob/main/notebooks/demo.ipynb)

**Main finding.** A frozen DINOv2 model with a linear classifier tells 13 Saudi date varieties apart about **81%** of
the time on new dates photographed in the same sessions as the training photos, but only about **50%** of the time on
photos of the same varieties taken in other setups (another background, light or phone). Texture and colour features
(LBP + colour) look good inside the sessions (73%) and then collapse to about **4%** on the other setups: they learned
the photo session, not the fruit. Each variety in the data was photographed in its own session, and the background
alone, with the fruit cut out, predicts the variety **45%** of the time (chance is 1 in 13, about 8%).

![App screenshot](docs/app_screenshot.png)

*The app on a SODA photo from another setup (white background, another phone), which was not used in training.*

## Results

How it was tested:

* **Data**: the SODA dataset, 13 varieties. Training and cross-validation use the main session of each variety:
  **361 photos of 75 dates**. A second set of **76 photos** of 8 varieties, taken in other setups (white background
  with another phone, beige surface, plastic tray, grey table), is used **only as a test**.
* **Cross-validation holds out whole dates**, never single photos, because each date was photographed about 5 times
  in a row (StratifiedGroupKFold, 4 folds x 5 seeds, mean ± std over the 20 folds). Hyperparameters are chosen inside
  each training part. Every choice, including the final model, is made with this cross-validation only.
* **Features**: A = LBP texture (the method of version 1), B = LBP + HSV colour histogram, C = frozen DINOv2
  ViT-S/14 embedding. Classifiers: logistic regression, linear SVM, k-NN, each with and without rotation/flip
  augmentation. Below is the best of the 6 settings for each feature set.
* **Background only**: the fruit is cut out of the photo and only the background is classified. If this works, the
  model can name the variety from the session alone.

| Features | Classifier (chosen by CV) | Same sessions: accuracy | Same sessions: macro F1 | Other setups: accuracy | Other setups: top-3 accuracy |
|---|---|---|---|---|---|
| A. LBP (version 1 method) | Logistic regression, augmented | 30.8 ± 4.2% | 0.292 ± 0.043 | 21.1% | 47.4% |
| B. LBP + HSV colour | Logistic regression, augmented | 73.0 ± 5.7% | 0.710 ± 0.043 | **3.9%** | 13.2% |
| **C. DINOv2 ViT-S/14 (final model)** | Linear SVM (C = 0.01), augmented | **81.0 ± 5.5%** | **0.783 ± 0.064** | **50.0%** | 73.7% |
| Background only: colour histogram | Logistic regression | 45.1 ± 6.3% | 0.430 ± 0.060 | not tested | |
| Background only: DINOv2 | Linear SVM | 64.8 ± 5.5% | 0.622 ± 0.061 | 17.1% | |

Sources: `results/cv_results.csv`, `results/other_setups_test.csv`, `results/background_only_cv.csv`,
`results/summary.json`. Chance is 1 in 13 (7.7%).

![Accuracy in grouped CV vs on other setups](results/figures/cv_vs_other_setups.png)

The full results (all 18 settings, per-variety recall, the confusion matrix, the version 1 two-variety task, the
app's "not sure" threshold), the data audit, the method and the lessons are in [docs/DETAILS.md](docs/DETAILS.md).
Every decision and its reason is in [DECISIONS.md](DECISIONS.md).

## How to run

**In the browser**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AliAA1444/saudi-dates-classifier/blob/main/notebooks/demo.ipynb)
The notebook installs what is needed, runs the
model on example photos and starts the app.

**On your computer** (Python 3.12):

```bash
git clone https://github.com/AliAA1444/saudi-dates-classifier.git
cd saudi-dates-classifier
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python app.py                    # the demo app (downloads DINOv2 and u2net on first use, no login)
python scripts/reproduce.py      # rebuild every table and figure from data/processed/ (fixed seeds, CPU)
```

**Rebuild from the raw data** (downloads about 1.9 GB from Hugging Face, no account needed):

```bash
python scripts/download_data.py     # SODA (+ Ajwa-or-Medjool for the duplicate check)
python scripts/audit_data.py        # photo list, EXIF, hashes, thumbnail sheets
python scripts/build_metadata.py    # joins the by-eye labels, builds date groups -> data/metadata/photos.csv
python scripts/preprocess_images.py # background removal + crop -> data/processed/
python scripts/check_duplicates.py  # exact and near duplicates
python scripts/reproduce.py --force # features + every experiment
```

## Limits

* **Session and variety are confounded**: each variety was photographed in its own session. The 81% holds for photos
  taken the way SODA took them; on photos from other setups the final model got 50%.
* **The other-setup test is small**: 76 photos of 8 varieties, 68 of them from 4 varieties (Raziz, Shaishi, Shalabi,
  Sukari Mofattal). The photos come in clusters (same date, same setup), so treat these numbers as rough. Some may
  show the same physical dates as the main session; SODA does not say.
* **No external dataset**: the Mendeley date dataset could not be downloaded (it is "in moderation"), the Kaggle one
  needs a login, and the Ajwa-or-Medjool dataset repeats SODA's own photos.
* **Few dates**: 4 to 7 per variety, 75 in total, so per-variety numbers are noisy.
* The final setting is the best of 18 compared on the same folds, so its cross-validation score is slightly
  optimistic.
* Pits, setups and hand-held photos were labelled by eye by one person (`data/metadata/manual_labels.csv`).
* The app expects one date on a plain surface. Hands, several dates or a busy background break the background
  removal.

## Credits

* **Version 1** was a group project for a computer vision course. Team: Abdulaziz Abdullah N Almutairi,
  Ali Adel Alkhamees, Aseel Al-drieweesh, Bader Alshahrani, Waleed Abdullah Hamad Al-Asaadi.
  Version 2 (this repository) by Ali Adel Alkhamees.
* **Data**: SODA (Saudi Organic Date fruits), <https://huggingface.co/datasets/gfbati/soda>, licence
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

  > Bati, G. F. and Kurdi, G. R. (2026). SODA: A Balanced Dataset for Saudi Arabian Organic Date Fruits.
  > Journal of Engineering Sciences (JES), Faculty of Engineering, Assiut University.
  > DOI: [10.21608/jesaun.2026.420750.1727](https://doi.org/10.21608/jesaun.2026.420750.1727)

  The images in `data/processed/` and `examples/` are derived from SODA (background removed, cropped, resized)
  and keep its CC BY 4.0 licence.
* **Models**: DINOv2 (Meta AI, Apache 2.0), rembg / u2net for background removal.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Data derived from SODA: CC BY 4.0, as above.
