# Details

The full write-up behind the [README](../README.md): the data audit, the method, every result, and what was learned. Every decision and its reason is in [DECISIONS.md](../DECISIONS.md).

## The problem

Version 1 of this project (a university course project, see Credits) classified two varieties, Khalas and Sukari
Galaxy, with LBP texture features and got 18 of 21 test photos right (85.7%). Looking closer at the data showed
four problems that make numbers like this hard to trust:

1. **Fewer photos than the card says.** SODA's card says 201 images per variety. Each folder has 100 files: about
   51 photos, most saved twice (the original JPG and a background-removed PNG).
2. **Pits are mixed in.** About a third of each folder shows date pits (seeds), not fruits.
3. **Each date was photographed about 5 times in a row.** If those near-identical shots land in both training and
   test, the test only measures memory. The split must be **by date, not by photo**.
4. **Each variety was photographed in its own session** (its own day or hour, light and phone). A model can learn
   the session instead of the fruit, and a split by date does not catch that.

Version 2 answers: with little data, do LBP features hold up, or do DINOv2 features do clearly better, and do the
results hold up in other conditions?

## Data

**SODA** (Saudi Organic Date fruits), 13 varieties, CC BY 4.0:
<https://huggingface.co/datasets/gfbati/soda>

> Bati, G. F. and Kurdi, G. R. (2026). SODA: A Balanced Dataset for Saudi Arabian Organic Date Fruits.
> Journal of Engineering Sciences (JES), Faculty of Engineering, Assiut University.
> DOI: [10.21608/jesaun.2026.420750.1727](https://doi.org/10.21608/jesaun.2026.420750.1727)

Every photo was checked by eye on thumbnail sheets. What is in each folder (`results/data_audit.csv`):

| Variety | Files | Photos | JPG + PNG pairs | Pits | Piles | In a hand | Main photos used | Dates | Other-setup photos | Main session |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|
| Ajwa | 100 | 52 | 48 | 21 | 1 | 0 | 30 | 5 | 0 | no EXIF (file names: 2022-10-08) |
| Anbara | 100 | 52 | 48 | 17 | 1 | 0 | 32 | 7 | 2 | 2022-11-13 14:42-14:50 |
| Khalas | 100 | 51 | 49 | 19 | 1 | 0 | 31 | 6 | 0 | 2022-11-13 23:36-23:46 |
| Medjool | 100 | 51 | 49 | 19 | 1 | 0 | 31 | 7 | 0 | no EXIF (file names: 2022-10-08) |
| Raziz | 100 | 67 | 33 | 24 | 1 | 3 | 21 | 5 | 17 | 2022-11-13 23:17-23:24 |
| Safawi | 100 | 51 | 49 | 19 | 1 | 0 | 30 | 6 | 0 | 2022-11-13 13:38-13:46 |
| Sagai | 100 | 52 | 48 | 17 | 1 | 0 | 32 | 7 | 2 | 2022-11-13 14:16-14:27 |
| Shaishi | 100 | 67 | 33 | 25 | 1 | 3 | 20 | 4 | 17 | 2022-11-13 22:39-22:49 |
| Shalabi | 100 | 67 | 33 | 24 | 1 | 3 | 21 | 4 | 17 | 2022-11-10 12:42-13:15 |
| Sukari Galaxy | 100 | 51 | 49 | 19 | 1 | 0 | 31 | 6 | 0 | 2022-11-11 13:36-13:48 |
| Sukari Mofattal | 100 | 67 | 33 | 24 | 1 | 3 | 21 | 5 | 17 | 2022-11-13 21:15-21:19 |
| Sukari Rutab | 100 | 51 | 49 | 17 | 1 | 0 | 32 | 7 | 1 | 2022-11-13 13:11-13:23 |
| Wanan | 100 | 53 | 47 | 20 | 1 | 0 | 29 | 6 | 3 | 2022-11-13 12:47-13:00 |
| **Total** | 1300 | 732 | 568 | 265 | 13 | 12 | **361** | **75** | **76** | |

"Photos" counts one per JPG; the PNG is the same photo with the background removed. "Pits" and "In a hand" include
all setups. Five main-session fruit photos have no PNG in SODA and are left out (SODA's own selection is kept).
Every variety was photographed in its own session: 11 on 13 Nov 2022 at different hours (from 12:47 to 23:46),
Shalabi on 10 Nov, Sukari Galaxy on 11 Nov, Ajwa and Medjool on 8 Oct.

* **Main set**: fruit photos from each variety's main session, all on the same light-grey surface
  (11 varieties at 1844x4096 from one Xiaomi phone; Ajwa and Medjool at 2592x5760), **361 photos of 75 dates**. Used for training and grouped cross-validation.
* **Other-setup set**: **76 fruit photos** of 8 varieties taken in other setups (white background with another phone,
  beige surface, plastic tray, grey table). Used **only as a test set**.
* Left out: pits, photos of piles of dates, fruits held in a hand.
* Date groups come from capture times, with the pit photos as separators (a pit can only be photographed after its
  date is cut open). For Khalas and Sukari Galaxy this gives exactly the groups made by hand in version 1.

Other datasets were considered and not used: the Mendeley dataset (7 cultivars) cannot be downloaded at the moment
(it is "in moderation"), the Kaggle dataset needs a login, and the Ajwa-or-Medjool dataset repeats SODA's own photos.
Details and every other decision: [DECISIONS.md](../DECISIONS.md).

## Method

1. **Background removal** with rembg (u2net, the tool SODA used), run the same way on every photo, then crop to
   the fruit, longest side 256 px.
2. **Three feature sets**
   * **A, v1 baseline**: uniform LBP (P=16, R=2) on a 128 px image, fruit pixels only, edge removed. Same code as v1.
   * **B**: A + HSV colour histogram of the fruit pixels.
   * **C**: frozen **DINOv2 ViT-S/14** embedding (CLS + mean patch token), no fine-tuning, CPU.
3. **Classifiers**: logistic regression, linear SVM, k-NN, each with a small grid.
4. **Augmentation**: the 8 rotations/flips of each training photo, compared with no augmentation. Test photos
   are never augmented.
5. **Evaluation**: nested cross-validation where **every fold holds out whole dates** (StratifiedGroupKFold,
   4 outer folds x 5 seeds, 3 inner folds for the hyperparameters). The final model is the one with the best mean
   macro F1 in this CV. No test photo is used to choose anything.
6. **Session tests**: (A) predict the variety from the background alone, with the fruit cut out;
   (B) train on the main session and test on the other-setup photos.

## Results

### 1. Grouped cross-validation on the main session (361 photos, 13 varieties)

Mean ± std over 20 test folds (4 folds x 5 seeds). Every test fold holds out whole dates; the hyperparameters are
picked inside each training part. Chance is 1 in 13 (7.7%). Bold: the final model (best mean macro F1).

| Features | Classifier | Augmentation | Accuracy | Macro F1 | Hyperparameters chosen most often |
|---|---|---|---|---|---|
| A: LBP (v1 baseline) | Logistic Regression | no | 0.295 ± 0.047 | 0.278 ± 0.045 | `{"C": 10.0}` |
| A: LBP (v1 baseline) | Logistic Regression | yes | 0.308 ± 0.042 | 0.292 ± 0.043 | `{"C": 1.0}` |
| A: LBP (v1 baseline) | Linear SVM | no | 0.271 ± 0.040 | 0.251 ± 0.042 | `{"C": 1.0}` |
| A: LBP (v1 baseline) | Linear SVM | yes | 0.270 ± 0.044 | 0.246 ± 0.045 | `{"C": 1.0}` |
| A: LBP (v1 baseline) | k-NN | no | 0.220 ± 0.041 | 0.189 ± 0.044 | `{"metric": "euclidean", "n_neighbors": 9}` |
| A: LBP (v1 baseline) | k-NN | yes | 0.193 ± 0.036 | 0.179 ± 0.030 | `{"metric": "euclidean", "n_neighbors": 9}` |
| B: LBP + HSV colour | Logistic Regression | no | 0.727 ± 0.061 | 0.707 ± 0.043 | `{"C": 1.0}` |
| B: LBP + HSV colour | Logistic Regression | yes | 0.730 ± 0.057 | 0.710 ± 0.043 | `{"C": 0.1}` |
| B: LBP + HSV colour | Linear SVM | no | 0.701 ± 0.061 | 0.667 ± 0.046 | `{"C": 0.1}` |
| B: LBP + HSV colour | Linear SVM | yes | 0.709 ± 0.065 | 0.678 ± 0.060 | `{"C": 0.01}` |
| B: LBP + HSV colour | k-NN | no | 0.656 ± 0.054 | 0.613 ± 0.056 | `{"metric": "euclidean", "n_neighbors": 9}` |
| B: LBP + HSV colour | k-NN | yes | 0.611 ± 0.049 | 0.570 ± 0.046 | `{"metric": "cosine", "n_neighbors": 9}` |
| C: DINOv2 ViT-S/14 | Logistic Regression | no | 0.801 ± 0.073 | 0.775 ± 0.084 | `{"C": 1.0}` |
| C: DINOv2 ViT-S/14 | Logistic Regression | yes | 0.803 ± 0.071 | 0.771 ± 0.081 | `{"C": 0.1}` |
| C: DINOv2 ViT-S/14 | Linear SVM | no | 0.777 ± 0.061 | 0.751 ± 0.071 | `{"C": 0.01}` |
| C: DINOv2 ViT-S/14 | Linear SVM | yes | **0.810 ± 0.055** | **0.783 ± 0.064** | `{"C": 0.01}` |
| C: DINOv2 ViT-S/14 | k-NN | no | 0.650 ± 0.073 | 0.628 ± 0.073 | `{"metric": "cosine", "n_neighbors": 1}` |
| C: DINOv2 ViT-S/14 | k-NN | yes | 0.649 ± 0.057 | 0.626 ± 0.059 | `{"metric": "cosine", "n_neighbors": 9}` |

* DINOv2 (C) beats LBP (A) by 43 to 54 points, whatever the classifier. Adding colour to LBP (B) helps a lot here,
  but see section 3.
* k-NN is the weakest classifier for every feature set.
* Augmentation (8 rotations/flips of the training photos) changes little: from -4 to +3 points of
  accuracy, inside the spread.
* Per-variety recall (`results/per_class_recall.csv`): the final model is best on Medjool (98%), Shalabi (96%) and
  Ajwa (96%), worst on Shaishi (38%, often taken for Anbara) and Sukari Mofattal (66%, often taken for Sukari Rutab).
  The three Sukari types are confused with each other more than with anything else.

![Confusion matrix of the final model](../results/figures/confusion_final.png)

### 2. The version 1 task under the same evaluation

Khalas vs Sukari Galaxy only (62 photos, 12 dates), same nested grouped CV. Best configuration per feature set
(`results/v1_task_cv.csv`):

| Features | Best classifier | Accuracy | Macro F1 |
|---|---|---|---|
| A: LBP (v1 baseline) | Logistic Regression, augmentation yes | 0.726 ± 0.118 | 0.706 ± 0.134 |
| B: LBP + HSV colour | Logistic Regression, augmentation no | 0.988 ± 0.025 | 0.987 ± 0.026 |
| C: DINOv2 ViT-S/14 | Logistic Regression, augmentation no | 1.000 ± 0.000 | 1.000 ± 0.000 |

Version 1 reported 85.7% for LBP from one test split of 21 photos (2 dates per variety). Repeated over 20 folds,
LBP gives 73 ± 12%: the single split was on the lucky side. With colour or DINOv2 the two-variety task is close to
perfect, but these two varieties were photographed in different sessions (Khalas near midnight, Sukari Galaxy in
the early afternoon), so this says little about the fruit itself.

### 3. Does the model learn the fruit or the photo session?

**Test A: background only.** The fruit is cut out (and a band around it), and only the background is classified,
with the same grouped CV (`results/background_only_cv.csv`):

| Background features | Best accuracy |
|---|---|
| Colour histogram of the background | 45% |
| DINOv2 embedding of the background | 65% |

Without seeing a single fruit pixel, the background colour alone names the variety 45% of the time (about 6 times
chance), and DINOv2 on the background 65% (the hole left by
the cut-out and the fruit's shadow still hint at its size and outline). So in this dataset, "variety" and
"session" are almost the same label, and grouped CV inside the main session cannot separate them.

**Test B: other setups.** Each model is trained on all 361 main-session photos and tested on the 76 fruit photos
from other setups (white background with another phone, beige surface, plastic tray, grey table). These photos were
never used to choose anything (`results/other_setups_test.csv`):

| Features, CV winner | CV accuracy | Other setups: accuracy | Top-3 | White | Beige | Tray | Table |
|---|---|---|---|---|---|---|---|
| A: LBP (v1 baseline), Logistic Regression | 0.308 ± 0.042 | **21%** | 47% | 5% | 24% | 31% | 22% |
| B: LBP + HSV colour, Logistic Regression | 0.730 ± 0.057 | **4%** | 13% | 0% | 5% | 4% | 11% |
| C: DINOv2 ViT-S/14, Linear SVM | 0.810 ± 0.055 | **50%** | 74% | 60% | 43% | 46% | 56% |

![Accuracy in grouped CV vs on other setups](../results/figures/cv_vs_other_setups.png)

* **LBP + colour (B) falls from 73% to 4%, below chance.** Its colour histograms learned each session's light and
  white balance; with other light they point to the wrong variety. Most of its 73% was the session.
* **DINOv2 (C) keeps 50%** (top-3: 74%), far above chance but far below its 81%. Per variety: Shalabi 12/17,
  Raziz 10/17, Sukari Mofattal 10/17, Shaishi 0/17 (12 of them called Khalas), Anbara 2/2, Sagai 2/2, Sukari Rutab
  1/1, Wanan 1/3.
* **LBP (A)** drops from 31% to 21%.

### 4. The final model and the "not sure" warning

The final model is **DINOv2 ViT-S/14 + linear SVM (C = 0.01) with augmentation**, trained on all 361 main photos,
with sigmoid calibration (folds by date) for probabilities. The app says "not sure" when the top probability is
below **0.60**. In out-of-fold predictions (grouped by date), 56% of photos are above that level and 95% of those
are right; below it only 62% are right. On the other-setup photos the warning fires for 53% of them.

## Lessons

1. **Split by date, not by photo.** A date was photographed about 5 times in a row; those shots are near copies.
   Here the pit photos made it possible to rebuild the dates exactly (a pit can only be photographed after its date
   is cut open), and the rule matches the groups made by hand in version 1.
2. **Repeat the split.** One small test split gave LBP 85.7%; 20 grouped folds give 73 ± 12% on the same task.
3. **A grouped split is not enough when each class has its own session.** Background colour alone names the variety 45% of
   the time (6 times chance). Colour features looked good (73%) and then failed on other setups (4%). The only check that showed
   this was a test on photos taken in other conditions, and SODA happens to contain some.
4. **Look at the data.** The card says 201 images per variety; the folders hold about 51 photos (most saved twice),
   a third of them pits, plus photos from other setups mixed in without a label. A hash of the whole frame calls
   almost all photos "duplicates" because the frame is mostly plain background; the check had to run on the fruit.
5. **Pretrained features help most when data is small.** Frozen DINOv2 with a linear model, no fine-tuning, beats
   hand-made texture features by a wide margin, in CV and on new conditions.

## Repository layout

```
app.py                     Gradio demo
src/                       config, audit, grouping, preprocessing, features, evaluation, plots, prediction
scripts/                   one script per step (see above)
data/metadata/             photo list, by-eye labels, date groups, preprocessing log
data/processed/            background-removed fruit crops and background-only images (CC BY 4.0, from SODA)
examples/                  a few SODA photos for the demo (CC BY 4.0)
models/                    final model (scikit-learn) and its settings
results/                   every table (CSV) and figure
notebooks/demo.ipynb       Colab demo
docs/                      app screenshot and this write-up
DECISIONS.md               every decision and its reason
```
