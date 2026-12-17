# Decisions

Every choice made while building this project, with the reason. Numbers come from the files in
`data/metadata/` and `results/`; the scripts that make them are named in brackets.

## 1. Data sources

| # | Decision | Reason |
|---|---|---|
| 1.1 | **Main dataset: SODA**, all 13 varieties, pinned to commit `f6b1b2a`. | CC BY 4.0, no login, one fruit per photo, EXIF capture times kept in most JPGs. |
| 1.2 | **Kaggle dataset (9 types, controlled environment): skipped.** | Needs a Kaggle login / API token. The brief says to skip any source that needs one. |
| 1.3 | **Mendeley dataset `w85f8zsdhw` v2 (7 cultivars, market daylight): skipped.** | It cannot be downloaded: the public API answers `"error - dataset in moderation"` (status 451) for versions 1, 2 and 3, and lists all three as `"available": false` (checked 2026-12-16). It would have been the best external test (different conditions, a real Sukkari overlap), so this is the biggest gap in the project. |
| 1.4 | **Ajwa-or-Medjool (`gfbati/AjwaOrMedjool`): downloaded, checked, not used.** | Same author as SODA. 30 of its 50 Ajwa JPGs and 31 of its 50 Medjool JPGs are byte-for-byte the same files as SODA photos (MD5), and its PNGs are SODA's PNGs. The other 39 JPGs have the same camera size (2592 x 5760), background and day as SODA's Ajwa/Medjool, so they add no new conditions and likely show the same dates (a leak risk). It fails criteria 1 (different conditions) and 5 (no duplicates). [`scripts/check_duplicates.py`: 122 files byte-identical across the two datasets] |
| 1.5 | **No external test set**, so the "different conditions" question is answered inside SODA (section 3). | SODA itself contains photos of 4 varieties taken in other setups (section 2.4). |
| 1.6 | SODA's `TabularDataset` (pre-computed CNN features, 202 MB) not downloaded. | Not needed; we compute our own features from the images. Keeps downloads lower. |
| 1.7 | Total downloads about 2.6 GB, under the 3 GB limit. | SODA images 1.58 GB, Ajwa-or-Medjool 0.31 GB, Python wheels 0.43 GB, u2net model 0.18 GB, DINOv2-small 0.09 GB. The screenshot used the Chrome already installed, so no browser was downloaded. |

## 2. Cleaning and grouping SODA

| # | Decision | Reason |
|---|---|---|
| 2.1 | Every folder was checked (`results/data_audit.csv`). | The card says 201 images per variety. Every folder has 100 files. 9 folders have about 51 photos, 48-49 of them saved twice (JPG + background-removed PNG). 4 folders (Raziz, Shaishi, Shalabi, Sukari Mofattal) have 67 photos, of which only 33 have a PNG. |
| 2.2 | **A "photo" is one JPG; the PNG is not a second sample.** | Counting the PNG copy as another image would put the same photo on both sides of a split. |
| 2.3 | **Pits removed by eye.** A size rule (pits cover a much smaller part of the frame) pre-labelled each photo; every label was then checked on thumbnail sheets. The rule was wrong for 18 photos (1 Khalas, 17 Ajwa, where pits and fruits overlap in size); those were fixed by hand. | The brief asks for pit removal by looking. Pits are light brown and grooved, easy to see on the sheets. Labels: `data/metadata/manual_labels.csv`. |
| 2.4 | **The JPG-only photos are mostly other capture setups.** Labelled by eye: white background (iPhone X, 22 Oct 2022), beige surface (converted files, no EXIF), plastic tray (no EXIF), grey table, held in a hand, and one photo of a pile of dates per variety (18 Oct 2022). | They are not extra copies of the main photos. Mixing them into training would tie background and light to only 4 of the 13 varieties. |
| 2.5 | **Main set = main-session fruit photos that SODA published with a PNG** (361 photos). | One session per variety, one setup. 5 main-session fruit photos have no PNG in SODA; we follow SODA's own selection and leave them out. |
| 2.6 | **Other-setup set = fruit photos from the other setups, not held in a hand** (76 photos: 17 each for Raziz, Shaishi, Shalabi and Sukari Mofattal; 8 in total for Anbara, Sagai, Sukari Rutab and Wanan). Used **only as a test set**, never to choose anything. | This is the honest check of whether the model learned the fruit or the session. |
| 2.7 | Left out: pits (all setups), pile photos, fruits or pits held in a hand. | A pile is not one fruit. With a hand in the frame, background removal keeps the hand. |
| 2.8 | **Date groups from capture order, with pit photos as separators** (`src/grouping.py`). Each date was photographed about 5 times and then cut open to photograph its pit. A pit can only be photographed after its date is opened, so an intact fruit after a pit photo must be a new date. | Splitting by photo would put near-identical shots of one date in train and test. When unsure, the rule merges dates (safe), it never splits one. |
| 2.9 | The rule was checked against v1: for Khalas and Sukari Galaxy it gives exactly v1's 31 photos and v1's 6 date groups. | v1's groups were made by hand from the same EXIF times. |
| 2.10 | **Ajwa and Medjool have no EXIF.** Their file names are save times (ms) in batches about 0.3 s apart, one batch per date in no clear order. Each batch is kept together, fruit before pits; two Ajwa batches with no pit batch between them were merged into one group (10 photos). | Same leak-safe logic without capture times. |
| 2.11 | Result: 361 photos, 75 date groups, 4 to 7 dates per variety (`results/data_audit.csv`). A few groups have 1-2 photos (a date whose other photos SODA did not publish); they stay as their own groups. | Those photos come after a pit series, so they cannot be the same date as the group before. |
| 2.12 | Other-setup photos get one group per variety and setup (never one per photo). | They are only test data, but this keeps the bookkeeping safe if anyone reuses them. |
| 2.13 | **Duplicate check before splitting** (`scripts/check_duplicates.py`): MD5 on all raw files, and on the cropped fruit both pHash (distance <= 6) and DINOv2 cosine (>= 0.95). | pHash on the full frame is useless here: the frame is mostly plain background, so nearly all photos look alike (235 false "near-duplicate" pairs). The fruit crop is the right input. Results in section 4. |

## 3. Method

| # | Decision | Reason |
|---|---|---|
| 3.1 | **Background removal with rembg (u2net) for every photo, in two passes**: find the fruit on a reduced copy, then cut it out again from a full-resolution crop around it. SODA's PNGs are only used to check our masks. | SODA has PNGs for some photos only. Using them where they exist and rembg elsewhere would make the mask source a hint about the setup and variety. Two passes give a sharper edge because the fruit is often small in the frame. |
| 3.2 | Crop to the fruit with a 5% margin, longest side 256 px, stored as lossless WebP in `data/processed/fruit/` (in git). | One consistent size. 256 px is enough for LBP (128 px) and DINOv2 (224 px). Storing them lets anyone rebuild every table without the 1.9 GB download. CC BY 4.0 allows sharing with credit. |
| 3.3 | Feature A = v1 code unchanged: uniform LBP, P=16, R=2, longest side 128 px, fruit pixels only, a band of R+2 px removed at the edge, 18-bin histogram. | The baseline must be exactly v1's. |
| 3.4 | Feature B = A + HSV histograms of the fruit pixels (16 hue, 8 saturation, 8 value bins). | Colour is the obvious missing cue in A. |
| 3.5 | Feature C = frozen DINOv2 ViT-S/14 (`facebook/dinov2-small`, pinned commit), fruit pasted on plain grey, 224 x 224; CLS token + mean of patch tokens (768 values). Run on CPU. No fine-tuning. | Frozen features fit a small dataset. CPU gives the same numbers on every machine and in Colab. |
| 3.6 | Classifiers: logistic regression (C in 0.1, 1, 10), linear SVM (C in 0.01, 0.1, 1), k-NN (k in 1, 3, 5, 9; Euclidean or cosine). All after standard scaling. | Small grids, as asked. |
| 3.7 | Augmentation = the 8 rotations/flips of the fruit crop, added to the **training** folds only; validation and test always use the original photo. Compared with and without. | The fruit can lie in any direction; flips and 90-degree turns add no interpolation artefacts. |
| 3.8 | **Nested grouped CV**: outer StratifiedGroupKFold, 4 folds, repeated with 5 seeds (20 test folds); inner StratifiedGroupKFold, 3 folds, picks the hyperparameters by macro F1. Both hold out whole dates. | Some varieties have only 4 dates, so 4 outer folds is the most that keeps a date of each variety in each fold. No test fold is ever used to choose anything. |
| 3.9 | Reported: accuracy and macro F1 as mean ± std over the 20 outer folds; per-class recall and confusion matrices pooled over seeds. Macro F1 per fold is computed over the varieties present in that fold. | A variety with no date in a fold should not count as F1 = 0. |
| 3.10 | **Final model = the configuration with the highest mean macro F1 in grouped CV.** Ties go to accuracy. | The brief: pick by grouped CV only. The other-setup results are reported but never used to pick. |
| 3.11 | Two session tests: (A) classify the variety from the **background only** (fruit cut out) with the same grouped CV; (B) train on the main session, test on the other-setup photos. | (A) shows whether the session alone is enough to name the variety. (B) shows how much of the main-session accuracy survives a change of setup. |
| 3.12 | The app's "not sure" warning: the smallest top probability above which out-of-fold (grouped) predictions are right at least 95% of the time. | Chosen from cross-validation, not from test photos. |
| 3.13 | Linear SVM has no probabilities; where one is needed it is wrapped in sigmoid calibration whose folds also hold out whole dates. | A plain integer `cv` would mix photos of one date between calibration folds. |

## 4. Results and the final choice

| # | Decision / finding | Reason / numbers |
|---|---|---|
| 4.1 | **No near-duplicates across dates.** MD5: no identical files inside SODA; 122 identical across SODA and Ajwa-or-Medjool (the reason for 1.4). On the fruit crops, pHash flagged 177 pairs; 17 are inside one date (expected). The other 160 all have DINOv2 cosine <= 0.89 (the 17 flagged pairs inside one date: median 0.95), and the closest ones, checked by eye, are different dates with a similar shape. | `results/duplicates.csv`. pHash of a smooth dark fruit mostly encodes its outline, so it over-flags; DINOv2 similarity plus a look by eye decides. |
| 4.2 | **Final model: DINOv2 ViT-S/14 + linear SVM (C = 0.01) + augmentation.** Grouped CV accuracy 0.810 ± 0.055, macro F1 0.783 ± 0.064. | Highest mean macro F1 of the 18 configurations (`results/cv_results.csv`). Logistic regression on DINOv2 is within noise (0.775); the rule picks the SVM. |
| 4.3 | LBP (v1 baseline) best: 0.308 ± 0.042 on 13 varieties; 0.726 ± 0.118 on v1's two varieties. | v1's 85.7% came from one split of 21 photos. |
| 4.4 | **LBP + colour (B) is not used,** even though it scores 0.730 in CV. | It falls to 4% on the other setups (below chance): its colour histograms learned each session's light. Reported, not hidden. This does not change the final choice, which was made by CV alone. |
| 4.5 | **Session effect measured, not hidden.** Background only (fruit cut out): 65% accuracy (DINOv2 of the background), 45% (colour histogram). Other setups: final model 50%, top-3 74% (76 photos in clusters of date and setup, so rough). | `results/background_only_cv.csv`, `results/other_setups_test.csv`. The README says the 81% is an upper bound for SODA-like photos. |
| 4.6 | "Not sure" threshold = 0.60. | Out-of-fold (grouped): 56% of photos are above it and 95% of those are right; 62% right below it. It fires on 53% of the other-setup photos. |
| 4.7 | Demo examples: 3 SODA photos chosen **before** seeing any prediction: the first main-session Khalas photo (in training), and the first white-background Shalabi photo and first tray Sukari Mofattal photo by file name (not in training). The third one is predicted wrong and flagged "not sure"; it stays. | No cherry-picking. `examples/SOURCES.csv` lists the SODA file of each. |

## 5. Repository and housekeeping

| # | Decision | Reason |
|---|---|---|
| 5.1 | In git: code, metadata, by-eye labels, processed crops (16 MB) and background-only images (2 MB), results, the final model, 3 example photos. Not in git: raw data, feature caches, model caches, virtual environment. | Licences allow the derived images (CC BY 4.0, credited). Everything else is rebuilt by the scripts. |
| 5.2 | Notebook committed without outputs. | Outputs would contain local paths and progress-bar noise; the README shows the results. |
| 5.3 | No account or login anywhere: the data downloads use `token=False`, and DINOv2 and u2net are public downloads. | Anyone can rerun everything; no Hugging Face account or Space is used. |
| 5.4 | Test-only tools (playwright for the screenshot, nbclient for running the notebook) are not in `requirements.txt`. | The repository does not need them to run. |
| 5.5 | v1 files were read from a copy; the original course folder was never changed. No student ID numbers and no instructor name are in this repository. | Brief rules. |
