"""Nested cross-validation that holds out whole dates.

Outer loop: StratifiedGroupKFold over date groups, repeated with several seeds -> the scores we report.
Inner loop: StratifiedGroupKFold inside the outer training part -> chooses the hyperparameters.
The outer test fold is never used to choose anything.

Augmentation: the 7 extra rotated/flipped variants of each TRAINING photo are added as extra rows.
Validation and test photos are always the original variant only.
"""
import itertools
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .config import INNER_FOLDS, OUTER_FOLDS, SEEDS


def _logreg_strength(C):
    """scikit-learn 1.10 renamed C to alpha (= 1/C); use whichever this version has."""
    return {"alpha": 1.0 / C} if "alpha" in LogisticRegression().get_params() else {"C": C}


# Small grids only: there are few photos per variety
CLASSIFIERS = {
    "Logistic Regression": (
        lambda: LogisticRegression(max_iter=5000, random_state=0),
        [{"C": c} for c in (0.1, 1.0, 10.0)],
    ),
    "Linear SVM": (
        lambda: LinearSVC(max_iter=20000, random_state=0),
        [{"C": c} for c in (0.01, 0.1, 1.0)],
    ),
    "k-NN": (
        lambda: KNeighborsClassifier(),
        [{"n_neighbors": k, "metric": m} for k in (1, 3, 5, 9) for m in ("euclidean", "cosine")],
    ),
}


def make_model(name: str, params: dict) -> Pipeline:
    base, _ = CLASSIFIERS[name]
    clf = base()
    p = dict(params)
    if name == "Logistic Regression":
        p = _logreg_strength(p.pop("C"))
    clf.set_params(**p)
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def _rows(X, idx, augment):
    """Training rows: original variant, plus the 7 extra variants if augment is on."""
    if augment:
        return X[idx].reshape(-1, X.shape[-1]), np.repeat(idx, X.shape[1])
    return X[idx, 0], idx


def _fit(name, params, X, y, idx, augment):
    Xtr, rows = _rows(X, idx, augment)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        return make_model(name, params).fit(Xtr, y[rows])


def choose_params(name, X, y, groups, idx, augment, seed):
    """Inner grouped CV on the photos in idx; returns the params with the best mean macro F1."""
    inner = StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=seed)
    best, best_score = None, -1.0
    for params in CLASSIFIERS[name][1]:
        scores = []
        for tr, va in inner.split(np.zeros(len(idx)), y[idx], groups[idx]):
            model = _fit(name, params, X, y, idx[tr], augment)
            pred = model.predict(X[idx[va], 0])
            scores.append(f1_score(y[idx[va]], pred, average="macro"))
        if np.mean(scores) > best_score + 1e-12:  # ties keep the earlier (simpler / stronger-regularised) setting
            best, best_score = params, float(np.mean(scores))
    return best, best_score


def _outer_fold(name, X, y, groups, tr, te, augment, seed, fold, classes):
    params, inner_f1 = choose_params(name, X, y, groups, tr, augment, seed)
    model = _fit(name, params, X, y, tr, augment)
    pred = model.predict(X[te, 0])
    proba = model.predict_proba(X[te, 0]) if hasattr(model, "predict_proba") else None
    return {
        "seed": seed, "fold": fold, "test_idx": te, "pred": pred, "proba": proba,
        "params": params, "inner_f1": inner_f1,
        "accuracy": accuracy_score(y[te], pred),
        # macro F1 over the varieties that are in this test fold (a variety with no date in the fold is not scored as 0)
        "macro_f1": f1_score(y[te], pred, labels=np.unique(y[te]), average="macro", zero_division=0),
    }


def nested_cv(name, X, y, groups, augment, seeds=SEEDS, n_jobs=-1):
    """Run the full nested CV for one feature set + classifier (+/- augmentation)."""
    classes = np.unique(y)
    min_groups = min(len(np.unique(groups[y == c])) for c in classes)
    assert min_groups >= OUTER_FOLDS, f"a variety has only {min_groups} dates; lower OUTER_FOLDS"
    jobs = []
    for seed in seeds:
        outer = StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(outer.split(np.zeros(len(y)), y, groups)):
            jobs.append(delayed(_outer_fold)(name, X, y, groups, tr, te, augment, seed, fold, classes))
    folds = Parallel(n_jobs=n_jobs)(jobs)
    return summarise(folds, y, classes)


def summarise(folds, y, classes):
    acc = np.array([f["accuracy"] for f in folds])
    f1 = np.array([f["macro_f1"] for f in folds])
    # pooled out-of-fold predictions per seed: every photo is predicted once per seed
    seeds = sorted({f["seed"] for f in folds})
    recalls, cms, oof, pooled_acc, pooled_f1 = [], [], {}, [], []
    for s in seeds:
        pred = np.empty(len(y), dtype=object)
        for f in folds:
            if f["seed"] == s:
                pred[f["test_idx"]] = f["pred"]
        oof[s] = pred
        pooled_acc.append(accuracy_score(y, pred))
        pooled_f1.append(f1_score(y, pred, labels=classes, average="macro", zero_division=0))
        recalls.append(recall_score(y, pred, labels=classes, average=None, zero_division=0))
        cms.append(confusion_matrix(y, pred, labels=classes))
    return {
        # mean +/- std over all outer folds of all seeds
        "acc_mean": acc.mean(), "acc_std": acc.std(), "f1_mean": f1.mean(), "f1_std": f1.std(),
        # every photo predicted once per seed; mean +/- std over seeds
        "pooled_acc_mean": np.mean(pooled_acc), "pooled_acc_std": np.std(pooled_acc),
        "pooled_f1_mean": np.mean(pooled_f1), "pooled_f1_std": np.std(pooled_f1),
        "recall": dict(zip(classes, np.mean(recalls, axis=0))),
        "confusion": np.sum(cms, axis=0), "classes": classes, "folds": folds, "oof": oof,
        "params": [f["params"] for f in folds],
    }


def fit_final(name, X, y, groups, augment, seed=SEEDS[0]):
    """Choose params by grouped CV on ALL photos, then train on all photos (used for the app and the external test)."""
    idx = np.arange(len(y))
    params, inner_f1 = choose_params(name, X, y, groups, idx, augment, seed)
    return _fit(name, params, X, y, idx, augment), params, inner_f1


def all_configs(feature_sets):
    return list(itertools.product(feature_sets, CLASSIFIERS, (False, True)))


def fit_with_proba(name, params, X, y, groups, idx, augment, seed=SEEDS[0]):
    """Train on the photos in idx and return a model with predict_proba.

    Linear SVM has no probabilities, so it is wrapped in a sigmoid calibration whose own folds
    also hold out whole dates (a plain integer cv would mix photos of one date across folds).
    """
    from sklearn.calibration import CalibratedClassifierCV
    Xtr, rows = _rows(X, idx, augment)
    ytr, gtr = y[rows], groups[rows]
    model = make_model(name, params)
    if name == "Linear SVM":
        splits = list(StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=seed).split(Xtr, ytr, gtr))
        model = CalibratedClassifierCV(model, cv=splits, method="sigmoid")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        return model.fit(Xtr, ytr)


def oof_probabilities(name, params, X, y, groups, augment, seed=SEEDS[0]):
    """Out-of-fold class probabilities for every photo (grouped by date), with fixed params."""
    classes = np.unique(y)
    proba = np.zeros((len(y), len(classes)))
    outer = StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=seed)
    for tr, te in outer.split(np.zeros(len(y)), y, groups):
        model = fit_with_proba(name, params, X, y, groups, tr, augment, seed)
        p = model.predict_proba(X[te, 0])
        proba[np.ix_(te, np.searchsorted(classes, model.classes_))] = p
    return proba, classes
