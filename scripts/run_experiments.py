"""Phase 2, step 3: every experiment and every table in the README.

1. Grouped nested CV (by date) on the main session: 3 feature sets x 3 classifiers x with/without augmentation.
2. The final model is the configuration with the best mean macro F1 in grouped CV. Nothing else picks it.
3. Session test A: classify the variety from the BACKGROUND only (fruit cut out), same grouped CV.
4. Session test B: train on the main session, test on photos of the same varieties from other setups
   (other background, light, camera, day). These photos are never used to choose anything.
5. Final model for the app + the "unsure" threshold, chosen from out-of-fold CV probabilities.

Needs data/features/*.npz (scripts/extract_features.py). Run:  python scripts/run_experiments.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import plots  # noqa: E402
from src.config import FEATURES, INNER_FOLDS, MODELS, OUTER_FOLDS, RESULTS, SEEDS  # noqa: E402
from src.evaluate import CLASSIFIERS, fit_with_proba, nested_cv, oof_probabilities  # noqa: E402

FEATURE_SETS = {"A": "A: LBP (v1 baseline)", "B": "B: LBP + HSV colour", "C": "C: DINOv2 ViT-S/14"}
FIG = RESULTS / "figures"


def load():
    f = np.load(FEATURES / "fruit.npz")
    idx = pd.DataFrame({k[4:]: f[k] for k in f.files if k.startswith("idx_")})
    bg = np.load(FEATURES / "background.npz")
    return idx, {k: f[k] for k in FEATURE_SETS}, {k: bg[k][:, None, :] for k in bg.files}


def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}"


def pick_threshold(proba, y, classes, target=0.95):
    """Smallest top-probability t such that out-of-fold predictions with p >= t are right >= target of the time."""
    top = proba.max(1)
    right = classes[proba.argmax(1)] == y
    for t in np.round(np.arange(0.30, 0.96, 0.05), 2):
        keep = top >= t
        if keep.sum() >= 10 and right[keep].mean() >= target:
            return float(t), float(keep.mean()), float(right[keep].mean()), float(right[~keep].mean()) if (~keep).any() else None
    return 0.95, float((top >= 0.95).mean()), float(right[top >= 0.95].mean()), float(right[top < 0.95].mean())


def main():
    t0 = time.time()
    FIG.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    idx, X, BG = load()
    main_m = (idx["use"] == "main").values
    other_m = (idx["use"] == "other_setup").values
    y_all = idx["variety"].values
    g_all = idx["date_group"].values
    y, groups = y_all[main_m], g_all[main_m]
    classes = np.unique(y)
    print(f"main: {main_m.sum()} photos, {len(set(groups))} dates, {len(classes)} varieties; "
          f"other setups: {other_m.sum()} photos | {len(SEEDS)} seeds x {OUTER_FOLDS} outer folds, {INNER_FOLDS} inner")

    # 1. grouped nested CV for all 18 configurations
    rows, runs = [], {}
    for fk in FEATURE_SETS:
        for clf in CLASSIFIERS:
            for aug in (False, True):
                r = nested_cv(clf, X[fk][main_m], y, groups, augment=aug)
                runs[(fk, clf, aug)] = r
                chosen = pd.Series([json.dumps(p, sort_keys=True) for p in r["params"]]).value_counts()
                rows.append({"features": FEATURE_SETS[fk], "classifier": clf, "augmentation": "yes" if aug else "no",
                             "accuracy": fmt(r["acc_mean"], r["acc_std"]), "macro_f1": fmt(r["f1_mean"], r["f1_std"]),
                             "acc_mean": r["acc_mean"], "acc_std": r["acc_std"], "f1_mean": r["f1_mean"], "f1_std": r["f1_std"],
                             "pooled_acc_over_seeds": fmt(r["pooled_acc_mean"], r["pooled_acc_std"]),
                             "most_chosen_params": f"{chosen.index[0]} ({chosen.iloc[0]}/{len(r['params'])})"})
                print(f"  {fk} {clf:<20} aug={aug!s:<5} acc {fmt(r['acc_mean'], r['acc_std'])}  F1 {fmt(r['f1_mean'], r['f1_std'])}"
                      f"  [{time.time() - t0:.0f}s]", flush=True)
    cv = pd.DataFrame(rows)
    cv.to_csv(RESULTS / "cv_results.csv", index=False)

    # 2. winners: overall and per feature set, by mean macro F1 in grouped CV only
    key = lambda k: (runs[k]["f1_mean"], runs[k]["acc_mean"])  # noqa: E731
    best = {fk: max([k for k in runs if k[0] == fk], key=key) for fk in FEATURE_SETS}
    final = max(best.values(), key=key)
    print("final model (best grouped-CV macro F1):", final)

    recall = pd.DataFrame({FEATURE_SETS[fk]: pd.Series(runs[k]["recall"]) for fk, k in best.items()})
    recall.index.name = "variety"
    recall.round(3).to_csv(RESULTS / "per_class_recall.csv")
    for fk, k in best.items():
        cm = pd.DataFrame(runs[k]["confusion"], index=classes, columns=classes)
        cm.to_csv(RESULTS / f"confusion_{fk}.csv")
    plots.confusion(runs[final]["confusion"], classes, FIG / "confusion_final.png",
                    f"Final model ({FEATURE_SETS[final[0]][3:]}, {final[1]}" + (", augmented" if final[2] else "")
                    + f")\ngrouped CV, {len(SEEDS)} seeds pooled, % of each true variety")

    # 2b. the v1 task (Khalas vs Sukari Galaxy only), same grouped nested CV, for comparison with v1's 85.7%
    two = np.isin(y, ["Khalas", "Sukari Galaxy"])
    v1_rows = []
    for fk in FEATURE_SETS:
        for clf in CLASSIFIERS:
            for aug in (False, True):
                r = nested_cv(clf, X[fk][main_m][two], y[two], groups[two], augment=aug)
                v1_rows.append({"features": FEATURE_SETS[fk], "classifier": clf, "augmentation": "yes" if aug else "no",
                                "accuracy": fmt(r["acc_mean"], r["acc_std"]), "macro_f1": fmt(r["f1_mean"], r["f1_std"]),
                                "acc_mean": r["acc_mean"], "f1_mean": r["f1_mean"]})
    pd.DataFrame(v1_rows).to_csv(RESULTS / "v1_task_cv.csv", index=False)
    print(pd.DataFrame(v1_rows)[["features", "classifier", "augmentation", "accuracy", "macro_f1"]].to_string(index=False))

    # 3. session test A: background only
    bg_rows, bg_runs = [], {}
    for bk, label in (("BG_HSV", "background colour histogram"), ("BG_DINO", "background DINOv2 embedding")):
        for clf in CLASSIFIERS:
            r = nested_cv(clf, BG[bk][main_m], y, groups, augment=False)
            bg_runs[(bk, clf)] = r
            bg_rows.append({"key": bk, "features": label, "classifier": clf, "accuracy": fmt(r["acc_mean"], r["acc_std"]),
                            "macro_f1": fmt(r["f1_mean"], r["f1_std"]), "acc_mean": r["acc_mean"], "f1_mean": r["f1_mean"]})
    bgt = pd.DataFrame(bg_rows)
    bgt.drop(columns="key").to_csv(RESULTS / "background_only_cv.csv", index=False)
    print(bgt[["features", "classifier", "accuracy", "macro_f1"]].to_string(index=False))

    # 4. session test B: train on the whole main session, test on other setups (per feature-set winner)
    main_idx = np.flatnonzero(main_m)
    other_rows, other_pred, bar_rows = [], {}, []
    for fk, (f, clf, aug) in best.items():
        params = pd.Series([json.dumps(p, sort_keys=True) for p in runs[(f, clf, aug)]["params"]]).value_counts().index[0]
        model = fit_with_proba(clf, json.loads(params), X[fk], y_all, g_all, main_idx, aug)
        Xo = X[fk][other_m, 0]
        proba = model.predict_proba(Xo)
        pred = model.classes_[proba.argmax(1)]
        yo = y_all[other_m]
        other_pred[fk] = pred
        setups = idx.loc[other_m, "setup"].values
        acc = accuracy_score(yo, pred)
        top3 = top_k_accuracy_score(yo, proba, k=3, labels=model.classes_)
        row = {"features": FEATURE_SETS[fk], "classifier": clf, "augmentation": "yes" if aug else "no", "params": params,
               "photos": len(yo), "accuracy": round(acc, 3), "top3_accuracy": round(top3, 3),
               "macro_f1_present_varieties": round(f1_score(yo, pred, labels=np.unique(yo), average="macro"), 3)}
        for s in sorted(set(setups)):
            row[f"acc_{s}"] = round(accuracy_score(yo[setups == s], pred[setups == s]), 3)
        many = ["Raziz", "Shaishi", "Shalabi", "Sukari Mofattal"]
        cvr = runs[(f, clf, aug)]["recall"]
        for v in many:
            mv = yo == v
            row[f"{v}: CV recall -> other setups"] = f"{cvr[v]:.2f} -> {accuracy_score(yo[mv], pred[mv]):.2f}"
        row["cv_accuracy"] = fmt(runs[(f, clf, aug)]["acc_mean"], runs[(f, clf, aug)]["acc_std"])
        other_rows.append(row)
        bar_rows.append((FEATURE_SETS[fk].replace(": ", ":\n", 1), runs[(f, clf, aug)]["acc_mean"],
                         runs[(f, clf, aug)]["acc_std"], acc))
    other = pd.DataFrame(other_rows)
    other.to_csv(RESULTS / "other_setups_test.csv", index=False)
    pd.DataFrame({"variety": idx.loc[other_m, "variety"].values, "stem": idx.loc[other_m, "stem"].values,
                  "setup": idx.loc[other_m, "setup"].values, **{f"pred_{k}": v for k, v in other_pred.items()}}
                 ).to_csv(RESULTS / "other_setups_predictions.csv", index=False)
    plots.cv_vs_other(bar_rows, FIG / "cv_vs_other_setups.png")
    print(other.T.to_string())

    # background-only classifier tested on other setups (should fall apart if it only knows the session)
    bk_best = bgt.sort_values("f1_mean").iloc[-1]
    bkey = bk_best["key"]
    bparams = json.loads(pd.Series([json.dumps(q, sort_keys=True) for q in bg_runs[(bkey, bk_best["classifier"])]["params"]])
                         .value_counts().index[0])
    bmodel = fit_with_proba(bk_best["classifier"], bparams, BG[bkey], y_all, g_all, main_idx, False)
    bg_other_acc = accuracy_score(y_all[other_m], bmodel.predict(BG[bkey][other_m, 0]))

    # 5. final model + "unsure" threshold from out-of-fold probabilities (grouped by date)
    f, clf, aug = final
    params = json.loads(pd.Series([json.dumps(p, sort_keys=True) for p in runs[final]["params"]]).value_counts().index[0])
    proba, pcls = oof_probabilities(clf, params, X[f][main_m], y, groups, aug)
    t, coverage, acc_above, acc_below = pick_threshold(proba, y, pcls)
    model = fit_with_proba(clf, params, X[f], y_all, g_all, main_idx, aug)
    joblib.dump(model, MODELS / "final_model.joblib", compress=3)
    other_top = model.predict_proba(X[f][other_m, 0]).max(1)
    summary = {
        "final": {"features": FEATURE_SETS[f], "feature_key": f, "classifier": clf, "augmentation": aug, "params": params,
                  "classes": list(map(str, model.classes_)), "unsure_threshold": t},
        "threshold": {"rule": "smallest top probability with >= 95% out-of-fold accuracy above it",
                      "oof_share_above": coverage, "oof_acc_above": acc_above, "oof_acc_below": acc_below,
                      "other_setups_share_flagged_unsure": float((other_top < t).mean())},
        "oof_accuracy_final_params": float(accuracy_score(y, pcls[proba.argmax(1)])),
        "background_only_best": {"features": bk_best["features"], "classifier": bk_best["classifier"],
                                 "cv_accuracy": bk_best["accuracy"], "accuracy_on_other_setups": round(bg_other_acc, 3)},
        "data": {"main_photos": int(main_m.sum()), "main_dates": int(len(set(groups))), "other_setup_photos": int(other_m.sum()),
                 "seeds": SEEDS, "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS},
    }
    (MODELS / "final_model.json").write_text(json.dumps(summary["final"], indent=2))
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
