"""Phase 1 audit, step 2: combine the photo list with the by-eye labels and build date groups.

Input:  data/metadata/photos_raw.csv      (scripts/audit_data.py)
        data/metadata/manual_labels.csv   (written by hand after looking at the thumbnail sheets)
Output: data/metadata/photos.csv          one row per photo: how it is used, or why it is left out
        results/data_audit.csv            the per-variety audit table
Run from the repository root:  python scripts/build_metadata.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import META, RESULTS  # noqa: E402
from src.grouping import assign_date_groups  # noqa: E402

REASONS = {
    "pit": "date pit (seed), not the fruit",
    "pile": "photo of a pile of many dates, not one fruit",
    "hand_fruit": "fruit held in a hand (background removal would keep the hand)",
    "hand_pit": "pit held in a hand",
}


def main():
    raw = pd.read_csv(META / "photos_raw.csv", dtype={"stem": str})
    raw["capture_time"] = pd.to_datetime(raw["capture_time"], format="mixed")
    labels = pd.read_csv(META / "manual_labels.csv", dtype={"stem": str})
    soda = raw[raw["dataset"] == "SODA"].merge(labels, on=["dataset", "variety", "stem"], how="left",
                                                validate="one_to_one")
    assert soda["kind"].notna().all(), "every SODA photo needs a by-eye label"

    soda["use"], soda["reason"] = "excluded", ""
    for kind, reason in REASONS.items():
        soda.loc[soda["kind"] == kind, "reason"] = reason
    main_fruit = (soda["setup"] == "main") & (soda["kind"] == "fruit")
    soda.loc[main_fruit & soda["png"].notna(), "use"] = "main"
    soda.loc[main_fruit & soda["png"].isna(), "reason"] = (
        "main-session photo that SODA published without a background-removed copy; we keep SODA's own selection")
    other_fruit = soda["setup"].isin(["white", "beige", "tray", "table"]) & (soda["kind"] == "fruit")
    soda.loc[other_fruit, "use"] = "other_setup"   # test only: different background, light, camera or day

    # date groups, from the main-session photos that have a SODA PNG (fruit and pit, in capture order)
    soda["date_group"] = pd.NA
    for variety, df in soda[(soda["setup"] == "main") & soda["png"].notna()].groupby("variety"):
        g = assign_date_groups(df)
        soda.loc[g.index, "date_group"] = [f"{variety}|date{int(x)}" if pd.notna(x) else pd.NA for x in g]
    # photos from the other setups are only ever test data; one group per setup, never one per photo
    soda.loc[other_fruit, "date_group"] = soda.loc[other_fruit, "variety"] + "|" + soda.loc[other_fruit, "setup"]

    aom = raw[raw["dataset"] == "AjwaOrMedjool"].copy()
    aom["use"], aom["reason"] = "excluded", "Ajwa-or-Medjool: same photos / same session as SODA (see DECISIONS.md)"
    cols = ["dataset", "variety", "stem", "jpg", "png", "capture_time", "camera", "width", "height",
            "phash", "mask_fraction", "kind", "setup", "use", "reason", "date_group"]
    photos = pd.concat([soda, aom], ignore_index=True)[cols]
    photos.to_csv(META / "photos.csv", index=False)

    # per-variety audit table
    s = soda
    t = pd.DataFrame({
        "files": s.groupby("variety").apply(lambda d: d["jpg"].notna().sum() + d["png"].notna().sum()),
        "jpg": s.groupby("variety")["jpg"].count(),
        "png": s.groupby("variety")["png"].count(),
        "jpg_png_pairs": s.groupby("variety").apply(lambda d: (d["jpg"].notna() & d["png"].notna()).sum()),
        "photos": s.groupby("variety").size(),
        "pits": s.groupby("variety").apply(lambda d: d["kind"].isin(["pit", "hand_pit"]).sum()),
        "piles": s.groupby("variety").apply(lambda d: (d["kind"] == "pile").sum()),
        "hand_held_fruit": s.groupby("variety").apply(lambda d: (d["kind"] == "hand_fruit").sum()),
        "main_fruit_used": s.groupby("variety").apply(lambda d: (d["use"] == "main").sum()),
        "date_groups": s[s["use"] == "main"].groupby("variety")["date_group"].nunique(),
        "other_setup_fruit": s.groupby("variety").apply(lambda d: (d["use"] == "other_setup").sum()),
        "setups": s.groupby("variety").apply(lambda d: ", ".join(sorted(set(d["setup"]) - {"hand"}))),
        "main_session": s[(s["setup"] == "main") & s["png"].notna()].groupby("variety")["capture_time"].agg(
            lambda x: "no EXIF" if x.isna().all() else f"{x.min():%Y-%m-%d %H:%M}-{x.max():%H:%M}"),
    }).fillna(0)
    RESULTS.mkdir(exist_ok=True)
    t.to_csv(RESULTS / "data_audit.csv")
    print(t.to_string())
    print("\nused:", photos["use"].value_counts().to_dict())


if __name__ == "__main__":
    main()
