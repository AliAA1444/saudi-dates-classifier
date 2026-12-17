"""Date groups: which photos show the same physical date.

Each date was photographed about 5 times, then cut open and its pit was photographed about
3 times. A pit can only be photographed after its date is opened, so an intact fruit photo
that comes after a pit photo must show a new date. Rule: walk the photos in capture order;
a fruit photo that follows a pit photo starts a new date group.

When in doubt the rule merges (two dates with no pit photo between them end up in one group).
Merging costs a little data; splitting one date into two groups would leak it across folds.

Ajwa and Medjool have no EXIF time. Their file names are millisecond time stamps of when the
files were saved, in batches of a few files about 0.3 s apart (one batch per date, saved in
no clear order). For them a batch is treated as one unit: its fruit photos come before its pits.
"""
import numpy as np
import pandas as pd

BATCH_GAP_MS = 10_000  # files saved more than 10 s apart are in different batches


def capture_order(df: pd.DataFrame) -> pd.DataFrame:
    """Sort one variety's main-session photos (fruit and pit) into capture order."""
    if df["capture_time"].notna().all():
        return df.sort_values(["capture_time", "stem"])
    stamp = pd.to_numeric(df["stem"], errors="raise").astype("int64")
    df = df.assign(_stamp=stamp).sort_values("_stamp")
    df["_batch"] = (df["_stamp"].diff().fillna(0) > BATCH_GAP_MS).cumsum()
    df["_pit"] = (df["kind"] == "pit").astype(int)
    return df.sort_values(["_batch", "_pit", "_stamp"]).drop(columns=["_stamp", "_batch", "_pit"])


def assign_date_groups(df: pd.DataFrame) -> pd.Series:
    """Date group number (1, 2, ...) for every fruit photo of one variety's main session."""
    ordered = capture_order(df)
    group, prev, out = 0, None, {}
    for idx, kind in zip(ordered.index, ordered["kind"]):
        if kind == "fruit":
            if group == 0 or prev == "pit":
                group += 1
            out[idx] = group
        prev = kind
    return pd.Series(out, dtype="Int64").reindex(df.index)


def check_against(groups: pd.Series, reference: pd.Series) -> bool:
    """True if two groupings split the same photos in the same way (labels may differ)."""
    a = groups.dropna().astype(str)
    b = reference.reindex(a.index).astype(str)
    pairs = pd.crosstab(a, b)
    return bool(((pairs > 0).sum(axis=1) == 1).all() and ((pairs > 0).sum(axis=0) == 1).all())


def min_groups_per_class(y, groups) -> int:
    y, groups = np.asarray(y), np.asarray(groups)
    return min(len(np.unique(groups[y == c])) for c in np.unique(y))
