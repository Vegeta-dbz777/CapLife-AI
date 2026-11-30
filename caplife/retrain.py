"""Train a saved model again: its own training data, with newer readings and outcomes added on top.

A saved model keeps the files it was trained on (``TRAINING_FILES``) and the settings it was trained with, so it
can be trained again later with the same limits and split when more capacitors have been tested or more have
failed.
"""
from __future__ import annotations

import pandas as pd

from caplife.file_reader import read_measurement_file
from caplife.rul_workflow import OPTIONAL_OUTCOME_COLUMNS, OUTCOME_COLUMNS, read_outcomes

TRAINING_FILES = {"measurements": "training_measurements", "outcomes": "training_outcomes"}


def training_data(files: dict[str, bytes]) -> dict[str, bytes] | None:
    """The measurement and outcome files a saved model was trained on, or None if it predates keeping them."""
    if not all(name in files for name in TRAINING_FILES.values()):
        return None
    return {kind: files[name] for kind, name in TRAINING_FILES.items()}


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}{'' if count == 1 else 's'}"


def merge_measurements(old: bytes, new: bytes) -> tuple[bytes, str]:
    """Earlier readings with the new ones added; a reading at the same capacitor and age is taken from the new
    file. Returns the merged CSV and a sentence saying what was added."""
    before, _ = read_measurement_file(old)
    added, _ = read_measurement_file(new)
    merged = pd.concat([before, added], ignore_index=True)
    merged = merged.drop_duplicates(["Cap_ID", "Hours"], keep="last").sort_values(["Cap_ID", "Hours"])
    readings = len(merged) - len(before)
    capacitors = merged["Cap_ID"].nunique() - before["Cap_ID"].nunique()
    note = (f"Added {_plural(readings, 'reading')}"
            + (f", including {_plural(capacitors, 'new capacitor')}" if capacitors else "") + ".")
    return merged.to_csv(index=False).encode("utf-8"), note


def merge_outcomes(old: bytes, new: bytes) -> tuple[bytes, str]:
    """Earlier outcomes with the new ones added; a capacitor in both files takes its outcome from the new file
    (for example one that was still working and has since failed)."""
    before, added = read_outcomes(old), read_outcomes(new)
    columns = [*OUTCOME_COLUMNS, *(c for c in OPTIONAL_OUTCOME_COLUMNS if c in before or c in added)]
    before, added = (frame.reindex(columns=columns).fillna("") for frame in (before, added))
    for frame in (before, added):
        frame["Cap_ID"] = frame["Cap_ID"].astype(str).str.strip()
    def same(a: pd.Series, b: pd.Series) -> bool:  # "5000" and "5000.0" are the same age
        def value(text):
            try:
                return float(text)
            except (TypeError, ValueError):
                return str(text).strip()
        return all(value(a[column]) == value(b[column]) for column in columns)

    # A capacitor already there keeps its place; it takes the new file's outcome when that differs.
    merged = before.set_index("Cap_ID", drop=False)
    updated, fresh_rows = 0, []
    for _, row in added.drop_duplicates("Cap_ID", keep="last").iterrows():
        if row["Cap_ID"] in merged.index:
            if not same(merged.loc[row["Cap_ID"]], row):
                merged.loc[row["Cap_ID"]] = row
                updated += 1
        else:
            fresh_rows.append(row)
    merged = pd.concat([merged.reset_index(drop=True), pd.DataFrame(fresh_rows, columns=columns)], ignore_index=True)
    fresh = len(fresh_rows)
    parts = [f"{_plural(fresh, 'new outcome')}"] + ([f"{_plural(updated, 'outcome')} updated"] if updated else [])
    return merged.to_csv(index=False).encode("utf-8"), "Outcomes: " + ", ".join(parts) + "."
