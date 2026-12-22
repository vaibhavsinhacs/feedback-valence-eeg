"""Participant table of ds003474 from the BIDS ``participants.tsv`` file.

Typed scores, BDI-II bands and model eligibility flags per participant; no missing value is imputed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

SOURCE_COLUMNS = ["participant_id", "Original_ID", "sex", "age", "BDI", "STAI"]
MISSING_VALUES = ["n/a", "N/A", "NA", ""]

PARTICIPANT_COLUMNS = [
    "participant_id",
    "participant_number",
    "original_id",
    "sex_code",
    "sex_label",
    "age_years",
    "bdi_total",
    "stai_trait_total",
    "bdi_group",
    "has_sex",
    "has_age",
    "has_bdi",
    "has_stai",
    "has_complete_demographics",
    "has_complete_phenotype",
    "eligible_all_subject_models",
    "eligible_low_bdi_group",
    "eligible_elevated_bdi_group",
    "subject_directory_exists",
    "participant_source",
]


def read_participants_tsv(path: str | Path) -> pd.DataFrame:
    """Read a BIDS ``participants.tsv`` file as text; raises if the columns differ from ``SOURCE_COLUMNS``.

    Columns: participant_id (``sub-NNN``), Original_ID, sex (1 female, 2 male), age, BDI (Beck Depression
    Inventory II total) and STAI (trait anxiety total). ``n/a``, ``N/A``, ``NA``, empty fields and pandas'
    default missing-value strings are read as missing.
    """
    source = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=True, na_values=MISSING_VALUES)
    if list(source.columns) != SOURCE_COLUMNS:
        raise ValueError(f"{path}: expected columns {SOURCE_COLUMNS}, found {list(source.columns)}")
    return source


def integer_column(series: pd.Series, name: str) -> pd.Series:
    """Convert a text or numeric column to nullable ``Int64``; missing values stay missing.

    Raises if a non-missing value is not numeric or not an integer (``numpy.isclose`` to its rounded value).
    """
    numeric = pd.to_numeric(series, errors="coerce")
    invalid = series.notna() & numeric.isna()
    if invalid.any():
        raise ValueError(f"{name} contains non-numeric values: {series.loc[invalid].tolist()}")
    present = numeric.dropna().to_numpy(dtype=float)
    not_integer = ~np.isclose(present, np.round(present))
    if not_integer.any():
        raise ValueError(f"{name} contains non-integer values: {present[not_integer].tolist()}")
    return numeric.round().astype("Int64")


def bdi_bands(bdi_total: pd.Series, low_max: int, elevated_min: int) -> pd.Series:
    """Assign BDI-II totals to the ordered bands low < intermediate < elevated (missing stays missing).

    low: BDI <= low_max; intermediate: low_max < BDI < elevated_min; elevated: BDI >= elevated_min.
    """
    bands = pd.Series(pd.NA, index=bdi_total.index, dtype="string")
    bands.loc[bdi_total.le(low_max).fillna(False)] = "low"
    bands.loc[bdi_total.between(low_max + 1, elevated_min - 1, inclusive="both").fillna(False)] = "intermediate"
    bands.loc[bdi_total.ge(elevated_min).fillna(False)] = "elevated"
    return bands.astype(pd.CategoricalDtype(["low", "intermediate", "elevated"], ordered=True))


def participant_table(source: pd.DataFrame, bids_root: str | Path, settings: Mapping[str, Any]) -> pd.DataFrame:
    """Participant table with typed scores, BDI-II bands and eligibility flags, by participant number.

    ``eligible_all_subject_models`` requires BDI and STAI; ``eligible_low_bdi_group`` and
    ``eligible_elevated_bdi_group`` require the low or elevated band and STAI. ``subject_directory_exists``
    records whether ``<bids_root>/<participant_id>`` is a directory. Scores are ``Int64``, flags nullable
    Booleans.
    """
    bands = settings["bdi_bands"]
    low_max, elevated_min = int(bands["low_max"]), int(bands["elevated_min"])
    sex_labels = {int(code): str(label) for code, label in settings["sex_labels"].items()}

    table = pd.DataFrame(index=source.index)
    table["participant_id"] = source["participant_id"].astype("string")
    number_text = table["participant_id"].str.extract(r"^sub-(\d{3})$", expand=False)
    table["participant_number"] = integer_column(number_text, "participant_number")
    for target, column in [("original_id", "Original_ID"), ("sex_code", "sex"), ("age_years", "age"),
                           ("bdi_total", "BDI"), ("stai_trait_total", "STAI")]:
        table[target] = integer_column(source[column], column)
    table["sex_label"] = table["sex_code"].map(sex_labels).astype(pd.CategoricalDtype(list(sex_labels.values()), ordered=False))
    table["bdi_group"] = bdi_bands(table["bdi_total"], low_max, elevated_min)

    for flag, column in [("has_sex", "sex_code"), ("has_age", "age_years"), ("has_bdi", "bdi_total"), ("has_stai", "stai_trait_total")]:
        table[flag] = table[column].notna().astype("boolean")
    table["has_complete_demographics"] = (table["has_sex"] & table["has_age"]).astype("boolean")
    table["has_complete_phenotype"] = (table["has_bdi"] & table["has_stai"]).astype("boolean")
    table["eligible_all_subject_models"] = table["has_complete_phenotype"].astype("boolean")
    table["eligible_low_bdi_group"] = (table["bdi_total"].le(low_max).fillna(False) & table["has_stai"]).astype("boolean")
    table["eligible_elevated_bdi_group"] = (table["bdi_total"].ge(elevated_min).fillna(False) & table["has_stai"]).astype("boolean")
    root = Path(bids_root)
    table["subject_directory_exists"] = table["participant_id"].map(lambda pid: (root / str(pid)).is_dir()).astype("boolean")
    table["participant_source"] = pd.Series(str(settings["source_label"]), index=table.index, dtype="string")

    table = table.sort_values("participant_number", kind="stable").reset_index(drop=True)
    return table[PARTICIPANT_COLUMNS]


def band_counts(table: pd.DataFrame) -> dict[str, int]:
    """Number of participants per BDI-II band, with ``missing`` for participants without a total."""
    labels = table["bdi_group"].astype("string").fillna("missing")
    return {band: int(labels.eq(band).sum()) for band in ["low", "intermediate", "elevated", "missing"]}
