"""Tests for the ds003474 participant table."""

import pandas as pd
import pytest

from fbeeg.participants import PARTICIPANT_COLUMNS, SOURCE_COLUMNS, band_counts, bdi_bands, integer_column, participant_table, read_participants_tsv

SETTINGS = {"bdi_bands": {"low_max": 6, "elevated_min": 13}, "sex_labels": {1: "female", 2: "male"}, "source_label": "tsv"}


def write_tsv(path, rows):
    header = "\t".join(SOURCE_COLUMNS) + "\n"
    path.write_text(header + "".join("\t".join(row) + "\n" for row in rows))
    return path


def test_integer_column_rejects_fractions_and_text():
    assert integer_column(pd.Series(["3", None, "4.0"]), "x").tolist() == [3, pd.NA, 4]
    with pytest.raises(ValueError):
        integer_column(pd.Series(["3.5"]), "x")
    with pytest.raises(ValueError):
        integer_column(pd.Series(["abc"]), "x")


def test_bdi_bands_boundaries():
    totals = pd.Series([0, 6, 7, 12, 13, None], dtype="Int64")
    bands = bdi_bands(totals, low_max=6, elevated_min=13).astype("string").fillna("missing").tolist()
    assert bands == ["low", "low", "intermediate", "intermediate", "elevated", "missing"]


def test_participant_table_from_small_file(tmp_path):
    (tmp_path / "sub-002").mkdir()
    source = read_participants_tsv(write_tsv(tmp_path / "participants.tsv", [
        ["sub-002", "502", "2", "20", "15", "50"],
        ["sub-001", "501", "1", "n/a", "3", "n/a"],
        ["sub-003", "503", "n/a", "n/a", "n/a", "n/a"],
    ]))
    table = participant_table(source, tmp_path, SETTINGS)
    assert list(table.columns) == PARTICIPANT_COLUMNS
    assert table["participant_id"].tolist() == ["sub-001", "sub-002", "sub-003"]
    assert table["sex_label"].astype("string").fillna("none").tolist() == ["female", "male", "none"]
    assert table["eligible_low_bdi_group"].tolist() == [False, False, False]
    assert table["eligible_elevated_bdi_group"].tolist() == [False, True, False]
    assert table["has_complete_demographics"].tolist() == [False, True, False]
    assert table["subject_directory_exists"].tolist() == [False, True, False]
    assert band_counts(table) == {"low": 1, "intermediate": 0, "elevated": 1, "missing": 1}


def test_unexpected_columns_are_rejected(tmp_path):
    path = tmp_path / "participants.tsv"
    path.write_text("participant_id\tage\nsub-001\t20\n")
    with pytest.raises(ValueError):
        read_participants_tsv(path)
