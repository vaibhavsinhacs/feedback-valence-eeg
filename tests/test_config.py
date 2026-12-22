"""Tests for configuration loading and file checksums."""

import hashlib
from pathlib import Path

import pytest

from fbeeg import config

EXPECTED_ANALYSIS_SECTIONS = {
    "datasets",
    "diagnostic_prediction",
    "refit_repetitions",
    "events",
    "behavior",
    "choice_fit",
    "regressors",
    "analysis_table",
    "external_trials",
    "preprocessing",
    "timefreq",
    "erp",
    "punishment_coupling",
    "reliability",
    "figure_jitter",
    "external",
    "geometry",
    "models",
    "identifiability",
    "fidelity",
    "symptoms",
    "external_behavior",
    "external_traits",
    "latent_symptom_models",
    "outcome_comparators",
    "participant_controls",
    "gain_covariation",
    "symptom_feature_profile",
    "symptom_behavior",
    "figures",
    "method_recovery",
}


def test_repository_root_contains_config():
    root = config.repository_root()
    assert (root / "config" / "analysis.yaml").is_file()
    assert (root / "src" / "fbeeg" / "config.py").is_file()


def test_analysis_config_has_all_sections():
    analysis = config.load_analysis_config()
    assert set(analysis) == EXPECTED_ANALYSIS_SECTIONS
    assert all(isinstance(value, dict) for value in analysis.values())


def test_example_paths_resolve_to_absolute_paths():
    example = config.repository_root() / "config" / "paths.example.yaml"
    paths = config.load_paths(example)
    assert set(paths["datasets"]) == {"ds003474", "ds004532"}
    assert paths["results"] == config.repository_root() / "results"
    assert all(p.is_absolute() for p in paths["datasets"].values())
    assert all(p.is_absolute() for p in paths["tables"].values())


def test_resolve_paths_handles_nesting_home_and_non_strings(tmp_path):
    entries = {"a": "sub/file.csv", "b": ["~/x", "/abs/y"], "c": {"d": 3, "e": None}}
    resolved = config.resolve_paths(entries, tmp_path)
    assert resolved["a"] == (tmp_path / "sub" / "file.csv").resolve()
    assert resolved["b"][0] == (Path.home() / "x").resolve()
    assert resolved["b"][1] == Path("/abs/y").resolve()
    assert resolved["c"] == {"d": 3, "e": None}


def test_missing_paths_file_explains_how_to_create_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="paths.example.yaml"):
        config.load_paths(tmp_path / "paths.yaml")


def test_load_yaml_empty_file_and_non_mapping(tmp_path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    assert config.load_yaml(empty) == {}
    listing = tmp_path / "list.yaml"
    listing.write_text("- 1\n- 2\n")
    with pytest.raises(ValueError, match="mapping"):
        config.load_yaml(listing)


@pytest.mark.parametrize(
    "content, expected",
    [
        # FIPS 180-2 test vectors
        (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
        (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    ],
)
def test_sha256_known_vectors(tmp_path, content, expected):
    target = tmp_path / "vector.bin"
    target.write_bytes(content)
    assert config.sha256_file(target) == expected


def test_sha256_independent_of_chunk_size(tmp_path):
    payload = bytes(range(256)) * 5000  # 1.28 MB, spans several chunks
    target = tmp_path / "payload.bin"
    target.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert config.sha256_file(target) == expected
    assert config.sha256_file(target, chunk_bytes=7) == expected
