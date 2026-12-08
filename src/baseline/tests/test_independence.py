"""Independence and path checks: shipped code must not depend on the reference project."""
from __future__ import annotations

from pathlib import Path

import yaml

from baseline.data import DEFAULT_CONFIG, REPO_ROOT, load_config

PACKAGE_DIR = Path(__file__).resolve().parents[1]
SEEDS_FILE = REPO_ROOT / "src" / "config" / "seeds.yaml"
FORBIDDEN = ("BEGAD_Working", ".agent-army", "/home/")


def _shipped_texts() -> dict[Path, str]:
    """Shipped package modules and config files (tests are not shipped artifacts)."""
    paths = (sorted(PACKAGE_DIR.glob("*.py"))
             + [PACKAGE_DIR / "config.yaml", SEEDS_FILE, REPO_ROOT / "pyproject.toml"])
    return {path: path.read_text(encoding="utf-8") for path in paths if path.is_file()}


def test_shipped_code_has_no_reference_project_or_absolute_home_paths():
    for path, text in _shipped_texts().items():
        for forbidden in FORBIDDEN:
            assert forbidden not in text, f"{path}: contains {forbidden!r}"


def test_config_paths_resolve_under_dataset_output_and_src():
    cfg = load_config()
    dataset = REPO_ROOT / "dataset"
    assert cfg["data_path"] == dataset / "dementia_features" / "participant_features.csv"
    assert cfg["dictionary_path"] == dataset / "dementia_features" / "feature_dictionary.csv"
    assert cfg["folds"]["outer"] == dataset / "fold" / "outer_folds_seed42.csv"
    assert cfg["folds"]["inner"] == dataset / "fold" / "inner_folds_seed42.csv"
    assert cfg["output_root"] == REPO_ROOT / "output" / "baseline"
    assert cfg["seeds_file"] == SEEDS_FILE
    for key in ("data_path", "dictionary_path"):
        assert cfg[key].is_relative_to(dataset)
    for value in cfg["folds"].values():
        assert value.is_relative_to(dataset / "fold")
    assert cfg["output_root"].is_relative_to(REPO_ROOT / "output")


def test_config_stores_only_relative_paths():
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    relative = [raw["data_path"], raw["dictionary_path"], raw["output_root"],
                raw["seeds_file"], raw["folds"]["outer"], raw["folds"]["inner"]]
    for value in relative:
        assert isinstance(value, str) and value
        assert not value.startswith("/")
        assert ":\\" not in value
    assert raw["data_path"].startswith("dataset/")
    assert raw["output_root"].startswith("output/")
    assert raw["seeds_file"].startswith("src/")


def test_expected_config_values():
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert raw["cohort"]["classes"] == {"CN": 0, "MCI": 1, "AD": 2}
    assert raw["cohort"]["positive_codes"] == [1, 2]
    assert raw["cohort"]["n_features"] == 125
    assert raw["threshold"]["primary"] == "constrained"
    constrained = raw["threshold"]["variants"]["constrained"]
    assert constrained["sen_min"] == 0.70 and constrained["spec_min"] == 0.30
    assert raw["threshold"]["variants"]["youden"]["rule"] == "youden"
    assert raw["bootstrap"] == {"n": 2000, "seed": 20261202}
    assert raw["n_jobs"] == 4
    assert raw["save_models"] is True and raw["save_weights"] is True
    assert raw["smoke"] == {"seeds": 2, "bootstrap_n": 50}
    assert set(raw["models"]) == {"lr", "svm", "rf", "knn", "kmeans", "fnn"}
